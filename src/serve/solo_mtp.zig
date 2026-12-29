//! Dynamic solo-MTP (`blk.40`) + O(1) prompt-lookup speculative fast path
//! extracted from `scheduler.zig` (`#26`, `#58`, `#89`).

const std = @import("std");
const cuda = @import("cuda");
const page_cache = @import("page_cache.zig");
const common = @import("common.zig");
const decode_policy = @import("decode_policy.zig");
const solo_spec = @import("solo_spec.zig");
const types = @import("scheduler_types.zig");

const Error = types.Error;
const Request = types.Request;
const page_shift: u5 = std.math.log2_int(u32, page_cache.page_size);

/// Transitions the scheduler into exclusive solo-MTP mode for `req`, copying its
/// recurrent state into the ring slot expected by the multi-row backbone graph.
pub fn enterSoloMtp(self: anytype, req: *Request) Error!void {
    if (self.solo_mtp_req == req.id) return;
    if (self.solo_mtp_req != null) try exitSoloMtp(self);

    try solo_spec.syncRingOnEnter(self, req);
    try self.mtp_gpu.?.reset();
    self.solo_mtp_req = req.id;
    self.solo_mtp_pos = 0;
    self.solo_mtp_have_h = false;
    self.solo_mtp_pending = 0;
    self.solo_mtp_pending_from_main = false;
}

/// Exits exclusive solo-MTP mode, copying the latest recurrent ring slot back
/// into the active client's dedicated VRAM slot (`~75 us` D2D).
pub fn exitSoloMtp(self: anytype) Error!void {
    const id = self.solo_mtp_req orelse return;
    self.solo_mtp_req = null;
    self.solo_mtp_have_h = false;
    self.solo_mtp_pending = 0;
    self.solo_mtp_pending_from_main = false;
    try solo_spec.syncRingOnExit(self, id);
}

/// Executes one speculative solo-MTP (prompt-lookup + native `blk.40` draft +
/// lossless multi-row backbone verification) step for `req_idx`.
pub fn stepSoloMtp(self: anytype, req_idx: usize) Error!u32 {
    const Self = @TypeOf(self.*);
    const spec = Self.spec;
    const max_rows = Self.max_rows;
    const ple_dim = Self.ple_dim;
    const hc_row_bytes = Self.hc_row_bytes;
    const vocab_size = Self.vocab_size;

    const req = &self.requests.items[req_idx];
    try enterSoloMtp(self, req);

    const slot = req.slot.?;
    const slot_arr = [_]u32{slot};

    // First solo step after entering MTP: run 1 backbone row to seed `prev_h_dev`.
    if (!self.solo_mtp_have_h) {
        const lp = req.pos >> page_shift;
        try self.ensureWritablePages(req, lp, lp);

        self.tok_batch[0] = req.pending_token;
        if (comptime spec.has_ple) {
            const pv = try self.ple.gather(self.io, req.tokens.items, req.pos);
            @memcpy(self.ple_batch[0..ple_dim], pv);
        }

        try self.main_gpu.setStepFlagsAsync(0);
        try self.main_gpu.setRopeDeltaAsync(req.rope_delta);
        try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
        try self.main_gpu.setStepAsync(@intCast(req.pos), 1);
        try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..1]));
        if (comptime spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0..ple_dim]));
        if (comptime spec.is_moe) {
            if (self.elastic_pool) |*ep| ep.armHybridIfActive();
        }
        try self.main_gpu.enqueue(.phases_graph);

        var next_tok: u32 = 0;
        const vocab: decode_policy.VocabView = .{ .slice = self.tok.vocab };
        if (req.opts.sampling.isGreedy() and !req.policy.blocksSpeculation(req.thinking.in_thinking)) {
            var top1: [2]u32 = undefined;
            try self.main_gpu.readInts("top1", &top1);
            next_tok = top1[0];
            if (req.policy.blocksTop1(next_tok, vocab, req.thinking.in_thinking)) {
                try self.main_gpu.readRows("logits", self.logits_batch[0..vocab_size]);
                const sampled = req.policy.sampleLogits(self.logits_batch[0..vocab_size], req.pos, vocab, req.thinking.in_thinking);
                next_tok = sampled.token;
                req.recordEntropy(sampled.entropy);
            }
        } else {
            try self.main_gpu.readRows("logits", self.logits_batch[0..vocab_size]);
            const sampled = req.policy.sampleLogits(self.logits_batch[0..vocab_size], req.pos, vocab, req.thinking.in_thinking);
            next_tok = sampled.token;
            req.recordEntropy(sampled.entropy);
        }
        try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", 0), hc_row_bytes, self.main_gpu.stream);
        try self.main_gpu.wait();
        self.solo_mtp_have_h = true;

        req.pos += 1;
        try self.commitEmittedToken(req, next_tok);
        return 1;
    }

    // Speculative draft + verify step:
    // - Prompt-lookup n-gram drafts up to `max_rows - 1` (0 GPU cost; huge win on code edits).
    // - Native MTP (`blk.40`) drafts up to `min(max_rows - 1, 5)` gated by `margin_thresh`.
    const mtp = &self.mtp_gpu.?;
    const rem_gen = req.opts.max_tokens - req.stats.completion_tokens;
    const rem_ctx = Self.max_ctx - req.pos - 1;
    const raw_lookup_max_k: u32 = @intCast(@min(@as(usize, max_rows - 1), @min(rem_gen - 1, rem_ctx)));
    // Prevent MTP / prompt-lookup drafts from overshooting `thinking_budget_tokens` (#110).
    const lookup_max_k: u32 = req.thinking.maxDraftTokens(self.tok.think_end_id, raw_lookup_max_k);
    const mtp_max_k: u32 = @min(lookup_max_k, 5);
    if (lookup_max_k == 0) {
        try exitSoloMtp(self);
        const batch = [_]usize{req_idx};
        try self.stepBatchedDecode(&batch);
        return 1;
    }

    var pass_tokens: [max_rows]u32 = undefined;
    pass_tokens[0] = req.pending_token;
    var actual_k: u32 = 0;

    // Draft using O(1) prompt-lookup n-gram first (zero linear scan at 400k-1M ctx),
    // then native MTP (`blk.40`).
    var lookup_k = if (req.opts.prompt_lookup_n == 4)
        self.ngram_index.lookupAndSync(req.id, req.tokens.items, req.pos, lookup_max_k, pass_tokens[1..])
    else if (req.opts.prompt_lookup_n > 0)
        common.lookupNgramDraft(req.tokens.items, req.pos, req.opts.prompt_lookup_n, lookup_max_k, pass_tokens[1..])
    else
        0;
    // Never draft tokens past a stop token (#46) or disallowed JSON schema token (#197).
    if (lookup_k > 0) {
        for (0..lookup_k) |li| {
            if (self.tok.isStopToken(pass_tokens[1 + li])) {
                lookup_k = @intCast(li + 1);
                break;
            }
        }
        if (req.policy.needsHostLogits(req.thinking.in_thinking)) {
            lookup_k = solo_spec.trimDraftsOnly(self, req, pass_tokens[1..], lookup_k);
        }
    }

    if (lookup_k > 0) {
        actual_k = lookup_k;
        if (self.solo_mtp_pending_from_main) {
            try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", self.solo_mtp_pending), hc_row_bytes, mtp.stream);
            if (self.solo_mtp_pending >= 1) {
                try mtp.setPosition(self.solo_mtp_pos - self.solo_mtp_pending);
                try mtp.setRows(self.solo_mtp_pending);
                try mtp.writeRows("tokens", std.mem.sliceAsBytes(self.solo_mtp_pending_toks[0..self.solo_mtp_pending]));
                try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.main_gpu.registerPtr("res_hc", 0), self.solo_mtp_pending * hc_row_bytes, mtp.stream);
                try mtp.runGraph(try self.ensureCatchupGraph(self.solo_mtp_pending));
            } else {
                try mtp.wait();
            }
            self.solo_mtp_pending = 0;
            self.solo_mtp_pending_from_main = false;
        }
    } else {
        const need_json_filter = req.policy.needsHostLogits(req.thinking.in_thinking);
        const vocab: decode_policy.VocabView = .{ .slice = self.tok.vocab };
        var d_in: u32 = req.pending_token;
        var d0_rows: u32 = 1;
        var d0_toks: [max_rows]u32 = undefined;
        {
            if (need_json_filter) req.policy.specBegin();
            defer if (need_json_filter) req.policy.specEnd();
            var sim_thinking = req.thinking.in_thinking;
            for (0..mtp_max_k) |d_idx| {
                if (d_idx == 0) {
                    d0_rows = self.solo_mtp_pending + 1;
                    for (0..self.solo_mtp_pending) |pi| d0_toks[pi] = self.solo_mtp_pending_toks[pi];
                    d0_toks[self.solo_mtp_pending] = req.pending_token;
                    const h_src = if (self.solo_mtp_pending_from_main) self.main_gpu.registerPtr("res_hc", 0) else self.prev_h_dev;
                    try mtp.setStepAsync(self.solo_mtp_pos - self.solo_mtp_pending, d0_rows);
                    try mtp.writeRowsAsync("tokens", std.mem.sliceAsBytes(d0_toks[0..d0_rows]));
                    try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), h_src, d0_rows * hc_row_bytes, mtp.stream);
                    self.solo_mtp_pending = 0;
                    self.solo_mtp_pending_from_main = false;
                } else {
                    // Draft 1 reads the last row (`d0_rows - 1`) of `draft_0`'s multi-row
                    // catch-up output, matching `session.zig` (#58).
                    const h_src = if (d_idx == 1) mtp.registerPtr("res_hc", d0_rows - 1) else mtp.registerPtr("res_hc", 0);
                    try mtp.setStepAsync(self.solo_mtp_pos + @as(u32, @intCast(d_idx)), 1);
                    try mtp.writeRowsAsync("tokens", std.mem.asBytes(&d_in));
                    try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), h_src, hc_row_bytes, mtp.stream);
                }
                try mtp.enqueue(.phases_graph);
                var mtp_top1: [2]u32 = undefined;
                try mtp.readInts("top1", &mtp_top1);
                const draft_tok = mtp_top1[0];
                const margin: f32 = @bitCast(mtp_top1[1]);
                if (need_json_filter and !req.policy.allowsToken(draft_tok, vocab, sim_thinking)) break;
                pass_tokens[1 + d_idx] = draft_tok;
                d_in = draft_tok;
                actual_k += 1;
                if (need_json_filter) {
                    const prev_t = sim_thinking;
                    const next_t = solo_spec.advanceThinking(sim_thinking, draft_tok, self.tok.think_start_id, self.tok.think_end_id);
                    req.policy.specAdvance(draft_tok, vocab, prev_t);
                    sim_thinking = next_t;
                    if (req.policy.triggersMtpBoundary(draft_tok, prev_t, next_t) or req.policy.blocksSpeculation(next_t)) break;
                }
                // Stop drafting once a stop token is proposed (#46).
                if (self.tok.isStopToken(draft_tok)) break;
                if (req.opts.margin_thresh) |thresh| {
                    if (margin < thresh) break;
                }
            }
        }
        if (actual_k == 0 and need_json_filter) {
            actual_k = solo_spec.encodeForcedTokens(self, req, req.thinking.in_thinking, pass_tokens[1 .. 1 + mtp_max_k]);
        }
    }

    const verify_rows = 1 + actual_k;
    try solo_spec.prepareVerifyInputs(self, req, slot, &pass_tokens, verify_rows);
    try self.main_gpu.enqueue(.phases_graph);

    const vr = try solo_spec.verifyDraftRows(self, req, &pass_tokens, actual_k, null);
    const accepted = vr.accepted;
    const n_emit = 1 + accepted;
    req.stats.mtp_drafted += actual_k;
    req.stats.mtp_accepted += accepted;

    const committed = try solo_spec.commitVerifiedTokens(self, req, &vr.emitted, &vr.emitted_entropy, n_emit);

    if (req.status == .decoding) {
        if (lookup_k > 0) {
            // Prompt-lookup skipped running `pass_tokens[0]` through MTP: catch up
            // all `n_emit = 1 + accepted` rows now and refresh `prev_h_dev` (#58).
            const catch_rows = n_emit;
            try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.prev_h_dev, hc_row_bytes, mtp.stream);
            if (accepted >= 1) {
                try cuda.memory.copyDtoDAsync(
                    mtp.registerPtr("mtp_h", 1),
                    self.main_gpu.registerPtr("res_hc", 0),
                    accepted * hc_row_bytes,
                    mtp.stream,
                );
            }
            try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", accepted), hc_row_bytes, mtp.stream);
            try mtp.setPosition(self.solo_mtp_pos);
            try mtp.setRows(catch_rows);
            try mtp.writeRows("tokens", std.mem.sliceAsBytes(pass_tokens[0..catch_rows]));
            try mtp.runGraph(try self.ensureCatchupGraph(catch_rows));
            self.solo_mtp_pos += n_emit;
            self.solo_mtp_pending = 0;
            self.solo_mtp_pending_from_main = false;
        } else {
            // Defer catch-up of accepted drafts `pass_tokens[1..1+accepted]` into
            // next step's `draft_0` (`rows = accepted + 1`), matching `session.zig` (#58).
            self.solo_mtp_pos += n_emit;
            self.solo_mtp_pending = accepted;
            self.solo_mtp_pending_from_main = true;
            for (0..accepted) |i| self.solo_mtp_pending_toks[i] = pass_tokens[i + 1];
        }
    }
    try solo_spec.notifyElasticStep(self, verify_rows);
    return committed;
}
