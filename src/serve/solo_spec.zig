//! Shared Qwen4 solo-speculative verification, SSM ring sync, PLE gather,
//! token commit, and elastic MoE step hooks used by both `solo_mtp.zig` (`blk.40`)
//! and `solo_dflash.zig` (`DFlash-2`, `#164`).

const std = @import("std");
const dflash = @import("dflash");
const page_cache = @import("page_cache.zig");
const slot_ops = @import("slot_ops.zig");
const branch_sessions = @import("branch_sessions.zig");
const types = @import("scheduler_types.zig");
const decode_policy = @import("decode_policy.zig");

const Error = types.Error;
const Request = types.Request;
const page_shift: u5 = std.math.log2_int(u32, page_cache.page_size);

/// Copies `req`'s recurrent SSM state into the multi-row ring slot expected by solo
/// speculative graphs, asserting solo exclusivity (`#61`).
pub fn syncRingOnEnter(self: anytype, req: *Request) Error!void {
    const Self = @TypeOf(self.*);
    const slot = req.slot.?;
    std.debug.assert(!branch_sessions.hasResidentIdleSession(self));
    for (self.slot_owner, 0..) |owner, s| {
        if (s != slot) std.debug.assert(owner == null);
    }
    const ring_slot: u32 = @intCast((req.pos + Self.ssm_slots - 1) % Self.ssm_slots);
    if (slot != ring_slot) {
        try slot_ops.copySsmStateOnlyAsync(self, slot, ring_slot);
    }
}

/// Copies the latest recurrent ring slot back into the active client's dedicated VRAM slot.
pub fn syncRingOnExit(self: anytype, id: u64) Error!void {
    const Self = @TypeOf(self.*);
    const idx = self.findReqIndex(id) orelse return;
    const req = &self.requests.items[idx];
    const slot = req.slot orelse return;
    const ring_slot: u32 = @intCast((req.pos + Self.ssm_slots - 1) % Self.ssm_slots);
    if (slot != ring_slot) {
        try slot_ops.copySsmStateOnlyAsync(self, ring_slot, slot);
    }
    try self.main_gpu.wait();
}

/// Ensures writable KV pages, gathers PLE embeddings for `pass_tokens[0..verify_rows]`,
/// writes step metadata/tokens/PLE to `main_gpu`, and arms hybrid MoE if active.
pub fn prepareVerifyInputs(
    self: anytype,
    req: *Request,
    slot: u32,
    pass_tokens: []const u32,
    verify_rows: u32,
) Error!void {
    const Self = @TypeOf(self.*);
    const spec = Self.spec;
    const max_rows = Self.max_rows;
    const ple_dim = Self.ple_dim;

    const first_lp = req.pos >> page_shift;
    const last_lp = (req.pos + verify_rows - 1) >> page_shift;
    try self.ensureWritablePages(req, first_lp, last_lp);

    if (comptime spec.has_ple) {
        var local_win: [2 + max_rows]u32 = undefined;
        const prefix_len = @min(@as(usize, 2), req.pos);
        for (0..prefix_len) |i| local_win[i] = req.tokens.items[req.pos - prefix_len + i];
        for (0..verify_rows) |i| local_win[prefix_len + i] = pass_tokens[i];
        for (0..verify_rows) |i| {
            const pv = try self.ple.gather(self.io, local_win[0 .. prefix_len + verify_rows], prefix_len + i);
            @memcpy(self.ple_batch[i * ple_dim ..][0..ple_dim], pv);
        }
    }

    const slot_arr = [_]u32{slot};
    try self.main_gpu.setStepFlagsAsync(0);
    try self.main_gpu.setRopeDeltaAsync(req.rope_delta);
    try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
    try self.main_gpu.setStepAsync(@intCast(req.pos), verify_rows);
    try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(pass_tokens[0..verify_rows]));
    if (comptime spec.has_ple) {
        try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. verify_rows * ple_dim]));
    }
    if (comptime spec.is_moe) {
        if (self.elastic_pool) |*ep| ep.armHybridIfActive();
    }
}

/// Result of verifying `actual_k` draft tokens against `1 + actual_k` target rows.
pub fn VerifyResult(comptime max_rows: usize) type {
    return struct {
        accepted: u32,
        emitted: [max_rows]u32,
        emitted_entropy: [max_rows]f32,
    };
}

/// Runs lossless greedy or stochastic (exact Leviathan when `draft_dists` is provided)
/// multi-row verification, enforcing `DecodePolicy` masks and `<think>` boundaries (`#164`).
pub fn verifyDraftRows(
    self: anytype,
    req: *Request,
    pass_tokens: []const u32,
    actual_k: u32,
    draft_dists: ?[]const dflash.DraftDist,
) Error!VerifyResult(@TypeOf(self.*).max_rows) {
    const Self = @TypeOf(self.*);
    const max_rows = Self.max_rows;
    const vocab_size = Self.vocab_size;
    const verify_rows = 1 + actual_k;

    var res: VerifyResult(max_rows) = .{
        .accepted = 0,
        .emitted = undefined,
        .emitted_entropy = @splat(std.math.nan(f32)),
    };
    const vocab: decode_policy.VocabView = .{ .slice = self.tok.vocab };
    var sim_thinking = req.thinking.in_thinking;

    if (req.opts.sampling.isGreedy()) {
        var verify_top1: [2 * max_rows]u32 = undefined;
        try self.main_gpu.readInts("top1", verify_top1[0 .. 2 * verify_rows]);
        var have_host_logits = false;
        var i: u32 = 0;
        while (i < actual_k) : (i += 1) {
            var top = verify_top1[2 * i];
            if (req.policy.blocksTop1(top, sim_thinking)) {
                if (!have_host_logits) {
                    try self.main_gpu.readRows("logits", self.logits_batch[0 .. verify_rows * vocab_size]);
                    have_host_logits = true;
                }
                const row_logits = self.logits_batch[i * vocab_size ..][0..vocab_size];
                top = req.policy.sampleLogits(row_logits, req.pos + i, vocab, sim_thinking).token;
            }
            res.emitted[i] = top;
            const next_t = advanceThinking(sim_thinking, top, self.tok.think_start_id, self.tok.think_end_id);
            const must_mask = req.policy.triggersMtpBoundary(top, sim_thinking, next_t);
            sim_thinking = next_t;
            if (must_mask) break;
            if (top == pass_tokens[i + 1]) {
                res.accepted += 1;
            } else {
                break;
            }
        }
        if (res.accepted == actual_k) {
            var bonus = verify_top1[2 * actual_k];
            if (req.policy.blocksTop1(bonus, sim_thinking)) {
                if (!have_host_logits) {
                    try self.main_gpu.readRows("logits", self.logits_batch[0 .. verify_rows * vocab_size]);
                }
                const bonus_logits = self.logits_batch[actual_k * vocab_size ..][0..vocab_size];
                bonus = req.policy.sampleLogits(bonus_logits, req.pos + actual_k, vocab, sim_thinking).token;
            }
            res.emitted[actual_k] = bonus;
        }
    } else {
        try self.main_gpu.readRows("logits", self.logits_batch[0 .. verify_rows * vocab_size]);
        var i: u32 = 0;
        while (i < actual_k) : (i += 1) {
            const row_logits = self.logits_batch[i * vocab_size ..][0..vocab_size];
            const outcome = if (draft_dists) |dists|
                req.policy.verifyDraftDistLogits(&dists[i], row_logits, req.pos + i, vocab, sim_thinking)
            else
                req.policy.verifyDraft(pass_tokens[i + 1], row_logits, req.pos + i, vocab, sim_thinking);
            res.emitted[i] = outcome.token;
            res.emitted_entropy[i] = outcome.entropy;
            const next_t = advanceThinking(sim_thinking, outcome.token, self.tok.think_start_id, self.tok.think_end_id);
            const must_mask = req.policy.triggersMtpBoundary(outcome.token, sim_thinking, next_t);
            sim_thinking = next_t;
            if (must_mask) break;
            if (outcome.accepted) {
                res.accepted += 1;
            } else {
                break;
            }
        }
        if (res.accepted == actual_k) {
            const bonus_logits = self.logits_batch[actual_k * vocab_size ..][0..vocab_size];
            const bonus = req.policy.sampleLogits(bonus_logits, req.pos + actual_k, vocab, sim_thinking);
            res.emitted[actual_k] = bonus.token;
            res.emitted_entropy[actual_k] = bonus.entropy;
        }
    }
    return res;
}

/// Commits `n_emit = 1 + accepted` verified tokens one by one so early stop tokens
/// preserve exact `req.pos`, returning how many tokens were committed.
pub fn commitVerifiedTokens(
    self: anytype,
    req: *Request,
    emitted: []const u32,
    emitted_entropy: []const f32,
    n_emit: u32,
) Error!u32 {
    var committed: u32 = 0;
    for (0..n_emit) |i| {
        req.recordEntropy(emitted_entropy[i]);
        req.pos += 1;
        committed += 1;
        try self.commitEmittedToken(req, emitted[i]);
        if (req.status != .decoding) break;
    }
    return committed;
}

/// Notifies `ElasticExpertPool` after a multi-row speculative decode step when offloaded.
pub fn notifyElasticStep(self: anytype, verify_rows: u32) Error!void {
    const Self = @TypeOf(self.*);
    if (comptime Self.spec.is_moe) {
        if (self.elastic_pool) |*ep| {
            if (!ep.isFullyResident()) {
                try self.main_gpu.readMoeLog(self.moe_log_buf);
                try ep.onDecodeStep(self.moe_log_buf, Self.max_rows, verify_rows, self.main_gpu.stream);
            }
        }
    }
}

/// Advances simulated `<think>` / `</think>` reasoning state across one candidate token.
pub fn advanceThinking(in_thinking: bool, tok: u32, start_id: ?u32, end_id: ?u32) bool {
    var next = in_thinking;
    if (start_id) |ts| if (tok == ts) {
        next = true;
    };
    if (end_id) |te| if (tok == te) {
        next = false;
    };
    return next;
}
