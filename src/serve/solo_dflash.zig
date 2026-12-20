//! Dynamic solo-DFlash-2 (`W <= 8`) speculative decoding fast path for
//! Qwen4-35B-A3B inside `ContinuousScheduler` (`#151`, `#154`).
//!
//! Zero-PTX-diff: delegates tapped backbone execution, 4-stream mHC mean
//! reduction (`[19, 23, 27, 31, 35]`), `Embed` lookup, and `Q6_K` `output.weight`
//! GPU Top-16 to `dflash_hooks.Qwen4DFlashBridge`.

const std = @import("std");
const page_cache = @import("page_cache.zig");
const slot_ops = @import("slot_ops.zig");
const branch_sessions = @import("branch_sessions.zig");
const types = @import("scheduler_types.zig");

const Error = types.Error;
const Request = types.Request;
const page_shift: u5 = std.math.log2_int(u32, page_cache.page_size);

/// Transitions the scheduler into exclusive solo-DFlash mode for `req`, syncing
/// its recurrent state into the multi-row ring slot and resetting DFlash-2 KV.
pub fn enterSoloDFlash(self: anytype, req: *Request) Error!void {
    const Self = @TypeOf(self.*);
    if (self.solo_mtp_req == req.id) return;
    if (self.solo_mtp_req != null) try exitSoloDFlash(self);

    const slot = req.slot.?;
    std.debug.assert(!branch_sessions.hasResidentIdleSession(self));
    const ring_slot: u32 = @intCast((req.pos + Self.ssm_slots - 1) % Self.ssm_slots);
    if (slot != ring_slot) {
        try slot_ops.copySsmStateOnlyAsync(self, slot, ring_slot);
    }
    self.dflash_bridge.?.reset();
    self.solo_mtp_req = req.id;
    self.solo_mtp_pos = 0;
    self.solo_mtp_have_h = false;
}

/// Exits exclusive solo-DFlash mode, copying the latest recurrent ring slot back
/// to the active client's dedicated VRAM slot.
pub fn exitSoloDFlash(self: anytype) Error!void {
    const Self = @TypeOf(self.*);
    const id = self.solo_mtp_req orelse return;
    self.solo_mtp_req = null;
    self.solo_mtp_have_h = false;

    const idx = self.findReqIndex(id) orelse return;
    const req = &self.requests.items[idx];
    const slot = req.slot orelse return;
    const ring_slot: u32 = @intCast((req.pos + Self.ssm_slots - 1) % Self.ssm_slots);
    if (slot != ring_slot) {
        try slot_ops.copySsmStateOnlyAsync(self, ring_slot, slot);
    }
    try self.main_gpu.wait();
}

/// Executes one lossless DFlash-2 (`W <= min(8, max_rows)`) speculative step for `req_idx`.
pub fn stepSoloDFlash(self: anytype, req_idx: usize) Error!u32 {
    const Self = @TypeOf(self.*);
    const spec = Self.spec;
    const max_rows = Self.max_rows;
    const ple_dim = Self.ple_dim;
    const vocab_size = Self.vocab_size;

    const req = &self.requests.items[req_idx];
    try enterSoloDFlash(self, req);

    const bridge = &self.dflash_bridge.?;
    const slot = req.slot.?;
    const slot_arr = [_]u32{slot};

    const rem_gen = req.opts.max_tokens - req.stats.completion_tokens;
    const rem_ctx = Self.max_ctx - req.pos - 1;
    const raw_max_k: u32 = @intCast(@min(@as(usize, @min(max_rows, bridge.drafter.config().block_size) - 1), @min(rem_gen - 1, rem_ctx)));
    const max_k: u32 = req.thinking.maxDraftTokens(self.tok.think_end_id, raw_max_k);
    if (max_k == 0) {
        try exitSoloDFlash(self);
        const batch = [_]usize{req_idx};
        try self.stepBatchedDecode(&batch);
        return 1;
    }

    var pass_tokens: [max_rows]u32 = undefined;
    pass_tokens[0] = req.pending_token;
    var actual_k: u32 = 0;

    if (bridge.drafter.contextLen() > 0) {
        var uniforms_buf: [8]f32 = @splat(0.5);
        var dout = bridge.draftBlock(
            &self.main_gpu,
            req.pending_token,
            max_k,
            req.opts.sampling.isGreedy(),
            req.opts.sampling.temperature,
            uniforms_buf[0..max_k],
        ) catch return error.CallbackFailed;
        defer dout.deinit(self.gpa);
        for (0..max_k) |i| {
            pass_tokens[1 + i] = dout.linear_tokens[i];
            actual_k += 1;
            if (self.tok.isStopToken(dout.linear_tokens[i])) break;
        }
    }

    const verify_rows = 1 + actual_k;
    const first_lp = req.pos >> page_shift;
    const last_lp = (req.pos + verify_rows - 1) >> page_shift;
    try self.ensureWritablePages(req, first_lp, last_lp);

    if (comptime spec.has_ple) {
        var local_win: [2 + max_rows]u32 = undefined;
        const pfx = @min(@as(usize, 2), req.pos);
        for (0..pfx) |i| local_win[i] = req.tokens.items[req.pos - pfx + i];
        for (0..verify_rows) |i| local_win[pfx + i] = pass_tokens[i];
        for (0..verify_rows) |i| {
            const pv = try self.ple.gather(self.io, local_win[0 .. pfx + verify_rows], pfx + i);
            @memcpy(self.ple_batch[i * ple_dim ..][0..ple_dim], pv);
        }
    }

    try self.main_gpu.setStepFlagsAsync(0);
    try self.main_gpu.setRopeDeltaAsync(req.rope_delta);
    try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
    try self.main_gpu.setStepAsync(@intCast(req.pos), verify_rows);
    try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(pass_tokens[0..verify_rows]));
    if (comptime spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. verify_rows * ple_dim]));
    if (comptime spec.is_moe) {
        if (self.elastic_pool) |*ep| ep.armHybridIfActive();
    }
    bridge.enqueueMainTapped(&self.main_gpu) catch return error.CallbackFailed;

    var accepted: u32 = 0;
    var emitted: [max_rows]u32 = undefined;
    var emitted_entropy: [max_rows]f32 = @splat(std.math.nan(f32));
    const vocab: @import("decode_policy.zig").VocabView = .{ .slice = self.tok.vocab };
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
            emitted[i] = top;
            const next_t = advanceThinking(sim_thinking, top, self.tok.think_start_id, self.tok.think_end_id);
            const must_mask = req.policy.triggersMtpBoundary(top, sim_thinking, next_t);
            sim_thinking = next_t;
            if (must_mask) break;
            if (top == pass_tokens[i + 1]) {
                accepted += 1;
            } else {
                break;
            }
        }
        if (accepted == actual_k) {
            var bonus = verify_top1[2 * actual_k];
            if (req.policy.blocksTop1(bonus, sim_thinking)) {
                if (!have_host_logits) {
                    try self.main_gpu.readRows("logits", self.logits_batch[0 .. verify_rows * vocab_size]);
                }
                const bonus_logits = self.logits_batch[actual_k * vocab_size ..][0..vocab_size];
                bonus = req.policy.sampleLogits(bonus_logits, req.pos + actual_k, vocab, sim_thinking).token;
            }
            emitted[actual_k] = bonus;
        }
    } else {
        try self.main_gpu.readRows("logits", self.logits_batch[0 .. verify_rows * vocab_size]);
        var i: u32 = 0;
        while (i < actual_k) : (i += 1) {
            const row_logits = self.logits_batch[i * vocab_size ..][0..vocab_size];
            const outcome = req.policy.verifyDraft(pass_tokens[i + 1], row_logits, req.pos + i, vocab, sim_thinking);
            emitted[i] = outcome.token;
            emitted_entropy[i] = outcome.entropy;
            const next_t = advanceThinking(sim_thinking, outcome.token, self.tok.think_start_id, self.tok.think_end_id);
            const must_mask = req.policy.triggersMtpBoundary(outcome.token, sim_thinking, next_t);
            sim_thinking = next_t;
            if (must_mask) break;
            if (outcome.accepted) {
                accepted += 1;
            } else {
                break;
            }
        }
        if (accepted == actual_k) {
            const bonus_logits = self.logits_batch[actual_k * vocab_size ..][0..vocab_size];
            const bonus = req.policy.sampleLogits(bonus_logits, req.pos + actual_k, vocab, sim_thinking);
            emitted[actual_k] = bonus.token;
            emitted_entropy[actual_k] = bonus.entropy;
        }
    }

    const n_emit = 1 + accepted;
    req.stats.mtp_drafted += actual_k;
    req.stats.mtp_accepted += accepted;
    bridge.ingestTaps(n_emit, bridge.drafter.contextLen()) catch return error.CallbackFailed;

    var committed: u32 = 0;
    for (0..n_emit) |i| {
        req.recordEntropy(emitted_entropy[i]);
        req.pos += 1;
        committed += 1;
        try self.commitEmittedToken(req, emitted[i]);
        if (req.status != .decoding) break;
    }

    if (comptime spec.is_moe) {
        if (self.elastic_pool) |*ep| {
            if (!ep.isFullyResident()) {
                try self.main_gpu.readMoeLog(self.moe_log_buf);
                try ep.onDecodeStep(self.moe_log_buf, max_rows, verify_rows, self.main_gpu.stream);
            }
        }
    }
    return committed;
}

fn advanceThinking(in_thinking: bool, tok: u32, start_id: ?u32, end_id: ?u32) bool {
    var next = in_thinking;
    if (start_id) |ts| if (tok == ts) {
        next = true;
    };
    if (end_id) |te| if (tok == te) {
        next = false;
    };
    return next;
}
