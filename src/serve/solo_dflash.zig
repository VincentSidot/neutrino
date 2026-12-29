//! Dynamic solo-DFlash-2 (`W <= 8`) speculative decoding fast path for
//! Qwen4-35B-A3B inside `ContinuousScheduler` (`#151`, `#154`, unified on `solo_spec.zig` in `#164`).
//!
//! Zero-PTX-diff: delegates tapped backbone execution, post-layer `hc_mix`
//! strided capture (`[19, 23, 27, 31, 35]`), `Embed` lookup, and `Q6_K`
//! `output.weight` GPU Top-16 to `dflash_hooks.Qwen4DFlashBridge`.

const dflash = @import("dflash");
const solo_spec = @import("solo_spec.zig");
const types = @import("scheduler_types.zig");

const Error = types.Error;
const Request = types.Request;

/// Transitions the scheduler into exclusive solo-DFlash mode for `req`, syncing
/// its recurrent state into the multi-row ring slot and resetting DFlash-2 KV.
pub fn enterSoloDFlash(self: anytype, req: *Request) Error!void {
    if (self.solo_mtp_req == req.id) return;
    if (self.solo_mtp_req != null) try exitSoloDFlash(self);

    try solo_spec.syncRingOnEnter(self, req);
    self.dflash_bridge.?.reset();
    self.solo_mtp_req = req.id;
    self.solo_mtp_pos = 0;
    self.solo_mtp_have_h = false;
}

/// Exits exclusive solo-DFlash mode, copying the latest recurrent ring slot back
/// to the active client's dedicated VRAM slot.
pub fn exitSoloDFlash(self: anytype) Error!void {
    const id = self.solo_mtp_req orelse return;
    self.solo_mtp_req = null;
    self.solo_mtp_have_h = false;
    try solo_spec.syncRingOnExit(self, id);
}

/// Executes one lossless DFlash-2 (`W <= min(8, max_rows)`) speculative step for `req_idx`.
pub fn stepSoloDFlash(self: anytype, req_idx: usize) Error!u32 {
    const Self = @TypeOf(self.*);
    const max_rows = Self.max_rows;

    const req = &self.requests.items[req_idx];
    try enterSoloDFlash(self, req);

    const bridge = &self.dflash_bridge.?;
    const slot = req.slot.?;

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
    var draft_dists: [max_rows]dflash.DraftDist = undefined;
    var actual_k: u32 = 0;
    const is_greedy = req.opts.sampling.isGreedy();

    if (bridge.drafter.contextLen() > 0) {
        var uniforms_buf: [16]f32 = @splat(0.5);
        const uniforms = uniforms_buf[0..@min(max_k, 16)];
        if (!is_greedy) {
            dflash.sampling.fillDeterministicUniforms(req.opts.sampling.seed, @intCast(req.pos), uniforms);
        }
        var dout = bridge.draftBlock(
            &self.main_gpu,
            req.pending_token,
            max_k,
            is_greedy,
            req.opts.sampling.temperature,
            uniforms,
        ) catch return error.CallbackFailed;
        defer dout.deinit(self.gpa);
        const top_k: usize = bridge.drafter.config().selector_top_k;
        for (0..max_k) |i| {
            pass_tokens[1 + i] = dout.linear_tokens[i];
            if (!is_greedy) {
                draft_dists[i] = dflash.sampling.buildDraftDist(&dout, i, top_k);
            }
            actual_k += 1;
            if (self.tok.isStopToken(dout.linear_tokens[i])) break;
        }
        if (req.policy.needsHostLogits(req.thinking.in_thinking)) {
            actual_k = solo_spec.trimDraftsForPolicy(
                self,
                req,
                pass_tokens[1..],
                if (!is_greedy) draft_dists[0..] else null,
                actual_k,
                max_k,
            );
        }
    } else if (req.policy.needsHostLogits(req.thinking.in_thinking)) {
        actual_k = solo_spec.encodeForcedTokens(self, req, req.thinking.in_thinking, pass_tokens[1 .. 1 + max_k]);
        if (!is_greedy) {
            for (0..actual_k) |i| {
                draft_dists[i] = dflash.sampling.buildDraftDistFromSlices(pass_tokens[1 + i], &.{}, &.{});
            }
        }
    }

    const verify_rows = 1 + actual_k;
    try solo_spec.prepareVerifyInputs(self, req, slot, &pass_tokens, verify_rows);
    bridge.enqueueMainTapped(&self.main_gpu) catch return error.CallbackFailed;

    const dists_opt: ?[]const dflash.DraftDist = if (!is_greedy and actual_k > 0) draft_dists[0..actual_k] else null;
    const vr = try solo_spec.verifyDraftRows(self, req, &pass_tokens, actual_k, dists_opt);
    const n_emit = 1 + vr.accepted;
    req.stats.mtp_drafted += actual_k;
    req.stats.mtp_accepted += vr.accepted;
    bridge.ingestTaps(n_emit, bridge.drafter.contextLen()) catch return error.CallbackFailed;

    const committed = try solo_spec.commitVerifiedTokens(self, req, &vr.emitted, &vr.emitted_entropy, n_emit);
    try solo_spec.notifyElasticStep(self, verify_rows);
    return committed;
}
