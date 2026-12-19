//! DFlash-2 target-model hooks for NemoChonk-Nano-95B-A7B (`#151`).
//!
//! Contract verified from `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` `config.json`:
//! - `target_layer_ids = [0, 10, 19, 29, 39]` (5 post-block `block_readout` taps)
//! - `tap_mode = "block_readout"` (`wide_residual_readout` over 3-stream `d_streams`, `dim = 3072`)
//! - `block_size = 16`, `vocab_size = 262144` (reuses target `lm_head` weights)
//! - Reusable GPU tap buffer layout: `[5, max_verify_rows, dim]` FP32 (`480 KiB`)
//! - Multi-row target verify & GDP `H=3` checkpoint/rollback up to `W = 8` rows
//! - `ema_hit`-adaptive verify width (`W = 4` cold, `W = 6..8` warm)

const std = @import("std");
const loader_mod = @import("loader.zig");
const pool_mod = @import("cpu_mxfp4_pool.zig");

/// Logical decoder block indices tapped for `NemoChonk-Nano-95B-A7B-DFlash2`.
pub const target_layer_ids = [_]u8{ 0, 10, 19, 29, 39 };
/// Number of hidden-state tap layers (`5`).
pub const num_taps: usize = target_layer_ids.len;
/// DFlash-2 draft block size from `config.json` (`16`).
pub const block_size: u32 = 16;
/// Hidden dimension of each tapped readout vector (`3072`).
pub const tap_dim: usize = loader_mod.dim;
/// Vocabulary size shared with target `lm_head` (`262144`).
pub const vocab_size: usize = loader_mod.vocab_size;
/// Maximum verification rows per target `verifyDraftBlock` / `stepBatch` call (`8`).
pub const max_verify_rows: usize = pool_mod.max_batch_tokens;
/// Element stride between consecutive tap layers in `[5, max_verify_rows, dim]`.
pub const tap_slot_elems: usize = max_verify_rows * tap_dim;
/// Byte stride between consecutive tap layers in FP32 `taps_dev`.
pub const tap_slot_bytes: usize = tap_slot_elems * @sizeOf(f32);
/// Total FP32 byte size of the reusable GPU tap buffer (`5 * 8 * 3072 * 4 = 491,520 B`).
pub const total_tap_bytes: usize = num_taps * tap_slot_bytes;

/// Tap readout mode matching `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`.
pub const TapMode = enum {
    /// Post-block 3-stream `wide_residual_readout` (`r0*s0 + r1*s1 + r2*s2`, BF16-rounded).
    block_readout,
};

/// Active tap readout mode for NemoChonk DFlash-2.
pub const tap_mode: TapMode = .block_readout;

/// Number of FP32 elements in one GDP layer's SSM state (`24 * 64 * 128`).
pub const gdp_ssm_layer_elems: usize = 24 * 64 * 128;
/// Number of FP32 elements in one GDP layer's depthwise conv1d state (`16896 * 3`).
pub const gdp_conv_layer_elems: usize = 16896 * 3;

/// Maps a logical NemoChonk decoder block index (`0..39`) to its DFlash-2 tap slot
/// (`0..4`), or `null` when that block is not tapped.
pub fn tapSlotForBlock(block_idx: usize) ?usize {
    inline for (target_layer_ids, 0..) |lid, slot| {
        if (block_idx == lid) return slot;
    }
    return null;
}

/// Returns the byte offset of `(tap_idx, tok)` inside `[5, max_verify_rows, dim]` FP32 `taps_dev`.
pub fn tapOffsetBytes(tap_idx: usize, tok: usize) usize {
    std.debug.assert(tap_idx < num_taps);
    std.debug.assert(tok < max_verify_rows);
    return (tap_idx * max_verify_rows + tok) * tap_dim * @sizeOf(f32);
}

/// Returns the FP32 element offset of `(layer, keep_idx, head)` inside `gdp_ssm_snap`
/// (`[32, max_verify_rows, 24, 64, 128]`), matching `gdpSsmRollbackKernel` & `gdpDeltaFastKernel`.
pub fn gdpSsmSnapOffsetElems(layer: usize, keep_idx: usize, head: usize) usize {
    std.debug.assert(layer < loader_mod.num_gdp_blocks);
    std.debug.assert(keep_idx < max_verify_rows);
    std.debug.assert(head < 24);
    return (layer * max_verify_rows + keep_idx) * gdp_ssm_layer_elems + head * (64 * 128);
}

/// Returns the FP32 element offset of `(layer, keep_idx, ch)` inside `gdp_conv_snap`
/// (`[32, max_verify_rows, 16896, 3]`), matching `gdpConvRollbackKernel` & `gdpConvSiluBatchKernel`.
pub fn gdpConvSnapOffsetElems(layer: usize, keep_idx: usize, ch: usize) usize {
    std.debug.assert(layer < loader_mod.num_gdp_blocks);
    std.debug.assert(keep_idx < max_verify_rows);
    std.debug.assert(ch < 16896);
    return (layer * max_verify_rows + keep_idx) * gdp_conv_layer_elems + ch * 3;
}

/// Returns true when at least one speculative draft token in a `verify_width`-row
/// pass was rejected and GDP states must roll back from snapshot `keep_idx`.
pub fn needsGdpRollback(accepted_drafts: usize, verify_width: usize) bool {
    std.debug.assert(verify_width >= 1 and verify_width <= max_verify_rows);
    std.debug.assert(accepted_drafts < verify_width);
    return accepted_drafts + 1 < verify_width;
}

/// Returns the exact GDP snapshot index (`0..verify_width - 1`) representing state
/// after processing the base token + `accepted_drafts` accepted draft tokens.
pub fn gdpRollbackKeepIdx(accepted_drafts: usize, verify_width: usize) u32 {
    std.debug.assert(verify_width >= 1 and verify_width <= max_verify_rows);
    std.debug.assert(accepted_drafts < verify_width);
    return @intCast(accepted_drafts);
}

/// Policy thresholds for `ema_hit`-adaptive DFlash-2 verify width on hybrid GPU/CPU MoE.
/// Cold expert caches widen CPU/PCIe fan-out linearly with `W`, so we cap `W = 4`
/// when `ema_hit` is cold and ramp up to `W = 6..8` as W-TinyLFU warms up.
pub const AdaptiveVerifyConfig = struct {
    /// Verify width used when the MoE hot-expert cache is cold (`ema_hit < warm_mid_threshold`).
    cold_width: u32 = 4,
    /// Intermediate verify width once `ema_hit >= warm_mid_threshold`.
    mid_width: u32 = 6,
    /// Maximum verify width once `ema_hit >= warm_high_threshold` (`<= max_verify_rows`).
    warm_width: u32 = 8,
    /// Exponential moving average smoothing factor in `(0, 1]`.
    ema_alpha: f32 = 0.2,
    /// Hot-expert hit-rate threshold to expand from `cold_width` (`4`) to `mid_width` (`6`).
    warm_mid_threshold: f32 = 0.70,
    /// Hot-expert hit-rate threshold to expand from `mid_width` (`6`) to `warm_width` (`8`).
    warm_high_threshold: f32 = 0.85,
};

/// Tracks running MoE hot-expert cache hit EMA and selects the target verify width `W in 1..8`.
pub const AdaptiveVerifyState = struct {
    cfg: AdaptiveVerifyConfig = .{},
    ema_hit: f32 = 0.0,
    initialized: bool = false,

    /// Resets the EMA to cold state (e.g. on context reset or domain switch).
    pub fn reset(self: *AdaptiveVerifyState) void {
        self.ema_hit = 0.0;
        self.initialized = false;
    }

    /// Updates `ema_hit` from one verify pass's hot/cold MoE expert counts.
    pub fn update(self: *AdaptiveVerifyState, hot_experts: u32, cold_experts: u32) void {
        const total = @as(u64, hot_experts) + @as(u64, cold_experts);
        if (total == 0) return;
        const instant_hit: f32 = @floatCast(@as(f64, @floatFromInt(hot_experts)) / @as(f64, @floatFromInt(total)));
        if (!self.initialized) {
            self.ema_hit = instant_hit;
            self.initialized = true;
        } else {
            const a = std.math.clamp(self.cfg.ema_alpha, 0.01, 1.0);
            self.ema_hit = a * instant_hit + (1.0 - a) * self.ema_hit;
        }
    }

    /// Returns the desired verify width (`W`) for the current `ema_hit`, clamped to
    /// `[1, min(max_verify_rows, rem_tokens, max_block_rows)]`.
    pub fn selectWidth(self: *const AdaptiveVerifyState, rem_tokens: u32, max_block_rows: u32) u32 {
        const raw: u32 = if (!self.initialized or self.ema_hit < self.cfg.warm_mid_threshold)
            self.cfg.cold_width
        else if (self.ema_hit < self.cfg.warm_high_threshold)
            self.cfg.mid_width
        else
            self.cfg.warm_width;
        const cap = @min(@as(u32, max_verify_rows), @min(rem_tokens, max_block_rows));
        if (cap == 0) return 0;
        return @max(@as(u32, 1), @min(raw, cap));
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "NemoChonk DFlash-2 tap index mapping covers exact [0, 10, 19, 29, 39] contract" {
    try std.testing.expectEqual(@as(usize, 5), num_taps);
    try std.testing.expectEqual(@as(usize, 8), max_verify_rows);
    try std.testing.expectEqual(@as(usize, 5 * 8 * 3072 * 4), total_tap_bytes);

    var mapped_count: usize = 0;
    for (0..loader_mod.num_blocks) |bi| {
        const slot = tapSlotForBlock(bi);
        switch (bi) {
            0 => try std.testing.expectEqual(@as(?usize, 0), slot),
            10 => try std.testing.expectEqual(@as(?usize, 1), slot),
            19 => try std.testing.expectEqual(@as(?usize, 2), slot),
            29 => try std.testing.expectEqual(@as(?usize, 3), slot),
            39 => try std.testing.expectEqual(@as(?usize, 4), slot),
            else => try std.testing.expectEqual(@as(?usize, null), slot),
        }
        if (slot != null) mapped_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), mapped_count);

    // Offsets must be strictly monotonic and stay strictly inside `total_tap_bytes`
    var prev_off: usize = 0;
    for (0..num_taps) |ti| {
        for (0..max_verify_rows) |tok| {
            const off = tapOffsetBytes(ti, tok);
            if (ti > 0 or tok > 0) {
                try std.testing.expectEqual(prev_off + tap_dim * @sizeOf(f32), off);
            }
            try std.testing.expect(off + tap_dim * @sizeOf(f32) <= total_tap_bytes);
            prev_off = off;
        }
    }
}

test "W=8 GDP H=3 checkpoint indexing and exact rollback state restoration" {
    // 1. Verify non-overlapping snapshot offsets across all 32 GDP layers and all 8 slots
    const total_ssm_snap = loader_mod.num_gdp_blocks * max_verify_rows * gdp_ssm_layer_elems;
    const total_conv_snap = loader_mod.num_gdp_blocks * max_verify_rows * gdp_conv_layer_elems;

    for (0..loader_mod.num_gdp_blocks) |l| {
        for (0..max_verify_rows) |k| {
            const ssm_h0 = gdpSsmSnapOffsetElems(l, k, 0);
            const ssm_h23 = gdpSsmSnapOffsetElems(l, k, 23);
            try std.testing.expectEqual(ssm_h0 + 23 * 64 * 128, ssm_h23);
            try std.testing.expect(ssm_h23 + 64 * 128 <= total_ssm_snap);
            if (k + 1 < max_verify_rows) {
                try std.testing.expectEqual(ssm_h0 + gdp_ssm_layer_elems, gdpSsmSnapOffsetElems(l, k + 1, 0));
            }

            const conv_c0 = gdpConvSnapOffsetElems(l, k, 0);
            const conv_last = gdpConvSnapOffsetElems(l, k, 16895);
            try std.testing.expectEqual(conv_c0 + 16895 * 3, conv_last);
            try std.testing.expect(conv_last + 3 <= total_conv_snap);
            if (k + 1 < max_verify_rows) {
                try std.testing.expectEqual(conv_c0 + gdp_conv_layer_elems, gdpConvSnapOffsetElems(l, k + 1, 0));
            }
        }
    }

    // 2. Verify rollback decision + keep_idx across all W in 1..8 and accepted counts 0..W-1
    for (1..max_verify_rows + 1) |w| {
        for (0..w) |acc| {
            const keep = gdpRollbackKeepIdx(acc, w);
            try std.testing.expectEqual(@as(u32, @intCast(acc)), keep);
            const need = needsGdpRollback(acc, w);
            try std.testing.expectEqual(acc + 1 < w, need);
        }
    }

    // 3. Simulate a 1-head GDP H=3 Householder recurrence across W=8 tokens, snapshot each
    //    slot, roll back to acc=4 (5th slot), and verify bit-exact match with running only 5 tokens!
    const head_dim = 4;
    var s_full: [head_dim]f32 = .{ 0.1, -0.2, 0.3, -0.4 };
    var snaps: [max_verify_rows][head_dim]f32 = undefined;
    var inputs: [max_verify_rows][3][head_dim]f32 = undefined;
    var vals: [max_verify_rows][3]f32 = undefined;
    for (0..max_verify_rows) |t| {
        for (0..3) |h| {
            vals[t][h] = 0.05 * @as(f32, @floatFromInt(t * 3 + h + 1));
            for (0..head_dim) |d| {
                inputs[t][h][d] = 0.25 * @as(f32, @floatFromInt(((t + h + d) % 5))) - 0.5;
            }
        }
    }
    const step_h3 = struct {
        fn run(s: *[head_dim]f32, ks: *const [3][head_dim]f32, vs: *const [3]f32) void {
            const alpha: f32 = 0.92;
            const beta: f32 = 0.35;
            for (s) |*v| v.* *= alpha;
            for (0..3) |h| {
                var dot: f32 = 0.0;
                for (0..head_dim) |d| dot += s[d] * ks[h][d];
                const delta = beta * (vs[h] - dot);
                for (0..head_dim) |d| s[d] = @mulAdd(f32, delta, ks[h][d], s[d]);
            }
        }
    }.run;

    for (0..max_verify_rows) |t| {
        step_h3(&s_full, &inputs[t], &vals[t]);
        snaps[t] = s_full;
    }

    // Roll back from W=8 to acc=4 (base + 4 accepted drafts = 5 tokens kept: indices 0..4)
    const acc: usize = 4;
    try std.testing.expect(needsGdpRollback(acc, max_verify_rows));
    const keep_idx = gdpRollbackKeepIdx(acc, max_verify_rows);
    const s_rolled = snaps[keep_idx];

    var s_ref: [head_dim]f32 = .{ 0.1, -0.2, 0.3, -0.4 };
    for (0..acc + 1) |t| step_h3(&s_ref, &inputs[t], &vals[t]);

    for (0..head_dim) |d| {
        try std.testing.expectEqual(@as(u32, @bitCast(s_ref[d])), @as(u32, @bitCast(s_rolled[d])));
    }
}

test "ema_hit-adaptive verify width ramps W=4 cold -> W=6 warming -> W=8 warm and clamps cleanly" {
    var st = AdaptiveVerifyState{};

    // Uninitialized (cold) -> W=4
    try std.testing.expectEqual(@as(u32, 4), st.selectWidth(128, block_size));

    // Cold hit rate (40%) -> stays at W=4
    st.update(40, 60);
    try std.testing.expectApproxEqAbs(@as(f32, 0.40), st.ema_hit, 1e-5);
    try std.testing.expectEqual(@as(u32, 4), st.selectWidth(128, block_size));

    // Warm up into [0.70, 0.85) -> W=6
    st.reset();
    st.update(75, 25);
    try std.testing.expectEqual(@as(u32, 6), st.selectWidth(128, block_size));

    // Continue warming with 95% hot steps -> crosses 0.85 -> W=8
    for (0..6) |_| st.update(95, 5);
    try std.testing.expect(st.ema_hit >= 0.85);
    try std.testing.expectEqual(@as(u32, 8), st.selectWidth(128, block_size));

    // Clamping by remaining tokens or draft block cap
    try std.testing.expectEqual(@as(u32, 5), st.selectWidth(5, block_size));
    try std.testing.expectEqual(@as(u32, 3), st.selectWidth(100, 3));
    try std.testing.expectEqual(@as(u32, 0), st.selectWidth(0, block_size));

    // Sudden domain switch (20% hit rate for several rounds) -> steps back down to W=4!
    for (0..10) |_| st.update(20, 80);
    try std.testing.expect(st.ema_hit < 0.70);
    try std.testing.expectEqual(@as(u32, 4), st.selectWidth(128, block_size));
}
