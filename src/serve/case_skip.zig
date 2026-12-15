//! CASE: Contribution-Aware Expert Skipping for Qwen4 Sparse MoE (`#94`, arXiv:2612.18209).
//!
//! Fixed top-K MoE routing over-activates experts whose router probabilities reflect
//! load-balancing rather than actual output contribution. CASE estimates each expert's
//! relative marginal contribution `r_i = (w_i * s_{l,e}) / sum_j (w_j * s_{l,e_j})`
//! (using either pure router softmax weights `s = 1` or calibrated per-expert L2 weight
//! scales `s_{l,e}`) and skips negligible experts while guaranteeing at least `min_kept`
//! active experts per token and optional weight renormalization (`sum(w_kept) == 1.0`).
//!
//! High-leverage `neutrino` Elastic VRAM mode (`.cold_pcie_only`):
//! - Hot VRAM experts are NEVER skipped.
//! - Cold Zero-Copy PCIe Gen3 experts (`~134 us` stall per miss) are skipped whenever
//!   their marginal contribution falls below `min_contrib_ratio` and `min_kept` is met.
//!
//! Strictly opt-in: `.disabled` is the default and encodes an all-zero control block
//! (`moe_probs` row 0) so the GPU kernel executes its exact unmodified baseline path.

const std = @import("std");
const quant = @import("quant");

/// Magic tag in word 0 of the `moe_probs` row-0 device control block (`0xCA5E_xxxx`).
pub const control_magic: u32 = 0xca5e_0000;
/// Number of `u32` words in the `moe_probs` row-0 CASE control block (32 bytes).
pub const control_words: usize = 8;
/// Sentinel expert ID written to `moe_topk` / `smem_topk` for skipped picks.
pub const skip_sentinel: u32 = 0xffff_ffff;
/// High bit OR'd into `moe_log` entries when a routed expert is skipped by CASE.
pub const moe_log_skip_bit: u32 = 0x8000_0000;

/// Expert skipping mode for CASE (`#94`).
pub const CaseMode = enum(u2) {
    /// Disabled (default): exact top-K routing, bit-identical to baseline.
    disabled = 0,
    /// Elastic MoE mode: skip only cold PCIe experts below contribution threshold;
    /// hot VRAM experts are never skipped.
    cold_pcie_only = 1,
    /// General mode: skip any expert (hot or cold) below contribution threshold
    /// (for 100 % VRAM skip-budget evaluation).
    always = 2,

    /// Parses a CASE mode string (`disabled`, `cold_pcie_only`, `always`).
    pub fn parse(s: []const u8) ?CaseMode {
        if (std.mem.eql(u8, s, "disabled")) return .disabled;
        if (std.mem.eql(u8, s, "cold_pcie_only")) return .cold_pcie_only;
        if (std.mem.eql(u8, s, "always")) return .always;
        return null;
    }

    /// Canonical string name of this mode.
    pub fn asStr(self: CaseMode) []const u8 {
        return @tagName(self);
    }
};

/// Runtime configuration for Contribution-Aware Expert Skipping (`#94`).
pub const CaseConfig = struct {
    /// Skipping mode (`.disabled` by default).
    mode: CaseMode = .disabled,
    /// Relative marginal contribution threshold `r_i = c_i / sum_j c_j` in `[0, 1]`.
    /// Experts with `r_i < min_contrib_ratio` are eligible to be skipped.
    /// Typical range: `0.02..0.15` (uniform 8-expert baseline is `0.125`).
    min_contrib_ratio: f32 = 0.08,
    /// Minimum number of experts guaranteed kept per token (`1..8`, default `5`).
    min_kept: u8 = 5,
    /// Rescale kept experts' router weights so `sum(w_kept) == 1.0`.
    renormalize: bool = true,
    /// Multiply router probabilities by calibrated per-expert L2 weight-norm scales
    /// (`s_{l,e}`) before computing relative contribution `r_i`.
    use_weight_scales: bool = false,

    /// Preset for skipping negligible cold PCIe experts at 50-75 % Elastic VRAM.
    pub const cold_pcie_default: CaseConfig = .{
        .mode = .cold_pcie_only,
        .min_contrib_ratio = 0.08,
        .min_kept = 5,
        .renormalize = true,
        .use_weight_scales = false,
    };

    /// Preset targeting ~10 % expert skipping at 100 % VRAM.
    pub const budget_10pct: CaseConfig = .{
        .mode = .always,
        .min_contrib_ratio = 0.04,
        .min_kept = 6,
        .renormalize = true,
        .use_weight_scales = false,
    };

    /// Preset targeting ~25 % expert skipping at 100 % VRAM.
    pub const budget_25pct: CaseConfig = .{
        .mode = .always,
        .min_contrib_ratio = 0.075,
        .min_kept = 5,
        .renormalize = true,
        .use_weight_scales = false,
    };

    /// Preset targeting ~40 % expert skipping at 100 % VRAM.
    pub const budget_40pct: CaseConfig = .{
        .mode = .always,
        .min_contrib_ratio = 0.11,
        .min_kept = 4,
        .renormalize = true,
        .use_weight_scales = false,
    };

    /// True when CASE skipping is active (`mode != .disabled` and `min_contrib_ratio > 0`).
    pub inline fn isEnabled(self: CaseConfig) bool {
        return self.mode != .disabled and self.min_contrib_ratio > 0.0;
    }

    /// Returns `min_kept` clamped to `[1, top_k]`.
    pub inline fn clampedMinKept(self: CaseConfig, comptime top_k: usize) u8 {
        const k: u8 = @intCast(top_k);
        return @max(@as(u8, 1), @min(self.min_kept, k));
    }

    /// Encodes this configuration into the 8-word device control block written at
    /// row 0 of the `moe_probs` register. When disabled, returns all zeros so the
    /// GPU kernel short-circuits with a single word check.
    pub fn encodeControlBlock(
        self: CaseConfig,
        host_base: u64,
        host_end: u64,
        scales_dev: u64,
    ) [control_words]u32 {
        if (!self.isEnabled()) return @splat(0);
        const mk: u32 = self.clampedMinKept(8);
        const use_sc: u32 = @intFromBool(self.use_weight_scales and scales_dev != 0);
        const renorm: u32 = @intFromBool(self.renormalize);
        const hdr: u32 = control_magic |
            @as(u32, @backingInt(self.mode)) |
            (renorm << 2) |
            (mk << 4) |
            (use_sc << 8);
        return .{
            hdr,
            @bitCast(self.min_contrib_ratio),
            @truncate(host_base),
            @truncate(host_base >> 32),
            @truncate(host_end),
            @truncate(host_end >> 32),
            @truncate(scales_dev),
            @truncate(scales_dev >> 32),
        };
    }
};

/// Decoded view of the 8-word GPU control block (for CPU twin and unit tests).
pub const DecodedControl = struct {
    mode: CaseMode,
    renormalize: bool,
    min_kept: u8,
    use_scales: bool,
    min_contrib_ratio: f32,
    host_base: u64,
    host_end: u64,
    scales_dev: u64,

    /// Decodes an 8-word control block; returns `null` when disabled or untagged.
    pub fn decode(words: *const [control_words]u32) ?DecodedControl {
        const hdr = words[0];
        if ((hdr & 0xffff_0000) != control_magic) return null;
        const raw_mode: u2 = @truncate(hdr & 0x3);
        const mode: CaseMode = switch (raw_mode) {
            0 => return null,
            1 => .cold_pcie_only,
            2 => .always,
            3 => return null,
        };
        const mk: u8 = @intCast((hdr >> 4) & 0xf);
        return .{
            .mode = mode,
            .renormalize = (hdr & 4) != 0,
            .min_kept = @max(@as(u8, 1), @min(mk, @as(u8, 8))),
            .use_scales = (hdr & 0x100) != 0,
            .min_contrib_ratio = @bitCast(words[1]),
            .host_base = @as(u64, words[2]) | (@as(u64, words[3]) << 32),
            .host_end = @as(u64, words[4]) | (@as(u64, words[5]) << 32),
            .scales_dev = @as(u64, words[6]) | (@as(u64, words[7]) << 32),
        };
    }
};

/// Cumulative CASE skipping telemetry tracked from `moe_log` on the host.
pub const CaseStats = struct {
    /// Total routed expert slots observed (`layers * tokens * top_k`).
    total_routed: u64 = 0,
    /// Total expert slots skipped by CASE (`cold_skipped + hot_skipped`).
    total_skipped: u64 = 0,
    /// Cold PCIe expert slots skipped (Zero-Copy stalls eliminated).
    cold_skipped: u64 = 0,
    /// Hot VRAM expert slots skipped (only non-zero in `.always` mode).
    hot_skipped: u64 = 0,

    /// Fraction of routed expert slots skipped (`0.0 .. 1.0`).
    pub fn skipRate(self: CaseStats) f64 {
        if (self.total_routed == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_skipped)) / @as(f64, @floatFromInt(self.total_routed));
    }

    /// Fraction of skipped slots that were cold PCIe misses (`0.0 .. 1.0`).
    pub fn coldSkipShare(self: CaseStats) f64 {
        if (self.total_skipped == 0) return 0.0;
        return @as(f64, @floatFromInt(self.cold_skipped)) / @as(f64, @floatFromInt(self.total_skipped));
    }

    /// Resets all counters to zero.
    pub fn reset(self: *CaseStats) void {
        self.* = .{};
    }
};

/// Per-token CASE skip decision for `top_k` routed experts.
pub fn Decision(comptime top_k: usize) type {
    return struct {
        /// Output expert IDs (`skip_sentinel` for skipped slots).
        out_ids: [top_k]u32,
        /// Output router weights (`0.0` for skipped slots; optionally renormalized).
        out_weights: [top_k]f32,
        /// Bit `i` is 1 iff pick `i` was skipped.
        skip_mask: u32,
        /// Number of experts kept (`>= min_kept`).
        kept_count: u8,
        /// Number of experts skipped (`top_k - kept_count`).
        skipped_count: u8,
    };
}

/// Evaluates CASE expert skipping for a single token's top-K routed experts.
/// Zero heap allocations; exact mathematical mirror of the GPU warp algorithm in
/// `src/blocks/qwen4/moe.zig`:
/// 1. Compute contribution `c_i = w_i * scale_i` and relative ratio `r_i = c_i / sum(c)`.
/// 2. Mark expert `i` as skippable candidate iff `(mode == .always or is_cold[i])`
///    and `r_i < min_contrib_ratio`; all others are mandatory-keep.
/// 3. If `n_mandatory < min_kept`, rescue the `min_kept - n_mandatory` highest-contribution
///    candidates so `kept_count >= min_kept` always holds.
/// 4. Optionally renormalize kept weights so `sum(w_kept) == 1.0`.
pub fn evaluateToken(
    comptime top_k: usize,
    cfg: CaseConfig,
    expert_ids: *const [top_k]u32,
    weights: *const [top_k]f32,
    is_cold: *const [top_k]bool,
    expert_scales: ?*const [top_k]f32,
) Decision(top_k) {
    comptime std.debug.assert(top_k >= 1 and top_k <= 32);

    if (!cfg.isEnabled()) {
        return .{
            .out_ids = expert_ids.*,
            .out_weights = weights.*,
            .skip_mask = 0,
            .kept_count = @intCast(top_k),
            .skipped_count = 0,
        };
    }

    const min_kept = cfg.clampedMinKept(top_k);

    var contrib: [top_k]f32 = undefined;
    var total_contrib: f32 = 0.0;
    for (0..top_k) |i| {
        const sc: f32 = if (cfg.use_weight_scales and expert_scales != null)
            expert_scales.?[i]
        else
            1.0;
        contrib[i] = weights[i] * sc;
        total_contrib += contrib[i];
    }

    const inv_total: f32 = if (total_contrib > 0.0) 1.0 / total_contrib else 0.0;
    var is_cand: [top_k]bool = @splat(false);
    var n_mandatory: u8 = 0;
    for (0..top_k) |i| {
        const ratio = contrib[i] * inv_total;
        const eligible_res = (cfg.mode == .always) or is_cold[i];
        if (eligible_res and ratio < cfg.min_contrib_ratio) {
            is_cand[i] = true;
        } else {
            n_mandatory += 1;
        }
    }

    const need_extra: u8 = if (n_mandatory < min_kept) min_kept - n_mandatory else 0;

    var out_ids: [top_k]u32 = undefined;
    var out_weights: [top_k]f32 = undefined;
    var skip_mask: u32 = 0;
    var kept_count: u8 = 0;
    var sum_kept: f32 = 0.0;

    for (0..top_k) |i| {
        var do_skip = false;
        if (is_cand[i]) {
            var cand_rank: u8 = 0;
            for (0..top_k) |j| {
                if (!is_cand[j]) continue;
                if (contrib[j] > contrib[i] or (contrib[j] == contrib[i] and j < i)) {
                    cand_rank += 1;
                }
            }
            if (cand_rank >= need_extra) {
                do_skip = true;
            }
        }
        if (do_skip) {
            out_ids[i] = skip_sentinel;
            out_weights[i] = 0.0;
            skip_mask |= (@as(u32, 1) << @intCast(i));
        } else {
            out_ids[i] = expert_ids[i];
            out_weights[i] = weights[i];
            sum_kept += weights[i];
            kept_count += 1;
        }
    }

    if (cfg.renormalize and sum_kept > 0.0) {
        const inv_kept = 1.0 / sum_kept;
        for (0..top_k) |i| {
            out_weights[i] *= inv_kept;
        }
    }

    return .{
        .out_ids = out_ids,
        .out_weights = out_weights,
        .skip_mask = skip_mask,
        .kept_count = kept_count,
        .skipped_count = @as(u8, @intCast(top_k)) - kept_count,
    };
}

/// Computes an RMS output-scale proxy for one expert's repacked SoA `Q4_K`
/// `ffn_down_exps` matrix (`out_rows` rows of `in_elems` elements, `in_elems % 256 == 0`).
/// Samples every `row_step` row (`>= 1`) and decodes all 8 sub-block `(scale, min)` pairs
/// per 256-element super-block. Zero heap allocations.
pub fn calibrateDownScaleQ4K(
    down_bytes: []const u8,
    out_rows: usize,
    in_elems: usize,
    row_step: usize,
) f32 {
    const blocks_per_row = in_elems / 256;
    const row_bytes = blocks_per_row * 144;
    if (blocks_per_row == 0 or out_rows == 0 or down_bytes.len < out_rows * row_bytes) return 1.0;
    const step = @max(@as(usize, 1), row_step);

    var sum_sq: f64 = 0.0;
    var count: u64 = 0;
    var row: usize = 0;
    while (row < out_rows) : (row += step) {
        const row_off = row * row_bytes;
        const hdr_base = row_off + 128 * blocks_per_row;
        for (0..blocks_per_row) |blk| {
            const h_off = hdr_base + blk * 16;
            const hdr = @Vector(4, u32){
                std.mem.readInt(u32, down_bytes[h_off + 0 ..][0..4], .little),
                std.mem.readInt(u32, down_bytes[h_off + 4 ..][0..4], .little),
                std.mem.readInt(u32, down_bytes[h_off + 8 ..][0..4], .little),
                std.mem.readInt(u32, down_bytes[h_off + 12 ..][0..4], .little),
            };
            for (0..8) |sub32| {
                const sm = quant.k_quants.decodeHeaderK4(hdr, @intCast(sub32));
                const s64: f64 = sm.scale;
                const m64: f64 = sm.min;
                // Expected squared magnitude proxy for uniform q in [0..15]:
                // E[(s*q - m)^2] approx (7.5*s - m)^2 + 21.25*s^2.
                const mean = 7.5 * s64 - m64;
                const sq = mean * mean + 21.25 * s64 * s64;
                if (std.math.isFinite(sq)) {
                    sum_sq += sq;
                    count += 1;
                }
            }
        }
    }
    if (count == 0 or sum_sq <= 0.0) return 1.0;
    return @floatCast(@sqrt(sum_sq / @as(f64, @floatFromInt(count))));
}

/// Normalizes a layer's expert scale vector in place so its arithmetic mean is `1.0`,
/// clamping individual scales to `[0.25, 4.0]` to prevent degenerate outliers.
pub fn normalizeLayerScales(scales: []f32) void {
    if (scales.len == 0) return;
    var sum: f64 = 0.0;
    var valid: u64 = 0;
    for (scales) |v| {
        if (std.math.isFinite(v) and v > 0.0) {
            sum += v;
            valid += 1;
        }
    }
    if (valid == 0 or sum <= 0.0) {
        @memset(scales, 1.0);
        return;
    }
    const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(valid)));
    const inv_mean = 1.0 / mean;
    for (scales) |*s| {
        const raw = if (std.math.isFinite(s.*) and s.* > 0.0) s.* * inv_mean else 1.0;
        s.* = @max(@as(f32, 0.25), @min(raw, @as(f32, 4.0)));
    }
}

// ---- CPU Unit Tests ---------------------------------------------------------

test "CASE disabled mode is an exact bit-identical no-op" {
    const ids = [8]u32{ 12, 45, 7, 199, 3, 88, 250, 1 };
    const weights = [8]f32{ 0.40, 0.25, 0.15, 0.08, 0.05, 0.03, 0.02, 0.02 };
    const all_cold = [8]bool{ true, true, true, true, true, true, true, true };

    const cfg: CaseConfig = .{};
    try std.testing.expect(!cfg.isEnabled());
    try std.testing.expectEqual(CaseMode.disabled, CaseMode.parse("disabled").?);
    try std.testing.expectEqual(CaseMode.cold_pcie_only, CaseMode.parse("cold_pcie_only").?);
    try std.testing.expectEqual(CaseMode.always, CaseMode.parse("always").?);
    try std.testing.expect(CaseMode.parse("bogus") == null);

    const dec = evaluateToken(8, cfg, &ids, &weights, &all_cold, null);
    try std.testing.expectEqual(@as(u8, 8), dec.kept_count);
    try std.testing.expectEqual(@as(u8, 0), dec.skipped_count);
    try std.testing.expectEqual(@as(u32, 0), dec.skip_mask);
    try std.testing.expectEqualSlices(u32, &ids, &dec.out_ids);
    for (0..8) |i| {
        try std.testing.expectEqual(@as(u32, @bitCast(weights[i])), @as(u32, @bitCast(dec.out_weights[i])));
    }

    // Control block encodes to all zeros when disabled.
    const ctrl = cfg.encodeControlBlock(0x1000, 0x2000, 0x3000);
    for (ctrl) |w| try std.testing.expectEqual(@as(u32, 0), w);
    try std.testing.expect(DecodedControl.decode(&ctrl) == null);
}

test "CASE cold_pcie_only skips only low-contribution cold experts, never hot, respects min_kept" {
    const ids = [8]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    const weights = [8]f32{ 0.35, 0.20, 0.15, 0.08, 0.07, 0.06, 0.05, 0.04 };
    // Picks 0,1,3,6 are hot VRAM; picks 2,4,5,7 are cold PCIe.
    // Pick 2 is cold but high contribution (0.15 >= 0.10) -> must keep!
    // Pick 6 is hot and low contribution (0.05 < 0.10) -> must NEVER skip!
    const is_cold = [8]bool{ false, false, true, false, true, true, false, true };

    const cfg: CaseConfig = .{
        .mode = .cold_pcie_only,
        .min_contrib_ratio = 0.10,
        .min_kept = 5,
        .renormalize = true,
    };
    const dec = evaluateToken(8, cfg, &ids, &weights, &is_cold, null);

    // Mandatory keep: picks 0,1,2,3,6 (5 experts). Cold candidates skipped: picks 4,5,7.
    try std.testing.expectEqual(@as(u8, 5), dec.kept_count);
    try std.testing.expectEqual(@as(u8, 3), dec.skipped_count);
    try std.testing.expectEqual(@as(u32, (1 << 4) | (1 << 5) | (1 << 7)), dec.skip_mask);
    for ([_]usize{ 0, 1, 2, 3, 6 }) |kept| {
        try std.testing.expectEqual(ids[kept], dec.out_ids[kept]);
        try std.testing.expect(dec.out_weights[kept] > 0.0);
    }
    for ([_]usize{ 4, 5, 7 }) |skipped| {
        try std.testing.expectEqual(skip_sentinel, dec.out_ids[skipped]);
        try std.testing.expectEqual(@as(f32, 0.0), dec.out_weights[skipped]);
    }
    // Renormalized kept weights sum to 1.0.
    var sum: f32 = 0.0;
    for (dec.out_weights) |w| sum += w;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-6);

    // All-cold worst case: 6 cold candidates below 0.15, min_kept = 5 -> rescues picks 3 & 4.
    const all_cold = [8]bool{ true, true, true, true, true, true, true, true };
    const cfg_rescue: CaseConfig = .{
        .mode = .cold_pcie_only,
        .min_contrib_ratio = 0.15,
        .min_kept = 5,
        .renormalize = true,
    };
    const dec2 = evaluateToken(8, cfg_rescue, &ids, &weights, &all_cold, null);
    try std.testing.expectEqual(@as(u8, 5), dec2.kept_count);
    try std.testing.expectEqual(@as(u8, 3), dec2.skipped_count);
    try std.testing.expectEqual(@as(u32, (1 << 5) | (1 << 6) | (1 << 7)), dec2.skip_mask);

    // All-hot case: 0 skips even with huge threshold 0.99!
    const all_hot = [8]bool{ false, false, false, false, false, false, false, false };
    const cfg_hot: CaseConfig = .{
        .mode = .cold_pcie_only,
        .min_contrib_ratio = 0.99,
        .min_kept = 1,
        .renormalize = true,
    };
    const dec3 = evaluateToken(8, cfg_hot, &ids, &weights, &all_hot, null);
    try std.testing.expectEqual(@as(u8, 8), dec3.kept_count);
    try std.testing.expectEqual(@as(u8, 0), dec3.skipped_count);
}

test "CASE always mode respects skip budgets, min_kept, and optional renormalization" {
    const ids = [8]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const weights = [8]f32{ 0.40, 0.25, 0.13, 0.08, 0.06, 0.04, 0.02, 0.02 };
    const all_hot = [8]bool{ false, false, false, false, false, false, false, false };

    // Target 50% skip (keep top 4) with renormalization.
    const cfg_renorm: CaseConfig = .{
        .mode = .always,
        .min_contrib_ratio = 0.12,
        .min_kept = 4,
        .renormalize = true,
    };
    const dec_r = evaluateToken(8, cfg_renorm, &ids, &weights, &all_hot, null);
    try std.testing.expectEqual(@as(u8, 4), dec_r.kept_count);
    try std.testing.expectEqual(@as(u32, (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7)), dec_r.skip_mask);
    var sum_r: f32 = 0.0;
    for (dec_r.out_weights) |w| sum_r += w;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_r, 1e-6);

    // Same without renormalization preserves raw kept weights exactly.
    var cfg_raw = cfg_renorm;
    cfg_raw.renormalize = false;
    const dec_raw = evaluateToken(8, cfg_raw, &ids, &weights, &all_hot, null);
    for (0..4) |i| try std.testing.expectApproxEqAbs(weights[i], dec_raw.out_weights[i], 1e-7);
    for (4..8) |i| try std.testing.expectEqual(@as(f32, 0.0), dec_raw.out_weights[i]);
}

test "CASE calibrated L2 weight scales re-rank contribution and control block round-trips" {
    const ids = [8]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    // Pick 4 has slightly lower router weight (0.07) than pick 3 (0.08),
    // but 3x larger calibrated output weight norm -> must be kept ahead of pick 3!
    const weights = [8]f32{ 0.35, 0.22, 0.14, 0.08, 0.07, 0.06, 0.05, 0.03 };
    const scales = [8]f32{ 1.0, 1.0, 1.0, 0.4, 3.0, 0.5, 0.5, 0.5 };
    const all_cold = [8]bool{ true, true, true, true, true, true, true, true };

    const cfg: CaseConfig = .{
        .mode = .always,
        .min_contrib_ratio = 0.12,
        .min_kept = 4,
        .renormalize = true,
        .use_weight_scales = true,
    };
    const dec = evaluateToken(8, cfg, &ids, &weights, &all_cold, &scales);
    try std.testing.expectEqual(@as(u8, 4), dec.kept_count);
    // Pick 4 (contrib = 0.21) is kept; pick 3 (contrib = 0.032) is skipped!
    try std.testing.expectEqual(@as(u32, 4), dec.out_ids[4]);
    try std.testing.expectEqual(skip_sentinel, dec.out_ids[3]);
    var sum: f32 = 0.0;
    for (dec.out_weights) |w| sum += w;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-6);

    // Control block round-trip.
    const ctrl = cfg.encodeControlBlock(0x0000_7f00_1234_0000, 0x0000_7f04_1234_0000, 0x0000_0007_aabb_cc00);
    const decoded = DecodedControl.decode(&ctrl).?;
    try std.testing.expectEqual(CaseMode.always, decoded.mode);
    try std.testing.expect(decoded.renormalize);
    try std.testing.expectEqual(@as(u8, 4), decoded.min_kept);
    try std.testing.expect(decoded.use_scales);
    try std.testing.expectApproxEqAbs(@as(f32, 0.12), decoded.min_contrib_ratio, 1e-7);
    try std.testing.expectEqual(@as(u64, 0x0000_7f00_1234_0000), decoded.host_base);
    try std.testing.expectEqual(@as(u64, 0x0000_7f04_1234_0000), decoded.host_end);
    try std.testing.expectEqual(@as(u64, 0x0000_0007_aabb_cc00), decoded.scales_dev);
}

test "CASE Q4_K down-weight scale calibration and zero-allocation inner loop" {
    // Build 2 synthetic repacked SoA Q4_K expert matrices (4 rows x 512 elems = 2 blocks/row = 288 B/row).
    var exp_small: [4 * 288]u8 = @splat(0);
    var exp_large: [4 * 288]u8 = @splat(0);
    const d_small: u16 = @bitCast(@as(f16, 0.25));
    const d_large: u16 = @bitCast(@as(f16, 1.0));
    for (0..4) |r| {
        const hdr_off = r * 288 + 256;
        for (0..2) |b| {
            const off = hdr_off + b * 16;
            std.mem.writeInt(u32, exp_small[off + 0 ..][0..4], @as(u32, d_small), .little);
            std.mem.writeInt(u32, exp_small[off + 4 ..][0..4], 0x1010_1010, .little);
            std.mem.writeInt(u32, exp_large[off + 0 ..][0..4], @as(u32, d_large), .little);
            std.mem.writeInt(u32, exp_large[off + 4 ..][0..4], 0x1010_1010, .little);
        }
    }
    const s0 = calibrateDownScaleQ4K(&exp_small, 4, 512, 1);
    const s1 = calibrateDownScaleQ4K(&exp_large, 4, 512, 1);
    try std.testing.expect(s1 > 3.5 * s0 and s1 < 4.5 * s0);

    var layer_scales = [2]f32{ s0, s1 };
    normalizeLayerScales(&layer_scales);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), (layer_scales[0] + layer_scales[1]) * 0.5, 1e-5);

    // Zero steady-state heap allocations in the inner CASE routing/skip loop
    // (none of `evaluateToken` / `encodeControlBlock` / `DecodedControl.decode` take an allocator).
    const ids = [8]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const weights = [8]f32{ 0.30, 0.22, 0.16, 0.10, 0.08, 0.06, 0.05, 0.03 };
    const is_cold = [8]bool{ false, true, false, true, true, false, true, true };
    var stats: CaseStats = .{};
    for (0..10_000) |_| {
        const d = evaluateToken(8, CaseConfig.cold_pcie_default, &ids, &weights, &is_cold, null);
        stats.total_routed += 8;
        stats.total_skipped += d.skipped_count;
        stats.cold_skipped += d.skipped_count;
    }
    try std.testing.expectEqual(@as(u64, 80_000), stats.total_routed);
    try std.testing.expectEqual(@as(u64, 20_000), stats.total_skipped);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), stats.skipRate(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), stats.coldSkipShare(), 1e-9);
}
