//! Training-free DiCache shallow-layer online probe adaptive caching for Flow-Matching DiTs (`#96`, arXiv:2508.17356).
//!
//! Static step-skipping schedules degrade on prompts or multi-reference edits whose
//! denoising trajectories shift unevenly across timesteps. DiCache runs the first
//! `probe_layers` (1–2) shallow DiT blocks (~3–6% of total DiT compute) at each step,
//! copies a compact spatially distributed probe sketch (`<= 64 KiB`, `< 50 us` PCIe DtoH),
//! and measures cumulative relative L1 feature drift online:
//!
//!     delta_step = ||h_probe(t) - h_probe(t - 1)||_1 / (||h_probe(t - 1)||_1 + eps)
//!     accum_drift += delta_step
//!
//! When `accum_drift < rel_l1_thresh` (outside warmup/tail steps and within
//! `max_consecutive_skips`), all remaining deep blocks and the final projection are
//! skipped. Cached full velocity outputs (`1–2 MiB` host RAM, **`0 MiB` extra GPU VRAM**)
//! are emitted directly or gently aligned along the historical trajectory using the
//! online probe-drift progress ratio:
//!
//!     gamma = clamp(||h_probe(t) - h_probe(t_last)||_1 / (||h_probe(t_last) - h_probe(t_prev)||_1 + eps), 0, 1)
//!     v_hat(t) = v(t_last) + gamma * (v(t_last) - v(t_prev))

const std = @import("std");
const cuda = @import("cuda");
const Allocator = std.mem.Allocator;

/// Hard cap on shallow probe sketch length (`16,384` f32 = `64 KiB`, `< 50 us` PCIe Gen3 DtoH).
pub const max_probe_floats: usize = 16_384;

/// Maximum spatially distributed image tokens sampled for the online shallow probe.
pub const max_probe_rows: u32 = 4;

/// Upper bound on dynamic probe-ratio trajectory extrapolation (`gamma` in `[0, 1]`).
pub const max_extrap_gamma: f32 = 1.0;

/// Minimum active step count below which DiCache stays disabled to protect distilled/short schedules (`#187`).
pub const min_safe_steps: u32 = 10;

/// Opt-in DiCache online shallow-probe caching configuration (`.disabled` by default -> bit-exact).
pub const Config = struct {
    /// Enable DiCache online probe skipping (`false` = 100% exact baseline, 0 allocations).
    enabled: bool = false,
    /// Number of shallow DiT blocks (`1` or `2`) executed as the online drift probe.
    probe_layers: u32 = 1,
    /// Cumulative relative L1 shallow-probe drift threshold below which deep layers are skipped.
    rel_l1_thresh: f32 = 0.08,
    /// Number of initial exact full-compute denoising steps before skipping is allowed.
    warmup_steps: u32 = 3,
    /// Number of trailing denoising steps forced exact to preserve crisp high-frequency detail.
    exact_tail_steps: u32 = 1,
    /// Maximum consecutive deep-layer skips permitted before forcing a full refresh step.
    max_consecutive_skips: u32 = 2,
    /// Align skipped velocity outputs with bounded probe-drift ratio `gamma` (`false` = pure reuse).
    use_dynamic_extrap: bool = true,

    /// Disabled (100% bit-exact sampling, zero extra allocations, `0 MiB` VRAM).
    pub const disabled: Config = .{};

    /// Balanced opt-in preset (1-layer online probe, `warmup=4`, calibrated `0.12` L1 drift threshold).
    pub const balanced: Config = .{
        .enabled = true,
        .probe_layers = 1,
        .rel_l1_thresh = 0.12,
        .warmup_steps = 4,
        .exact_tail_steps = 1,
        .max_consecutive_skips = 2,
        .use_dynamic_extrap = false,
    };

    /// Aggressive opt-in preset (1-layer online probe, `warmup=3`, looser `0.18` L1 threshold).
    pub const fast: Config = .{
        .enabled = true,
        .probe_layers = 1,
        .rel_l1_thresh = 0.18,
        .warmup_steps = 3,
        .exact_tail_steps = 1,
        .max_consecutive_skips = 2,
        .use_dynamic_extrap = false,
    };

    /// Returns the 0-based DiT layer index after which the online shallow probe is evaluated.
    pub fn probeLayerIndex(self: Config, num_layers: u32) u32 {
        if (num_layers == 0) return 0;
        const clamped = @min(@max(self.probe_layers, 1), num_layers);
        return clamped - 1;
    }

    /// Returns `.disabled` when `active_steps < min_safe_steps` so short/distilled schedules
    /// never skip steps (`#187`).
    pub fn effectiveForSteps(self: Config, active_steps: u32) Config {
        if (!self.enabled or active_steps < min_safe_steps) return .disabled;
        return self;
    }
};

/// Host-side DiCache online probe & velocity alignment controller (`0 MiB` extra GPU VRAM).
pub const Controller = struct {
    cfg: Config,
    out_len: usize,
    probe_scratch: []f32 = &.{},
    prev_probe: []f32 = &.{},
    anchor_probe: []f32 = &.{},
    last_out: []f32 = &.{},
    prev_out: []f32 = &.{},
    probe_len: usize = 0,
    has_probe: bool = false,
    n_full_obs: u32 = 0,
    accum_rel_l1: f32 = 0.0,
    full_probe_delta: f32 = 0.0,
    current_gamma: f32 = 0.0,
    consecutive_skips: u32 = 0,
    full_steps: u32 = 0,
    skipped_steps: u32 = 0,
    last_rel_l1: f32 = 0.0,

    /// Allocates host probe sketch (`<= 192 KiB`) and velocity history (`1–4 MiB`) buffers.
    /// Allocates `0` bytes when `!cfg.enabled` or `out_len == 0`.
    pub fn init(gpa: Allocator, out_len: usize, cfg: Config) Allocator.Error!Controller {
        if (!cfg.enabled or out_len == 0 or cfg.max_consecutive_skips == 0 or !(cfg.rel_l1_thresh > 0.0)) {
            return .{ .cfg = cfg, .out_len = out_len };
        }
        const probe_scratch = try gpa.alloc(f32, max_probe_floats);
        errdefer gpa.free(probe_scratch);
        const prev_probe = try gpa.alloc(f32, max_probe_floats);
        errdefer gpa.free(prev_probe);
        const anchor_probe = try gpa.alloc(f32, max_probe_floats);
        errdefer gpa.free(anchor_probe);
        const last_out = try gpa.alloc(f32, out_len);
        errdefer gpa.free(last_out);
        const prev_out: []f32 = if (cfg.use_dynamic_extrap) try gpa.alloc(f32, out_len) else &.{};
        errdefer if (prev_out.len > 0) gpa.free(prev_out);

        return .{
            .cfg = cfg,
            .out_len = out_len,
            .probe_scratch = probe_scratch,
            .prev_probe = prev_probe,
            .anchor_probe = anchor_probe,
            .last_out = last_out,
            .prev_out = prev_out,
        };
    }

    /// Releases all host probe and velocity history buffers.
    pub fn deinit(self: *Controller, gpa: Allocator) void {
        if (self.probe_scratch.len > 0) gpa.free(self.probe_scratch);
        if (self.prev_probe.len > 0) gpa.free(self.prev_probe);
        if (self.anchor_probe.len > 0) gpa.free(self.anchor_probe);
        if (self.last_out.len > 0) gpa.free(self.last_out);
        if (self.prev_out.len > 0) gpa.free(self.prev_out);
        self.* = undefined;
    }

    /// Returns `true` when DiCache is enabled and buffers are allocated.
    pub fn isActive(self: *const Controller) bool {
        return self.cfg.enabled and self.last_out.len > 0;
    }

    /// Returns the reusable host scratch slice (`<= 64 KiB`) for `copyProbeSketchFromDevice`.
    pub fn probeBuffer(self: *Controller) []f32 {
        return self.probe_scratch;
    }

    /// Returns `true` if `step` (0-indexed out of `total_steps`) is eligible to exit early
    /// after `probe_layers` (outside warmup/tail, has cached full output, under skip cap).
    pub fn shouldRunProbeOnly(self: *const Controller, step: u32, total_steps: u32) bool {
        if (!self.isActive()) return false;
        if (step < self.cfg.warmup_steps) return false;
        if (self.cfg.exact_tail_steps > 0 and step + self.cfg.exact_tail_steps >= total_steps) return false;
        if (self.n_full_obs == 0) return false;
        return self.consecutive_skips < self.cfg.max_consecutive_skips;
    }

    /// Evaluates the online shallow-layer probe sketch at `step` and updates drift state.
    /// Returns `true` if the remaining deep layers can be skipped and replaced with `emitCachedOutput`.
    pub fn evaluateProbe(self: *Controller, step: u32, total_steps: u32, probe_sketch: []const f32) bool {
        if (!self.isActive() or probe_sketch.len == 0) return false;
        const n = @min(probe_sketch.len, self.prev_probe.len);
        const cur = probe_sketch[0..n];

        if (!self.has_probe or self.probe_len != n) {
            @memcpy(self.prev_probe[0..n], cur);
            @memcpy(self.anchor_probe[0..n], cur);
            self.probe_len = n;
            self.has_probe = true;
            self.accum_rel_l1 = 0.0;
            self.full_probe_delta = 0.0;
            self.current_gamma = 0.0;
            self.consecutive_skips = 0;
            self.last_rel_l1 = 0.0;
            return false;
        }

        const step_delta = relL1(cur, self.prev_probe[0..n]);
        const anchor_delta = relL1(cur, self.anchor_probe[0..n]);
        self.last_rel_l1 = step_delta;

        const finite_deltas = std.math.isFinite(step_delta) and std.math.isFinite(anchor_delta);
        const cand_accum = self.accum_rel_l1 + step_delta;

        if (finite_deltas and self.shouldRunProbeOnly(step, total_steps) and cand_accum < self.cfg.rel_l1_thresh) {
            self.accum_rel_l1 = cand_accum;
            self.consecutive_skips += 1;
            self.skipped_steps += 1;
            @memcpy(self.prev_probe[0..n], cur);

            if (self.cfg.use_dynamic_extrap and self.n_full_obs >= 2 and self.prev_out.len > 0 and self.full_probe_delta > 1e-6) {
                const raw_gamma = anchor_delta / self.full_probe_delta;
                self.current_gamma = if (std.math.isFinite(raw_gamma))
                    std.math.clamp(raw_gamma, 0.0, max_extrap_gamma)
                else
                    0.0;
            } else {
                self.current_gamma = 0.0;
            }
            return true;
        }

        // Full compute path: anchor next skip window at this step's shallow probe.
        self.full_probe_delta = if (finite_deltas) anchor_delta else 0.0;
        @memcpy(self.anchor_probe[0..n], cur);
        @memcpy(self.prev_probe[0..n], cur);
        self.accum_rel_l1 = 0.0;
        self.current_gamma = 0.0;
        self.consecutive_skips = 0;
        return false;
    }

    /// Records the full-compute DiT velocity output into the rolling 2-step host history.
    pub fn recordFullOutput(self: *Controller, out: []const f32) void {
        self.full_steps += 1;
        if (self.last_out.len == 0) return;

        if (self.n_full_obs >= 1 and self.prev_out.len > 0) {
            @memcpy(self.prev_out, self.last_out);
        }
        @memcpy(self.last_out, out[0..self.last_out.len]);
        self.n_full_obs += 1;
    }

    /// Emits the cached or dynamically aligned DiT velocity output into `out`.
    pub fn emitCachedOutput(self: *const Controller, out: []f32) void {
        if (self.last_out.len == 0) return;
        const n = @min(out.len, self.last_out.len);
        const gamma = self.current_gamma;
        if (self.cfg.use_dynamic_extrap and gamma > 0.0 and self.n_full_obs >= 2 and self.prev_out.len >= n) {
            for (0..n) |i| {
                const v_cur = self.last_out[i];
                out[i] = v_cur + gamma * (v_cur - self.prev_out[i]);
            }
            return;
        }
        @memcpy(out[0..n], self.last_out[0..n]);
    }
};

/// Computes relative L1 drift `||curr - prev||_1 / (||prev||_1 + 1e-6)` using f64 accumulation.
pub fn relL1(curr: []const f32, prev: []const f32) f32 {
    const n = @min(curr.len, prev.len);
    if (n == 0) return 0.0;
    var diff_sum: f64 = 0.0;
    var ref_sum: f64 = 0.0;
    for (0..n) |i| {
        diff_sum += @abs(@as(f64, curr[i]) - @as(f64, prev[i]));
        ref_sum += @abs(@as(f64, prev[i]));
    }
    return @floatCast(diff_sum / (ref_sum + 1e-6));
}

/// Maps probe sample `sample_idx` (`0..n_samples`) onto a spatially well-distributed token
/// index in `[0, n_tokens)` using a golden-ratio Kronecker stride (avoids power-of-2 column aliasing).
pub fn sampleTokenIndex(sample_idx: u32, n_samples: u32, n_tokens: u32) u32 {
    if (n_tokens == 0) return 0;
    if (n_tokens <= n_samples) return @min(sample_idx, n_tokens - 1);
    const phi_q32: u64 = 2_654_435_761;
    const frac_q32: u64 = (@as(u64, sample_idx + 1) *% phi_q32) & 0xFFFF_FFFF;
    return @intCast((frac_q32 * @as(u64, n_tokens)) >> 32);
}

/// Copies a compact (`<= 64 KiB`) spatially distributed shallow-layer probe sketch from GPU `h_img_dev`
/// (`[n_tokens, hidden_dim]` row-major f32) into host buffer `dst` in at most `max_probe_rows` small DtoH transfers.
pub fn copyProbeSketchFromDevice(
    h_img_dev: cuda.DevicePtr,
    n_tokens: u32,
    hidden_dim: u32,
    dst: []f32,
    stream: ?cuda.Stream,
) cuda.Error!usize {
    if (n_tokens == 0 or hidden_dim == 0 or dst.len == 0) return 0;
    const n_rows: u32 = @min(n_tokens, max_probe_rows);
    const cols_per_row: usize = @min(@as(usize, hidden_dim), dst.len / n_rows);
    if (cols_per_row == 0) return 0;

    if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();

    const row_stride_bytes: u64 = @as(u64, hidden_dim) * @sizeOf(f32);
    const extra_cols: usize = @as(usize, hidden_dim) - cols_per_row;
    for (0..n_rows) |k| {
        const tok = sampleTokenIndex(@intCast(k), n_rows, n_tokens);
        const col_off: usize = if (n_rows > 1 and extra_cols > 0) (k * extra_cols) / (n_rows - 1) else 0;
        const src_ptr = h_img_dev + @as(u64, tok) * row_stride_bytes + @as(u64, col_off) * @sizeOf(f32);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst[k * cols_per_row ..][0..cols_per_row]), src_ptr);
    }
    return @as(usize, n_rows) * cols_per_row;
}

test "DiCache disabled allocates zero bytes and computes all steps" {
    const gpa = std.testing.allocator;
    var ctrl = try Controller.init(gpa, 1024, .disabled);
    defer ctrl.deinit(gpa);

    try std.testing.expect(!ctrl.isActive());
    try std.testing.expectEqual(@as(usize, 0), ctrl.probe_scratch.len);
    try std.testing.expectEqual(@as(usize, 0), ctrl.last_out.len);
    try std.testing.expectEqual(@as(usize, 0), ctrl.prev_out.len);

    const probe = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const dummy = [_]f32{ 0.5, -0.5, 1.0, -1.0 };
    for (0..12) |s| {
        const step: u32 = @intCast(s);
        try std.testing.expect(!ctrl.shouldRunProbeOnly(step, 12));
        try std.testing.expect(!ctrl.evaluateProbe(step, 12, &probe));
        ctrl.recordFullOutput(&dummy);
    }
    try std.testing.expectEqual(@as(u32, 12), ctrl.full_steps);
    try std.testing.expectEqual(@as(u32, 0), ctrl.skipped_steps);
}

test "DiCache stable trajectory skips up to max_consecutive_skips and respects warmup and tail" {
    const gpa = std.testing.allocator;
    var ctrl = try Controller.init(gpa, 4, .{
        .enabled = true,
        .probe_layers = 1,
        .rel_l1_thresh = 0.08,
        .warmup_steps = 3,
        .exact_tail_steps = 1,
        .max_consecutive_skips = 2,
        .use_dynamic_extrap = true,
    });
    defer ctrl.deinit(gpa);

    var probe: [8]f32 = undefined;
    var full_v: [4]f32 = undefined;
    var out_v: [4]f32 = undefined;
    var skipped_mask: u16 = 0;

    // Gentle drift of ~0.01 per step -> always under 0.08 threshold across 2 skips.
    for (0..12) |s| {
        const step: u32 = @intCast(s);
        const sf: f32 = @floatFromInt(s);
        for (&probe, 0..) |*p, i| p.* = 10.0 + @as(f32, @floatFromInt(i)) + 0.1 * sf;
        for (&full_v, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) + sf;

        if (ctrl.evaluateProbe(step, 12, &probe)) {
            skipped_mask |= @as(u16, 1) << @intCast(s);
            ctrl.emitCachedOutput(&out_v);
        } else {
            ctrl.recordFullOutput(&full_v);
        }
    }

    // Warmup: 0, 1, 2 full.
    // Eligible: 3 (skip 1), 4 (skip 2), 5 (full: hit cap), 6 (skip 1), 7 (skip 2), 8 (full), 9 (skip 1), 10 (skip 2).
    // Tail: 11 (exact full).
    // Total: 6 full, 6 skipped.
    try std.testing.expectEqual(@as(u32, 6), ctrl.full_steps);
    try std.testing.expectEqual(@as(u32, 6), ctrl.skipped_steps);
    try std.testing.expectEqual(@as(u16, 0), skipped_mask & 0b0000_1000_0000_0111); // steps 0,1,2,11 never skipped
    try std.testing.expectEqual(@as(u16, 0b0000_0110_1101_1000), skipped_mask);
}

test "DiCache sudden high-drift probe forces immediate full compute" {
    const gpa = std.testing.allocator;
    var ctrl = try Controller.init(gpa, 4, .{
        .enabled = true,
        .rel_l1_thresh = 0.08,
        .warmup_steps = 2,
        .exact_tail_steps = 1,
        .max_consecutive_skips = 3,
        .use_dynamic_extrap = false,
    });
    defer ctrl.deinit(gpa);

    const base = [_]f32{ 10.0, 10.0, 10.0, 10.0 };
    const mild = [_]f32{ 10.2, 10.2, 10.2, 10.2 }; // rel_l1 = 0.02
    const spike = [_]f32{ 14.0, 6.0, 14.0, 6.0 }; // rel_l1 ~= 0.39 >> 0.08
    const post_spike_mild = [_]f32{ 14.1, 6.1, 14.1, 6.1 }; // rel_l1 ~= 0.01
    const v0 = [_]f32{ 1, 2, 3, 4 };
    const v1 = [_]f32{ 5, 6, 7, 8 };

    // Warmup steps 0, 1
    try std.testing.expect(!ctrl.evaluateProbe(0, 8, &base));
    ctrl.recordFullOutput(&v0);
    try std.testing.expect(!ctrl.evaluateProbe(1, 8, &base));
    ctrl.recordFullOutput(&v1);

    // Step 2: mild drift -> skip, exact reuse because use_dynamic_extrap == false
    try std.testing.expect(ctrl.evaluateProbe(2, 8, &mild));
    var out: [4]f32 = undefined;
    ctrl.emitCachedOutput(&out);
    for (v1, out) |e, g| try std.testing.expectEqual(e, g);

    // Step 3: sudden spike -> MUST force full compute even though consecutive_skips (1) < max (3)!
    try std.testing.expect(!ctrl.evaluateProbe(3, 8, &spike));
    try std.testing.expect(ctrl.last_rel_l1 > 0.3);
    try std.testing.expectEqual(@as(u32, 0), ctrl.consecutive_skips);
    ctrl.recordFullOutput(&v0);

    // Step 4: back to stable around the new anchor -> allowed to skip again!
    try std.testing.expect(ctrl.evaluateProbe(4, 8, &post_spike_mild));
    try std.testing.expectEqual(@as(u32, 2), ctrl.skipped_steps);
}

test "DiCache dynamic extrapolation tracks linear trajectory and bounds gamma cleanly" {
    const gpa = std.testing.allocator;
    var ctrl = try Controller.init(gpa, 4, .{
        .enabled = true,
        .rel_l1_thresh = 0.25,
        .warmup_steps = 2,
        .exact_tail_steps = 1,
        .max_consecutive_skips = 2,
        .use_dynamic_extrap = true,
    });
    defer ctrl.deinit(gpa);

    // Linear probe p(t) = 100 + 2*t and linear velocity v(t) = [1,2,3,4] + 10*t
    const p0 = [_]f32{ 100.0, 100.0, 100.0, 100.0 };
    const p1 = [_]f32{ 102.0, 102.0, 102.0, 102.0 }; // full_probe_delta = 0.02
    const p2 = [_]f32{ 103.0, 103.0, 103.0, 103.0 }; // half-step probe drift -> gamma ~= 0.49
    const p3 = [_]f32{ 108.0, 108.0, 108.0, 108.0 }; // large probe drift (still < 0.25) -> gamma clamped to 1.0

    const v0 = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const v1 = [_]f32{ 11.0, 12.0, 13.0, 14.0 };

    try std.testing.expect(!ctrl.evaluateProbe(0, 8, &p0));
    ctrl.recordFullOutput(&v0);
    try std.testing.expect(!ctrl.evaluateProbe(1, 8, &p1));
    ctrl.recordFullOutput(&v1);

    // Step 2: half-step drift -> expected v ~= v1 + 0.4902 * (v1 - v0) ~= [15.90, 16.90, 17.90, 18.90]
    try std.testing.expect(ctrl.evaluateProbe(2, 8, &p2));
    try std.testing.expect(ctrl.current_gamma > 0.45 and ctrl.current_gamma < 0.52);
    var out: [4]f32 = undefined;
    ctrl.emitCachedOutput(&out);
    for (0..4) |i| {
        const expected = v1[i] + ctrl.current_gamma * (v1[i] - v0[i]);
        try std.testing.expectApproxEqAbs(expected, out[i], 1e-4);
    }

    // Step 3: raw gamma ~= 2.94 -> MUST clamp cleanly to max_extrap_gamma (1.0)
    try std.testing.expect(ctrl.evaluateProbe(3, 8, &p3));
    try std.testing.expectEqual(max_extrap_gamma, ctrl.current_gamma);
    ctrl.emitCachedOutput(&out);
    for (0..4) |i| {
        try std.testing.expectApproxEqAbs(v1[i] + (v1[i] - v0[i]), out[i], 1e-4);
    }
}

test "DiCache non-finite probe forces full compute and sampleTokenIndex stays in bounds" {
    const gpa = std.testing.allocator;
    var ctrl = try Controller.init(gpa, 4, .balanced);
    defer ctrl.deinit(gpa);

    const p0 = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const nan_p = [_]f32{ std.math.nan(f32), 1.0, 1.0, 1.0 };
    const v = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    for (0..3) |s| {
        try std.testing.expect(!ctrl.evaluateProbe(@intCast(s), 12, &p0));
        ctrl.recordFullOutput(&v);
    }
    try std.testing.expect(!ctrl.evaluateProbe(3, 12, &nan_p));
    try std.testing.expectEqual(@as(f32, 0.0), ctrl.current_gamma);

    // Check spatially distinct token sampling on 64x64 grid and tiny n_tokens.
    var seen: [max_probe_rows]u32 = undefined;
    for (0..max_probe_rows) |k| {
        const idx = sampleTokenIndex(@intCast(k), max_probe_rows, 4096);
        try std.testing.expect(idx < 4096);
        for (0..k) |j| try std.testing.expect(seen[j] != idx);
        seen[k] = idx;
    }
    try std.testing.expectEqual(@as(u32, 0), sampleTokenIndex(0, max_probe_rows, 2));
    try std.testing.expectEqual(@as(u32, 1), sampleTokenIndex(1, max_probe_rows, 2));
    try std.testing.expectEqual(@as(u32, 0), Config.disabled.probeLayerIndex(34));
    try std.testing.expectEqual(@as(u32, 1), (Config{ .probe_layers = 2 }).probeLayerIndex(34));
    try std.testing.expectEqual(@as(u32, 33), (Config{ .probe_layers = 99 }).probeLayerIndex(34));
}
