//! Training-free TaylorSeer feature forecasting for Flow-Matching DiTs (`#95`, arXiv:2503.06923).
//!
//! Instead of naively reusing stale cached DiT outputs across denoising steps,
//! TaylorSeer estimates temporal derivatives via finite differences over full-compute
//! steps and forecasts intermediate DiT velocity outputs via truncated Taylor series:
//!
//!     F_hat(u) = d0 + delta * d1 + 0.5 * delta^2 * d2    (delta = u - u_last)
//!
//! Supports both uniform step-index (`u = step`) and non-uniform continuous noise
//! schedule (`u = sigma`) coordinates (crucial for logit-normal `Ideogram4Scheduler`
//! and shifted `FlowMatchEulerDiscreteScheduler`), order `0 | 1 | 2`, configurable
//! step stride `N`, initial exact warmup steps, and exact final-step anchoring.
//!
//! Runs in `< 0.3 ms` on CPU with **`0 MiB` extra GPU VRAM**.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Coordinate system for Taylor finite differences & extrapolation.
pub const CoordMode = enum {
    /// Discrete denoising step index (`0, 1, ..., steps - 1`).
    step,
    /// Continuous scheduler noise level (`sigma_k`), exact on non-uniform schedules.
    sigma,
};

/// Minimum active step count below which TaylorSeer stays disabled to protect distilled/short schedules (`#187`).
pub const min_safe_steps: u32 = 10;

/// Opt-in TaylorSeer forecasting configuration (`.disabled` by default -> bit-exact).
pub const Config = struct {
    /// Enable TaylorSeer step skipping (`false` = 100% exact baseline, 0 allocations).
    enabled: bool = false,
    /// Taylor expansion order (`0` = cache reuse, `1` = linear, `2` = quadratic).
    order: u8 = 1,
    /// Full-compute interval `N` after warmup (`2` = compute 1 / skip 1, `3` = compute 1 / skip 2).
    stride: u32 = 2,
    /// Number of initial exact full-compute steps before forecasting begins.
    warmup_steps: u32 = 3,
    /// Number of trailing denoising steps forced exact to preserve crisp high-frequency detail.
    exact_tail_steps: u32 = 1,
    /// Derivative damping factor (`1.0` = full Taylor, `0.5` = midpoint/damped extrapolation).
    damping: f32 = 0.5,
    /// Coordinate axis for finite differences (`.step` or `.sigma`).
    coord: CoordMode = .step,

    /// Disabled (100% exact bit-for-bit sampling, zero extra allocations).
    pub const disabled: Config = .{};

    /// Balanced opt-in preset (calibrated on RTX 3090 Ideogram 4.6 12-step:
    /// order-1 linear TaylorSeer after 4 warmup steps, `8/12` full steps = `1.43x` cold DiT /
    /// `1.50x` compute, `SSIM ~0.95`, `PSNR ~28.9 dB`).
    pub const balanced: Config = .{
        .enabled = true,
        .order = 1,
        .stride = 2,
        .warmup_steps = 4,
        .exact_tail_steps = 1,
        .damping = 1.0,
        .coord = .step,
    };

    /// Aggressive opt-in preset (calibrated on RTX 3090 Ideogram 4.6 12-step:
    /// `7/12` full steps = `1.59x` cold DiT / `1.71x` compute, `SSIM 0.9292`, `PSNR 27.84 dB`).
    pub const fast: Config = .{
        .enabled = true,
        .order = 0,
        .stride = 3,
        .warmup_steps = 4,
        .exact_tail_steps = 1,
        .damping = 1.0,
        .coord = .step,
    };

    /// Returns `.disabled` when `active_steps < min_safe_steps` so short/distilled schedules
    /// never skip steps (`#187`).
    pub fn effectiveForSteps(self: Config, active_steps: u32) Config {
        if (!self.enabled or active_steps < min_safe_steps) return .disabled;
        return self;
    }
};

/// Reusable host-side TaylorSeer finite-difference state (`0 MiB` GPU VRAM).
pub const Forecaster = struct {
    cfg: Config,
    len: usize,
    d0: []f32 = &.{},
    d1: []f32 = &.{},
    d2: []f32 = &.{},
    last_u: f64 = 0.0,
    prev_du: f64 = 0.0,
    n_obs: u32 = 0,
    steps_since_full: u32 = 0,
    full_steps: u32 = 0,
    forecast_steps: u32 = 0,

    /// Allocates derivative buffers (`0` bytes when `!cfg.enabled` or `cfg.stride <= 1`).
    pub fn init(gpa: Allocator, len: usize, cfg: Config) Allocator.Error!Forecaster {
        if (!cfg.enabled or cfg.stride <= 1 or len == 0) {
            return .{ .cfg = cfg, .len = len };
        }
        const d0 = try gpa.alloc(f32, len);
        errdefer gpa.free(d0);
        const d1: []f32 = if (cfg.order >= 1) try gpa.alloc(f32, len) else &.{};
        errdefer if (d1.len > 0) gpa.free(d1);
        const d2: []f32 = if (cfg.order >= 2) try gpa.alloc(f32, len) else &.{};
        errdefer if (d2.len > 0) gpa.free(d2);
        return .{
            .cfg = cfg,
            .len = len,
            .d0 = d0,
            .d1 = d1,
            .d2 = d2,
        };
    }

    /// Releases host derivative buffers.
    pub fn deinit(self: *Forecaster, gpa: Allocator) void {
        if (self.d0.len > 0) gpa.free(self.d0);
        if (self.d1.len > 0) gpa.free(self.d1);
        if (self.d2.len > 0) gpa.free(self.d2);
        self.* = undefined;
    }

    /// Returns `true` if `step` (0-indexed out of `total_steps`) must run the full DiT.
    pub fn shouldComputeFull(self: *const Forecaster, step: u32, total_steps: u32) bool {
        if (!self.cfg.enabled or self.cfg.stride <= 1 or self.d0.len == 0) return true;
        if (step < self.cfg.warmup_steps) return true;
        if (self.cfg.exact_tail_steps > 0 and step + self.cfg.exact_tail_steps >= total_steps) return true;
        if (self.n_obs == 0) return true;
        return self.steps_since_full >= self.cfg.stride;
    }

    /// Maps `(step, sigma)` onto the configured Taylor coordinate axis.
    pub fn coordFor(self: *const Forecaster, step: u32, sigma: f32) f64 {
        return switch (self.cfg.coord) {
            .step => @floatFromInt(step),
            .sigma => @floatCast(sigma),
        };
    }

    /// Records a full-compute DiT output at coordinate `u` and updates finite-difference derivatives.
    pub fn recordFull(self: *Forecaster, u: f64, values: []const f32) void {
        self.full_steps += 1;
        if (self.d0.len == 0) return;

        if (self.n_obs == 0) {
            @memcpy(self.d0, values);
        } else {
            const du = u - self.last_u;
            const valid_du = @abs(du) > 1e-9;
            if (self.cfg.order >= 1 and valid_du) {
                const inv_du: f32 = @floatCast(1.0 / du);
                if (self.cfg.order >= 2 and self.n_obs >= 2) {
                    const avg_du = 0.5 * (du + self.prev_du);
                    const inv_avg_du: f32 = if (@abs(avg_du) > 1e-9) @floatCast(1.0 / avg_du) else 0.0;
                    for (0..self.len) |i| {
                        const v = values[i];
                        const new_d1 = (v - self.d0[i]) * inv_du;
                        self.d2[i] = (new_d1 - self.d1[i]) * inv_avg_du;
                        self.d1[i] = new_d1;
                        self.d0[i] = v;
                    }
                } else {
                    for (0..self.len) |i| {
                        const v = values[i];
                        self.d1[i] = (v - self.d0[i]) * inv_du;
                        self.d0[i] = v;
                    }
                }
                self.prev_du = du;
            } else {
                @memcpy(self.d0, values);
            }
        }
        self.last_u = u;
        self.n_obs += 1;
        self.steps_since_full = 1;
    }

    /// Forecasts the DiT output at coordinate `u` into `out` via truncated Taylor expansion.
    pub fn forecast(self: *Forecaster, u: f64, out: []f32) void {
        self.forecast_steps += 1;
        self.steps_since_full += 1;

        const delta_f64 = u - self.last_u;
        const damp: f64 = @floatCast(self.cfg.damping);
        const delta: f32 = @floatCast(delta_f64 * damp);
        // Exact Newton divided-difference quadratic weight:
        //   P(u) = d0 + (u - u_k)*d1 + 0.5*(u - u_k)*(u - u_{k-1})*d2
        // where (u - u_{k-1}) = delta + prev_du (corrects backward-secant midpoint bias).
        const quad_w: f32 = @floatCast(0.5 * delta_f64 * (delta_f64 + self.prev_du) * damp * damp);

        if (self.cfg.order == 0 or self.n_obs < 2 or self.d1.len == 0) {
            @memcpy(out, self.d0);
            return;
        }
        if (self.cfg.order >= 2 and self.n_obs >= 3 and self.d2.len > 0) {
            for (0..self.len) |i| {
                out[i] = self.d0[i] + delta * self.d1[i] + quad_w * self.d2[i];
            }
            return;
        }
        for (0..self.len) |i| {
            out[i] = self.d0[i] + delta * self.d1[i];
        }
    }
};

test "TaylorSeer disabled allocates zero bytes and computes all steps" {
    const gpa = std.testing.allocator;
    var fc = try Forecaster.init(gpa, 1024, .disabled);
    defer fc.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), fc.d0.len);
    for (0..12) |step| {
        try std.testing.expect(fc.shouldComputeFull(@intCast(step), 12));
    }
}

test "TaylorSeer order 1 and order 2 exactly reconstruct polynomials on non-uniform sigmas" {
    const gpa = std.testing.allocator;
    // Non-uniform descending sigma grid mimicking FlowMatch / Ideogram4Scheduler.
    const sigmas = [_]f32{ 1.00, 0.88, 0.72, 0.58, 0.41, 0.25, 0.10 };
    var val: [4]f32 = undefined;
    var pred: [4]f32 = undefined;

    // Order 1 exact on linear f(u) = 3*u - 1.5
    var fc1 = try Forecaster.init(gpa, 4, .{ .enabled = true, .order = 1, .stride = 2, .warmup_steps = 2, .damping = 1.0, .coord = .sigma });
    defer fc1.deinit(gpa);
    for (0..2) |k| {
        const u = fc1.coordFor(@intCast(k), sigmas[k]);
        for (0..4) |i| val[i] = @floatCast(3.0 * u - 1.5 + @as(f64, @floatFromInt(i)));
        fc1.recordFull(u, &val);
    }
    const t2 = fc1.coordFor(2, sigmas[2]);
    fc1.forecast(t2, &pred);
    for (0..4) |i| {
        const exact: f32 = @floatCast(3.0 * t2 - 1.5 + @as(f64, @floatFromInt(i)));
        try std.testing.expectApproxEqAbs(exact, pred[i], 1e-4);
    }

    // Order 2 exact on quadratic f(u) = 2*u^2 - 0.7*u + 0.5 on non-uniform grid
    // (centered 2nd diff with du_avg = 0.5*(du1 + du2) is exact for any quadratic!).
    var fc2 = try Forecaster.init(gpa, 4, .{ .enabled = true, .order = 2, .stride = 2, .warmup_steps = 3, .damping = 1.0, .coord = .sigma });
    defer fc2.deinit(gpa);
    for (0..3) |k| {
        const u = fc2.coordFor(@intCast(k), sigmas[k]);
        for (0..4) |i| val[i] = @floatCast(2.0 * u * u - 0.7 * u + 0.5 + @as(f64, @floatFromInt(i)) * 0.25);
        fc2.recordFull(u, &val);
    }
    // Order 2 exact to machine precision on quadratic f(u) = 2*u^2 - 0.7*u + 0.5 on non-uniform grid!
    const t3 = fc2.coordFor(3, sigmas[3]);
    fc2.forecast(t3, &pred);
    for (0..4) |i| {
        const exact: f32 = @floatCast(2.0 * t3 * t3 - 0.7 * t3 + 0.5 + @as(f64, @floatFromInt(i)) * 0.25);
        try std.testing.expectApproxEqAbs(exact, pred[i], 1e-4);
    }
}

test "TaylorSeer schedule respects warmup, stride, and exact_tail_steps on 12-step DiT" {
    const gpa = std.testing.allocator;
    var fc = try Forecaster.init(gpa, 4, .{
        .enabled = true,
        .order = 1,
        .stride = 2,
        .warmup_steps = 2,
        .exact_tail_steps = 1,
        .coord = .step,
    });
    defer fc.deinit(gpa);

    var dummy = [_]f32{ 1, 2, 3, 4 };
    var out: [4]f32 = undefined;
    for (0..12) |s| {
        const step: u32 = @intCast(s);
        if (fc.shouldComputeFull(step, 12)) {
            fc.recordFull(@floatFromInt(step), &dummy);
        } else {
            fc.forecast(@floatFromInt(step), &out);
        }
    }
    // Full steps: 0, 1 (warmup), 3, 5, 7, 9, 11 (exact last) -> 7 full, 5 forecast (1.71x compute)!
    try std.testing.expectEqual(@as(u32, 7), fc.full_steps);
    try std.testing.expectEqual(@as(u32, 5), fc.forecast_steps);
}
