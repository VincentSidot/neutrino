//! Official per-model noise schedules, `denoise` starting-sigma curves, and
//! native image size specifications / aspect-ratio presets (`#177`).

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Official `Qwen/Qwen-Image-2.1-Turbo` 8-step sigma schedule from `model_index.json` (`#177`).
pub const qwen21_turbo_official_sigmas = [_]f32{
    1.0,
    0.978453,
    0.95418,
    0.926626,
    0.89508,
    0.845148,
    0.704534,
    0.414568,
    0.0,
};

/// Default steps for official `Qwen-Image-2.1-Turbo` (`#177`).
pub const qwen21_turbo_default_steps: u32 = 8;
/// Default steps for official `Qwen-Image-2.1` Base (`#177`).
pub const qwen21_base_default_steps: u32 = 40;
/// Maximum number of custom sigma values accepted in a request `"sigmas"` array (`#177`).
pub const max_custom_sigmas: usize = 100;
/// Minimum active denoising step count where step-skipping caches (`dicache`, `taylorseer`) are safe (`#187`).
pub const acceleration_min_safe_steps: u32 = 10;

/// Inclusive `[min, max]` + default bounds for denoising steps (`#187`).
pub const StepsLimits = struct {
    min: u32 = 4,
    max: u32 = 12,
    default: u32 = qwen21_turbo_default_steps,

    /// Returns `true` when `1 <= min <= default <= max <= max_custom_sigmas`.
    pub fn isValid(self: StepsLimits) bool {
        return self.min >= 1 and self.min <= self.default and self.default <= self.max and self.max <= max_custom_sigmas;
    }

    /// Returns `true` when `value` lies within `[min, max]`.
    pub fn contains(self: StepsLimits, value: u32) bool {
        return value >= self.min and value <= self.max;
    }
};

/// Inclusive `[min, max]` + default bounds for classifier-free guidance (`#187`).
/// Fixed-guidance models set `min == max == 1.0`. Any value above `1.0` triggers a second
/// unconditional DiT pass per step (~2x time per step).
pub const GuidanceLimits = struct {
    min: f32 = 1.0,
    max: f32 = 1.0,
    default: f32 = 1.0,

    /// Returns `true` when bounds are finite and `1.0 <= min <= default <= max <= 30.0`.
    pub fn isValid(self: GuidanceLimits) bool {
        return std.math.isFinite(self.min) and std.math.isFinite(self.max) and std.math.isFinite(self.default) and
            self.min >= 1.0 and self.min <= self.default and self.default <= self.max and self.max <= 30.0;
    }

    /// Returns `true` when `value` is finite and lies within `[min, max]`.
    pub fn contains(self: GuidanceLimits, value: f32) bool {
        return std.math.isFinite(value) and value >= self.min and value <= self.max;
    }

    /// Returns `true` when two-pass CFG (`guidance > 1.0`) is permitted by these bounds.
    pub fn supportsTwoPass(self: GuidanceLimits) bool {
        return self.max > 1.0;
    }
};

/// Default steps bounds for `Qwen-Image-2.1-Turbo` (distilled 8-step `ManualSigmas`, `#187`).
pub const qwen21_turbo_steps_limits: StepsLimits = .{ .min = 4, .max = 12, .default = qwen21_turbo_default_steps };
/// Default guidance bounds for `Qwen-Image-2.1-Turbo` (fixed at `1.0`, `#187`).
pub const qwen21_turbo_guidance_limits: GuidanceLimits = .{ .min = 1.0, .max = 1.0, .default = 1.0 };

/// Default steps bounds for `Qwen-Image-2.1` Base (native 40 steps, down to 4 for distilled LoRAs, `#187`).
pub const qwen21_base_steps_limits: StepsLimits = .{ .min = 4, .max = 60, .default = qwen21_base_default_steps };
/// Default guidance bounds for `Qwen-Image-2.1` Base (native CFG `1.0`, up to `6.0` for negative prompts/LoRAs, `#187`).
pub const qwen21_base_guidance_limits: GuidanceLimits = .{ .min = 1.0, .max = 6.0, .default = 1.0 };

/// Default steps bounds for `Ideogram 4.6` (`Ideogram4Scheduler` tuned for 12 steps, `#187`).
pub const ideogram46_steps_limits: StepsLimits = .{ .min = 6, .max = 24, .default = 12 };
/// Default guidance bounds for `Ideogram 4.6` (fixed at `1.0`, no CFG pass, `#187`).
pub const ideogram46_guidance_limits: GuidanceLimits = .{ .min = 1.0, .max = 1.0, .default = 1.0 };

/// Schedule selection mode for `QwenImage21Dit` (`#177`).
pub const Qwen21ScheduleMode = enum {
    /// Official 8-step Turbo sigma curve (interpolated monotonically for other step counts).
    turbo,
    /// Official 40-step Base dynamic exponential shift + `shift_terminal = 0.02`.
    base,
    /// Legacy single-parameter `ModelSamplingFlux` `mu = exp(shift)` schedule.
    legacy_shift,
};

/// Returns `true` when a checkpoint filename or model id refers to a Turbo distillation.
pub fn isTurboName(name: []const u8) bool {
    if (name.len < 5) return false;
    var i: usize = 0;
    while (i + 5 <= name.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(name[i .. i + 5], "turbo")) return true;
    }
    return false;
}

/// Computes the official `Qwen-Image-2.1-Turbo` sigma schedule (`steps + 1` floats from `1.0` to `0.0`).
/// At `steps == 8`, returns `qwen21_turbo_official_sigmas` bit-for-bit; for other step counts,
/// samples the same curve via monotone piecewise-linear interpolation (`#177`).
pub fn computeQwen21TurboSigmas(gpa: Allocator, steps: u32) error{OutOfMemory}![]f32 {
    const n_steps: u32 = @max(@as(u32, 1), steps);
    if (n_steps == qwen21_turbo_default_steps) {
        return try gpa.dupe(f32, &qwen21_turbo_official_sigmas);
    }
    const out = try gpa.alloc(f32, n_steps + 1);
    const ref_steps: f64 = @floatFromInt(qwen21_turbo_official_sigmas.len - 1);
    const dst_steps: f64 = @floatFromInt(n_steps);
    out[0] = 1.0;
    for (1..n_steps) |i| {
        const pos = (@as(f64, @floatFromInt(i)) / dst_steps) * ref_steps;
        const lo: usize = @min(@as(usize, @intFromFloat(@floor(pos))), qwen21_turbo_official_sigmas.len - 2);
        const hi: usize = lo + 1;
        const frac: f64 = pos - @as(f64, @floatFromInt(lo));
        const v0: f64 = qwen21_turbo_official_sigmas[lo];
        const v1: f64 = qwen21_turbo_official_sigmas[hi];
        out[i] = @floatCast(v0 + (v1 - v0) * frac);
    }
    out[n_steps] = 0.0;
    return out;
}

/// Computes the official `Qwen-Image-2.1` Base dynamic exponential shift schedule (`#177`):
/// `base_shift = 0.5`, `max_shift = 0.9`, `base_image_seq_len = 256`,
/// `max_image_seq_len = 8192`, `shift_terminal = 0.02`.
pub fn computeQwen21BaseSigmas(
    gpa: Allocator,
    steps: u32,
    h_lat: u32,
    w_lat: u32,
) error{OutOfMemory}![]f32 {
    const n_steps: u32 = @max(@as(u32, 1), steps);
    const out = try gpa.alloc(f32, n_steps + 1);

    const base_seq: f64 = 256.0;
    const max_seq: f64 = 8192.0;
    const base_shift: f64 = 0.5;
    const max_shift: f64 = 0.9;
    const shift_terminal: f64 = 0.02;

    const img_seq: f64 = @floatFromInt(@as(u64, h_lat) * w_lat);
    const slope: f64 = (max_shift - base_shift) / (max_seq - base_seq);
    const intercept: f64 = base_shift - slope * base_seq;
    // Clamp sequence length to `[base_seq, max_seq]` so mu stays in `[0.5, 0.9]` at 2K (`16384` tokens).
    const clamped_seq: f64 = std.math.clamp(img_seq, base_seq, max_seq);
    const mu: f64 = clamped_seq * slope + intercept;
    const exp_mu: f64 = @exp(mu);

    for (0..n_steps) |i| {
        const t: f64 = 1.0 - @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_steps));
        // Exponential time-shift: exp(mu) / (exp(mu) + (1/t - 1)) == (exp(mu) * t) / (1 + (exp(mu) - 1) * t)
        out[i] = @floatCast((exp_mu * t) / (1.0 + (exp_mu - 1.0) * t));
    }

    // Stretch terminal sigma to `shift_terminal = 0.02` (diffusers `stretch_shift_to_terminal`).
    if (n_steps >= 2) {
        const last_one_minus: f64 = 1.0 - @as(f64, out[n_steps - 1]);
        const target_one_minus: f64 = 1.0 - shift_terminal;
        if (last_one_minus > 1e-9) {
            const scale_factor = last_one_minus / target_one_minus;
            for (0..n_steps) |i| {
                const omz: f64 = 1.0 - @as(f64, out[i]);
                out[i] = @floatCast(1.0 - (omz / scale_factor));
            }
        }
    }
    out[0] = 1.0;
    out[n_steps] = 0.0;
    return out;
}

/// Legacy ComfyUI `ModelSamplingFlux` FlowMatch sigma schedule (`steps + 1` values from `1.0` -> `0.0`,
/// `mu = exp(shift)`). Preserved when a request explicitly passes `"shift"` (`#177`).
pub fn computeFlowMatchSigmas(gpa: Allocator, steps: u32, shift: f32) error{OutOfMemory}![]f32 {
    const n_steps: u32 = @max(@as(u32, 1), steps);
    const out = try gpa.alloc(f32, n_steps + 1);
    const mu: f32 = @exp(shift);
    for (0..n_steps) |i| {
        const s: f32 = 1.0 - @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n_steps));
        out[i] = (mu * s) / (1.0 + (mu - 1.0) * s);
    }
    out[n_steps] = 0.0;
    return out;
}

/// Errors returned when validating a custom `"sigmas"` schedule (`#177`).
pub const SigmasError = error{
    InvalidSigmas,
};

/// Validates a custom `"sigmas"` schedule: `2..100` finite values, strictly decreasing,
/// starting at `<= 1.0` and ending at `>= 0.0` (`#177`).
pub fn validateCustomSigmas(sigmas: []const f32) SigmasError!void {
    if (sigmas.len < 2 or sigmas.len > max_custom_sigmas) return error.InvalidSigmas;
    for (sigmas) |s| {
        if (!std.math.isFinite(s) or s < 0.0 or s > 1.0) return error.InvalidSigmas;
    }
    if (sigmas[0] <= 0.0) return error.InvalidSigmas;
    for (0..sigmas.len - 1) |i| {
        if (!(sigmas[i] > sigmas[i + 1])) return error.InvalidSigmas;
    }
}

/// Materializes a validated custom sigma slice into an owned schedule ending in `0.0` (`#177`).
pub fn materializeCustomSigmas(gpa: Allocator, sigmas: []const f32) (SigmasError || error{OutOfMemory})![]f32 {
    try validateCustomSigmas(sigmas);
    if (sigmas[sigmas.len - 1] == 0.0) {
        return try gpa.dupe(f32, sigmas);
    }
    const out = try gpa.alloc(f32, sigmas.len + 1);
    @memcpy(out[0..sigmas.len], sigmas);
    out[sigmas.len] = 0.0;
    return out;
}

/// Maps `denoise` in `[0.05, 1.0]` to the canonical **starting sigma** matching the legacy
/// `shift = 0.69` reference curve (`denoise = 0.32 -> 0.484` vs `0.499` old, `0.50 -> 0.666`,
/// `0.67 -> 0.802`), preventing official high-shift schedules from over-noising light retouches (`#177`).
pub fn denoiseStartSigma(denoise: f32) f32 {
    const d = std.math.clamp(denoise, 0.05, 1.0);
    if (d >= 1.0) return 1.0;
    const mu: f32 = @exp(@as(f32, 0.69));
    return (mu * d) / (1.0 + (mu - 1.0) * d);
}

/// Builds a strictly decreasing `img2img` / polish sigma schedule starting at `denoiseStartSigma(denoise)`
/// and descending cleanly to `0.0` (`#177`).
/// - For light retouches (`sigma_start <= 0.60`, e.g. `denoise = 0.32 -> sigma 0.484`), generates
///   `2..4` evenly balanced Euler steps down to `0.0` so the edit stays close to the source.
/// - For heavier edits (`sigma_start > 0.60`), starts at `sigma_start` and follows the remaining
///   points of `full_sigmas` strictly below `sigma_start` down to `0.0` (at least 2 steps).
pub fn buildDenoiseSigmas(
    gpa: Allocator,
    full_sigmas: []const f32,
    denoise: f32,
) error{OutOfMemory}![]f32 {
    if (full_sigmas.len <= 2 or denoise >= 1.0) {
        return try gpa.dupe(f32, full_sigmas);
    }
    const clamped = std.math.clamp(denoise, 0.05, 1.0);
    const sigma_start = @min(full_sigmas[0], denoiseStartSigma(clamped));

    if (sigma_start <= 0.60) {
        // 2..4 smooth steps from `sigma_start` down to `0.0` (e.g. denoise 0.32 -> 3 steps).
        const raw_n: usize = @intFromFloat(@round(@as(f64, clamped) * 8.0));
        const n_steps: usize = std.math.clamp(raw_n, 2, 4);
        const out = try gpa.alloc(f32, n_steps + 1);
        for (0..n_steps) |i| {
            const frac: f32 = 1.0 - @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n_steps));
            out[i] = sigma_start * frac;
        }
        out[n_steps] = 0.0;
        return out;
    }

    var list: std.ArrayList(f32) = .empty;
    errdefer list.deinit(gpa);
    try list.append(gpa, sigma_start);
    for (full_sigmas) |s| {
        if (s > 0.0 and s < sigma_start - 0.015) {
            try list.append(gpa, s);
        }
    }
    if (list.items.len < 2) {
        // Ensure at least 2 steps down to 0.0.
        try list.append(gpa, sigma_start * 0.5);
    }
    try list.append(gpa, 0.0);
    return try list.toOwnedSlice(gpa);
}

/// Named aspect-ratio / tier preset advertised in `GET /v1/capabilities` (`#177`).
pub const SizePreset = struct {
    aspect: []const u8,
    w: u32,
    h: u32,
    tier: []const u8,
};

/// Per-model image dimension constraints, native default, and official presets (`#177`).
pub const ModelSizeSpec = struct {
    multiple: u32 = 16,
    min_side: u32 = 256,
    max_side: u32 = 2048,
    max_pixels: u64 = 2048 * 2048,
    max_ratio: f32 = 6.0,
    default_w: u32 = 1024,
    default_h: u32 = 1024,
    presets: []const SizePreset = &.{},

    /// Resolves `(aspect, tier)` to a matching preset (`tier` defaults to `"full"`).
    pub fn findPreset(self: ModelSizeSpec, aspect: []const u8, tier: []const u8) ?SizePreset {
        for (self.presets) |p| {
            if (std.mem.eql(u8, p.aspect, aspect) and std.mem.eql(u8, p.tier, tier)) return p;
        }
        return null;
    }
};

/// Official 2K `full` + matching quarter-pixel `draft` presets for `Qwen-Image-2.1` & Turbo (`#177`).
pub const qwen21_presets = [_]SizePreset{
    .{ .aspect = "1:1", .w = 2048, .h = 2048, .tier = "full" },
    .{ .aspect = "1:1", .w = 1024, .h = 1024, .tier = "draft" },
    .{ .aspect = "4:3", .w = 2400, .h = 1792, .tier = "full" },
    .{ .aspect = "4:3", .w = 1200, .h = 896, .tier = "draft" },
    .{ .aspect = "3:4", .w = 1792, .h = 2400, .tier = "full" },
    .{ .aspect = "3:4", .w = 896, .h = 1200, .tier = "draft" },
    .{ .aspect = "3:2", .w = 2528, .h = 1696, .tier = "full" },
    .{ .aspect = "3:2", .w = 1264, .h = 848, .tier = "draft" },
    .{ .aspect = "2:3", .w = 1696, .h = 2528, .tier = "full" },
    .{ .aspect = "2:3", .w = 848, .h = 1264, .tier = "draft" },
    .{ .aspect = "16:9", .w = 2752, .h = 1536, .tier = "full" },
    .{ .aspect = "16:9", .w = 1376, .h = 768, .tier = "draft" },
    .{ .aspect = "9:16", .w = 1536, .h = 2752, .tier = "full" },
    .{ .aspect = "9:16", .w = 768, .h = 1376, .tier = "draft" },
};

/// Size limits and presets for `Qwen-Image-2.1` (Turbo and Base, `#177`).
/// `max_pixels = 4_300_800` matches `2400x1792` (largest of the 7 official 2K sizes);
/// `min_side = 256` (`16x16` latent grid) is the measured safe VAE/DiT minimum.
pub const qwen21_sizes: ModelSizeSpec = .{
    .multiple = 16,
    .min_side = 256,
    .max_side = 2752,
    .max_pixels = 4_300_800,
    .max_ratio = 6.0,
    .default_w = 2048,
    .default_h = 2048,
    .presets = &qwen21_presets,
};

/// Official `full` + matching quarter-pixel `draft` presets for `Ideogram 4.6` (`#177`).
pub const ideogram46_presets = [_]SizePreset{
    .{ .aspect = "1:1", .w = 1024, .h = 1024, .tier = "full" },
    .{ .aspect = "1:1", .w = 512, .h = 512, .tier = "draft" },
    .{ .aspect = "3:2", .w = 1536, .h = 1024, .tier = "full" },
    .{ .aspect = "3:2", .w = 768, .h = 512, .tier = "draft" },
    .{ .aspect = "2:3", .w = 1024, .h = 1536, .tier = "full" },
    .{ .aspect = "2:3", .w = 512, .h = 768, .tier = "draft" },
    .{ .aspect = "16:9", .w = 1920, .h = 1088, .tier = "full" },
    .{ .aspect = "16:9", .w = 960, .h = 544, .tier = "draft" },
    .{ .aspect = "9:16", .w = 1024, .h = 1792, .tier = "full" },
    .{ .aspect = "9:16", .w = 512, .h = 896, .tier = "draft" },
    .{ .aspect = "8:3", .w = 2048, .h = 768, .tier = "full" },
    .{ .aspect = "8:3", .w = 1024, .h = 384, .tier = "draft" },
    .{ .aspect = "4:1", .w = 1600, .h = 400, .tier = "full" },
    .{ .aspect = "4:1", .w = 1024, .h = 256, .tier = "draft" },
};

/// Size limits and presets for `Ideogram 4.6` (`#177`).
pub const ideogram46_sizes: ModelSizeSpec = .{
    .multiple = 16,
    .min_side = 256,
    .max_side = 2048,
    .max_pixels = 2048 * 2048,
    .max_ratio = 6.0,
    .default_w = 1024,
    .default_h = 1024,
    .presets = &ideogram46_presets,
};

/// Actionable dimension validation errors mapped to HTTP `400` `error.code` strings (`#177`).
pub const SizeError = error{
    SizeNotMultiple,
    SizeTooSmall,
    SizeTooLarge,
    RatioTooLong,
};

/// Validates `(width, height)` against a model's `ModelSizeSpec` (`#177`).
pub fn validateSize(spec: ModelSizeSpec, width: u32, height: u32) SizeError!void {
    if (width == 0 or height == 0 or (width % spec.multiple) != 0 or (height % spec.multiple) != 0) {
        return error.SizeNotMultiple;
    }
    if (width < spec.min_side or height < spec.min_side) {
        return error.SizeTooSmall;
    }
    const pixels: u64 = @as(u64, width) * height;
    if (width > spec.max_side or height > spec.max_side or pixels > spec.max_pixels) {
        return error.SizeTooLarge;
    }
    const long_side: f64 = @floatFromInt(@max(width, height));
    const short_side: f64 = @floatFromInt(@min(width, height));
    if (long_side / short_side > @as(f64, spec.max_ratio) + 1e-6) {
        return error.RatioTooLong;
    }
}

/// Returns the wire `error.code` string for a `SizeError` (`#177`).
pub fn sizeErrorCode(err: SizeError) []const u8 {
    return switch (err) {
        error.SizeNotMultiple => "size_not_multiple",
        error.SizeTooSmall => "size_too_small",
        error.SizeTooLarge => "size_too_large",
        error.RatioTooLong => "ratio_too_long",
    };
}

/// Formats an actionable human-readable message describing the violated model size limit (`#177`).
pub fn formatSizeErrorMessage(buf: []u8, spec: ModelSizeSpec, err: SizeError) []const u8 {
    return switch (err) {
        error.SizeNotMultiple => std.mem.print(buf, "width and height must be positive multiples of {d}", .{spec.multiple}) catch "size must be a multiple of 16",
        error.SizeTooSmall => std.mem.print(buf, "width and height must be at least {d} per side", .{spec.min_side}) catch "size too small",
        error.SizeTooLarge => std.mem.print(buf, "at most {d} per side and {d} pixels", .{ spec.max_side, spec.max_pixels }) catch "size too large",
        error.RatioTooLong => std.mem.print(buf, "aspect ratio exceeds model limit of {d:.1}:1", .{spec.max_ratio}) catch "aspect ratio too long",
    };
}

// ============================================================================
// Unit Tests (#177)
// ============================================================================

test "official Qwen-Image-2.1 Turbo 8-step sigmas and monotone interpolation at 4, 6, 12 steps (#177)" {
    const gpa = std.testing.allocator;

    const s8 = try computeQwen21TurboSigmas(gpa, 8);
    defer gpa.free(s8);
    try std.testing.expectEqualSlices(f32, &qwen21_turbo_official_sigmas, s8);

    for ([_]u32{ 4, 6, 12 }) |n| {
        const s = try computeQwen21TurboSigmas(gpa, n);
        defer gpa.free(s);
        try std.testing.expectEqual(@as(usize, n + 1), s.len);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), s[0], 1e-6);
        try std.testing.expectEqual(@as(f32, 0.0), s[n]);
        for (0..n) |i| {
            try std.testing.expect(s[i] > s[i + 1]);
        }
    }
}

test "official Qwen-Image-2.1 Base 40-step dynamic shift + shift_terminal 0.02 (#177)" {
    const gpa = std.testing.allocator;

    const s1k = try computeQwen21BaseSigmas(gpa, 40, 64, 64);
    defer gpa.free(s1k);
    try std.testing.expectEqual(@as(usize, 41), s1k.len);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), s1k[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.02), s1k[39], 1e-4);
    try std.testing.expectEqual(@as(f32, 0.0), s1k[40]);
    for (0..40) |i| try std.testing.expect(s1k[i] > s1k[i + 1]);

    // 2K (`128x128` latents) has higher dynamic shift mu than 512 (`32x32` latents).
    const s512 = try computeQwen21BaseSigmas(gpa, 40, 32, 32);
    defer gpa.free(s512);
    const s2k = try computeQwen21BaseSigmas(gpa, 40, 128, 128);
    defer gpa.free(s2k);
    try std.testing.expect(s2k[20] > s512[20]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.02), s2k[39], 1e-4);
}

test "denoise starting-sigma table matches legacy shift=0.69 polish strength on official 8-step Turbo (#177)" {
    const gpa = std.testing.allocator;
    const old_6 = try computeFlowMatchSigmas(gpa, 6, 0.69);
    defer gpa.free(old_6);
    const turbo_8 = try computeQwen21TurboSigmas(gpa, 8);
    defer gpa.free(turbo_8);

    // Table of old (6-step shift 0.69 truncation) vs new (starting-sigma on 8-step official Turbo):
    const cases = [_]struct { denoise: f32, old_start: f32, max_delta: f32 }{
        .{ .denoise = 0.20, .old_start = old_6[5], .max_delta = 0.06 }, // old ~0.285, new ~0.333
        .{ .denoise = 0.32, .old_start = old_6[4], .max_delta = 0.02 }, // old ~0.499, new ~0.484 (closer to source!)
        .{ .denoise = 0.50, .old_start = old_6[3], .max_delta = 0.01 }, // old ~0.666, new ~0.666
        .{ .denoise = 0.67, .old_start = old_6[2], .max_delta = 0.01 }, // old ~0.800, new ~0.802
        .{ .denoise = 0.85, .old_start = old_6[1], .max_delta = 0.02 }, // old ~0.909, new ~0.919
    };

    for (cases) |c| {
        const s = try buildDenoiseSigmas(gpa, turbo_8, c.denoise);
        defer gpa.free(s);
        try std.testing.expect(s.len >= 3); // at least 2 Euler steps
        try std.testing.expectEqual(@as(f32, 0.0), s[s.len - 1]);
        try std.testing.expect(@abs(s[0] - c.old_start) <= c.max_delta);
        for (0..s.len - 1) |i| try std.testing.expect(s[i] > s[i + 1]);
    }
    // Critical regression check: denoise 0.32 must NOT jump to 0.845!
    const s32 = try buildDenoiseSigmas(gpa, turbo_8, 0.32);
    defer gpa.free(s32);
    try std.testing.expect(s32[0] <= 0.50);
    try std.testing.expect(s32.len >= 3 and s32.len <= 5); // 2..4 steps
}

test "all official presets validate cleanly under their own model limits and error codes fire accurately (#177)" {
    for (qwen21_sizes.presets) |p| {
        try validateSize(qwen21_sizes, p.w, p.h);
    }
    for (ideogram46_sizes.presets) |p| {
        try validateSize(ideogram46_sizes, p.w, p.h);
    }

    // Qwen 16:9 2752x1536 valid on Qwen, rejected as size_too_large on Ideogram.
    try validateSize(qwen21_sizes, 2752, 1536);
    try std.testing.expectError(error.SizeTooLarge, validateSize(ideogram46_sizes, 2752, 1536));

    // Pixel cap enforced on Qwen (`2752x2048 = 5.63M > 4.30M`).
    try std.testing.expectError(error.SizeTooLarge, validateSize(qwen21_sizes, 2752, 2048));
    try std.testing.expectError(error.SizeNotMultiple, validateSize(qwen21_sizes, 1000, 1024));
    try std.testing.expectError(error.SizeTooSmall, validateSize(qwen21_sizes, 128, 128));
    try std.testing.expectError(error.RatioTooLong, validateSize(ideogram46_sizes, 2048, 256)); // 8:1 > 6:1

    try validateCustomSigmas(&.{ 1.0, 0.5, 0.0 });
    try std.testing.expectError(error.InvalidSigmas, validateCustomSigmas(&.{1.0}));
    try std.testing.expectError(error.InvalidSigmas, validateCustomSigmas(&.{ 1.1, 0.5, 0.0 }));
    try std.testing.expectError(error.InvalidSigmas, validateCustomSigmas(&.{ 0.5, 0.5, 0.0 }));
    try std.testing.expectError(error.InvalidSigmas, validateCustomSigmas(&.{ 0.8, 0.2, -0.1 }));

    try std.testing.expect(isTurboName("qwen-image-2.1-turbo"));
    try std.testing.expect(isTurboName("/models/qwen_image_2.1_turbo_int8_convrot.safetensors"));
    try std.testing.expect(!isTurboName("qwen-image-2.1"));
}
