//! Declarative per-model image configuration (paths, configurable steps/guidance limits,
//! and sibling Qwen-Image-2.1 Base checkpoint discovery, `#187`).

const std = @import("std");
const image_gen = @import("image_gen");
const config_io = @import("config_io.zig");

const Allocator = std.mem.Allocator;

/// Maximum number of image models registered simultaneously (`#111`, `#187`).
pub const max_image_models: usize = 4;

/// Optional per-model steps limit overrides in ZON/JSON config (`#187`).
pub const StepsLimitConfig = struct {
    min: ?u32 = null,
    max: ?u32 = null,
    default: ?u32 = null,

    /// Merges optional overrides onto `base` and validates `1 <= min <= default <= max <= 100`.
    pub fn resolve(self: StepsLimitConfig, base: image_gen.schedule.StepsLimits) error{InvalidConfig}!image_gen.schedule.StepsLimits {
        const eff: image_gen.schedule.StepsLimits = .{
            .min = self.min orelse base.min,
            .max = self.max orelse base.max,
            .default = self.default orelse base.default,
        };
        if (!eff.isValid()) return error.InvalidConfig;
        return eff;
    }

    /// Validates any explicitly supplied fields standalone (without needing model defaults).
    pub fn validateStandalone(self: StepsLimitConfig) error{InvalidConfig}!void {
        if (self.min) |lo| if (lo < 1 or lo > image_gen.schedule.max_custom_sigmas) return error.InvalidConfig;
        if (self.max) |hi| if (hi < 1 or hi > image_gen.schedule.max_custom_sigmas) return error.InvalidConfig;
        if (self.default) |def| if (def < 1 or def > image_gen.schedule.max_custom_sigmas) return error.InvalidConfig;
        if (self.min != null and self.max != null and self.min.? > self.max.?) return error.InvalidConfig;
        if (self.min != null and self.default != null and self.default.? < self.min.?) return error.InvalidConfig;
        if (self.max != null and self.default != null and self.default.? > self.max.?) return error.InvalidConfig;
    }
};

/// Optional per-model CFG guidance limit overrides in ZON/JSON config (`#187`).
pub const GuidanceLimitConfig = struct {
    min: ?f32 = null,
    max: ?f32 = null,
    default: ?f32 = null,

    /// Merges optional overrides onto `base` and validates `1.0 <= min <= default <= max <= 30.0`.
    pub fn resolve(self: GuidanceLimitConfig, base: image_gen.schedule.GuidanceLimits) error{InvalidConfig}!image_gen.schedule.GuidanceLimits {
        const eff: image_gen.schedule.GuidanceLimits = .{
            .min = self.min orelse base.min,
            .max = self.max orelse base.max,
            .default = self.default orelse base.default,
        };
        if (!eff.isValid()) return error.InvalidConfig;
        return eff;
    }

    /// Validates any explicitly supplied fields standalone (without needing model defaults).
    pub fn validateStandalone(self: GuidanceLimitConfig) error{InvalidConfig}!void {
        if (self.min) |lo| if (!std.math.isFinite(lo) or lo < 1.0 or lo > 30.0) return error.InvalidConfig;
        if (self.max) |hi| if (!std.math.isFinite(hi) or hi < 1.0 or hi > 30.0) return error.InvalidConfig;
        if (self.default) |def| if (!std.math.isFinite(def) or def < 1.0 or def > 30.0) return error.InvalidConfig;
        if (self.min != null and self.max != null and self.min.? > self.max.?) return error.InvalidConfig;
        if (self.min != null and self.default != null and self.default.? < self.min.?) return error.InvalidConfig;
        if (self.max != null and self.default != null and self.default.? > self.max.?) return error.InvalidConfig;
    }
};

/// Declarative entry inside `.image_models = .{ ... }` (`#187`).
/// `te`, `vae`, and `tokenizer` inherit top-level `image_te`, `image_vae`, `image_tokenizer` when omitted.
pub const ImageModelEntry = struct {
    id: ?[]const u8 = null,
    dit: []const u8,
    vae: ?[]const u8 = null,
    te: ?[]const u8 = null,
    tokenizer: ?[]const u8 = null,
    steps: ?StepsLimitConfig = null,
    guidance: ?GuidanceLimitConfig = null,
};

/// Expands `~/` prefixes on every path in `raw` into arena-owned slices.
pub fn expandEntries(
    alloc: Allocator,
    raw: []const ImageModelEntry,
    home_dir: ?[]const u8,
) Allocator.Error![]const ImageModelEntry {
    if (raw.len == 0) return &.{};
    const out = try alloc.alloc(ImageModelEntry, raw.len);
    for (raw, 0..) |e, i| {
        out[i] = .{
            .id = e.id,
            .dit = try config_io.expandTilde(alloc, e.dit, home_dir),
            .vae = if (e.vae) |v| try config_io.expandTilde(alloc, v, home_dir) else null,
            .te = if (e.te) |v| try config_io.expandTilde(alloc, v, home_dir) else null,
            .tokenizer = if (e.tokenizer) |v| try config_io.expandTilde(alloc, v, home_dir) else null,
            .steps = e.steps,
            .guidance = e.guidance,
        };
    }
    return out;
}

/// Validates `.image_models` entries against shared fallback paths and limit invariants (`#187`).
pub fn validateEntries(
    entries: []const ImageModelEntry,
    default_te: ?[]const u8,
    default_vae: ?[]const u8,
    default_tokenizer: ?[]const u8,
) error{InvalidConfig}!void {
    if (entries.len > max_image_models) return error.InvalidConfig;
    for (entries) |e| {
        if (e.dit.len == 0) return error.InvalidConfig;
        if ((e.te orelse default_te) == null) return error.InvalidConfig;
        if ((e.vae orelse default_vae) == null) return error.InvalidConfig;
        if ((e.tokenizer orelse default_tokenizer) == null) return error.InvalidConfig;
        if (e.steps) |s| try s.validateStandalone();
        if (e.guidance) |g| try g.validateStandalone();
    }
}

/// Resolves optional `StepsLimitConfig` / `GuidanceLimitConfig` overrides against a model's built-in defaults.
pub fn resolvePipelineLimits(
    is_ideogram: bool,
    is_turbo: bool,
    steps_ov: ?StepsLimitConfig,
    guidance_ov: ?GuidanceLimitConfig,
) error{InvalidConfig}!struct {
    steps: image_gen.schedule.StepsLimits,
    guidance: image_gen.schedule.GuidanceLimits,
} {
    const base_steps = if (is_ideogram)
        image_gen.schedule.ideogram46_steps_limits
    else if (is_turbo)
        image_gen.schedule.qwen21_turbo_steps_limits
    else
        image_gen.schedule.qwen21_base_steps_limits;

    const base_guid = if (is_ideogram)
        image_gen.schedule.ideogram46_guidance_limits
    else if (is_turbo)
        image_gen.schedule.qwen21_turbo_guidance_limits
    else
        image_gen.schedule.qwen21_base_guidance_limits;

    return .{
        .steps = if (steps_ov) |ov| try ov.resolve(base_steps) else base_steps,
        .guidance = if (guidance_ov) |ov| try ov.resolve(base_guid) else base_guid,
    };
}

/// Given a `Qwen-Image-2.1-Turbo` checkpoint path (e.g. `.../qwen_image_2.1_turbo_int8_convrot.safetensors`),
/// derives the sibling Base checkpoint path (`.../qwen_image_2.1_int8_convrot.safetensors`) and returns it
/// when the file exists on disk (`#187`). Returns `null` otherwise.
pub fn findSiblingQwen21Base(gpa: Allocator, io: std.Io, turbo_dit_path: []const u8) Allocator.Error!?[]u8 {
    const cand = (try deriveSiblingQwen21BasePath(gpa, turbo_dit_path)) orelse return null;
    errdefer gpa.free(cand);
    const exists = blk: {
        _ = std.Io.Dir.cwd().statFile(io, cand, .{}) catch break :blk false;
        break :blk true;
    };
    if (!exists) {
        gpa.free(cand);
        return null;
    }
    return cand;
}

/// Pure path derivation helper for `findSiblingQwen21Base` (`_turbo` / `-turbo` removed from basename).
pub fn deriveSiblingQwen21BasePath(gpa: Allocator, turbo_dit_path: []const u8) Allocator.Error!?[]u8 {
    const slash = std.mem.findScalarLast(u8, turbo_dit_path, '/');
    const dir_prefix = if (slash) |s| turbo_dit_path[0 .. s + 1] else "";
    const base = if (slash) |s| turbo_dit_path[s + 1 ..] else turbo_dit_path;
    if (!image_gen.schedule.isTurboName(base)) return null;

    const markers = [_][]const u8{ "_turbo", "-turbo" };
    for (markers) |m| {
        if (findIgnoreCase(base, m)) |idx| {
            const out = try gpa.alloc(u8, dir_prefix.len + base.len - m.len);
            @memcpy(out[0..dir_prefix.len], dir_prefix);
            @memcpy(out[dir_prefix.len .. dir_prefix.len + idx], base[0..idx]);
            @memcpy(out[dir_prefix.len + idx ..], base[idx + m.len ..]);
            return out;
        }
    }
    return null;
}

fn findIgnoreCase(haystack: []const u8, needle: []const u8) ?usize {
    if (needle.len == 0 or needle.len > haystack.len) return null;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return i;
    }
    return null;
}

test "deriveSiblingQwen21BasePath and limit overrides validation (#187)" {
    const gpa = std.testing.allocator;
    const p1 = (try deriveSiblingQwen21BasePath(gpa, "/models/qwen_image_2.1_turbo_int8_convrot.safetensors")).?;
    defer gpa.free(p1);
    try std.testing.expectEqualStrings("/models/qwen_image_2.1_int8_convrot.safetensors", p1);

    const p2 = (try deriveSiblingQwen21BasePath(gpa, "/models/Qwen-Image-2.1-Turbo.safetensors")).?;
    defer gpa.free(p2);
    try std.testing.expectEqualStrings("/models/Qwen-Image-2.1.safetensors", p2);

    try std.testing.expect((try deriveSiblingQwen21BasePath(gpa, "/models/ideogram_4.6_int8_convrot.safetensors")) == null);

    // Limit overrides merge cleanly and reject invalid ranges.
    const lims = try resolvePipelineLimits(false, false, .{ .min = 8, .max = 50, .default = 30 }, .{ .min = 1.0, .max = 4.0, .default = 2.0 });
    try std.testing.expectEqual(@as(u32, 8), lims.steps.min);
    try std.testing.expectEqual(@as(u32, 30), lims.steps.default);
    try std.testing.expectEqual(@as(u32, 50), lims.steps.max);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), lims.guidance.max, 1e-6);

    try std.testing.expectError(error.InvalidConfig, (StepsLimitConfig{ .min = 10, .max = 5 }).validateStandalone());
    try std.testing.expectError(error.InvalidConfig, (GuidanceLimitConfig{ .min = 0.5, .max = 2.0 }).validateStandalone());
    try std.testing.expectError(error.InvalidConfig, (GuidanceLimitConfig{ .min = 3.0, .max = 2.0 }).validateStandalone());
}
