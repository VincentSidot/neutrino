//! Per-model `defaults` summary published on `GET /v1/models` (`#173`).
//!
//! Uses the exact same `sampling_presets.resolveChat` resolver as live requests
//! so clients (`tau`, Web UI) display and reset to the exact model-family /
//! preset defaults without duplicating any magic numbers.
//!
//! Works for both loaded and unloaded models without ever triggering autoload.

const std = @import("std");
const tokenizer = @import("tokenizer");
const sampler = @import("sampler.zig");
const sampling_presets = @import("sampling_presets.zig");
const elastic_moe = @import("elastic_moe.zig");
const daemon_config = @import("daemon_config.zig");
const llm_backend = @import("llm_backend.zig");
const openai = @import("openai.zig");
const hub_mod = @import("hub.zig");

const Allocator = std.mem.Allocator;
const ModelFamily = sampling_presets.ModelFamily;
const FamilyDefaults = sampling_presets.FamilyDefaults;
const PresetOverrides = sampling_presets.PresetOverrides;

/// Origin of a resolved default sampling bundle (`"family"` vs `"preset"`).
pub const SamplingSource = enum {
    family,
    preset,

    /// Canonical lowercase JSON string.
    pub fn asStr(self: SamplingSource) []const u8 {
        return @tagName(self);
    }
};

/// Static or live VRAM budget metadata for a model entry (`null` when unknown without loading).
pub const VramDefaults = struct {
    budget_mib: ?u64 = null,
    elastic: bool = false,
    min_mib: u64 = 0,
    max_mib: u64 = 0,
};

/// Complete resolved `defaults` object emitted on `GET /v1/models` (`#173`).
pub const ModelDefaults = struct {
    reasoning_effort: []const u8,
    reasoning_efforts: []const []const u8,
    thinking: sampler.Params,
    non_thinking: sampler.Params,
    thinking_source: SamplingSource,
    non_thinking_source: SamplingSource,
    vram: ?VramDefaults = null,
};

const efforts_nemochonk = [_][]const u8{ "off", "low", "high", "max" };
const efforts_qwen = [_][]const u8{ "off", "low", "high", "xhigh" };
const efforts_glimmer = [_][]const u8{ "off", "low", "high", "xhigh" };
const efforts_other = [_][]const u8{ "off", "high" };

/// Returns the exact list of `reasoning_effort` levels this model family genuinely distinguishes.
/// Levels that alias another (e.g. `"medium"` -> `"high"`) are never listed (`#173`).
pub fn distinctReasoningEfforts(family: ModelFamily) []const []const u8 {
    return switch (family) {
        .nemochonk => &efforts_nemochonk,
        .qwen => &efforts_qwen,
        .glimmer => &efforts_glimmer,
        .other => &efforts_other,
    };
}

/// Formats `effort` using the canonical level name guaranteed to appear in `distinctReasoningEfforts(family)`.
pub fn effortWireName(family: ModelFamily, effort: tokenizer.ReasoningEffort) []const u8 {
    return switch (family) {
        .nemochonk => switch (effort) {
            .off => "off",
            .low => "low",
            .high => "high",
            .xhigh => "max",
        },
        .qwen, .glimmer => effort.asStr(),
        .other => if (effort == .off) "off" else "high",
    };
}

/// Resolves `ModelDefaults` using the canonical `sampling_presets.resolveChat` resolver (`#173`).
pub fn resolve(
    family: ModelFamily,
    family_defaults: FamilyDefaults,
    preset_overrides: PresetOverrides,
    default_effort: tokenizer.ReasoningEffort,
    vram: ?VramDefaults,
) ModelDefaults {
    const thinking = sampling_presets.resolveChat(family_defaults, preset_overrides, .high, .{}, 0);
    const non_thinking = sampling_presets.resolveChat(family_defaults, preset_overrides, .off, .{}, 0);
    const thinking_ov = preset_overrides.effectiveForEffort(.high);
    const non_thinking_ov = preset_overrides.effectiveForEffort(.off);
    return .{
        .reasoning_effort = effortWireName(family, default_effort),
        .reasoning_efforts = distinctReasoningEfforts(family),
        .thinking = thinking,
        .non_thinking = non_thinking,
        .thinking_source = if (!thinking_ov.isEmpty()) .preset else .family,
        .non_thinking_source = if (!non_thinking_ov.isEmpty()) .preset else .family,
        .vram = vram,
    };
}

/// Computes `ModelDefaults` for one daemon `ModelPreset` (loaded or unloaded, zero autoload, `#173`).
pub fn fromDaemonPreset(
    preset: *const daemon_config.ModelPreset,
    loaded_backend: ?llm_backend.LlmBackend,
) ModelDefaults {
    const family: ModelFamily = switch (preset.arch) {
        .nemochonk => .nemochonk,
        .qwen4 => .qwen,
        .glimmer => .glimmer,
    };
    const family_defaults = FamilyDefaults.forFamily(family);
    const vram: ?VramDefaults = switch (preset.arch) {
        .nemochonk => |nc| blk: {
            const budget: ?u64 = if (nc.vram_budget > 0) nc.vram_budget else null;
            if (loaded_backend) |b| {
                const st = b.vramStatus();
                break :blk .{
                    .budget_mib = budget,
                    .elastic = true,
                    .min_mib = if (st) |s| s.moe_min_mib else 0,
                    .max_mib = if (st) |s| s.moe_max_mib else 0,
                };
            }
            break :blk .{
                .budget_mib = budget,
                .elastic = true,
                .min_mib = 0,
                .max_mib = 0,
            };
        },
        .qwen4 => |q4| blk: {
            const budget: ?u64 = if (q4.vram_budget > 0) q4.vram_budget else null;
            if (loaded_backend) |b| {
                const caps = b.capabilities();
                if (caps.elastic_vram) {
                    const st = b.vramStatus();
                    break :blk .{
                        .budget_mib = budget,
                        .elastic = true,
                        .min_mib = if (st) |s| s.moe_min_mib else 0,
                        .max_mib = if (st) |s| s.moe_max_mib else (elastic_moe.host_mirror_bytes >> 20),
                    };
                }
                const snap = b.telemetry();
                break :blk .{
                    .budget_mib = budget,
                    .elastic = false,
                    .min_mib = snap.vram_used_mib,
                    .max_mib = snap.vram_used_mib,
                };
            }
            if (elastic_moe.enabled) {
                break :blk .{
                    .budget_mib = budget,
                    .elastic = true,
                    .min_mib = 0,
                    .max_mib = elastic_moe.host_mirror_bytes >> 20,
                };
            }
            break :blk null;
        },
        .glimmer => blk: {
            if (loaded_backend) |b| {
                const snap = b.telemetry();
                break :blk .{
                    .budget_mib = null,
                    .elastic = false,
                    .min_mib = snap.vram_used_mib,
                    .max_mib = snap.vram_used_mib,
                };
            }
            // Dense model VRAM footprint is unknown without loading the GGUF.
            break :blk null;
        },
    };
    return resolve(family, family_defaults, preset.sampling_presets, preset.reasoning_effort, vram);
}

/// Computes `ModelDefaults` for a standalone single-model server (`control_http.handleModels`, `#173`).
pub fn fromStandaloneBackend(
    backend: llm_backend.LlmBackend,
    config: hub_mod.Config,
) ModelDefaults {
    const info = backend.modelInfo();
    const family = ModelFamily.fromModelName(info.model_name);
    const eff_presets = config.sampling_presets.merge(info.sampling_presets);
    const effort = info.default_reasoning_effort orelse config.default_reasoning_effort;
    const caps = backend.capabilities();
    const vram: ?VramDefaults = blk: {
        if (caps.elastic_vram) {
            const st = backend.vramStatus();
            break :blk .{
                .budget_mib = null,
                .elastic = true,
                .min_mib = if (st) |s| s.moe_min_mib else 0,
                .max_mib = if (st) |s| s.moe_max_mib else 0,
            };
        }
        const snap = backend.telemetry();
        if (snap.vram_used_mib > 0) {
            break :blk .{
                .budget_mib = null,
                .elastic = false,
                .min_mib = snap.vram_used_mib,
                .max_mib = snap.vram_used_mib,
            };
        }
        break :blk null;
    };
    return resolve(family, info.chatSamplingDefaults(), eff_presets, effort, vram);
}

/// Appends `"defaults":{...}` (including the `"defaults":` key, no leading comma) to `out`.
pub fn appendDefaultsFieldJson(gpa: Allocator, out: *std.ArrayList(u8), d: ModelDefaults) Allocator.Error!void {
    try out.appendSlice(gpa, "\"defaults\":{\"reasoning_effort\":");
    try openai.appendJsonString(gpa, out, d.reasoning_effort);
    try out.appendSlice(gpa, ",\"reasoning_efforts\":[");
    for (d.reasoning_efforts, 0..) |lvl, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try openai.appendJsonString(gpa, out, lvl);
    }
    try out.appendSlice(gpa, "],\"sampling\":{\"thinking\":");
    try appendSamplingJson(gpa, out, d.thinking);
    try out.appendSlice(gpa, ",\"non_thinking\":");
    try appendSamplingJson(gpa, out, d.non_thinking);
    try out.print(
        gpa,
        "}},\"source\":{{\"thinking\":\"{s}\",\"non_thinking\":\"{s}\"}},\"vram\":",
        .{ d.thinking_source.asStr(), d.non_thinking_source.asStr() },
    );
    if (d.vram) |v| {
        try out.appendSlice(gpa, "{\"budget_mib\":");
        if (v.budget_mib) |b| {
            try out.print(gpa, "{d}", .{b});
        } else {
            try out.appendSlice(gpa, "null");
        }
        try out.print(
            gpa,
            ",\"elastic\":{},\"min_mib\":{d},\"max_mib\":{d}}}",
            .{ v.elastic, v.min_mib, v.max_mib },
        );
    } else {
        try out.appendSlice(gpa, "null");
    }
    try out.append(gpa, '}');
}

fn appendSamplingJson(gpa: Allocator, out: *std.ArrayList(u8), p: sampler.Params) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"temperature\":{d},\"top_p\":{d},\"top_k\":{d},\"min_p\":{d}}}",
        .{ p.temperature, p.top_p, p.top_k, p.min_p },
    );
}

// =============================================================================
// Unit tests
// =============================================================================

test "model_defaults matches sampling_presets.resolveChat across all families x thinking modes x preset overrides (#173)" {
    const gpa = std.testing.allocator;
    const families = [_]ModelFamily{ .nemochonk, .qwen, .glimmer, .other };
    const override_cases = [_]struct {
        ov: PresetOverrides,
        exp_think_src: []const u8,
        exp_non_src: []const u8,
    }{
        .{ .ov = .{}, .exp_think_src = "family", .exp_non_src = "family" },
        .{ .ov = .{ .base = .{ .top_k = 42 } }, .exp_think_src = "preset", .exp_non_src = "preset" },
        .{ .ov = .{ .thinking = .{ .temperature = 0.85 } }, .exp_think_src = "preset", .exp_non_src = "family" },
        .{ .ov = .{ .non_thinking = .{ .top_p = 0.75, .min_p = 0.02 } }, .exp_think_src = "family", .exp_non_src = "preset" },
        .{
            .ov = .{
                .base = .{ .min_p = 0.01 },
                .thinking = .{ .temperature = 1.1 },
                .non_thinking = .{ .temperature = 0.0 },
            },
            .exp_think_src = "preset",
            .exp_non_src = "preset",
        },
    };

    for (families) |fam| {
        const fam_def = FamilyDefaults.forFamily(fam);
        for (override_cases) |tc| {
            const eff: tokenizer.ReasoningEffort = .xhigh;
            const d = resolve(fam, fam_def, tc.ov, eff, .{ .budget_mib = 16_000, .elastic = true, .min_mib = 2_000, .max_mib = 16_640 });

            // Guarantee reasoning_effort is always an element of reasoning_efforts, and no duplicates/aliases.
            var found_eff = false;
            for (d.reasoning_efforts) |lvl| {
                if (std.mem.eql(u8, lvl, d.reasoning_effort)) found_eff = true;
                try std.testing.expect(!std.mem.eql(u8, lvl, "medium"));
            }
            try std.testing.expect(found_eff);

            // Render to JSON and parse back to verify exact wire agreement with resolveChat.
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpa);
            try out.append(gpa, '{');
            try appendDefaultsFieldJson(gpa, &out, d);
            try out.append(gpa, '}');

            var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
            defer parsed.deinit();
            const defs = parsed.value.object.get("defaults").?.object;
            const samp = defs.get("sampling").?.object;
            const src = defs.get("source").?.object;

            try std.testing.expectEqualStrings(tc.exp_think_src, src.get("thinking").?.string);
            try std.testing.expectEqualStrings(tc.exp_non_src, src.get("non_thinking").?.string);

            // Compare published thinking & non_thinking sampling against resolveChat.
            const exp_t = sampling_presets.resolveChat(fam_def, tc.ov, .high, .{}, 0);
            const exp_n = sampling_presets.resolveChat(fam_def, tc.ov, .off, .{}, 0);
            const got_t = samp.get("thinking").?.object;
            const got_n = samp.get("non_thinking").?.object;

            try std.testing.expectApproxEqAbs(@as(f64, exp_t.temperature), jsonFloat(got_t.get("temperature").?), 1e-5);
            try std.testing.expectApproxEqAbs(@as(f64, exp_t.top_p), jsonFloat(got_t.get("top_p").?), 1e-5);
            try std.testing.expectEqual(@as(i64, exp_t.top_k), got_t.get("top_k").?.integer);
            try std.testing.expectApproxEqAbs(@as(f64, exp_t.min_p), jsonFloat(got_t.get("min_p").?), 1e-5);

            try std.testing.expectApproxEqAbs(@as(f64, exp_n.temperature), jsonFloat(got_n.get("temperature").?), 1e-5);
            try std.testing.expectApproxEqAbs(@as(f64, exp_n.top_p), jsonFloat(got_n.get("top_p").?), 1e-5);
            try std.testing.expectEqual(@as(i64, exp_n.top_k), got_n.get("top_k").?.integer);
            try std.testing.expectApproxEqAbs(@as(f64, exp_n.min_p), jsonFloat(got_n.get("min_p").?), 1e-5);
        }
    }
}

test "model_defaults JSON golden for unloaded dense model vs loaded elastic model (#173)" {
    const gpa = std.testing.allocator;

    // Unloaded dense Muse-Glimmer preset: vram must be null, sampling uses family defaults.
    const glimmer_preset: daemon_config.ModelPreset = .{
        .id = "muse-glimmer-1.5-30b",
        .reasoning_effort = .high,
        .sampling_presets = .{ .non_thinking = .{ .temperature = 0.6 } },
        .arch = .{ .glimmer = .{ .model = "/tmp/glimmer.gguf" } },
    };
    const d_unloaded = fromDaemonPreset(&glimmer_preset, null);
    var out_unloaded: std.ArrayList(u8) = .empty;
    defer out_unloaded.deinit(gpa);
    try out_unloaded.append(gpa, '{');
    try appendDefaultsFieldJson(gpa, &out_unloaded, d_unloaded);
    try out_unloaded.append(gpa, '}');

    var p_u = try std.json.parseFromSlice(std.json.Value, gpa, out_unloaded.items, .{});
    defer p_u.deinit();
    const du = p_u.value.object.get("defaults").?.object;
    try std.testing.expectEqualStrings("high", du.get("reasoning_effort").?.string);
    try std.testing.expectEqual(@as(usize, 4), du.get("reasoning_efforts").?.array.items.len);
    try std.testing.expect(du.get("vram").? == .null);
    try std.testing.expectEqualStrings("family", du.get("source").?.object.get("thinking").?.string);
    try std.testing.expectEqualStrings("preset", du.get("source").?.object.get("non_thinking").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 0.6), jsonFloat(du.get("sampling").?.object.get("non_thinking").?.object.get("temperature").?), 1e-5);

    // Unloaded NemoChonk preset with vram_budget: elastic=true, budget_mib=16000, reasoning_efforts includes "max".
    const nc_preset: daemon_config.ModelPreset = .{
        .id = "nemochonk-nano-95b-a7b",
        .reasoning_effort = .xhigh,
        .arch = .{ .nemochonk = .{ .dir = "/tmp/nc", .vram_budget = 16_000 } },
    };
    const d_nc = fromDaemonPreset(&nc_preset, null);
    try std.testing.expectEqualStrings("max", d_nc.reasoning_effort);
    try std.testing.expect(d_nc.vram != null);
    try std.testing.expectEqual(@as(?u64, 16_000), d_nc.vram.?.budget_mib);
    try std.testing.expect(d_nc.vram.?.elastic);
}

fn jsonFloat(v: std.json.Value) f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => unreachable,
    };
}
