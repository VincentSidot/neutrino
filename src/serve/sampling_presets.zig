//! 3-level sampling parameter resolution (`temperature`, `top_p`, `top_k`, `min_p`)
//! for `/v1/chat/completions` and `/v1/completions` (`#169`).
//!
//! Resolution precedence per field (highest to lowest):
//! 1. **Explicit HTTP request field** (`ChatRequest` / `CompletionRequest`) —
//!    always wins when present, including explicit `temperature = 0.0` (which
//!    preserves the 0-copy GPU greedy fast path).
//! 2. **Model preset `.zon` override** (`configs/models.d/*.zon` & `FileConfig`) —
//!    mode-specific (`.sampling_thinking` / `.sampling_non_thinking`) beats
//!    mode-agnostic (`.sampling`).
//! 3. **Built-in model-family × `reasoning_effort` default** (declared in
//!    `ServeSpec` and model backends):
//!    - NemoChonk-Nano-95B (Mistral Large 5): thinking -> `temp=1.0, top_p=0.95, top_k=0, min_p=0.005`;
//!      non-thinking (`off`/`none`) -> `temp=0.7, top_p=0.95, top_k=0, min_p=0.005`.
//!    - Qwen4-35B-A3B (and Qwen3/Qwen4): thinking -> `temp=1.0, top_p=0.95, top_k=20`;
//!      non-thinking (`off`/`none`) -> `temp=0.7, top_p=0.8, top_k=20`.
//!    - Muse-Glimmer-1.5-30B: thinking -> `temp=1.0, top_p=0.95, top_k=64`;
//!      non-thinking -> `temp=0.7, top_p=0.95, top_k=64`.
//!    - Other models: thinking -> `temp=1.0, top_p=0.95, top_k=40`;
//!      non-thinking -> `temp=0.7, top_p=0.95, top_k=40`.

const std = @import("std");
const tokenizer = @import("tokenizer");
const sampler = @import("sampler.zig");

const log = std.log.scoped(.serve);

/// Partial sampling override accepted in `.zon`/`.json` configs and HTTP requests (`#169`).
///
/// Every field is optional; omitted (`null`) fields fall through to the next
/// precedence layer. Explicit `temperature = 0.0` is preserved and triggers the
/// deterministic GPU greedy fast path.
pub const SamplingOverride = struct {
    /// Softmax temperature override (`0.0` selects deterministic greedy argmax).
    temperature: ?f32 = null,
    /// Nucleus probability threshold in `(0, 1]`.
    top_p: ?f32 = null,
    /// Top-K candidate shortlist (`0` = disabled; `1` = greedy).
    top_k: ?u32 = null,
    /// Min-P relative probability cutoff in `[0, 1)` (`0.0` = disabled).
    min_p: ?f32 = null,

    /// True when no sampling field is overridden.
    pub fn isEmpty(self: SamplingOverride) bool {
        return self.temperature == null and
            self.top_p == null and
            self.top_k == null and
            self.min_p == null;
    }

    /// Overlays non-null fields from `self` onto `base`, preserving `base.seed`.
    pub fn applyTo(self: SamplingOverride, base: sampler.Params) sampler.Params {
        return .{
            .temperature = self.temperature orelse base.temperature,
            .top_p = self.top_p orelse base.top_p,
            .top_k = self.top_k orelse base.top_k,
            .min_p = self.min_p orelse base.min_p,
            .seed = base.seed,
        };
    }

    /// Merges two overrides so non-null fields in `upper` win over `lower`.
    pub fn merge(lower: SamplingOverride, upper: SamplingOverride) SamplingOverride {
        return .{
            .temperature = upper.temperature orelse lower.temperature,
            .top_p = upper.top_p orelse lower.top_p,
            .top_k = upper.top_k orelse lower.top_k,
            .min_p = upper.min_p orelse lower.min_p,
        };
    }
};

/// Level-2 sampling override bundle from a model preset or server `.zon` config (`#169`).
///
/// Resolution order within Level 2:
///   mode-specific (`thinking` / `non_thinking`) > mode-agnostic (`base`).
pub const PresetOverrides = struct {
    /// Mode-agnostic override (`.sampling` in `.zon`).
    base: SamplingOverride = .{},
    /// Thinking-mode override (`.sampling_thinking` in `.zon`, `reasoning_effort != .off`).
    thinking: SamplingOverride = .{},
    /// Non-thinking-mode override (`.sampling_non_thinking` in `.zon`, `reasoning_effort == .off`).
    non_thinking: SamplingOverride = .{},

    /// True when none of `base`, `thinking`, or `non_thinking` set any field.
    pub fn isEmpty(self: PresetOverrides) bool {
        return self.base.isEmpty() and self.thinking.isEmpty() and self.non_thinking.isEmpty();
    }

    /// Returns the effective Level-2 override for `effort` (`mode-specific > base`).
    pub fn effectiveForEffort(self: PresetOverrides, effort: tokenizer.ReasoningEffort) SamplingOverride {
        const mode_ov = if (effort == .off) self.non_thinking else self.thinking;
        return self.base.merge(mode_ov);
    }

    /// Merges two preset override sets so `upper` (per-model preset) wins over `lower` (server config).
    pub fn merge(lower: PresetOverrides, upper: PresetOverrides) PresetOverrides {
        return .{
            .base = lower.base.merge(upper.base),
            .thinking = lower.thinking.merge(upper.thinking),
            .non_thinking = lower.non_thinking.merge(upper.non_thinking),
        };
    }
};

/// Built-in model families with tuned thinking / non-thinking sampling defaults (`#169`).
pub const ModelFamily = enum {
    /// NemoChonk-Nano-95B / Mistral Large 5.
    nemochonk,
    /// Qwen3 / Qwen4 family (including Qwen4-35B-A3B).
    qwen,
    /// Muse-Glimmer-1.5-30B.
    glimmer,
    /// Generic / other models.
    other,

    /// Infers a `ModelFamily` from a model identifier via case-insensitive substring match.
    pub fn fromModelName(model_name: []const u8) ModelFamily {
        if (containsIgnoreCase(model_name, "nemochonk") or
            containsIgnoreCase(model_name, "mistral-large-5") or
            containsIgnoreCase(model_name, "mistral_large_5"))
        {
            return .nemochonk;
        }
        if (containsIgnoreCase(model_name, "qwen4") or
            containsIgnoreCase(model_name, "qwen3") or
            containsIgnoreCase(model_name, "qwen-4") or
            containsIgnoreCase(model_name, "qwen-3"))
        {
            return .qwen;
        }
        if (containsIgnoreCase(model_name, "glimmer")) {
            return .glimmer;
        }
        return .other;
    }
};

/// Built-in Level-3 sampling defaults split by thinking vs non-thinking mode (`#169`).
pub const FamilyDefaults = struct {
    /// Defaults when `reasoning_effort != .off` (`low` / `medium` / `high` / `xhigh` / `max`).
    thinking: sampler.Params,
    /// Defaults when `reasoning_effort == .off` (`off` / `none`).
    non_thinking: sampler.Params,

    /// NemoChonk-Nano-95B (Mistral Large 5) defaults.
    pub const nemochonk: FamilyDefaults = .{
        .thinking = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0, .min_p = 0.005, .seed = 0 },
        .non_thinking = .{ .temperature = 0.7, .top_p = 0.95, .top_k = 0, .min_p = 0.005, .seed = 0 },
    };

    /// Qwen3 / Qwen4 family defaults (Qwen4-35B-A3B).
    pub const qwen: FamilyDefaults = .{
        .thinking = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 20, .min_p = 0.0, .seed = 0 },
        .non_thinking = .{ .temperature = 0.7, .top_p = 0.8, .top_k = 20, .min_p = 0.0, .seed = 0 },
    };

    /// Muse-Glimmer-1.5-30B defaults.
    pub const glimmer: FamilyDefaults = .{
        .thinking = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 64, .min_p = 0.0, .seed = 0 },
        .non_thinking = .{ .temperature = 0.7, .top_p = 0.95, .top_k = 64, .min_p = 0.0, .seed = 0 },
    };

    /// Sensible non-greedy defaults for any other model family.
    pub const other: FamilyDefaults = .{
        .thinking = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 40, .min_p = 0.0, .seed = 0 },
        .non_thinking = .{ .temperature = 0.7, .top_p = 0.95, .top_k = 40, .min_p = 0.0, .seed = 0 },
    };

    /// Returns built-in defaults for `family`.
    pub fn forFamily(family: ModelFamily) FamilyDefaults {
        return switch (family) {
            .nemochonk => nemochonk,
            .qwen => qwen,
            .glimmer => glimmer,
            .other => other,
        };
    }

    /// Returns built-in defaults inferred from `model_name`.
    pub fn forModelName(model_name: []const u8) FamilyDefaults {
        return forFamily(ModelFamily.fromModelName(model_name));
    }

    /// Selects `thinking` or `non_thinking` defaults for `effort`.
    pub fn forEffort(self: FamilyDefaults, effort: tokenizer.ReasoningEffort) sampler.Params {
        return if (effort == .off) self.non_thinking else self.thinking;
    }
};

/// Resolves per-request `/v1/chat/completions` sampling parameters across all 3 levels (`#169`):
/// 1. Explicit HTTP request fields (`request`) — always wins when present (including `0.0`).
/// 2. Model preset `.zon` override (`preset`: mode-specific > mode-agnostic).
/// 3. Built-in model-family × `reasoning_effort` default (`family_defaults`).
pub fn resolveChat(
    family_defaults: FamilyDefaults,
    preset: PresetOverrides,
    effort: tokenizer.ReasoningEffort,
    request: SamplingOverride,
    seed: u64,
) sampler.Params {
    const level3 = family_defaults.forEffort(effort);
    const level2 = preset.effectiveForEffort(effort).applyTo(level3);
    var out = request.applyTo(level2);
    out.seed = seed;
    return out;
}

/// Resolves per-request `/v1/completions` sampling parameters (`request > preset_base > base_defaults`).
pub fn resolveCompletion(
    base_defaults: sampler.Params,
    preset_base: SamplingOverride,
    request: SamplingOverride,
    seed: u64,
) sampler.Params {
    const level2 = preset_base.applyTo(base_defaults);
    var out = request.applyTo(level2);
    out.seed = seed;
    return out;
}

/// Validates a single `SamplingOverride` block parsed from a `.zon` or `.json` config file.
pub fn validateOverride(
    ov: SamplingOverride,
    label: []const u8,
    field_name: []const u8,
    log_errors: bool,
) error{InvalidConfig}!void {
    if (ov.temperature) |t| {
        if (!std.math.isFinite(t) or t < 0.0) {
            if (log_errors) log.err("{s}: {s}.temperature ({d}) must be finite and >= 0.0", .{ label, field_name, t });
            return error.InvalidConfig;
        }
    }
    if (ov.top_p) |tp| {
        if (!std.math.isFinite(tp) or tp <= 0.0 or tp > 1.0) {
            if (log_errors) log.err("{s}: {s}.top_p ({d}) must be in (0.0, 1.0]", .{ label, field_name, tp });
            return error.InvalidConfig;
        }
    }
    if (ov.min_p) |mp| {
        if (!std.math.isFinite(mp) or mp < 0.0 or mp >= 1.0) {
            if (log_errors) log.err("{s}: {s}.min_p ({d}) must be in [0.0, 1.0)", .{ label, field_name, mp });
            return error.InvalidConfig;
        }
    }
}

/// Validates all three optional sampling override blocks in `presets`.
pub fn validatePresets(
    presets: PresetOverrides,
    label: []const u8,
    log_errors: bool,
) error{InvalidConfig}!void {
    try validateOverride(presets.base, label, "sampling", log_errors);
    try validateOverride(presets.thinking, label, "sampling_thinking", log_errors);
    try validateOverride(presets.non_thinking, label, "sampling_non_thinking", log_errors);
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

// =============================================================================
// Unit tests
// =============================================================================

test "Level 3 model-family x reasoning_effort defaults cover NemoChonk, Qwen3/4, Glimmer, and other (#169)" {
    // NemoChonk-Nano-95B (Mistral Large 5)
    try std.testing.expectEqual(ModelFamily.nemochonk, ModelFamily.fromModelName("nemochonk-nano-95b-a7b"));
    try std.testing.expectEqual(ModelFamily.nemochonk, ModelFamily.fromModelName("Mistral-Large-5-Nano"));
    for ([_]tokenizer.ReasoningEffort{ .low, .high, .xhigh }) |eff| {
        const p = resolveChat(FamilyDefaults.nemochonk, .{}, eff, .{}, 123);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), p.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.95), p.top_p, 1e-6);
        try std.testing.expectEqual(@as(u32, 0), p.top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.005), p.min_p, 1e-6);
        try std.testing.expectEqual(@as(u64, 123), p.seed);
        try std.testing.expect(!p.isGreedy());
    }
    {
        const p = resolveChat(FamilyDefaults.nemochonk, .{}, .off, .{}, 123);
        try std.testing.expectApproxEqAbs(@as(f32, 0.7), p.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.95), p.top_p, 1e-6);
        try std.testing.expectEqual(@as(u32, 0), p.top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.005), p.min_p, 1e-6);
        try std.testing.expect(!p.isGreedy());
    }

    // Qwen4-35B-A3B and Qwen3/Qwen4 family
    try std.testing.expectEqual(ModelFamily.qwen, ModelFamily.fromModelName("qwen4-35b-a3b"));
    try std.testing.expectEqual(ModelFamily.qwen, ModelFamily.fromModelName("Qwen3-32B-Instruct"));
    for ([_]tokenizer.ReasoningEffort{ .low, .high, .xhigh }) |eff| {
        const p = resolveChat(FamilyDefaults.qwen, .{}, eff, .{}, 7);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), p.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.95), p.top_p, 1e-6);
        try std.testing.expectEqual(@as(u32, 20), p.top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), p.min_p, 1e-6);
        try std.testing.expect(!p.isGreedy());
    }
    {
        const p = resolveChat(FamilyDefaults.qwen, .{}, .off, .{}, 7);
        try std.testing.expectApproxEqAbs(@as(f32, 0.7), p.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.8), p.top_p, 1e-6);
        try std.testing.expectEqual(@as(u32, 20), p.top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), p.min_p, 1e-6);
        try std.testing.expect(!p.isGreedy());
    }

    // Other / generic models: non-greedy 1.0 when thinking, 0.7 when non-thinking
    try std.testing.expectEqual(ModelFamily.other, ModelFamily.fromModelName("llama-4-scout"));
    const other_think = resolveChat(FamilyDefaults.forModelName("llama-4-scout"), .{}, .high, .{}, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), other_think.temperature, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), other_think.top_p, 1e-6);
    try std.testing.expect(!other_think.isGreedy());

    const other_non = resolveChat(FamilyDefaults.forModelName("llama-4-scout"), .{}, .off, .{}, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), other_non.temperature, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), other_non.top_p, 1e-6);
    try std.testing.expect(!other_non.isGreedy());
}

test "3-level sampling precedence: HTTP request > preset mode > preset base > family default, plus explicit 0.0 (#169)" {
    const preset: PresetOverrides = .{
        .base = .{ .top_k = 32, .min_p = 0.02 },
        .thinking = .{ .temperature = 0.9, .top_p = 0.92 },
        .non_thinking = .{ .temperature = 0.55 },
    };

    // Level 2 thinking: thinking override beats base beats family default
    const p_think = resolveChat(FamilyDefaults.qwen, preset, .high, .{}, 99);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9), p_think.temperature, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.92), p_think.top_p, 1e-6);
    try std.testing.expectEqual(@as(u32, 32), p_think.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.02), p_think.min_p, 1e-6);
    try std.testing.expectEqual(@as(u64, 99), p_think.seed);

    // Level 2 non-thinking: non_thinking.temperature wins, top_p falls through to Qwen non-thinking 0.8
    const p_non = resolveChat(FamilyDefaults.qwen, preset, .off, .{}, 99);
    try std.testing.expectApproxEqAbs(@as(f32, 0.55), p_non.temperature, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), p_non.top_p, 1e-6);
    try std.testing.expectEqual(@as(u32, 32), p_non.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.02), p_non.min_p, 1e-6);

    // Level 1 partial request override beats Level 2 & Level 3 only on specified fields
    const p_req = resolveChat(FamilyDefaults.qwen, preset, .high, .{
        .temperature = 0.35,
        .min_p = 0.05,
    }, 42);
    try std.testing.expectApproxEqAbs(@as(f32, 0.35), p_req.temperature, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.92), p_req.top_p, 1e-6);
    try std.testing.expectEqual(@as(u32, 32), p_req.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), p_req.min_p, 1e-6);

    // Explicit temperature = 0.0 in HTTP request ALWAYS wins and triggers GPU greedy fast path!
    const p_greedy = resolveChat(FamilyDefaults.nemochonk, preset, .high, .{ .temperature = 0.0 }, 42);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), p_greedy.temperature, 1e-6);
    try std.testing.expect(p_greedy.isGreedy());

    // Explicit top_k = 1 in HTTP request also selects greedy fast path
    const p_top1 = resolveChat(FamilyDefaults.qwen, preset, .high, .{ .top_k = 1 }, 42);
    try std.testing.expectEqual(@as(u32, 1), p_top1.top_k);
    try std.testing.expect(p_top1.isGreedy());

    // Preset explicit temperature = 0.0 makes non-thinking greedy while thinking remains stochastic
    const greedy_non_preset: PresetOverrides = .{
        .non_thinking = .{ .temperature = 0.0 },
    };
    const p_non_greedy = resolveChat(FamilyDefaults.qwen, greedy_non_preset, .off, .{}, 1);
    try std.testing.expect(p_non_greedy.isGreedy());
    const p_think_stoch = resolveChat(FamilyDefaults.qwen, greedy_non_preset, .high, .{}, 1);
    try std.testing.expect(!p_think_stoch.isGreedy());
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), p_think_stoch.temperature, 1e-6);
}

test "validatePresets rejects out-of-range temperature, top_p, and min_p while accepting greedy 0.0 (#169)" {
    try validatePresets(.{
        .base = .{ .temperature = 0.0, .top_p = 1.0, .top_k = 0, .min_p = 0.0 },
        .thinking = .{ .temperature = 1.2, .top_p = 0.95, .top_k = 20, .min_p = 0.05 },
        .non_thinking = .{ .temperature = 0.7, .top_p = 0.8, .top_k = 20, .min_p = 0.0 },
    }, "test", false);

    try std.testing.expectError(error.InvalidConfig, validatePresets(.{ .base = .{ .temperature = -0.1 } }, "test", false));
    try std.testing.expectError(error.InvalidConfig, validatePresets(.{ .base = .{ .temperature = std.math.nan(f32) } }, "test", false));
    try std.testing.expectError(error.InvalidConfig, validatePresets(.{ .thinking = .{ .top_p = 0.0 } }, "test", false));
    try std.testing.expectError(error.InvalidConfig, validatePresets(.{ .thinking = .{ .top_p = 1.01 } }, "test", false));
    try std.testing.expectError(error.InvalidConfig, validatePresets(.{ .non_thinking = .{ .min_p = -0.01 } }, "test", false));
    try std.testing.expectError(error.InvalidConfig, validatePresets(.{ .non_thinking = .{ .min_p = 1.0 } }, "test", false));
}
