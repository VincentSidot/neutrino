//! Configuration loader for `neutrino-serve` (`--config <path>` + CLI overrides, `#81`).
//!
//! Supports both ZON (`.zon`) and JSON (`.json`) config files with `~/` tilde
//! expansion on all path fields, strict unknown-field rejection, and deterministic
//! precedence:
//!
//!     built-in defaults < `--config <file>` < explicit CLI flags

const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights");
const tokenizer = @import("tokenizer");
const elastic_moe = @import("elastic_moe.zig");
const log_mod = @import("log.zig");
const config_io = @import("config_io.zig");
const image_config = @import("image_config.zig");
const sampling_presets = @import("sampling_presets.zig");

const log = std.log.scoped(.serve);

/// Errors returned while loading, parsing, or validating server configuration.
pub const Error = error{
    OutOfMemory,
    InvalidArguments,
    InvalidPort,
    InvalidPleMode,
    InvalidReasoningEffort,
    InvalidVramPolicy,
    ConfigReadFailed,
    InvalidConfig,
};

/// Config file format supported by `--config`.
pub const Format = config_io.Format;

/// Schema accepted inside `.zon` and `.json` config files.
///
/// Every field is optional so a file can specify only the subset it wants to
/// override; unknown fields are rejected by both the ZON and JSON parsers.
pub const FileConfig = struct {
    // Server
    host: ?[]const u8 = null,
    port: ?u16 = null,
    api_key: ?[]const u8 = null,
    ui_dir: ?[]const u8 = null,
    log_level: ?[]const u8 = null,

    // LLM
    model: ?[]const u8 = null,
    ple_path: ?[]const u8 = null,
    model_name: ?[]const u8 = null,
    ple: ?[]const u8 = null,
    reasoning_effort: ?[]const u8 = null,
    sampling: ?sampling_presets.SamplingOverride = null,
    sampling_thinking: ?sampling_presets.SamplingOverride = null,
    sampling_non_thinking: ?sampling_presets.SamplingOverride = null,
    mtp: ?bool = null,
    prefill_chunk: ?u32 = null,
    nemochonk_dir: ?[]const u8 = null,
    nemochonk_g8i8_dir: ?[]const u8 = null,
    nemochonk_ctx: ?u32 = null,
    nemochonk_mtp: ?u32 = null,
    nemochonk_cold_policy: ?[]const u8 = null,
    nemochonk_kv_mode: ?[]const u8 = null,
    dflash_path: ?[]const u8 = null,
    lora: ?[]const u8 = null,
    lora_scale: ?f32 = null,
    lora_mode: ?[]const u8 = null,

    // Vision
    mmproj: ?[]const u8 = null,
    no_vision: ?bool = null,

    // VRAM
    auto_vram: ?bool = null,
    vram_budget: ?u64 = null,
    vram_ceiling: ?u64 = null,
    vram_max: ?u64 = null,
    vram_policy: ?[]const u8 = null,
    hybrid_cpu_moe: ?bool = null,
    hybrid_cpu_threads: ?usize = null,

    // KV Disk
    kv_disk_dir: ?[]const u8 = null,
    kv_disk_max_gib: ?u64 = null,
    kv_require_key: ?bool = null,

    // Audio
    stt_model: ?[]const u8 = null,
    stt_ttl_s: ?u64 = null,
    tts_dir: ?[]const u8 = null,
    tts_mimi: ?[]const u8 = null,
    tts_voices_dir: ?[]const u8 = null,
    tts_lexicon: ?[]const u8 = null,
    tts_voice: ?[]const u8 = null,
    tts_ttl_s: ?u64 = null,
    jev_model: ?[]const u8 = null,
    jev_ttl_s: ?u64 = null,

    // Image Gen
    image_dit: ?[]const u8 = null,
    image_te: ?[]const u8 = null,
    image_vae: ?[]const u8 = null,
    image_tokenizer: ?[]const u8 = null,
    image_loras_dir: ?[]const u8 = null,
    // Optional secondary Image Gen pipeline (e.g. Ideogram 4.6 alongside Qwen-Image-2.1, `#111`)
    image2_dit: ?[]const u8 = null,
    image2_vae: ?[]const u8 = null,
    image2_te: ?[]const u8 = null,
    image2_tokenizer: ?[]const u8 = null,
    // Optional declarative list of image models with per-model steps/guidance limits (`#187`)
    image_models: ?[]const image_config.ImageModelEntry = null,

    // Local RAG & CPU Guard (`#145`, `#142`)
    embed_model: ?[]const u8 = null,
    rerank_model: ?[]const u8 = null,
    rag_ttl_s: ?u64 = null,
    guard_model: ?[]const u8 = null,
};

/// Fully resolved `neutrino-serve` runtime configuration.
pub const ServeConfig = struct {
    // Server
    host: []const u8 = "127.0.0.1",
    port: u16 = 8081,
    api_key: ?[]const u8 = null,
    ui_dir: ?[]const u8 = null,
    log_level: ?[]const u8 = null,

    // LLM
    model: []const u8,
    ple_path: ?[]const u8 = null,
    model_name: ?[]const u8 = null,
    ple: weights.ple.Mode = .mmap,
    reasoning_effort: tokenizer.ReasoningEffort = .high,
    sampling_presets: sampling_presets.PresetOverrides = .{},
    mtp: bool = true,
    prefill_chunk: u32 = 0,
    nemochonk_dir: ?[]const u8 = null,
    nemochonk_g8i8_dir: ?[]const u8 = null,
    nemochonk_ctx: u32 = 32_768,
    nemochonk_mtp: u32 = 2,
    nemochonk_cold_policy: []const u8 = "max",
    nemochonk_kv_mode: []const u8 = "auto",
    dflash_path: ?[]const u8 = null,
    lora_path: ?[]const u8 = null,
    lora_scale: f32 = 1.0,
    lora_mode: weights.lora.ApplyMode = .auto,

    // Vision
    mmproj: ?[]const u8 = null,
    no_vision: bool = false,

    // VRAM
    auto_vram: bool = false,
    vram_budget: u64 = 0,
    vram_ceiling: u64 = cuda.transfer.fallback_vram_ceiling_mib,
    vram_max: u64 = cuda.transfer.fallback_vram_max_mib,
    vram_ceiling_explicit: bool = false,
    vram_max_explicit: bool = false,
    vram_policy: elastic_moe.Policy = .auto,
    hybrid_cpu_moe: bool = false,
    hybrid_cpu_threads: usize = 0,

    // KV Disk
    kv_disk_dir: ?[]const u8 = null,
    kv_disk_max_gib: u64 = 24,
    kv_key_fd: ?i32 = null,
    kv_require_key: bool = false,

    // Audio
    stt_model: ?[]const u8 = null,
    stt_ttl_s: u64 = 120,
    tts_dir: ?[]const u8 = null,
    tts_mimi: ?[]const u8 = null,
    tts_voices_dir: ?[]const u8 = null,
    tts_lexicon: ?[]const u8 = null,
    tts_voice: []const u8 = "amy",
    tts_ttl_s: u64 = 120,
    jev_model: ?[]const u8 = null,
    jev_ttl_s: u64 = 120,

    // Image Gen
    image_dit: ?[]const u8 = null,
    image_te: ?[]const u8 = null,
    image_vae: ?[]const u8 = null,
    image_tokenizer: ?[]const u8 = null,
    image_loras_dir: ?[]const u8 = null,
    image2_dit: ?[]const u8 = null,
    image2_vae: ?[]const u8 = null,
    image2_te: ?[]const u8 = null,
    image2_tokenizer: ?[]const u8 = null,
    image_models: []const image_config.ImageModelEntry = &.{},

    // Local RAG & CPU Guard (`#145`, `#142`)
    embed_model: ?[]const u8 = null,
    rerank_model: ?[]const u8 = null,
    rag_ttl_s: u64 = 120,
    guard_model: ?[]const u8 = null,

    /// Resolves `vram_max` and `vram_ceiling` from the live GPU `card_total_mib` (`#192`).
    pub fn applyCardVramLimits(self: *ServeConfig, card_total_mib: ?u64) void {
        const res = cuda.transfer.resolveCardVramLimits(
            card_total_mib,
            if (self.vram_max_explicit) self.vram_max else null,
            if (self.vram_ceiling_explicit) self.vram_ceiling else null,
        );
        self.vram_max = res.vram_max_mib;
        self.vram_ceiling = res.vram_ceiling_mib;
    }

    /// Returns a `ServeConfig` populated with built-in defaults.
    pub fn initDefaults(default_model_path: []const u8) ServeConfig {
        return .{ .model = default_model_path };
    }
};

/// Compile-time binary capabilities checked by `validate` and `loadFromArgs` (`#81`).
pub const BuildCapabilities = struct {
    /// Compiled with `-Dmax-slots > 1` (`ContinuousScheduler`, vision, audio, L3 disk, image_gen).
    multi_client: bool = true,
    /// Compiled with `-Delastic-vram=true` (`ElasticExpertPool` + `VramArbiter`).
    elastic_vram: bool = true,
    /// Compiled with `-Denable-stt=true`.
    enable_stt: bool = true,
    /// Compiled with `-Denable-tts=true`.
    enable_tts: bool = true,
};

/// Options controlling `loadFromArgs`.
pub const LoadOptions = struct {
    /// Fallback GGUF path when neither `--config` nor `--model` specifies one.
    default_model_path: []const u8,
    /// Value of `HOME` used for `~/` tilde expansion on all path fields.
    home_dir: ?[]const u8 = null,
    /// Print diagnostic messages to stderr on parse/CLI/validation errors.
    log_errors: bool = true,
    /// Compiled server capabilities used for defaults (`auto_vram`) and strict startup validation.
    capabilities: BuildCapabilities = .{},
};

/// Result of `loadFromArgs`, owning the arena that backs parsed strings and expanded paths.
pub const LoadedConfig = struct {
    config: ServeConfig,
    /// Expanded path of the `--config` file if one was loaded.
    config_path: ?[]const u8 = null,
    /// Set when `--help` or `-h` was requested.
    show_help: bool = false,
    arena: std.heap.ArenaAllocator,

    /// Frees all strings allocated during config parsing and tilde expansion.
    pub fn deinit(self: *LoadedConfig) void {
        self.arena.deinit();
    }
};

/// Parses `--ple` mode names (`mmap`, `prefetch`, `direct`).
pub fn parsePleMode(s: []const u8) ?weights.ple.Mode {
    if (std.mem.eql(u8, s, "mmap")) return .mmap;
    if (std.mem.eql(u8, s, "prefetch")) return .prefetch;
    if (std.mem.eql(u8, s, "direct")) return .direct_uring;
    return null;
}

/// Expands a leading `~` or `~/` using `home_dir` (`config_io.expandTilde`, `#165`).
pub const expandTilde = config_io.expandTilde;
const expandOptionalTilde = config_io.expandOptionalTilde;

/// Detects config format from the file extension (`.zon` / `.json`), falling
/// back to inspecting the first non-whitespace token (`config_io.detectFormat`, `#165`).
pub const detectFormat = config_io.detectFormat;

/// Parses a ZON config buffer into `FileConfig` (rejecting unknown fields).
pub fn parseZon(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    path_hint: []const u8,
    source: [:0]const u8,
    log_errors: bool,
) Error!FileConfig {
    return config_io.parseZonStruct(FileConfig, gpa, arena, path_hint, source, log_errors);
}

/// Parses a JSON config buffer into `FileConfig` (rejecting unknown fields).
pub fn parseJson(
    arena: std.mem.Allocator,
    path_hint: []const u8,
    source: []const u8,
    log_errors: bool,
) Error!FileConfig {
    return config_io.parseJsonStruct(FileConfig, arena, path_hint, source, log_errors);
}

/// Parses either ZON or JSON config bytes according to `path_hint` or content.
pub fn parseFileBytes(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    path_hint: []const u8,
    bytes: []const u8,
    log_errors: bool,
) Error!FileConfig {
    return config_io.parseStructBytes(FileConfig, gpa, arena, path_hint, bytes, log_errors);
}

/// Applies non-null fields from `file_cfg` onto `cfg`, expanding `~/` on paths.
pub fn applyFileConfig(
    arena: std.mem.Allocator,
    cfg: *ServeConfig,
    file_cfg: FileConfig,
    home_dir: ?[]const u8,
    log_errors: bool,
) Error!void {
    if (file_cfg.host) |v| cfg.host = v;
    if (file_cfg.port) |v| cfg.port = v;
    if (file_cfg.api_key) |v| cfg.api_key = v;
    if (file_cfg.ui_dir) |v| cfg.ui_dir = try expandTilde(arena, v, home_dir);
    if (file_cfg.log_level) |v| cfg.log_level = v;

    if (file_cfg.model) |v| cfg.model = try expandTilde(arena, v, home_dir);
    if (file_cfg.ple_path) |v| cfg.ple_path = try expandTilde(arena, v, home_dir);
    if (file_cfg.model_name) |v| cfg.model_name = v;
    if (file_cfg.ple) |v| {
        cfg.ple = parsePleMode(v) orelse {
            if (log_errors) log.err("invalid config value for 'ple': {s}", .{v});
            return error.InvalidPleMode;
        };
    }
    if (file_cfg.reasoning_effort) |v| {
        cfg.reasoning_effort = tokenizer.ReasoningEffort.parse(v) orelse {
            if (log_errors) log.err("invalid config value for 'reasoning_effort': {s}", .{v});
            return error.InvalidReasoningEffort;
        };
    }
    if (file_cfg.sampling) |v| cfg.sampling_presets.base = v;
    if (file_cfg.sampling_thinking) |v| cfg.sampling_presets.thinking = v;
    if (file_cfg.sampling_non_thinking) |v| cfg.sampling_presets.non_thinking = v;
    if (file_cfg.mtp) |v| cfg.mtp = v;
    if (file_cfg.prefill_chunk) |v| cfg.prefill_chunk = v;
    if (file_cfg.nemochonk_dir) |v| cfg.nemochonk_dir = try expandTilde(arena, v, home_dir);
    if (file_cfg.nemochonk_g8i8_dir) |v| cfg.nemochonk_g8i8_dir = try expandTilde(arena, v, home_dir);
    if (file_cfg.nemochonk_ctx) |v| cfg.nemochonk_ctx = v;
    if (file_cfg.nemochonk_mtp) |v| cfg.nemochonk_mtp = v;
    if (file_cfg.nemochonk_cold_policy) |v| cfg.nemochonk_cold_policy = try arena.dupe(u8, v);
    if (file_cfg.nemochonk_kv_mode) |v| cfg.nemochonk_kv_mode = try arena.dupe(u8, v);
    if (file_cfg.dflash_path) |v| cfg.dflash_path = try expandTilde(arena, v, home_dir);
    if (file_cfg.lora) |v| cfg.lora_path = try expandTilde(arena, v, home_dir);
    if (file_cfg.lora_scale) |v| cfg.lora_scale = v;
    if (file_cfg.lora_mode) |v| {
        cfg.lora_mode = weights.lora.ApplyMode.parse(v) orelse {
            if (log_errors) log.err("invalid config value for 'lora_mode': {s}", .{v});
            return error.InvalidConfig;
        };
    }

    if (file_cfg.mmproj) |v| cfg.mmproj = try expandTilde(arena, v, home_dir);
    if (file_cfg.no_vision) |v| cfg.no_vision = v;

    if (file_cfg.auto_vram) |v| cfg.auto_vram = v;
    if (file_cfg.vram_budget) |v| cfg.vram_budget = v;
    if (file_cfg.vram_max) |v| cfg.vram_max = v;
    if (file_cfg.vram_ceiling) |v| {
        cfg.vram_ceiling = v;
        if (file_cfg.vram_max == null and v > cfg.vram_max) {
            cfg.vram_max = v;
        }
    }
    if (file_cfg.vram_policy) |v| {
        cfg.vram_policy = elastic_moe.Policy.parse(v) orelse {
            if (log_errors) log.err("invalid config value for 'vram_policy': {s}", .{v});
            return error.InvalidVramPolicy;
        };
    }
    if (file_cfg.hybrid_cpu_moe) |v| cfg.hybrid_cpu_moe = v;
    if (file_cfg.hybrid_cpu_threads) |v| cfg.hybrid_cpu_threads = v;

    if (file_cfg.kv_disk_dir) |v| cfg.kv_disk_dir = try expandTilde(arena, v, home_dir);
    if (file_cfg.kv_disk_max_gib) |v| cfg.kv_disk_max_gib = v;
    if (file_cfg.kv_require_key) |v| cfg.kv_require_key = v;

    if (file_cfg.stt_model) |v| cfg.stt_model = try expandTilde(arena, v, home_dir);
    if (file_cfg.stt_ttl_s) |v| cfg.stt_ttl_s = v;
    if (file_cfg.tts_dir) |v| cfg.tts_dir = try expandTilde(arena, v, home_dir);
    if (file_cfg.tts_mimi) |v| cfg.tts_mimi = try expandTilde(arena, v, home_dir);
    if (file_cfg.tts_voices_dir) |v| cfg.tts_voices_dir = try expandTilde(arena, v, home_dir);
    if (file_cfg.tts_lexicon) |v| cfg.tts_lexicon = try expandTilde(arena, v, home_dir);
    if (file_cfg.tts_voice) |v| cfg.tts_voice = v;
    if (file_cfg.tts_ttl_s) |v| cfg.tts_ttl_s = v;
    if (file_cfg.jev_model) |v| cfg.jev_model = try expandTilde(arena, v, home_dir);
    if (file_cfg.jev_ttl_s) |v| cfg.jev_ttl_s = v;

    if (file_cfg.image_dit) |v| cfg.image_dit = try expandTilde(arena, v, home_dir);
    if (file_cfg.image_te) |v| cfg.image_te = try expandTilde(arena, v, home_dir);
    if (file_cfg.image_vae) |v| cfg.image_vae = try expandTilde(arena, v, home_dir);
    if (file_cfg.image_tokenizer) |v| cfg.image_tokenizer = try expandTilde(arena, v, home_dir);
    if (file_cfg.image_loras_dir) |v| cfg.image_loras_dir = try expandTilde(arena, v, home_dir);
    if (file_cfg.image2_dit) |v| cfg.image2_dit = try expandTilde(arena, v, home_dir);
    if (file_cfg.image2_vae) |v| cfg.image2_vae = try expandTilde(arena, v, home_dir);
    if (file_cfg.image2_te) |v| cfg.image2_te = try expandTilde(arena, v, home_dir);
    if (file_cfg.image2_tokenizer) |v| cfg.image2_tokenizer = try expandTilde(arena, v, home_dir);
    if (file_cfg.image_models) |entries| cfg.image_models = try image_config.expandEntries(arena, entries, home_dir);
    if (file_cfg.embed_model) |v| cfg.embed_model = try expandTilde(arena, v, home_dir);
    if (file_cfg.rerank_model) |v| cfg.rerank_model = try expandTilde(arena, v, home_dir);
    if (file_cfg.rag_ttl_s) |v| cfg.rag_ttl_s = v;
    if (file_cfg.guard_model) |v| cfg.guard_model = try expandTilde(arena, v, home_dir);
}

fn flagTakesValue(arg: []const u8) bool {
    const value_flags = [_][]const u8{
        "--config",
        "--model",
        "--ple-path",
        "--model-name",
        "--mmproj",
        "--host",
        "--port",
        "--ple",
        "--reasoning-effort",
        "--vram-budget",
        "--vram-policy",
        "--prefill-chunk",
        "--nemochonk-dir",
        "--nemochonk-g8i8-dir",
        "--nemochonk-ctx",
        "--nemochonk-mtp",
        "--nemochonk-cold-policy",
        "--nemochonk-kv-mode",
        "--ui-dir",
        "--api-key",
        "--log-level",
        "--vram-ceiling",
        "--vram-max",
        "--kv-disk-dir",
        "--kv-disk-max-gib",
        "--stt-model",
        "--stt-ttl-s",
        "--tts-dir",
        "--tts-mimi",
        "--tts-voices-dir",
        "--tts-lexicon",
        "--tts-voice",
        "--tts-ttl-s",
        "--jev-model",
        "--jev-ttl-s",
        "--image-dit",
        "--image-te",
        "--image-vae",
        "--image-tokenizer",
        "--image-loras-dir",
        "--image2-dit",
        "--image2-vae",
        "--image2-te",
        "--image2-tokenizer",
        "--embed-model",
        "--rerank-model",
        "--rag-ttl-s",
        "--guard-model",
    };
    for (value_flags) |f| {
        if (std.mem.eql(u8, arg, f)) return true;
    }
    return false;
}

/// Applies explicit CLI arguments (starting at `args[1..]`) onto `cfg`,
/// overriding values from defaults and `--config`.
pub fn applyCliArgs(
    arena: std.mem.Allocator,
    cfg: *ServeConfig,
    args: []const []const u8,
    home_dir: ?[]const u8,
    log_errors: bool,
) Error!void {
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--config")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
        } else if (std.mem.startsWith(u8, arg, "--config=")) {
            if (arg.len == "--config=".len) return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.model = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--ple-path")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.ple_path = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--model-name")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.model_name = args[i];
        } else if (std.mem.eql(u8, arg, "--mmproj")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.mmproj = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--no-vision")) {
            cfg.no_vision = true;
        } else if (std.mem.eql(u8, arg, "--vision")) {
            cfg.no_vision = false;
        } else if (std.mem.eql(u8, arg, "--host")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.host = args[i];
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.port = std.fmt.parseInt(u16, args[i], 10) catch return error.InvalidPort;
        } else if (std.mem.eql(u8, arg, "--ple")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.ple = parsePleMode(args[i]) orelse return error.InvalidPleMode;
        } else if (std.mem.eql(u8, arg, "--reasoning-effort")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.reasoning_effort = tokenizer.ReasoningEffort.parse(args[i]) orelse return error.InvalidReasoningEffort;
        } else if (std.mem.eql(u8, arg, "--no-mtp")) {
            cfg.mtp = false;
        } else if (std.mem.eql(u8, arg, "--mtp")) {
            cfg.mtp = true;
        } else if (std.mem.eql(u8, arg, "--auto-vram")) {
            cfg.auto_vram = true;
        } else if (std.mem.eql(u8, arg, "--no-auto-vram")) {
            cfg.auto_vram = false;
        } else if (std.mem.eql(u8, arg, "--vram-budget")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.vram_budget = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--vram-policy")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.vram_policy = elastic_moe.Policy.parse(args[i]) orelse return error.InvalidVramPolicy;
        } else if (std.mem.eql(u8, arg, "--hybrid-cpu-moe")) {
            cfg.hybrid_cpu_moe = true;
        } else if (std.mem.eql(u8, arg, "--no-hybrid-cpu-moe")) {
            cfg.hybrid_cpu_moe = false;
        } else if (std.mem.eql(u8, arg, "--hybrid-cpu-threads")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.hybrid_cpu_threads = std.fmt.parseInt(usize, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--prefill-chunk")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.prefill_chunk = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--nemochonk-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.nemochonk_dir = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--nemochonk-g8i8-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.nemochonk_g8i8_dir = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--nemochonk-ctx")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.nemochonk_ctx = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--nemochonk-mtp")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.nemochonk_mtp = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--nemochonk-cold-policy")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.nemochonk_cold_policy = args[i];
        } else if (std.mem.eql(u8, arg, "--nemochonk-kv-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.nemochonk_kv_mode = args[i];
        } else if (std.mem.eql(u8, arg, "--lora")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.lora_path = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--lora-scale")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.lora_scale = std.fmt.parseFloat(f32, args[i]) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--lora-mode")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.lora_mode = weights.lora.ApplyMode.parse(args[i]) orelse return error.InvalidConfig;
        } else if (std.mem.eql(u8, arg, "--ui-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.ui_dir = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--api-key")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.api_key = args[i];
        } else if (std.mem.eql(u8, arg, "--log-level")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.log_level = args[i];
        } else if (std.mem.eql(u8, arg, "--vram-ceiling")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.vram_ceiling = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--vram-max")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.vram_max = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--kv-disk-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.kv_disk_dir = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--kv-disk-max-gib")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.kv_disk_max_gib = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--kv-key-fd")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.kv_key_fd = std.fmt.parseInt(i32, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--kv-require-key")) {
            cfg.kv_require_key = true;
        } else if (std.mem.eql(u8, arg, "--stt-model")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.stt_model = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--stt-ttl-s")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.stt_ttl_s = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--tts-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.tts_dir = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--tts-mimi")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.tts_mimi = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--tts-voices-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.tts_voices_dir = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--tts-lexicon")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.tts_lexicon = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--tts-voice")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.tts_voice = args[i];
        } else if (std.mem.eql(u8, arg, "--tts-ttl-s")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.tts_ttl_s = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--jev-model")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.jev_model = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--jev-ttl-s")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.jev_ttl_s = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--image-dit")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.image_dit = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--image-te")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.image_te = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--image-vae")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.image_vae = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--image-tokenizer")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.image_tokenizer = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--image-loras-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.image_loras_dir = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--image2-dit")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.image2_dit = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--image2-vae")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.image2_vae = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--image2-te")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.image2_te = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--image2-tokenizer")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.image2_tokenizer = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--embed-model")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.embed_model = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--rerank-model")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.rerank_model = try expandTilde(arena, args[i], home_dir);
        } else if (std.mem.eql(u8, arg, "--rag-ttl-s")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.rag_ttl_s = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--guard-model")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cfg.guard_model = try expandTilde(arena, args[i], home_dir);
        } else {
            if (log_errors) {
                log.err("unknown argument: {s}", .{arg});
                printUsage();
            }
            return error.InvalidArguments;
        }
    }
}

fn failValidation(log_errors: bool, comptime fmt: []const u8, args: anytype, err: Error) Error {
    if (log_errors) log.err("invalid configuration: " ++ fmt, args);
    return err;
}

/// Strictly validates `cfg` against compiled `caps` before loading any GPU model (`#81`).
///
/// Catches contradictory flags, incomplete subsystem bundles, invalid bounds, and
/// options that would otherwise be silently ignored by the compiled build profile.
pub fn validate(cfg: *const ServeConfig, caps: BuildCapabilities, log_errors: bool) Error!void {
    if (cfg.host.len == 0) {
        return failValidation(log_errors, "host must not be empty", .{}, error.InvalidConfig);
    }
    if (cfg.port == 0) {
        return failValidation(log_errors, "port must be in 1..65535", .{}, error.InvalidPort);
    }
    if (cfg.model.len == 0 and cfg.nemochonk_dir == null) {
        return failValidation(log_errors, "model path must not be empty", .{}, error.InvalidConfig);
    }
    if (cfg.nemochonk_dir != null) {
        try config_io.validateNemoChonkParams(
            cfg.nemochonk_ctx,
            cfg.nemochonk_mtp,
            cfg.nemochonk_cold_policy,
            cfg.nemochonk_kv_mode,
            "invalid configuration",
            log_errors,
        );
    }
    if (cfg.log_level) |spec| {
        _ = log_mod.Filter.parse(spec) catch {
            return failValidation(log_errors, "invalid --log-level spec '{s}'", .{spec}, error.InvalidConfig);
        };
    }

    // Vision contradiction check.
    if (cfg.no_vision and cfg.mmproj != null) {
        return failValidation(log_errors, "--mmproj cannot be combined with --no-vision", .{}, error.InvalidConfig);
    }

    // LoRA scale sanity check.
    if (!std.math.isFinite(cfg.lora_scale)) {
        return failValidation(log_errors, "--lora-scale must be finite", .{}, error.InvalidConfig);
    }
    try sampling_presets.validatePresets(cfg.sampling_presets, "invalid configuration", log_errors);

    // VRAM semantics & bounds.
    if (cfg.vram_ceiling == 0) {
        return failValidation(log_errors, "--vram-ceiling must be > 0 MiB", .{}, error.InvalidConfig);
    }
    if (cfg.vram_max < cfg.vram_ceiling) {
        return failValidation(
            log_errors,
            "--vram-max ({d} MiB) cannot be lower than --vram-ceiling ({d} MiB)",
            .{ cfg.vram_max, cfg.vram_ceiling },
            error.InvalidConfig,
        );
    }
    if (cfg.vram_budget > 0 and cfg.vram_budget > cfg.vram_ceiling) {
        return failValidation(
            log_errors,
            "--vram-budget ({d} MiB) exceeds --vram-ceiling ({d} MiB)",
            .{ cfg.vram_budget, cfg.vram_ceiling },
            error.InvalidConfig,
        );
    }
    if (!caps.elastic_vram and cfg.nemochonk_dir == null) {
        if (cfg.auto_vram) {
            return failValidation(
                log_errors,
                "--auto-vram requires a build with -Delastic-vram=true (e.g. -Dprofile=voice-1m or full-1m)",
                .{},
                error.InvalidConfig,
            );
        }
        if (cfg.vram_budget > 0) {
            return failValidation(
                log_errors,
                "--vram-budget requires a build with -Delastic-vram=true",
                .{},
                error.InvalidConfig,
            );
        }
    }

    // Multi-client-only subsystems would be silently dropped in solo Qwen4 builds.
    if (!caps.multi_client and cfg.nemochonk_dir == null) {
        if (cfg.mmproj != null) {
            return failValidation(log_errors, "--mmproj requires a multi-client build (-Dmax-slots > 1)", .{}, error.InvalidConfig);
        }
        if (cfg.kv_disk_dir != null) {
            return failValidation(log_errors, "--kv-disk-dir requires a multi-client build (-Dmax-slots > 1)", .{}, error.InvalidConfig);
        }
        if (cfg.stt_model != null) {
            return failValidation(log_errors, "--stt-model requires a multi-client build with -Denable-stt=true (-Dprofile=voice-1m)", .{}, error.InvalidConfig);
        }
        if (cfg.tts_dir != null or cfg.tts_mimi != null or cfg.tts_voices_dir != null) {
            return failValidation(log_errors, "--tts-* requires a multi-client build with -Denable-tts=true (-Dprofile=voice-1m)", .{}, error.InvalidConfig);
        }
        if (cfg.jev_model != null) {
            return failValidation(log_errors, "--jev-model requires a multi-client build (-Dmax-slots > 1)", .{}, error.InvalidConfig);
        }
        if (cfg.image_dit != null or cfg.image_te != null or cfg.image_vae != null or cfg.image_tokenizer != null or cfg.image_loras_dir != null or
            cfg.image2_dit != null or cfg.image2_vae != null or cfg.image2_te != null or cfg.image2_tokenizer != null or cfg.image_models.len > 0)
        {
            return failValidation(log_errors, "--image-* / --image2-* require a multi-client build (-Dmax-slots > 1)", .{}, error.InvalidConfig);
        }
    }

    // L3 KV disk cache.
    if (cfg.kv_disk_dir != null and cfg.kv_disk_max_gib == 0) {
        return failValidation(log_errors, "--kv-disk-max-gib must be > 0 when --kv-disk-dir is set", .{}, error.InvalidConfig);
    }

    // Compile-time audio capabilities & TTS bundle completeness.
    if (cfg.stt_model != null and !caps.enable_stt) {
        return failValidation(
            log_errors,
            "--stt-model requires a build with -Denable-stt=true (e.g. -Dprofile=voice-1m)",
            .{},
            error.InvalidConfig,
        );
    }
    if (cfg.tts_dir != null) {
        if (!caps.enable_tts) {
            return failValidation(
                log_errors,
                "--tts-dir requires a build with -Denable-tts=true (e.g. -Dprofile=voice-1m)",
                .{},
                error.InvalidConfig,
            );
        }
        if (cfg.tts_mimi == null) {
            return failValidation(log_errors, "--tts-dir requires --tts-mimi", .{}, error.InvalidConfig);
        }
    } else if (cfg.tts_mimi != null or cfg.tts_voices_dir != null) {
        return failValidation(log_errors, "--tts-mimi / --tts-voices-dir require --tts-dir", .{}, error.InvalidConfig);
    }

    // ImageGen bundle completeness (all 4 or none, unless `.image_models` supplies explicit models).
    if (cfg.image_models.len > 0) {
        image_config.validateEntries(cfg.image_models, cfg.image_te, cfg.image_vae, cfg.image_tokenizer) catch {
            return failValidation(log_errors, "invalid image_models entry (need dit/te/vae/tokenizer and valid steps/guidance bounds)", .{}, error.InvalidConfig);
        };
    } else {
        const img_count: u8 = @as(u8, @intFromBool(cfg.image_dit != null)) +
            @as(u8, @intFromBool(cfg.image_te != null)) +
            @as(u8, @intFromBool(cfg.image_vae != null)) +
            @as(u8, @intFromBool(cfg.image_tokenizer != null));
        if (img_count > 0 and img_count < 4) {
            return failValidation(
                log_errors,
                "ephemeral image_gen requires all four of --image-dit, --image-te, --image-vae, and --image-tokenizer",
                .{},
                error.InvalidConfig,
            );
        }
    }

    // Secondary ImageGen pipeline (`#111`): requires --image2-dit + --image2-vae and either
    // explicit --image2-te/--image2-tokenizer or inherited primary --image-te/--image-tokenizer.
    const has_img2_any = cfg.image2_dit != null or cfg.image2_vae != null or cfg.image2_te != null or cfg.image2_tokenizer != null;
    if (has_img2_any) {
        if (cfg.image2_dit == null or cfg.image2_vae == null) {
            return failValidation(
                log_errors,
                "secondary image_gen requires both --image2-dit and --image2-vae",
                .{},
                error.InvalidConfig,
            );
        }
        if ((cfg.image2_te orelse cfg.image_te) == null or (cfg.image2_tokenizer orelse cfg.image_tokenizer) == null) {
            return failValidation(
                log_errors,
                "secondary image_gen requires --image2-te/--image2-tokenizer (or primary --image-te/--image-tokenizer)",
                .{},
                error.InvalidConfig,
            );
        }
    }
}

/// Loads `neutrino-serve` configuration from `args` (argv slice including argv[0]).
///
/// Precedence is always `defaults < --config <file> < explicit CLI flags`,
/// regardless of where `--config` appears on the command line.
pub fn loadFromArgs(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    opts: LoadOptions,
) Error!LoadedConfig {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const alloc = arena.allocator();

    // Pass 1: locate `--help`/`-h`, `--config <path>`, and explicit `--vram-max`.
    var raw_config_path: ?[]const u8 = null;
    var cli_vram_max_explicit = false;
    var cli_vram_ceiling_explicit = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return .{
                .config = ServeConfig.initDefaults(opts.default_model_path),
                .show_help = true,
                .arena = arena,
            };
        } else if (std.mem.eql(u8, arg, "--config")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            raw_config_path = args[i];
        } else if (std.mem.startsWith(u8, arg, "--config=")) {
            const val = arg["--config=".len..];
            if (val.len == 0) return error.InvalidArguments;
            raw_config_path = val;
        } else if (std.mem.eql(u8, arg, "--vram-max")) {
            cli_vram_max_explicit = true;
            i += 1;
        } else if (std.mem.eql(u8, arg, "--vram-ceiling")) {
            cli_vram_ceiling_explicit = true;
            i += 1;
        } else if (flagTakesValue(arg)) {
            i += 1;
        }
    }

    var cfg = ServeConfig.initDefaults(opts.default_model_path);
    // Elastic Auto-VRAM defaults to enabled when compiled with `-Delastic-vram=true` (#81).
    cfg.auto_vram = opts.capabilities.elastic_vram;
    const expanded_config_path = try expandOptionalTilde(alloc, raw_config_path, opts.home_dir);
    var file_vram_max_explicit = false;
    var file_vram_ceiling_explicit = false;

    if (expanded_config_path) |cfg_path| {
        const raw = std.Io.Dir.cwd().readFileAllocOptions(
            io,
            cfg_path,
            alloc,
            .limited(256 * 1024),
            .of(u8),
            0,
        ) catch |err| {
            if (opts.log_errors) {
                log.err("failed to read config '{s}' ({t})", .{ cfg_path, err });
            }
            return error.ConfigReadFailed;
        };
        const file_cfg = try parseFileBytes(gpa, alloc, cfg_path, raw, opts.log_errors);
        file_vram_max_explicit = file_cfg.vram_max != null;
        file_vram_ceiling_explicit = file_cfg.vram_ceiling != null;
        try applyFileConfig(alloc, &cfg, file_cfg, opts.home_dir, opts.log_errors);
    }

    // Pass 2: explicit CLI flags always override config file values.
    try applyCliArgs(alloc, &cfg, args, opts.home_dir, opts.log_errors);
    cfg.vram_max_explicit = file_vram_max_explicit or cli_vram_max_explicit;
    cfg.vram_ceiling_explicit = file_vram_ceiling_explicit or cli_vram_ceiling_explicit;

    // If `--vram-max` was never explicitly set, keep it >= `vram_ceiling`.
    if (!cfg.vram_max_explicit and cfg.vram_ceiling > cfg.vram_max) {
        cfg.vram_max = cfg.vram_ceiling;
    }

    try validate(&cfg, opts.capabilities, opts.log_errors);

    return .{
        .config = cfg,
        .config_path = expanded_config_path,
        .show_help = false,
        .arena = arena,
    };
}

/// Prints the `neutrino-serve` CLI usage help to stderr.
pub fn printUsage() void {
    // zlinter-disable-next-line no_debug_print - CLI usage output
    std.debug.print(
        \\usage: neutrino-serve [options]
        \\  --config <path>             Load options from a .zon or .json config file (CLI flags override)
        \\  --model <path>              GGUF shard 1 or single-file model path
        \\  --ple-path <path>           Explicit GGUF path for per_layer_token_embd.weight (auto-detected if omitted)
        \\  --model-name <id>           Advertised model ID for /v1/models & responses (default: GGUF general.name)
        \\  --mmproj <path>             Multimodal vision projector GGUF (auto-detected if present; 0 MiB VRAM at rest)
        \\  --no-vision / --vision      Disable or re-enable multimodal vision auto-detection
        \\  --host <ip>                 Bind address (default: 127.0.0.1)
        \\  --port <port>               Bind port (default: 8081)
        \\  --ple <mmap|prefetch|direct> Host PLE shard 2 backend (default: mmap)
        \\  --reasoning-effort <off|low|high|xhigh> Default chat reasoning effort (default: high)
        \\  --no-mtp / --mtp            Disable or re-enable native MTP speculative decoding
        \\  --prefill-chunk <tokens>    Max tokens per interleaved prefill chunk (default: full prefill-rows)
        \\  --nemochonk-dir <path>      Serve NemoChonk-Nano-95B-A7B safetensors dir (skips Qwen4 GGUF, #121)
        \\  --nemochonk-ctx <tokens>    NemoChonk context window 512..1048576 (default: 32768; auto kv_q8 > 65536)
        \\  --nemochonk-mtp <0..3>      NemoChonk native lossless MTP speculative depth (default: 2; 0 = off)
        \\  --auto-vram / --no-auto-vram Override elastic VRAM Auto-Guard (default: on when -Delastic-vram=true)
        \\  --vram-ceiling <MiB>        Primary card-wide VRAM ceiling in MiB (default: 22000; auto-raises --vram-max)
        \\  --vram-budget <MiB>         Optional initial elastic MoE VRAM budget in MiB (0 = full, must be <= ceiling)
        \\  --vram-max <MiB>            Optional hard cap for /v1/vram/budget API in MiB (default: max(22528, ceiling))
        \\  --vram-policy <policy>      Elastic cache policy: auto|wtinylfu|decay_lfu|lru|pinned
        \\  --ui-dir <dir>              Serve ui.html and metrics.html directly from disk (live reload)
        \\  --api-key <token>           Require Authorization: Bearer <token> on all /v1/* endpoints
        \\  --log-level <spec>          Log filter (e.g. info, debug, warn,http=debug; overrides NEUTRINO_LOG)
        \\  --kv-disk-dir <dir>         Enable L3 Merkle CoW NVMe cold store in <dir> (persists KV across restarts)
        \\  --kv-disk-max-gib <GiB>     Max L3 disk cache size in GiB when --kv-disk-dir is set (default: 24)
        \\  --stt-model <path>          Cohere Transcribe 2.0 Nano GGUF for /v1/audio/transcriptions (-Denable-stt=true)
        \\  --stt-ttl-s <sec>           Idle VRAM residency TTL for STT before evicting to pinned RAM (default: 120)
        \\  --tts-dir <dir>             VoXtream3 snapshot directory for /v1/audio/speech (-Denable-tts=true)
        \\  --tts-mimi <path>           Kyutai Mimi safetensors path (required when --tts-dir is set)
        \\  --tts-voices-dir <dir>      Directory of cached <voice>.vxp speaker prompt files
        \\  --tts-voice <name>          Default speaker voice name (default: amy)
        \\  --tts-ttl-s <sec>           Idle VRAM residency TTL for TTS before evicting to pinned RAM (default: 120)
        \\  --jev-model <path>          Qwen-Audio-3.1-Jev-Tiny GGUF for /v1/audio/decide & mood=true (0 MiB VRAM at rest)
        \\  --jev-ttl-s <sec>           Idle VRAM residency TTL for Jev before evicting to pinned RAM (default: 120)
        \\  --image-dit <path>          DiT int8_convrot safetensors (auto-detects Qwen-Image-2.1 or Ideogram 4.6; 0 MiB VRAM at rest)
        \\  --image-te <path>           Shared Qwen3-VL 8B int8_convrot text encoder safetensors (required with --image-dit)
        \\  --image-vae <path>          Matching VAE safetensors (Qwen-Image-2.1 RGBA VAE or Flux.2 VAE; required with --image-dit)
        \\  --image-tokenizer <dir>     HuggingFace Qwen2.5 tokenizer dir with vocab.json + merges.txt (required with --image-dit)
        \\
    , .{});
}

test "expandTilde handles home, tilde-slash, other users, and absolute paths" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    try std.testing.expectEqualStrings(
        "/home/alice/models/qwen4.gguf",
        try expandTilde(alloc, "~/models/qwen4.gguf", "/home/alice"),
    );
    try std.testing.expectEqualStrings(
        "/home/alice/models/qwen4.gguf",
        try expandTilde(alloc, "~/models/qwen4.gguf", "/home/alice/"),
    );
    try std.testing.expectEqualStrings(
        "/home/alice",
        try expandTilde(alloc, "~", "/home/alice"),
    );
    try std.testing.expectEqualStrings(
        "~bob/models",
        try expandTilde(alloc, "~bob/models", "/home/alice"),
    );
    try std.testing.expectEqualStrings(
        "/abs/path.gguf",
        try expandTilde(alloc, "/abs/path.gguf", "/home/alice"),
    );
    try std.testing.expectEqualStrings(
        "~/unchanged",
        try expandTilde(alloc, "~/unchanged", null),
    );
}

test "parseZon parses all fields and expands tilde on path fields" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    const zon_src =
        \\.{
        \\    .host = "0.0.0.0",
        \\    .port = 9090,
        \\    .api_key = "secret-token",
        \\    .ui_dir = "~/ui",
        \\    .model = "~/models/qwen4.gguf",
        \\    .ple_path = "~/models/ple.gguf",
        \\    .model_name = "qwen4-local",
        \\    .ple = "direct",
        \\    .reasoning_effort = "low",
        \\    .mtp = false,
        \\    .prefill_chunk = 512,
        \\    .mmproj = "~/models/mmproj.gguf",
        \\    .no_vision = true,
        \\    .auto_vram = true,
        \\    .vram_budget = 13312,
        \\    .vram_ceiling = 23200,
        \\    .vram_policy = "wtinylfu",
        \\    .kv_disk_dir = "~/.cache/kv",
        \\    .kv_disk_max_gib = 48,
        \\    .stt_model = "~/.local/share/neutrino/models/stt.gguf",
        \\    .stt_ttl_s = 60,
        \\    .tts_dir = "~/tts/voxtream3",
        \\    .tts_mimi = "~/tts/mimi.safetensors",
        \\    .tts_voices_dir = "~/voices",
        \\    .tts_voice = "custom_voice",
        \\    .tts_ttl_s = 90,
        \\    .jev_model = "~/jev.gguf",
        \\    .jev_ttl_s = 45,
        \\    .image_dit = "~/img/dit.safetensors",
        \\    .image_te = "~/img/te.safetensors",
        \\    .image_vae = "~/img/vae.safetensors",
        \\    .image_tokenizer = "~/img/tok",
        \\    .image_loras_dir = "~/img/loras",
        \\}
    ;

    const file_cfg = try parseFileBytes(gpa, alloc, "voice.zon", zon_src, false);
    var cfg = ServeConfig.initDefaults("/default/model.gguf");
    try applyFileConfig(alloc, &cfg, file_cfg, "/home/vsidot", false);

    try std.testing.expectEqualStrings("0.0.0.0", cfg.host);
    try std.testing.expectEqual(@as(u16, 9090), cfg.port);
    try std.testing.expectEqualStrings("secret-token", cfg.api_key.?);
    try std.testing.expectEqualStrings("/home/vsidot/ui", cfg.ui_dir.?);
    try std.testing.expectEqualStrings("/home/vsidot/models/qwen4.gguf", cfg.model);
    try std.testing.expectEqualStrings("/home/vsidot/models/ple.gguf", cfg.ple_path.?);
    try std.testing.expectEqualStrings("qwen4-local", cfg.model_name.?);
    try std.testing.expectEqual(weights.ple.Mode.direct_uring, cfg.ple);
    try std.testing.expectEqual(tokenizer.ReasoningEffort.low, cfg.reasoning_effort);
    try std.testing.expect(!cfg.mtp);
    try std.testing.expectEqual(@as(u32, 512), cfg.prefill_chunk);
    try std.testing.expectEqualStrings("/home/vsidot/models/mmproj.gguf", cfg.mmproj.?);
    try std.testing.expect(cfg.no_vision);
    try std.testing.expect(cfg.auto_vram);
    try std.testing.expectEqual(@as(u64, 13312), cfg.vram_budget);
    try std.testing.expectEqual(@as(u64, 23200), cfg.vram_ceiling);
    // Omitted vram_max auto-raises to vram_ceiling when ceiling > default 22528.
    try std.testing.expectEqual(@as(u64, 23200), cfg.vram_max);
    try std.testing.expectEqual(elastic_moe.Policy.wtinylfu, cfg.vram_policy);
    try std.testing.expectEqualStrings("/home/vsidot/.cache/kv", cfg.kv_disk_dir.?);
    try std.testing.expectEqual(@as(u64, 48), cfg.kv_disk_max_gib);
    try std.testing.expectEqualStrings("/home/vsidot/.local/share/neutrino/models/stt.gguf", cfg.stt_model.?);
    try std.testing.expectEqual(@as(u64, 60), cfg.stt_ttl_s);
    try std.testing.expectEqualStrings("/home/vsidot/tts/voxtream3", cfg.tts_dir.?);
    try std.testing.expectEqualStrings("/home/vsidot/tts/mimi.safetensors", cfg.tts_mimi.?);
    try std.testing.expectEqualStrings("/home/vsidot/voices", cfg.tts_voices_dir.?);
    try std.testing.expectEqualStrings("custom_voice", cfg.tts_voice);
    try std.testing.expectEqual(@as(u64, 90), cfg.tts_ttl_s);
    try std.testing.expectEqualStrings("/home/vsidot/jev.gguf", cfg.jev_model.?);
    try std.testing.expectEqual(@as(u64, 45), cfg.jev_ttl_s);
    try std.testing.expectEqualStrings("/home/vsidot/img/dit.safetensors", cfg.image_dit.?);
    try std.testing.expectEqualStrings("/home/vsidot/img/te.safetensors", cfg.image_te.?);
    try std.testing.expectEqualStrings("/home/vsidot/img/vae.safetensors", cfg.image_vae.?);
    try std.testing.expectEqualStrings("/home/vsidot/img/tok", cfg.image_tokenizer.?);
    try std.testing.expectEqualStrings("/home/vsidot/img/loras", cfg.image_loras_dir.?);
}

test "parseJson parses subset and preserves built-in defaults" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    const json_src =
        \\{
        \\  "port": 8089,
        \\  "model": "~/models/swift.gguf",
        \\  "auto_vram": true,
        \\  "vram_budget": 13312,
        \\  "vram_ceiling": 23200,
        \\  "vram_max": 23552,
        \\  "tts_voice": "custom_voice"
        \\}
    ;

    const file_cfg = try parseFileBytes(gpa, alloc, "serve.json", json_src, false);
    var cfg = ServeConfig.initDefaults("/default/model.gguf");
    try applyFileConfig(alloc, &cfg, file_cfg, "/home/tester", false);

    try std.testing.expectEqualStrings("127.0.0.1", cfg.host);
    try std.testing.expectEqual(@as(u16, 8089), cfg.port);
    try std.testing.expectEqualStrings("/home/tester/models/swift.gguf", cfg.model);
    try std.testing.expect(cfg.auto_vram);
    try std.testing.expectEqual(@as(u64, 13312), cfg.vram_budget);
    try std.testing.expectEqual(@as(u64, 23200), cfg.vram_ceiling);
    try std.testing.expectEqual(@as(u64, 23552), cfg.vram_max);
    try std.testing.expectEqualStrings("custom_voice", cfg.tts_voice);
    try std.testing.expect(cfg.mtp);
}

test "unknown fields are rejected in both ZON and JSON" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    try std.testing.expectError(
        error.InvalidConfig,
        parseFileBytes(gpa, alloc, "bad.zon", ".{ .port = 8081, .not_a_real_option = true }", false),
    );
    try std.testing.expectError(
        error.InvalidConfig,
        parseFileBytes(gpa, alloc, "bad.json", "{\"port\": 8081, \"not_a_real_option\": true}", false),
    );
}

test "invalid enum values in config are rejected" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    var cfg = ServeConfig.initDefaults("/default.gguf");
    const bad_ple = try parseFileBytes(gpa, alloc, "p.zon", ".{ .ple = \"bogus\" }", false);
    try std.testing.expectError(error.InvalidPleMode, applyFileConfig(alloc, &cfg, bad_ple, null, false));

    const bad_eff = try parseFileBytes(gpa, alloc, "e.json", "{\"reasoning_effort\": \"turbo\"}", false);
    try std.testing.expectError(error.InvalidReasoningEffort, applyFileConfig(alloc, &cfg, bad_eff, null, false));

    const bad_pol = try parseFileBytes(gpa, alloc, "v.zon", ".{ .vram_policy = \"random\" }", false);
    try std.testing.expectError(error.InvalidVramPolicy, applyFileConfig(alloc, &cfg, bad_pol, null, false));
}

test "CLI override precedence beats config file regardless of argument order" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const zon_content =
        \\.{
        \\    .port = 8081,
        \\    .host = "127.0.0.1",
        \\    .model = "~/models/from-config.gguf",
        \\    .auto_vram = true,
        \\    .vram_budget = 13312,
        \\    .vram_ceiling = 23200,
        \\    .mtp = false,
        \\    .tts_voice = "custom_voice",
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "voice.zon", .data = zon_content });

    const dir_path = try tmp.dir.realPathFileAlloc(io, "voice.zon", gpa);
    defer gpa.free(dir_path);

    // Case 1: CLI flags AFTER --config
    {
        const args = [_][]const u8{
            "neutrino-serve",
            "--config",
            dir_path,
            "--port",
            "8082",
            "--mtp",
            "--tts-voice",
            "amy",
        };
        var loaded = try loadFromArgs(gpa, io, &args, .{
            .default_model_path = "/default.gguf",
            .home_dir = "/home/tester",
            .log_errors = false,
        });
        defer loaded.deinit();

        try std.testing.expect(!loaded.show_help);
        try std.testing.expectEqual(@as(u16, 8082), loaded.config.port);
        try std.testing.expectEqualStrings("/home/tester/models/from-config.gguf", loaded.config.model);
        try std.testing.expect(loaded.config.auto_vram);
        try std.testing.expectEqual(@as(u64, 13312), loaded.config.vram_budget);
        try std.testing.expectEqual(@as(u64, 23200), loaded.config.vram_ceiling);
        try std.testing.expectEqual(@as(u64, 23200), loaded.config.vram_max);
        try std.testing.expect(loaded.config.mtp);
        try std.testing.expectEqualStrings("amy", loaded.config.tts_voice);
    }

    // Case 2: CLI flags BEFORE --config=... still win over file values
    {
        const eq_arg = try gpa.print("--config={s}", .{dir_path});
        defer gpa.free(eq_arg);

        const args = [_][]const u8{
            "neutrino-serve",
            "--port",
            "8099",
            "--no-auto-vram",
            "--model",
            "~/models/from-cli.gguf",
            eq_arg,
        };
        var loaded = try loadFromArgs(gpa, io, &args, .{
            .default_model_path = "/default.gguf",
            .home_dir = "/home/tester",
            .log_errors = false,
        });
        defer loaded.deinit();

        try std.testing.expectEqual(@as(u16, 8099), loaded.config.port);
        try std.testing.expect(!loaded.config.auto_vram);
        try std.testing.expectEqualStrings("/home/tester/models/from-cli.gguf", loaded.config.model);
        try std.testing.expectEqualStrings("custom_voice", loaded.config.tts_voice);
    }

    // Case 3: JSON config file loaded via --config
    {
        try tmp.dir.writeFile(io, .{
            .sub_path = "voice.json",
            .data = "{\"port\": 8085, \"tts_voice\": \"gaspard\", \"stt_model\": \"~/stt.gguf\"}",
        });
        const json_path = try tmp.dir.realPathFileAlloc(io, "voice.json", gpa);
        defer gpa.free(json_path);

        const args = [_][]const u8{ "neutrino-serve", "--config", json_path, "--port", "8086" };
        var loaded = try loadFromArgs(gpa, io, &args, .{
            .default_model_path = "/default.gguf",
            .home_dir = "/home/tester",
            .log_errors = false,
        });
        defer loaded.deinit();

        try std.testing.expectEqual(@as(u16, 8086), loaded.config.port);
        try std.testing.expectEqualStrings("gaspard", loaded.config.tts_voice);
        try std.testing.expectEqualStrings("/home/tester/stt.gguf", loaded.config.stt_model.?);
    }

    // Case 4: --help short-circuits without requiring config file read
    {
        const args = [_][]const u8{ "neutrino-serve", "--config", "/does/not/exist.zon", "--help" };
        var loaded = try loadFromArgs(gpa, io, &args, .{
            .default_model_path = "/default.gguf",
            .log_errors = false,
        });
        defer loaded.deinit();
        try std.testing.expect(loaded.show_help);
    }

    // Case 5: missing config file returns ConfigReadFailed
    {
        const args = [_][]const u8{ "neutrino-serve", "--config", "/nonexistent/neutrino_missing.zon" };
        try std.testing.expectError(
            error.ConfigReadFailed,
            loadFromArgs(gpa, io, &args, .{
                .default_model_path = "/default.gguf",
                .log_errors = false,
            }),
        );
    }
}

test "configs/serve.example.zon parses cleanly" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const args = [_][]const u8{ "neutrino-serve", "--config", "configs/serve.example.zon" };
    var loaded = try loadFromArgs(gpa, io, &args, .{
        .default_model_path = "/default.gguf",
        .home_dir = "/home/example",
        .log_errors = false,
    });
    defer loaded.deinit();

    try std.testing.expectEqual(@as(u16, 8081), loaded.config.port);
    try std.testing.expect(loaded.config.auto_vram);
    try std.testing.expectEqual(@as(u64, 13312), loaded.config.vram_budget);
    try std.testing.expectEqual(@as(u64, 22000), loaded.config.vram_ceiling);
    try std.testing.expectEqualStrings(
        "/home/example/.local/share/llamacpp-models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        loaded.config.model,
    );
}

test "validate catches contradictory, incomplete, and profile-incompatible flags (#81)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Elastic auto_vram defaults to ON when compiled with elastic_vram, OFF otherwise.
    {
        const args = [_][]const u8{"neutrino-serve"};
        var elastic_cfg = try loadFromArgs(gpa, io, &args, .{
            .default_model_path = "/m.gguf",
            .log_errors = false,
            .capabilities = .{ .elastic_vram = true },
        });
        defer elastic_cfg.deinit();
        try std.testing.expect(elastic_cfg.config.auto_vram);

        var solo_cfg = try loadFromArgs(gpa, io, &args, .{
            .default_model_path = "/m.gguf",
            .log_errors = false,
            .capabilities = .{ .multi_client = false, .elastic_vram = false, .enable_stt = false, .enable_tts = false },
        });
        defer solo_cfg.deinit();
        try std.testing.expect(!solo_cfg.config.auto_vram);
    }

    // 2. Contradictory --mmproj + --no-vision.
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--mmproj", "/mm.gguf", "--no-vision",
    }, .{ .default_model_path = "/m.gguf", .log_errors = false }));

    // 3. Explicit --vram-max < --vram-ceiling and --vram-budget > --vram-ceiling.
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--vram-ceiling", "23000", "--vram-max", "22000",
    }, .{ .default_model_path = "/m.gguf", .log_errors = false }));
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--vram-ceiling", "20000", "--vram-budget", "21000",
    }, .{ .default_model_path = "/m.gguf", .log_errors = false }));

    // 4. Elastic flags on non-elastic build.
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--auto-vram",
    }, .{
        .default_model_path = "/m.gguf",
        .log_errors = false,
        .capabilities = .{ .elastic_vram = false },
    }));

    // 5. Missing compile-time STT/TTS capabilities.
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--stt-model", "/stt.gguf",
    }, .{
        .default_model_path = "/m.gguf",
        .log_errors = false,
        .capabilities = .{ .enable_stt = false },
    }));
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--tts-dir", "/tts", "--tts-mimi", "/mimi.st",
    }, .{
        .default_model_path = "/m.gguf",
        .log_errors = false,
        .capabilities = .{ .enable_tts = false },
    }));

    // 6. Incomplete TTS & ImageGen bundles caught upfront.
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--tts-dir", "/tts",
    }, .{ .default_model_path = "/m.gguf", .log_errors = false }));
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--tts-mimi", "/mimi.st",
    }, .{ .default_model_path = "/m.gguf", .log_errors = false }));
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--image-dit", "/dit.st", "--image-vae", "/vae.st",
    }, .{ .default_model_path = "/m.gguf", .log_errors = false }));

    // 7. Multi-client-only options rejected on solo builds.
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--jev-model", "/jev.gguf",
    }, .{
        .default_model_path = "/m.gguf",
        .log_errors = false,
        .capabilities = .{ .multi_client = false, .elastic_vram = false, .enable_stt = false, .enable_tts = false },
    }));

    // 8. --log-level parses cleanly in CLI.
    {
        var loaded = try loadFromArgs(gpa, io, &.{
            "neutrino-serve", "--log-level", "warn,http=debug",
        }, .{ .default_model_path = "/m.gguf", .log_errors = false });
        defer loaded.deinit();
        try std.testing.expectEqualStrings("warn,http=debug", loaded.config.log_level.?);
    }

    // 9. Secondary image_gen pipeline inherits primary TE/tokenizer or fails if missing (`#111`).
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--image2-dit", "/ideo.st", "--image2-vae", "/flux_vae.st",
    }, .{ .default_model_path = "/m.gguf", .log_errors = false }));
    {
        var loaded = try loadFromArgs(gpa, io, &.{
            "neutrino-serve",    "--image-dit", "/qwen.st",     "--image-te", "/te.st",       "--image-vae", "/qvae.st",
            "--image-tokenizer", "/tok",        "--image2-dit", "/ideo.st",   "--image2-vae", "/fvae.st",
        }, .{ .default_model_path = "/m.gguf", .log_errors = false });
        defer loaded.deinit();
        try std.testing.expectEqualStrings("/ideo.st", loaded.config.image2_dit.?);
        try std.testing.expectEqualStrings("/fvae.st", loaded.config.image2_vae.?);
    }

    // 10. NemoChonk CLI flags parse and validate bounds cleanly (#121).
    {
        var loaded = try loadFromArgs(gpa, io, &.{
            "neutrino-serve", "--nemochonk-dir", "~/models/nemochonk", "--nemochonk-ctx", "1048576", "--nemochonk-mtp", "3",
        }, .{ .default_model_path = "/m.gguf", .home_dir = "/home/tester", .log_errors = false });
        defer loaded.deinit();
        try std.testing.expectEqualStrings("/home/tester/models/nemochonk", loaded.config.nemochonk_dir.?);
        try std.testing.expectEqual(@as(u32, 1_048_576), loaded.config.nemochonk_ctx);
        try std.testing.expectEqual(@as(u32, 3), loaded.config.nemochonk_mtp);
    }
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--nemochonk-dir", "/nc", "--nemochonk-mtp", "4",
    }, .{ .default_model_path = "/m.gguf", .log_errors = false }));
    try std.testing.expectError(error.InvalidConfig, loadFromArgs(gpa, io, &.{
        "neutrino-serve", "--nemochonk-dir", "/nc", "--nemochonk-ctx", "128",
    }, .{ .default_model_path = "/m.gguf", .log_errors = false }));
}
