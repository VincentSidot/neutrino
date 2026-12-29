//! Native split configuration loader for the Neutrino Unified AI Daemon (`#147`).
//!
//! Separates shared daemon infrastructure & multimodal auxiliary engines
//! (`daemon.zon`) from strictly typed per-model definitions (`models.d/*.zon`):
//!
//! ```text
//! ~/.config/neutrino/
//! ├── daemon.zon            # host, port (13703), RAM/VRAM caps, idle_unload_s, L3 NVMe, aux engines
//! └── models.d/             # loaded natively in lexical order (no bash concat!)
//!     ├── 10-nemochonk.zon  # `.nemochonk = .{ ... }`
//!     └── 20-qwen4.zon      # `.qwen4 = .{ ... }`
//! ```
//!
//! Safety rules enforced with hard-fail validation:
//! - Unknown fields are rejected by ZON/JSON parsers in both `daemon.zon` and `models.d/*.zon`.
//! - Architecture options live inside typed `.nemochonk` / `.qwen4` sub-structs so
//!   model-specific settings can never leak across architectures.
//! - Duplicate model `id`s, empty/`"default"` `id`s, or unknown `default_model` fail fast.

const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights");
const tokenizer = @import("tokenizer");
const elastic_moe = @import("elastic_moe.zig");
const config = @import("config.zig");
const config_io = @import("config_io.zig");
const image_config = @import("image_config.zig");
const sampling_presets = @import("sampling_presets.zig");

const log = std.log.scoped(.serve_daemon);
const Allocator = std.mem.Allocator;

/// Default Neutrino Unified AI Daemon HTTP port (fine-structure constant `1/137.036`).
pub const default_daemon_port: u16 = 13703;
/// Default idle LLM auto-unload timeout in seconds (`15 min` -> `0 MiB` VRAM).
pub const default_idle_unload_s: u64 = 900;
/// Default host RAM headroom preserved for desktop / OS / builds (`12 GiB`).
pub const default_ram_min_free_mib: u64 = 12_288;

/// ZON/JSON schema for the shared `daemon.zon` file.
pub const DaemonFileConfig = struct {
    // Server
    host: ?[]const u8 = null,
    port: ?u16 = null,
    api_key: ?[]const u8 = null,
    ui_dir: ?[]const u8 = null,
    log_level: ?[]const u8 = null,

    // Catalog & lifecycle
    models_dir: ?[]const u8 = null,
    default_model: ?[]const u8 = null,
    autoload_on_request: ?bool = null,
    idle_unload_s: ?u64 = null,

    // Strict VRAM & RAM governance
    auto_vram: ?bool = null,
    vram_ceiling: ?u64 = null,
    vram_max: ?u64 = null,
    vram_policy: ?[]const u8 = null,
    ram_min_free_mib: ?u64 = null,

    // Shared L3 NVMe KV cold store
    kv_disk_dir: ?[]const u8 = null,
    kv_disk_max_gib: ?u64 = null,
    kv_require_key: ?bool = null,

    // Shared multimodal auxiliary engines (declared ONCE, 0 MiB VRAM at rest under VramArbiter)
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

    // Ephemeral Image Generation (primary + optional secondary DiT)
    image_dit: ?[]const u8 = null,
    image_te: ?[]const u8 = null,
    image_vae: ?[]const u8 = null,
    image_tokenizer: ?[]const u8 = null,
    image_loras_dir: ?[]const u8 = null,
    image2_dit: ?[]const u8 = null,
    image2_vae: ?[]const u8 = null,
    image2_te: ?[]const u8 = null,
    image2_tokenizer: ?[]const u8 = null,
    image_models: ?[]const image_config.ImageModelEntry = null,

    // Local RAG & CPU Prompt-Injection Guard
    embed_model: ?[]const u8 = null,
    rerank_model: ?[]const u8 = null,
    rag_ttl_s: ?u64 = null,
    guard_model: ?[]const u8 = null,
};

/// ZON/JSON schema for a NemoChonk-Nano-95B-A7B model preset inside `models.d/*.zon`.
pub const NemoChonkModelFile = struct {
    dir: []const u8,
    g8i8_dir: ?[]const u8 = null,
    dflash_path: ?[]const u8 = null,
    lora: ?[]const u8 = null,
    lora_scale: ?f32 = null,
    lora_mode: ?[]const u8 = null,
    ctx: ?u32 = null,
    mtp: ?u32 = null,
    cold_policy: ?[]const u8 = null,
    kv_mode: ?[]const u8 = null,
    prefill_chunk: ?u32 = null,
    vram_budget: ?u64 = null,
    cpu_threads: ?usize = null,
};

/// ZON/JSON schema for a Qwen4-35B-A3B (GGUF) model preset inside `models.d/*.zon`.
pub const Qwen4ModelFile = struct {
    model: []const u8,
    dflash_path: ?[]const u8 = null,
    lora: ?[]const u8 = null,
    lora_scale: ?f32 = null,
    lora_mode: ?[]const u8 = null,
    ple_path: ?[]const u8 = null,
    mmproj: ?[]const u8 = null,
    no_vision: ?bool = null,
    ple: ?[]const u8 = null,
    mtp: ?bool = null,
    prefill_chunk: ?u32 = null,
    vram_budget: ?u64 = null,
    hybrid_cpu_moe: ?bool = null,
    hybrid_cpu_threads: ?usize = null,
};

/// ZON/JSON schema for a Muse-Glimmer-1.5-30B (GGUF) model preset inside `models.d/*.zon`.
pub const GlimmerModelFile = struct {
    model: []const u8,
    dflash_path: ?[]const u8 = null,
    lora: ?[]const u8 = null,
    lora_scale: ?f32 = null,
    lora_mode: ?[]const u8 = null,
    mmproj: ?[]const u8 = null,
    ctx: ?u32 = null,
    initial_kv_cap: ?u32 = null,
    kv_mode: ?[]const u8 = null,
    host_token_embd: ?bool = null,
    prefill_chunk: ?u32 = null,
};

/// ZON/JSON schema for one per-model file inside `models.d/*.zon`.
/// Exactly one architecture payload (`nemochonk`, `qwen4`, or `glimmer`) must be set.
pub const ModelFileConfig = struct {
    id: []const u8,
    description: ?[]const u8 = null,
    reasoning_effort: ?[]const u8 = null,
    sampling: ?sampling_presets.SamplingOverride = null,
    sampling_thinking: ?sampling_presets.SamplingOverride = null,
    sampling_non_thinking: ?sampling_presets.SamplingOverride = null,
    nemochonk: ?NemoChonkModelFile = null,
    qwen4: ?Qwen4ModelFile = null,
    glimmer: ?GlimmerModelFile = null,
};

/// Resolved NemoChonk preset parameters.
pub const NemoChonkSpec = struct {
    dir: []const u8,
    g8i8_dir: ?[]const u8 = null,
    dflash_path: ?[]const u8 = null,
    lora_path: ?[]const u8 = null,
    lora_scale: f32 = 1.0,
    lora_mode: weights.lora.ApplyMode = .auto,
    ctx: u32 = 1_048_576,
    mtp: u32 = 3,
    cold_policy: []const u8 = "max",
    kv_mode: []const u8 = "auto",
    prefill_chunk: u32 = 0,
    vram_budget: u64 = 0,
    cpu_threads: usize = 0,
};

/// Resolved Qwen4 preset parameters.
pub const Qwen4Spec = struct {
    model: []const u8,
    dflash_path: ?[]const u8 = null,
    lora_path: ?[]const u8 = null,
    lora_scale: f32 = 1.0,
    lora_mode: weights.lora.ApplyMode = .auto,
    ple_path: ?[]const u8 = null,
    mmproj: ?[]const u8 = null,
    no_vision: bool = false,
    ple: weights.ple.Mode = .mmap,
    mtp: bool = true,
    prefill_chunk: u32 = 0,
    vram_budget: u64 = 0,
    hybrid_cpu_moe: bool = false,
    hybrid_cpu_threads: usize = 0,
};

/// Resolved Muse-Glimmer-1.5-30B preset parameters.
pub const GlimmerSpec = struct {
    model: []const u8,
    dflash_path: ?[]const u8 = null,
    lora_path: ?[]const u8 = null,
    lora_scale: f32 = 1.0,
    lora_mode: weights.lora.ApplyMode = .auto,
    mmproj: ?[]const u8 = null,
    ctx: u32 = 1_048_576,
    initial_kv_cap: u32 = 65_536,
    kv_mode: []const u8 = "auto",
    host_token_embd: bool = true,
    prefill_chunk: u32 = 64,
};

/// Tagged architecture payload for a resolved `ModelPreset`.
pub const ModelArch = union(enum) {
    nemochonk: NemoChonkSpec,
    qwen4: Qwen4Spec,
    glimmer: GlimmerSpec,

    /// Canonical architecture identifier string for `/v1/models` and logs.
    pub fn name(self: ModelArch) []const u8 {
        return switch (self) {
            .nemochonk => "nemochonk",
            .qwen4 => "qwen4",
            .glimmer => "glimmer",
        };
    }
};

/// One validated model entry loaded from `models.d/*.zon`.
pub const ModelPreset = struct {
    id: []const u8,
    description: ?[]const u8 = null,
    source_path: []const u8 = "",
    reasoning_effort: tokenizer.ReasoningEffort = .high,
    sampling_presets: sampling_presets.PresetOverrides = .{},
    arch: ModelArch,
};

/// Resolved shared daemon configuration (`daemon.zon`).
pub const DaemonConfig = struct {
    // Server
    host: []const u8 = "127.0.0.1",
    port: u16 = default_daemon_port,
    api_key: ?[]const u8 = null,
    ui_dir: ?[]const u8 = null,
    log_level: ?[]const u8 = null,

    // Catalog & lifecycle
    models_dir: []const u8 = "models.d",
    default_model: ?[]const u8 = null,
    autoload_on_request: bool = true,
    idle_unload_s: u64 = default_idle_unload_s,

    // VRAM & RAM governance
    auto_vram: bool = true,
    vram_ceiling: u64 = cuda.transfer.fallback_vram_ceiling_mib,
    vram_max: u64 = cuda.transfer.fallback_vram_max_mib,
    vram_ceiling_explicit: bool = false,
    vram_max_explicit: bool = false,
    vram_policy: elastic_moe.Policy = .auto,
    ram_min_free_mib: u64 = default_ram_min_free_mib,

    // Shared L3 NVMe KV cold store
    kv_disk_dir: ?[]const u8 = null,
    kv_disk_max_gib: u64 = 24,
    kv_require_key: bool = false,

    // Shared multimodal auxiliary engines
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

    // Local RAG & CPU Guard
    embed_model: ?[]const u8 = null,
    rerank_model: ?[]const u8 = null,
    rag_ttl_s: u64 = 120,
    guard_model: ?[]const u8 = null,

    /// Resolves `vram_max` and `vram_ceiling` from live GPU `card_total_mib` (`#192`).
    pub fn applyCardVramLimits(self: *DaemonConfig, card_total_mib: ?u64) void {
        const res = cuda.transfer.resolveCardVramLimits(
            card_total_mib,
            if (self.vram_max_explicit) self.vram_max else null,
            if (self.vram_ceiling_explicit) self.vram_ceiling else null,
        );
        self.vram_max = res.vram_max_mib;
        self.vram_ceiling = res.vram_ceiling_mib;
    }

    /// True when at least one GPU-backed auxiliary engine is configured (requires a
    /// persistent daemon-level CUDA context so pinned host buffers stay valid across LLM swaps).
    pub fn hasGpuAux(self: DaemonConfig) bool {
        return self.stt_model != null or
            self.tts_dir != null or
            self.jev_model != null or
            self.image_dit != null or
            self.image2_dit != null or
            self.image_models.len > 0 or
            self.embed_model != null or
            self.rerank_model != null;
    }

    /// Materializes shared daemon + auxiliary settings into a `ServeConfig` view for `AuxEngines.open`.
    pub fn toAuxServeConfig(self: DaemonConfig) config.ServeConfig {
        return .{
            .host = self.host,
            .port = self.port,
            .api_key = self.api_key,
            .ui_dir = self.ui_dir,
            .log_level = self.log_level,
            .model = "",
            .auto_vram = self.auto_vram,
            .vram_ceiling = self.vram_ceiling,
            .vram_max = self.vram_max,
            .vram_policy = self.vram_policy,
            .kv_disk_dir = self.kv_disk_dir,
            .kv_disk_max_gib = self.kv_disk_max_gib,
            .kv_require_key = self.kv_require_key,
            .stt_model = self.stt_model,
            .stt_ttl_s = self.stt_ttl_s,
            .tts_dir = self.tts_dir,
            .tts_mimi = self.tts_mimi,
            .tts_voices_dir = self.tts_voices_dir,
            .tts_lexicon = self.tts_lexicon,
            .tts_voice = self.tts_voice,
            .tts_ttl_s = self.tts_ttl_s,
            .jev_model = self.jev_model,
            .jev_ttl_s = self.jev_ttl_s,
            .image_dit = self.image_dit,
            .image_te = self.image_te,
            .image_vae = self.image_vae,
            .image_tokenizer = self.image_tokenizer,
            .image_loras_dir = self.image_loras_dir,
            .image2_dit = self.image2_dit,
            .image2_vae = self.image2_vae,
            .image2_te = self.image2_te,
            .image2_tokenizer = self.image2_tokenizer,
            .image_models = self.image_models,
            .embed_model = self.embed_model,
            .rerank_model = self.rerank_model,
            .rag_ttl_s = self.rag_ttl_s,
            .guard_model = self.guard_model,
        };
    }
};

/// Options controlling `loadDaemonConfig`.
pub const LoadDaemonOptions = struct {
    home_dir: ?[]const u8 = null,
    /// Optional explicit override for `models_dir` (e.g. `--models-dir <dir>`).
    models_dir_override: ?[]const u8 = null,
    log_errors: bool = true,
    capabilities: config.BuildCapabilities = .{},
};

/// Fully parsed and validated daemon configuration + model catalog, owning its arena.
pub const LoadedDaemonConfig = struct {
    daemon: DaemonConfig,
    models: []const ModelPreset,
    daemon_path: []const u8,
    models_dir: []const u8,
    arena: std.heap.ArenaAllocator,

    /// Releases all arena-backed config strings and preset slices.
    pub fn deinit(self: *LoadedDaemonConfig) void {
        self.arena.deinit();
    }

    /// Looks up a configured model preset by exact `id`.
    pub fn findModel(self: *const LoadedDaemonConfig, id: []const u8) ?*const ModelPreset {
        for (self.models) |*m| {
            if (std.mem.eql(u8, m.id, id)) return m;
        }
        return null;
    }

    /// Materializes a validated `config.ServeConfig` combining shared `daemon` settings
    /// with the selected `ModelPreset` (explicit `model_id`, else `daemon.default_model`,
    /// else the sole configured preset when `models.len == 1`).
    pub fn toServeConfig(
        self: *const LoadedDaemonConfig,
        model_id: ?[]const u8,
        caps: config.BuildCapabilities,
        log_errors: bool,
    ) config.Error!config.ServeConfig {
        const preset: *const ModelPreset = blk: {
            if (model_id) |want| {
                break :blk self.findModel(want) orelse {
                    if (log_errors) log.err("unknown model id '{s}' (not found in {s})", .{ want, self.models_dir });
                    return error.InvalidConfig;
                };
            }
            if (self.daemon.default_model) |def_id| {
                break :blk self.findModel(def_id) orelse {
                    if (log_errors) log.err("default_model '{s}' not found in {s}", .{ def_id, self.models_dir });
                    return error.InvalidConfig;
                };
            }
            if (self.models.len == 1) break :blk &self.models[0];
            if (log_errors) {
                log.err("no model selected: pass --model-id <id> or set default_model in {s}", .{self.daemon_path});
            }
            return error.InvalidConfig;
        };

        var sc: config.ServeConfig = .{
            .host = self.daemon.host,
            .port = self.daemon.port,
            .api_key = self.daemon.api_key,
            .ui_dir = self.daemon.ui_dir,
            .log_level = self.daemon.log_level,
            .model = "",
            .model_name = preset.id,
            .reasoning_effort = preset.reasoning_effort,
            .sampling_presets = preset.sampling_presets,
            .auto_vram = self.daemon.auto_vram,
            .vram_ceiling = self.daemon.vram_ceiling,
            .vram_max = self.daemon.vram_max,
            .vram_policy = self.daemon.vram_policy,
            .kv_disk_dir = self.daemon.kv_disk_dir,
            .kv_disk_max_gib = self.daemon.kv_disk_max_gib,
            .kv_require_key = self.daemon.kv_require_key,
            .stt_model = self.daemon.stt_model,
            .stt_ttl_s = self.daemon.stt_ttl_s,
            .tts_dir = self.daemon.tts_dir,
            .tts_mimi = self.daemon.tts_mimi,
            .tts_voices_dir = self.daemon.tts_voices_dir,
            .tts_lexicon = self.daemon.tts_lexicon,
            .tts_voice = self.daemon.tts_voice,
            .tts_ttl_s = self.daemon.tts_ttl_s,
            .jev_model = self.daemon.jev_model,
            .jev_ttl_s = self.daemon.jev_ttl_s,
            .image_dit = self.daemon.image_dit,
            .image_te = self.daemon.image_te,
            .image_vae = self.daemon.image_vae,
            .image_tokenizer = self.daemon.image_tokenizer,
            .image_loras_dir = self.daemon.image_loras_dir,
            .image2_dit = self.daemon.image2_dit,
            .image2_vae = self.daemon.image2_vae,
            .image2_te = self.daemon.image2_te,
            .image2_tokenizer = self.daemon.image2_tokenizer,
            .image_models = self.daemon.image_models,
            .embed_model = self.daemon.embed_model,
            .rerank_model = self.daemon.rerank_model,
            .rag_ttl_s = self.daemon.rag_ttl_s,
            .guard_model = self.daemon.guard_model,
        };

        switch (preset.arch) {
            .nemochonk => |nc| {
                sc.nemochonk_dir = nc.dir;
                sc.dflash_path = nc.dflash_path;
                sc.lora_path = nc.lora_path;
                sc.lora_scale = nc.lora_scale;
                sc.lora_mode = nc.lora_mode;
                sc.nemochonk_ctx = nc.ctx;
                sc.nemochonk_mtp = nc.mtp;
                sc.nemochonk_cold_policy = nc.cold_policy;
                sc.nemochonk_kv_mode = nc.kv_mode;
                sc.prefill_chunk = nc.prefill_chunk;
                sc.vram_budget = nc.vram_budget;
                sc.hybrid_cpu_threads = nc.cpu_threads;
            },
            .qwen4 => |q4| {
                sc.model = q4.model;
                sc.dflash_path = q4.dflash_path;
                sc.lora_path = q4.lora_path;
                sc.lora_scale = q4.lora_scale;
                sc.lora_mode = q4.lora_mode;
                sc.ple_path = q4.ple_path;
                sc.mmproj = q4.mmproj;
                sc.no_vision = q4.no_vision;
                sc.ple = q4.ple;
                sc.mtp = q4.mtp;
                sc.prefill_chunk = q4.prefill_chunk;
                sc.vram_budget = q4.vram_budget;
                sc.hybrid_cpu_moe = q4.hybrid_cpu_moe;
                sc.hybrid_cpu_threads = q4.hybrid_cpu_threads;
            },
            .glimmer => |gl| {
                sc.model = gl.model;
                sc.dflash_path = gl.dflash_path;
                sc.lora_path = gl.lora_path;
                sc.lora_scale = gl.lora_scale;
                sc.lora_mode = gl.lora_mode;
                sc.mmproj = gl.mmproj;
                sc.prefill_chunk = gl.prefill_chunk;
            },
        }

        try config.validate(&sc, caps, log_errors);
        return sc;
    }
};

/// Loads `daemon.zon` and all per-model `models.d/*.zon` files in strict lexical order.
pub fn loadDaemonConfig(
    gpa: Allocator,
    io: std.Io,
    raw_daemon_path: []const u8,
    opts: LoadDaemonOptions,
) config.Error!LoadedDaemonConfig {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const aa = arena.allocator();

    const daemon_path = try config.expandTilde(aa, raw_daemon_path, opts.home_dir);
    const daemon_bytes = readFileAll(aa, io, daemon_path, opts.log_errors) catch |err| return err;
    const raw_daemon = try parseStructBytes(DaemonFileConfig, gpa, aa, daemon_path, daemon_bytes, opts.log_errors);

    var daemon = try resolveDaemonConfig(aa, raw_daemon, opts.home_dir, opts.capabilities, opts.log_errors);
    if (opts.models_dir_override) |ov| {
        daemon.models_dir = try config.expandTilde(aa, ov, opts.home_dir);
    }
    const resolved_models_dir = try resolveRelativeDir(aa, daemon_path, daemon.models_dir);
    daemon.models_dir = resolved_models_dir;

    const model_files = try collectLexicalModelFiles(aa, io, resolved_models_dir, opts.log_errors);
    var presets: std.ArrayList(ModelPreset) = .empty;
    errdefer presets.deinit(aa);
    try presets.ensureTotalCapacity(aa, model_files.len);

    for (model_files) |full_path| {
        const bytes = try readFileAll(aa, io, full_path, opts.log_errors);
        const raw_model = try parseStructBytes(ModelFileConfig, gpa, aa, full_path, bytes, opts.log_errors);
        const preset = try resolveModelPreset(aa, raw_model, full_path, opts.home_dir, opts.log_errors);
        try checkDuplicateId(presets.items, preset.id, full_path, opts.log_errors);
        presets.appendAssumeCapacity(preset);
    }

    try validateDaemonCatalog(&daemon, presets.items, opts.capabilities, opts.log_errors);

    return .{
        .daemon = daemon,
        .models = presets.items,
        .daemon_path = daemon_path,
        .models_dir = resolved_models_dir,
        .arena = arena,
    };
}

/// Pure in-memory loader for unit tests (parses `daemon_src` + `model_sources` slices).
pub fn parseDaemonAndModels(
    gpa: Allocator,
    daemon_src: []const u8,
    model_sources: []const struct { path: []const u8, bytes: []const u8 },
    opts: LoadDaemonOptions,
) config.Error!LoadedDaemonConfig {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const aa = arena.allocator();

    const raw_daemon = try parseStructBytes(DaemonFileConfig, gpa, aa, "daemon.zon", daemon_src, opts.log_errors);
    const daemon = try resolveDaemonConfig(aa, raw_daemon, opts.home_dir, opts.capabilities, opts.log_errors);

    var presets: std.ArrayList(ModelPreset) = .empty;
    errdefer presets.deinit(aa);
    try presets.ensureTotalCapacity(aa, model_sources.len);
    for (model_sources) |ms| {
        const raw_model = try parseStructBytes(ModelFileConfig, gpa, aa, ms.path, ms.bytes, opts.log_errors);
        const preset = try resolveModelPreset(aa, raw_model, ms.path, opts.home_dir, opts.log_errors);
        try checkDuplicateId(presets.items, preset.id, ms.path, opts.log_errors);
        presets.appendAssumeCapacity(preset);
    }

    try validateDaemonCatalog(&daemon, presets.items, opts.capabilities, opts.log_errors);

    return .{
        .daemon = daemon,
        .models = presets.items,
        .daemon_path = "daemon.zon",
        .models_dir = daemon.models_dir,
        .arena = arena,
    };
}

fn readFileAll(aa: Allocator, io: std.Io, path: []const u8, log_errors: bool) config.Error![]u8 {
    return config_io.readFileAll(aa, io, path, 4 * 1024 * 1024, log_errors);
}

fn parseStructBytes(
    comptime T: type,
    gpa: Allocator,
    aa: Allocator,
    path_hint: []const u8,
    bytes: []const u8,
    log_errors: bool,
) config.Error!T {
    return config_io.parseStructBytes(T, gpa, aa, path_hint, bytes, log_errors);
}

const expandOpt = config_io.expandOptionalTilde;

fn resolveRelativeDir(aa: Allocator, daemon_path: []const u8, models_dir: []const u8) Allocator.Error![]const u8 {
    if (std.Io.Dir.path.isAbsolute(models_dir)) return models_dir;
    const base_dir = std.Io.Dir.path.dirname(daemon_path) orelse return models_dir;
    return std.Io.Dir.path.join(aa, &.{ base_dir, models_dir });
}

fn collectLexicalModelFiles(
    aa: Allocator,
    io: std.Io,
    dir_path: []const u8,
    log_errors: bool,
) config.Error![]const []const u8 {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| {
        if (log_errors) log.err("failed to open models_dir '{s}': {t}", .{ dir_path, err });
        return error.ConfigReadFailed;
    };
    defer dir.close(io);

    var names: std.ArrayList([]const u8) = .empty;
    errdefer names.deinit(aa);
    var iter = dir.iterate();
    while (iter.next(io) catch |err| {
        if (log_errors) log.err("failed to iterate models_dir '{s}': {t}", .{ dir_path, err });
        return error.ConfigReadFailed;
    }) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        if (!std.mem.endsWith(u8, entry.name, ".zon") and !std.mem.endsWith(u8, entry.name, ".json")) continue;
        try names.append(aa, try aa.dupe(u8, entry.name));
    }

    std.sort.heap([]const u8, names.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    const out = try aa.alloc([]const u8, names.items.len);
    for (names.items, 0..) |name, i| {
        out[i] = try std.Io.Dir.path.join(aa, &.{ dir_path, name });
    }
    return out;
}

fn resolveDaemonConfig(
    aa: Allocator,
    raw: DaemonFileConfig,
    home: ?[]const u8,
    caps: config.BuildCapabilities,
    log_errors: bool,
) config.Error!DaemonConfig {
    var d: DaemonConfig = .{ .auto_vram = caps.elastic_vram };
    if (raw.host) |v| d.host = v;
    if (raw.port) |v| d.port = v;
    if (raw.api_key) |v| d.api_key = v;
    d.ui_dir = try expandOpt(aa, raw.ui_dir, home);
    if (raw.log_level) |v| d.log_level = v;

    if (raw.models_dir) |v| d.models_dir = try config.expandTilde(aa, v, home);
    if (raw.default_model) |v| d.default_model = v;
    if (raw.autoload_on_request) |v| d.autoload_on_request = v;
    if (raw.idle_unload_s) |v| d.idle_unload_s = v;

    if (raw.auto_vram) |v| d.auto_vram = v;
    if (raw.vram_max) |v| {
        d.vram_max = v;
        d.vram_max_explicit = true;
    }
    if (raw.vram_ceiling) |v| {
        d.vram_ceiling = v;
        d.vram_ceiling_explicit = true;
        if (raw.vram_max == null and v > d.vram_max) d.vram_max = v;
    }
    if (raw.vram_policy) |v| {
        d.vram_policy = elastic_moe.Policy.parse(v) orelse {
            if (log_errors) log.err("invalid daemon vram_policy: '{s}'", .{v});
            return error.InvalidVramPolicy;
        };
    }
    if (raw.ram_min_free_mib) |v| d.ram_min_free_mib = v;

    d.kv_disk_dir = try expandOpt(aa, raw.kv_disk_dir, home);
    if (raw.kv_disk_max_gib) |v| d.kv_disk_max_gib = v;
    if (raw.kv_require_key) |v| d.kv_require_key = v;

    d.stt_model = try expandOpt(aa, raw.stt_model, home);
    if (raw.stt_ttl_s) |v| d.stt_ttl_s = v;
    d.tts_dir = try expandOpt(aa, raw.tts_dir, home);
    d.tts_mimi = try expandOpt(aa, raw.tts_mimi, home);
    d.tts_voices_dir = try expandOpt(aa, raw.tts_voices_dir, home);
    d.tts_lexicon = try expandOpt(aa, raw.tts_lexicon, home);
    if (raw.tts_voice) |v| d.tts_voice = v;
    if (raw.tts_ttl_s) |v| d.tts_ttl_s = v;
    d.jev_model = try expandOpt(aa, raw.jev_model, home);
    if (raw.jev_ttl_s) |v| d.jev_ttl_s = v;

    d.image_dit = try expandOpt(aa, raw.image_dit, home);
    d.image_te = try expandOpt(aa, raw.image_te, home);
    d.image_vae = try expandOpt(aa, raw.image_vae, home);
    d.image_tokenizer = try expandOpt(aa, raw.image_tokenizer, home);
    d.image_loras_dir = try expandOpt(aa, raw.image_loras_dir, home);
    d.image2_dit = try expandOpt(aa, raw.image2_dit, home);
    d.image2_vae = try expandOpt(aa, raw.image2_vae, home);
    d.image2_te = try expandOpt(aa, raw.image2_te, home);
    d.image2_tokenizer = try expandOpt(aa, raw.image2_tokenizer, home);
    if (raw.image_models) |entries| {
        d.image_models = try image_config.expandEntries(aa, entries, home);
        image_config.validateEntries(d.image_models, d.image_te, d.image_vae, d.image_tokenizer) catch {
            if (log_errors) log.err("daemon config: invalid image_models entry", .{});
            return error.InvalidConfig;
        };
    }

    d.embed_model = try expandOpt(aa, raw.embed_model, home);
    d.rerank_model = try expandOpt(aa, raw.rerank_model, home);
    if (raw.rag_ttl_s) |v| d.rag_ttl_s = v;
    d.guard_model = try expandOpt(aa, raw.guard_model, home);
    return d;
}

fn isValidModelId(id: []const u8) bool {
    if (id.len == 0 or id.len > 128) return false;
    if (std.mem.eql(u8, id, "default")) return false;
    for (id) |c| {
        if (c <= 0x20 or c >= 0x7f) return false;
    }
    return true;
}

fn resolveModelPreset(
    aa: Allocator,
    raw: ModelFileConfig,
    source_path: []const u8,
    home: ?[]const u8,
    log_errors: bool,
) config.Error!ModelPreset {
    if (!isValidModelId(raw.id)) {
        if (log_errors) log.err("invalid model id '{s}' in {s} (must be 1..128 printable ASCII chars, not 'default')", .{ raw.id, source_path });
        return error.InvalidConfig;
    }

    const effort: tokenizer.ReasoningEffort = if (raw.reasoning_effort) |s|
        tokenizer.ReasoningEffort.parse(s) orelse {
            if (log_errors) log.err("invalid reasoning_effort '{s}' in {s}", .{ s, source_path });
            return error.InvalidReasoningEffort;
        }
    else
        .high;

    const presets: sampling_presets.PresetOverrides = .{
        .base = raw.sampling orelse .{},
        .thinking = raw.sampling_thinking orelse .{},
        .non_thinking = raw.sampling_non_thinking orelse .{},
    };
    try sampling_presets.validatePresets(presets, source_path, log_errors);

    const arch_count: u8 =
        @as(u8, @intFromBool(raw.nemochonk != null)) +
        @as(u8, @intFromBool(raw.qwen4 != null)) +
        @as(u8, @intFromBool(raw.glimmer != null));
    if (arch_count != 1) {
        if (log_errors) {
            log.err("model '{s}' ({s}) must specify exactly one architecture block (.nemochonk, .qwen4, or .glimmer)", .{ raw.id, source_path });
        }
        return error.InvalidConfig;
    }

    const arch: ModelArch = if (raw.nemochonk) |nc| blk: {
        if (nc.dir.len == 0) {
            if (log_errors) log.err("model '{s}' ({s}): nemochonk.dir must be non-empty", .{ raw.id, source_path });
            return error.InvalidConfig;
        }
        const ctx = nc.ctx orelse 1_048_576;
        const mtp = nc.mtp orelse 3;
        const cold_pol = nc.cold_policy orelse "max";
        const kv_m = nc.kv_mode orelse "auto";
        try config_io.validateNemoChonkParams(ctx, mtp, cold_pol, kv_m, source_path, log_errors);
        const nc_lora_mode: weights.lora.ApplyMode = if (nc.lora_mode) |ms|
            weights.lora.ApplyMode.parse(ms) orelse {
                if (log_errors) log.err("model '{s}' ({s}): invalid nemochonk.lora_mode '{s}'", .{ raw.id, source_path, ms });
                return error.InvalidConfig;
            }
        else
            .auto;
        break :blk .{ .nemochonk = .{
            .dir = try config.expandTilde(aa, nc.dir, home),
            .g8i8_dir = try expandOpt(aa, nc.g8i8_dir, home),
            .dflash_path = try expandOpt(aa, nc.dflash_path, home),
            .lora_path = try expandOpt(aa, nc.lora, home),
            .lora_scale = nc.lora_scale orelse 1.0,
            .lora_mode = nc_lora_mode,
            .ctx = ctx,
            .mtp = mtp,
            .cold_policy = cold_pol,
            .kv_mode = kv_m,
            .prefill_chunk = nc.prefill_chunk orelse 0,
            .vram_budget = nc.vram_budget orelse 0,
            .cpu_threads = nc.cpu_threads orelse 0,
        } };
    } else if (raw.qwen4) |q4| blk: {
        if (q4.model.len == 0) {
            if (log_errors) log.err("model '{s}' ({s}): qwen4.model must be non-empty", .{ raw.id, source_path });
            return error.InvalidConfig;
        }
        const ple_mode: weights.ple.Mode = if (q4.ple) |ps|
            config.parsePleMode(ps) orelse {
                if (log_errors) log.err("model '{s}' ({s}): invalid qwen4.ple '{s}'", .{ raw.id, source_path, ps });
                return error.InvalidPleMode;
            }
        else
            .mmap;
        const q4_lora_mode: weights.lora.ApplyMode = if (q4.lora_mode) |ms|
            weights.lora.ApplyMode.parse(ms) orelse {
                if (log_errors) log.err("model '{s}' ({s}): invalid qwen4.lora_mode '{s}'", .{ raw.id, source_path, ms });
                return error.InvalidConfig;
            }
        else
            .auto;
        break :blk .{ .qwen4 = .{
            .model = try config.expandTilde(aa, q4.model, home),
            .dflash_path = try expandOpt(aa, q4.dflash_path, home),
            .lora_path = try expandOpt(aa, q4.lora, home),
            .lora_scale = q4.lora_scale orelse 1.0,
            .lora_mode = q4_lora_mode,
            .ple_path = try expandOpt(aa, q4.ple_path, home),
            .mmproj = try expandOpt(aa, q4.mmproj, home),
            .no_vision = q4.no_vision orelse false,
            .ple = ple_mode,
            .mtp = q4.mtp orelse true,
            .prefill_chunk = q4.prefill_chunk orelse 0,
            .vram_budget = q4.vram_budget orelse 0,
            .hybrid_cpu_moe = q4.hybrid_cpu_moe orelse false,
            .hybrid_cpu_threads = q4.hybrid_cpu_threads orelse 0,
        } };
    } else blk: {
        const gl = raw.glimmer.?;
        if (gl.model.len == 0) {
            if (log_errors) log.err("model '{s}' ({s}): glimmer.model must be non-empty", .{ raw.id, source_path });
            return error.InvalidConfig;
        }
        const ctx = gl.ctx orelse 1_048_576;
        if (ctx < 4096 or ctx > 1_048_576) {
            if (log_errors) log.err("model '{s}' ({s}): glimmer.ctx ({d}) must be in 4096..1048576", .{ raw.id, source_path, ctx });
            return error.InvalidConfig;
        }
        const kv_m = gl.kv_mode orelse "auto";
        if (!std.mem.eql(u8, kv_m, "auto") and !std.mem.eql(u8, kv_m, "f16") and !std.mem.eql(u8, kv_m, "sealkv_q4_1")) {
            if (log_errors) log.err("model '{s}' ({s}): invalid glimmer.kv_mode '{s}'", .{ raw.id, source_path, kv_m });
            return error.InvalidConfig;
        }
        const gl_lora_mode: weights.lora.ApplyMode = if (gl.lora_mode) |ms|
            weights.lora.ApplyMode.parse(ms) orelse {
                if (log_errors) log.err("model '{s}' ({s}): invalid glimmer.lora_mode '{s}'", .{ raw.id, source_path, ms });
                return error.InvalidConfig;
            }
        else
            .auto;
        break :blk .{ .glimmer = .{
            .model = try config.expandTilde(aa, gl.model, home),
            .dflash_path = try expandOpt(aa, gl.dflash_path, home),
            .lora_path = try expandOpt(aa, gl.lora, home),
            .lora_scale = gl.lora_scale orelse 1.0,
            .lora_mode = gl_lora_mode,
            .mmproj = try expandOpt(aa, gl.mmproj, home),
            .ctx = ctx,
            .initial_kv_cap = gl.initial_kv_cap orelse 65_536,
            .kv_mode = kv_m,
            .host_token_embd = gl.host_token_embd orelse true,
            .prefill_chunk = gl.prefill_chunk orelse 64,
        } };
    };

    return .{
        .id = raw.id,
        .description = raw.description,
        .source_path = try aa.dupe(u8, source_path),
        .reasoning_effort = effort,
        .sampling_presets = presets,
        .arch = arch,
    };
}

fn checkDuplicateId(existing: []const ModelPreset, id: []const u8, path: []const u8, log_errors: bool) config.Error!void {
    for (existing) |prev| {
        if (std.mem.eql(u8, prev.id, id)) {
            if (log_errors) {
                log.err("duplicate model id '{s}' in {s} (already defined in {s})", .{ id, path, prev.source_path });
            }
            return error.InvalidConfig;
        }
    }
}

fn validateDaemonCatalog(
    daemon: *const DaemonConfig,
    models: []const ModelPreset,
    caps: config.BuildCapabilities,
    log_errors: bool,
) config.Error!void {
    if (daemon.port == 0) {
        if (log_errors) log.err("invalid daemon port: 0", .{});
        return error.InvalidPort;
    }
    if (daemon.vram_ceiling > daemon.vram_max) {
        if (log_errors) log.err("daemon vram_ceiling ({d} MiB) exceeds vram_max ({d} MiB)", .{ daemon.vram_ceiling, daemon.vram_max });
        return error.InvalidConfig;
    }
    if (daemon.default_model) |def_id| {
        var found = false;
        for (models) |m| {
            if (std.mem.eql(u8, m.id, def_id)) {
                found = true;
                break;
            }
        }
        if (!found) {
            if (log_errors) log.err("daemon default_model '{s}' does not match any preset in models_dir '{s}'", .{ def_id, daemon.models_dir });
            return error.InvalidConfig;
        }
    }
    // Validate shared auxiliary options + every single model preset upfront so broken
    // presets fail immediately at daemon start rather than at first chat request!
    for (models) |m| {
        var tmp = LoadedDaemonConfig{
            .daemon = daemon.*,
            .models = models,
            .daemon_path = "",
            .models_dir = daemon.models_dir,
            .arena = undefined,
        };
        _ = try tmp.toServeConfig(m.id, caps, log_errors);
    }
}

/// Parsed CLI arguments for `--daemon <path>` invocation (`#147`).
pub const DaemonCli = struct {
    daemon_path: []const u8,
    models_dir: ?[]const u8 = null,
    model_id: ?[]const u8 = null,
    host: ?[]const u8 = null,
    port: ?u16 = null,
    log_level: ?[]const u8 = null,
    kv_key_fd: ?i32 = null,
    kv_require_key: bool = false,
    list_models: bool = false,
};

/// Inspects `args` for `--daemon <path>`. Returns `null` when `--daemon` is absent
/// (falling back cleanly to legacy `--config` / CLI handling in `config.loadFromArgs`).
pub fn parseDaemonCli(args: []const []const u8, log_errors: bool) config.Error!?DaemonCli {
    var has_daemon = false;
    for (args[1..]) |a| {
        if (std.mem.eql(u8, a, "--daemon")) {
            has_daemon = true;
            break;
        }
    }
    if (!has_daemon) return null;

    var daemon_path: ?[]const u8 = null;
    var cli: DaemonCli = .{ .daemon_path = "" };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--daemon")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            daemon_path = args[i];
        } else if (std.mem.eql(u8, arg, "--models-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cli.models_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--model-id")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cli.model_id = args[i];
        } else if (std.mem.eql(u8, arg, "--host")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cli.host = args[i];
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            const p = std.fmt.parseInt(u16, args[i], 10) catch return error.InvalidPort;
            if (p == 0) return error.InvalidPort;
            cli.port = p;
        } else if (std.mem.eql(u8, arg, "--log-level")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cli.log_level = args[i];
        } else if (std.mem.eql(u8, arg, "--kv-key-fd")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            cli.kv_key_fd = std.fmt.parseInt(i32, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--kv-require-key")) {
            cli.kv_require_key = true;
        } else if (std.mem.eql(u8, arg, "--list-models")) {
            cli.list_models = true;
        } else {
            if (log_errors) log.err("unknown --daemon argument: '{s}'", .{arg});
            return error.InvalidArguments;
        }
    }
    cli.daemon_path = daemon_path orelse return error.InvalidArguments;
    return cli;
}

/// Prints the validated model catalog to stdout for `--daemon <path> --list-models`.
pub fn printModelCatalog(io: std.Io, loaded: *const LoadedDaemonConfig) void {
    var buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(io, &buf);
    w.interface.print("Daemon config: {s}\nModels dir:    {s}\nListen:        {s}:{d} (idle_unload={d}s, autoload={}, ram_min_free={d} MiB, vram_ceiling={d} MiB)\nModels ({d}):\n", .{
        loaded.daemon_path,
        loaded.models_dir,
        loaded.daemon.host,
        loaded.daemon.port,
        loaded.daemon.idle_unload_s,
        loaded.daemon.autoload_on_request,
        loaded.daemon.ram_min_free_mib,
        loaded.daemon.vram_ceiling,
        loaded.models.len,
    }) catch return;
    for (loaded.models) |m| {
        const is_def = if (loaded.daemon.default_model) |dm| std.mem.eql(u8, dm, m.id) else false;
        const mark: []const u8 = if (is_def) "*" else " ";
        w.interface.print("  {s} {s} [{s}] ({s})\n", .{ mark, m.id, m.arch.name(), m.source_path }) catch return;
    }
    w.interface.flush() catch return;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parseDaemonAndModels loads typed NemoChonk + Qwen4 catalog and expands tilde paths" {
    const gpa = std.testing.allocator;
    const daemon_zon =
        \\.{
        \\    .host = "127.0.0.1",
        \\    .port = 13703,
        \\    .idle_unload_s = 900,
        \\    .ram_min_free_mib = 12288,
        \\    .auto_vram = true,
        \\    .vram_ceiling = 22000,
        \\    .kv_disk_dir = "~/.cache/neutrino-kv",
        \\    .embed_model = "~/models/embed",
        \\    .guard_model = "~/models/guard",
        \\}
    ;
    const nc_zon =
        \\.{
        \\    .id = "nemochonk-nano-95b-a7b",
        \\    .description = "Mistral Large 5 Nano",
        \\    .reasoning_effort = "high",
        \\    .nemochonk = .{
        \\        .dir = "~/models/nemochonk",
        \\        .ctx = 1048576,
        \\        .mtp = 3,
        \\        .cold_policy = "max",
        \\        .kv_mode = "auto",
        \\    },
        \\}
    ;
    const q4_zon =
        \\.{
        \\    .id = "qwen4-35b-a3b",
        \\    .reasoning_effort = "low",
        \\    .qwen4 = .{
        \\        .model = "~/models/qwen4.gguf",
        \\        .mmproj = "~/models/mmproj.gguf",
        \\        .vram_budget = 13312,
        \\        .ple = "mmap",
        \\    },
        \\}
    ;

    var loaded = try parseDaemonAndModels(gpa, daemon_zon, &.{
        .{ .path = "10-nemochonk.zon", .bytes = nc_zon },
        .{ .path = "20-qwen4.zon", .bytes = q4_zon },
    }, .{
        .home_dir = "/home/tester",
        .log_errors = false,
    });
    defer loaded.deinit();

    try std.testing.expectEqual(@as(u16, 13703), loaded.daemon.port);
    try std.testing.expectEqual(@as(u64, 900), loaded.daemon.idle_unload_s);
    try std.testing.expectEqual(@as(u64, 12288), loaded.daemon.ram_min_free_mib);
    try std.testing.expectEqualStrings("/home/tester/.cache/neutrino-kv", loaded.daemon.kv_disk_dir.?);
    try std.testing.expectEqual(@as(usize, 2), loaded.models.len);

    const sc_nc = try loaded.toServeConfig("nemochonk-nano-95b-a7b", .{}, false);
    try std.testing.expectEqual(@as(u16, 13703), sc_nc.port);
    try std.testing.expectEqualStrings("/home/tester/models/nemochonk", sc_nc.nemochonk_dir.?);
    try std.testing.expectEqual(@as(u32, 1_048_576), sc_nc.nemochonk_ctx);
    try std.testing.expectEqual(@as(u32, 3), sc_nc.nemochonk_mtp);
    try std.testing.expectEqualStrings("/home/tester/models/embed", sc_nc.embed_model.?);
    try std.testing.expectEqualStrings("/home/tester/models/guard", sc_nc.guard_model.?);

    const sc_q4 = try loaded.toServeConfig("qwen4-35b-a3b", .{}, false);
    try std.testing.expect(sc_q4.nemochonk_dir == null);
    try std.testing.expectEqualStrings("/home/tester/models/qwen4.gguf", sc_q4.model);
    try std.testing.expectEqualStrings("/home/tester/models/mmproj.gguf", sc_q4.mmproj.?);
    try std.testing.expectEqual(@as(u64, 13312), sc_q4.vram_budget);
    try std.testing.expectEqual(tokenizer.ReasoningEffort.low, sc_q4.reasoning_effort);
}

test "parseDaemonAndModels hard-fails on duplicate ids, dual arch, unknown default_model, and leaked arch keys" {
    const gpa = std.testing.allocator;
    const base_daemon = ".{ .port = 13703 }";
    const m1 = ".{ .id = \"dup\", .nemochonk = .{ .dir = \"/m1\" } }";
    const m2 = ".{ .id = \"dup\", .qwen4 = .{ .model = \"/m2.gguf\" } }";

    // 1. Duplicate model ID -> hard-fail
    try std.testing.expectError(error.InvalidConfig, parseDaemonAndModels(gpa, base_daemon, &.{
        .{ .path = "10.zon", .bytes = m1 },
        .{ .path = "20.zon", .bytes = m2 },
    }, .{ .log_errors = false }));

    // 2. Both architectures in one file -> hard-fail
    const dual = ".{ .id = \"bad\", .nemochonk = .{ .dir = \"/m1\" }, .qwen4 = .{ .model = \"/m2.gguf\" } }";
    try std.testing.expectError(error.InvalidConfig, parseDaemonAndModels(gpa, base_daemon, &.{
        .{ .path = "bad.zon", .bytes = dual },
    }, .{ .log_errors = false }));

    // 3. Reserved "default" id -> hard-fail
    const reserved = ".{ .id = \"default\", .nemochonk = .{ .dir = \"/m1\" } }";
    try std.testing.expectError(error.InvalidConfig, parseDaemonAndModels(gpa, base_daemon, &.{
        .{ .path = "res.zon", .bytes = reserved },
    }, .{ .log_errors = false }));

    // 4. Unknown default_model -> hard-fail
    const bad_def = ".{ .default_model = \"ghost\" }";
    try std.testing.expectError(error.InvalidConfig, parseDaemonAndModels(gpa, bad_def, &.{
        .{ .path = "10.zon", .bytes = m1 },
    }, .{ .log_errors = false }));

    // 5. Qwen4 field leaked into nemochonk block -> ZON parser rejects unknown field!
    const leaked = ".{ .id = \"leak\", .nemochonk = .{ .dir = \"/m1\", .ple = \"mmap\" } }";
    try std.testing.expectError(error.InvalidConfig, parseDaemonAndModels(gpa, base_daemon, &.{
        .{ .path = "leak.zon", .bytes = leaked },
    }, .{ .log_errors = false }));
}

test "loadDaemonConfig reads models.d/*.zon in lexical order and ignores hidden/README files" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const root_dir = "/tmp/neutrino_test_daemon_cfg_147";
    const models_dir = root_dir ++ "/models.d";
    std.Io.Dir.cwd().deleteTree(io, root_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, root_dir) catch {};

    try std.Io.Dir.cwd().createDirPath(io, models_dir);
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = root_dir ++ "/daemon.zon",
        .data = ".{ .port = 13703, .models_dir = \"models.d\", .default_model = \"beta\" }",
    });
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = models_dir ++ "/20-beta.zon",
        .data = ".{ .id = \"beta\", .qwen4 = .{ .model = \"/tmp/q4.gguf\" } }",
    });
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = models_dir ++ "/10-alpha.zon",
        .data = ".{ .id = \"alpha\", .nemochonk = .{ .dir = \"/tmp/nc\" } }",
    });
    // Non-config & hidden files must be ignored cleanly.
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = models_dir ++ "/README.md",
        .data = "# ignore me\n",
    });
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = models_dir ++ "/.hidden.zon",
        .data = "NOT VALID ZON",
    });

    var loaded = try loadDaemonConfig(gpa, io, root_dir ++ "/daemon.zon", .{ .log_errors = false });
    defer loaded.deinit();

    try std.testing.expectEqual(@as(usize, 2), loaded.models.len);
    // Strict lexical order: 10-alpha.zon before 20-beta.zon
    try std.testing.expectEqualStrings("alpha", loaded.models[0].id);
    try std.testing.expectEqualStrings("beta", loaded.models[1].id);
    const sc = try loaded.toServeConfig(null, .{}, false);
    try std.testing.expectEqualStrings("beta", sc.model_name.?);
    try std.testing.expectEqualStrings("/tmp/q4.gguf", sc.model);
}

test "parseDaemonAndModels parses and expands dflash_path for NemoChonk and Qwen4" {
    const gpa = std.testing.allocator;
    const daemon_zon = ".{ .port = 13703 }";
    const nc_zon =
        \\.{
        \\    .id = "nemochonk-dflash",
        \\    .nemochonk = .{
        \\        .dir = "~/models/nemochonk",
        \\        .dflash_path = "~/models/NemoChonk-Nano-95B-A7B-DFlash2",
        \\        .mtp = 0,
        \\    },
        \\}
    ;
    const q4_json =
        \\{
        \\  "id": "qwen4-dflash",
        \\  "qwen4": {
        \\    "model": "~/models/qwen4.gguf",
        \\    "dflash_path": "~/models/Qwen4-35B-A3B-DFlash2"
        \\  }
        \\}
    ;

    var loaded = try parseDaemonAndModels(gpa, daemon_zon, &.{
        .{ .path = "10-nc.zon", .bytes = nc_zon },
        .{ .path = "20-q4.json", .bytes = q4_json },
    }, .{
        .home_dir = "/home/tester",
        .log_errors = false,
    });
    defer loaded.deinit();

    const nc_preset = loaded.findModel("nemochonk-dflash").?;
    try std.testing.expectEqualStrings("/home/tester/models/NemoChonk-Nano-95B-A7B-DFlash2", nc_preset.arch.nemochonk.dflash_path.?);
    const sc_nc = try loaded.toServeConfig("nemochonk-dflash", .{}, false);
    try std.testing.expectEqualStrings("/home/tester/models/NemoChonk-Nano-95B-A7B-DFlash2", sc_nc.dflash_path.?);

    const q4_preset = loaded.findModel("qwen4-dflash").?;
    try std.testing.expectEqualStrings("/home/tester/models/Qwen4-35B-A3B-DFlash2", q4_preset.arch.qwen4.dflash_path.?);
    const sc_q4 = try loaded.toServeConfig("qwen4-dflash", .{}, false);
    try std.testing.expectEqualStrings("/home/tester/models/Qwen4-35B-A3B-DFlash2", sc_q4.dflash_path.?);
}

test "parseDaemonAndModels parses and expands lora options for all 3 model architectures" {
    const gpa = std.testing.allocator;
    const daemon_zon = ".{ .port = 13703 }";
    const nc_zon =
        \\.{
        \\    .id = "nc-lora",
        \\    .nemochonk = .{
        \\        .dir = "~/models/nc",
        \\        .lora = "~/loras/nc-heretic",
        \\        .lora_scale = 0.75,
        \\        .lora_mode = "loadtime",
        \\    },
        \\}
    ;
    const q4_zon =
        \\.{
        \\    .id = "q4-lora",
        \\    .qwen4 = .{
        \\        .model = "~/models/q4.gguf",
        \\        .lora = "~/loras/q4-heretic.gguf",
        \\        .lora_scale = 1.0,
        \\        .lora_mode = "auto",
        \\    },
        \\}
    ;
    const gl_zon =
        \\.{
        \\    .id = "gl-lora",
        \\    .glimmer = .{
        \\        .model = "~/models/glimmer.gguf",
        \\        .lora = "~/loras/glimmer-heretic",
        \\        .lora_scale = 0.5,
        \\        .lora_mode = "runtime",
        \\    },
        \\}
    ;

    var loaded = try parseDaemonAndModels(gpa, daemon_zon, &.{
        .{ .path = "10-nc.zon", .bytes = nc_zon },
        .{ .path = "20-q4.zon", .bytes = q4_zon },
        .{ .path = "30-gl.zon", .bytes = gl_zon },
    }, .{
        .home_dir = "/home/tester",
        .log_errors = false,
    });
    defer loaded.deinit();

    const sc_nc = try loaded.toServeConfig("nc-lora", .{}, false);
    try std.testing.expectEqualStrings("/home/tester/loras/nc-heretic", sc_nc.lora_path.?);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), sc_nc.lora_scale, 1e-6);
    try std.testing.expectEqual(weights.lora.ApplyMode.loadtime, sc_nc.lora_mode);

    const sc_q4 = try loaded.toServeConfig("q4-lora", .{}, false);
    try std.testing.expectEqualStrings("/home/tester/loras/q4-heretic.gguf", sc_q4.lora_path.?);
    try std.testing.expectEqual(weights.lora.ApplyMode.auto, sc_q4.lora_mode);

    const sc_gl = try loaded.toServeConfig("gl-lora", .{}, false);
    try std.testing.expectEqualStrings("/home/tester/loras/glimmer-heretic", sc_gl.lora_path.?);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), sc_gl.lora_scale, 1e-6);
    try std.testing.expectEqual(weights.lora.ApplyMode.runtime, sc_gl.lora_mode);
}

test "DaemonConfig.applyCardVramLimits derives limits from 24122/16000/8000/null cards and clamps explicit vram_max (#192)" {
    const gpa = std.testing.allocator;
    const model_zon =
        \\.{
        \\    .id = "q4",
        \\    .qwen4 = .{ .model = "~/models/q4.gguf" },
        \\}
    ;

    // 1. Unset vram_ceiling & vram_max -> derived from card (24122 -> 23610 / 23098; 16000 -> 15488 / 14976; 8000 -> 7488 / 6976; null -> 22528 / 22000).
    for ([_]struct { card: ?u64, want_max: u64, want_ceil: u64 }{
        .{ .card = 24_122, .want_max = 23_610, .want_ceil = 23_098 },
        .{ .card = 16_000, .want_max = 15_488, .want_ceil = 14_976 },
        .{ .card = 8_000, .want_max = 7_488, .want_ceil = 6_976 },
        .{ .card = null, .want_max = 22_528, .want_ceil = 22_000 },
    }) |tc| {
        var ld = try parseDaemonAndModels(gpa, ".{}", &.{.{ .path = "10.zon", .bytes = model_zon }}, .{ .home_dir = "/home/t", .log_errors = false });
        defer ld.deinit();
        ld.daemon.applyCardVramLimits(tc.card);
        try std.testing.expectEqual(tc.want_max, ld.daemon.vram_max);
        try std.testing.expectEqual(tc.want_ceil, ld.daemon.vram_ceiling);
    }

    // 2. Explicit vram_ceiling=22000 in daemon.zon obeyed while vram_max comes from card (23610).
    {
        var ld = try parseDaemonAndModels(gpa, ".{ .vram_ceiling = 22000 }", &.{.{ .path = "10.zon", .bytes = model_zon }}, .{ .home_dir = "/home/t", .log_errors = false });
        defer ld.deinit();
        ld.daemon.applyCardVramLimits(24_122);
        try std.testing.expectEqual(@as(u64, 23_610), ld.daemon.vram_max);
        try std.testing.expectEqual(@as(u64, 22_000), ld.daemon.vram_ceiling);
    }

    // 3. Explicit vram_max obeyed within card, clamped when above card_total_mib.
    {
        var ld_ok = try parseDaemonAndModels(gpa, ".{ .vram_max = 23000 }", &.{.{ .path = "10.zon", .bytes = model_zon }}, .{ .home_dir = "/home/t", .log_errors = false });
        defer ld_ok.deinit();
        ld_ok.daemon.applyCardVramLimits(24_122);
        try std.testing.expectEqual(@as(u64, 23_000), ld_ok.daemon.vram_max);
        try std.testing.expectEqual(@as(u64, 23_000), ld_ok.daemon.vram_ceiling);

        var ld_hi = try parseDaemonAndModels(gpa, ".{ .vram_max = 30000 }", &.{.{ .path = "10.zon", .bytes = model_zon }}, .{ .home_dir = "/home/t", .log_errors = false });
        defer ld_hi.deinit();
        ld_hi.daemon.applyCardVramLimits(24_122);
        try std.testing.expectEqual(@as(u64, 24_122), ld_hi.daemon.vram_max);
        try std.testing.expectEqual(@as(u64, 23_098), ld_hi.daemon.vram_ceiling);
    }
}
