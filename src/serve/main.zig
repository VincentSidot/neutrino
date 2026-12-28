//! CLI entry point for `neutrino-serve` (OpenAI-compatible HTTP/SSE server
//! parameterized by `serve.spec.default`).

const std = @import("std");
const serve = @import("serve");
const audio = @import("audio");
const image_gen = @import("image_gen");
const rag = @import("rag");
const guard = @import("guard");
const serve_options = @import("serve_options");

const log = std.log.scoped(.serve);

/// Zero-allocation structured logger compiled at `.debug` and filtered at
/// runtime via `NEUTRINO_LOG` / `--log-level` (`#103`).
pub const std_options: std.Options = .{
    .log_level = .debug,
    .logFn = serve.log.logFn,
};

const main_images = @import("main_images").images;
const mtp_images = @import("mtp_images").images;
const prefill_images = @import("prefill_images").images;
const vision_kernel_image: [:0]const u8 = @embedFile("vision_kernel_image");
const image_gen_kernel_image: [:0]const u8 = @embedFile("image_gen_kernel_image");
const jev_kernel_image: [:0]const u8 = @embedFile("jev_kernel_image");
const rag_kernel_image: [:0]const u8 = @embedFile("rag_kernel_image");

const Error = serve.log.Error || serve.config.Error || serve.session.Error || serve.scheduler.Error || serve.nemochonk_backend.Error || serve.model_manager.Error || serve.llm_backend.ModelOpError || serve.http.Error || serve.vram_dma_worker.Error || serve.l3_cache.crypto.KeyError || audio.stt.cohere2.Error || audio.tts.voxtream3.Error || audio.jev.engine.Error || image_gen.pipeline.Error || rag.engine.Error || guard.deberta_cpu.Error;

fn loadStartupKvKey(ring: *serve.l3_cache.KeyRing, fd_opt: ?i32) serve.l3_cache.crypto.KeyError!void {
    const fd = fd_opt orelse return;
    var key = try serve.l3_cache.crypto.readKeyFromFd(fd);
    defer std.crypto.secureZero(u8, &key);
    _ = try ring.setKey(serve.l3_cache.crypto.default_key_id, &key);
    log.info("loaded startup L3 KV encryption key from fd={d} (key_id={s})", .{ fd, serve.l3_cache.crypto.default_key_id });
}

/// Shared container owning optional auxiliary multimodal engines (STT/TTS/Jev/ImageGen)
/// registered with a `VramArbiter` (used by both Qwen4 multi-client and NemoChonk modes).
const AuxEngines = struct {
    stt_engine: ?audio.stt.cohere2.Cohere2Stt = null,
    stt_backend: ?audio.SttBackend = null,
    tts_engine: ?audio.tts.voxtream3.Voxtream3Tts = null,
    tts_backend: ?audio.TtsBackend = null,
    jev_engine: ?audio.jev.engine.JevEngine = null,
    jev_backend: ?audio.DecideBackend = null,
    image_pipe: ?image_gen.AutoPipeline = null,
    image_backend: ?image_gen.ImageGenBackend = null,
    image_pipe2: ?image_gen.AutoPipeline = null,
    image_backend2: ?image_gen.ImageGenBackend = null,
    image_loras_dir: ?[]const u8 = null,
    rag_embed: ?rag.Qwen3RagEngine = null,
    rag_rerank: ?rag.Qwen3RagEngine = null,
    guard_engine: ?guard.DebertaGuard = null,

    fn deinit(self: *AuxEngines, gpa: std.mem.Allocator) void {
        if (self.guard_engine) |*e| e.deinit();
        if (self.rag_rerank) |*e| e.deinit();
        if (self.rag_embed) |*e| e.deinit();
        if (self.image_pipe2) |*p| p.deinit(gpa);
        if (self.image_pipe) |*p| p.deinit(gpa);
        if (self.jev_engine) |*e| e.deinit();
        if (self.tts_engine) |*e| e.deinit();
        if (self.stt_engine) |*e| e.deinit();
    }

    /// Opens configured auxiliary engines in-place and registers their residency hooks
    /// with `arbiter` (0 MiB VRAM at rest).
    fn open(
        self: *AuxEngines,
        gpa: std.mem.Allocator,
        io: std.Io,
        cfg: serve.config.ServeConfig,
        arbiter: *serve.vram_arbiter.VramArbiter,
    ) Error!void {
        if (comptime serve_options.enable_stt) {
            if (cfg.stt_model) |sp| {
                const stt_img: [:0]const u8 = @embedFile("stt_kernel_image");
                self.stt_engine = try audio.stt.cohere2.Cohere2Stt.open(gpa, io, sp, stt_img);
                self.stt_engine.?.keep_warm_in_vram = cfg.stt_ttl_s > 0;
                self.stt_engine.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
                self.stt_engine.?.residency_hook = arbiter.asResourceHook(.stt);
                arbiter.register(.stt, .{
                    .initial_state = .cold,
                    .pinned_bytes = self.stt_engine.?.weights_bytes,
                    .typical_vram_bytes = self.stt_engine.?.weights_bytes,
                    .idle_ttl_ms = cfg.stt_ttl_s * 1000,
                    .reload_cost_ms = 25.0,
                    .evict_ctx = &self.stt_engine.?,
                    .evictFn = audio.stt.cohere2.Cohere2Stt.evictCallback,
                    .preloadAsyncFn = audio.stt.cohere2.Cohere2Stt.preloadCallback,
                });
                self.stt_backend = self.stt_engine.?.asSttBackend();
                log.info("loaded Cohere Transcribe 2.0 Nano STT from {s} (0 MiB VRAM at rest, ttl={d}s)", .{ sp, cfg.stt_ttl_s });
            }
        }

        if (comptime serve_options.enable_tts) {
            if (cfg.tts_dir) |td| {
                const mimi_path = cfg.tts_mimi orelse return error.InvalidArguments;
                const tts_img: [:0]const u8 = @embedFile("tts_kernel_image");
                self.tts_engine = try audio.tts.voxtream3.Voxtream3Tts.open(gpa, io, .{
                    .model_dir = td,
                    .mimi_path = mimi_path,
                    .voices_dir = cfg.tts_voices_dir,
                    .lexicon_path = cfg.tts_lexicon,
                    .default_voice = cfg.tts_voice,
                }, tts_img);
                self.tts_engine.?.keep_warm_in_vram = cfg.tts_ttl_s > 0;
                self.tts_engine.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
                self.tts_engine.?.residency_hook = arbiter.asResourceHook(.tts);
                arbiter.register(.tts, .{
                    .initial_state = .cold,
                    .pinned_bytes = self.tts_engine.?.requiredVramBytes(),
                    .typical_vram_bytes = self.tts_engine.?.requiredVramBytes(),
                    .idle_ttl_ms = cfg.tts_ttl_s * 1000,
                    .reload_cost_ms = 90.0,
                    .evict_ctx = &self.tts_engine.?,
                    .evictFn = audio.tts.voxtream3.Voxtream3Tts.evictCallback,
                    .preloadAsyncFn = audio.tts.voxtream3.Voxtream3Tts.preloadCallback,
                });
                self.tts_backend = self.tts_engine.?.asBackend();
                log.info("loaded VoXtream3 + Mimi TTS from {s} (0 MiB VRAM at rest, voice={s}, ttl={d}s)", .{ td, cfg.tts_voice, cfg.tts_ttl_s });
            }
        }

        if (cfg.jev_model) |jp| {
            self.jev_engine = try audio.jev.engine.JevEngine.open(gpa, io, jp, jev_kernel_image);
            self.jev_engine.?.keep_warm_in_vram = cfg.jev_ttl_s > 0;
            self.jev_engine.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
            self.jev_engine.?.residency_hook = arbiter.asResourceHook(.audio_decide);
            arbiter.register(.audio_decide, .{
                .initial_state = .cold,
                .pinned_bytes = self.jev_engine.?.weights_bytes,
                .typical_vram_bytes = self.jev_engine.?.weights_bytes,
                .idle_ttl_ms = cfg.jev_ttl_s * 1000,
                .reload_cost_ms = 35.0,
                .streaming_fallback_bytes = 120 << 20,
                .evict_ctx = &self.jev_engine.?,
                .evictFn = audio.jev.engine.JevEngine.evictCallback,
                .preloadAsyncFn = audio.jev.engine.JevEngine.preloadCallback,
            });
            self.jev_backend = self.jev_engine.?.asBackend();
            log.info("loaded Qwen-Audio-3.1-Jev-Tiny from {s} (0 MiB VRAM at rest, ttl={d}s)", .{ jp, cfg.jev_ttl_s });
        }

        var image_arbiter_registered = false;
        self.image_loras_dir = cfg.image_loras_dir;
        if (cfg.image_dit) |dp| {
            const tp = cfg.image_te orelse return error.InvalidArguments;
            const vp = cfg.image_vae orelse return error.InvalidArguments;
            const tk = cfg.image_tokenizer orelse return error.InvalidArguments;
            self.image_pipe = try image_gen.AutoPipeline.open(gpa, io, image_gen_kernel_image, .{
                .dit_path = dp,
                .te_path = tp,
                .vae_path = vp,
                .tokenizer_dir = tk,
                .vram_ceiling_bytes = cfg.vram_max * (1 << 20),
                .vram_hooks = arbiter.asResourceHook(.image_gen),
            });
            arbiter.register(.image_gen, .{
                .initial_state = .cold,
                .mode = .ephemeral,
                .pinned_bytes = 0,
                .idle_ttl_ms = 0,
                .reload_cost_ms = 1100.0,
            });
            image_arbiter_registered = true;
            self.image_backend = self.image_pipe.?.backend();
            log.info("loaded {s} ephemeral image_gen pipeline from {s} (0 MiB VRAM at rest)", .{ self.image_pipe.?.familyName(), dp });
        }

        if (cfg.image2_dit) |dp2| {
            const tp2 = (cfg.image2_te orelse cfg.image_te) orelse return error.InvalidArguments;
            const vp2 = cfg.image2_vae orelse return error.InvalidArguments;
            const tk2 = (cfg.image2_tokenizer orelse cfg.image_tokenizer) orelse return error.InvalidArguments;
            self.image_pipe2 = try image_gen.AutoPipeline.open(gpa, io, image_gen_kernel_image, .{
                .dit_path = dp2,
                .te_path = tp2,
                .vae_path = vp2,
                .tokenizer_dir = tk2,
                .vram_ceiling_bytes = cfg.vram_max * (1 << 20),
                .vram_hooks = arbiter.asResourceHook(.image_gen),
            });
            if (!image_arbiter_registered) {
                arbiter.register(.image_gen, .{
                    .initial_state = .cold,
                    .mode = .ephemeral,
                    .pinned_bytes = 0,
                    .idle_ttl_ms = 0,
                    .reload_cost_ms = 1100.0,
                });
            }
            self.image_backend2 = self.image_pipe2.?.backend();
            log.info("loaded secondary {s} ephemeral image_gen pipeline from {s} (0 MiB VRAM at rest)", .{ self.image_pipe2.?.familyName(), dp2 });
        }

        if (cfg.embed_model) |ep| {
            self.rag_embed = try rag.Qwen3RagEngine.open(gpa, io, ep, rag_kernel_image);
            self.rag_embed.?.keep_warm_in_vram = cfg.rag_ttl_s > 0;
            self.rag_embed.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
            self.rag_embed.?.residency_hook = arbiter.asResourceIdHook(.rag_embed);
            arbiter.registerResource(.rag_embed, .{
                .initial_state = .cold,
                .pinned_bytes = 0,
                .typical_vram_bytes = self.rag_embed.?.weights_bytes,
                .idle_ttl_ms = cfg.rag_ttl_s * 1000,
                .reload_cost_ms = 60.0,
                .evict_ctx = &self.rag_embed.?,
                .evictFn = rag.Qwen3RagEngine.evictCallback,
            });
            log.info("loaded Qwen3-Embedding RAG from {s} (0 MiB VRAM at rest, ttl={d}s)", .{ ep, cfg.rag_ttl_s });
        }

        if (cfg.rerank_model) |rp| {
            self.rag_rerank = try rag.Qwen3RagEngine.open(gpa, io, rp, rag_kernel_image);
            self.rag_rerank.?.keep_warm_in_vram = cfg.rag_ttl_s > 0;
            self.rag_rerank.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
            self.rag_rerank.?.residency_hook = arbiter.asResourceIdHook(.rag_rerank);
            arbiter.registerResource(.rag_rerank, .{
                .initial_state = .cold,
                .pinned_bytes = 0,
                .typical_vram_bytes = self.rag_rerank.?.weights_bytes,
                .idle_ttl_ms = cfg.rag_ttl_s * 1000,
                .reload_cost_ms = 60.0,
                .evict_ctx = &self.rag_rerank.?,
                .evictFn = rag.Qwen3RagEngine.evictCallback,
            });
            log.info("loaded Qwen3-Reranker RAG from {s} (0 MiB VRAM at rest, ttl={d}s)", .{ rp, cfg.rag_ttl_s });
        }

        if (cfg.guard_model) |gp| {
            self.guard_engine = try guard.DebertaGuard.open(gpa, io, gp, 0);
            log.info("loaded DeBERTa CPU prompt-injection guard from {s} (0 MiB VRAM)", .{gp});
        }
    }

    fn ragCtx(self: *AuxEngines) serve.rag_http.RagContext {
        return .{
            .embed = if (self.rag_embed) |*e| e else null,
            .rerank = if (self.rag_rerank) |*e| e else null,
        };
    }

    fn guardCtx(self: *AuxEngines) serve.guard_http.GuardContext {
        return .{
            .engine = if (self.guard_engine) |*e| e else null,
        };
    }

    fn audioCtx(self: *const AuxEngines) serve.audio_http.AudioContext {
        return .{
            .stt = self.stt_backend,
            .tts = self.tts_backend,
            .decide = self.jev_backend,
            .stt_compiled = serve_options.enable_stt,
            .tts_compiled = serve_options.enable_tts,
        };
    }

    fn imageCtx(self: *const AuxEngines) serve.image_http.ImageContext {
        return .{
            .backend = self.image_backend,
            .extra_backends = .{ self.image_backend2, null, null },
            .loras_dir = self.image_loras_dir,
        };
    }
};

/// Entry point for `neutrino-serve`.
pub fn main(init: std.process.Init) Error!void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const no_color = init.environ_map.get("NO_COLOR") != null;
    if (init.environ_map.get("NEUTRINO_LOG")) |env_spec| {
        serve.log.configure(env_spec, no_color) catch |err| {
            log.warn("invalid NEUTRINO_LOG='{s}' ({t}); falling back to info", .{ env_spec, err });
        };
    } else {
        try serve.log.configure(null, no_color);
    }

    const caps: serve.config.BuildCapabilities = .{
        .multi_client = serve.scheduler.is_multi_client,
        .elastic_vram = serve.elastic_moe.enabled,
        .enable_stt = serve_options.enable_stt,
        .enable_tts = serve_options.enable_tts,
    };
    const home_dir = init.environ_map.get("HOME");

    var loaded_single: ?serve.config.LoadedConfig = null;
    defer if (loaded_single) |*ls| ls.deinit();
    var loaded_daemon: ?serve.daemon_config.LoadedDaemonConfig = null;
    defer if (loaded_daemon) |*ld| ld.deinit();

    var cfg: serve.config.ServeConfig = undefined;
    if (try serve.daemon_config.parseDaemonCli(args, true)) |dcli| {
        var ld = try serve.daemon_config.loadDaemonConfig(gpa, io, dcli.daemon_path, .{
            .home_dir = home_dir,
            .models_dir_override = dcli.models_dir,
            .capabilities = caps,
        });
        if (dcli.host) |h| ld.daemon.host = h;
        if (dcli.port) |p| ld.daemon.port = p;
        if (dcli.log_level) |ll| ld.daemon.log_level = ll;
        if (dcli.kv_require_key) ld.daemon.kv_require_key = true;
        loaded_daemon = ld;
        if (dcli.list_models) {
            serve.daemon_config.printModelCatalog(io, &loaded_daemon.?);
            return;
        }
        const d = loaded_daemon.?.daemon;
        if (d.log_level) |spec| try serve.log.configure(spec, no_color);
        log.info(
            "starting Neutrino Unified AI Daemon from {s} ({d} preset(s) in {s}, idle_unload={d}s, autoload={}, vram_ceiling={d} MiB)",
            .{
                loaded_daemon.?.daemon_path,
                loaded_daemon.?.models.len,
                loaded_daemon.?.models_dir,
                d.idle_unload_s,
                d.autoload_on_request,
                d.vram_ceiling,
            },
        );

        const persistent_cuda = d.hasGpuAux();
        const mgr = try serve.model_manager.ModelManagerBackend.init(gpa, io, &loaded_daemon.?, .{
            .main = main_images,
            .mtp = mtp_images,
            .prefill = prefill_images,
            .vision = vision_kernel_image,
        }, .{
            .persistent_cuda = persistent_cuda,
            .enable_cuda = true,
        });
        defer mgr.deinit();
        try loadStartupKvKey(mgr.kvKeyRing(), dcli.kv_key_fd);

        var aux: AuxEngines = .{};
        defer aux.deinit(gpa);
        try aux.open(gpa, io, d.toAuxServeConfig(), mgr.activeArbiter());

        var dma_worker: ?serve.vram_dma_worker.DmaWorker = null;
        if (mgr.cudaContext()) |ctx| {
            dma_worker = serve.vram_dma_worker.DmaWorker.init(io);
            try dma_worker.?.start(mgr.activeArbiter(), ctx);
        }
        defer if (dma_worker) |*dw| dw.stop();

        const initial_model_id = dcli.model_id orelse d.default_model;
        const default_effort = if (initial_model_id) |mid|
            if (loaded_daemon.?.findModel(mid)) |preset| preset.reasoning_effort else .high
        else
            .high;

        const http_cfg: serve.http.Config = .{
            .host = d.host,
            .port = d.port,
            .default_reasoning_effort = default_effort,
            .auto_vram = d.auto_vram,
            .vram_high_water_mib = d.vram_ceiling,
            .vram_low_water_mib = if (d.vram_ceiling > 800) d.vram_ceiling - 800 else d.vram_ceiling,
            .ui_dir = d.ui_dir,
            .api_key = d.api_key,
            .max_vram_ceiling_mib = d.vram_max,
            .audio_ctx = aux.audioCtx(),
            .image_ctx = aux.imageCtx(),
            .rag_ctx = aux.ragCtx(),
            .guard_ctx = aux.guardCtx(),
            .kv_key_ring = mgr.kvKeyRing(),
        };
        mgr.setHttpConfig(http_cfg);

        if (initial_model_id) |mid| {
            try mgr.loadModel(mid);
        } else {
            log.info("daemon ready unloaded (0 MiB LLM VRAM); load via POST /v1/models/load or inference request", .{});
        }

        try serve.http.serveHttp(gpa, io, mgr.asLlmBackend(), http_cfg);
        return;
    } else {
        var loaded = try serve.config.loadFromArgs(gpa, io, args, .{
            .default_model_path = serve_options.default_model_path,
            .home_dir = home_dir,
            .capabilities = caps,
        });
        if (loaded.show_help) {
            loaded.deinit();
            serve.config.printUsage();
            return;
        }
        loaded_single = loaded;
        cfg = loaded_single.?.config;
        if (cfg.log_level) |spec| {
            try serve.log.configure(spec, no_color);
        }
        if (loaded_single.?.config_path) |cp| {
            log.info("loaded server config from {s}", .{cp});
        }
    }

    // NemoChonk-Nano-95B-A7B mode (`--nemochonk-dir`, `#121` Scope #4): skips Qwen4 GGUF!
    if (cfg.nemochonk_dir) |nc_dir| {
        log.info("loading NemoChonk-Nano-95B-A7B from {s} (ctx={d}, mtp={d}, vram_ceiling={d} MiB, auto_vram={}, disk_cache={s})...", .{
            nc_dir,
            cfg.nemochonk_ctx,
            cfg.nemochonk_mtp,
            cfg.vram_ceiling,
            cfg.auto_vram,
            cfg.kv_disk_dir orelse "off",
        });
        const nc_cold_policy: serve.nemochonk_backend.ColdPolicy = if (std.mem.eql(u8, cfg.nemochonk_cold_policy, "silent"))
            .silent
        else if (std.mem.eql(u8, cfg.nemochonk_cold_policy, "balanced"))
            .balanced
        else
            .max;
        const nc_kv_mode: ?serve.nemochonk_backend.KvMode = if (std.mem.eql(u8, cfg.nemochonk_kv_mode, "f16"))
            .f16
        else if (std.mem.eql(u8, cfg.nemochonk_kv_mode, "q8_0"))
            .q8_0
        else if (std.mem.eql(u8, cfg.nemochonk_kv_mode, "sealkv_q4_1"))
            .sealkv_q4_1
        else
            null;
        var kv_key_ring = serve.l3_cache.KeyRing.init(io, cfg.kv_require_key);
        defer kv_key_ring.deinit();
        try loadStartupKvKey(&kv_key_ring, cfg.kv_key_fd);

        const nc = try serve.nemochonk_backend.NemoChonkBackend.init(gpa, io, .{
            .model_dir = nc_dir,
            .model_name = cfg.model_name,
            .max_ctx = cfg.nemochonk_ctx,
            .mtp_depth = cfg.nemochonk_mtp,
            .prefill_chunk = cfg.prefill_chunk,
            .vram_ceiling_mib = cfg.vram_ceiling,
            .vram_max_mib = cfg.vram_max,
            .hot_expert_budget_mib = cfg.vram_budget,
            .cold_policy = nc_cold_policy,
            .kv_mode = nc_kv_mode,
            .cpu_threads = cfg.hybrid_cpu_threads,
            .auto_vram = cfg.auto_vram,
            .kv_disk_dir = cfg.kv_disk_dir,
            .kv_disk_max_bytes = cfg.kv_disk_max_gib * (1 << 30),
            .kv_key_ring = &kv_key_ring,
            .lora_path = cfg.lora_path,
            .lora_scale = cfg.lora_scale,
            .lora_mode = cfg.lora_mode,
            .g8i8_dir = cfg.nemochonk_g8i8_dir,
            .sampling_presets = cfg.sampling_presets,
        });
        defer nc.deinit();

        var aux: AuxEngines = .{};
        defer aux.deinit(gpa);
        try aux.open(gpa, io, cfg, nc.activeArbiter());

        var dma_worker = serve.vram_dma_worker.DmaWorker.init(io);
        try dma_worker.start(nc.activeArbiter(), nc.base.context);
        defer dma_worker.stop();

        try serve.http.serveHttp(gpa, io, nc.asLlmBackend(), .{
            .host = cfg.host,
            .port = cfg.port,
            .default_reasoning_effort = cfg.reasoning_effort,
            .sampling_presets = cfg.sampling_presets,
            .auto_vram = cfg.auto_vram,
            .vram_high_water_mib = cfg.vram_ceiling,
            .vram_low_water_mib = if (cfg.vram_ceiling > 800) cfg.vram_ceiling - 800 else cfg.vram_ceiling,
            .ui_dir = cfg.ui_dir,
            .api_key = cfg.api_key,
            .max_vram_ceiling_mib = cfg.vram_max,
            .audio_ctx = aux.audioCtx(),
            .image_ctx = aux.imageCtx(),
            .rag_ctx = aux.ragCtx(),
            .guard_ctx = aux.guardCtx(),
            .kv_key_ring = &kv_key_ring,
        });
        return;
    }

    // Auto-enable ephemeral vision encoder (0 MiB VRAM at rest) when the default
    // mmproj file exists on disk unless `--no-vision` was passed (#67).
    if (cfg.mmproj == null and !cfg.no_vision) {
        if (std.Io.Dir.cwd().access(io, serve_options.default_mmproj_path, .{})) |_| {
            cfg.mmproj = serve_options.default_mmproj_path;
        } else |_| {
            // Optional default mmproj file is absent; run text-only unless `--mmproj` is passed.
        }
    }

    log.info("loading {s} from {s} (ple={s}, mtp={}, prefill_rows={d}, multi_client={}, elastic={}, auto_vram={}, vision={}, disk_cache={s})...", .{
        serve.spec.default.model_id,
        cfg.model,
        @tagName(cfg.ple),
        cfg.mtp,
        serve.spec.default.prefill_model.limits.max_rows,
        serve.scheduler.is_multi_client,
        serve.elastic_moe.enabled,
        cfg.auto_vram,
        cfg.mmproj != null,
        cfg.kv_disk_dir orelse "off",
    });

    if (comptime serve.scheduler.is_multi_client) {
        var kv_key_ring = serve.l3_cache.KeyRing.init(io, cfg.kv_require_key);
        defer kv_key_ring.deinit();
        try loadStartupKvKey(&kv_key_ring, cfg.kv_key_fd);

        var sched = try serve.scheduler.ContinuousScheduler.init(gpa, io, .{
            .model_path = cfg.model,
            .ple_path = cfg.ple_path,
            .model_name = cfg.model_name,
            .ple_mode = cfg.ple,
            .enable_mtp = cfg.mtp,
            .prefill_chunk = cfg.prefill_chunk,
            .initial_moe_vram_mib = cfg.vram_budget,
            .elastic_policy = cfg.vram_policy,
            .hybrid_cpu_moe = cfg.hybrid_cpu_moe,
            .hybrid_cpu_threads = cfg.hybrid_cpu_threads,
            .vram_limit = cfg.vram_max * (1 << 20),
            .mmproj_path = cfg.mmproj,
            .vision_kernel_image = if (cfg.mmproj != null) vision_kernel_image else null,
            .kv_disk_dir = cfg.kv_disk_dir,
            .kv_disk_max_bytes = cfg.kv_disk_max_gib * (1 << 30),
            .kv_key_ring = &kv_key_ring,
            .lora_path = cfg.lora_path,
            .lora_scale = cfg.lora_scale,
            .lora_mode = cfg.lora_mode,
        }, main_images, mtp_images, prefill_images);
        defer sched.deinit();

        var aux: AuxEngines = .{};
        defer aux.deinit(gpa);
        try aux.open(gpa, io, cfg, &sched.arbiter);

        // Start dedicated background `copy_stream` DMA worker AFTER all auxiliary
        // engines so `defer dma_worker.stop()` joins cleanly before any engine deinit (`#88` Lot 3.4).
        var dma_worker = serve.vram_dma_worker.DmaWorker.init(io);
        try dma_worker.start(&sched.arbiter, sched.context);
        defer dma_worker.stop();

        const http_cfg: serve.http.Config = .{
            .host = cfg.host,
            .port = cfg.port,
            .default_reasoning_effort = cfg.reasoning_effort,
            .sampling_presets = cfg.sampling_presets,
            .auto_vram = cfg.auto_vram,
            .vram_high_water_mib = cfg.vram_ceiling,
            .vram_low_water_mib = if (cfg.vram_ceiling > 800) cfg.vram_ceiling - 800 else cfg.vram_ceiling,
            .ui_dir = cfg.ui_dir,
            .api_key = cfg.api_key,
            .max_vram_ceiling_mib = cfg.vram_max,
            .audio_ctx = aux.audioCtx(),
            .image_ctx = aux.imageCtx(),
            .rag_ctx = aux.ragCtx(),
            .guard_ctx = aux.guardCtx(),
            .kv_key_ring = &kv_key_ring,
        };
        var hub = serve.hub.MultiClientHub.init(gpa, io, &sched, http_cfg);
        defer hub.deinit();
        var backend_adapter = serve.llm_backend.MultiClientAdapter.init(&hub);
        try serve.http.serveHttp(gpa, io, backend_adapter.asLlmBackend(), http_cfg);
    } else {
        const mtp_prefill_images = @import("mtp_prefill_images").images;
        var sess = try serve.session.DefaultSession.init(gpa, io, .{
            .model_path = cfg.model,
            .ple_path = cfg.ple_path,
            .model_name = cfg.model_name,
            .ple_mode = cfg.ple,
            .enable_mtp = cfg.mtp,
            .mtp_prefill_images = mtp_prefill_images,
            .lora_path = cfg.lora_path,
            .lora_scale = cfg.lora_scale,
            .lora_mode = cfg.lora_mode,
        }, main_images, mtp_images, prefill_images);
        defer sess.deinit();

        var backend_adapter = serve.llm_backend.SoloSessionAdapter.init(&sess);
        backend_adapter.sampling_presets = cfg.sampling_presets;
        try serve.http.serveHttp(gpa, io, backend_adapter.asLlmBackend(), .{
            .host = cfg.host,
            .port = cfg.port,
            .default_reasoning_effort = cfg.reasoning_effort,
            .sampling_presets = cfg.sampling_presets,
            .ui_dir = cfg.ui_dir,
            .api_key = cfg.api_key,
            .audio_ctx = .{
                .stt_compiled = serve_options.enable_stt,
                .tts_compiled = serve_options.enable_tts,
            },
        });
    }
}
