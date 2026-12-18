//! CLI entry point for `neutrino-serve` (OpenAI-compatible HTTP/SSE server
//! parameterized by `serve.spec.default`).

const std = @import("std");
const serve = @import("serve");
const audio = @import("audio");
const image_gen = @import("image_gen");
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

const Error = serve.log.Error || serve.config.Error || serve.session.Error || serve.scheduler.Error || serve.http.Error || serve.vram_dma_worker.Error || audio.stt.cohere2.Error || audio.tts.voxtream3.Error || audio.jev.engine.Error || image_gen.pipeline.Error;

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

    var loaded = try serve.config.loadFromArgs(gpa, io, args, .{
        .default_model_path = serve_options.default_model_path,
        .home_dir = init.environ_map.get("HOME"),
        .capabilities = .{
            .multi_client = serve.scheduler.is_multi_client,
            .elastic_vram = serve.elastic_moe.enabled,
            .enable_stt = serve_options.enable_stt,
            .enable_tts = serve_options.enable_tts,
        },
    });
    defer loaded.deinit();
    if (loaded.show_help) {
        serve.config.printUsage();
        return;
    }

    var cfg = loaded.config;
    if (cfg.log_level) |spec| {
        try serve.log.configure(spec, no_color);
    }
    if (loaded.config_path) |cp| {
        log.info("loaded server config from {s}", .{cp});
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
        }, main_images, mtp_images, prefill_images);
        defer sched.deinit();

        var stt_engine: ?audio.stt.cohere2.Cohere2Stt = null;
        defer if (stt_engine) |*e| e.deinit();
        var stt_backend: ?audio.SttBackend = null;
        if (comptime serve_options.enable_stt) {
            if (cfg.stt_model) |sp| {
                const stt_img: [:0]const u8 = @embedFile("stt_kernel_image");
                stt_engine = try audio.stt.cohere2.Cohere2Stt.open(gpa, io, sp, stt_img);
                stt_engine.?.keep_warm_in_vram = cfg.stt_ttl_s > 0;
                stt_engine.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
                stt_engine.?.residency_hook = sched.arbiter.asResourceHook(.stt);
                sched.arbiter.register(.stt, .{
                    .initial_state = .cold,
                    .pinned_bytes = stt_engine.?.weights_bytes,
                    .typical_vram_bytes = stt_engine.?.weights_bytes,
                    .idle_ttl_ms = cfg.stt_ttl_s * 1000,
                    .reload_cost_ms = 25.0,
                    .evict_ctx = &stt_engine.?,
                    .evictFn = audio.stt.cohere2.Cohere2Stt.evictCallback,
                    .preloadAsyncFn = audio.stt.cohere2.Cohere2Stt.preloadCallback,
                });
                stt_backend = stt_engine.?.asSttBackend();
                log.info("loaded Cohere Transcribe 2.0 Nano STT from {s} (0 MiB VRAM at rest, ttl={d}s)", .{ sp, cfg.stt_ttl_s });
            }
        }

        var tts_engine: ?audio.tts.voxtream3.Voxtream3Tts = null;
        defer if (tts_engine) |*e| e.deinit();
        var tts_backend: ?audio.TtsBackend = null;
        if (comptime serve_options.enable_tts) {
            if (cfg.tts_dir) |td| {
                const mimi_path = cfg.tts_mimi orelse return error.InvalidArguments;
                const tts_img: [:0]const u8 = @embedFile("tts_kernel_image");
                tts_engine = try audio.tts.voxtream3.Voxtream3Tts.open(gpa, io, .{
                    .model_dir = td,
                    .mimi_path = mimi_path,
                    .voices_dir = cfg.tts_voices_dir,
                    .lexicon_path = cfg.tts_lexicon,
                    .default_voice = cfg.tts_voice,
                }, tts_img);
                tts_engine.?.keep_warm_in_vram = cfg.tts_ttl_s > 0;
                tts_engine.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
                tts_engine.?.residency_hook = sched.arbiter.asResourceHook(.tts);
                sched.arbiter.register(.tts, .{
                    .initial_state = .cold,
                    .pinned_bytes = tts_engine.?.requiredVramBytes(),
                    .typical_vram_bytes = tts_engine.?.requiredVramBytes(),
                    .idle_ttl_ms = cfg.tts_ttl_s * 1000,
                    .reload_cost_ms = 90.0,
                    .evict_ctx = &tts_engine.?,
                    .evictFn = audio.tts.voxtream3.Voxtream3Tts.evictCallback,
                    .preloadAsyncFn = audio.tts.voxtream3.Voxtream3Tts.preloadCallback,
                });
                tts_backend = tts_engine.?.asBackend();
                log.info("loaded VoXtream3 + Mimi TTS from {s} (0 MiB VRAM at rest, voice={s}, ttl={d}s)", .{ td, cfg.tts_voice, cfg.tts_ttl_s });
            }
        }

        var jev_engine: ?audio.jev.engine.JevEngine = null;
        defer if (jev_engine) |*e| e.deinit();
        var jev_backend: ?audio.DecideBackend = null;
        if (cfg.jev_model) |jp| {
            jev_engine = try audio.jev.engine.JevEngine.open(gpa, io, jp, jev_kernel_image);
            jev_engine.?.keep_warm_in_vram = cfg.jev_ttl_s > 0;
            jev_engine.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
            jev_engine.?.residency_hook = sched.arbiter.asResourceHook(.audio_decide);
            sched.arbiter.register(.audio_decide, .{
                .initial_state = .cold,
                .pinned_bytes = jev_engine.?.weights_bytes,
                .typical_vram_bytes = jev_engine.?.weights_bytes,
                .idle_ttl_ms = cfg.jev_ttl_s * 1000,
                .reload_cost_ms = 35.0,
                .streaming_fallback_bytes = 120 << 20,
                .evict_ctx = &jev_engine.?,
                .evictFn = audio.jev.engine.JevEngine.evictCallback,
                .preloadAsyncFn = audio.jev.engine.JevEngine.preloadCallback,
            });
            jev_backend = jev_engine.?.asBackend();
            log.info("loaded Qwen-Audio-3.1-Jev-Tiny from {s} (0 MiB VRAM at rest, ttl={d}s)", .{ jp, cfg.jev_ttl_s });
        }

        var image_pipe: ?image_gen.AutoPipeline = null;
        defer if (image_pipe) |*p| p.deinit(gpa);
        var image_backend: ?image_gen.ImageGenBackend = null;
        var image_arbiter_registered = false;
        if (cfg.image_dit) |dp| {
            const tp = cfg.image_te orelse return error.InvalidArguments;
            const vp = cfg.image_vae orelse return error.InvalidArguments;
            const tk = cfg.image_tokenizer orelse return error.InvalidArguments;
            image_pipe = try image_gen.AutoPipeline.open(gpa, io, image_gen_kernel_image, .{
                .dit_path = dp,
                .te_path = tp,
                .vae_path = vp,
                .tokenizer_dir = tk,
                .vram_ceiling_bytes = cfg.vram_max * (1 << 20),
                .vram_hooks = sched.arbiter.asResourceHook(.image_gen),
            });
            sched.arbiter.register(.image_gen, .{
                .initial_state = .cold,
                .mode = .ephemeral,
                .pinned_bytes = 0,
                .idle_ttl_ms = 0,
                .reload_cost_ms = 1100.0,
            });
            image_arbiter_registered = true;
            image_backend = image_pipe.?.backend();
            log.info("loaded {s} ephemeral image_gen pipeline from {s} (0 MiB VRAM at rest)", .{ image_pipe.?.familyName(), dp });
        }

        var image_pipe2: ?image_gen.AutoPipeline = null;
        defer if (image_pipe2) |*p| p.deinit(gpa);
        var image_backend2: ?image_gen.ImageGenBackend = null;
        if (cfg.image2_dit) |dp2| {
            const tp2 = (cfg.image2_te orelse cfg.image_te) orelse return error.InvalidArguments;
            const vp2 = cfg.image2_vae orelse return error.InvalidArguments;
            const tk2 = (cfg.image2_tokenizer orelse cfg.image_tokenizer) orelse return error.InvalidArguments;
            image_pipe2 = try image_gen.AutoPipeline.open(gpa, io, image_gen_kernel_image, .{
                .dit_path = dp2,
                .te_path = tp2,
                .vae_path = vp2,
                .tokenizer_dir = tk2,
                .vram_ceiling_bytes = cfg.vram_max * (1 << 20),
                .vram_hooks = sched.arbiter.asResourceHook(.image_gen),
            });
            if (!image_arbiter_registered) {
                sched.arbiter.register(.image_gen, .{
                    .initial_state = .cold,
                    .mode = .ephemeral,
                    .pinned_bytes = 0,
                    .idle_ttl_ms = 0,
                    .reload_cost_ms = 1100.0,
                });
            }
            image_backend2 = image_pipe2.?.backend();
            log.info("loaded secondary {s} ephemeral image_gen pipeline from {s} (0 MiB VRAM at rest)", .{ image_pipe2.?.familyName(), dp2 });
        }

        // Start dedicated background `copy_stream` DMA worker AFTER all auxiliary
        // engines so `defer dma_worker.stop()` joins cleanly before any engine deinit (`#88` Lot 3.4).
        var dma_worker = serve.vram_dma_worker.DmaWorker.init(io);
        try dma_worker.start(&sched.arbiter, sched.context);
        defer dma_worker.stop();

        try serve.http.serveMultiClient(gpa, io, &sched, .{
            .host = cfg.host,
            .port = cfg.port,
            .default_reasoning_effort = cfg.reasoning_effort,
            .auto_vram = cfg.auto_vram,
            .vram_high_water_mib = cfg.vram_ceiling,
            .vram_low_water_mib = if (cfg.vram_ceiling > 800) cfg.vram_ceiling - 800 else cfg.vram_ceiling,
            .ui_dir = cfg.ui_dir,
            .api_key = cfg.api_key,
            .max_vram_ceiling_mib = cfg.vram_max,
            .audio_ctx = .{
                .stt = stt_backend,
                .tts = tts_backend,
                .decide = jev_backend,
                .stt_compiled = serve_options.enable_stt,
                .tts_compiled = serve_options.enable_tts,
            },
            .image_ctx = .{
                .backend = image_backend,
                .extra_backends = .{ image_backend2, null, null },
            },
        });
    } else {
        const mtp_prefill_images = @import("mtp_prefill_images").images;
        var sess = try serve.session.DefaultSession.init(gpa, io, .{
            .model_path = cfg.model,
            .ple_path = cfg.ple_path,
            .model_name = cfg.model_name,
            .ple_mode = cfg.ple,
            .enable_mtp = cfg.mtp,
            .mtp_prefill_images = mtp_prefill_images,
        }, main_images, mtp_images, prefill_images);
        defer sess.deinit();

        try serve.http.serve(gpa, io, &sess, .{
            .host = cfg.host,
            .port = cfg.port,
            .default_reasoning_effort = cfg.reasoning_effort,
            .ui_dir = cfg.ui_dir,
            .api_key = cfg.api_key,
            .audio_ctx = .{
                .stt_compiled = serve_options.enable_stt,
                .tts_compiled = serve_options.enable_tts,
            },
        });
    }
}
