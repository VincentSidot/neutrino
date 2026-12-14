//! CLI entry point for `neutrino-serve` (OpenAI-compatible HTTP/SSE server
//! backed by Qwen4-35B-A3B + native MTP `blk.40`).

const std = @import("std");
const serve = @import("serve");
const audio = @import("audio");
const image_gen = @import("image_gen");
const serve_options = @import("serve_options");

const main_images = @import("main_images").images;
const mtp_images = @import("mtp_images").images;
const prefill_images = @import("prefill_images").images;
const vision_kernel_image: [:0]const u8 = @embedFile("vision_kernel_image");
const image_gen_kernel_image: [:0]const u8 = @embedFile("image_gen_kernel_image");
const jev_kernel_image: [:0]const u8 = @embedFile("jev_kernel_image");

const SttArbiterBridge = struct {
    arbiter: *serve.vram_arbiter.VramArbiter,
    io: std.Io,

    fn nowMs(io: std.Io) i64 {
        return @intCast(@divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds(), std.time.ns_per_ms));
    }

    fn acquire(ctx: *anyopaque, need_bytes: u64) bool {
        const self: *SttArbiterBridge = @ptrCast(@alignCast(ctx));
        _ = self.arbiter.acquire(.stt, need_bytes, nowMs(self.io));
        return true;
    }

    fn release(ctx: *anyopaque, keep_resident: bool) void {
        const self: *SttArbiterBridge = @ptrCast(@alignCast(ctx));
        self.arbiter.release(.{ .kind = .stt, .requested_bytes = 0 }, keep_resident, nowMs(self.io));
    }
};

const TtsArbiterBridge = struct {
    arbiter: *serve.vram_arbiter.VramArbiter,
    io: std.Io,

    fn nowMs(io: std.Io) i64 {
        return @intCast(@divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds(), std.time.ns_per_ms));
    }

    fn acquire(ctx: *anyopaque, need_bytes: u64) bool {
        const self: *TtsArbiterBridge = @ptrCast(@alignCast(ctx));
        _ = self.arbiter.acquire(.tts, need_bytes, nowMs(self.io));
        return true;
    }

    fn release(ctx: *anyopaque, keep_resident: bool) void {
        const self: *TtsArbiterBridge = @ptrCast(@alignCast(ctx));
        self.arbiter.release(.{ .kind = .tts, .requested_bytes = 0 }, keep_resident, nowMs(self.io));
    }
};

const ImageArbiterBridge = struct {
    arbiter: *serve.vram_arbiter.VramArbiter,
    io: std.Io,

    fn nowMs(io: std.Io) i64 {
        return @intCast(@divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds(), std.time.ns_per_ms));
    }

    fn acquire(ctx: *anyopaque, need_bytes: u64) bool {
        const self: *ImageArbiterBridge = @ptrCast(@alignCast(ctx));
        _ = self.arbiter.acquire(.image_gen, need_bytes, nowMs(self.io));
        return true;
    }

    fn release(ctx: *anyopaque) void {
        const self: *ImageArbiterBridge = @ptrCast(@alignCast(ctx));
        self.arbiter.release(.{ .kind = .image_gen, .requested_bytes = 0 }, false, nowMs(self.io));
    }
};

const JevArbiterBridge = struct {
    arbiter: *serve.vram_arbiter.VramArbiter,
    io: std.Io,

    fn nowMs(io: std.Io) i64 {
        return @intCast(@divTrunc(std.Io.Timestamp.now(io, .awake).toNanoseconds(), std.time.ns_per_ms));
    }

    fn acquire(ctx: *anyopaque, need_bytes: u64) void {
        const self: *JevArbiterBridge = @ptrCast(@alignCast(ctx));
        _ = self.arbiter.acquire(.audio_decide, need_bytes, nowMs(self.io));
    }

    fn release(ctx: *anyopaque, keep_resident: bool) void {
        const self: *JevArbiterBridge = @ptrCast(@alignCast(ctx));
        self.arbiter.release(.{ .kind = .audio_decide, .requested_bytes = 0 }, keep_resident, nowMs(self.io));
    }
};

const Error = serve.config.Error || serve.session.Error || serve.scheduler.Error || serve.http.Error || audio.stt.cohere2.Error || audio.tts.voxtream3.Error || audio.jev.engine.Error || image_gen.pipeline.Error;

/// Entry point for `neutrino-serve`.
pub fn main(init: std.process.Init) Error!void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var loaded = try serve.config.loadFromArgs(gpa, io, args, .{
        .default_model_path = serve_options.default_model_path,
        .home_dir = init.environ_map.get("HOME"),
    });
    defer loaded.deinit();
    if (loaded.show_help) {
        serve.config.printUsage();
        return;
    }

    var cfg = loaded.config;
    if (loaded.config_path) |cp| {
        std.debug.print("loaded server config from {s}\n", .{cp});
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

    std.debug.print("loading Qwen4-35B-A3B from {s} (ple={s}, mtp={}, prefill_rows={d}, multi_client={}, elastic={}, auto_vram={}, vision={}, disk_cache={s})...\n", .{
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
            .vram_limit = cfg.vram_max * (1 << 20),
            .mmproj_path = cfg.mmproj,
            .vision_kernel_image = if (cfg.mmproj != null) vision_kernel_image else null,
            .kv_disk_dir = cfg.kv_disk_dir,
            .kv_disk_max_bytes = cfg.kv_disk_max_gib * (1 << 30),
        }, main_images, mtp_images, prefill_images);
        defer sched.deinit();

        var stt_engine: ?audio.stt.cohere2.Cohere2Stt = null;
        defer if (stt_engine) |*e| e.deinit();
        var stt_bridge: SttArbiterBridge = .{ .arbiter = &sched.arbiter, .io = io };
        var stt_backend: ?audio.SttBackend = null;
        if (comptime serve_options.enable_stt) {
            if (cfg.stt_model) |sp| {
                const stt_img: [:0]const u8 = @embedFile("stt_kernel_image");
                stt_engine = try audio.stt.cohere2.Cohere2Stt.open(gpa, io, sp, stt_img);
                stt_engine.?.keep_warm_in_vram = cfg.stt_ttl_s > 0;
                stt_engine.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
                stt_engine.?.residency_hook = .{
                    .ctx = &stt_bridge,
                    .acquireFn = SttArbiterBridge.acquire,
                    .releaseFn = SttArbiterBridge.release,
                };
                sched.arbiter.register(.stt, .{
                    .initial_state = .cold,
                    .pinned_bytes = stt_engine.?.weights_bytes,
                    .idle_ttl_ms = cfg.stt_ttl_s * 1000,
                    .evict_ctx = &stt_engine.?,
                    .evictFn = audio.stt.cohere2.Cohere2Stt.evictCallback,
                });
                stt_backend = stt_engine.?.asSttBackend();
                std.debug.print("loaded Cohere Transcribe 2.0 Nano STT from {s} (0 MiB VRAM at rest, ttl={d}s)\n", .{ sp, cfg.stt_ttl_s });
            }
        } else if (cfg.stt_model != null) {
            std.debug.print("warning: --stt-model ignored (rebuild with -Denable-stt=true or -Dprofile=voice-1m)\n", .{});
        }

        var tts_engine: ?audio.tts.voxtream3.Voxtream3Tts = null;
        defer if (tts_engine) |*e| e.deinit();
        var tts_bridge: TtsArbiterBridge = .{ .arbiter = &sched.arbiter, .io = io };
        var tts_backend: ?audio.TtsBackend = null;
        if (comptime serve_options.enable_tts) {
            if (cfg.tts_dir) |td| {
                const mimi_path = cfg.tts_mimi orelse return error.InvalidArguments;
                const tts_img: [:0]const u8 = @embedFile("tts_kernel_image");
                tts_engine = try audio.tts.voxtream3.Voxtream3Tts.open(gpa, io, .{
                    .model_dir = td,
                    .mimi_path = mimi_path,
                    .voices_dir = cfg.tts_voices_dir,
                    .default_voice = cfg.tts_voice,
                }, tts_img);
                tts_engine.?.keep_warm_in_vram = cfg.tts_ttl_s > 0;
                tts_engine.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
                tts_engine.?.residency_hook = .{
                    .ctx = &tts_bridge,
                    .acquireFn = TtsArbiterBridge.acquire,
                    .releaseFn = TtsArbiterBridge.release,
                };
                sched.arbiter.register(.tts, .{
                    .initial_state = .cold,
                    .pinned_bytes = tts_engine.?.requiredVramBytes(),
                    .idle_ttl_ms = cfg.tts_ttl_s * 1000,
                    .evict_ctx = &tts_engine.?,
                    .evictFn = audio.tts.voxtream3.Voxtream3Tts.evictCallback,
                });
                tts_backend = tts_engine.?.asBackend();
                std.debug.print("loaded VoXtream3 + Mimi TTS from {s} (0 MiB VRAM at rest, voice={s}, ttl={d}s)\n", .{ td, cfg.tts_voice, cfg.tts_ttl_s });
            }
        } else if (cfg.tts_dir != null) {
            std.debug.print("warning: --tts-dir ignored (rebuild with -Denable-tts=true or -Dprofile=voice-1m)\n", .{});
        }

        var jev_engine: ?audio.jev.engine.JevEngine = null;
        defer if (jev_engine) |*e| e.deinit();
        var jev_bridge: JevArbiterBridge = .{ .arbiter = &sched.arbiter, .io = io };
        var jev_backend: ?audio.DecideBackend = null;
        if (cfg.jev_model) |jp| {
            jev_engine = try audio.jev.engine.JevEngine.open(gpa, io, jp, jev_kernel_image);
            jev_engine.?.keep_warm_in_vram = cfg.jev_ttl_s > 0;
            jev_engine.?.vram_ceiling_bytes = cfg.vram_max * (1 << 20);
            jev_engine.?.residency_hook = .{
                .ctx = &jev_bridge,
                .acquireFn = JevArbiterBridge.acquire,
                .releaseFn = JevArbiterBridge.release,
            };
            sched.arbiter.register(.audio_decide, .{
                .initial_state = .cold,
                .pinned_bytes = jev_engine.?.weights_bytes,
                .idle_ttl_ms = cfg.jev_ttl_s * 1000,
                .evict_ctx = &jev_engine.?,
                .evictFn = audio.jev.engine.JevEngine.evictCallback,
            });
            jev_backend = jev_engine.?.asBackend();
            std.debug.print("loaded Qwen-Audio-3.1-Jev-Tiny from {s} (0 MiB VRAM at rest, ttl={d}s)\n", .{ jp, cfg.jev_ttl_s });
        }

        var image_pipe: ?image_gen.AutoPipeline = null;
        defer if (image_pipe) |*p| p.deinit(gpa);
        var image_bridge: ImageArbiterBridge = .{ .arbiter = &sched.arbiter, .io = io };
        var image_backend: ?image_gen.ImageGenBackend = null;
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
                .vram_hooks = .{
                    .ctx = &image_bridge,
                    .acquire = ImageArbiterBridge.acquire,
                    .release = ImageArbiterBridge.release,
                },
            });
            sched.arbiter.register(.image_gen, .{
                .initial_state = .cold,
                .pinned_bytes = 0,
                .idle_ttl_ms = 0,
            });
            image_backend = image_pipe.?.backend();
            std.debug.print("loaded {s} ephemeral image_gen pipeline from {s} (0 MiB VRAM at rest)\n", .{ image_pipe.?.familyName(), dp });
        }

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
            },
        });
    } else {
        const mtp_prefill_images = @import("mtp_prefill_images").images;
        var sess = try serve.session.Qwen4Session.init(gpa, io, .{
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
