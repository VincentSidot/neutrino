//! CLI entry point for `neutrino-serve` (OpenAI-compatible HTTP/SSE server
//! backed by Qwen4-35B-A3B + native MTP `blk.40`).

const std = @import("std");
const serve = @import("serve");
const tokenizer = @import("tokenizer");
const weights = @import("weights");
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

const Error = error{
    OutOfMemory,
    InvalidArguments,
    InvalidPort,
    InvalidPleMode,
    InvalidReasoningEffort,
} || serve.session.Error || serve.scheduler.Error || serve.http.Error || audio.stt.cohere2.Error || audio.tts.voxtream3.Error || audio.jev.engine.Error || image_gen.pipeline.Error;

/// Entry point for `neutrino-serve`.
pub fn main(init: std.process.Init) Error!void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var model_path: []const u8 = serve_options.default_model_path;
    var ple_path: ?[]const u8 = null;
    var model_name: ?[]const u8 = null;
    var mmproj_path: ?[]const u8 = null;
    var no_vision: bool = false;
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8081;
    var ple_mode: weights.ple.Mode = .mmap;
    var reasoning_effort: tokenizer.ReasoningEffort = .high;
    var enable_mtp: bool = true;
    var auto_vram: bool = false;
    var initial_moe_vram_mib: u64 = 0;
    var elastic_policy: serve.elastic_moe.Policy = .auto;
    var prefill_chunk: u32 = 0;
    var ui_dir: ?[]const u8 = null;
    var api_key: ?[]const u8 = null;
    var vram_ceiling_mib: u64 = 22_000;
    var vram_max_mib: u64 = 22 * 1024;
    var kv_disk_dir: ?[]const u8 = null;
    var kv_disk_max_gib: u64 = 24;
    var stt_model_path: ?[]const u8 = null;
    var stt_ttl_s: u64 = 120;
    var tts_dir: ?[]const u8 = null;
    var tts_mimi_path: ?[]const u8 = null;
    var tts_voices_dir: ?[]const u8 = null;
    var tts_default_voice: []const u8 = "amy";
    var tts_ttl_s: u64 = 120;
    var jev_model_path: ?[]const u8 = null;
    var jev_ttl_s: u64 = 120;
    var image_dit_path: ?[]const u8 = null;
    var image_te_path: ?[]const u8 = null;
    var image_vae_path: ?[]const u8 = null;
    var image_tokenizer_dir: ?[]const u8 = null;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            model_path = args[i];
        } else if (std.mem.eql(u8, arg, "--ple-path")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            ple_path = args[i];
        } else if (std.mem.eql(u8, arg, "--model-name")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            model_name = args[i];
        } else if (std.mem.eql(u8, arg, "--mmproj")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            mmproj_path = args[i];
        } else if (std.mem.eql(u8, arg, "--no-vision")) {
            no_vision = true;
        } else if (std.mem.eql(u8, arg, "--host")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            host = args[i];
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            port = std.fmt.parseInt(u16, args[i], 10) catch return error.InvalidPort;
        } else if (std.mem.eql(u8, arg, "--ple")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            ple_mode = parsePleMode(args[i]) orelse return error.InvalidPleMode;
        } else if (std.mem.eql(u8, arg, "--reasoning-effort")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            reasoning_effort = tokenizer.ReasoningEffort.parse(args[i]) orelse return error.InvalidReasoningEffort;
        } else if (std.mem.eql(u8, arg, "--no-mtp")) {
            enable_mtp = false;
        } else if (std.mem.eql(u8, arg, "--auto-vram")) {
            auto_vram = true;
        } else if (std.mem.eql(u8, arg, "--vram-budget")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            initial_moe_vram_mib = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--vram-policy")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            elastic_policy = serve.elastic_moe.Policy.parse(args[i]) orelse return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--prefill-chunk")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            prefill_chunk = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--ui-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            ui_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--api-key")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            api_key = args[i];
        } else if (std.mem.eql(u8, arg, "--vram-ceiling")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            vram_ceiling_mib = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
            if (vram_ceiling_mib > vram_max_mib) vram_max_mib = vram_ceiling_mib;
        } else if (std.mem.eql(u8, arg, "--vram-max")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            vram_max_mib = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--kv-disk-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            kv_disk_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--kv-disk-max-gib")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            kv_disk_max_gib = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--stt-model")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            stt_model_path = args[i];
        } else if (std.mem.eql(u8, arg, "--stt-ttl-s")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            stt_ttl_s = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--tts-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            tts_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--tts-mimi")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            tts_mimi_path = args[i];
        } else if (std.mem.eql(u8, arg, "--tts-voices-dir")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            tts_voices_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--tts-voice")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            tts_default_voice = args[i];
        } else if (std.mem.eql(u8, arg, "--tts-ttl-s")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            tts_ttl_s = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--jev-model")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            jev_model_path = args[i];
        } else if (std.mem.eql(u8, arg, "--jev-ttl-s")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            jev_ttl_s = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, arg, "--image-dit")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            image_dit_path = args[i];
        } else if (std.mem.eql(u8, arg, "--image-te")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            image_te_path = args[i];
        } else if (std.mem.eql(u8, arg, "--image-vae")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            image_vae_path = args[i];
        } else if (std.mem.eql(u8, arg, "--image-tokenizer")) {
            i += 1;
            if (i >= args.len) return error.InvalidArguments;
            image_tokenizer_dir = args[i];
        } else {
            std.debug.print("unknown argument: {s}\n", .{arg});
            printUsage();
            return error.InvalidArguments;
        }
    }

    // Auto-enable ephemeral vision encoder (0 MiB VRAM at rest) when the default
    // mmproj file exists on disk unless `--no-vision` was passed (#67).
    if (mmproj_path == null and !no_vision) {
        if (std.Io.Dir.cwd().access(io, serve_options.default_mmproj_path, .{})) |_| {
            mmproj_path = serve_options.default_mmproj_path;
        } else |_| {
            // Optional default mmproj file is absent; run text-only unless `--mmproj` is passed.
        }
    }

    std.debug.print("loading Qwen4-35B-A3B from {s} (ple={s}, mtp={}, prefill_rows={d}, multi_client={}, elastic={}, auto_vram={}, vision={}, disk_cache={s})...\n", .{
        model_path,
        @tagName(ple_mode),
        enable_mtp,
        serve.spec.default.prefill_model.limits.max_rows,
        serve.scheduler.is_multi_client,
        serve.elastic_moe.enabled,
        auto_vram,
        mmproj_path != null,
        kv_disk_dir orelse "off",
    });

    if (comptime serve.scheduler.is_multi_client) {
        var sched = try serve.scheduler.ContinuousScheduler.init(gpa, io, .{
            .model_path = model_path,
            .ple_path = ple_path,
            .model_name = model_name,
            .ple_mode = ple_mode,
            .enable_mtp = enable_mtp,
            .prefill_chunk = prefill_chunk,
            .initial_moe_vram_mib = initial_moe_vram_mib,
            .elastic_policy = elastic_policy,
            .vram_limit = vram_max_mib * (1 << 20),
            .mmproj_path = mmproj_path,
            .vision_kernel_image = if (mmproj_path != null) vision_kernel_image else null,
            .kv_disk_dir = kv_disk_dir,
            .kv_disk_max_bytes = kv_disk_max_gib * (1 << 30),
        }, main_images, mtp_images, prefill_images);
        defer sched.deinit();

        var stt_engine: ?audio.stt.cohere2.Cohere2Stt = null;
        defer if (stt_engine) |*e| e.deinit();
        var stt_bridge: SttArbiterBridge = .{ .arbiter = &sched.arbiter, .io = io };
        var stt_backend: ?audio.SttBackend = null;
        if (comptime serve_options.enable_stt) {
            if (stt_model_path) |sp| {
                const stt_img: [:0]const u8 = @embedFile("stt_kernel_image");
                stt_engine = try audio.stt.cohere2.Cohere2Stt.open(gpa, io, sp, stt_img);
                stt_engine.?.keep_warm_in_vram = stt_ttl_s > 0;
                stt_engine.?.vram_ceiling_bytes = vram_max_mib * (1 << 20);
                stt_engine.?.residency_hook = .{
                    .ctx = &stt_bridge,
                    .acquireFn = SttArbiterBridge.acquire,
                    .releaseFn = SttArbiterBridge.release,
                };
                sched.arbiter.register(.stt, .{
                    .initial_state = .cold,
                    .pinned_bytes = stt_engine.?.weights_bytes,
                    .idle_ttl_ms = stt_ttl_s * 1000,
                    .evict_ctx = &stt_engine.?,
                    .evictFn = audio.stt.cohere2.Cohere2Stt.evictCallback,
                });
                stt_backend = stt_engine.?.asSttBackend();
                std.debug.print("loaded Cohere Transcribe 2.0 Nano STT from {s} (0 MiB VRAM at rest, ttl={d}s)\n", .{ sp, stt_ttl_s });
            }
        } else if (stt_model_path != null) {
            std.debug.print("warning: --stt-model ignored (rebuild with -Denable-stt=true or -Dprofile=voice-1m)\n", .{});
        }

        var tts_engine: ?audio.tts.voxtream3.Voxtream3Tts = null;
        defer if (tts_engine) |*e| e.deinit();
        var tts_bridge: TtsArbiterBridge = .{ .arbiter = &sched.arbiter, .io = io };
        var tts_backend: ?audio.TtsBackend = null;
        if (comptime serve_options.enable_tts) {
            if (tts_dir) |td| {
                const mimi_path = tts_mimi_path orelse return error.InvalidArguments;
                const tts_img: [:0]const u8 = @embedFile("tts_kernel_image");
                tts_engine = try audio.tts.voxtream3.Voxtream3Tts.open(gpa, io, .{
                    .model_dir = td,
                    .mimi_path = mimi_path,
                    .voices_dir = tts_voices_dir,
                    .default_voice = tts_default_voice,
                }, tts_img);
                tts_engine.?.keep_warm_in_vram = tts_ttl_s > 0;
                tts_engine.?.vram_ceiling_bytes = vram_max_mib * (1 << 20);
                tts_engine.?.residency_hook = .{
                    .ctx = &tts_bridge,
                    .acquireFn = TtsArbiterBridge.acquire,
                    .releaseFn = TtsArbiterBridge.release,
                };
                sched.arbiter.register(.tts, .{
                    .initial_state = .cold,
                    .pinned_bytes = tts_engine.?.requiredVramBytes(),
                    .idle_ttl_ms = tts_ttl_s * 1000,
                    .evict_ctx = &tts_engine.?,
                    .evictFn = audio.tts.voxtream3.Voxtream3Tts.evictCallback,
                });
                tts_backend = tts_engine.?.asBackend();
                std.debug.print("loaded VoXtream3 + Mimi TTS from {s} (0 MiB VRAM at rest, voice={s}, ttl={d}s)\n", .{ td, tts_default_voice, tts_ttl_s });
            }
        } else if (tts_dir != null) {
            std.debug.print("warning: --tts-dir ignored (rebuild with -Denable-tts=true or -Dprofile=voice-1m)\n", .{});
        }

        var jev_engine: ?audio.jev.engine.JevEngine = null;
        defer if (jev_engine) |*e| e.deinit();
        var jev_bridge: JevArbiterBridge = .{ .arbiter = &sched.arbiter, .io = io };
        var jev_backend: ?audio.DecideBackend = null;
        if (jev_model_path) |jp| {
            jev_engine = try audio.jev.engine.JevEngine.open(gpa, io, jp, jev_kernel_image);
            jev_engine.?.keep_warm_in_vram = jev_ttl_s > 0;
            jev_engine.?.vram_ceiling_bytes = vram_max_mib * (1 << 20);
            jev_engine.?.residency_hook = .{
                .ctx = &jev_bridge,
                .acquireFn = JevArbiterBridge.acquire,
                .releaseFn = JevArbiterBridge.release,
            };
            sched.arbiter.register(.audio_decide, .{
                .initial_state = .cold,
                .pinned_bytes = jev_engine.?.weights_bytes,
                .idle_ttl_ms = jev_ttl_s * 1000,
                .evict_ctx = &jev_engine.?,
                .evictFn = audio.jev.engine.JevEngine.evictCallback,
            });
            jev_backend = jev_engine.?.asBackend();
            std.debug.print("loaded Qwen-Audio-3.1-Jev-Tiny from {s} (0 MiB VRAM at rest, ttl={d}s)\n", .{ jp, jev_ttl_s });
        }

        var image_pipe: ?image_gen.AutoPipeline = null;
        defer if (image_pipe) |*p| p.deinit(gpa);
        var image_bridge: ImageArbiterBridge = .{ .arbiter = &sched.arbiter, .io = io };
        var image_backend: ?image_gen.ImageGenBackend = null;
        if (image_dit_path) |dp| {
            const tp = image_te_path orelse return error.InvalidArguments;
            const vp = image_vae_path orelse return error.InvalidArguments;
            const tk = image_tokenizer_dir orelse return error.InvalidArguments;
            image_pipe = try image_gen.AutoPipeline.open(gpa, io, image_gen_kernel_image, .{
                .dit_path = dp,
                .te_path = tp,
                .vae_path = vp,
                .tokenizer_dir = tk,
                .vram_ceiling_bytes = vram_max_mib * (1 << 20),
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
            .host = host,
            .port = port,
            .default_reasoning_effort = reasoning_effort,
            .auto_vram = auto_vram,
            .vram_high_water_mib = vram_ceiling_mib,
            .vram_low_water_mib = if (vram_ceiling_mib > 800) vram_ceiling_mib - 800 else vram_ceiling_mib,
            .ui_dir = ui_dir,
            .api_key = api_key,
            .max_vram_ceiling_mib = vram_max_mib,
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
            .model_path = model_path,
            .ple_path = ple_path,
            .model_name = model_name,
            .ple_mode = ple_mode,
            .enable_mtp = enable_mtp,
            .mtp_prefill_images = mtp_prefill_images,
        }, main_images, mtp_images, prefill_images);
        defer sess.deinit();

        try serve.http.serve(gpa, io, &sess, .{
            .host = host,
            .port = port,
            .default_reasoning_effort = reasoning_effort,
            .ui_dir = ui_dir,
            .api_key = api_key,
            .audio_ctx = .{
                .stt_compiled = serve_options.enable_stt,
                .tts_compiled = serve_options.enable_tts,
            },
        });
    }
}

fn parsePleMode(s: []const u8) ?weights.ple.Mode {
    if (std.mem.eql(u8, s, "mmap")) return .mmap;
    if (std.mem.eql(u8, s, "prefetch")) return .prefetch;
    if (std.mem.eql(u8, s, "direct")) return .direct_uring;
    return null;
}

fn printUsage() void {
    std.debug.print(
        \\usage: neutrino-serve [options]
        \\  --model <path>              GGUF shard 1 or single-file path (default: Qwen4-35B-A3B-UD-IQ4_XS)
        \\  --ple-path <path>           Explicit GGUF path for per_layer_token_embd.weight (auto-detected if omitted)
        \\  --model-name <id>           Advertised model ID for /v1/models & responses (default: GGUF general.name)
        \\  --mmproj <path>             Multimodal vision projector GGUF (auto-detected if present; 0 MiB VRAM at rest)
        \\  --no-vision                 Disable multimodal vision auto-detection
        \\  --host <ip>                 Bind address (default: 127.0.0.1)
        \\  --port <port>               Bind port (default: 8081)
        \\  --ple <mmap|prefetch|direct> Host PLE shard 2 backend (default: mmap)
        \\  --reasoning-effort <off|low|high|xhigh> Default chat reasoning effort (default: high)
        \\  --no-mtp                    Disable native MTP speculative decoding
        \\  --prefill-chunk <tokens>    Max tokens per interleaved prefill chunk (default: full prefill-rows)
        \\  --auto-vram                 Enable proactive elastic VRAM Auto-Guard (-Delastic-vram=true)
        \\  --vram-budget <MiB>         Initial elastic MoE VRAM budget in MiB (default: full 16640)
        \\  --vram-policy <policy>      Elastic cache policy: auto|wtinylfu|decay_lfu|lru|pinned
        \\  --ui-dir <dir>              Serve ui.html and metrics.html directly from disk (live reload)
        \\  --api-key <token>           Require Authorization: Bearer <token> on all /v1/* endpoints
        \\  --vram-ceiling <MiB>        Initial Auto-VRAM card ceiling in MiB (default: 22000; auto-raises --vram-max)
        \\  --vram-max <MiB>            Hard cap on card VRAM ceiling writable via /v1/vram/budget (default: 22528)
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
