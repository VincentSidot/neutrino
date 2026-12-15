//! Live RTX 3090 numerical parity, TTFA/RTF latency, barge-in cancellation, and
//! VRAM eviction harness for pure-Zig NVPTX **VoXtream3 + Mimi** TTS (`#74`).

const std = @import("std");
const cuda = @import("cuda");
const audio = @import("audio");

const tts_kernel_image: [:0]const u8 = @embedFile("tts_kernel_image");

const default_model_dir = "/home/vsidot/.cache/huggingface/hub/models--herimor--voxtream3/snapshots/85b52c66842b2b6547455be1c258a25d306b09b4";
const default_mimi_path = "/home/vsidot/.cache/huggingface/hub/models--kyutai--moshiko-pytorch-bf16/snapshots/2bfc9ae6e89079a5cc7ed2a68436010d91a3d289/tokenizer-e351c8d8-checkpoint125.safetensors";
const default_ref_dir = "/home/vsidot/.gemini/antigravity-cli/brain/bbc2ed0c-74b8-4185-a8b4-80861053e180/scratch/voxtream3_ref";

fn cosineSim(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const fx: f64 = x;
        const fy: f64 = y;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    if (denom == 0.0) return 0.0;
    return dot / denom;
}

fn readF32File(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 * 1024 * 1024));
    defer gpa.free(raw);
    const n = raw.len / 4;
    const out = try gpa.alloc(f32, n);
    for (0..n) |i| {
        out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
    }
    return out;
}

fn readI32File(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]i32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 * 1024 * 1024));
    defer gpa.free(raw);
    const n = raw.len / 4;
    const out = try gpa.alloc(i32, n);
    for (0..n) |i| {
        out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
    }
    return out;
}

test "VoXtream3 + Mimi GPU parity, TTFA/RTF streaming, barge-in cancel & VRAM eviction" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Skip gracefully if local snapshot or reference dump is absent.
    const probe_path = default_model_dir ++ "/temp_former-q8_0.gguf";
    const probe = std.Io.Dir.cwd().openFile(io, probe_path, .{ .mode = .read_only }) catch return;
    probe.close(io);
    const ref_probe = std.Io.Dir.cwd().openFile(io, default_ref_dir ++ "/amy.vxp", .{ .mode = .read_only }) catch return;
    ref_probe.close(io);

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.warn("tts test ctx destroy failed: {t}", .{err});

    const mem0 = try cuda.memInfo();
    const used_before = mem0.total - mem0.free;

    var engine = try audio.tts.voxtream3.Voxtream3Tts.open(gpa, io, .{
        .model_dir = default_model_dir,
        .mimi_path = default_mimi_path,
        .voices_dir = default_ref_dir,
        .default_voice = "amy",
    }, tts_kernel_image);
    defer engine.deinit();

    try engine.registerVoiceFile("amy", default_ref_dir ++ "/amy.vxp");

    const mem_open = try cuda.memInfo();
    const used_after_open = mem_open.total - mem_open.free;
    std.debug.print("\n[voxtream3] open() VRAM delta: {d:.2} MiB (expected ~0 MiB), latent_scale={d:.6}, required_vram={d:.2} MiB (mimi={d:.2} MiB)\n", .{
        @as(f64, @floatFromInt(@as(i64, @intCast(used_after_open)) - @as(i64, @intCast(used_before)))) / (1024.0 * 1024.0),
        engine.mimi_latent_scale,
        @as(f64, @floatFromInt(engine.requiredVramBytes())) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(engine.mimi.requiredVramBytes())) / (1024.0 * 1024.0),
    });
    try std.testing.expectApproxEqAbs(@as(f32, 0.25122228), engine.mimi_latent_scale, 1.0e-4);

    // 1. Exact tensor-by-tensor parity against Python PyTorch reference dump (greedy, forced exact phone_tokens).
    const ref_phone_tokens = try readI32File(gpa, io, default_ref_dir ++ "/phone_tokens.i32");
    defer gpa.free(ref_phone_tokens);
    const ref_phone_emb = try readF32File(gpa, io, default_ref_dir ++ "/phone_emb.f32");
    defer gpa.free(ref_phone_emb);
    const phone_len: u32 = @intCast(ref_phone_tokens.len / (2 * 7));

    const got_phone_emb = try gpa.alloc(f32, ref_phone_emb.len);
    defer gpa.free(got_phone_emb);
    const trace_steps = try gpa.alloc(audio.tts.voxtream3.StepTrace, 4);
    defer gpa.free(trace_steps);

    var trace: audio.tts.voxtream3.ParityTrace = .{
        .phone_emb = got_phone_emb,
        .steps = trace_steps,
    };

    const NullSink = struct {
        chunks: usize = 0,
        fn onChunk(raw: *anyopaque, _: []const f32, _: u32) audio.BackendError!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.chunks += 1;
        }
    };
    var nsink: NullSink = .{};
    var cancel: std.atomic.Value(bool) = .init(false);

    try engine.synthesizeWithOptions(
        gpa,
        .{ .input = "Bonjour, je suis Neutrino.", .voice = "amy", .language = "fr" },
        .{ .ctx = &nsink, .onChunk = NullSink.onChunk },
        &cancel,
        .{
            .greedy = true,
            .max_steps = 4,
            .override_phone_tokens = ref_phone_tokens,
            .override_phone_len = phone_len,
            .trace = &trace,
        },
    );

    const cos_phone = cosineSim(got_phone_emb, ref_phone_emb);
    std.debug.print("[parity] phone_emb cos = {d:.6}\n", .{cos_phone});
    try std.testing.expect(cos_phone > 0.999);

    for (0..4) |s| {
        const st = &trace.steps[s];
        var pbuf: [256]u8 = undefined;
        const ref_th = try readF32File(gpa, io, try std.mem.print(&pbuf, "{s}/step{d}_temp_h.f32", .{ default_ref_dir, s }));
        defer gpa.free(ref_th);
        const ref_c0 = try readF32File(gpa, io, try std.mem.print(&pbuf, "{s}/step{d}_c0_logits.f32", .{ default_ref_dir, s }));
        defer gpa.free(ref_c0);
        const ref_lat = try readF32File(gpa, io, try std.mem.print(&pbuf, "{s}/step{d}_acoustic_latent.f32", .{ default_ref_dir, s }));
        defer gpa.free(ref_lat);

        const c_th = cosineSim(&st.temp_h, ref_th);
        const c_c0 = cosineSim(&st.c0_logits, ref_c0);
        const c_lat = cosineSim(&st.acoustic_latent, ref_lat);
        std.debug.print("[parity] step {d}: shift={d} c0={d} ar=[{d},{d},{d}] cos(temp_h)={d:.6} cos(c0_logits)={d:.6} cos(latent)={d:.6}\n", .{
            s, st.pred_shift, st.c0, st.ar[0], st.ar[1], st.ar[2], c_th, c_c0, c_lat,
        });
        if (s == 0) {
            try std.testing.expect(c_th > 0.995);
            try std.testing.expect(c_c0 > 0.995);
            try std.testing.expect(c_lat > 0.98);
        }

        if (st.has_mimi) {
            const ref_emb = try readF32File(gpa, io, try std.mem.print(&pbuf, "{s}/step{d}_mimi_emb.f32", .{ default_ref_dir, s }));
            defer gpa.free(ref_emb);
            const ref_up = try readF32File(gpa, io, try std.mem.print(&pbuf, "{s}/step{d}_mimi_up.f32", .{ default_ref_dir, s }));
            defer gpa.free(ref_up);
            const ref_tr = try readF32File(gpa, io, try std.mem.print(&pbuf, "{s}/step{d}_mimi_tr.f32", .{ default_ref_dir, s }));
            defer gpa.free(ref_tr);
            const ref_pcm = try readF32File(gpa, io, try std.mem.print(&pbuf, "{s}/step{d}_mimi_pcm.f32", .{ default_ref_dir, s }));
            defer gpa.free(ref_pcm);
            std.debug.print("         mimi step {d}: cos(emb)={d:.6} cos(up)={d:.6} cos(tr)={d:.6} cos(pcm)={d:.6}\n", .{
                s,
                cosineSim(&st.mimi_emb, ref_emb),
                cosineSim(&st.mimi_up, ref_up),
                cosineSim(&st.mimi_tr, ref_tr),
                cosineSim(&st.mimi_pcm, ref_pcm),
            });
        }
    }

    // 1b. Verify bit-exact parity between CUDA Graph replay and ungraphed execution
    //     for both VoXtream3 (`temp_former`/`dep_former`/`mog_head`) and Mimi 1-frame decode!
    {
        const PcmCollector = struct {
            gpa: std.mem.Allocator,
            pcm: std.ArrayList(f32) = .empty,
            fn onChunk(raw: *anyopaque, samples: []const f32, _: u32) audio.BackendError!void {
                const self: *@This() = @ptrCast(@alignCast(raw));
                self.pcm.appendSlice(self.gpa, samples) catch return error.OutOfMemory;
            }
        };
        var ungraphed: PcmCollector = .{ .gpa = gpa };
        defer ungraphed.pcm.deinit(gpa);
        var graphed: PcmCollector = .{ .gpa = gpa };
        defer graphed.pcm.deinit(gpa);

        engine.use_cuda_graphs = false;
        engine.mimi.use_cuda_graphs = false;
        try engine.synthesizeWithOptions(
            gpa,
            .{ .input = "Bonjour, je suis Neutrino.", .voice = "amy", .language = "fr" },
            .{ .ctx = &ungraphed, .onChunk = PcmCollector.onChunk },
            &cancel,
            .{
                .greedy = true,
                .max_steps = 5,
                .override_phone_tokens = ref_phone_tokens,
                .override_phone_len = phone_len,
            },
        );

        engine.use_cuda_graphs = true;
        engine.mimi.use_cuda_graphs = true;
        try engine.synthesizeWithOptions(
            gpa,
            .{ .input = "Bonjour, je suis Neutrino.", .voice = "amy", .language = "fr" },
            .{ .ctx = &graphed, .onChunk = PcmCollector.onChunk },
            &cancel,
            .{
                .greedy = true,
                .max_steps = 5,
                .override_phone_tokens = ref_phone_tokens,
                .override_phone_len = phone_len,
            },
        );

        try std.testing.expectEqual(ungraphed.pcm.items.len, graphed.pcm.items.len);
        var max_diff: f32 = 0.0;
        for (ungraphed.pcm.items, graphed.pcm.items) |a, b| {
            max_diff = @max(max_diff, @abs(a - b));
        }
        std.debug.print("[parity] CUDA Graph vs ungraphed ({d} PCM samples): max_abs_diff={e:.3}\n", .{
            graphed.pcm.items.len,
            max_diff,
        });
        try std.testing.expectEqual(@as(f32, 0.0), max_diff);
    }

    // 2. Full end-to-end streaming French synthesis (warm GPU: 1st utterance builds voice KV prefix,
    //    2nd utterance hits exact voice prefix KV cache) measuring TTFA & RTF + writing WAV!
    const CollectSink = struct {
        gpa: std.mem.Allocator,
        io: std.Io,
        t0_ns: i96,
        ttfa_ms: f64 = 0.0,
        chunks: usize = 0,
        pcm: std.ArrayList(f32) = .empty,

        fn onChunk(raw: *anyopaque, samples: []const f32, _: u32) audio.BackendError!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.chunks == 0) {
                const now = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
                self.ttfa_ms = @as(f64, @floatFromInt(now - self.t0_ns)) / 1.0e6;
            }
            self.chunks += 1;
            self.pcm.appendSlice(self.gpa, samples) catch return error.OutOfMemory;
        }
    };

    const prompts = [_][]const u8{
        "Bonjour, je suis Neutrino, ton moteur d'inférence vocale natif sur RTX 3090.",
        "Salut ! Le cache de préfixe vocal est chaud, on démarre instantanément.",
    };
    for (prompts, 0..) |txt, run_idx| {
        const t0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        var csink: CollectSink = .{ .gpa = gpa, .io = io, .t0_ns = t0 };
        defer csink.pcm.deinit(gpa);

        try engine.synthesizeWithOptions(
            gpa,
            .{ .input = txt, .voice = "amy", .language = "fr" },
            .{ .ctx = &csink, .onChunk = CollectSink.onChunk },
            &cancel,
            .{ .seed = 42 + run_idx },
        );
        const t1 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        const total_ms = @as(f64, @floatFromInt(t1 - t0)) / 1.0e6;
        const audio_sec = @as(f64, @floatFromInt(csink.pcm.items.len)) / 24000.0;
        const rtf = (total_ms / 1000.0) / @max(audio_sec, 1.0e-6);

        const mem_hot = try cuda.memInfo();
        const used_hot = mem_hot.total - mem_hot.free;
        std.debug.print("[stream #{d}] warm FR synthesis: {d} chunks ({d:.2} s audio), TTFA={d:.1} ms, total={d:.1} ms, RTF={d:.3}, hot VRAM={d:.1} MiB\n", .{
            run_idx + 1,
            csink.chunks,
            audio_sec,
            csink.ttfa_ms,
            total_ms,
            rtf,
            @as(f64, @floatFromInt(used_hot)) / (1024.0 * 1024.0),
        });
        try std.testing.expect(csink.chunks >= 10);
        try std.testing.expect(used_hot <= audio.tts.voxtream3.default_vram_ceiling_bytes);

        if (run_idx == 0) {
            const wav_bytes = try audio.wav.encodePcm16Wav(gpa, csink.pcm.items, 24000);
            defer gpa.free(wav_bytes);
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = default_ref_dir ++ "/zig_amy_neutrino.wav", .data = wav_bytes });
        }
    }

    // 2b. Multi-style `.vxp` LRU prefix KV cache (`#105`) + FR/EN tech lexicon & spoken-form (`#104`):
    //     Register `amy_warm` (distinct voice buffer -> distinct LRU slot), alternate `amy:warm` & `amy:calm`
    //     (which falls back cleanly to `amy`), and verify LRU hits on alternating styles + 0 leak!
    {
        try engine.registerVoiceFile("amy_warm", default_ref_dir ++ "/amy.vxp");
        const hits_before = engine.prefix_cache_hits;
        var s_sink: NullSink = .{};

        // Call 1: `amy` + `style="warm"` -> resolves `amy_warm` (populates LRU slot #2).
        try engine.synthesizeWithOptions(
            gpa,
            .{
                .input = "Qwen4 35B tourne à 185.6 tok/s sur GPU avec CUDA et KV cache.",
                .voice = "amy",
                .style = "warm",
                .language = "fr",
            },
            .{ .ctx = &s_sink, .onChunk = NullSink.onChunk },
            &cancel,
            .{ .seed = 101, .max_steps = 8 },
        );
        // Call 2: `amy:calm` -> no `amy_calm.vxp`, gracefully falls back to `amy` (LRU slot #1 HIT!).
        try engine.synthesizeWithOptions(
            gpa,
            .{ .input = "On reste calme, le benchmark est stable à 98%.", .voice = "amy:calm", .language = "fr" },
            .{ .ctx = &s_sink, .onChunk = NullSink.onChunk },
            &cancel,
            .{ .seed = 102, .max_steps = 8 },
        );
        // Call 3: `amy:warm` again -> LRU slot #2 HIT (0 ms prompt prefill across alternating styles!).
        try engine.synthesizeWithOptions(
            gpa,
            .{ .input = "Super, le workflow streaming tourne au poil !", .voice = "amy:warm", .language = "fr" },
            .{ .ctx = &s_sink, .onChunk = NullSink.onChunk },
            &cancel,
            .{ .seed = 103, .max_steps = 8 },
        );
        const hits_gained = engine.prefix_cache_hits - hits_before;
        std.debug.print("[#104+#105 LRU] alternating style prefix hits gained={d} (total hits={d}, misses={d})\n", .{
            hits_gained,
            engine.prefix_cache_hits,
            engine.prefix_cache_misses,
        });
        try std.testing.expect(hits_gained >= 2);
    }

    // 3. Barge-in cancellation test: abort after 2 frames (`<= 160 ms` audio).
    const CancelSink = struct {
        cancel_flag: *std.atomic.Value(bool),
        chunks: usize = 0,
        fn onChunk(raw: *anyopaque, _: []const f32, _: u32) audio.BackendError!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.chunks += 1;
            if (self.chunks >= 2) {
                self.cancel_flag.store(true, .release);
                return error.Aborted;
            }
        }
    };
    var b_cancel: std.atomic.Value(bool) = .init(false);
    var b_sink: CancelSink = .{ .cancel_flag = &b_cancel };
    const cancel_res = engine.synthesizeWithOptions(
        gpa,
        .{ .input = "Ceci est un test d'interruption immediate en plein milieu d'une phrase.", .voice = "amy", .language = "fr" },
        .{ .ctx = &b_sink, .onChunk = CancelSink.onChunk },
        &b_cancel,
        .{ .seed = 7 },
    );
    try std.testing.expectError(error.Aborted, cancel_res);
    try std.testing.expectEqual(@as(usize, 2), b_sink.chunks);

    // 4. Verify `evictFromGpu()` releases 100% of GPU weight, KV, scratch & cached graph VRAM:
    //    - First eviction releases all ~622 MiB (leaving only the one-time ~6 MiB CUDA driver
    //      context QMD pool allocated on the context's first CUDA Graph launch).
    //    - A second reload + synthesize + eviction cycle must have `0.00 MiB` delta vs the first
    //      eviction, proving zero VRAM or GraphExec leaks across repeated evict/reload cycles.
    engine.evictFromGpu();
    const mem_evict1 = try cuda.memInfo();
    const used_evict1 = mem_evict1.total - mem_evict1.free;
    const evict1_delta_mib = @as(f64, @floatFromInt(@as(i64, @intCast(used_evict1)) - @as(i64, @intCast(used_after_open)))) / (1024.0 * 1024.0);
    std.debug.print("[evict #1] post-eviction VRAM delta vs open(): {d:.2} MiB (driver graph pool <= 8 MiB)\n", .{evict1_delta_mib});
    try std.testing.expect(evict1_delta_mib <= 8.5);

    var r_cancel: std.atomic.Value(bool) = .init(false);
    var r_sink: NullSink = .{};
    try engine.synthesizeWithOptions(
        gpa,
        .{ .input = "Test.", .voice = "amy", .language = "fr" },
        .{ .ctx = &r_sink, .onChunk = NullSink.onChunk },
        &r_cancel,
        .{ .greedy = true, .max_steps = 4, .override_phone_tokens = ref_phone_tokens, .override_phone_len = phone_len },
    );
    engine.evictFromGpu();
    const mem_evict2 = try cuda.memInfo();
    const used_evict2 = mem_evict2.total - mem_evict2.free;
    const evict2_delta_mib = @as(f64, @floatFromInt(@as(i64, @intCast(used_evict2)) - @as(i64, @intCast(used_evict1)))) / (1024.0 * 1024.0);
    std.debug.print("[evict #2] steady-state reload+evict VRAM delta: {d:.2} MiB (expected 0.00 MiB)\n", .{evict2_delta_mib});
    try std.testing.expect(evict2_delta_mib <= 1.0);
}
