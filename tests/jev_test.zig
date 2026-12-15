//! GPU parity & latency validation harness for `Qwen-Audio-3.1-Jev-Tiny` (`#87`).
//!
//! Validates stage-by-stage against `/home/vsidot/void/audio-jev-bench/` ONNX references:
//! 1. Whisper 128-mel spectrogram (`mood_mel.npy`, cos > 0.9999)
//! 2. 5L Qwen3 Audio Encoder + Adaptor (`mood_acoustic.npy`, cos > 0.99)
//! 3. Full 24L Qwen3.5-0.8B (18 DeltaNet + 6 GQA) + Decision Heads on Mood, EOU, Barge-in
//! 4. Warm GPU latency (`ms`) and `evict()` -> `0 MiB` VRAM leak.

const std = @import("std");
const cuda = @import("cuda");
const audio = @import("audio");
const serve = @import("serve");

const kernel_image: [:0]const u8 = @embedFile("jev_kernel_image");
const gguf_path = "/home/vsidot/.local/share/neutrino/models/qwen-audio-3.1-jev-tiny-q8_0.gguf";
const ref_dir = "zig-out/ref_jev";

test "Qwen-Audio-3.1-Jev-Tiny matches ONNX references on mel, encoder, Mood, EOU, and Barge-in" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.warn("ctx destroy failed: {t}", .{err});

    const vram_base = try vramUsedMib();

    var eng = try audio.jev.engine.JevEngine.open(gpa, io, gguf_path, kernel_image);
    defer eng.deinit();
    const vram_open = try vramUsedMib();
    std.debug.print("[Jev open] weights={d:.1} MiB | vram_at_rest_delta={d:.2} MiB\n", .{
        @as(f64, @floatFromInt(eng.weights_bytes)) / (1024.0 * 1024.0),
        vram_open - vram_base,
    });
    if (vram_open - vram_base > 4.0) return error.VramNotZeroAtRest;

    // Load 16 kHz mono WAV fixtures
    var wav_mood = try loadWavPcm(gpa, io, ref_dir ++ "/mood.wav");
    defer wav_mood.deinit(gpa);
    var wav_eou = try loadWavPcm(gpa, io, ref_dir ++ "/eou.wav");
    defer wav_eou.deinit(gpa);

    // 1. Validate Whisper 128-mel spectrogram
    const mel_ref = try loadNpyF32(gpa, io, ref_dir ++ "/mood_mel.npy");
    defer gpa.free(mel_ref);
    const mel_got = try eng.mel.compute(gpa, wav_mood.pcm);
    defer gpa.free(mel_got.features);
    const mel_cos = cosineSim(mel_got.features, mel_ref);
    const mel_mae = maxAbsErr(mel_got.features, mel_ref);
    std.debug.print("[Jev mel] frames={d} cos={d:.6} max_abs_err={d:.6}\n", .{ mel_got.n_frames, mel_cos, mel_mae });
    if (mel_got.features.len != mel_ref.len or mel_cos < 0.9999) return error.MelParityFailed;

    // 2. Validate Audio Encoder + Adaptor (`[14, 1024]`)
    const ac_ref = try loadNpyF32(gpa, io, ref_dir ++ "/mood_acoustic.npy");
    defer gpa.free(ac_ref);
    const ac_got = try eng.encodeAudioOnly(gpa, wav_mood.pcm);
    defer gpa.free(ac_got);
    const ac_cos = cosineSim(ac_got, ac_ref);
    std.debug.print("[Jev audio_enc+adaptor] len={d} cos={d:.6}\n", .{ ac_got.len, ac_cos });
    if (ac_got.len != ac_ref.len or ac_cos < 0.99) return error.AudioEncoderParityFailed;

    // 3. Validate Mood (7-class FR Choice, warm + cold)
    const choice_ref = try loadNpyF32(gpa, io, ref_dir ++ "/mood_choice.npy");
    defer gpa.free(choice_ref);
    var mood_res = try eng.decidePreset(gpa, .mood, wav_mood.pcm, wav_mood.sample_rate);
    defer mood_res.deinit(gpa);
    const mood_cos = cosineSim(mood_res.choice_logits[0..7], choice_ref[0..7]);
    std.debug.print("[Jev Mood FR] pred={s} (coarse={s}) conf={d:.4} logits_cos={d:.6} total={d:.2}ms (mel={d:.2}ms gpu={d:.2}ms)\n", .{
        audio.jev.engine.mood_criteria[mood_res.top_index],
        audio.jev.engine.coarseMoodLabel(audio.jev.engine.mood_criteria[mood_res.top_index]),
        mood_res.probability,
        mood_cos,
        mood_res.elapsed_ms,
        mood_res.mel_ms,
        mood_res.gpu_ms,
    });
    if (mood_cos < 0.98 or !std.mem.eql(u8, audio.jev.engine.mood_criteria[mood_res.top_index], "neutral")) {
        return error.MoodParityFailed;
    }

    // 4. Validate EOU (FR Noul, 13.04s clip -> 188 tokens)
    const eou_ref = try loadNpyF32(gpa, io, ref_dir ++ "/eou_noul.npy");
    defer gpa.free(eou_ref);
    var eou_res = try eng.decidePreset(gpa, .eou, wav_eou.pcm, wav_eou.sample_rate);
    defer eou_res.deinit(gpa);
    std.debug.print("[Jev EOU FR] noul_logit={d:.4} (ref={d:.4}) p={d:.6} total={d:.2}ms (mel={d:.2}ms gpu={d:.2}ms)\n", .{
        eou_res.noul_logit,
        eou_ref[0],
        eou_res.probability,
        eou_res.elapsed_ms,
        eou_res.mel_ms,
        eou_res.gpu_ms,
    });
    if (@abs(eou_res.noul_logit - eou_ref[0]) > 1.0) return error.EouParityFailed;

    // 5. Validate Barge-in vs Backchannel (affirmative Noul)
    const bi_ref = try loadNpyF32(gpa, io, ref_dir ++ "/barge_in_noul.npy");
    defer gpa.free(bi_ref);
    var bi_res = try eng.decidePreset(gpa, .barge_in, wav_mood.pcm, wav_mood.sample_rate);
    defer bi_res.deinit(gpa);
    std.debug.print("[Jev Barge-in] noul_logit={d:.4} (ref={d:.4}) p_backchannel={d:.4} total={d:.2}ms (mel={d:.2}ms gpu={d:.2}ms)\n", .{
        bi_res.noul_logit,
        bi_ref[0],
        bi_res.probability,
        bi_res.elapsed_ms,
        bi_res.mel_ms,
        bi_res.gpu_ms,
    });
    if (@abs(bi_res.noul_logit - bi_ref[0]) > 1.0) return error.BargeInParityFailed;

    // 6. Measure warm steady-state latency (5 consecutive mood calls on 2.24s audio)
    var best_ms: f64 = 1e9;
    var best_gpu_ms: f64 = 1e9;
    for (0..5) |_| {
        var r = try eng.decidePreset(gpa, .mood, wav_mood.pcm, wav_mood.sample_rate);
        defer r.deinit(gpa);
        if (r.elapsed_ms < best_ms) best_ms = r.elapsed_ms;
        if (r.gpu_ms < best_gpu_ms) best_gpu_ms = r.gpu_ms;
    }
    const vram_warm = try vramUsedMib();
    eng.evict();
    const vram_evicted = try vramUsedMib();
    std.debug.print("[Jev perf+VRAM] warm_best={d:.2}ms (gpu={d:.2}ms) | warm_vram=+{d:.1} MiB | post_evict_delta={d:.2} MiB\n", .{
        best_ms,
        best_gpu_ms,
        vram_warm - vram_base,
        vram_evicted - vram_base,
    });
    if (vram_evicted - vram_base > 4.0) return error.VramLeakAfterEvict;

    // 7. Real RTX 3090 `VramArbiter v2` + `DmaWorker` (`copy_stream`) async preload benchmark (`#88` Lot 3.4):
    //    Evict Jev (0 MiB VRAM, pinned host mirror warm), trigger `"voice"` workflow `audio.tts` done ->
    //    background `copy_stream` preloads Jev (~680 MiB) asynchronously -> measure `decidePreset` latency!
    {
        var arb = serve.vram_arbiter.VramArbiter.init(io, 22_000);
        arb.setMemInfoHook(serve.vram_arbiter.VramArbiter.defaultCudaMemInfoHook());
        var worker = serve.vram_dma_worker.DmaWorker.init(io);
        try worker.start(&arb, ctx);
        defer worker.stop();

        eng.keep_warm_in_vram = true;
        eng.residency_hook = arb.asResourceHook(.audio_decide);
        arb.registerResource(.audio_jev, .{
            .initial_state = .pinned_host,
            .pinned_bytes = eng.weights_bytes,
            .typical_vram_bytes = eng.weights_bytes,
            .idle_ttl_ms = 60_000,
            .reload_cost_ms = 55.0,
            .evict_ctx = &eng,
            .evictFn = audio.jev.engine.JevEngine.evictCallback,
            .preloadAsyncFn = audio.jev.engine.JevEngine.preloadCallback,
        });
        try std.testing.expect(arb.applyWorkflowPreset("voice", true));

        // 7a. Baseline: synchronous cold reload from pinned host RAM on first decidePreset.
        const t_sync0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        var r_sync = try eng.decidePreset(gpa, .mood, wav_mood.pcm, wav_mood.sample_rate);
        const sync_ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t_sync0)) / 1e6;
        r_sync.deinit(gpa);
        try std.testing.expect(arb.evictResource(.audio_jev));

        // 7b. Async `copy_stream` preload triggered by `audio.tts` done (returns < 1 ms immediately!).
        const t_trig0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        arb.onStageEvent(.audio_tts, .done, 1.0, 10_000);
        const trigger_us = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t_trig0)) / 1e3;

        // Wait for background `copy_stream` DMA to finish (representing overlapped TTS/LLM tail).
        worker.drain();
        const t_async0 = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        var r_async = try eng.decidePreset(gpa, .mood, wav_mood.pcm, wav_mood.sample_rate);
        const async_ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).toNanoseconds() - t_async0)) / 1e6;
        r_async.deinit(gpa);

        const st = arb.statusSnapshot();
        std.debug.print("[#88 DmaWorker 3090] sync_reload+decide={d:.2}ms | async_trigger={d:.1}us | post_preload_decide={d:.2}ms | prefetch_hits={d} | jobs={d}\n", .{
            sync_ms,
            trigger_us,
            async_ms,
            st.prefetch_hits,
            worker.jobs_completed.load(.acquire),
        });
        try std.testing.expectEqual(@as(u64, 1), st.prefetch_hits);
        try std.testing.expect(async_ms < sync_ms * 0.5);

        eng.residency_hook = null;
        eng.evict();
        const vram_end = try vramUsedMib();
        if (vram_end - vram_base > 4.0) return error.VramLeakAfterDmaWorker;
    }
}

const WavBuf = struct {
    pcm: []f32,
    sample_rate: u32,
    fn deinit(self: *WavBuf, gpa: std.mem.Allocator) void {
        gpa.free(self.pcm);
    }
};

fn loadWavPcm(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !WavBuf {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const st = try f.stat(io);
    const raw = try gpa.alloc(u8, @intCast(st.size));
    defer gpa.free(raw);
    _ = try f.readPositionalAll(io, raw, 0);
    const dec = try audio.wav.decodeWav(gpa, raw);
    return .{ .pcm = dec.samples, .sample_rate = dec.sample_rate };
}

fn loadNpyF32(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const st = try f.stat(io);
    const raw = try gpa.alloc(u8, @intCast(st.size));
    defer gpa.free(raw);
    _ = try f.readPositionalAll(io, raw, 0);
    if (raw.len < 10 or !std.mem.eql(u8, raw[0..6], "\x93NUMPY")) return error.InvalidNpy;
    const hdr_len: usize = std.mem.readInt(u16, raw[8..10], .little);
    const data = raw[10 + hdr_len ..];
    const out = try gpa.alloc(f32, data.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), data);
    return out;
}

fn cosineSim(a: []const f32, b: []const f32) f64 {
    const n = @min(a.len, b.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (0..n) |i| {
        const x: f64 = a[i];
        const y: f64 = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
}

fn maxAbsErr(a: []const f32, b: []const f32) f32 {
    const n = @min(a.len, b.len);
    var m: f32 = 0;
    for (0..n) |i| {
        const d = @abs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

fn vramUsedMib() !f64 {
    const info = try cuda.memInfo();
    return @as(f64, @floatFromInt(info.total - info.free)) / (1024.0 * 1024.0);
}
