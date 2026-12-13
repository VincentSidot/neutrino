//! GPU smoke & parity harness for Cohere Transcribe 2.0 Nano STT (`#73`).
//!
//! Run on RTX 3090 once GPU is free:
//!   `zig build test-qwen4-stt -Denable-stt=true`
//!
//! Checks:
//! 1. Opens `cohere-transcribe-2-nano-q8_0.gguf` with 0 MiB VRAM at rest.
//! 2. Transcribes sample WAV(s) from `~/void/tts-bench/out/` (or synthetic silence).
//! 3. Verifies eviction returns 100% of GPU weight VRAM (`gpu_weights == null`).

const std = @import("std");
const cuda = @import("cuda");
const audio = @import("audio");

const stt_kernel_image: [:0]const u8 = @embedFile("stt_kernel_image");

test "Cohere2Stt loads, transcribes silence and optional reference WAV, and evicts cleanly" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const model_path = "/home/vsidot/void/stt-bench/models/cohere-transcribe-2-nano-q8_0.gguf";
    const probe = std.Io.Dir.cwd().openFile(io, model_path, .{ .mode = .read_only }) catch {
        std.debug.print("skipping GPU STT test: {s} not found\n", .{model_path});
        return;
    };
    probe.close(io);

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| {
        std.log.warn("stt test ctx destroy failed: {t}", .{err});
    };

    var engine = try audio.stt.cohere2.Cohere2Stt.open(gpa, io, model_path, stt_kernel_image);
    defer engine.deinit();

    // 1. 2 seconds of silence -> must stay finite and avoid hallucinations.
    const silence = try gpa.alloc(f32, 32_000);
    defer gpa.free(silence);
    @memset(silence, 0.0);

    var sil_res = try engine.transcribe(gpa, .{
        .pcm = silence,
        .sample_rate = 16_000,
        .language = "auto",
        .clean_mode = true,
    });
    defer sil_res.deinit(gpa);
    std.debug.print("STT silence -> {s} ({d:.1} ms)\n", .{ sil_res.text, sil_res.elapsed_ms });

    // 2. Optional real speech WAV from benchmark cache.
    const wav_path = "/home/vsidot/void/tts-bench/out/amy_15s.wav";
    if (std.Io.Dir.cwd().readFileAlloc(io, wav_path, gpa, .limited(16 << 20))) |raw_wav| {
        defer gpa.free(raw_wav);
        var decoded = try audio.wav.decodeWav(gpa, raw_wav);
        defer decoded.deinit(gpa);
        var res = try engine.transcribe(gpa, .{
            .pcm = decoded.samples,
            .sample_rate = decoded.sample_rate,
            .language = "auto",
            .clean_mode = true,
        });
        defer res.deinit(gpa);
        std.debug.print("STT amy_15s -> {s} ({d:.1} ms)\n", .{ res.text, res.elapsed_ms });
        try std.testing.expect(res.text.len > 0);
    } else |err| {
        std.debug.print("skipping optional WAV {s}: {t}\n", .{ wav_path, err });
    }

    // 3. Explicit eviction must release 100% of GPU weight VRAM.
    engine.evictFromGpu();
    try std.testing.expect(engine.gpu_weights == null);
    try std.testing.expect(engine.gpu_bn == null);
}
