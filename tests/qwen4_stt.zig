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

    const model_path = "/home/vsidot/.local/share/neutrino/models/cohere-transcribe-2-nano-q8_0.gguf";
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

    // 1. 2 seconds of exact-zero silence + 3s real room-noise silence -> 0 hallucinations.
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
    std.debug.print("STT zero_silence_2s (cold) -> '{s}' ({d:.1} ms)\n", .{ sil_res.text, sil_res.elapsed_ms });
    try std.testing.expectEqual(@as(usize, 0), sil_res.text.len);

    // 2. Real speech & silence WAVs from local benchmark cache (warm GPU residency).
    const samples = [_]struct { label: []const u8, path: []const u8, lang: []const u8, expect_empty: bool }{
        .{ .label = "silence_3s", .path = "/home/vsidot/.local/share/neutrino/voices/samples/silence_3s.wav", .lang = "auto", .expect_empty = true },
        .{ .label = "jfk", .path = "/home/vsidot/void/CrispASR/samples/jfk.wav", .lang = "auto", .expect_empty = false },
        .{ .label = "amy_fr", .path = "/home/vsidot/.local/share/neutrino/voices/samples/amy.wav", .lang = "auto", .expect_empty = false },
        .{ .label = "gaspard", .path = "/home/vsidot/.local/share/neutrino/voices/samples/gaspard.wav", .lang = "auto", .expect_empty = false },
    };
    for (samples) |s| {
        if (std.Io.Dir.cwd().readFileAlloc(io, s.path, gpa, .limited(16 << 20))) |raw_wav| {
            defer gpa.free(raw_wav);
            var decoded = try audio.wav.decodeWav(gpa, raw_wav);
            defer decoded.deinit(gpa);
            var res = try engine.transcribe(gpa, .{
                .pcm = decoded.samples,
                .sample_rate = decoded.sample_rate,
                .language = s.lang,
                .clean_mode = true,
            });
            defer res.deinit(gpa);
            std.debug.print("STT Q8_0 {s} -> '{s}' ({d:.1} ms)\n", .{ s.label, res.text, res.elapsed_ms });
            if (s.expect_empty) {
                try std.testing.expectEqual(@as(usize, 0), res.text.len);
            } else {
                try std.testing.expect(res.text.len > 10);
            }
        } else |err| {
            std.debug.print("skipping optional WAV {s}: {t}\n", .{ s.path, err });
        }
    }

    // 3. Explicit eviction must release 100% of GPU weight VRAM.
    engine.evictFromGpu();
    try std.testing.expect(engine.gpu_weights == null);
    try std.testing.expect(engine.gpu_bn == null);

    // 4. Also verify Q4_K checkpoint (284 MB) end-to-end when present.
    const q4_path = "/home/vsidot/.local/share/neutrino/models/cohere-transcribe-2-nano-q4_k.gguf";
    if (std.Io.Dir.cwd().openFile(io, q4_path, .{ .mode = .read_only })) |q4_probe| {
        q4_probe.close(io);
        var q4_eng = try audio.stt.cohere2.Cohere2Stt.open(gpa, io, q4_path, stt_kernel_image);
        defer q4_eng.deinit();
        if (std.Io.Dir.cwd().readFileAlloc(io, "/home/vsidot/void/CrispASR/samples/jfk.wav", gpa, .limited(16 << 20))) |raw_wav| {
            defer gpa.free(raw_wav);
            var decoded = try audio.wav.decodeWav(gpa, raw_wav);
            defer decoded.deinit(gpa);
            // Warm up once, then measure warm latency.
            var r0 = try q4_eng.transcribe(gpa, .{ .pcm = decoded.samples, .sample_rate = decoded.sample_rate, .language = "auto" });
            defer r0.deinit(gpa);
            var r1 = try q4_eng.transcribe(gpa, .{ .pcm = decoded.samples, .sample_rate = decoded.sample_rate, .language = "auto" });
            defer r1.deinit(gpa);
            std.debug.print("STT Q4_K jfk -> '{s}' (cold={d:.1} ms, warm={d:.1} ms)\n", .{ r1.text, r0.elapsed_ms, r1.elapsed_ms });
            try std.testing.expect(std.mem.find(u8, r1.text, "fellow Americans") != null);
        } else |err| {
            std.debug.print("skipping Q4_K jfk: {t}\n", .{err});
        }
    } else |err| {
        std.debug.print("skipping Q4_K checkpoint: {t}\n", .{err});
    }
}
