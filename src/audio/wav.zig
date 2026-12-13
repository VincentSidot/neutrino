//! Pure-Zig WAV (RIFF PCM16 / IEEE float32) codec and linear resampler (`#72`).
//!
//! Shared by `#73` (16 kHz mono STT input) and `#74` (24 kHz mono TTS output)
//! with zero C library or GPU dependencies.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Errors returned by WAV decoding and encoding helpers.
pub const Error = error{
    InvalidWav,
    UnsupportedFormat,
    Truncated,
    OutOfMemory,
};

/// Decoded mono floating-point audio buffer (`[-1.0, 1.0]`).
pub const MonoAudio = struct {
    sample_rate: u32,
    samples: []f32,

    /// Releases the sample buffer allocated by `decodeWav` or `resampleLinear`.
    pub fn deinit(self: *MonoAudio, gpa: Allocator) void {
        gpa.free(self.samples);
        self.* = undefined;
    }
};

/// Decodes a RIFF WAV buffer (16-bit signed PCM or 32-bit IEEE float, mono or
/// multi-channel averaged to mono) into `MonoAudio`.
pub fn decodeWav(gpa: Allocator, bytes: []const u8) Error!MonoAudio {
    if (bytes.len < 44) return error.InvalidWav;
    if (!std.mem.eql(u8, bytes[0..4], "RIFF") or !std.mem.eql(u8, bytes[8..12], "WAVE")) {
        return error.InvalidWav;
    }

    var audio_fmt: u16 = 0;
    var channels: u16 = 0;
    var sample_rate: u32 = 0;
    var bits_per_sample: u16 = 0;
    var have_fmt = false;
    var data_slice: ?[]const u8 = null;

    var pos: usize = 12;
    while (pos + 8 <= bytes.len) {
        const chunk_id = bytes[pos .. pos + 4];
        const chunk_size = std.mem.readInt(u32, bytes[pos + 4 ..][0..4], .little);
        pos += 8;
        if (pos + chunk_size > bytes.len) return error.Truncated;
        const payload = bytes[pos .. pos + chunk_size];

        if (std.mem.eql(u8, chunk_id, "fmt ")) {
            if (payload.len < 16) return error.InvalidWav;
            audio_fmt = std.mem.readInt(u16, payload[0..2], .little);
            channels = std.mem.readInt(u16, payload[2..4], .little);
            sample_rate = std.mem.readInt(u32, payload[4..8], .little);
            bits_per_sample = std.mem.readInt(u16, payload[14..16], .little);
            have_fmt = true;
        } else if (std.mem.eql(u8, chunk_id, "data")) {
            data_slice = payload;
        }

        // RIFF chunks are padded to an even byte boundary.
        pos += chunk_size + (chunk_size & 1);
    }

    if (!have_fmt or channels == 0 or sample_rate == 0) return error.InvalidWav;
    const raw = data_slice orelse return error.InvalidWav;

    const is_pcm16 = (audio_fmt == 1 and bits_per_sample == 16);
    const is_f32 = (audio_fmt == 3 and bits_per_sample == 32);
    if (!is_pcm16 and !is_f32) return error.UnsupportedFormat;

    const bytes_per_sample: usize = bits_per_sample / 8;
    const frame_bytes: usize = bytes_per_sample * @as(usize, channels);
    if (frame_bytes == 0) return error.InvalidWav;
    const n_frames = raw.len / frame_bytes;

    const out = try gpa.alloc(f32, n_frames);
    errdefer gpa.free(out);
    const inv_ch: f32 = 1.0 / @as(f32, @floatFromInt(channels));

    for (0..n_frames) |fi| {
        var acc: f32 = 0.0;
        const frame_off = fi * frame_bytes;
        for (0..channels) |ch| {
            const off = frame_off + ch * bytes_per_sample;
            const s: f32 = if (is_pcm16)
                @as(f32, @floatFromInt(std.mem.readInt(i16, raw[off..][0..2], .little))) / 32768.0
            else
                @bitCast(std.mem.readInt(u32, raw[off..][0..4], .little));
            acc += s;
        }
        out[fi] = acc * inv_ch;
    }

    return .{
        .sample_rate = sample_rate,
        .samples = out,
    };
}

/// Encodes mono floating-point samples (`[-1.0, 1.0]`) as a 16-bit signed PCM RIFF WAV.
pub fn encodePcm16Wav(gpa: Allocator, samples: []const f32, sample_rate: u32) Allocator.Error![]u8 {
    const data_bytes: u32 = @intCast(samples.len * 2);
    const total_bytes: usize = 44 + data_bytes;
    const out = try gpa.alloc(u8, total_bytes);

    @memcpy(out[0..4], "RIFF");
    std.mem.writeInt(u32, out[4..8], 36 + data_bytes, .little);
    @memcpy(out[8..12], "WAVE");
    @memcpy(out[12..16], "fmt ");
    std.mem.writeInt(u32, out[16..20], 16, .little); // PCM fmt chunk size
    std.mem.writeInt(u16, out[20..22], 1, .little); // PCM integer
    std.mem.writeInt(u16, out[22..24], 1, .little); // mono
    std.mem.writeInt(u32, out[24..28], sample_rate, .little);
    std.mem.writeInt(u32, out[28..32], sample_rate * 2, .little); // byte rate
    std.mem.writeInt(u16, out[32..34], 2, .little); // block align
    std.mem.writeInt(u16, out[34..36], 16, .little); // bits per sample
    @memcpy(out[36..40], "data");
    std.mem.writeInt(u32, out[40..44], data_bytes, .little);

    for (samples, 0..) |s, i| {
        const clamped = std.math.clamp(s, -1.0, 1.0);
        const scaled: i32 = @intFromFloat(@round(clamped * 32767.0));
        const pcm: i16 = @intCast(std.math.clamp(scaled, -32768, 32767));
        std.mem.writeInt(i16, out[44 + i * 2 ..][0..2], pcm, .little);
    }
    return out;
}

/// Resamples mono float audio from `src_sr` to `dst_sr` using linear interpolation.
pub fn resampleLinear(gpa: Allocator, samples: []const f32, src_sr: u32, dst_sr: u32) Allocator.Error!MonoAudio {
    if (samples.len == 0 or src_sr == dst_sr) {
        return .{
            .sample_rate = dst_sr,
            .samples = try gpa.dupe(f32, samples),
        };
    }
    const out_len: usize = @max(1, @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(samples.len)) * @as(f64, @floatFromInt(dst_sr)) / @as(f64, @floatFromInt(src_sr))))));
    const out = try gpa.alloc(f32, out_len);
    const ratio: f64 = @as(f64, @floatFromInt(src_sr)) / @as(f64, @floatFromInt(dst_sr));
    for (0..out_len) |i| {
        const pos = @as(f64, @floatFromInt(i)) * ratio;
        const idx0: usize = @min(@as(usize, @intFromFloat(@floor(pos))), samples.len - 1);
        const idx1: usize = @min(idx0 + 1, samples.len - 1);
        const frac: f32 = @floatCast(pos - @floor(pos));
        out[i] = samples[idx0] * (1.0 - frac) + samples[idx1] * frac;
    }
    return .{
        .sample_rate = dst_sr,
        .samples = out,
    };
}

test "encodePcm16Wav and decodeWav round-trip mono PCM16 accurately" {
    const gpa = std.testing.allocator;
    const src = [_]f32{ 0.0, 0.5, -0.5, 1.0, -1.0, 0.25 };
    const wav = try encodePcm16Wav(gpa, &src, 16_000);
    defer gpa.free(wav);

    var dec = try decodeWav(gpa, wav);
    defer dec.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 16_000), dec.sample_rate);
    try std.testing.expectEqual(src.len, dec.samples.len);
    for (src, dec.samples) |want, got| {
        try std.testing.expectApproxEqAbs(want, got, 1.0e-3);
    }
}

test "resampleLinear converts 24 kHz to 16 kHz with expected frame count" {
    const gpa = std.testing.allocator;
    var src: [240]f32 = undefined;
    for (&src, 0..) |*s, i| s.* = @as(f32, @floatFromInt(i)) / 240.0;
    var res = try resampleLinear(gpa, &src, 24_000, 16_000);
    defer res.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 16_000), res.sample_rate);
    try std.testing.expectEqual(@as(usize, 160), res.samples.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), res.samples[0], 1.0e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), res.samples[80], 1.0e-2);
}
