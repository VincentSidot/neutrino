//! Exact Whisper 128-mel spectrogram frontend for `Qwen-Audio-3.1-Jev-Tiny` (`#87`).
//!
//! Matches `FunASR WhisperFrontend` bit-for-bit:
//! 1. `n_fft = 400`, `hop_length = 160`, `n_mels = 128`, periodic Hann window (`torch.hann_window(400)`).
//! 2. Reflect-padded centered STFT (`pad = 200`), dropping the final frame (`n_frames = n_samples / 160`).
//! 3. Power spectrum `|X|^2` projected through the checkpoint's exact `mel_128.npy` (`[128, 201]`)
//!    extracted from the GGUF's embedded `mel_filters.npz`.
//! 4. `v = log10(max(mel, 1e-10))`, dynamic-range clamp `max(v, global_max - 8.0)`, `(v + 4.0) / 4.0`.

const std = @import("std");
const math = std.math;
const Allocator = std.mem.Allocator;

/// Whisper frontend FFT size (`25 ms` at `16 kHz`).
pub const n_fft: usize = 400;
/// Whisper frontend hop length (`10 ms` at `16 kHz`).
pub const hop_length: usize = 160;
/// One-sided real-FFT frequency bins (`n_fft / 2 + 1`).
pub const n_bins: usize = n_fft / 2 + 1;
/// Number of Whisper mel filterbank bins.
pub const n_mels: usize = 128;

/// Errors returned by `WhisperMel`.
pub const Error = error{
    InvalidNpz,
    EmptyAudio,
    OutOfMemory,
};

/// Precomputed Whisper 128-mel filterbank, periodic Hann window, and `400 = 16 × 25` FFT twiddles.
pub const WhisperMel = struct {
    mel_fb: [n_mels * n_bins]f32,
    window: [n_fft]f32,
    // Mixed-radix `400 = 16 * 25` Cooley-Tukey precomputed twiddle tables (f64 -> f32 precision).
    cos25: [25 * 25]f32,
    sin25: [25 * 25]f32,
    cos16: [16 * 16]f32,
    sin16: [16 * 16]f32,
    tw_cos: [16 * 25]f32,
    tw_sin: [16 * 25]f32,

    /// Parse `mel_128.npy` directly out of a raw `mel_filters.npz` ZIP buffer and precompute tables.
    pub fn fromNpzBytes(gpa: Allocator, npz_bytes: []const u8) Error!WhisperMel {
        const npy_bytes = try extractZipEntry(gpa, npz_bytes, "mel_128.npy");
        defer gpa.free(npy_bytes);

        if (npy_bytes.len < 10 or !std.mem.eql(u8, npy_bytes[0..6], "\x93NUMPY")) return error.InvalidNpz;
        const major = npy_bytes[6];
        const hdr_len: usize = if (major == 1)
            std.mem.readInt(u16, npy_bytes[8..10], .little)
        else if (major == 2 or major == 3)
            @intCast(std.mem.readInt(u32, npy_bytes[8..12], .little))
        else
            return error.InvalidNpz;
        const data_start: usize = (if (major == 1) @as(usize, 10) else 12) + hdr_len;
        const expected_bytes: usize = n_mels * n_bins * @sizeOf(f32);
        if (npy_bytes.len < data_start + expected_bytes) return error.InvalidNpz;

        var self: WhisperMel = undefined;
        @memcpy(std.mem.sliceAsBytes(&self.mel_fb), npy_bytes[data_start..][0..expected_bytes]);

        // Periodic Hann window matching `torch.hann_window(400)`.
        for (0..n_fft) |i| {
            const ang = 2.0 * math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_fft));
            self.window[i] = @floatCast(0.5 * (1.0 - @cos(ang)));
        }
        // Precompute `400 = 16 × 25` DFT twiddles: n = 16*n1 + n0 (n1 in 0..25, n0 in 0..16),
        // k = 25*k0 + k1 (k0 in 0..16, k1 in 0..25).
        for (0..25) |k1| {
            for (0..25) |n1| {
                const a = -2.0 * math.pi * @as(f64, @floatFromInt(k1 * n1)) / 25.0;
                self.cos25[k1 * 25 + n1] = @floatCast(@cos(a));
                self.sin25[k1 * 25 + n1] = @floatCast(@sin(a));
            }
        }
        for (0..16) |k0| {
            for (0..16) |n0| {
                const a = -2.0 * math.pi * @as(f64, @floatFromInt(k0 * n0)) / 16.0;
                self.cos16[k0 * 16 + n0] = @floatCast(@cos(a));
                self.sin16[k0 * 16 + n0] = @floatCast(@sin(a));
            }
        }
        for (0..16) |n0| {
            for (0..25) |k1| {
                const a = -2.0 * math.pi * @as(f64, @floatFromInt(n0 * k1)) / 400.0;
                self.tw_cos[n0 * 25 + k1] = @floatCast(@cos(a));
                self.tw_sin[n0 * 25 + k1] = @floatCast(@sin(a));
            }
        }
        return self;
    }

    /// Compute Whisper 128-mel features `[n_frames, 128]` row-major `f32` from `16 kHz` mono PCM `[-1, 1]`.
    pub fn compute(self: *const WhisperMel, gpa: Allocator, samples: []const f32) Error!struct {
        features: []f32,
        n_frames: u32,
    } {
        if (samples.len == 0) return error.EmptyAudio;
        // Pad tiny inputs to >= 320 samples (matching `bench_turn_interrupt.py` / WhisperFrontend minimum).
        var padded_buf: ?[]f32 = null;
        defer if (padded_buf) |b| gpa.free(b);
        const wav: []const f32 = if (samples.len < 320) blk: {
            const b = try gpa.alloc(f32, 320);
            @memset(b, 0.0);
            @memcpy(b[0..samples.len], samples);
            padded_buf = b;
            break :blk b;
        } else samples;

        const n_frames: usize = wav.len / hop_length;
        if (n_frames == 0) return error.EmptyAudio;

        const out = try gpa.alloc(f32, n_frames * n_mels);
        errdefer gpa.free(out);

        const pad: isize = n_fft / 2; // 200
        const wav_len_i: isize = @intCast(wav.len);
        var frame: [n_fft]f32 = undefined;
        var power: [n_bins]f32 = undefined;
        var global_max: f32 = -1e30;

        for (0..n_frames) |fi| {
            const center: isize = @intCast(fi * hop_length);
            for (0..n_fft) |i| {
                const pos: isize = center - pad + @as(isize, @intCast(i));
                const idx = reflectIndex(pos, wav_len_i);
                frame[i] = wav[idx] * self.window[i];
            }
            self.fft400Power(&frame, &power);

            const dst = out[fi * n_mels ..][0..n_mels];
            for (0..n_mels) |m| {
                const fb_row = self.mel_fb[m * n_bins ..][0..n_bins];
                var acc: f32 = 0.0;
                for (0..n_bins) |b| {
                    acc = @mulAdd(f32, fb_row[b], power[b], acc);
                }
                const lv: f32 = @log10(@max(acc, 1.0e-10));
                dst[m] = lv;
                if (lv > global_max) global_max = lv;
            }
        }

        const floor_v = global_max - 8.0;
        for (out) |*v| {
            v.* = (@max(v.*, floor_v) + 4.0) * 0.25;
        }
        return .{ .features = out, .n_frames = @intCast(n_frames) };
    }

    fn fft400Power(self: *const WhisperMel, x: *const [n_fft]f32, power: *[n_bins]f32) void {
        // Stage 1: 16 independent 25-point real DFTs -> `t_re/t_im[n0][k1]`
        var t_re: [16 * 25]f32 = undefined;
        var t_im: [16 * 25]f32 = undefined;
        for (0..16) |n0| {
            for (0..25) |k1| {
                var re: f32 = 0.0;
                var im: f32 = 0.0;
                const c_row = self.cos25[k1 * 25 ..][0..25];
                const s_row = self.sin25[k1 * 25 ..][0..25];
                for (0..25) |n1| {
                    const v = x[16 * n1 + n0];
                    re = @mulAdd(f32, v, c_row[n1], re);
                    im = @mulAdd(f32, v, s_row[n1], im);
                }
                // Multiply by twiddle W_400^{n0 * k1}
                const twc = self.tw_cos[n0 * 25 + k1];
                const tws = self.tw_sin[n0 * 25 + k1];
                t_re[n0 * 25 + k1] = re * twc - im * tws;
                t_im[n0 * 25 + k1] = re * tws + im * twc;
            }
        }

        // Stage 2: 25 independent 16-point complex DFTs -> only bins k = 25*k0 + k1 <= 200!
        for (0..25) |k1| {
            for (0..9) |k0| { // max k = 25*8 + 0 = 200
                const k = 25 * k0 + k1;
                if (k >= n_bins) break;
                var re: f32 = 0.0;
                var im: f32 = 0.0;
                const c_row = self.cos16[k0 * 16 ..][0..16];
                const s_row = self.sin16[k0 * 16 ..][0..16];
                for (0..16) |n0| {
                    const a = t_re[n0 * 25 + k1];
                    const b = t_im[n0 * 25 + k1];
                    const wc = c_row[n0];
                    const ws = s_row[n0];
                    re += a * wc - b * ws;
                    im += a * ws + b * wc;
                }
                power[k] = re * re + im * im;
            }
        }
    }
};

fn reflectIndex(pos: isize, len: isize) usize {
    if (len <= 1) return 0;
    var p = pos;
    while (p < 0 or p >= len) {
        if (p < 0) p = -p;
        if (p >= len) p = 2 * (len - 1) - p;
    }
    return @intCast(p);
}

/// Minimal ZIP local-file-header extractor (stored + raw DEFLATE) for `mel_filters.npz`.
fn extractZipEntry(gpa: Allocator, zip: []const u8, target_name: []const u8) Error![]u8 {
    var pos: usize = 0;
    while (pos + 30 <= zip.len) {
        if (std.mem.readInt(u32, zip[pos..][0..4], .little) != 0x04034b50) break;
        const method = std.mem.readInt(u16, zip[pos + 8 ..][0..2], .little);
        const comp_size: usize = std.mem.readInt(u32, zip[pos + 18 ..][0..4], .little);
        const uncomp_size: usize = std.mem.readInt(u32, zip[pos + 22 ..][0..4], .little);
        const name_len: usize = std.mem.readInt(u16, zip[pos + 26 ..][0..2], .little);
        const extra_len: usize = std.mem.readInt(u16, zip[pos + 28 ..][0..2], .little);
        const name_start = pos + 30;
        const data_start = name_start + name_len + extra_len;
        if (data_start + comp_size > zip.len) return error.InvalidNpz;
        const name = zip[name_start..][0..name_len];
        const comp = zip[data_start..][0..comp_size];

        if (std.mem.eql(u8, name, target_name)) {
            if (method == 0) {
                return try gpa.dupe(u8, comp);
            } else if (method == 8) {
                var in_reader = std.Io.Reader.fixed(comp);
                const window = try gpa.alloc(u8, std.compress.flate.max_window_len);
                defer gpa.free(window);
                var decomp = std.compress.flate.Decompress.init(&in_reader, .raw, window);
                const raw = decomp.reader.allocRemaining(gpa, .limited(uncomp_size + 64)) catch return error.InvalidNpz;
                return raw;
            }
            return error.InvalidNpz;
        }
        pos = data_start + comp_size;
    }
    return error.InvalidNpz;
}
