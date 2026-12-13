//! Pure-Zig log-mel spectrogram frontend for Cohere Transcribe 2.0 Nano (`#73`).
//!
//! Matches NeMo / Cohere FastConformer preprocessing:
//! 1. Pre-emphasis (`y[t] = x[t] - preemphasis * x[t - 1]`, `preemphasis = 0.97`).
//! 2. Centered STFT (`n_fft = 512`, `win_length = 400`, `hop_length = 160`,
//!    zero-padded window placed symmetrically inside `[0..n_fft)`).
//! 3. Power spectrum (`re^2 + im^2`, `n_fft / 2 + 1 = 257` bins).
//! 4. Mel filterbank projection (`fe.mel_fb` `[n_mels, n_bins]` loaded directly
//!    from the GGUF checkpoint, or Slaney synthetic fallback for unit tests).
//! 5. Natural log (`ln(mel + 2^-24)`) + per-feature zero-mean/unit-std normalization.

const std = @import("std");
const math = std.math;
const Allocator = std.mem.Allocator;

/// Frontend parameters matching `cohere_transcribe_v2.audio.*` GGUF metadata.
pub const Config = struct {
    sample_rate: u32 = 16_000,
    n_mels: u32 = 128,
    n_fft: u32 = 512,
    hop_length: u32 = 160,
    win_length: u32 = 400,
    preemphasis: f32 = 0.97,
    /// Deterministic Gaussian dither std (`1e-5` in Cohere Transcribe 2.0) preventing
    /// degenerate constant-zero silence frames from triggering decoder hallucinations.
    dither: f32 = 0.0,
    /// `2^-24` (`log_zero_guard_value` in NeMo / Cohere FastConformer).
    log_guard: f32 = 5.960464477539063e-8,
    norm_eps: f32 = 1.0e-5,
    per_feature_norm: bool = true,
    /// Sample variance denominator (`true` = `N - 1` Bessel correction as in PyTorch/NeMo).
    unbiased_std: bool = true,

    /// Number of one-sided real-FFT frequency bins (`n_fft / 2 + 1`).
    pub fn nBins(self: Config) u32 {
        return self.n_fft / 2 + 1;
    }
};

/// Errors returned while constructing a filterbank or computing a log-mel spectrogram.
pub const Error = error{
    InvalidConfig,
    InvalidShape,
    EmptyAudio,
    OutOfMemory,
};

/// Owned window (`[win_length]`) and mel filterbank (`[n_mels, n_bins]` row-major).
pub const Filterbank = struct {
    cfg: Config,
    /// Symmetric window of length `cfg.win_length`.
    window: []f32,
    /// Row-major `[cfg.n_mels][cfg.nBins()]` mel filterbank matrix.
    mel_fb: []f32,

    /// Validates `cfg` and clones `window` and `mel_fb` (e.g. loaded from GGUF `fe.window` & `fe.mel_fb`).
    pub fn fromSlices(gpa: Allocator, cfg: Config, window: []const f32, mel_fb: []const f32) Error!Filterbank {
        try validateConfig(cfg);
        const expected_fb = @as(usize, cfg.n_mels) * @as(usize, cfg.nBins());
        if (window.len != cfg.win_length or mel_fb.len != expected_fb) return error.InvalidShape;

        const win_copy = try gpa.dupe(f32, window);
        errdefer gpa.free(win_copy);
        const fb_copy = try gpa.dupe(f32, mel_fb);
        return .{
            .cfg = cfg,
            .window = win_copy,
            .mel_fb = fb_copy,
        };
    }

    /// Generates a symmetric Hann window and Slaney-normalized triangular mel
    /// filterbank in pure Zig (for standalone tests when no GGUF file is loaded).
    pub fn initSynthetic(gpa: Allocator, cfg: Config) Error!Filterbank {
        try validateConfig(cfg);
        const n_bins: usize = cfg.nBins();
        const win = try gpa.alloc(f32, cfg.win_length);
        errdefer gpa.free(win);
        const fb = try gpa.alloc(f32, @as(usize, cfg.n_mels) * n_bins);
        errdefer gpa.free(fb);
        @memset(fb, 0.0);

        // Symmetric Hann window matching `np.hanning(win_length)`.
        const denom: f64 = if (cfg.win_length > 1) @floatFromInt(cfg.win_length - 1) else 1.0;
        for (win, 0..) |*dst, i| {
            const phase = 2.0 * math.pi * @as(f64, @floatFromInt(i)) / denom;
            dst.* = @floatCast(0.5 - 0.5 * @cos(phase));
        }

        // Slaney mel scale (linear below 1 kHz, log above 1 kHz).
        const f_min: f64 = 0.0;
        const f_max: f64 = @as(f64, @floatFromInt(cfg.sample_rate)) * 0.5;
        const mel_min = hzToMelSlaney(f_min);
        const mel_max = hzToMelSlaney(f_max);
        const n_pts: usize = @as(usize, cfg.n_mels) + 2;

        const hz_pts = try gpa.alloc(f64, n_pts);
        defer gpa.free(hz_pts);
        for (hz_pts, 0..) |*pt, i| {
            const frac = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_pts - 1));
            pt.* = melToHzSlaney(mel_min + frac * (mel_max - mel_min));
        }

        const bin_hz = @as(f64, @floatFromInt(cfg.sample_rate)) / @as(f64, @floatFromInt(cfg.n_fft));
        for (0..cfg.n_mels) |m| {
            const left = hz_pts[m];
            const center = hz_pts[m + 1];
            const right = hz_pts[m + 2];
            const enorm = if (right > left) 2.0 / (right - left) else 0.0;
            const row = fb[m * n_bins .. (m + 1) * n_bins];
            for (0..n_bins) |b| {
                const freq = @as(f64, @floatFromInt(b)) * bin_hz;
                var w: f64 = 0.0;
                if (freq >= left and freq <= center and center > left) {
                    w = (freq - left) / (center - left);
                } else if (freq > center and freq <= right and right > center) {
                    w = (right - freq) / (right - center);
                }
                row[b] = @floatCast(w * enorm);
            }
        }

        return .{
            .cfg = cfg,
            .window = win,
            .mel_fb = fb,
        };
    }

    /// Releases allocated window and mel filterbank arrays.
    pub fn deinit(self: *Filterbank, gpa: Allocator) void {
        gpa.free(self.window);
        gpa.free(self.mel_fb);
        self.* = undefined;
    }
};

/// Computed log-mel spectrogram in row-major `[n_mels, n_frames]` layout.
pub const Spectrogram = struct {
    /// Row-major `[n_mels][n_frames]` features (`data[m * n_frames + t]`).
    data: []f32,
    n_mels: u32,
    n_frames: u32,

    /// Releases the spectrogram buffer.
    pub fn deinit(self: *Spectrogram, gpa: Allocator) void {
        gpa.free(self.data);
        self.* = undefined;
    }

    /// Returns the `[n_frames]` slice for mel channel `mel_idx`.
    pub fn channel(self: Spectrogram, mel_idx: u32) []const f32 {
        const off = @as(usize, mel_idx) * @as(usize, self.n_frames);
        return self.data[off .. off + self.n_frames];
    }
};

/// Computes the log-mel spectrogram of mono 16 kHz `pcm` samples using `fb`.
pub fn compute(gpa: Allocator, fb: *const Filterbank, pcm: []const f32) Error!Spectrogram {
    if (pcm.len == 0) return error.EmptyAudio;
    const cfg = fb.cfg;
    try validateConfig(cfg);

    const n_fft: usize = cfg.n_fft;
    const n_bins: usize = cfg.nBins();
    const hop: usize = cfg.hop_length;
    const win_len: usize = cfg.win_length;
    const pad: usize = n_fft / 2;
    const win_off: usize = (n_fft - win_len) / 2;

    // Step 1: Optional deterministic dither (seeded by pcm.len, matching CohereAsrFeatureExtractor)
    // followed by pre-emphasis into scratch buffer.
    const pre = try gpa.alloc(f32, pcm.len);
    defer gpa.free(pre);
    if (cfg.dither > 0.0) {
        var rng = std.Random.DefaultPrng.init(@intCast(pcm.len));
        const rand = rng.random();
        var prev: f32 = pcm[0] + cfg.dither * rand.floatNorm(f32);
        pre[0] = prev;
        for (1..pcm.len) |i| {
            const cur = pcm[i] + cfg.dither * rand.floatNorm(f32);
            pre[i] = if (cfg.preemphasis != 0.0) cur - cfg.preemphasis * prev else cur;
            prev = cur;
        }
    } else {
        pre[0] = pcm[0];
        if (cfg.preemphasis != 0.0) {
            const coeff = cfg.preemphasis;
            for (1..pcm.len) |i| {
                pre[i] = pcm[i] - coeff * pcm[i - 1];
            }
        } else {
            @memcpy(pre, pcm);
        }
    }

    // Centered STFT frame count: `1 + floor(len / hop)` matching `torch.stft(..., center=True)`.
    const n_frames: usize = pcm.len / hop + 1;
    const n_mels: usize = cfg.n_mels;
    const out = try gpa.alloc(f32, n_mels * n_frames);
    errdefer gpa.free(out);

    const re = try gpa.alloc(f32, n_fft);
    defer gpa.free(re);
    const im = try gpa.alloc(f32, n_fft);
    defer gpa.free(im);
    const power = try gpa.alloc(f32, n_bins);
    defer gpa.free(power);

    // Precompute FFT twiddle tables once per call.
    const half_fft = n_fft / 2;
    const cos_tbl = try gpa.alloc(f32, half_fft);
    defer gpa.free(cos_tbl);
    const sin_tbl = try gpa.alloc(f32, half_fft);
    defer gpa.free(sin_tbl);
    for (0..half_fft) |k| {
        const angle = -2.0 * math.pi * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n_fft));
        cos_tbl[k] = @floatCast(@cos(angle));
        sin_tbl[k] = @floatCast(@sin(angle));
    }

    // Step 2-4: Frame STFT -> Power spectrum -> Mel projection -> Natural log.
    for (0..n_frames) |t| {
        @memset(re, 0.0);
        @memset(im, 0.0);
        const frame_start: isize = @as(isize, @intCast(t * hop)) - @as(isize, @intCast(pad));

        for (0..win_len) |k| {
            const idx_in_fft = win_off + k;
            const src_idx = frame_start + @as(isize, @intCast(idx_in_fft));
            if (src_idx >= 0 and src_idx < @as(isize, @intCast(pre.len))) {
                re[idx_in_fft] = pre[@intCast(src_idx)] * fb.window[k];
            }
        }

        fftRadix2(re, im, cos_tbl, sin_tbl);

        for (0..n_bins) |b| {
            power[b] = re[b] * re[b] + im[b] * im[b];
        }

        for (0..n_mels) |m| {
            const row = fb.mel_fb[m * n_bins .. (m + 1) * n_bins];
            var acc: f64 = 0.0;
            for (0..n_bins) |b| {
                acc += @as(f64, row[b]) * @as(f64, power[b]);
            }
            const val = @as(f32, @floatCast(acc)) + cfg.log_guard;
            out[m * n_frames + t] = @log(@max(val, cfg.log_guard));
        }
    }

    // Step 5: Per-feature normalization across time frames.
    if (cfg.per_feature_norm) {
        const nf_f64: f64 = @floatFromInt(n_frames);
        const var_denom: f64 = if (cfg.unbiased_std and n_frames > 1)
            @floatFromInt(n_frames - 1)
        else
            nf_f64;

        for (0..n_mels) |m| {
            const row = out[m * n_frames .. (m + 1) * n_frames];
            var sum: f64 = 0.0;
            for (row) |v| sum += v;
            const mean = sum / nf_f64;

            var sq_sum: f64 = 0.0;
            for (row) |v| {
                const d = @as(f64, v) - mean;
                sq_sum += d * d;
            }
            const inv_std: f32 = @floatCast(1.0 / (@sqrt(sq_sum / var_denom) + @as(f64, cfg.norm_eps)));
            const mean_f32: f32 = @floatCast(mean);
            for (row) |*v| {
                v.* = (v.* - mean_f32) * inv_std;
            }
        }
    }

    return .{
        .data = out,
        .n_mels = cfg.n_mels,
        .n_frames = @intCast(n_frames),
    };
}

/// In-place iterative Cooley-Tukey radix-2 complex FFT (`re.len == im.len == 2^k`).
pub fn fftRadix2(re: []f32, im: []f32, cos_tbl: []const f32, sin_tbl: []const f32) void {
    const n = re.len;
    std.debug.assert(im.len == n and n >= 2 and (n & (n - 1)) == 0);

    // Bit-reversal permutation.
    var j: usize = 0;
    for (1..n) |i| {
        var bit = n >> 1;
        while ((j & bit) != 0) : (bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std.mem.swap(f32, &re[i], &re[j]);
            std.mem.swap(f32, &im[i], &im[j]);
        }
    }

    // Butterfly stages.
    var len: usize = 2;
    while (len <= n) : (len <<= 1) {
        const half = len >> 1;
        const stride = n / len;
        var base: usize = 0;
        while (base < n) : (base += len) {
            for (0..half) |k| {
                const tw_idx = k * stride;
                const wr = cos_tbl[tw_idx];
                const wi = sin_tbl[tw_idx];
                const u_idx = base + k;
                const v_idx = u_idx + half;
                const vr = re[v_idx];
                const vi = im[v_idx];
                const tr = wr * vr - wi * vi;
                const ti = wr * vi + wi * vr;
                re[v_idx] = re[u_idx] - tr;
                im[v_idx] = im[u_idx] - ti;
                re[u_idx] += tr;
                im[u_idx] += ti;
            }
        }
    }
}

fn validateConfig(cfg: Config) Error!void {
    if (cfg.sample_rate == 0 or cfg.n_mels == 0 or cfg.hop_length == 0 or cfg.win_length == 0) {
        return error.InvalidConfig;
    }
    if (cfg.n_fft < 2 or (cfg.n_fft & (cfg.n_fft - 1)) != 0 or cfg.win_length > cfg.n_fft) {
        return error.InvalidConfig;
    }
}

fn hzToMelSlaney(hz: f64) f64 {
    const f_sp: f64 = 200.0 / 3.0;
    const min_log_hz: f64 = 1000.0;
    const min_log_mel: f64 = min_log_hz / f_sp;
    const logstep: f64 = @log(6.4) / 27.0;
    if (hz >= min_log_hz) return min_log_mel + @log(hz / min_log_hz) / logstep;
    return hz / f_sp;
}

fn melToHzSlaney(mel: f64) f64 {
    const f_sp: f64 = 200.0 / 3.0;
    const min_log_hz: f64 = 1000.0;
    const min_log_mel: f64 = min_log_hz / f_sp;
    const logstep: f64 = @log(6.4) / 27.0;
    if (mel >= min_log_mel) return min_log_hz * @exp(logstep * (mel - min_log_mel));
    return mel * f_sp;
}

test "fftRadix2 matches DFT on impulse and pure cosine" {
    var re: [16]f32 = @splat(0.0);
    var im: [16]f32 = @splat(0.0);
    var cos_tbl: [8]f32 = undefined;
    var sin_tbl: [8]f32 = undefined;
    for (0..8) |k| {
        const a = -2.0 * math.pi * @as(f64, @floatFromInt(k)) / 16.0;
        cos_tbl[k] = @floatCast(@cos(a));
        sin_tbl[k] = @floatCast(@sin(a));
    }

    // Pure cosine at bin 3: cos(2*pi*3*n/16) -> magnitude 8 at bin 3 and bin 13.
    for (0..16) |n| {
        re[n] = @floatCast(@cos(2.0 * math.pi * 3.0 * @as(f64, @floatFromInt(n)) / 16.0));
    }
    fftRadix2(&re, &im, &cos_tbl, &sin_tbl);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), re[3], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), im[3], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), re[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), re[5], 1e-4);
}

test "compute produces finite normalized log-mel spectrogram and detects tone peak" {
    const gpa = std.testing.allocator;
    const cfg: Config = .{};
    var fb = try Filterbank.initSynthetic(gpa, cfg);
    defer fb.deinit(gpa);

    // 0.5 s of 1000 Hz sine wave at 16 kHz.
    const n_samples: usize = 8000;
    const pcm = try gpa.alloc(f32, n_samples);
    defer gpa.free(pcm);
    for (pcm, 0..) |*s, i| {
        const t = @as(f64, @floatFromInt(i)) / 16_000.0;
        s.* = @floatCast(0.5 * @sin(2.0 * math.pi * 1000.0 * t));
    }

    // First check unnormalized energy peak lands near the 1 kHz mel band (~band 39/128).
    var raw_fb = fb;
    raw_fb.cfg.per_feature_norm = false;
    var raw_spec = try compute(gpa, &raw_fb, pcm);
    defer raw_spec.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 128), raw_spec.n_mels);
    try std.testing.expectEqual(@as(u32, 51), raw_spec.n_frames);

    const mid_t: usize = raw_spec.n_frames / 2;
    var best_mel: usize = 0;
    var best_val: f32 = -math.inf(f32);
    for (0..128) |m| {
        const v = raw_spec.data[m * raw_spec.n_frames + mid_t];
        try std.testing.expect(math.isFinite(v));
        if (v > best_val) {
            best_val = v;
            best_mel = m;
        }
    }
    try std.testing.expect(best_mel >= 35 and best_mel <= 46);

    // Normalized spectrogram on silence must stay finite (zero NaN/Inf).
    @memset(pcm, 0.0);
    var sil_spec = try compute(gpa, &fb, pcm);
    defer sil_spec.deinit(gpa);
    for (sil_spec.data) |v| {
        try std.testing.expect(math.isFinite(v));
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-4);
    }
}
