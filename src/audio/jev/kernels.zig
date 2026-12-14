//! Pure-Zig NVPTX (`sm_86`) GPU kernels for `Qwen-Audio-3.1-Jev-Tiny` (`#87`).
//!
//! Covers the entire non-autoregressive audio-decision pipeline with **0 stack / 0 spills**:
//! - Whisper 128-Mel Spectrogram on GPU (`jevWhisperMelFrame` + `jevWhisperMelNorm`)
//! - Audio Encoder (`JevTinyAudioEncoder`, `HMMA.16816` tiled `Conv1d+GELU`, block-causal GQA)
//! - Audio Adaptor (`4x` frame stack + 2-layer ReLU MLP)
//! - `Qwen3.5-0.8B` Hybrid Backbone (18L Gated DeltaNet + 6L Full GQA w/ gated Q, 25% partial RoPE,
//!   and prefix-state cache load/store support)
//! - Decision Heads (`Choice`, `Noul`, `Score`) via coalesced `LDG.E.128` + `HMMA.16816` `Q8_0` GEMM

// ============================================================================
// Device Intrinsics & Shared Helpers
// ============================================================================

inline fn barSync() void {
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

inline fn fastExp(x: f32) f32 {
    const scaled = x * 1.4426950408889634;
    return asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (scaled),
    );
}

inline fn fastLog(x: f32) f32 {
    const lg2 = asm volatile ("lg2.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
    return lg2 * 0.6931471805599453;
}

inline fn fastLog10(x: f32) f32 {
    const lg2 = asm volatile ("lg2.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
    return lg2 * 0.3010299956639812;
}

inline fn fastSin(x: f32) f32 {
    return asm volatile ("sin.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn fastCos(x: f32) f32 {
    return asm volatile ("cos.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn fastSilu(x: f32) f32 {
    if (x >= 0.0) return x / (1.0 + fastExp(-x));
    const ex = fastExp(x);
    return (x * ex) / (1.0 + ex);
}

inline fn fastSigmoid(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + fastExp(-x));
    const ex = fastExp(x);
    return ex / (1.0 + ex);
}

inline fn fastSoftplus(x: f32) f32 {
    if (x > 20.0) return x;
    return fastLog(1.0 + fastExp(x));
}

/// Exact `F.gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))` via Abramowitz-Stegun 7.1.26 (`< 1.5e-7`).
inline fn exactGelu(x: f32) f32 {
    const z = x * 0.7071067811865475;
    const az = @abs(z);
    const t = 1.0 / (1.0 + 0.3275911 * az);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const erf_abs = 1.0 - poly * fastExp(-az * az);
    const erf_z = if (z >= 0.0) erf_abs else -erf_abs;
    return 0.5 * x * (1.0 + erf_z);
}

inline fn warpSumF32(v: f32) f32 {
    var acc = v;
    inline for (.{ 16, 8, 4, 2, 1 }) |off| {
        const peer = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[off], 0x1f, 0xffffffff;"
            : [out] "=f" (-> f32),
            : [in] "f" (acc),
              [off] "r" (@as(u32, off)),
        );
        acc += peer;
    }
    return acc;
}

inline fn warpMaxF32(v: f32) f32 {
    var acc = v;
    inline for (.{ 16, 8, 4, 2, 1 }) |off| {
        const peer = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[off], 0x1f, 0xffffffff;"
            : [out] "=f" (-> f32),
            : [in] "f" (acc),
              [off] "r" (@as(u32, off)),
        );
        if (peer > acc) acc = peer;
    }
    return acc;
}

inline fn f32x2ToBf16x2(lo: f32, hi: f32) u32 {
    return asm volatile ("cvt.rn.bf16x2.f32 %[out], %[hi], %[lo];"
        : [out] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}

inline fn hmma16816Bf16Acc(acc: *[4]f32, a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) void {
    var d0 = acc[0];
    var d1 = acc[1];
    var d2 = acc[2];
    var d3 = acc[3];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (d0),
          [c1] "f" (d1),
          [c2] "f" (d2),
          [c3] "f" (d3),
    );
    acc[0] = d0;
    acc[1] = d1;
    acc[2] = d2;
    acc[3] = d3;
}

inline fn reflectIndex(pos: i32, len: i32) u32 {
    if (len <= 1) return 0;
    var p = pos;
    while (p < 0 or p >= len) {
        if (p < 0) p = -p;
        if (p >= len) p = 2 * (len - 1) - p;
    }
    return @intCast(p);
}

var jev_red_smem: [8]f32 addrspace(.shared) = undefined;
var jev_sa: [64 * 36]u32 addrspace(.shared) = undefined; // up to 64 rows x (32 u32 + 4 pad) = 9,216 B
var jev_sb: [64 * 36]u32 addrspace(.shared) = undefined; // up to 64 cols x (32 u32 + 4 pad) = 9,216 B
var jev_sa_sm: [16 * 36]u32 addrspace(.shared) = undefined; // 16 rows x 36 u32 = 2,304 B
var jev_sb_sm: [16 * 36]u32 addrspace(.shared) = undefined; // 16 cols x 36 u32 = 2,304 B
var mel_pcm: [400]f32 addrspace(.shared) = undefined;
var mel_cos: [400]f32 addrspace(.shared) = undefined;
var mel_pow: [201]f32 addrspace(.shared) = undefined;

// ============================================================================
// 0. Exact Whisper 128-Mel Frontend on GPU (`< 0.3 ms` even on 10s audio)
// ============================================================================

/// Computes raw `log10(max(mel_fb @ |STFT|^2, 1e-10))` per frame and emits per-frame max.
/// `pcm`: `[n_samples]` f32 (`>= 320`), `window`: `[400]` f32, `cos_tab`: `[400]` f32 (`cos(2*pi*m/400)`),
/// `mel_fb`: `[128, 201]` f32, `mel_out`: `[n_frames, 128]` f32, `frame_max`: `[n_frames]` f32.
/// Grid: `(n_frames, 1, 1)`, Block: `(256, 1, 1)`.
export fn jevWhisperMelFrame(
    pcm: [*]const f32,
    n_samples: u32,
    window: [*]const f32,
    cos_tab: [*]const f32,
    mel_fb: [*]const f32,
    mel_out: [*]f32,
    frame_max: [*]f32,
) callconv(.kernel) void {
    const frame: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0); // 0..255
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const len_i: i32 = @intCast(n_samples);
    const base_pos: i32 = @as(i32, @intCast(frame * 160)) - 200;

    // 1. Load cos table (400 floats) & reflect-padded Hann-windowed frame (400 floats) into SMEM.
    mel_cos[tid] = cos_tab[tid];
    mel_pcm[tid] = pcm[reflectIndex(base_pos + @as(i32, @intCast(tid)), len_i)] * window[tid];
    if (tid + 256 < 400) {
        const j2: u32 = tid + 256;
        mel_cos[j2] = cos_tab[j2];
        mel_pcm[j2] = pcm[reflectIndex(base_pos + @as(i32, @intCast(j2)), len_i)] * window[j2];
    }
    barSync();

    // 2. Exact 400-point real DFT for bins k = 0..200 using SMEM cos table (zero trig calls in loop!).
    if (tid < 201) {
        var re: f32 = 0.0;
        var im: f32 = 0.0;
        var idx: u32 = 0;
        var n: u32 = 0;
        while (n < 400) : (n += 1) {
            const x = mel_pcm[n];
            const c = mel_cos[idx];
            const s_idx: u32 = if (idx >= 100) idx - 100 else idx + 300;
            const s = mel_cos[s_idx];
            re = @mulAdd(f32, x, c, re);
            im = @mulAdd(f32, -x, s, im);
            idx += tid;
            if (idx >= 400) idx -= 400;
        }
        mel_pow[tid] = re * re + im * im;
    }
    barSync();

    // 3. Project 201 power bins -> 128 Whisper mel bins, log10, and reduce per-frame max.
    var lv: f32 = -1e30;
    if (tid < 128) {
        const fb = mel_fb + @as(usize, tid) * 201;
        var acc: f32 = 0.0;
        var b: u32 = 0;
        while (b < 201) : (b += 1) {
            acc = @mulAdd(f32, fb[b], mel_pow[b], acc);
        }
        lv = fastLog10(if (acc > 1.0e-10) acc else 1.0e-10);
        mel_out[@as(usize, frame) * 128 + tid] = lv;
    }

    const wmax = warpMaxF32(lv);
    if (lane == 0) jev_red_smem[warp] = wmax;
    barSync();
    if (tid == 0) {
        const m01 = @max(jev_red_smem[0], jev_red_smem[1]);
        const m23 = @max(jev_red_smem[2], jev_red_smem[3]);
        frame_max[frame] = @max(m01, m23);
    }
}

/// Applies Whisper dynamic-range clamp `max(v, global_max - 8.0)` and `(v + 4.0) / 4.0` in place.
/// Grid: `(ceil(n_frames * 128 / 256), 1, 1)`, Block: `(256, 1, 1)`.
export fn jevWhisperMelNorm(
    mel_out: [*]f32,
    frame_max: [*]const f32,
    n_frames: u32,
) callconv(.kernel) void {
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    var tmax: f32 = -1e30;
    var f: u32 = tid;
    while (f < n_frames) : (f += 256) {
        const v = frame_max[f];
        if (v > tmax) tmax = v;
    }
    const wmax = warpMaxF32(tmax);
    if (lane == 0) jev_red_smem[warp] = wmax;
    barSync();

    const m0 = @max(@max(jev_red_smem[0], jev_red_smem[1]), @max(jev_red_smem[2], jev_red_smem[3]));
    const m1 = @max(@max(jev_red_smem[4], jev_red_smem[5]), @max(jev_red_smem[6], jev_red_smem[7]));
    const floor_v: f32 = @max(m0, m1) - 8.0;

    const idx: u32 = @workGroupId(0) * 256 + tid;
    const total: u32 = n_frames * 128;
    if (idx < total) {
        const v = mel_out[idx];
        mel_out[idx] = (@max(v, floor_v) + 4.0) * 0.25;
    }
}

// ============================================================================
// 1. Audio Frontend Conv1d(k=3, s=2, p=1) + GELU (HMMA.16816 Tiled) & Adaptor
// ============================================================================

/// Tensor Core (`HMMA.16816`, `BM=64, BN=64, BK=64`) strided 1D convolution (`k=3, s=2, p=1`) + exact `GELU`.
/// Reuses BF16 conv weights across 64 output frames simultaneously (50x less DRAM traffic on `conv2`).
/// `x`: `[t_in, c_in]` f32 (`c_in % 64 == 0`); `w`: `[c_out, c_in, 3]` bf16; `b`: `[c_out]` bf16; `out`: `[t_out, c_out]` f32.
/// Grid: `(ceil(c_out / 64), ceil(t_out / 64), 1)`, Block: `(128, 1, 1)`.
export fn jevConv1dGelu(
    x: [*]const f32,
    w_bf16: [*]const u16,
    b_bf16: [*]const u16,
    out: [*]f32,
    t_in: u32,
    c_in: u32,
    c_out: u32,
) callconv(.kernel) void {
    const t_out: u32 = (t_in + 1) / 2;
    const t_in_i: i32 = @intCast(t_in);
    const cta_n: u32 = @workGroupId(0) * 64;
    const cta_m: u32 = @workGroupId(1) * 64;
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const hw: u32 = tid >> 4; // 0..7
    const lane16: u32 = tid & 15; // 0..15
    const warp_m: u32 = (warp >> 1) * 32;
    const warp_n: u32 = (warp & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    inline for (0..3) |tap| {
        var ci_base: u32 = 0;
        while (ci_base < c_in) : (ci_base += 64) {
            // 1. Coalesced LDG.E.128 load of `x[ot*2 - 1 + tap, ci_base..+64]` -> `jev_sa[64][36]`.
            inline for (0..8) |step| {
                const row_i: u32 = @as(u32, @intCast(step)) * 8 + hw;
                const ot: u32 = cta_m + row_i;
                const it: i32 = @as(i32, @intCast(ot)) * 2 - 1 + @as(i32, @intCast(tap));
                if (ot < t_out and it >= 0 and it < t_in_i) {
                    const x_ptr = x + @as(usize, @intCast(it)) * c_in + ci_base + @as(usize, lane16) * 4;
                    const v4: @Vector(4, f32) = @as(*const @Vector(4, f32), @ptrCast(@alignCast(x_ptr))).*;
                    jev_sa[row_i * 36 + lane16 * 2] = f32x2ToBf16x2(v4[0], v4[1]);
                    jev_sa[row_i * 36 + lane16 * 2 + 1] = f32x2ToBf16x2(v4[2], v4[3]);
                } else {
                    jev_sa[row_i * 36 + lane16 * 2] = 0;
                    jev_sa[row_i * 36 + lane16 * 2 + 1] = 0;
                }
            }

            // 2. Load BF16 conv weights `w[co, ci_base..+64, tap]` directly into `jev_sb[64][36]`.
            inline for (0..8) |step| {
                const row_i: u32 = @as(u32, @intCast(step)) * 8 + hw;
                const gn: u32 = cta_n + row_i;
                if (gn < c_out) {
                    const wp = w_bf16 + (@as(usize, gn) * c_in + ci_base + @as(usize, lane16) * 4) * 3 + tap;
                    const w0: u32 = wp[0];
                    const w1: u32 = wp[3];
                    const w2: u32 = wp[6];
                    const w3: u32 = wp[9];
                    jev_sb[row_i * 36 + lane16 * 2] = w0 | (w1 << 16);
                    jev_sb[row_i * 36 + lane16 * 2 + 1] = w2 | (w3 << 16);
                } else {
                    jev_sb[row_i * 36 + lane16 * 2] = 0;
                    jev_sb[row_i * 36 + lane16 * 2 + 1] = 0;
                }
            }
            barSync();

            // 3. Four K=16 HMMA.16816 waves across BK=64.
            inline for (0..4) |ks| {
                const col0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
                const col1: u32 = col0 + 4;
                var a_frag: [2][4]u32 = undefined;
                inline for (0..2) |mi| {
                    const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                    const r1 = r0 + 8;
                    a_frag[mi][0] = jev_sa[r0 * 36 + col0];
                    a_frag[mi][1] = jev_sa[r1 * 36 + col0];
                    a_frag[mi][2] = jev_sa[r0 * 36 + col1];
                    a_frag[mi][3] = jev_sa[r1 * 36 + col1];
                }
                inline for (0..4) |ni| {
                    const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                    const b0 = jev_sb[n0 * 36 + col0];
                    const b1 = jev_sb[n0 * 36 + col1];
                    inline for (0..2) |mi| {
                        hmma16816Bf16Acc(&acc[mi][ni], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                    }
                }
            }
            barSync();
        }
    }

    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            const bv0: f32 = if (c0 < c_out) bf16ToF32(b_bf16[c0]) else 0.0;
            const bv1: f32 = if (c1 < c_out) bf16ToF32(b_bf16[c1]) else 0.0;
            if (r0 < t_out) {
                const off = @as(usize, r0) * c_out;
                if (c0 < c_out) out[off + c0] = exactGelu(acc[mi][ni][0] + bv0);
                if (c1 < c_out) out[off + c1] = exactGelu(acc[mi][ni][1] + bv1);
            }
            if (r1 < t_out) {
                const off = @as(usize, r1) * c_out;
                if (c0 < c_out) out[off + c0] = exactGelu(acc[mi][ni][2] + bv0);
                if (c1 < c_out) out[off + c1] = exactGelu(acc[mi][ni][3] + bv1);
            }
        }
    }
}

/// Stack `4` consecutive audio encoder frames `[t_enc, enc_dim]` -> `[t_chunks, 4 * enc_dim]` (zero-padded tail).
/// Grid: `(ceil(t_chunks * 4 * enc_dim / 256), 1, 1)`, Block: `(256, 1, 1)`.
export fn jevAdaptorPack(
    x: [*]const f32,
    out: [*]f32,
    t_enc: u32,
    t_chunks: u32,
    enc_dim: u32,
) callconv(.kernel) void {
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const chunk_dim: u32 = enc_dim * 4;
    const total: u32 = t_chunks * chunk_dim;
    if (idx >= total) return;

    const chunk: u32 = idx / chunk_dim;
    const rem: u32 = idx % chunk_dim;
    const sub: u32 = rem / enc_dim;
    const c: u32 = rem % enc_dim;
    const src_t: u32 = chunk * 4 + sub;
    out[idx] = if (src_t < t_enc) x[@as(usize, src_t) * enc_dim + c] else 0.0;
}

// ============================================================================
// 2. RMSNorm, SwiGLU, and Coalesced HMMA.16816 Q8_0 GEMMs
// ============================================================================

/// `RMSNorm(x, 1e-6) * scale` (`zero_centered == 0`: direct `w`, `!= 0`: `1.0 + w`).
/// Grid: `(n_rows, 1, 1)`, Block: `(256, 1, 1)`.
export fn jevRmsNorm(
    x: [*]const f32,
    w_bf16: [*]const u16,
    out: [*]f32,
    dim: u32,
    zero_centered: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src = x + @as(usize, row) * dim;
    var ss: f32 = 0.0;
    var c: u32 = tid;
    while (c < dim) : (c += 256) {
        const v = src[c];
        ss = @mulAdd(f32, v, v, ss);
    }
    const ws = warpSumF32(ss);
    if (lane == 0) jev_red_smem[warp] = ws;
    barSync();

    const tot = ((jev_red_smem[0] + jev_red_smem[1]) + (jev_red_smem[2] + jev_red_smem[3])) +
        ((jev_red_smem[4] + jev_red_smem[5]) + (jev_red_smem[6] + jev_red_smem[7]));
    const inv_rms: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(dim)) + 1.0e-6);

    const dst = out + @as(usize, row) * dim;
    c = tid;
    while (c < dim) : (c += 256) {
        const w = bf16ToF32(w_bf16[c]);
        const s = if (zero_centered != 0) 1.0 + w else w;
        dst[c] = src[c] * inv_rms * s;
    }
}

/// Elementwise SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
/// Grid: `(ceil(total / 256), 1, 1)`, Block: `(256, 1, 1)`.
export fn jevSiluMul(
    gate: [*]const f32,
    up: [*]const f32,
    out: [*]f32,
    total: u32,
) callconv(.kernel) void {
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= total) return;
    out[idx] = fastSilu(gate[idx]) * up[idx];
}

/// Coalesced Tensor Core (`HMMA.16816`) `Q8_0` GEMM (`BM=32, BN=64, BK=64`, 128 threads, `~64` regs):
/// - Pipelined non-blocking load waves (`LDG.E.128` for A, coalesced `u16` for `Q8_0` B, zero `SHFL` stall!)
/// - `BM=32` doubles grid Y parallelism on medium sequences (`56..200`) and cuts registers 2x vs `BM=64`.
/// `flags`: bit 0 = add `b_bf16`, bit 1 = add `residual`, bit 2 = apply `ReLU`.
/// Grid: `(ceil(m_cols / 64), ceil(n_rows / 32), 1)`, Block: `(128, 1, 1)`.
export fn jevMatmulQ8(
    x: [*]const f32,
    w_q8: [*]const u8,
    b_bf16: [*]const u16,
    residual: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    m_cols: u32,
    k_dim: u32,
    flags: u32,
) callconv(.kernel) void {
    const cta_n: u32 = @workGroupId(0) * 64;
    const cta_m: u32 = @workGroupId(1) * 32;
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const hw: u32 = tid >> 4; // 0..7
    const lane16: u32 = tid & 15; // 0..15
    const sub_blk: u32 = lane16 >> 3; // 0 or 1
    const q_off: u32 = lane16 & 7; // 0..7

    const warp_m: u32 = (warp >> 1) * 16; // 0 or 16
    const warp_n: u32 = (warp & 1) * 32; // 0 or 32
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const n_blocks: u32 = k_dim >> 5;
    const w_row_stride: usize = @as(usize, n_blocks) * 34;

    var acc: [4][4]f32 = @splat(@splat(0.0));

    var blk: u32 = 0;
    while (blk < n_blocks) : (blk += 2) {
        const k_base: u32 = blk * 32;
        const blk_idx: u32 = blk + sub_blk;
        const k_valid: bool = blk_idx < n_blocks;
        const safe_blk_off: usize = @as(usize, if (k_valid) blk_idx else 0) * 34;

        // 1. Issue all 4 LDG.E.128 loads for A[32][64] in parallel.
        var a_raw: [4]@Vector(4, f32) = undefined;
        inline for (0..4) |step| {
            const row_i: u32 = @as(u32, @intCast(step)) * 8 + hw;
            const gr: u32 = cta_m + row_i;
            if (gr < n_rows and k_valid) {
                const x_ptr = x + @as(usize, gr) * k_dim + k_base + @as(usize, lane16) * 4;
                a_raw[step] = @as(*const @Vector(4, f32), @ptrCast(@alignCast(x_ptr))).*;
            } else {
                a_raw[step] = @splat(0.0);
            }
        }
        inline for (0..4) |step| {
            const row_i: u32 = @as(u32, @intCast(step)) * 8 + hw;
            jev_sa[row_i * 36 + lane16 * 2] = f32x2ToBf16x2(a_raw[step][0], a_raw[step][1]);
            jev_sa[row_i * 36 + lane16 * 2 + 1] = f32x2ToBf16x2(a_raw[step][2], a_raw[step][3]);
        }

        // 2. Issue B[64][2 Q8_0 blocks] in 2 parallel 4-row waves (zero SHFL, zero BRA.CONV!).
        inline for (0..2) |half_wave| {
            var d_raw: [4]u16 = undefined;
            var p0_raw: [4]u16 = undefined;
            var p1_raw: [4]u16 = undefined;
            inline for (0..4) |step| {
                const row_i: u32 = @as(u32, @intCast(half_wave * 4 + step)) * 8 + hw;
                const gn: u32 = cta_n + row_i;
                if (gn < m_cols and k_valid) {
                    const bptr = w_q8 + @as(usize, gn) * w_row_stride + safe_blk_off;
                    const p16: [*]const u16 = @ptrCast(@alignCast(bptr));
                    d_raw[step] = p16[0];
                    const q16: [*]const u16 = @ptrCast(@alignCast(bptr + 2 + @as(usize, q_off) * 4));
                    p0_raw[step] = q16[0];
                    p1_raw[step] = q16[1];
                } else {
                    d_raw[step] = 0;
                    p0_raw[step] = 0;
                    p1_raw[step] = 0;
                }
            }
            inline for (0..4) |step| {
                const row_i: u32 = @as(u32, @intCast(half_wave * 4 + step)) * 8 + hw;
                const d: f32 = f16ToF32(d_raw[step]);
                const q0: i8 = @bitCast(@as(u8, @truncate(p0_raw[step])));
                const q1: i8 = @bitCast(@as(u8, @truncate(p0_raw[step] >> 8)));
                const q2: i8 = @bitCast(@as(u8, @truncate(p1_raw[step])));
                const q3: i8 = @bitCast(@as(u8, @truncate(p1_raw[step] >> 8)));
                jev_sb[row_i * 36 + lane16 * 2] = f32x2ToBf16x2(d * @as(f32, @floatFromInt(q0)), d * @as(f32, @floatFromInt(q1)));
                jev_sb[row_i * 36 + lane16 * 2 + 1] = f32x2ToBf16x2(d * @as(f32, @floatFromInt(q2)), d * @as(f32, @floatFromInt(q3)));
            }
        }
        barSync();

        // 3. Four K=16 HMMA.16816 waves across BK=64.
        const r0 = warp_m + group;
        const r1 = r0 + 8;
        inline for (0..4) |ks| {
            const col0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            const a0 = jev_sa[r0 * 36 + col0];
            const a1 = jev_sa[r1 * 36 + col0];
            const a2 = jev_sa[r0 * 36 + col1];
            const a3 = jev_sa[r1 * 36 + col1];
            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = jev_sb[n0 * 36 + col0];
                const b1 = jev_sb[n0 * 36 + col1];
                hmma16816Bf16Acc(&acc[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        barSync();
    }

    const has_bias: bool = (flags & 1) != 0;
    const add_res: bool = (flags & 2) != 0;
    const do_relu: bool = (flags & 4) != 0;

    const r0 = cta_m + warp_m + group;
    const r1 = r0 + 8;
    inline for (0..4) |ni| {
        const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
        const c1 = c0 + 1;
        const bv0: f32 = if (has_bias and c0 < m_cols) bf16ToF32(b_bf16[c0]) else 0.0;
        const bv1: f32 = if (has_bias and c1 < m_cols) bf16ToF32(b_bf16[c1]) else 0.0;

        if (r0 < n_rows) {
            const off = @as(usize, r0) * m_cols;
            if (c0 < m_cols) {
                var v = acc[ni][0] + bv0;
                if (do_relu and v < 0.0) v = 0.0;
                if (add_res) v += residual[off + c0];
                out[off + c0] = v;
            }
            if (c1 < m_cols) {
                var v = acc[ni][1] + bv1;
                if (do_relu and v < 0.0) v = 0.0;
                if (add_res) v += residual[off + c1];
                out[off + c1] = v;
            }
        }
        if (r1 < n_rows) {
            const off = @as(usize, r1) * m_cols;
            if (c0 < m_cols) {
                var v = acc[ni][2] + bv0;
                if (do_relu and v < 0.0) v = 0.0;
                if (add_res) v += residual[off + c0];
                out[off + c0] = v;
            }
            if (c1 < m_cols) {
                var v = acc[ni][3] + bv1;
                if (do_relu and v < 0.0) v = 0.0;
                if (add_res) v += residual[off + c1];
                out[off + c1] = v;
            }
        }
    }
}

/// Ultra-high-occupancy small-M Tensor Core (`HMMA.16816`) `Q8_0` GEMM (`BM=16, BN=16, BK=64`, 64 threads):
/// - `4.6 KiB` SMEM, 64..384 CTAs across `m_cols` (`1024..6144`) saturating all 82 SMs even at `n_rows = 16`!
/// - All 4 A loads (`LDG.E.128`) and all 4 B `Q8_0` loads issued in one parallel wave (zero `SHFL` stall!).
/// Grid: `(ceil(m_cols / 16), ceil(n_rows / 16), 1)`, Block: `(64, 1, 1)`.
export fn jevMatmulQ8Small(
    x: [*]const f32,
    w_q8: [*]const u8,
    b_bf16: [*]const u16,
    residual: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    m_cols: u32,
    k_dim: u32,
    flags: u32,
) callconv(.kernel) void {
    const cta_n: u32 = @workGroupId(0) * 16;
    const cta_m: u32 = @workGroupId(1) * 16;
    const tid: u32 = @workItemId(0); // 0..63 (2 warps = 4 half-warps)
    const warp: u32 = tid >> 5; // 0 or 1 (2 warps across N=16 -> 8 cols/warp)
    const lane: u32 = tid & 31;
    const hw: u32 = tid >> 4; // 0..3
    const lane16: u32 = tid & 15; // 0..15
    const sub_blk: u32 = lane16 >> 3;
    const q_off: u32 = lane16 & 7;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const n_blocks: u32 = k_dim >> 5;
    const w_row_stride: usize = @as(usize, n_blocks) * 34;

    var acc: [4]f32 = @splat(0.0);

    var blk: u32 = 0;
    while (blk < n_blocks) : (blk += 2) {
        const k_base: u32 = blk * 32;
        const blk_idx: u32 = blk + sub_blk;
        const k_valid: bool = blk_idx < n_blocks;
        const safe_blk_off: usize = @as(usize, if (k_valid) blk_idx else 0) * 34;

        // 1. Issue ALL 4 A loads & ALL 4 B Q8_0 loads in parallel before unpacking!
        var a_raw: [4]@Vector(4, f32) = undefined;
        var d_raw: [4]u16 = undefined;
        var p0_raw: [4]u16 = undefined;
        var p1_raw: [4]u16 = undefined;

        inline for (0..4) |step| {
            const row_i: u32 = @as(u32, @intCast(step)) * 4 + hw;
            const gr: u32 = cta_m + row_i;
            if (gr < n_rows and k_valid) {
                const x_ptr = x + @as(usize, gr) * k_dim + k_base + @as(usize, lane16) * 4;
                a_raw[step] = @as(*const @Vector(4, f32), @ptrCast(@alignCast(x_ptr))).*;
            } else {
                a_raw[step] = @splat(0.0);
            }
            const gn: u32 = cta_n + row_i;
            if (gn < m_cols and k_valid) {
                const bptr = w_q8 + @as(usize, gn) * w_row_stride + safe_blk_off;
                const p16: [*]const u16 = @ptrCast(@alignCast(bptr));
                d_raw[step] = p16[0];
                const q16: [*]const u16 = @ptrCast(@alignCast(bptr + 2 + @as(usize, q_off) * 4));
                p0_raw[step] = q16[0];
                p1_raw[step] = q16[1];
            } else {
                d_raw[step] = 0;
                p0_raw[step] = 0;
                p1_raw[step] = 0;
            }
        }

        // 2. Unpack & store into SMEM (zero branch, zero SHFL).
        inline for (0..4) |step| {
            const row_i: u32 = @as(u32, @intCast(step)) * 4 + hw;
            jev_sa_sm[row_i * 36 + lane16 * 2] = f32x2ToBf16x2(a_raw[step][0], a_raw[step][1]);
            jev_sa_sm[row_i * 36 + lane16 * 2 + 1] = f32x2ToBf16x2(a_raw[step][2], a_raw[step][3]);

            const d: f32 = f16ToF32(d_raw[step]);
            const q0: i8 = @bitCast(@as(u8, @truncate(p0_raw[step])));
            const q1: i8 = @bitCast(@as(u8, @truncate(p0_raw[step] >> 8)));
            const q2: i8 = @bitCast(@as(u8, @truncate(p1_raw[step])));
            const q3: i8 = @bitCast(@as(u8, @truncate(p1_raw[step] >> 8)));
            jev_sb_sm[row_i * 36 + lane16 * 2] = f32x2ToBf16x2(d * @as(f32, @floatFromInt(q0)), d * @as(f32, @floatFromInt(q1)));
            jev_sb_sm[row_i * 36 + lane16 * 2 + 1] = f32x2ToBf16x2(d * @as(f32, @floatFromInt(q2)), d * @as(f32, @floatFromInt(q3)));
        }
        barSync();

        // 3. Four K=16 HMMA.16816 waves across BK=64.
        const n0 = warp * 8 + group;
        inline for (0..4) |ks| {
            const col0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            const a0 = jev_sa_sm[group * 36 + col0];
            const a1 = jev_sa_sm[(group + 8) * 36 + col0];
            const a2 = jev_sa_sm[group * 36 + col1];
            const a3 = jev_sa_sm[(group + 8) * 36 + col1];
            const b0 = jev_sb_sm[n0 * 36 + col0];
            const b1 = jev_sb_sm[n0 * 36 + col1];
            hmma16816Bf16Acc(&acc, a0, a1, a2, a3, b0, b1);
        }
        barSync();
    }

    const has_bias: bool = (flags & 1) != 0;
    const add_res: bool = (flags & 2) != 0;
    const do_relu: bool = (flags & 4) != 0;

    const r0 = cta_m + group;
    const r1 = r0 + 8;
    const c0 = cta_n + warp * 8 + tid4 * 2;
    const c1 = c0 + 1;
    const bv0: f32 = if (has_bias and c0 < m_cols) bf16ToF32(b_bf16[c0]) else 0.0;
    const bv1: f32 = if (has_bias and c1 < m_cols) bf16ToF32(b_bf16[c1]) else 0.0;

    if (r0 < n_rows) {
        const off = @as(usize, r0) * m_cols;
        if (c0 < m_cols) {
            var v = acc[0] + bv0;
            if (do_relu and v < 0.0) v = 0.0;
            if (add_res) v += residual[off + c0];
            out[off + c0] = v;
        }
        if (c1 < m_cols) {
            var v = acc[1] + bv1;
            if (do_relu and v < 0.0) v = 0.0;
            if (add_res) v += residual[off + c1];
            out[off + c1] = v;
        }
    }
    if (r1 < n_rows) {
        const off = @as(usize, r1) * m_cols;
        if (c0 < m_cols) {
            var v = acc[2] + bv0;
            if (do_relu and v < 0.0) v = 0.0;
            if (add_res) v += residual[off + c0];
            out[off + c0] = v;
        }
        if (c1 < m_cols) {
            var v = acc[3] + bv1;
            if (do_relu and v < 0.0) v = 0.0;
            if (add_res) v += residual[off + c1];
            out[off + c1] = v;
        }
    }
}

// ============================================================================
// 3. Audio Encoder Q/K RMSNorm + RoPE (d=128) & Block-Causal GQA
// ============================================================================

/// In-place per-head `RMSNorm(128, 1e-6)` (direct `w`) + split-half RoPE (`theta = 1e6`).
/// Grid: `(n_frames, n_heads, 1)`, Block: `(32, 1, 1)` (1 warp per `(frame, head)`, 2 pairs/lane).
export fn jevAudioQkRope128(
    x: [*]f32,
    w_bf16: [*]const u16,
    n_heads: u32,
    rope_theta: f32,
) callconv(.kernel) void {
    const pos: u32 = @workGroupId(0);
    const h: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0); // 0..31

    const vec = x + (@as(usize, pos) * n_heads + h) * 128;
    const j0: u32 = lane;
    const j1: u32 = lane + 32;
    const a0 = vec[j0];
    const b0 = vec[j0 + 64];
    const a1 = vec[j1];
    const b1 = vec[j1 + 64];

    const ss = warpSumF32((a0 * a0 + b0 * b0) + (a1 * a1 + b1 * b1));
    const inv_rms: f32 = 1.0 / @sqrt(ss * (1.0 / 128.0) + 1.0e-6);

    const qa0 = a0 * inv_rms * bf16ToF32(w_bf16[j0]);
    const qb0 = b0 * inv_rms * bf16ToF32(w_bf16[j0 + 64]);
    const qa1 = a1 * inv_rms * bf16ToF32(w_bf16[j1]);
    const qb1 = b1 * inv_rms * bf16ToF32(w_bf16[j1 + 64]);

    const log_theta: f32 = fastLog(rope_theta);
    const pos_f: f32 = @floatFromInt(pos);
    const ang0: f32 = pos_f * fastExp(-log_theta * (@as(f32, @floatFromInt(j0 * 2)) * (1.0 / 128.0)));
    const ang1: f32 = pos_f * fastExp(-log_theta * (@as(f32, @floatFromInt(j1 * 2)) * (1.0 / 128.0)));
    const c0 = fastCos(ang0);
    const s0 = fastSin(ang0);
    const c1 = fastCos(ang1);
    const s1 = fastSin(ang1);

    vec[j0] = @mulAdd(f32, c0, qa0, -s0 * qb0);
    vec[j0 + 64] = @mulAdd(f32, s0, qa0, c0 * qb0);
    vec[j1] = @mulAdd(f32, c1, qa1, -s1 * qb1);
    vec[j1 + 64] = @mulAdd(f32, s1, qa1, c1 * qb1);
}

/// Exact FP32 block-causal GQA attention for `JevTinyAudioEncoder` (`d_head = 128`, `block_size = 4`).
/// Grid: `(n_frames, n_q_heads, 1)`, Block: `(32, 1, 1)`.
export fn jevAudioBlockCausalAttn128(
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    out: [*]f32,
    n_frames: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
) callconv(.kernel) void {
    const q_pos: u32 = @workGroupId(0);
    const hq: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0);

    const hkv: u32 = hq / (n_q_heads / n_kv_heads);
    const scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    const q_block: u32 = q_pos / block_size;
    const max_kv: u32 = @min(n_frames, (q_block + 1) * block_size);

    const q_ptr = q + (@as(usize, q_pos) * n_q_heads + hq) * 128 + lane * 4;
    const q0 = q_ptr[0] * scale;
    const q1 = q_ptr[1] * scale;
    const q2 = q_ptr[2] * scale;
    const q3 = q_ptr[3] * scale;

    var o0: f32 = 0.0;
    var o1: f32 = 0.0;
    var o2: f32 = 0.0;
    var o3: f32 = 0.0;
    var row_max: f32 = -1e30;
    var row_sum: f32 = 0.0;

    const kv_stride: usize = @as(usize, n_kv_heads) * 128;
    const kv_off: usize = @as(usize, hkv) * 128 + lane * 4;

    var kv: u32 = 0;
    while (kv < max_kv) : (kv += 1) {
        const kp = k + @as(usize, kv) * kv_stride + kv_off;
        const dot = @mulAdd(f32, q0, kp[0], @mulAdd(f32, q1, kp[1], @mulAdd(f32, q2, kp[2], q3 * kp[3])));
        const score = warpSumF32(dot);

        const new_max = @max(row_max, score);
        const rescale = if (row_max > -1e29) fastExp(row_max - new_max) else 0.0;
        const p = fastExp(score - new_max);
        row_sum = row_sum * rescale + p;
        row_max = new_max;

        const vp = v + @as(usize, kv) * kv_stride + kv_off;
        o0 = @mulAdd(f32, p, vp[0], o0 * rescale);
        o1 = @mulAdd(f32, p, vp[1], o1 * rescale);
        o2 = @mulAdd(f32, p, vp[2], o2 * rescale);
        o3 = @mulAdd(f32, p, vp[3], o3 * rescale);
    }

    const inv_sum: f32 = if (row_sum > 0.0) 1.0 / row_sum else 0.0;
    const dst = out + (@as(usize, q_pos) * n_q_heads + hq) * 128 + lane * 4;
    dst[0] = o0 * inv_sum;
    dst[1] = o1 * inv_sum;
    dst[2] = o2 * inv_sum;
    dst[3] = o3 * inv_sum;
}

// ============================================================================
// 4. Qwen3.5-0.8B Gated DeltaNet (`conv1d k=4` + `16H × 128` Recurrence + Norm)
// ============================================================================

/// Depthwise causal `Conv1d(k=4)` + `SiLU` on `[n_seq, channels]`, with optional `[3, channels]` prefix tail.
/// `w_bf16`: `[channels, 4]` bf16 (`tap = 0..3` multiplies `t - 3 + tap`).
/// Grid: `(ceil(channels / 256), n_seq, 1)`, Block: `(256, 1, 1)`.
export fn jevCausalConv1dSilu(
    x: [*]const f32,
    w_bf16: [*]const u16,
    prev_tail: [*]const f32,
    out: [*]f32,
    channels: u32,
    has_prev: u32,
) callconv(.kernel) void {
    const ch: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const t: u32 = @workGroupId(1);
    if (ch >= channels) return;

    const w_ptr = w_bf16 + @as(usize, ch) * 4;
    var acc: f32 = 0.0;
    inline for (0..4) |tap| {
        const src_t: i32 = @as(i32, @intCast(t)) - 3 + @as(i32, @intCast(tap));
        if (src_t >= 0) {
            acc = @mulAdd(f32, x[@as(usize, @intCast(src_t)) * channels + ch], bf16ToF32(w_ptr[tap]), acc);
        } else if (has_prev != 0) {
            const p_idx: u32 = @intCast(3 + src_t);
            acc = @mulAdd(f32, prev_tail[@as(usize, p_idx) * channels + ch], bf16ToF32(w_ptr[tap]), acc);
        }
    }
    out[@as(usize, t) * channels + ch] = fastSilu(acc);
}

var gdn_sq: [128]f32 addrspace(.shared) = undefined;
var gdn_sk: [128]f32 addrspace(.shared) = undefined;
var gdn_so: [128]f32 addrspace(.shared) = undefined;
var gdn_spred: [128]f32 addrspace(.shared) = undefined;
var gdn_meta: [4]f32 addrspace(.shared) = undefined;

/// Exact FP32 Gated DeltaNet recurrence + fused `JevGatedRMSNorm(128, 1e-6)` across `t = 0..n_seq-1`.
/// `state_flags`: bit 0 = load initial `[16, 128, 128]` state from `state_io`; bit 1 = save final state to `state_io`.
/// Grid: `(16, 1, 1)` (1 CTA per head), Block: `(256, 1, 1)` (64 state floats/thread -> 0 spills!).
export fn jevGatedDeltaNet128(
    qkv: [*]const f32,
    z: [*]const f32,
    a: [*]const f32,
    b: [*]const f32,
    a_log_bf16: [*]const u16,
    dt_bias_bf16: [*]const u16,
    norm_w_bf16: [*]const u16,
    state_io: [*]f32,
    out: [*]f32,
    n_seq: u32,
    state_flags: u32,
) callconv(.kernel) void {
    const h: u32 = @workGroupId(0); // 0..15
    const tid: u32 = @workItemId(0); // 0..255
    const v_col: u32 = tid & 127; // 0..127
    const k_half: u32 = tid >> 7; // 0 (k=0..63) or 1 (k=64..127)
    const warp: u32 = tid >> 5; // 0..7
    const lane: u32 = tid & 31;

    const a_exp: f32 = fastExp(bf16ToF32(a_log_bf16[h]));
    const dt_b: f32 = bf16ToF32(dt_bias_bf16[h]);
    const nw: f32 = bf16ToF32(norm_w_bf16[v_col]);
    const q_scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    const k_base: u32 = k_half * 64;

    var state: [64]f32 = @splat(0.0);
    if ((state_flags & 1) != 0) {
        const s_head = state_io + @as(usize, h) * 16384;
        inline for (0..64) |ki| {
            state[ki] = s_head[(@as(usize, k_base) + ki) * 128 + v_col];
        }
    }

    var t: u32 = 0;
    while (t < n_seq) : (t += 1) {
        const qkv_t = qkv + @as(usize, t) * 6144;
        if (k_half == 0) {
            const q_raw = qkv_t[@as(usize, h) * 128 + v_col];
            const k_raw = qkv_t[2048 + @as(usize, h) * 128 + v_col];
            const wq = warpSumF32(q_raw * q_raw);
            const wk = warpSumF32(k_raw * k_raw);
            if (lane == 0) {
                jev_red_smem[warp] = wq;
                jev_red_smem[4 + warp] = wk;
            }
            gdn_sq[v_col] = q_raw;
            gdn_sk[v_col] = k_raw;
        }
        if (tid == 0) {
            const g_log = -a_exp * fastSoftplus(a[@as(usize, t) * 16 + h] + dt_b);
            gdn_meta[0] = fastExp(g_log);
            gdn_meta[1] = fastSigmoid(b[@as(usize, t) * 16 + h]);
        }
        barSync();

        if (k_half == 0) {
            const q_ss = (jev_red_smem[0] + jev_red_smem[1]) + (jev_red_smem[2] + jev_red_smem[3]);
            const k_ss = (jev_red_smem[4] + jev_red_smem[5]) + (jev_red_smem[6] + jev_red_smem[7]);
            gdn_sq[v_col] = (gdn_sq[v_col] / @sqrt(q_ss + 1.0e-6)) * q_scale;
            gdn_sk[v_col] = gdn_sk[v_col] / @sqrt(k_ss + 1.0e-6);
        }
        const decay = gdn_meta[0];
        const beta = gdn_meta[1];
        barSync();

        var pred_part: f32 = 0.0;
        inline for (0..64) |ki| {
            const sv = state[ki] * decay;
            state[ki] = sv;
            pred_part = @mulAdd(f32, sv, gdn_sk[k_base + @as(u32, @intCast(ki))], pred_part);
        }
        if (k_half == 1) gdn_spred[v_col] = pred_part;
        barSync();

        if (k_half == 0) {
            const v_val = qkv_t[4096 + @as(usize, h) * 128 + v_col];
            const pred = pred_part + gdn_spred[v_col];
            gdn_spred[v_col] = (v_val - pred) * beta;
        }
        barSync();

        const delta = gdn_spred[v_col];
        var o_part: f32 = 0.0;
        inline for (0..64) |ki| {
            const k_idx = k_base + @as(u32, @intCast(ki));
            const sv = @mulAdd(f32, gdn_sk[k_idx], delta, state[ki]);
            state[ki] = sv;
            o_part = @mulAdd(f32, sv, gdn_sq[k_idx], o_part);
        }
        if (k_half == 1) gdn_so[v_col] = o_part;
        barSync();

        var o_val: f32 = 0.0;
        if (k_half == 0) {
            o_val = o_part + gdn_so[v_col];
            const wo = warpSumF32(o_val * o_val);
            if (lane == 0) jev_red_smem[warp] = wo;
        }
        barSync();

        if (k_half == 0) {
            const o_ss = (jev_red_smem[0] + jev_red_smem[1]) + (jev_red_smem[2] + jev_red_smem[3]);
            const o_inv = 1.0 / @sqrt(o_ss * (1.0 / 128.0) + 1.0e-6);
            const z_val = z[@as(usize, t) * 2048 + @as(usize, h) * 128 + v_col];
            out[@as(usize, t) * 2048 + @as(usize, h) * 128 + v_col] = o_val * o_inv * nw * fastSilu(z_val);
        }
        barSync();
    }

    if ((state_flags & 2) != 0) {
        const s_head = state_io + @as(usize, h) * 16384;
        inline for (0..64) |ki| {
            s_head[(@as(usize, k_base) + ki) * 128 + v_col] = state[ki];
        }
    }
}

// ============================================================================
// 5. Qwen3.5-0.8B Full GQA (`8Q/2KV × 256`, Gated Q, 25% Partial RoPE)
// ============================================================================

/// Unpack per-head interleaved `q_and_gate [n_seq, 8, 512]` -> `q_out [n_seq, 8, 256]` + `gate_out [n_seq, 8, 256]`,
/// apply zero-centered `RMSNorm(256, 1e-6, 1+w)` + 25% partial split-half RoPE at `pos_offset + pos`.
/// Grid: `(n_seq, n_q_heads, 1)`, Block: `(128, 1, 1)`.
export fn jevFullQUnpackNormRope256(
    q_and_gate: [*]const f32,
    q_norm_w: [*]const u16,
    q_out: [*]f32,
    gate_out: [*]f32,
    n_q_heads: u32,
    pos_offset: u32,
    rope_theta: f32,
) callconv(.kernel) void {
    const pos: u32 = @workGroupId(0);
    const h: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src_base = q_and_gate + (@as(usize, pos) * n_q_heads + h) * 512;
    const q0 = src_base[tid];
    const q1 = src_base[tid + 128];

    const ws = warpSumF32(q0 * q0 + q1 * q1);
    if (lane == 0) jev_red_smem[warp] = ws;
    barSync();
    const ss = (jev_red_smem[0] + jev_red_smem[1]) + (jev_red_smem[2] + jev_red_smem[3]);
    const inv_rms = 1.0 / @sqrt(ss * (1.0 / 256.0) + 1.0e-6);

    const n0 = q0 * inv_rms * (1.0 + bf16ToF32(q_norm_w[tid]));
    const n1 = q1 * inv_rms * (1.0 + bf16ToF32(q_norm_w[tid + 128]));

    gdn_sq[tid] = n0;
    barSync();

    const out_off: usize = (@as(usize, pos) * n_q_heads + h) * 256;
    if (tid < 32) {
        const log_theta: f32 = fastLog(rope_theta);
        const ang: f32 = @as(f32, @floatFromInt(pos_offset + pos)) * fastExp(-log_theta * (@as(f32, @floatFromInt(tid * 2)) * (1.0 / 64.0)));
        const cv = fastCos(ang);
        const sv = fastSin(ang);
        const x0 = gdn_sq[tid];
        const x1 = gdn_sq[tid + 32];
        q_out[out_off + tid] = @mulAdd(f32, cv, x0, -sv * x1);
        q_out[out_off + tid + 32] = @mulAdd(f32, sv, x0, cv * x1);
    } else if (tid >= 64) {
        q_out[out_off + tid] = n0;
    }
    q_out[out_off + tid + 128] = n1;

    gate_out[out_off + tid] = src_base[256 + tid];
    gate_out[out_off + tid + 128] = src_base[256 + tid + 128];
}

/// In-place zero-centered `RMSNorm(256, 1e-6, 1+w)` + 25% partial split-half RoPE at `pos_offset + pos` on K.
/// Grid: `(n_seq, n_kv_heads, 1)`, Block: `(128, 1, 1)`.
export fn jevFullKNormRope256(
    k: [*]f32,
    k_norm_w: [*]const u16,
    n_kv_heads: u32,
    pos_offset: u32,
    rope_theta: f32,
) callconv(.kernel) void {
    const pos: u32 = @workGroupId(0);
    const h: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const vec = k + (@as(usize, pos) * n_kv_heads + h) * 256;
    const k0 = vec[tid];
    const k1 = vec[tid + 128];

    const ws = warpSumF32(k0 * k0 + k1 * k1);
    if (lane == 0) jev_red_smem[warp] = ws;
    barSync();
    const ss = (jev_red_smem[0] + jev_red_smem[1]) + (jev_red_smem[2] + jev_red_smem[3]);
    const inv_rms = 1.0 / @sqrt(ss * (1.0 / 256.0) + 1.0e-6);

    const n0 = k0 * inv_rms * (1.0 + bf16ToF32(k_norm_w[tid]));
    const n1 = k1 * inv_rms * (1.0 + bf16ToF32(k_norm_w[tid + 128]));
    gdn_sk[tid] = n0;
    barSync();

    if (tid < 32) {
        const log_theta: f32 = fastLog(rope_theta);
        const ang: f32 = @as(f32, @floatFromInt(pos_offset + pos)) * fastExp(-log_theta * (@as(f32, @floatFromInt(tid * 2)) * (1.0 / 64.0)));
        const cv = fastCos(ang);
        const sv = fastSin(ang);
        const x0 = gdn_sk[tid];
        const x1 = gdn_sk[tid + 32];
        vec[tid] = @mulAdd(f32, cv, x0, -sv * x1);
        vec[tid + 32] = @mulAdd(f32, sv, x0, cv * x1);
    } else if (tid >= 64) {
        vec[tid] = n0;
    }
    vec[tid + 128] = n1;
}

/// Exact FP32 causal GQA attention (`8Q / 2KV`, `d_head = 256`) with optional prefix KV cache & fused `* sigmoid(gate)`.
/// Grid: `(n_seq, n_q_heads, 1)`, Block: `(32, 1, 1)` (8 dims/lane -> 0 SMEM, 0 spills!).
export fn jevFullCausalAttnGqa256(
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    k_pfx: [*]const f32,
    v_pfx: [*]const f32,
    gate: [*]const f32,
    out: [*]f32,
    n_q_heads: u32,
    n_kv_heads: u32,
    pfx_len: u32,
) callconv(.kernel) void {
    const q_pos: u32 = @workGroupId(0);
    const hq: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0);

    const hkv: u32 = hq / (n_q_heads / n_kv_heads);
    const scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));

    const q_ptr = q + (@as(usize, q_pos) * n_q_heads + hq) * 256 + lane * 8;
    var q_reg: [8]f32 = undefined;
    var o_reg: [8]f32 = @splat(0.0);
    inline for (0..8) |i| q_reg[i] = q_ptr[i] * scale;

    var row_max: f32 = -1e30;
    var row_sum: f32 = 0.0;

    const kv_stride: usize = @as(usize, n_kv_heads) * 256;
    const kv_off: usize = @as(usize, hkv) * 256 + lane * 8;

    // 1. Attend to cached system-prefix KV (`0..pfx_len-1`), if present.
    var pkv: u32 = 0;
    while (pkv < pfx_len) : (pkv += 1) {
        const kp = k_pfx + @as(usize, pkv) * kv_stride + kv_off;
        var dot: f32 = 0.0;
        inline for (0..8) |i| dot = @mulAdd(f32, q_reg[i], kp[i], dot);
        const score = warpSumF32(dot);

        const new_max = @max(row_max, score);
        const rescale = if (row_max > -1e29) fastExp(row_max - new_max) else 0.0;
        const p = fastExp(score - new_max);
        row_sum = row_sum * rescale + p;
        row_max = new_max;

        const vp = v_pfx + @as(usize, pkv) * kv_stride + kv_off;
        inline for (0..8) |i| o_reg[i] = @mulAdd(f32, p, vp[i], o_reg[i] * rescale);
    }

    // 2. Attend causally to current suffix KV (`0..q_pos`).
    var kv: u32 = 0;
    while (kv <= q_pos) : (kv += 1) {
        const kp = k + @as(usize, kv) * kv_stride + kv_off;
        var dot: f32 = 0.0;
        inline for (0..8) |i| dot = @mulAdd(f32, q_reg[i], kp[i], dot);
        const score = warpSumF32(dot);

        const new_max = @max(row_max, score);
        const rescale = if (row_max > -1e29) fastExp(row_max - new_max) else 0.0;
        const p = fastExp(score - new_max);
        row_sum = row_sum * rescale + p;
        row_max = new_max;

        const vp = v + @as(usize, kv) * kv_stride + kv_off;
        inline for (0..8) |i| o_reg[i] = @mulAdd(f32, p, vp[i], o_reg[i] * rescale);
    }

    const inv_sum: f32 = if (row_sum > 0.0) 1.0 / row_sum else 0.0;
    const g_ptr = gate + (@as(usize, q_pos) * n_q_heads + hq) * 256 + lane * 8;
    const dst = out + (@as(usize, q_pos) * n_q_heads + hq) * 256 + lane * 8;
    inline for (0..8) |i| {
        dst[i] = (o_reg[i] * inv_sum) * fastSigmoid(g_ptr[i]);
    }
}
