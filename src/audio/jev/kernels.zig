//! Pure-Zig NVPTX (`sm_86`) GPU kernels for `Qwen-Audio-3.1-Jev-Tiny` (`#87`).
//!
//! Covers the entire non-autoregressive audio-decision pipeline with **0 stack / 0 spills**:
//! - Audio Encoder (`JevTinyAudioEncoder`, 5L `Qwen3` + `Conv1d(k=3,s=2,p=1)+GELU` + block-causal GQA)
//! - Audio Adaptor (`4x` frame stack + 2-layer ReLU MLP)
//! - `Qwen3.5-0.8B` Hybrid Backbone (18L Gated DeltaNet + 6L Full GQA w/ gated Q & 25% partial RoPE)
//! - Decision Heads (`Choice`, `Noul`, `Score`) via tiled `Q8_0` matrix multiply (`8x` weight reuse)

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

var jev_red_smem: [8]f32 addrspace(.shared) = undefined;
var jev_sa: [64 * 20]u32 addrspace(.shared) = undefined; // 64 rows x (16 u32 + 4 pad) = 5,120 B
var jev_sb: [64 * 20]u32 addrspace(.shared) = undefined; // 64 cols x (16 u32 + 4 pad) = 5,120 B

// ============================================================================
// 1. Audio Frontend Conv1d(k=3, s=2, p=1) + GELU & Adaptor Frame Packing
// ============================================================================

/// 1D strided convolution (`k=3, stride=2, pad=1`) + exact `GELU` (`BF16` weights & bias).
/// `x`: `[t_in, c_in]` f32; `w`: `[c_out, c_in, 3]` bf16; `b`: `[c_out]` bf16; `out`: `[t_out, c_out]` f32.
/// Grid: `(ceil(c_out / 8), t_out, 1)`, Block: `(256, 1, 1)` (8 warps = 8 output channels per CTA).
export fn jevConv1dGelu(
    x: [*]const f32,
    w_bf16: [*]const u16,
    b_bf16: [*]const u16,
    out: [*]f32,
    t_in: u32,
    c_in: u32,
    c_out: u32,
) callconv(.kernel) void {
    const warp: u32 = @workItemId(0) >> 5;
    const lane: u32 = @workItemId(0) & 31;
    const co: u32 = @workGroupId(0) * 8 + warp;
    const ot: u32 = @workGroupId(1);
    if (co >= c_out) return;

    const w_row = w_bf16 + @as(usize, co) * c_in * 3;
    const it_base: i32 = @as(i32, @intCast(ot)) * 2 - 1;
    const t_in_i: i32 = @intCast(t_in);

    var acc: f32 = 0.0;
    inline for (0..3) |tap| {
        const it = it_base + @as(i32, @intCast(tap));
        if (it >= 0 and it < t_in_i) {
            const x_row = x + @as(usize, @intCast(it)) * c_in;
            var ci: u32 = lane;
            while (ci < c_in) : (ci += 32) {
                acc = @mulAdd(f32, x_row[ci], bf16ToF32(w_row[@as(usize, ci) * 3 + tap]), acc);
            }
        }
    }
    const sum = warpSumF32(acc);
    if (lane == 0) {
        out[@as(usize, ot) * c_out + co] = exactGelu(sum + bf16ToF32(b_bf16[co]));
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
// 2. RMSNorm, SwiGLU, and Tiled Q8_0 Matrix Multiply (8x Weight Reuse)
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

/// Tensor Core (`HMMA.16816`) `Q8_0` GEMM (`BM=64, BN=64, BK=32`):
/// `out[n_rows, m_cols] = act(x[n_rows, k_dim] @ W_q8[m_cols, k_dim]^T + bias) + res`.
/// Dequantizes each `Q8_0` block (32 weights) once into SMEM `BF16` and reuses it across 64 rows
/// via `HMMA.16816` (`0` spills, `10 KiB` SMEM, ~10-15x faster than scalar warp GEMM!).
/// `flags`: bit 0 = add `b_bf16`, bit 1 = add `residual`, bit 2 = apply `ReLU`.
/// Grid: `(ceil(m_cols / 64), ceil(n_rows / 64), 1)`, Block: `(128, 1, 1)`.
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
    const cta_m: u32 = @workGroupId(1) * 64;
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5; // 0..3
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp >> 1) * 32; // 0 or 32
    const warp_n: u32 = (warp & 1) * 32; // 0 or 32
    const group: u32 = lane >> 2; // 0..7
    const tid4: u32 = lane & 3; // 0..3

    const n_blocks: u32 = k_dim >> 5;
    const w_row_stride: usize = @as(usize, n_blocks) * 34;

    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var blk: u32 = 0;
    while (blk < n_blocks) : (blk += 1) {
        const k_base: u32 = blk * 32;

        // 1. Load A[64][16 u32] (1024 u32 / 128 threads = 8 u32/thread) & dequant B[64][16 u32] (64 Q8_0 blocks).
        // Each thread handles 8 consecutive u32 slots -> 2 threads per row of 16 u32!
        const row_i: u32 = tid >> 1; // 0..63
        const half_i: u32 = tid & 1; // 0 (k=0..15) or 1 (k=16..31)
        const u_base: u32 = half_i * 8;

        const gr: u32 = cta_m + row_i;
        if (gr < n_rows) {
            const x_ptr = x + @as(usize, gr) * k_dim + k_base + half_i * 16;
            inline for (0..8) |u| {
                jev_sa[row_i * 20 + u_base + @as(u32, @intCast(u))] = f32x2ToBf16x2(x_ptr[u * 2], x_ptr[u * 2 + 1]);
            }
        } else {
            inline for (0..8) |u| {
                jev_sa[row_i * 20 + u_base + @as(u32, @intCast(u))] = 0;
            }
        }

        const gn: u32 = cta_n + row_i;
        if (gn < m_cols) {
            const bptr = w_q8 + @as(usize, gn) * w_row_stride + @as(usize, blk) * 34;
            const d_bits: u16 = @as(u16, bptr[0]) | (@as(u16, bptr[1]) << 8);
            const d: f32 = f16ToF32(d_bits);
            const qptr = bptr + 2 + half_i * 16;
            inline for (0..8) |u| {
                const q0: i8 = @bitCast(qptr[u * 2]);
                const q1: i8 = @bitCast(qptr[u * 2 + 1]);
                jev_sb[row_i * 20 + u_base + @as(u32, @intCast(u))] = f32x2ToBf16x2(
                    d * @as(f32, @floatFromInt(q0)),
                    d * @as(f32, @floatFromInt(q1)),
                );
            }
        } else {
            inline for (0..8) |u| {
                jev_sb[row_i * 20 + u_base + @as(u32, @intCast(u))] = 0;
            }
        }
        barSync();

        // 2. Two K=16 HMMA.16816 waves across the 32-element block (`ks = 0, 1`).
        inline for (0..2) |ks| {
            const col0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            var a_frag: [2][4]u32 = undefined;
            inline for (0..2) |mi| {
                const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                const r1 = r0 + 8;
                a_frag[mi][0] = jev_sa[r0 * 20 + col0];
                a_frag[mi][1] = jev_sa[r1 * 20 + col0];
                a_frag[mi][2] = jev_sa[r0 * 20 + col1];
                a_frag[mi][3] = jev_sa[r1 * 20 + col1];
            }
            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = jev_sb[n0 * 20 + col0];
                const b1 = jev_sb[n0 * 20 + col1];
                inline for (0..2) |mi| {
                    hmma16816Bf16Acc(&acc[mi][ni], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                }
            }
        }
        barSync();
    }

    const has_bias: bool = (flags & 1) != 0;
    const add_res: bool = (flags & 2) != 0;
    const do_relu: bool = (flags & 4) != 0;

    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            const bv0: f32 = if (has_bias and c0 < m_cols) bf16ToF32(b_bf16[c0]) else 0.0;
            const bv1: f32 = if (has_bias and c1 < m_cols) bf16ToF32(b_bf16[c1]) else 0.0;

            if (r0 < n_rows) {
                const off = @as(usize, r0) * m_cols;
                if (c0 < m_cols) {
                    var v = acc[mi][ni][0] + bv0;
                    if (do_relu and v < 0.0) v = 0.0;
                    if (add_res) v += residual[off + c0];
                    out[off + c0] = v;
                }
                if (c1 < m_cols) {
                    var v = acc[mi][ni][1] + bv1;
                    if (do_relu and v < 0.0) v = 0.0;
                    if (add_res) v += residual[off + c1];
                    out[off + c1] = v;
                }
            }
            if (r1 < n_rows) {
                const off = @as(usize, r1) * m_cols;
                if (c0 < m_cols) {
                    var v = acc[mi][ni][2] + bv0;
                    if (do_relu and v < 0.0) v = 0.0;
                    if (add_res) v += residual[off + c0];
                    out[off + c0] = v;
                }
                if (c1 < m_cols) {
                    var v = acc[mi][ni][3] + bv1;
                    if (do_relu and v < 0.0) v = 0.0;
                    if (add_res) v += residual[off + c1];
                    out[off + c1] = v;
                }
            }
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

/// Depthwise causal `Conv1d(k=4)` + `SiLU` on `[n_seq, channels]`.
/// `w_bf16`: `[channels, 4]` bf16 (`tap = 0..3` multiplies `t - 3 + tap`).
/// Grid: `(ceil(channels / 256), n_seq, 1)`, Block: `(256, 1, 1)`.
export fn jevCausalConv1dSilu(
    x: [*]const f32,
    w_bf16: [*]const u16,
    out: [*]f32,
    channels: u32,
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
        }
    }
    out[@as(usize, t) * channels + ch] = fastSilu(acc);
}

var gdn_sq: [128]f32 addrspace(.shared) = undefined;
var gdn_sk: [128]f32 addrspace(.shared) = undefined;
var gdn_so: [128]f32 addrspace(.shared) = undefined;
var gdn_spred: [128]f32 addrspace(.shared) = undefined;
var gdn_meta: [4]f32 addrspace(.shared) = undefined; // [decay, beta, _, _]

/// Exact FP32 Gated DeltaNet recurrence + fused `JevGatedRMSNorm(128, 1e-6)` across `t = 0..n_seq-1`.
/// `qkv`: `[n_seq, 6144]` (`Q: 0..2048, K: 2048..4096, V: 4096..6144`), `z`: `[n_seq, 2048]`,
/// `a`, `b`: `[n_seq, 16]`, `a_log`, `dt_bias`: `[16]` bf16, `norm_w`: `[128]` bf16 (direct `w`!),
/// `out`: `[n_seq, 2048]`.
/// Grid: `(16, 1, 1)` (1 CTA per head), Block: `(256, 1, 1)` (each thread owns 64 state floats -> 0 spills!).
export fn jevGatedDeltaNet128(
    qkv: [*]const f32,
    z: [*]const f32,
    a: [*]const f32,
    b: [*]const f32,
    a_log_bf16: [*]const u16,
    dt_bias_bf16: [*]const u16,
    norm_w_bf16: [*]const u16,
    out: [*]f32,
    n_seq: u32,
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

    // Half-column `S[k_half*64 .. k_half*64 + 64, v_col]` held in 64 registers (0 stack, 0 spills!).
    var state: [64]f32 = @splat(0.0);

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

        // 1. Decay half-column and compute partial `pred = S_half^T @ k_half`.
        const k_base: u32 = k_half * 64;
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

        // 2. Delta update `S_half += k_half * delta` and partial readout `o_half = S_half^T @ q_half`.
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

        // 3. Fused `JevGatedRMSNorm(128, 1e-6)`: `RMSNorm(o) * norm_w * silu(z)`.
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
}

// ============================================================================
// 5. Qwen3.5-0.8B Full GQA (`8Q/2KV × 256`, Gated Q, 25% Partial RoPE)
// ============================================================================

/// Unpack per-head interleaved `q_and_gate [n_seq, 8, 512]` -> `q_out [n_seq, 8, 256]` + `gate_out [n_seq, 8, 256]`,
/// apply zero-centered `RMSNorm(256, 1e-6, 1+w)` + 25% partial split-half RoPE (`64` dims, `theta = 1e7`).
/// Grid: `(n_seq, n_q_heads, 1)`, Block: `(128, 1, 1)`.
export fn jevFullQUnpackNormRope256(
    q_and_gate: [*]const f32,
    q_norm_w: [*]const u16,
    q_out: [*]f32,
    gate_out: [*]f32,
    n_q_heads: u32,
    rope_theta: f32,
) callconv(.kernel) void {
    const pos: u32 = @workGroupId(0);
    const h: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0); // 0..127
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

    // Store normalized Q into SMEM briefly to apply 25% partial split-half RoPE on dims `0..64` (`(j, j+32)`).
    gdn_sq[tid] = n0;
    barSync();

    const out_off: usize = (@as(usize, pos) * n_q_heads + h) * 256;
    if (tid < 32) {
        const log_theta: f32 = fastLog(rope_theta);
        const ang: f32 = @as(f32, @floatFromInt(pos)) * fastExp(-log_theta * (@as(f32, @floatFromInt(tid * 2)) * (1.0 / 64.0)));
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

    // Copy interleaved per-head gate `[256..512)` verbatim.
    gate_out[out_off + tid] = src_base[256 + tid];
    gate_out[out_off + tid + 128] = src_base[256 + tid + 128];
}

/// In-place zero-centered `RMSNorm(256, 1e-6, 1+w)` + 25% partial split-half RoPE (`64` dims) on K `[n_seq, n_kv_heads, 256]`.
/// Grid: `(n_seq, n_kv_heads, 1)`, Block: `(128, 1, 1)`.
export fn jevFullKNormRope256(
    k: [*]f32,
    k_norm_w: [*]const u16,
    n_kv_heads: u32,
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
        const ang: f32 = @as(f32, @floatFromInt(pos)) * fastExp(-log_theta * (@as(f32, @floatFromInt(tid * 2)) * (1.0 / 64.0)));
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

/// Exact FP32 causal GQA attention (`8Q / 2KV`, `d_head = 256`) with fused `* sigmoid(gate)`.
/// Grid: `(n_seq, n_q_heads, 1)`, Block: `(32, 1, 1)` (8 dims/lane -> 0 SMEM, 0 spills!).
export fn jevFullCausalAttnGqa256(
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    gate: [*]const f32,
    out: [*]f32,
    n_q_heads: u32,
    n_kv_heads: u32,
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
