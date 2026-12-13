//! Pure-Zig NVPTX (`sm_86`) GPU kernels for **Cohere Transcribe 2.0 Nano**
//! (`cohere-transcribe-v2`, `#73`).
//!
//! Strictly compiled only when `-Denable-stt=true` (e.g. `profiles/voice-1m.zon`)
//! so text-only `neutrino-serve` builds compile zero audio PTX/CUBINs.
//!
//! Exported kernels:
//! - `sttConv2dRelu`: 2D standard / depthwise / pointwise convolution + bias + ReLU
//!   for the 8x FastConformer subsampling frontend (`enc.pre.conv.{0,2,3,5,6}`).
//! - `sttRmsNorm`: RMSNorm (`eps = 2^-32`) over `[T, D]`.
//! - `sttQkNormRope`: Per-head RMSNorm (`q_norm`, `k_norm`) + optional 1D RoPE
//!   (`theta = 10000`) for encoder MHSA, decoder GQA self-attn, and cross-attn.
//! - `sttGlu`: Pointwise Gated Linear Unit (`a * sigmoid(b)`) for Conformer `pw1`.
//! - `sttDepthwiseConv1dBnSilu`: Fused Depthwise Conv1D (`k = 9, pad = 4`) +
//!   folded BatchNorm (`scale`, `bias`) + SiLU activation.
//! - `sttSwiglu`: Elementwise SwiGLU (`SiLU(gate + b_g) * (up + b_u)`).
//! - `sttResidualAdd`: Scaled residual addition (`dst += scale * src`, `0.5` for Macaron FFs).
//! - `sttFlashAttn`: Online-softmax FlashAttention supporting bidirectional encoder
//!   MHSA (`d_h=96`), causal decoder GQA (`8Q/4KV, d_h=128`), and cross-attention.
//! - `sttMatmulQ80`: Quantized `Y[M, N] = X[M, K] @ W_q8_0[N, K]^T + bias[N]`.
//! - `sttMatmulQ4K`: Quantized `Y[M, N] = X[M, K] @ W_q4_k[N, K]^T + bias[N]`.
//! - `sttEmbedLookupQ80` / `sttEmbedLookupQ4K`: Single-token dequant from `dec.emb.weight`.

const builtin = @import("builtin");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/audio/stt/kernels.zig is compiled for nvptx64 only");
    }
}

inline fn barSync() void {
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}

inline fn warpSum(val: f32) f32 {
    var acc = val;
    comptime var step: u32 = 1;
    inline while (step < 32) : (step *= 2) {
        const bits: u32 = @bitCast(acc);
        const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
            : [out] "=r" (-> u32),
            : [in] "r" (bits),
              [mask] "r" (step),
        );
        acc += @as(f32, @bitCast(other));
    }
    return acc;
}

inline fn fastLog2(x: f32) f32 {
    return asm volatile ("lg2.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn fastExp2(x: f32) f32 {
    return asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn fastExp(x: f32) f32 {
    const log2e: f32 = 1.4426950408889634;
    return fastExp2(x * log2e);
}

inline fn fastRsqrt(x: f32) f32 {
    return asm volatile ("rsqrt.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn fastSin(x: f32) f32 {
    return asm volatile ("sin.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn fastCos(x: f32) f32 {
    return asm volatile ("cos.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn sigmoid(x: f32) f32 {
    if (x >= 0.0) {
        return 1.0 / (1.0 + fastExp(-x));
    }
    const e = fastExp(x);
    return e / (1.0 + e);
}

inline fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

inline fn readU16Le(ptr: [*]const u8, off: usize) u16 {
    return @as(u16, ptr[off]) | (@as(u16, ptr[off + 1]) << 8);
}

inline fn readU32Le(ptr: [*]const u8, off: usize) u32 {
    return @as(u32, ptr[off]) |
        (@as(u32, ptr[off + 1]) << 8) |
        (@as(u32, ptr[off + 2]) << 16) |
        (@as(u32, ptr[off + 3]) << 24);
}

inline fn f16ToF32(bits: u16) f32 {
    return @as(f32, @as(f16, @bitCast(bits)));
}

// ============================================================================
// 1. Subsampling Conv2D + bias + optional ReLU (`enc.pre.conv.{0,2,3,5,6}`)
// ============================================================================
//
// `inp`: [C_in, H_in, W_in] f32
// `w`:   [C_out, C_in / groups, k_h, k_w] f32 (matches GGML (k_w, k_h, C_in/g, C_out))
// `bias`: [C_out] f32
// `out`: [C_out, H_out, W_out] f32
// Grid: ((C_out * H_out * W_out + 255) / 256, 1, 1), Block: (256, 1, 1).

export fn sttConv2dRelu(
    inp: [*]const f32,
    w: [*]const f32,
    bias: [*]const f32,
    out: [*]f32,
    c_in: u32,
    h_in: u32,
    w_in: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    k_h: u32,
    k_w: u32,
    stride: u32,
    pad: u32,
    groups: u32,
    apply_relu: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const total: u32 = c_out * h_out * w_out;
    if (gid >= total) return;

    const ox: u32 = gid % w_out;
    const tmp: u32 = gid / w_out;
    const oy: u32 = tmp % h_out;
    const oc: u32 = tmp / h_out;

    const c_in_per_g: u32 = c_in / groups;
    const c_out_per_g: u32 = c_out / groups;
    const g: u32 = oc / c_out_per_g;
    const ic_base: u32 = g * c_in_per_g;

    var acc: f32 = bias[oc];
    const w_oc_base: usize = @as(usize, oc) * @as(usize, c_in_per_g) * @as(usize, k_h) * @as(usize, k_w);

    var ic_rel: u32 = 0;
    while (ic_rel < c_in_per_g) : (ic_rel += 1) {
        const ic: u32 = ic_base + ic_rel;
        const in_c_base: usize = @as(usize, ic) * @as(usize, h_in) * @as(usize, w_in);
        const w_ic_base: usize = w_oc_base + @as(usize, ic_rel) * @as(usize, k_h) * @as(usize, k_w);
        var ky: u32 = 0;
        while (ky < k_h) : (ky += 1) {
            const iy_s: i32 = @as(i32, @intCast(oy * stride + ky)) - @as(i32, @intCast(pad));
            if (iy_s < 0 or iy_s >= @as(i32, @intCast(h_in))) continue;
            const iy: u32 = @intCast(iy_s);
            var kx: u32 = 0;
            while (kx < k_w) : (kx += 1) {
                const ix_s: i32 = @as(i32, @intCast(ox * stride + kx)) - @as(i32, @intCast(pad));
                if (ix_s < 0 or ix_s >= @as(i32, @intCast(w_in))) continue;
                const ix: u32 = @intCast(ix_s);
                const iv = inp[in_c_base + @as(usize, iy) * @as(usize, w_in) + ix];
                const wv = w[w_ic_base + @as(usize, ky) * @as(usize, k_w) + kx];
                acc = @mulAdd(f32, iv, wv, acc);
            }
        }
    }

    if (apply_relu != 0) acc = silu(acc);
    out[gid] = acc;
}

// ============================================================================
// 1b. Subsampling Transpose (`[C, T, F] -> [T, C * F]`) for `enc.pre.out`
// ============================================================================
//
// Grid: ((T * C * F + 255) / 256, 1, 1), Block: (256, 1, 1).

export fn sttSubsampleTranspose(
    inp: [*]const f32,
    out: [*]f32,
    channels: u32,
    freq: u32,
    n_frames: u32,
) callconv(.kernel) void {
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const cf: u32 = channels * freq;
    const total: u32 = n_frames * cf;
    if (gid >= total) return;

    const t: u32 = gid / cf;
    const rem: u32 = gid % cf;
    const c: u32 = rem / freq;
    const f: u32 = rem % freq;
    // Input is `[C, T, F]` (Conv2D `[C, H=T, W=F]`); output is `[T, C, F]`.
    const src_idx: usize = (@as(usize, c) * @as(usize, n_frames) + t) * @as(usize, freq) + f;
    out[gid] = inp[src_idx];
}

// ============================================================================
// 2. RMSNorm (`[T, D]`)
// ============================================================================
//
// Grid: (T, 1, 1), Block: (256, 1, 1).

var rms_warp_smem: [8]f32 addrspace(.shared) = undefined;

export fn sttRmsNorm(
    inp: [*]const f32,
    weight: [*]const f32,
    out: [*]f32,
    d_model: u32,
    eps: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const row_off: usize = @as(usize, row) * @as(usize, d_model);

    var sum_sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < d_model) : (i += 256) {
        const v = inp[row_off + i];
        sum_sq = @mulAdd(f32, v, v, sum_sq);
    }
    const ws = warpSum(sum_sq);
    if (lane == 0) rms_warp_smem[warp] = ws;
    barSync();

    var total: f32 = 0.0;
    if (warp == 0) {
        total = if (lane < 8) rms_warp_smem[lane] else 0.0;
        total = warpSum(total);
        if (lane == 0) rms_warp_smem[0] = fastRsqrt(total / @as(f32, @floatFromInt(d_model)) + eps);
    }
    barSync();

    const inv_rms = rms_warp_smem[0];
    var j: u32 = tid;
    while (j < d_model) : (j += 256) {
        out[row_off + j] = inp[row_off + j] * inv_rms * weight[j];
    }
}

// ============================================================================
// 3. Per-head QK-Norm + optional 1D RoPE (in-place on `[T, H, D_h]`)
// ============================================================================
//
// Grid: (T * H, 1, 1), Block: (32, 1, 1) — one warp per (token, head).
// Supports D_h <= 128 (`96` for encoder, `128` for decoder).

export fn sttQkNormRope(
    buf: [*]f32,
    norm_w: [*]const f32,
    n_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    eps: f32,
    rope_theta: f32,
    apply_rope: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const block_id: u32 = @workGroupId(0);
    const lane: u32 = @workItemId(0);
    const t: u32 = block_id / n_heads;
    const base: usize = @as(usize, block_id) * @as(usize, head_dim);

    // 1. Per-head RMSNorm across `head_dim`.
    var sum_sq: f32 = 0.0;
    var i: u32 = lane;
    while (i < head_dim) : (i += 32) {
        const v = buf[base + i];
        sum_sq = @mulAdd(f32, v, v, sum_sq);
    }
    const total = warpSum(sum_sq);
    const inv_rms = fastRsqrt(total / @as(f32, @floatFromInt(head_dim)) + eps);

    var j: u32 = lane;
    while (j < head_dim) : (j += 32) {
        buf[base + j] = buf[base + j] * inv_rms * norm_w[j];
    }

    if (apply_rope == 0) return;

    // Ensure all lanes finish writing normalized values before cross-half RoPE reads.
    asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });

    // 2. Half-split 1D RoPE (NeoX / Cohere style: pairs `(d, d + head_dim/2)`).
    const half: u32 = head_dim >> 1;
    const pos_f: f32 = @floatFromInt(pos_offset + t);
    const inv_dim: f32 = -2.0 / @as(f32, @floatFromInt(head_dim));
    const log2_theta: f32 = fastLog2(rope_theta);

    var d: u32 = lane;
    while (d < half) : (d += 32) {
        const freq = fastExp2(@as(f32, @floatFromInt(d)) * inv_dim * log2_theta);
        const angle = pos_f * freq;
        const c = fastCos(angle);
        const s = fastSin(angle);
        const x0 = buf[base + d];
        const x1 = buf[base + d + half];
        buf[base + d] = x0 * c - x1 * s;
        buf[base + d + half] = x0 * s + x1 * c;
    }
}

// ============================================================================
// 4. Pointwise GLU (`[T, 2*D] -> [T, D]`) for Conformer Conv module `pw1`
// ============================================================================
//
// Grid: ((T * D + 255) / 256, 1, 1), Block: (256, 1, 1).

export fn sttGlu(
    inp: [*]const f32,
    out: [*]f32,
    n_frames: u32,
    d_model: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const total: u32 = n_frames * d_model;
    if (gid >= total) return;

    const t: u32 = gid / d_model;
    const d: u32 = gid % d_model;
    const in_row: usize = @as(usize, t) * @as(usize, d_model * 2);
    const a = inp[in_row + d];
    const b = inp[in_row + d_model + d];
    out[gid] = a * sigmoid(b);
}

// ============================================================================
// 5. Fused Depthwise Conv1D (`k=9, pad=4`) + folded BatchNorm + SiLU
// ============================================================================
//
// `inp`:      [T, D] f32
// `dw_w`:     [D, K] f32 (`enc.blk.*.conv.dw.weight`, GGML `(K, 1, D)`)
// `dw_bias`:  [D] f32
// `bn_scale`: [D] f32 (pre-folded `bn_w / sqrt(bn_var + eps)` at load time)
// `bn_bias`:  [D] f32 (pre-folded `bn_b - bn_mean * bn_scale` at load time)
// `out`:      [T, D] f32
// Grid: ((T * D + 255) / 256, 1, 1), Block: (256, 1, 1).

export fn sttDepthwiseConv1dBnSilu(
    inp: [*]const f32,
    dw_w: [*]const f32,
    dw_bias: [*]const f32,
    bn_scale: [*]const f32,
    bn_bias: [*]const f32,
    out: [*]f32,
    n_frames: u32,
    d_model: u32,
    kernel_size: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const total: u32 = n_frames * d_model;
    if (gid >= total) return;

    const t: u32 = gid / d_model;
    const d: u32 = gid % d_model;
    const pad: i32 = @intCast(kernel_size >> 1);
    const w_base: usize = @as(usize, d) * @as(usize, kernel_size);

    var acc: f32 = dw_bias[d];
    var k: u32 = 0;
    while (k < kernel_size) : (k += 1) {
        const src_t: i32 = @as(i32, @intCast(t)) + @as(i32, @intCast(k)) - pad;
        if (src_t >= 0 and src_t < @as(i32, @intCast(n_frames))) {
            const iv = inp[@as(usize, @intCast(src_t)) * @as(usize, d_model) + d];
            acc = @mulAdd(f32, iv, dw_w[w_base + k], acc);
        }
    }

    const bn = @mulAdd(f32, acc, bn_scale[d], bn_bias[d]);
    out[gid] = silu(bn);
}

// ============================================================================
// 6. Elementwise SwiGLU + Scaled Residual Add
// ============================================================================

export fn sttSwiglu(
    gate: [*]const f32,
    up: [*]const f32,
    out: [*]f32,
    n_elems: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (gid >= n_elems) return;
    out[gid] = silu(gate[gid]) * up[gid];
}

export fn sttResidualAdd(
    dst: [*]f32,
    src: [*]const f32,
    scale: f32,
    n_elems: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (gid >= n_elems) return;
    dst[gid] = @mulAdd(f32, src[gid], scale, dst[gid]);
}

// ============================================================================
// 7. Online-softmax FlashAttention (Encoder MHSA, Decoder Causal GQA, Cross-Attn)
// ============================================================================
//
// `q`: [T_q, n_heads, head_dim] f32
// `k`: [T_kv, n_kv_heads, head_dim] f32
// `v`: [T_kv, n_kv_heads, head_dim] f32
// `out`: [T_q, n_heads, head_dim] f32
// Grid: (T_q * n_heads, 1, 1), Block: (32, 1, 1) — one warp per (q_pos, head).
// Supports `head_dim <= 128` with zero shared-memory overhead (4 regs/lane).

export fn sttFlashAttn(
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    out: [*]f32,
    t_q: u32,
    t_kv: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    q_pos_offset: u32,
    causal: u32,
    scale: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const block_id: u32 = @workGroupId(0);
    const lane: u32 = @workItemId(0);
    const qi: u32 = block_id / n_heads;
    if (qi >= t_q) return;
    const h: u32 = block_id % n_heads;
    const kv_h: u32 = h / (n_heads / n_kv_heads);

    const q_base: usize = @as(usize, block_id) * @as(usize, head_dim);
    const kv_stride: usize = @as(usize, n_kv_heads) * @as(usize, head_dim);
    const kv_head_off: usize = @as(usize, kv_h) * @as(usize, head_dim);

    // Cache Q slice in up to 4 registers per lane (32 * 4 = 128 floats max).
    var q_reg: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    var acc: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    inline for (0..4) |r| {
        const d: u32 = lane + @as(u32, @intCast(r)) * 32;
        if (d < head_dim) q_reg[r] = q[q_base + d];
    }

    const kv_end: u32 = if (causal != 0) @min(t_kv, q_pos_offset + qi + 1) else t_kv;
    var m_max: f32 = -1.0e30;
    var l_sum: f32 = 0.0;

    var kj: u32 = 0;
    while (kj < kv_end) : (kj += 1) {
        const k_base: usize = @as(usize, kj) * kv_stride + kv_head_off;
        var dot: f32 = 0.0;
        inline for (0..4) |r| {
            const d: u32 = lane + @as(u32, @intCast(r)) * 32;
            if (d < head_dim) dot = @mulAdd(f32, q_reg[r], k[k_base + d], dot);
        }
        const score = warpSum(dot) * scale;

        const m_new = @max(m_max, score);
        const alpha = fastExp(m_max - m_new);
        const p = fastExp(score - m_new);
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = m_new;

        inline for (0..4) |r| {
            const d: u32 = lane + @as(u32, @intCast(r)) * 32;
            if (d < head_dim) {
                acc[r] = @mulAdd(f32, acc[r], alpha, p * v[k_base + d]);
            }
        }
    }

    const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    inline for (0..4) |r| {
        const d: u32 = lane + @as(u32, @intCast(r)) * 32;
        if (d < head_dim) out[q_base + d] = acc[r] * inv_l;
    }
}

// ============================================================================
// 8. Quantized MatMul: raw GGML `Q8_0` (`34 B / 32 elems`)
// ============================================================================
//
// `x`:    [M, K] f32 (K % 32 == 0)
// `w`:    [N, K/32 * 34] u8 (raw GGML Q8_0 rows — zero host repacking!)
// `bias`: nullable [N] f32 (`has_bias != 0`)
// `y`:    [M, N] f32
// Grid: ((N + 3) / 4, M, 1), Block: (128, 1, 1) — 4 warps = 4 output columns/CTA.

export fn sttMatmulQ80(
    x: [*]const f32,
    w: [*]const u8,
    bias: [*]const f32,
    y: [*]f32,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    has_bias: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const col: u32 = @workGroupId(0) * 4 + warp;
    const row: u32 = @workGroupId(1);
    if (col >= n_cols or row >= m_rows) return;

    const n_blocks: u32 = k_dim >> 5;
    const row_bytes: usize = @as(usize, n_blocks) * 34;
    const w_row = w + @as(usize, col) * row_bytes;
    const x_row = x + @as(usize, row) * @as(usize, k_dim);

    var acc: f32 = 0.0;
    var blk: u32 = 0;
    while (blk < n_blocks) : (blk += 1) {
        const b_ptr = w_row + @as(usize, blk) * 34;
        const d_scale = f16ToF32(readU16Le(b_ptr, 0));
        const q_val: i8 = @bitCast(b_ptr[2 + lane]);
        const xv = x_row[@as(usize, blk) * 32 + lane];
        acc = @mulAdd(f32, xv * @as(f32, @floatFromInt(q_val)), d_scale, acc);
    }

    const sum = warpSum(acc);
    if (lane == 0) {
        const b = if (has_bias != 0) bias[col] else 0.0;
        y[@as(usize, row) * @as(usize, n_cols) + col] = sum + b;
    }
}

// ============================================================================
// 9. Quantized MatMul: raw GGML `Q4_K` (`144 B / 256 elems`)
// ============================================================================
//
// `x`:    [M, K] f32 (K % 256 == 0)
// `w`:    [N, K/256 * 144] u8 (raw GGML Q4_K rows — zero host repacking!)
// `bias`: nullable [N] f32 (`has_bias != 0`)
// `y`:    [M, N] f32
// Grid: ((N + 3) / 4, M, 1), Block: (128, 1, 1) — 4 warps = 4 output columns/CTA.

inline fn decodeQ4KScaleMin(hdr0: u32, hdr1: u32, hdr2: u32, hdr3: u32, sub32: u32) struct { scale: f32, min: f32 } {
    const d = f16ToF32(@truncate(hdr0));
    const dmin = f16ToF32(@truncate(hdr0 >> 16));
    var sc: u32 = undefined;
    var mn: u32 = undefined;
    if (sub32 < 4) {
        const sh: u5 = @intCast(8 * sub32);
        sc = (hdr1 >> sh) & 63;
        mn = (hdr2 >> sh) & 63;
    } else {
        const sh: u5 = @intCast(8 * (sub32 - 4));
        const b_hi = (hdr3 >> sh) & 0xff;
        const b_s = (hdr1 >> sh) & 0xff;
        const b_m = (hdr2 >> sh) & 0xff;
        sc = (b_hi & 0x0f) | ((b_s >> 6) << 4);
        mn = (b_hi >> 4) | ((b_m >> 6) << 4);
    }
    return .{
        .scale = d * @as(f32, @floatFromInt(sc)),
        .min = dmin * @as(f32, @floatFromInt(mn)),
    };
}

export fn sttMatmulQ4K(
    x: [*]const f32,
    w: [*]const u8,
    bias: [*]const f32,
    y: [*]f32,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    has_bias: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const col: u32 = @workGroupId(0) * 4 + warp;
    const row: u32 = @workGroupId(1);
    if (col >= n_cols or row >= m_rows) return;

    const n_blocks: u32 = k_dim >> 8;
    const row_bytes: usize = @as(usize, n_blocks) * 144;
    const w_row = w + @as(usize, col) * row_bytes;
    const x_row = x + @as(usize, row) * @as(usize, k_dim);

    var acc: f32 = 0.0;
    var blk: u32 = 0;
    while (blk < n_blocks) : (blk += 1) {
        const b_ptr = w_row + @as(usize, blk) * 144;
        const hdr0 = readU32Le(b_ptr, 0);
        const hdr1 = readU32Le(b_ptr, 4);
        const hdr2 = readU32Le(b_ptr, 8);
        const hdr3 = readU32Le(b_ptr, 12);
        const qs = b_ptr + 16;

        // 4 pairs of 32-element sub-blocks (low nibble = sub 2p, high nibble = sub 2p+1).
        inline for (0..4) |p| {
            const p_u32: u32 = @intCast(p);
            const byte_val = qs[p * 32 + lane];
            const lo_q: f32 = @floatFromInt(byte_val & 0x0f);
            const hi_q: f32 = @floatFromInt(byte_val >> 4);
            const sm_lo = decodeQ4KScaleMin(hdr0, hdr1, hdr2, hdr3, p_u32 * 2);
            const sm_hi = decodeQ4KScaleMin(hdr0, hdr1, hdr2, hdr3, p_u32 * 2 + 1);
            const x_base: usize = @as(usize, blk) * 256 + p * 64 + lane;
            const w_lo = sm_lo.scale * lo_q - sm_lo.min;
            const w_hi = sm_hi.scale * hi_q - sm_hi.min;
            acc = @mulAdd(f32, x_row[x_base], w_lo, acc);
            acc = @mulAdd(f32, x_row[x_base + 32], w_hi, acc);
        }
    }

    const sum = warpSum(acc);
    if (lane == 0) {
        const b = if (has_bias != 0) bias[col] else 0.0;
        y[@as(usize, row) * @as(usize, n_cols) + col] = sum + b;
    }
}

// ============================================================================
// 10. Single-token tied embedding lookup (`dec.emb.weight`, Q8_0 / Q4_K)
// ============================================================================

export fn sttEmbedLookupQ80(
    emb_w: [*]const u8,
    out: [*]f32,
    tok_id: u32,
    d_model: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (gid >= d_model) return;
    const n_blocks: usize = @as(usize, d_model >> 5);
    const row_ptr = emb_w + @as(usize, tok_id) * n_blocks * 34;
    const blk: usize = gid >> 5;
    const sub: usize = gid & 31;
    const b_ptr = row_ptr + blk * 34;
    const d_scale = f16ToF32(readU16Le(b_ptr, 0));
    const q_val: i8 = @bitCast(b_ptr[2 + sub]);
    out[gid] = @as(f32, @floatFromInt(q_val)) * d_scale;
}

export fn sttEmbedLookupQ4K(
    emb_w: [*]const u8,
    out: [*]f32,
    tok_id: u32,
    d_model: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (gid >= d_model) return;
    const n_blocks: usize = @as(usize, d_model >> 8);
    const row_ptr = emb_w + @as(usize, tok_id) * n_blocks * 144;
    const blk: usize = gid >> 8;
    const elem: u32 = gid & 255;
    const b_ptr = row_ptr + blk * 144;
    const hdr0 = readU32Le(b_ptr, 0);
    const hdr1 = readU32Le(b_ptr, 4);
    const hdr2 = readU32Le(b_ptr, 8);
    const hdr3 = readU32Le(b_ptr, 12);
    const p: u32 = elem >> 6;
    const in_pair: u32 = elem & 63;
    const is_hi: u32 = in_pair >> 5;
    const lane: u32 = in_pair & 31;
    const byte_val = b_ptr[16 + p * 32 + lane];
    const q_nib: f32 = @floatFromInt(if (is_hi != 0) (byte_val >> 4) else (byte_val & 0x0f));
    const sm = decodeQ4KScaleMin(hdr0, hdr1, hdr2, hdr3, p * 2 + is_hi);
    out[gid] = sm.scale * q_nib - sm.min;
}
