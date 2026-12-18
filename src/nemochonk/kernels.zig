//! Pure-Zig NVPTX (`sm_86`) kernels for Mistral Large 5 / NemoChonk-Nano-95B-A7B (`#116`).
//!
//! Covers every operation of the 40-block hybrid architecture:
//!   - 3-stream Wide Residual fused read + RMSNorm + Q8_0 activation quant
//!   - 3-stream Wide Residual write (with optional extra update for Shortcut MoE)
//!   - Warp-coalesced `Q8_0` GEMV (`LDG.E.128` + `dp4a.s32.s32`) with optional
//!     fused `clamped_relu2(16.0)`
//!   - Gated DeltaProduct (GDP, `H=3` Householder updates, `24` heads, FP32 state,
//!     `norm_before_gate=False` gated RMSNorm + Q8_0 output quant)
//!   - NoPE Sparse MQA (`16` Q / `1` KV heads, `head_dim=256`, `scale=1/sqrt(256)`)
//!     + 4-head Lightning Indexer for `ctx > 2048`
//!   - Normalized Sigmoid + `router_biases` top-10 router (`routed_scale=3.16`)
//!   - OCP `MXFP4` (`even=lo, odd=hi` E2M1 + UE8M0 block-32) hot-expert `w1` & `w2`
//!     kernels via `prmt.b32` LUT + `dp4a.s32.s32` (zero repacking from safetensors)
//!   - Routed epilogue (GPU + CPU partial sum + latent RMSNorm + Q8_0 quant)
//!   - Two-stage FP32 logits argmax (`262,144` vocab)
//!
//! All barriers (`prim.barSync`) stay strictly outside divergent branches to
//! prevent NVPTX tail-duplication deadlocks on `sm_86`.

const prim = @import("prim");

inline fn dp4a(a: u32, b: u32, acc: i32) i32 {
    return asm ("dp4a.s32.s32 %[out], %[a], %[b], %[c];"
        : [out] "=r" (-> i32),
        : [a] "r" (a),
          [b] "r" (b),
          [c] "r" (acc),
    );
}

inline fn permute(a: u32, b: u32, sel: u32) u32 {
    return asm volatile ("prmt.b32 %[out], %[a], %[b], %[sel];"
        : [out] "=r" (-> u32),
        : [a] "r" (a),
          [b] "r" (b),
          [sel] "r" (sel),
    );
}

/// Decodes 4 consecutive OCP MXFP4 nibbles (`even=lo, odd=hi`) in low 16 bits
/// of `codes` into 4 doubled signed E2M1 `i8` bytes packed in a `u32`.
inline fn decodeMxfp4x4(codes: u32) u32 {
    const index = codes & 0x7777;
    const plus = permute(0x03020100, 0x0c080604, index);
    const minus = permute(0xfdfeff00, 0xf4f8fafc, index);
    return permute(plus, minus, 0x3210 | ((codes & 0x8888) >> 1));
}

/// Exact UE8M0 half-scale `0.5 * 2^(e - 127)` for doubled E2M1 integer LUT.
inline fn e8m0HalfScale(e: u32) f32 {
    if (e == 0 or e == 255) return 0.0;
    if (e == 1) return @bitCast(@as(u32, 0x00400000)); // 2^-128 subnormal
    return @bitCast((e - 1) << 23);
}

inline fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + prim.fastExp(-x));
}

inline fn siluF32(x: f32) f32 {
    return x * sigmoidF32(x);
}

inline fn softplusF32(x: f32) f32 {
    if (x > 20.0) return x;
    return prim.fastLog(1.0 + prim.fastExp(x));
}

/// Exact Mistral ML5 `clamped_relu2(x, 16.0) = relu(bf16(16.0 * tanh(x / 16.0)))^2`.
inline fn clampedRelu2(x: f32) f32 {
    if (x <= 0.0) return 0.0;
    const z = @min(x * (1.0 / 16.0), 10.0);
    const em2z = prim.fastExp(-2.0 * z);
    const t = (1.0 - em2z) / (1.0 + em2z);
    const c = prim.bf16ToF32(prim.f32ToBf16(16.0 * t));
    return c * c;
}

inline fn pack4i8(v0: i8, v1: i8, v2: i8, v3: i8) u32 {
    const b0: u32 = @as(u8, @bitCast(v0));
    const b1: u32 = @as(u8, @bitCast(v1));
    const b2: u32 = @as(u8, @bitCast(v2));
    const b3: u32 = @as(u8, @bitCast(v3));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

inline fn quantF32ToI8(v: f32, inv_scale: f32) i8 {
    const s = v * inv_scale;
    const r = @round(s);
    const c = @max(-127.0, @min(127.0, r));
    return @intFromFloat(c);
}

// ---- 1. Wide Residual Read + RMSNorm + Q8_0 Quantization --------------------

var smem_wr_reduce: [32]f32 addrspace(.shared) = undefined;
var smem_wr_buf: [3072]f32 addrspace(.shared) = undefined;

/// Fused 3-stream Wide Residual read -> RMSNorm(3072, eps=1e-5) -> FP32 + Q8_0.
/// Grid: `(1, 1, 1)` (or `(2, 1, 1)` to fuse mixer + shortcut reads in 1 launch),
/// Block: `(256, 1, 1)`.
export fn wideReadNormQ8Kernel(
    streams: [*]const f32, // [3 * 3072]
    read_logit: [*]const f32, // [3]
    norm_w: [*]const f32, // [3072]
    out_f32: [*]f32, // [3072]
    out_q8: [*]u32, // [3072 / 4 = 768] packed i8
    out_sc: [*]f32, // [3072 / 32 = 96]
    eps: f32,
) callconv(.kernel) void {
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;

    const r0 = sigmoidF32(read_logit[0]);
    const r1 = sigmoidF32(read_logit[1]);
    const r2 = sigmoidF32(read_logit[2]);

    // 3072 / 256 = 12 elements per thread
    var sq_sum: f32 = 0.0;
    var i: u32 = tid;
    while (i < 3072) : (i += 256) {
        const m = r0 * streams[i] + r1 * streams[3072 + i] + r2 * streams[6144 + i];
        // Match PyTorch BF16 cast before RMSNorm
        const m_bf = prim.bf16ToF32(prim.f32ToBf16(m));
        smem_wr_buf[i] = m_bf;
        sq_sum = @mulAdd(f32, m_bf, m_bf, sq_sum);
    }

    const w_sq = prim.warpSum(sq_sum);
    if (lane == 0) smem_wr_reduce[warp] = w_sq;
    prim.barSync();

    var total_sq: f32 = 0.0;
    if (warp == 0) {
        const v: f32 = if (lane < 8) smem_wr_reduce[lane] else 0.0;
        total_sq = prim.warpSum(v);
        if (lane == 0) smem_wr_reduce[0] = prim.fastRsqrt(total_sq * (1.0 / 3072.0) + eps);
    }
    prim.barSync();

    const rstd = smem_wr_reduce[0];

    // Write normalized FP32 and quantize each 32-element block per warp (96 blocks / 8 warps = 12 blocks/warp)
    var blk: u32 = warp;
    while (blk < 96) : (blk += 8) {
        const elem = blk * 32 + lane;
        const val = prim.bf16ToF32(prim.f32ToBf16(smem_wr_buf[elem] * rstd)) * norm_w[elem];
        out_f32[elem] = val;
        const amax = prim.warpMax(@abs(val));
        const sc = amax * (1.0 / 127.0);
        const inv = if (sc > 0.0) 1.0 / sc else 0.0;
        if (lane == 0) out_sc[blk] = sc;
        const q = quantF32ToI8(val, inv);
        // Gather 4 lanes into 1 u32 using warp shuffles (lane 0,4,8,... writes)
        const q0: i8 = q;
        const q1: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 1));
        const q2: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 2));
        const q3: i8 = @truncate(prim.shflBflyI32(@as(i32, q2), 1));
        if ((lane & 3) == 0) {
            out_q8[blk * 8 + (lane >> 2)] = pack4i8(q0, q1, q2, q3);
        }
    }
}

/// 3-stream Wide Residual write: `stream[s] = stream[s] * ret[s] + upd * wr[s]`.
/// Grid: `(12, 1, 1)`, Block: `(256, 1, 1)` (covers `3072` dims).
export fn wideWriteKernel(
    streams: [*]f32, // [3 * 3072]
    update: [*]const f32, // [3072]
    extra: [*]const f32, // [3072] (ignored when has_extra == 0)
    write_logit: [*]const f32, // [3]
    ret_logit: [*]const f32, // [3]
    has_extra: u32,
) callconv(.kernel) void {
    const idx = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= 3072) return;

    const u = if (has_extra != 0) update[idx] + extra[idx] else update[idx];
    inline for (0..3) |s| {
        const w = sigmoidF32(write_logit[s]) * 2.0;
        const r = 1.0 - 0.1 * sigmoidF32(-ret_logit[s]);
        const cur = streams[s * 3072 + idx];
        const next = @mulAdd(f32, cur, r, u * w);
        streams[s * 3072 + idx] = prim.bf16ToF32(prim.f32ToBf16(next));
    }
}

// ---- 2. Generic FP32 -> Q8_0 Quantizer -------------------------------------

/// Quantizes `src [n]` (`n` multiple of 32) into `(out_q8 [n/4] u32, out_sc [n/32] f32)`.
/// Grid: `(ceil(n / 256), 1, 1)`, Block: `(256, 1, 1)` (8 warps = 8 blocks/CTA).
export fn quantizeQ8Kernel(
    src: [*]const f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    n_elems: u32,
) callconv(.kernel) void {
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const blk = @workGroupId(0) * 8 + warp;
    if (blk * 32 >= n_elems) return;

    const val = src[blk * 32 + lane];
    const amax = prim.warpMax(@abs(val));
    const sc = amax * (1.0 / 127.0);
    const inv = if (sc > 0.0) 1.0 / sc else 0.0;
    if (lane == 0) out_sc[blk] = sc;

    const q = quantF32ToI8(val, inv);
    const q1: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 1));
    const q2: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 2));
    const q3: i8 = @truncate(prim.shflBflyI32(@as(i32, q2), 1));
    if ((lane & 3) == 0) {
        out_q8[blk * 8 + (lane >> 2)] = pack4i8(q, q1, q2, q3);
    }
}

// ---- 3. Warp-Coalesced Q8_0 GEMV (LDG.E.128 + dp4a) -------------------------

/// Computes `out[row] = act(dot(W_q8[row], x_q8))` for `row in 0..n_rows`.
/// `W_q8` uses `q8_0_rows` device layout per row: `k_cols` signed `i8` bytes
/// followed by `k_cols / 32` `f16` scales (`row_bytes = k_cols + k_cols / 16`).
/// `act_mode`: `0` = linear, `1` = `clamped_relu2(16.0)`.
/// Grid: `(ceil(n_rows / 4), 1, 1)`, Block: `(128, 1, 1)` (4 warps = 4 rows/CTA).
export fn gemvQ8Kernel(
    w_base: [*]const u8,
    x_q8: [*]const u32, // [k_cols / 4]
    x_sc: [*]const f32, // [k_cols / 32]
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    act_mode: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    if (row >= n_rows) return;

    const n_blocks = k_cols >> 5;
    const row_bytes: usize = @as(usize, k_cols) + @as(usize, n_blocks) * 2;
    const row_ptr = w_base + @as(usize, row) * row_bytes;
    const w_scales: [*]const u16 = @ptrCast(@alignCast(row_ptr + k_cols));
    const x_bytes: [*]const u8 = @ptrCast(x_q8);

    // Each lane owns strides of 32 blocks (each block = 32 bytes = 2 x LDG.E.128!)
    var acc: f32 = 0.0;
    var blk: u32 = lane;
    while (blk < n_blocks) : (blk += 32) {
        const boff = @as(usize, blk) * 32;
        const w0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff))).*;
        const w1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff + 16))).*;
        const x0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(x_bytes + boff))).*;
        const x1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(x_bytes + boff + 16))).*;
        const ws = prim.f16ToF32(w_scales[blk]);
        const xs = x_sc[blk];
        var s: i32 = 0;
        inline for (0..4) |j| s = dp4a(w0[j], x0[j], s);
        inline for (0..4) |j| s = dp4a(w1[j], x1[j], s);
        acc = @mulAdd(f32, @floatFromInt(s), ws * xs, acc);
    }

    const total = prim.warpSum(acc);
    if (lane == 0) {
        out[row] = if (act_mode == 1) clampedRelu2(total) else total;
    }
}

// ---- 4. Gated DeltaProduct (GDP, H=3 Householder updates) -------------------

/// Causal Conv1d (`kernel_size=4`, no bias) + SiLU over `16896` channels (`q|k|v`).
/// Updates `conv_state [16896, 3]` in place and writes `qkv_act [16896]`.
/// Grid: `(66, 1, 1)`, Block: `(256, 1, 1)`.
export fn gdpConvSiluKernel(
    q_raw: [*]const f32, // [3072]
    k_raw: [*]const f32, // [9216]
    v_raw: [*]const f32, // [4608]
    conv_state: [*]f32, // [16896 * 3]
    conv_w: [*]const f32, // [16896 * 4]
    qkv_act: [*]f32, // [16896]
) callconv(.kernel) void {
    const ch = @workGroupId(0) * 256 + @workItemId(0);
    if (ch >= 16896) return;

    const x_cur = if (ch < 3072)
        q_raw[ch]
    else if (ch < 3072 + 9216)
        k_raw[ch - 3072]
    else
        v_raw[ch - (3072 + 9216)];

    const sb = ch * 3;
    const s0 = conv_state[sb + 0];
    const s1 = conv_state[sb + 1];
    const s2 = conv_state[sb + 2];
    conv_state[sb + 0] = s1;
    conv_state[sb + 1] = s2;
    conv_state[sb + 2] = x_cur;

    const wb = ch * 4;
    const sum = s0 * conv_w[wb + 0] + s1 * conv_w[wb + 1] + s2 * conv_w[wb + 2] + x_cur * conv_w[wb + 3];
    qkv_act[ch] = prim.bf16ToF32(prim.f32ToBf16(siluF32(sum)));
}

var smem_gdp_red: [4]f32 addrspace(.shared) = undefined;
var smem_gdp_scalars: [4]f32 addrspace(.shared) = undefined; // [alpha, beta0, beta1, beta2]
var smem_gdp_out: [64]f32 addrspace(.shared) = undefined;

inline fn blockSum128(val: f32, tid: u32) f32 {
    const lane = tid & 31;
    const warp = tid >> 5;
    const ws = prim.warpSum(val);
    if (lane == 0) smem_gdp_red[warp] = ws;
    prim.barSync();
    const total = smem_gdp_red[0] + smem_gdp_red[1] + smem_gdp_red[2] + smem_gdp_red[3];
    prim.barSync();
    return total;
}

/// Fused GDP Delta-Rule (H=3 Householder) + `RMSNormGated(norm_before_gate=False, group=64, silu)`.
/// Grid: `(24, 1, 1)` (1 CTA per head), Block: `(128, 1, 1)` (1 thread per `k_dim=128`).
/// 100% coalesced FP32 `S[24, 64, 128]` accesses, ~24 registers, 0 spills.
export fn gdpDeltaNormKernel(
    qkv_act: [*]const f32, // [16896] = q[24,128] | k[24,3,128] | v[24,3,64]
    gate: [*]const f32, // [24 * 64 = 1536]
    decay_logit: [*]const f32, // [24]
    beta_logit: [*]const f32, // [24 * 3 = 72]
    a_log: [*]const f32, // [24]
    dt_bias: [*]const f32, // [24]
    o_norm_w: [*]const f32, // [1536]
    ssm_state: [*]f32, // [24 * 64 * 128] FP32
    out_normed: [*]f32, // [1536]
    eps: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const tid = @workItemId(0); // 0..127 (k dimension!)

    // Compute alpha and beta[0..2] in thread 0
    if (tid == 0) {
        const log_decay = -prim.fastExp(a_log[h]) * softplusF32(decay_logit[h] + dt_bias[h]);
        smem_gdp_scalars[0] = prim.fastExp(log_decay);
        smem_gdp_scalars[1] = sigmoidF32(beta_logit[h * 3 + 0]);
        smem_gdp_scalars[2] = sigmoidF32(beta_logit[h * 3 + 1]);
        smem_gdp_scalars[3] = sigmoidF32(beta_logit[h * 3 + 2]);
    }

    // Load q and k[0..2] for this head and L2-normalize (FLA eps=1e-6)
    const q_raw = qkv_act[h * 128 + tid];
    const k_base = 3072 + h * 384;
    const k0_raw = qkv_act[k_base + 0 * 128 + tid];
    const k1_raw = qkv_act[k_base + 1 * 128 + tid];
    const k2_raw = qkv_act[k_base + 2 * 128 + tid];

    const q_norm = q_raw * prim.fastRsqrt(blockSum128(q_raw * q_raw, tid) + 1e-6) * 0.08838834764831845; // 1/sqrt(128)
    const k0 = k0_raw * prim.fastRsqrt(blockSum128(k0_raw * k0_raw, tid) + 1e-6);
    const k1 = k1_raw * prim.fastRsqrt(blockSum128(k1_raw * k1_raw, tid) + 1e-6);
    const k2 = k2_raw * prim.fastRsqrt(blockSum128(k2_raw * k2_raw, tid) + 1e-6);

    const alpha = smem_gdp_scalars[0];
    const beta0 = smem_gdp_scalars[1];
    const beta1 = smem_gdp_scalars[2];
    const beta2 = smem_gdp_scalars[3];

    const v_base = 3072 + 9216 + h * 192;
    const s_head = ssm_state + h * 64 * 128;

    // Loop over v = 0..63: 1 coalesced 128-thread FP32 load/store per row!
    var v_idx: u32 = 0;
    while (v_idx < 64) : (v_idx += 1) {
        const s_row = s_head + v_idx * 128;
        var s = s_row[tid] * alpha;

        // Householder update 0
        const vp0 = blockSum128(s * k0, tid);
        const d0 = beta0 * (qkv_act[v_base + 0 * 64 + v_idx] - vp0);
        s = @mulAdd(f32, d0, k0, s);

        // Householder update 1
        const vp1 = blockSum128(s * k1, tid);
        const d1 = beta1 * (qkv_act[v_base + 1 * 64 + v_idx] - vp1);
        s = @mulAdd(f32, d1, k1, s);

        // Householder update 2
        const vp2 = blockSum128(s * k2, tid);
        const d2 = beta2 * (qkv_act[v_base + 2 * 64 + v_idx] - vp2);
        s = @mulAdd(f32, d2, k2, s);

        s_row[tid] = s;
        const o_val = blockSum128(s * q_norm, tid);
        if (tid == 0) smem_gdp_out[v_idx] = o_val;
    }

    prim.barSync();

    // RMSNormGated with norm_before_gate=False (Mamba2 style): RMSNorm(out * silu(gate)) * o_norm_w
    const g_val: f32 = if (tid < 64) smem_gdp_out[tid] * siluF32(gate[h * 64 + tid]) else 0.0;
    const sq_sum = blockSum128(g_val * g_val, tid);
    const rstd = prim.fastRsqrt(sq_sum * (1.0 / 64.0) + eps);
    if (tid < 64) {
        const normed = prim.bf16ToF32(prim.f32ToBf16(g_val * rstd)) * o_norm_w[h * 64 + tid];
        out_normed[h * 64 + tid] = normed;
    }
}

// ---- 5. NoPE Sparse MQA (16 Q / 1 KV, head_dim=256) -------------------------

var smem_mqa_red: [8]f32 addrspace(.shared) = undefined;

inline fn blockSum256(val: f32, tid: u32) f32 {
    const lane = tid & 31;
    const warp = tid >> 5;
    const ws = prim.warpSum(val);
    if (lane == 0) smem_mqa_red[warp] = ws;
    prim.barSync();
    var total: f32 = 0.0;
    inline for (0..8) |w| total += smem_mqa_red[w];
    prim.barSync();
    return total;
}

/// Appends new `(k, v)` into F16 KV cache at `pos`, then computes causal NoPE MQA
/// (`16` Q heads, `1` KV head, `head_dim=256`, `scale=1/16`) using online softmax.
/// When `n_sel > 0` (`pos >= 2048`), attends over `sel_pos[0..n_sel]`; otherwise
/// attends densely over `0..pos` (exact match to DSA `topk=2048`!).
/// Grid: `(16, 1, 1)` (1 CTA per Q head), Block: `(256, 1, 1)` (1 thread per dim).
export fn mqaAttnKernel(
    q_in: [*]const f32, // [16 * 256]
    k_in: [*]const f32, // [256]
    v_in: [*]const f32, // [256]
    k_cache: [*]u16, // [max_ctx * 256] F16
    v_cache: [*]u16, // [max_ctx * 256] F16
    sel_pos: [*]const u32, // [2048] (used when n_sel > 0)
    out: [*]f32, // [16 * 256]
    pos: u32,
    n_sel: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const tid = @workItemId(0); // 0..255

    // Write current token's K and V into cache (only CTA 0 writes, then wait isn't needed
    // if we also read k_in/v_in directly for t == pos!).
    if (h == 0) {
        const k_f16: f16 = @floatCast(k_in[tid]);
        const v_f16: f16 = @floatCast(v_in[tid]);
        k_cache[@as(usize, pos) * 256 + tid] = @bitCast(k_f16);
        v_cache[@as(usize, pos) * 256 + tid] = @bitCast(v_f16);
    }

    const q_val = q_in[h * 256 + tid] * 0.0625; // 1 / sqrt(256) = 1/16
    const total_steps = if (n_sel > 0) n_sel else (pos + 1);

    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: f32 = 0.0;

    var step: u32 = 0;
    while (step < total_steps) : (step += 1) {
        const t = if (n_sel > 0) sel_pos[step] else step;
        const kt = if (t == pos) k_in[tid] else prim.f16ToF32(k_cache[@as(usize, t) * 256 + tid]);
        const vt = if (t == pos) v_in[tid] else prim.f16ToF32(v_cache[@as(usize, t) * 256 + tid]);

        const score = blockSum256(q_val * kt, tid);
        const new_max = @max(m_max, score);
        const alpha = prim.fastExp(m_max - new_max);
        const p = prim.fastExp(score - new_max);
        acc = @mulAdd(f32, acc, alpha, p * vt);
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = new_max;
    }

    const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    out[h * 256 + tid] = prim.bf16ToF32(prim.f32ToBf16(acc * inv_l));
}

// ---- 6. Router Top-10 (Normalized Sigmoid + router_biases * 3.16) -----------

var smem_rt_scores: [512]f32 addrspace(.shared) = undefined;
var smem_rt_keys: [512]f32 addrspace(.shared) = undefined;
var smem_rt_val: [16]f32 addrspace(.shared) = undefined;
var smem_rt_idx: [16]u32 addrspace(.shared) = undefined;
var smem_rt_top_w: [10]f32 addrspace(.shared) = undefined;

/// Computes top-10 experts from FP32 `logits[512]` + `router_biases[512]`.
/// Grid: `(1, 1, 1)`, Block: `(512, 1, 1)`.
export fn routerTopkKernel(
    logits: [*]const f32, // [512]
    biases: [*]const f32, // [512]
    out_ids: [*]u32, // [10]
    out_weights: [*]f32, // [10]
    routed_scale: f32,
) callconv(.kernel) void {
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;

    const sc = sigmoidF32(logits[tid]);
    smem_rt_scores[tid] = sc;
    smem_rt_keys[tid] = sc + biases[tid];
    prim.barSync();

    // 10 iterations of block argmax over 512 keys (all 512 threads participate in every barSync!)
    var k: u32 = 0;
    while (k < 10) : (k += 1) {
        var best_v = smem_rt_keys[tid];
        var best_i = tid;

        // Warp argmax reduction
        comptime var step: u32 = 16;
        inline while (step >= 1) : (step /= 2) {
            const ov = prim.shflBflyF32(best_v, step);
            const oi: u32 = @bitCast(prim.shflBflyI32(@bitCast(best_i), step));
            if (ov > best_v or (ov == best_v and oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            smem_rt_val[warp] = best_v;
            smem_rt_idx[warp] = best_i;
        }
        prim.barSync();

        if (tid == 0) {
            var gv = smem_rt_val[0];
            var gi = smem_rt_idx[0];
            var w: u32 = 1;
            while (w < 16) : (w += 1) {
                const v = smem_rt_val[w];
                const idx = smem_rt_idx[w];
                if (v > gv or (v == gv and idx < gi)) {
                    gv = v;
                    gi = idx;
                }
            }
            out_ids[k] = gi;
            smem_rt_top_w[k] = smem_rt_scores[gi];
            smem_rt_keys[gi] = -1e30;
        }
        prim.barSync();
    }

    if (tid == 0) {
        var sum: f32 = 0.0;
        var j: u32 = 0;
        while (j < 10) : (j += 1) sum += smem_rt_top_w[j];
        const factor = if (sum > 0.0) routed_scale / sum else 0.0;
        j = 0;
        while (j < 10) : (j += 1) out_weights[j] = smem_rt_top_w[j] * factor;
    }
}

// ---- 7. OCP MXFP4 Hot-Expert Kernels (GPU Slab Cache) -----------------------
//
// Each GPU expert slab holds one complete expert verbatim from safetensors:
//   [0 .. 1,572,864)           w1.weight       [4096, 384]  u8
//   [1,572,864 .. 1,671,168)   w1.weight_scale [4096, 24]   u8
//   [1,671,168 .. 3,244,032)   w2.weight       [768, 2048]  u8
//   [3,244,032 .. 3,342,336)   w2.weight_scale [768, 128]   u8
// Total slab bytes = 3,342,336 B (exact multiple of 256 bytes!).

const slab_w1_q_off: usize = 0;
const slab_w1_s_off: usize = 4096 * 384;
const slab_w2_q_off: usize = 4096 * 384 + 4096 * 24;
const slab_w2_s_off: usize = 4096 * 384 + 4096 * 24 + 768 * 2048;
const slab_total_bytes: usize = 3_342_336;

/// GPU Hot-Expert `w1` (`768 -> 4096`) + `clamped_relu2(16.0)` for `n_hot` experts.
/// Grid: `(1024, n_hot, 1)`, Block: `(128, 1, 1)` (4 warps = 4 rows/CTA, 1024*4 = 4096 rows).
export fn mxfp4HotW1Kernel(
    slab_pool: [*]const u8,
    hot_slabs: [*]const u32, // [n_hot] slab indices
    x_q8: [*]const u32, // [768 / 4 = 192]
    x_sc: [*]const f32, // [768 / 32 = 24]
    h1_out: [*]f32, // [n_hot * 4096]
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    const hi = @workGroupId(1);
    const slab_idx = hot_slabs[hi];

    const base = slab_pool + @as(usize, slab_idx) * slab_total_bytes;
    const w_row = base + slab_w1_q_off + @as(usize, row) * 384;
    const s_row = base + slab_w1_s_off + @as(usize, row) * 24;

    // 24 blocks of 32 elems: lanes 0..23 each handle 1 full 32-element block (1 x LDG.E.128!)
    var acc: f32 = 0.0;
    if (lane < 24) {
        const w_ptr: *align(16) const @Vector(4, u32) = @ptrCast(@alignCast(w_row + lane * 16));
        const ww: [4]u32 = w_ptr.*;
        const xb = lane * 8;
        var s: i32 = 0;
        inline for (0..4) |k| {
            const w = ww[k];
            s = dp4a(decodeMxfp4x4(w & 0xffff), x_q8[xb + 2 * k], s);
            s = dp4a(decodeMxfp4x4(w >> 16), x_q8[xb + 2 * k + 1], s);
        }
        const ws = e8m0HalfScale(s_row[lane]);
        acc = @as(f32, @floatFromInt(s)) * (ws * x_sc[lane]);
    }
    const total = prim.warpSum(acc);
    if (lane == 0) {
        h1_out[@as(usize, hi) * 4096 + row] = clampedRelu2(total);
    }
}

/// GPU Hot-Expert `w2` (`4096 -> 768`) weighted accumulation over `n_hot` experts.
/// Grid: `(192, 1, 1)`, Block: `(128, 1, 1)` (4 warps = 4 rows/CTA, 192*4 = 768 rows).
export fn mxfp4HotW2AccumKernel(
    slab_pool: [*]const u8,
    hot_slabs: [*]const u32, // [n_hot]
    hot_weights: [*]const f32, // [n_hot]
    h1_q8: [*]const u32, // [n_hot * 1024]
    h1_sc: [*]const f32, // [n_hot * 128]
    routed_acc: [*]f32, // [768]
    n_hot: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;

    var total_out: f32 = 0.0;
    var hi: u32 = 0;
    while (hi < n_hot) : (hi += 1) {
        const slab_idx = hot_slabs[hi];
        const base = slab_pool + @as(usize, slab_idx) * slab_total_bytes;
        const w_row = base + slab_w2_q_off + @as(usize, row) * 2048;
        const s_row = base + slab_w2_s_off + @as(usize, row) * 128;
        const xq = h1_q8 + @as(usize, hi) * 1024;
        const xs = h1_sc + @as(usize, hi) * 128;

        // 128 blocks of 32 elems -> 4 blocks per lane!
        var acc: f32 = 0.0;
        var b: u32 = lane;
        while (b < 128) : (b += 32) {
            const w_ptr: *align(16) const @Vector(4, u32) = @ptrCast(@alignCast(w_row + b * 16));
            const ww: [4]u32 = w_ptr.*;
            const xb = b * 8;
            var s: i32 = 0;
            inline for (0..4) |k| {
                const w = ww[k];
                s = dp4a(decodeMxfp4x4(w & 0xffff), xq[xb + 2 * k], s);
                s = dp4a(decodeMxfp4x4(w >> 16), xq[xb + 2 * k + 1], s);
            }
            const ws = e8m0HalfScale(s_row[b]);
            acc = @mulAdd(f32, @floatFromInt(s), ws * xs[b], acc);
        }
        const dot = prim.warpSum(acc);
        if (lane == 0) total_out = @mulAdd(f32, dot, hot_weights[hi], total_out);
    }

    if (lane == 0) routed_acc[row] = total_out;
}

// ---- 8. Routed Epilogue (GPU + CPU Partial Sum + Latent RMSNorm + Q8) -------

var smem_ep_red: [8]f32 addrspace(.shared) = undefined;
var smem_ep_buf: [768]f32 addrspace(.shared) = undefined;

/// Combines GPU hot-expert `routed_acc[768]` + CPU cold-expert `cpu_acc[768]`,
/// applies latent `RMSNorm(768, eps=1e-5) * norm_w`, and quantizes to `Q8_0`.
/// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
export fn routedEpilogueNormQ8Kernel(
    gpu_acc: [*]const f32, // [768]
    cpu_acc: [*]const f32, // [768]
    norm_w: [*]const f32, // [768]
    out_q8: [*]u32, // [192]
    out_sc: [*]f32, // [24]
    has_gpu: u32,
    has_cpu: u32,
    eps: f32,
) callconv(.kernel) void {
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;

    var sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < 768) : (i += 256) {
        var v: f32 = 0.0;
        if (has_gpu != 0) v += gpu_acc[i];
        if (has_cpu != 0) v += cpu_acc[i];
        const v_bf = prim.bf16ToF32(prim.f32ToBf16(v));
        smem_ep_buf[i] = v_bf;
        sq = @mulAdd(f32, v_bf, v_bf, sq);
    }

    const ws = prim.warpSum(sq);
    if (lane == 0) smem_ep_red[warp] = ws;
    prim.barSync();

    if (warp == 0) {
        const vv: f32 = if (lane < 8) smem_ep_red[lane] else 0.0;
        const tot = prim.warpSum(vv);
        if (lane == 0) smem_ep_red[0] = prim.fastRsqrt(tot * (1.0 / 768.0) + eps);
    }
    prim.barSync();

    const rstd = smem_ep_red[0];
    // 24 blocks of 32 elems across 8 warps = 3 blocks/warp
    var blk: u32 = warp;
    while (blk < 24) : (blk += 8) {
        const elem = blk * 32 + lane;
        const val = prim.bf16ToF32(prim.f32ToBf16(smem_ep_buf[elem] * rstd)) * norm_w[elem];
        const amax = prim.warpMax(@abs(val));
        const sc = amax * (1.0 / 127.0);
        const inv = if (sc > 0.0) 1.0 / sc else 0.0;
        if (lane == 0) out_sc[blk] = sc;
        const q = quantF32ToI8(val, inv);
        const q1: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 1));
        const q2: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 2));
        const q3: i8 = @truncate(prim.shflBflyI32(@as(i32, q2), 1));
        if ((lane & 3) == 0) {
            out_q8[blk * 8 + (lane >> 2)] = pack4i8(q, q1, q2, q3);
        }
    }
}

// ---- 9. Two-Stage GPU Logits Argmax (262,144 vocab) -------------------------

var smem_am_val: [8]f32 addrspace(.shared) = undefined;
var smem_am_idx: [8]u32 addrspace(.shared) = undefined;

/// Stage 1: reduces `logits [n_vocab]` into `256` `(val, idx)` partial winners.
/// Grid: `(256, 1, 1)`, Block: `(256, 1, 1)`.
export fn argmaxStage1Kernel(
    logits: [*]const f32,
    part_val: [*]f32, // [256]
    part_idx: [*]u32, // [256]
    n_vocab: u32,
) callconv(.kernel) void {
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const gid = @workGroupId(0);

    var best_v: f32 = -1e30;
    var best_i: u32 = 0;
    var i = gid * 256 + tid;
    while (i < n_vocab) : (i += 256 * 256) {
        const v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    comptime var step: u32 = 16;
    inline while (step >= 1) : (step /= 2) {
        const ov = prim.shflBflyF32(best_v, step);
        const oi: u32 = @bitCast(prim.shflBflyI32(@bitCast(best_i), step));
        if (ov > best_v or (ov == best_v and oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        smem_am_val[warp] = best_v;
        smem_am_idx[warp] = best_i;
    }
    prim.barSync();

    if (tid == 0) {
        var gv = smem_am_val[0];
        var gi = smem_am_idx[0];
        var w: u32 = 1;
        while (w < 8) : (w += 1) {
            if (smem_am_val[w] > gv or (smem_am_val[w] == gv and smem_am_idx[w] < gi)) {
                gv = smem_am_val[w];
                gi = smem_am_idx[w];
            }
        }
        part_val[gid] = gv;
        part_idx[gid] = gi;
    }
}

/// Stage 2: reduces `256` partial winners into `out_id[0]` and `out_val[0]`.
/// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
export fn argmaxStage2Kernel(
    part_val: [*]const f32, // [256]
    part_idx: [*]const u32, // [256]
    out_id: [*]u32, // [1]
    out_val: [*]f32, // [1]
) callconv(.kernel) void {
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;

    var best_v = part_val[tid];
    var best_i = part_idx[tid];
    comptime var step: u32 = 16;
    inline while (step >= 1) : (step /= 2) {
        const ov = prim.shflBflyF32(best_v, step);
        const oi: u32 = @bitCast(prim.shflBflyI32(@bitCast(best_i), step));
        if (ov > best_v or (ov == best_v and oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        smem_am_val[warp] = best_v;
        smem_am_idx[warp] = best_i;
    }
    prim.barSync();

    if (tid == 0) {
        var gv = smem_am_val[0];
        var gi = smem_am_idx[0];
        var w: u32 = 1;
        while (w < 8) : (w += 1) {
            if (smem_am_val[w] > gv or (smem_am_val[w] == gv and smem_am_idx[w] < gi)) {
                gv = smem_am_val[w];
                gi = smem_am_idx[w];
            }
        }
        out_id[0] = gi;
        out_val[0] = gv;
    }
}
