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

// ---- 10. Multi-Token Verify (W <= 4) & Native MTP-3 Kernels (`#121`) --------

/// Batched 3-stream Wide Residual read -> RMSNorm(3072) -> FP32 + Q8_0.
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
export fn wideReadNormQ8BatchKernel(
    streams: [*]const f32, // [W * 3 * 3072]
    read_logit: [*]const f32, // [3]
    norm_w: [*]const f32, // [3072]
    out_f32: [*]f32, // [W * 3072]
    out_q8: [*]u32, // [W * 768]
    out_sc: [*]f32, // [W * 96]
    eps: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const st = streams + @as(usize, tok) * 3 * 3072;

    const r0 = sigmoidF32(read_logit[0]);
    const r1 = sigmoidF32(read_logit[1]);
    const r2 = sigmoidF32(read_logit[2]);

    var sq_sum: f32 = 0.0;
    var i: u32 = tid;
    while (i < 3072) : (i += 256) {
        const m = r0 * st[i] + r1 * st[3072 + i] + r2 * st[6144 + i];
        const m_bf = prim.bf16ToF32(prim.f32ToBf16(m));
        smem_wr_buf[i] = m_bf;
        sq_sum = @mulAdd(f32, m_bf, m_bf, sq_sum);
    }

    const w_sq = prim.warpSum(sq_sum);
    if (lane == 0) smem_wr_reduce[warp] = w_sq;
    prim.barSync();

    if (warp == 0) {
        const v: f32 = if (lane < 8) smem_wr_reduce[lane] else 0.0;
        const tot = prim.warpSum(v);
        if (lane == 0) smem_wr_reduce[0] = prim.fastRsqrt(tot * (1.0 / 3072.0) + eps);
    }
    prim.barSync();

    const rstd = smem_wr_reduce[0];
    const of = out_f32 + @as(usize, tok) * 3072;
    const oq = out_q8 + @as(usize, tok) * 768;
    const os = out_sc + @as(usize, tok) * 96;

    var blk: u32 = warp;
    while (blk < 96) : (blk += 8) {
        const elem = blk * 32 + lane;
        const val = prim.bf16ToF32(prim.f32ToBf16(smem_wr_buf[elem] * rstd)) * norm_w[elem];
        of[elem] = val;
        const amax = prim.warpMax(@abs(val));
        const sc = amax * (1.0 / 127.0);
        const inv = if (sc > 0.0) 1.0 / sc else 0.0;
        if (lane == 0) os[blk] = sc;
        const q = quantF32ToI8(val, inv);
        const q1: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 1));
        const q2: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 2));
        const q3: i8 = @truncate(prim.shflBflyI32(@as(i32, q2), 1));
        if ((lane & 3) == 0) {
            oq[blk * 8 + (lane >> 2)] = pack4i8(q, q1, q2, q3);
        }
    }
}

/// Batched 3-stream Wide Residual write. Grid: `(12, W, 1)`, Block: `(256, 1, 1)`.
export fn wideWriteBatchKernel(
    streams: [*]f32, // [W * 3 * 3072]
    update: [*]const f32, // [W * 3072]
    extra: [*]const f32, // [W * 3072]
    write_logit: [*]const f32,
    ret_logit: [*]const f32,
    has_extra: u32,
) callconv(.kernel) void {
    const idx = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= 3072) return;
    const tok = @workGroupId(1);
    const st = streams + @as(usize, tok) * 3 * 3072;
    const uo = @as(usize, tok) * 3072 + idx;
    const u = if (has_extra != 0) update[uo] + extra[uo] else update[uo];
    inline for (0..3) |s| {
        const w = sigmoidF32(write_logit[s]) * 2.0;
        const r = 1.0 - 0.1 * sigmoidF32(-ret_logit[s]);
        const cur = st[s * 3072 + idx];
        const next = @mulAdd(f32, cur, r, u * w);
        st[s * 3072 + idx] = prim.bf16ToF32(prim.f32ToBf16(next));
    }
}

/// Batched warp-coalesced `Q8_0` GEMV for `n_tok in 1..4` tokens sharing ONE
/// `LDG.E.128` weight read per row (`4x` weight bandwidth amortization!).
/// Grid: `(ceil(n_rows / 4), 1, 1)`, Block: `(128, 1, 1)`.
export fn gemvQ8BatchKernel(
    w_base: [*]const u8,
    x_q8: [*]const u32, // [n_tok * (k_cols / 4)]
    x_sc: [*]const f32, // [n_tok * (k_cols / 32)]
    out: [*]f32, // [n_tok * n_rows]
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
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
    const x_stride_b: usize = k_cols;
    const sc_stride: usize = n_blocks;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    var blk: u32 = lane;
    while (blk < n_blocks) : (blk += 32) {
        const boff = @as(usize, blk) * 32;
        const w0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff))).*;
        const w1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff + 16))).*;
        const ws = prim.f16ToF32(w_scales[blk]);

        {
            const xb = x_bytes + boff;
            const x0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb))).*;
            const x1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb + 16))).*;
            var s: i32 = 0;
            inline for (0..4) |j| s = dp4a(w0[j], x0[j], s);
            inline for (0..4) |j| s = dp4a(w1[j], x1[j], s);
            acc0 = @mulAdd(f32, @floatFromInt(s), ws * x_sc[blk], acc0);
        }
        if (n_tok > 1) {
            const xb = x_bytes + x_stride_b + boff;
            const x0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb))).*;
            const x1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb + 16))).*;
            var s: i32 = 0;
            inline for (0..4) |j| s = dp4a(w0[j], x0[j], s);
            inline for (0..4) |j| s = dp4a(w1[j], x1[j], s);
            acc1 = @mulAdd(f32, @floatFromInt(s), ws * x_sc[sc_stride + blk], acc1);
        }
        if (n_tok > 2) {
            const xb = x_bytes + 2 * x_stride_b + boff;
            const x0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb))).*;
            const x1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb + 16))).*;
            var s: i32 = 0;
            inline for (0..4) |j| s = dp4a(w0[j], x0[j], s);
            inline for (0..4) |j| s = dp4a(w1[j], x1[j], s);
            acc2 = @mulAdd(f32, @floatFromInt(s), ws * x_sc[2 * sc_stride + blk], acc2);
        }
        if (n_tok > 3) {
            const xb = x_bytes + 3 * x_stride_b + boff;
            const x0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb))).*;
            const x1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb + 16))).*;
            var s: i32 = 0;
            inline for (0..4) |j| s = dp4a(w0[j], x0[j], s);
            inline for (0..4) |j| s = dp4a(w1[j], x1[j], s);
            acc3 = @mulAdd(f32, @floatFromInt(s), ws * x_sc[3 * sc_stride + blk], acc3);
        }
    }

    const t0 = prim.warpSum(acc0);
    if (lane == 0) out[row] = if (act_mode == 1) clampedRelu2(t0) else t0;
    if (n_tok > 1) {
        const t1 = prim.warpSum(acc1);
        if (lane == 0) out[@as(usize, n_rows) + row] = if (act_mode == 1) clampedRelu2(t1) else t1;
    }
    if (n_tok > 2) {
        const t2 = prim.warpSum(acc2);
        if (lane == 0) out[2 * @as(usize, n_rows) + row] = if (act_mode == 1) clampedRelu2(t2) else t2;
    }
    if (n_tok > 3) {
        const t3 = prim.warpSum(acc3);
        if (lane == 0) out[3 * @as(usize, n_rows) + row] = if (act_mode == 1) clampedRelu2(t3) else t3;
    }
}

/// Sequential GDP conv1d + SiLU over `n_tok` tokens (`1..4`), saving per-token
/// conv state snapshots `conv_snap[w]` for exact speculative rollback.
/// Grid: `(66, 1, 1)`, Block: `(256, 1, 1)`.
export fn gdpConvSiluBatchKernel(
    q_raw: [*]const f32, // [n_tok * 3072]
    k_raw: [*]const f32, // [n_tok * 9216]
    v_raw: [*]const f32, // [n_tok * 4608]
    conv_state: [*]f32, // [16896 * 3]
    conv_snap: [*]f32, // [4 * 16896 * 3]
    conv_w: [*]const f32, // [16896 * 4]
    qkv_act: [*]f32, // [n_tok * 16896]
    n_tok: u32,
) callconv(.kernel) void {
    const ch = @workGroupId(0) * 256 + @workItemId(0);
    if (ch >= 16896) return;

    const sb = ch * 3;
    var s0 = conv_state[sb + 0];
    var s1 = conv_state[sb + 1];
    var s2 = conv_state[sb + 2];
    const wb = ch * 4;
    const w0 = conv_w[wb + 0];
    const w1 = conv_w[wb + 1];
    const w2 = conv_w[wb + 2];
    const w3 = conv_w[wb + 3];

    var tok: u32 = 0;
    while (tok < n_tok) : (tok += 1) {
        const x_cur = if (ch < 3072)
            q_raw[@as(usize, tok) * 3072 + ch]
        else if (ch < 3072 + 9216)
            k_raw[@as(usize, tok) * 9216 + (ch - 3072)]
        else
            v_raw[@as(usize, tok) * 4608 + (ch - (3072 + 9216))];

        const sum = s0 * w0 + s1 * w1 + s2 * w2 + x_cur * w3;
        qkv_act[@as(usize, tok) * 16896 + ch] = prim.bf16ToF32(prim.f32ToBf16(siluF32(sum)));

        s0 = s1;
        s1 = s2;
        s2 = x_cur;
        const snap_b = @as(usize, tok) * 16896 * 3 + sb;
        conv_snap[snap_b + 0] = s0;
        conv_snap[snap_b + 1] = s1;
        conv_snap[snap_b + 2] = s2;
    }

    conv_state[sb + 0] = s0;
    conv_state[sb + 1] = s1;
    conv_state[sb + 2] = s2;
}

inline fn dot4f(a: [4]f32, b: [4]f32) f32 {
    return @mulAdd(f32, a[0], b[0], @mulAdd(f32, a[1], b[1], @mulAdd(f32, a[2], b[2], a[3] * b[3])));
}

/// High-occupancy ZERO-`barSync` warp-per-v-row GDP Delta-Rule (H=3 Householder)
/// over `n_tok` (`1..4`) tokens! Keeps `S[h, v, k]` in registers across ALL `n_tok`
/// tokens using `LDG.E.128`/`STG.E.128` (`4` k-elements per lane × `32` lanes = `128`).
/// Grid: `(24, 4, 1)` (`96` CTAs = 100% RTX 3090 occupancy), Block: `(128, 1, 1)` (`4` warps).
export fn gdpDeltaFastKernel(
    qkv_act: [*]const f32, // [n_tok * 16896]
    decay_logit: [*]const f32, // [n_tok * 24]
    beta_logit: [*]const f32, // [n_tok * 72]
    a_log: [*]const f32, // [24]
    dt_bias: [*]const f32, // [24]
    ssm_state: [*]f32, // [24 * 64 * 128]
    ssm_snap: [*]f32, // [4 * 24 * 64 * 128] (written when save_snap != 0)
    out_raw: [*]f32, // [n_tok * 1536]
    n_tok: u32,
    save_snap: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const v_grp = @workGroupId(1); // 0..3 (16 v-rows per CTA)
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5; // 0..3 (4 v-rows per warp)
    const k_off = lane * 4;

    const a_exp = prim.fastExp(a_log[h]);
    const dtb = dt_bias[h];
    const s_head = ssm_state + @as(usize, h) * 64 * 128;

    // Precompute normalized q, k0, k1, k2, alpha, beta for all `n_tok` (`1..4`)?
    // Even simpler: 4 v-rows share the same q/k/alpha/beta -> load inside `tok` loop from L1 (all 24 heads fit in 192 KiB L1/L2)!
    var vi: u32 = 0;
    while (vi < 4) : (vi += 1) {
        const v_idx = v_grp * 16 + warp * 4 + vi;
        const s_ptr: *align(16) @Vector(4, f32) = @ptrCast(@alignCast(s_head + @as(usize, v_idx) * 128 + k_off));
        var sv: [4]f32 = s_ptr.*;

        var tok: u32 = 0;
        while (tok < n_tok) : (tok += 1) {
            const qa = qkv_act + @as(usize, tok) * 16896;
            const dl = decay_logit[@as(usize, tok) * 24 + h];
            const bl = beta_logit + @as(usize, tok) * 72 + @as(usize, h) * 3;
            const alpha = prim.fastExp(-a_exp * softplusF32(dl + dtb));
            const beta0 = sigmoidF32(bl[0]);
            const beta1 = sigmoidF32(bl[1]);
            const beta2 = sigmoidF32(bl[2]);

            const q_r: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(qa + @as(usize, h) * 128 + k_off))).*;
            const kb = 3072 + @as(usize, h) * 384;
            const k0_r: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(qa + kb + k_off))).*;
            const k1_r: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(qa + kb + 128 + k_off))).*;
            const k2_r: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(qa + kb + 256 + k_off))).*;

            const q_sc = prim.fastRsqrt(prim.warpSum(dot4f(q_r, q_r)) + 1e-6) * 0.08838834764831845;
            const k0_sc = prim.fastRsqrt(prim.warpSum(dot4f(k0_r, k0_r)) + 1e-6);
            const k1_sc = prim.fastRsqrt(prim.warpSum(dot4f(k1_r, k1_r)) + 1e-6);
            const k2_sc = prim.fastRsqrt(prim.warpSum(dot4f(k2_r, k2_r)) + 1e-6);

            var qn: [4]f32 = undefined;
            var k0: [4]f32 = undefined;
            var k1: [4]f32 = undefined;
            var k2: [4]f32 = undefined;
            inline for (0..4) |j| {
                sv[j] *= alpha;
                qn[j] = q_r[j] * q_sc;
                k0[j] = k0_r[j] * k0_sc;
                k1[j] = k1_r[j] * k1_sc;
                k2[j] = k2_r[j] * k2_sc;
            }

            const vb = 3072 + 9216 + @as(usize, h) * 192;
            const vp0 = prim.warpSum(dot4f(sv, k0));
            const d0 = beta0 * (qa[vb + v_idx] - vp0);
            inline for (0..4) |j| sv[j] = @mulAdd(f32, d0, k0[j], sv[j]);

            const vp1 = prim.warpSum(dot4f(sv, k1));
            const d1 = beta1 * (qa[vb + 64 + v_idx] - vp1);
            inline for (0..4) |j| sv[j] = @mulAdd(f32, d1, k1[j], sv[j]);

            const vp2 = prim.warpSum(dot4f(sv, k2));
            const d2 = beta2 * (qa[vb + 128 + v_idx] - vp2);
            inline for (0..4) |j| sv[j] = @mulAdd(f32, d2, k2[j], sv[j]);

            if (save_snap != 0) {
                const snap_ptr: *align(16) @Vector(4, f32) = @ptrCast(@alignCast(
                    ssm_snap + @as(usize, tok) * 24 * 64 * 128 + @as(usize, h) * 64 * 128 + @as(usize, v_idx) * 128 + k_off,
                ));
                snap_ptr.* = sv;
            }

            const o_val = prim.warpSum(dot4f(sv, qn));
            if (lane == 0) out_raw[@as(usize, tok) * 1536 + @as(usize, h) * 64 + v_idx] = o_val;
        }
        s_ptr.* = sv;
    }
}

var smem_onorm_red: [2]f32 addrspace(.shared) = undefined;

/// Fused GDP `RMSNormGated(norm_before_gate=False, group=64, silu)` + `Q8_0` quantize
/// directly for `wo` (eliminates separate `quantizeQ8Kernel` launch on all 32 GDP layers!).
/// Grid: `(24, n_tok, 1)`, Block: `(64, 1, 1)` (2 warps = 2 Q8 blocks of 32 elems).
export fn gdpONormQ8Kernel(
    out_raw: [*]const f32, // [n_tok * 1536]
    gate: [*]const f32, // [n_tok * 1536]
    o_norm_w: [*]const f32, // [1536]
    out_q8: [*]u32, // [n_tok * 384]
    out_sc: [*]f32, // [n_tok * 48]
    eps: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const tok = @workGroupId(1);
    const tid = @workItemId(0); // 0..63
    const lane = tid & 31;
    const warp = tid >> 5; // 0 or 1

    const idx = @as(usize, tok) * 1536 + @as(usize, h) * 64 + tid;
    const g_val = out_raw[idx] * siluF32(gate[idx]);
    const w_sq = prim.warpSum(g_val * g_val);
    if (lane == 0) smem_onorm_red[warp] = w_sq;
    prim.barSync();

    const rstd = prim.fastRsqrt((smem_onorm_red[0] + smem_onorm_red[1]) * (1.0 / 64.0) + eps);
    const val = prim.bf16ToF32(prim.f32ToBf16(g_val * rstd)) * o_norm_w[@as(usize, h) * 64 + tid];

    const blk = @as(usize, tok) * 48 + @as(usize, h) * 2 + warp;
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

/// Dedicated branchless `W = 4` `Q8_0` GEMV (`LDG.E.128` + `dp4a`, zero `n_tok` branches in inner loop!).
/// Grid: `(ceil(n_rows / 4), 1, 1)`, Block: `(128, 1, 1)`.
export fn gemvQ8Batch4Kernel(
    w_base: [*]const u8,
    x_q8: [*]const u32, // [4 * (k_cols / 4)]
    x_sc: [*]const f32, // [4 * (k_cols / 32)]
    out: [*]f32, // [4 * n_rows]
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
    const x_stride_b: usize = k_cols;
    const sc_stride: usize = n_blocks;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    var blk: u32 = lane;
    while (blk < n_blocks) : (blk += 32) {
        const boff = @as(usize, blk) * 32;
        const w0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff))).*;
        const w1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff + 16))).*;
        const ws = prim.f16ToF32(w_scales[blk]);

        inline for (0..4) |t| {
            const xb = x_bytes + t * x_stride_b + boff;
            const x0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb))).*;
            const x1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb + 16))).*;
            var s: i32 = 0;
            inline for (0..4) |j| s = dp4a(w0[j], x0[j], s);
            inline for (0..4) |j| s = dp4a(w1[j], x1[j], s);
            const prod = ws * x_sc[t * sc_stride + blk];
            switch (t) {
                0 => acc0 = @mulAdd(f32, @floatFromInt(s), prod, acc0),
                1 => acc1 = @mulAdd(f32, @floatFromInt(s), prod, acc1),
                2 => acc2 = @mulAdd(f32, @floatFromInt(s), prod, acc2),
                3 => acc3 = @mulAdd(f32, @floatFromInt(s), prod, acc3),
                else => unreachable,
            }
        }
    }

    const t0 = prim.warpSum(acc0);
    const t1 = prim.warpSum(acc1);
    const t2 = prim.warpSum(acc2);
    const t3 = prim.warpSum(acc3);
    if (lane == 0) {
        if (act_mode == 1) {
            out[row] = clampedRelu2(t0);
            out[@as(usize, n_rows) + row] = clampedRelu2(t1);
            out[2 * @as(usize, n_rows) + row] = clampedRelu2(t2);
            out[3 * @as(usize, n_rows) + row] = clampedRelu2(t3);
        } else {
            out[row] = t0;
            out[@as(usize, n_rows) + row] = t1;
            out[2 * @as(usize, n_rows) + row] = t2;
            out[3 * @as(usize, n_rows) + row] = t3;
        }
    }
}

/// Compact symmetric `Q4_0` single-token GEMV (`LDG.E.128` + borrow-free nib decode + `dp4a`)
/// for the `432 MiB` lossless MTP draft LM head (`~2x` faster than `Q8_0` `output.weight`!).
/// Grid: `(ceil(n_rows / 4), 1, 1)`, Block: `(128, 1, 1)`.
export fn gemvQ4Kernel(
    w_base: [*]const u8,
    x_q8: [*]const u32, // [k_cols / 4]
    x_sc: [*]const f32, // [k_cols / 32]
    out: [*]f32, // [n_rows]
    n_rows: u32,
    k_cols: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    if (row >= n_rows) return;

    const n_blocks = k_cols >> 5;
    const row_q_bytes: usize = k_cols >> 1;
    const row_bytes: usize = row_q_bytes + @as(usize, n_blocks) * 2;
    const row_ptr = w_base + @as(usize, row) * row_bytes;
    const w_scales: [*]const u16 = @ptrCast(@alignCast(row_ptr + row_q_bytes));

    var acc: f32 = 0.0;
    var blk: u32 = lane;
    while (blk < n_blocks) : (blk += 32) {
        const ww: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + @as(usize, blk) * 16))).*;
        const xb = @as(usize, blk) * 8;
        var s: i32 = 0;
        inline for (0..4) |k| {
            const w = ww[k];
            const q_lo = ((w & 0x0f0f_0f0f) +% 0x7878_7878) ^ 0x8080_8080;
            const q_hi = (((w >> 4) & 0x0f0f_0f0f) +% 0x7878_7878) ^ 0x8080_8080;
            s = dp4a(q_lo, x_q8[xb + 2 * k], s);
            s = dp4a(q_hi, x_q8[xb + 2 * k + 1], s);
        }
        const ws = prim.f16ToF32(w_scales[blk]);
        acc = @mulAdd(f32, @floatFromInt(s), ws * x_sc[blk], acc);
    }

    const total = prim.warpSum(acc);
    if (lane == 0) out[row] = total;
}

/// Restores all 32 GDP layers' FP32 SSM states from snapshot `keep_idx` (`0..3`).
/// Grid: `(32 * 24, 1, 1)`, Block: `(256, 1, 1)`.
export fn gdpSsmRollbackKernel(
    ssm_state: [*]f32, // [32 * 24 * 64 * 128]
    ssm_snap: [*]const f32, // [32 * 4 * 24 * 64 * 128]
    keep_idx: u32,
) callconv(.kernel) void {
    const lh = @workGroupId(0);
    const layer = lh / 24;
    const head = lh % 24;
    const tid = @workItemId(0);
    const head_elems: usize = 64 * 128;
    const layer_elems: usize = 24 * head_elems;
    const dst = ssm_state + @as(usize, layer) * layer_elems + @as(usize, head) * head_elems;
    const src = ssm_snap + (@as(usize, layer) * 4 + @as(usize, keep_idx)) * layer_elems + @as(usize, head) * head_elems;

    var i: u32 = tid;
    while (i < 64 * 128) : (i += 256) {
        dst[i] = src[i];
    }
}

/// Restores all 32 GDP layers' conv states from snapshot `keep_idx` (`0..3`).
/// Grid: `(32 * 66, 1, 1)`, Block: `(256, 1, 1)`.
export fn gdpConvRollbackKernel(
    conv_state: [*]f32, // [32 * 16896 * 3]
    conv_snap: [*]const f32, // [32 * 4 * 16896 * 3]
    keep_idx: u32,
) callconv(.kernel) void {
    const lc = @workGroupId(0);
    const layer = lc / 66;
    const ch = (lc % 66) * 256 + @workItemId(0);
    if (ch >= 16896) return;
    const layer_elems: usize = 16896 * 3;
    const dst = conv_state + @as(usize, layer) * layer_elems + @as(usize, ch) * 3;
    const src = conv_snap + (@as(usize, layer) * 4 + @as(usize, keep_idx)) * layer_elems + @as(usize, ch) * 3;
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
}

/// Writes `W` new `(k, v)` tokens into F16 MQA KV cache at `pos0 .. pos0 + W - 1`.
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
export fn mqaWriteKvBatchKernel(
    k_in: [*]const f32, // [W * 256]
    v_in: [*]const f32, // [W * 256]
    k_cache: [*]u16,
    v_cache: [*]u16,
    pos0: u32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const k_f16: f16 = @floatCast(k_in[@as(usize, tok) * 256 + tid]);
    const v_f16: f16 = @floatCast(v_in[@as(usize, tok) * 256 + tid]);
    const dst = @as(usize, pos0 + tok) * 256 + tid;
    k_cache[dst] = @bitCast(k_f16);
    v_cache[dst] = @bitCast(v_f16);
}

/// Causal NoPE MQA attention over `W` tokens at `pos0 .. pos0 + W - 1` (after
/// `mqaWriteKvBatchKernel` has populated `k_cache`/`v_cache`).
/// Grid: `(16, W, 1)`, Block: `(256, 1, 1)`.
export fn mqaAttnBatchKernel(
    q_in: [*]const f32, // [W * 16 * 256]
    k_cache: [*]const u16,
    v_cache: [*]const u16,
    out: [*]f32, // [W * 16 * 256]
    pos0: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const tok = @workGroupId(1);
    const tid = @workItemId(0);
    const cur_pos = pos0 + tok;

    const q_val = q_in[(@as(usize, tok) * 16 + @as(usize, h)) * 256 + tid] * 0.0625;
    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: f32 = 0.0;

    var t: u32 = 0;
    while (t <= cur_pos) : (t += 1) {
        const kt = prim.f16ToF32(k_cache[@as(usize, t) * 256 + tid]);
        const vt = prim.f16ToF32(v_cache[@as(usize, t) * 256 + tid]);
        const score = blockSum256(q_val * kt, tid);
        const new_max = @max(m_max, score);
        const alpha = prim.fastExp(m_max - new_max);
        const p = prim.fastExp(score - new_max);
        acc = @mulAdd(f32, acc, alpha, p * vt);
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = new_max;
    }

    const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    out[(@as(usize, tok) * 16 + @as(usize, h)) * 256 + tid] = prim.bf16ToF32(prim.f32ToBf16(acc * inv_l));
}

/// Batched router top-10 for `W` tokens. Grid: `(W, 1, 1)`, Block: `(512, 1, 1)`.
export fn routerTopkBatchKernel(
    logits: [*]const f32, // [W * 512]
    biases: [*]const f32, // [512]
    out_ids: [*]u32, // [W * 10]
    out_weights: [*]f32, // [W * 10]
    routed_scale: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const lg = logits + @as(usize, tok) * 512;
    const oi_dst = out_ids + @as(usize, tok) * 10;
    const ow_dst = out_weights + @as(usize, tok) * 10;

    const sc = sigmoidF32(lg[tid]);
    smem_rt_scores[tid] = sc;
    smem_rt_keys[tid] = sc + biases[tid];
    prim.barSync();

    var k: u32 = 0;
    while (k < 10) : (k += 1) {
        var best_v = smem_rt_keys[tid];
        var best_i = tid;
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
                if (smem_rt_val[w] > gv or (smem_rt_val[w] == gv and smem_rt_idx[w] < gi)) {
                    gv = smem_rt_val[w];
                    gi = smem_rt_idx[w];
                }
            }
            oi_dst[k] = gi;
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
        while (j < 10) : (j += 1) ow_dst[j] = smem_rt_top_w[j] * factor;
    }
}

/// Deduplicated GPU Hot-Expert `w1` (`768 -> 4096`) across `W <= 4` tokens:
/// each unique hot expert reads its MXFP4 weights ONCE via `LDG.E.128` and
/// computes `clamped_relu2(16.0)` for all `1..4` tokens referencing it!
/// Grid: `(1024, n_uniq_hot, 1)`, Block: `(128, 1, 1)`.
export fn mxfp4HotW1BatchKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32, // [n_uniq]
    uniq_counts: [*]const u32, // [n_uniq] (1..4)
    uniq_toks: [*]const u32, // [n_uniq * 4] (token index 0..3)
    uniq_out_slot: [*]const u32, // [n_uniq * 4] (flat h1 slot index 0..39)
    x_q8: [*]const u32, // [W * 192]
    x_sc: [*]const f32, // [W * 24]
    h1_out: [*]f32, // [40 * 4096]
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    const u = @workGroupId(1);

    const slab_idx = uniq_slabs[u];
    const cnt = uniq_counts[u];
    const base = slab_pool + @as(usize, slab_idx) * slab_total_bytes;
    const w_row = base + slab_w1_q_off + @as(usize, row) * 384;
    const s_row = base + slab_w1_s_off + @as(usize, row) * 24;

    var w_dec: [8]u32 = undefined;
    var ws: f32 = 0.0;
    if (lane < 24) {
        const ww: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(w_row + lane * 16))).*;
        inline for (0..4) |k| {
            w_dec[2 * k] = decodeMxfp4x4(ww[k] & 0xffff);
            w_dec[2 * k + 1] = decodeMxfp4x4(ww[k] >> 16);
        }
        ws = e8m0HalfScale(s_row[lane]);
    }

    var ti: u32 = 0;
    while (ti < cnt) : (ti += 1) {
        const tok = uniq_toks[u * 4 + ti];
        const oslot = uniq_out_slot[u * 4 + ti];
        var acc: f32 = 0.0;
        if (lane < 24) {
            const xq = x_q8 + @as(usize, tok) * 192 + lane * 8;
            const xs = x_sc[@as(usize, tok) * 24 + lane];
            var s: i32 = 0;
            inline for (0..8) |k| s = dp4a(w_dec[k], xq[k], s);
            acc = @as(f32, @floatFromInt(s)) * (ws * xs);
        }
        const total = prim.warpSum(acc);
        if (lane == 0) {
            h1_out[@as(usize, oslot) * 4096 + row] = clampedRelu2(total);
        }
    }
}

inline fn addSlot4(t0: *f32, t1: *f32, t2: *f32, t3: *f32, tok: u32, val: f32, wt: f32) void {
    if (tok == 0) {
        t0.* = @mulAdd(f32, val, wt, t0.*);
    } else if (tok == 1) {
        t1.* = @mulAdd(f32, val, wt, t1.*);
    } else if (tok == 2) {
        t2.* = @mulAdd(f32, val, wt, t2.*);
    } else {
        t3.* = @mulAdd(f32, val, wt, t3.*);
    }
}

/// Deduplicated GPU Hot-Expert `w2` (`4096 -> 768`) weighted accumulation over
/// `n_uniq` unique hot experts across `W <= 4` tokens! Reads each unique hot `w2`
/// matrix ONCE from HBM (zero `atomicAdd`, zero local-memory spills, 100% deterministic).
/// Grid: `(384, 1, 1)`, Block: `(64, 1, 1)` (2 warps = 2 rows/CTA, 384*2 = 768).
export fn mxfp4HotW2AccumBatchKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32, // [40]
    uniq_counts: [*]const u32, // [40]
    uniq_toks: [*]const u32, // [40 * 4]
    uniq_out_slots: [*]const u32, // [40 * 4]
    uniq_weights: [*]const f32, // [40 * 4]
    h1_q8: [*]const u32, // [40 * 1024]
    h1_sc: [*]const f32, // [40 * 128]
    routed_acc: [*]f32, // [W * 768]
    n_uniq: u32,
    n_tok: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 2 + warp;

    var tot0: f32 = 0.0;
    var tot1: f32 = 0.0;
    var tot2: f32 = 0.0;
    var tot3: f32 = 0.0;
    var u: u32 = 0;
    while (u < n_uniq) : (u += 1) {
        const slab_idx = uniq_slabs[u];
        const cnt = uniq_counts[u];
        const base = slab_pool + @as(usize, slab_idx) * slab_total_bytes;
        const w_row = base + slab_w2_q_off + @as(usize, row) * 2048;
        const s_row = base + slab_w2_s_off + @as(usize, row) * 128;

        const ub = u * 4;
        const o0 = uniq_out_slots[ub + 0];
        const o1 = if (cnt > 1) uniq_out_slots[ub + 1] else 0;
        const o2 = if (cnt > 2) uniq_out_slots[ub + 2] else 0;
        const o3 = if (cnt > 3) uniq_out_slots[ub + 3] else 0;

        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;

        var b: u32 = lane;
        while (b < 128) : (b += 32) {
            const ww: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(w_row + b * 16))).*;
            const ws = e8m0HalfScale(s_row[b]);
            const xb = b * 8;
            var s0: i32 = 0;
            var s1: i32 = 0;
            var s2: i32 = 0;
            var s3: i32 = 0;
            const xq0 = h1_q8 + @as(usize, o0) * 1024 + xb;
            const xq1 = h1_q8 + @as(usize, o1) * 1024 + xb;
            const xq2 = h1_q8 + @as(usize, o2) * 1024 + xb;
            const xq3 = h1_q8 + @as(usize, o3) * 1024 + xb;
            inline for (0..4) |k| {
                const w = ww[k];
                const d_lo = decodeMxfp4x4(w & 0xffff);
                const d_hi = decodeMxfp4x4(w >> 16);
                s0 = dp4a(d_lo, xq0[2 * k], s0);
                s0 = dp4a(d_hi, xq0[2 * k + 1], s0);
                if (cnt > 1) {
                    s1 = dp4a(d_lo, xq1[2 * k], s1);
                    s1 = dp4a(d_hi, xq1[2 * k + 1], s1);
                }
                if (cnt > 2) {
                    s2 = dp4a(d_lo, xq2[2 * k], s2);
                    s2 = dp4a(d_hi, xq2[2 * k + 1], s2);
                }
                if (cnt > 3) {
                    s3 = dp4a(d_lo, xq3[2 * k], s3);
                    s3 = dp4a(d_hi, xq3[2 * k + 1], s3);
                }
            }
            acc0 = @mulAdd(f32, @floatFromInt(s0), ws * h1_sc[@as(usize, o0) * 128 + b], acc0);
            if (cnt > 1) acc1 = @mulAdd(f32, @floatFromInt(s1), ws * h1_sc[@as(usize, o1) * 128 + b], acc1);
            if (cnt > 2) acc2 = @mulAdd(f32, @floatFromInt(s2), ws * h1_sc[@as(usize, o2) * 128 + b], acc2);
            if (cnt > 3) acc3 = @mulAdd(f32, @floatFromInt(s3), ws * h1_sc[@as(usize, o3) * 128 + b], acc3);
        }

        const d0 = prim.warpSum(acc0);
        if (lane == 0) addSlot4(&tot0, &tot1, &tot2, &tot3, uniq_toks[ub + 0], d0, uniq_weights[ub + 0]);
        if (cnt > 1) {
            const d1 = prim.warpSum(acc1);
            if (lane == 0) addSlot4(&tot0, &tot1, &tot2, &tot3, uniq_toks[ub + 1], d1, uniq_weights[ub + 1]);
        }
        if (cnt > 2) {
            const d2 = prim.warpSum(acc2);
            if (lane == 0) addSlot4(&tot0, &tot1, &tot2, &tot3, uniq_toks[ub + 2], d2, uniq_weights[ub + 2]);
        }
        if (cnt > 3) {
            const d3 = prim.warpSum(acc3);
            if (lane == 0) addSlot4(&tot0, &tot1, &tot2, &tot3, uniq_toks[ub + 3], d3, uniq_weights[ub + 3]);
        }
    }

    if (lane == 0) {
        routed_acc[row] = tot0;
        if (n_tok > 1) routed_acc[768 + row] = tot1;
        if (n_tok > 2) routed_acc[2 * 768 + row] = tot2;
        if (n_tok > 3) routed_acc[3 * 768 + row] = tot3;
    }
}

/// Batched routed epilogue (GPU + CPU sum -> latent RMSNorm(768) -> Q8_0).
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
export fn routedEpilogueBatchKernel(
    gpu_acc: [*]const f32, // [W * 768]
    cpu_acc: [*]const f32, // [W * 768]
    norm_w: [*]const f32, // [768]
    out_q8: [*]u32, // [W * 192]
    out_sc: [*]f32, // [W * 24]
    has_gpu_mask: u32,
    has_cpu_mask: u32,
    eps: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const bit: u32 = @as(u32, 1) << @intCast(tok);
    const hg = (has_gpu_mask & bit) != 0;
    const hc = (has_cpu_mask & bit) != 0;
    const ga = gpu_acc + @as(usize, tok) * 768;
    const ca = cpu_acc + @as(usize, tok) * 768;

    var sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < 768) : (i += 256) {
        var v: f32 = 0.0;
        if (hg) v += ga[i];
        if (hc) v += ca[i];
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
    const oq = out_q8 + @as(usize, tok) * 192;
    const os = out_sc + @as(usize, tok) * 24;
    var blk: u32 = warp;
    while (blk < 24) : (blk += 8) {
        const elem = blk * 32 + lane;
        const val = prim.bf16ToF32(prim.f32ToBf16(smem_ep_buf[elem] * rstd)) * norm_w[elem];
        const amax = prim.warpMax(@abs(val));
        const sc = amax * (1.0 / 127.0);
        const inv = if (sc > 0.0) 1.0 / sc else 0.0;
        if (lane == 0) os[blk] = sc;
        const q = quantF32ToI8(val, inv);
        const q1: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 1));
        const q2: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 2));
        const q3: i8 = @truncate(prim.shflBflyI32(@as(i32, q2), 1));
        if ((lane & 3) == 0) {
            oq[blk * 8 + (lane >> 2)] = pack4i8(q, q1, q2, q3);
        }
    }
}

/// Batched Stage 1 argmax over `W` rows of `logits [W, n_vocab]`.
/// Grid: `(256, W, 1)`, Block: `(256, 1, 1)`.
export fn argmaxStage1BatchKernel(
    logits: [*]const f32,
    part_val: [*]f32, // [W * 256]
    part_idx: [*]u32, // [W * 256]
    n_vocab: u32,
) callconv(.kernel) void {
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const gid = @workGroupId(0);
    const tok = @workGroupId(1);
    const lg = logits + @as(usize, tok) * n_vocab;

    var best_v: f32 = -1e30;
    var best_i: u32 = 0;
    var i = gid * 256 + tid;
    while (i < n_vocab) : (i += 256 * 256) {
        const v = lg[i];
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
        part_val[@as(usize, tok) * 256 + gid] = gv;
        part_idx[@as(usize, tok) * 256 + gid] = gi;
    }
}

/// Batched Stage 2 argmax over `W` rows. Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
export fn argmaxStage2BatchKernel(
    part_val: [*]const f32,
    part_idx: [*]const u32,
    out_id: [*]u32, // [W]
    out_val: [*]f32, // [W]
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;

    var best_v = part_val[@as(usize, tok) * 256 + tid];
    var best_i = part_idx[@as(usize, tok) * 256 + tid];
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
        out_id[tok] = gi;
        out_val[tok] = gv;
    }
}

/// MTP input prep: `e = RMSNorm(emb, norm_e)`, `h = RMSNorm(hidden, norm_h)`,
/// concatenates `[e, h]` (`6144` floats) and quantizes to `Q8_0` (`[W, 1536]` u32, `[W, 192]` f32).
/// Grid: `(W, 2, 1)` (`y=0` processes `emb` into `[0..3072)`, `y=1` processes `hidden` into `[3072..6144)`),
/// Block: `(256, 1, 1)`.
export fn mtpInputPrepKernel(
    emb_in: [*]const f32, // [W * 3072]
    h_in: [*]const f32, // [W * 3072]
    norm_e: [*]const f32, // [3072]
    norm_h: [*]const f32, // [3072]
    out_q8: [*]u32, // [W * 1536]
    out_sc: [*]f32, // [W * 192]
    eps: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const half = @workGroupId(1); // 0 = emb, 1 = h
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;

    const src = (if (half == 0) emb_in else h_in) + @as(usize, tok) * 3072;
    const nw = if (half == 0) norm_e else norm_h;

    var sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < 3072) : (i += 256) {
        const v = prim.bf16ToF32(prim.f32ToBf16(src[i]));
        smem_wr_buf[i] = v;
        sq = @mulAdd(f32, v, v, sq);
    }
    const ws = prim.warpSum(sq);
    if (lane == 0) smem_wr_reduce[warp] = ws;
    prim.barSync();
    if (warp == 0) {
        const v: f32 = if (lane < 8) smem_wr_reduce[lane] else 0.0;
        const tot = prim.warpSum(v);
        if (lane == 0) smem_wr_reduce[0] = prim.fastRsqrt(tot * (1.0 / 3072.0) + eps);
    }
    prim.barSync();

    const rstd = smem_wr_reduce[0];
    const oq = out_q8 + @as(usize, tok) * 1536 + @as(usize, half) * 768;
    const os = out_sc + @as(usize, tok) * 192 + @as(usize, half) * 96;
    var blk: u32 = warp;
    while (blk < 96) : (blk += 8) {
        const elem = blk * 32 + lane;
        const val = prim.bf16ToF32(prim.f32ToBf16(smem_wr_buf[elem] * rstd)) * nw[elem];
        const amax = prim.warpMax(@abs(val));
        const sc = amax * (1.0 / 127.0);
        const inv = if (sc > 0.0) 1.0 / sc else 0.0;
        if (lane == 0) os[blk] = sc;
        const q = quantF32ToI8(val, inv);
        const q1: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 1));
        const q2: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 2));
        const q3: i8 = @truncate(prim.shflBflyI32(@as(i32, q2), 1));
        if ((lane & 3) == 0) {
            oq[blk * 8 + (lane >> 2)] = pack4i8(q, q1, q2, q3);
        }
    }
}

/// Single-stream fused residual add (`res += add1 (+ add2)`) + RMSNorm(3072) + FP32 + Q8_0.
/// `add_mode`: `0` = read `res` only, `1` = `res += add1` in place, `2` = `res += add1 + add2` in place.
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
export fn rmsNormQ8BatchKernel(
    res: [*]f32, // [W * 3072]
    add1: [*]const f32, // [W * 3072]
    add2: [*]const f32, // [W * 3072]
    norm_w: [*]const f32, // [3072]
    out_f32: [*]f32, // [W * 3072]
    out_q8: [*]u32, // [W * 768]
    out_sc: [*]f32, // [W * 96]
    add_mode: u32,
    eps: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const r_ptr = res + @as(usize, tok) * 3072;
    const a1_ptr = add1 + @as(usize, tok) * 3072;
    const a2_ptr = add2 + @as(usize, tok) * 3072;

    var sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < 3072) : (i += 256) {
        var v = r_ptr[i];
        if (add_mode == 1) {
            v = prim.bf16ToF32(prim.f32ToBf16(v + a1_ptr[i]));
            r_ptr[i] = v;
        } else if (add_mode == 2) {
            v = prim.bf16ToF32(prim.f32ToBf16(v + a1_ptr[i] + a2_ptr[i]));
            r_ptr[i] = v;
        } else {
            v = prim.bf16ToF32(prim.f32ToBf16(v));
        }
        smem_wr_buf[i] = v;
        sq = @mulAdd(f32, v, v, sq);
    }
    const ws = prim.warpSum(sq);
    if (lane == 0) smem_wr_reduce[warp] = ws;
    prim.barSync();
    if (warp == 0) {
        const v: f32 = if (lane < 8) smem_wr_reduce[lane] else 0.0;
        const tot = prim.warpSum(v);
        if (lane == 0) smem_wr_reduce[0] = prim.fastRsqrt(tot * (1.0 / 3072.0) + eps);
    }
    prim.barSync();

    const rstd = smem_wr_reduce[0];
    const of = out_f32 + @as(usize, tok) * 3072;
    const oq = out_q8 + @as(usize, tok) * 768;
    const os = out_sc + @as(usize, tok) * 96;
    var blk: u32 = warp;
    while (blk < 96) : (blk += 8) {
        const elem = blk * 32 + lane;
        const val = prim.bf16ToF32(prim.f32ToBf16(smem_wr_buf[elem] * rstd)) * norm_w[elem];
        of[elem] = val;
        const amax = prim.warpMax(@abs(val));
        const sc = amax * (1.0 / 127.0);
        const inv = if (sc > 0.0) 1.0 / sc else 0.0;
        if (lane == 0) os[blk] = sc;
        const q = quantF32ToI8(val, inv);
        const q1: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 1));
        const q2: i8 = @truncate(prim.shflBflyI32(@as(i32, q), 2));
        const q3: i8 = @truncate(prim.shflBflyI32(@as(i32, q2), 1));
        if ((lane & 3) == 0) {
            oq[blk * 8 + (lane >> 2)] = pack4i8(q, q1, q2, q3);
        }
    }
}
