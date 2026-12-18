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
    accum_mode: u32,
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

    if (lane == 0) {
        if (accum_mode != 0) {
            routed_acc[row] += total_out;
        } else {
            routed_acc[row] = total_out;
        }
    }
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
var smem_am_val2: [8]f32 addrspace(.shared) = undefined;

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
/// `mqaWriteKvBatchKernel` has populated `k_cache`/`v_cache`). When `use_sparse != 0`
/// and `pos0 + tok >= 2048`, attends over `sel_pos[tok * 2048 .. (tok + 1) * 2048]`.
/// Grid: `(16, W, 1)`, Block: `(256, 1, 1)`.
export fn mqaAttnBatchKernel(
    q_in: [*]const f32, // [W * 16 * 256]
    k_cache: [*]const u16,
    v_cache: [*]const u16,
    sel_pos: [*]const u32, // [W * 2048] (used when use_sparse != 0 and cur_pos >= 2048)
    out: [*]f32, // [W * 16 * 256]
    pos0: u32,
    use_sparse: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const tok = @workGroupId(1);
    const tid = @workItemId(0);
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > 2048);
    const total_steps: u32 = if (is_sparse) 2048 else n_vis;
    const sel_row = sel_pos + @as(usize, tok) * 2048;

    const q_val = q_in[(@as(usize, tok) * 16 + @as(usize, h)) * 256 + tid] * 0.0625;
    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: f32 = 0.0;

    var step: u32 = 0;
    while (step < total_steps) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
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
    accum_mode: u32,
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
        if (accum_mode != 0) {
            routed_acc[row] += tot0;
            if (n_tok > 1) routed_acc[768 + row] += tot1;
            if (n_tok > 2) routed_acc[2 * 768 + row] += tot2;
            if (n_tok > 3) routed_acc[3 * 768 + row] += tot3;
        } else {
            routed_acc[row] = tot0;
            if (n_tok > 1) routed_acc[768 + row] = tot1;
            if (n_tok > 2) routed_acc[2 * 768 + row] = tot2;
            if (n_tok > 3) routed_acc[3 * 768 + row] = tot3;
        }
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

/// Batched Stage 1 exact top-2 argmax over `W` rows of `logits [W, n_vocab]`.
/// Grid: `(256, W, 1)`, Block: `(256, 1, 1)`.
export fn argmaxStage1BatchKernel(
    logits: [*]const f32,
    part_val: [*]f32, // [W * 256]
    part_idx: [*]u32, // [W * 256]
    part_val2: [*]f32, // [W * 256]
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
    var second_v: f32 = -1e30;
    var i = gid * 256 + tid;
    while (i < n_vocab) : (i += 256 * 256) {
        const v = lg[i];
        if (v > best_v) {
            second_v = best_v;
            best_v = v;
            best_i = i;
        } else if (v > second_v) {
            second_v = v;
        }
    }
    comptime var step: u32 = 16;
    inline while (step >= 1) : (step /= 2) {
        const ov = prim.shflBflyF32(best_v, step);
        const oi: u32 = @bitCast(prim.shflBflyI32(@bitCast(best_i), step));
        const os = prim.shflBflyF32(second_v, step);
        if (ov > best_v or (ov == best_v and oi < best_i)) {
            second_v = @max(best_v, os);
            best_v = ov;
            best_i = oi;
        } else if (oi != best_i) {
            second_v = @max(second_v, ov);
        }
    }
    if (lane == 0) {
        smem_am_val[warp] = best_v;
        smem_am_idx[warp] = best_i;
        smem_am_val2[warp] = second_v;
    }
    prim.barSync();
    if (tid == 0) {
        var gv = smem_am_val[0];
        var gi = smem_am_idx[0];
        var gv2 = smem_am_val2[0];
        var w: u32 = 1;
        while (w < 8) : (w += 1) {
            const wv = smem_am_val[w];
            const wi = smem_am_idx[w];
            const ws = smem_am_val2[w];
            if (wv > gv or (wv == gv and wi < gi)) {
                gv2 = @max(gv, ws);
                gv = wv;
                gi = wi;
            } else {
                gv2 = @max(gv2, wv);
            }
        }
        part_val[@as(usize, tok) * 256 + gid] = gv;
        part_idx[@as(usize, tok) * 256 + gid] = gi;
        part_val2[@as(usize, tok) * 256 + gid] = gv2;
    }
}

/// Batched Stage 2 exact top-2 argmax over `W` rows, outputting `out_margin = top1 - top2`.
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
export fn argmaxStage2BatchKernel(
    part_val: [*]const f32,
    part_idx: [*]const u32,
    part_val2: [*]const f32,
    out_id: [*]u32, // [W]
    out_val: [*]f32, // [W]
    out_margin: [*]f32, // [W]
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;

    const base = @as(usize, tok) * 256 + tid;
    var best_v = part_val[base];
    var best_i = part_idx[base];
    var second_v = part_val2[base];
    comptime var step: u32 = 16;
    inline while (step >= 1) : (step /= 2) {
        const ov = prim.shflBflyF32(best_v, step);
        const oi: u32 = @bitCast(prim.shflBflyI32(@bitCast(best_i), step));
        const os = prim.shflBflyF32(second_v, step);
        if (ov > best_v or (ov == best_v and oi < best_i)) {
            second_v = @max(best_v, os);
            best_v = ov;
            best_i = oi;
        } else if (oi != best_i) {
            second_v = @max(second_v, ov);
        }
    }
    if (lane == 0) {
        smem_am_val[warp] = best_v;
        smem_am_idx[warp] = best_i;
        smem_am_val2[warp] = second_v;
    }
    prim.barSync();
    if (tid == 0) {
        var gv = smem_am_val[0];
        var gi = smem_am_idx[0];
        var gv2 = smem_am_val2[0];
        var w: u32 = 1;
        while (w < 8) : (w += 1) {
            const wv = smem_am_val[w];
            const wi = smem_am_idx[w];
            const ws = smem_am_val2[w];
            if (wv > gv or (wv == gv and wi < gi)) {
                gv2 = @max(gv, ws);
                gv = wv;
                gi = wi;
            } else {
                gv2 = @max(gv2, wv);
            }
        }
        out_id[tok] = gi;
        out_val[tok] = gv;
        out_margin[tok] = gv - gv2;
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

// ---- 11. DSA Lightning Indexer & Compact Q8_0 KV Kernels (#121 Scope #2) ----

const dsa_topk: u32 = 2048;
const dsa_max_eq_cands: u32 = 16384;
const dsa_weights_scale: f32 = 0.044194173824159216; // 1 / (sqrt(128) * sqrt(4))
const mqa_q8_row_bytes: usize = 272; // 256 x i8 + 8 x f16 scales (16-byte aligned)

inline fn dsaFloatKey(v: f32) u32 {
    if (v == 0.0) return 0x8000_0000;
    const bits: u32 = @bitCast(v);
    return if ((bits & 0x8000_0000) != 0) ~bits else (bits | 0x8000_0000);
}

inline fn shflBflyU32(val: u32, mask: u32) u32 {
    return asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (val),
          [mask] "r" (mask),
    );
}

inline fn warpBallot(pred: bool) u32 {
    const p: u32 = @intFromBool(pred);
    return asm volatile (
        \\{
        \\  .reg .pred %p;
        \\  setp.ne.u32 %p, %[in], 0;
        \\  vote.sync.ballot.b32 %[out], %p, 0xffffffff;
        \\}
        : [out] "=r" (-> u32),
        : [in] "r" (p),
    );
}

/// Fused LayerNorm(3072, eps=1e-6) + Q8_0 activation quantizer for ML5 DSA `q_input_norm`.
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
export fn dsaLayerNormQ8BatchKernel(
    x_in: [*]const f32, // [W * 3072]
    ln_w: [*]const f32, // [3072]
    ln_b: [*]const f32, // [3072]
    out_q8: [*]u32, // [W * 768]
    out_sc: [*]f32, // [W * 96]
    eps: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const src = x_in + @as(usize, tok) * 3072;

    // Pass 1: mean
    var sum: f32 = 0.0;
    var i: u32 = tid;
    while (i < 3072) : (i += 256) {
        const v = prim.bf16ToF32(prim.f32ToBf16(src[i]));
        smem_wr_buf[i] = v;
        sum += v;
    }
    const w_sum = prim.warpSum(sum);
    if (lane == 0) smem_wr_reduce[warp] = w_sum;
    prim.barSync();
    if (warp == 0) {
        const v: f32 = if (lane < 8) smem_wr_reduce[lane] else 0.0;
        const tot = prim.warpSum(v);
        if (lane == 0) smem_wr_reduce[0] = tot * (1.0 / 3072.0);
    }
    prim.barSync();
    const mean = smem_wr_reduce[0];

    // Pass 2: variance
    var var_sum: f32 = 0.0;
    i = tid;
    while (i < 3072) : (i += 256) {
        const d = smem_wr_buf[i] - mean;
        var_sum = @mulAdd(f32, d, d, var_sum);
    }
    const w_var = prim.warpSum(var_sum);
    if (lane == 0) smem_wr_reduce[warp] = w_var;
    prim.barSync();
    if (warp == 0) {
        const v: f32 = if (lane < 8) smem_wr_reduce[lane] else 0.0;
        const tot = prim.warpSum(v);
        if (lane == 0) smem_wr_reduce[0] = prim.fastRsqrt(tot * (1.0 / 3072.0) + eps);
    }
    prim.barSync();
    const rstd = smem_wr_reduce[0];

    // Pass 3: affine + BF16 rounding + warp Q8_0 quantization
    const oq = out_q8 + @as(usize, tok) * 768;
    const os = out_sc + @as(usize, tok) * 96;
    var blk: u32 = warp;
    while (blk < 96) : (blk += 8) {
        const elem = blk * 32 + lane;
        const raw = @mulAdd(f32, (smem_wr_buf[elem] - mean) * rstd, ln_w[elem], ln_b[elem]);
        const val = prim.bf16ToF32(prim.f32ToBf16(raw));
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

var smem_dsa_kred: [4]f32 addrspace(.shared) = undefined;

/// Fused indexer K LayerNorm(128, eps=1e-6) + per-vector int8 quant + cache write,
/// plus indexer Q (4x128) per-head int8 quant + `weights_scale * q_sc` fold!
/// Grid: `(W, 1, 1)`, Block: `(128, 1, 1)` (4 warps = 4 Q heads & 128 K dims).
export fn dsaPrepQKWriteCacheBatchKernel(
    kw_raw: [*]const f32, // [W * 132] ([0..128] = k_raw, [128..132] = w_raw)
    q_raw: [*]const f32, // [W * 512] (4 heads * 128)
    k_ln_w: [*]const f32, // [128]
    k_ln_b: [*]const f32, // [128]
    k_cache_q8: [*]u32, // [max_ctx * 32] (128 i8 / tok)
    k_cache_sc: [*]f32, // [max_ctx]
    q_q8_out: [*]u32, // [W * 4 * 32]
    w_eff_out: [*]f32, // [W * 4]
    pos0: u32,
    eps: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0); // 0..127
    const lane = tid & 31;
    const warp = tid >> 5; // 0..3

    // --- A. Indexer K LayerNorm(128) + per-vector int8 quant + cache write ---
    const kw_row = kw_raw + @as(usize, tok) * 132;
    const kv = prim.bf16ToF32(prim.f32ToBf16(kw_row[tid]));

    const ws_sum = prim.warpSum(kv);
    if (lane == 0) smem_dsa_kred[warp] = ws_sum;
    prim.barSync();
    const mean = (smem_dsa_kred[0] + smem_dsa_kred[1] + smem_dsa_kred[2] + smem_dsa_kred[3]) * (1.0 / 128.0);
    prim.barSync();

    const diff = kv - mean;
    const ws_var = prim.warpSum(diff * diff);
    if (lane == 0) smem_dsa_kred[warp] = ws_var;
    prim.barSync();
    const rstd = prim.fastRsqrt((smem_dsa_kred[0] + smem_dsa_kred[1] + smem_dsa_kred[2] + smem_dsa_kred[3]) * (1.0 / 128.0) + eps);
    prim.barSync();

    const k_normed = prim.bf16ToF32(prim.f32ToBf16(@mulAdd(f32, diff * rstd, k_ln_w[tid], k_ln_b[tid])));
    const wm_k = prim.warpMax(@abs(k_normed));
    if (lane == 0) smem_dsa_kred[warp] = wm_k;
    prim.barSync();
    const k_amax = @max(@max(smem_dsa_kred[0], smem_dsa_kred[1]), @max(smem_dsa_kred[2], smem_dsa_kred[3]));
    const k_sc = k_amax * (1.0 / 127.0);
    const k_inv = if (k_sc > 0.0) 1.0 / k_sc else 0.0;

    const kq = quantF32ToI8(k_normed, k_inv);
    const kq1: i8 = @truncate(prim.shflBflyI32(@as(i32, kq), 1));
    const kq2: i8 = @truncate(prim.shflBflyI32(@as(i32, kq), 2));
    const kq3: i8 = @truncate(prim.shflBflyI32(@as(i32, kq2), 1));
    const dst_pos = @as(usize, pos0 + tok);
    if ((lane & 3) == 0) {
        k_cache_q8[dst_pos * 32 + (tid >> 2)] = pack4i8(kq, kq1, kq2, kq3);
    }
    if (tid == 0) {
        k_cache_sc[dst_pos] = k_sc;
    }

    // --- B. Indexer Q per-head int8 quant + fold `q_sc * weights_scale` into `w_eff` ---
    // Warp `warp` handles Q head `h = warp`; lane `lane` owns 4 consecutive elements!
    const q_head = q_raw + (@as(usize, tok) * 4 + @as(usize, warp)) * 128 + @as(usize, lane) * 4;
    const q0 = prim.bf16ToF32(prim.f32ToBf16(q_head[0]));
    const q1 = prim.bf16ToF32(prim.f32ToBf16(q_head[1]));
    const q2 = prim.bf16ToF32(prim.f32ToBf16(q_head[2]));
    const q3 = prim.bf16ToF32(prim.f32ToBf16(q_head[3]));
    const q_amax = prim.warpMax(@max(@max(@abs(q0), @abs(q1)), @max(@abs(q2), @abs(q3))));
    const q_sc = q_amax * (1.0 / 127.0);
    const q_inv = if (q_sc > 0.0) 1.0 / q_sc else 0.0;
    q_q8_out[(@as(usize, tok) * 4 + @as(usize, warp)) * 32 + lane] = pack4i8(
        quantF32ToI8(q0, q_inv),
        quantF32ToI8(q1, q_inv),
        quantF32ToI8(q2, q_inv),
        quantF32ToI8(q3, q_inv),
    );
    if (lane == 0) {
        const w_raw = prim.bf16ToF32(prim.f32ToBf16(kw_row[128 + warp]));
        w_eff_out[@as(usize, tok) * 4 + warp] = w_raw * q_sc * dsa_weights_scale;
    }
}

var smem_dsa_q: [4 * 4 * 32]u32 addrspace(.shared) = undefined;
var smem_dsa_w: [4 * 4]f32 addrspace(.shared) = undefined;

/// Ultra-fast `LDG.E.128` + `dp4a` DSA Lightning Indexer scorer for `W <= 4` tokens
/// over `0 .. pos0 + W - 1` (up to `1M+` keys in a single coalesced HBM streaming pass!).
/// Grid: `(min(ceil((pos0 + W) / 32), 256), 1, 1)`, Block: `(256, 1, 1)` (8 warps = 32 keys/CTA).
export fn dsaScoreBatchKernel(
    q_q8: [*]const u32, // [W * 4 * 32]
    w_eff: [*]const f32, // [W * 4]
    k_cache_q8: [*]const u32, // [max_ctx * 32] (128-byte aligned per key!)
    k_cache_sc: [*]const f32, // [max_ctx]
    scores_out: [*]f32, // [W * score_stride]
    pos0: u32,
    n_tok: u32,
    score_stride: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const sub = lane & 7; // 8 threads per key (each loads 1 x LDG.E.128 = 16 bytes)
    const key_in_warp = lane >> 3; // 0..3 (4 keys per warp)

    // Load all `W * 4 * 32` Q words and `W * 4` weights into SMEM
    const total_q_words = n_tok * 128;
    var qi = tid;
    while (qi < total_q_words) : (qi += 256) {
        smem_dsa_q[qi] = q_q8[qi];
    }
    if (tid < n_tok * 4) {
        smem_dsa_w[tid] = w_eff[tid];
    }
    prim.barSync();

    const n_keys = pos0 + n_tok;
    const grid_x = asm ("mov.u32 %[out], %nctaid.x;"
        : [out] "=r" (-> u32),
    );
    const grid_stride = 32 * grid_x;
    var warp_base_key = @workGroupId(0) * 32 + warp * 4;
    while (warp_base_key < n_keys) : (warp_base_key += grid_stride) {
        const key_idx = warp_base_key + key_in_warp;
        const valid = key_idx < n_keys;
        var kv: [4]u32 = .{ 0, 0, 0, 0 };
        var k_sc: f32 = 0.0;
        if (valid) {
            const k_ptr: *align(16) const @Vector(4, u32) = @ptrCast(@alignCast(k_cache_q8 + @as(usize, key_idx) * 32 + @as(usize, sub) * 4));
            kv = k_ptr.*;
            if (sub == 0) k_sc = k_cache_sc[key_idx];
        }

        var tok: u32 = 0;
        while (tok < n_tok) : (tok += 1) {
            var sum_f: f32 = 0.0;
            inline for (0..4) |h| {
                const qb = (tok * 4 + @as(u32, @intCast(h))) * 32 + sub * 4;
                var d: i32 = 0;
                d = dp4a(kv[0], smem_dsa_q[qb + 0], d);
                d = dp4a(kv[1], smem_dsa_q[qb + 1], d);
                d = dp4a(kv[2], smem_dsa_q[qb + 2], d);
                d = dp4a(kv[3], smem_dsa_q[qb + 3], d);
                // 8-lane sub-warp sum (all 32 lanes active -> zero shfl UB!)
                d += prim.shflBflyI32(d, 1);
                d += prim.shflBflyI32(d, 2);
                d += prim.shflBflyI32(d, 4);
                if (sub == 0 and d > 0) {
                    sum_f = @mulAdd(f32, @floatFromInt(d), smem_dsa_w[tok * 4 + @as(u32, @intCast(h))], sum_f);
                }
            }
            if (valid and sub == 0) {
                const cur_pos = pos0 + tok;
                scores_out[@as(usize, tok) * @as(usize, score_stride) + key_idx] = if (key_idx <= cur_pos) (sum_f * k_sc) else -1e30;
            }
        }
    }
}

var smem_dsa_hist: [2048]u32 addrspace(.shared) = undefined;

/// Stage 1 of bit-exact multi-CTA radix top-2048 (`64` CTAs × `256` threads per token):
/// builds global 11-bit MSB histogram over `scores[0..pos0+tok+1]` using `LDG.E.128`,
/// finds `thresh_b0` on the last arriving CTA via `ld.global.cg`, and resets `g_hist`.
/// For boundary tokens with `pos0 + tok + 1 <= 2048`, writes dense `0..n_vis` directly.
/// Grid: `(64, W, 1)`, Block: `(256, 1, 1)`.
export fn dsaTopkHistKernel(
    scores_all: [*]const f32, // [W * score_stride]
    g_hist_all: [*]u32, // [W * 2048] (must be zero before launch; reset at exit)
    g_meta_all: [*]u32, // [W * 16] (meta[2] done_cnt must be zero before launch)
    sel_pos_all: [*]u32, // [W * 2048]
    pos0: u32,
    score_stride: u32,
) callconv(.kernel) void {
    const cta = @workGroupId(0);
    const tok = @workGroupId(1);
    const tid = @workItemId(0);
    const n_vis = pos0 + tok + 1;

    if (n_vis <= dsa_topk) {
        if (cta == 0) {
            const sel = sel_pos_all + @as(usize, tok) * dsa_topk;
            var i = tid;
            while (i < n_vis) : (i += 256) sel[i] = i;
        }
        return;
    }

    const scores = scores_all + @as(usize, tok) * @as(usize, score_stride);
    const g_hist = g_hist_all + @as(usize, tok) * 2048;
    const g_meta = g_meta_all + @as(usize, tok) * 16;

    var bi = tid;
    while (bi < 2048) : (bi += 256) smem_dsa_hist[bi] = 0;
    prim.barSync();

    const n_quads = n_vis >> 2;
    const stride: u32 = 64 * 256;
    var zero_cnt: u32 = 0;
    var q = cta * 256 + tid;
    while (q < n_quads) : (q += stride) {
        const v4 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(scores + @as(usize, q) * 4))).*;
        inline for (0..4) |j| {
            if (v4[j] == 0.0) {
                zero_cnt += 1;
            } else {
                const k = dsaFloatKey(v4[j]);
                _ = @atomicRmw(u32, &smem_dsa_hist[k >> 21], .Add, 1, .monotonic);
            }
        }
    }
    if (cta == 0 and tid < (n_vis & 3)) {
        const v = scores[(n_quads << 2) + tid];
        if (v == 0.0) {
            zero_cnt += 1;
        } else {
            const k = dsaFloatKey(v);
            _ = @atomicRmw(u32, &smem_dsa_hist[k >> 21], .Add, 1, .monotonic);
        }
    }
    zero_cnt += shflBflyU32(zero_cnt, 16);
    zero_cnt += shflBflyU32(zero_cnt, 8);
    zero_cnt += shflBflyU32(zero_cnt, 4);
    zero_cnt += shflBflyU32(zero_cnt, 2);
    zero_cnt += shflBflyU32(zero_cnt, 1);
    if ((tid & 31) == 0 and zero_cnt > 0) {
        _ = @atomicRmw(u32, &smem_dsa_hist[1024], .Add, zero_cnt, .monotonic);
    }
    prim.barSync();

    bi = tid;
    while (bi < 2048) : (bi += 256) {
        const c = smem_dsa_hist[bi];
        if (c > 0) _ = @atomicRmw(u32, &g_hist[bi], .Add, c, .monotonic);
    }
    prim.barSync();

    if (tid == 0) {
        const done_ptr = &g_meta[2];
        const old = asm volatile ("atom.global.acq_rel.gpu.add.u32 %[old], [%[ptr]], 1;"
            : [old] "=r" (-> u32),
            : [ptr] "l" (done_ptr),
            : .{ .memory = true });
        smem_dsa_hist[0] = if (old == 63) 1 else 0;
    }
    prim.barSync();
    if (smem_dsa_hist[0] == 0) return;

    if (tid == 0) {
        var acc: u32 = 0;
        var b0: u32 = 2047;
        while (true) {
            const cnt = asm volatile ("ld.global.cg.u32 %[v], [%[ptr]];"
                : [v] "=r" (-> u32),
                : [ptr] "l" (&g_hist[b0]),
            );
            if (acc + cnt >= dsa_topk) {
                g_meta[0] = b0; // thresh_b0
                g_meta[1] = acc; // gt0
                g_meta[2] = 0; // reset done_cnt
                g_meta[3] = 0; // reset gt_cnt
                g_meta[4] = 0; // reset eq_cnt
                break;
            }
            acc += cnt;
            if (b0 == 0) break;
            b0 -= 1;
        }
    }
    prim.barSync();

    bi = tid;
    while (bi < 2048) : (bi += 256) g_hist[bi] = 0;
}

/// Stage 2 of bit-exact multi-CTA radix top-2048: filters `scores[0..n_vis]` in
/// parallel across 64 CTAs into `cands[0..2048)` (`b0 > thresh_b0`) and
/// `cands[2048..2048+16384)` (`b0 == thresh_b0`).
/// Grid: `(64, W, 1)`, Block: `(256, 1, 1)`.
export fn dsaTopkFilterKernel(
    scores_all: [*]const f32, // [W * score_stride]
    g_meta_all: [*]u32, // [W * 16]
    cands_all: [*]u32, // [W * (2048 + 16384) * 2]
    pos0: u32,
    score_stride: u32,
) callconv(.kernel) void {
    const cta = @workGroupId(0);
    const tok = @workGroupId(1);
    const tid = @workItemId(0);
    const n_vis = pos0 + tok + 1;
    if (n_vis <= dsa_topk) return;

    const scores = scores_all + @as(usize, tok) * @as(usize, score_stride);
    const g_meta = g_meta_all + @as(usize, tok) * 16;
    const cands = cands_all + @as(usize, tok) * (dsa_topk + dsa_max_eq_cands) * 2;
    const thresh_b0 = g_meta[0];

    const n_quads = n_vis >> 2;
    const stride: u32 = 64 * 256;
    var q = cta * 256 + tid;
    while (q < n_quads) : (q += stride) {
        const v4 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(scores + @as(usize, q) * 4))).*;
        const p_base = q << 2;
        inline for (0..4) |j| {
            const v = v4[j];
            if (!(thresh_b0 > 1024 and v == 0.0)) {
                const k = dsaFloatKey(v);
                const b0 = k >> 21;
                if (b0 > thresh_b0) {
                    const slot = @atomicRmw(u32, &g_meta[3], .Add, 1, .monotonic);
                    if (slot < dsa_topk) {
                        cands[slot * 2] = p_base + @as(u32, @intCast(j));
                        cands[slot * 2 + 1] = k;
                    }
                } else if (b0 == thresh_b0) {
                    const slot = @atomicRmw(u32, &g_meta[4], .Add, 1, .monotonic);
                    if (slot < dsa_max_eq_cands) {
                        cands[(dsa_topk + slot) * 2] = p_base + @as(u32, @intCast(j));
                        cands[(dsa_topk + slot) * 2 + 1] = k;
                    }
                }
            }
        }
    }
    if (cta == 0 and tid < (n_vis & 3)) {
        const p = (n_quads << 2) + tid;
        const k = dsaFloatKey(scores[p]);
        const b0 = k >> 21;
        if (b0 > thresh_b0) {
            const slot = @atomicRmw(u32, &g_meta[3], .Add, 1, .monotonic);
            if (slot < dsa_topk) {
                cands[slot * 2] = p;
                cands[slot * 2 + 1] = k;
            }
        } else if (b0 == thresh_b0) {
            const slot = @atomicRmw(u32, &g_meta[4], .Add, 1, .monotonic);
            if (slot < dsa_max_eq_cands) {
                cands[(dsa_topk + slot) * 2] = p;
                cands[(dsa_topk + slot) * 2 + 1] = k;
            }
        }
    }
}

var smem_dsa_fin_hist: [2048]u32 addrspace(.shared) = undefined;
var smem_dsa_top_ids: [2048]u32 addrspace(.shared) = undefined;
var smem_dsa_fin_meta: [16]u32 addrspace(.shared) = undefined;
var smem_dsa_warp_cnt: [8]u32 addrspace(.shared) = undefined;

/// Stage 3 of bit-exact multi-CTA radix top-2048 (`1` CTA × `256` threads per token):
/// finishes radix passes 2/3/4, breaks exact ties deterministically by smallest `pos`
/// via parallel warp-ballot block scan, bitonic-sorts the 2048 selected indices
/// ascending (coalesced KV access + 100% bit-exact MTP parity!), and writes `sel_pos`.
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
export fn dsaTopkFinalizeKernel(
    scores_all: [*]const f32, // [W * score_stride]
    g_meta_all: [*]const u32, // [W * 16]
    cands_all: [*]const u32, // [W * (2048 + 16384) * 2]
    sel_pos_all: [*]u32, // [W * 2048]
    pos0: u32,
    score_stride: u32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const n_vis = pos0 + tok + 1;
    if (n_vis <= dsa_topk) return;

    const scores = scores_all + @as(usize, tok) * @as(usize, score_stride);
    const g_meta = g_meta_all + @as(usize, tok) * 16;
    const cands = cands_all + @as(usize, tok) * (dsa_topk + dsa_max_eq_cands) * 2;
    const sel_pos = sel_pos_all + @as(usize, tok) * dsa_topk;

    const thresh_b0 = g_meta[0];
    const gt0 = g_meta[1];
    const gt_cnt = g_meta[3];
    const eq_cnt = g_meta[4];
    const use_cands = (eq_cnt <= dsa_max_eq_cands);

    // Copy strictly-greater winners (`gt_cnt < 2048`) into SMEM
    var ci = tid;
    while (ci < gt_cnt) : (ci += 256) {
        smem_dsa_top_ids[ci] = cands[ci * 2];
    }

    // Pass 2: middle 11-bit histogram [20:10] within thresh_b0
    var bi = tid;
    while (bi < 2048) : (bi += 256) smem_dsa_fin_hist[bi] = 0;
    prim.barSync();

    if (use_cands) {
        var ei = tid;
        while (ei < eq_cnt) : (ei += 256) {
            const k = cands[(dsa_topk + ei) * 2 + 1];
            _ = @atomicRmw(u32, &smem_dsa_fin_hist[(k >> 10) & 0x7FF], .Add, 1, .monotonic);
        }
    } else {
        var p = tid;
        while (p < n_vis) : (p += 256) {
            const k = dsaFloatKey(scores[p]);
            if ((k >> 21) == thresh_b0) {
                _ = @atomicRmw(u32, &smem_dsa_fin_hist[(k >> 10) & 0x7FF], .Add, 1, .monotonic);
            }
        }
    }
    prim.barSync();

    if (tid == 0) {
        var acc: u32 = gt0;
        var b1: u32 = 2047;
        while (true) {
            const cnt = smem_dsa_fin_hist[b1];
            if (acc + cnt >= dsa_topk) {
                smem_dsa_fin_meta[2] = b1;
                smem_dsa_fin_meta[3] = acc;
                break;
            }
            acc += cnt;
            if (b1 == 0) break;
            b1 -= 1;
        }
    }
    prim.barSync();
    const thresh_b1 = smem_dsa_fin_meta[2];
    const gt1 = smem_dsa_fin_meta[3];
    const hi22 = (thresh_b0 << 11) | thresh_b1;

    // Pass 3: low 10-bit histogram [9:0] within hi22
    bi = tid;
    while (bi < 1024) : (bi += 256) smem_dsa_fin_hist[bi] = 0;
    prim.barSync();

    if (use_cands) {
        var ei = tid;
        while (ei < eq_cnt) : (ei += 256) {
            const k = cands[(dsa_topk + ei) * 2 + 1];
            if ((k >> 10) == hi22) {
                _ = @atomicRmw(u32, &smem_dsa_fin_hist[k & 0x3FF], .Add, 1, .monotonic);
            }
        }
    } else {
        var p = tid;
        while (p < n_vis) : (p += 256) {
            const k = dsaFloatKey(scores[p]);
            if ((k >> 10) == hi22) {
                _ = @atomicRmw(u32, &smem_dsa_fin_hist[k & 0x3FF], .Add, 1, .monotonic);
            }
        }
    }
    prim.barSync();

    if (tid == 0) {
        var acc: u32 = gt1;
        var b2: u32 = 1023;
        while (true) {
            const cnt = smem_dsa_fin_hist[b2];
            if (acc + cnt >= dsa_topk) {
                smem_dsa_fin_meta[4] = (hi22 << 10) | b2; // thresh_key
                smem_dsa_fin_meta[5] = dsa_topk - acc; // need_eq
                smem_dsa_fin_meta[6] = cnt; // eq_total
                smem_dsa_fin_meta[7] = gt_cnt; // write_idx
                break;
            }
            acc += cnt;
            if (b2 == 0) break;
            b2 -= 1;
        }
    }
    prim.barSync();
    const thresh_key = smem_dsa_fin_meta[4];
    const need_eq = smem_dsa_fin_meta[5];
    const eq_total = smem_dsa_fin_meta[6];
    const take_all_eq = (eq_total == need_eq);

    // Pass 4: gather remaining winners `k > thresh_key` (plus `==` if no partial tie)
    if (use_cands) {
        var ei = tid;
        while (ei < eq_cnt) : (ei += 256) {
            const pid = cands[(dsa_topk + ei) * 2];
            const k = cands[(dsa_topk + ei) * 2 + 1];
            if (k > thresh_key or (take_all_eq and k == thresh_key)) {
                const slot = @atomicRmw(u32, &smem_dsa_fin_meta[7], .Add, 1, .monotonic);
                if (slot < dsa_topk) smem_dsa_top_ids[slot] = pid;
            }
        }
    } else {
        var p = tid;
        while (p < n_vis) : (p += 256) {
            const k = dsaFloatKey(scores[p]);
            if ((k >> 21) == thresh_b0 and (k > thresh_key or (take_all_eq and k == thresh_key))) {
                const slot = @atomicRmw(u32, &smem_dsa_fin_meta[7], .Add, 1, .monotonic);
                if (slot < dsa_topk) smem_dsa_top_ids[slot] = p;
            }
        }
    }
    prim.barSync();

    // Deterministic smallest-`pos` tie-breaking via warp-ballot parallel block scan!
    if (!take_all_eq) {
        var base: u32 = 0;
        while (base < n_vis) : (base += 256) {
            const p = base + tid;
            const is_eq = (p < n_vis) and (dsaFloatKey(scores[p]) == thresh_key);
            const ballot = warpBallot(is_eq);
            const lane_mask: u32 = (@as(u32, 1) << @intCast(lane)) - 1;
            const lane_off: u32 = @popCount(ballot & lane_mask);
            if (lane == 0) smem_dsa_warp_cnt[warp] = @popCount(ballot);
            prim.barSync();

            var warp_base: u32 = 0;
            var w_i: u32 = 0;
            while (w_i < warp) : (w_i += 1) warp_base += smem_dsa_warp_cnt[w_i];
            var chunk_tot: u32 = 0;
            inline for (0..8) |wi| chunk_tot += smem_dsa_warp_cnt[wi];

            const w_cur = smem_dsa_fin_meta[7];
            if (is_eq) {
                const dst = w_cur + warp_base + lane_off;
                if (dst < dsa_topk) smem_dsa_top_ids[dst] = p;
            }
            prim.barSync();
            if (tid == 0) {
                smem_dsa_fin_meta[7] = @min(dsa_topk, w_cur + chunk_tot);
            }
            prim.barSync();
            if (smem_dsa_fin_meta[7] >= dsa_topk) break;
        }
    }

    // Pass 5: Bitonic sort `smem_dsa_top_ids[0..2048]` ascending (100% deterministic + coalesced KV!)
    var k_len: u32 = 2;
    while (k_len <= dsa_topk) : (k_len <<= 1) {
        var j_step: u32 = k_len >> 1;
        while (j_step > 0) : (j_step >>= 1) {
            const mask = j_step - 1;
            var pair: u32 = tid;
            while (pair < (dsa_topk >> 1)) : (pair += 256) {
                const i = ((pair & ~mask) << 1) | (pair & mask);
                const ixj = i | j_step;
                const a = smem_dsa_top_ids[i];
                const b = smem_dsa_top_ids[ixj];
                const asc = (i & k_len) == 0;
                if ((asc and a > b) or (!asc and a < b)) {
                    smem_dsa_top_ids[i] = b;
                    smem_dsa_top_ids[ixj] = a;
                }
            }
            prim.barSync();
        }
    }

    var oi = tid;
    while (oi < dsa_topk) : (oi += 256) {
        sel_pos[oi] = smem_dsa_top_ids[oi];
    }
}

/// Writes `W` new `(k, v)` vectors into compact `Q8_0` MQA KV cache (`272 B/vec`:
/// `256 x i8` + `8 x f16` block-32 scales, 16-byte aligned) at `pos0 .. pos0 + W - 1`.
/// Grid: `(W, 2, 1)` (`y=0` K, `y=1` V), Block: `(256, 1, 1)` (8 warps = 8 Q8 blocks).
export fn mqaWriteKvQ8BatchKernel(
    k_in: [*]const f32, // [W * 256]
    v_in: [*]const f32, // [W * 256]
    k_cache: [*]u8, // [max_ctx * 272]
    v_cache: [*]u8, // [max_ctx * 272]
    pos0: u32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const is_v = @workGroupId(1);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5; // 0..7

    const src = (if (is_v == 0) k_in else v_in) + @as(usize, tok) * 256;
    const dst_base = (if (is_v == 0) k_cache else v_cache) + @as(usize, pos0 + tok) * mqa_q8_row_bytes;

    const val = src[tid];
    const amax = prim.warpMax(@abs(val));
    const sc = amax * (1.0 / 127.0);
    const inv = if (sc > 0.0) 1.0 / sc else 0.0;
    const q = quantF32ToI8(val, inv);

    dst_base[tid] = @bitCast(q);
    if (lane == 0) {
        const scales: [*]u16 = @ptrCast(@alignCast(dst_base + 256));
        const sc_f16: f16 = @floatCast(sc);
        scales[warp] = @bitCast(sc_f16);
    }
}

/// Causal NoPE MQA attention reading compact `Q8_0` KV cache (`272 B/vec`, fits
/// full `1,048,576` tokens in `4.25 GiB` VRAM across all 8 MQA layers!).
/// Supports both dense (`n_vis <= 2048` or `use_sparse == 0`) and DSA sparse top-2048!
/// Grid: `(16, W, 1)`, Block: `(256, 1, 1)`.
export fn mqaAttnQ8BatchKernel(
    q_in: [*]const f32, // [W * 16 * 256]
    k_cache: [*]const u8, // [max_ctx * 272]
    v_cache: [*]const u8, // [max_ctx * 272]
    sel_pos: [*]const u32, // [W * 2048]
    out: [*]f32, // [W * 16 * 256]
    pos0: u32,
    use_sparse: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const tok = @workGroupId(1);
    const tid = @workItemId(0);
    const blk = tid >> 5; // 0..7
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

    const q_val = q_in[(@as(usize, tok) * 16 + @as(usize, h)) * 256 + tid] * 0.0625;
    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: f32 = 0.0;

    var step: u32 = 0;
    while (step < total_steps) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
        const row_off = @as(usize, t) * mqa_q8_row_bytes;
        const kr = k_cache + row_off;
        const vr = v_cache + row_off;
        const ks: [*]const u16 = @ptrCast(@alignCast(kr + 256));
        const vs: [*]const u16 = @ptrCast(@alignCast(vr + 256));

        const kt = @as(f32, @floatFromInt(@as(i8, @bitCast(kr[tid])))) * prim.f16ToF32(ks[blk]);
        const vt = @as(f32, @floatFromInt(@as(i8, @bitCast(vr[tid])))) * prim.f16ToF32(vs[blk]);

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

const mqa_flash_splits: u32 = 8;

/// Split-K FlashDecoding Stage 1 for compact `Q8_0` NoPE MQA (`8` splits × `16` heads = `128 * W`
/// CTAs saturating all 82 RTX 3090 SMs, ~6x faster than single-CTA at `ctx >= 512..1M`!).
/// Grid: `(16, 8, W)`, Block: `(256, 1, 1)`.
export fn mqaAttnQ8SplitKernel(
    q_in: [*]const f32, // [W * 16 * 256]
    k_cache: [*]const u8, // [max_ctx * 272]
    v_cache: [*]const u8, // [max_ctx * 272]
    sel_pos: [*]const u32, // [W * 2048]
    part_o: [*]f32, // [W * 16 * 8 * 256]
    part_m: [*]f32, // [W * 16 * 8]
    part_l: [*]f32, // [W * 16 * 8]
    pos0: u32,
    use_sparse: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const split = @workGroupId(1);
    const tok = @workGroupId(2);
    const tid = @workItemId(0);
    const blk = tid >> 5;
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const chunk: u32 = (total_steps + mqa_flash_splits - 1) / mqa_flash_splits;
    const s_start: u32 = split * chunk;
    const s_end: u32 = @min(s_start + chunk, total_steps);
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

    const q_val = q_in[(@as(usize, tok) * 16 + @as(usize, h)) * 256 + tid] * 0.0625;
    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: f32 = 0.0;

    var step: u32 = s_start;
    while (step < s_end) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
        const row_off = @as(usize, t) * mqa_q8_row_bytes;
        const kr = k_cache + row_off;
        const vr = v_cache + row_off;
        const ks: [*]const u16 = @ptrCast(@alignCast(kr + 256));
        const vs: [*]const u16 = @ptrCast(@alignCast(vr + 256));

        const kt = @as(f32, @floatFromInt(@as(i8, @bitCast(kr[tid])))) * prim.f16ToF32(ks[blk]);
        const vt = @as(f32, @floatFromInt(@as(i8, @bitCast(vr[tid])))) * prim.f16ToF32(vs[blk]);

        const score = blockSum256(q_val * kt, tid);
        const new_max = @max(m_max, score);
        const alpha = prim.fastExp(m_max - new_max);
        const p = prim.fastExp(score - new_max);
        acc = @mulAdd(f32, acc, alpha, p * vt);
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = new_max;
    }

    const slot = (@as(usize, tok) * 16 + @as(usize, h)) * mqa_flash_splits + @as(usize, split);
    part_o[slot * 256 + tid] = acc;
    if (tid == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
}

/// Split-K FlashDecoding Stage 1 for `F16` NoPE MQA (`8` splits × `16` heads = `128 * W` CTAs).
/// Grid: `(16, 8, W)`, Block: `(256, 1, 1)`.
export fn mqaAttnF16SplitKernel(
    q_in: [*]const f32, // [W * 16 * 256]
    k_cache: [*]const u16, // [max_ctx * 256]
    v_cache: [*]const u16, // [max_ctx * 256]
    sel_pos: [*]const u32, // [W * 2048]
    part_o: [*]f32, // [W * 16 * 8 * 256]
    part_m: [*]f32, // [W * 16 * 8]
    part_l: [*]f32, // [W * 16 * 8]
    pos0: u32,
    use_sparse: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const split = @workGroupId(1);
    const tok = @workGroupId(2);
    const tid = @workItemId(0);
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const chunk: u32 = (total_steps + mqa_flash_splits - 1) / mqa_flash_splits;
    const s_start: u32 = split * chunk;
    const s_end: u32 = @min(s_start + chunk, total_steps);
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

    const q_val = q_in[(@as(usize, tok) * 16 + @as(usize, h)) * 256 + tid] * 0.0625;
    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: f32 = 0.0;

    var step: u32 = s_start;
    while (step < s_end) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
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

    const slot = (@as(usize, tok) * 16 + @as(usize, h)) * mqa_flash_splits + @as(usize, split);
    part_o[slot * 256 + tid] = acc;
    if (tid == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
}

/// Split-K FlashDecoding Stage 2: exact log-sum-exp combine across `8` splits.
/// Grid: `(16, W, 1)`, Block: `(256, 1, 1)`.
export fn mqaAttnReduceKernel(
    part_o: [*]const f32, // [W * 16 * 8 * 256]
    part_m: [*]const f32, // [W * 16 * 8]
    part_l: [*]const f32, // [W * 16 * 8]
    out: [*]f32, // [W * 16 * 256]
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const tok = @workGroupId(1);
    const tid = @workItemId(0);
    const base_slot = (@as(usize, tok) * 16 + @as(usize, h)) * mqa_flash_splits;

    var g_max: f32 = -1e30;
    inline for (0..mqa_flash_splits) |s| {
        const l = part_l[base_slot + s];
        if (l > 0.0) {
            const m = part_m[base_slot + s];
            if (m > g_max) g_max = m;
        }
    }

    var total_l: f32 = 0.0;
    var total_o: f32 = 0.0;
    inline for (0..mqa_flash_splits) |s| {
        const l = part_l[base_slot + s];
        if (l > 0.0) {
            const w = prim.fastExp(part_m[base_slot + s] - g_max);
            total_l = @mulAdd(f32, w, l, total_l);
            total_o = @mulAdd(f32, w, part_o[(base_slot + s) * 256 + tid], total_o);
        }
    }

    const inv_l = if (total_l > 0.0) 1.0 / total_l else 0.0;
    out[(@as(usize, tok) * 16 + @as(usize, h)) * 256 + tid] = prim.bf16ToF32(prim.f32ToBf16(total_o * inv_l));
}

// ---- 12. Batched Prefill Kernels (`r = 32..1024`, IMMA.16832, `#121`) -------

inline fn imma16832(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) struct { d0: i32, d1: i32, d2: i32, d3: i32 } {
    var d0: i32 = undefined;
    var d1: i32 = undefined;
    var d2: i32 = undefined;
    var d3: i32 = undefined;
    const zero: i32 = 0;
    asm volatile ("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " ++
            "{%[d0], %[d1], %[d2], %[d3]}, " ++
            "{%[a0], %[a1], %[a2], %[a3]}, " ++
            "{%[b0], %[b1]}, " ++
            "{%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
          [d2] "=r" (d2),
          [d3] "=r" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "r" (zero),
          [c1] "r" (zero),
          [c2] "r" (zero),
          [c3] "r" (zero),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Broadcasts `[R, 3072]` token embeddings into 3-stream Wide Residual `[R, 3, 3072]`.
/// Grid: `(12, R, 1)`, Block: `(256, 1, 1)`.
export fn embedBroadcastPrefillKernel(
    emb_in: [*]const f32, // [R * 3072]
    streams: [*]f32, // [R * 3 * 3072]
) callconv(.kernel) void {
    const idx = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= 3072) return;
    const tok = @workGroupId(1);
    const v = emb_in[@as(usize, tok) * 3072 + idx];
    const st = streams + @as(usize, tok) * 3 * 3072;
    st[idx] = v;
    st[3072 + idx] = v;
    st[6144 + idx] = v;
}

const imma_bn: u32 = 64;
const imma_stride_u32: u32 = 20; // 16 u32 (64 B) + 4 u32 padding -> 0 bank conflicts

var smem_imma_sa: [64 * imma_stride_u32]u32 addrspace(.shared) = undefined;
var smem_imma_sb: [imma_bn * imma_stride_u32]u32 addrspace(.shared) = undefined;
var smem_imma_xs: [2 * 64]f32 addrspace(.shared) = undefined;
var smem_imma_ws: [2 * imma_bn]f32 addrspace(.shared) = undefined;

/// Shared `sm_86` `IMMA.16832` Q8_0 GEMM implementation (`Y[M, N] = act(X_q8[M, K] @ W_q8[N, K]^T)`).
/// Each `K = 32` IMMA wave matches ONE exact Q8_0 block (per-32 scale), immediately
/// scaling exact `i32` partial dots by `xs * ws` into `f32` accumulators (`0` spills).
/// Requires `k_cols` to be a multiple of `64` (all NemoChonk dense projections are multiples of `256`).
inline fn gemmQ8ImmaImpl(
    comptime bm: u32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
    act_mode: u32,
) void {
    @setFloatMode(.optimized);
    const m_tiles: u32 = bm / 32; // 1 for bm=32, 2 for bm=64
    const cta_n: u32 = @workGroupId(0) * imma_bn;
    const cta_m: u32 = @workGroupId(1) * bm;
    const tid: u32 = @workItemId(0); // 0..127 (4 warps)
    const warp_id: u32 = tid >> 5; // 0..3
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * (m_tiles * 16);
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2; // 0..7
    const tid4: u32 = lane & 3; // 0..3

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));
    const k_v4: u32 = k_cols >> 4;
    const n_blocks: u32 = k_cols >> 5;
    const n_k64: u32 = k_cols >> 6;
    const row_bytes: usize = @as(usize, k_cols) + @as(usize, n_blocks) * 2;

    const ar: u32 = tid >> 2; // 0..31
    const ac4: u32 = tid & 3; // 0..3

    var acc: [m_tiles][4][4]f32 = @splat(@splat(@splat(0.0)));

    var k_tile: u32 = 0;
    while (k_tile < n_k64) : (k_tile += 1) {
        const blk0: u32 = k_tile * 2;
        const k_v4_base: u32 = k_tile * 4;
        const k_byte_off: usize = @as(usize, k_tile) * 64 + @as(usize, ac4) * 16;

        // 1. Load X tile into `smem_imma_sa[bm][16 u32]` via `LDG.E.128`
        inline for (0..m_tiles) |p| {
            const mr: u32 = @as(u32, @intCast(p)) * 32 + ar;
            const gr: u32 = cta_m + mr;
            const va: V4 = if (gr < n_tok)
                x_v4[@as(usize, gr) * k_v4 + k_v4_base + ac4]
            else
                @splat(0);
            const sa_off = mr * imma_stride_u32 + ac4 * 4;
            smem_imma_sa[sa_off + 0] = va[0];
            smem_imma_sa[sa_off + 1] = va[1];
            smem_imma_sa[sa_off + 2] = va[2];
            smem_imma_sa[sa_off + 3] = va[3];
        }

        // 2. Load W tile into `smem_imma_sb[64][16 u32]` via `LDG.E.128`
        inline for (0..2) |p| {
            const nr: u32 = @as(u32, @intCast(p)) * 32 + ar;
            const gn: u32 = cta_n + nr;
            const vb: V4 = if (gn < n_rows)
                @as(*align(16) const V4, @ptrCast(@alignCast(w_base + @as(usize, gn) * row_bytes + k_byte_off))).*
            else
                @splat(0);
            const sb_off = nr * imma_stride_u32 + ac4 * 4;
            smem_imma_sb[sb_off + 0] = vb[0];
            smem_imma_sb[sb_off + 1] = vb[1];
            smem_imma_sb[sb_off + 2] = vb[2];
            smem_imma_sb[sb_off + 3] = vb[3];
        }

        // 3. Stage per-32 scales for both k32 halves (`blk0` and `blk0 + 1`)
        if (comptime bm == 64) {
            const half: u32 = tid >> 6; // 0 or 1
            const r: u32 = tid & 63;
            const gr: u32 = cta_m + r;
            smem_imma_xs[tid] = if (gr < n_tok) x_sc[@as(usize, gr) * n_blocks + blk0 + half] else 0.0;
        } else {
            if (tid < 64) {
                const half: u32 = tid >> 5; // 0 or 1
                const r: u32 = tid & 31;
                const gr: u32 = cta_m + r;
                smem_imma_xs[half * 64 + r] = if (gr < n_tok) x_sc[@as(usize, gr) * n_blocks + blk0 + half] else 0.0;
            }
        }
        {
            const half: u32 = tid >> 6; // 0 or 1
            const c: u32 = tid & 63;
            const gn: u32 = cta_n + c;
            if (gn < n_rows) {
                const w_scales: [*]const u16 = @ptrCast(@alignCast(w_base + @as(usize, gn) * row_bytes + k_cols));
                smem_imma_ws[tid] = prim.f16ToF32(w_scales[blk0 + half]);
            } else {
                smem_imma_ws[tid] = 0.0;
            }
        }

        prim.barSync();

        // 4. Two k32 `IMMA.16832` waves (1 per Q8_0 block -> immediate exact rescale into f32!)
        inline for (0..2) |ks| {
            const k_off: u32 = @as(u32, @intCast(ks)) * 8;
            const col0: u32 = k_off + tid4;
            const col1: u32 = col0 + 4;
            const sc_base: u32 = @as(u32, @intCast(ks)) * 64;

            var a_frag: [m_tiles][4]u32 = undefined;
            var xs0_arr: [m_tiles]f32 = undefined;
            var xs1_arr: [m_tiles]f32 = undefined;
            inline for (0..m_tiles) |mi| {
                const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                const r1 = r0 + 8;
                a_frag[mi][0] = smem_imma_sa[r0 * imma_stride_u32 + col0];
                a_frag[mi][1] = smem_imma_sa[r1 * imma_stride_u32 + col0];
                a_frag[mi][2] = smem_imma_sa[r0 * imma_stride_u32 + col1];
                a_frag[mi][3] = smem_imma_sa[r1 * imma_stride_u32 + col1];
                xs0_arr[mi] = smem_imma_xs[sc_base + r0];
                xs1_arr[mi] = smem_imma_xs[sc_base + r1];
            }

            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = smem_imma_sb[n0 * imma_stride_u32 + col0];
                const b1 = smem_imma_sb[n0 * imma_stride_u32 + col1];
                const lc0 = warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
                const ws0 = smem_imma_ws[sc_base + lc0];
                const ws1 = smem_imma_ws[sc_base + lc0 + 1];

                inline for (0..m_tiles) |mi| {
                    const d = imma16832(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                    acc[mi][ni][0] = @mulAdd(f32, @floatFromInt(d.d0), xs0_arr[mi] * ws0, acc[mi][ni][0]);
                    acc[mi][ni][1] = @mulAdd(f32, @floatFromInt(d.d1), xs0_arr[mi] * ws1, acc[mi][ni][1]);
                    acc[mi][ni][2] = @mulAdd(f32, @floatFromInt(d.d2), xs1_arr[mi] * ws0, acc[mi][ni][2]);
                    acc[mi][ni][3] = @mulAdd(f32, @floatFromInt(d.d3), xs1_arr[mi] * ws1, acc[mi][ni][3]);
                }
            }
        }

        prim.barSync();
    }

    // 5. Store output tile with optional `clamped_relu2(16.0)`
    inline for (0..m_tiles) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            if (r0 < n_tok) {
                const row_off = @as(usize, r0) * n_rows;
                if (c0 < n_rows) out[row_off + c0] = if (act_mode == 1) clampedRelu2(acc[mi][ni][0]) else acc[mi][ni][0];
                if (c1 < n_rows) out[row_off + c1] = if (act_mode == 1) clampedRelu2(acc[mi][ni][1]) else acc[mi][ni][1];
            }
            if (r1 < n_tok) {
                const row_off = @as(usize, r1) * n_rows;
                if (c0 < n_rows) out[row_off + c0] = if (act_mode == 1) clampedRelu2(acc[mi][ni][2]) else acc[mi][ni][2];
                if (c1 < n_rows) out[row_off + c1] = if (act_mode == 1) clampedRelu2(acc[mi][ni][3]) else acc[mi][ni][3];
            }
        }
    }
}

/// `BM = 32, BN = 64, BK = 64` INT8 Tensor Core (`IMMA.16832`) Q8_0 GEMM for `n_tok <= 32`.
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 32), 1)`, Block: `(128, 1, 1)`.
export fn gemmQ8Imma32Kernel(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
    act_mode: u32,
) callconv(.kernel) void {
    gemmQ8ImmaImpl(32, w_base, x_q8, x_sc, out, n_rows, k_cols, n_tok, act_mode);
}

/// `BM = 64, BN = 64, BK = 64` INT8 Tensor Core (`IMMA.16832`) Q8_0 GEMM for `n_tok > 32`.
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 64), 1)`, Block: `(128, 1, 1)`.
export fn gemmQ8Imma64Kernel(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
    act_mode: u32,
) callconv(.kernel) void {
    gemmQ8ImmaImpl(64, w_base, x_q8, x_sc, out, n_rows, k_cols, n_tok, act_mode);
}

/// Sequential GDP conv1d + SiLU over arbitrary `n_tok` (`1..512`) with ZERO snapshot overhead.
/// Grid: `(66, 1, 1)`, Block: `(256, 1, 1)`.
export fn gdpConvSiluPrefillKernel(
    q_raw: [*]const f32, // [n_tok * 3072]
    k_raw: [*]const f32, // [n_tok * 9216]
    v_raw: [*]const f32, // [n_tok * 4608]
    conv_state: [*]f32, // [16896 * 3]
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
    }

    conv_state[sb + 0] = s0;
    conv_state[sb + 1] = s1;
    conv_state[sb + 2] = s2;
}

/// High-occupancy prefill GDP Delta-Rule (1 v-row per warp = `384` CTAs = `1536` warps,
/// `4x` higher SM parallelism than `gdpDeltaFastKernel`, zero `barSync`, zero snapshots!).
/// Keeps `S[h, v, k]` in registers across ALL `n_tok` tokens!
/// Grid: `(24, 16, 1)`, Block: `(128, 1, 1)`.
export fn gdpDeltaPrefillKernel(
    qkv_act: [*]const f32, // [n_tok * 16896]
    decay_logit: [*]const f32, // [n_tok * 24]
    beta_logit: [*]const f32, // [n_tok * 72]
    a_log: [*]const f32, // [24]
    dt_bias: [*]const f32, // [24]
    ssm_state: [*]f32, // [24 * 64 * 128]
    out_raw: [*]f32, // [n_tok * 1536]
    n_tok: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const v_grp = @workGroupId(1); // 0..15 (4 v-rows per CTA)
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5; // 0..3 (1 v-row per warp)
    const v_idx = v_grp * 4 + warp;
    const k_off = lane * 4;

    const a_exp = prim.fastExp(a_log[h]);
    const dtb = dt_bias[h];
    const s_ptr: *align(16) @Vector(4, f32) = @ptrCast(@alignCast(
        ssm_state + @as(usize, h) * 64 * 128 + @as(usize, v_idx) * 128 + k_off,
    ));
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

        const o_val = prim.warpSum(dot4f(sv, qn));
        if (lane == 0) out_raw[@as(usize, tok) * 1536 + @as(usize, h) * 64 + v_idx] = o_val;
    }

    s_ptr.* = sv;
}

/// CSR-indexed deduplicated GPU Hot-Expert `w1` (`768 -> 4096`) + `clamped_relu2(16.0)`
/// for arbitrary prefill batch size `R`: reads each unique expert's MXFP4 weights ONCE!
/// Grid: `(1024, n_uniq_wave, 1)`, Block: `(128, 1, 1)`.
export fn mxfp4HotW1PrefillKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    uniq_offsets: [*]const u32,
    flat_toks: [*]const u32,
    x_q8: [*]const u32, // [R * 192]
    x_sc: [*]const f32, // [R * 24]
    h1_out: [*]f32, // [max_wave_slots * 4096]
    u_base: u32,
    slot_base: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    const u = u_base + @workGroupId(1);

    const slab_idx = uniq_slabs[u];
    const start = uniq_offsets[u];
    const end = uniq_offsets[u + 1];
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

    var slot: u32 = start;
    while (slot < end) : (slot += 1) {
        const tok = flat_toks[slot] >> 4;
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
            h1_out[@as(usize, slot - slot_base) * 4096 + row] = clampedRelu2(total);
        }
    }
}

/// CSR-indexed deduplicated GPU Hot-Expert `w2` (`4096 -> 768`) with 4-token tiling
/// and deterministic per-`(tok, kslot)` writes into `hot_out[(tok * 10 + kslot) * 768 + row]`
/// (unscaled; fused `@mulAdd` with `top_weights` happens in exact router order in epilogue!).
/// Grid: `(192, n_uniq_wave, 1)`, Block: `(128, 1, 1)` (4 warps = 4 rows/CTA).
export fn mxfp4HotW2PrefillKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    uniq_offsets: [*]const u32,
    flat_toks: [*]const u32, // packed `(tok << 4) | kslot`
    h1_q8: [*]const u32, // [max_wave_slots * 1024]
    h1_sc: [*]const f32, // [max_wave_slots * 128]
    hot_out: [*]f32, // [R * 10 * 768]
    u_base: u32,
    slot_base: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    const u = u_base + @workGroupId(1);

    const slab_idx = uniq_slabs[u];
    const start = uniq_offsets[u];
    const end = uniq_offsets[u + 1];
    const base = slab_pool + @as(usize, slab_idx) * slab_total_bytes;
    const w_row = base + slab_w2_q_off + @as(usize, row) * 2048;
    const s_row = base + slab_w2_s_off + @as(usize, row) * 128;

    var s_cur: u32 = start;
    while (s_cur < end) : (s_cur += 4) {
        const cnt: u32 = @min(4, end - s_cur);
        const o0: u32 = s_cur - slot_base;
        const o1: u32 = if (cnt > 1) o0 + 1 else 0;
        const o2: u32 = if (cnt > 2) o0 + 2 else 0;
        const o3: u32 = if (cnt > 3) o0 + 3 else 0;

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
        if (lane == 0) {
            const tk0 = flat_toks[s_cur];
            hot_out[(@as(usize, tk0 >> 4) * 10 + @as(usize, tk0 & 15)) * 768 + row] = d0;
        }
        if (cnt > 1) {
            const d1 = prim.warpSum(acc1);
            if (lane == 0) {
                const tk1 = flat_toks[s_cur + 1];
                hot_out[(@as(usize, tk1 >> 4) * 10 + @as(usize, tk1 & 15)) * 768 + row] = d1;
            }
        }
        if (cnt > 2) {
            const d2 = prim.warpSum(acc2);
            if (lane == 0) {
                const tk2 = flat_toks[s_cur + 2];
                hot_out[(@as(usize, tk2 >> 4) * 10 + @as(usize, tk2 & 15)) * 768 + row] = d2;
            }
        }
        if (cnt > 3) {
            const d3 = prim.warpSum(acc3);
            if (lane == 0) {
                const tk3 = flat_toks[s_cur + 3];
                hot_out[(@as(usize, tk3 >> 4) * 10 + @as(usize, tk3 & 15)) * 768 + row] = d3;
            }
        }
    }
}

/// Arbitrary-batch deterministic routed epilogue (exact router-order `0..9` `@mulAdd` GPU hot sum
/// + CPU partial sum -> latent RMSNorm(768) -> Q8_0, bit-identical to `stepToken`!).
/// Grid: `(R, 1, 1)`, Block: `(256, 1, 1)`.
export fn routedEpiloguePrefillKernel(
    hot_out: [*]const f32, // [R * 10 * 768]
    hot_masks: [*]const u32, // [R] (bit `k` set iff router slot `k` is hot)
    top_weights: [*]const f32, // [R * 10]
    cpu_acc: [*]const f32, // [R * 768]
    norm_w: [*]const f32, // [768]
    out_q8: [*]u32, // [R * 192]
    out_sc: [*]f32, // [R * 24]
    has_gpu: u32,
    has_cpu: u32,
    eps: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const hbase = hot_out + @as(usize, tok) * 10 * 768;
    const wbase = top_weights + @as(usize, tok) * 10;
    const ca = cpu_acc + @as(usize, tok) * 768;
    const mask: u32 = if (has_gpu != 0) hot_masks[tok] else 0;

    var wts: [10]f32 = undefined;
    if (mask != 0) {
        inline for (0..10) |k| wts[k] = wbase[k];
    }

    var sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < 768) : (i += 256) {
        var v: f32 = 0.0;
        if (mask != 0) {
            inline for (0..10) |k| {
                if ((mask & (@as(u32, 1) << @as(u5, @intCast(k)))) != 0) {
                    v = @mulAdd(f32, hbase[k * 768 + i], wts[k], v);
                }
            }
        }
        if (has_cpu != 0) v += ca[i];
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

var smem_mqa_k: [8 * 256]f32 addrspace(.shared) = undefined;
var smem_mqa_v: [8 * 256]f32 addrspace(.shared) = undefined;

/// High-throughput 8-Q-head × 8-KV-token tiled causal NoPE MQA prefill kernel:
/// cuts KV HBM reads by `8x` (sharing 1 KV tile across 8 Q heads per CTA!) and
/// replaces per-token `barSync` with warp-only `warpSum` (`1` `barSync` per 8 tokens).
/// Uses FP32 `(k_in, v_in)` for `t == cur_pos` to match `mqaAttnKernel` bit-for-bit.
/// Grid: `(2, R, 1)`, Block: `(256, 1, 1)` (`8` warps = `8` Q heads/CTA).
export fn mqaAttnPrefillKernel(
    q_in: [*]const f32, // [R * 16 * 256]
    k_in: [*]const f32, // [R * 256]
    v_in: [*]const f32, // [R * 256]
    k_cache: [*]const u16,
    v_cache: [*]const u16,
    out: [*]f32, // [R * 16 * 256]
    pos0: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h_grp = @workGroupId(0); // 0 or 1 (8 Q heads per CTA)
    const tok = @workGroupId(1);
    const tid = @workItemId(0); // 0..255
    const warp = tid >> 5; // 0..7
    const lane = tid & 31; // 0..31
    const h = h_grp * 8 + warp;
    const cur_pos = pos0 + tok;

    // Each lane owns 8 contiguous elements (`d0 = lane * 8 .. lane * 8 + 7`) via 2 x LDG.E.128!
    const d0: u32 = lane * 8;
    const q_ptr = q_in + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + d0;
    const q0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    const q1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr + 4))).*;
    var qv: [8]f32 = undefined;
    inline for (0..4) |j| {
        qv[j] = q0[j] * 0.0625;
        qv[4 + j] = q1[j] * 0.0625;
    }

    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: [8]f32 = @splat(0.0);

    // Tile over past tokens `0 .. cur_pos` in blocks of 8 tokens (`256` threads = `32` threads/tok × `8` elems!)
    const load_dt: u32 = warp; // 0..7
    const load_d0: u32 = lane * 8;
    var t_base: u32 = 0;
    while (t_base <= cur_pos) : (t_base += 8) {
        const tile_len: u32 = @min(8, cur_pos - t_base + 1);
        if (load_dt < tile_len) {
            const t_abs = t_base + load_dt;
            const s_off = load_dt * 256 + load_d0;
            if (t_abs == cur_pos) {
                const kp = k_in + @as(usize, tok) * 256 + load_d0;
                const vp = v_in + @as(usize, tok) * 256 + load_d0;
                const k0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(kp))).*;
                const k1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(kp + 4))).*;
                const v0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(vp))).*;
                const v1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(vp + 4))).*;
                inline for (0..4) |j| {
                    smem_mqa_k[s_off + j] = k0[j];
                    smem_mqa_k[s_off + 4 + j] = k1[j];
                    smem_mqa_v[s_off + j] = v0[j];
                    smem_mqa_v[s_off + 4 + j] = v1[j];
                }
            } else {
                const kc_u32: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(k_cache + @as(usize, t_abs) * 256 + load_d0))).*;
                const vc_u32: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(v_cache + @as(usize, t_abs) * 256 + load_d0))).*;
                inline for (0..4) |j| {
                    smem_mqa_k[s_off + 2 * j] = prim.f16ToF32(@truncate(kc_u32[j]));
                    smem_mqa_k[s_off + 2 * j + 1] = prim.f16ToF32(@truncate(kc_u32[j] >> 16));
                    smem_mqa_v[s_off + 2 * j] = prim.f16ToF32(@truncate(vc_u32[j]));
                    smem_mqa_v[s_off + 2 * j + 1] = prim.f16ToF32(@truncate(vc_u32[j] >> 16));
                }
            }
        }
        prim.barSync();

        var dt: u32 = 0;
        while (dt < tile_len) : (dt += 1) {
            const s_off = dt * 256 + d0;
            var dot: f32 = 0.0;
            inline for (0..8) |j| {
                dot = @mulAdd(f32, qv[j], smem_mqa_k[s_off + j], dot);
            }
            const score = prim.warpSum(dot);
            const new_max = @max(m_max, score);
            const alpha = prim.fastExp(m_max - new_max);
            const p = prim.fastExp(score - new_max);
            inline for (0..8) |j| {
                acc[j] = @mulAdd(f32, acc[j], alpha, p * smem_mqa_v[s_off + j]);
            }
            l_sum = @mulAdd(f32, l_sum, alpha, p);
            m_max = new_max;
        }
        prim.barSync();
    }

    const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    const out_ptr = out + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + d0;
    var o0: [4]f32 = undefined;
    var o1: [4]f32 = undefined;
    inline for (0..4) |j| {
        o0[j] = prim.bf16ToF32(prim.f32ToBf16(acc[j] * inv_l));
        o1[j] = prim.bf16ToF32(prim.f32ToBf16(acc[4 + j] * inv_l));
    }
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr))).* = o0;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr + 4))).* = o1;
}

var smem_imma_toks: [32]u32 addrspace(.shared) = undefined;

/// `IMMA.16832` INT8 Tensor Core MXFP4 `w1` (`768 -> 4096`) + `clamped_relu2(16.0)`
/// over flat `BM = 32, BN = 64, BK = 64` expert-token tiles (`0` spills!).
/// Decodes MXFP4 weights ONCE per `32`-token tile using 1 coalesced `LDG.E.128`/thread!
/// `tile_descs[t] = (slot_start << 15) | ((cnt - 1) << 10) | u`.
/// Grid: `(64, n_tiles, 1)`, Block: `(128, 1, 1)`.
export fn mxfp4HotW1ImmaKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    tile_descs: [*]const u32,
    flat_toks: [*]const u32, // packed `(tok << 4) | kslot`
    x_q8: [*]const u32, // [R * 192]
    x_sc: [*]const f32, // [R * 24]
    h1_out: [*]f32, // [max_wave_slots * 4096]
    slot_base: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * 16;
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;
    const cta_n: u32 = @workGroupId(0) * imma_bn;

    const desc = tile_descs[@workGroupId(1)];
    const u: u32 = desc & 0x3ff;
    const t_cnt: u32 = ((desc >> 10) & 0x1f) + 1;
    const s0: u32 = desc >> 15;

    if (tid < 32) {
        smem_imma_toks[tid] = if (tid < t_cnt) (flat_toks[s0 + tid] >> 4) else 0;
    }
    prim.barSync();

    const slab_idx = uniq_slabs[u];
    const base = slab_pool + @as(usize, slab_idx) * slab_total_bytes;
    const w_base = base + slab_w1_q_off;
    const s_base = base + slab_w1_s_off;

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));
    const ar: u32 = tid >> 2; // 0..31
    const ac4: u32 = tid & 3; // 0..3
    const wr: u32 = tid >> 1; // 0..63
    const whalf: u32 = tid & 1; // 0 or 1
    const gn: u32 = cta_n + wr;
    const tok_ar: u32 = smem_imma_toks[ar];

    var acc: [4][4]f32 = @splat(@splat(0.0));

    var k_tile: u32 = 0;
    while (k_tile < 12) : (k_tile += 1) {
        const blk0: u32 = k_tile * 2;

        // 1. Load X tile (`32 x 64` i8) via indirect token lookup (`LDG.E.128`)
        const va: V4 = if (ar < t_cnt)
            x_v4[@as(usize, tok_ar) * 48 + k_tile * 4 + ac4]
        else
            @splat(0);
        const sa_off = ar * imma_stride_u32 + ac4 * 4;
        smem_imma_sa[sa_off + 0] = va[0];
        smem_imma_sa[sa_off + 1] = va[1];
        smem_imma_sa[sa_off + 2] = va[2];
        smem_imma_sa[sa_off + 3] = va[3];

        // 2. Load + decode `64 x 64` MXFP4 weight nibbles (`1` coalesced `LDG.E.128`/thread!) + E8M0 scale
        const ww: [4]u32 = @as(*align(16) const V4, @ptrCast(@alignCast(
            w_base + @as(usize, gn) * 384 + @as(usize, k_tile) * 32 + @as(usize, whalf) * 16,
        ))).*;
        const sb_off = wr * imma_stride_u32 + whalf * 8;
        inline for (0..4) |k| {
            smem_imma_sb[sb_off + 2 * k] = decodeMxfp4x4(ww[k] & 0xffff);
            smem_imma_sb[sb_off + 2 * k + 1] = decodeMxfp4x4(ww[k] >> 16);
        }
        smem_imma_ws[whalf * 64 + wr] = e8m0HalfScale(s_base[@as(usize, gn) * 24 + blk0 + whalf]);

        // 3. Stage X per-32 scales
        if (tid < 64) {
            const half: u32 = tid >> 5;
            const r: u32 = tid & 31;
            smem_imma_xs[half * 64 + r] = if (r < t_cnt) x_sc[@as(usize, smem_imma_toks[r]) * 24 + blk0 + half] else 0.0;
        }

        prim.barSync();

        // 4. Two `k32` IMMA.16832 waves (exact per-32 scale rescale!)
        inline for (0..2) |ks| {
            const k_off: u32 = @as(u32, @intCast(ks)) * 8;
            const col0: u32 = k_off + tid4;
            const col1: u32 = col0 + 4;
            const sc_base: u32 = @as(u32, @intCast(ks)) * 64;

            const r0 = warp_m + group;
            const r1 = r0 + 8;
            const a0 = smem_imma_sa[r0 * imma_stride_u32 + col0];
            const a1 = smem_imma_sa[r1 * imma_stride_u32 + col0];
            const a2 = smem_imma_sa[r0 * imma_stride_u32 + col1];
            const a3 = smem_imma_sa[r1 * imma_stride_u32 + col1];
            const xs0 = smem_imma_xs[sc_base + r0];
            const xs1 = smem_imma_xs[sc_base + r1];

            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = smem_imma_sb[n0 * imma_stride_u32 + col0];
                const b1 = smem_imma_sb[n0 * imma_stride_u32 + col1];
                const lc0 = warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
                const ws0 = smem_imma_ws[sc_base + lc0];
                const ws1 = smem_imma_ws[sc_base + lc0 + 1];

                const d = imma16832(a0, a1, a2, a3, b0, b1);
                acc[ni][0] = @mulAdd(f32, @floatFromInt(d.d0), xs0 * ws0, acc[ni][0]);
                acc[ni][1] = @mulAdd(f32, @floatFromInt(d.d1), xs0 * ws1, acc[ni][1]);
                acc[ni][2] = @mulAdd(f32, @floatFromInt(d.d2), xs1 * ws0, acc[ni][2]);
                acc[ni][3] = @mulAdd(f32, @floatFromInt(d.d3), xs1 * ws1, acc[ni][3]);
            }
        }

        prim.barSync();
    }

    // 5. Store `clamped_relu2(16.0)` into contiguous `h1_out[(s0 - slot_base + r) * 4096 + c]`
    const r0 = warp_m + group;
    const r1 = r0 + 8;
    const local_s0: usize = @as(usize, s0 - slot_base);
    inline for (0..4) |ni| {
        const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
        const c1 = c0 + 1;
        if (r0 < t_cnt) {
            const off = (local_s0 + r0) * 4096;
            h1_out[off + c0] = clampedRelu2(acc[ni][0]);
            h1_out[off + c1] = clampedRelu2(acc[ni][1]);
        }
        if (r1 < t_cnt) {
            const off = (local_s0 + r1) * 4096;
            h1_out[off + c0] = clampedRelu2(acc[ni][2]);
            h1_out[off + c1] = clampedRelu2(acc[ni][3]);
        }
    }
}

/// `IMMA.16832` INT8 Tensor Core MXFP4 `w2` (`4096 -> 768`) over flat `BM = 32, BN = 64, BK = 64`
/// expert-token tiles (`0` spills!), writing deterministic unscaled outputs to
/// `hot_out[(tok * 10 + kslot) * 768 + row]`.
/// Grid: `(12, n_tiles, 1)`, Block: `(128, 1, 1)`.
export fn mxfp4HotW2ImmaKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    tile_descs: [*]const u32,
    flat_toks: [*]const u32, // packed `(tok << 4) | kslot`
    h1_q8: [*]const u32, // [max_wave_slots * 1024]
    h1_sc: [*]const f32, // [max_wave_slots * 128]
    hot_out: [*]f32, // [R * 10 * 768]
    slot_base: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * 16;
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;
    const cta_n: u32 = @workGroupId(0) * imma_bn;

    const desc = tile_descs[@workGroupId(1)];
    const u: u32 = desc & 0x3ff;
    const t_cnt: u32 = ((desc >> 10) & 0x1f) + 1;
    const s0: u32 = desc >> 15;
    const local_s0: u32 = s0 - slot_base;

    const slab_idx = uniq_slabs[u];
    const base = slab_pool + @as(usize, slab_idx) * slab_total_bytes;
    const w_base = base + slab_w2_q_off;
    const s_base = base + slab_w2_s_off;

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(h1_q8));
    const ar: u32 = tid >> 2; // 0..31
    const ac4: u32 = tid & 3; // 0..3
    const wr: u32 = tid >> 1; // 0..63
    const whalf: u32 = tid & 1; // 0 or 1
    const gn: u32 = cta_n + wr;

    var acc: [4][4]f32 = @splat(@splat(0.0));

    var k_tile: u32 = 0;
    while (k_tile < 64) : (k_tile += 1) {
        const blk0: u32 = k_tile * 2;

        // 1. Load contiguous `h1_q8` tile (`32 x 64` i8) via `LDG.E.128`
        const va: V4 = if (ar < t_cnt)
            x_v4[@as(usize, local_s0 + ar) * 256 + k_tile * 4 + ac4]
        else
            @splat(0);
        const sa_off = ar * imma_stride_u32 + ac4 * 4;
        smem_imma_sa[sa_off + 0] = va[0];
        smem_imma_sa[sa_off + 1] = va[1];
        smem_imma_sa[sa_off + 2] = va[2];
        smem_imma_sa[sa_off + 3] = va[3];

        // 2. Load + decode `64 x 64` MXFP4 `w2` nibbles (`1` coalesced `LDG.E.128`/thread!) + E8M0 scale
        const ww: [4]u32 = @as(*align(16) const V4, @ptrCast(@alignCast(
            w_base + @as(usize, gn) * 2048 + @as(usize, k_tile) * 32 + @as(usize, whalf) * 16,
        ))).*;
        const sb_off = wr * imma_stride_u32 + whalf * 8;
        inline for (0..4) |k| {
            smem_imma_sb[sb_off + 2 * k] = decodeMxfp4x4(ww[k] & 0xffff);
            smem_imma_sb[sb_off + 2 * k + 1] = decodeMxfp4x4(ww[k] >> 16);
        }
        smem_imma_ws[whalf * 64 + wr] = e8m0HalfScale(s_base[@as(usize, gn) * 128 + blk0 + whalf]);

        // 3. Stage `h1_sc` per-32 scales
        if (tid < 64) {
            const half: u32 = tid >> 5;
            const r: u32 = tid & 31;
            smem_imma_xs[half * 64 + r] = if (r < t_cnt) h1_sc[@as(usize, local_s0 + r) * 128 + blk0 + half] else 0.0;
        }

        prim.barSync();

        // 4. Two `k32` IMMA.16832 waves
        inline for (0..2) |ks| {
            const k_off: u32 = @as(u32, @intCast(ks)) * 8;
            const col0: u32 = k_off + tid4;
            const col1: u32 = col0 + 4;
            const sc_base: u32 = @as(u32, @intCast(ks)) * 64;

            const r0 = warp_m + group;
            const r1 = r0 + 8;
            const a0 = smem_imma_sa[r0 * imma_stride_u32 + col0];
            const a1 = smem_imma_sa[r1 * imma_stride_u32 + col0];
            const a2 = smem_imma_sa[r0 * imma_stride_u32 + col1];
            const a3 = smem_imma_sa[r1 * imma_stride_u32 + col1];
            const xs0 = smem_imma_xs[sc_base + r0];
            const xs1 = smem_imma_xs[sc_base + r1];

            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = smem_imma_sb[n0 * imma_stride_u32 + col0];
                const b1 = smem_imma_sb[n0 * imma_stride_u32 + col1];
                const lc0 = warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
                const ws0 = smem_imma_ws[sc_base + lc0];
                const ws1 = smem_imma_ws[sc_base + lc0 + 1];

                const d = imma16832(a0, a1, a2, a3, b0, b1);
                acc[ni][0] = @mulAdd(f32, @floatFromInt(d.d0), xs0 * ws0, acc[ni][0]);
                acc[ni][1] = @mulAdd(f32, @floatFromInt(d.d1), xs0 * ws1, acc[ni][1]);
                acc[ni][2] = @mulAdd(f32, @floatFromInt(d.d2), xs1 * ws0, acc[ni][2]);
                acc[ni][3] = @mulAdd(f32, @floatFromInt(d.d3), xs1 * ws1, acc[ni][3]);
            }
        }

        prim.barSync();
    }

    // 5. Store deterministic unscaled output to `hot_out[(tok * 10 + kslot) * 768 + c]`
    const r0 = warp_m + group;
    const r1 = r0 + 8;
    const dst0: usize = if (r0 < t_cnt) blk: {
        const tk = flat_toks[s0 + r0];
        break :blk (@as(usize, tk >> 4) * 10 + @as(usize, tk & 15)) * 768;
    } else 0;
    const dst1: usize = if (r1 < t_cnt) blk: {
        const tk = flat_toks[s0 + r1];
        break :blk (@as(usize, tk >> 4) * 10 + @as(usize, tk & 15)) * 768;
    } else 0;
    inline for (0..4) |ni| {
        const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
        const c1 = c0 + 1;
        if (r0 < t_cnt) {
            hot_out[dst0 + c0] = acc[ni][0];
            hot_out[dst0 + c1] = acc[ni][1];
        }
        if (r1 < t_cnt) {
            hot_out[dst1 + c0] = acc[ni][2];
            hot_out[dst1 + c1] = acc[ni][3];
        }
    }
}

// ---- 13. SealKV Compact 4-bit MQA KV Cache (RHT256 + Q4_1 + Sink16) --------

const mqa_q4_row_bytes: usize = 160; // 128 B nibbles + 8 x (f16 scale, f16 min), 32-byte aligned
const mqa_q4_params_off: usize = 128;
const sealkv_flash_splits: u32 = 16; // 16 splits x 16 heads = 256 warp CTAs across 82 SMs
const sealkv_inv_sqrt_256: f32 = 1.0 / 16.0;

/// Packed 256-bit deterministic `RHT256` diagonal signs (`D`), bit-exact with
/// `src/blocks/qwen4/sealkv.zig` (`state = 0x5E41_4B56`). Bit `i` of `mask[lane]`
/// is `1` iff `signs[lane * 8 + i] == -1.0`.
const sealkv_sign_masks: [32]u8 = blk: {
    var out: [32]u8 = @splat(0);
    var state: u32 = 0x5E41_4B56;
    for (0..256) |d| {
        state = state *% 1664525 +% 1013904223;
        if ((state >> 31) != 0) {
            out[d >> 3] |= @as(u8, 1) << @as(u3, @intCast(d & 7));
        }
    }
    break :blk out;
};

/// In-register 8-point unnormalized Walsh-Hadamard transform (3 stages).
inline fn sealkvFwht8(v: *[8]f32) void {
    inline for (0..4) |i| {
        const a = v[2 * i];
        const b = v[2 * i + 1];
        v[2 * i] = a + b;
        v[2 * i + 1] = a - b;
    }
    inline for (0..2) |grp| {
        const base = grp * 4;
        inline for (0..2) |j| {
            const a = v[base + j];
            const b = v[base + j + 2];
            v[base + j] = a + b;
            v[base + j + 2] = a - b;
        }
    }
    inline for (0..4) |j| {
        const a = v[j];
        const b = v[j + 4];
        v[j] = a + b;
        v[j + 4] = a - b;
    }
}

/// Warp-level 256-point unnormalized FWHT (`32` lanes × `8` contiguous elems/lane,
/// zero SMEM and zero `barSync`).
inline fn sealkvFwht256Warp(v: *[8]f32, lane: u32) void {
    sealkvFwht8(v);
    comptime var mask: u32 = 1;
    inline while (mask < 32) : (mask *= 2) {
        const s: f32 = if ((lane & mask) != 0) -1.0 else 1.0;
        inline for (0..8) |i| {
            const peer = prim.shflBflyF32(v[i], mask);
            v[i] = @mulAdd(f32, s, v[i], peer);
        }
    }
}

/// Forward `RHT256` (`H_256 D / 16`) across a 32-lane warp (8 contiguous dims/lane).
inline fn sealkvRht256Warp(v: *[8]f32, lane: u32) void {
    const sm: u32 = sealkv_sign_masks[lane];
    inline for (0..8) |i| {
        const flip: u32 = ((sm >> @as(u5, @intCast(i))) & 1) << 31;
        v[i] = @bitCast(@as(u32, @bitCast(v[i])) ^ flip);
    }
    sealkvFwht256Warp(v, lane);
    inline for (0..8) |i| v[i] *= sealkv_inv_sqrt_256;
}

/// Inverse `RHT256` (`D H_256 / 16`) across a 32-lane warp (8 contiguous dims/lane).
inline fn sealkvInvRht256Warp(v: *[8]f32, lane: u32) void {
    sealkvFwht256Warp(v, lane);
    const sm: u32 = sealkv_sign_masks[lane];
    inline for (0..8) |i| {
        const scaled = v[i] * sealkv_inv_sqrt_256;
        const flip: u32 = ((sm >> @as(u5, @intCast(i))) & 1) << 31;
        v[i] = @bitCast(@as(u32, @bitCast(scaled)) ^ flip);
    }
}

inline fn sealkvPackF16Pair(lo: f16, hi: f16) u32 {
    const lo_b: u32 = @as(u16, @bitCast(lo));
    const hi_b: u32 = @as(u16, @bitCast(hi));
    return lo_b | (hi_b << 16);
}

inline fn sealkvQuantU4(val: f32, xmin: f32, inv_scale: f32) u32 {
    const clamped = @max(0.0, @min(15.0, @round((val - xmin) * inv_scale)));
    return @intFromFloat(clamped);
}

/// Rotates `W` new `(k, v)` vectors via `RHT256` and writes both:
/// - Exact rotated `F32` into `sink_k`/`sink_v` whenever `pos < sink_tokens` (`Sink16`)
/// - Compact asymmetric `Q4_1` (`160 B/vec`: `32 x u32` nibbles + `8 x (f16 scale, f16 min)`)
///   into `k_cache`/`v_cache` at `pos0 .. pos0 + W - 1`.
/// Grid: `(W, 2, 1)` (`y=0` K, `y=1` V), Block: `(32, 1, 1)` (`1` warp = `32 x 8` dims).
export fn mqaWriteKvQ4BatchKernel(
    k_in: [*]const f32, // [W * 256]
    v_in: [*]const f32, // [W * 256]
    k_cache: [*]u8, // [max_ctx * 160]
    v_cache: [*]u8, // [max_ctx * 160]
    sink_k: [*]f32, // [16 * 256] rotated F32
    sink_v: [*]f32, // [16 * 256] rotated F32
    pos0: u32,
    sink_tokens: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok = @workGroupId(0);
    const is_v = @workGroupId(1);
    const lane = @workItemId(0); // 0..31
    const cur_pos = pos0 + tok;

    const src = (if (is_v == 0) k_in else v_in) + @as(usize, tok) * 256 + @as(usize, lane) * 8;
    const v0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(src))).*;
    const v1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(src + 4))).*;
    var v: [8]f32 = .{ v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3] };

    sealkvRht256Warp(&v, lane);

    if (cur_pos < sink_tokens) {
        const sink_dst = (if (is_v == 0) sink_k else sink_v) + @as(usize, cur_pos) * 256 + @as(usize, lane) * 8;
        @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(sink_dst))).* = .{ v[0], v[1], v[2], v[3] };
        @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(sink_dst + 4))).* = .{ v[4], v[5], v[6], v[7] };
    }

    // Asymmetric `q4_1` per 32-element sub-block (4 consecutive lanes × 8 elems/lane)
    var lmin: f32 = v[0];
    var lmax: f32 = v[0];
    inline for (1..8) |i| {
        lmin = @min(lmin, v[i]);
        lmax = @max(lmax, v[i]);
    }
    var bmin = @min(lmin, prim.shflBflyF32(lmin, 1));
    bmin = @min(bmin, prim.shflBflyF32(bmin, 2));
    var bmax = @max(lmax, prim.shflBflyF32(lmax, 1));
    bmax = @max(bmax, prim.shflBflyF32(bmax, 2));

    const bmin_f16: f16 = @floatCast(bmin);
    const bmin_q: f32 = @floatCast(bmin_f16);
    const span = @max(bmax - bmin_q, 0.0);
    const scale_f16: f16 = @floatCast(span * (1.0 / 15.0));
    const scale_q: f32 = @floatCast(scale_f16);
    const inv_s: f32 = if (scale_q > 0.0) 1.0 / scale_q else 0.0;

    var word: u32 = 0;
    inline for (0..8) |i| {
        word |= sealkvQuantU4(v[i], bmin_q, inv_s) << @as(u5, @intCast(i * 4));
    }

    const dst_base = (if (is_v == 0) k_cache else v_cache) + @as(usize, cur_pos) * mqa_q4_row_bytes;
    const words_ptr: [*]align(4) u32 = @ptrCast(@alignCast(dst_base));
    words_ptr[lane] = word;
    if ((lane & 3) == 0) {
        const params_ptr: [*]align(4) u32 = @ptrCast(@alignCast(dst_base + mqa_q4_params_off));
        params_ptr[lane >> 2] = sealkvPackF16Pair(scale_f16, bmin_f16);
    }
}

/// Shared inner-loop step for SealKV (`RHT256 + Q4_1 + Sink16`) warp-per-head MQA attention.
inline fn sealkvMqaStepWarp(
    qv: *const [8]f32,
    q_sum: f32,
    t: u32,
    lane: u32,
    k_cache: [*]const u8,
    v_cache: [*]const u8,
    sink_k: [*]const f32,
    sink_v: [*]const f32,
    sink_tokens: u32,
    m_max: *f32,
    l_sum: *f32,
    acc: *[8]f32,
) void {
    if (t < sink_tokens) {
        const sk_ptr = sink_k + @as(usize, t) * 256 + @as(usize, lane) * 8;
        const sv_ptr = sink_v + @as(usize, t) * 256 + @as(usize, lane) * 8;
        const sk0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sk_ptr))).*;
        const sk1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sk_ptr + 4))).*;
        const sv0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sv_ptr))).*;
        const sv1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sv_ptr + 4))).*;
        var dot: f32 = 0.0;
        inline for (0..4) |i| {
            dot = @mulAdd(f32, qv[i], sk0[i], dot);
            dot = @mulAdd(f32, qv[4 + i], sk1[i], dot);
        }
        const score = prim.warpSum(dot);
        const new_max = @max(m_max.*, score);
        const alpha = prim.fastExp(m_max.* - new_max);
        const p = prim.fastExp(score - new_max);
        inline for (0..4) |i| {
            acc[i] = @mulAdd(f32, acc[i], alpha, p * sv0[i]);
            acc[4 + i] = @mulAdd(f32, acc[4 + i], alpha, p * sv1[i]);
        }
        l_sum.* = @mulAdd(f32, l_sum.*, alpha, p);
        m_max.* = new_max;
    } else {
        const row_off = @as(usize, t) * mqa_q4_row_bytes;
        const kr = k_cache + row_off;
        const vr = v_cache + row_off;
        const k_words: [*]align(4) const u32 = @ptrCast(@alignCast(kr));
        const k_params: [*]align(4) const u32 = @ptrCast(@alignCast(kr + mqa_q4_params_off));
        const v_words: [*]align(4) const u32 = @ptrCast(@alignCast(vr));
        const v_params: [*]align(4) const u32 = @ptrCast(@alignCast(vr + mqa_q4_params_off));

        const kw = k_words[lane];
        const kp = k_params[lane >> 2];
        const k_scale = prim.f16ToF32(@truncate(kp));
        const k_min = prim.f16ToF32(@truncate(kp >> 16));

        var q_dot: f32 = 0.0;
        inline for (0..8) |i| {
            const nib: f32 = @floatFromInt((kw >> @as(u5, @intCast(i * 4))) & 0xF);
            q_dot = @mulAdd(f32, qv[i], nib, q_dot);
        }
        const score = prim.warpSum(@mulAdd(f32, q_dot, k_scale, q_sum * k_min));

        const vw = v_words[lane];
        const vp = v_params[lane >> 2];
        const v_scale = prim.f16ToF32(@truncate(vp));
        const v_min = prim.f16ToF32(@truncate(vp >> 16));

        const new_max = @max(m_max.*, score);
        const alpha = prim.fastExp(m_max.* - new_max);
        const p = prim.fastExp(score - new_max);
        const ps = p * v_scale;
        const pm = p * v_min;
        inline for (0..8) |i| {
            const nib: f32 = @floatFromInt((vw >> @as(u5, @intCast(i * 4))) & 0xF);
            acc[i] = @mulAdd(f32, ps, nib, @mulAdd(f32, acc[i], alpha, pm));
        }
        l_sum.* = @mulAdd(f32, l_sum.*, alpha, p);
        m_max.* = new_max;
    }
}

/// Single-stage causal NoPE MQA attention reading SealKV (`RHT256 + Q4_1 + Sink16`)
/// KV cache (`160 B/vec`, fits `1M` ctx across all `9` layers in `2.81 GiB` VRAM!).
/// Zero `barSync`, zero SMEM: 1 warp per `(head, tok)` rotates `Q` once on entry and
/// unrotates `O` once on exit.
/// Grid: `(16, W, 1)`, Block: `(32, 1, 1)`.
export fn mqaAttnQ4BatchKernel(
    q_in: [*]const f32, // [W * 16 * 256]
    k_cache: [*]const u8, // [max_ctx * 160]
    v_cache: [*]const u8, // [max_ctx * 160]
    sink_k: [*]const f32, // [16 * 256] rotated F32
    sink_v: [*]const f32, // [16 * 256] rotated F32
    sel_pos: [*]const u32, // [W * 2048]
    out: [*]f32, // [W * 16 * 256]
    pos0: u32,
    use_sparse: u32,
    sink_tokens: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const tok = @workGroupId(1);
    const lane = @workItemId(0); // 0..31
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

    const q_ptr = q_in + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + @as(usize, lane) * 8;
    const q0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    const q1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr + 4))).*;
    var qv: [8]f32 = .{
        q0[0] * 0.0625, q0[1] * 0.0625, q0[2] * 0.0625, q0[3] * 0.0625,
        q1[0] * 0.0625, q1[1] * 0.0625, q1[2] * 0.0625, q1[3] * 0.0625,
    };
    sealkvRht256Warp(&qv, lane);
    var q_sum: f32 = 0.0;
    inline for (0..8) |i| q_sum += qv[i];

    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: [8]f32 = @splat(0.0);

    var step: u32 = 0;
    while (step < total_steps) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
        sealkvMqaStepWarp(&qv, q_sum, t, lane, k_cache, v_cache, sink_k, sink_v, sink_tokens, &m_max, &l_sum, &acc);
    }

    const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    inline for (0..8) |i| acc[i] *= inv_l;
    sealkvInvRht256Warp(&acc, lane);

    const out_ptr = out + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + @as(usize, lane) * 8;
    var o0: [4]f32 = undefined;
    var o1: [4]f32 = undefined;
    inline for (0..4) |i| {
        o0[i] = prim.bf16ToF32(prim.f32ToBf16(acc[i]));
        o1[i] = prim.bf16ToF32(prim.f32ToBf16(acc[4 + i]));
    }
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr))).* = o0;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr + 4))).* = o1;
}

/// Split-K FlashDecoding Stage 1 for SealKV (`RHT256 + Q4_1 + Sink16`) NoPE MQA
/// (`16` splits × `16` heads = `256 * W` warp CTAs, zero `barSync`, zero SMEM).
/// Accumulates `part_o` in the rotated `RHT256` domain so `mqaAttnQ4ReduceKernel`
/// applies `invRht256` ONCE per head after combining splits.
/// Grid: `(16, 16, W)`, Block: `(32, 1, 1)`.
export fn mqaAttnQ4SplitKernel(
    q_in: [*]const f32, // [W * 16 * 256]
    k_cache: [*]const u8, // [max_ctx * 160]
    v_cache: [*]const u8, // [max_ctx * 160]
    sink_k: [*]const f32, // [16 * 256] rotated F32
    sink_v: [*]const f32, // [16 * 256] rotated F32
    sel_pos: [*]const u32, // [W * 2048]
    part_o: [*]f32, // [W * 16 * 16 * 256] (rotated domain)
    part_m: [*]f32, // [W * 16 * 16]
    part_l: [*]f32, // [W * 16 * 16]
    pos0: u32,
    use_sparse: u32,
    sink_tokens: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const split = @workGroupId(1);
    const tok = @workGroupId(2);
    const lane = @workItemId(0); // 0..31
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const chunk: u32 = (total_steps + sealkv_flash_splits - 1) / sealkv_flash_splits;
    const s_start: u32 = split * chunk;
    const s_end: u32 = @min(s_start + chunk, total_steps);
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

    const q_ptr = q_in + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + @as(usize, lane) * 8;
    const q0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    const q1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr + 4))).*;
    var qv: [8]f32 = .{
        q0[0] * 0.0625, q0[1] * 0.0625, q0[2] * 0.0625, q0[3] * 0.0625,
        q1[0] * 0.0625, q1[1] * 0.0625, q1[2] * 0.0625, q1[3] * 0.0625,
    };
    sealkvRht256Warp(&qv, lane);
    var q_sum: f32 = 0.0;
    inline for (0..8) |i| q_sum += qv[i];

    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: [8]f32 = @splat(0.0);

    var step: u32 = s_start;
    while (step < s_end) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
        sealkvMqaStepWarp(&qv, q_sum, t, lane, k_cache, v_cache, sink_k, sink_v, sink_tokens, &m_max, &l_sum, &acc);
    }

    const slot = (@as(usize, tok) * 16 + @as(usize, h)) * sealkv_flash_splits + @as(usize, split);
    const dst = part_o + slot * 256 + @as(usize, lane) * 8;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(dst))).* = .{ acc[0], acc[1], acc[2], acc[3] };
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(dst + 4))).* = .{ acc[4], acc[5], acc[6], acc[7] };
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
}

/// Split-K FlashDecoding Stage 2 for SealKV: exact log-sum-exp combine across `16`
/// splits followed by a single in-register `invRht256Warp` unrotation per head.
/// Grid: `(16, W, 1)`, Block: `(32, 1, 1)`.
export fn mqaAttnQ4ReduceKernel(
    part_o: [*]const f32, // [W * 16 * 16 * 256] (rotated domain)
    part_m: [*]const f32, // [W * 16 * 16]
    part_l: [*]const f32, // [W * 16 * 16]
    out: [*]f32, // [W * 16 * 256]
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h = @workGroupId(0);
    const tok = @workGroupId(1);
    const lane = @workItemId(0); // 0..31
    const base_slot = (@as(usize, tok) * 16 + @as(usize, h)) * sealkv_flash_splits;

    var g_max: f32 = -1e30;
    inline for (0..sealkv_flash_splits) |s| {
        const l = part_l[base_slot + s];
        if (l > 0.0) {
            const m = part_m[base_slot + s];
            if (m > g_max) g_max = m;
        }
    }

    var total_l: f32 = 0.0;
    var total_o: [8]f32 = @splat(0.0);
    inline for (0..sealkv_flash_splits) |s| {
        const l = part_l[base_slot + s];
        if (l > 0.0) {
            const w = prim.fastExp(part_m[base_slot + s] - g_max);
            total_l = @mulAdd(f32, w, l, total_l);
            const src = part_o + (base_slot + s) * 256 + @as(usize, lane) * 8;
            const p0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(src))).*;
            const p1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(src + 4))).*;
            inline for (0..4) |i| {
                total_o[i] = @mulAdd(f32, w, p0[i], total_o[i]);
                total_o[4 + i] = @mulAdd(f32, w, p1[i], total_o[4 + i]);
            }
        }
    }

    const inv_l = if (total_l > 0.0) 1.0 / total_l else 0.0;
    inline for (0..8) |i| total_o[i] *= inv_l;
    sealkvInvRht256Warp(&total_o, lane);

    const out_ptr = out + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + @as(usize, lane) * 8;
    var o0: [4]f32 = undefined;
    var o1: [4]f32 = undefined;
    inline for (0..4) |i| {
        o0[i] = prim.bf16ToF32(prim.f32ToBf16(total_o[i]));
        o1[i] = prim.bf16ToF32(prim.f32ToBf16(total_o[4 + i]));
    }
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr))).* = o0;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr + 4))).* = o1;
}
