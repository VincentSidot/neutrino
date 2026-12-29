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
const ops = @import("ops");
const quant = @import("quant");

const dp4a = ops.imma_gemm.dp4a;
const decodeMxfp4x4 = ops.imma_gemm.decodeMxfp4x4;
const e8m0HalfScale = ops.imma_gemm.e8m0HalfScale;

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
/// Uses sm_86 single-instruction `tanh.approx.f32` (`MUFU.TANH`, ~2e-7 accuracy -> exact after BF16!).
inline fn clampedRelu2(x: f32) f32 {
    @setFloatMode(.optimized);
    if (x <= 0.0) return 0.0;
    const z = x * (1.0 / 16.0);
    const t = asm volatile ("tanh.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (z),
    );
    const c = prim.bf16ToF32(prim.f32ToBf16(16.0 * t));
    return c * c;
}

// ---- 1. Wide Residual Read + RMSNorm + Q8_0 Quantization --------------------

var smem_wr_reduce: [32]f32 addrspace(.shared) = undefined;
var smem_wr_buf: [3072]f32 addrspace(.shared) = undefined;

inline fn wideReadNormQ8Core(
    st: [*]const f32, // [3 * 3072]
    read_logit: [*]const f32, // [3]
    norm_w: [*]const f32, // [3072]
    of32: [*]f32, // [3072]
    oq8: [*]u32, // [768]
    osc: [*]f32, // [96]
    eps: f32,
) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0); // 0..767 (24 warps)
    const lane = tid & 31;
    const warp = tid >> 5;

    const r0 = sigmoidF32(read_logit[0]);
    const r1 = sigmoidF32(read_logit[1]);
    const r2 = sigmoidF32(read_logit[2]);

    const off = tid * 4;
    const v0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(st + off))).*;
    const v1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(st + 3072 + off))).*;
    const v2: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(st + 6144 + off))).*;

    var sq_sum: f32 = 0.0;
    var mb: [4]f32 = undefined;
    inline for (0..4) |j| {
        const m = @mulAdd(f32, r0, v0[j], @mulAdd(f32, r1, v1[j], r2 * v2[j]));
        const m_bf = prim.bf16ToF32(prim.f32ToBf16(m));
        mb[j] = m_bf;
        sq_sum = @mulAdd(f32, m_bf, m_bf, sq_sum);
    }
    @as(*align(16) addrspace(.shared) @Vector(4, f32), @ptrCast(@alignCast(&smem_wr_buf[off]))).* = mb;

    const w_sq = prim.warpSum(sq_sum);
    if (lane == 0) smem_wr_reduce[warp] = w_sq;
    prim.barSync();

    if (warp == 0) {
        const v: f32 = if (lane < 24) smem_wr_reduce[lane] else 0.0;
        const tot = prim.warpSum(v);
        if (lane == 0) smem_wr_reduce[0] = prim.fastRsqrt(tot * (1.0 / 3072.0) + eps);
    }
    prim.barSync();

    const rstd = smem_wr_reduce[0];
    inline for (0..4) |bi| {
        const blk: u32 = warp + @as(u32, @intCast(bi)) * 24;
        const elem = blk * 32 + lane;
        const val = prim.bf16ToF32(prim.f32ToBf16(smem_wr_buf[elem] * rstd)) * norm_w[elem];
        of32[elem] = val;
        ops.elem.warpQuantQ8Packed(val, oq8, osc, blk, lane);
    }
}

/// Fused 3-stream Wide Residual read -> RMSNorm(3072, eps=1e-5) -> FP32 + Q8_0 (`LDG.E.128`, 24 warps).
/// Grid: `(1, 1, 1)`, Block: `(768, 1, 1)`.
export fn wideReadNormQ8Kernel(
    streams: [*]const f32, // [3 * 3072]
    read_logit: [*]const f32, // [3]
    norm_w: [*]const f32, // [3072]
    out_f32: [*]f32, // [3072]
    out_q8: [*]u32, // [3072 / 4 = 768] packed i8
    out_sc: [*]f32, // [3072 / 32 = 96]
    eps: f32,
) callconv(.kernel) void {
    wideReadNormQ8Core(streams, read_logit, norm_w, out_f32, out_q8, out_sc, eps);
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
    ops.elem.quantQ8PackedBatch(src, out_q8, out_sc, n_elems);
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

inline fn loadF16x8(ptr: [*]const u16) [8]f32 {
    const raw: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(ptr))).*;
    var out: [8]f32 = undefined;
    inline for (0..4) |j| {
        out[j * 2] = prim.f16ToF32(@truncate(raw[j]));
        out[j * 2 + 1] = prim.f16ToF32(@truncate(raw[j] >> 16));
    }
    return out;
}

/// Appends new `(k, v)` into F16 KV cache at `pos`, then computes causal NoPE MQA
/// (`1` warp = `1` Q head, `LDG.E.128`, ZERO CTA barriers, 0 SMEM, bit-exact `W=1 == W>1`).
/// Grid: `(16, 1, 1)`, Block: `(32, 1, 1)`.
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
    const lane = @workItemId(0); // 0..31 (8 elems per lane = 256)
    const off = lane * 8;

    const k0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(k_in + off))).*;
    const k1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(k_in + off + 4))).*;
    const v0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(v_in + off))).*;
    const v1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(v_in + off + 4))).*;
    var k_cur: [8]f32 = undefined;
    var v_cur: [8]f32 = undefined;
    var k_pack: [4]u32 = undefined;
    var v_pack: [4]u32 = undefined;
    inline for (0..4) |j| {
        const ka_f: f16 = @floatCast(if (j < 2) k0[j * 2] else k1[(j - 2) * 2]);
        const kb_f: f16 = @floatCast(if (j < 2) k0[j * 2 + 1] else k1[(j - 2) * 2 + 1]);
        const va_f: f16 = @floatCast(if (j < 2) v0[j * 2] else v1[(j - 2) * 2]);
        const vb_f: f16 = @floatCast(if (j < 2) v0[j * 2 + 1] else v1[(j - 2) * 2 + 1]);
        k_cur[j * 2] = @floatCast(ka_f);
        k_cur[j * 2 + 1] = @floatCast(kb_f);
        v_cur[j * 2] = @floatCast(va_f);
        v_cur[j * 2 + 1] = @floatCast(vb_f);
        k_pack[j] = @as(u32, @as(u16, @bitCast(ka_f))) | (@as(u32, @as(u16, @bitCast(kb_f))) << 16);
        v_pack[j] = @as(u32, @as(u16, @bitCast(va_f))) | (@as(u32, @as(u16, @bitCast(vb_f))) << 16);
    }
    if (h == 0) {
        const dst = @as(usize, pos) * 256 + off;
        @as(*align(16) @Vector(4, u32), @ptrCast(@alignCast(k_cache + dst))).* = k_pack;
        @as(*align(16) @Vector(4, u32), @ptrCast(@alignCast(v_cache + dst))).* = v_pack;
    }

    const q_ptr = q_in + @as(usize, h) * 256 + off;
    const q0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    const q1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr + 4))).*;
    var q: [8]f32 = undefined;
    inline for (0..4) |j| {
        q[j] = q0[j] * 0.0625;
        q[4 + j] = q1[j] * 0.0625;
    }

    const total_steps = if (n_sel > 0) n_sel else (pos + 1);
    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: [8]f32 = @splat(0.0);

    var step: u32 = 0;
    while (step < total_steps) : (step += 1) {
        const t = if (n_sel > 0) sel_pos[step] else step;
        const kt = if (t == pos) k_cur else loadF16x8(k_cache + @as(usize, t) * 256 + off);
        const vt = if (t == pos) v_cur else loadF16x8(v_cache + @as(usize, t) * 256 + off);

        var dot: f32 = 0.0;
        inline for (0..8) |j| dot = @mulAdd(f32, q[j], kt[j], dot);
        const score = prim.warpSum(dot);
        const new_max = @max(m_max, score);
        const alpha = prim.fastExp(m_max - new_max);
        const p = prim.fastExp(score - new_max);
        inline for (0..8) |j| acc[j] = @mulAdd(f32, acc[j], alpha, p * vt[j]);
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = new_max;
    }

    const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    var o0: [4]f32 = undefined;
    var o1: [4]f32 = undefined;
    inline for (0..4) |j| {
        o0[j] = prim.bf16ToF32(prim.f32ToBf16(acc[j] * inv_l));
        o1[j] = prim.bf16ToF32(prim.f32ToBf16(acc[4 + j] * inv_l));
    }
    const out_ptr = out + @as(usize, h) * 256 + off;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr))).* = o0;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr + 4))).* = o1;
}

// ---- 6. Router Top-10 (Normalized Sigmoid + router_biases * 3.16) -----------

var smem_rt_top_w: [10]f32 addrspace(.shared) = undefined;

inline fn routerTopkWarpCore(
    lg: [*]const f32, // [512]
    biases: [*]const f32, // [512]
    oi_dst: [*]u32, // [10]
    ow_dst: [*]f32, // [10]
    routed_scale: f32,
) void {
    @setFloatMode(.optimized);
    const lane = @workItemId(0); // 0..31 (16 experts per lane = 512)
    const base = lane * 16;

    var scores: [16]f32 = undefined;
    var keys: [16]f32 = undefined;
    inline for (0..4) |v| {
        const off = base + @as(u32, @intCast(v)) * 4;
        const lv: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(lg + off))).*;
        const bv: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(biases + off))).*;
        inline for (0..4) |c| {
            const sc = sigmoidF32(lv[c]);
            scores[v * 4 + c] = sc;
            keys[v * 4 + c] = sc + bv[c];
        }
    }

    var sum: f32 = 0.0;
    var k: u32 = 0;
    while (k < 10) : (k += 1) {
        var best_v: f32 = keys[0];
        var best_i: u32 = base;
        var best_s: f32 = scores[0];
        inline for (1..16) |j| {
            const kv = keys[j];
            if (kv > best_v) {
                best_v = kv;
                best_i = base + @as(u32, @intCast(j));
                best_s = scores[j];
            }
        }
        comptime var step: u32 = 16;
        inline while (step >= 1) : (step /= 2) {
            const ov = prim.shflBflyF32(best_v, step);
            const oi: u32 = @bitCast(prim.shflBflyI32(@bitCast(best_i), step));
            const os = prim.shflBflyF32(best_s, step);
            if (ov > best_v or (ov == best_v and oi < best_i)) {
                best_v = ov;
                best_i = oi;
                best_s = os;
            }
        }
        // Mask out winning expert in its owning lane
        if ((best_i >> 4) == lane) {
            const local_j = best_i & 15;
            inline for (0..16) |j| {
                if (local_j == @as(u32, @intCast(j))) keys[j] = -1e30;
            }
        }
        if (lane == 0) {
            oi_dst[k] = best_i;
            smem_rt_top_w[k] = best_s;
            sum += best_s;
        }
    }

    if (lane == 0) {
        const factor = if (sum > 0.0) routed_scale / sum else 0.0;
        inline for (0..10) |j| ow_dst[j] = smem_rt_top_w[j] * factor;
    }
}

/// Computes top-10 experts from FP32 `logits[512]` + `router_biases[512]` (1 warp, 0 SMEM, 0 barriers!).
/// Grid: `(1, 1, 1)`, Block: `(32, 1, 1)`.
export fn routerTopkKernel(
    logits: [*]const f32, // [512]
    biases: [*]const f32, // [512]
    out_ids: [*]u32, // [10]
    out_weights: [*]f32, // [10]
    routed_scale: f32,
) callconv(.kernel) void {
    routerTopkWarpCore(logits, biases, out_ids, out_weights, routed_scale);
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

    ops.norm.rmsNormSmemBf16Q8Packed(
        768,
        false,
        sq,
        &smem_ep_buf,
        &smem_ep_red,
        norm_w,
        null,
        out_q8,
        out_sc,
        eps,
        tid,
    );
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
    ops.reduce_argmax.argmaxStage1Top1(
        256,
        256,
        logits,
        part_val,
        part_idx,
        n_vocab,
        @workGroupId(0),
        @workItemId(0),
        &smem_am_val,
        &smem_am_idx,
    );
}

/// Stage 2: reduces `256` partial winners into `out_id[0]` and `out_val[0]`.
/// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
export fn argmaxStage2Kernel(
    part_val: [*]const f32, // [256]
    part_idx: [*]const u32, // [256]
    out_id: [*]u32, // [1]
    out_val: [*]f32, // [1]
) callconv(.kernel) void {
    ops.reduce_argmax.argmaxStage2Top1(
        256,
        part_val,
        part_idx,
        &out_id[0],
        &out_val[0],
        @workItemId(0),
        &smem_am_val,
        &smem_am_idx,
    );
}

// ---- 10. Multi-Token Verify (W <= 4) & Native MTP-3 Kernels (`#121`) --------

/// Batched 3-stream Wide Residual read -> RMSNorm(3072) -> FP32 + Q8_0 (`LDG.E.128`, 24 warps = 4 Q8 iters).
/// Grid: `(W, 1, 1)`, Block: `(768, 1, 1)`.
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
    wideReadNormQ8Core(
        streams + @as(usize, tok) * 3 * 3072,
        read_logit,
        norm_w,
        out_f32 + @as(usize, tok) * 3072,
        out_q8 + @as(usize, tok) * 768,
        out_sc + @as(usize, tok) * 96,
        eps,
    );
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

/// Fused 3-stream Wide Residual write -> immediate next-stage read + RMSNorm(3072) + Q8_0!
/// Keeps updated streams in registers (0 VRAM re-read of `d_streams`!) and eliminates all `72`
/// `wideWriteBatchKernel` launches per verify step with 100% bit-exact FP32/BF16 parity!
/// Grid: `(W, 1, 1)`, Block: `(768, 1, 1)`.
export fn wideWriteReadNormQ8BatchKernel(
    streams: [*]f32, // [W * 3 * 3072]
    update: [*]const f32, // [W * 3072]
    extra: [*]const f32, // [W * 3072] (ignored when has_extra == 0)
    write_logit: [*]const f32, // [3]
    ret_logit: [*]const f32, // [3]
    has_extra: u32,
    read_logit: [*]const f32, // [3]
    norm_w: [*]const f32, // [3072]
    out_f32: [*]f32, // [W * 3072]
    out_q8: [*]u32, // [W * 768]
    out_sc: [*]f32, // [W * 96]
    eps: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0); // 0..767 (24 warps)
    const lane = tid & 31;
    const warp = tid >> 5;

    const st = streams + @as(usize, tok) * 3 * 3072;
    const u_base = @as(usize, tok) * 3072;
    const off = tid * 4;

    const w0 = sigmoidF32(write_logit[0]) * 2.0;
    const w1 = sigmoidF32(write_logit[1]) * 2.0;
    const w2 = sigmoidF32(write_logit[2]) * 2.0;
    const rt0 = 1.0 - 0.1 * sigmoidF32(-ret_logit[0]);
    const rt1 = 1.0 - 0.1 * sigmoidF32(-ret_logit[1]);
    const rt2 = 1.0 - 0.1 * sigmoidF32(-ret_logit[2]);

    const r0 = sigmoidF32(read_logit[0]);
    const r1 = sigmoidF32(read_logit[1]);
    const r2 = sigmoidF32(read_logit[2]);

    const upd: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(update + u_base + off))).*;
    const ext: [4]f32 = if (has_extra != 0)
        @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(extra + u_base + off))).*
    else
        @splat(0.0);
    const v0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(st + off))).*;
    const v1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(st + 3072 + off))).*;
    const v2: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(st + 6144 + off))).*;

    var n0: [4]f32 = undefined;
    var n1: [4]f32 = undefined;
    var n2: [4]f32 = undefined;
    var mb: [4]f32 = undefined;
    var sq_sum: f32 = 0.0;
    inline for (0..4) |j| {
        const u = if (has_extra != 0) upd[j] + ext[j] else upd[j];
        const s0 = prim.bf16ToF32(prim.f32ToBf16(@mulAdd(f32, v0[j], rt0, u * w0)));
        const s1 = prim.bf16ToF32(prim.f32ToBf16(@mulAdd(f32, v1[j], rt1, u * w1)));
        const s2 = prim.bf16ToF32(prim.f32ToBf16(@mulAdd(f32, v2[j], rt2, u * w2)));
        n0[j] = s0;
        n1[j] = s1;
        n2[j] = s2;
        const m = @mulAdd(f32, r0, s0, @mulAdd(f32, r1, s1, r2 * s2));
        const m_bf = prim.bf16ToF32(prim.f32ToBf16(m));
        mb[j] = m_bf;
        sq_sum = @mulAdd(f32, m_bf, m_bf, sq_sum);
    }

    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(st + off))).* = n0;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(st + 3072 + off))).* = n1;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(st + 6144 + off))).* = n2;
    @as(*align(16) addrspace(.shared) @Vector(4, f32), @ptrCast(@alignCast(&smem_wr_buf[off]))).* = mb;

    const w_sq = prim.warpSum(sq_sum);
    if (lane == 0) smem_wr_reduce[warp] = w_sq;
    prim.barSync();

    if (warp == 0) {
        const v: f32 = if (lane < 24) smem_wr_reduce[lane] else 0.0;
        const tot = prim.warpSum(v);
        if (lane == 0) smem_wr_reduce[0] = prim.fastRsqrt(@mulAdd(f32, tot, 1.0 / 3072.0, eps));
    }
    prim.barSync();

    const rstd = smem_wr_reduce[0];
    const of32 = out_f32 + u_base;
    const oq8 = out_q8 + @as(usize, tok) * 768;
    const osc = out_sc + @as(usize, tok) * 96;
    inline for (0..4) |bi| {
        const blk: u32 = warp + @as(u32, @intCast(bi)) * 24;
        const elem = blk * 32 + lane;
        const val = prim.bf16ToF32(prim.f32ToBf16(smem_wr_buf[elem] * rstd)) * norm_w[elem];
        of32[elem] = val;
        ops.elem.warpQuantQ8Packed(val, oq8, osc, blk, lane);
    }
}

/// Batched 3-stream Wide Residual `block_readout` tap capture for DFlash-2 (`#151`).
/// Only launched at tapped blocks `[0, 10, 19, 29, 39]` when `tap_capture_enabled == true`.
/// Grid: `(12, W, 1)`, Block: `(256, 1, 1)`.
export fn wideReadoutTapBatchKernel(
    streams: [*]const f32, // [W * 3 * 3072]
    read_logit: [*]const f32, // [3]
    out_tap: [*]f32, // [W * 3072]
) callconv(.kernel) void {
    const idx = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= 3072) return;
    const tok = @workGroupId(1);
    const st = streams + @as(usize, tok) * 3 * 3072;
    const r0 = sigmoidF32(read_logit[0]);
    const r1 = sigmoidF32(read_logit[1]);
    const r2 = sigmoidF32(read_logit[2]);
    const m = r0 * st[idx] + r1 * st[3072 + idx] + r2 * st[6144 + idx];
    out_tap[@as(usize, tok) * 3072 + idx] = prim.bf16ToF32(prim.f32ToBf16(m));
}

/// Batched warp-coalesced `Q8_0` GEMV for `n_tok in 1..8` tokens sharing ONE
/// `LDG.E.128` weight read per row (up to `8x` weight bandwidth amortization!).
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

    const sums = gemvQ8WarpDotBatch(w_base, x_q8, x_sc, row, lane, k_cols, n_tok);
    if (lane == 0) {
        const nr: usize = n_rows;
        if (act_mode == 1) {
            out[row] = clampedRelu2(sums[0]);
            if (n_tok > 1) out[nr + row] = clampedRelu2(sums[1]);
            if (n_tok > 2) out[2 * nr + row] = clampedRelu2(sums[2]);
            if (n_tok > 3) out[3 * nr + row] = clampedRelu2(sums[3]);
            if (n_tok > 4) out[4 * nr + row] = clampedRelu2(sums[4]);
            if (n_tok > 5) out[5 * nr + row] = clampedRelu2(sums[5]);
            if (n_tok > 6) out[6 * nr + row] = clampedRelu2(sums[6]);
            if (n_tok > 7) out[7 * nr + row] = clampedRelu2(sums[7]);
        } else {
            storeTokenSlice(out, nr, row, sums, n_tok);
        }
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

/// High-occupancy ZERO-`barSync` 1-warp-per-v-row GDP Delta-Rule (H=3 Householder)
/// over `n_tok` (`1..8`) tokens! `384` CTAs = `1,536` warps (`4x` SM parallelism) and
/// skips redundant `tok == n_tok - 1` snapshot store (rollback only restores `0..n_tok-2`!).
/// Grid: `(24, 16, 1)`, Block: `(128, 1, 1)` (`4` warps = `4` v-rows/CTA).
export fn gdpDeltaFastKernel(
    qkv_act: [*]const f32, // [n_tok * 16896]
    decay_logit: [*]const f32, // [n_tok * 24]
    beta_logit: [*]const f32, // [n_tok * 72]
    a_log: [*]const f32, // [24]
    dt_bias: [*]const f32, // [24]
    ssm_state: [*]f32, // [24 * 64 * 128]
    ssm_snap: [*]f32, // [8 * 24 * 64 * 128] (written when save_snap != 0 and tok + 1 < n_tok)
    out_raw: [*]f32, // [n_tok * 1536]
    n_tok: u32,
    save_snap: u32,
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

        if (save_snap != 0 and tok + 1 < n_tok) {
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
    ops.elem.warpQuantQ8Packed(val, out_q8, out_sc, blk, lane);
}

inline fn gemvQ8BatchFixed(
    comptime n_tok: u32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    act_mode: u32,
) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    if (row >= n_rows) return;

    const tot = gemvQ8WarpDotFixed(n_tok, w_base, x_q8, x_sc, row, lane, k_cols);
    if (lane == 0) {
        const nr: usize = n_rows;
        if (act_mode == 1) {
            inline for (0..n_tok) |t| out[t * nr + row] = clampedRelu2(tot[t]);
        } else {
            inline for (0..n_tok) |t| out[t * nr + row] = tot[t];
        }
    }
}

inline fn gemvQ8SubWarp(
    comptime n_tok: u32,
    comptime lanes_per_row: u32,
    comptime k_cols: u32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
) void {
    // Strict IEEE FMUL (`@mulAdd` explicit, no `.optimized` reassociation) -> bit-exact W=1 == W=2..4!
    const rows_per_warp: u32 = 32 / lanes_per_row;
    const rows_per_cta: u32 = rows_per_warp * 4;
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const sub_row = lane / lanes_per_row;
    const sub_lane = lane & (lanes_per_row - 1);
    const row = @workGroupId(0) * rows_per_cta + warp * rows_per_warp + sub_row;
    if (row >= n_rows) return;

    const n_blocks: u32 = k_cols >> 5;
    const iters: u32 = n_blocks / lanes_per_row;
    const row_bytes: usize = k_cols + n_blocks * 2;
    const row_ptr = w_base + @as(usize, row) * row_bytes;
    const w_scales: [*]const u16 = @ptrCast(@alignCast(row_ptr + k_cols));
    const x_bytes: [*]const u8 = @ptrCast(x_q8);

    var acc: [n_tok]f32 = @splat(0.0);
    inline for (0..iters) |it| {
        const blk: u32 = sub_lane + @as(u32, @intCast(it)) * lanes_per_row;
        const boff = @as(usize, blk) * 32;
        const w0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff))).*;
        const w1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff + 16))).*;
        const ws = prim.f16ToF32(w_scales[blk]);
        inline for (0..n_tok) |t| {
            const xb = x_bytes + t * k_cols + boff;
            const x0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb))).*;
            const x1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb + 16))).*;
            var s: i32 = 0;
            inline for (0..4) |j| s = dp4a(w0[j], x0[j], s);
            inline for (0..4) |j| s = dp4a(w1[j], x1[j], s);
            acc[t] = @mulAdd(f32, @floatFromInt(s), ws * x_sc[t * n_blocks + blk], acc[t]);
        }
    }

    inline for (0..n_tok) |t| {
        var v = acc[t];
        comptime var step: u32 = lanes_per_row / 2;
        inline while (step >= 1) : (step /= 2) {
            v += prim.shflBflyF32(v, step);
        }
        if (sub_lane == 0) out[t * @as(usize, n_rows) + row] = v;
    }
}

/// Zero-idle-lane 16-lane/row `Q8_0` GEMV for `K = 1536` (`gdp.wo`, 32 calls/step, 1 single wave!).
/// Grid: `(ceil(n_rows / 8), 1, 1)`, Block: `(128, 1, 1)`.
export fn gemvQ8K1536W1Kernel(w: [*]const u8, xq: [*]const u32, xs: [*]const f32, o: [*]f32, nr: u32) callconv(.kernel) void {
    gemvQ8SubWarp(1, 16, 1536, w, xq, xs, o, nr);
}
export fn gemvQ8K1536W2Kernel(w: [*]const u8, xq: [*]const u32, xs: [*]const f32, o: [*]f32, nr: u32) callconv(.kernel) void {
    gemvQ8SubWarp(2, 16, 1536, w, xq, xs, o, nr);
}
export fn gemvQ8K1536W3Kernel(w: [*]const u8, xq: [*]const u32, xs: [*]const f32, o: [*]f32, nr: u32) callconv(.kernel) void {
    gemvQ8SubWarp(3, 16, 1536, w, xq, xs, o, nr);
}
export fn gemvQ8K1536W4Kernel(w: [*]const u8, xq: [*]const u32, xs: [*]const f32, o: [*]f32, nr: u32) callconv(.kernel) void {
    gemvQ8SubWarp(4, 16, 1536, w, xq, xs, o, nr);
}

/// Zero-idle-lane 8-lane/row `Q8_0` GEMV for `K = 768` (`up_proj`, 28 calls/step, 1 single wave!).
/// Grid: `(ceil(n_rows / 16), 1, 1)`, Block: `(128, 1, 1)`.
export fn gemvQ8K768W1Kernel(w: [*]const u8, xq: [*]const u32, xs: [*]const f32, o: [*]f32, nr: u32) callconv(.kernel) void {
    gemvQ8SubWarp(1, 8, 768, w, xq, xs, o, nr);
}
export fn gemvQ8K768W2Kernel(w: [*]const u8, xq: [*]const u32, xs: [*]const f32, o: [*]f32, nr: u32) callconv(.kernel) void {
    gemvQ8SubWarp(2, 8, 768, w, xq, xs, o, nr);
}
export fn gemvQ8K768W3Kernel(w: [*]const u8, xq: [*]const u32, xs: [*]const f32, o: [*]f32, nr: u32) callconv(.kernel) void {
    gemvQ8SubWarp(3, 8, 768, w, xq, xs, o, nr);
}
export fn gemvQ8K768W4Kernel(w: [*]const u8, xq: [*]const u32, xs: [*]const f32, o: [*]f32, nr: u32) callconv(.kernel) void {
    gemvQ8SubWarp(4, 8, 768, w, xq, xs, o, nr);
}

/// Dedicated branchless `W = 2` `Q8_0` GEMV (`LDG.E.128` + `dp4a`, zero `n_tok` branches!).
/// Grid: `(ceil(n_rows / 4), 1, 1)`, Block: `(128, 1, 1)`.
export fn gemvQ8Batch2Kernel(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    act_mode: u32,
) callconv(.kernel) void {
    gemvQ8BatchFixed(2, w_base, x_q8, x_sc, out, n_rows, k_cols, act_mode);
}

/// Dedicated branchless `W = 3` `Q8_0` GEMV (`LDG.E.128` + `dp4a`, zero `n_tok` branches!).
/// Grid: `(ceil(n_rows / 4), 1, 1)`, Block: `(128, 1, 1)`.
export fn gemvQ8Batch3Kernel(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    act_mode: u32,
) callconv(.kernel) void {
    gemvQ8BatchFixed(3, w_base, x_q8, x_sc, out, n_rows, k_cols, act_mode);
}

/// Dedicated branchless `W = 4` `Q8_0` GEMV (`LDG.E.128` + `dp4a`, zero `n_tok` branches!).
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
    gemvQ8BatchFixed(4, w_base, x_q8, x_sc, out, n_rows, k_cols, act_mode);
}

/// Shared warp-coalesced `Q8_0` dot-product helper for `1..8` tokens (`LDG.E.128` + `dp4a`).
/// Returns the 8 warp-reduced token sums (only lane 0 holds valid reduced values).
inline fn gemvQ8WarpDotBatch(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    row: u32,
    lane: u32,
    k_cols: u32,
    n_tok: u32,
) [8]f32 {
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
    var acc4: f32 = 0.0;
    var acc5: f32 = 0.0;
    var acc6: f32 = 0.0;
    var acc7: f32 = 0.0;

    var blk: u32 = lane;
    while (blk < n_blocks) : (blk += 32) {
        const boff = @as(usize, blk) * 32;
        const w0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff))).*;
        const w1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff + 16))).*;
        const ws = prim.f16ToF32(w_scales[blk]);

        inline for (0..8) |t| {
            if (t == 0 or n_tok > t) {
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
                    4 => acc4 = @mulAdd(f32, @floatFromInt(s), prod, acc4),
                    5 => acc5 = @mulAdd(f32, @floatFromInt(s), prod, acc5),
                    6 => acc6 = @mulAdd(f32, @floatFromInt(s), prod, acc6),
                    7 => acc7 = @mulAdd(f32, @floatFromInt(s), prod, acc7),
                    else => unreachable,
                }
            }
        }
    }

    var sums: [8]f32 = .{ prim.warpSum(acc0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    if (n_tok > 1) sums[1] = prim.warpSum(acc1);
    if (n_tok > 2) sums[2] = prim.warpSum(acc2);
    if (n_tok > 3) sums[3] = prim.warpSum(acc3);
    if (n_tok > 4) sums[4] = prim.warpSum(acc4);
    if (n_tok > 5) sums[5] = prim.warpSum(acc5);
    if (n_tok > 6) sums[6] = prim.warpSum(acc6);
    if (n_tok > 7) sums[7] = prim.warpSum(acc7);
    return sums;
}

inline fn storeTokenSlice(dst: [*]f32, stride: usize, col: usize, sums: [8]f32, n_tok: u32) void {
    dst[col] = sums[0];
    if (n_tok > 1) dst[stride + col] = sums[1];
    if (n_tok > 2) dst[2 * stride + col] = sums[2];
    if (n_tok > 3) dst[3 * stride + col] = sums[3];
    if (n_tok > 4) dst[4 * stride + col] = sums[4];
    if (n_tok > 5) dst[5 * stride + col] = sums[5];
    if (n_tok > 6) dst[6 * stride + col] = sums[6];
    if (n_tok > 7) dst[7 * stride + col] = sums[7];
}

inline fn gemvQ8WarpDotFixed(
    comptime n_tok: u32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    row: u32,
    lane: u32,
    k_cols: u32,
) [n_tok]f32 {
    const n_blocks = k_cols >> 5;
    const row_bytes: usize = @as(usize, k_cols) + @as(usize, n_blocks) * 2;
    const row_ptr = w_base + @as(usize, row) * row_bytes;
    const w_scales: [*]const u16 = @ptrCast(@alignCast(row_ptr + k_cols));
    const x_bytes: [*]const u8 = @ptrCast(x_q8);
    const x_stride_b: usize = k_cols;
    const sc_stride: usize = n_blocks;

    var acc: [n_tok]f32 = @splat(0.0);
    var blk: u32 = lane;
    while (blk < n_blocks) : (blk += 32) {
        const boff = @as(usize, blk) * 32;
        const w0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff))).*;
        const w1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(row_ptr + boff + 16))).*;
        const ws = prim.f16ToF32(w_scales[blk]);
        inline for (0..n_tok) |t| {
            const xb = x_bytes + t * x_stride_b + boff;
            const x0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb))).*;
            const x1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xb + 16))).*;
            var s: i32 = 0;
            inline for (0..4) |j| s = dp4a(w0[j], x0[j], s);
            inline for (0..4) |j| s = dp4a(w1[j], x1[j], s);
            acc[t] = @mulAdd(f32, @floatFromInt(s), ws * x_sc[t * sc_stride + blk], acc[t]);
        }
    }
    var tot: [n_tok]f32 = undefined;
    inline for (0..n_tok) |t| tot[t] = prim.warpSum(acc[t]);
    return tot;
}

inline fn gemvQ8FusedGdpFixed(
    comptime n_tok: u32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    q_out: [*]f32,
    k_out: [*]f32,
    v_out: [*]f32,
    gate_out: [*]f32,
    decay_out: [*]f32,
    beta_out: [*]f32,
    k_cols: u32,
) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    if (row >= 18528) return;

    const sums = gemvQ8WarpDotFixed(n_tok, w_base, x_q8, x_sc, row, lane, k_cols);
    if (lane == 0) {
        if (row < 3072) {
            inline for (0..n_tok) |t| q_out[t * 3072 + row] = sums[t];
        } else if (row < 3072 + 9216) {
            const c = row - 3072;
            inline for (0..n_tok) |t| k_out[t * 9216 + c] = sums[t];
        } else if (row < 3072 + 9216 + 4608) {
            const c = row - (3072 + 9216);
            inline for (0..n_tok) |t| v_out[t * 4608 + c] = sums[t];
        } else if (row < 3072 + 9216 + 4608 + 1536) {
            const c = row - (3072 + 9216 + 4608);
            inline for (0..n_tok) |t| gate_out[t * 1536 + c] = sums[t];
        } else if (row < 3072 + 9216 + 4608 + 1536 + 24) {
            const c = row - (3072 + 9216 + 4608 + 1536);
            inline for (0..n_tok) |t| decay_out[t * 24 + c] = sums[t];
        } else {
            const c = row - (3072 + 9216 + 4608 + 1536 + 24);
            inline for (0..n_tok) |t| beta_out[t * 72 + c] = sums[t];
        }
    }
}

/// Dedicated branchless `W = 2` fused 6-way GDP input `Q8_0` GEMV (`LDG.E.128` + `dp4a`).
export fn gemvQ8FusedGdpBatch2Kernel(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    q_out: [*]f32,
    k_out: [*]f32,
    v_out: [*]f32,
    gate_out: [*]f32,
    decay_out: [*]f32,
    beta_out: [*]f32,
    k_cols: u32,
) callconv(.kernel) void {
    gemvQ8FusedGdpFixed(2, w_base, x_q8, x_sc, q_out, k_out, v_out, gate_out, decay_out, beta_out, k_cols);
}

/// Dedicated branchless `W = 3` fused 6-way GDP input `Q8_0` GEMV (`LDG.E.128` + `dp4a`).
export fn gemvQ8FusedGdpBatch3Kernel(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    q_out: [*]f32,
    k_out: [*]f32,
    v_out: [*]f32,
    gate_out: [*]f32,
    decay_out: [*]f32,
    beta_out: [*]f32,
    k_cols: u32,
) callconv(.kernel) void {
    gemvQ8FusedGdpFixed(3, w_base, x_q8, x_sc, q_out, k_out, v_out, gate_out, decay_out, beta_out, k_cols);
}

/// Dedicated branchless `W = 4` fused 6-way GDP input `Q8_0` GEMV (`LDG.E.128` + `dp4a`).
export fn gemvQ8FusedGdpBatch4Kernel(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    q_out: [*]f32,
    k_out: [*]f32,
    v_out: [*]f32,
    gate_out: [*]f32,
    decay_out: [*]f32,
    beta_out: [*]f32,
    k_cols: u32,
) callconv(.kernel) void {
    gemvQ8FusedGdpFixed(4, w_base, x_q8, x_sc, q_out, k_out, v_out, gate_out, decay_out, beta_out, k_cols);
}

/// Fused 6-way GDP input `Q8_0` GEMV (`wq[3072] + wk[9216] + wv[4608] + wo_gate[1536] +
/// w_decay[24] + w_beta[72] = 18528` contiguous rows, `#137`). Saves `5 x 32 = 160` launches/tok!
/// Grid: `(18528 / 4, 1, 1) = (4632, 1, 1)`, Block: `(128, 1, 1)`.
export fn gemvQ8FusedGdpKernel(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    q_out: [*]f32,
    k_out: [*]f32,
    v_out: [*]f32,
    gate_out: [*]f32,
    decay_out: [*]f32,
    beta_out: [*]f32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    if (row >= 18528) return;

    const sums = gemvQ8WarpDotBatch(w_base, x_q8, x_sc, row, lane, k_cols, n_tok);
    if (lane == 0) {
        if (row < 3072) {
            storeTokenSlice(q_out, 3072, row, sums, n_tok);
        } else if (row < 3072 + 9216) {
            storeTokenSlice(k_out, 9216, row - 3072, sums, n_tok);
        } else if (row < 3072 + 9216 + 4608) {
            storeTokenSlice(v_out, 4608, row - (3072 + 9216), sums, n_tok);
        } else if (row < 3072 + 9216 + 4608 + 1536) {
            storeTokenSlice(gate_out, 1536, row - (3072 + 9216 + 4608), sums, n_tok);
        } else if (row < 3072 + 9216 + 4608 + 1536 + 24) {
            storeTokenSlice(decay_out, 24, row - (3072 + 9216 + 4608 + 1536), sums, n_tok);
        } else {
            storeTokenSlice(beta_out, 72, row - (3072 + 9216 + 4608 + 1536 + 24), sums, n_tok);
        }
    }
}

inline fn gemvQ8FusedMqaFixed(
    comptime n_tok: u32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    q_out: [*]f32,
    k_out: [*]f32,
    v_out: [*]f32,
    k_cols: u32,
) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    if (row >= 4608) return;

    const sums = gemvQ8WarpDotFixed(n_tok, w_base, x_q8, x_sc, row, lane, k_cols);
    if (lane == 0) {
        if (row < 4096) {
            inline for (0..n_tok) |t| q_out[t * 4096 + row] = sums[t];
        } else if (row < 4096 + 256) {
            const c = row - 4096;
            inline for (0..n_tok) |t| k_out[t * 256 + c] = sums[t];
        } else {
            const c = row - (4096 + 256);
            inline for (0..n_tok) |t| v_out[t * 256 + c] = sums[t];
        }
    }
}

/// Dedicated branchless `W = 2` fused 3-way MQA input `Q8_0` GEMV.
export fn gemvQ8FusedMqaBatch2Kernel(w_base: [*]const u8, x_q8: [*]const u32, x_sc: [*]const f32, q_out: [*]f32, k_out: [*]f32, v_out: [*]f32, k_cols: u32) callconv(.kernel) void {
    gemvQ8FusedMqaFixed(2, w_base, x_q8, x_sc, q_out, k_out, v_out, k_cols);
}

/// Dedicated branchless `W = 3` fused 3-way MQA input `Q8_0` GEMV.
export fn gemvQ8FusedMqaBatch3Kernel(w_base: [*]const u8, x_q8: [*]const u32, x_sc: [*]const f32, q_out: [*]f32, k_out: [*]f32, v_out: [*]f32, k_cols: u32) callconv(.kernel) void {
    gemvQ8FusedMqaFixed(3, w_base, x_q8, x_sc, q_out, k_out, v_out, k_cols);
}

/// Dedicated branchless `W = 4` fused 3-way MQA input `Q8_0` GEMV.
export fn gemvQ8FusedMqaBatch4Kernel(w_base: [*]const u8, x_q8: [*]const u32, x_sc: [*]const f32, q_out: [*]f32, k_out: [*]f32, v_out: [*]f32, k_cols: u32) callconv(.kernel) void {
    gemvQ8FusedMqaFixed(4, w_base, x_q8, x_sc, q_out, k_out, v_out, k_cols);
}

/// Fused 3-way MQA input `Q8_0` GEMV (`wq[4096] + wk[256] + wv[256] = 4608` contiguous rows, `#137`).
/// Saves `2 x 9 = 18` launches/tok! Grid: `(4608 / 4, 1, 1) = (1152, 1, 1)`, Block: `(128, 1, 1)`.
export fn gemvQ8FusedMqaKernel(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    q_out: [*]f32,
    k_out: [*]f32,
    v_out: [*]f32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    if (row >= 4608) return;

    const sums = gemvQ8WarpDotBatch(w_base, x_q8, x_sc, row, lane, k_cols, n_tok);
    if (lane == 0) {
        if (row < 4096) {
            storeTokenSlice(q_out, 4096, row, sums, n_tok);
        } else if (row < 4096 + 256) {
            storeTokenSlice(k_out, 256, row - 4096, sums, n_tok);
        } else {
            storeTokenSlice(v_out, 256, row - (4096 + 256), sums, n_tok);
        }
    }
}

inline fn gemvQ8FusedMoeProFixed(
    comptime n_tok: u32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    router_out: [*]f32,
    routed_in_out: [*]f32,
    k_cols: u32,
) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    if (row >= 1280) return;

    const sums = gemvQ8WarpDotFixed(n_tok, w_base, x_q8, x_sc, row, lane, k_cols);
    if (lane == 0) {
        if (row < 512) {
            inline for (0..n_tok) |t| router_out[t * 512 + row] = sums[t];
        } else {
            const c = row - 512;
            inline for (0..n_tok) |t| routed_in_out[t * 768 + c] = sums[t];
        }
    }
}

/// Dedicated branchless `W = 2` fused 2-way Shortcut MoE prologue `Q8_0` GEMV.
export fn gemvQ8FusedMoeProBatch2Kernel(w_base: [*]const u8, x_q8: [*]const u32, x_sc: [*]const f32, router_out: [*]f32, routed_in_out: [*]f32, k_cols: u32) callconv(.kernel) void {
    gemvQ8FusedMoeProFixed(2, w_base, x_q8, x_sc, router_out, routed_in_out, k_cols);
}

/// Dedicated branchless `W = 3` fused 2-way Shortcut MoE prologue `Q8_0` GEMV.
export fn gemvQ8FusedMoeProBatch3Kernel(w_base: [*]const u8, x_q8: [*]const u32, x_sc: [*]const f32, router_out: [*]f32, routed_in_out: [*]f32, k_cols: u32) callconv(.kernel) void {
    gemvQ8FusedMoeProFixed(3, w_base, x_q8, x_sc, router_out, routed_in_out, k_cols);
}

/// Dedicated branchless `W = 4` fused 2-way Shortcut MoE prologue `Q8_0` GEMV.
export fn gemvQ8FusedMoeProBatch4Kernel(w_base: [*]const u8, x_q8: [*]const u32, x_sc: [*]const f32, router_out: [*]f32, routed_in_out: [*]f32, k_cols: u32) callconv(.kernel) void {
    gemvQ8FusedMoeProFixed(4, w_base, x_q8, x_sc, router_out, routed_in_out, k_cols);
}

/// Fused 2-way Shortcut MoE prologue `Q8_0` GEMV (`gate[512] + down_proj[768] = 1280` contiguous rows, `#137`).
/// Saves `29` launches/tok! Grid: `(1280 / 4, 1, 1) = (320, 1, 1)`, Block: `(128, 1, 1)`.
export fn gemvQ8FusedMoeProKernel(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    router_out: [*]f32,
    routed_in_out: [*]f32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    if (row >= 1280) return;

    const sums = gemvQ8WarpDotBatch(w_base, x_q8, x_sc, row, lane, k_cols, n_tok);
    if (lane == 0) {
        if (row < 512) {
            storeTokenSlice(router_out, 512, row, sums, n_tok);
        } else {
            storeTokenSlice(routed_in_out, 768, row - 512, sums, n_tok);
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

/// Restores all 32 GDP layers' FP32 SSM states from snapshot `keep_idx` (`0..7`).
/// Grid: `(32 * 24, 1, 1)`, Block: `(256, 1, 1)`.
export fn gdpSsmRollbackKernel(
    ssm_state: [*]f32, // [32 * 24 * 64 * 128]
    ssm_snap: [*]const f32, // [32 * 8 * 24 * 64 * 128]
    keep_idx: u32,
) callconv(.kernel) void {
    const lh = @workGroupId(0);
    const layer = lh / 24;
    const head = lh % 24;
    const tid = @workItemId(0);
    const head_elems: usize = 64 * 128;
    const layer_elems: usize = 24 * head_elems;
    const dst = ssm_state + @as(usize, layer) * layer_elems + @as(usize, head) * head_elems;
    const src = ssm_snap + (@as(usize, layer) * 8 + @as(usize, keep_idx)) * layer_elems + @as(usize, head) * head_elems;

    var i: u32 = tid;
    while (i < 64 * 128) : (i += 256) {
        dst[i] = src[i];
    }
}

/// Restores all 32 GDP layers' conv states from snapshot `keep_idx` (`0..7`).
/// Grid: `(32 * 66, 1, 1)`, Block: `(256, 1, 1)`.
export fn gdpConvRollbackKernel(
    conv_state: [*]f32, // [32 * 16896 * 3]
    conv_snap: [*]const f32, // [32 * 8 * 16896 * 3]
    keep_idx: u32,
) callconv(.kernel) void {
    const lc = @workGroupId(0);
    const layer = lc / 66;
    const ch = (lc % 66) * 256 + @workItemId(0);
    if (ch >= 16896) return;
    const layer_elems: usize = 16896 * 3;
    const dst = conv_state + @as(usize, layer) * layer_elems + @as(usize, ch) * 3;
    const src = conv_snap + (@as(usize, layer) * 8 + @as(usize, keep_idx)) * layer_elems + @as(usize, ch) * 3;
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

/// Causal NoPE MQA attention over `W` tokens (`1` warp = `1` head, `LDG.E.128`, ZERO barriers, 0 SMEM).
/// Matches `mqaAttnKernel` bit-for-bit across `W in {1..8}` (~7x faster than blockSum256!).
/// Grid: `(16, W, 1)`, Block: `(32, 1, 1)`.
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
    const lane = @workItemId(0); // 0..31 (8 elems per lane = 256)
    const off = lane * 8;
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > 2048);
    const total_steps: u32 = if (is_sparse) 2048 else n_vis;
    const sel_row = sel_pos + @as(usize, tok) * 2048;

    const q_ptr = q_in + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + off;
    const q0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    const q1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr + 4))).*;
    var q: [8]f32 = undefined;
    inline for (0..4) |j| {
        q[j] = q0[j] * 0.0625;
        q[4 + j] = q1[j] * 0.0625;
    }

    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: [8]f32 = @splat(0.0);

    var step: u32 = 0;
    while (step < total_steps) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
        const kt = loadF16x8(k_cache + @as(usize, t) * 256 + off);
        const vt = loadF16x8(v_cache + @as(usize, t) * 256 + off);

        var dot: f32 = 0.0;
        inline for (0..8) |j| dot = @mulAdd(f32, q[j], kt[j], dot);
        const score = prim.warpSum(dot);
        const new_max = @max(m_max, score);
        const alpha = prim.fastExp(m_max - new_max);
        const p = prim.fastExp(score - new_max);
        inline for (0..8) |j| acc[j] = @mulAdd(f32, acc[j], alpha, p * vt[j]);
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = new_max;
    }

    const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    var o0: [4]f32 = undefined;
    var o1: [4]f32 = undefined;
    inline for (0..4) |j| {
        o0[j] = prim.bf16ToF32(prim.f32ToBf16(acc[j] * inv_l));
        o1[j] = prim.bf16ToF32(prim.f32ToBf16(acc[4 + j] * inv_l));
    }
    const out_ptr = out + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + off;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr))).* = o0;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr + 4))).* = o1;
}
/// Batched router top-10 for `W` tokens (1 warp/token, `LDG.E.128`, 0 SMEM, 0 barriers!).
/// Grid: `(W, 1, 1)`, Block: `(32, 1, 1)`.
export fn routerTopkBatchKernel(
    logits: [*]const f32, // [W * 512]
    biases: [*]const f32, // [512]
    out_ids: [*]u32, // [W * 10]
    out_weights: [*]f32, // [W * 10]
    routed_scale: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    routerTopkWarpCore(
        logits + @as(usize, tok) * 512,
        biases,
        out_ids + @as(usize, tok) * 10,
        out_weights + @as(usize, tok) * 10,
        routed_scale,
    );
}

/// Deduplicated GPU Hot-Expert `w1` (`768 -> 4096`) across `W <= 8` tokens:
/// each unique hot expert reads its MXFP4 weights ONCE via `LDG.E.128` and
/// computes `clamped_relu2(16.0)` for all `1..8` tokens referencing it!
/// Grid: `(1024, n_uniq_hot, 1)`, Block: `(128, 1, 1)`.
export fn mxfp4HotW1BatchKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32, // [n_uniq]
    uniq_counts: [*]const u32, // [n_uniq] (1..8)
    uniq_toks: [*]const u32, // [n_uniq * 8] (token index 0..7)
    uniq_out_slot: [*]const u32, // [n_uniq * 8] (flat h1 slot index 0..79)
    x_q8: [*]const u32, // [W * 192]
    x_sc: [*]const f32, // [W * 24]
    h1_out: [*]f32, // [80 * 4096]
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
        const tok = uniq_toks[u * 8 + ti];
        const oslot = uniq_out_slot[u * 8 + ti];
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

inline fn addSlot8(
    t0: *f32,
    t1: *f32,
    t2: *f32,
    t3: *f32,
    t4: *f32,
    t5: *f32,
    t6: *f32,
    t7: *f32,
    tok: u32,
    val: f32,
    wt: f32,
) void {
    switch (tok) {
        0 => t0.* = @mulAdd(f32, val, wt, t0.*),
        1 => t1.* = @mulAdd(f32, val, wt, t1.*),
        2 => t2.* = @mulAdd(f32, val, wt, t2.*),
        3 => t3.* = @mulAdd(f32, val, wt, t3.*),
        4 => t4.* = @mulAdd(f32, val, wt, t4.*),
        5 => t5.* = @mulAdd(f32, val, wt, t5.*),
        6 => t6.* = @mulAdd(f32, val, wt, t6.*),
        else => t7.* = @mulAdd(f32, val, wt, t7.*),
    }
}

/// Deduplicated GPU Hot-Expert `w2` (`4096 -> 768`) weighted accumulation over
/// `n_uniq` unique hot experts across `W <= 8` tokens! Processes up to 4 slots per
/// pass to keep register pressure identical to `W <= 4` (zero `atomicAdd`, zero spills!).
/// Grid: `(384, 1, 1)`, Block: `(64, 1, 1)` (2 warps = 2 rows/CTA, 384*2 = 768).
export fn mxfp4HotW2AccumBatchKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32, // [80]
    uniq_counts: [*]const u32, // [80]
    uniq_toks: [*]const u32, // [80 * 8]
    uniq_out_slots: [*]const u32, // [80 * 8]
    uniq_weights: [*]const f32, // [80 * 8]
    h1_q8: [*]const u32, // [80 * 1024]
    h1_sc: [*]const f32, // [80 * 128]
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
    var tot4: f32 = 0.0;
    var tot5: f32 = 0.0;
    var tot6: f32 = 0.0;
    var tot7: f32 = 0.0;
    var u: u32 = 0;
    while (u < n_uniq) : (u += 1) {
        const slab_idx = uniq_slabs[u];
        const total_cnt = uniq_counts[u];
        const base = slab_pool + @as(usize, slab_idx) * slab_total_bytes;
        const w_row = base + slab_w2_q_off + @as(usize, row) * 2048;
        const s_row = base + slab_w2_s_off + @as(usize, row) * 128;

        var c_base: u32 = 0;
        while (c_base < total_cnt) : (c_base += 4) {
            const cnt = @min(@as(u32, 4), total_cnt - c_base);
            const ub = u * 8 + c_base;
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
            if (lane == 0) addSlot8(&tot0, &tot1, &tot2, &tot3, &tot4, &tot5, &tot6, &tot7, uniq_toks[ub + 0], d0, uniq_weights[ub + 0]);
            if (cnt > 1) {
                const d1 = prim.warpSum(acc1);
                if (lane == 0) addSlot8(&tot0, &tot1, &tot2, &tot3, &tot4, &tot5, &tot6, &tot7, uniq_toks[ub + 1], d1, uniq_weights[ub + 1]);
            }
            if (cnt > 2) {
                const d2 = prim.warpSum(acc2);
                if (lane == 0) addSlot8(&tot0, &tot1, &tot2, &tot3, &tot4, &tot5, &tot6, &tot7, uniq_toks[ub + 2], d2, uniq_weights[ub + 2]);
            }
            if (cnt > 3) {
                const d3 = prim.warpSum(acc3);
                if (lane == 0) addSlot8(&tot0, &tot1, &tot2, &tot3, &tot4, &tot5, &tot6, &tot7, uniq_toks[ub + 3], d3, uniq_weights[ub + 3]);
            }
        }
    }

    if (lane == 0) {
        if (accum_mode != 0) {
            routed_acc[row] += tot0;
            if (n_tok > 1) routed_acc[768 + row] += tot1;
            if (n_tok > 2) routed_acc[2 * 768 + row] += tot2;
            if (n_tok > 3) routed_acc[3 * 768 + row] += tot3;
            if (n_tok > 4) routed_acc[4 * 768 + row] += tot4;
            if (n_tok > 5) routed_acc[5 * 768 + row] += tot5;
            if (n_tok > 6) routed_acc[6 * 768 + row] += tot6;
            if (n_tok > 7) routed_acc[7 * 768 + row] += tot7;
        } else {
            routed_acc[row] = tot0;
            if (n_tok > 1) routed_acc[768 + row] = tot1;
            if (n_tok > 2) routed_acc[2 * 768 + row] = tot2;
            if (n_tok > 3) routed_acc[3 * 768 + row] = tot3;
            if (n_tok > 4) routed_acc[4 * 768 + row] = tot4;
            if (n_tok > 5) routed_acc[5 * 768 + row] = tot5;
            if (n_tok > 6) routed_acc[6 * 768 + row] = tot6;
            if (n_tok > 7) routed_acc[7 * 768 + row] = tot7;
        }
    }
}

/// Batched routed epilogue with split-expert L2 partial reduction (`g8i8HotW2SplitBatchKernel`).
/// Sums `tok_hot_counts[tok]` hot partials from `hot_w2_part` in canonical `slab_id` ascending
/// order (literal bit-exact `W=1 == W>1`!), adds optional `pcie_acc` + `cpu_acc`, then runs
/// latent `RMSNorm(768)` -> `Q8_0`.
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
export fn routedEpilogueSplitBatchKernel(
    hot_w2_part: [*]const f32, // [80 * 768]
    tok_hot_slots: [*]const u32, // [8 * 10]
    tok_hot_counts: [*]const u32, // [8]
    pcie_acc: [*]const f32, // [W * 768]
    cpu_acc: [*]const f32, // [W * 768]
    norm_w: [*]const f32, // [768]
    out_q8: [*]u32, // [W * 192]
    out_sc: [*]f32, // [W * 24]
    has_pcie_mask: u32,
    has_cpu_mask: u32,
    eps: f32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const bit: u32 = @as(u32, 1) << @intCast(tok);
    const hp = (has_pcie_mask & bit) != 0;
    const hc = (has_cpu_mask & bit) != 0;
    const pa = pcie_acc + @as(usize, tok) * 768;
    const ca = cpu_acc + @as(usize, tok) * 768;
    const n_hot = tok_hot_counts[tok];
    const slots = tok_hot_slots + @as(usize, tok) * 10;

    var sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < 768) : (i += 256) {
        var v: f32 = 0.0;
        var s: u32 = 0;
        while (s < n_hot) : (s += 1) {
            v += hot_w2_part[@as(usize, slots[s]) * 768 + i];
        }
        if (hp) v += pa[i];
        if (hc) v += ca[i];
        const v_bf = prim.bf16ToF32(prim.f32ToBf16(v));
        smem_ep_buf[i] = v_bf;
        sq = @mulAdd(f32, v_bf, v_bf, sq);
    }

    ops.norm.rmsNormSmemBf16Q8Packed(
        768,
        false,
        sq,
        &smem_ep_buf,
        &smem_ep_red,
        norm_w,
        null,
        out_q8 + @as(usize, tok) * 192,
        out_sc + @as(usize, tok) * 24,
        eps,
        tid,
    );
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

    ops.norm.rmsNormSmemBf16Q8Packed(
        768,
        false,
        sq,
        &smem_ep_buf,
        &smem_ep_red,
        norm_w,
        null,
        out_q8 + @as(usize, tok) * 192,
        out_sc + @as(usize, tok) * 24,
        eps,
        tid,
    );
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
    const tok = @workGroupId(1);
    const row_off = @as(usize, tok) * 256;
    ops.reduce_argmax.argmaxStage1Top2(
        256,
        256,
        logits + @as(usize, tok) * n_vocab,
        part_val + row_off,
        part_idx + row_off,
        part_val2 + row_off,
        n_vocab,
        @workGroupId(0),
        @workItemId(0),
        &smem_am_val,
        &smem_am_idx,
        &smem_am_val2,
    );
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
    const row_off = @as(usize, tok) * 256;
    ops.reduce_argmax.argmaxStage2Margin(
        256,
        part_val + row_off,
        part_idx + row_off,
        part_val2 + row_off,
        &out_id[tok],
        &out_val[tok],
        &out_margin[tok],
        @workItemId(0),
        &smem_am_val,
        &smem_am_idx,
        &smem_am_val2,
    );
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

    const src = (if (half == 0) emb_in else h_in) + @as(usize, tok) * 3072;
    const nw = if (half == 0) norm_e else norm_h;

    var sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < 3072) : (i += 256) {
        const v = prim.bf16ToF32(prim.f32ToBf16(src[i]));
        smem_wr_buf[i] = v;
        sq = @mulAdd(f32, v, v, sq);
    }

    ops.norm.rmsNormSmemBf16Q8Packed(
        3072,
        false,
        sq,
        &smem_wr_buf,
        &smem_wr_reduce,
        nw,
        null,
        out_q8 + @as(usize, tok) * 1536 + @as(usize, half) * 768,
        out_sc + @as(usize, tok) * 192 + @as(usize, half) * 96,
        eps,
        tid,
    );
}

/// Single-stream fused residual add (`res += add1 (+ add2)`) + RMSNorm(3072) + FP32 + Q8_0.
/// `add_mode`: `0` = read `res` only, `1` = `res += add1` in place, `2` = `res += add1 + add2` in place.
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
/// Batched fused residual add (`add_mode = 0/1/2`) + `RMSNorm(3072)` + `Q8_0` (`LDG.E.128`, 24 warps).
/// Grid: `(W, 1, 1)`, Block: `(768, 1, 1)`.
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
    const tid = @workItemId(0); // 0..767 (24 warps)
    const lane = tid & 31;
    const warp = tid >> 5;
    const base = @as(usize, tok) * 3072;
    const r_ptr = res + base;
    const off = tid * 4;

    const rv: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(r_ptr + off))).*;
    var mb: [4]f32 = undefined;
    var sq: f32 = 0.0;
    if (add_mode == 1) {
        const a1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(add1 + base + off))).*;
        inline for (0..4) |j| {
            const v = prim.bf16ToF32(prim.f32ToBf16(rv[j] + a1[j]));
            mb[j] = v;
            sq = @mulAdd(f32, v, v, sq);
        }
        @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(r_ptr + off))).* = mb;
    } else if (add_mode == 2) {
        const a1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(add1 + base + off))).*;
        const a2: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(add2 + base + off))).*;
        inline for (0..4) |j| {
            const v = prim.bf16ToF32(prim.f32ToBf16(rv[j] + a1[j] + a2[j]));
            mb[j] = v;
            sq = @mulAdd(f32, v, v, sq);
        }
        @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(r_ptr + off))).* = mb;
    } else {
        inline for (0..4) |j| {
            const v = prim.bf16ToF32(prim.f32ToBf16(rv[j]));
            mb[j] = v;
            sq = @mulAdd(f32, v, v, sq);
        }
    }
    @as(*align(16) addrspace(.shared) @Vector(4, f32), @ptrCast(@alignCast(&smem_wr_buf[off]))).* = mb;

    const w_sq = prim.warpSum(sq);
    if (lane == 0) smem_wr_reduce[warp] = w_sq;
    prim.barSync();

    if (warp == 0) {
        const v: f32 = if (lane < 24) smem_wr_reduce[lane] else 0.0;
        const tot = prim.warpSum(v);
        if (lane == 0) smem_wr_reduce[0] = prim.fastRsqrt(@mulAdd(f32, tot, 1.0 / 3072.0, eps));
    }
    prim.barSync();

    const rstd = smem_wr_reduce[0];
    const of32 = out_f32 + base;
    const oq8 = out_q8 + @as(usize, tok) * 768;
    const osc = out_sc + @as(usize, tok) * 96;
    inline for (0..4) |bi| {
        const blk: u32 = warp + @as(u32, @intCast(bi)) * 24;
        const elem = blk * 32 + lane;
        const val = prim.bf16ToF32(prim.f32ToBf16(smem_wr_buf[elem] * rstd)) * norm_w[elem];
        of32[elem] = val;
        ops.elem.warpQuantQ8Packed(val, oq8, osc, blk, lane);
    }
}

// ---- 11. DSA Lightning Indexer & Compact Q8_0 KV Kernels (#121 Scope #2) ----

const dsa_topk_cfg: ops.sparse_topk.RadixTopKConfig = .{
    .k = 2048,
    .n_ctas = 64,
    .max_eq_cands = 16384,
    .threads = 256,
};
const dsa_topk: u32 = dsa_topk_cfg.k;
const dsa_weights_scale: f32 = 0.044194173824159216; // 1 / (sqrt(128) * sqrt(4))
const mqa_q8_row_bytes: usize = ops.kv_compact.q8_row_bytes;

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
    const mean = ops.norm.blockSum256(sum, &smem_wr_reduce, tid) * (1.0 / 3072.0);

    // Pass 2: variance
    var var_sum: f32 = 0.0;
    i = tid;
    while (i < 3072) : (i += 256) {
        const d = smem_wr_buf[i] - mean;
        var_sum = @mulAdd(f32, d, d, var_sum);
    }
    const rstd = prim.fastRsqrt(ops.norm.blockSum256(var_sum, &smem_wr_reduce, tid) * (1.0 / 3072.0) + eps);

    // Pass 3: affine + BF16 rounding + warp Q8_0 quantization
    const oq = out_q8 + @as(usize, tok) * 768;
    const os = out_sc + @as(usize, tok) * 96;
    var blk: u32 = warp;
    while (blk < 96) : (blk += 8) {
        const elem = blk * 32 + lane;
        const raw = @mulAdd(f32, (smem_wr_buf[elem] - mean) * rstd, ln_w[elem], ln_b[elem]);
        const val = prim.bf16ToF32(prim.f32ToBf16(raw));
        ops.elem.warpQuantQ8Packed(val, oq, os, blk, lane);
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

    const kq = ops.elem.quantI8(k_normed, k_inv);
    const kq1: i8 = @truncate(prim.shflBflyI32(@as(i32, kq), 1));
    const kq2: i8 = @truncate(prim.shflBflyI32(@as(i32, kq), 2));
    const kq3: i8 = @truncate(prim.shflBflyI32(@as(i32, kq2), 1));
    const dst_pos = @as(usize, pos0 + tok);
    if ((lane & 3) == 0) {
        k_cache_q8[dst_pos * 32 + (tid >> 2)] = ops.elem.pack4i8(kq, kq1, kq2, kq3);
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
    q_q8_out[(@as(usize, tok) * 4 + @as(usize, warp)) * 32 + lane] = ops.elem.pack4i8(
        ops.elem.quantI8(q0, q_inv),
        ops.elem.quantI8(q1, q_inv),
        ops.elem.quantI8(q2, q_inv),
        ops.elem.quantI8(q3, q_inv),
    );
    if (lane == 0) {
        const w_raw = prim.bf16ToF32(prim.f32ToBf16(kw_row[128 + warp]));
        w_eff_out[@as(usize, tok) * 4 + warp] = w_raw * q_sc * dsa_weights_scale;
    }
}

var smem_dsa_q: [8 * 4 * 32]u32 addrspace(.shared) = undefined;
var smem_dsa_w: [8 * 4]f32 addrspace(.shared) = undefined;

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
    const tok = @workGroupId(1);
    ops.sparse_topk.stage1Hist(
        dsa_topk_cfg,
        scores_all + @as(usize, tok) * @as(usize, score_stride),
        g_hist_all + @as(usize, tok) * 2048,
        g_meta_all + @as(usize, tok) * 16,
        sel_pos_all + @as(usize, tok) * dsa_topk,
        &smem_dsa_hist,
        pos0 + tok + 1,
        @workGroupId(0),
        @workItemId(0),
    );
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
    const tok = @workGroupId(1);
    ops.sparse_topk.stage2Filter(
        dsa_topk_cfg,
        scores_all + @as(usize, tok) * @as(usize, score_stride),
        g_meta_all + @as(usize, tok) * 16,
        cands_all + @as(usize, tok) * dsa_topk_cfg.candsPairs() * 2,
        pos0 + tok + 1,
        @workGroupId(0),
        @workItemId(0),
    );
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
    ops.sparse_topk.stage3Finalize(
        dsa_topk_cfg,
        scores_all + @as(usize, tok) * @as(usize, score_stride),
        g_meta_all + @as(usize, tok) * 16,
        cands_all + @as(usize, tok) * dsa_topk_cfg.candsPairs() * 2,
        sel_pos_all + @as(usize, tok) * dsa_topk,
        &smem_dsa_fin_hist,
        &smem_dsa_top_ids,
        &smem_dsa_fin_meta,
        &smem_dsa_warp_cnt,
        pos0 + tok + 1,
        @workItemId(0),
    );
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
    const src = (if (is_v == 0) k_in else v_in) + @as(usize, tok) * 256;
    const dst_base = (if (is_v == 0) k_cache else v_cache) + @as(usize, pos0 + tok) * mqa_q8_row_bytes;
    ops.kv_compact.writeQ8KvHead256(src, dst_base, @workItemId(0));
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
        const kt = ops.kv_compact.loadQ8KvElem(k_cache + row_off, tid);
        const vt = ops.kv_compact.loadQ8KvElem(v_cache + row_off, tid);
        const score = blockSum256(q_val * kt, tid);
        ops.kv_compact.flashOnlineUpdate(score, vt, &m_max, &l_sum, &acc);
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
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const rng = ops.kv_compact.splitRange(total_steps, split, mqa_flash_splits);
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

    const q_val = q_in[(@as(usize, tok) * 16 + @as(usize, h)) * 256 + tid] * 0.0625;
    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: f32 = 0.0;

    var step: u32 = rng.start;
    while (step < rng.end) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
        const row_off = @as(usize, t) * mqa_q8_row_bytes;
        const kt = ops.kv_compact.loadQ8KvElem(k_cache + row_off, tid);
        const vt = ops.kv_compact.loadQ8KvElem(v_cache + row_off, tid);
        const score = blockSum256(q_val * kt, tid);
        ops.kv_compact.flashOnlineUpdate(score, vt, &m_max, &l_sum, &acc);
    }

    const slot = (@as(usize, tok) * 16 + @as(usize, h)) * mqa_flash_splits + @as(usize, split);
    part_o[slot * 256 + tid] = acc;
    if (tid == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
}

/// Split-K FlashDecoding Stage 1 for `F16` NoPE MQA (`1` warp = `1` split, `LDG.E.128`, ZERO barriers, 0 SMEM).
/// Grid: `(16, 8, W)`, Block: `(32, 1, 1)`.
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
    const lane = @workItemId(0); // 0..31 (8 elems/lane = 256)
    const off = lane * 8;
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const rng = ops.kv_compact.splitRange(total_steps, split, mqa_flash_splits);
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

    const q_ptr = q_in + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + off;
    const q0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    const q1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr + 4))).*;
    var q: [8]f32 = undefined;
    inline for (0..4) |j| {
        q[j] = q0[j] * 0.0625;
        q[4 + j] = q1[j] * 0.0625;
    }

    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: [8]f32 = @splat(0.0);

    var step: u32 = rng.start;
    while (step < rng.end) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
        const kt = loadF16x8(k_cache + @as(usize, t) * 256 + off);
        const vt = loadF16x8(v_cache + @as(usize, t) * 256 + off);

        var dot: f32 = 0.0;
        inline for (0..8) |j| dot = @mulAdd(f32, q[j], kt[j], dot);
        const score = prim.warpSum(dot);
        const new_max = @max(m_max, score);
        const alpha = prim.fastExp(m_max - new_max);
        const p = prim.fastExp(score - new_max);
        inline for (0..8) |j| acc[j] = @mulAdd(f32, acc[j], alpha, p * vt[j]);
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = new_max;
    }

    const slot = (@as(usize, tok) * 16 + @as(usize, h)) * mqa_flash_splits + @as(usize, split);
    const o_ptr = part_o + slot * 256 + off;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(o_ptr))).* = .{ acc[0], acc[1], acc[2], acc[3] };
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(o_ptr + 4))).* = .{ acc[4], acc[5], acc[6], acc[7] };
    if (lane == 0) {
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
    const res = ops.kv_compact.flashReduceScalar(mqa_flash_splits, part_o, part_m, part_l, base_slot, 256, tid);
    out[(@as(usize, tok) * 16 + @as(usize, h)) * 256 + tid] = prim.bf16ToF32(prim.f32ToBf16(res));
}

// ---- 12. Batched Prefill Kernels (`r = 32..1024`, IMMA.16832, `#121`) -------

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

const act_mode_epilogue = struct {
    /// Applies `clamped_relu2(16.0)` when `act_mode == 1`, otherwise identity.
    pub inline fn apply(v: f32, act_mode: u32) f32 {
        return if (act_mode == 1) clampedRelu2(v) else v;
    }
};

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
    ops.imma_gemm.gemmQ8Imma(
        .{ .bm = 32, .bn = imma_bn, .stride_u32 = imma_stride_u32 },
        &smem_imma_sa,
        &smem_imma_sb,
        &smem_imma_xs,
        &smem_imma_ws,
        w_base,
        x_q8,
        x_sc,
        out,
        n_rows,
        k_cols,
        n_tok,
        act_mode_epilogue,
        act_mode,
    );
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
    ops.imma_gemm.gemmQ8Imma(
        .{ .bm = 64, .bn = imma_bn, .stride_u32 = imma_stride_u32 },
        &smem_imma_sa,
        &smem_imma_sb,
        &smem_imma_xs,
        &smem_imma_ws,
        w_base,
        x_q8,
        x_sc,
        out,
        n_rows,
        k_cols,
        n_tok,
        act_mode_epilogue,
        act_mode,
    );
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
    slot_limit: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    const u = u_base + @workGroupId(1);

    const slab_idx = uniq_slabs[u];
    const start = @max(uniq_offsets[u], slot_base);
    const end = @min(uniq_offsets[u + 1], slot_limit);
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
    slot_limit: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    const u = u_base + @workGroupId(1);

    const slab_idx = uniq_slabs[u];
    const start = @max(uniq_offsets[u], slot_base);
    const end = @min(uniq_offsets[u + 1], slot_limit);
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

    ops.norm.rmsNormSmemBf16Q8Packed(
        768,
        false,
        sq,
        &smem_ep_buf,
        &smem_ep_red,
        norm_w,
        null,
        out_q8 + @as(usize, tok) * 192,
        out_sc + @as(usize, tok) * 24,
        eps,
        tid,
    );
}

var smem_mqa_k: [8 * 256]f32 addrspace(.shared) = undefined;
var smem_mqa_v: [8 * 256]f32 addrspace(.shared) = undefined;

/// High-throughput 8-Q-head × 8-KV-token tiled causal NoPE MQA prefill kernel:
/// cuts KV HBM reads by `8x` (sharing 1 KV tile across 8 Q heads per CTA!) and
/// replaces per-token `barSync` with warp-only `warpSum` (`1` `barSync` per 8 tokens).
/// Supports both dense (`use_sparse == 0` or `cur_pos < 2048`) and DSA sparse top-2048!
/// Uses FP32 `(k_in, v_in)` for `t == cur_pos` to match `mqaAttnKernel` bit-for-bit.
/// Grid: `(2, R, 1)`, Block: `(256, 1, 1)` (`8` warps = `8` Q heads/CTA).
export fn mqaAttnPrefillKernel(
    q_in: [*]const f32, // [R * 16 * 256]
    k_in: [*]const f32, // [R * 256]
    v_in: [*]const f32, // [R * 256]
    k_cache: [*]const u16,
    v_cache: [*]const u16,
    sel_pos: [*]const u32, // [R * 2048] (used when use_sparse != 0 and cur_pos >= 2048)
    out: [*]f32, // [R * 16 * 256]
    pos0: u32,
    use_sparse: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h_grp = @workGroupId(0); // 0 or 1 (8 Q heads per CTA)
    const tok = @workGroupId(1);
    const tid = @workItemId(0); // 0..255
    const warp = tid >> 5; // 0..7
    const lane = tid & 31; // 0..31
    const h = h_grp * 8 + warp;
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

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

    // Tile over attended steps `0 .. total_steps` in blocks of 8 tokens (`256` threads = `32` threads/tok × `8` elems!)
    const load_dt: u32 = warp; // 0..7
    const load_d0: u32 = lane * 8;
    var step_base: u32 = 0;
    while (step_base < total_steps) : (step_base += 8) {
        const tile_len: u32 = @as(u32, @min(@as(u32, 8), total_steps - step_base));
        if (load_dt < tile_len) {
            const t_abs = if (is_sparse) sel_row[step_base + load_dt] else (step_base + load_dt);
            const s_base = load_dt * 256 + lane;
            if (t_abs == cur_pos) {
                const kp = k_in + @as(usize, tok) * 256 + load_d0;
                const vp = v_in + @as(usize, tok) * 256 + load_d0;
                const k0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(kp))).*;
                const k1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(kp + 4))).*;
                const v0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(vp))).*;
                const v1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(vp + 4))).*;
                inline for (0..4) |j| {
                    smem_mqa_k[s_base + @as(u32, @intCast(j)) * 32] = k0[j];
                    smem_mqa_k[s_base + @as(u32, @intCast(4 + j)) * 32] = k1[j];
                    smem_mqa_v[s_base + @as(u32, @intCast(j)) * 32] = v0[j];
                    smem_mqa_v[s_base + @as(u32, @intCast(4 + j)) * 32] = v1[j];
                }
            } else {
                const kc_u32: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(k_cache + @as(usize, t_abs) * 256 + load_d0))).*;
                const vc_u32: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(v_cache + @as(usize, t_abs) * 256 + load_d0))).*;
                inline for (0..4) |j| {
                    smem_mqa_k[s_base + @as(u32, @intCast(2 * j)) * 32] = prim.f16ToF32(@truncate(kc_u32[j]));
                    smem_mqa_k[s_base + @as(u32, @intCast(2 * j + 1)) * 32] = prim.f16ToF32(@truncate(kc_u32[j] >> 16));
                    smem_mqa_v[s_base + @as(u32, @intCast(2 * j)) * 32] = prim.f16ToF32(@truncate(vc_u32[j]));
                    smem_mqa_v[s_base + @as(u32, @intCast(2 * j + 1)) * 32] = prim.f16ToF32(@truncate(vc_u32[j] >> 16));
                }
            }
        }
        prim.barSync();

        var dt: u32 = 0;
        while (dt < tile_len) : (dt += 1) {
            const s_base = dt * 256 + lane;
            var dot: f32 = 0.0;
            inline for (0..8) |j| {
                dot = @mulAdd(f32, qv[j], smem_mqa_k[s_base + @as(u32, @intCast(j)) * 32], dot);
            }
            const score = prim.warpSum(dot);
            const new_max = @max(m_max, score);
            const alpha = prim.fastExp(m_max - new_max);
            const p = prim.fastExp(score - new_max);
            inline for (0..8) |j| {
                acc[j] = @mulAdd(f32, acc[j], alpha, p * smem_mqa_v[s_base + @as(u32, @intCast(j)) * 32]);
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
    const acc = ops.imma_gemm.gemmMxfp4Imma(
        .{ .k_cols = 768, .bn = imma_bn, .stride_u32 = imma_stride_u32, .indirect_rows = true },
        &smem_imma_sa,
        &smem_imma_sb,
        &smem_imma_xs,
        &smem_imma_ws,
        &smem_imma_toks,
        base + slab_w1_q_off,
        base + slab_w1_s_off,
        x_q8,
        x_sc,
        cta_n,
        0,
        t_cnt,
        tid,
    );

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
    const acc = ops.imma_gemm.gemmMxfp4Imma(
        .{ .k_cols = 4096, .bn = imma_bn, .stride_u32 = imma_stride_u32, .indirect_rows = false },
        &smem_imma_sa,
        &smem_imma_sb,
        &smem_imma_xs,
        &smem_imma_ws,
        &smem_imma_toks,
        base + slab_w2_q_off,
        base + slab_w2_s_off,
        h1_q8,
        h1_sc,
        cta_n,
        local_s0,
        t_cnt,
        tid,
    );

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

const mqa_q4_row_bytes: usize = ops.kv_compact.q4_row_bytes;
const sealkv_flash_splits: u32 = 16; // 16 splits x 16 heads = 256 warp CTAs across 82 SMs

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
    const lane = @workItemId(0);
    const cur_pos = pos0 + tok;

    const src = (if (is_v == 0) k_in else v_in) + @as(usize, tok) * 256;
    const dst_base = (if (is_v == 0) k_cache else v_cache) + @as(usize, cur_pos) * mqa_q4_row_bytes;
    const sink_dst: ?[*]f32 = if (cur_pos < sink_tokens)
        (if (is_v == 0) sink_k else sink_v) + @as(usize, cur_pos) * 256
    else
        null;
    ops.kv_compact.writeSealKvHeadWarp(ops.kv_compact.sealkv_seed, src, dst_base, sink_dst, lane);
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
    const lane = @workItemId(0);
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
    ops.kv_compact.rht256Warp(ops.kv_compact.sealkv_seed, &qv, lane);
    var q_sum: f32 = 0.0;
    inline for (0..8) |i| q_sum += qv[i];

    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: [8]f32 = @splat(0.0);

    var step: u32 = 0;
    while (step < total_steps) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
        ops.kv_compact.sealkvAttnStepWarp(&qv, q_sum, t, lane, k_cache, v_cache, sink_k, sink_v, sink_tokens, &m_max, &l_sum, &acc);
    }

    const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    inline for (0..8) |i| acc[i] *= inv_l;
    ops.kv_compact.invRht256Warp(ops.kv_compact.sealkv_seed, &acc, lane);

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
    const lane = @workItemId(0);
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const rng = ops.kv_compact.splitRange(total_steps, split, sealkv_flash_splits);
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

    const q_ptr = q_in + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + @as(usize, lane) * 8;
    const q0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    const q1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr + 4))).*;
    var qv: [8]f32 = .{
        q0[0] * 0.0625, q0[1] * 0.0625, q0[2] * 0.0625, q0[3] * 0.0625,
        q1[0] * 0.0625, q1[1] * 0.0625, q1[2] * 0.0625, q1[3] * 0.0625,
    };
    ops.kv_compact.rht256Warp(ops.kv_compact.sealkv_seed, &qv, lane);
    var q_sum: f32 = 0.0;
    inline for (0..8) |i| q_sum += qv[i];

    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: [8]f32 = @splat(0.0);

    var step: u32 = rng.start;
    while (step < rng.end) : (step += 1) {
        const t = if (is_sparse) sel_row[step] else step;
        ops.kv_compact.sealkvAttnStepWarp(&qv, q_sum, t, lane, k_cache, v_cache, sink_k, sink_v, sink_tokens, &m_max, &l_sum, &acc);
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
    const lane = @workItemId(0);
    const base_slot = (@as(usize, tok) * 16 + @as(usize, h)) * sealkv_flash_splits;
    const total_o = ops.kv_compact.sealkvReduceWarp(sealkv_flash_splits, ops.kv_compact.sealkv_seed, part_o, part_m, part_l, base_slot, lane);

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

// ---- 14. Batched SealKV / Q8_0 MQA Prefill + IMMA.16832 DSA Scorer + GPU Top-K64 (#134) ----

/// High-throughput 8-Q-head × 8-KV-token tiled causal NoPE MQA prefill kernel for
/// compact `Q8_0` KV cache (`272 B/vec`): cuts KV HBM reads & dequant work by `8x`
/// across both dense (`cur_pos < 2048`) and sparse DSA top-2048 (`cur_pos >= 2048`)!
/// Grid: `(2, R, 1)`, Block: `(256, 1, 1)` (`8` warps = `8` Q heads/CTA).
export fn mqaAttnQ8PrefillKernel(
    q_in: [*]const f32, // [R * 16 * 256]
    k_cache: [*]const u8, // [max_ctx * 272]
    v_cache: [*]const u8, // [max_ctx * 272]
    sel_pos: [*]const u32, // [R * 2048]
    out: [*]f32, // [R * 16 * 256]
    pos0: u32,
    use_sparse: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h_grp = @workGroupId(0); // 0 or 1 (8 Q heads per CTA)
    const tok = @workGroupId(1);
    const tid = @workItemId(0); // 0..255
    const warp = tid >> 5; // 0..7
    const lane = tid & 31; // 0..31
    const h = h_grp * 8 + warp;
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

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

    const load_dt: u32 = warp;
    const blk_idx: u32 = lane >> 2;
    var step_base: u32 = 0;
    while (step_base < total_steps) : (step_base += 8) {
        const tile_len: u32 = @as(u32, @min(@as(u32, 8), total_steps - step_base));
        if (load_dt < tile_len) {
            const t_abs = if (is_sparse) sel_row[step_base + load_dt] else (step_base + load_dt);
            const row_off = @as(usize, t_abs) * mqa_q8_row_bytes;
            const kr = k_cache + row_off;
            const vr = v_cache + row_off;
            const ks_ptr: [*]const u16 = @ptrCast(@alignCast(kr + 256));
            const vs_ptr: [*]const u16 = @ptrCast(@alignCast(vr + 256));
            const k_sc = prim.f16ToF32(ks_ptr[blk_idx]);
            const v_sc = prim.f16ToF32(vs_ptr[blk_idx]);
            const k_w: [2]u32 = @as(*align(8) const @Vector(2, u32), @ptrCast(@alignCast(kr + d0))).*;
            const v_w: [2]u32 = @as(*align(8) const @Vector(2, u32), @ptrCast(@alignCast(vr + d0))).*;
            const s_base = load_dt * 256 + lane;
            inline for (0..2) |wi| {
                const kw = k_w[wi];
                const vw = v_w[wi];
                inline for (0..4) |bi| {
                    const sh: u5 = @intCast(bi * 8);
                    const kb: i8 = @bitCast(@as(u8, @truncate(kw >> sh)));
                    const vb: i8 = @bitCast(@as(u8, @truncate(vw >> sh)));
                    const j_off = @as(u32, @intCast(wi * 4 + bi)) * 32;
                    smem_mqa_k[s_base + j_off] = @as(f32, @floatFromInt(kb)) * k_sc;
                    smem_mqa_v[s_base + j_off] = @as(f32, @floatFromInt(vb)) * v_sc;
                }
            }
        }
        prim.barSync();

        var dt: u32 = 0;
        while (dt < tile_len) : (dt += 1) {
            const s_base = dt * 256 + lane;
            var dot: f32 = 0.0;
            inline for (0..8) |j| {
                dot = @mulAdd(f32, qv[j], smem_mqa_k[s_base + @as(u32, @intCast(j)) * 32], dot);
            }
            const score = prim.warpSum(dot);
            const new_max = @max(m_max, score);
            const alpha = prim.fastExp(m_max - new_max);
            const p = prim.fastExp(score - new_max);
            inline for (0..8) |j| {
                acc[j] = @mulAdd(f32, acc[j], alpha, p * smem_mqa_v[s_base + @as(u32, @intCast(j)) * 32]);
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

/// High-throughput 8-Q-head × 8-KV-token tiled causal NoPE MQA prefill kernel for
/// `SealKV` (`RHT256 + Q4_1 + Sink16`, `160 B/vec`): cuts KV HBM reads AND nibble
/// unpacking by `8x` across both dense (`cur_pos < 2048`) and sparse DSA (`cur_pos >= 2048`)!
/// Each warp rotates its Q head once on entry and unrotates O once on exit.
/// Grid: `(2, R, 1)`, Block: `(256, 1, 1)` (`8` warps = `8` Q heads/CTA).
export fn mqaAttnQ4PrefillKernel(
    q_in: [*]const f32, // [R * 16 * 256]
    k_cache: [*]const u8, // [max_ctx * 160]
    v_cache: [*]const u8, // [max_ctx * 160]
    sink_k: [*]const f32, // [16 * 256] rotated F32
    sink_v: [*]const f32, // [16 * 256] rotated F32
    sel_pos: [*]const u32, // [R * 2048]
    out: [*]f32, // [R * 16 * 256]
    pos0: u32,
    use_sparse: u32,
    sink_tokens: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h_grp = @workGroupId(0); // 0 or 1 (8 Q heads per CTA)
    const tok = @workGroupId(1);
    const tid = @workItemId(0); // 0..255
    const warp = tid >> 5; // 0..7
    const lane = tid & 31; // 0..31
    const h = h_grp * 8 + warp;
    const cur_pos = pos0 + tok;
    const n_vis = cur_pos + 1;
    const is_sparse = (use_sparse != 0) and (n_vis > dsa_topk);
    const total_steps: u32 = if (is_sparse) dsa_topk else n_vis;
    const sel_row = sel_pos + @as(usize, tok) * dsa_topk;

    const d0: u32 = lane * 8;
    const q_ptr = q_in + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + d0;
    const q0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    const q1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr + 4))).*;
    var qv: [8]f32 = .{
        q0[0] * 0.0625, q0[1] * 0.0625, q0[2] * 0.0625, q0[3] * 0.0625,
        q1[0] * 0.0625, q1[1] * 0.0625, q1[2] * 0.0625, q1[3] * 0.0625,
    };
    ops.kv_compact.rht256Warp(ops.kv_compact.sealkv_seed, &qv, lane);

    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var acc: [8]f32 = @splat(0.0);

    const load_dt: u32 = warp;
    const sub_idx: u32 = lane >> 2;
    var step_base: u32 = 0;
    while (step_base < total_steps) : (step_base += 8) {
        const tile_len: u32 = @as(u32, @min(@as(u32, 8), total_steps - step_base));
        if (load_dt < tile_len) {
            const t_abs = if (is_sparse) sel_row[step_base + load_dt] else (step_base + load_dt);
            const s_base = load_dt * 256 + lane;
            if (t_abs < sink_tokens) {
                const sk_ptr = sink_k + @as(usize, t_abs) * 256 + d0;
                const sv_ptr = sink_v + @as(usize, t_abs) * 256 + d0;
                const sk0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sk_ptr))).*;
                const sk1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sk_ptr + 4))).*;
                const sv0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sv_ptr))).*;
                const sv1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sv_ptr + 4))).*;
                inline for (0..4) |j| {
                    smem_mqa_k[s_base + @as(u32, @intCast(j)) * 32] = sk0[j];
                    smem_mqa_k[s_base + @as(u32, @intCast(4 + j)) * 32] = sk1[j];
                    smem_mqa_v[s_base + @as(u32, @intCast(j)) * 32] = sv0[j];
                    smem_mqa_v[s_base + @as(u32, @intCast(4 + j)) * 32] = sv1[j];
                }
            } else {
                const row_off = @as(usize, t_abs) * mqa_q4_row_bytes;
                const kr = k_cache + row_off;
                const vr = v_cache + row_off;
                const kw = (@as([*]align(4) const u32, @ptrCast(@alignCast(kr))))[lane];
                const kp = (@as([*]align(4) const u32, @ptrCast(@alignCast(kr + ops.kv_compact.q4_params_off))))[sub_idx];
                const k_sc = prim.f16ToF32(@truncate(kp));
                const k_mn = prim.f16ToF32(@truncate(kp >> 16));
                const vw = (@as([*]align(4) const u32, @ptrCast(@alignCast(vr))))[lane];
                const vp = (@as([*]align(4) const u32, @ptrCast(@alignCast(vr + ops.kv_compact.q4_params_off))))[sub_idx];
                const v_sc = prim.f16ToF32(@truncate(vp));
                const v_mn = prim.f16ToF32(@truncate(vp >> 16));
                inline for (0..8) |i| {
                    const kn: f32 = @floatFromInt((kw >> @as(u5, @intCast(i * 4))) & 0xF);
                    const vn: f32 = @floatFromInt((vw >> @as(u5, @intCast(i * 4))) & 0xF);
                    smem_mqa_k[s_base + @as(u32, @intCast(i)) * 32] = @mulAdd(f32, kn, k_sc, k_mn);
                    smem_mqa_v[s_base + @as(u32, @intCast(i)) * 32] = @mulAdd(f32, vn, v_sc, v_mn);
                }
            }
        }
        prim.barSync();

        var dt: u32 = 0;
        while (dt < tile_len) : (dt += 1) {
            const s_base = dt * 256 + lane;
            var dot: f32 = 0.0;
            inline for (0..8) |j| {
                dot = @mulAdd(f32, qv[j], smem_mqa_k[s_base + @as(u32, @intCast(j)) * 32], dot);
            }
            const score = prim.warpSum(dot);
            const new_max = @max(m_max, score);
            const alpha = prim.fastExp(m_max - new_max);
            const p = prim.fastExp(score - new_max);
            inline for (0..8) |j| {
                acc[j] = @mulAdd(f32, acc[j], alpha, p * smem_mqa_v[s_base + @as(u32, @intCast(j)) * 32]);
            }
            l_sum = @mulAdd(f32, l_sum, alpha, p);
            m_max = new_max;
        }
        prim.barSync();
    }

    const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    inline for (0..8) |j| acc[j] *= inv_l;
    ops.kv_compact.invRht256Warp(ops.kv_compact.sealkv_seed, &acc, lane);

    const out_ptr = out + (@as(usize, tok) * 16 + @as(usize, h)) * 256 + d0;
    var o0: [4]f32 = undefined;
    var o1: [4]f32 = undefined;
    inline for (0..4) |j| {
        o0[j] = prim.bf16ToF32(prim.f32ToBf16(acc[j]));
        o1[j] = prim.bf16ToF32(prim.f32ToBf16(acc[4 + j]));
    }
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr))).* = o0;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr + 4))).* = o1;
}

const dsa_imma_stride: u32 = 36; // 32 u32 (128 B) + 4 u32 pad -> 0 bank conflicts on IMMA loads
var smem_dsa_sk: [64 * dsa_imma_stride]u32 addrspace(.shared) = undefined;
var smem_dsa_sq: [64 * dsa_imma_stride]u32 addrspace(.shared) = undefined;
var smem_dsa_ksc: [64]f32 addrspace(.shared) = undefined;
var smem_dsa_sw: [64 * 4]f32 addrspace(.shared) = undefined;

/// `BM = 64, BN = 64, K = 128` `IMMA.16832` INT8 Tensor Core batched DSA Lightning
/// Indexer scorer: reads each 64-key `K_cache` tile ONCE across `64` query tokens × `4`
/// heads (`16x` fewer HBM reads than `sub = 4`!), computes bit-exact `i32` dot products
/// + ReLU + `w_eff` sum + `k_sc` scaling + causal masking!
/// Grid: `(ceil((pos0 + n_tok) / 64), ceil(n_tok / 64), 1)`, Block: `(128, 1, 1)`.
export fn dsaScoreImma64Kernel(
    q_q8: [*]const u32, // [n_tok * 4 * 32]
    w_eff: [*]const f32, // [n_tok * 4]
    k_cache_q8: [*]const u32, // [max_ctx * 32]
    k_cache_sc: [*]const f32, // [max_ctx]
    scores_out: [*]f32, // [n_tok * score_stride]
    pos0: u32,
    n_tok: u32,
    score_stride: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const cta_n: u32 = @workGroupId(0) * 64;
    const cta_m: u32 = @workGroupId(1) * 64;
    const n_keys: u32 = pos0 + n_tok;
    if (cta_m >= n_tok) return;
    const max_tok_in_cta: u32 = @as(u32, @min(cta_m + 64, n_tok));
    // CTA-uniform causal early-exit: skip strictly future key tiles!
    if (cta_n > pos0 + max_tok_in_cta - 1) return;

    const tid: u32 = @workItemId(0);
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * 32;
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4 = @Vector(4, u32);
    const k_v4: [*]const V4 = @ptrCast(@alignCast(k_cache_q8));
    const q_v4: [*]const V4 = @ptrCast(@alignCast(q_q8));
    const row_p: u32 = tid >> 3; // 0..15
    const c4: u32 = tid & 7; // 0..7 (8 x 16B = 128B per row)

    // 1. Load 64 keys x 128B ONCE into SMEM (reused across all 4 heads & 64 tokens!)
    inline for (0..4) |p| {
        const kr: u32 = @as(u32, @intCast(p)) * 16 + row_p;
        const gk: u32 = cta_n + kr;
        const vk: V4 = if (gk < n_keys) k_v4[@as(usize, gk) * 8 + c4] else @splat(0);
        const dst = kr * dsa_imma_stride + c4 * 4;
        smem_dsa_sk[dst + 0] = vk[0];
        smem_dsa_sk[dst + 1] = vk[1];
        smem_dsa_sk[dst + 2] = vk[2];
        smem_dsa_sk[dst + 3] = vk[3];
    }
    if (tid < 64) {
        const gk: u32 = cta_n + tid;
        smem_dsa_ksc[tid] = if (gk < n_keys) k_cache_sc[gk] else 0.0;
    }
    inline for (0..2) |p| {
        const wi: u32 = @as(u32, @intCast(p)) * 128 + tid;
        const gt: u32 = cta_m + (wi >> 2);
        smem_dsa_sw[wi] = if (gt < n_tok) w_eff[@as(usize, gt) * 4 + (wi & 3)] else 0.0;
    }

    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    // 2. Accumulate ReLU-weighted exact i32 IMMA dot products across all 4 heads
    var h: u32 = 0;
    while (h < 4) : (h += 1) {
        inline for (0..4) |p| {
            const qr: u32 = @as(u32, @intCast(p)) * 16 + row_p;
            const gt: u32 = cta_m + qr;
            const vq: V4 = if (gt < n_tok)
                q_v4[(@as(usize, gt) * 4 + @as(usize, h)) * 8 + c4]
            else
                @splat(0);
            const dst = qr * dsa_imma_stride + c4 * 4;
            smem_dsa_sq[dst + 0] = vq[0];
            smem_dsa_sq[dst + 1] = vq[1];
            smem_dsa_sq[dst + 2] = vq[2];
            smem_dsa_sq[dst + 3] = vq[3];
        }
        prim.barSync();

        inline for (0..4) |ni| {
            const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
            inline for (0..2) |mi| {
                const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                const r1 = r0 + 8;
                var d = ops.imma_gemm.ImmaOut{ .d0 = 0, .d1 = 0, .d2 = 0, .d3 = 0 };
                inline for (0..4) |ks| {
                    const col0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
                    const col1: u32 = col0 + 4;
                    ops.imma_gemm.imma16832Acc(
                        &d,
                        smem_dsa_sq[r0 * dsa_imma_stride + col0],
                        smem_dsa_sq[r1 * dsa_imma_stride + col0],
                        smem_dsa_sq[r0 * dsa_imma_stride + col1],
                        smem_dsa_sq[r1 * dsa_imma_stride + col1],
                        smem_dsa_sk[n0 * dsa_imma_stride + col0],
                        smem_dsa_sk[n0 * dsa_imma_stride + col1],
                    );
                }
                const w0 = smem_dsa_sw[r0 * 4 + h];
                const w1 = smem_dsa_sw[r1 * 4 + h];
                if (d.d0 > 0) acc[mi][ni][0] = @mulAdd(f32, @floatFromInt(d.d0), w0, acc[mi][ni][0]);
                if (d.d1 > 0) acc[mi][ni][1] = @mulAdd(f32, @floatFromInt(d.d1), w0, acc[mi][ni][1]);
                if (d.d2 > 0) acc[mi][ni][2] = @mulAdd(f32, @floatFromInt(d.d2), w1, acc[mi][ni][2]);
                if (d.d3 > 0) acc[mi][ni][3] = @mulAdd(f32, @floatFromInt(d.d3), w1, acc[mi][ni][3]);
            }
        }
        prim.barSync();
    }

    // 3. Apply key scale `k_sc` and causal mask, write `[n_tok, score_stride]`
    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const lc0 = warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c0 = cta_n + lc0;
            const c1 = c0 + 1;
            const ks0 = smem_dsa_ksc[lc0];
            const ks1 = smem_dsa_ksc[lc0 + 1];
            if (r0 < n_tok) {
                const cur_pos = pos0 + r0;
                const row_off = @as(usize, r0) * @as(usize, score_stride);
                if (c0 < n_keys) scores_out[row_off + c0] = if (c0 <= cur_pos) acc[mi][ni][0] * ks0 else -1e30;
                if (c1 < n_keys) scores_out[row_off + c1] = if (c1 <= cur_pos) acc[mi][ni][1] * ks1 else -1e30;
            }
            if (r1 < n_tok) {
                const cur_pos = pos0 + r1;
                const row_off = @as(usize, r1) * @as(usize, score_stride);
                if (c0 < n_keys) scores_out[row_off + c0] = if (c0 <= cur_pos) acc[mi][ni][2] * ks0 else -1e30;
                if (c1 < n_keys) scores_out[row_off + c1] = if (c1 <= cur_pos) acc[mi][ni][3] * ks1 else -1e30;
            }
        }
    }
}

inline fn dsaWarpSumU32(val: u32) u32 {
    var s = val;
    s += @as(u32, @bitCast(prim.shflBflyI32(@bitCast(s), 16)));
    s += @as(u32, @bitCast(prim.shflBflyI32(@bitCast(s), 8)));
    s += @as(u32, @bitCast(prim.shflBflyI32(@bitCast(s), 4)));
    s += @as(u32, @bitCast(prim.shflBflyI32(@bitCast(s), 2)));
    s += @as(u32, @bitCast(prim.shflBflyI32(@bitCast(s), 1)));
    return s;
}

inline fn dsaWarpBallot(pred: bool) u32 {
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

inline fn dsaFindHistThresh(comptime n_bins: u32, init_acc: u32, tid: u32) struct { bin: u32, acc: u32, cnt: u32 } {
    const lane = tid & 31;
    const warp = tid >> 5;
    const bins_per_warp: u32 = n_bins / 8;
    const bins_per_lane: u32 = bins_per_warp / 32;
    const base = warp * bins_per_warp + lane * bins_per_lane;
    var s: u32 = 0;
    inline for (0..bins_per_lane) |j| s += smem_dsa_fin_hist[base + @as(u32, @intCast(j))];
    s = dsaWarpSumU32(s);
    if (lane == 0) smem_dsa_warp_cnt[warp] = s;
    prim.barSync();

    if (tid == 0) {
        var acc = init_acc;
        var w: u32 = 7;
        while (true) {
            const ws = smem_dsa_warp_cnt[w];
            if (acc + ws >= dsa_topk or w == 0) {
                var b: u32 = (w + 1) * bins_per_warp - 1;
                const b_lo: u32 = w * bins_per_warp;
                while (true) {
                    const c = smem_dsa_fin_hist[b];
                    if (acc + c >= dsa_topk or b == b_lo) {
                        smem_dsa_fin_meta[0] = b;
                        smem_dsa_fin_meta[1] = acc;
                        smem_dsa_fin_meta[2] = c;
                        break;
                    }
                    acc += c;
                    b -= 1;
                }
                break;
            }
            acc += ws;
            w -= 1;
        }
    }
    prim.barSync();
    return .{ .bin = smem_dsa_fin_meta[0], .acc = smem_dsa_fin_meta[1], .cnt = smem_dsa_fin_meta[2] };
}

/// Single-CTA-per-token exact in-SMEM IEEE-754 Radix Top-2048 + Bitonic ascending sort
/// for batched DSA prefill (`cur_s >= 16`): replaces `64x` multi-CTA global-atomic
/// histogram/filter passes with `1` launch and **zero** global `hist`/`meta`/`cands` buffers!
/// Bit-for-bit identical output to `dsaTopkHist + Filter + Finalize`.
/// Grid: `(cur_s, 1, 1)`, Block: `(256, 1, 1)`.
export fn dsaTopkSingleCtaKernel(
    scores_all: [*]const f32, // [cur_s * score_stride]
    sel_pos_all: [*]u32, // [cur_s * 2048]
    pos0: u32,
    score_stride: u32,
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const lane = tid & 31;
    const warp = tid >> 5;
    const n_vis = pos0 + tok + 1;
    const sel_row = sel_pos_all + @as(usize, tok) * dsa_topk;

    if (n_vis <= dsa_topk) {
        var i = tid;
        while (i < n_vis) : (i += 256) sel_row[i] = i;
        return;
    }

    const scores = scores_all + @as(usize, tok) * @as(usize, score_stride);
    const n_quads = n_vis >> 2;

    // Pass 1: top 11-bit MSB histogram [31:21]
    var bi = tid;
    while (bi < 2048) : (bi += 256) smem_dsa_fin_hist[bi] = 0;
    if (tid == 0) smem_dsa_fin_meta[7] = 0; // write_idx
    prim.barSync();

    var zero_cnt: u32 = 0;
    var q = tid;
    while (q < n_quads) : (q += 256) {
        const v4 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(scores + @as(usize, q) * 4))).*;
        inline for (0..4) |j| {
            if (v4[j] == 0.0) {
                zero_cnt += 1;
            } else {
                const k = ops.sparse_topk.floatOrderKey(v4[j]);
                _ = @atomicRmw(u32, &smem_dsa_fin_hist[k >> 21], .Add, 1, .monotonic);
            }
        }
    }
    if (tid < (n_vis & 3)) {
        const v = scores[(n_quads << 2) + tid];
        if (v == 0.0) {
            zero_cnt += 1;
        } else {
            const k = ops.sparse_topk.floatOrderKey(v);
            _ = @atomicRmw(u32, &smem_dsa_fin_hist[k >> 21], .Add, 1, .monotonic);
        }
    }
    zero_cnt = dsaWarpSumU32(zero_cnt);
    if (lane == 0 and zero_cnt > 0) _ = @atomicRmw(u32, &smem_dsa_fin_hist[1024], .Add, zero_cnt, .monotonic);
    prim.barSync();

    const r0 = dsaFindHistThresh(2048, 0, tid);
    const thresh_b0 = r0.bin;
    const gt0 = r0.acc;

    // Pass 2: emit `b0 > thresh_b0`, build middle 11-bit histogram [20:10] within `b0 == thresh_b0`
    bi = tid;
    while (bi < 2048) : (bi += 256) smem_dsa_fin_hist[bi] = 0;
    prim.barSync();

    zero_cnt = 0;
    q = tid;
    while (q < n_quads) : (q += 256) {
        const v4 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(scores + @as(usize, q) * 4))).*;
        const p_base = q << 2;
        inline for (0..4) |j| {
            const v = v4[j];
            if (thresh_b0 > 1024 and v == 0.0) {
                // strictly below threshold
            } else if (thresh_b0 == 1024 and v == 0.0) {
                zero_cnt += 1;
            } else {
                const k = ops.sparse_topk.floatOrderKey(v);
                const b0 = k >> 21;
                if (b0 > thresh_b0) {
                    const slot = @atomicRmw(u32, &smem_dsa_fin_meta[7], .Add, 1, .monotonic);
                    if (slot < dsa_topk) smem_dsa_top_ids[slot] = p_base + @as(u32, @intCast(j));
                } else if (b0 == thresh_b0) {
                    _ = @atomicRmw(u32, &smem_dsa_fin_hist[(k >> 10) & 0x7FF], .Add, 1, .monotonic);
                }
            }
        }
    }
    if (tid < (n_vis & 3)) {
        const p = (n_quads << 2) + tid;
        const v = scores[p];
        if (thresh_b0 == 1024 and v == 0.0) {
            zero_cnt += 1;
        } else if (!(thresh_b0 > 1024 and v == 0.0)) {
            const k = ops.sparse_topk.floatOrderKey(v);
            const b0 = k >> 21;
            if (b0 > thresh_b0) {
                const slot = @atomicRmw(u32, &smem_dsa_fin_meta[7], .Add, 1, .monotonic);
                if (slot < dsa_topk) smem_dsa_top_ids[slot] = p;
            } else if (b0 == thresh_b0) {
                _ = @atomicRmw(u32, &smem_dsa_fin_hist[(k >> 10) & 0x7FF], .Add, 1, .monotonic);
            }
        }
    }
    zero_cnt = dsaWarpSumU32(zero_cnt);
    if (lane == 0 and zero_cnt > 0) _ = @atomicRmw(u32, &smem_dsa_fin_hist[0], .Add, zero_cnt, .monotonic);
    prim.barSync();

    const r1 = dsaFindHistThresh(2048, gt0, tid);
    const thresh_b1 = r1.bin;
    const gt1 = r1.acc;
    const hi22 = (thresh_b0 << 11) | thresh_b1;
    const is_zero_hi22 = (hi22 == (@as(u32, 1024) << 11));

    // Pass 3: emit `(b0 == thresh_b0 && b1 > thresh_b1)`, build low 10-bit histogram [9:0] within `hi22`
    bi = tid;
    while (bi < 1024) : (bi += 256) smem_dsa_fin_hist[bi] = 0;
    prim.barSync();

    zero_cnt = 0;
    q = tid;
    while (q < n_quads) : (q += 256) {
        const v4 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(scores + @as(usize, q) * 4))).*;
        const p_base = q << 2;
        inline for (0..4) |j| {
            const v = v4[j];
            if (thresh_b0 > 1024 and v == 0.0) {
                // skip
            } else if (is_zero_hi22 and v == 0.0) {
                zero_cnt += 1;
            } else {
                const k = ops.sparse_topk.floatOrderKey(v);
                if ((k >> 21) == thresh_b0) {
                    const b1 = (k >> 10) & 0x7FF;
                    if (b1 > thresh_b1) {
                        const slot = @atomicRmw(u32, &smem_dsa_fin_meta[7], .Add, 1, .monotonic);
                        if (slot < dsa_topk) smem_dsa_top_ids[slot] = p_base + @as(u32, @intCast(j));
                    } else if (b1 == thresh_b1) {
                        _ = @atomicRmw(u32, &smem_dsa_fin_hist[k & 0x3FF], .Add, 1, .monotonic);
                    }
                }
            }
        }
    }
    if (tid < (n_vis & 3)) {
        const p = (n_quads << 2) + tid;
        const v = scores[p];
        if (is_zero_hi22 and v == 0.0) {
            zero_cnt += 1;
        } else if (!(thresh_b0 > 1024 and v == 0.0)) {
            const k = ops.sparse_topk.floatOrderKey(v);
            if ((k >> 21) == thresh_b0) {
                const b1 = (k >> 10) & 0x7FF;
                if (b1 > thresh_b1) {
                    const slot = @atomicRmw(u32, &smem_dsa_fin_meta[7], .Add, 1, .monotonic);
                    if (slot < dsa_topk) smem_dsa_top_ids[slot] = p;
                } else if (b1 == thresh_b1) {
                    _ = @atomicRmw(u32, &smem_dsa_fin_hist[k & 0x3FF], .Add, 1, .monotonic);
                }
            }
        }
    }
    zero_cnt = dsaWarpSumU32(zero_cnt);
    if (lane == 0 and zero_cnt > 0) _ = @atomicRmw(u32, &smem_dsa_fin_hist[0], .Add, zero_cnt, .monotonic);
    prim.barSync();

    const r2 = dsaFindHistThresh(1024, gt1, tid);
    const thresh_key = (hi22 << 10) | r2.bin;
    const need_eq: u32 = if (r2.acc < dsa_topk) dsa_topk - r2.acc else 0;
    const take_all_eq = (r2.cnt <= need_eq);

    // Pass 4: emit remaining strictly > `thresh_key` (plus == `thresh_key` if no partial tie)
    q = tid;
    while (q < n_quads) : (q += 256) {
        const v4 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(scores + @as(usize, q) * 4))).*;
        const p_base = q << 2;
        inline for (0..4) |j| {
            const v = v4[j];
            if (!(thresh_b0 > 1024 and v == 0.0)) {
                const k = ops.sparse_topk.floatOrderKey(v);
                if ((k >> 10) == hi22) {
                    if (k > thresh_key or (take_all_eq and k == thresh_key)) {
                        const slot = @atomicRmw(u32, &smem_dsa_fin_meta[7], .Add, 1, .monotonic);
                        if (slot < dsa_topk) smem_dsa_top_ids[slot] = p_base + @as(u32, @intCast(j));
                    }
                }
            }
        }
    }
    if (tid < (n_vis & 3)) {
        const p = (n_quads << 2) + tid;
        const v = scores[p];
        if (!(thresh_b0 > 1024 and v == 0.0)) {
            const k = ops.sparse_topk.floatOrderKey(v);
            if ((k >> 10) == hi22) {
                if (k > thresh_key or (take_all_eq and k == thresh_key)) {
                    const slot = @atomicRmw(u32, &smem_dsa_fin_meta[7], .Add, 1, .monotonic);
                    if (slot < dsa_topk) smem_dsa_top_ids[slot] = p;
                }
            }
        }
    }
    prim.barSync();

    // Deterministic smallest-position tie-break if partial tie at exact rank-2048 cutoff
    if (!take_all_eq and need_eq > 0) {
        var rem: u32 = need_eq;
        var base: u32 = 0;
        while (base < n_vis and rem > 0) : (base += 256) {
            const p = base + tid;
            const hit = (p < n_vis) and (ops.sparse_topk.floatOrderKey(scores[p]) == thresh_key);
            const mask = dsaWarpBallot(hit);
            const w_cnt: u32 = @popCount(mask);
            if (lane == 0) smem_dsa_warp_cnt[warp] = w_cnt;
            prim.barSync();

            var w_off: u32 = 0;
            var w_tot: u32 = 0;
            inline for (0..8) |w| {
                const c = smem_dsa_warp_cnt[w];
                if (w < warp) w_off += c;
                w_tot += c;
            }
            if (hit) {
                const low_mask = (@as(u32, 1) << @as(u5, @intCast(lane))) - 1;
                const rank = w_off + @popCount(mask & low_mask);
                if (rank < rem) {
                    const dst = smem_dsa_fin_meta[7] + rank;
                    if (dst < dsa_topk) smem_dsa_top_ids[dst] = p;
                }
            }
            const taken = @min(w_tot, rem);
            prim.barSync();
            if (tid == 0) smem_dsa_fin_meta[7] += taken;
            rem -= taken;
            prim.barSync();
        }
    }

    // Parallel Bitonic ascending sort + coalesced write of `sel_pos[0..2048]`
    ops.sparse_topk.bitonicSortAsc(dsa_topk, 256, &smem_dsa_top_ids, tid);
    var oi = tid;
    while (oi < dsa_topk) : (oi += 256) {
        sel_row[oi] = smem_dsa_top_ids[oi];
    }
}

const topk64_sentinel: u32 = 0xffff_ffff;
var smem_rk_hist: [2048]u32 addrspace(.shared) = undefined;
var smem_rk_wsum: [8]u32 addrspace(.shared) = undefined;
var smem_rk_val: [64]f32 addrspace(.shared) = undefined;
var smem_rk_idx: [64]u32 addrspace(.shared) = undefined;
var smem_rk_meta: [8]u32 addrspace(.shared) = undefined;

inline fn topk64IsBetter(va: f32, ia: u32, vb: f32, ib: u32) bool {
    if (ia == topk64_sentinel) return false;
    if (ib == topk64_sentinel) return true;
    return (va > vb) or (va == vb and ia < ib);
}

inline fn topk64FindHistThresh(comptime n_bins: u32, init_acc: u32, tid: u32) struct { bin: u32, acc: u32, cnt: u32 } {
    const lane = tid & 31;
    const warp = tid >> 5;
    const bins_per_warp: u32 = n_bins / 8;
    const bins_per_lane: u32 = bins_per_warp / 32;
    const base = warp * bins_per_warp + lane * bins_per_lane;
    var s: u32 = 0;
    inline for (0..bins_per_lane) |j| s += smem_rk_hist[base + @as(u32, @intCast(j))];
    // Warp sum (u32)
    s += @as(u32, @bitCast(prim.shflBflyI32(@bitCast(s), 16)));
    s += @as(u32, @bitCast(prim.shflBflyI32(@bitCast(s), 8)));
    s += @as(u32, @bitCast(prim.shflBflyI32(@bitCast(s), 4)));
    s += @as(u32, @bitCast(prim.shflBflyI32(@bitCast(s), 2)));
    s += @as(u32, @bitCast(prim.shflBflyI32(@bitCast(s), 1)));
    if (lane == 0) smem_rk_wsum[warp] = s;
    prim.barSync();

    if (tid == 0) {
        var acc = init_acc;
        var w: u32 = 7;
        while (true) {
            const ws = smem_rk_wsum[w];
            if (acc + ws >= 64 or w == 0) {
                var b: u32 = (w + 1) * bins_per_warp - 1;
                const b_lo: u32 = w * bins_per_warp;
                while (true) {
                    const c = smem_rk_hist[b];
                    if (acc + c >= 64 or b == b_lo) {
                        smem_rk_meta[0] = b;
                        smem_rk_meta[1] = acc;
                        smem_rk_meta[2] = c;
                        break;
                    }
                    acc += c;
                    b -= 1;
                }
                break;
            }
            acc += ws;
            w -= 1;
        }
    }
    prim.barSync();
    return .{ .bin = smem_rk_meta[0], .acc = smem_rk_meta[1], .cnt = smem_rk_meta[2] };
}

/// Exact 3-pass in-SMEM IEEE-754 Radix Top-64 selector over `256 × 16 = 4,096`
/// register-resident `(val, id)` elements (`10` barriers total, `0` spills!).
/// Populates `smem_rk_val[0..64]` & `smem_rk_idx[0..64]`; when `sort_desc` is true,
/// finishes with a 64-element parallel Bitonic descending sort (smallest `id` wins ties).
inline fn smemRadixTop64(
    vals: [16]f32,
    ids: [16]u32,
    dead_mask: u32,
    tid: u32,
    comptime sort_desc: bool,
) void {
    // Precompute order-preserving 32-bit radix keys in registers (dead -> 0)
    var keys: [16]u32 = undefined;
    inline for (0..16) |j| {
        keys[j] = if ((dead_mask & (@as(u32, 1) << @as(u5, @intCast(j)))) == 0)
            ops.sparse_topk.floatOrderKey(vals[j])
        else
            0;
    }

    if (tid < 64) {
        smem_rk_val[tid] = -1e30;
        smem_rk_idx[tid] = topk64_sentinel;
    }
    if (tid == 0) smem_rk_meta[5] = 0; // write_cnt

    // Pass 1: top 11 bits [31:21]
    var bi: u32 = tid;
    while (bi < 2048) : (bi += 256) smem_rk_hist[bi] = 0;
    prim.barSync();

    inline for (0..16) |j| {
        if ((dead_mask & (@as(u32, 1) << @as(u5, @intCast(j)))) == 0) {
            _ = @atomicRmw(u32, &smem_rk_hist[keys[j] >> 21], .Add, 1, .monotonic);
        }
    }
    prim.barSync();
    const r0 = topk64FindHistThresh(2048, 0, tid);
    const thresh_b0 = r0.bin;
    const gt0 = r0.acc;

    // Emit strictly > thresh_b0 and build Pass 2 histogram [20:10] within thresh_b0
    bi = tid;
    while (bi < 2048) : (bi += 256) smem_rk_hist[bi] = 0;
    prim.barSync();

    inline for (0..16) |j| {
        if ((dead_mask & (@as(u32, 1) << @as(u5, @intCast(j)))) == 0) {
            const b0 = keys[j] >> 21;
            if (b0 > thresh_b0) {
                const slot = @atomicRmw(u32, &smem_rk_meta[5], .Add, 1, .monotonic);
                if (slot < 64) {
                    smem_rk_val[slot] = vals[j];
                    smem_rk_idx[slot] = ids[j];
                }
            } else if (b0 == thresh_b0) {
                _ = @atomicRmw(u32, &smem_rk_hist[(keys[j] >> 10) & 0x7FF], .Add, 1, .monotonic);
            }
        }
    }
    prim.barSync();
    const r1 = topk64FindHistThresh(2048, gt0, tid);
    const thresh_b1 = r1.bin;
    const gt1 = r1.acc;
    const hi22 = (thresh_b0 << 11) | thresh_b1;

    // Emit (b0 == thresh_b0 && b1 > thresh_b1) and build Pass 3 histogram [9:0] within hi22
    bi = tid;
    while (bi < 1024) : (bi += 256) smem_rk_hist[bi] = 0;
    prim.barSync();

    inline for (0..16) |j| {
        if ((dead_mask & (@as(u32, 1) << @as(u5, @intCast(j)))) == 0) {
            const k = keys[j];
            if ((k >> 21) == thresh_b0) {
                const b1 = (k >> 10) & 0x7FF;
                if (b1 > thresh_b1) {
                    const slot = @atomicRmw(u32, &smem_rk_meta[5], .Add, 1, .monotonic);
                    if (slot < 64) {
                        smem_rk_val[slot] = vals[j];
                        smem_rk_idx[slot] = ids[j];
                    }
                } else if (b1 == thresh_b1) {
                    _ = @atomicRmw(u32, &smem_rk_hist[k & 0x3FF], .Add, 1, .monotonic);
                }
            }
        }
    }
    prim.barSync();
    const r2 = topk64FindHistThresh(1024, gt1, tid);
    const thresh_key = (hi22 << 10) | r2.bin;
    const need_eq: u32 = if (r2.acc < 64) 64 - r2.acc else 0;
    const take_all_eq = (r2.cnt <= need_eq);

    // Emit remaining strictly > thresh_key (plus == thresh_key when no partial tie at cutoff!)
    inline for (0..16) |j| {
        if ((dead_mask & (@as(u32, 1) << @as(u5, @intCast(j)))) == 0) {
            const k = keys[j];
            if ((k >> 10) == hi22) {
                if (k > thresh_key or (take_all_eq and k == thresh_key)) {
                    const slot = @atomicRmw(u32, &smem_rk_meta[5], .Add, 1, .monotonic);
                    if (slot < 64) {
                        smem_rk_val[slot] = vals[j];
                        smem_rk_idx[slot] = ids[j];
                    }
                }
            }
        }
    }
    prim.barSync();

    // Rare partial tie at exact rank-64 cutoff: pick `need_eq` smallest token IDs deterministically!
    if (!take_all_eq and need_eq > 0) {
        const lane = tid & 31;
        const warp = tid >> 5;
        var tie_mask: u32 = 0;
        var tie_val: f32 = -1e30;
        inline for (0..16) |j| {
            if ((dead_mask & (@as(u32, 1) << @as(u5, @intCast(j)))) == 0 and keys[j] == thresh_key) {
                tie_mask |= (@as(u32, 1) << @as(u5, @intCast(j)));
                tie_val = vals[j];
            }
        }
        var t_iter: u32 = 0;
        while (t_iter < need_eq) : (t_iter += 1) {
            var best_id: u32 = topk64_sentinel;
            if (tie_mask != 0) {
                inline for (0..16) |j| {
                    if ((tie_mask & (@as(u32, 1) << @as(u5, @intCast(j)))) != 0) {
                        if (ids[j] < best_id) best_id = ids[j];
                    }
                }
            }
            // Warp min
            comptime var step: u32 = 16;
            inline while (step >= 1) : (step /= 2) {
                const oi: u32 = @bitCast(prim.shflBflyI32(@bitCast(best_id), step));
                if (oi < best_id) best_id = oi;
            }
            if (lane == 0) smem_rk_wsum[warp] = best_id;
            prim.barSync();
            if (tid == 0) {
                var gmin = smem_rk_wsum[0];
                inline for (1..8) |w| {
                    if (smem_rk_wsum[w] < gmin) gmin = smem_rk_wsum[w];
                }
                smem_rk_meta[6] = gmin;
            }
            prim.barSync();
            const win_id = smem_rk_meta[6];
            if (win_id == topk64_sentinel) break;
            if (tie_mask != 0) {
                inline for (0..16) |j| {
                    if ((tie_mask & (@as(u32, 1) << @as(u5, @intCast(j)))) != 0 and ids[j] == win_id) {
                        tie_mask &= ~(@as(u32, 1) << @as(u5, @intCast(j)));
                        const slot = @atomicRmw(u32, &smem_rk_meta[5], .Add, 1, .monotonic);
                        if (slot < 64) {
                            smem_rk_val[slot] = tie_val;
                            smem_rk_idx[slot] = win_id;
                        }
                    }
                }
            }
            prim.barSync();
        }
    }

    // Optional parallel 64-element Bitonic sort descending by val, ascending by idx!
    if (comptime sort_desc) {
        var k_len: u32 = 2;
        while (k_len <= 64) : (k_len <<= 1) {
            var j_step: u32 = k_len >> 1;
            while (j_step > 0) : (j_step >>= 1) {
                if (tid < 32) {
                    const mask = j_step - 1;
                    const i = ((tid & ~mask) << 1) | (tid & mask);
                    const ixj = i | j_step;
                    const va = smem_rk_val[i];
                    const ia = smem_rk_idx[i];
                    const vb = smem_rk_val[ixj];
                    const ib = smem_rk_idx[ixj];
                    const want_b_first = topk64IsBetter(vb, ib, va, ia);
                    const desc_dir = (i & k_len) == 0;
                    if ((desc_dir and want_b_first) or (!desc_dir and !want_b_first and (ia != ib))) {
                        smem_rk_val[i] = vb;
                        smem_rk_idx[i] = ib;
                        smem_rk_val[ixj] = va;
                        smem_rk_idx[ixj] = ia;
                    }
                }
                prim.barSync();
            }
        }
    }
}

/// Stage 1 of 2-stage Radix GPU Top-64 over `W` rows of `logits [W, n_vocab]`
/// (`n_vocab <= 262,144`): each of 64 CTAs holds `4,096` logits (`16` per thread in registers,
/// `0` spills!) and emits its exact top-64 `(val, idx)` candidates in 10 barriers!
/// Grid: `(64, W, 1)`, Block: `(256, 1, 1)`.
export fn topk64Stage1BatchKernel(
    logits: [*]const f32, // [W * n_vocab]
    part_val: [*]f32, // [W * 64 * 64]
    part_idx: [*]u32, // [W * 64 * 64]
    n_vocab: u32,
) callconv(.kernel) void {
    const gid = @workGroupId(0);
    const tok = @workGroupId(1);
    const tid = @workItemId(0);
    const row = logits + @as(usize, tok) * @as(usize, n_vocab);
    const base = gid * 4096 + tid * 4;

    var vals: [16]f32 = @splat(-1e30);
    var ids: [16]u32 = @splat(topk64_sentinel);
    var dead_mask: u32 = 0;

    inline for (0..4) |v| {
        const off = base + @as(u32, @intCast(v)) * 1024;
        if (off + 3 < n_vocab) {
            const vec: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(row + off))).*;
            inline for (0..4) |c| {
                const j = v * 4 + c;
                const x = vec[c];
                vals[j] = x;
                ids[j] = off + @as(u32, @intCast(c));
                if (x != x) dead_mask |= (@as(u32, 1) << @as(u5, @intCast(j)));
            }
        } else {
            inline for (0..4) |c| {
                const j = v * 4 + c;
                const idx = off + @as(u32, @intCast(c));
                if (idx < n_vocab) {
                    const x = row[idx];
                    vals[j] = x;
                    ids[j] = idx;
                    if (x != x) dead_mask |= (@as(u32, 1) << @as(u5, @intCast(j)));
                } else {
                    dead_mask |= (@as(u32, 1) << @as(u5, @intCast(j)));
                }
            }
        }
    }

    smemRadixTop64(vals, ids, dead_mask, tid, false);

    if (tid < 64) {
        const dst_base = (@as(usize, tok) * 64 + @as(usize, gid)) * 64;
        part_val[dst_base + tid] = smem_rk_val[tid];
        part_idx[dst_base + tid] = smem_rk_idx[tid];
    }
}

/// Stage 2 of 2-stage Radix GPU Top-64: reduces `64 × 64 = 4,096` Stage 1 candidates
/// per row into the exact global descending-sorted top-64 `(token_id, logit)` pairs!
/// Grid: `(W, 1, 1)`, Block: `(256, 1, 1)`.
export fn topk64Stage2BatchKernel(
    part_val: [*]const f32, // [W * 4096]
    part_idx: [*]const u32, // [W * 4096]
    out_ids: [*]u32, // [W * 64]
    out_vals: [*]f32, // [W * 64]
) callconv(.kernel) void {
    const tok = @workGroupId(0);
    const tid = @workItemId(0);
    const pv = part_val + @as(usize, tok) * 4096;
    const pi = part_idx + @as(usize, tok) * 4096;

    var vals: [16]f32 = undefined;
    var ids: [16]u32 = undefined;
    var dead_mask: u32 = 0;

    inline for (0..4) |v| {
        const off = @as(u32, @intCast(v)) * 1024 + tid * 4;
        const vv: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(pv + off))).*;
        const vi: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(pi + off))).*;
        inline for (0..4) |c| {
            const j = v * 4 + c;
            vals[j] = vv[c];
            ids[j] = vi[c];
            if (vi[c] == topk64_sentinel) dead_mask |= (@as(u32, 1) << @as(u5, @intCast(j)));
        }
    }

    smemRadixTop64(vals, ids, dead_mask, tid, true);

    if (tid < 64) {
        const dst_base = @as(usize, tok) * 64;
        out_ids[dst_base + tid] = smem_rk_idx[tid];
        out_vals[dst_base + tid] = smem_rk_val[tid];
    }
}

// ---- 18. Native Gauss8D-i8-63 (`g8i8`, 2.0625 bpw) MoE Hot-Expert Kernels --

const g8_slab_bytes: usize = 1_622_016;
const g8_w1_codes_off: usize = 0; // [4096 * 192 B] (64B-aligned rows)
const g8_w1_scales_off: usize = 4096 * 192; // [4096 * 3 * f16]
const g8_w2_codes_off: usize = 4096 * 198; // [768 * 1024 B] (1KiB-aligned rows)
const g8_w2_scales_off: usize = 4096 * 198 + 768 * 1024; // [768 * 16 * f16]

var smem_g8_lut: [256]@Vector(2, u32) addrspace(.shared) = undefined;

/// Fused Block-256 `SealKV` `RHT-256` (`H_256 D / 16`) + `Q8_0` block-32 quantization
/// for `g8i8` MoE inputs (`768 = 3x256` or `4096 = 16x256`).
/// Zero shared memory, zero CTA barriers, 100% coalesced `LDG.E.128` + `STG.E.64`.
/// Grid: `(n_blocks_256, 1, 1)`, Block: `(32, 1, 1)` (1 warp = 1 block of 256 floats).
export fn rht256QuantQ8Kernel(
    src: [*]const f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const blk = @workGroupId(0);
    const lane = @workItemId(0);
    const base = @as(usize, blk) * 256 + @as(usize, lane) * 8;

    const v0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(src + base))).*;
    const v1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(src + base + 4))).*;
    var v: [8]f32 = .{ v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3] };
    ops.kv_compact.rht256Warp(ops.kv_compact.sealkv_seed, &v, lane);

    var amax: f32 = 0.0;
    inline for (0..8) |i| amax = @max(amax, @abs(v[i]));
    amax = @max(amax, prim.shflBflyF32(amax, 1));
    amax = @max(amax, prim.shflBflyF32(amax, 2));
    const sc: f32 = amax * (1.0 / 127.0);
    const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;

    const q0 = ops.elem.pack4i8(
        ops.elem.quantI8(v[0], inv),
        ops.elem.quantI8(v[1], inv),
        ops.elem.quantI8(v[2], inv),
        ops.elem.quantI8(v[3], inv),
    );
    const q1 = ops.elem.pack4i8(
        ops.elem.quantI8(v[4], inv),
        ops.elem.quantI8(v[5], inv),
        ops.elem.quantI8(v[6], inv),
        ops.elem.quantI8(v[7], inv),
    );
    const q_off = @as(usize, blk) * 64 + @as(usize, lane) * 2;
    out_q8[q_off] = q0;
    out_q8[q_off + 1] = q1;
    if ((lane & 3) == 0) {
        out_sc[@as(usize, blk) * 8 + (lane >> 2)] = sc;
    }
}

/// GPU Hot-Expert `g8i8` `w1` (`768 -> 4096`) + `clamped_relu2(16.0)` (`W=1`).
/// 32 lanes/row (`24` active lanes x 32 elems = 768), 8 warps x 4 rows = 32 rows/CTA
/// (`Grid=(128, n_hot)`, 8x fewer `stageLut` + `barSync`s, 4x activation reuse in registers!).
/// Grid: `(128, n_hot, 1)`, Block: `(256, 1, 1)`.
export fn g8i8HotW1Kernel(
    slab_pool: [*]const u8,
    hot_slabs: [*]const u32, // [n_hot]
    x_q8: [*]const u32, // [192] (RHT-256 rotated Q8_0)
    x_sc: [*]const f32, // [24]
    h1_out: [*]f32, // [n_hot * 4096]
) callconv(.kernel) void {
    // Strict IEEE FMUL ordering (`float(s) * (ws * xs)`) guarantees bit-exact W=1 == W=2..4!
    const tid = @workItemId(0);
    smem_g8_lut[tid] = quant.g8i8.codebook_v2[tid];
    prim.barSync();

    const lane = tid & 31;
    const warp = tid >> 5;
    const row0 = @workGroupId(0) * 32 + warp * 4;
    const hi = @workGroupId(1);
    const slab_idx = hot_slabs[hi];
    const base = slab_pool + @as(usize, slab_idx) * g8_slab_bytes;

    var x0: [4]u32 = @splat(0);
    var x1: [4]u32 = @splat(0);
    var xs: f32 = 0.0;
    if (lane < 24) {
        const xp = x_q8 + @as(usize, lane) * 8;
        x0 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xp))).*;
        x1 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xp + 4))).*;
        xs = x_sc[lane];
    }

    var ri: u32 = 0;
    while (ri < 4) : (ri += 1) {
        const row = row0 + ri;
        const w_row = base + g8_w1_codes_off + @as(usize, row) * 192;
        const s_row: [*]align(2) const f16 = @ptrCast(@alignCast(base + g8_w1_scales_off + @as(usize, row) * 6));
        var acc: f32 = 0.0;
        if (lane < 24) {
            const cw: [2]u32 = @as(*align(8) const @Vector(2, u32), @ptrCast(@alignCast(w_row + @as(usize, lane) * 8))).*;
            const d0 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[0]);
            var s: i32 = 0;
            inline for (0..4) |k| s = dp4a(d0[k], x0[k], s);
            const d1 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[1]);
            inline for (0..4) |k| s = dp4a(d1[k], x1[k], s);
            const ws: f32 = @floatCast(s_row[lane >> 3]);
            acc = @as(f32, @floatFromInt(s)) * (ws * xs);
        }
        const total = prim.warpSum(acc);
        if (lane == 0) {
            h1_out[@as(usize, hi) * 4096 + row] = clampedRelu2(total);
        }
    }
}

/// Vectorized `LDG.E.128` inner dot for `nt` (`1..4`) tokens on one `g8i8` `w2` row (`4096` elems).
/// Zero conditional branches inside the `pass`/`half`/`sub`/`dp4a` loop -> 100% coalesced `LDG.E.128`!
inline fn dotG8W2Fixed(
    comptime nt: u32,
    w_row: [*]const u8,
    s_row: [*]align(2) const f16,
    h1_q8: [*]const u32,
    h1_sc: [*]const f32,
    oslots: [nt]u32,
    lane: u32,
) [nt]f32 {
    @setEvalBranchQuota(10_000);
    @setFloatMode(.optimized);
    var acc: [nt]f32 = @splat(0.0);
    var pass: u32 = 0;
    while (pass < 2) : (pass += 1) {
        const cw: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(w_row + @as(usize, pass) * 512 + @as(usize, lane) * 16))).*;
        const blk: u32 = pass * 8 + (lane >> 2);
        const ws: f32 = @floatCast(s_row[blk]);
        inline for (0..2) |half| {
            const q32: u32 = blk * 8 + (lane & 3) * 2 + @as(u32, @intCast(half));
            const xb = @as(usize, q32) * 8;
            const d0 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[half * 2]);
            var s_arr: [nt]i32 = @splat(0);
            inline for (0..nt) |t| {
                const xq = h1_q8 + @as(usize, oslots[t]) * 1024 + xb;
                const x0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xq))).*;
                inline for (0..4) |k| s_arr[t] = dp4a(d0[k], x0[k], s_arr[t]);
            }
            const d1 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[half * 2 + 1]);
            inline for (0..nt) |t| {
                const xq = h1_q8 + @as(usize, oslots[t]) * 1024 + xb;
                const x1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xq + 4))).*;
                inline for (0..4) |k| s_arr[t] = dp4a(d1[k], x1[k], s_arr[t]);
                acc[t] = @mulAdd(f32, @floatFromInt(s_arr[t]), ws * h1_sc[@as(usize, oslots[t]) * 128 + q32], acc[t]);
            }
        }
    }
    var out: [nt]f32 = undefined;
    inline for (0..nt) |t| out[t] = prim.warpSum(acc[t]);
    return out;
}

/// GPU Hot-Expert `g8i8` `w2` (`4096 -> 768`) weighted accumulation (`W=1`).
/// `2 x LDG.E.128` for `w2` + `4 x LDG.E.128` for `h1_q8` (zero scalar loads!).
/// Grid: `(192, 1, 1)`, Block: `(128, 1, 1)` (4 warps = 4 rows/CTA).
export fn g8i8HotW2AccumKernel(
    slab_pool: [*]const u8,
    hot_slabs: [*]const u32, // [n_hot]
    hot_weights: [*]const f32, // [n_hot]
    h1_q8: [*]const u32, // [n_hot * 1024] (RHT-256 rotated Q8_0)
    h1_sc: [*]const f32, // [n_hot * 128]
    routed_acc: [*]f32, // [768]
    n_hot: u32,
    accum_mode: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    quant.g8i8.stageLut(&smem_g8_lut, tid, 128);
    prim.barSync();

    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;

    var total_out: f32 = 0.0;
    var hi: u32 = 0;
    while (hi < n_hot) : (hi += 1) {
        const slab_idx = hot_slabs[hi];
        const base = slab_pool + @as(usize, slab_idx) * g8_slab_bytes;
        const w_row = base + g8_w2_codes_off + @as(usize, row) * 1024;
        const s_row: [*]align(2) const f16 = @ptrCast(@alignCast(base + g8_w2_scales_off + @as(usize, row) * 32));
        const dot = dotG8W2Fixed(1, w_row, s_row, h1_q8, h1_sc, .{hi}, lane)[0];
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

/// Deduplicated GPU Hot-Expert `g8i8` `w1` (`768 -> 4096`) across `W <= 8` tokens.
/// 32 lanes/row (`24` active lanes), 8 warps x 4 rows = 32 rows/CTA (`Grid=(128, n_uniq)`):
/// 8x fewer `stageLut` + `barSync`s, 4x register activation reuse on `cnt == 1`, compact loop!
/// Grid: `(128, n_uniq_hot, 1)`, Block: `(256, 1, 1)`.
export fn g8i8HotW1BatchKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    uniq_counts: [*]const u32,
    uniq_toks: [*]const u32,
    uniq_out_slot: [*]const u32,
    x_q8: [*]const u32, // [W * 192]
    x_sc: [*]const f32, // [W * 24]
    h1_out: [*]f32, // [80 * 4096]
) callconv(.kernel) void {
    // Strict IEEE FMUL ordering (`float(s) * (ws * xs)`) guarantees bit-exact W=1 == cnt==1 == cnt>=2!
    const tid = @workItemId(0);
    smem_g8_lut[tid] = quant.g8i8.codebook_v2[tid];
    prim.barSync();

    const lane = tid & 31;
    const warp = tid >> 5;
    const row0 = @workGroupId(0) * 32 + warp * 4;
    const u = @workGroupId(1);

    const slab_idx = uniq_slabs[u];
    const cnt = uniq_counts[u];
    const base = slab_pool + @as(usize, slab_idx) * g8_slab_bytes;

    if (cnt == 1) {
        const tok = uniq_toks[u * 8];
        const oslot = uniq_out_slot[u * 8];
        var x0: [4]u32 = @splat(0);
        var x1: [4]u32 = @splat(0);
        var xs: f32 = 0.0;
        if (lane < 24) {
            const xp = x_q8 + @as(usize, tok) * 192 + @as(usize, lane) * 8;
            x0 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xp))).*;
            x1 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xp + 4))).*;
            xs = x_sc[@as(usize, tok) * 24 + lane];
        }
        var ri: u32 = 0;
        while (ri < 4) : (ri += 1) {
            const row = row0 + ri;
            const w_row = base + g8_w1_codes_off + @as(usize, row) * 192;
            const s_row: [*]align(2) const f16 = @ptrCast(@alignCast(base + g8_w1_scales_off + @as(usize, row) * 6));
            var acc: f32 = 0.0;
            if (lane < 24) {
                const cw: [2]u32 = @as(*align(8) const @Vector(2, u32), @ptrCast(@alignCast(w_row + @as(usize, lane) * 8))).*;
                const d0 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[0]);
                var s: i32 = 0;
                inline for (0..4) |k| s = dp4a(d0[k], x0[k], s);
                const d1 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[1]);
                inline for (0..4) |k| s = dp4a(d1[k], x1[k], s);
                const ws: f32 = @floatCast(s_row[lane >> 3]);
                acc = @as(f32, @floatFromInt(s)) * (ws * xs);
            }
            const total = prim.warpSum(acc);
            if (lane == 0) h1_out[@as(usize, oslot) * 4096 + row] = clampedRelu2(total);
        }
        return;
    }

    var ri: u32 = 0;
    while (ri < 4) : (ri += 1) {
        const row = row0 + ri;
        const w_row = base + g8_w1_codes_off + @as(usize, row) * 192;
        const s_row: [*]align(2) const f16 = @ptrCast(@alignCast(base + g8_w1_scales_off + @as(usize, row) * 6));
        var d0: [4]u32 = undefined;
        var d1: [4]u32 = undefined;
        var ws: f32 = 0.0;
        if (lane < 24) {
            const cw: [2]u32 = @as(*align(8) const @Vector(2, u32), @ptrCast(@alignCast(w_row + @as(usize, lane) * 8))).*;
            d0 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[0]);
            d1 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[1]);
            ws = @floatCast(s_row[lane >> 3]);
        }
        var ti: u32 = 0;
        while (ti < cnt) : (ti += 1) {
            const tok = uniq_toks[u * 8 + ti];
            const oslot = uniq_out_slot[u * 8 + ti];
            var acc: f32 = 0.0;
            if (lane < 24) {
                const xp = x_q8 + @as(usize, tok) * 192 + @as(usize, lane) * 8;
                const a0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xp))).*;
                const a1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(xp + 4))).*;
                var s: i32 = 0;
                inline for (0..4) |k| s = dp4a(d0[k], a0[k], s);
                inline for (0..4) |k| s = dp4a(d1[k], a1[k], s);
                const xs = x_sc[@as(usize, tok) * 24 + lane];
                acc = @as(f32, @floatFromInt(s)) * (ws * xs);
            }
            const total = prim.warpSum(acc);
            if (lane == 0) h1_out[@as(usize, oslot) * 4096 + row] = clampedRelu2(total);
        }
    }
}

/// Low-register `LDG.E.128` `g8i8` `w2` dot for `cnt in 2..4` tokens: runtime `pass` + `half`
/// loops & sequential `d0 -> d1` decode slash live regs to hit higher SM occupancy!
inline fn dotG8W2Multi(
    w_row: [*]const u8,
    s_row: [*]align(2) const f16,
    h1_q8: [*]const u32,
    h1_sc: [*]const f32,
    o0: u32,
    o1: u32,
    o2: u32,
    o3: u32,
    cnt: u32,
    lane: u32,
) [4]f32 {
    @setFloatMode(.optimized);
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var pass: u32 = 0;
    while (pass < 2) : (pass += 1) {
        const cw: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(w_row + @as(usize, pass) * 512 + @as(usize, lane) * 16))).*;
        const blk: u32 = pass * 8 + (lane >> 2);
        const ws: f32 = @floatCast(s_row[blk]);
        var half: u32 = 0;
        while (half < 2) : (half += 1) {
            const q32: u32 = blk * 8 + (lane & 3) * 2 + half;
            const xb = @as(usize, q32) * 8;
            const w_lo = if (half == 0) cw[0] else cw[2];
            const w_hi = if (half == 0) cw[1] else cw[3];

            const d0 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, w_lo);
            var s0: i32 = 0;
            {
                const a0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(h1_q8 + @as(usize, o0) * 1024 + xb))).*;
                inline for (0..4) |k| s0 = dp4a(d0[k], a0[k], s0);
            }
            var s1: i32 = 0;
            {
                const a1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(h1_q8 + @as(usize, o1) * 1024 + xb))).*;
                inline for (0..4) |k| s1 = dp4a(d0[k], a1[k], s1);
            }
            var s2: i32 = 0;
            if (cnt > 2) {
                const a2: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(h1_q8 + @as(usize, o2) * 1024 + xb))).*;
                inline for (0..4) |k| s2 = dp4a(d0[k], a2[k], s2);
            }
            var s3: i32 = 0;
            if (cnt > 3) {
                const a3: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(h1_q8 + @as(usize, o3) * 1024 + xb))).*;
                inline for (0..4) |k| s3 = dp4a(d0[k], a3[k], s3);
            }

            const d1 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, w_hi);
            {
                const b0: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(h1_q8 + @as(usize, o0) * 1024 + xb + 4))).*;
                inline for (0..4) |k| s0 = dp4a(d1[k], b0[k], s0);
                acc0 = @mulAdd(f32, @floatFromInt(s0), ws * h1_sc[@as(usize, o0) * 128 + q32], acc0);
            }
            {
                const b1: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(h1_q8 + @as(usize, o1) * 1024 + xb + 4))).*;
                inline for (0..4) |k| s1 = dp4a(d1[k], b1[k], s1);
                acc1 = @mulAdd(f32, @floatFromInt(s1), ws * h1_sc[@as(usize, o1) * 128 + q32], acc1);
            }
            if (cnt > 2) {
                const b2: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(h1_q8 + @as(usize, o2) * 1024 + xb + 4))).*;
                inline for (0..4) |k| s2 = dp4a(d1[k], b2[k], s2);
                acc2 = @mulAdd(f32, @floatFromInt(s2), ws * h1_sc[@as(usize, o2) * 128 + q32], acc2);
            }
            if (cnt > 3) {
                const b3: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(h1_q8 + @as(usize, o3) * 1024 + xb + 4))).*;
                inline for (0..4) |k| s3 = dp4a(d1[k], b3[k], s3);
                acc3 = @mulAdd(f32, @floatFromInt(s3), ws * h1_sc[@as(usize, o3) * 128 + q32], acc3);
            }
        }
    }
    return .{
        prim.warpSum(acc0),
        prim.warpSum(acc1),
        if (cnt > 2) prim.warpSum(acc2) else 0.0,
        if (cnt > 3) prim.warpSum(acc3) else 0.0,
    };
}

/// High-occupancy Expert-Parallel `g8i8` `w2` (`4096 -> 768`) across `W <= 8` tokens.
/// Launches `96 x n_uniq` CTAs x `8` warps (`~15,360` warps, 1-shot zero-loop `stageLut`!),
/// writes deterministic pre-weighted partials into L2-resident `part_out[oslot * 768 + row]`
/// (`240 KiB`), reduced in canonical `slab_id` ascending order by `routedEpilogueSplitBatchKernel`.
/// Grid: `(96, n_uniq, 1)`, Block: `(256, 1, 1)` (8 warps = 8 rows/CTA, 0 spills).
export fn g8i8HotW2SplitBatchKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    uniq_counts: [*]const u32,
    uniq_out_slots: [*]const u32,
    uniq_weights: [*]const f32,
    h1_q8: [*]const u32, // [80 * 1024]
    h1_sc: [*]const f32, // [80 * 128]
    part_out: [*]f32, // [80 * 768]
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    smem_g8_lut[tid] = quant.g8i8.codebook_v2[tid];
    prim.barSync();

    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 8 + warp;
    const u = @workGroupId(1);

    const slab_idx = uniq_slabs[u];
    const total_cnt = uniq_counts[u];
    const base = slab_pool + @as(usize, slab_idx) * g8_slab_bytes;
    const w_row = base + g8_w2_codes_off + @as(usize, row) * 1024;
    const s_row: [*]align(2) const f16 = @ptrCast(@alignCast(base + g8_w2_scales_off + @as(usize, row) * 32));

    var c_base: u32 = 0;
    while (c_base < total_cnt) : (c_base += 4) {
        const cnt = @min(@as(u32, 4), total_cnt - c_base);
        const ub = u * 8 + c_base;
        if (cnt == 1) {
            const o0 = uniq_out_slots[ub];
            const d = dotG8W2Fixed(1, w_row, s_row, h1_q8, h1_sc, .{o0}, lane);
            if (lane == 0) part_out[@as(usize, o0) * 768 + row] = d[0] * uniq_weights[ub];
        } else {
            const o0 = uniq_out_slots[ub];
            const o1 = uniq_out_slots[ub + 1];
            const o2 = if (cnt > 2) uniq_out_slots[ub + 2] else 0;
            const o3 = if (cnt > 3) uniq_out_slots[ub + 3] else 0;
            const d = dotG8W2Multi(w_row, s_row, h1_q8, h1_sc, o0, o1, o2, o3, cnt, lane);
            if (lane == 0) {
                part_out[@as(usize, o0) * 768 + row] = d[0] * uniq_weights[ub];
                part_out[@as(usize, o1) * 768 + row] = d[1] * uniq_weights[ub + 1];
                if (cnt > 2) part_out[@as(usize, o2) * 768 + row] = d[2] * uniq_weights[ub + 2];
                if (cnt > 3) part_out[@as(usize, o3) * 768 + row] = d[3] * uniq_weights[ub + 3];
            }
        }
    }
}

/// Deduplicated GPU Hot-Expert `g8i8` `w2` (`4096 -> 768`) weighted accumulation across `W <= 8` tokens.
/// Compact I-cache-friendly (`< 16 KiB` SASS) `LDG.E.128` paths (`cnt == 1` fast path + `cnt = 2..4` path).
/// Grid: `(384, 1, 1)`, Block: `(64, 1, 1)` (2 warps = 2 rows/CTA, 0 spills).
export fn g8i8HotW2AccumBatchKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    uniq_counts: [*]const u32,
    uniq_toks: [*]const u32,
    uniq_out_slots: [*]const u32,
    uniq_weights: [*]const f32,
    h1_q8: [*]const u32, // [80 * 1024]
    h1_sc: [*]const f32, // [80 * 128]
    routed_acc: [*]f32, // [W * 768]
    n_uniq: u32,
    n_tok: u32,
    accum_mode: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    quant.g8i8.stageLut(&smem_g8_lut, tid, 64);
    prim.barSync();

    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 2 + warp;

    var tot0: f32 = 0.0;
    var tot1: f32 = 0.0;
    var tot2: f32 = 0.0;
    var tot3: f32 = 0.0;
    var tot4: f32 = 0.0;
    var tot5: f32 = 0.0;
    var tot6: f32 = 0.0;
    var tot7: f32 = 0.0;

    var u: u32 = 0;
    while (u < n_uniq) : (u += 1) {
        const slab_idx = uniq_slabs[u];
        const total_cnt = uniq_counts[u];
        const base = slab_pool + @as(usize, slab_idx) * g8_slab_bytes;
        const w_row = base + g8_w2_codes_off + @as(usize, row) * 1024;
        const s_row: [*]align(2) const f16 = @ptrCast(@alignCast(base + g8_w2_scales_off + @as(usize, row) * 32));

        var c_base: u32 = 0;
        while (c_base < total_cnt) : (c_base += 4) {
            const cnt = @min(@as(u32, 4), total_cnt - c_base);
            const ub = u * 8 + c_base;
            if (cnt == 1) {
                const d = dotG8W2Fixed(1, w_row, s_row, h1_q8, h1_sc, .{uniq_out_slots[ub]}, lane);
                if (lane == 0) addSlot8(&tot0, &tot1, &tot2, &tot3, &tot4, &tot5, &tot6, &tot7, uniq_toks[ub], d[0], uniq_weights[ub]);
            } else {
                const o0 = uniq_out_slots[ub];
                const o1 = uniq_out_slots[ub + 1];
                const o2 = if (cnt > 2) uniq_out_slots[ub + 2] else 0;
                const o3 = if (cnt > 3) uniq_out_slots[ub + 3] else 0;
                const d = dotG8W2Multi(w_row, s_row, h1_q8, h1_sc, o0, o1, o2, o3, cnt, lane);
                if (lane == 0) {
                    addSlot8(&tot0, &tot1, &tot2, &tot3, &tot4, &tot5, &tot6, &tot7, uniq_toks[ub], d[0], uniq_weights[ub]);
                    addSlot8(&tot0, &tot1, &tot2, &tot3, &tot4, &tot5, &tot6, &tot7, uniq_toks[ub + 1], d[1], uniq_weights[ub + 1]);
                    if (cnt > 2) addSlot8(&tot0, &tot1, &tot2, &tot3, &tot4, &tot5, &tot6, &tot7, uniq_toks[ub + 2], d[2], uniq_weights[ub + 2]);
                    if (cnt > 3) addSlot8(&tot0, &tot1, &tot2, &tot3, &tot4, &tot5, &tot6, &tot7, uniq_toks[ub + 3], d[3], uniq_weights[ub + 3]);
                }
            }
        }
    }

    if (lane == 0) {
        if (accum_mode != 0) {
            routed_acc[row] += tot0;
            if (n_tok > 1) routed_acc[768 + row] += tot1;
            if (n_tok > 2) routed_acc[2 * 768 + row] += tot2;
            if (n_tok > 3) routed_acc[3 * 768 + row] += tot3;
            if (n_tok > 4) routed_acc[4 * 768 + row] += tot4;
            if (n_tok > 5) routed_acc[5 * 768 + row] += tot5;
            if (n_tok > 6) routed_acc[6 * 768 + row] += tot6;
            if (n_tok > 7) routed_acc[7 * 768 + row] += tot7;
        } else {
            routed_acc[row] = tot0;
            if (n_tok > 1) routed_acc[768 + row] = tot1;
            if (n_tok > 2) routed_acc[2 * 768 + row] = tot2;
            if (n_tok > 3) routed_acc[3 * 768 + row] = tot3;
            if (n_tok > 4) routed_acc[4 * 768 + row] = tot4;
            if (n_tok > 5) routed_acc[5 * 768 + row] = tot5;
            if (n_tok > 6) routed_acc[6 * 768 + row] = tot6;
            if (n_tok > 7) routed_acc[7 * 768 + row] = tot7;
        }
    }
}

/// CSR-indexed deduplicated GPU Hot-Expert `g8i8` `w1` (`768 -> 4096`) + `clamped_relu2(16.0)`
/// for arbitrary prefill batch size `R`.
/// Grid: `(1024, n_uniq_wave, 1)`, Block: `(128, 1, 1)`.
export fn g8i8HotW1PrefillKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    uniq_offsets: [*]const u32,
    flat_toks: [*]const u32,
    x_q8: [*]const u32, // [R * 192]
    x_sc: [*]const f32, // [R * 24]
    h1_out: [*]f32, // [max_wave_slots * 4096]
    u_base: u32,
    slot_base: u32,
    slot_limit: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    quant.g8i8.stageLut(&smem_g8_lut, tid, 128);
    prim.barSync();

    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    const u = u_base + @workGroupId(1);

    const slab_idx = uniq_slabs[u];
    const start = @max(uniq_offsets[u], slot_base);
    const end = @min(uniq_offsets[u + 1], slot_limit);
    const base = slab_pool + @as(usize, slab_idx) * g8_slab_bytes;
    const w_row = base + g8_w1_codes_off + @as(usize, row) * 192;
    const s_row: [*]align(2) const f16 = @ptrCast(@alignCast(base + g8_w1_scales_off + @as(usize, row) * 6));

    var w_dec: [8]u32 = undefined;
    var ws: f32 = 0.0;
    if (lane < 24) {
        const cw: [2]u32 = @as(*align(8) const @Vector(2, u32), @ptrCast(@alignCast(w_row + @as(usize, lane) * 8))).*;
        const d0 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[0]);
        const d1 = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[1]);
        inline for (0..4) |k| w_dec[k] = d0[k];
        inline for (0..4) |k| w_dec[4 + k] = d1[k];
        ws = @floatCast(s_row[lane >> 3]);
    }

    var slot: u32 = start;
    while (slot < end) : (slot += 1) {
        const tok = flat_toks[slot] >> 4;
        var acc: f32 = 0.0;
        if (lane < 24) {
            const xq = x_q8 + @as(usize, tok) * 192 + @as(usize, lane) * 8;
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

/// CSR-indexed deduplicated GPU Hot-Expert `g8i8` `w2` (`4096 -> 768`) with 4-token tiling
/// for arbitrary prefill batch size `R`.
/// Grid: `(192, n_uniq_wave, 1)`, Block: `(128, 1, 1)` (4 warps = 4 rows/CTA).
export fn g8i8HotW2PrefillKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    uniq_offsets: [*]const u32,
    flat_toks: [*]const u32,
    h1_q8: [*]const u32, // [max_wave_slots * 1024]
    h1_sc: [*]const f32, // [max_wave_slots * 128]
    hot_out: [*]f32, // [R * 10 * 768]
    u_base: u32,
    slot_base: u32,
    slot_limit: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid = @workItemId(0);
    quant.g8i8.stageLut(&smem_g8_lut, tid, 128);
    prim.barSync();

    const lane = tid & 31;
    const warp = tid >> 5;
    const row = @workGroupId(0) * 4 + warp;
    const u = u_base + @workGroupId(1);

    const slab_idx = uniq_slabs[u];
    const start = @max(uniq_offsets[u], slot_base);
    const end = @min(uniq_offsets[u + 1], slot_limit);
    const base = slab_pool + @as(usize, slab_idx) * g8_slab_bytes;
    const w_row = base + g8_w2_codes_off + @as(usize, row) * 1024;
    const s_row: [*]align(2) const f16 = @ptrCast(@alignCast(base + g8_w2_scales_off + @as(usize, row) * 32));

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

        inline for (0..2) |pass| {
            const cw: [4]u32 = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(w_row + pass * 512 + @as(usize, lane) * 16))).*;
            const blk: u32 = @as(u32, @intCast(pass * 8)) + (lane >> 2);
            const ws: f32 = @floatCast(s_row[blk]);
            inline for (0..2) |half| {
                const q32: u32 = blk * 8 + (lane & 3) * 2 + @as(u32, @intCast(half));
                const xb = @as(usize, q32) * 8;
                const xq0 = h1_q8 + @as(usize, o0) * 1024 + xb;
                const xq1 = h1_q8 + @as(usize, o1) * 1024 + xb;
                const xq2 = h1_q8 + @as(usize, o2) * 1024 + xb;
                const xq3 = h1_q8 + @as(usize, o3) * 1024 + xb;

                var s0: i32 = 0;
                var s1: i32 = 0;
                var s2: i32 = 0;
                var s3: i32 = 0;
                inline for (0..2) |sub| {
                    const d = quant.g8i8.decodeSub16Fast(&smem_g8_lut, cw[half * 2 + sub]);
                    inline for (0..4) |k| {
                        const off = sub * 4 + k;
                        s0 = dp4a(d[k], xq0[off], s0);
                        if (cnt > 1) s1 = dp4a(d[k], xq1[off], s1);
                        if (cnt > 2) s2 = dp4a(d[k], xq2[off], s2);
                        if (cnt > 3) s3 = dp4a(d[k], xq3[off], s3);
                    }
                }
                acc0 = @mulAdd(f32, @floatFromInt(s0), ws * h1_sc[@as(usize, o0) * 128 + q32], acc0);
                if (cnt > 1) acc1 = @mulAdd(f32, @floatFromInt(s1), ws * h1_sc[@as(usize, o1) * 128 + q32], acc1);
                if (cnt > 2) acc2 = @mulAdd(f32, @floatFromInt(s2), ws * h1_sc[@as(usize, o2) * 128 + q32], acc2);
                if (cnt > 3) acc3 = @mulAdd(f32, @floatFromInt(s3), ws * h1_sc[@as(usize, o3) * 128 + q32], acc3);
            }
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

/// `IMMA.16832` INT8 Tensor Core `g8i8` `w1` (`768 -> 4096`) + `clamped_relu2(16.0)`
/// over flat `BM = 32, BN = 64, BK = 64` expert-token tiles (`0` spills!).
/// Decodes `g8i8` weights ONCE per `32`-token tile via coalesced `LDG.E.64` + SMEM LUT!
/// `tile_descs[t] = (slot_start << 15) | ((cnt - 1) << 10) | u`.
/// Grid: `(64, n_tiles, 1)`, Block: `(128, 1, 1)`.
export fn g8i8HotW1ImmaKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    tile_descs: [*]const u32,
    flat_toks: [*]const u32, // packed `(tok << 4) | kslot`
    x_q8: [*]const u32, // [R * 192] (RHT-256 rotated Q8_0)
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

    quant.g8i8.stageLut(&smem_g8_lut, tid, 128);
    if (tid < 32) {
        smem_imma_toks[tid] = if (tid < t_cnt) (flat_toks[s0 + tid] >> 4) else 0;
    }
    prim.barSync();

    const slab_idx = uniq_slabs[u];
    const base = slab_pool + @as(usize, slab_idx) * g8_slab_bytes;
    const s_base: [*]align(2) const u16 = @ptrCast(@alignCast(base + g8_w1_scales_off));
    const acc = ops.imma_gemm.gemmG8i8Imma(
        .{ .k_cols = 768, .bn = imma_bn, .stride_u32 = imma_stride_u32, .indirect_rows = true },
        &smem_imma_sa,
        &smem_imma_sb,
        &smem_imma_xs,
        &smem_imma_ws,
        &smem_imma_toks,
        &smem_g8_lut,
        base + g8_w1_codes_off,
        s_base,
        x_q8,
        x_sc,
        cta_n,
        0,
        t_cnt,
        tid,
    );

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

/// `IMMA.16832` INT8 Tensor Core `g8i8` `w2` (`4096 -> 768`) over flat `BM = 32, BN = 64, BK = 64`
/// expert-token tiles (`0` spills!), writing deterministic unscaled outputs to
/// `hot_out[(tok * 10 + kslot) * 768 + row]`.
/// Grid: `(12, n_tiles, 1)`, Block: `(128, 1, 1)`.
export fn g8i8HotW2ImmaKernel(
    slab_pool: [*]const u8,
    uniq_slabs: [*]const u32,
    tile_descs: [*]const u32,
    flat_toks: [*]const u32, // packed `(tok << 4) | kslot`
    h1_q8: [*]const u32, // [max_wave_slots * 1024] (RHT-256 rotated Q8_0)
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

    quant.g8i8.stageLut(&smem_g8_lut, tid, 128);
    prim.barSync();

    const slab_idx = uniq_slabs[u];
    const base = slab_pool + @as(usize, slab_idx) * g8_slab_bytes;
    const s_base: [*]align(2) const u16 = @ptrCast(@alignCast(base + g8_w2_scales_off));
    const acc = ops.imma_gemm.gemmG8i8Imma(
        .{ .k_cols = 4096, .bn = imma_bn, .stride_u32 = imma_stride_u32, .indirect_rows = false },
        &smem_imma_sa,
        &smem_imma_sb,
        &smem_imma_xs,
        &smem_imma_ws,
        &smem_imma_toks,
        &smem_g8_lut,
        base + g8_w2_codes_off,
        s_base,
        h1_q8,
        h1_sc,
        cta_n,
        local_s0,
        t_cnt,
        tid,
    );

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
