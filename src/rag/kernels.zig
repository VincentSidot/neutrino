//! Pure-Zig NVPTX (`sm_86`) GPU kernels for the native local RAG engine
//! (`Qwen3-Embedding-0.6B` & `Qwen3-Reranker-0.6B`, `#145`).
//!
//! Compiled as an independent auxiliary NVPTX module (`rag`) via
//! `nvptx.compileAuxKernel`, reusing `#124` `ops.imma_gemm` (`IMMA.16832`
//! INT8 Tensor Core GEMM) and `prim` while keeping all LLM PTX untouched.
//!
//! All kernels target `0` SASS register spills and support packed variable-length
//! batches (`seq_offsets`, `tok_to_seq`, `pos_ids`) with zero padding waste.

const std = @import("std");
const builtin = @import("builtin");
const prim = @import("prim");
const ops = @import("ops");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/rag/kernels.zig is compiled for nvptx64 only");
    }
}

inline fn barSync() void {
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}

inline fn warpSum(val: f32) f32 {
    return prim.warpSum(val);
}

inline fn warpMax(val: f32) f32 {
    return prim.warpMax(val);
}

inline fn quantI8(val: f32, inv_scale: f32) i8 {
    const clamped = std.math.clamp(@round(val * inv_scale), -127.0, 127.0);
    return @intFromFloat(clamped);
}

// ============================================================================
// 1. Fused RMSNorm + block-32 dynamic Q8_0 activation quantization
// ============================================================================
// Grid: (n_tok, 1, 1), Block: (256, 1, 1) (8 warps).

var rms_smem: [8]f32 addrspace(.shared) = undefined;

export fn ragRmsNormQ8(
    x: [*]const f32,
    weight: [*]const f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    d: u32,
    eps: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src = x + @as(usize, row) * d;

    var sq_sum: f32 = 0.0;
    var i: u32 = tid;
    while (i < d) : (i += 256) {
        const v = src[i];
        sq_sum = @mulAdd(f32, v, v, sq_sum);
    }
    sq_sum = warpSum(sq_sum);
    if (lane == 0) rms_smem[warp] = sq_sum;
    barSync();
    var tot: f32 = if (tid < 8) rms_smem[tid] else 0.0;
    if (warp == 0) {
        tot = warpSum(tot);
        if (lane == 0) rms_smem[0] = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + eps);
    }
    barSync();
    const rstd: f32 = rms_smem[0];

    const n_blocks: u32 = d >> 5;
    const dst_q = out_q8 + @as(usize, row) * d;
    const dst_s = out_sc + @as(usize, row) * n_blocks;

    var b: u32 = warp;
    while (b < n_blocks) : (b += 8) {
        const idx: u32 = b * 32 + lane;
        const y = src[idx] * rstd * weight[idx];
        const amax = warpMax(@abs(y));
        const scale: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
        const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
        if (lane == 0) dst_s[b] = scale;
        dst_q[idx] = @bitCast(quantI8(y, inv));
    }
}

// ============================================================================
// 2. Standalone block-32 dynamic Q8_0 activation quantization
// ============================================================================
// Grid: ((n_blocks + 7) / 8, 1, 1), Block: (256, 1, 1).

export fn ragQuantQ8(
    x: [*]const f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    n_blocks: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const blk: u32 = @workGroupId(0) * 8 + warp;
    if (blk >= n_blocks) return;

    const idx: usize = @as(usize, blk) * 32 + lane;
    const y = x[idx];
    const amax = warpMax(@abs(y));
    const scale: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
    if (lane == 0) out_sc[blk] = scale;
    out_q8[idx] = @bitCast(quantI8(y, inv));
}

// ============================================================================
// 3. Shared `#124` Q8_0 IMMA.16832 Tensor Core GEMM (`BM=32` and `BM=64`)
// ============================================================================
// Grid: (ceil(n_rows / 64), ceil(n_tok / BM), 1), Block: (128, 1, 1).

const identity_epilogue = struct {
    /// Identity epilogue for `ops.imma_gemm.gemmQ8Imma`.
    pub inline fn apply(v: f32, _: u32) f32 {
        return v;
    }
};

var imma32_sa: [32 * 20]u32 addrspace(.shared) = undefined;
var imma32_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var imma32_xs: [128]f32 addrspace(.shared) = undefined;
var imma32_ws: [128]f32 addrspace(.shared) = undefined;

export fn ragGemmQ8Imma32(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ8Imma(
        .{ .bm = 32, .bn = 64, .stride_u32 = 20 },
        &imma32_sa,
        &imma32_sb,
        &imma32_xs,
        &imma32_ws,
        w_base,
        x_q8,
        x_sc,
        out,
        n_rows,
        k_cols,
        n_tok,
        identity_epilogue,
        @as(u32, 0),
    );
}

var imma64_sa: [64 * 20]u32 addrspace(.shared) = undefined;
var imma64_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var imma64_xs: [128]f32 addrspace(.shared) = undefined;
var imma64_ws: [128]f32 addrspace(.shared) = undefined;

export fn ragGemmQ8Imma64(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ8Imma(
        .{ .bm = 64, .bn = 64, .stride_u32 = 20 },
        &imma64_sa,
        &imma64_sb,
        &imma64_xs,
        &imma64_ws,
        w_base,
        x_q8,
        x_sc,
        out,
        n_rows,
        k_cols,
        n_tok,
        identity_epilogue,
        @as(u32, 0),
    );
}

// ============================================================================
// 4. Per-head QK-RMSNorm + packed split-half 1D RoPE (`head_dim = 128`)
// ============================================================================
// Grid: (n_tok, num_heads_q + num_heads_kv, 1), Block: (128, 1, 1).

var qk_smem: [128]f32 addrspace(.shared) = undefined;
var qk_red: [4]f32 addrspace(.shared) = undefined;

export fn ragQkNormRopePacked(
    q: [*]f32,
    k: [*]f32,
    q_norm: [*]const f32,
    k_norm: [*]const f32,
    pos_ids: [*]const u32,
    inv_freq: [*]const f32,
    num_heads_q: u32,
    num_heads_kv: u32,
    eps: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const h_all: u32 = @workGroupId(1);
    const d: u32 = @workItemId(0); // 0..127
    const warp: u32 = d >> 5;
    const lane: u32 = d & 31;

    const is_q = h_all < num_heads_q;
    const h: u32 = if (is_q) h_all else (h_all - num_heads_q);
    const n_heads: u32 = if (is_q) num_heads_q else num_heads_kv;
    const base = (if (is_q) q else k) + (@as(usize, tok) * n_heads + h) * 128;
    const nw = if (is_q) q_norm else k_norm;

    const v = base[d];
    const sq = warpSum(v * v);
    if (lane == 0) qk_red[warp] = sq;
    barSync();
    var tot: f32 = if (d < 4) qk_red[d] else 0.0;
    if (warp == 0) {
        tot = warpSum(tot);
        if (lane == 0) qk_red[0] = 1.0 / @sqrt(tot * (1.0 / 128.0) + eps);
    }
    barSync();
    const rstd = qk_red[0];

    qk_smem[d] = v * rstd * nw[d];
    barSync();

    if (d < 64) {
        const pos_f: f32 = @floatFromInt(pos_ids[tok]);
        const angle: f32 = pos_f * inv_freq[d];
        const c = prim.fastCos(angle);
        const s = prim.fastSin(angle);
        const x0 = qk_smem[d];
        const x1 = qk_smem[d + 64];
        base[d] = x0 * c - x1 * s;
        base[d + 64] = x1 * c + x0 * s;
    }
}

// ============================================================================
// 5. Exact FP32 packed-batch causal GQA attention (`head_dim = 128`)
// ============================================================================
// Grid: (n_tok, num_heads_q, 1), Block: (128, 1, 1) (4 warps, 1 thread / dim).

var attn_red: [4]f32 addrspace(.shared) = undefined;

export fn ragCausalGqaPacked(
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    out: [*]f32,
    seq_offsets: [*]const u32,
    tok_to_seq: [*]const u32,
    num_heads_q: u32,
    num_heads_kv: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const hq: u32 = @workGroupId(1);
    const d: u32 = @workItemId(0);
    const warp: u32 = d >> 5;
    const lane: u32 = d & 31;

    const seq_id: u32 = tok_to_seq[tok];
    const seq_start: u32 = seq_offsets[seq_id];
    const gqa_ratio: u32 = num_heads_q / num_heads_kv;
    const hkv: u32 = hq / gqa_ratio;

    const q_stride: usize = @as(usize, num_heads_q) * 128;
    const kv_stride: usize = @as(usize, num_heads_kv) * 128;
    const scale: f32 = 0.08838834764831845; // 1 / sqrt(128)
    const q_val: f32 = q[@as(usize, tok) * q_stride + @as(usize, hq) * 128 + d] * scale;

    var m_i: f32 = -1.0e30;
    var l_i: f32 = 0.0;
    var acc: f32 = 0.0;

    var s: u32 = seq_start;
    while (s <= tok) : (s += 1) {
        const kv_off: usize = @as(usize, s) * kv_stride + @as(usize, hkv) * 128 + d;
        const partial = warpSum(q_val * k[kv_off]);
        if (lane == 0) attn_red[warp] = partial;
        barSync();
        if (warp == 0) {
            const wval: f32 = if (lane < 4) attn_red[lane] else 0.0;
            const total = warpSum(wval);
            if (lane == 0) attn_red[0] = total;
        }
        barSync();
        const score: f32 = attn_red[0];

        const m_new: f32 = @max(m_i, score);
        const alpha: f32 = prim.fastExp(m_i - m_new);
        const p: f32 = prim.fastExp(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * v[kv_off];
        m_i = m_new;
    }

    const inv_l: f32 = if (l_i > 0.0) 1.0 / l_i else 0.0;
    out[@as(usize, tok) * q_stride + @as(usize, hq) * 128 + d] = acc * inv_l;
}

// ============================================================================
// 6. Fused SwiGLU (`silu(gate) * up`) + block-32 Q8_0 activation quant
// ============================================================================
// Grid: (n_tok, 1, 1), Block: (256, 1, 1) (8 warps).

export fn ragSwigluQuantQ8(
    gate: [*]const f32,
    up: [*]const f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    inter_dim: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const n_blocks: u32 = inter_dim >> 5;
    const g_row = gate + @as(usize, row) * inter_dim;
    const u_row = up + @as(usize, row) * inter_dim;
    const dst_q = out_q8 + @as(usize, row) * inter_dim;
    const dst_s = out_sc + @as(usize, row) * n_blocks;

    var b: u32 = warp;
    while (b < n_blocks) : (b += 8) {
        const idx: u32 = b * 32 + lane;
        const g = g_row[idx];
        const y = g * prim.sigmoid(g) * u_row[idx];
        const amax = warpMax(@abs(y));
        const scale: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
        const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
        if (lane == 0) dst_s[b] = scale;
        dst_q[idx] = @bitCast(quantI8(y, inv));
    }
}

// ============================================================================
// 7. In-place Residual Add (`dst[i] += src[i]`)
// ============================================================================
// Grid: ((n_elems + 255) / 256, 1, 1), Block: (256, 1, 1).

export fn ragAddResidual(
    dst: [*]f32,
    src: [*]const f32,
    n_elems: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= n_elems) return;
    dst[idx] += src[idx];
}

// ============================================================================
// 8. Final RMSNorm + Last-Token Pooling + optional L2 Normalization
// ============================================================================
// Grid: (batch_size, 1, 1), Block: (256, 1, 1).

var pool_smem: [8]f32 addrspace(.shared) = undefined;

export fn ragFinalNormPool(
    x: [*]const f32,
    norm_w: [*]const f32,
    last_tok_idx: [*]const u32,
    out: [*]f32,
    d: u32,
    eps: f32,
    normalize_l2: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const b: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const tok: u32 = last_tok_idx[b];
    const src = x + @as(usize, tok) * d;
    const dst = out + @as(usize, b) * d;

    // Pass 1: RMSNorm denominator
    var sq_sum: f32 = 0.0;
    var i: u32 = tid;
    while (i < d) : (i += 256) {
        const v = src[i];
        sq_sum = @mulAdd(f32, v, v, sq_sum);
    }
    sq_sum = warpSum(sq_sum);
    if (lane == 0) pool_smem[warp] = sq_sum;
    barSync();
    var tot: f32 = if (tid < 8) pool_smem[tid] else 0.0;
    if (warp == 0) {
        tot = warpSum(tot);
        if (lane == 0) pool_smem[0] = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + eps);
    }
    barSync();
    const rstd: f32 = pool_smem[0];

    // Pass 2: apply norm weight (+ accumulate L2 norm if requested)
    var l2_sq: f32 = 0.0;
    i = tid;
    while (i < d) : (i += 256) {
        const y = src[i] * rstd * norm_w[i];
        dst[i] = y;
        l2_sq = @mulAdd(f32, y, y, l2_sq);
    }

    if (normalize_l2 != 0) {
        l2_sq = warpSum(l2_sq);
        if (lane == 0) pool_smem[warp] = l2_sq;
        barSync();
        var l2_tot: f32 = if (tid < 8) pool_smem[tid] else 0.0;
        if (warp == 0) {
            l2_tot = warpSum(l2_tot);
            if (lane == 0) {
                const nrm = @sqrt(l2_tot);
                pool_smem[0] = if (nrm > 1.0e-12) 1.0 / nrm else 0.0;
            }
        }
        barSync();
        const inv_l2: f32 = pool_smem[0];
        i = tid;
        while (i < d) : (i += 256) {
            dst[i] *= inv_l2;
        }
    }
}
