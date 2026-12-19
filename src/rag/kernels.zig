//! Pure-Zig NVPTX (`sm_86`) GPU kernels for the native local RAG engine
//! (`Qwen3-Embedding-0.6B` & `Qwen3-Reranker-0.6B`, `#145`).
//!
//! Compiled as an independent auxiliary NVPTX module (`rag`) via
//! `nvptx.compileAuxKernel`, reusing `#124` `ops.imma_gemm` (`IMMA.16832`
//! INT8 Tensor Core GEMM) and `prim` while keeping all LLM PTX untouched.
//!
//! All kernels target `0` SASS register spills and support packed variable-length
//! batches (`seq_offsets`, `tok_to_seq`, `pos_ids`) with zero padding waste.

const builtin = @import("builtin");
const prim = @import("prim");
const ops = @import("ops");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/rag/kernels.zig is compiled for nvptx64 only");
    }
}

const barSync = prim.barSync;
const warpSum = prim.warpSum;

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
    ops.norm.rmsNormBatch(
        .{ .write_f32 = false, .write_q8 = true },
        &rms_smem,
        x,
        weight,
        null,
        out_q8,
        out_sc,
        d,
        eps,
        1,
    );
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
    ops.elem.quantQ8Batch(x, out_q8, out_sc, n_blocks);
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
    ops.norm.qkNormRopeSplitHalf128(
        &qk_smem,
        &qk_red,
        q,
        k,
        q_norm,
        k_norm,
        pos_ids,
        inv_freq,
        num_heads_q,
        num_heads_kv,
        eps,
    );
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
    ops.elem.swigluQuantQ8Batch(gate, up, out_q8, out_sc, inter_dim);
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
    ops.elem.addResidualBatch(dst, src, n_elems);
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
    const tot = ops.norm.blockSum256(sq_sum, &pool_smem, tid);
    const rstd: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + eps);

    // Pass 2: apply norm weight (+ accumulate L2 norm if requested)
    var l2_sq: f32 = 0.0;
    i = tid;
    while (i < d) : (i += 256) {
        const y = src[i] * rstd * norm_w[i];
        dst[i] = y;
        l2_sq = @mulAdd(f32, y, y, l2_sq);
    }

    if (normalize_l2 != 0) {
        const l2_tot = ops.norm.blockSum256(l2_sq, &pool_smem, tid);
        const nrm = @sqrt(l2_tot);
        const inv_l2: f32 = if (nrm > 1.0e-12) 1.0 / nrm else 0.0;
        i = tid;
        while (i < d) : (i += 256) {
            dst[i] *= inv_l2;
        }
    }
}
