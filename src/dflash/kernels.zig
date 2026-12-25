//! Pure-Zig NVPTX (`sm_86`) GPU kernels for `DFlash2DraftModel` (`#150`).
//!
//! Compiled as an independent auxiliary NVPTX module (`dflash`) via
//! `nvptx.compileAuxKernel`, reusing `prim` and `ops` (`ops.imma_gemm`,
//! `ops.norm`, `ops.elem`) while keeping all LLM PTX untouched.
//!
//! All kernels target **0 register spills (`STL`/`LDL` = 0)** and **0 B stack
//! (`STACK:0`, `LOCAL:0`)** on `sm_86`:
//!   - `dflashPackTaps5Q8` / `dflashQuantQ8`: target-layer tap pack + block-32 `Q8_0` quant
//!   - `dflashRmsNormQ8` / `dflashRmsNormQ8Only`: RMSNorm + dynamic `Q8_0` quant
//!   - `dflashGroupedConv` / `dflashGroupedConvQ8` / `dflashGroupedConvAddResidual`:
//!     pre- and post-sublayer grouped dynamic causal conv (`k=2`, `k=4`, `group_size=16`,
//!     strictly block-local across `row % block_size`)
//!   - `dflashQkNormRope` / `dflashKNormRopeWriteKv`: per-head RMSNorm + NeoX RoPE
//!     (with `apply_rope = 0` bypass for `no_rope_layers`) + ring-buffered BF16 KV store
//!   - `dflashBlockAttn`: parallel block GQA over cached context BF16 KV + block FP32 KV
//!     (supporting both SWA and Full attention, and both causal and non-causal blocks)
//!   - `dflashGemmQ8Imma32` / `dflashGemmQ8Imma64`: `IMMA.16832` INT8 Tensor Core GEMM
//!   - `dflashGemmQ4` / `dflashGemmQ4K`: 4-token-tiled `dp4a` GEMM for `Q4_0` and native GGUF `Q4_K`
//!   - `dflashSwigluQuantQ8` / `dflashAddResidual`: SwiGLU + Q8 quant and residual add

const builtin = @import("builtin");
const prim = @import("prim");
const ops = @import("ops");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/dflash/kernels.zig is compiled for nvptx64 only");
    }
}

const barSync = prim.barSync;
const warpSum = prim.warpSum;
const dp4a = ops.imma_gemm.dp4a;

// ============================================================================
// 1. Target Tap Packing & Block-32 Dynamic Q8_0 Quantization
// ============================================================================

/// Standalone block-32 dynamic `Q8_0` activation quantization.
/// Grid: `((n_blocks + 7) / 8, 1, 1)`, Block: `(256, 1, 1)`.
export fn dflashQuantQ8(
    x: [*]const f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    n_blocks: u32,
) callconv(.kernel) void {
    ops.elem.quantQ8Batch(x, out_q8, out_sc, n_blocks);
}

/// Fused 5-tap concatenation + block-32 dynamic `Q8_0` quantization for `fc.weight`
/// (`[n_tok, 5 * target_h]` without materializing an intermediate FP32 concat buffer).
/// Grid: `(n_tok, ceil((5 * target_h) / 256), 1)`, Block: `(256, 1, 1)`.
export fn dflashPackTaps5Q8(
    tap0: [*]const f32,
    tap1: [*]const f32,
    tap2: [*]const f32,
    tap3: [*]const f32,
    tap4: [*]const f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    target_h: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const blocks_per_tap: u32 = target_h >> 5;
    const total_blocks: u32 = blocks_per_tap * 5;
    const blk: u32 = @workGroupId(1) * 8 + warp;
    if (blk >= total_blocks) return;

    const tap_idx: u32 = blk / blocks_per_tap;
    const local_blk: u32 = blk - tap_idx * blocks_per_tap;
    const src_off: usize = @as(usize, tok) * target_h + @as(usize, local_blk) * 32 + lane;

    const val: f32 = switch (tap_idx) {
        0 => tap0[src_off],
        1 => tap1[src_off],
        2 => tap2[src_off],
        3 => tap3[src_off],
        else => tap4[src_off],
    };

    const dst_q = out_q8 + @as(usize, tok) * (@as(usize, total_blocks) * 32);
    const dst_s = out_sc + @as(usize, tok) * total_blocks;
    ops.elem.warpQuantQ8Bytes(val, dst_q, dst_s, blk, lane);
}

// ============================================================================
// 2. RMSNorm + Dynamic Q8_0 Quantization (hidden_norm, layer norms, final norm)
// ============================================================================

var rms_smem_a: [8]f32 addrspace(.shared) = undefined;

/// Per-token RMSNorm emitting FP32 (`out_f32`) and optional `Q8_0` (`also_q8 != 0`).
/// Grid: `(n_tok, 1, 1)`, Block: `(256, 1, 1)`.
export fn dflashRmsNormQ8(
    x: [*]const f32,
    weight: [*]const f32,
    out_f32: [*]f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    d: u32,
    eps: f32,
    also_q8: u32,
) callconv(.kernel) void {
    ops.norm.rmsNormBatch(
        .{ .write_f32 = true, .write_q8 = true, .runtime_q8_toggle = true },
        &rms_smem_a,
        x,
        weight,
        out_f32,
        out_q8,
        out_sc,
        d,
        eps,
        also_q8,
    );
}

var rms_smem_b: [8]f32 addrspace(.shared) = undefined;

/// Per-token RMSNorm emitting `Q8_0` only (`out_q8`, `out_sc`).
/// Grid: `(n_tok, 1, 1)`, Block: `(256, 1, 1)`.
export fn dflashRmsNormQ8Only(
    x: [*]const f32,
    weight: [*]const f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    d: u32,
    eps: f32,
) callconv(.kernel) void {
    ops.norm.rmsNormBatch(
        .{ .write_f32 = false, .write_q8 = true },
        &rms_smem_b,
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
// 3. Grouped Dynamic Causal Convolution (k=2, k=4, strictly block-local)
// ============================================================================

inline fn evalGroupedConvElem(
    hidden: [*]const f32,
    delta: [*]const f32,
    base: [*]const f32,
    row: u32,
    col: u32,
    hidden_size: u32,
    block_size: u32,
    group_size: u32,
    taps: u32,
    side: u32,
) f32 {
    const num_groups: u32 = hidden_size / group_size;
    const group: u32 = col / group_size;
    const pos: u32 = row % block_size;
    const delta_row_base: usize = (@as(usize, row) * 2 + side) * taps * num_groups + group;
    const base_side_off: usize = @as(usize, side) * taps * hidden_size + col;

    var acc: f32 = 0.0;
    var tap: u32 = 0;
    while (tap < taps) : (tap += 1) {
        if (pos >= tap) {
            const coef = base[base_side_off + @as(usize, tap) * hidden_size] +
                delta[delta_row_base + @as(usize, tap) * num_groups];
            const x_val = hidden[@as(usize, row - tap) * hidden_size + col];
            acc = @mulAdd(f32, coef, x_val, acc);
        }
    }
    return acc;
}

/// Pure FP32 grouped dynamic causal convolution (`side = 0` prepare, `side = 1` finish).
/// Strictly block-local (`pos = row % block_size`, never crosses anchor boundary).
/// Grid: `(n_tok, ceil(hidden_size / 256), 1)`, Block: `(256, 1, 1)`.
export fn dflashGroupedConv(
    hidden: [*]const f32,
    delta: [*]const f32,
    base: [*]const f32,
    out: [*]f32,
    hidden_size: u32,
    block_size: u32,
    group_size: u32,
    taps: u32,
    side: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const col: u32 = @workGroupId(1) * 256 + @workItemId(0);
    if (col >= hidden_size) return;

    const acc = evalGroupedConvElem(hidden, delta, base, row, col, hidden_size, block_size, group_size, taps, side);
    out[@as(usize, row) * hidden_size + col] = acc;
}

/// Fused pre-sublayer grouped dynamic causal convolution + block-32 `Q8_0` quantization.
/// Grid: `(n_tok, ceil(hidden_size / 256), 1)`, Block: `(256, 1, 1)` (8 warps = 8 Q8 blocks).
export fn dflashGroupedConvQ8(
    hidden: [*]const f32,
    delta: [*]const f32,
    base: [*]const f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    hidden_size: u32,
    block_size: u32,
    group_size: u32,
    taps: u32,
    side: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const n_blocks: u32 = hidden_size >> 5;
    const blk: u32 = @workGroupId(1) * 8 + warp;
    if (blk >= n_blocks) return;
    const col: u32 = blk * 32 + lane;

    const acc = evalGroupedConvElem(hidden, delta, base, row, col, hidden_size, block_size, group_size, taps, side);
    const dst_q = out_q8 + @as(usize, row) * hidden_size;
    const dst_s = out_sc + @as(usize, row) * n_blocks;
    ops.elem.warpQuantQ8Bytes(acc, dst_q, dst_s, blk, lane);
}

/// Fused post-sublayer grouped dynamic causal convolution (`side = 1`) + in-place residual add.
/// Grid: `(n_tok, ceil(hidden_size / 256), 1)`, Block: `(256, 1, 1)`.
export fn dflashGroupedConvAddResidual(
    hidden: [*]const f32,
    delta: [*]const f32,
    base: [*]const f32,
    residual: [*]f32,
    hidden_size: u32,
    block_size: u32,
    group_size: u32,
    taps: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const col: u32 = @workGroupId(1) * 256 + @workItemId(0);
    if (col >= hidden_size) return;

    const acc = evalGroupedConvElem(hidden, delta, base, row, col, hidden_size, block_size, group_size, taps, 1);
    residual[@as(usize, row) * hidden_size + col] += acc;
}

// ============================================================================
// 4. Per-Head QK-RMSNorm + NeoX RoPE (with NoPE layer bypass) & Ring KV Write
// ============================================================================

var qk_smem: [256]f32 addrspace(.shared) = undefined;
var qk_red: [4]f32 addrspace(.shared) = undefined;

/// Per-head QK-RMSNorm + optional 1D RoPE (`head_dim <= 256`, even; `rope_neox = 1` split-half, `0` GPT-J interleaved).
/// When `apply_rope == 0` (e.g. `no_rope_layers`), RoPE is skipped cleanly.
/// Grid: `(n_tok, num_heads_q + num_heads_kv, 1)`, Block: `(128, 1, 1)`.
export fn dflashQkNormRope(
    q: [*]f32,
    k: [*]f32,
    q_norm: [*]const f32,
    k_norm: [*]const f32,
    inv_freq: [*]const f32,
    pos0: u32,
    num_heads_q: u32,
    num_heads_kv: u32,
    head_dim: u32,
    eps: f32,
    apply_rope: u32,
    rope_neox: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const h_all: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const is_q = h_all < num_heads_q;
    const h: u32 = if (is_q) h_all else (h_all - num_heads_q);
    const n_heads: u32 = if (is_q) num_heads_q else num_heads_kv;
    const base = (if (is_q) q else k) + (@as(usize, tok) * n_heads + h) * head_dim;
    const nw = if (is_q) q_norm else k_norm;

    var sq: f32 = 0.0;
    var d: u32 = tid;
    while (d < head_dim) : (d += 128) {
        const v = base[d];
        qk_smem[d] = v;
        sq = @mulAdd(f32, v, v, sq);
    }
    const ws = warpSum(sq);
    if (lane == 0) qk_red[warp] = ws;
    barSync();
    if (warp == 0) {
        const wv: f32 = if (lane < 4) qk_red[lane] else 0.0;
        const tot = warpSum(wv);
        if (lane == 0) qk_red[0] = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(head_dim)) + eps);
    }
    barSync();
    const rstd = qk_red[0];

    d = tid;
    while (d < head_dim) : (d += 128) {
        qk_smem[d] = qk_smem[d] * rstd * nw[d];
    }
    barSync();

    if (apply_rope == 0) {
        d = tid;
        while (d < head_dim) : (d += 128) {
            base[d] = qk_smem[d];
        }
        return;
    }

    const half: u32 = head_dim >> 1;
    const pos_f: f32 = @floatFromInt(pos0 + tok);
    d = tid;
    while (d < half) : (d += 128) {
        const angle = pos_f * inv_freq[d];
        const c = prim.fastCos(angle);
        const s = prim.fastSin(angle);
        if (rope_neox != 0) {
            const x0 = qk_smem[d];
            const x1 = qk_smem[d + half];
            base[d] = x0 * c - x1 * s;
            base[d + half] = x1 * c + x0 * s;
        } else {
            const x0 = qk_smem[2 * d];
            const x1 = qk_smem[2 * d + 1];
            base[2 * d] = x0 * c - x1 * s;
            base[2 * d + 1] = x1 * c + x0 * s;
        }
    }
}

var kwrite_smem: [256]f32 addrspace(.shared) = undefined;
var kwrite_red: [4]f32 addrspace(.shared) = undefined;

/// Context KV update kernel: applies per-head `k_norm` + optional 1D RoPE to `k_in`,
/// converts `(k, v)` to BF16 (`u16`), and stores into ring slots `(pos0 + tok) % cache_cap`.
/// Grid: `(n_tok, num_heads_kv, 1)`, Block: `(128, 1, 1)`.
export fn dflashKNormRopeWriteKv(
    k_in: [*]const f32,
    v_in: [*]const f32,
    k_norm: [*]const f32,
    k_cache: [*]u16,
    v_cache: [*]u16,
    inv_freq: [*]const f32,
    pos0: u32,
    cache_cap: u32,
    num_heads_kv: u32,
    head_dim: u32,
    eps: f32,
    apply_rope: u32,
    rope_neox: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const hkv: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const kv_stride: usize = @as(usize, num_heads_kv) * head_dim;
    const src_off: usize = @as(usize, tok) * kv_stride + @as(usize, hkv) * head_dim;
    const slot: u32 = (pos0 + tok) % cache_cap;
    const dst_off: usize = @as(usize, slot) * kv_stride + @as(usize, hkv) * head_dim;

    var sq: f32 = 0.0;
    var d: u32 = tid;
    while (d < head_dim) : (d += 128) {
        const kv = k_in[src_off + d];
        kwrite_smem[d] = kv;
        sq = @mulAdd(f32, kv, kv, sq);
        // Write V directly to BF16 cache in parallel with K norm pass.
        v_cache[dst_off + d] = prim.f32ToBf16(v_in[src_off + d]);
    }

    const ws = warpSum(sq);
    if (lane == 0) kwrite_red[warp] = ws;
    barSync();
    if (warp == 0) {
        const wv: f32 = if (lane < 4) kwrite_red[lane] else 0.0;
        const tot = warpSum(wv);
        if (lane == 0) kwrite_red[0] = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(head_dim)) + eps);
    }
    barSync();
    const rstd = kwrite_red[0];

    d = tid;
    while (d < head_dim) : (d += 128) {
        kwrite_smem[d] = kwrite_smem[d] * rstd * k_norm[d];
    }
    barSync();

    if (apply_rope == 0) {
        d = tid;
        while (d < head_dim) : (d += 128) {
            k_cache[dst_off + d] = prim.f32ToBf16(kwrite_smem[d]);
        }
        return;
    }

    const half: u32 = head_dim >> 1;
    const pos_f: f32 = @floatFromInt(pos0 + tok);
    d = tid;
    while (d < half) : (d += 128) {
        const angle = pos_f * inv_freq[d];
        const c = prim.fastCos(angle);
        const s = prim.fastSin(angle);
        if (rope_neox != 0) {
            const x0 = kwrite_smem[d];
            const x1 = kwrite_smem[d + half];
            k_cache[dst_off + d] = prim.f32ToBf16(x0 * c - x1 * s);
            k_cache[dst_off + d + half] = prim.f32ToBf16(x1 * c + x0 * s);
        } else {
            const x0 = kwrite_smem[2 * d];
            const x1 = kwrite_smem[2 * d + 1];
            k_cache[dst_off + 2 * d] = prim.f32ToBf16(x0 * c - x1 * s);
            k_cache[dst_off + 2 * d + 1] = prim.f32ToBf16(x1 * c + x0 * s);
        }
    }
}

// ============================================================================
// 5. Parallel Block GQA Attention (Cached BF16 Context KV + Block FP32 KV)
// ============================================================================

var attn_red: [4]f32 addrspace(.shared) = undefined;

/// Exact FP32 online-softmax block GQA attention (`head_dim <= 128`).
/// Attends over:
///   1. Cached context BF16 KV `[win_start .. ctx_len)` in ring buffer `cache_cap`
///   2. Block FP32 KV `[0 .. blk_limit)` (`tok + 1` if `is_causal != 0`, else `block_size`)
/// Grid: `(block_size, num_heads_q, 1)`, Block: `(128, 1, 1)`.
export fn dflashBlockAttn(
    q_blk: [*]const f32,
    k_blk: [*]const f32,
    v_blk: [*]const f32,
    k_cache: [*]const u16,
    v_cache: [*]const u16,
    out: [*]f32,
    ctx_len: u32,
    cache_cap: u32,
    block_size: u32,
    num_heads_q: u32,
    num_heads_kv: u32,
    head_dim: u32,
    sliding_window: u32,
    is_causal: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const hq: u32 = @workGroupId(1);
    const d: u32 = @workItemId(0);
    const warp: u32 = d >> 5;
    const lane: u32 = d & 31;

    const active = d < head_dim;
    const gqa_ratio: u32 = num_heads_q / num_heads_kv;
    const hkv: u32 = hq / gqa_ratio;
    const q_stride: usize = @as(usize, num_heads_q) * head_dim;
    const kv_stride: usize = @as(usize, num_heads_kv) * head_dim;

    const scale: f32 = prim.fastRsqrt(@as(f32, @floatFromInt(head_dim)));
    const q_val: f32 = if (active)
        q_blk[@as(usize, tok) * q_stride + @as(usize, hq) * head_dim + d] * scale
    else
        0.0;

    var m_i: f32 = -1.0e30;
    var l_i: f32 = 0.0;
    var acc: f32 = 0.0;

    // Phase 1: Cached context KV (respecting sliding window + ring-buffer floor).
    const q_pos: u32 = ctx_len + tok;
    var win_start: u32 = 0;
    if (sliding_window > 0 and q_pos + 1 > sliding_window) {
        win_start = q_pos + 1 - sliding_window;
    }
    if (ctx_len > cache_cap) {
        const ring_floor = ctx_len - cache_cap;
        if (ring_floor > win_start) win_start = ring_floor;
    }
    if (win_start > ctx_len) win_start = ctx_len;

    var s: u32 = win_start;
    while (s < ctx_len) : (s += 1) {
        const slot: u32 = s % cache_cap;
        const kv_off: usize = @as(usize, slot) * kv_stride + @as(usize, hkv) * head_dim + d;
        const k_v: f32 = if (active) prim.bf16ToF32(k_cache[kv_off]) else 0.0;
        const partial = warpSum(q_val * k_v);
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
        const v_v: f32 = if (active) prim.bf16ToF32(v_cache[kv_off]) else 0.0;
        acc = acc * alpha + p * v_v;
        m_i = m_new;
    }

    // Phase 2: Current block KV (`0..tok` if causal, `0..block_size-1` if bidirectional).
    const blk_limit: u32 = if (is_causal != 0) tok + 1 else block_size;
    var j: u32 = 0;
    while (j < blk_limit) : (j += 1) {
        const kv_off: usize = @as(usize, j) * kv_stride + @as(usize, hkv) * head_dim + d;
        const k_v: f32 = if (active) k_blk[kv_off] else 0.0;
        const partial = warpSum(q_val * k_v);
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
        const v_v: f32 = if (active) v_blk[kv_off] else 0.0;
        acc = acc * alpha + p * v_v;
        m_i = m_new;
    }

    if (active) {
        const inv_l: f32 = if (l_i > 0.0) 1.0 / l_i else 0.0;
        out[@as(usize, tok) * q_stride + @as(usize, hq) * head_dim + d] = acc * inv_l;
    }
}

// ============================================================================
// 6. GEMM Kernels: Q8_0 (IMMA.16832), Q4_0 (dp4a), and Native GGUF Q4_K (dp4a)
// ============================================================================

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

/// `Q8_0` `IMMA.16832` Tensor Core GEMM (`BM=32, BN=64`, ideal for `block_size = 8..16`).
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 32), 1)`, Block: `(128, 1, 1)`.
export fn dflashGemmQ8Imma32(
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

/// `Q8_0` `IMMA.16832` Tensor Core GEMM (`BM=64, BN=64`, for large context prefill chunks).
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 64), 1)`, Block: `(128, 1, 1)`.
export fn dflashGemmQ8Imma64(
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

/// Compact symmetric split-8 `Q4_0` batched GEMM (4 tokens/CTA tile, `dp4a.s32.s32`).
/// Matches `weights.safetensors_loader.quantizeBf16ToQ40` bit-for-bit.
/// Grid: `(ceil(n_rows / 4), ceil(n_tok / 4), 1)`, Block: `(128, 1, 1)`.
export fn dflashGemmQ4(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const row: u32 = @workGroupId(0) * 4 + warp;
    const tok0: u32 = @workGroupId(1) * 4;
    if (row >= n_rows or tok0 >= n_tok) return;

    const n_blocks: u32 = k_cols >> 5;
    const x_u32_stride: usize = k_cols >> 2;
    const row_q_bytes: usize = k_cols >> 1;
    const row_bytes: usize = row_q_bytes + @as(usize, n_blocks) * 2;
    const row_ptr = w_base + @as(usize, row) * row_bytes;
    const w_scales: [*]const u16 = @ptrCast(@alignCast(row_ptr + row_q_bytes));

    var acc: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    var blk: u32 = lane;
    while (blk < n_blocks) : (blk += 32) {
        const blk_ptr: [*]const u32 = @ptrCast(@alignCast(row_ptr + @as(usize, blk) * 16));
        const w0 = blk_ptr[0];
        const w1 = blk_ptr[1];
        const w2 = blk_ptr[2];
        const w3 = blk_ptr[3];
        const ws = prim.f16ToF32(w_scales[blk]);

        const q0_lo = ((w0 & 0x0f0f_0f0f) +% 0x7878_7878) ^ 0x8080_8080;
        const q0_hi = (((w0 >> 4) & 0x0f0f_0f0f) +% 0x7878_7878) ^ 0x8080_8080;
        const q1_lo = ((w1 & 0x0f0f_0f0f) +% 0x7878_7878) ^ 0x8080_8080;
        const q1_hi = (((w1 >> 4) & 0x0f0f_0f0f) +% 0x7878_7878) ^ 0x8080_8080;
        const q2_lo = ((w2 & 0x0f0f_0f0f) +% 0x7878_7878) ^ 0x8080_8080;
        const q2_hi = (((w2 >> 4) & 0x0f0f_0f0f) +% 0x7878_7878) ^ 0x8080_8080;
        const q3_lo = ((w3 & 0x0f0f_0f0f) +% 0x7878_7878) ^ 0x8080_8080;
        const q3_hi = (((w3 >> 4) & 0x0f0f_0f0f) +% 0x7878_7878) ^ 0x8080_8080;

        const xb: usize = @as(usize, blk) * 8;
        inline for (0..4) |t| {
            const tok = tok0 + @as(u32, @intCast(t));
            if (tok < n_tok) {
                const xr = x_q8 + @as(usize, tok) * x_u32_stride + xb;
                var s: i32 = dp4a(q0_lo, xr[0], 0);
                s = dp4a(q0_hi, xr[1], s);
                s = dp4a(q1_lo, xr[2], s);
                s = dp4a(q1_hi, xr[3], s);
                s = dp4a(q2_lo, xr[4], s);
                s = dp4a(q2_hi, xr[5], s);
                s = dp4a(q3_lo, xr[6], s);
                s = dp4a(q3_hi, xr[7], s);
                const xs = x_sc[@as(usize, tok) * n_blocks + blk];
                acc[t] = @mulAdd(f32, @floatFromInt(s), ws * xs, acc[t]);
            }
        }
    }

    inline for (0..4) |t| {
        const tok = tok0 + @as(u32, @intCast(t));
        const tot = warpSum(acc[t]);
        if (lane == 0 and tok < n_tok) {
            out[@as(usize, tok) * n_rows + row] = tot;
        }
    }
}

/// Native GGUF `Q4_K` batched GEMM (4 tokens/CTA tile, high SM occupancy, zero re-quantization loss).
/// Reads raw 144-byte `block_q4_K` super-blocks directly (`k_cols % 256 == 0`).
/// Grid: `(ceil(n_rows / 4), ceil(n_tok / 4), 1)`, Block: `(128, 1, 1)`.
export fn dflashGemmQ4K(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const row: u32 = @workGroupId(0) * 4 + warp;
    const tok0: u32 = @workGroupId(1) * 4;
    if (row >= n_rows or tok0 >= n_tok) return;

    const n_sb: u32 = k_cols >> 8; // super-blocks of 256 elements
    const n_blocks: u32 = k_cols >> 5; // Q8 activation blocks of 32 elements
    const x_u32_stride: usize = k_cols >> 2;
    const row_bytes: usize = @as(usize, n_sb) * 144;
    const row_ptr = w_base + @as(usize, row) * row_bytes;

    // 32 lanes = 8 sub-blocks of 32 elements × 4 lanes (8 elements/lane).
    const sub: u32 = lane >> 2; // 0..7
    const sub_lane: u32 = lane & 3; // 0..3
    const chunk: u32 = sub >> 1; // 0..3
    const shift: u5 = if ((sub & 1) != 0) 4 else 0;
    const qs_byte_off: usize = 16 + @as(usize, chunk) * 32 + @as(usize, sub_lane) * 8;

    var acc: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    var sb: u32 = 0;
    while (sb < n_sb) : (sb += 1) {
        const sb_ptr = row_ptr + @as(usize, sb) * 144;
        const hdr = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(sb_ptr))).*;
        const d_f = prim.f16ToF32(@truncate(hdr[0]));
        const dmin_f = prim.f16ToF32(@truncate(hdr[0] >> 16));

        var sc_code: u32 = undefined;
        var m_code: u32 = undefined;
        if (sub < 4) {
            const bit: u5 = @intCast(8 * sub);
            sc_code = (hdr[1] >> bit) & 63;
            m_code = (hdr[2] >> bit) & 63;
        } else {
            const bit: u5 = @intCast(8 * (sub - 4));
            const b_hi = (hdr[3] >> bit) & 0xff;
            const b_s = (hdr[1] >> bit) & 0xff;
            const b_m = (hdr[2] >> bit) & 0xff;
            sc_code = (b_hi & 0x0f) | ((b_s >> 6) << 4);
            m_code = (b_hi >> 4) | ((b_m >> 6) << 4);
        }
        const scale_f: f32 = d_f * @as(f32, @floatFromInt(sc_code));
        const min_f: f32 = dmin_f * @as(f32, @floatFromInt(m_code));

        const qs_u32: [*]const u32 = @ptrCast(@alignCast(sb_ptr + qs_byte_off));
        const q0: u32 = (qs_u32[0] >> shift) & 0x0f0f_0f0f;
        const q1: u32 = (qs_u32[1] >> shift) & 0x0f0f_0f0f;

        const blk_idx: u32 = sb * 8 + sub;
        const x_u32_off: usize = @as(usize, blk_idx) * 8 + @as(usize, sub_lane) * 2;
        inline for (0..4) |t| {
            const tok = tok0 + @as(u32, @intCast(t));
            if (tok < n_tok) {
                const xr = x_q8 + @as(usize, tok) * x_u32_stride + x_u32_off;
                const x0 = xr[0];
                const x1 = xr[1];
                const dot_i = dp4a(q0, x0, dp4a(q1, x1, 0));
                const sum_i = dp4a(0x0101_0101, x0, dp4a(0x0101_0101, x1, 0));
                const xs = x_sc[@as(usize, tok) * n_blocks + blk_idx];
                const val = @mulAdd(f32, scale_f, @floatFromInt(dot_i), -min_f * @as(f32, @floatFromInt(sum_i)));
                acc[t] = @mulAdd(f32, val, xs, acc[t]);
            }
        }
    }

    inline for (0..4) |t| {
        const tok = tok0 + @as(u32, @intCast(t));
        const tot = warpSum(acc[t]);
        if (lane == 0 and tok < n_tok) {
            out[@as(usize, tok) * n_rows + row] = tot;
        }
    }
}

var q4k16d_sa: [2 * 16 * 65]u32 addrspace(.shared) = undefined;
var q4k16d_xs: [2 * 8 * 16]f32 addrspace(.shared) = undefined;
var q4k16d_xm: [2 * 8 * 16]f32 addrspace(.shared) = undefined;

/// Register-direct GGUF `Q4_K` `IMMA.16832` GEMM (`BM = 16, BN = 64, BK = 256`, `#157`).
/// Accelerates DFlash-2 `B = 8..16` block drafting with 8 warps/CTA (`2×` SM occupancy).
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 16), 1)`, Block: `(256, 1, 1)`.
export fn dflashGemmQ4kImma16(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma16Direct(
        16,
        false,
        &q4k16d_sa,
        &q4k16d_xs,
        &q4k16d_xm,
        w_base,
        x_q8,
        x_sc,
        null,
        out,
        n_rows,
        k_cols,
        n_tok,
    );
}

var q4k16d_dual_sa: [2 * 16 * 65]u32 addrspace(.shared) = undefined;
var q4k16d_dual_xs: [2 * 8 * 16]f32 addrspace(.shared) = undefined;
var q4k16d_dual_xm: [2 * 8 * 16]f32 addrspace(.shared) = undefined;

/// Fused Dual-matrix (`MLP Gate + Up`) `Q4_K` `IMMA.16832` GEMM (`n0 % 64 == 0`, `#157`).
/// Grid: `(ceil((n0 + n1) / 64), ceil(n_tok / 16), 1)`, Block: `(256, 1, 1)`.
export fn dflashGemmQ4kImma16Dual(
    w0: [*]const u8,
    w1: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    n0: u32,
    n1: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma16DirectDual(
        16,
        false,
        &q4k16d_dual_sa,
        &q4k16d_dual_xs,
        &q4k16d_dual_xm,
        w0,
        w1,
        x_q8,
        x_sc,
        null,
        out0,
        out1,
        n0,
        n1,
        k_cols,
        n_tok,
    );
}

var q4k16d_triple_sa: [2 * 16 * 65]u32 addrspace(.shared) = undefined;
var q4k16d_triple_xs: [2 * 8 * 16]f32 addrspace(.shared) = undefined;
var q4k16d_triple_xm: [2 * 8 * 16]f32 addrspace(.shared) = undefined;

/// Fused Triple-matrix (`Q + K + V`) `Q4_K` `IMMA.16832` GEMM (`n0,n1 % 64 == 0`, `#157`).
/// Grid: `(ceil((n0 + n1 + n2) / 64), ceil(n_tok / 16), 1)`, Block: `(256, 1, 1)`.
export fn dflashGemmQ4kImma16Triple(
    w0: [*]const u8,
    w1: [*]const u8,
    w2: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    out2: [*]f32,
    n0: u32,
    n1: u32,
    n2: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma16DirectTriple(
        16,
        false,
        &q4k16d_triple_sa,
        &q4k16d_triple_xs,
        &q4k16d_triple_xm,
        w0,
        w1,
        w2,
        x_q8,
        x_sc,
        null,
        out0,
        out1,
        out2,
        n0,
        n1,
        n2,
        k_cols,
        n_tok,
    );
}

var q4k64_sa: [64 * 20]u32 addrspace(.shared) = undefined;
var q4k64_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var q4k64_xs: [128]f32 addrspace(.shared) = undefined;
var q4k64_xm: [128]f32 addrspace(.shared) = undefined;
var q4k64_ws: [8 * 64]f32 addrspace(.shared) = undefined;
var q4k64_wm: [8 * 64]f32 addrspace(.shared) = undefined;

/// Native GGUF `Q4_K` `IMMA.16832` INT8 Tensor Core GEMM (`BM = 64, BN = 64, BK = 64`, `#154`).
/// Accelerates DFlash-2 context KV prefill chunks (`n_tok > 16`).
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 64), 1)`, Block: `(128, 1, 1)`.
export fn dflashGemmQ4kImma64(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma(
        .{ .bm = 64, .bn = 64, .stride_u32 = 20, .has_x_sum = false },
        &q4k64_sa,
        &q4k64_sb,
        &q4k64_xs,
        &q4k64_xm,
        &q4k64_ws,
        &q4k64_wm,
        w_base,
        x_q8,
        x_sc,
        null,
        out,
        n_rows,
        k_cols,
        n_tok,
    );
}

// ============================================================================
// 7. Fused SwiGLU + Q8_0 Quantization & In-Place Residual Add
// ============================================================================

/// Fused per-token SwiGLU (`silu(gate) * up`) + block-32 `Q8_0` quantization.
/// Grid: `(n_tok, 1, 1)`, Block: `(256, 1, 1)`.
export fn dflashSwigluQuantQ8(
    gate: [*]const f32,
    up: [*]const f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    inter_dim: u32,
) callconv(.kernel) void {
    ops.elem.swigluQuantQ8Batch(gate, up, out_q8, out_sc, inter_dim);
}

/// In-place elementwise residual addition (`dst[i] += src[i]`).
/// Grid: `(ceil(n_elems / 256), 1, 1)`, Block: `(256, 1, 1)`.
export fn dflashAddResidual(
    dst: [*]f32,
    src: [*]const f32,
    n_elems: u32,
) callconv(.kernel) void {
    ops.elem.addResidualBatch(dst, src, n_elems);
}

// ============================================================================
// 8. Qwen4 mHC Stream-Mean Tap Reduction & Generic 2-Stage GPU Top-16 (`#151`/`#154`)
// ============================================================================

/// Copies one strided `[n_tok, row_stride_f32]` FP32 register (e.g. Qwen4 `cur` entry 0
/// produced by post-layer `hc_gate_mix` / `hc_mix`) into contiguous DFlash-2 tap slot
/// `tap_idx` inside `taps_out` (`[n_tok, num_taps, hidden_size]`).
/// Grid: `(ceil(hidden_size / 256), n_tok, 1)`, Block: `(256, 1, 1)`.
export fn dflashCopyStridedTap(
    src: [*]const f32,
    taps_out: [*]f32,
    row_stride_f32: u32,
    hidden_size: u32,
    tap_idx: u32,
    num_taps: u32,
) callconv(.kernel) void {
    const col: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const tok: u32 = @workGroupId(1);
    if (col >= hidden_size) return;

    const h: usize = hidden_size;
    taps_out[(@as(usize, tok) * num_taps + tap_idx) * h + col] =
        src[@as(usize, tok) * row_stride_f32 + col];
}

/// Collapses Qwen4's 4-stream Hyper-Connection residual `res_hc` (`[n_tok, 4, hidden_size]`)
/// via exact mean `0.25 * (s0 + s1 + s2 + s3)` into contiguous DFlash-2 tap slot `tap_idx`
/// inside `taps_out` (`[n_tok, num_taps, hidden_size]`, `#151`).
/// Grid: `(ceil(hidden_size / 256), n_tok, 1)`, Block: `(256, 1, 1)`.
export fn dflashReduceHcMeanTap(
    res_hc: [*]const f32,
    taps_out: [*]f32,
    hidden_size: u32,
    tap_idx: u32,
    num_taps: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const col: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const tok: u32 = @workGroupId(1);
    if (col >= hidden_size) return;

    const h: usize = hidden_size;
    const base = res_hc + @as(usize, tok) * (4 * h) + col;
    const mean_v: f32 = ((base[0] + base[h]) + (base[2 * h] + base[3 * h])) * 0.25;
    taps_out[(@as(usize, tok) * num_taps + tap_idx) * h + col] = mean_v;
}

var topk16_smem_v: [8]f32 addrspace(.shared) = undefined;
var topk16_smem_i: [8]u32 addrspace(.shared) = undefined;
var topk16_win_i: u32 addrspace(.shared) = undefined;

/// Stage 1 of two-stage GPU Top-16 over vocabulary (`64` CTAs × `16` = `1024` candidates/row).
/// Single `u32` per-thread bitmask supports `vocab_size <= 524,288` with **0 SASS spills**.
/// Grid: `(64, n_tok, 1)`, Block: `(256, 1, 1)`.
export fn dflashTopK16Stage1(
    logits: [*]const f32,
    part_val: [*]f32,
    part_idx: [*]u32,
    vocab_size: u32,
) callconv(.kernel) void {
    const gid: u32 = @workGroupId(0);
    const tok: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0);

    const chunk: u32 = (vocab_size + 63) / 64;
    const start: u32 = gid * chunk;
    const end: u32 = @as(u32, @min(start + chunk, vocab_size));
    const row = logits + @as(usize, tok) * vocab_size;
    const dst_v = part_val + (@as(usize, tok) * 64 + gid) * 16;
    const dst_i = part_idx + (@as(usize, tok) * 64 + gid) * 16;

    var taken_mask: u32 = 0;
    var k: u32 = 0;
    while (k < 16) : (k += 1) {
        var best: ops.reduce_argmax.Top1 = .{ .val = -1.0e30, .idx = 0xFFFF_FFFF };
        var pos: u32 = start + tid;
        var bit: u32 = 1;
        while (pos < end) : ({
            pos += 256;
            bit <<= 1;
        }) {
            if ((taken_mask & bit) == 0) {
                best = ops.reduce_argmax.mergeTop1(best, .{ .val = row[pos], .idx = pos });
            }
        }
        const win = ops.reduce_argmax.blockReduceTop1(8, best, &topk16_smem_v, &topk16_smem_i, tid);
        if (tid == 0) {
            dst_v[k] = win.val;
            dst_i[k] = win.idx;
            topk16_win_i = win.idx;
        }
        barSync();
        const w_idx = topk16_win_i;
        if (w_idx >= start and w_idx < end) {
            const rel: u32 = w_idx - start;
            if ((rel & 255) == tid) {
                const shift: u5 = @intCast(rel >> 8);
                taken_mask |= (@as(u32, 1) << shift);
            }
        }
    }
}

/// Stage 2 of two-stage GPU Top-16: merges `1024` Stage-1 candidates into exact global descending top-16.
/// Grid: `(n_tok, 1, 1)`, Block: `(256, 1, 1)`.
export fn dflashTopK16Stage2(
    part_val: [*]const f32,
    part_idx: [*]const u32,
    out_ids: [*]u32,
    out_vals: [*]f32,
) callconv(.kernel) void {
    const tok: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const pv = part_val + @as(usize, tok) * 1024;
    const pi = part_idx + @as(usize, tok) * 1024;
    const oi = out_ids + @as(usize, tok) * 16;
    const ov = out_vals + @as(usize, tok) * 16;

    var local_v: [4]f32 = undefined;
    var local_i: [4]u32 = undefined;
    inline for (0..4) |j| {
        const off: u32 = @as(u32, @intCast(j)) * 256 + tid;
        local_v[j] = pv[off];
        local_i[j] = pi[off];
    }

    var k: u32 = 0;
    while (k < 16) : (k += 1) {
        var best: ops.reduce_argmax.Top1 = .{ .val = -1.0e30, .idx = 0xFFFF_FFFF };
        inline for (0..4) |j| {
            best = ops.reduce_argmax.mergeTop1(best, .{ .val = local_v[j], .idx = local_i[j] });
        }
        const win = ops.reduce_argmax.blockReduceTop1(8, best, &topk16_smem_v, &topk16_smem_i, tid);
        if (tid == 0) {
            ov[k] = win.val;
            oi[k] = win.idx;
            topk16_win_i = win.idx;
        }
        barSync();
        const w_idx = topk16_win_i;
        inline for (0..4) |j| {
            if (local_i[j] == w_idx) {
                local_v[j] = -1.0e30;
                local_i[j] = 0xFFFF_FFFF;
            }
        }
    }
}
