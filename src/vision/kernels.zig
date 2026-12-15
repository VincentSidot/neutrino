//! Pure-Zig NVPTX (`sm_86`) GPU kernels for the Qwen3-VL / Qwen4 ViT vision
//! encoder (`mmproj-BF16.gguf`).
//!
//! Kernels exported:
//! - `vision_patch_embed`: fused temporal-merged Conv3D (`w0 + w1`), patch bias,
//!   bilinear `align_corners` position embedding interpolation, and `2x2`
//!   spatial-merge reordering.
//! - `vision_layernorm`: standard LayerNorm (`eps = 1e-6`) with weight + bias.
//! - `vision_gemm_bf16`: TF32 Tensor Core (`mma.sync.aligned.m16n8k8`) GEMM
//!   with optional bias, GELU (tanh), or residual add epilogue.
//! - `vision_quant_act_rht`: fused block-128 Randomized Hadamard Transform
//!   (`RHT128`, orthogonal `H_128 D`) + dynamic per-row symmetric INT8
//!   activation quantization (`f32 -> i8 + f32 scale`).
//! - `vision_gemm_int8_imma`: INT8 Tensor Core (`mma.sync.aligned.m16n8k32`,
//!   142 TOPS on sm_86) GEMM with fused per-row dequant + bias + GELU/residual.
//! - `vision_rope_2d`: in-place Qwen3-VL 2D Vision RoPE on fused QKV (`d_head=72`).
//! - `vision_flash_attn`: O(N)-VRAM online-softmax FlashAttention (`d_head=72`).
//! - `vision_nv12_resize_normalize_qwen3_vl`: fused NV12 -> ROI crop -> bilinear
//!   resize -> Qwen3-VL CHW normalization directly into `d_chw` (`#82`).
//! - `vision_rgb_resize_normalize_qwen3_vl`: fused RGB8 -> ROI crop -> bilinear
//!   resize -> Qwen3-VL CHW normalization directly into `d_chw` (`#82`).

const std = @import("std");
const builtin = @import("builtin");
const prim = @import("prim");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/vision/kernels.zig is compiled for nvptx64 only");
    }
}

const barSync = prim.barSync;
const shflBflyF32 = prim.shflBflyF32;
const warpSum = prim.warpSum;
const warpMax = prim.warpMax;
const fastExp = prim.fastExp;
const fastSin = prim.fastSin;
const fastCos = prim.fastCos;
const geluTanh = prim.geluTanh;

// ============================================================================
// 1. Fused patch Conv3D (w0 + w1) + bias + bilinear pos_embd + 2x2 merge order
// ============================================================================
//
// Grid: (n_patches, 1, 1), Block: (256, 1, 1).
// `chw`: [3, H, W] normalised f32 pixels (`H = ny*32, W = nx*32`).
// `w0`, `w1`: [d_embd, 3, 16, 16] f32 (`v.patch_embd.weight`, `v.patch_embd.weight.1`).
// `bias`: [d_embd] f32 (`v.patch_embd.bias`).
// `pos_embd`: [pos_grid * pos_grid, d_embd] f32 (`v.position_embd.weight`, `pos_grid = 48`).
// `out`: [n_patches, d_embd] f32 in 2x2 spatial-merge order.

var patch_smem: [3 * 16 * 16]f32 addrspace(.shared) = undefined;

export fn visionPatchEmbed(
    chw: [*]const f32,
    w0: [*]const f32,
    w1: [*]const f32,
    bias: [*]const f32,
    pos_embd: [*]const f32,
    out: [*]f32,
    nx: u32,
    ny: u32,
    d_embd: u32,
    pos_grid: u32,
) callconv(.kernel) void {
    const p: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const n_px: u32 = nx * 2;
    const n_py: u32 = ny * 2;
    const width: u32 = n_px * 16;
    const height: u32 = n_py * 16;
    const plane: usize = @as(usize, width) * height;

    // Decode 2x2 spatial-merge order into raster (py, px).
    const blk: u32 = p >> 2;
    const sub: u32 = p & 3;
    const ty: u32 = blk / nx;
    const tx: u32 = blk % nx;
    const py: u32 = ty * 2 + (sub >> 1);
    const px: u32 = tx * 2 + (sub & 1);

    // Stage the 3x16x16 = 768 floats of this patch into SMEM.
    var i: u32 = tid;
    while (i < 768) : (i += 256) {
        const ch: u32 = i >> 8; // / 256
        const rem: u32 = i & 255;
        const kh: u32 = rem >> 4;
        const kw: u32 = rem & 15;
        const y: u32 = py * 16 + kh;
        const x: u32 = px * 16 + kw;
        patch_smem[i] = chw[@as(usize, ch) * plane + @as(usize, y) * width + x];
    }
    barSync();

    // Bilinear align_corners coordinates into `pos_embd` (pos_grid x pos_grid).
    const pg_m1: f32 = @floatFromInt(pos_grid - 1);
    const y_src: f32 = if (n_py > 1) (@as(f32, @floatFromInt(py)) * pg_m1) / @as(f32, @floatFromInt(n_py - 1)) else 0.0;
    const x_src: f32 = if (n_px > 1) (@as(f32, @floatFromInt(px)) * pg_m1) / @as(f32, @floatFromInt(n_px - 1)) else 0.0;
    const y0: u32 = @min(@as(u32, @intFromFloat(@floor(y_src))), pos_grid - 1);
    const x0: u32 = @min(@as(u32, @intFromFloat(@floor(x_src))), pos_grid - 1);
    const y1: u32 = @min(y0 + 1, pos_grid - 1);
    const x1: u32 = @min(x0 + 1, pos_grid - 1);
    const wy: f32 = y_src - @as(f32, @floatFromInt(y0));
    const wx: f32 = x_src - @as(f32, @floatFromInt(x0));
    const w00: f32 = (1.0 - wy) * (1.0 - wx);
    const w01: f32 = (1.0 - wy) * wx;
    const w10: f32 = wy * (1.0 - wx);
    const w11: f32 = wy * wx;

    const p00: usize = (@as(usize, y0) * pos_grid + x0) * d_embd;
    const p01: usize = (@as(usize, y0) * pos_grid + x1) * d_embd;
    const p10: usize = (@as(usize, y1) * pos_grid + x0) * d_embd;
    const p11: usize = (@as(usize, y1) * pos_grid + x1) * d_embd;

    const out_row = out + @as(usize, p) * d_embd;
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    // One warp per output channel so adjacent lanes read contiguous `w0`/`w1` elements (coalesced L2 hits).
    var c: u32 = warp;
    while (c < d_embd) : (c += 8) {
        const w_off: usize = @as(usize, c) * 768;
        const w0_row = w0 + w_off;
        const w1_row = w1 + w_off;
        var acc: f32 = 0.0;
        var k: u32 = lane;
        while (k < 768) : (k += 32) {
            acc = @mulAdd(f32, patch_smem[k], w0_row[k] + w1_row[k], acc);
        }
        const sum = warpSum(acc);
        if (lane == 0) {
            const pos_val =
                w00 * pos_embd[p00 + c] +
                w01 * pos_embd[p01 + c] +
                w10 * pos_embd[p10 + c] +
                w11 * pos_embd[p11 + c];
            out_row[c] = sum + bias[c] + pos_val;
        }
    }
}

// ============================================================================
// 2. Standard LayerNorm (eps = 1e-6, weight + bias)
// ============================================================================
//
// Grid: (n_rows, 1, 1), Block: (256, 1, 1).

var ln_smem: [8]f32 addrspace(.shared) = undefined;

export fn visionLayerNorm(
    x: [*]const f32,
    weight: [*]const f32,
    bias: [*]const f32,
    out: [*]f32,
    d: u32,
    eps: f32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src = x + @as(usize, row) * d;
    const dst = out + @as(usize, row) * d;

    // Pass 1: mean
    var sum: f32 = 0.0;
    var i: u32 = tid;
    while (i < d) : (i += 256) {
        sum += src[i];
    }
    sum = warpSum(sum);
    if (lane == 0) ln_smem[warp] = sum;
    barSync();
    var total_sum: f32 = if (tid < 8) ln_smem[tid] else 0.0;
    if (warp == 0) {
        total_sum = warpSum(total_sum);
        if (lane == 0) ln_smem[0] = total_sum / @as(f32, @floatFromInt(d));
    }
    barSync();
    const mean: f32 = ln_smem[0];

    // Pass 2: variance
    var var_sum: f32 = 0.0;
    i = tid;
    while (i < d) : (i += 256) {
        const diff = src[i] - mean;
        var_sum = @mulAdd(f32, diff, diff, var_sum);
    }
    var_sum = warpSum(var_sum);
    if (lane == 0) ln_smem[warp] = var_sum;
    barSync();
    var total_var: f32 = if (tid < 8) ln_smem[tid] else 0.0;
    if (warp == 0) {
        total_var = warpSum(total_var);
        if (lane == 0) ln_smem[0] = 1.0 / @sqrt(total_var / @as(f32, @floatFromInt(d)) + eps);
    }
    barSync();
    const inv_std: f32 = ln_smem[0];

    // Pass 3: normalise + affine
    i = tid;
    while (i < d) : (i += 256) {
        dst[i] = (src[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

inline fn f32ToTf32(x: f32) u32 {
    return asm volatile ("cvt.rna.tf32.f32 %[out], %[in];"
        : [out] "=r" (-> u32),
        : [in] "f" (x),
    );
}

// ============================================================================
// 3. TF32 Tensor Core GEMM (`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`)
// ============================================================================
//
// Computes Y[N, M] = epilogue(X[N, K] @ W[M, K]^T + bias[M], residual[N, M])
// - X: [N, K] f32 (rounded to TF32: 10-bit mantissa + 8-bit exponent, 8x
//   finer than BF16 activation rounding so 27-layer ViT matches cuBLAS F32/TF32!)
// - W: [M, K] bf16 (stored as u16; exact lossless lift `(u32)w << 16` into TF32)
// - bias: [M] f32
// - residual: [N, M] f32 (used only when `epilogue == 2`)
// - epilogue: 0 = bias only, 1 = bias + GELU(tanh), 2 = bias + residual
//
// Tile: BM = 64 (rows of X / N), BN = 64 (rows of W / M), BK = 16.
// Block: 128 threads = 4 warps (2x2 warp grid, each warp computes 32x32 = 2x4 m16n8 tiles).
// Grid: (ceil(M / 64), ceil(N / 64), 1).
// Requirement: K % 8 == 0, M % 8 == 0.

const gemm_bm: u32 = 64;
const gemm_bn: u32 = 64;
const gemm_bk: u32 = 16;
const gemm_stride: u32 = 20; // +4 u32 padding eliminates shared-memory bank conflicts

var gemm_sa: [gemm_bm * gemm_stride]u32 addrspace(.shared) = undefined;
var gemm_sb: [gemm_bn * gemm_stride]u32 addrspace(.shared) = undefined;

export fn visionGemmBf16(
    x: [*]const f32,
    w: [*]const u16,
    bias: [*]const f32,
    residual: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    m_cols: u32,
    k_dim: u32,
    epilogue: u32,
) callconv(.kernel) void {
    const cta_n: u32 = @workGroupId(0) * gemm_bn; // output channel tile base (M)
    const cta_m: u32 = @workGroupId(1) * gemm_bm; // token row tile base (N)
    const tid: u32 = @workItemId(0); // 0..127
    const warp_id: u32 = tid >> 5; // 0..3
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * 32; // 0 or 32
    const warp_n: u32 = (warp_id & 1) * 32; // 0 or 32

    const group: u32 = lane >> 2; // 0..7
    const tid4: u32 = lane & 3; // 0..3

    // 2 (m) x 4 (n) m16n8 accumulators = 32 f32 registers per thread.
    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var k_base: u32 = 0;
    while (k_base < k_dim) : (k_base += gemm_bk) {
        // Cooperatively load sA[64][16] (f32 -> tf32) and sB[64][16] (bf16 -> f32/tf32).
        // 64 * 16 = 1024 elements / 128 threads = 8 elements per thread.
        var idx: u32 = tid;
        while (idx < gemm_bm * gemm_bk) : (idx += 128) {
            const r = idx >> 4; // 0..63
            const c = idx & 15; // 0..15
            const gr = cta_m + r;
            const gc = k_base + c;
            gemm_sa[r * gemm_stride + c] = if (gr < n_rows and gc < k_dim)
                f32ToTf32(x[@as(usize, gr) * k_dim + gc])
            else
                0;

            const wn = cta_n + r;
            gemm_sb[r * gemm_stride + c] = if (wn < m_cols and gc < k_dim)
                @as(u32, w[@as(usize, wn) * k_dim + gc]) << 16
            else
                0;
        }
        barSync();

        // Two k8 MMA waves per k16 SMEM tile.
        inline for (0..2) |ks| {
            const k_off: u32 = @as(u32, @intCast(ks)) * 8;
            const col0: u32 = k_off + tid4;
            const col1: u32 = col0 + 4;

            var a_frag: [2][4]u32 = undefined;
            inline for (0..2) |mi| {
                const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                const r1 = r0 + 8;
                a_frag[mi][0] = gemm_sa[r0 * gemm_stride + col0];
                a_frag[mi][1] = gemm_sa[r1 * gemm_stride + col0];
                a_frag[mi][2] = gemm_sa[r0 * gemm_stride + col1];
                a_frag[mi][3] = gemm_sa[r1 * gemm_stride + col1];
            }

            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = gemm_sb[n0 * gemm_stride + col0];
                const b1 = gemm_sb[n0 * gemm_stride + col1];
                inline for (0..2) |mi| {
                    var d0 = acc[mi][ni][0];
                    var d1 = acc[mi][ni][1];
                    var d2 = acc[mi][ni][2];
                    var d3 = acc[mi][ni][3];
                    asm volatile ("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 " ++
                            "{%[d0], %[d1], %[d2], %[d3]}, " ++
                            "{%[a0], %[a1], %[a2], %[a3]}, " ++
                            "{%[b0], %[b1]}, " ++
                            "{%[c0], %[c1], %[c2], %[c3]};"
                        : [d0] "=f" (d0),
                          [d1] "=f" (d1),
                          [d2] "=f" (d2),
                          [d3] "=f" (d3),
                        : [a0] "r" (a_frag[mi][0]),
                          [a1] "r" (a_frag[mi][1]),
                          [a2] "r" (a_frag[mi][2]),
                          [a3] "r" (a_frag[mi][3]),
                          [b0] "r" (b0),
                          [b1] "r" (b1),
                          [c0] "f" (d0),
                          [c1] "f" (d1),
                          [c2] "f" (d2),
                          [c3] "f" (d3),
                    );
                    acc[mi][ni][0] = d0;
                    acc[mi][ni][1] = d1;
                    acc[mi][ni][2] = d2;
                    acc[mi][ni][3] = d3;
                }
            }
        }
        barSync();
    }

    // Store output tile with bias + optional GELU / residual add.
    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            const b0_val = if (c0 < m_cols) bias[c0] else 0.0;
            const b1_val = if (c1 < m_cols) bias[c1] else 0.0;

            if (r0 < n_rows) {
                const row_off = @as(usize, r0) * m_cols;
                if (c0 < m_cols) {
                    var v = acc[mi][ni][0] + b0_val;
                    if (epilogue == 1) v = geluTanh(v) else if (epilogue == 2) v += residual[row_off + c0];
                    out[row_off + c0] = v;
                }
                if (c1 < m_cols) {
                    var v = acc[mi][ni][1] + b1_val;
                    if (epilogue == 1) v = geluTanh(v) else if (epilogue == 2) v += residual[row_off + c1];
                    out[row_off + c1] = v;
                }
            }
            if (r1 < n_rows) {
                const row_off = @as(usize, r1) * m_cols;
                if (c0 < m_cols) {
                    var v = acc[mi][ni][2] + b0_val;
                    if (epilogue == 1) v = geluTanh(v) else if (epilogue == 2) v += residual[row_off + c0];
                    out[row_off + c0] = v;
                }
                if (c1 < m_cols) {
                    var v = acc[mi][ni][3] + b1_val;
                    if (epilogue == 1) v = geluTanh(v) else if (epilogue == 2) v += residual[row_off + c1];
                    out[row_off + c1] = v;
                }
            }
        }
    }
}

// ============================================================================
// 4. Qwen3-VL 2D Vision RoPE (`GGML_ROPE_TYPE_VISION`, `d_head = 72`)
// ============================================================================
//
// Grid: (n_patches, 1, 1), Block: (256, 1, 1).
// `qkv`: [n_patches, 3 * n_head * 72] f32 (`[Q | K | V]` per patch).
// Rotates Q and K in-place: first 18 pairs use `py`, next 18 pairs use `px`,
// pairing `(ic, ic + 36)` for `ic in 0..36`, `freq_base = 10000.0`.

const vision_inv_freqs = blk: {
    @setEvalBranchQuota(20_000);
    var tab: [18]f32 = undefined;
    for (0..18) |i| {
        const exp: f64 = -@as(f64, @floatFromInt(i)) / 18.0;
        tab[i] = @floatCast(std.math.pow(f64, 10000.0, exp));
    }
    break :blk tab;
};

export fn visionRope2d(
    qkv: [*]f32,
    nx: u32,
    n_head: u32,
) callconv(.kernel) void {
    const p: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const d_head: u32 = 72;
    const half_d: u32 = 36;
    const d_embd: u32 = n_head * d_head;

    const blk: u32 = p >> 2;
    const sub: u32 = p & 3;
    const py: f32 = @floatFromInt((blk / nx) * 2 + (sub >> 1));
    const px: f32 = @floatFromInt((blk % nx) * 2 + (sub & 1));

    const q_row = qkv + @as(usize, p) * (3 * d_embd);
    const k_row = q_row + d_embd;

    const total_pairs: u32 = n_head * half_d;
    var idx: u32 = tid;
    while (idx < total_pairs) : (idx += 256) {
        const h: u32 = idx / half_d;
        const ic: u32 = idx % half_d;
        const coord: f32 = if (ic < 18) py else px;
        const freq_idx: u32 = if (ic < 18) ic else ic - 18;
        const theta: f32 = coord * vision_inv_freqs[freq_idx];
        const c = fastCos(theta);
        const s = fastSin(theta);

        const off0: usize = @as(usize, h) * d_head + ic;
        const off1: usize = off0 + half_d;

        const q0 = q_row[off0];
        const q1 = q_row[off1];
        q_row[off0] = @mulAdd(f32, q0, c, -q1 * s);
        q_row[off1] = @mulAdd(f32, q0, s, q1 * c);

        const k0 = k_row[off0];
        const k1 = k_row[off1];
        k_row[off0] = @mulAdd(f32, k0, c, -k1 * s);
        k_row[off1] = @mulAdd(f32, k0, s, k1 * c);
    }
}

// ============================================================================
// 5. Bidirectional Tensor Core FlashAttention (`d_head = 72`, FP16 HMMA.16816)
// ============================================================================
//
// Grid: (ceil(n_patches / 64), n_head, 1), Block: (128, 1, 1) (4 warps x 16 Q rows = 64 Q rows).
// `qkv`: [n_patches, 3 * d_embd] f32 (`Q` at 0, `K` at d_embd, `V` at 2*d_embd).
// `out`: [n_patches, d_embd] f32.
// Uses `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (71 TFLOP/s on sm_86,
// 10-bit mantissa = 8x finer than BF16) for both `Q @ K^T` (`D=72` zero-padded
// to `80 = 5*16`) and `P @ V` (`9*8 = 72` exact), with zero SMEM for `P`.

inline fn f32x2ToF16x2(lo: f32, hi: f32) u32 {
    const clo = std.math.clamp(lo, -65000.0, 65000.0);
    const chi = std.math.clamp(hi, -65000.0, 65000.0);
    return asm volatile ("cvt.rn.f16x2.f32 %[out], %[hi], %[lo];"
        : [out] "=r" (-> u32),
        : [hi] "f" (chi),
          [lo] "f" (clo),
    );
}

inline fn hmma16816F16Acc(acc: *[4]f32, a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) void {
    var d0 = acc[0];
    var d1 = acc[1];
    var d2 = acc[2];
    var d3 = acc[3];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " ++
            "{%[d0], %[d1], %[d2], %[d3]}, " ++
            "{%[a0], %[a1], %[a2], %[a3]}, " ++
            "{%[b0], %[b1]}, " ++
            "{%[c0], %[c1], %[c2], %[c3]};"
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

const fa_d: u32 = 72;
const fa_d_u32: u32 = 36; // 72 bf16 = 36 u32
const fa_d_pad_u32: u32 = 40; // 80 bf16 = 5x k16 waves
const fa_q_stride: u32 = 44; // +4 u32 padding -> 0 bank conflicts
const fa_bq: u32 = 64; // 4 warps x 16 rows
const fa_bkv: u32 = 32; // 4x n8 tiles = 2x k16 waves
const fa_vt_stride: u32 = 20; // 16 u32 (32 bf16) + 4 u32 padding -> 0 bank conflicts

var fa_sq: [fa_bq * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_sk: [fa_bkv * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_svt: [fa_d * fa_vt_stride]u32 addrspace(.shared) = undefined;

export fn visionFlashAttn(
    qkv: [*]const f32,
    out: [*]f32,
    n_patches: u32,
    n_head: u32,
    scale: f32,
) callconv(.kernel) void {
    const q_tile: u32 = @workGroupId(0) * fa_bq;
    const head: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5; // 0..3
    const lane: u32 = tid & 31;
    const group: u32 = lane >> 2; // 0..7
    const tid4: u32 = lane & 3; // 0..3

    const d_embd: u32 = n_head * fa_d;
    const qkv_stride: usize = @as(usize, 3) * d_embd;
    const h_off: usize = @as(usize, head) * fa_d;

    // 1. Stage Q[64, 72] -> fa_sq[64][44] as packed bf16x2 (cols 36..39 zero-padded).
    var idx: u32 = tid;
    while (idx < fa_bq * fa_d_pad_u32) : (idx += 128) {
        const r = idx / fa_d_pad_u32;
        const c = idx % fa_d_pad_u32;
        const q_row = q_tile + r;
        var packed_q: u32 = 0;
        if (c < fa_d_u32 and q_row < n_patches) {
            const base = @as(usize, q_row) * qkv_stride + h_off + c * 2;
            packed_q = f32x2ToF16x2(qkv[base], qkv[base + 1]);
        }
        fa_sq[r * fa_q_stride + c] = packed_q;
    }
    barSync();

    const wr0: u32 = warp * 16 + group;
    const wr1: u32 = wr0 + 8;

    var row_max0: f32 = -1e30;
    var row_max1: f32 = -1e30;
    var row_sum0: f32 = 0.0;
    var row_sum1: f32 = 0.0;
    var out_acc: [9][4]f32 = @splat(@splat(0.0));

    var kv_base: u32 = 0;
    while (kv_base < n_patches) : (kv_base += fa_bkv) {
        // 2a. Stage K[32, 72] -> fa_sk[32][44] as packed bf16x2.
        var ki: u32 = tid;
        while (ki < fa_bkv * fa_d_pad_u32) : (ki += 128) {
            const r = ki / fa_d_pad_u32;
            const c = ki % fa_d_pad_u32;
            const kv_row = kv_base + r;
            var packed_k: u32 = 0;
            if (c < fa_d_u32 and kv_row < n_patches) {
                const base = @as(usize, kv_row) * qkv_stride + d_embd + h_off + c * 2;
                packed_k = f32x2ToF16x2(qkv[base], qkv[base + 1]);
            }
            fa_sk[r * fa_q_stride + c] = packed_k;
        }

        // 2b. Stage transposed V[32, 72] -> fa_svt[72][20] (16 u32 bf16x2 along KV).
        var vi: u32 = tid;
        while (vi < fa_d * 16) : (vi += 128) {
            const d_i = vi >> 4; // 0..71
            const kv2 = vi & 15; // 0..15
            const kv0 = kv_base + kv2 * 2;
            const kv1 = kv0 + 1;
            const v0: f32 = if (kv0 < n_patches) qkv[@as(usize, kv0) * qkv_stride + 2 * d_embd + h_off + d_i] else 0.0;
            const v1: f32 = if (kv1 < n_patches) qkv[@as(usize, kv1) * qkv_stride + 2 * d_embd + h_off + d_i] else 0.0;
            fa_svt[d_i * fa_vt_stride + kv2] = f32x2ToF16x2(v0, v1);
        }
        barSync();

        // 2c. Scores S[16, 32] = Q[16, 80] @ K[32, 80]^T via 5x4 HMMA.16816.
        var s_acc: [4][4]f32 = @splat(@splat(0.0));
        inline for (0..5) |ks| {
            const col0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            const a0 = fa_sq[wr0 * fa_q_stride + col0];
            const a1 = fa_sq[wr1 * fa_q_stride + col0];
            const a2 = fa_sq[wr0 * fa_q_stride + col1];
            const a3 = fa_sq[wr1 * fa_q_stride + col1];
            inline for (0..4) |ni| {
                const kr = @as(u32, @intCast(ni)) * 8 + group;
                const b0 = fa_sk[kr * fa_q_stride + col0];
                const b1 = fa_sk[kr * fa_q_stride + col1];
                hmma16816F16Acc(&s_acc[ni], a0, a1, a2, a3, b0, b1);
            }
        }

        // 2d. Scale, mask OOB KV columns, and run register-only online softmax.
        var lmax0: f32 = -1e30;
        var lmax1: f32 = -1e30;
        inline for (0..4) |ni| {
            const c0 = kv_base + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            const v0 = if (c0 < n_patches) s_acc[ni][0] * scale else -1e30;
            const v1 = if (c1 < n_patches) s_acc[ni][1] * scale else -1e30;
            const v2 = if (c0 < n_patches) s_acc[ni][2] * scale else -1e30;
            const v3 = if (c1 < n_patches) s_acc[ni][3] * scale else -1e30;
            s_acc[ni][0] = v0;
            s_acc[ni][1] = v1;
            s_acc[ni][2] = v2;
            s_acc[ni][3] = v3;
            lmax0 = @max(lmax0, @max(v0, v1));
            lmax1 = @max(lmax1, @max(v2, v3));
        }
        lmax0 = @max(lmax0, shflBflyF32(lmax0, 1));
        lmax0 = @max(lmax0, shflBflyF32(lmax0, 2));
        lmax1 = @max(lmax1, shflBflyF32(lmax1, 1));
        lmax1 = @max(lmax1, shflBflyF32(lmax1, 2));

        const new_max0 = @max(row_max0, lmax0);
        const new_max1 = @max(row_max1, lmax1);
        const rescale0 = fastExp(row_max0 - new_max0);
        const rescale1 = fastExp(row_max1 - new_max1);

        inline for (0..9) |di| {
            out_acc[di][0] *= rescale0;
            out_acc[di][1] *= rescale0;
            out_acc[di][2] *= rescale1;
            out_acc[di][3] *= rescale1;
        }

        var lsum0: f32 = 0.0;
        var lsum1: f32 = 0.0;
        var p_frag: [2][4]u32 = undefined;
        inline for (0..4) |ni| {
            const c0 = kv_base + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            const p0: f32 = if (c0 < n_patches) fastExp(s_acc[ni][0] - new_max0) else 0.0;
            const p1: f32 = if (c1 < n_patches) fastExp(s_acc[ni][1] - new_max0) else 0.0;
            const p2: f32 = if (c0 < n_patches) fastExp(s_acc[ni][2] - new_max1) else 0.0;
            const p3: f32 = if (c1 < n_patches) fastExp(s_acc[ni][3] - new_max1) else 0.0;
            lsum0 += p0 + p1;
            lsum1 += p2 + p3;
            const w_i = ni >> 1;
            const half_i = (ni & 1) * 2;
            p_frag[w_i][half_i + 0] = f32x2ToF16x2(p0, p1);
            p_frag[w_i][half_i + 1] = f32x2ToF16x2(p2, p3);
        }
        lsum0 += shflBflyF32(lsum0, 1);
        lsum0 += shflBflyF32(lsum0, 2);
        lsum1 += shflBflyF32(lsum1, 1);
        lsum1 += shflBflyF32(lsum1, 2);

        row_sum0 = row_sum0 * rescale0 + lsum0;
        row_sum1 = row_sum1 * rescale1 + lsum1;
        row_max0 = new_max0;
        row_max1 = new_max1;

        // 2e. Output O[16, 72] += P[16, 32] @ V[32, 72] via 2x9 HMMA.16816.
        inline for (0..2) |w_i| {
            const col0: u32 = @as(u32, @intCast(w_i)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            const a0 = p_frag[w_i][0];
            const a1 = p_frag[w_i][1];
            const a2 = p_frag[w_i][2];
            const a3 = p_frag[w_i][3];
            inline for (0..9) |di| {
                const d_row = @as(u32, @intCast(di)) * 8 + group;
                const b0 = fa_svt[d_row * fa_vt_stride + col0];
                const b1 = fa_svt[d_row * fa_vt_stride + col1];
                hmma16816F16Acc(&out_acc[di], a0, a1, a2, a3, b0, b1);
            }
        }
        barSync();
    }

    // 3. Normalize and store O[16, 72].
    const gr0 = q_tile + wr0;
    const gr1 = q_tile + wr1;
    const inv_sum0: f32 = if (row_sum0 > 0.0) 1.0 / row_sum0 else 0.0;
    const inv_sum1: f32 = if (row_sum1 > 0.0) 1.0 / row_sum1 else 0.0;
    inline for (0..9) |di| {
        const c0 = @as(u32, @intCast(di)) * 8 + tid4 * 2;
        const c1 = c0 + 1;
        if (gr0 < n_patches) {
            const dst0 = out + @as(usize, gr0) * d_embd + h_off;
            dst0[c0] = out_acc[di][0] * inv_sum0;
            dst0[c1] = out_acc[di][1] * inv_sum0;
        }
        if (gr1 < n_patches) {
            const dst1 = out + @as(usize, gr1) * d_embd + h_off;
            dst1[c0] = out_acc[di][2] * inv_sum1;
            dst1[c1] = out_acc[di][3] * inv_sum1;
        }
    }
}

// ============================================================================
// 6. Block-128 Randomized Hadamard Transform (`RHT128`) + Per-Block INT8 Quant
// ============================================================================
//
// Applies orthogonal block-128 rotation `v' = (1 / sqrt(128)) * FWHT_128(D * v)`
// (matching CPU weight packing so `(X R)(W R)^T = X (R R^T) W^T = X W^T`) and
// quantizes EACH 128-element block independently (`Q8_128`) in a single pass
// with 0 bytes of shared memory and 0 block barriers!
//
// Grid: (n_rows, 1, 1), Block: (256, 1, 1) (8 warps per row).
// `x`: [n_rows, k_dim] f32
// `out_q`: [n_rows, k_pad / 4] u32 (packed 4x i8, `k_pad` multiple of 128)
// `out_scale`: [n_rows, k_pad / 128] f32 (`blk_max / 127.0`)
// `do_rht`: 0 = plain per-block-128 INT8, 1 = RHT128 + per-block-128 INT8

const rht128_signs: [128]f32 = blk: {
    var out: [128]f32 = undefined;
    var state: u32 = 0x5649_534E; // "VISN"
    for (&out) |*dst| {
        state = state *% 1664525 +% 1013904223;
        dst.* = if ((state >> 31) == 0) 1.0 else -1.0;
    }
    break :blk out;
};

const inv_sqrt_128: f32 = 1.0 / @sqrt(128.0);

inline fn fwht4(v: *[4]f32) void {
    const a0 = v[0] + v[1];
    const a1 = v[0] - v[1];
    const a2 = v[2] + v[3];
    const a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
}

inline fn rht128Warp(v: *[4]f32, lane: u32) void {
    const base = lane * 4;
    inline for (0..4) |i| v[i] *= rht128_signs[base + i];
    fwht4(v);
    comptime var mask: u32 = 1;
    inline while (mask < 32) : (mask *= 2) {
        const neg = (lane & mask) != 0;
        const s: f32 = if (neg) -1.0 else 1.0;
        inline for (0..4) |i| {
            const bits: u32 = @bitCast(v[i]);
            const peer_bits = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                : [out] "=r" (-> u32),
                : [in] "r" (bits),
                  [mask] "r" (mask),
            );
            const peer: f32 = @bitCast(peer_bits);
            v[i] = @mulAdd(f32, s, v[i], peer);
        }
    }
    inline for (0..4) |i| v[i] *= inv_sqrt_128;
}

inline fn quantI8Byte(val: f32, inv_scale: f32) u32 {
    const clamped = std.math.clamp(@round(val * inv_scale), -127.0, 127.0);
    const q: i8 = @intFromFloat(clamped);
    return @as(u32, @as(u8, @bitCast(q)));
}

export fn visionQuantActRht(
    x: [*]const f32,
    out_q: [*]align(16) u32,
    out_scale: [*]f32,
    k_dim: u32,
    k_pad: u32,
    do_rht: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src = x + @as(usize, row) * k_dim;
    const n_blocks: u32 = k_pad >> 7;
    const dst = out_q + @as(usize, row) * (k_pad >> 2);
    const dst_s = out_scale + @as(usize, row) * n_blocks;

    var blk_idx: u32 = warp;
    while (blk_idx < n_blocks) : (blk_idx += 8) {
        const base: u32 = blk_idx * 128 + lane * 4;
        var v: [4]f32 = undefined;
        inline for (0..4) |i| {
            const c = base + @as(u32, @intCast(i));
            v[i] = if (c < k_dim) src[c] else 0.0;
        }
        if (do_rht != 0) {
            rht128Warp(&v, lane);
        }
        var lane_max: f32 = @max(@abs(v[0]), @abs(v[1]));
        lane_max = @max(lane_max, @max(@abs(v[2]), @abs(v[3])));
        const blk_max = warpMax(lane_max);
        const scale: f32 = if (blk_max > 0.0) blk_max / 127.0 else 1.0;
        const inv_scale: f32 = if (blk_max > 0.0) 127.0 / blk_max else 0.0;
        if (lane == 0) dst_s[blk_idx] = scale;

        const p0 = quantI8Byte(v[0], inv_scale);
        const p1 = quantI8Byte(v[1], inv_scale);
        const p2 = quantI8Byte(v[2], inv_scale);
        const p3 = quantI8Byte(v[3], inv_scale);
        dst[blk_idx * 32 + lane] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
}

// ============================================================================
// 7. INT8 Tensor Core GEMM (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)
// ============================================================================
//
// Computes Y[N, M] = epilogue(sum_b (X_q[b] @ W_q[b]^T) * x_scale[n, b] * w_scale[m, b] + bias[m], residual)
// where each `b` is one 128-element `RHT128` block (two k64 SMEM tiles = 4 k32 IMMA waves).
// Tile: BM = 64 (N), BN = 128 (M), BK = 64 bytes (= 16 u32 = 2x k32 IMMA waves).
// Block: 256 threads = 8 warps (2x4 warp grid; each warp computes 32x32 = 2x4 m16n8 tiles).
// Grid: (ceil(M / 128), ceil(N / 64), 1).
// Requirement: `k_pad` is a multiple of 128 (guarantees 16-byte aligned rows for LDG.E.128).

const imma_bm: u32 = 64;
const imma_bn: u32 = 128;
const imma_stride_u32: u32 = 20; // +4 u32 padding -> 0 bank conflicts on 32 banks

var imma_sa: [imma_bm * imma_stride_u32]u32 addrspace(.shared) = undefined;
var imma_sb: [imma_bn * imma_stride_u32]u32 addrspace(.shared) = undefined;
var imma_xs: [imma_bm]f32 addrspace(.shared) = undefined;
var imma_ws: [imma_bn]f32 addrspace(.shared) = undefined;

export fn visionGemmInt8Imma(
    x_q: [*]align(16) const u32,
    x_scale: [*]const f32,
    w_q: [*]align(16) const u32,
    w_scale: [*]const f32,
    bias: [*]const f32,
    residual: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    m_cols: u32,
    k_pad: u32,
    epilogue: u32,
) callconv(.kernel) void {
    const cta_n: u32 = @workGroupId(0) * imma_bn;
    const cta_m: u32 = @workGroupId(1) * imma_bm;
    const tid: u32 = @workItemId(0); // 0..255
    const warp_id: u32 = tid >> 5; // 0..7
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 2) * 32; // 0 or 32
    const warp_n: u32 = (warp_id & 3) * 32; // 0, 32, 64, 96

    const group: u32 = lane >> 2; // 0..7
    const tid4: u32 = lane & 3; // 0..3

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(x_q);
    const w_v4: [*]const V4 = @ptrCast(w_q);
    const k_v4: u32 = k_pad >> 4; // 16 bytes per V4
    const n_blocks: u32 = k_pad >> 7; // 128 bytes per RHT128 block

    const ar: u32 = tid >> 2; // 0..63
    const ac4: u32 = tid & 3; // 0..3
    const gr: u32 = cta_m + ar;

    // 2 (m) x 4 (n) m16n8 f32 running accumulators across blocks.
    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var blk_idx: u32 = 0;
    while (blk_idx < n_blocks) : (blk_idx += 1) {
        // Stage per-block-128 scales for the 64 rows and 128 output cols.
        if (tid < imma_bm) {
            const sr = cta_m + tid;
            imma_xs[tid] = if (sr < n_rows) x_scale[@as(usize, sr) * n_blocks + blk_idx] else 0.0;
        }
        if (tid < imma_bn) {
            const sc = cta_n + tid;
            imma_ws[tid] = if (sc < m_cols) w_scale[@as(usize, sc) * n_blocks + blk_idx] else 0.0;
        }

        // Accumulate 128-element block in exact i32 across two k64 SMEM tiles (4 k32 IMMA waves).
        var blk_acc: [2][4][4]i32 = @splat(@splat(@splat(0)));

        inline for (0..2) |half| {
            const k_v4_base: u32 = blk_idx * 8 + @as(u32, @intCast(half)) * 4;

            // Load sA[64][16 u32]: 1x LDG.E.128 per thread.
            const va: V4 = if (gr < n_rows)
                x_v4[@as(usize, gr) * k_v4 + k_v4_base + ac4]
            else
                @splat(0);
            const sa_off = ar * imma_stride_u32 + ac4 * 4;
            imma_sa[sa_off + 0] = va[0];
            imma_sa[sa_off + 1] = va[1];
            imma_sa[sa_off + 2] = va[2];
            imma_sa[sa_off + 3] = va[3];

            // Load sB[128][16 u32]: 2x LDG.E.128 per thread.
            inline for (0..2) |p| {
                const br = @as(u32, @intCast(p)) * 64 + ar;
                const gn = cta_n + br;
                const vb: V4 = if (gn < m_cols)
                    w_v4[@as(usize, gn) * k_v4 + k_v4_base + ac4]
                else
                    @splat(0);
                const sb_off = br * imma_stride_u32 + ac4 * 4;
                imma_sb[sb_off + 0] = vb[0];
                imma_sb[sb_off + 1] = vb[1];
                imma_sb[sb_off + 2] = vb[2];
                imma_sb[sb_off + 3] = vb[3];
            }
            barSync();

            // Two k32 IMMA waves per k64 SMEM tile.
            inline for (0..2) |ks| {
                const k_off: u32 = @as(u32, @intCast(ks)) * 8;
                const col0: u32 = k_off + tid4;
                const col1: u32 = col0 + 4;

                var a_frag: [2][4]u32 = undefined;
                inline for (0..2) |mi| {
                    const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                    const r1 = r0 + 8;
                    a_frag[mi][0] = imma_sa[r0 * imma_stride_u32 + col0];
                    a_frag[mi][1] = imma_sa[r1 * imma_stride_u32 + col0];
                    a_frag[mi][2] = imma_sa[r0 * imma_stride_u32 + col1];
                    a_frag[mi][3] = imma_sa[r1 * imma_stride_u32 + col1];
                }

                inline for (0..4) |ni| {
                    const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                    const b0 = imma_sb[n0 * imma_stride_u32 + col0];
                    const b1 = imma_sb[n0 * imma_stride_u32 + col1];
                    inline for (0..2) |mi| {
                        var d0 = blk_acc[mi][ni][0];
                        var d1 = blk_acc[mi][ni][1];
                        var d2 = blk_acc[mi][ni][2];
                        var d3 = blk_acc[mi][ni][3];
                        asm volatile ("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " ++
                                "{%[d0], %[d1], %[d2], %[d3]}, " ++
                                "{%[a0], %[a1], %[a2], %[a3]}, " ++
                                "{%[b0], %[b1]}, " ++
                                "{%[c0], %[c1], %[c2], %[c3]};"
                            : [d0] "=r" (d0),
                              [d1] "=r" (d1),
                              [d2] "=r" (d2),
                              [d3] "=r" (d3),
                            : [a0] "r" (a_frag[mi][0]),
                              [a1] "r" (a_frag[mi][1]),
                              [a2] "r" (a_frag[mi][2]),
                              [a3] "r" (a_frag[mi][3]),
                              [b0] "r" (b0),
                              [b1] "r" (b1),
                              [c0] "r" (d0),
                              [c1] "r" (d1),
                              [c2] "r" (d2),
                              [c3] "r" (d3),
                        );
                        blk_acc[mi][ni][0] = d0;
                        blk_acc[mi][ni][1] = d1;
                        blk_acc[mi][ni][2] = d2;
                        blk_acc[mi][ni][3] = d3;
                    }
                }
            }
            if (half == 0) barSync();
        }

        // Rescale block-128 i32 dot products into f32 running accumulators.
        inline for (0..2) |mi| {
            const lr0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
            const lr1 = lr0 + 8;
            const xs0 = imma_xs[lr0];
            const xs1 = imma_xs[lr1];
            inline for (0..4) |ni| {
                const lc0 = warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
                const lc1 = lc0 + 1;
                const ws0 = imma_ws[lc0];
                const ws1 = imma_ws[lc1];
                acc[mi][ni][0] = @mulAdd(f32, @floatFromInt(blk_acc[mi][ni][0]), xs0 * ws0, acc[mi][ni][0]);
                acc[mi][ni][1] = @mulAdd(f32, @floatFromInt(blk_acc[mi][ni][1]), xs0 * ws1, acc[mi][ni][1]);
                acc[mi][ni][2] = @mulAdd(f32, @floatFromInt(blk_acc[mi][ni][2]), xs1 * ws0, acc[mi][ni][2]);
                acc[mi][ni][3] = @mulAdd(f32, @floatFromInt(blk_acc[mi][ni][3]), xs1 * ws1, acc[mi][ni][3]);
            }
        }
        barSync();
    }

    // Store output tile with bias + optional GELU / residual add.
    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            const b0_val: f32 = if (c0 < m_cols) bias[c0] else 0.0;
            const b1_val: f32 = if (c1 < m_cols) bias[c1] else 0.0;

            if (r0 < n_rows) {
                const row_off = @as(usize, r0) * m_cols;
                if (c0 < m_cols) {
                    var v = acc[mi][ni][0] + b0_val;
                    if (epilogue == 1) v = geluTanh(v) else if (epilogue == 2) v += residual[row_off + c0];
                    out[row_off + c0] = v;
                }
                if (c1 < m_cols) {
                    var v = acc[mi][ni][1] + b1_val;
                    if (epilogue == 1) v = geluTanh(v) else if (epilogue == 2) v += residual[row_off + c1];
                    out[row_off + c1] = v;
                }
            }
            if (r1 < n_rows) {
                const row_off = @as(usize, r1) * m_cols;
                if (c0 < m_cols) {
                    var v = acc[mi][ni][2] + b0_val;
                    if (epilogue == 1) v = geluTanh(v) else if (epilogue == 2) v += residual[row_off + c0];
                    out[row_off + c0] = v;
                }
                if (c1 < m_cols) {
                    var v = acc[mi][ni][3] + b1_val;
                    if (epilogue == 1) v = geluTanh(v) else if (epilogue == 2) v += residual[row_off + c1];
                    out[row_off + c1] = v;
                }
            }
        }
    }
}

// ============================================================================
// 8. Fused Live-Vision GPU Bilinear Resize + ROI Crop + Qwen3-VL Normalize (#82)
// ============================================================================
//
// Eliminates the CPU `preprocessQwen3Vl` round-trip by converting NVDEC NV12
// surfaces (or device RGB8 frames) directly into planar `[3, out_h, out_w]` f32
// `d_chw` ready for `visionPatchEmbed`.
//
// Grid: (ceil(out_w / 16), ceil(out_h / 16), 1), Block: (16, 16, 1).
// Zero shared memory, zero spills, coalesced 2D spatial reads & planar stores.

inline fn bilerp4(v00: f32, v01: f32, v10: f32, v11: f32, wx: f32, wy: f32) f32 {
    const top = @mulAdd(f32, v01 - v00, wx, v00);
    const bot = @mulAdd(f32, v11 - v10, wx, v10);
    return @mulAdd(f32, bot - top, wy, top);
}

inline fn yuvToRgb255(y_val: f32, u_val: f32, v_val: f32, color_matrix: u32) [3]f32 {
    const d = u_val - 128.0;
    const e = v_val - 128.0;
    var r: f32 = undefined;
    var g: f32 = undefined;
    var b: f32 = undefined;
    if (color_matrix == 0) {
        // BT.709 limited range (Y in [16, 235], UV in [16, 240]).
        const c = (y_val - 16.0) * 1.16438356;
        r = @mulAdd(f32, 1.79274107, e, c);
        g = @mulAdd(f32, -0.53290933, e, @mulAdd(f32, -0.21324861, d, c));
        b = @mulAdd(f32, 2.11240179, d, c);
    } else if (color_matrix == 1) {
        // BT.601 limited range.
        const c = (y_val - 16.0) * 1.16438356;
        r = @mulAdd(f32, 1.59602678, e, c);
        g = @mulAdd(f32, -0.81296765, e, @mulAdd(f32, -0.39176229, d, c));
        b = @mulAdd(f32, 2.01723214, d, c);
    } else if (color_matrix == 2) {
        // BT.709 full range [0, 255].
        r = @mulAdd(f32, 1.5748, e, y_val);
        g = @mulAdd(f32, -0.46812427, e, @mulAdd(f32, -0.18732427, d, y_val));
        b = @mulAdd(f32, 1.8556, d, y_val);
    } else {
        // BT.601 full range [0, 255].
        r = @mulAdd(f32, 1.402, e, y_val);
        g = @mulAdd(f32, -0.71413629, e, @mulAdd(f32, -0.34413629, d, y_val));
        b = @mulAdd(f32, 1.772, d, y_val);
    }
    return .{
        std.math.clamp(r, 0.0, 255.0),
        std.math.clamp(g, 0.0, 255.0),
        std.math.clamp(b, 0.0, 255.0),
    };
}

/// Fused NV12 (BT.709/BT.601 Y + interleaved UV) -> optional ROI crop ->
/// bilinear resize -> Qwen3-VL `(x/255 - mean) * inv_std` planar CHW f32 kernel.
export fn visionNv12ResizeNormalizeQwen3Vl(
    y_plane: [*]const u8,
    uv_plane: [*]const u8,
    dst_chw: [*]f32,
    src_w: u32,
    src_h: u32,
    y_pitch: u32,
    uv_pitch: u32,
    roi_x: u32,
    roi_y: u32,
    roi_w: u32,
    roi_h: u32,
    out_w: u32,
    out_h: u32,
    mean_r: f32,
    mean_g: f32,
    mean_b: f32,
    inv_std_r: f32,
    inv_std_g: f32,
    inv_std_b: f32,
    color_matrix: u32,
) callconv(.kernel) void {
    const ox: u32 = @workGroupId(0) * 16 + @workItemId(0);
    const oy: u32 = @workGroupId(1) * 16 + @workItemId(1);
    if (ox >= out_w or oy >= out_h) return;

    const fx_rel: f32 = (@as(f32, @floatFromInt(ox)) + 0.5) * (@as(f32, @floatFromInt(roi_w)) / @as(f32, @floatFromInt(out_w))) - 0.5;
    const fy_rel: f32 = (@as(f32, @floatFromInt(oy)) + 0.5) * (@as(f32, @floatFromInt(roi_h)) / @as(f32, @floatFromInt(out_h))) - 0.5;
    const max_rx: f32 = @floatFromInt(roi_w - 1);
    const max_ry: f32 = @floatFromInt(roi_h - 1);
    const sx: f32 = @as(f32, @floatFromInt(roi_x)) + std.math.clamp(fx_rel, 0.0, max_rx);
    const sy: f32 = @as(f32, @floatFromInt(roi_y)) + std.math.clamp(fy_rel, 0.0, max_ry);

    const max_sx: f32 = @floatFromInt(src_w - 1);
    const max_sy: f32 = @floatFromInt(src_h - 1);
    const csx = std.math.clamp(sx, 0.0, max_sx);
    const csy = std.math.clamp(sy, 0.0, max_sy);

    const x0: u32 = @intFromFloat(@floor(csx));
    const y0: u32 = @intFromFloat(@floor(csy));
    const x1: u32 = @min(x0 + 1, src_w - 1);
    const y1: u32 = @min(y0 + 1, src_h - 1);
    const wx: f32 = csx - @as(f32, @floatFromInt(x0));
    const wy: f32 = csy - @as(f32, @floatFromInt(y0));

    const y_row0: usize = @as(usize, y0) * y_pitch;
    const y_row1: usize = @as(usize, y1) * y_pitch;
    const y_val = bilerp4(
        @floatFromInt(y_plane[y_row0 + x0]),
        @floatFromInt(y_plane[y_row0 + x1]),
        @floatFromInt(y_plane[y_row1 + x0]),
        @floatFromInt(y_plane[y_row1 + x1]),
        wx,
        wy,
    );

    const cw: u32 = @max(@as(u32, 1), src_w >> 1);
    const ch: u32 = @max(@as(u32, 1), src_h >> 1);
    const max_cx: f32 = @floatFromInt(cw - 1);
    const max_cy: f32 = @floatFromInt(ch - 1);
    const cx = std.math.clamp(csx * 0.5 - 0.25, 0.0, max_cx);
    const cy = std.math.clamp(csy * 0.5 - 0.25, 0.0, max_cy);
    const cx0: u32 = @intFromFloat(@floor(cx));
    const cy0: u32 = @intFromFloat(@floor(cy));
    const cx1: u32 = @min(cx0 + 1, cw - 1);
    const cy1: u32 = @min(cy0 + 1, ch - 1);
    const cwx: f32 = cx - @as(f32, @floatFromInt(cx0));
    const cwy: f32 = cy - @as(f32, @floatFromInt(cy0));

    const uv_row0: usize = @as(usize, cy0) * uv_pitch;
    const uv_row1: usize = @as(usize, cy1) * uv_pitch;
    const u_val = bilerp4(
        @floatFromInt(uv_plane[uv_row0 + cx0 * 2]),
        @floatFromInt(uv_plane[uv_row0 + cx1 * 2]),
        @floatFromInt(uv_plane[uv_row1 + cx0 * 2]),
        @floatFromInt(uv_plane[uv_row1 + cx1 * 2]),
        cwx,
        cwy,
    );
    const v_val = bilerp4(
        @floatFromInt(uv_plane[uv_row0 + cx0 * 2 + 1]),
        @floatFromInt(uv_plane[uv_row0 + cx1 * 2 + 1]),
        @floatFromInt(uv_plane[uv_row1 + cx0 * 2 + 1]),
        @floatFromInt(uv_plane[uv_row1 + cx1 * 2 + 1]),
        cwx,
        cwy,
    );

    const rgb = yuvToRgb255(y_val, u_val, v_val, color_matrix);
    const inv255: f32 = 1.0 / 255.0;
    const plane: usize = @as(usize, out_w) * out_h;
    const idx: usize = @as(usize, oy) * out_w + ox;
    dst_chw[idx] = (@mulAdd(f32, rgb[0], inv255, -mean_r)) * inv_std_r;
    dst_chw[plane + idx] = (@mulAdd(f32, rgb[1], inv255, -mean_g)) * inv_std_g;
    dst_chw[2 * plane + idx] = (@mulAdd(f32, rgb[2], inv255, -mean_b)) * inv_std_b;
}

/// Fused interleaved RGB8 -> optional ROI crop -> bilinear resize ->
/// Qwen3-VL `(x/255 - mean) * inv_std` planar CHW f32 kernel.
export fn visionRgbResizeNormalizeQwen3Vl(
    rgb: [*]const u8,
    dst_chw: [*]f32,
    src_w: u32,
    src_h: u32,
    src_pitch: u32,
    roi_x: u32,
    roi_y: u32,
    roi_w: u32,
    roi_h: u32,
    out_w: u32,
    out_h: u32,
    mean_r: f32,
    mean_g: f32,
    mean_b: f32,
    inv_std_r: f32,
    inv_std_g: f32,
    inv_std_b: f32,
) callconv(.kernel) void {
    const ox: u32 = @workGroupId(0) * 16 + @workItemId(0);
    const oy: u32 = @workGroupId(1) * 16 + @workItemId(1);
    if (ox >= out_w or oy >= out_h) return;

    const fx_rel: f32 = (@as(f32, @floatFromInt(ox)) + 0.5) * (@as(f32, @floatFromInt(roi_w)) / @as(f32, @floatFromInt(out_w))) - 0.5;
    const fy_rel: f32 = (@as(f32, @floatFromInt(oy)) + 0.5) * (@as(f32, @floatFromInt(roi_h)) / @as(f32, @floatFromInt(out_h))) - 0.5;
    const max_rx: f32 = @floatFromInt(roi_w - 1);
    const max_ry: f32 = @floatFromInt(roi_h - 1);
    const sx: f32 = @as(f32, @floatFromInt(roi_x)) + std.math.clamp(fx_rel, 0.0, max_rx);
    const sy: f32 = @as(f32, @floatFromInt(roi_y)) + std.math.clamp(fy_rel, 0.0, max_ry);

    const max_sx: f32 = @floatFromInt(src_w - 1);
    const max_sy: f32 = @floatFromInt(src_h - 1);
    const csx = std.math.clamp(sx, 0.0, max_sx);
    const csy = std.math.clamp(sy, 0.0, max_sy);

    const x0: u32 = @intFromFloat(@floor(csx));
    const y0: u32 = @intFromFloat(@floor(csy));
    const x1: u32 = @min(x0 + 1, src_w - 1);
    const y1: u32 = @min(y0 + 1, src_h - 1);
    const wx: f32 = csx - @as(f32, @floatFromInt(x0));
    const wy: f32 = csy - @as(f32, @floatFromInt(y0));

    const row0: usize = @as(usize, y0) * src_pitch;
    const row1: usize = @as(usize, y1) * src_pitch;
    const p00: usize = row0 + @as(usize, x0) * 3;
    const p01: usize = row0 + @as(usize, x1) * 3;
    const p10: usize = row1 + @as(usize, x0) * 3;
    const p11: usize = row1 + @as(usize, x1) * 3;

    const r = bilerp4(@floatFromInt(rgb[p00]), @floatFromInt(rgb[p01]), @floatFromInt(rgb[p10]), @floatFromInt(rgb[p11]), wx, wy);
    const g = bilerp4(@floatFromInt(rgb[p00 + 1]), @floatFromInt(rgb[p01 + 1]), @floatFromInt(rgb[p10 + 1]), @floatFromInt(rgb[p11 + 1]), wx, wy);
    const b = bilerp4(@floatFromInt(rgb[p00 + 2]), @floatFromInt(rgb[p01 + 2]), @floatFromInt(rgb[p10 + 2]), @floatFromInt(rgb[p11 + 2]), wx, wy);

    const inv255: f32 = 1.0 / 255.0;
    const plane: usize = @as(usize, out_w) * out_h;
    const idx: usize = @as(usize, oy) * out_w + ox;
    dst_chw[idx] = (@mulAdd(f32, r, inv255, -mean_r)) * inv_std_r;
    dst_chw[plane + idx] = (@mulAdd(f32, g, inv255, -mean_g)) * inv_std_g;
    dst_chw[2 * plane + idx] = (@mulAdd(f32, b, inv255, -mean_b)) * inv_std_b;
}
