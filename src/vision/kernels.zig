//! Pure-Zig NVPTX (`sm_86`) GPU kernels for the Qwen3-VL / Qwen4 ViT vision
//! encoder (`mmproj-BF16.gguf`).
//!
//! Kernels exported:
//! - `vision_patch_embed`: fused temporal-merged Conv3D (`w0 + w1`), patch bias,
//!   bilinear `align_corners` position embedding interpolation, and `2x2`
//!   spatial-merge reordering.
//! - `vision_layernorm`: standard LayerNorm (`eps = 1e-6`) with weight + bias.
//! - `vision_gemm_bf16`: BF16 Tensor Core (`mma.sync.aligned.m16n8k16`) GEMM
//!   with optional bias, GELU (tanh), or residual add epilogue.
//! - `vision_rope_2d`: in-place Qwen3-VL 2D Vision RoPE on fused QKV (`d_head=72`).
//! - `vision_flash_attn`: O(N)-VRAM online-softmax FlashAttention (`d_head=72`).

const std = @import("std");
const builtin = @import("builtin");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/vision/kernels.zig is compiled for nvptx64 only");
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

inline fn warpMax(val: f32) f32 {
    var acc = val;
    comptime var step: u32 = 1;
    inline while (step < 32) : (step *= 2) {
        const bits: u32 = @bitCast(acc);
        const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
            : [out] "=r" (-> u32),
            : [in] "r" (bits),
              [mask] "r" (step),
        );
        acc = @max(acc, @as(f32, @bitCast(other)));
    }
    return acc;
}

inline fn f32ToBf16(x: f32) u16 {
    return asm volatile ("cvt.rn.bf16.f32 %[out], %[in];"
        : [out] "=h" (-> u16),
        : [in] "f" (x),
    );
}

inline fn fastExp(x: f32) f32 {
    const log2e: f32 = 1.4426950408889634;
    return asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x * log2e),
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

inline fn geluTanh(x: f32) f32 {
    // Matches ggml_gelu (tanh approximation).
    const c_sqrt_2_over_pi: f32 = 0.7978845608028654;
    const c_coef: f32 = 0.044715;
    const inner = c_sqrt_2_over_pi * (x + c_coef * x * x * x);
    // Numerically stable tanh(z): sign(z) * (1 - exp(-2|z|)) / (1 + exp(-2|z|))
    const az = @abs(inner);
    const e = if (az > 10.0) @as(f32, 0.0) else fastExp(-2.0 * az);
    const t = (1.0 - e) / (1.0 + e);
    const th = if (inner < 0.0) -t else t;
    return 0.5 * x * (1.0 + th);
}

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
    var c: u32 = tid;
    while (c < d_embd) : (c += 256) {
        const w_off: usize = @as(usize, c) * 768;
        const w0_row = w0 + w_off;
        const w1_row = w1 + w_off;
        var acc: f32 = bias[c];
        var k: u32 = 0;
        while (k < 768) : (k += 4) {
            acc = @mulAdd(f32, patch_smem[k + 0], w0_row[k + 0] + w1_row[k + 0], acc);
            acc = @mulAdd(f32, patch_smem[k + 1], w0_row[k + 1] + w1_row[k + 1], acc);
            acc = @mulAdd(f32, patch_smem[k + 2], w0_row[k + 2] + w1_row[k + 2], acc);
            acc = @mulAdd(f32, patch_smem[k + 3], w0_row[k + 3] + w1_row[k + 3], acc);
        }
        const pos_val =
            w00 * pos_embd[p00 + c] +
            w01 * pos_embd[p01 + c] +
            w10 * pos_embd[p10 + c] +
            w11 * pos_embd[p11 + c];
        out_row[c] = acc + pos_val;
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
// 5. Bidirectional FlashAttention (`d_head = 72`, O(N) VRAM)
// ============================================================================
//
// Grid: (ceil(n_patches / 8), n_head, 1), Block: (256, 1, 1) (8 warps = 8 Q rows).
// `qkv`: [n_patches, 3 * d_embd] f32 (`Q` at 0, `K` at d_embd, `V` at 2*d_embd).
// `out`: [n_patches, d_embd] f32.

const fa_d: u32 = 72;
const fa_warps: u32 = 8;
const fa_kt: u32 = 32;

var fa_sq: [fa_warps * fa_d]f32 addrspace(.shared) = undefined;
var fa_sk: [fa_kt * fa_d]f32 addrspace(.shared) = undefined;
var fa_sv: [fa_kt * fa_d]f32 addrspace(.shared) = undefined;
var fa_sp: [fa_warps * fa_kt]f32 addrspace(.shared) = undefined;

export fn visionFlashAttn(
    qkv: [*]const f32,
    out: [*]f32,
    n_patches: u32,
    n_head: u32,
    scale: f32,
) callconv(.kernel) void {
    const q_tile: u32 = @workGroupId(0) * fa_warps;
    const head: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const d_embd: u32 = n_head * fa_d;
    const qkv_stride: usize = @as(usize, 3) * d_embd;
    const h_off: usize = @as(usize, head) * fa_d;

    // Load 8 query rows into `fa_sq`.
    const q_row = q_tile + warp;
    const q_valid = q_row < n_patches;
    var d_i: u32 = lane;
    while (d_i < fa_d) : (d_i += 32) {
        fa_sq[warp * fa_d + d_i] = if (q_valid) qkv[@as(usize, q_row) * qkv_stride + h_off + d_i] else 0.0;
    }

    // Per-lane output accumulators for dims `lane`, `lane + 32`, `lane + 64` (lane < 8).
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var row_max: f32 = -1e30;
    var row_sum: f32 = 0.0;

    barSync();

    var kv_base: u32 = 0;
    while (kv_base < n_patches) : (kv_base += fa_kt) {
        // Cooperatively load K and V tiles `[kv_base .. kv_base + 32]` (`32 * 72 = 2304` floats).
        var load_i: u32 = tid;
        while (load_i < fa_kt * fa_d) : (load_i += 256) {
            const j = load_i / fa_d;
            const c = load_i % fa_d;
            const kv_row = kv_base + j;
            if (kv_row < n_patches) {
                const base = @as(usize, kv_row) * qkv_stride + h_off + c;
                fa_sk[load_i] = qkv[base + d_embd];
                fa_sv[load_i] = qkv[base + 2 * d_embd];
            } else {
                fa_sk[load_i] = 0.0;
                fa_sv[load_i] = 0.0;
            }
        }
        barSync();

        if (q_valid) {
            const kv_idx = kv_base + lane;
            var score: f32 = -1e30;
            if (kv_idx < n_patches) {
                var dot: f32 = 0.0;
                const sq_base = warp * fa_d;
                const sk_base = lane * fa_d;
                var k: u32 = 0;
                while (k < fa_d) : (k += 4) {
                    dot = @mulAdd(f32, fa_sq[sq_base + k + 0], fa_sk[sk_base + k + 0], dot);
                    dot = @mulAdd(f32, fa_sq[sq_base + k + 1], fa_sk[sk_base + k + 1], dot);
                    dot = @mulAdd(f32, fa_sq[sq_base + k + 2], fa_sk[sk_base + k + 2], dot);
                    dot = @mulAdd(f32, fa_sq[sq_base + k + 3], fa_sk[sk_base + k + 3], dot);
                }
                score = dot * scale;
            }

            const tile_max = warpMax(score);
            const new_max = @max(row_max, tile_max);
            const rescale = fastExp(row_max - new_max);
            const p_val: f32 = if (kv_idx < n_patches) fastExp(score - new_max) else 0.0;
            const tile_sum = warpSum(p_val);

            fa_sp[warp * fa_kt + lane] = p_val;
            asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });

            acc0 *= rescale;
            acc1 *= rescale;
            acc2 *= rescale;
            row_sum = row_sum * rescale + tile_sum;
            row_max = new_max;

            const tile_len: u32 = @min(fa_kt, n_patches - kv_base);
            var j: u32 = 0;
            while (j < tile_len) : (j += 1) {
                const pw = fa_sp[warp * fa_kt + j];
                const sv_base = j * fa_d;
                acc0 = @mulAdd(f32, pw, fa_sv[sv_base + lane], acc0);
                acc1 = @mulAdd(f32, pw, fa_sv[sv_base + lane + 32], acc1);
                if (lane < 8) {
                    acc2 = @mulAdd(f32, pw, fa_sv[sv_base + lane + 64], acc2);
                }
            }
        }
        barSync();
    }

    if (q_valid) {
        const inv_sum: f32 = if (row_sum > 0.0) 1.0 / row_sum else 0.0;
        const dst = out + @as(usize, q_row) * d_embd + h_off;
        dst[lane] = acc0 * inv_sum;
        dst[lane + 32] = acc1 * inv_sum;
        if (lane < 8) {
            dst[lane + 64] = acc2 * inv_sum;
        }
    }
}
