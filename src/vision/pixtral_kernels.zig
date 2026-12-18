//! Pure-Zig NVPTX (`sm_86`) GPU kernels for the NemoChonk / Mistral Pixtral
//! Vision encoder (`#128`).
//!
//! Deliberately compiled as its own auxiliary NVPTX module (`pixtral_vision`)
//! via `nvptx.compileAuxKernel`, reusing `#124` `ops.imma_gemm` and `prim`
//! while keeping Qwen4 `src/vision/kernels.zig` PTX 100% untouched.
//!
//! Kernels exported:
//! - `pixtralPatchConv14x14`: `14x14` stride-14 Conv2d from planar CHW F32 with BF16 weights.
//! - `pixtralRmsNormBatch`: RMSNorm (`eps = 1e-5`) with optional fused `Q8_0` act quantization.
//! - `pixtralQuantQ8Batch`: Dynamic per-block-32 `Q8_0` activation quantization (`f32 -> i8 + f32 scale`).
//! - `pixtralGemmQ8Imma32` / `pixtralGemmQ8Imma64`: Shared `#124` `ops.imma_gemm.gemmQ8Imma` (`IMMA.16832`).
//! - `pixtralGemmQ8Tf32`: `Q8_0` weights x TF32 Tensor Core (`mma.sync.aligned.m16n8k8`) GEMM with fused GELU / residual add.
//! - `pixtralRope2d`: In-place Mistral-native interleaved 2D axial RoPE (`head_dim=128`, `theta=10000`).
//! - `pixtralFlashAttn`: O(N)-VRAM bidirectional online-softmax FlashAttention (`head_dim=128`, `HMMA.16816` F16).
//! - `pixtralSwigluBatch`: `silu(gate) * up`.
//! - `pixtralAddBatch`: `dst[i] += src[i]` residual add.
//! - `pixtralPatchMerge2x2Unfold`: Exact `F.unfold(kernel=2, stride=2)` `[c, kh, kw]` 2x2 spatial patch unfold.

const std = @import("std");
const builtin = @import("builtin");
const prim = @import("prim");
const ops = @import("ops");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/vision/pixtral_kernels.zig is compiled for nvptx64 only");
    }
}

const barSync = prim.barSync;
const bf16ToF32 = prim.bf16ToF32;
const f16ToF32 = prim.f16ToF32;
const shflBflyF32 = prim.shflBflyF32;
const warpSum = prim.warpSum;
const warpMax = prim.warpMax;
const fastExp = prim.fastExp;
const fastSin = prim.fastSin;
const fastCos = prim.fastCos;
const silu = prim.silu;
const geluTanh = prim.geluTanh;

inline fn f32ToTf32(x: f32) u32 {
    return asm volatile ("cvt.rna.tf32.f32 %[out], %[in];"
        : [out] "=r" (-> u32),
        : [in] "f" (x),
    );
}

inline fn f32x2ToF16x2(lo: f32, hi: f32) u32 {
    return asm volatile ("cvt.rn.f16x2.f32 %[out], %[hi], %[lo];"
        : [out] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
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

inline fn tf32MmaAcc(acc: *[4]f32, a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) void {
    var d0 = acc[0];
    var d1 = acc[1];
    var d2 = acc[2];
    var d3 = acc[3];
    asm volatile ("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 " ++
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

inline fn quantI8(val: f32, inv_scale: f32) i8 {
    const clamped = std.math.clamp(@round(val * inv_scale), -127.0, 127.0);
    return @intFromFloat(clamped);
}

// ============================================================================
// 1. Patch Conv 14x14 (`[3, H, W]` F32 x `[2048, 3, 14, 14]` BF16 -> `[ph*pw, 2048]` F32)
// ============================================================================
// Grid: (ph * pw, 1, 1), Block: (256, 1, 1) (8 warps).

const patch_elems: u32 = 3 * 14 * 14; // 588
var patch_smem: [patch_elems]f32 addrspace(.shared) = undefined;

export fn pixtralPatchConv14x14(
    chw: [*]const f32,
    w_bf16: [*]const u16,
    out: [*]f32,
    ph: u32,
    pw: u32,
    d_model: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const p: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    if (p >= ph * pw) return;

    const py: u32 = p / pw;
    const px: u32 = p % pw;
    const width: u32 = pw * 14;
    const height: u32 = ph * 14;
    const plane: usize = @as(usize, width) * height;

    // Stage 3 * 14 * 14 = 588 normalized floats for this patch into SMEM.
    var i: u32 = tid;
    while (i < patch_elems) : (i += 256) {
        const ch: u32 = i / 196;
        const rem: u32 = i - ch * 196;
        const kh: u32 = rem / 14;
        const kw: u32 = rem - kh * 14;
        const y: u32 = py * 14 + kh;
        const x: u32 = px * 14 + kw;
        patch_smem[i] = chw[@as(usize, ch) * plane + @as(usize, y) * width + x];
    }
    barSync();

    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const out_row = out + @as(usize, p) * d_model;

    var c: u32 = warp;
    while (c < d_model) : (c += 8) {
        const w_row = w_bf16 + @as(usize, c) * patch_elems;
        var acc: f32 = 0.0;
        var k: u32 = lane;
        while (k < patch_elems) : (k += 32) {
            acc = @mulAdd(f32, patch_smem[k], bf16ToF32(w_row[k]), acc);
        }
        const sum = warpSum(acc);
        if (lane == 0) out_row[c] = sum;
    }
}

// ============================================================================
// 2. RMSNorm (`eps = 1e-5`, F32 weights) with optional fused Q8_0 act quant
// ============================================================================
// Grid: (n_rows, 1, 1), Block: (256, 1, 1).

var rms_smem: [8]f32 addrspace(.shared) = undefined;

export fn pixtralRmsNormBatch(
    x: [*]const f32,
    weight: [*]const f32,
    out_f32: [*]f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    d: u32,
    eps: f32,
    also_q8: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src = x + @as(usize, row) * d;
    const dst = out_f32 + @as(usize, row) * d;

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

    if (also_q8 == 0) {
        i = tid;
        while (i < d) : (i += 256) {
            dst[i] = src[i] * rstd * weight[i];
        }
    } else {
        const n_blocks: u32 = d >> 5;
        const dst_q = out_q8 + @as(usize, row) * d;
        const dst_s = out_sc + @as(usize, row) * n_blocks;
        var b: u32 = warp;
        while (b < n_blocks) : (b += 8) {
            const idx: u32 = b * 32 + lane;
            const y = src[idx] * rstd * weight[idx];
            dst[idx] = y;
            const amax = warpMax(@abs(y));
            const scale: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            if (lane == 0) dst_s[b] = scale;
            dst_q[idx] = @bitCast(quantI8(y, inv));
        }
    }
}

// ============================================================================
// 3. Standalone Q8_0 block-32 dynamic activation quantization
// ============================================================================
// Grid: ((n_blocks + 7) / 8, 1, 1), Block: (256, 1, 1) (8 warps = 8 blocks/CTA).

export fn pixtralQuantQ8Batch(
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
// 4. Shared `#124` Q8_0 IMMA.16832 Tensor Core GEMM (`BM=32` and `BM=64`)
// ============================================================================
// Grid: (ceil(n_rows / 64), ceil(n_tok / BM), 1), Block: (128, 1, 1).
// `act_mode`: 0 = linear, 1 = geluTanh.

const imma_epilogue = struct {
    /// Applies optional tanh-GELU activation epilogue (`act_mode == 1`).
    pub inline fn apply(v: f32, act_mode: u32) f32 {
        return if (act_mode == 1) geluTanh(v) else v;
    }
};

var imma32_sa: [32 * 20]u32 addrspace(.shared) = undefined;
var imma32_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var imma32_xs: [128]f32 addrspace(.shared) = undefined;
var imma32_ws: [128]f32 addrspace(.shared) = undefined;

export fn pixtralGemmQ8Imma32(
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
        imma_epilogue,
        act_mode,
    );
}

var imma64_sa: [64 * 20]u32 addrspace(.shared) = undefined;
var imma64_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var imma64_xs: [128]f32 addrspace(.shared) = undefined;
var imma64_ws: [128]f32 addrspace(.shared) = undefined;

export fn pixtralGemmQ8Imma64(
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
        imma_epilogue,
        act_mode,
    );
}

// ============================================================================
// 5. Q8_0 Weights x F32/TF32 Tensor Core GEMM (`mma.sync.aligned.m16n8k8`)
// ============================================================================
// Reads the exact same `Q8_0` device weight layout as `ops.imma_gemm.gemmQ8Imma`
// (`[k_cols i8 | (k_cols/32) f16 scales]`) while keeping activations in TF32
// (10-bit mantissa -> `cos = 0.99984` vs FP32 across all 30 Pixtral layers!).
// Tile: BM = 64, BN = 64, BK = 32 (1 exact Q8_0 block per K iteration).
// Block: 128 threads (4 warps, 2x2 warp grid).
// Grid: (ceil(n_rows / 64), ceil(n_tok / 64), 1).
// `epilogue`: 0 = store, 1 = geluTanh, 2 = add in-place to `out`.

const tf_bm: u32 = 64;
const tf_bn: u32 = 64;
const tf_stride: u32 = 36; // 32 data + 4 u32 padding -> 0 bank conflicts

var tf32_sa: [tf_bm * tf_stride]u32 addrspace(.shared) = undefined;
var tf32_sb: [tf_bn * tf_stride]u32 addrspace(.shared) = undefined;

export fn pixtralGemmQ8Tf32(
    w_base: [*]const u8,
    x: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
    epilogue: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const cta_n: u32 = @workGroupId(0) * tf_bn;
    const cta_m: u32 = @workGroupId(1) * tf_bm;
    const tid: u32 = @workItemId(0); // 0..127
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * 32;
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4u = @Vector(4, u32);
    const V4f = @Vector(4, f32);
    const n_blocks: u32 = k_cols >> 5;
    const row_bytes: usize = @as(usize, k_cols) + @as(usize, n_blocks) * 2;

    const tr: u32 = tid >> 1; // 0..63
    const half: u32 = tid & 1; // 0 => cols 0..15, 1 => cols 16..31
    const gr_load: u32 = cta_m + tr;
    const gn_load: u32 = cta_n + tr;
    const x_v4: [*]const V4f = @ptrCast(@alignCast(x));
    const k_v4: u32 = k_cols >> 2;

    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var blk: u32 = 0;
    while (blk < n_blocks) : (blk += 1) {
        // 1. Stage X[64, 32] -> tf32_sa[64][36] (4x coalesced LDG.E.128 per thread).
        const sa_off: u32 = tr * tf_stride + half * 16;
        if (gr_load < n_tok) {
            const x_base: usize = @as(usize, gr_load) * k_v4 + @as(usize, blk) * 8 + @as(usize, half) * 4;
            inline for (0..4) |v| {
                const vf = x_v4[x_base + v];
                tf32_sa[sa_off + @as(u32, @intCast(v)) * 4 + 0] = f32ToTf32(vf[0]);
                tf32_sa[sa_off + @as(u32, @intCast(v)) * 4 + 1] = f32ToTf32(vf[1]);
                tf32_sa[sa_off + @as(u32, @intCast(v)) * 4 + 2] = f32ToTf32(vf[2]);
                tf32_sa[sa_off + @as(u32, @intCast(v)) * 4 + 3] = f32ToTf32(vf[3]);
            }
        } else {
            inline for (0..16) |j| tf32_sa[sa_off + @as(u32, @intCast(j))] = 0;
        }

        // 2. Stage & dequantize W_q8[64, 32] -> tf32_sb[64][36] (1x LDG.E.128 + 1x f16 scale).
        const sb_off: u32 = tr * tf_stride + half * 16;
        if (gn_load < n_rows) {
            const w_row_ptr = w_base + @as(usize, gn_load) * row_bytes;
            const w_scales: [*]const u16 = @ptrCast(@alignCast(w_row_ptr + k_cols));
            const sc: f32 = f16ToF32(w_scales[blk]);
            const q_v4: V4u = @as(*align(16) const V4u, @ptrCast(@alignCast(
                w_row_ptr + @as(usize, blk) * 32 + @as(usize, half) * 16,
            ))).*;
            inline for (0..4) |v| {
                const word: u32 = q_v4[v];
                inline for (0..4) |b| {
                    const shift: u5 = @intCast(b * 8);
                    const q_i8: i8 = @bitCast(@as(u8, @truncate(word >> shift)));
                    tf32_sb[sb_off + @as(u32, @intCast(v)) * 4 + @as(u32, @intCast(b))] = f32ToTf32(@as(f32, @floatFromInt(q_i8)) * sc);
                }
            }
        } else {
            inline for (0..16) |j| tf32_sb[sb_off + @as(u32, @intCast(j))] = 0;
        }
        barSync();

        // 3. Four k8 TF32 MMA waves across BK = 32.
        inline for (0..4) |ks| {
            const k_off: u32 = @as(u32, @intCast(ks)) * 8;
            const col0: u32 = k_off + tid4;
            const col1: u32 = col0 + 4;

            var a_frag: [2][4]u32 = undefined;
            inline for (0..2) |mi| {
                const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                const r1 = r0 + 8;
                a_frag[mi][0] = tf32_sa[r0 * tf_stride + col0];
                a_frag[mi][1] = tf32_sa[r1 * tf_stride + col0];
                a_frag[mi][2] = tf32_sa[r0 * tf_stride + col1];
                a_frag[mi][3] = tf32_sa[r1 * tf_stride + col1];
            }

            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = tf32_sb[n0 * tf_stride + col0];
                const b1 = tf32_sb[n0 * tf_stride + col1];
                inline for (0..2) |mi| {
                    tf32MmaAcc(&acc[mi][ni], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                }
            }
        }
        barSync();
    }

    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            if (r0 < n_tok) {
                const row_off = @as(usize, r0) * n_rows;
                if (c0 < n_rows) storeEpilogue(out, row_off + c0, acc[mi][ni][0], epilogue);
                if (c1 < n_rows) storeEpilogue(out, row_off + c1, acc[mi][ni][1], epilogue);
            }
            if (r1 < n_tok) {
                const row_off = @as(usize, r1) * n_rows;
                if (c0 < n_rows) storeEpilogue(out, row_off + c0, acc[mi][ni][2], epilogue);
                if (c1 < n_rows) storeEpilogue(out, row_off + c1, acc[mi][ni][3], epilogue);
            }
        }
    }
}

inline fn storeEpilogue(out: [*]f32, idx: usize, v: f32, epilogue: u32) void {
    if (epilogue == 1) {
        out[idx] = geluTanh(v);
    } else if (epilogue == 2) {
        out[idx] += v;
    } else {
        out[idx] = v;
    }
}

// ============================================================================
// 6. Mistral-native interleaved 2D axial RoPE (`head_dim = 128`, `theta = 10000`)
// ============================================================================
// Grid: (n_patches, 16, 1), Block: (64, 1, 1) (1 thread per complex pair `j = 0..63`).
// Pairs `j in 0..31` rotate by `py * theta^(-4j / 128)`.
// Pairs `j in 32..63` (`m = j - 32`) rotate by `px * theta^(-(4m + 2) / 128)`.

const rope_inv_freq: [64]f32 = blk: {
    @setEvalBranchQuota(20_000);
    var tab: [64]f32 = undefined;
    for (0..32) |j| {
        const exp_h: f64 = @as(f64, @floatFromInt(4 * j)) / 128.0;
        tab[j] = @floatCast(1.0 / std.math.pow(f64, 10000.0, exp_h));
        const exp_w: f64 = @as(f64, @floatFromInt(4 * j + 2)) / 128.0;
        tab[32 + j] = @floatCast(1.0 / std.math.pow(f64, 10000.0, exp_w));
    }
    break :blk tab;
};

export fn pixtralRope2d(
    q: [*]f32,
    k: [*]f32,
    n_patches: u32,
    pw: u32,
) callconv(.kernel) void {
    const p: u32 = @workGroupId(0);
    const head: u32 = @workGroupId(1);
    const j: u32 = @workItemId(0); // 0..63
    if (p >= n_patches) return;

    const py: u32 = p / pw;
    const px: u32 = p - py * pw;
    const coord: f32 = if (j < 32) @floatFromInt(py) else @floatFromInt(px);
    const angle: f32 = coord * rope_inv_freq[j];
    const c: f32 = fastCos(angle);
    const s: f32 = fastSin(angle);

    const base: usize = @as(usize, p) * 2048 + @as(usize, head) * 128 + @as(usize, j) * 2;

    const q0 = q[base];
    const q1 = q[base + 1];
    q[base] = q0 * c - q1 * s;
    q[base + 1] = q0 * s + q1 * c;

    const k0 = k[base];
    const k1 = k[base + 1];
    k[base] = k0 * c - k1 * s;
    k[base + 1] = k0 * s + k1 * c;
}

// ============================================================================
// 7. Bidirectional FlashAttention (`head_dim = 128`, `n_head = 16`, `HMMA.16816`)
// ============================================================================
// Grid: (ceil(n_patches / 64), 16, 1), Block: (128, 1, 1) (4 warps x 16 rows).
// Separate Q, K, V `[n_patches, 2048]` F32 -> O `[n_patches, 2048]` F32.
// SMEM: fa_sq (17 KiB) + fa_sk (8.5 KiB) + fa_svt (10 KiB) = 35.5 KiB.

const fa_d: u32 = 128;
const fa_d_u32: u32 = 64; // 128 f16 = 64 u32 = 8x k16 waves
const fa_q_stride: u32 = 68; // +4 u32 padding -> 0 bank conflicts
const fa_bq: u32 = 64;
const fa_bkv: u32 = 32;
const fa_vt_stride: u32 = 20; // 16 u32 (32 f16) + 4 u32 padding

var fa_sq: [fa_bq * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_sk: [fa_bkv * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_svt: [fa_d * fa_vt_stride]u32 addrspace(.shared) = undefined;

export fn pixtralFlashAttn(
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    out: [*]f32,
    n_patches: u32,
    scale: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const q_tile: u32 = @workGroupId(0) * fa_bq;
    const head: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const d_embd: usize = 2048;
    const h_off: usize = @as(usize, head) * fa_d;

    // 1. Stage Q[64, 128] -> fa_sq[64][68] as packed f16x2.
    var idx: u32 = tid;
    while (idx < fa_bq * fa_d_u32) : (idx += 128) {
        const r = idx >> 6; // / 64
        const c = idx & 63;
        const q_row = q_tile + r;
        var packed_q: u32 = 0;
        if (q_row < n_patches) {
            const base = @as(usize, q_row) * d_embd + h_off + @as(usize, c) * 2;
            packed_q = f32x2ToF16x2(q[base], q[base + 1]);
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
    var out_acc: [16][4]f32 = @splat(@splat(0.0));

    var kv_base: u32 = 0;
    while (kv_base < n_patches) : (kv_base += fa_bkv) {
        // 2a. Stage K[32, 128] -> fa_sk[32][68].
        var ki: u32 = tid;
        while (ki < fa_bkv * fa_d_u32) : (ki += 128) {
            const r = ki >> 6;
            const c = ki & 63;
            const kv_row = kv_base + r;
            var packed_k: u32 = 0;
            if (kv_row < n_patches) {
                const base = @as(usize, kv_row) * d_embd + h_off + @as(usize, c) * 2;
                packed_k = f32x2ToF16x2(k[base], k[base + 1]);
            }
            fa_sk[r * fa_q_stride + c] = packed_k;
        }

        // 2b. Stage transposed V[32, 128] -> fa_svt[128][20].
        var vi: u32 = tid;
        while (vi < fa_d * 16) : (vi += 128) {
            const d_i = vi >> 4; // 0..127
            const kv2 = vi & 15; // 0..15
            const kv0 = kv_base + kv2 * 2;
            const kv1 = kv0 + 1;
            const v0: f32 = if (kv0 < n_patches) v[@as(usize, kv0) * d_embd + h_off + d_i] else 0.0;
            const v1: f32 = if (kv1 < n_patches) v[@as(usize, kv1) * d_embd + h_off + d_i] else 0.0;
            fa_svt[d_i * fa_vt_stride + kv2] = f32x2ToF16x2(v0, v1);
        }
        barSync();

        // 2c. Scores S[16, 32] = Q[16, 128] @ K[32, 128]^T via 8x4 HMMA.16816.
        var s_acc: [4][4]f32 = @splat(@splat(0.0));
        inline for (0..8) |ks| {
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

        // 2d. Scale, mask OOB KV columns, and online softmax.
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

        inline for (0..16) |di| {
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

        // 2e. Output O[16, 128] += P[16, 32] @ V[32, 128] via 2x16 HMMA.16816.
        inline for (0..2) |w_i| {
            const col0: u32 = @as(u32, @intCast(w_i)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            const a0 = p_frag[w_i][0];
            const a1 = p_frag[w_i][1];
            const a2 = p_frag[w_i][2];
            const a3 = p_frag[w_i][3];
            inline for (0..16) |di| {
                const d_row = @as(u32, @intCast(di)) * 8 + group;
                const b0 = fa_svt[d_row * fa_vt_stride + col0];
                const b1 = fa_svt[d_row * fa_vt_stride + col1];
                hmma16816F16Acc(&out_acc[di], a0, a1, a2, a3, b0, b1);
            }
        }
        barSync();
    }

    // 3. Normalize and store O[16, 128].
    const gr0 = q_tile + wr0;
    const gr1 = q_tile + wr1;
    const inv_sum0: f32 = if (row_sum0 > 0.0) 1.0 / row_sum0 else 0.0;
    const inv_sum1: f32 = if (row_sum1 > 0.0) 1.0 / row_sum1 else 0.0;
    inline for (0..16) |di| {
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
// 8. SwiGLU (`silu(gate) * up`) and Residual Add (`dst += src`)
// ============================================================================

export fn pixtralSwigluBatch(
    gate: [*]const f32,
    up: [*]const f32,
    out: [*]f32,
    n_elems: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= n_elems) return;
    out[idx] = silu(gate[idx]) * up[idx];
}

export fn pixtralAddBatch(
    dst: [*]f32,
    src: [*]const f32,
    n_elems: u32,
) callconv(.kernel) void {
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= n_elems) return;
    dst[idx] += src[idx];
}

// ============================================================================
// 9. Exact 2x2 Spatial Patch Unfold (`F.unfold` `[c, kh, kw]` layout)
// ============================================================================
// Input: `x` `[ph * pw, 2048]` F32 (after `pre_mm_projector_norm`).
// Output: `out` `[ny * nx, 8192]` F32 where `out[m, c * 4 + kh * 2 + kw] = x[(2*ty+kh)*pw + (2*tx+kw), c]`.
// Grid: (ny * nx, 1, 1), Block: (256, 1, 1).

export fn pixtralPatchMerge2x2Unfold(
    x: [*]const f32,
    out: [*]f32,
    nx: u32,
    ny: u32,
    d_model: u32,
) callconv(.kernel) void {
    const m: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    if (m >= nx * ny) return;

    const ty: u32 = m / nx;
    const tx: u32 = m - ty * nx;
    const pw: u32 = nx * 2;
    const p00: usize = (@as(usize, ty * 2) * pw + tx * 2) * d_model;
    const p01: usize = (@as(usize, ty * 2) * pw + tx * 2 + 1) * d_model;
    const p10: usize = (@as(usize, ty * 2 + 1) * pw + tx * 2) * d_model;
    const p11: usize = (@as(usize, ty * 2 + 1) * pw + tx * 2 + 1) * d_model;

    const dst_row = out + @as(usize, m) * @as(usize, d_model) * 4;
    var c: u32 = tid;
    while (c < d_model) : (c += 256) {
        const base: usize = @as(usize, c) * 4;
        dst_row[base + 0] = x[p00 + c];
        dst_row[base + 1] = x[p01 + c];
        dst_row[base + 2] = x[p10 + c];
        dst_row[base + 3] = x[p11 + c];
    }
}
