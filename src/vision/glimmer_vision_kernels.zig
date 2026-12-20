//! Pure-Zig NVPTX (`sm_86`) GPU kernels for the **Muse-Glimmer-1.5-30B**
//! Vision encoder (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, `#154`).
//!
//! Architecture (verified against `ref_sglang_muse_glimmer.py` + `config.json`):
//! - 50-layer ViT-G/14 (`d=1536`, `ffn=8960`, `16` heads × `96` head_dim)
//! - `v.patch_embd.weight` + `.1` (`F32`, `patch_temporal=2`), bilinear `32×32`
//!   `v.position_embd.weight` (`F32`), `v.pre_ln` / `v.post_ln` (`LayerNorm`)
//! - 2D NeoX RoPE (`theta=10000`, 1-indexed `(w+1, h+1)` coords), window (`32×32`
//!   patches) + full attention every 4th layer (`[3, 7, ..., 47, 49]`)
//! - Native GGUF `Q4_1` (`q, k, out, ffn_up`) and `Q8_0` (`v, ffn_down`) weights
//!   contracted via `sm_86` `IMMA.16832` INT8 Tensor Cores + exact `erf` GELU
//! - `2×2` channel-major `pixel_shuffle` (`1536 -> 6144`) + 3-layer `BF16`
//!   projector (`6144 -> 4096 -> 4096 -> 6656`) + weightless `perception_emb_norm`.

const builtin = @import("builtin");
const prim = @import("prim");
const ops = @import("ops");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/vision/glimmer_vision_kernels.zig is compiled for nvptx64 only");
    }
}

const barSync = prim.barSync;
const f16ToF32 = prim.f16ToF32;
const bf16ToF32 = prim.bf16ToF32;
const warpSum = prim.warpSum;
const shflBflyF32 = prim.shflBflyF32;
const fastExp = prim.fastExp;
const fastSin = prim.fastSin;
const fastCos = prim.fastCos;
const imma16832 = ops.imma_gemm.imma16832;

const inv_sqrt_96: f32 = 0.10206207261596575;

/// Abramowitz & Stegun 7.1.26 rational approximation to `erf(x)` (`max |err| < 1.5e-7`)
/// for exact PyTorch `F.gelu(x, approximate="none") = 0.5 * x * (1 + erf(x / sqrt(2)))`.
inline fn geluExact(x: f32) f32 {
    const z = @abs(x) * 0.7071067811865475;
    const t = 1.0 / (1.0 + 0.3275911 * z);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const erf_abs = 1.0 - poly * fastExp(-z * z);
    const erf_x = if (x < 0.0) -erf_abs else erf_abs;
    return 0.5 * x * (1.0 + erf_x);
}

inline fn f32ToTf32(x: f32) u32 {
    return asm volatile ("cvt.rna.tf32.f32 %[out], %[in];"
        : [out] "=r" (-> u32),
        : [in] "f" (x),
    );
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

inline fn warpQuantQ81(
    val: f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    out_sum: [*]f32,
    blk: u32,
    lane: u32,
) void {
    var amax: f32 = @abs(val);
    amax = @max(amax, shflBflyF32(amax, 16));
    amax = @max(amax, shflBflyF32(amax, 8));
    amax = @max(amax, shflBflyF32(amax, 4));
    amax = @max(amax, shflBflyF32(amax, 2));
    amax = @max(amax, shflBflyF32(amax, 1));

    const scale: f32 = if (amax > 0.0) amax * (1.0 / 127.0) else 0.0;
    const inv_scale: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
    const clamped: f32 = @max(-127.0, @min(127.0, @round(val * inv_scale)));
    const q_i32: i32 = @intFromFloat(clamped);
    const q_u8: u32 = @as(u8, @bitCast(@as(i8, @intCast(q_i32))));

    const q1 = asm volatile ("shfl.sync.down.b32 %[out], %[val], 1, 31, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [val] "r" (q_u8),
    );
    const q2 = asm volatile ("shfl.sync.down.b32 %[out], %[val], 2, 31, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [val] "r" (q_u8),
    );
    const q3 = asm volatile ("shfl.sync.down.b32 %[out], %[val], 3, 31, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [val] "r" (q_u8),
    );

    if ((lane & 3) == 0) {
        out_q8[@as(usize, blk) * 8 + (lane >> 2)] = q_u8 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    var s_i: i32 = q_i32;
    s_i += asm volatile ("shfl.sync.bfly.b32 %[out], %[val], 16, 31, 0xffffffff;"
        : [out] "=r" (-> i32),
        : [val] "r" (s_i),
    );
    s_i += asm volatile ("shfl.sync.bfly.b32 %[out], %[val], 8, 31, 0xffffffff;"
        : [out] "=r" (-> i32),
        : [val] "r" (s_i),
    );
    s_i += asm volatile ("shfl.sync.bfly.b32 %[out], %[val], 4, 31, 0xffffffff;"
        : [out] "=r" (-> i32),
        : [val] "r" (s_i),
    );
    s_i += asm volatile ("shfl.sync.bfly.b32 %[out], %[val], 2, 31, 0xffffffff;"
        : [out] "=r" (-> i32),
        : [val] "r" (s_i),
    );
    s_i += asm volatile ("shfl.sync.bfly.b32 %[out], %[val], 1, 31, 0xffffffff;"
        : [out] "=r" (-> i32),
        : [val] "r" (s_i),
    );

    if (lane == 0) {
        out_sc[blk] = scale;
        out_sum[blk] = @as(f32, @floatFromInt(s_i)) * scale;
    }
}

// ============================================================================
// 1. Patch Conv 14x14 (`patch_temporal = 2` pre-summed F32) + Bilinear Pos Emb
// ============================================================================

/// Grid: `(ceil(d_model / 4), n_patches, 1)`, Block: `(128, 1, 1)`.
export fn glimmerVisPatchEmbedPos(
    pixels: [*]const f32,
    w_patch: [*]const f32,
    pos_table: [*]const f32,
    pos_idx: [*]const u32,
    pos_w: [*]const f32,
    out: [*]f32,
    img_h: u32,
    img_w: u32,
    pw: u32,
    d_model: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const ch: u32 = @workGroupId(0) * 4 + warp;
    const patch: u32 = @workGroupId(1);
    if (ch >= d_model) return;

    const py: u32 = patch / pw;
    const px: u32 = patch - py * pw;
    const y0: u32 = py * 14;
    const x0: u32 = px * 14;
    const plane: usize = @as(usize, img_h) * img_w;
    const w_row = w_patch + @as(usize, ch) * 588;

    var acc: f32 = 0.0;
    var k: u32 = lane;
    while (k < 588) : (k += 32) {
        const c: u32 = k / 196;
        const rem: u32 = k - c * 196;
        const kh: u32 = rem / 14;
        const kw: u32 = rem - kh * 14;
        const pval = pixels[@as(usize, c) * plane + @as(usize, y0 + kh) * img_w + (x0 + kw)];
        acc = @mulAdd(f32, pval, w_row[k], acc);
    }
    var total = warpSum(acc);
    if (lane == 0) {
        const base4: usize = @as(usize, patch) * 4;
        inline for (0..4) |ci| {
            const idx = pos_idx[base4 + ci];
            const wt = pos_w[base4 + ci];
            total = @mulAdd(f32, pos_table[@as(usize, idx) * d_model + ch], wt, total);
        }
        out[@as(usize, patch) * d_model + ch] = total;
    }
}

// ============================================================================
// 2. LayerNorm (F32, with optional fused Q8_1 quantization) & Standalone Q8_1
// ============================================================================

var ln_red_sum: [8]f32 addrspace(.shared) = undefined;
var ln_red_sq: [8]f32 addrspace(.shared) = undefined;

/// Standard LayerNorm (`(x - mean) * rsqrt(var + eps) * w + b`).
/// When `out_q8 != null`, also quantizes normalized output into block-32 `Q8_1`.
/// Grid: `(n_tok, 1, 1)`, Block: `(256, 1, 1)`.
export fn glimmerVisLayerNormQ81(
    x: [*]const f32,
    weight: [*]const f32,
    bias: [*]const f32,
    out_f32: ?[*]f32,
    out_q8: ?[*]u32,
    out_sc: ?[*]f32,
    out_sum: ?[*]f32,
    d: u32,
    eps: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src = x + @as(usize, row) * d;
    var sum_v: f32 = 0.0;
    var sq_v: f32 = 0.0;
    var i: u32 = tid;
    while (i < d) : (i += 256) {
        const v = src[i];
        sum_v += v;
        sq_v = @mulAdd(f32, v, v, sq_v);
    }
    const tot_sum = ops.norm.blockSum256(sum_v, &ln_red_sum, tid);
    const tot_sq = ops.norm.blockSum256(sq_v, &ln_red_sq, tid);
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(d));
    const mean: f32 = tot_sum * inv_d;
    const var_v: f32 = @max(tot_sq * inv_d - mean * mean, 0.0);
    const rstd: f32 = 1.0 / @sqrt(var_v + eps);

    const n_blocks: u32 = d >> 5;
    var blk: u32 = warp;
    while (blk < n_blocks) : (blk += 8) {
        const idx: u32 = blk * 32 + lane;
        const y = @mulAdd(f32, (src[idx] - mean) * rstd, weight[idx], bias[idx]);
        if (out_f32) |fp| {
            fp[@as(usize, row) * d + idx] = y;
        }
        if (out_q8) |qp| {
            warpQuantQ81(
                y,
                qp + @as(usize, row) * (d >> 2),
                out_sc.? + @as(usize, row) * n_blocks,
                out_sum.? + @as(usize, row) * n_blocks,
                blk,
                lane,
            );
        }
    }
}

/// Standalone block-32 `Q8_1` activation quantization (`grid = (ceil(n_blocks/8), 1, 1)`).
export fn glimmerVisQuantQ81(
    x: [*]const f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    out_sum: [*]f32,
    n_blocks: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const blk: u32 = @workGroupId(0) * 8 + warp;
    if (blk >= n_blocks) return;
    warpQuantQ81(x[@as(usize, blk) * 32 + lane], out_q8, out_sc, out_sum, blk, lane);
}

// ============================================================================
// 3. Verbatim GGUF Q4_1 & Q8_0 `IMMA.16832` INT8 Tensor Core GEMMs (`BM=64, BN=64, BK=64`)
// ============================================================================

inline fn applyVisEpilogue(val: f32, bias: ?[*]const f32, col: u32, out_ptr: *f32, mode: u32) void {
    var v = if (bias) |bp| val + bp[col] else val;
    if (mode == 1) {
        v = geluExact(v);
        out_ptr.* = v;
    } else if (mode == 2) {
        out_ptr.* += v;
    } else {
        out_ptr.* = v;
    }
}

var q41_sa: [64 * 20]u32 addrspace(.shared) = undefined;
var q41_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var q41_xs: [128]f32 addrspace(.shared) = undefined;
var q41_xm: [128]f32 addrspace(.shared) = undefined;
var q41_ws: [128]f32 addrspace(.shared) = undefined;
var q41_wm: [128]f32 addrspace(.shared) = undefined;

/// Verbatim GGUF `Q4_1` (`20 B / 32 elems`) × `Q8_1` `IMMA.16832` GEMM (`BM=64, BN=64, BK=64`).
/// `epilogue_mode`: `0` = store (+bias), `1` = `geluExact` (+bias), `2` = residual add (+bias).
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 64), 1)`, Block: `(128, 1, 1)`.
export fn glimmerVisGemmQ41Imma64(
    w_base: [*]const u8,
    bias: ?[*]const f32,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
    epilogue_mode: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const stride_u32: u32 = 20;
    const cta_n: u32 = @workGroupId(0) * 64;
    const cta_m: u32 = @workGroupId(1) * 64;
    const tid: u32 = @workItemId(0);
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * 32;
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));
    const k_v4: u32 = k_cols >> 4;
    const n_blocks: u32 = k_cols >> 5;
    const n_k64: u32 = k_cols >> 6;
    const row_bytes: usize = @as(usize, n_blocks) * 20;

    const ar: u32 = tid >> 2;
    const ac4: u32 = tid & 3;
    const wr: u32 = tid >> 1;
    const wh: u32 = tid & 1;

    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var k_tile: u32 = 0;
    while (k_tile < n_k64) : (k_tile += 1) {
        const blk0: u32 = k_tile * 2;
        const k_v4_base: u32 = k_tile * 4;

        inline for (0..2) |p| {
            const mr: u32 = @as(u32, @intCast(p)) * 32 + ar;
            const gr: u32 = cta_m + mr;
            const va: V4 = if (gr < n_tok)
                x_v4[@as(usize, gr) * k_v4 + k_v4_base + ac4]
            else
                @splat(0);
            const sa_off = mr * stride_u32 + ac4 * 4;
            q41_sa[sa_off + 0] = va[0];
            q41_sa[sa_off + 1] = va[1];
            q41_sa[sa_off + 2] = va[2];
            q41_sa[sa_off + 3] = va[3];
        }

        // Load `64` rows × `2` `block_q4_1` (`20 B` each: `[f16 d, f16 m, u8 qs[16]]`).
        const gn: u32 = cta_n + wr;
        const sb_off = wr * stride_u32 + wh * 8;
        if (gn < n_rows) {
            const bp = w_base + @as(usize, gn) * row_bytes + @as(usize, blk0 + wh) * 20;
            const dm: u32 = @as(*align(4) const u32, @ptrCast(@alignCast(bp))).*;
            const d_f = f16ToF32(@truncate(dm));
            const m_f = f16ToF32(@truncate(dm >> 16));
            const qs_ptr: [*]align(4) const u32 = @ptrCast(@alignCast(bp + 4));
            inline for (0..4) |wi| {
                const qw: u32 = qs_ptr[wi];
                q41_sb[sb_off + wi] = qw & 0x0f0f_0f0f;
                q41_sb[sb_off + 4 + wi] = (qw >> 4) & 0x0f0f_0f0f;
            }
            q41_ws[wh * 64 + wr] = d_f;
            q41_wm[wh * 64 + wr] = m_f;
        } else {
            inline for (0..8) |wi| q41_sb[sb_off + wi] = 0;
            q41_ws[wh * 64 + wr] = 0.0;
            q41_wm[wh * 64 + wr] = 0.0;
        }

        {
            const half: u32 = tid >> 6;
            const r: u32 = tid & 63;
            const gr: u32 = cta_m + r;
            if (gr < n_tok) {
                const bidx: usize = @as(usize, gr) * n_blocks + blk0 + half;
                q41_xs[tid] = x_sc[bidx];
                q41_xm[tid] = x_sum[bidx];
            } else {
                q41_xs[tid] = 0.0;
                q41_xm[tid] = 0.0;
            }
        }

        barSync();

        inline for (0..2) |ks| {
            const col0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            const sc_base: u32 = @as(u32, @intCast(ks)) * 64;

            var a_frag: [2][4]u32 = undefined;
            var xs0_arr: [2]f32 = undefined;
            var xs1_arr: [2]f32 = undefined;
            var xm0_arr: [2]f32 = undefined;
            var xm1_arr: [2]f32 = undefined;
            inline for (0..2) |mi| {
                const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                const r1 = r0 + 8;
                a_frag[mi][0] = q41_sa[r0 * stride_u32 + col0];
                a_frag[mi][1] = q41_sa[r1 * stride_u32 + col0];
                a_frag[mi][2] = q41_sa[r0 * stride_u32 + col1];
                a_frag[mi][3] = q41_sa[r1 * stride_u32 + col1];
                xs0_arr[mi] = q41_xs[sc_base + r0];
                xs1_arr[mi] = q41_xs[sc_base + r1];
                xm0_arr[mi] = q41_xm[sc_base + r0];
                xm1_arr[mi] = q41_xm[sc_base + r1];
            }

            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = q41_sb[n0 * stride_u32 + col0];
                const b1 = q41_sb[n0 * stride_u32 + col1];
                const lc0 = warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
                const ws0 = q41_ws[sc_base + lc0];
                const ws1 = q41_ws[sc_base + lc0 + 1];
                const wm0 = q41_wm[sc_base + lc0];
                const wm1 = q41_wm[sc_base + lc0 + 1];

                inline for (0..2) |mi| {
                    const d = imma16832(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                    // Q4_1 affine formula: `w = d * q + m` -> `+ xm * wm` (positive min!).
                    const c0 = @mulAdd(f32, xm0_arr[mi], wm0, acc[mi][ni][0]);
                    const c1 = @mulAdd(f32, xm0_arr[mi], wm1, acc[mi][ni][1]);
                    const c2 = @mulAdd(f32, xm1_arr[mi], wm0, acc[mi][ni][2]);
                    const c3 = @mulAdd(f32, xm1_arr[mi], wm1, acc[mi][ni][3]);
                    acc[mi][ni][0] = @mulAdd(f32, @floatFromInt(d.d0), xs0_arr[mi] * ws0, c0);
                    acc[mi][ni][1] = @mulAdd(f32, @floatFromInt(d.d1), xs0_arr[mi] * ws1, c1);
                    acc[mi][ni][2] = @mulAdd(f32, @floatFromInt(d.d2), xs1_arr[mi] * ws0, c2);
                    acc[mi][ni][3] = @mulAdd(f32, @floatFromInt(d.d3), xs1_arr[mi] * ws1, c3);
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
                if (c0 < n_rows) applyVisEpilogue(acc[mi][ni][0], bias, c0, &out[row_off + c0], epilogue_mode);
                if (c1 < n_rows) applyVisEpilogue(acc[mi][ni][1], bias, c1, &out[row_off + c1], epilogue_mode);
            }
            if (r1 < n_tok) {
                const row_off = @as(usize, r1) * n_rows;
                if (c0 < n_rows) applyVisEpilogue(acc[mi][ni][2], bias, c0, &out[row_off + c0], epilogue_mode);
                if (c1 < n_rows) applyVisEpilogue(acc[mi][ni][3], bias, c1, &out[row_off + c1], epilogue_mode);
            }
        }
    }
}

var q80_sa: [64 * 20]u32 addrspace(.shared) = undefined;
var q80_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var q80_xs: [128]f32 addrspace(.shared) = undefined;
var q80_ws: [128]f32 addrspace(.shared) = undefined;

/// Verbatim GGUF `Q8_0` (`34 B / 32 elems`) × `Q8_1` `IMMA.16832` GEMM (`BM=64, BN=64, BK=64`).
/// `epilogue_mode`: `0` = store (+bias), `1` = `geluExact` (+bias), `2` = residual add (+bias).
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 64), 1)`, Block: `(128, 1, 1)`.
export fn glimmerVisGemmQ80Imma64(
    w_base: [*]const u8,
    bias: ?[*]const f32,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
    epilogue_mode: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const stride_u32: u32 = 20;
    const cta_n: u32 = @workGroupId(0) * 64;
    const cta_m: u32 = @workGroupId(1) * 64;
    const tid: u32 = @workItemId(0);
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * 32;
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));
    const k_v4: u32 = k_cols >> 4;
    const n_blocks: u32 = k_cols >> 5;
    const n_k64: u32 = k_cols >> 6;
    const row_bytes: usize = @as(usize, n_blocks) * 34;

    const ar: u32 = tid >> 2;
    const ac4: u32 = tid & 3;
    const wr: u32 = tid >> 1;
    const wh: u32 = tid & 1;

    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var k_tile: u32 = 0;
    while (k_tile < n_k64) : (k_tile += 1) {
        const blk0: u32 = k_tile * 2;
        const k_v4_base: u32 = k_tile * 4;

        inline for (0..2) |p| {
            const mr: u32 = @as(u32, @intCast(p)) * 32 + ar;
            const gr: u32 = cta_m + mr;
            const va: V4 = if (gr < n_tok)
                x_v4[@as(usize, gr) * k_v4 + k_v4_base + ac4]
            else
                @splat(0);
            const sa_off = mr * stride_u32 + ac4 * 4;
            q80_sa[sa_off + 0] = va[0];
            q80_sa[sa_off + 1] = va[1];
            q80_sa[sa_off + 2] = va[2];
            q80_sa[sa_off + 3] = va[3];
        }

        // Load `64` rows × `2` `block_q8_0` (`34 B`: `[f16 d, i8 qs[32]]`, 2-byte aligned).
        const gn: u32 = cta_n + wr;
        const sb_off = wr * stride_u32 + wh * 8;
        if (gn < n_rows) {
            const bp = w_base + @as(usize, gn) * row_bytes + @as(usize, blk0 + wh) * 34;
            const d_bits: u16 = @as(*align(2) const u16, @ptrCast(@alignCast(bp))).*;
            q80_ws[wh * 64 + wr] = f16ToF32(d_bits);
            const qp: [*]align(2) const u16 = @ptrCast(@alignCast(bp + 2));
            inline for (0..8) |wi| {
                const lo: u32 = qp[wi * 2];
                const hi: u32 = qp[wi * 2 + 1];
                q80_sb[sb_off + wi] = lo | (hi << 16);
            }
        } else {
            inline for (0..8) |wi| q80_sb[sb_off + wi] = 0;
            q80_ws[wh * 64 + wr] = 0.0;
        }

        {
            const half: u32 = tid >> 6;
            const r: u32 = tid & 63;
            const gr: u32 = cta_m + r;
            q80_xs[tid] = if (gr < n_tok) x_sc[@as(usize, gr) * n_blocks + blk0 + half] else 0.0;
        }

        barSync();
        ops.imma_gemm.mmaWaveK64(2, stride_u32, &q80_sa, &q80_sb, &q80_xs, &q80_ws, warp_m, warp_n, group, tid4, &acc);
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
                if (c0 < n_rows) applyVisEpilogue(acc[mi][ni][0], bias, c0, &out[row_off + c0], epilogue_mode);
                if (c1 < n_rows) applyVisEpilogue(acc[mi][ni][1], bias, c1, &out[row_off + c1], epilogue_mode);
            }
            if (r1 < n_tok) {
                const row_off = @as(usize, r1) * n_rows;
                if (c0 < n_rows) applyVisEpilogue(acc[mi][ni][2], bias, c0, &out[row_off + c0], epilogue_mode);
                if (c1 < n_rows) applyVisEpilogue(acc[mi][ni][3], bias, c1, &out[row_off + c1], epilogue_mode);
            }
        }
    }
}

// ============================================================================
// 4. BF16 × F32 TF32 Tensor Core GEMM (`mm.0`, `mm.1`, `mm.2` projector)
// ============================================================================

var bf16_sa: [64 * 18]u32 addrspace(.shared) = undefined;
var bf16_sb: [64 * 18]u32 addrspace(.shared) = undefined;

/// `BF16` weights `[n_rows, k_cols]` × `F32` input `[n_tok, k_cols]` via `sm_86` TF32 Tensor Cores
/// (`BM = 64, BN = 64, BK = 16`, optional exact GELU when `apply_gelu != 0`).
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 64), 1)`, Block: `(128, 1, 1)`.
export fn glimmerVisGemmBf16Tf32(
    w_bf16: [*]const u16,
    x_f32: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
    apply_gelu: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const stride: u32 = 18;
    const cta_n: u32 = @workGroupId(0) * 64;
    const cta_m: u32 = @workGroupId(1) * 64;
    const tid: u32 = @workItemId(0);
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * 32;
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const lr: u32 = tid >> 2;
    const lc4: u32 = (tid & 3) * 4;
    const n_k16: u32 = k_cols >> 4;

    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var kt: u32 = 0;
    while (kt < n_k16) : (kt += 1) {
        const k_base: u32 = kt * 16 + lc4;

        inline for (0..2) |p| {
            const mr: u32 = @as(u32, @intCast(p)) * 32 + lr;
            const gr: u32 = cta_m + mr;
            const off = mr * stride + lc4;
            if (gr < n_tok) {
                const xp = x_f32 + @as(usize, gr) * k_cols + k_base;
                inline for (0..4) |j| bf16_sa[off + j] = f32ToTf32(xp[j]);
            } else {
                inline for (0..4) |j| bf16_sa[off + j] = 0;
            }
        }

        inline for (0..2) |p| {
            const nr: u32 = @as(u32, @intCast(p)) * 32 + lr;
            const gn: u32 = cta_n + nr;
            const off = nr * stride + lc4;
            if (gn < n_rows) {
                const wp = w_bf16 + @as(usize, gn) * k_cols + k_base;
                inline for (0..4) |j| bf16_sb[off + j] = f32ToTf32(bf16ToF32(wp[j]));
            } else {
                inline for (0..4) |j| bf16_sb[off + j] = 0;
            }
        }

        barSync();

        inline for (0..2) |ks| {
            const k0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
            const k1: u32 = k0 + 4;
            var a_frag: [2][4]u32 = undefined;
            inline for (0..2) |mi| {
                const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                const r1 = r0 + 8;
                a_frag[mi][0] = bf16_sa[r0 * stride + k0];
                a_frag[mi][1] = bf16_sa[r1 * stride + k0];
                a_frag[mi][2] = bf16_sa[r0 * stride + k1];
                a_frag[mi][3] = bf16_sa[r1 * stride + k1];
            }
            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = bf16_sb[n0 * stride + k0];
                const b1 = bf16_sb[n0 * stride + k1];
                inline for (0..2) |mi| {
                    tf32MmaAcc(&acc[mi][ni], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                }
            }
        }

        barSync();
    }

    const mode: u32 = if (apply_gelu != 0) 1 else 0;
    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            if (r0 < n_tok) {
                const row_off = @as(usize, r0) * n_rows;
                if (c0 < n_rows) applyVisEpilogue(acc[mi][ni][0], null, 0, &out[row_off + c0], mode);
                if (c1 < n_rows) applyVisEpilogue(acc[mi][ni][1], null, 0, &out[row_off + c1], mode);
            }
            if (r1 < n_tok) {
                const row_off = @as(usize, r1) * n_rows;
                if (c0 < n_rows) applyVisEpilogue(acc[mi][ni][2], null, 0, &out[row_off + c0], mode);
                if (c1 < n_rows) applyVisEpilogue(acc[mi][ni][3], null, 0, &out[row_off + c1], mode);
            }
        }
    }
}

// ============================================================================
// 5. 2D NeoX Axial RoPE (`head_dim = 96`, `theta = 10000`, `(w+1, h+1)`)
// ============================================================================

/// In-place 2D NeoX split-half RoPE on `Q` and `K` (`[n_patches, 16, 96]`).
/// Grid: `(n_patches, 16, 1)`, Block: `(48, 1, 1)`.
export fn glimmerVisRope2d(
    q: [*]f32,
    k: [*]f32,
    pos_w: [*]const f32,
    pos_h: [*]const f32,
    inv_freq: [*]const f32,
    n_heads: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const h: u32 = @workGroupId(1);
    const d: u32 = @workItemId(0);

    const coord: f32 = if (d < 24) pos_w[tok] else pos_h[tok];
    const fidx: u32 = if (d < 24) d else (d - 24);
    const angle: f32 = coord * inv_freq[fidx];
    const c = fastCos(angle);
    const s = fastSin(angle);

    const off: usize = (@as(usize, tok) * n_heads + h) * 96;
    const q0 = q[off + d];
    const q1 = q[off + d + 48];
    q[off + d] = @mulAdd(f32, q0, c, -q1 * s);
    q[off + d + 48] = @mulAdd(f32, q1, c, q0 * s);

    const k0 = k[off + d];
    const k1 = k[off + d + 48];
    k[off + d] = @mulAdd(f32, k0, c, -k1 * s);
    k[off + d + 48] = @mulAdd(f32, k1, c, k0 * s);
}

// ============================================================================
// 6. Bidirectional Window / Full Online-Softmax Attention (`head_dim = 96`)
// ============================================================================

/// Bidirectional ViT attention supporting both window and full attention via `[win_start, win_end)`.
/// Grid: `(n_patches, 16, 1)`, Block: `(32, 1, 1)` (32 lanes × 3 dims = 96, 0 spills).
export fn glimmerVisAttn(
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    out: [*]f32,
    win_start: [*]const u32,
    win_end: [*]const u32,
    n_heads: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const qi: u32 = @workGroupId(0);
    const h: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0);

    const start: u32 = win_start[qi];
    const end: u32 = win_end[qi];
    const stride: usize = @as(usize, n_heads) * 96;
    const h_off: usize = @as(usize, h) * 96;
    const qp = q + @as(usize, qi) * stride + h_off;

    const q0 = qp[lane] * inv_sqrt_96;
    const q1 = qp[lane + 32] * inv_sqrt_96;
    const q2 = qp[lane + 64] * inv_sqrt_96;

    var m_max: f32 = -1.0e30;
    var l_sum: f32 = 0.0;
    var a0: f32 = 0.0;
    var a1: f32 = 0.0;
    var a2: f32 = 0.0;

    var kj: u32 = start;
    while (kj < end) : (kj += 1) {
        const kp = k + @as(usize, kj) * stride + h_off;
        const vp = v + @as(usize, kj) * stride + h_off;
        const dot_part = @mulAdd(f32, q0, kp[lane], @mulAdd(f32, q1, kp[lane + 32], q2 * kp[lane + 64]));
        const score = warpSum(dot_part);
        const new_max = @max(m_max, score);
        const alpha = fastExp(m_max - new_max);
        const p = fastExp(score - new_max);
        a0 = @mulAdd(f32, a0, alpha, p * vp[lane]);
        a1 = @mulAdd(f32, a1, alpha, p * vp[lane + 32]);
        a2 = @mulAdd(f32, a2, alpha, p * vp[lane + 64]);
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = new_max;
    }

    const inv_l: f32 = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    const op = out + @as(usize, qi) * stride + h_off;
    op[lane] = a0 * inv_l;
    op[lane + 32] = a1 * inv_l;
    op[lane + 64] = a2 * inv_l;
}

// ============================================================================
// 7. Window Permute, Channel-Major 2x2 Pixel Shuffle, Weightless RMSNorm
// ============================================================================

/// Row-gather permutation: `dst[row, col] = src[perm[row], col]`.
/// Grid: `(ceil(d / 256), n_rows, 1)`, Block: `(256, 1, 1)`.
export fn glimmerVisPermute(
    src: [*]const f32,
    dst: [*]f32,
    perm: [*]const u32,
    d: u32,
) callconv(.kernel) void {
    const col: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const row: u32 = @workGroupId(1);
    if (col >= d) return;
    const src_row: usize = perm[row];
    dst[@as(usize, row) * d + col] = src[src_row * d + col];
}

/// Exact Muse-Glimmer `2×2` channel-major pixel shuffle (`ref_sglang_muse_glimmer.py:701`):
/// `out[tok, c * 4 + dy * 2 + dx] = in[(by*2 + dy) * pw + (bx*2 + dx), c]`.
/// Grid: `(ceil(d / 256), n_out_tokens, 1)`, Block: `(256, 1, 1)`.
export fn glimmerVisPixelShuffle(
    src: [*]const f32,
    dst: [*]f32,
    pw: u32,
    d: u32,
) callconv(.kernel) void {
    const c: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const tok: u32 = @workGroupId(1);
    if (c >= d) return;

    const mw: u32 = pw >> 1;
    const by: u32 = tok / mw;
    const bx: u32 = tok - by * mw;
    const out_base: usize = @as(usize, tok) * (@as(usize, d) * 4) + @as(usize, c) * 4;
    const y0: usize = @as(usize, by) * 2;
    const x0: usize = @as(usize, bx) * 2;

    dst[out_base + 0] = src[(y0 * pw + x0) * d + c];
    dst[out_base + 1] = src[(y0 * pw + x0 + 1) * d + c];
    dst[out_base + 2] = src[((y0 + 1) * pw + x0) * d + c];
    dst[out_base + 3] = src[((y0 + 1) * pw + x0 + 1) * d + c];
}

var rms_red: [8]f32 addrspace(.shared) = undefined;

/// In-place weightless RMSNorm (`perception_emb_norm`, `eps = 1e-5`, `d = 6656`).
/// Grid: `(n_tok, 1, 1)`, Block: `(256, 1, 1)`.
export fn glimmerVisRmsNormWeightless(
    x: [*]f32,
    d: u32,
    eps: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const ptr = x + @as(usize, row) * d;

    var sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < d) : (i += 256) {
        const v = ptr[i];
        sq = @mulAdd(f32, v, v, sq);
    }
    const tot = ops.norm.blockSum256(sq, &rms_red, tid);
    const rstd: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + eps);

    i = tid;
    while (i < d) : (i += 256) {
        ptr[i] *= rstd;
    }
}
