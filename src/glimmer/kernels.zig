//! Pure-Zig NVPTX (`sm_86`) GPU kernels for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! Compiled as an independent auxiliary NVPTX module (`glimmer`) via
//! `nvptx.compileAuxKernel`, reusing `prim` and `ops` (`ops.kv_compact` `RHT128`,
//! `ops.reduce_argmax`) while keeping all other model PTX untouched.
//!
//! Every exported kernel targets **0 SASS register spills (`STL`/`LDL`)** and
//! **0 B `STACK`/`LOCAL`** frames on `sm_86`.

const builtin = @import("builtin");
const prim = @import("prim");
const ops = @import("ops");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/glimmer/kernels.zig is compiled for nvptx64 only");
    }
}

const barSync = prim.barSync;
const warpSum = prim.warpSum;
const warpMax = prim.warpMax;
const shflBflyF32 = prim.shflBflyF32;
const shflBflyI32 = prim.shflBflyI32;

/// Deterministic `RHT128` LCG seed for Muse-Glimmer `SealKV-Q4_1` (`"GLMK"`, matches `config.zig`).
const sealkv_seed: u32 = 0x474C_4D4B;
/// `SealKV-Q4_1` bytes per 128-dim head (`64 B` nibbles + `16 B` `4x(f16 scale, f16 min)`).
const sealkv_head_bytes: usize = 80;
/// `Q4_K` superblock size in bytes (`16 B` header + `128 B` packed 4-bit nibbles for 256 elems).
const q4k_block_bytes: usize = 144;
/// Attention dot-product pre-scale `1 / sqrt(128)` (query already carries `qk_scale_factor = 3.87`).
const inv_sqrt_128: f32 = 0.08838834764831845;

// ============================================================================
// Device inline helpers
// ============================================================================

inline fn quantI8(val: f32, inv_scale: f32) i8 {
    const c = @max(-127.0, @min(127.0, @round(val * inv_scale)));
    return @intFromFloat(c);
}

inline fn pack4i8(v0: i8, v1: i8, v2: i8, v3: i8) u32 {
    const b0: u32 = @as(u8, @bitCast(v0));
    const b1: u32 = @as(u8, @bitCast(v1));
    const b2: u32 = @as(u8, @bitCast(v2));
    const b3: u32 = @as(u8, @bitCast(v3));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

/// Decodes `(scale, min)` for 32-elem sub-block `sub32` (`0..7`) from a 16-byte `block_q4_K` header.
inline fn decodeQ4KHeader(hdr: @Vector(4, u32), sub32: u32) struct { d: f32, m: f32 } {
    const h0 = hdr[0];
    const h1 = hdr[1];
    const h2 = hdr[2];
    const h3 = hdr[3];
    const d_super = prim.f16ToF32(@truncate(h0));
    const dmin_super = prim.f16ToF32(@truncate(h0 >> 16));

    var sc: u32 = undefined;
    var mn: u32 = undefined;
    if (sub32 < 4) {
        const sh: u5 = @intCast(8 * sub32);
        sc = (h1 >> sh) & 63;
        mn = (h2 >> sh) & 63;
    } else {
        const sh: u5 = @intCast(8 * (sub32 - 4));
        const b_hi = (h3 >> sh) & 0xff;
        const b_s = (h1 >> sh) & 0xff;
        const b_m = (h2 >> sh) & 0xff;
        sc = (b_hi & 0x0f) | ((b_s >> 6) << 4);
        mn = (b_hi >> 4) | ((b_m >> 6) << 4);
    }
    return .{
        .d = d_super * @as(f32, @floatFromInt(sc)),
        .m = dmin_super * @as(f32, @floatFromInt(mn)),
    };
}

/// Quantizes one 32-element warp block (`1` element per lane) into `Q8_1`:
/// - `out_q8[blk * 8 + (lane >> 2)]`: 4 packed signed `i8` bytes
/// - `out_sc[blk]`: `scale = amax / 127`
/// - `out_sum[blk]`: `scale * sum(q8[0..31])` (exact affine minimum correction term for `Q4_K`)
inline fn warpQuantQ81(
    val: f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    out_sum: [*]f32,
    blk: usize,
    lane: u32,
) void {
    const amax = warpMax(@abs(val));
    const sc: f32 = amax * (1.0 / 127.0);
    const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
    const q: i8 = quantI8(val, inv);

    var q_sum: i32 = @as(i32, q);
    comptime var step: u32 = 1;
    inline while (step < 32) : (step *= 2) {
        q_sum += shflBflyI32(q_sum, step);
    }

    if (lane == 0) {
        out_sc[blk] = sc;
        out_sum[blk] = sc * @as(f32, @floatFromInt(q_sum));
    }

    const q1: i8 = @truncate(shflBflyI32(@as(i32, q), 1));
    const q2: i8 = @truncate(shflBflyI32(@as(i32, q), 2));
    const q3: i8 = @truncate(shflBflyI32(@as(i32, q2), 1));
    if ((lane & 3) == 0) {
        out_q8[blk * 8 + (lane >> 2)] = pack4i8(q, q1, q2, q3);
    }
}

/// Loads one F32 value from a norm tensor (`fmt_code`: `0`=F32, `1`=F16, `30`=BF16).
inline fn loadNormScalar(ptr: [*]const u8, idx: usize, fmt_code: u32) f32 {
    if (fmt_code == 0) {
        const p: [*]align(4) const f32 = @ptrCast(@alignCast(ptr));
        return p[idx];
    }
    const p16: [*]align(2) const u16 = @ptrCast(@alignCast(ptr));
    if (fmt_code == 1) return prim.f16ToF32(p16[idx]);
    return prim.bf16ToF32(p16[idx]);
}

// ============================================================================
// 1. Q4_K Token Embedding Lookup + optional fused weightless FP32 embed_norm
// ============================================================================
// Grid: (n_tok, 1, 1), Block: (256, 1, 1) (8 warps).

var emb_smem_red: [8]f32 addrspace(.shared) = undefined;

export fn glimmerEmbedLookupQ4K(
    emb_table: [*]const u8,
    token_ids: [*]const u32,
    out: [*]f32,
    hidden_size: u32,
    eps: f32,
    apply_norm: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const token_id: usize = token_ids[tok];
    const n_blocks: usize = hidden_size / 256;
    const row_bytes: usize = n_blocks * q4k_block_bytes;
    const row_ptr = emb_table + token_id * row_bytes;
    const dst = out + @as(usize, tok) * hidden_size;

    const p: u32 = lane >> 3;
    const w_in_p: u32 = lane & 7;
    const sub_lo: u32 = p * 2;
    const sub_hi: u32 = sub_lo + 1;

    var sq_sum: f32 = 0.0;
    var blk: usize = warp;
    while (blk < n_blocks) : (blk += 8) {
        const bp = row_ptr + blk * q4k_block_bytes;
        const hdr = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(bp))).*;
        const qs_ptr: [*]align(4) const u32 = @ptrCast(@alignCast(bp + 16));
        const qs_word: u32 = qs_ptr[lane];

        const f_lo = decodeQ4KHeader(hdr, sub_lo);
        const f_hi = decodeQ4KHeader(hdr, sub_hi);

        const base_lo: usize = blk * 256 + @as(usize, sub_lo) * 32 + @as(usize, w_in_p) * 4;
        const base_hi: usize = blk * 256 + @as(usize, sub_hi) * 32 + @as(usize, w_in_p) * 4;

        inline for (0..4) |b| {
            const byte_val: u32 = (qs_word >> @as(u5, @intCast(b * 8))) & 0xff;
            const v_lo: f32 = f_lo.d * @as(f32, @floatFromInt(byte_val & 0x0f)) - f_lo.m;
            const v_hi: f32 = f_hi.d * @as(f32, @floatFromInt(byte_val >> 4)) - f_hi.m;
            dst[base_lo + b] = v_lo;
            dst[base_hi + b] = v_hi;
            sq_sum = @mulAdd(f32, v_lo, v_lo, sq_sum);
            sq_sum = @mulAdd(f32, v_hi, v_hi, sq_sum);
        }
    }

    if (apply_norm == 0) return;

    const tot = ops.norm.blockSum256(sq_sum, &emb_smem_red, tid);
    const rstd: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(hidden_size)) + eps);
    var i: u32 = tid;
    while (i < hidden_size) : (i += 256) {
        dst[i] *= rstd;
    }
}

/// Generic embedding lookup (`fmt_code`: `0`=F32, `1`=F16, `30`=BF16) + optional weightless `embed_norm`.
/// Grid: `(n_tok, 1, 1)`, Block: `(256, 1, 1)`.
export fn glimmerEmbedLookupGeneric(
    emb_table: [*]const u8,
    token_ids: [*]const u32,
    out: [*]f32,
    hidden_size: u32,
    eps: f32,
    apply_norm: u32,
    fmt_code: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const token_id: usize = token_ids[tok];
    const elem_bytes: usize = if (fmt_code == 0) 4 else 2;
    const row_ptr = emb_table + token_id * @as(usize, hidden_size) * elem_bytes;
    const dst = out + @as(usize, tok) * hidden_size;

    var sq_sum: f32 = 0.0;
    var i: u32 = tid;
    while (i < hidden_size) : (i += 256) {
        const v = loadNormScalar(row_ptr, i, fmt_code);
        dst[i] = v;
        sq_sum = @mulAdd(f32, v, v, sq_sum);
    }

    if (apply_norm == 0) return;

    const tot = ops.norm.blockSum256(sq_sum, &emb_smem_red, tid);
    const rstd: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(hidden_size)) + eps);
    i = tid;
    while (i < hidden_size) : (i += 256) {
        dst[i] *= rstd;
    }
}

// ============================================================================
// 2. Gemma +1 / Absolute RMSNorm + fused block-32 Q8_1 quantization
// ============================================================================
// Grid: (n_tok, 1, 1), Block: (256, 1, 1) (8 warps).
// Computes y[i] = x[i] * rsqrt(mean(x^2) + eps) * (weight[i] + weight_offset),
// writing Q8_1 `(out_q8, out_sc, out_sum)` and optionally FP32 `out_f32`.

var rms_smem_red: [8]f32 addrspace(.shared) = undefined;

export fn glimmerRmsNormQ81(
    x: [*]const f32,
    weight: [*]const u8,
    out_f32: ?[*]f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    out_sum: [*]f32,
    d: u32,
    eps: f32,
    weight_offset: f32,
    weight_fmt: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const V4f = @Vector(4, f32);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src = x + @as(usize, row) * d;
    var sq_sum: f32 = 0.0;
    const d4: u32 = d >> 2;
    const src_v4: [*]align(16) const V4f = @ptrCast(@alignCast(src));
    var idx4: u32 = tid;
    while (idx4 < d4) : (idx4 += 256) {
        const v = src_v4[idx4];
        sq_sum = @mulAdd(f32, v[0], v[0], sq_sum);
        sq_sum = @mulAdd(f32, v[1], v[1], sq_sum);
        sq_sum = @mulAdd(f32, v[2], v[2], sq_sum);
        sq_sum = @mulAdd(f32, v[3], v[3], sq_sum);
    }
    const tot = ops.norm.blockSum256(sq_sum, &rms_smem_red, tid);
    const rstd: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + eps);

    const n_blocks: u32 = d >> 5;
    const dst_q = out_q8 + @as(usize, row) * (d >> 2);
    const dst_sc = out_sc + @as(usize, row) * n_blocks;
    const dst_sm = out_sum + @as(usize, row) * n_blocks;

    if (weight_fmt == 0) {
        const wf: [*]align(4) const f32 = @ptrCast(@alignCast(weight));
        var blk: u32 = warp;
        while (blk < n_blocks) : (blk += 8) {
            const idx: u32 = blk * 32 + lane;
            const y = src[idx] * rstd * (wf[idx] + weight_offset);
            if (out_f32) |f_ptr| {
                f_ptr[@as(usize, row) * d + idx] = y;
            }
            warpQuantQ81(y, dst_q, dst_sc, dst_sm, blk, lane);
        }
    } else {
        var blk: u32 = warp;
        while (blk < n_blocks) : (blk += 8) {
            const idx: u32 = blk * 32 + lane;
            const w = loadNormScalar(weight, idx, weight_fmt) + weight_offset;
            const y = src[idx] * rstd * w;
            if (out_f32) |f_ptr| {
                f_ptr[@as(usize, row) * d + idx] = y;
            }
            warpQuantQ81(y, dst_q, dst_sc, dst_sm, blk, lane);
        }
    }
}

// ============================================================================
// 3. Fused Post-Sublayer Sandwich RMSNorm + Residual Add (+ Next PreNorm Q8_1)
// ============================================================================
// Grid: (n_tok, 1, 1), Block: (256, 1, 1).
// residual[i] += branch[i] * rsqrt(mean(branch^2) + post_norm_eps) * (w[i] + weight_offset).

var post_smem_red: [8]f32 addrspace(.shared) = undefined;

export fn glimmerPostNormResidualAdd(
    residual: [*]f32,
    branch: [*]const f32,
    weight: [*]const u8,
    d: u32,
    post_eps: f32,
    weight_offset: f32,
    weight_fmt: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const V4f = @Vector(4, f32);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);

    const b_row = branch + @as(usize, row) * d;
    const r_row = residual + @as(usize, row) * d;
    const d4: u32 = d >> 2;
    const b_v4: [*]align(16) const V4f = @ptrCast(@alignCast(b_row));

    var sq_sum: f32 = 0.0;
    var idx4: u32 = tid;
    while (idx4 < d4) : (idx4 += 256) {
        const v = b_v4[idx4];
        sq_sum = @mulAdd(f32, v[0], v[0], sq_sum);
        sq_sum = @mulAdd(f32, v[1], v[1], sq_sum);
        sq_sum = @mulAdd(f32, v[2], v[2], sq_sum);
        sq_sum = @mulAdd(f32, v[3], v[3], sq_sum);
    }
    const tot = ops.norm.blockSum256(sq_sum, &post_smem_red, tid);
    const rstd: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + post_eps);

    if (weight_fmt == 0) {
        const r_v4: [*]align(16) V4f = @ptrCast(@alignCast(r_row));
        const w_v4: [*]align(16) const V4f = @ptrCast(@alignCast(weight));
        const off_v: V4f = @splat(weight_offset);
        const rstd_v: V4f = @splat(rstd);
        idx4 = tid;
        while (idx4 < d4) : (idx4 += 256) {
            r_v4[idx4] = @mulAdd(V4f, b_v4[idx4] * rstd_v, w_v4[idx4] + off_v, r_v4[idx4]);
        }
    } else {
        var i: u32 = tid;
        while (i < d) : (i += 256) {
            const w = loadNormScalar(weight, i, weight_fmt) + weight_offset;
            r_row[i] = @mulAdd(f32, b_row[i] * rstd, w, r_row[i]);
        }
    }
}

var fused_norm_red: [16]f32 addrspace(.shared) = undefined;

inline fn blockSum512(val: f32, tid: u32) f32 {
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const ws = warpSum(val);
    if (lane == 0) fused_norm_red[warp] = ws;
    barSync();
    if (warp == 0) {
        const v: f32 = if (lane < 16) fused_norm_red[lane] else 0.0;
        const tot = warpSum(v);
        if (lane == 0) fused_norm_red[0] = tot;
    }
    barSync();
    return fused_norm_red[0];
}

/// Fused `PostNormResidualAdd + Next PreNorm -> Q8_1` (`F32` norm weights, `LDG.E.128`, `#157`).
/// Updates `residual` in-place AND emits `Q8_1` `(out_q8, out_sc, out_sum)` in a single CTA launch.
/// Grid: `(n_tok, 1, 1)`, Block: `(512, 1, 1)` (16 warps).
export fn glimmerPostNormResPreNormQ81(
    residual: [*]f32,
    branch: [*]const f32,
    post_w: [*]const f32,
    next_w: [*]const f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    out_sum: [*]f32,
    d: u32,
    post_eps: f32,
    next_eps: f32,
    post_off: f32,
    next_off: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const V4f = @Vector(4, f32);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const b_row = branch + @as(usize, row) * d;
    const r_row = residual + @as(usize, row) * d;
    const d4: u32 = d >> 2;
    const b_v4: [*]align(16) const V4f = @ptrCast(@alignCast(b_row));
    const r_v4: [*]align(16) V4f = @ptrCast(@alignCast(r_row));
    const pw_v4: [*]align(16) const V4f = @ptrCast(@alignCast(post_w));

    // Pass 1: branch RMS (`V4f` LDG.E.128)
    var b_sq: f32 = 0.0;
    var idx4: u32 = tid;
    while (idx4 < d4) : (idx4 += 512) {
        const v = b_v4[idx4];
        b_sq = @mulAdd(f32, v[0], v[0], b_sq);
        b_sq = @mulAdd(f32, v[1], v[1], b_sq);
        b_sq = @mulAdd(f32, v[2], v[2], b_sq);
        b_sq = @mulAdd(f32, v[3], v[3], b_sq);
    }
    const b_tot = blockSum512(b_sq, tid);
    const post_rstd: f32 = 1.0 / @sqrt(b_tot / @as(f32, @floatFromInt(d)) + post_eps);

    // Pass 2: update residual in-place (`STG.E.128`) AND accumulate updated residual RMS simultaneously!
    const p_rstd_v: V4f = @splat(post_rstd);
    const p_off_v: V4f = @splat(post_off);
    var r_sq: f32 = 0.0;
    idx4 = tid;
    while (idx4 < d4) : (idx4 += 512) {
        const rv = @mulAdd(V4f, b_v4[idx4] * p_rstd_v, pw_v4[idx4] + p_off_v, r_v4[idx4]);
        r_v4[idx4] = rv;
        r_sq = @mulAdd(f32, rv[0], rv[0], r_sq);
        r_sq = @mulAdd(f32, rv[1], rv[1], r_sq);
        r_sq = @mulAdd(f32, rv[2], rv[2], r_sq);
        r_sq = @mulAdd(f32, rv[3], rv[3], r_sq);
    }
    const r_tot = blockSum512(r_sq, tid);
    const next_rstd: f32 = 1.0 / @sqrt(r_tot / @as(f32, @floatFromInt(d)) + next_eps);

    // Pass 3: quantize `residual * next_rstd * (next_w + next_off)` into Q8_1 (16 warps in parallel!).
    const n_blocks: u32 = d >> 5;
    const dst_q = out_q8 + @as(usize, row) * (d >> 2);
    const dst_sc = out_sc + @as(usize, row) * n_blocks;
    const dst_sm = out_sum + @as(usize, row) * n_blocks;
    var blk: u32 = warp;
    while (blk < n_blocks) : (blk += 16) {
        const idx: u32 = blk * 32 + lane;
        const y = r_row[idx] * next_rstd * (next_w[idx] + next_off);
        warpQuantQ81(y, dst_q, dst_sc, dst_sm, blk, lane);
    }
}

// ============================================================================
// 4. Standalone Block-32 Q8_1 Quantization
// ============================================================================
// Grid: (ceil(n_blocks / 8), 1, 1), Block: (256, 1, 1).

export fn glimmerQuantQ81(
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
// 5. Dense Q4_K x Q8_1 GEMV (W = 1) & Multi-Row GEMM (W = 1..16 / tiled prefill)
// ============================================================================
// Verbatim GGUF `block_q4_K` (144 B / 256 elems, 16-byte aligned rows).
// 4 warps/CTA = 4 output rows/CTA, 1 warp = 32 lanes reading 128 B coalesced `qs` per block.

export fn glimmerGemmQ4kW1(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
) callconv(.kernel) void {
    ops.imma_gemm.mmvqQ4k(1, true, w_base, x_q8, x_sc, x_sum, out, n_rows, k_cols, 1);
}

/// Coalesced `LDG.E.128` `Q4_K x Q8_1` `dp4a` MMVQ (`tile_m = 8`, L2-swizzled, `#157`).
/// Grid: `(ceil(n_rows / 4) * ceil(n_tok / 8), 1, 1)`, Block: `(128, 1, 1)`.
export fn glimmerGemmQ4kMulti(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.mmvqQ4k(8, true, w_base, x_q8, x_sc, x_sum, out, n_rows, k_cols, n_tok);
}

var q4k8d_sa: [2 * 8 * 65]u32 addrspace(.shared) = undefined;
var q4k8d_xs: [2 * 8 * 8]f32 addrspace(.shared) = undefined;
var q4k8d_xm: [2 * 8 * 8]f32 addrspace(.shared) = undefined;

/// Pipelined register-direct GGUF `Q4_K x Q8_1` `IMMA.16832` GEMM (`BM = 8, BN = 64, BK = 256`, `5.1 KiB` SMEM, `#157`).
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 8), 1)`, Block: `(256, 1, 1)`.
export fn glimmerGemmQ4kImma8(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma16Direct(
        8,
        true,
        &q4k8d_sa,
        &q4k8d_xs,
        &q4k8d_xm,
        w_base,
        x_q8,
        x_sc,
        x_sum,
        out,
        n_rows,
        k_cols,
        n_tok,
    );
}

var q4k8d_dual_sa: [2 * 8 * 65]u32 addrspace(.shared) = undefined;
var q4k8d_dual_xs: [2 * 8 * 8]f32 addrspace(.shared) = undefined;
var q4k8d_dual_xm: [2 * 8 * 8]f32 addrspace(.shared) = undefined;

/// Fused Dual-matrix (`FFN Gate + Up`) `BM = 8, BN = 64` pipelined `IMMA.16832` GEMM (`n0 % 64 == 0`, `#157`).
/// Grid: `(ceil((n0 + n1) / 64), ceil(n_tok / 8), 1)`, Block: `(256, 1, 1)`.
export fn glimmerGemmQ4kImma8Dual(
    w0: [*]const u8,
    w1: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    n0: u32,
    n1: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma16DirectDual(
        8,
        true,
        &q4k8d_dual_sa,
        &q4k8d_dual_xs,
        &q4k8d_dual_xm,
        w0,
        w1,
        x_q8,
        x_sc,
        x_sum,
        out0,
        out1,
        n0,
        n1,
        k_cols,
        n_tok,
    );
}

var q4k8d_quad_sa: [2 * 8 * 65]u32 addrspace(.shared) = undefined;
var q4k8d_quad_xs: [2 * 8 * 8]f32 addrspace(.shared) = undefined;
var q4k8d_quad_xm: [2 * 8 * 8]f32 addrspace(.shared) = undefined;

/// Fused Quad-matrix (`Q + K + V + Gate`) `BM = 8, BN = 64` pipelined `IMMA.16832` GEMM (`n0,n1,n2 % 64 == 0`, `#157`).
/// Grid: `(ceil((n0 + n1 + n2 + n3) / 64), ceil(n_tok / 8), 1)`, Block: `(256, 1, 1)`.
export fn glimmerGemmQ4kImma8Quad(
    w0: [*]const u8,
    w1: [*]const u8,
    w2: [*]const u8,
    w3: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    out2: [*]f32,
    out3: [*]f32,
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma16DirectQuad(
        8,
        true,
        &q4k8d_quad_sa,
        &q4k8d_quad_xs,
        &q4k8d_quad_xm,
        w0,
        w1,
        w2,
        w3,
        x_q8,
        x_sc,
        x_sum,
        out0,
        out1,
        out2,
        out3,
        n0,
        n1,
        n2,
        n3,
        k_cols,
        n_tok,
    );
}

/// Fused Dual-matrix (`FFN Gate + Up`) `W=1` `LDG.E.128` `Q4_K` GEMV (`#157`).
/// Grid: `(ceil((n0 + n1) / 4), 1, 1)`, Block: `(128, 1, 1)`.
export fn glimmerGemmQ4kW1Dual(
    w0: [*]const u8,
    w1: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    n0: u32,
    n1: u32,
    k_cols: u32,
) callconv(.kernel) void {
    const warp: u32 = @workItemId(0) >> 5;
    const g_row: u32 = @workGroupId(0) * 4 + warp;
    if (g_row < n0) {
        ops.imma_gemm.mmvqQ4kW1Row(w0, x_q8, x_sc, x_sum, out0, g_row, n0, k_cols);
    } else {
        ops.imma_gemm.mmvqQ4kW1Row(w1, x_q8, x_sc, x_sum, out1, g_row - n0, n1, k_cols);
    }
}

/// Fused Quad-matrix (`Q + K + V + Gate`) `W=1` `LDG.E.128` `Q4_K` GEMV (`#157`).
/// Grid: `(ceil((n0 + n1 + n2 + n3) / 4), 1, 1)`, Block: `(128, 1, 1)`.
export fn glimmerGemmQ4kW1Quad(
    w0: [*]const u8,
    w1: [*]const u8,
    w2: [*]const u8,
    w3: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    out2: [*]f32,
    out3: [*]f32,
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
    k_cols: u32,
) callconv(.kernel) void {
    const warp: u32 = @workItemId(0) >> 5;
    const g_row: u32 = @workGroupId(0) * 4 + warp;
    const b1: u32 = n0 + n1;
    const b2: u32 = b1 + n2;
    if (g_row < n0) {
        ops.imma_gemm.mmvqQ4kW1Row(w0, x_q8, x_sc, x_sum, out0, g_row, n0, k_cols);
    } else if (g_row < b1) {
        ops.imma_gemm.mmvqQ4kW1Row(w1, x_q8, x_sc, x_sum, out1, g_row - n0, n1, k_cols);
    } else if (g_row < b2) {
        ops.imma_gemm.mmvqQ4kW1Row(w2, x_q8, x_sc, x_sum, out2, g_row - b1, n2, k_cols);
    } else {
        ops.imma_gemm.mmvqQ4kW1Row(w3, x_q8, x_sc, x_sum, out3, g_row - b2, n3, k_cols);
    }
}

var q4k16d_sa: [2 * 16 * 65]u32 addrspace(.shared) = undefined;
var q4k16d_xs: [2 * 8 * 16]f32 addrspace(.shared) = undefined;
var q4k16d_xm: [2 * 8 * 16]f32 addrspace(.shared) = undefined;

/// Pipelined register-direct GGUF `Q4_K x Q8_1` `IMMA.16832` GEMM (`BM = 16, BN = 64, BK = 256`, `#157`).
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 16), 1)`, Block: `(256, 1, 1)`.
export fn glimmerGemmQ4kImma16(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma16Direct(
        16,
        true,
        &q4k16d_sa,
        &q4k16d_xs,
        &q4k16d_xm,
        w_base,
        x_q8,
        x_sc,
        x_sum,
        out,
        n_rows,
        k_cols,
        n_tok,
    );
}

var q4k16d_dual_sa: [2 * 16 * 65]u32 addrspace(.shared) = undefined;
var q4k16d_dual_xs: [2 * 8 * 16]f32 addrspace(.shared) = undefined;
var q4k16d_dual_xm: [2 * 8 * 16]f32 addrspace(.shared) = undefined;

/// Fused Dual-matrix (`FFN Gate + Up`) pipelined `IMMA.16832` GEMM (`n0 % 64 == 0`, `BN = 64`, `#157`).
/// Grid: `(ceil((n0 + n1) / 64), ceil(n_tok / 16), 1)`, Block: `(256, 1, 1)`.
export fn glimmerGemmQ4kImma16Dual(
    w0: [*]const u8,
    w1: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    n0: u32,
    n1: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma16DirectDual(
        16,
        true,
        &q4k16d_dual_sa,
        &q4k16d_dual_xs,
        &q4k16d_dual_xm,
        w0,
        w1,
        x_q8,
        x_sc,
        x_sum,
        out0,
        out1,
        n0,
        n1,
        k_cols,
        n_tok,
    );
}

var q4k16d_quad_sa: [2 * 16 * 65]u32 addrspace(.shared) = undefined;
var q4k16d_quad_xs: [2 * 8 * 16]f32 addrspace(.shared) = undefined;
var q4k16d_quad_xm: [2 * 8 * 16]f32 addrspace(.shared) = undefined;

/// Fused Quad-matrix (`Q + K + V + Gate`) pipelined `IMMA.16832` GEMM (`n0,n1,n2 % 64 == 0`, `BN = 64`, `#157`).
/// Grid: `(ceil((n0 + n1 + n2 + n3) / 64), ceil(n_tok / 16), 1)`, Block: `(256, 1, 1)`.
export fn glimmerGemmQ4kImma16Quad(
    w0: [*]const u8,
    w1: [*]const u8,
    w2: [*]const u8,
    w3: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    out2: [*]f32,
    out3: [*]f32,
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma16DirectQuad(
        16,
        true,
        &q4k16d_quad_sa,
        &q4k16d_quad_xs,
        &q4k16d_quad_xm,
        w0,
        w1,
        w2,
        w3,
        x_q8,
        x_sc,
        x_sum,
        out0,
        out1,
        out2,
        out3,
        n0,
        n1,
        n2,
        n3,
        k_cols,
        n_tok,
    );
}

var q4k64_sa: [128 * 20]u32 addrspace(.shared) = undefined;
var q4k64_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var q4k64_xs: [256]f32 addrspace(.shared) = undefined;
var q4k64_xm: [256]f32 addrspace(.shared) = undefined;
var q4k64_ws: [8 * 64]f32 addrspace(.shared) = undefined;
var q4k64_wm: [8 * 64]f32 addrspace(.shared) = undefined;

/// 8-warp L2-swizzled `Q4_K x Q8_1` `IMMA.16832` prefill GEMM (`BM = 128, BN = 64, BK = 64`, `#157`).
/// Grid: `(ceil(n_rows / 64) * ceil(n_tok / 128), 1, 1)`, Block: `(256, 1, 1)`.
export fn glimmerGemmQ4kImma64(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma(
        .{ .bm = 128, .bn = 64, .stride_u32 = 20, .has_x_sum = true },
        &q4k64_sa,
        &q4k64_sb,
        &q4k64_xs,
        &q4k64_xm,
        &q4k64_ws,
        &q4k64_wm,
        w_base,
        x_q8,
        x_sc,
        x_sum,
        out,
        n_rows,
        k_cols,
        n_tok,
    );
}

var q4k64_dual_sa: [128 * 20]u32 addrspace(.shared) = undefined;
var q4k64_dual_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var q4k64_dual_xs: [256]f32 addrspace(.shared) = undefined;
var q4k64_dual_xm: [256]f32 addrspace(.shared) = undefined;
var q4k64_dual_ws: [8 * 64]f32 addrspace(.shared) = undefined;
var q4k64_dual_wm: [8 * 64]f32 addrspace(.shared) = undefined;

/// Fused Dual-matrix (`FFN Gate + Up`) L2-swizzled `BM = 128, BN = 64` prefill GEMM (`n0 % 64 == 0`, `#157`).
/// Grid: `(ceil((n0 + n1) / 64) * ceil(n_tok / 128), 1, 1)`, Block: `(256, 1, 1)`.
export fn glimmerGemmQ4kImma64Dual(
    w0: [*]const u8,
    w1: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    n0: u32,
    n1: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma64Dual(
        .{ .bm = 128, .bn = 64, .stride_u32 = 20, .has_x_sum = true },
        &q4k64_dual_sa,
        &q4k64_dual_sb,
        &q4k64_dual_xs,
        &q4k64_dual_xm,
        &q4k64_dual_ws,
        &q4k64_dual_wm,
        w0,
        w1,
        x_q8,
        x_sc,
        x_sum,
        out0,
        out1,
        n0,
        n1,
        k_cols,
        n_tok,
    );
}

var q4k64_quad_sa: [128 * 20]u32 addrspace(.shared) = undefined;
var q4k64_quad_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var q4k64_quad_xs: [256]f32 addrspace(.shared) = undefined;
var q4k64_quad_xm: [256]f32 addrspace(.shared) = undefined;
var q4k64_quad_ws: [8 * 64]f32 addrspace(.shared) = undefined;
var q4k64_quad_wm: [8 * 64]f32 addrspace(.shared) = undefined;

/// Fused Quad-matrix (`Q + K + V + Gate`) L2-swizzled `BM = 128, BN = 64` prefill GEMM (`n0,n1,n2 % 64 == 0`, `#157`).
/// Grid: `(ceil((n0 + n1 + n2 + n3) / 64) * ceil(n_tok / 128), 1, 1)`, Block: `(256, 1, 1)`.
export fn glimmerGemmQ4kImma64Quad(
    w0: [*]const u8,
    w1: [*]const u8,
    w2: [*]const u8,
    w3: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    out2: [*]f32,
    out3: [*]f32,
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
    k_cols: u32,
    n_tok: u32,
) callconv(.kernel) void {
    ops.imma_gemm.gemmQ4kImma64Quad(
        .{ .bm = 128, .bn = 64, .stride_u32 = 20, .has_x_sum = true },
        &q4k64_quad_sa,
        &q4k64_quad_sb,
        &q4k64_quad_xs,
        &q4k64_quad_xm,
        &q4k64_quad_ws,
        &q4k64_quad_wm,
        w0,
        w1,
        w2,
        w3,
        x_q8,
        x_sc,
        x_sum,
        out0,
        out1,
        out2,
        out3,
        n0,
        n1,
        n2,
        n3,
        k_cols,
        n_tok,
    );
}

/// Generic fallback multi-row GEMM for non-Q4_K GGUF matrices (`fmt_code`: `8`=Q8_0, `1`=F16, `30`=BF16, `0`=F32).
/// Grid: `(ceil(n_rows / 4), n_tok, 1)`, Block: `(128, 1, 1)`.
export fn glimmerGemmGeneric(
    w_base: [*]const u8,
    x_f32: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
    fmt_code: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const out_row: u32 = @workGroupId(0) * 4 + warp;
    const tok: u32 = @workGroupId(1);
    if (out_row >= n_rows or tok >= n_tok) return;

    const x_row = x_f32 + @as(usize, tok) * k_cols;
    var acc: f32 = 0.0;

    if (fmt_code == 8) {
        // GGML Q8_0: 34 bytes per 32 elements (2B f16 scale + 32B i8)
        const n_blk: usize = k_cols / 32;
        const row_ptr = w_base + @as(usize, out_row) * n_blk * 34;
        var b: usize = 0;
        while (b < n_blk) : (b += 1) {
            const bp = row_ptr + b * 34;
            const sc_bits: u16 = @as(u16, bp[0]) | (@as(u16, bp[1]) << 8);
            const sc = prim.f16ToF32(sc_bits);
            const q: f32 = @floatFromInt(@as(i8, @bitCast(bp[2 + lane])));
            acc = @mulAdd(f32, q * sc, x_row[b * 32 + lane], acc);
        }
    } else if (fmt_code == 1 or fmt_code == 30) {
        const w16: [*]align(2) const u16 = @ptrCast(@alignCast(w_base));
        const row16 = w16 + @as(usize, out_row) * k_cols;
        var c: u32 = lane;
        while (c < k_cols) : (c += 32) {
            const wv = if (fmt_code == 1) prim.f16ToF32(row16[c]) else prim.bf16ToF32(row16[c]);
            acc = @mulAdd(f32, wv, x_row[c], acc);
        }
    } else {
        const w32: [*]align(4) const f32 = @ptrCast(@alignCast(w_base));
        const row32 = w32 + @as(usize, out_row) * k_cols;
        var c: u32 = lane;
        while (c < k_cols) : (c += 32) {
            acc = @mulAdd(f32, row32[c], x_row[c], acc);
        }
    }

    const total = warpSum(acc);
    if (lane == 0) out[@as(usize, tok) * n_rows + out_row] = total;
}

// ============================================================================
// 6. Weightless/Weighted FP32 QK-Norm + qk_scale_factor + optional 1D RoPE
// ============================================================================
// Grid: (n_tok, num_heads_q + num_heads_kv, 1), Block: (128, 1, 1).
// - When `q_norm` / `k_norm` are non-null (GGUF: `q_norm = [3.87]`, `k_norm = [1.0]`),
//   uses them directly; when null, applies weightless RMSNorm * `q_scale` (for Q) / `1.0` (for K).
// - When `use_rope == 0` (13 global NoPE layers), skips RoPE completely.
// - When `use_rope != 0` (39 local SWA layers), applies RoPE (`rope_neox = 1`: split-half,
//   `rope_neox = 0`: interleaved GPT-J).

var qk_smem: [128]f32 addrspace(.shared) = undefined;
var qk_red: [4]f32 addrspace(.shared) = undefined;

export fn glimmerQkNormRope128(
    q: [*]f32,
    k: [*]f32,
    q_norm: ?[*]const f32,
    k_norm: ?[*]const f32,
    pos_ids: [*]const u32,
    inv_freq: [*]const f32,
    num_heads_q: u32,
    num_heads_kv: u32,
    eps: f32,
    q_scale_fallback: f32,
    use_rope: u32,
    rope_neox: u32,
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

    const v = base[d];
    const sq = warpSum(v * v);
    if (lane == 0) qk_red[warp] = sq;
    barSync();
    if (warp == 0) {
        const wv: f32 = if (lane < 4) qk_red[lane] else 0.0;
        const tot = warpSum(wv);
        if (lane == 0) qk_red[0] = 1.0 / @sqrt(tot * (1.0 / 128.0) + eps);
    }
    barSync();
    const rstd = qk_red[0];

    const scale_w: f32 = if (is_q)
        (if (q_norm) |qn| qn[d] else q_scale_fallback)
    else
        (if (k_norm) |kn| kn[d] else 1.0);

    const normed = v * rstd * scale_w;
    if (use_rope == 0) {
        base[d] = normed;
        return;
    }

    qk_smem[d] = normed;
    barSync();

    if (d < 64) {
        const pos_f: f32 = @floatFromInt(pos_ids[tok]);
        const angle: f32 = pos_f * inv_freq[d];
        const c = prim.fastCos(angle);
        const s = prim.fastSin(angle);
        if (rope_neox != 0) {
            const x0 = qk_smem[d];
            const x1 = qk_smem[d + 64];
            base[d] = x0 * c - x1 * s;
            base[d + 64] = x1 * c + x0 * s;
        } else {
            const x0 = qk_smem[2 * d];
            const x1 = qk_smem[2 * d + 1];
            base[2 * d] = x0 * c - x1 * s;
            base[2 * d + 1] = x1 * c + x0 * s;
        }
    }
}

// ============================================================================
// 7. SWA-2048 Ring KV Cache Write & Causal GQA Attention (39 Local Layers)
// ============================================================================

/// Writes `n_tok` tokens of F32 `K`/`V` into the SWA ring buffer (`slot = pos % swa_ring_cap`) as F16.
/// Grid: `(n_tok, num_kv_heads, 1)`, Block: `(128, 1, 1)`.
export fn glimmerSwaKvWriteF16(
    k_in: [*]const f32,
    v_in: [*]const f32,
    kv_ring: [*]u16,
    pos_ids: [*]const u32,
    num_kv_heads: u32,
    swa_ring_cap: u32,
) callconv(.kernel) void {
    const tok: u32 = @workGroupId(0);
    const hkv: u32 = @workGroupId(1);
    const d: u32 = @workItemId(0);

    const slot: usize = pos_ids[tok] % swa_ring_cap;
    const kv_dim: usize = @as(usize, num_kv_heads) * 128;
    const src_off: usize = @as(usize, tok) * kv_dim + @as(usize, hkv) * 128 + d;
    const k_dst_off: usize = (slot * 2) * kv_dim + @as(usize, hkv) * 128 + d;
    const v_dst_off: usize = (slot * 2 + 1) * kv_dim + @as(usize, hkv) * 128 + d;

    const kf16: f16 = @floatCast(k_in[src_off]);
    const vf16: f16 = @floatCast(v_in[src_off]);
    kv_ring[k_dst_off] = @bitCast(kf16);
    kv_ring[v_dst_off] = @bitCast(vf16);
}

/// Causal SWA-2048 ring GQA attention (`head_dim = 128`, 1 warp per `(hq, tok)`, 0 SMEM).
/// Grid: `(num_heads_q, n_tok, 1)`, Block: `(32, 1, 1)`.
export fn glimmerSwaAttnF16(
    q: [*]const f32,
    kv_ring: [*]const u16,
    out: [*]f32,
    pos_ids: [*]const u32,
    num_heads_q: u32,
    num_kv_heads: u32,
    sliding_window: u32,
    swa_ring_cap: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const hq: u32 = @workGroupId(0);
    const tok: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0); // 0..31 -> 4 dims/lane

    const gqa_ratio: u32 = num_heads_q / num_kv_heads;
    const hkv: u32 = hq / gqa_ratio;
    const q_stride: usize = @as(usize, num_heads_q) * 128;
    const kv_dim: usize = @as(usize, num_kv_heads) * 128;

    const q_ptr = q + @as(usize, tok) * q_stride + @as(usize, hq) * 128 + @as(usize, lane) * 4;
    const q_vec: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    var qv: [4]f32 = undefined;
    inline for (0..4) |i| qv[i] = q_vec[i] * inv_sqrt_128;

    const q_pos: u32 = pos_ids[tok];
    const win_start: u32 = if (q_pos + 1 > sliding_window) (q_pos + 1 - sliding_window) else 0;

    var m_max: f32 = -1.0e30;
    var l_sum: f32 = 0.0;
    var acc: [4]f32 = @splat(0.0);

    var t: u32 = win_start;
    while (t <= q_pos) : (t += 1) {
        const slot: usize = t % swa_ring_cap;
        const k_base = kv_ring + (slot * 2) * kv_dim + @as(usize, hkv) * 128 + @as(usize, lane) * 4;
        const v_base = kv_ring + (slot * 2 + 1) * kv_dim + @as(usize, hkv) * 128 + @as(usize, lane) * 4;

        var dot: f32 = 0.0;
        inline for (0..4) |i| {
            dot = @mulAdd(f32, qv[i], prim.f16ToF32(k_base[i]), dot);
        }
        const score = warpSum(dot);
        const new_max = @max(m_max, score);
        const alpha = prim.fastExp(m_max - new_max);
        const p = prim.fastExp(score - new_max);

        inline for (0..4) |i| {
            acc[i] = @mulAdd(f32, acc[i], alpha, p * prim.f16ToF32(v_base[i]));
        }
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = new_max;
    }

    const inv_l: f32 = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    const out_ptr = out + @as(usize, tok) * q_stride + @as(usize, hq) * 128 + @as(usize, lane) * 4;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(out_ptr))).* = .{
        acc[0] * inv_l,
        acc[1] * inv_l,
        acc[2] * inv_l,
        acc[3] * inv_l,
    };
}

// ============================================================================
// 8. Global Full NoPE Attention: F16 & SealKV-Q4_1 (RHT128 + Q4_1 + Sink16)
// ============================================================================

/// Writes `n_tok` tokens of F32 `K`/`V` into the global NoPE F16 KV cache.
/// Grid: `(n_tok, num_kv_heads, 1)`, Block: `(128, 1, 1)`.
export fn glimmerFullKvWriteF16(
    k_in: [*]const f32,
    v_in: [*]const f32,
    kv_cache: [*]u16,
    pos_ids: [*]const u32,
    num_kv_heads: u32,
) callconv(.kernel) void {
    const tok: u32 = @workGroupId(0);
    const hkv: u32 = @workGroupId(1);
    const d: u32 = @workItemId(0);

    const pos: usize = pos_ids[tok];
    const kv_dim: usize = @as(usize, num_kv_heads) * 128;
    const src_off: usize = @as(usize, tok) * kv_dim + @as(usize, hkv) * 128 + d;
    const k_dst: usize = (pos * 2) * kv_dim + @as(usize, hkv) * 128 + d;
    const v_dst: usize = (pos * 2 + 1) * kv_dim + @as(usize, hkv) * 128 + d;

    const kf16: f16 = @floatCast(k_in[src_off]);
    const vf16: f16 = @floatCast(v_in[src_off]);
    kv_cache[k_dst] = @bitCast(kf16);
    kv_cache[v_dst] = @bitCast(vf16);
}

/// Rotates one 128-dim vector via `RHT128` in a 32-lane warp, stores optional F32 `Sink16`,
/// and quantizes/stores `80 B` asymmetric `Q4_1` (`64 B` nibbles + `16 B` `4x(f16 scale, f16 min)`).
inline fn writeSealKv128Warp(
    src: [*]const f32,
    dst_q4: [*]u8,
    sink_dst: ?[*]f32,
    lane: u32,
) void {
    const sp = src + @as(usize, lane) * 4;
    const v0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sp))).*;
    var v: [4]f32 = .{ v0[0], v0[1], v0[2], v0[3] };

    ops.kv_compact.rht128Warp(sealkv_seed, &v, lane);

    if (sink_dst) |sd| {
        const dst_s = sd + @as(usize, lane) * 4;
        @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(dst_s))).* = .{ v[0], v[1], v[2], v[3] };
    }

    // 8 lanes x 4 elems = 32-elem sub-block (`lane & 7` in 0..7)
    var lmin: f32 = @min(@min(v[0], v[1]), @min(v[2], v[3]));
    var lmax: f32 = @max(@max(v[0], v[1]), @max(v[2], v[3]));
    lmin = @min(lmin, shflBflyF32(lmin, 1));
    lmin = @min(lmin, shflBflyF32(lmin, 2));
    lmin = @min(lmin, shflBflyF32(lmin, 4));
    lmax = @max(lmax, shflBflyF32(lmax, 1));
    lmax = @max(lmax, shflBflyF32(lmax, 2));
    lmax = @max(lmax, shflBflyF32(lmax, 4));

    const bmin_f16: f16 = @floatCast(lmin);
    const bmin_q: f32 = @floatCast(bmin_f16);
    const span: f32 = @max(lmax - bmin_q, 0.0);
    const scale_f16: f16 = @floatCast(span * (1.0 / 15.0));
    const scale_q: f32 = @floatCast(scale_f16);
    const inv_s: f32 = if (scale_q > 0.0) 1.0 / scale_q else 0.0;

    var nib16: u16 = 0;
    inline for (0..4) |i| {
        const qn: u16 = @intCast(ops.kv_compact.quantU4(v[i], bmin_q, inv_s));
        nib16 |= qn << @as(u4, @intCast(i * 4));
    }

    const nib_ptr: [*]align(2) u16 = @ptrCast(@alignCast(dst_q4));
    nib_ptr[lane] = nib16;
    if ((lane & 7) == 0) {
        const params_ptr: [*]align(4) u32 = @ptrCast(@alignCast(dst_q4 + 64));
        params_ptr[lane >> 3] = ops.kv_compact.packF16Pair(scale_f16, bmin_f16);
    }
}

/// Writes `n_tok` tokens of `K` and `V` into the global NoPE `SealKV-Q4_1` cache + FP32 `Sink16`.
/// Grid: `(n_tok, num_kv_heads * 2, 1)` (`y < num_kv_heads`: K, else V), Block: `(32, 1, 1)`.
export fn glimmerFullKvWriteSealQ4(
    k_in: [*]const f32,
    v_in: [*]const f32,
    kv_q4: [*]u8,
    kv_sink: [*]f32,
    pos_ids: [*]const u32,
    num_kv_heads: u32,
    sink_tokens: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const hy: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0);

    const is_k = hy < num_kv_heads;
    const hkv: u32 = if (is_k) hy else (hy - num_kv_heads);
    const pos: u32 = pos_ids[tok];

    const kv_dim: usize = @as(usize, num_kv_heads) * 128;
    const src = (if (is_k) k_in else v_in) + @as(usize, tok) * kv_dim + @as(usize, hkv) * 128;

    const pos_q4_bytes: usize = 2 * @as(usize, num_kv_heads) * sealkv_head_bytes;
    const dst_q4 = kv_q4 + @as(usize, pos) * pos_q4_bytes +
        (@as(usize, if (is_k) 0 else num_kv_heads) + hkv) * sealkv_head_bytes;

    const sink_ptr: ?[*]f32 = if (pos < sink_tokens)
        kv_sink + (@as(usize, pos) * 2 + @as(usize, if (is_k) 0 else 1)) * kv_dim + @as(usize, hkv) * 128
    else
        null;

    writeSealKv128Warp(src, dst_q4, sink_ptr, lane);
}

/// Split-K FlashDecoding Stage 1 for global NoPE F16 KV cache.
/// Grid: `(n_splits, num_heads_q, n_tok)`, Block: `(32, 1, 1)`.
export fn glimmerFullAttnF16Split(
    q: [*]const f32,
    kv_cache: [*]const u16,
    part_o: [*]f32,
    part_m: [*]f32,
    part_l: [*]f32,
    pos_ids: [*]const u32,
    num_heads_q: u32,
    num_kv_heads: u32,
    n_splits: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const split: u32 = @workGroupId(0);
    const hq: u32 = @workGroupId(1);
    const tok: u32 = @workGroupId(2);
    const lane: u32 = @workItemId(0);

    const q_pos: u32 = pos_ids[tok];
    const total_steps: u32 = q_pos + 1;
    const chunk: u32 = (total_steps + n_splits - 1) / n_splits;
    const start: u32 = split * chunk;
    const end: u32 = @as(u32, @min(start + chunk, total_steps));

    const slot_idx: usize = ((@as(usize, tok) * num_heads_q) + hq) * n_splits + split;
    if (start >= end) {
        if (lane == 0) {
            part_m[slot_idx] = -1.0e30;
            part_l[slot_idx] = 0.0;
        }
        return;
    }

    const gqa_ratio: u32 = num_heads_q / num_kv_heads;
    const hkv: u32 = hq / gqa_ratio;
    const q_stride: usize = @as(usize, num_heads_q) * 128;
    const kv_dim: usize = @as(usize, num_kv_heads) * 128;

    const q_ptr = q + @as(usize, tok) * q_stride + @as(usize, hq) * 128 + @as(usize, lane) * 4;
    const q_vec: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    var qv: [4]f32 = undefined;
    inline for (0..4) |i| qv[i] = q_vec[i] * inv_sqrt_128;

    var m_max: f32 = -1.0e30;
    var l_sum: f32 = 0.0;
    var acc: [4]f32 = @splat(0.0);

    var t: u32 = start;
    while (t < end) : (t += 1) {
        const k_base = kv_cache + (@as(usize, t) * 2) * kv_dim + @as(usize, hkv) * 128 + @as(usize, lane) * 4;
        const v_base = kv_cache + (@as(usize, t) * 2 + 1) * kv_dim + @as(usize, hkv) * 128 + @as(usize, lane) * 4;

        var dot: f32 = 0.0;
        inline for (0..4) |i| {
            dot = @mulAdd(f32, qv[i], prim.f16ToF32(k_base[i]), dot);
        }
        const score = warpSum(dot);
        const new_max = @max(m_max, score);
        const alpha = prim.fastExp(m_max - new_max);
        const p = prim.fastExp(score - new_max);

        inline for (0..4) |i| {
            acc[i] = @mulAdd(f32, acc[i], alpha, p * prim.f16ToF32(v_base[i]));
        }
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = new_max;
    }

    const dst_o = part_o + slot_idx * 128 + @as(usize, lane) * 4;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(dst_o))).* = .{ acc[0], acc[1], acc[2], acc[3] };
    if (lane == 0) {
        part_m[slot_idx] = m_max;
        part_l[slot_idx] = l_sum;
    }
}

/// Split-K FlashDecoding Stage 1 for global NoPE `SealKV-Q4_1` (`RHT128 + Q4_1 + F32 Sink16`).
/// Grid: `(n_splits, num_heads_q, n_tok)`, Block: `(32, 1, 1)`.
export fn glimmerFullAttnSealQ4Split(
    q: [*]const f32,
    kv_q4: [*]const u8,
    kv_sink: [*]const f32,
    part_o: [*]f32,
    part_m: [*]f32,
    part_l: [*]f32,
    pos_ids: [*]const u32,
    num_heads_q: u32,
    num_kv_heads: u32,
    sink_tokens: u32,
    n_splits: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const split: u32 = @workGroupId(0);
    const hq: u32 = @workGroupId(1);
    const tok: u32 = @workGroupId(2);
    const lane: u32 = @workItemId(0);

    const q_pos: u32 = pos_ids[tok];
    const total_steps: u32 = q_pos + 1;
    const chunk: u32 = (total_steps + n_splits - 1) / n_splits;
    const start: u32 = split * chunk;
    const end: u32 = @as(u32, @min(start + chunk, total_steps));

    const slot_idx: usize = ((@as(usize, tok) * num_heads_q) + hq) * n_splits + split;
    if (start >= end) {
        if (lane == 0) {
            part_m[slot_idx] = -1.0e30;
            part_l[slot_idx] = 0.0;
        }
        return;
    }

    const gqa_ratio: u32 = num_heads_q / num_kv_heads;
    const hkv: u32 = hq / gqa_ratio;
    const q_stride: usize = @as(usize, num_heads_q) * 128;
    const kv_dim: usize = @as(usize, num_kv_heads) * 128;
    const pos_q4_bytes: usize = 2 * @as(usize, num_kv_heads) * sealkv_head_bytes;

    const q_ptr = q + @as(usize, tok) * q_stride + @as(usize, hq) * 128 + @as(usize, lane) * 4;
    const q_raw: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
    var qv: [4]f32 = undefined;
    inline for (0..4) |i| qv[i] = q_raw[i] * inv_sqrt_128;

    // Rotate Q once into the orthogonal RHT128 domain.
    ops.kv_compact.rht128Warp(sealkv_seed, &qv, lane);
    const q_sum: f32 = (qv[0] + qv[1]) + (qv[2] + qv[3]);

    var m_max: f32 = -1.0e30;
    var l_sum: f32 = 0.0;
    var acc: [4]f32 = @splat(0.0);

    var t: u32 = start;
    while (t < end) : (t += 1) {
        if (t < sink_tokens) {
            const sk_ptr = kv_sink + (@as(usize, t) * 2) * kv_dim + @as(usize, hkv) * 128 + @as(usize, lane) * 4;
            const sv_ptr = kv_sink + (@as(usize, t) * 2 + 1) * kv_dim + @as(usize, hkv) * 128 + @as(usize, lane) * 4;
            const sk: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sk_ptr))).*;
            const sv: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sv_ptr))).*;
            var dot: f32 = 0.0;
            inline for (0..4) |i| dot = @mulAdd(f32, qv[i], sk[i], dot);
            const score = warpSum(dot);
            const new_max = @max(m_max, score);
            const alpha = prim.fastExp(m_max - new_max);
            const p = prim.fastExp(score - new_max);
            inline for (0..4) |i| acc[i] = @mulAdd(f32, acc[i], alpha, p * sv[i]);
            l_sum = @mulAdd(f32, l_sum, alpha, p);
            m_max = new_max;
        } else {
            const k_row = kv_q4 + @as(usize, t) * pos_q4_bytes + @as(usize, hkv) * sealkv_head_bytes;
            const v_row = kv_q4 + @as(usize, t) * pos_q4_bytes + (@as(usize, num_kv_heads) + hkv) * sealkv_head_bytes;

            const k_nibs: [*]align(2) const u16 = @ptrCast(@alignCast(k_row));
            const k_params: [*]align(4) const u32 = @ptrCast(@alignCast(k_row + 64));
            const kn = k_nibs[lane];
            const kp = k_params[lane >> 3];
            const k_scale = prim.f16ToF32(@truncate(kp));
            const k_min = prim.f16ToF32(@truncate(kp >> 16));

            var q_dot: f32 = 0.0;
            inline for (0..4) |i| {
                const nib: f32 = @floatFromInt((kn >> @as(u4, @intCast(i * 4))) & 0xF);
                q_dot = @mulAdd(f32, qv[i], nib, q_dot);
            }
            const score = warpSum(@mulAdd(f32, q_dot, k_scale, q_sum * k_min));

            const v_nibs: [*]align(2) const u16 = @ptrCast(@alignCast(v_row));
            const v_params: [*]align(4) const u32 = @ptrCast(@alignCast(v_row + 64));
            const vn = v_nibs[lane];
            const vp = v_params[lane >> 3];
            const v_scale = prim.f16ToF32(@truncate(vp));
            const v_min = prim.f16ToF32(@truncate(vp >> 16));

            const new_max = @max(m_max, score);
            const alpha = prim.fastExp(m_max - new_max);
            const p = prim.fastExp(score - new_max);
            const ps = p * v_scale;
            const pm = p * v_min;
            inline for (0..4) |i| {
                const nib: f32 = @floatFromInt((vn >> @as(u4, @intCast(i * 4))) & 0xF);
                acc[i] = @mulAdd(f32, ps, nib, @mulAdd(f32, acc[i], alpha, pm));
            }
            l_sum = @mulAdd(f32, l_sum, alpha, p);
            m_max = new_max;
        }
    }

    const dst_o = part_o + slot_idx * 128 + @as(usize, lane) * 4;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(dst_o))).* = .{ acc[0], acc[1], acc[2], acc[3] };
    if (lane == 0) {
        part_m[slot_idx] = m_max;
        part_l[slot_idx] = l_sum;
    }
}

/// Split-K FlashDecoding Stage 2 log-sum-exp reduction (+ optional `invRht128Warp` for `SealKV-Q4_1`).
/// Grid: `(num_heads_q, n_tok, 1)`, Block: `(32, 1, 1)`.
export fn glimmerFullAttnReduce(
    part_o: [*]const f32,
    part_m: [*]const f32,
    part_l: [*]const f32,
    out: [*]f32,
    num_heads_q: u32,
    n_splits: u32,
    use_inv_rht: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const hq: u32 = @workGroupId(0);
    const tok: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0);

    const base_slot: usize = ((@as(usize, tok) * num_heads_q) + hq) * n_splits;

    var g_max: f32 = -1.0e30;
    var s: u32 = 0;
    while (s < n_splits) : (s += 1) {
        const l = part_l[base_slot + s];
        if (l > 0.0) {
            const m = part_m[base_slot + s];
            if (m > g_max) g_max = m;
        }
    }

    var total_l: f32 = 0.0;
    var total_o: [4]f32 = @splat(0.0);
    s = 0;
    while (s < n_splits) : (s += 1) {
        const l = part_l[base_slot + s];
        if (l > 0.0) {
            const w = prim.fastExp(part_m[base_slot + s] - g_max);
            total_l = @mulAdd(f32, w, l, total_l);
            const src = part_o + (base_slot + s) * 128 + @as(usize, lane) * 4;
            const po: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(src))).*;
            inline for (0..4) |i| {
                total_o[i] = @mulAdd(f32, w, po[i], total_o[i]);
            }
        }
    }

    const inv_l: f32 = if (total_l > 0.0) 1.0 / total_l else 0.0;
    inline for (0..4) |i| total_o[i] *= inv_l;

    if (use_inv_rht != 0) {
        ops.kv_compact.invRht128Warp(sealkv_seed, &total_o, lane);
    }

    const q_stride: usize = @as(usize, num_heads_q) * 128;
    const dst = out + @as(usize, tok) * q_stride + @as(usize, hq) * 128 + @as(usize, lane) * 4;
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(dst))).* = .{
        total_o[0],
        total_o[1],
        total_o[2],
        total_o[3],
    };
}

// ============================================================================
// 8b. HMMA.16816 GQA-16:1 FlashAttention (SWA-2048 F16, Full F16, Full SealKV-Q4_1)
// ============================================================================
// Maps m=16 of `mma.sync.m16n8k16.row.col.f32.f16.f16.f32` to all 16 Q-heads of
// 1 KV-head for a single token (4 warps/CTA = 4 tokens = 64 Q-vectors reusing
// each BKV=16 K/V tile in 24.8 KiB SMEM, 0 causal divergence inside any warp, #157).

inline fn f32x2ToF16x2(lo: f32, hi: f32) u32 {
    const clo: f32 = @max(-65000.0, @min(65000.0, lo));
    const chi: f32 = @max(-65000.0, @min(65000.0, hi));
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

const fa_d_u32: u32 = 64; // 128 f16 = 64 u32
const fa_q_stride: u32 = 65; // +1 u32 pad -> 0 bank conflicts
const fa_bq: u32 = 64; // 4 warps (4 tokens) x 16 Q-heads
const fa_bkv: u32 = 16; // 2x n8 tiles = 1x k16 wave for P @ V
const fa_vt_stride_u32: u32 = 9; // 8 u32 (16 f16) + 1 u32 pad -> 0 bank conflicts
const fa_vt_stride_u16: u32 = fa_vt_stride_u32 * 2; // 18 u16

inline fn flashAttnTileMma16(
    fa_sq: [*]addrspace(.shared) const u32,
    fa_sk: [*]addrspace(.shared) const u32,
    fa_svt: [*]addrspace(.shared) const u32,
    wr0: u32,
    wr1: u32,
    group: u32,
    tid4: u32,
    kv_base: u32,
    my_win_start: u32,
    my_pos: u32,
    row_max0: *f32,
    row_max1: *f32,
    row_sum0: *f32,
    row_sum1: *f32,
    out_acc: *[16][4]f32,
) void {
    // 1. S[16, 16] = Q[16, 128] @ K[16, 128]^T via 8 x 2 HMMA.16816 (Q already scaled by inv_sqrt_128).
    var s_acc: [2][4]f32 = @splat(@splat(0.0));
    inline for (0..8) |ks| {
        const col0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
        const col1: u32 = col0 + 4;
        const a0 = fa_sq[wr0 * fa_q_stride + col0];
        const a1 = fa_sq[wr1 * fa_q_stride + col0];
        const a2 = fa_sq[wr0 * fa_q_stride + col1];
        const a3 = fa_sq[wr1 * fa_q_stride + col1];
        inline for (0..2) |ni| {
            const kr = @as(u32, @intCast(ni)) * 8 + group;
            const b0 = fa_sk[kr * fa_q_stride + col0];
            const b1 = fa_sk[kr * fa_q_stride + col1];
            hmma16816F16Acc(&s_acc[ni], a0, a1, a2, a3, b0, b1);
        }
    }

    // 2. Causal + SWA window mask & register-only online softmax.
    var lmax0: f32 = -1.0e30;
    var lmax1: f32 = -1.0e30;
    inline for (0..2) |ni| {
        const c0 = kv_base + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
        const c1 = c0 + 1;
        const m0 = (c0 >= my_win_start) and (c0 <= my_pos);
        const m1 = (c1 >= my_win_start) and (c1 <= my_pos);
        const v0 = if (m0) s_acc[ni][0] else -1.0e30;
        const v1 = if (m1) s_acc[ni][1] else -1.0e30;
        const v2 = if (m0) s_acc[ni][2] else -1.0e30;
        const v3 = if (m1) s_acc[ni][3] else -1.0e30;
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

    const new_max0 = @max(row_max0.*, lmax0);
    const new_max1 = @max(row_max1.*, lmax1);
    const rescale0 = prim.fastExp(row_max0.* - new_max0);
    const rescale1 = prim.fastExp(row_max1.* - new_max1);

    inline for (0..16) |di| {
        out_acc[di][0] *= rescale0;
        out_acc[di][1] *= rescale0;
        out_acc[di][2] *= rescale1;
        out_acc[di][3] *= rescale1;
    }

    var lsum0: f32 = 0.0;
    var lsum1: f32 = 0.0;
    var p_frag: [4]u32 = undefined;
    inline for (0..2) |ni| {
        const c0 = kv_base + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
        const c1 = c0 + 1;
        const m0 = (c0 >= my_win_start) and (c0 <= my_pos);
        const m1 = (c1 >= my_win_start) and (c1 <= my_pos);
        const p0: f32 = if (m0) prim.fastExp(s_acc[ni][0] - new_max0) else 0.0;
        const p1: f32 = if (m1) prim.fastExp(s_acc[ni][1] - new_max0) else 0.0;
        const p2: f32 = if (m0) prim.fastExp(s_acc[ni][2] - new_max1) else 0.0;
        const p3: f32 = if (m1) prim.fastExp(s_acc[ni][3] - new_max1) else 0.0;
        lsum0 += p0 + p1;
        lsum1 += p2 + p3;
        p_frag[ni * 2 + 0] = f32x2ToF16x2(p0, p1);
        p_frag[ni * 2 + 1] = f32x2ToF16x2(p2, p3);
    }
    lsum0 += shflBflyF32(lsum0, 1);
    lsum0 += shflBflyF32(lsum0, 2);
    lsum1 += shflBflyF32(lsum1, 1);
    lsum1 += shflBflyF32(lsum1, 2);

    row_sum0.* = row_sum0.* * rescale0 + lsum0;
    row_sum1.* = row_sum1.* * rescale1 + lsum1;
    row_max0.* = new_max0;
    row_max1.* = new_max1;

    // 3. O[16, 128] += P[16, 16] @ V[16, 128] via 16 HMMA.16816 (zero SMEM for P!).
    const col0: u32 = tid4;
    const col1: u32 = tid4 + 4;
    inline for (0..16) |di| {
        const d_row = @as(u32, @intCast(di)) * 8 + group;
        const b0 = fa_svt[d_row * fa_vt_stride_u32 + col0];
        const b1 = fa_svt[d_row * fa_vt_stride_u32 + col1];
        hmma16816F16Acc(&out_acc[di], p_frag[0], p_frag[1], p_frag[2], p_frag[3], b0, b1);
    }
}

inline fn flashAttnF16Core(
    comptime is_swa: bool,
    fa_sq: [*]addrspace(.shared) u32,
    fa_sk: [*]addrspace(.shared) u32,
    fa_svt: [*]addrspace(.shared) u32,
    q: [*]const f32,
    kv_buf: [*]const u16,
    out: [*]f32,
    pos_ids: [*]const u32,
    n_tok: u32,
    num_heads_q: u32,
    num_kv_heads: u32,
    sliding_window: u32,
    swa_ring_cap: u32,
) void {
    @setFloatMode(.optimized);
    const tok_base: u32 = @workGroupId(0) * 4;
    const hkv: u32 = @workGroupId(1);
    const hq_base: u32 = hkv * 16;
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const q_stride: usize = @as(usize, num_heads_q) * 128;
    const kv_dim: usize = @as(usize, num_kv_heads) * 128;

    // 1. Stage Q[4 tokens × 16 heads, 128] scaled by inv_sqrt_128 as packed f16x2.
    var idx: u32 = tid;
    while (idx < fa_bq * fa_d_u32) : (idx += 128) {
        const r64: u32 = idx >> 6;
        const c: u32 = idx & 63;
        const tok: u32 = tok_base + (r64 >> 4);
        const h_loc: u32 = r64 & 15;
        var pq: u32 = 0;
        if (tok < n_tok) {
            const qp = q + @as(usize, tok) * q_stride + @as(usize, hq_base + h_loc) * 128 + c * 2;
            pq = f32x2ToF16x2(qp[0] * inv_sqrt_128, qp[1] * inv_sqrt_128);
        }
        fa_sq[r64 * fa_q_stride + c] = pq;
    }
    barSync();

    const my_tok: u32 = tok_base + warp;
    const my_tok_valid: bool = my_tok < n_tok;
    const last_valid: u32 = @as(u32, @min(tok_base + 3, n_tok - 1));
    const pos_first: u32 = pos_ids[tok_base];
    const pos_last: u32 = pos_ids[last_valid];
    const cta_kv_start: u32 = if (comptime is_swa)
        (if (pos_first + 1 > sliding_window) (pos_first + 1 - sliding_window) else 0)
    else
        0;
    const cta_kv_end: u32 = pos_last + 1;

    const my_pos: u32 = if (my_tok_valid) pos_ids[my_tok] else 0;
    const my_win_start: u32 = if (comptime is_swa)
        (if (my_pos + 1 > sliding_window) (my_pos + 1 - sliding_window) else 0)
    else
        0;

    const wr0: u32 = warp * 16 + group;
    const wr1: u32 = wr0 + 8;
    const fa_svt_u16: [*]addrspace(.shared) u16 = @ptrCast(fa_svt);

    var row_max0: f32 = -1.0e30;
    var row_max1: f32 = -1.0e30;
    var row_sum0: f32 = 0.0;
    var row_sum1: f32 = 0.0;
    var out_acc: [16][4]f32 = @splat(@splat(0.0));

    var kv_base: u32 = cta_kv_start;
    var slot_base: u32 = if (comptime is_swa) (cta_kv_start % swa_ring_cap) else cta_kv_start;
    while (kv_base < cta_kv_end) : (kv_base += fa_bkv) {
        // 2a. Coalesced K[16, 128] F16x2 load (8 iters/thread, zero integer division inside loop!).
        var ki: u32 = tid;
        while (ki < fa_bkv * fa_d_u32) : (ki += 128) {
            const r: u32 = ki >> 6;
            const c: u32 = ki & 63;
            const t: u32 = kv_base + r;
            var pk: u32 = 0;
            if (t < cta_kv_end) {
                var sl: u32 = slot_base + r;
                if (comptime is_swa) {
                    if (sl >= swa_ring_cap) sl -= swa_ring_cap;
                }
                const k_u32: [*]align(4) const u32 = @ptrCast(@alignCast(kv_buf + (@as(usize, sl) * 2) * kv_dim + @as(usize, hkv) * 128));
                pk = k_u32[c];
            }
            fa_sk[r * fa_q_stride + c] = pk;
        }

        // 2b. Coalesced V[16, 128] F16 load -> transposed `fa_svt_u16[d * 18 + r]` (128 threads = 128 dims!).
        var r: u32 = 0;
        while (r < fa_bkv) : (r += 1) {
            const t: u32 = kv_base + r;
            const v_val: u16 = if (t < cta_kv_end) blk_v: {
                var sl: u32 = slot_base + r;
                if (comptime is_swa) {
                    if (sl >= swa_ring_cap) sl -= swa_ring_cap;
                }
                break :blk_v kv_buf[(@as(usize, sl) * 2 + 1) * kv_dim + @as(usize, hkv) * 128 + tid];
            } else 0;
            fa_svt_u16[tid * fa_vt_stride_u16 + r] = v_val;
        }
        barSync();

        if (my_tok_valid and kv_base <= my_pos and kv_base + fa_bkv > my_win_start) {
            flashAttnTileMma16(
                fa_sq,
                fa_sk,
                fa_svt,
                wr0,
                wr1,
                group,
                tid4,
                kv_base,
                my_win_start,
                my_pos,
                &row_max0,
                &row_max1,
                &row_sum0,
                &row_sum1,
                &out_acc,
            );
        }
        barSync();
        slot_base += fa_bkv;
        if (comptime is_swa) {
            if (slot_base >= swa_ring_cap) slot_base -= swa_ring_cap;
        }
    }

    if (my_tok_valid) {
        const inv0: f32 = if (row_sum0 > 0.0) 1.0 / row_sum0 else 0.0;
        const inv1: f32 = if (row_sum1 > 0.0) 1.0 / row_sum1 else 0.0;
        const dst0 = out + @as(usize, my_tok) * q_stride + @as(usize, hq_base + group) * 128;
        const dst1 = out + @as(usize, my_tok) * q_stride + @as(usize, hq_base + group + 8) * 128;
        inline for (0..16) |di| {
            const c0: u32 = @as(u32, @intCast(di)) * 8 + tid4 * 2;
            dst0[c0] = out_acc[di][0] * inv0;
            dst0[c0 + 1] = out_acc[di][1] * inv0;
            dst1[c0] = out_acc[di][2] * inv1;
            dst1[c0 + 1] = out_acc[di][3] * inv1;
        }
    }
}

var fa_swa_sq: [fa_bq * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_swa_sk: [fa_bkv * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_swa_svt: [128 * fa_vt_stride_u32]u32 addrspace(.shared) = undefined;

/// `HMMA.16816` GQA-16:1 FlashAttention for local SWA-2048 F16 ring KV cache (`#157`).
/// Grid: `(ceil(n_tok / 4), num_kv_heads, 1)`, Block: `(128, 1, 1)`.
export fn glimmerSwaFlashAttnF16(
    q: [*]const f32,
    kv_ring: [*]const u16,
    out: [*]f32,
    pos_ids: [*]const u32,
    n_tok: u32,
    num_heads_q: u32,
    num_kv_heads: u32,
    sliding_window: u32,
    swa_ring_cap: u32,
) callconv(.kernel) void {
    flashAttnF16Core(true, &fa_swa_sq, &fa_swa_sk, &fa_swa_svt, q, kv_ring, out, pos_ids, n_tok, num_heads_q, num_kv_heads, sliding_window, swa_ring_cap);
}

var fa_full_sq: [fa_bq * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_full_sk: [fa_bkv * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_full_svt: [128 * fa_vt_stride_u32]u32 addrspace(.shared) = undefined;

/// `HMMA.16816` GQA-16:1 FlashAttention for global NoPE F16 KV cache (`#157`).
/// Grid: `(ceil(n_tok / 4), num_kv_heads, 1)`, Block: `(128, 1, 1)`.
export fn glimmerFullFlashAttnF16(
    q: [*]const f32,
    kv_cache: [*]const u16,
    out: [*]f32,
    pos_ids: [*]const u32,
    n_tok: u32,
    num_heads_q: u32,
    num_kv_heads: u32,
) callconv(.kernel) void {
    flashAttnF16Core(false, &fa_full_sq, &fa_full_sk, &fa_full_svt, q, kv_cache, out, pos_ids, n_tok, num_heads_q, num_kv_heads, 0, 1);
}

var fa_seal_sq: [fa_bq * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_seal_sk: [fa_bkv * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_seal_svt: [128 * fa_vt_stride_u32]u32 addrspace(.shared) = undefined;

/// `HMMA.16816` GQA-16:1 FlashAttention for global NoPE `SealKV-Q4_1` (`RHT128 + Q4_1 + Sink16`, `#157`).
/// Rotates `Q` into `RHT128` once, dequantizes `BKV=16` `SealKV-Q4_1`/`Sink16` tiles into FP16 SMEM,
/// computes `QK^T` & `PV` on Tensor Cores, and applies `invRht128Warp` on output reusing `fa_seal_sq`.
/// Grid: `(ceil(n_tok / 4), num_kv_heads, 1)`, Block: `(128, 1, 1)`.
export fn glimmerFullFlashAttnSealQ4(
    q: [*]const f32,
    kv_q4: [*]const u8,
    kv_sink: [*]const f32,
    out: [*]f32,
    pos_ids: [*]const u32,
    n_tok: u32,
    num_heads_q: u32,
    num_kv_heads: u32,
    sink_tokens: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tok_base: u32 = @workGroupId(0) * 4;
    const hkv: u32 = @workGroupId(1);
    const hq_base: u32 = hkv * 16;
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const q_stride: usize = @as(usize, num_heads_q) * 128;
    const kv_dim: usize = @as(usize, num_kv_heads) * 128;
    const pos_q4_bytes: usize = 2 * @as(usize, num_kv_heads) * sealkv_head_bytes;

    const my_tok: u32 = tok_base + warp;
    const my_tok_valid: bool = my_tok < n_tok;

    // 1. Stage Q[16 heads, 128] per warp: scale by inv_sqrt_128 + RHT128 -> packed f16x2 in `fa_seal_sq`.
    if (my_tok_valid) {
        var h_loc: u32 = 0;
        while (h_loc < 16) : (h_loc += 1) {
            const qp = q + @as(usize, my_tok) * q_stride + @as(usize, hq_base + h_loc) * 128 + @as(usize, lane) * 4;
            const qr: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(qp))).*;
            var qv: [4]f32 = .{ qr[0] * inv_sqrt_128, qr[1] * inv_sqrt_128, qr[2] * inv_sqrt_128, qr[3] * inv_sqrt_128 };
            ops.kv_compact.rht128Warp(sealkv_seed, &qv, lane);
            const row_off: u32 = (warp * 16 + h_loc) * fa_q_stride + lane * 2;
            fa_seal_sq[row_off] = f32x2ToF16x2(qv[0], qv[1]);
            fa_seal_sq[row_off + 1] = f32x2ToF16x2(qv[2], qv[3]);
        }
    } else {
        var h_loc: u32 = 0;
        while (h_loc < 16) : (h_loc += 1) {
            const row_off: u32 = (warp * 16 + h_loc) * fa_q_stride + lane * 2;
            fa_seal_sq[row_off] = 0;
            fa_seal_sq[row_off + 1] = 0;
        }
    }
    barSync();

    const last_valid: u32 = @as(u32, @min(tok_base + 3, n_tok - 1));
    const cta_kv_end: u32 = pos_ids[last_valid] + 1;
    const my_pos: u32 = if (my_tok_valid) pos_ids[my_tok] else 0;

    const wr0: u32 = warp * 16 + group;
    const wr1: u32 = wr0 + 8;
    const fa_svt_u16: [*]addrspace(.shared) u16 = @ptrCast(&fa_seal_svt);

    var row_max0: f32 = -1.0e30;
    var row_max1: f32 = -1.0e30;
    var row_sum0: f32 = 0.0;
    var row_sum1: f32 = 0.0;
    var out_acc: [16][4]f32 = @splat(@splat(0.0));

    var kv_base: u32 = 0;
    while (kv_base < cta_kv_end) : (kv_base += fa_bkv) {
        // 2. Each of 4 warps dequantizes 4 KV tokens (`loc_t = warp*4 + j`) into `fa_seal_sk` & `fa_seal_svt`.
        var j: u32 = 0;
        while (j < 4) : (j += 1) {
            const loc_t: u32 = warp * 4 + j;
            const t: u32 = kv_base + loc_t;
            var kv_f: [4]f32 = @splat(0.0);
            var vv_f: [4]f32 = @splat(0.0);
            if (t < cta_kv_end) {
                if (t < sink_tokens) {
                    const sk_p = kv_sink + (@as(usize, t) * 2) * kv_dim + @as(usize, hkv) * 128 + @as(usize, lane) * 4;
                    const sv_p = kv_sink + (@as(usize, t) * 2 + 1) * kv_dim + @as(usize, hkv) * 128 + @as(usize, lane) * 4;
                    kv_f = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sk_p))).*;
                    vv_f = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sv_p))).*;
                } else {
                    const k_row = kv_q4 + @as(usize, t) * pos_q4_bytes + @as(usize, hkv) * sealkv_head_bytes;
                    const v_row = kv_q4 + @as(usize, t) * pos_q4_bytes + (@as(usize, num_kv_heads) + hkv) * sealkv_head_bytes;
                    const kn = @as([*]align(2) const u16, @ptrCast(@alignCast(k_row)))[lane];
                    const kp = @as([*]align(4) const u32, @ptrCast(@alignCast(k_row + 64)))[lane >> 3];
                    const ks = prim.f16ToF32(@truncate(kp));
                    const km = prim.f16ToF32(@truncate(kp >> 16));
                    const vn = @as([*]align(2) const u16, @ptrCast(@alignCast(v_row)))[lane];
                    const vp = @as([*]align(4) const u32, @ptrCast(@alignCast(v_row + 64)))[lane >> 3];
                    const vs = prim.f16ToF32(@truncate(vp));
                    const vm = prim.f16ToF32(@truncate(vp >> 16));
                    inline for (0..4) |i| {
                        const knib: f32 = @floatFromInt((kn >> @as(u4, @intCast(i * 4))) & 0xF);
                        const vnib: f32 = @floatFromInt((vn >> @as(u4, @intCast(i * 4))) & 0xF);
                        kv_f[i] = @mulAdd(f32, knib, ks, km);
                        vv_f[i] = @mulAdd(f32, vnib, vs, vm);
                    }
                }
            }
            const k_off: u32 = loc_t * fa_q_stride + lane * 2;
            fa_seal_sk[k_off] = f32x2ToF16x2(kv_f[0], kv_f[1]);
            fa_seal_sk[k_off + 1] = f32x2ToF16x2(kv_f[2], kv_f[3]);
            const v_p0 = f32x2ToF16x2(vv_f[0], vv_f[1]);
            const v_p1 = f32x2ToF16x2(vv_f[2], vv_f[3]);
            const d_base: u32 = lane * 4;
            fa_svt_u16[(d_base + 0) * fa_vt_stride_u16 + loc_t] = @truncate(v_p0);
            fa_svt_u16[(d_base + 1) * fa_vt_stride_u16 + loc_t] = @truncate(v_p0 >> 16);
            fa_svt_u16[(d_base + 2) * fa_vt_stride_u16 + loc_t] = @truncate(v_p1);
            fa_svt_u16[(d_base + 3) * fa_vt_stride_u16 + loc_t] = @truncate(v_p1 >> 16);
        }
        barSync();

        if (my_tok_valid and kv_base <= my_pos) {
            flashAttnTileMma16(
                &fa_seal_sq,
                &fa_seal_sk,
                &fa_seal_svt,
                wr0,
                wr1,
                group,
                tid4,
                kv_base,
                0,
                my_pos,
                &row_max0,
                &row_max1,
                &row_sum0,
                &row_sum1,
                &out_acc,
            );
        }
        barSync();
    }

    // 3. Normalize + inverse RHT128 reusing `fa_seal_sq` (`16,640 B >= 4 warps × 8 heads × 128 f32 = 16,384 B`).
    if (my_tok_valid) {
        const inv0: f32 = if (row_sum0 > 0.0) 1.0 / row_sum0 else 0.0;
        const inv1: f32 = if (row_sum1 > 0.0) 1.0 / row_sum1 else 0.0;
        const sq_f32: [*]addrspace(.shared) f32 = @ptrCast(&fa_seal_sq);
        const warp_f32 = sq_f32 + @as(usize, warp) * 8 * 128;

        inline for (0..2) |half_h| {
            const inv_s: f32 = if (half_h == 0) inv0 else inv1;
            inline for (0..16) |di| {
                const c0: u32 = @as(u32, @intCast(di)) * 8 + tid4 * 2;
                warp_f32[group * 128 + c0] = out_acc[di][half_h * 2 + 0] * inv_s;
                warp_f32[group * 128 + c0 + 1] = out_acc[di][half_h * 2 + 1] * inv_s;
            }
            asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });

            var h8: u32 = 0;
            while (h8 < 8) : (h8 += 1) {
                const src_off: u32 = h8 * 128 + lane * 4;
                var ov: [4]f32 = .{
                    warp_f32[src_off + 0],
                    warp_f32[src_off + 1],
                    warp_f32[src_off + 2],
                    warp_f32[src_off + 3],
                };
                ops.kv_compact.invRht128Warp(sealkv_seed, &ov, lane);
                const dst = out + @as(usize, my_tok) * q_stride + @as(usize, hq_base + @as(u32, @intCast(half_h)) * 8 + h8) * 128 + @as(usize, lane) * 4;
                @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(dst))).* = .{ ov[0], ov[1], ov[2], ov[3] };
            }
            asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });
        }
    }
}

// ============================================================================
// 9. Per-Head Sigmoid Attention Output Gate + fused Q8_1 Quantization
// ============================================================================
// Grid: (ceil(q_dim / 256), n_tok, 1), Block: (256, 1, 1) (8 warps = 8 Q8_1 blocks/CTA).
// Computes y = attn_out * sigmoid(gate) and quantizes to block-32 Q8_1 for `o_proj`.

export fn glimmerAttnOutputGateQ81(
    attn_out: [*]f32,
    gate: [*]const f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    out_sum: [*]f32,
    q_dim: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const n_blocks: u32 = q_dim >> 5;
    const blk: u32 = @workGroupId(0) * 8 + warp;
    if (blk >= n_blocks) return;

    const row: u32 = @workGroupId(1);
    const a_row = attn_out + @as(usize, row) * q_dim;
    const g_row = gate + @as(usize, row) * q_dim;
    const dst_q = out_q8 + @as(usize, row) * (q_dim >> 2);
    const dst_sc = out_sc + @as(usize, row) * n_blocks;
    const dst_sm = out_sum + @as(usize, row) * n_blocks;

    const idx: u32 = blk * 32 + lane;
    const y = a_row[idx] * prim.sigmoid(g_row[idx]);
    a_row[idx] = y;
    warpQuantQ81(y, dst_q, dst_sc, dst_sm, blk, lane);
}

// ============================================================================
// 10. Fused SwiGLU (`silu(gate) * up`) + block-32 Q8_1 Quantization
// ============================================================================
// Grid: (ceil(inter_dim / 256), n_tok, 1), Block: (256, 1, 1) (8 warps = 8 Q8_1 blocks/CTA).

export fn glimmerSwigluQ81(
    gate: [*]f32,
    up: [*]const f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    out_sum: [*]f32,
    inter_dim: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const n_blocks: u32 = inter_dim >> 5;
    const blk: u32 = @workGroupId(0) * 8 + warp;
    if (blk >= n_blocks) return;

    const row: u32 = @workGroupId(1);
    const g_row = gate + @as(usize, row) * inter_dim;
    const u_row = up + @as(usize, row) * inter_dim;
    const dst_q = out_q8 + @as(usize, row) * (inter_dim >> 2);
    const dst_sc = out_sc + @as(usize, row) * n_blocks;
    const dst_sm = out_sum + @as(usize, row) * n_blocks;

    const idx: u32 = blk * 32 + lane;
    const y = prim.silu(g_row[idx]) * u_row[idx];
    g_row[idx] = y;
    warpQuantQ81(y, dst_q, dst_sc, dst_sm, blk, lane);
}

// ============================================================================
// 11. Final Logit Output Multiplier + Gemma-style Tanh Softcapping
// ============================================================================
// Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1).
// logits[i] = softcap * tanh((logits[i] * output_multiplier) / softcap).

export fn glimmerLogitSoftcap(
    logits: [*]f32,
    total_elems: u32,
    output_multiplier: f32,
    softcap: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= total_elems) return;

    const scaled = logits[idx] * output_multiplier;
    if (softcap <= 0.0) {
        logits[idx] = scaled;
        return;
    }
    const z = scaled / softcap;
    const az = @abs(z);
    const e = if (az > 10.0) @as(f32, 0.0) else prim.fastExp(-2.0 * az);
    const t = (1.0 - e) / (1.0 + e);
    const th = if (z < 0.0) -t else t;
    logits[idx] = softcap * th;
}

// ============================================================================
// 12. DFlash-2 Target Hidden-State Tap Copy (`[W, H] -> [W, 5 * H]` at tap slot)
// ============================================================================
// Grid: (ceil(hidden_size / 256), n_tok, 1), Block: (256, 1, 1).

export fn glimmerCopyTap(
    hidden: [*]const f32,
    taps_out: [*]f32,
    hidden_size: u32,
    tap_idx: u32,
    num_taps: u32,
) callconv(.kernel) void {
    const col: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const tok: u32 = @workGroupId(1);
    if (col >= hidden_size) return;

    const src_off: usize = @as(usize, tok) * hidden_size + col;
    const dst_off: usize = (@as(usize, tok) * num_taps + tap_idx) * hidden_size + col;
    taps_out[dst_off] = hidden[src_off];
}

// ============================================================================
// 13. Two-Stage Vocabulary Argmax (reuses `ops.reduce_argmax`)
// ============================================================================

var argmax_smem_v: [8]f32 addrspace(.shared) = undefined;
var argmax_smem_i: [8]u32 addrspace(.shared) = undefined;

/// Stage 1: Grid `(256, n_tok, 1)`, Block `(256, 1, 1)`.
export fn glimmerArgmaxStage1(
    logits: [*]const f32,
    part_val: [*]f32,
    part_idx: [*]u32,
    vocab_size: u32,
) callconv(.kernel) void {
    const gid: u32 = @workGroupId(0);
    const tok: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0);
    const row_logits = logits + @as(usize, tok) * vocab_size;
    const row_pv = part_val + @as(usize, tok) * 256;
    const row_pi = part_idx + @as(usize, tok) * 256;
    ops.reduce_argmax.argmaxStage1Top1(256, 256, row_logits, row_pv, row_pi, vocab_size, gid, tid, &argmax_smem_v, &argmax_smem_i);
}

/// Stage 2: Grid `(n_tok, 1, 1)`, Block `(256, 1, 1)`.
export fn glimmerArgmaxStage2(
    part_val: [*]const f32,
    part_idx: [*]const u32,
    out_val: [*]f32,
    out_idx: [*]u32,
) callconv(.kernel) void {
    const tok: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const row_pv = part_val + @as(usize, tok) * 256;
    const row_pi = part_idx + @as(usize, tok) * 256;
    ops.reduce_argmax.argmaxStage2Top1(256, row_pv, row_pi, &out_idx[tok], &out_val[tok], tid, &argmax_smem_v, &argmax_smem_i);
}

var topk16_smem_v: [8]f32 addrspace(.shared) = undefined;
var topk16_smem_i: [8]u32 addrspace(.shared) = undefined;
var topk16_win_i: u32 addrspace(.shared) = undefined;

/// Stage 1 of two-stage GPU Top-16 over vocabulary (`64` CTAs × `16` = `1024` candidates/row, `#154`).
/// Uses a single `u32` per-thread bitmask (handles `vocab_size <= 524,288`) over L1-resident logits
/// for **0 SASS register spills**.
/// Grid: `(64, n_tok, 1)`, Block: `(256, 1, 1)`.
export fn glimmerTopK16Stage1(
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
export fn glimmerTopK16Stage2(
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

// ============================================================================
// 14. Runtime FP16 LoRA (`y += eff_scale * B(A * x)`, `#153`)
// ============================================================================
// Preserves Q4_K QAT calibration (`~29.7 MiB` VRAM for 104 r=8 adapters) with
// 0 SASS register spills and 100% coalesced warp reads on pre-transposed `B_T`.

var lora_a_smem: [8]f32 addrspace(.shared) = undefined;

/// Stage 1: `z[tok, r] = sum_{k=0..in_dim-1} A_f16[r, k] * x_f32[tok, k]`.
/// Grid: `(rank, n_tok, 1)`, Block: `(256, 1, 1)` (8 warps).
export fn glimmerLoraProjectA(
    a_f16: [*]const u16,
    x_f32: [*]const f32,
    z_f32: [*]f32,
    rank: u32,
    in_dim: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const r: u32 = @workGroupId(0);
    const tok: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const a_row = a_f16 + @as(usize, r) * in_dim;
    const x_row = x_f32 + @as(usize, tok) * in_dim;

    var acc: f32 = 0.0;
    var k: u32 = tid;
    while (k < in_dim) : (k += 256) {
        const av: f32 = @floatCast(@as(f16, @bitCast(a_row[k])));
        acc = @mulAdd(f32, av, x_row[k], acc);
    }

    acc = warpSum(acc);
    if (lane == 0) lora_a_smem[warp] = acc;
    barSync();

    if (warp == 0) {
        var total: f32 = if (lane < 8) lora_a_smem[lane] else 0.0;
        total = warpSum(total);
        if (lane == 0) {
            z_f32[@as(usize, tok) * rank + r] = total;
        }
    }
}

/// Stage 2: `y[tok, out] += eff_scale * sum_{r=0..rank-1} B_T_f16[r, out] * z[tok, r]`.
/// `B_T_f16` is pre-transposed `[rank, out_dim]` at load time for coalesced warp reads.
/// Grid: `(ceil(out_dim / 256), n_tok, 1)`, Block: `(256, 1, 1)`.
export fn glimmerLoraAddB(
    b_t_f16: [*]const u16,
    z_f32: [*]const f32,
    y_f32: [*]f32,
    eff_scale: f32,
    rank: u32,
    out_dim: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const out: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const tok: u32 = @workGroupId(1);
    if (out >= out_dim) return;

    const z_row = z_f32 + @as(usize, tok) * rank;
    var acc: f32 = 0.0;
    var r: u32 = 0;
    while (r < rank) : (r += 1) {
        const bv: f32 = @floatCast(@as(f16, @bitCast(b_t_f16[@as(usize, r) * out_dim + out])));
        acc = @mulAdd(f32, bv, z_row[r], acc);
    }
    const y_idx: usize = @as(usize, tok) * out_dim + out;
    y_f32[y_idx] = @mulAdd(f32, eff_scale, acc, y_f32[y_idx]);
}
