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

inline fn dp4aU8S8(a: u32, b: u32, c: i32) i32 {
    return asm volatile ("dp4a.u32.s32 %[d], %[a], %[b], %[c];"
        : [d] "=r" (-> i32),
        : [a] "r" (a),
          [b] "r" (b),
          [c] "r" (c),
    );
}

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
    const tot = ops.norm.blockSum256(sq_sum, &rms_smem_red, tid);
    const rstd: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + eps);

    const n_blocks: u32 = d >> 5;
    const dst_q = out_q8 + @as(usize, row) * (d >> 2);
    const dst_sc = out_sc + @as(usize, row) * n_blocks;
    const dst_sm = out_sum + @as(usize, row) * n_blocks;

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

// ============================================================================
// 3. Fused Post-Sublayer Sandwich RMSNorm + Residual Add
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
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);

    const b_row = branch + @as(usize, row) * d;
    const r_row = residual + @as(usize, row) * d;

    var sq_sum: f32 = 0.0;
    var i: u32 = tid;
    while (i < d) : (i += 256) {
        const v = b_row[i];
        sq_sum = @mulAdd(f32, v, v, sq_sum);
    }
    const tot = ops.norm.blockSum256(sq_sum, &post_smem_red, tid);
    const rstd: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + post_eps);

    i = tid;
    while (i < d) : (i += 256) {
        const w = loadNormScalar(weight, i, weight_fmt) + weight_offset;
        r_row[i] = @mulAdd(f32, b_row[i] * rstd, w, r_row[i]);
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
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const out_row: u32 = @workGroupId(0) * 4 + warp;
    if (out_row >= n_rows) return;

    const n_blocks: usize = k_cols / 256;
    const row_ptr = w_base + @as(usize, out_row) * n_blocks * q4k_block_bytes;

    const p: u32 = lane >> 3;
    const w_in_p: u32 = lane & 7;
    const sub_lo: u32 = p * 2;
    const sub_hi: u32 = sub_lo + 1;

    var acc: f32 = 0.0;
    var blk: usize = 0;
    while (blk < n_blocks) : (blk += 1) {
        const bp = row_ptr + blk * q4k_block_bytes;
        const hdr = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(bp))).*;
        const qs_ptr: [*]align(4) const u32 = @ptrCast(@alignCast(bp + 16));
        const qs_word: u32 = qs_ptr[lane];

        const w_lo: u32 = qs_word & 0x0f0f0f0f;
        const w_hi: u32 = (qs_word >> 4) & 0x0f0f0f0f;
        const f_lo = decodeQ4KHeader(hdr, sub_lo);
        const f_hi = decodeQ4KHeader(hdr, sub_hi);

        const s_lo: usize = blk * 8 + sub_lo;
        const s_hi: usize = blk * 8 + sub_hi;

        const dp_lo = dp4aU8S8(w_lo, x_q8[s_lo * 8 + w_in_p], 0);
        const dp_hi = dp4aU8S8(w_hi, x_q8[s_hi * 8 + w_in_p], 0);
        acc = @mulAdd(f32, @floatFromInt(dp_lo), f_lo.d * x_sc[s_lo], acc);
        acc = @mulAdd(f32, @floatFromInt(dp_hi), f_hi.d * x_sc[s_hi], acc);
        if (w_in_p == 0) {
            acc = @mulAdd(f32, -f_lo.m, x_sum[s_lo], acc);
            acc = @mulAdd(f32, -f_hi.m, x_sum[s_hi], acc);
        }
    }

    const total = warpSum(acc);
    if (lane == 0) out[out_row] = total;
}

/// Multi-row `Q4_K x Q8_1` GEMM (`TM = 8` tokens/tile; higher SM occupancy than `TM = 16`).
/// Grid: `(ceil(n_rows / 4), ceil(n_tok / 8), 1)`, Block: `(128, 1, 1)`.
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
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const out_row: u32 = @workGroupId(0) * 4 + warp;
    const tok_base: u32 = @workGroupId(1) * 8;
    if (out_row >= n_rows or tok_base >= n_tok) return;

    const tile_m: u32 = @as(u32, @min(8, n_tok - tok_base));
    const n_blocks: usize = k_cols / 256;
    const n_sub32: usize = k_cols / 32;
    const q8_stride: usize = k_cols / 4;
    const row_ptr = w_base + @as(usize, out_row) * n_blocks * q4k_block_bytes;

    const p: u32 = lane >> 3;
    const w_in_p: u32 = lane & 7;
    const sub_lo: u32 = p * 2;
    const sub_hi: u32 = sub_lo + 1;

    var acc: [8]f32 = @splat(0.0);

    var blk: usize = 0;
    while (blk < n_blocks) : (blk += 1) {
        const bp = row_ptr + blk * q4k_block_bytes;
        const hdr = @as(*align(16) const @Vector(4, u32), @ptrCast(@alignCast(bp))).*;
        const qs_ptr: [*]align(4) const u32 = @ptrCast(@alignCast(bp + 16));
        const qs_word: u32 = qs_ptr[lane];

        const w_lo: u32 = qs_word & 0x0f0f0f0f;
        const w_hi: u32 = (qs_word >> 4) & 0x0f0f0f0f;
        const f_lo = decodeQ4KHeader(hdr, sub_lo);
        const f_hi = decodeQ4KHeader(hdr, sub_hi);

        const s_lo: usize = blk * 8 + sub_lo;
        const s_hi: usize = blk * 8 + sub_hi;

        inline for (0..8) |r| {
            if (r < tile_m) {
                const tr: usize = tok_base + r;
                const xq = x_q8 + tr * q8_stride;
                const xs = x_sc + tr * n_sub32;
                const xm = x_sum + tr * n_sub32;

                const dp_lo = dp4aU8S8(w_lo, xq[s_lo * 8 + w_in_p], 0);
                const dp_hi = dp4aU8S8(w_hi, xq[s_hi * 8 + w_in_p], 0);
                acc[r] = @mulAdd(f32, @floatFromInt(dp_lo), f_lo.d * xs[s_lo], acc[r]);
                acc[r] = @mulAdd(f32, @floatFromInt(dp_hi), f_hi.d * xs[s_hi], acc[r]);
                if (w_in_p == 0) {
                    acc[r] = @mulAdd(f32, -f_lo.m, xm[s_lo], acc[r]);
                    acc[r] = @mulAdd(f32, -f_hi.m, xm[s_hi], acc[r]);
                }
            }
        }
    }

    inline for (0..8) |r| {
        if (r < tile_m) {
            const total = warpSum(acc[r]);
            if (lane == 0) {
                out[@as(usize, tok_base + r) * n_rows + out_row] = total;
            }
        }
    }
}

var q4k16_sa: [16 * 65]u32 addrspace(.shared) = undefined;
var q4k16_sb: [32 * 65]u32 addrspace(.shared) = undefined;
var q4k16_xs: [8 * 16]f32 addrspace(.shared) = undefined;
var q4k16_xm: [8 * 16]f32 addrspace(.shared) = undefined;
var q4k16_ws: [8 * 32]f32 addrspace(.shared) = undefined;
var q4k16_wm: [8 * 32]f32 addrspace(.shared) = undefined;

/// Superblock-coalesced GGUF `Q4_K x Q8_1` `IMMA.16832` GEMM (`BM = 16, BN = 32, BK = 256`).
/// Grid: `(ceil(n_rows / 32), ceil(n_tok / 16), 1)`, Block: `(128, 1, 1)`.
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
    ops.imma_gemm.gemmQ4kImma16(
        true,
        &q4k16_sa,
        &q4k16_sb,
        &q4k16_xs,
        &q4k16_xm,
        &q4k16_ws,
        &q4k16_wm,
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

var q4k64_sa: [64 * 20]u32 addrspace(.shared) = undefined;
var q4k64_sb: [64 * 20]u32 addrspace(.shared) = undefined;
var q4k64_xs: [128]f32 addrspace(.shared) = undefined;
var q4k64_xm: [128]f32 addrspace(.shared) = undefined;
var q4k64_ws: [8 * 64]f32 addrspace(.shared) = undefined;
var q4k64_wm: [8 * 64]f32 addrspace(.shared) = undefined;

/// Native GGUF `Q4_K x Q8_1` `IMMA.16832` INT8 Tensor Core GEMM (`BM = 64, BN = 64, BK = 64`).
/// Peak Tensor Core throughput for batched prefill (`n_tok > 16`).
/// Grid: `(ceil(n_rows / 64), ceil(n_tok / 64), 1)`, Block: `(128, 1, 1)`.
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
        .{ .bm = 64, .bn = 64, .stride_u32 = 20, .has_x_sum = true },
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
