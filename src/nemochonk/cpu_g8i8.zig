//! Multi-threaded CPU cold-expert evaluator for NemoChonk `g8i8` (`2.0625 bpw`) experts.
//!
//! Mirrors the GPU `rht256Warp + g8i8HotW1/W2` kernels bit-for-bit on raw `mmap`'d
//! `blk.<LL>.g8i8.bin` AoS pointers (`[f16 scale][32 x (idx, sign)]`), guaranteeing
//! exact numerical consistency between GPU hot slabs, GPU PCIe-ring slabs, and CPU
//! cold execution across `.silent`, `.balanced`, and `.max` policies.

const std = @import("std");
const quant = @import("quant");
const g8 = quant.g8i8;
const avx2 = quant.avx2;

/// Latent MoE bottleneck dimension (`3 x 256`).
pub const latent_dim: usize = 768;
/// Routed expert intermediate dimension (`16 x 256`).
pub const hidden_dim: usize = 4096;
/// Number of 32-element quantization blocks per latent vector (`24`).
pub const latent_blocks: usize = latent_dim / 32;
/// Number of 32-element quantization blocks per intermediate vector (`128`).
pub const hidden_blocks: usize = hidden_dim / 32;
/// Padded row stride (`+64 B`) matching `cpu_mxfp4_prefill.hidden_stride`.
pub const hidden_stride: usize = hidden_dim + 64;

const rht_block: usize = 256;
const inv_sqrt_256: f32 = 1.0 / 16.0;
const g8_row_w1_bytes: usize = 3 * g8.block_bytes; // 198
const g8_row_w2_bytes: usize = 16 * g8.block_bytes; // 1056

/// Deterministic `±1.0` `SealKV` `RHT-256` diagonal signs (seed `0x5E41_4B56`),
/// bit-identical to `ops.kv_compact.sealkv_seed` and `quant_nemochonk_g8i8.py`.
pub const sealkv_signs: [rht_block]f32 = blk: {
    var out: [rht_block]f32 = undefined;
    var state: u32 = 0x5E41_4B56;
    for (&out) |*dst| {
        state = state *% 1664525 +% 1013904223;
        dst.* = if ((state >> 31) == 0) 1.0 else -1.0;
    }
    break :blk out;
};

/// Forward `RHT-256` (`H_256 D / 16`) in place on one 256-float block.
pub fn rht256InPlace(v: *[rht_block]f32) void {
    @setFloatMode(.optimized);
    var i: usize = 0;
    while (i < rht_block) : (i += 8) {
        const xv: @Vector(8, f32) = v[i..][0..8].*;
        const sv: @Vector(8, f32) = sealkv_signs[i..][0..8].*;
        v[i..][0..8].* = xv * sv;
    }
    var step: usize = 1;
    while (step < rht_block) : (step *= 2) {
        var base: usize = 0;
        while (base < rht_block) : (base += step * 2) {
            if (step >= 8) {
                var j: usize = 0;
                while (j < step) : (j += 8) {
                    const a: @Vector(8, f32) = v[base + j ..][0..8].*;
                    const b: @Vector(8, f32) = v[base + j + step ..][0..8].*;
                    v[base + j ..][0..8].* = a + b;
                    v[base + j + step ..][0..8].* = a - b;
                }
            } else {
                for (0..step) |j| {
                    const a = v[base + j];
                    const b = v[base + j + step];
                    v[base + j] = a + b;
                    v[base + j + step] = a - b;
                }
            }
        }
    }
    const scale: @Vector(8, f32) = @splat(inv_sqrt_256);
    i = 0;
    while (i < rht_block) : (i += 8) {
        const xv: @Vector(8, f32) = v[i..][0..8].*;
        v[i..][0..8].* = xv * scale;
    }
}

/// Applies block-256 `RHT-256` to `src` (`len` multiple of 256) and writes into `dst`.
pub fn rht256Blocks(src: []const f32, dst: []f32) void {
    std.debug.assert(src.len == dst.len and (src.len % rht_block) == 0);
    const n_blks = src.len / rht_block;
    for (0..n_blks) |b| {
        const off = b * rht_block;
        @memcpy(dst[off..][0..rht_block], src[off..][0..rht_block]);
        rht256InPlace(dst[off..][0..rht_block]);
    }
}

inline fn unpackPair8F32(idx: u8, sign: u8) @Vector(8, f32) {
    const w = g8.decodePair8(&g8.codebook_v2, idx, sign);
    const bytes: [8]i8 = @bitCast(w);
    const iv: @Vector(8, i8) = bytes;
    return @floatFromInt(iv);
}

/// Dot product of one on-disk AoS `g8i8` row (`n_blks * 66 B`) against an already-rotated
/// FP32 vector `x_rot[n_blks * 256]`.
pub fn dotRowG8i8F32(comptime n_blks: usize, row_ptr: [*]const u8, x_rot: [*]const f32) f32 {
    @setFloatMode(.optimized);
    var total: f32 = 0.0;
    for (0..n_blks) |blk| {
        const bp = row_ptr + blk * g8.block_bytes;
        const sc: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little)));
        const xp = x_rot + blk * rht_block;
        var acc: @Vector(8, f32) = @splat(0.0);
        for (0..32) |vi| {
            const wv = unpackPair8F32(bp[2 + vi * 2], bp[3 + vi * 2]);
            const xv: @Vector(8, f32) = (xp + vi * 8)[0..8].*;
            acc = @mulAdd(@Vector(8, f32), wv, xv, acc);
        }
        total = @mulAdd(f32, @reduce(.Add, acc), sc, total);
    }
    return total;
}

/// Computes `clamped_relu2(16.0)` matching `kernels.zig` and `cpu_mxfp4_pool.zig`.
inline fn clampedRelu2Host(x: f32) f32 {
    if (x <= 0.0) return 0.0;
    const z = x * (1.0 / 16.0);
    if (z >= 5.5) return 256.0;
    const z2 = z * z;
    const num = z * @mulAdd(f32, z2, @mulAdd(f32, z2, @mulAdd(f32, z2, 1.0, 378.0), 17325.0), 135135.0);
    const den = @mulAdd(f32, z2, @mulAdd(f32, z2, @mulAdd(f32, z2, 28.0, 3150.0), 62370.0), 135135.0);
    const c_f32 = 16.0 * (num / den);
    const bits: u32 = @bitCast(c_f32);
    const rounded_bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    const c: f32 = @bitCast(rounded_bits);
    return c * c;
}

/// Evaluates a row range `[r_start, r_end)` of `w1` (`768 -> 4096`) + `clamped_relu2`
/// for one `g8i8` expert on `n_tok` pre-rotated latent inputs `x_rot_ptrs[0..n_tok]`.
pub fn evalW1Rows(
    w1_base: [*]const u8,
    r_start: usize,
    r_end: usize,
    x_rot_ptrs: []const [*]const f32,
    h1_out_ptrs: []const [*]f32,
) void {
    for (r_start..r_end) |r| {
        const row_ptr = w1_base + r * g8_row_w1_bytes;
        for (x_rot_ptrs, h1_out_ptrs) |xp, hp| {
            hp[r] = clampedRelu2Host(dotRowG8i8F32(3, row_ptr, xp));
        }
    }
}

/// Evaluates a row range `[r_start, r_end)` of `w2` (`4096 -> 768`) weighted accumulation
/// for one `g8i8` expert on `n_tok` pre-rotated intermediate vectors `h1_rot_ptrs[0..n_tok]`.
pub fn evalW2RowsAccum(
    w2_base: [*]const u8,
    r_start: usize,
    r_end: usize,
    h1_rot_ptrs: []const [*]const f32,
    weights: []const f32,
    out_ptrs: []const [*]f32,
) void {
    for (r_start..r_end) |r| {
        const row_ptr = w2_base + r * g8_row_w2_bytes;
        for (h1_rot_ptrs, weights, out_ptrs) |hp, wt, op| {
            op[r] = @mulAdd(f32, dotRowG8i8F32(16, row_ptr, hp), wt, op[r]);
        }
    }
}

/// Evaluates one complete `g8i8` expert (`w1 -> clamped_relu2 -> RHT256 -> w2`) for
/// one pre-rotated token `x_rot` and accumulates `wt * y` into `out_acc`.
pub fn evalExpertSingle(
    w1_base: [*]const u8,
    w2_base: [*]const u8,
    x_rot: *const [latent_dim]f32,
    wt: f32,
    h1_scratch: *[hidden_dim]f32,
    out_acc: *[latent_dim]f32,
) void {
    for (0..hidden_dim) |r| {
        h1_scratch[r] = clampedRelu2Host(dotRowG8i8F32(3, w1_base + r * g8_row_w1_bytes, x_rot));
    }
    for (0..16) |b| rht256InPlace(h1_scratch[b * rht_block ..][0..rht_block]);
    for (0..latent_dim) |r| {
        out_acc[r] = @mulAdd(f32, dotRowG8i8F32(16, w2_base + r * g8_row_w2_bytes, h1_scratch), wt, out_acc[r]);
    }
}

/// Applies block-256 `RHT-256` ONCE to `x` (`len` multiple of `256`) and quantizes
/// each 32-element sub-block into unsigned `u8` with `+128` offset (`x_u8 = i8 + 128`)
/// for exact zero-saturation `vpmaddubsw` (`dotU8I8Vec32`) AVX2 prefill dots.
/// Optionally records per-32 signed `i8` block sums in `row_sums_out`.
pub fn quantizeRhtRow(
    x: []const f32,
    q_out: []u8,
    sc_out: []f32,
    row_sums_out: ?[]i32,
) void {
    @setFloatMode(.optimized);
    std.debug.assert(x.len == q_out.len and (x.len % rht_block) == 0);
    std.debug.assert(sc_out.len == x.len / 32);
    if (row_sums_out) |rs| std.debug.assert(rs.len == sc_out.len);

    const n_rht = x.len / rht_block;
    const v_min: @Vector(8, f32) = @splat(-127.0);
    const v_max: @Vector(8, f32) = @splat(127.0);
    const sign_flip: @Vector(8, u8) = @splat(0x80);

    var rot: [rht_block]f32 = undefined;
    for (0..n_rht) |blk| {
        @memcpy(&rot, x[blk * rht_block ..][0..rht_block]);
        rht256InPlace(&rot);
        for (0..8) |sb| {
            const b = blk * 8 + sb;
            const src = rot[sb * 32 ..][0..32];
            const v0: @Vector(8, f32) = src[0..8].*;
            const v1: @Vector(8, f32) = src[8..16].*;
            const v2: @Vector(8, f32) = src[16..24].*;
            const v3: @Vector(8, f32) = src[24..32].*;
            const amax = @reduce(.Max, @max(@max(@abs(v0), @abs(v1)), @max(@abs(v2), @abs(v3))));
            const sc: f32 = amax * (1.0 / 127.0);
            const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
            sc_out[b] = sc;

            const v_inv: @Vector(8, f32) = @splat(inv);
            const dst = q_out[b * 32 ..][0..32];
            const q0_i32: @Vector(8, i32) = @intFromFloat(@round(@min(@max(v0 * v_inv, v_min), v_max)));
            const q1_i32: @Vector(8, i32) = @intFromFloat(@round(@min(@max(v1 * v_inv, v_min), v_max)));
            const q2_i32: @Vector(8, i32) = @intFromFloat(@round(@min(@max(v2 * v_inv, v_min), v_max)));
            const q3_i32: @Vector(8, i32) = @intFromFloat(@round(@min(@max(v3 * v_inv, v_min), v_max)));

            const q0_i8: @Vector(8, i8) = @intCast(q0_i32);
            const q1_i8: @Vector(8, i8) = @intCast(q1_i32);
            const q2_i8: @Vector(8, i8) = @intCast(q2_i32);
            const q3_i8: @Vector(8, i8) = @intCast(q3_i32);

            dst[0..8].* = @as(@Vector(8, u8), @bitCast(q0_i8)) ^ sign_flip;
            dst[8..16].* = @as(@Vector(8, u8), @bitCast(q1_i8)) ^ sign_flip;
            dst[16..24].* = @as(@Vector(8, u8), @bitCast(q2_i8)) ^ sign_flip;
            dst[24..32].* = @as(@Vector(8, u8), @bitCast(q3_i8)) ^ sign_flip;

            if (row_sums_out) |rs| {
                rs[b] = @reduce(.Add, (q0_i32 + q1_i32) + (q2_i32 + q3_i32));
            }
        }
    }
}

inline fn unpackG8RowI8(
    comptime n_g8_blks: usize,
    row_ptr: [*]const u8,
    w_dec: *[n_g8_blks * 8]@Vector(32, i8),
    ws: *[n_g8_blks * 8]f32,
    wb: *[n_g8_blks * 8]f32,
) void {
    @setFloatMode(.optimized);
    for (0..n_g8_blks) |gb| {
        const bp = row_ptr + gb * g8.block_bytes;
        const sc: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little)));
        const bias_sc: f32 = 128.0 * sc;
        for (0..8) |sb| {
            const b = gb * 8 + sb;
            var words: [8]u32 = undefined;
            inline for (0..4) |p| {
                const pi = sb * 4 + p;
                const pair = g8.decodePair8Fast(&g8.codebook_v2, bp[2 + pi * 2], bp[3 + pi * 2]);
                words[p * 2] = pair[0];
                words[p * 2 + 1] = pair[1];
            }
            const wv: @Vector(32, i8) = @bitCast(words);
            w_dec[b] = wv;
            ws[b] = sc;
            wb[b] = @as(f32, @floatFromInt(avx2.sumI8Vec32(wv))) * bias_sc;
        }
    }
}

fn w1PairTileG8i8(
    comptime nt: usize,
    w0_dec: *const [latent_blocks]@Vector(32, i8),
    w1_dec: *const [latent_blocks]@Vector(32, i8),
    ws0: *const [latent_blocks]f32,
    ws1: *const [latent_blocks]f32,
    wb0: *const [latent_blocks]f32,
    wb1: *const [latent_blocks]f32,
    toks: []const u16,
    x_u8: [*]const [latent_dim]u8,
    x_sc: [*]const [latent_blocks]f32,
    pair: usize,
    h256: [][rht_block]f32,
) void {
    @setFloatMode(.optimized);
    var a0: [nt]@Vector(8, f32) = @splat(@splat(0.0));
    var a1: [nt]@Vector(8, f32) = @splat(@splat(0.0));
    var xq_p: [nt][*]const u8 = undefined;
    var xs_p: [nt][*]const f32 = undefined;
    inline for (0..nt) |i| {
        const tidx: usize = toks[i];
        xq_p[i] = &x_u8[tidx];
        xs_p[i] = &x_sc[tidx];
    }

    for (0..latent_blocks) |b| {
        const w0v = w0_dec[b];
        const w1v = w1_dec[b];
        const sw0 = ws0[b];
        const sw1 = ws1[b];
        inline for (0..nt) |i| {
            const xu: @Vector(32, u8) = (xq_p[i] + b * 32)[0..32].*;
            const xsc = xs_p[i][b];
            a0[i] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(xu, w0v)), @splat(sw0 * xsc), a0[i]);
            a1[i] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(xu, w1v)), @splat(sw1 * xsc), a1[i]);
        }
    }

    const cb0_0: @Vector(8, f32) = wb0[0..8].*;
    const cb0_1: @Vector(8, f32) = wb0[8..16].*;
    const cb0_2: @Vector(8, f32) = wb0[16..24].*;
    const cb1_0: @Vector(8, f32) = wb1[0..8].*;
    const cb1_1: @Vector(8, f32) = wb1[8..16].*;
    const cb1_2: @Vector(8, f32) = wb1[16..24].*;
    inline for (0..nt) |i| {
        const s0: @Vector(8, f32) = xs_p[i][0..8].*;
        const s1: @Vector(8, f32) = xs_p[i][8..16].*;
        const s2: @Vector(8, f32) = xs_p[i][16..24].*;
        const b0 = @reduce(.Add, @mulAdd(@Vector(8, f32), cb0_2, s2, @mulAdd(@Vector(8, f32), cb0_1, s1, cb0_0 * s0)));
        const b1 = @reduce(.Add, @mulAdd(@Vector(8, f32), cb1_2, s2, @mulAdd(@Vector(8, f32), cb1_1, s1, cb1_0 * s0)));
        h256[i][pair * 2] = clampedRelu2Host(@reduce(.Add, a0[i]) - b0);
        h256[i][pair * 2 + 1] = clampedRelu2Host(@reduce(.Add, a1[i]) - b1);
    }
}

/// Runs one 256-row block `blk` (`0..15`) of `g8i8` `w1` (`768 -> 4096`) + `clamped_relu2`
/// + `RHT-256` + `+128`-shifted `u8` quantization over `toks`: unpacks 2 rows ONCE into
/// L1d `@Vector(32, i8)` via `codebook_v2` + `applySign4NonZero`, computing 3 tokens at a
/// time via `quant.avx2.dotU8I8Vec32`!
pub fn runW1BlkG8i8(
    w1_base: [*]const u8,
    blk: usize,
    toks: []const u16,
    x_u8: [*]const [latent_dim]u8,
    x_sc: [*]const [latent_blocks]f32,
    h1_q_dst: [][hidden_stride]u8,
    h1_sc_dst: [][hidden_blocks]f32,
) void {
    @setFloatMode(.optimized);
    const cnt = toks.len;
    const row0 = blk * rht_block;

    var w0_dec: [latent_blocks]@Vector(32, i8) = undefined;
    var w1_dec: [latent_blocks]@Vector(32, i8) = undefined;
    var ws0: [latent_blocks]f32 = undefined;
    var ws1: [latent_blocks]f32 = undefined;
    var wb0: [latent_blocks]f32 = undefined;
    var wb1: [latent_blocks]f32 = undefined;
    var h256: [32][rht_block]f32 = undefined;

    var t_strip: usize = 0;
    while (t_strip < cnt) : (t_strip += 32) {
        const strip_len = @min(@as(usize, 32), cnt - t_strip);
        const strip_toks = toks[t_strip .. t_strip + strip_len];

        for (0..128) |pair| {
            const r = row0 + pair * 2;
            const r0_ptr = w1_base + r * g8_row_w1_bytes;
            unpackG8RowI8(3, r0_ptr, &w0_dec, &ws0, &wb0);
            unpackG8RowI8(3, r0_ptr + g8_row_w1_bytes, &w1_dec, &ws1, &wb1);

            var t0: usize = 0;
            while (t0 + 3 <= strip_len) : (t0 += 3) {
                w1PairTileG8i8(3, &w0_dec, &w1_dec, &ws0, &ws1, &wb0, &wb1, strip_toks[t0 .. t0 + 3], x_u8, x_sc, pair, h256[t0 .. t0 + 3]);
            }
            const rem = strip_len - t0;
            switch (rem) {
                0 => {},
                1 => w1PairTileG8i8(1, &w0_dec, &w1_dec, &ws0, &ws1, &wb0, &wb1, strip_toks[t0 .. t0 + 1], x_u8, x_sc, pair, h256[t0 .. t0 + 1]),
                2 => w1PairTileG8i8(2, &w0_dec, &w1_dec, &ws0, &ws1, &wb0, &wb1, strip_toks[t0 .. t0 + 2], x_u8, x_sc, pair, h256[t0 .. t0 + 2]),
                else => unreachable,
            }
        }

        for (0..strip_len) |ti| {
            quantizeRhtRow(
                &h256[ti],
                h1_q_dst[t_strip + ti][row0..][0..rht_block],
                h1_sc_dst[t_strip + ti][blk * 8 ..][0..8],
                null,
            );
        }
    }
}

fn w2PairTileG8i8(
    comptime nt: usize,
    w0_dec: *const [hidden_blocks]@Vector(32, i8),
    w1_dec: *const [hidden_blocks]@Vector(32, i8),
    ws0: *const [hidden_blocks]f32,
    ws1: *const [hidden_blocks]f32,
    wb0: *const [hidden_blocks]f32,
    wb1: *const [hidden_blocks]f32,
    h1_q_src: []const [hidden_stride]u8,
    h1_sc_src: []const [hidden_blocks]f32,
    toks: []const u16,
    wts: []const f32,
    row: usize,
    out_acc: [][latent_dim]f32,
) void {
    @setFloatMode(.optimized);
    var a0: [nt]@Vector(8, f32) = @splat(@splat(0.0));
    var a1: [nt]@Vector(8, f32) = @splat(@splat(0.0));
    var hq_p: [nt][*]const u8 = undefined;
    var hs_p: [nt][*]const f32 = undefined;
    inline for (0..nt) |i| {
        hq_p[i] = &h1_q_src[i];
        hs_p[i] = &h1_sc_src[i];
    }

    for (0..hidden_blocks) |b| {
        const w0v = w0_dec[b];
        const w1v = w1_dec[b];
        const sw0 = ws0[b];
        const sw1 = ws1[b];
        inline for (0..nt) |i| {
            const hv: @Vector(32, u8) = (hq_p[i] + b * 32)[0..32].*;
            const hsc = hs_p[i][b];
            a0[i] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(hv, w0v)), @splat(sw0 * hsc), a0[i]);
            a1[i] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(hv, w1v)), @splat(sw1 * hsc), a1[i]);
        }
    }

    inline for (0..nt) |i| {
        var b0_v: @Vector(8, f32) = @splat(0.0);
        var b1_v: @Vector(8, f32) = @splat(0.0);
        var g: usize = 0;
        while (g < hidden_blocks) : (g += 8) {
            const sv: @Vector(8, f32) = hs_p[i][g..][0..8].*;
            const w0b: @Vector(8, f32) = wb0[g..][0..8].*;
            const w1b: @Vector(8, f32) = wb1[g..][0..8].*;
            b0_v = @mulAdd(@Vector(8, f32), w0b, sv, b0_v);
            b1_v = @mulAdd(@Vector(8, f32), w1b, sv, b1_v);
        }
        const tok = toks[i];
        const wt = wts[i];
        out_acc[tok][row] = @mulAdd(f32, @reduce(.Add, a0[i]) - @reduce(.Add, b0_v), wt, out_acc[tok][row]);
        out_acc[tok][row + 1] = @mulAdd(f32, @reduce(.Add, a1[i]) - @reduce(.Add, b1_v), wt, out_acc[tok][row + 1]);
    }
}

/// Runs `g8i8` `w2` rows `[r_start .. r_end)` (`2`-aligned) over `toks`/`wts`:
/// unpacks 2 rows ONCE into L1d `@Vector(32, i8)` (`8 KiB`) via `codebook_v2` +
/// `applySign4NonZero`, computing 3 tokens at a time via `quant.avx2.dotU8I8Vec32`!
pub fn runW2RowsG8i8(
    w2_base: [*]const u8,
    r_start: usize,
    r_end: usize,
    toks: []const u16,
    wts: []const f32,
    h1_q_src: []const [hidden_stride]u8,
    h1_sc_src: []const [hidden_blocks]f32,
    out_acc: [][latent_dim]f32,
) void {
    @setFloatMode(.optimized);
    std.debug.assert(((r_end - r_start) % 2) == 0);
    const cnt = toks.len;

    var w0_dec: [hidden_blocks]@Vector(32, i8) = undefined;
    var w1_dec: [hidden_blocks]@Vector(32, i8) = undefined;
    var ws0: [hidden_blocks]f32 = undefined;
    var ws1: [hidden_blocks]f32 = undefined;
    var wb0: [hidden_blocks]f32 = undefined;
    var wb1: [hidden_blocks]f32 = undefined;

    var row = r_start;
    while (row + 2 <= r_end) : (row += 2) {
        const r0_ptr = w2_base + row * g8_row_w2_bytes;
        unpackG8RowI8(16, r0_ptr, &w0_dec, &ws0, &wb0);
        unpackG8RowI8(16, r0_ptr + g8_row_w2_bytes, &w1_dec, &ws1, &wb1);

        var t0: usize = 0;
        while (t0 + 3 <= cnt) : (t0 += 3) {
            w2PairTileG8i8(3, &w0_dec, &w1_dec, &ws0, &ws1, &wb0, &wb1, h1_q_src[t0 .. t0 + 3], h1_sc_src[t0 .. t0 + 3], toks[t0 .. t0 + 3], wts[t0 .. t0 + 3], row, out_acc);
        }
        const rem = cnt - t0;
        switch (rem) {
            0 => {},
            1 => w2PairTileG8i8(1, &w0_dec, &w1_dec, &ws0, &ws1, &wb0, &wb1, h1_q_src[t0 .. t0 + 1], h1_sc_src[t0 .. t0 + 1], toks[t0 .. t0 + 1], wts[t0 .. t0 + 1], row, out_acc),
            2 => w2PairTileG8i8(2, &w0_dec, &w1_dec, &ws0, &ws1, &wb0, &wb1, h1_q_src[t0 .. t0 + 2], h1_sc_src[t0 .. t0 + 2], toks[t0 .. t0 + 2], wts[t0 .. t0 + 2], row, out_acc),
            else => unreachable,
        }
    }
}

test "cpu_g8i8 RHT-256 is orthonormal and dotRowG8i8F32 matches decodeBlock" {
    var x: [rht_block]f32 = undefined;
    for (0..rht_block) |i| x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 128)) * 0.01;
    var norm_before: f64 = 0.0;
    for (x) |v| norm_before += @as(f64, v) * @as(f64, v);

    var y = x;
    rht256InPlace(&y);
    var norm_after: f64 = 0.0;
    for (y) |v| norm_after += @as(f64, v) * @as(f64, v);
    try std.testing.expectApproxEqRel(norm_before, norm_after, 1e-4);

    // Build 3-block g8i8 row and verify dotRowG8i8F32 == explicit decodeBlock dot!
    var row_bytes: [3 * g8.block_bytes]u8 = undefined;
    var x_rot: [latent_dim]f32 = undefined;
    for (0..latent_dim) |i| x_rot[i] = @sin(@as(f32, @floatFromInt(i)) * 0.13);
    var ref_dot: f64 = 0.0;
    for (0..3) |b| {
        const bp = row_bytes[b * g8.block_bytes ..][0..g8.block_bytes];
        const sc: f16 = @floatCast(0.025 * @as(f32, @floatFromInt(b + 1)));
        std.mem.writeInt(u16, bp[0..2], @bitCast(sc), .little);
        for (0..32) |vi| {
            bp[2 + vi * 2] = @intCast((b * 37 + vi * 7) & 0xff);
            bp[3 + vi * 2] = @intCast((b * 53 + vi * 13) & 0xff);
        }
        var dec: [256]f32 = undefined;
        g8.decodeBlock(bp, &dec);
        for (0..256) |k| ref_dot += @as(f64, dec[k]) * @as(f64, x_rot[b * 256 + k]);
    }
    const got = dotRowG8i8F32(3, &row_bytes, &x_rot);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_dot)), got, 1e-3);
}

test "cpu_g8i8 batched AVX2 INT8 prefill matches evalExpertSingle within 2e-2 rel_l2" {
    const gpa = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(0x198_6818);
    const rng = prng.random();

    const w1 = try gpa.alloc(u8, hidden_dim * g8_row_w1_bytes);
    defer gpa.free(w1);
    const w2 = try gpa.alloc(u8, latent_dim * g8_row_w2_bytes);
    defer gpa.free(w2);

    // Fill w1 and w2 with valid g8i8 AoS blocks (small realistic F16 scales + random codebook/sign).
    for (0..hidden_dim * 3) |blk| {
        const bp = w1[blk * g8.block_bytes ..][0..g8.block_bytes];
        const sc: f16 = @floatCast(0.004 + rng.float(f32) * 0.006);
        std.mem.writeInt(u16, bp[0..2], @bitCast(sc), .little);
        rng.bytes(bp[2..66]);
    }
    for (0..latent_dim * 16) |blk| {
        const bp = w2[blk * g8.block_bytes ..][0..g8.block_bytes];
        const sc: f16 = @floatCast(0.002 + rng.float(f32) * 0.004);
        std.mem.writeInt(u16, bp[0..2], @bitCast(sc), .little);
        rng.bytes(bp[2..66]);
    }

    const n_tok: usize = 7; // exercises 3+3+1 token tiles
    var x_ins: [n_tok][latent_dim]f32 = undefined;
    var x_u8: [n_tok][latent_dim]u8 = undefined;
    var x_sc: [n_tok][latent_blocks]f32 = undefined;
    var row_sums: [latent_blocks]i32 = undefined;
    var toks: [n_tok]u16 = undefined;
    var wts: [n_tok]f32 = undefined;
    for (0..n_tok) |t| {
        for (&x_ins[t]) |*v| v.* = rng.floatNorm(f32) * 0.35;
        quantizeRhtRow(&x_ins[t], &x_u8[t], &x_sc[t], &row_sums);
        toks[t] = @intCast(t);
        wts[t] = 0.25 + 0.1 * @as(f32, @floatFromInt(t));
    }

    const h1_q = try gpa.alloc([hidden_stride]u8, n_tok);
    defer gpa.free(h1_q);
    const h1_sc = try gpa.alloc([hidden_blocks]f32, n_tok);
    defer gpa.free(h1_sc);

    var got_out: [n_tok][latent_dim]f32 = @splat(@splat(0.0));
    for (0..16) |blk| {
        runW1BlkG8i8(w1.ptr, blk, &toks, &x_u8, &x_sc, h1_q, h1_sc);
    }
    runW2RowsG8i8(w2.ptr, 0, latent_dim, &toks, &wts, h1_q, h1_sc, &got_out);

    const h1_scratch = try gpa.create([hidden_dim]f32);
    defer gpa.destroy(h1_scratch);
    var ref_out: [n_tok][latent_dim]f32 = @splat(@splat(0.0));
    var x_rot: [latent_dim]f32 = undefined;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..n_tok) |t| {
        rht256Blocks(&x_ins[t], &x_rot);
        evalExpertSingle(w1.ptr, w2.ptr, &x_rot, wts[t], h1_scratch, &ref_out[t]);
        for (0..latent_dim) |d| {
            const diff = @as(f64, got_out[t][d]) - @as(f64, ref_out[t][d]);
            diff_sq += diff * diff;
            ref_sq += @as(f64, ref_out[t][d]) * @as(f64, ref_out[t][d]);
        }
    }
    try std.testing.expect(ref_sq > 0.0);
    const rel_l2 = @sqrt(diff_sq / ref_sq);
    try std.testing.expect(rel_l2 < 2e-2);
}
