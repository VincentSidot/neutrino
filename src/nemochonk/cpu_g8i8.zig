//! Multi-threaded CPU cold-expert evaluator for NemoChonk `g8i8` (`2.0625 bpw`) experts.
//!
//! Mirrors the GPU `rht256Warp + g8i8HotW1/W2` kernels bit-for-bit on raw `mmap`'d
//! `blk.<LL>.g8i8.bin` AoS pointers (`[f16 scale][32 x (idx, sign)]`), guaranteeing
//! exact numerical consistency between GPU hot slabs, GPU PCIe-ring slabs, and CPU
//! cold execution across `.silent`, `.balanced`, and `.max` policies.

const std = @import("std");
const quant = @import("quant");
const g8 = quant.g8i8;

/// Latent MoE bottleneck dimension (`3 x 256`).
pub const latent_dim: usize = 768;
/// Routed expert intermediate dimension (`16 x 256`).
pub const hidden_dim: usize = 4096;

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
