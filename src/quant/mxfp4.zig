//! OCP MXFP4: 4-bit E2M1 codes with one unsigned E8M0 scale per 32 elements.
//!
//! Matches the Mistral Large 5 / NemoChonk safetensors layout verbatim:
//!   - `weight`: `[N, K / 2]` `u8`, two E2M1 values per byte with the **even**
//!     element (`2*j`) in the low nibble (`byte & 0x0f`) and the **odd** element
//!     (`2*j + 1`) in the high nibble (`byte >> 4`).
//!   - `weight_scale`: `[N, K / 32]` `u8` UE8M0 power-of-two exponent
//!     (`scale = 2^(e - 127)` for `e in 1..254`, `0` for `e == 0` or `e == 255`).
//!
//! As in `nvfp4.zig`, the E2M1 table is stored doubled as exact signed integers
//! (`code_ints`: `0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12`) and
//! the factor of `0.5` is folded into `scale_table`, so GPU (`dp4a.s32.s32`)
//! and CPU AVX2 (`vpmaddubsw + vpmaddwd`) run exact integer dot products.
//!
//! Shared by host and device code.

const std = @import("std");
const builtin = @import("builtin");
const nvfp4 = @import("nvfp4.zig");

const on_device = builtin.cpu.arch == .nvptx64;

/// Elements per MXFP4 scale block.
pub const block_elems: u32 = 32;
/// Packed weight bytes per 32-element block.
pub const block_weight_bytes: u32 = 16;
/// Packed `u32` weight words per 32-element block.
pub const block_weight_words: u32 = 4;

/// Doubled E2M1 integer code values indexed by 4-bit nibble (bit 3 = sign).
pub const code_ints: [16]i8 = nvfp4.code_ints;

/// Exact E2M1 float values indexed by 4-bit nibble (bit 3 = sign).
pub const code_floats: [16]f32 = .{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

/// Value of an E8M0 scale byte, halved so it pairs with doubled `code_ints`.
/// Returns `0.5 * 2^(e - 127)` for `e in 1..254`, `0` for `e == 0` or `255`.
pub fn scaleHalfOf(byte: u8) f32 {
    if (byte == 0 or byte == 255) return 0.0;
    const exp_i32: i32 = @as(i32, byte) - 127 - 1;
    return std.math.ldexp(@as(f32, 1.0), exp_i32);
}

/// Exact `scaleHalfOf` lookup table for all 256 UE8M0 bytes.
pub const scale_half_table: [256]f32 = blk: {
    @setEvalBranchQuota(100_000);
    var table: [256]f32 = undefined;
    for (&table, 0..) |*entry, byte| entry.* = scaleHalfOf(@intCast(byte));
    break :blk table;
};

/// Decodes four consecutive OCP MXFP4 elements (low 16 bits of `codes`:
/// byte 0 low = elem 0, byte 0 high = elem 1, byte 1 low = elem 2,
/// byte 1 high = elem 3) into four signed doubled `i8` bytes packed in a `u32`.
pub inline fn decode4(codes: u32) u32 {
    return nvfp4.decode4(codes);
}

/// Decodes one MXFP4 row (`weights`: `n/2` bytes, `scales`: `n/32` bytes) into
/// `out` (`n` floats), matching `dequantize_mxfp4_e8m0` bit-for-bit.
pub fn dequantizeRow(weights: []const u8, scales: []const u8, out: []f32) void {
    std.debug.assert(out.len % block_elems == 0);
    const n_blocks = out.len / block_elems;
    std.debug.assert(weights.len == n_blocks * block_weight_bytes);
    std.debug.assert(scales.len == n_blocks);
    for (0..n_blocks) |b| {
        const sc = scale_half_table[scales[b]];
        const wb = weights[b * block_weight_bytes ..][0..block_weight_bytes];
        const dst = out[b * block_elems ..][0..block_elems];
        for (wb, 0..) |byte, j| {
            dst[2 * j] = @as(f32, @floatFromInt(code_ints[byte & 0x0f])) * sc;
            dst[2 * j + 1] = @as(f32, @floatFromInt(code_ints[byte >> 4])) * sc;
        }
    }
}

/// Converts a contiguous BF16 weight row (`n` elements, `n % 32 == 0`) directly
/// into `q8_0_rows` device layout (`n` signed `i8` weights followed by `n / 32`
/// `f16` block scales). Used on load to halve VRAM for NemoChonk's dense BF16
/// projections while preserving `KL < 1e-4`.
pub fn quantizeBf16RowToQ8Device(bf16_bytes: []const u8, q8_device_row: []u8) void {
    std.debug.assert(bf16_bytes.len % (block_elems * 2) == 0);
    const n_elems = bf16_bytes.len / 2;
    const n_blocks = n_elems / block_elems;
    std.debug.assert(q8_device_row.len == n_elems + n_blocks * 2);

    const w_out = q8_device_row[0..n_elems];
    const s_out = q8_device_row[n_elems..];

    for (0..n_blocks) |b| {
        var vals: [block_elems]f32 = undefined;
        var amax: f32 = 0.0;
        const base = b * block_elems;
        inline for (0..block_elems) |j| {
            const off = (base + j) * 2;
            const hi: u32 = std.mem.readInt(u16, bf16_bytes[off..][0..2], .little);
            const v: f32 = @bitCast(hi << 16);
            vals[j] = v;
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const scale: f32 = amax / 127.0;
        const scale_f16: f16 = @floatCast(scale);
        const scale_exact: f32 = @floatCast(scale_f16);
        const inv: f32 = if (scale_exact > 0.0) 1.0 / scale_exact else 0.0;
        std.mem.writeInt(u16, s_out[b * 2 ..][0..2], @bitCast(scale_f16), .little);
        inline for (0..block_elems) |j| {
            const q = @round(vals[j] * inv);
            const clamped: i32 = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
            w_out[base + j] = @bitCast(@as(i8, @intCast(clamped)));
        }
    }
}

/// 4-way signed 8-bit integer dot product (`dp4a.s32.s32` on sm_86).
pub inline fn dp4a(a: u32, b: u32, acc: i32) i32 {
    if (on_device) {
        return asm ("dp4a.s32.s32 %[out], %[a], %[b], %[c];"
            : [out] "=r" (-> i32),
            : [a] "r" (a),
              [b] "r" (b),
              [c] "r" (acc),
        );
    }
    const ab: [4]i8 = @bitCast(a);
    const bb: [4]i8 = @bitCast(b);
    var s = acc;
    inline for (0..4) |k| s += @as(i32, ab[k]) * @as(i32, bb[k]);
    return s;
}

/// Dot product of one 32-element MXFP4 block (four packed weight words `w0..w3`
/// in interleaved `[even=lo, odd=hi]` order and eight packed signed `i8`
/// activation words `x0..x7` in natural element order `0..31`) -> exact `i32` sum
/// of `(2 * E2M1) * x_i8`.
pub inline fn blockDotI32(w_words: [4]u32, x_words: [8]u32) i32 {
    var s: i32 = 0;
    inline for (0..4) |k| {
        const w = w_words[k];
        s = dp4a(decode4(w & 0xffff), x_words[2 * k], s);
        s = dp4a(decode4(w >> 16), x_words[2 * k + 1], s);
    }
    return s;
}

test "mxfp4 dequantizeRow and blockDotI32 match exact E2M1 x E8M0 math" {
    var prng: std.Random.DefaultPrng = .init(0x116_0001);
    const rng = prng.random();
    const n_blocks = 24;
    const elems = n_blocks * block_elems;

    var weights: [n_blocks * block_weight_bytes]u8 = undefined;
    var scales: [n_blocks]u8 = undefined;
    var x_i8: [elems]i8 = undefined;
    var x_sc: [n_blocks]f32 = undefined;
    rng.bytes(&weights);
    for (&scales) |*s| s.* = 118 + rng.uintLessThan(u8, 16);
    for (&x_i8) |*x| x.* = @intCast(rng.intRangeAtMost(i16, -127, 127));
    for (&x_sc) |*s| s.* = rng.float(f32) * 0.05;

    var w_f32: [elems]f32 = undefined;
    dequantizeRow(&weights, &scales, &w_f32);

    var ref_dot: f32 = 0.0;
    var fast_dot: f32 = 0.0;
    for (0..n_blocks) |b| {
        const x_scale = x_sc[b];
        for (0..block_elems) |j| {
            ref_dot += w_f32[b * block_elems + j] * (@as(f32, @floatFromInt(x_i8[b * block_elems + j])) * x_scale);
        }
        var ww: [4]u32 = undefined;
        for (0..4) |k| ww[k] = std.mem.readInt(u32, weights[b * 16 + k * 4 ..][0..4], .little);
        var xw: [8]u32 = undefined;
        const xb = std.mem.sliceAsBytes(x_i8[b * 32 ..][0..32]);
        for (0..8) |k| xw[k] = std.mem.readInt(u32, xb[k * 4 ..][0..4], .little);
        const idot = blockDotI32(ww, xw);
        fast_dot = @mulAdd(f32, @floatFromInt(idot), scale_half_table[scales[b]] * x_scale, fast_dot);
    }
    try std.testing.expectApproxEqRel(ref_dot, fast_dot, 1e-5);
}

test "quantizeBf16RowToQ8Device round-trips with <1% RMS error" {
    var prng: std.Random.DefaultPrng = .init(0x116_0002);
    const rng = prng.random();
    const n = 256;
    var bf16_raw: [n * 2]u8 = undefined;
    var src_f32: [n]f32 = undefined;
    for (0..n) |i| {
        const v = rng.floatNorm(f32) * 0.1;
        const bits: u32 = @bitCast(v);
        const hi: u16 = @truncate(bits >> 16);
        std.mem.writeInt(u16, bf16_raw[i * 2 ..][0..2], hi, .little);
        src_f32[i] = @bitCast(@as(u32, hi) << 16);
    }
    var q8_dev: [n + (n / 32) * 2]u8 = undefined;
    quantizeBf16RowToQ8Device(&bf16_raw, &q8_dev);

    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..n / 32) |b| {
        const sc: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, q8_dev[n + b * 2 ..][0..2], .little))));
        for (0..32) |j| {
            const q: i8 = @bitCast(q8_dev[b * 32 + j]);
            const got = @as(f32, @floatFromInt(q)) * sc;
            const d: f64 = got - src_f32[b * 32 + j];
            err_sq += d * d;
            ref_sq += @as(f64, src_f32[b * 32 + j]) * src_f32[b * 32 + j];
        }
    }
    const rel_rms = @sqrt(err_sq / ref_sq);
    try std.testing.expect(rel_rms < 0.01);
}
