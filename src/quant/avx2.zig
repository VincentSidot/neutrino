//! Shared 256-bit AVX2 / portable SIMD primitives and MXFP4 codebooks reused by
//! host CPU cold-expert MoE pools (`serve/cpu_moe_pool.zig`, `nemochonk/cpu_mxfp4_pool.zig`,
//! `nemochonk/cpu_mxfp4_prefill.zig`, `#167`).
//!
//! Pure arithmetic, zero OS/allocator calls, NVPTX-safe (`has_avx2 == false` on device).

const std = @import("std");
const builtin = @import("builtin");

/// True when targeting x86_64 with AVX2 instructions enabled.
pub const has_avx2: bool = builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

/// 16-entry `2 * E2M1` exact signed `i8` LUT (`-12..12`) for OCP `MXFP4` (`#116`).
/// Represented value is `lut[nibble] * 0.5 * 2^(e8m0 - 127)`.
pub const mxfp4_x2_lut_16 = [16]i8{
    0, 1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

/// 32-lane `2 * E2M1` signed `i8` LUT replicated across both 128-bit `ymm` lanes.
pub const mxfp4_i8_lut_32: @Vector(32, i8) = .{
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

/// Shifted unsigned `2 * E2M1 + 12` LUT (`0..24`) for signed-activation `vpmaddubsw` dot products.
pub const mxfp4_u8_lut_32: @Vector(32, u8) = .{
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

/// Constant 16-lane all-ones `i16` vector used by `vpmaddwd` horizontal pairwise reduction.
pub const ones_i16_16: @Vector(16, i16) = @splat(1);

/// 32-way in-lane byte table lookup (`vpshufb ymm, lut, idx`) mapping 4-bit nibbles
/// (`0..15`) to signed `i8` codebook weights in 1 cycle on AVX2.
pub inline fn lookup32I8(lut: @Vector(32, i8), idx: @Vector(32, u8)) @Vector(32, i8) {
    if (comptime has_avx2) {
        return asm ("vpshufb %[idx], %[lut], %[out]"
            : [out] "=x" (-> @Vector(32, i8)),
            : [lut] "x" (lut),
              [idx] "x" (idx),
        );
    }
    const la: [32]i8 = lut;
    const ia: [32]u8 = idx;
    var out: [32]i8 = undefined;
    inline for (0..32) |i| out[i] = la[ia[i] & 0x0f];
    return out;
}

/// 32-way in-lane byte table lookup (`vpshufb ymm, lut, idx`) mapping 4-bit nibbles
/// (`0..15`) to unsigned `u8` shifted codebook weights in 1 cycle on AVX2.
pub inline fn lookup32U8(lut: @Vector(32, u8), idx: @Vector(32, u8)) @Vector(32, u8) {
    if (comptime has_avx2) {
        return asm ("vpshufb %[idx], %[lut], %[out]"
            : [out] "=x" (-> @Vector(32, u8)),
            : [lut] "x" (lut),
              [idx] "x" (idx),
        );
    }
    const la: [32]u8 = lut;
    const ia: [32]u8 = idx;
    var out: [32]u8 = undefined;
    inline for (0..32) |i| out[i] = la[ia[i] & 0x0f];
    return out;
}

/// Unpacks 16 packed bytes into 32 4-bit nibbles (`[lo_0..15, hi_0..15]`) matching
/// MXFP4 / Q4 even-odd activation layouts.
pub inline fn unpackNibs32(qs_ptr: [*]const u8) @Vector(32, u8) {
    const raw: @Vector(16, u8) = qs_ptr[0..16].*;
    const mask: @Vector(16, u8) = @splat(0x0f);
    const lo = raw & mask;
    // Use 16-bit shift (`vpsrlw $4`) + mask since AVX2 has no 8-bit byte shift.
    const raw16: @Vector(8, u16) = @bitCast(raw);
    const shifted: @Vector(16, u8) = @bitCast(raw16 >> @as(@Vector(8, u4), @splat(4)));
    const hi = shifted & mask;
    return std.simd.join(lo, hi);
}

/// 2-instruction exact AVX2 dot (`vpmaddubsw + vpmaddwd`) between unsigned `u8`
/// (`u_vec`) and signed `i8` (`s_vec`), returning 8-lane `i32` partial sums.
pub inline fn dotU8I8Vec32(u_vec: @Vector(32, u8), s_vec: @Vector(32, i8)) @Vector(8, i32) {
    if (comptime has_avx2) {
        var t0: @Vector(16, i16) = undefined;
        var p32: @Vector(8, i32) = undefined;
        asm (
            \\vpmaddubsw %[s], %[u], %[t0]
            \\vpmaddwd %[ones], %[t0], %[out]
            : [out] "=&x" (p32),
              [t0] "=&x" (t0),
            : [u] "x" (u_vec),
              [s] "x" (s_vec),
              [ones] "x" (ones_i16_16),
        );
        return p32;
    }
    const ua: [32]u8 = u_vec;
    const sa: [32]i8 = s_vec;
    var out: [8]i32 = undefined;
    inline for (0..8) |g| {
        out[g] = @as(i32, ua[g * 4]) * @as(i32, sa[g * 4]) +
            @as(i32, ua[g * 4 + 1]) * @as(i32, sa[g * 4 + 1]) +
            @as(i32, ua[g * 4 + 2]) * @as(i32, sa[g * 4 + 2]) +
            @as(i32, ua[g * 4 + 3]) * @as(i32, sa[g * 4 + 3]);
    }
    return out;
}

/// Exact horizontal sum of 32 signed `i8` lanes using `dotU8I8Vec32(ones, w)`.
pub inline fn sumI8Vec32(w: @Vector(32, i8)) i32 {
    const ones_u8: @Vector(32, u8) = @splat(1);
    return @reduce(.Add, dotU8I8Vec32(ones_u8, w));
}

/// Exact full-range `[-128, 127] x [-128, 127]` two-lane 16-element dot product.
pub inline fn dotSigned32Exact(w: @Vector(32, i8), x: @Vector(32, i8)) [2]i32 {
    const w_lo: @Vector(16, i8) = @shuffle(i8, w, undefined, [16]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 });
    const w_hi: @Vector(16, i8) = @shuffle(i8, w, undefined, [16]i32{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 });
    const x_lo: @Vector(16, i8) = @shuffle(i8, x, undefined, [16]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 });
    const x_hi: @Vector(16, i8) = @shuffle(i8, x, undefined, [16]i32{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 });
    const p0: @Vector(16, i32) = @as(@Vector(16, i32), w_lo) * @as(@Vector(16, i32), x_lo);
    const p1: @Vector(16, i32) = @as(@Vector(16, i32), w_hi) * @as(@Vector(16, i32), x_hi);
    return .{ @reduce(.Add, p0), @reduce(.Add, p1) };
}

/// Returns raw 8-lane `i32` partial sums (`lanes 0..3` = sub0, `lanes 4..7` = sub1)
/// between signed `i8` weights (`|w| <= 127`) and signed `i8` activations (`|x| <= 127`).
pub inline fn dotSigned32Vec(w: @Vector(32, i8), x: @Vector(32, i8)) @Vector(8, i32) {
    if (comptime has_avx2) {
        var t0: @Vector(32, u8) = undefined;
        var t1: @Vector(32, i8) = undefined;
        var p32: @Vector(8, i32) = undefined;
        asm (
            \\vpabsb %[w], %[t0]
            \\vpsignb %[w], %[x], %[t1]
            \\vpmaddubsw %[t1], %[t0], %[t0]
            \\vpmaddwd %[ones], %[t0], %[out]
            : [out] "=&x" (p32),
              [t0] "=&x" (t0),
              [t1] "=&x" (t1),
            : [w] "x" (w),
              [x] "x" (x),
              [ones] "x" (ones_i16_16),
        );
        return p32;
    }
    const d = dotSigned32Exact(w, x);
    return .{ d[0], 0, 0, 0, d[1], 0, 0, 0 };
}

/// Computes two exact 16-element `i32` dot products (`[lane0_sum, lane1_sum]`)
/// for `|w| <= 127` and `|x| <= 127`.
pub inline fn dotSigned32(w: @Vector(32, i8), x: @Vector(32, i8)) [2]i32 {
    if (comptime has_avx2) {
        const p32 = dotSigned32Vec(w, x);
        return .{
            (p32[0] + p32[1]) + (p32[2] + p32[3]),
            (p32[4] + p32[5]) + (p32[6] + p32[7]),
        };
    }
    return dotSigned32Exact(w, x);
}

test "avx2 SIMD primitives match exact scalar arithmetic (#167)" {
    var packed_bytes: [16]u8 = undefined;
    for (&packed_bytes, 0..) |*b, i| b.* = @intCast(((i * 3) & 0x0f) | ((((i * 5 + 1) & 0x0f)) << 4));
    const nibs = unpackNibs32(&packed_bytes);
    const w_i8 = lookup32I8(mxfp4_i8_lut_32, nibs);
    const w_u8 = lookup32U8(mxfp4_u8_lut_32, nibs);

    var x_arr: [32]i8 = undefined;
    for (&x_arr, 0..) |*v, i| v.* = @as(i8, @intCast((@as(isize, @intCast(i)) * 7) - 100));
    const x_v: @Vector(32, i8) = x_arr;

    const u_dot = @reduce(.Add, dotU8I8Vec32(w_u8, x_v));
    const s_pair = dotSigned32(w_i8, x_v);
    const s_exact = dotSigned32Exact(w_i8, x_v);

    var ref_u: i32 = 0;
    var ref_s0: i32 = 0;
    var ref_s1: i32 = 0;
    const wi_a: [32]i8 = w_i8;
    const wu_a: [32]u8 = w_u8;
    for (0..32) |i| {
        ref_u += @as(i32, wu_a[i]) * @as(i32, x_arr[i]);
        const p = @as(i32, wi_a[i]) * @as(i32, x_arr[i]);
        if (i < 16) ref_s0 += p else ref_s1 += p;
    }
    try std.testing.expectEqual(ref_u, u_dot);
    try std.testing.expectEqual(ref_s0, s_pair[0]);
    try std.testing.expectEqual(ref_s1, s_pair[1]);
    try std.testing.expectEqual(ref_s0, s_exact[0]);
    try std.testing.expectEqual(ref_s1, s_exact[1]);
}
