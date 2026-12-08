//! Elementary functions with one definition for the host and the device.
//!
//! The CPU twin must give the bits of the kernels. A libm on the host and
//! whatever PTX offers on the device (`ex2.approx`, nothing for tanh) cannot
//! promise that, so these functions are written with operations that IEEE 754
//! defines exactly: add, multiply, fused multiply-add, divide, square root,
//! floor, conversions and bit casts. Polynomials are those of the Cephes
//! single-precision library (Moshier); errors are a few units in the last
//! place, far below the reference's own noise (architecture.md section 12).
//!
//! Shared by host and device code.

const std = @import("std");
const builtin = @import("builtin");

/// `e^x`. Underflows to 0 below -87.3 (no subnormal results), overflows to
/// infinity above 88.7. NaN gives NaN.
pub inline fn exp(x: f32) f32 {
    if (x != x) return x;
    if (x > 88.72283) return std.math.inf(f32);
    if (x < -87.33654) return 0;
    // x = steps * ln2 + rem with |rem| <= ln2 / 2; ln2 is split so that
    // steps * ln2_hi is exact.
    const steps = @floor(@mulAdd(f32, x, 1.44269504088896341, 0.5));
    var rem = @mulAdd(f32, steps, -0.693359375, x);
    rem = @mulAdd(f32, steps, 2.12194440e-4, rem);
    var poly: f32 = 1.9875691500e-4;
    poly = @mulAdd(f32, poly, rem, 1.3981999507e-3);
    poly = @mulAdd(f32, poly, rem, 8.3334519073e-3);
    poly = @mulAdd(f32, poly, rem, 4.1665795894e-2);
    poly = @mulAdd(f32, poly, rem, 1.6666665459e-1);
    poly = @mulAdd(f32, poly, rem, 5.0000001201e-1);
    const value = @mulAdd(f32, poly, rem * rem, rem) + 1.0;
    // 2^steps by its bit pattern: steps is in [-126, 128] here.
    const exponent: i32 = @intFromFloat(steps);
    if (exponent == 128) return value * 2.0 * @as(f32, @bitCast(@as(u32, 254) << 23));
    return value * @as(f32, @bitCast(@as(u32, @intCast(exponent + 127)) << 23));
}

/// `1 / (1 + e^-x)`.
pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + exp(-x));
}

/// Fast hardware approximation of `1 / (1 + e^-x)` on nvptx64 (`ex2.approx.ftz`
/// + `rcp.approx.ftz`: 4 instructions, zero `CALL`/`RET` ABI overhead vs ~60
/// instructions + software `fdiv`). Falls back to exact `sigmoid` on host.
pub inline fn fastSigmoid(x: f32) f32 {
    if (comptime builtin.cpu.arch == .nvptx64) {
        const log2e: f32 = 1.4426950408889634;
        const e = asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
            : [out] "=f" (-> f32),
            : [in] "f" (-x * log2e),
        );
        return asm volatile ("rcp.approx.ftz.f32 %[out], %[in];"
            : [out] "=f" (-> f32),
            : [in] "f" (1.0 + e),
        );
    }
    return sigmoid(x);
}

/// Hyperbolic tangent. A polynomial near zero, where the exponential form
/// cancels; `1 - 2 / (e^2|x| + 1)` elsewhere.
pub inline fn tanh(x: f32) f32 {
    if (x != x) return x;
    const mag = @abs(x);
    if (mag < 0.625) {
        const sqr = x * x;
        var poly: f32 = -5.70498872745e-3;
        poly = @mulAdd(f32, poly, sqr, 2.06390887954e-2);
        poly = @mulAdd(f32, poly, sqr, -5.37397155531e-2);
        poly = @mulAdd(f32, poly, sqr, 1.33314422036e-1);
        poly = @mulAdd(f32, poly, sqr, -3.33332819422e-1);
        return @mulAdd(f32, poly * sqr, x, x);
    }
    // Saturated: 1 - 2 / (e^18 + 1) is 1 in f32.
    const value: f32 = if (mag > 9.0) 1.0 else 1.0 - 2.0 / (exp(2.0 * mag) + 1.0);
    return if (x < 0) -value else value;
}

fn ulps(got: f32, want: f64) f64 {
    const exact: f32 = @floatCast(want);
    if (exact == 0) return @abs(@as(f64, got)) / std.math.floatTrueMin(f32);
    return @abs(@as(f64, got) - want) / (std.math.floatEps(f32) * @abs(want));
}

test "exp, sigmoid and tanh are within a few ulps of the exact functions" {
    var worst_exp: f64 = 0;
    var worst_sigmoid: f64 = 0;
    var worst_tanh: f64 = 0;
    var x: f32 = -87.0;
    while (x < 88.0) : (x += 0.00731) {
        const wide: f64 = x;
        worst_exp = @max(worst_exp, ulps(exp(x), @exp(wide)));
        if (@abs(x) < 30) {
            worst_sigmoid = @max(worst_sigmoid, ulps(sigmoid(x), 1.0 / (1.0 + @exp(-wide))));
            worst_tanh = @max(worst_tanh, ulps(tanh(x), std.math.tanh(wide)));
        }
    }
    try std.testing.expect(worst_exp < 2.0);
    try std.testing.expect(worst_sigmoid < 4.0);
    try std.testing.expect(worst_tanh < 4.0);
}

test "exp, sigmoid and tanh at the edges" {
    try std.testing.expectEqual(@as(f32, 1), exp(0));
    try std.testing.expectEqual(@as(f32, 0), exp(-100));
    try std.testing.expect(std.math.isInf(exp(89)));
    try std.testing.expect(std.math.isNan(exp(std.math.nan(f32))));
    try std.testing.expect(exp(88.7) > 3e38);
    try std.testing.expectEqual(@as(f32, 0.5), sigmoid(0));
    try std.testing.expectEqual(@as(f32, 0), sigmoid(-100));
    try std.testing.expectEqual(@as(f32, 1), sigmoid(100));
    try std.testing.expectEqual(@as(f32, 0), tanh(0));
    try std.testing.expectEqual(@as(f32, 1), tanh(20));
    try std.testing.expectEqual(@as(f32, -1), tanh(-20));
    try std.testing.expectEqual(-tanh(0.3), tanh(-0.3));
    try std.testing.expectEqual(-tanh(3.0), tanh(-3.0));
}

/// Natural logarithm, for positive finite `x` (Cephes `logf`): the mantissa
/// is brought to [sqrt(1/2), sqrt(2)), a polynomial gives log(1 + m), and the
/// exponent is added as `e * ln 2` split in two parts.
pub inline fn log(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    // Mantissa in [0.5, 1) and its exponent.
    var exponent: i32 = @as(i32, @intCast((bits >> 23) & 0xff)) - 126;
    var mant: f32 = @bitCast((bits & 0x007f_ffff) | 0x3f00_0000);
    if (mant < 0.70710678118654752440) {
        exponent -= 1;
        mant = mant + mant - 1.0;
    } else {
        mant = mant - 1.0;
    }
    const sqr = mant * mant;
    var poly: f32 = 7.0376836292e-2;
    poly = @mulAdd(f32, poly, mant, -1.1514610310e-1);
    poly = @mulAdd(f32, poly, mant, 1.1676998740e-1);
    poly = @mulAdd(f32, poly, mant, -1.2420140846e-1);
    poly = @mulAdd(f32, poly, mant, 1.4249322787e-1);
    poly = @mulAdd(f32, poly, mant, -1.6668057665e-1);
    poly = @mulAdd(f32, poly, mant, 2.0000714765e-1);
    poly = @mulAdd(f32, poly, mant, -2.4999993993e-1);
    poly = @mulAdd(f32, poly, mant, 3.3333331174e-1);
    const scaled: f32 = @floatFromInt(exponent);
    var value = poly * mant * sqr;
    value = @mulAdd(f32, scaled, -2.12194440e-4, value);
    value = @mulAdd(f32, sqr, -0.5, value);
    return @mulAdd(f32, scaled, 0.693359375, mant + value);
}

test "log is within a few ulps of the exact function" {
    var worst: f64 = 0;
    var x: f32 = 0.001;
    while (x < 1e6) : (x *= 1.00731) worst = @max(worst, ulps(log(x), @log(@as(f64, x))));
    try std.testing.expect(worst < 3.0);
    try std.testing.expectEqual(@as(f32, 0), log(1.0));
}

/// Simultaneous sine and cosine of `x` (radians) with one IEEE-754 definition
/// for host and device. Range reduction uses `f64` so RoPE angles up to huge
/// context positions keep full f32 accuracy.
pub const SinCos = struct { sin: f32, cos: f32 };

/// Computes `{ sin(x), cos(x) }` for finite `x` (`|x| < 1e9`).
pub inline fn sinCos(x: f32) SinCos {
    const inv_half_pi: f64 = 2.0 / std.math.pi;
    const half_pi: f64 = std.math.pi * 0.5;
    const x64: f64 = x;
    const k_f64 = @floor(@mulAdd(f64, x64, inv_half_pi, 0.5));
    const quad_idx: i64 = @intFromFloat(k_f64);
    const rem: f32 = @floatCast(@mulAdd(f64, -k_f64, half_pi, x64));
    const sqr = rem * rem;

    // Minimax / Taylor polynomials on [-pi/4, pi/4] (exact to ~1 ULP in f32).
    var s_poly: f32 = 2.755731922e-6;
    s_poly = @mulAdd(f32, s_poly, sqr, -1.984126984e-4);
    s_poly = @mulAdd(f32, s_poly, sqr, 8.333333333e-3);
    s_poly = @mulAdd(f32, s_poly, sqr, -1.666666667e-1);
    const sin_r = @mulAdd(f32, s_poly * sqr, rem, rem);

    var c_poly: f32 = -2.755731922e-7;
    c_poly = @mulAdd(f32, c_poly, sqr, 2.480158730e-5);
    c_poly = @mulAdd(f32, c_poly, sqr, -1.388888889e-3);
    c_poly = @mulAdd(f32, c_poly, sqr, 4.166666667e-2);
    const cos_r = @mulAdd(f32, c_poly * sqr, sqr, @mulAdd(f32, -0.5, sqr, 1.0));

    const quad: u2 = @truncate(@as(u64, @bitCast(quad_idx)));
    return switch (quad) {
        0 => .{ .sin = sin_r, .cos = cos_r },
        1 => .{ .sin = cos_r, .cos = -sin_r },
        2 => .{ .sin = -sin_r, .cos = -cos_r },
        3 => .{ .sin = -cos_r, .cos = sin_r },
    };
}

test "sinCos is within a few ulps across small and large RoPE angles" {
    var worst_sin: f64 = 0;
    var worst_cos: f64 = 0;
    const ranges = [_]struct { start: f32, end: f32, step: f32 }{
        .{ .start = -20.0, .end = 20.0, .step = 0.0137 },
        .{ .start = 0.0, .end = 100_000.0, .step = 37.123 },
    };
    for (ranges) |range| {
        var x = range.start;
        while (x < range.end) : (x += range.step) {
            const got = sinCos(x);
            const wide: f64 = x;
            const want_s = @sin(wide);
            const want_c = @cos(wide);
            worst_sin = @max(worst_sin, @abs(@as(f64, got.sin) - want_s));
            worst_cos = @max(worst_cos, @abs(@as(f64, got.cos) - want_c));
        }
    }
    try std.testing.expect(worst_sin < 5e-7);
    try std.testing.expect(worst_cos < 5e-7);
    const zero = sinCos(0.0);
    try std.testing.expectEqual(@as(f32, 0.0), zero.sin);
    try std.testing.expectEqual(@as(f32, 1.0), zero.cos);
}
