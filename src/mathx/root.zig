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
