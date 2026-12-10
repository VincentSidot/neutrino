//! Reusable Gated DeltaNet (GDN) scalar & recurrence primitives (`#31`):
//! `silu`, `sigmoid`, `softplus`, decay factor `g = exp(-exp(A_log) * softplus(a + dt_bias))`,
//! and one-step delta-rule state update.

const std = @import("std");
const mathx = @import("mathx");

/// Logistic sigmoid `1 / (1 + exp(-x))`.
pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + mathx.exp(-x));
}

/// SiLU / Swish activation `x * sigmoid(x)`.
pub inline fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

/// Numerically stable `softplus(x) = log(1 + exp(x))`.
pub inline fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + mathx.exp(x));
}

/// Computes the Gated DeltaNet exponential decay gate `exp(-exp(a_log) * softplus(a + dt_bias))`.
pub inline fn deltaDecay(a: f32, dt_bias: f32, a_log: f32) f32 {
    return mathx.exp(-mathx.exp(a_log) * softplus(a + dt_bias));
}

/// Updates one element of the recurrent state matrix `S` using the Gated Delta Rule:
/// `S_new = decay * S_old + beta * (v - decay * (S_old @ k)) * k`.
pub inline fn deltaStateUpdate(s_old: f32, decay: f32, beta: f32, k: f32, v_err: f32) f32 {
    return @mulAdd(f32, beta * v_err, k, decay * s_old);
}

test "GDN activations and deltaDecay stay bounded and monotone" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), sigmoid(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), silu(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 25.0), softplus(25.0), 1e-6);
    const d0 = deltaDecay(0.0, 0.0, 0.0);
    const d1 = deltaDecay(2.0, 0.0, 0.0);
    try std.testing.expect(d0 > 0.0 and d0 < 1.0);
    try std.testing.expect(d1 > 0.0 and d1 < d0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5 * 2.0 + 0.25 * 3.0 * 4.0), deltaStateUpdate(2.0, 0.5, 0.25, 4.0, 3.0), 1e-6);
}
