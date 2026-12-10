//! Reusable Rotary Positional Embedding (RoPE) primitives for GPU kernels and
//! CPU twins (`#31`): standard interleaved RoPE, NeoX half-split RoPE, and
//! 1D IMRoPE (Qwen4 / multimodal RoPE).

const std = @import("std");
const mathx = @import("mathx");

/// Computes `(cos(angle), sin(angle))` for rotary pair `pair` (`0 .. rotary_dim / 2 - 1`)
/// at sequence position `pos` with base `theta`.
pub inline fn pairCosSin(pos: u32, pair: u32, comptime rotary_dim: u32, comptime theta: f32) struct { c: f32, s: f32 } {
    const exp_arg: f32 = -@as(f32, @floatFromInt(2 * pair)) / @as(f32, @floatFromInt(rotary_dim));
    const freq: f32 = mathx.exp(exp_arg * @log(theta));
    const angle: f32 = @as(f32, @floatFromInt(pos)) * freq;
    return .{ .c = @cos(angle), .s = @sin(angle) };
}

/// Applies a 2D rotation `(cos, sin)` to pair `(x0, x1)`.
pub inline fn rotatePair(x0: f32, x1: f32, cos_v: f32, sin_v: f32) struct { y0: f32, y1: f32 } {
    return .{
        .y0 = x0 * cos_v - x1 * sin_v,
        .y1 = x0 * sin_v + x1 * cos_v,
    };
}

/// Applies NeoX (half-split) RoPE in place to `vec[0..rotary_dim]` at position `pos`.
pub inline fn applyNeoxInPlace(vec: anytype, pos: u32, comptime rotary_dim: u32, comptime theta: f32) void {
    const half = rotary_dim / 2;
    var pair: u32 = 0;
    while (pair < half) : (pair += 1) {
        const cs = pairCosSin(pos, pair, rotary_dim, theta);
        const r = rotatePair(vec[pair], vec[pair + half], cs.c, cs.s);
        vec[pair] = r.y0;
        vec[pair + half] = r.y1;
    }
}

/// Applies interleaved (Llama/GPT-J) RoPE in place to `vec[0..rotary_dim]` at position `pos`.
pub inline fn applyInterleavedInPlace(vec: anytype, pos: u32, comptime rotary_dim: u32, comptime theta: f32) void {
    const half = rotary_dim / 2;
    var pair: u32 = 0;
    while (pair < half) : (pair += 1) {
        const cs = pairCosSin(pos, pair, rotary_dim, theta);
        const r = rotatePair(vec[2 * pair], vec[2 * pair + 1], cs.c, cs.s);
        vec[2 * pair] = r.y0;
        vec[2 * pair + 1] = r.y1;
    }
}

test "RoPE preserves vector norm and identity at pos 0" {
    var neox = [_]f32{ 1.0, 2.0, -3.0, 4.0, 0.5, -1.5, 2.5, -0.5 };
    const orig = neox;
    applyNeoxInPlace(&neox, 0, 8, 10_000.0);
    for (orig, neox) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);

    applyNeoxInPlace(&neox, 42, 8, 1_000_000.0);
    var norm_a: f32 = 0;
    var norm_b: f32 = 0;
    for (orig, neox) |a, b| {
        norm_a += a * a;
        norm_b += b * b;
    }
    try std.testing.expectApproxEqAbs(norm_a, norm_b, 1e-4);

    var inter = orig;
    applyInterleavedInPlace(&inter, 17, 8, 500_000.0);
    var norm_c: f32 = 0;
    for (inter) |v| norm_c += v * v;
    try std.testing.expectApproxEqAbs(norm_a, norm_c, 1e-4);
}
