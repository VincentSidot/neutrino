//! 16-bit quantisation of the vector operand of a quantised matrix product,
//! and the integer dot product both sides are fed to.
//!
//! Exact float arithmetic costs about three times what the memory bandwidth
//! allows on sm_86 (architecture.md section 13), so products with quantised
//! weights are done in integers with the 4-way dot product instruction. The
//! vector operand is quantised per 16-element sub-block against that
//! sub-block's largest magnitude, as two signed 8-bit limbs:
//!
//!   x[i] ~ q[i] * scale,   q[i] = high[i] * 256 + low[i],   |q[i]| <= 32512
//!
//! which is 250 times finer than the 8 bits llama.cpp uses. One quantised
//! vector serves every product that reads it.
//!
//! Shared by host and device code.

const std = @import("std");
const builtin = @import("builtin");
const plan_options = @import("plan_options");

const on_device = builtin.cpu.arch == .nvptx64;

/// Bits per quantised activation element: 16 (two i8 limbs) or 8 (one i8 limb).
pub const bits: u8 = plan_options.act_bits;
comptime {
    if (bits != 8 and bits != 16) @compileError("act_bits must be 8 or 16");
}

/// Elements per scale.
pub const sub_elems = 16;
/// 32-bit words per sub-block: 8 for 16-bit (high + low limbs) or 4 for 8-bit.
pub const words: u32 = if (bits == 8) 4 else 8;
/// Largest magnitude of a quantised element.
pub const max: u32 = if (bits == 8) 127 else 127 * 256;

/// Order of the 16 elements of a sub-block among the quantised limbs. It
/// follows the order in which a weight format yields its weights.
pub const Order = enum {
    /// Element i at position i.
    natural,
    /// Elements i and i + 8 side by side: the two nibbles of a code byte of a
    /// 4-bit format whose byte j holds elements j and j + 8 (NVFP4).
    nibble_pairs,

    /// Position of element `index` of a sub-block.
    pub fn position(self: Order, index: u32) u32 {
        return switch (self) {
            .natural => index,
            .nibble_pairs => if (index < 8) 2 * index else 2 * (index - 8) + 1,
        };
    }
};

/// Quantises the 16 elements at `x`. Writes `words` words, the scale, and the
/// sum of the 16 quantised elements (an exact integer, used by products on
/// affine weights: value = scale * weight - minimum).
///
/// Rounding is "add a half towards the sign, then truncate": plain IEEE
/// operations with the same result on the host and on the device.
pub inline fn quantizeSub(comptime order: Order, x: anytype, out: anytype, scale: anytype, sum: anytype) void {
    // On the host twin (ReleaseSafe), stop on the first NaN/Inf rather than
    // silently quantising it to zero and hiding it behind finite matmuls.
    if (!on_device) {
        inline for (0..sub_elems) |idx| std.debug.assert(std.math.isFinite(x[idx]));
    }
    var most: f32 = 0;
    inline for (0..sub_elems) |idx| most = @max(most, @abs(x[idx]));
    // Also taken for a sub-block of NaNs: `@max` ignores them.
    if (!(most > 0)) {
        inline for (0..words) |idx| out[idx] = 0;
        scale.* = 0;
        sum.* = 0;
        return;
    }
    const inverse = @as(f32, max) / most;
    var packed_limbs: [words]u32 = @splat(0);
    var total: i32 = 0;
    inline for (0..sub_elems) |idx| {
        const scaled = x[idx] * inverse;
        const half: f32 = if (scaled < 0) -0.5 else 0.5;
        const value: i32 = @intFromFloat(scaled + half);
        total += value;
        const pos = comptime order.position(idx);
        const shift = 8 * (pos % 4);
        if (comptime bits == 8) {
            packed_limbs[pos / 4] |= (@as(u32, @bitCast(value)) & 0xff) << shift;
        } else {
            const high = (value + 128) >> 8;
            const low = value - (high << 8);
            packed_limbs[2 * (pos / 4)] |= (@as(u32, @bitCast(high)) & 0xff) << shift;
            packed_limbs[2 * (pos / 4) + 1] |= (@as(u32, @bitCast(low)) & 0xff) << shift;
        }
    }
    inline for (0..words) |idx| out[idx] = packed_limbs[idx];
    scale.* = most / @as(f32, max);
    sum.* = total;
}

/// `acc` plus the dot product of the four signed bytes of `lhs` and `rhs`
/// (`dp4a`, SASS `IDP.4A.S8.S8`).
pub inline fn dot4(lhs: u32, rhs: u32, acc: i32) i32 {
    if (on_device) {
        return asm volatile ("dp4a.s32.s32 %[out], %[lhs], %[rhs], %[acc];"
            : [out] "=r" (-> i32),
            : [lhs] "r" (lhs),
              [rhs] "r" (rhs),
              [acc] "r" (acc),
        );
    }
    var sum = acc;
    inline for (0..4) |idx| {
        const left: i8 = @bitCast(@as(u8, @truncate(lhs >> (8 * idx))));
        const right: i8 = @bitCast(@as(u8, @truncate(rhs >> (8 * idx))));
        sum += @as(i32, left) * right;
    }
    return sum;
}

/// Integer sum of one sub-block: `weights[g]` holds four signed weights, in
/// the order the operand was quantised with. Exact; below 2^24 in magnitude
/// when the weights are below 13 (4-bit formats), below 2^27 for 8-bit ones.
pub inline fn subSum(weights: [4]u32, limbs: anytype) i32 {
    if (comptime bits == 8) {
        var acc: i32 = 0;
        inline for (0..4) |grp| acc = dot4(weights[grp], limbs[grp], acc);
        return acc;
    }
    var high: i32 = 0;
    var low: i32 = 0;
    inline for (0..4) |grp| {
        high = dot4(weights[grp], limbs[2 * grp], high);
        low = dot4(weights[grp], limbs[2 * grp + 1], low);
    }
    return (high << 8) + low;
}

test "dot4 on the host" {
    // (1, 12, -1, -12) . (10, 1, 10, 1) = 0, plus 5.
    try std.testing.expectEqual(@as(i32, 5), dot4(0xf4ff0c01, 0x010a010a, 5));
    try std.testing.expectEqual(@as(i32, -127 * 127 * 4), dot4(0x81818181, 0x7f7f7f7f, 0));
}

test "quantizeSub: limbs rebuild the elements within half a step, in both orders" {
    var prng: std.Random.DefaultPrng = .init(3);
    const random = prng.random();
    var x: [sub_elems]f32 = undefined;
    for (&x) |*value| value.* = random.floatNorm(f32) * 3;
    x[5] = 0;

    inline for (.{ Order.natural, Order.nibble_pairs }) |order| {
        var limbs: [words]u32 = undefined;
        var scale: f32 = undefined;
        var total: i32 = undefined;
        quantizeSub(order, &x, &limbs, &scale, &total);

        var largest: f32 = 0;
        for (x) |value| largest = @max(largest, @abs(value));
        try std.testing.expectEqual(largest / max, scale);
        for (x, 0..) |value, idx| {
            const pos = order.position(@intCast(idx));
            const quant_val: i32 = if (bits == 8) blk: {
                const byte: i8 = @bitCast(@as(u8, @truncate(limbs[pos / 4] >> @intCast(8 * (pos % 4)))));
                break :blk byte;
            } else blk: {
                const high: i8 = @bitCast(@as(u8, @truncate(limbs[2 * (pos / 4)] >> @intCast(8 * (pos % 4)))));
                const low: i8 = @bitCast(@as(u8, @truncate(limbs[2 * (pos / 4) + 1] >> @intCast(8 * (pos % 4)))));
                break :blk @as(i32, high) * 256 + low;
            };
            const rebuilt = @as(f32, @floatFromInt(quant_val)) * scale;
            try std.testing.expect(@abs(rebuilt - value) <= scale * 0.5001);
            total -= quant_val;
        }
        try std.testing.expectEqual(@as(i32, 0), total);
    }

    const zeros: [sub_elems]f32 = @splat(0);
    var limbs: [words]u32 = undefined;
    var scale: f32 = undefined;
    var total: i32 = undefined;
    quantizeSub(.natural, &zeros, &limbs, &scale, &total);
    try std.testing.expectEqual(@as(i32, 0), total);
    try std.testing.expectEqual(@as(f32, 0), scale);
    try std.testing.expectEqual(@as(u32, 0), limbs[3]);
}
