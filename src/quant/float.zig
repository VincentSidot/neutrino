//! Row dot products on unquantised weights (F32, BF16): the small matrices of
//! a model (router, sink projection, loop controllers).
//!
//! Same contract as the quantised formats: a row is shared by `row_lanes`
//! lanes, each taking a contiguous share and accumulating it in order with
//! fused multiply-adds from zero; the partial sums are added in butterfly
//! order. The other operand is plain F32.
//!
//! Shared by host and device code.

const std = @import("std");
const group = @import("group.zig");

/// Lanes that share one row.
pub const row_lanes = 32;

/// BF16 to F32: the 16 bits are the top half of the F32 pattern. Exact.
pub inline fn fromBf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// One weight as F32. `Weight` is `f32`, `f16`, or `u16` (BF16 bits).
inline fn widen(comptime Weight: type, value: Weight) f32 {
    return switch (Weight) {
        f32, f16 => value,
        u16 => fromBf16(value),
        else => @compileError("float.rowPart takes f32, f16 or BF16 (u16) weights"),
    };
}

/// What lane `member` contributes to the dot product of `row` and `x`, both
/// of `len` elements.
pub inline fn rowPart(comptime Weight: type, row: anytype, x: anytype, len: u32, member: u32) f32 {
    var acc: f32 = 0;
    var idx = member * len / row_lanes;
    const end = (member + 1) * len / row_lanes;
    while (idx < end) : (idx += 1) acc = @mulAdd(f32, widen(Weight, row[idx]), x[idx], acc);
    return acc;
}

/// Dot product of `row` and `x`: the butterfly sum of the lanes' parts.
pub inline fn dotRow(comptime Weight: type, row: anytype, x: anytype, len: u32) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPart(Weight, row, x, len, @intCast(member));
    return group.sum(row_lanes, &parts);
}

test "bf16 widening matches ggml on real rows" {
    const raw = @embedFile("testdata/bf16.raw");
    const expected = @embedFile("testdata/bf16.f32");
    try std.testing.expectEqual(expected.len, raw.len * 2);
    for (0..raw.len / 2) |idx| {
        const bits = std.mem.readInt(u16, raw[2 * idx ..][0..2], .little);
        const want = std.mem.readInt(u32, expected[4 * idx ..][0..4], .little);
        try std.testing.expectEqual(want, @as(u32, @bitCast(fromBf16(bits))));
    }
}

test "dotRow on values where every operation is exact" {
    var row: [96]f32 = undefined;
    var x: [96]f32 = undefined;
    var expected: f32 = 0;
    for (&row, &x, 0..) |*weight, *value, idx| {
        weight.* = @floatFromInt(@as(i32, @intCast(idx % 7)) - 3);
        value.* = @floatFromInt(@as(i32, @intCast(idx % 5)) - 2);
        expected += weight.* * value.*;
    }
    const row_ptr: [*]const f32 = &row;
    const x_ptr: [*]const f32 = &x;
    try std.testing.expectEqual(expected, dotRow(f32, row_ptr, x_ptr, row.len));
    // A length that is not a multiple of the lane count: shares of 1 or 2.
    var short: f32 = 0;
    for (row[0..40], x[0..40]) |weight, value| short += weight * value;
    try std.testing.expectEqual(short, dotRow(f32, row_ptr, x_ptr, 40));
}
