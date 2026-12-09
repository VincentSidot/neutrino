//! The fixed order in which a group of threads adds up its partial results.
//!
//! When several GPU threads compute one number together (a row dot product
//! split over the 32 lanes of a warp), the order of the final additions is
//! part of the definition of that number. It is the butterfly a warp does with
//! shuffles: at each step every lane adds the value of the lane whose index
//! differs by that step's bit. The host uses this function; the device does
//! the same additions with `shfl.sync.bfly` (`kernels/exec.zig`).

const std = @import("std");
const builtin = @import("builtin");

/// Device-only warp butterfly sum across `width` lanes (matches `sum`).
pub inline fn warpSum(comptime width: u32, value: f32) f32 {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64 and std.math.isPowerOfTwo(width) and width <= 32);
    var acc = value;
    comptime var step: u32 = 1;
    inline while (step < width) : (step *= 2) {
        const bits: u32 = @bitCast(acc);
        const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
            : [out] "=r" (-> u32),
            : [in] "r" (bits),
              [mask] "r" (step),
        );
        acc += @as(f32, @bitCast(other));
    }
    return acc;
}

/// Device-only warp butterfly max across `width` lanes.
pub inline fn warpMax(comptime width: u32, value: f32) f32 {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64 and std.math.isPowerOfTwo(width) and width <= 32);
    var acc = value;
    comptime var step: u32 = 1;
    inline while (step < width) : (step *= 2) {
        const bits: u32 = @bitCast(acc);
        const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
            : [out] "=r" (-> u32),
            : [in] "r" (bits),
              [mask] "r" (step),
        );
        acc = @max(acc, @as(f32, @bitCast(other)));
    }
    return acc;
}

/// Device-only warp butterfly min across `width` lanes.
pub inline fn warpMin(comptime width: u32, value: f32) f32 {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64 and std.math.isPowerOfTwo(width) and width <= 32);
    var acc = value;
    comptime var step: u32 = 1;
    inline while (step < width) : (step *= 2) {
        const bits: u32 = @bitCast(acc);
        const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
            : [out] "=r" (-> u32),
            : [in] "r" (bits),
              [mask] "r" (step),
        );
        acc = @min(acc, @as(f32, @bitCast(other)));
    }
    return acc;
}

/// Sum of `values` in butterfly order. The length must be a power of two.
pub fn sum(comptime width: usize, values: *const [width]f32) f32 {
    comptime std.debug.assert(std.math.isPowerOfTwo(width));
    var cur = values.*;
    comptime var step: usize = 1;
    inline while (step < width) : (step *= 2) {
        var next: [width]f32 = undefined;
        for (&next, 0..) |*slot, lane| slot.* = cur[lane] + cur[lane ^ step];
        cur = next;
    }
    return cur[0];
}

/// `sum` with every addition spelled out, and only those that reach lane 0:
/// the same additions in the same order, hence the same bits. For one device
/// thread that adds parts it holds itself: with the loops of `sum` the parts
/// live in local memory (the attention scores spent 1700 of their 2500
/// instructions on local loads and stores, SASS of 2026-11-22); spelled out,
/// they stay in registers.
pub inline fn sumUnrolled(comptime width: usize, values: [width]f32) f32 {
    comptime std.debug.assert(std.math.isPowerOfTwo(width));
    var cur = values;
    comptime var step: usize = 1;
    inline while (step < width) : (step *= 2) {
        comptime var lane: usize = 0;
        inline while (lane < width) : (lane += 2 * step) cur[lane] = cur[lane] + cur[lane ^ step];
    }
    return cur[0];
}

test "sumUnrolled leaves the bits of sum" {
    var prng: std.Random.DefaultPrng = .init(11);
    const random = prng.random();
    inline for (.{ 1, 2, 8, 32 }) |width| {
        for (0..64) |_| {
            var values: [width]f32 = undefined;
            for (&values) |*value| value.* = random.floatNorm(f32) * std.math.pow(f32, 10, random.float(f32) * 12 - 6);
            try std.testing.expectEqual(@as(u32, @bitCast(sum(width, &values))), @as(u32, @bitCast(sumUnrolled(width, values))));
        }
    }
}

test "butterfly sum is the balanced tree in lane order" {
    const values = [8]f32{ 1e8, 1, -1e8, 1, 3, 5, 7, 9 };
    const tree = ((values[0] + values[1]) + (values[2] + values[3])) + ((values[4] + values[5]) + (values[6] + values[7]));
    try std.testing.expectEqual(tree, sum(8, &values));
    try std.testing.expectEqual(@as(f32, 42), sum(1, &.{42}));
}
