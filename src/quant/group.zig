//! The fixed order in which a group of threads adds up its partial results.
//!
//! When several GPU threads compute one number together (a row dot product
//! split over the 32 lanes of a warp), the order of the final additions is
//! part of the definition of that number. It is the butterfly a warp does with
//! shuffles: at each step every lane adds the value of the lane whose index
//! differs by that step's bit. The host uses this function; the device does
//! the same additions with `shfl.sync.bfly` (`kernels/exec.zig`).

const std = @import("std");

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

test "butterfly sum is the balanced tree in lane order" {
    const values = [8]f32{ 1e8, 1, -1e8, 1, 3, 5, 7, 9 };
    const tree = ((values[0] + values[1]) + (values[2] + values[3])) + ((values[4] + values[5]) + (values[6] + values[7]));
    try std.testing.expectEqual(tree, sum(8, &values));
    try std.testing.expectEqual(@as(f32, 42), sum(1, &.{42}));
}
