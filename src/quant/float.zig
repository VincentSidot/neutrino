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
const builtin = @import("builtin");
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

/// Four consecutive F32 from `ptr + idx`, which must be aligned on 16 bytes:
/// one 128-bit load.
pub inline fn quad(ptr: anytype, idx: u32) @Vector(4, f32) {
    const info = @typeInfo(@TypeOf(ptr)).pointer;
    const Wide = *align(16) addrspace(info.attrs.@"addrspace" orelse .generic) const @Vector(4, f32);
    return @as(Wide, @ptrCast(@alignCast(ptr + idx))).*;
}

/// Elements of a share whose loads a lane issues together, before the first
/// product that uses one. A device thread stops at the first instruction
/// that needs a value still on its way, so what a share costs is the number
/// of such stops, not the number of loads: the router's 72 elements took
/// 7.2 us in 13 stops and 4.1 us in 3, the scores of a mix 3.1 and 1.5 us
/// (cycle counter inside the kernels, architecture.md section 27). 72
/// elements of two operands are 36 loads of 16 bytes and 144 registers.
const load_wave = 72;

/// To be called once the loads of a wave are written. On the device, a
/// memory fence: `ptxas` moves each load back next to its first use to save
/// registers, whatever their order here, unless something pins them, and of
/// what was tried only a fence does (not volatile loads, not a store, not a
/// CTA barrier, not `--register-usage-level`). The kernels that call this
/// get 90 to 170 registers per thread: free where an SM runs a few warps of
/// them, and more than a CTA of 13 warps or so can be launched with.
pub inline fn loadsIssued() void {
    if (comptime builtin.cpu.arch == .nvptx64) asm volatile ("membar.cta;");
}

/// The four consecutive elements of lane `member` of a row shared four
/// elements per lane, in one load. The row must start on a multiple of the
/// size of four elements.
pub inline fn laneQuad(comptime T: type, row: anytype, member: u32) @Vector(4, T) {
    const info = @typeInfo(@TypeOf(row)).pointer;
    const Wide = *align(@sizeOf(@Vector(4, T))) addrspace(info.attrs.@"addrspace" orelse .generic) const @Vector(4, T);
    return @as(Wide, @ptrCast(@alignCast(row + member * 4))).*;
}

/// What a lane contributes to a row product from its four weights and its
/// four values: the products `rowPartFixed` makes of them, in its order.
pub inline fn dotQuad(comptime Weight: type, weights: @Vector(4, Weight), values: @Vector(4, f32)) f32 {
    var acc: f32 = 0;
    inline for (0..4) |offset| acc = @mulAdd(f32, widen(Weight, weights[offset]), values[offset], acc);
    return acc;
}

/// `rowPart` for F32 operands that start on a 16-byte boundary and a length
/// whose shares are whole groups of four: the elements arrive four per load,
/// `load_wave` of them requested at once, and are added in the same order,
/// hence the same bits. A share of 144 elements read one by one from two
/// operands made a controller gate 12 us long (nsys, 2026-11-23).
pub inline fn rowPartWide(row: anytype, x: anytype, comptime len: u32, member: u32) f32 {
    comptime std.debug.assert(len % (4 * row_lanes) == 0);
    const share = len / row_lanes;
    const first = member * share;
    var acc: f32 = 0;
    comptime var start: u32 = 0;
    inline while (start < share) : (start += load_wave) {
        const quads = @min(load_wave, share - start) / 4;
        var weights: [quads]@Vector(4, f32) = undefined;
        var values: [quads]@Vector(4, f32) = undefined;
        inline for (0..quads) |four| {
            weights[four] = quad(row, first + start + @as(u32, four) * 4);
            values[four] = quad(x, first + start + @as(u32, four) * 4);
        }
        loadsIssued();
        inline for (0..quads) |four| {
            inline for (0..4) |lane| acc = @mulAdd(f32, weights[four][lane], values[four][lane], acc);
        }
    }
    return acc;
}

/// `rowPartWide` with an explicit wave size (`wave` elements per wave, multiple
/// of 4) and no CTA fence: keeps register pressure low (~32 regs) for high-occupancy
/// router/projection kernels while keeping the exact same FMA order.
pub inline fn rowPartWideWave(comptime wave: u32, row: anytype, x: anytype, comptime len: u32, member: u32) f32 {
    comptime std.debug.assert(len % (4 * row_lanes) == 0 and wave % 4 == 0);
    const share = len / row_lanes;
    const first = member * share;
    var acc: f32 = 0;
    comptime var start: u32 = 0;
    inline while (start < share) : (start += wave) {
        const quads = @min(wave, share - start) / 4;
        var weights: [quads]@Vector(4, f32) = undefined;
        var values: [quads]@Vector(4, f32) = undefined;
        inline for (0..quads) |four| {
            weights[four] = quad(row, first + start + @as(u32, four) * 4);
            values[four] = quad(x, first + start + @as(u32, four) * 4);
        }
        inline for (0..quads) |four| {
            inline for (0..4) |lane| acc = @mulAdd(f32, weights[four][lane], values[four][lane], acc);
        }
    }
    return acc;
}

/// Multi-row `rowPartWideWave`: loads each F32 weight wave once and accumulates
/// against up to `max_rows` (at most 4) activation vectors in the exact same
/// FMA order as `rowPartWideWave`.
pub inline fn rowPartsWideWave(comptime max_rows: u32, comptime wave: u32, row: anytype, xs: anytype, live: u32, comptime len: u32, member: u32) @Vector(4, f32) {
    comptime std.debug.assert(max_rows >= 1 and max_rows <= 4 and len % (4 * row_lanes) == 0 and wave % 4 == 0);
    const share = len / row_lanes;
    const first = member * share;
    var acc: @Vector(4, f32) = @splat(0);
    comptime var start: u32 = 0;
    inline while (start < share) : (start += wave) {
        const quads = @min(wave, share - start) / 4;
        var weights: [quads]@Vector(4, f32) = undefined;
        inline for (0..quads) |four| {
            weights[four] = quad(row, first + start + @as(u32, four) * 4);
        }
        inline for (0..max_rows) |token| {
            if (token < live) {
                var a = acc[token];
                inline for (0..quads) |four| {
                    const values = quad(xs[token], first + start + @as(u32, four) * 4);
                    inline for (0..4) |lane| a = @mulAdd(f32, weights[four][lane], values[lane], a);
                }
                acc[token] = a;
            }
        }
    }
    return acc;
}

/// A lane's share of a product whose first operand is scaled on the way:
/// `sum of (a[i] * a_scale) * b[i]` over `share` elements from the two
/// pointers, which are 16-byte aligned. What `rowPartWide` gives when the
/// scaled operand has been stored first: the same operations in the same
/// order, without the trip through memory, and the loads in the same waves.
pub inline fn sharePartScaled(a: anytype, a_scale: f32, b: anytype, comptime share: u32) f32 {
    comptime std.debug.assert(share % 4 == 0);
    const factor: @Vector(4, f32) = @splat(a_scale);
    var acc: f32 = 0;
    comptime var start: u32 = 0;
    inline while (start < share) : (start += load_wave) {
        const quads = @min(load_wave, share - start) / 4;
        var ones: [quads]@Vector(4, f32) = undefined;
        var others: [quads]@Vector(4, f32) = undefined;
        inline for (0..quads) |four| {
            ones[four] = quad(a, start + @as(u32, four) * 4);
            others[four] = quad(b, start + @as(u32, four) * 4);
        }
        loadsIssued();
        inline for (0..quads) |four| {
            const scaled = ones[four] * factor;
            inline for (0..4) |lane| acc = @mulAdd(f32, scaled[lane], others[four][lane], acc);
        }
    }
    return acc;
}

/// A lane's share of the sum of squares of an element-wise product:
/// `sum of (a[i] * b[i])^2` over `share` elements from the two pointers,
/// which are 16-byte aligned. What `rowPartWide` of the stored product with
/// itself gives, without the trip through memory.
pub inline fn shareSquaresOfProduct(a: anytype, b: anytype, comptime share: u32) f32 {
    comptime std.debug.assert(share % 4 == 0);
    var acc: f32 = 0;
    var idx: u32 = 0;
    while (idx < share) : (idx += 4) {
        const product = quad(a, idx) * quad(b, idx);
        inline for (0..4) |lane| acc = @mulAdd(f32, product[lane], product[lane], acc);
    }
    return acc;
}

/// `rowPart` for BF16 (`u16`) weights and F32 operands starting on 16-byte
/// boundaries, with shares that are whole groups of four: reads 4 BF16s (64-bit)
/// and 4 F32s (128-bit) in waves, adding in the exact same order as `rowPart`.
pub inline fn rowPartWideBf16(row: anytype, x: anytype, comptime len: u32, member: u32) f32 {
    comptime std.debug.assert(len % (4 * row_lanes) == 0);
    const space = comptime @typeInfo(@TypeOf(row)).pointer.attrs.@"addrspace" orelse .generic;
    const WideBf16 = *align(8) addrspace(space) const @Vector(4, u16);
    const share = len / row_lanes;
    const first = member * share;
    var acc: f32 = 0;
    const bf16_wave = 16;
    comptime var start: u32 = 0;
    inline while (start < share) : (start += bf16_wave) {
        const quads = @min(bf16_wave, share - start) / 4;
        var weights: [quads]@Vector(4, u16) = undefined;
        var values: [quads]@Vector(4, f32) = undefined;
        inline for (0..quads) |four| {
            const pos = first + start + @as(u32, four) * 4;
            weights[four] = @as(WideBf16, @ptrCast(@alignCast(row + pos))).*;
            values[four] = quad(x, pos);
        }
        inline for (0..quads) |four| {
            inline for (0..4) |lane| acc = @mulAdd(f32, fromBf16(weights[four][lane]), values[four][lane], acc);
        }
    }
    return acc;
}

/// Multi-row `rowPartWideBf16`: loads each BF16 weight wave once (128-bit when
/// aligned) and accumulates against up to `max_rows` (at most 4) F32 activation
/// vectors in the exact same FMA order as `rowPartWideBf16`.
pub inline fn rowPartsWideBf16(comptime max_rows: u32, row: anytype, xs: anytype, live: u32, comptime len: u32, member: u32) @Vector(4, f32) {
    comptime std.debug.assert(max_rows >= 1 and max_rows <= 4 and len % (8 * row_lanes) == 0);
    const space = comptime @typeInfo(@TypeOf(row)).pointer.attrs.@"addrspace" orelse .generic;
    const Wide8 = *align(16) addrspace(space) const @Vector(8, u16);
    const share = len / row_lanes;
    const first = member * share;
    var acc: @Vector(4, f32) = @splat(0);
    const bf16_wave = 16;
    comptime var start: u32 = 0;
    inline while (start < share) : (start += bf16_wave) {
        const octs = @min(bf16_wave, share - start) / 8;
        var weights: [octs]@Vector(8, u16) = undefined;
        inline for (0..octs) |oct| {
            const pos = first + start + @as(u32, oct) * 8;
            weights[oct] = @as(Wide8, @ptrCast(@alignCast(row + pos))).*;
        }
        inline for (0..max_rows) |token| {
            if (token < live) {
                var a = acc[token];
                inline for (0..octs) |oct| {
                    const pos = first + start + @as(u32, oct) * 8;
                    const v0 = quad(xs[token], pos);
                    inline for (0..4) |lane| a = @mulAdd(f32, fromBf16(weights[oct][lane]), v0[lane], a);
                    const v1 = quad(xs[token], pos + 4);
                    inline for (0..4) |lane| a = @mulAdd(f32, fromBf16(weights[oct][4 + lane]), v1[lane], a);
                }
                acc[token] = a;
            }
        }
    }
    return acc;
}

/// Whether `rowPartWide` and `dotRowFixedWide` take rows of `len` elements.
pub fn wideFits(comptime len: u32) bool {
    return len % (4 * row_lanes) == 0;
}

/// `dotRowFixed` for F32 operands that start on a 16-byte boundary and a
/// length that is a multiple of four: four elements per load, each added to
/// the partial sum of the lane it belongs to, in order. Same bits.
pub inline fn dotRowFixedWide(row: anytype, x: anytype, comptime len: u32) f32 {
    comptime std.debug.assert(len % 4 == 0);
    var parts: [row_lanes]f32 = @splat(0);
    inline for (0..len / 4) |four| {
        const weights = quad(row, four * 4);
        const values = quad(x, four * 4);
        inline for (0..4) |offset| {
            const member = comptime laneOf(four * 4 + offset, len);
            parts[member] = @mulAdd(f32, weights[offset], values[offset], parts[member]);
        }
    }
    return group.sumUnrolled(row_lanes, parts);
}

/// The lane whose share holds element `idx` of a row of `len`.
fn laneOf(comptime idx: u32, comptime len: u32) u32 {
    for (0..row_lanes) |member| {
        if (idx >= member * len / row_lanes and idx < (member + 1) * len / row_lanes) return member;
    }
    unreachable;
}

/// Dot product of `row` and `x`: the butterfly sum of the lanes' parts.
pub inline fn dotRow(comptime Weight: type, row: anytype, x: anytype, len: u32) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPart(Weight, row, x, len, @intCast(member));
    return group.sum(row_lanes, &parts);
}

/// `rowPart` for a length known at comptime that the lanes divide: the share
/// is spelled out, so its loads are issued together instead of one per turn
/// of a loop. Same operations in the same order, hence the same bits.
pub inline fn rowPartFixed(comptime Weight: type, row: anytype, x: anytype, comptime len: u32, member: u32) f32 {
    comptime std.debug.assert(len % row_lanes == 0);
    const share = len / row_lanes;
    var acc: f32 = 0;
    inline for (0..share) |offset| acc = @mulAdd(f32, widen(Weight, row[member * share + offset]), x[member * share + offset], acc);
    return acc;
}

/// `dotRow` for a length known at comptime, with every loop unrolled and the
/// butterfly reduced to the additions that reach lane 0
/// (`group.sumUnrolled`): the same operations in the same order, hence the
/// same bits. For a single device thread that computes a whole short row.
pub inline fn dotRowFixed(comptime Weight: type, row: anytype, x: anytype, comptime len: u32) f32 {
    var parts: [row_lanes]f32 = undefined;
    inline for (0..row_lanes) |member| {
        var acc: f32 = 0;
        inline for (member * len / row_lanes..(member + 1) * len / row_lanes) |idx| acc = @mulAdd(f32, widen(Weight, row[idx]), x[idx], acc);
        parts[member] = acc;
    }
    return group.sumUnrolled(row_lanes, parts);
}

test "dotRowFixed leaves the bits of dotRow" {
    @setEvalBranchQuota(100_000);
    var prng: std.Random.DefaultPrng = .init(7);
    const random = prng.random();
    inline for (.{ 16, 64, 128, 100 }) |len| {
        var row: [len]f32 = undefined;
        var half: [len]f16 = undefined;
        var x: [len]f32 = undefined;
        for (&row, &half, &x) |*weight, *small, *value| {
            weight.* = random.floatNorm(f32);
            small.* = @floatCast(random.floatNorm(f32));
            value.* = random.floatNorm(f32) * 100;
        }
        const row_ptr: [*]const f32 = &row;
        const half_ptr: [*]const f16 = &half;
        const x_ptr: [*]const f32 = &x;
        try std.testing.expectEqual(@as(u32, @bitCast(dotRow(f32, row_ptr, x_ptr, len))), @as(u32, @bitCast(dotRowFixed(f32, row_ptr, x_ptr, len))));
        try std.testing.expectEqual(@as(u32, @bitCast(dotRow(f16, half_ptr, x_ptr, len))), @as(u32, @bitCast(dotRowFixed(f16, half_ptr, x_ptr, len))));
        if (len % row_lanes == 0) {
            for (0..row_lanes) |member| {
                const lane: u32 = @intCast(member);
                try std.testing.expectEqual(@as(u32, @bitCast(rowPart(f16, half_ptr, x_ptr, len, lane))), @as(u32, @bitCast(rowPartFixed(f16, half_ptr, x_ptr, len, lane))));
            }
        }
    }
}

test "the wide row products leave the bits of the narrow ones" {
    @setEvalBranchQuota(100_000);
    var prng: std.Random.DefaultPrng = .init(13);
    const random = prng.random();
    inline for (.{ 128, 256, 2304 }) |len| {
        var row: [len]f32 align(16) = undefined;
        var x: [len]f32 align(16) = undefined;
        for (&row, &x) |*weight, *value| {
            weight.* = random.floatNorm(f32);
            value.* = random.floatNorm(f32) * 100;
        }
        const row_ptr: [*]align(16) const f32 = &row;
        const x_ptr: [*]align(16) const f32 = &x;
        for (0..row_lanes) |member| {
            const lane: u32 = @intCast(member);
            try std.testing.expectEqual(@as(u32, @bitCast(rowPart(f32, row_ptr, x_ptr, len, lane))), @as(u32, @bitCast(rowPartWide(row_ptr, x_ptr, len, lane))));
        }
    }
    inline for (.{ 16, 64, 128, 100 }) |len| {
        var row: [len]f32 align(16) = undefined;
        var x: [len]f32 align(16) = undefined;
        for (&row, &x) |*weight, *value| {
            weight.* = random.floatNorm(f32);
            value.* = random.floatNorm(f32) * 100;
        }
        const row_ptr: [*]align(16) const f32 = &row;
        const x_ptr: [*]align(16) const f32 = &x;
        try std.testing.expectEqual(@as(u32, @bitCast(dotRow(f32, row_ptr, x_ptr, len))), @as(u32, @bitCast(dotRowFixedWide(row_ptr, x_ptr, len))));
    }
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
