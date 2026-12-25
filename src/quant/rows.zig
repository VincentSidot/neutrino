//! Row dot products on the 8-bit device layouts (`DeviceLayout` other than
//! `verbatim`): rows of signed 8-bit weights followed by their scales, and for
//! the affine layout by their minima.
//!
//! Same contract as every row product: a row is shared by `row_lanes` lanes,
//! each taking a contiguous share of the 16-element sub-blocks; a sub-block is
//! an exact integer sum (`act.subSum`) converted to float, multiplied by the
//! product of the weights' scale and the operand's, and accumulated with a
//! fused multiply-add; the partial sums are added in butterfly order.
//!
//! For the affine layout, value = scale * weight - minimum, so a sub-block
//! also contributes minus its minimum times the sum of the operand's
//! elements, which `act.quantizeSub` provides as an exact integer.
//!
//! Shared by host and device code.

const std = @import("std");
const act = @import("act.zig");
const group = @import("group.zig");
const iq4 = @import("iq4.zig");
const k_quants = @import("k_quants.zig");
const q6_k = @import("q6_k.zig");
const g8i8 = @import("g8i8.zig");
const quant = @import("root.zig");

/// Lanes that share one row.
pub const row_lanes = 32;
/// Order in which the operand of a product on these layouts is quantised.
pub const act_order: act.Order = .natural;

/// The address space of a pointer type, carried along so that device loads
/// stay `LDG`.
fn spaceOf(comptime Pointer: type) std.lang.AddressSpace {
    return @typeInfo(Pointer).pointer.attrs.@"addrspace" orelse .generic;
}

inline fn view(comptime T: type, ptr: anytype) [*]addrspace(spaceOf(@TypeOf(ptr))) const T {
    return @ptrCast(@alignCast(ptr));
}

/// What lane `member` contributes to the dot product of one row.
///
/// `row` points at the row's bytes in `layout`, `elems` is its length.
/// `acts`, `act_scales` and `act_sums` are the operand as written by
/// `act.quantizeSub` in `act_order`: 8 words, one scale and one integer sum
/// per sub-block.
pub inline fn rowPart(comptime layout: quant.DeviceLayout, row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype, member: u32) f32 {
    const sub_blocks = elems / act.sub_elems;
    const per_scale = comptime layout.scalePeriod() / act.sub_elems;
    const scales_at = elems;
    const first = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    // The sub-blocks of the largest share. Every lane loads that many, the
    // last of the row again where its share is shorter, and all of them
    // before it computes anything: a device thread waits for the loads it
    // has issued together, not for each in turn, and the row comes from
    // DRAM. Interleaved with the sums they were seven waits per four
    // sub-blocks (SASS, architecture.md section 21).
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    // Chunk very wide rows (`elems > 4096`, e.g. 8192) into 4-sub-block load
    // waves; rows up to 4096 (`most <= 8`) keep one wave to hide DRAM latency.
    const wave = comptime if (most <= 8) most else 4;
    var acc: f32 = 0;
    comptime var base_turn: u32 = 0;
    inline while (base_turn < most) : (base_turn += wave) {
        const count = comptime @min(wave, most - base_turn);
        var weights: [count][4]u32 = undefined;
        var weight_scales: [count]f32 = undefined;
        inline for (0..count) |step| {
            const turn = base_turn + step;
            const sub: u32 = @min(first + turn, sub_blocks - 1);
            weights[step] = subWeights(layout, row, elems, sub);
            weight_scales[step] = switch (layout) {
                .q8_0_rows => view(f16, row + scales_at)[sub / per_scale],
                .i8s16_rows, .i8s32_rows, .i8a32_rows => view(f32, row + scales_at)[sub / per_scale],
                .verbatim, .repacked => unreachable,
            };
        }
        inline for (0..count) |step| {
            const turn = base_turn + step;
            const sub = first + turn;
            if ((comptime sub_blocks >= row_lanes and turn == 0) or sub < end) {
                acc = @mulAdd(f32, @floatFromInt(act.subSum(weights[step], acts + sub * act.words)), weight_scales[step] * act_scales[sub], acc);
                if (layout == .i8a32_rows) {
                    const minimum = view(f32, row + scales_at + elems / 32 * 4)[sub / per_scale];
                    acc = @mulAdd(f32, @floatFromInt(act_sums[sub]), -(minimum * act_scales[sub]), acc);
                }
            }
        }
    }
    return acc;
}

/// A lane's share of a row once loaded: the weights and the scale of each of
/// its sub-blocks.
pub fn RowShare(comptime elems: u32) type {
    const most = (elems / act.sub_elems + row_lanes - 1) / row_lanes;
    return struct { weights: [most][4]u32, scales: [most]f32 };
}

/// The loads of `rowPart` alone: lane `member` loads its share of the row.
/// `rowUse` on it gives, for each operand, the number `rowPart` gives, so
/// that a share loaded once can meet several operands (the token rows of a
/// step): the weights are what a product reads, and what the bandwidth
/// bounds. `rowPart` is not written as the two, although it computes the
/// same: that changed the order of its instructions (`tools/ptx_same.py`),
/// and its order is the measured one.
pub inline fn rowLoad(comptime layout: quant.DeviceLayout, row: anytype, comptime elems: u32, member: u32) RowShare(elems) {
    const sub_blocks = elems / act.sub_elems;
    const per_scale = comptime layout.scalePeriod() / act.sub_elems;
    const scales_at = elems;
    const first = member * sub_blocks / row_lanes;
    // The sub-blocks of the largest share. Every lane loads that many, the
    // last of the row again where its share is shorter, and all of them
    // before it computes anything: a device thread waits for the loads it
    // has issued together, not for each in turn, and the row comes from
    // DRAM. Interleaved with the sums they were seven waits per four
    // sub-blocks (SASS, architecture.md section 21).
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var share: RowShare(elems) = undefined;
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        share.weights[turn] = subWeights(layout, row, elems, sub);
        share.scales[turn] = switch (layout) {
            .q8_0_rows => view(f16, row + scales_at)[sub / per_scale],
            .i8s16_rows, .i8s32_rows, .i8a32_rows => view(f32, row + scales_at)[sub / per_scale],
            .verbatim, .repacked => unreachable,
        };
    }
    return share;
}

/// What lane `member` contributes to the dot product of the row it loaded
/// `share` of with one operand: `rowPart`'s sums, in its order.
pub inline fn rowUse(comptime layout: quant.DeviceLayout, row: anytype, comptime elems: u32, share: RowShare(elems), acts: anytype, act_scales: anytype, act_sums: anytype, member: u32) f32 {
    const sub_blocks = elems / act.sub_elems;
    const per_scale = comptime layout.scalePeriod() / act.sub_elems;
    const scales_at = elems;
    const first = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var acc: f32 = 0;
    inline for (0..most) |turn| {
        const sub = first + turn;
        if ((comptime sub_blocks >= row_lanes and turn == 0) or sub < end) {
            acc = @mulAdd(f32, @floatFromInt(act.subSum(share.weights[turn], acts + sub * act.words)), share.scales[turn] * act_scales[sub], acc);
            if (layout == .i8a32_rows) {
                const minimum = view(f32, row + scales_at + elems / 32 * 4)[sub / per_scale];
                acc = @mulAdd(f32, @floatFromInt(act_sums[sub]), -(minimum * act_scales[sub]), acc);
            }
        }
    }
    return acc;
}

/// The 16 weights of sub-block `sub` as four words: one 128-bit load where
/// rows start on 16-byte boundaries (tensors do, so it is a matter of the
/// row size), four 32-bit loads otherwise.
inline fn subWeights(comptime layout: quant.DeviceLayout, row: anytype, comptime elems: u32, sub: u32) [4]u32 {
    if (comptime layout.rowBytes(elems) % 16 == 0) {
        const Wide = *align(16) addrspace(spaceOf(@TypeOf(row))) const @Vector(4, u32);
        return @as(Wide, @ptrCast(@alignCast(row + @as(usize, sub) * act.sub_elems))).*;
    }
    const words = view(u32, row);
    return .{ words[4 * sub], words[4 * sub + 1], words[4 * sub + 2], words[4 * sub + 3] };
}

/// Dot product of one row with a quantised operand: the butterfly sum of the
/// lanes' parts. The definition every kernel and the CPU twin reproduce.
pub inline fn dotRow(comptime layout: quant.DeviceLayout, row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPart(layout, row, elems, acts, act_scales, act_sums, @intCast(member));
    return group.sum(row_lanes, &parts);
}

/// Loaded row share for any format that takes a `.natural` 16-bit operand
/// (native compact `iq4_xs`/`q4_k`/`q5_k`/`q6_k`, or the 8-bit `DeviceLayout` rows).
pub fn FormatShare(comptime format: quant.Format, comptime elems: u32) type {
    return switch (format) {
        .iq4_xs => iq4.RowShareXs(elems),
        .g8i8 => g8i8.RowShareG8(elems),
        .q4_k => k_quants.RowShareQ4(elems),
        .q5_k => k_quants.RowShareQ5(elems),
        .q6_k => q6_k.RowShareQ6(elems),
        .q8_0, .q5_0, .iq4_nl => RowShare(elems),
        .f32, .f16, .bf16, .q4_1, .nvfp4 => @compileError("no .natural row kernel for " ++ @tagName(format)),
    };
}

/// Dispatches `rowPart` for any `.natural`-order quantised weight format:
/// native compact kernels for `iq4_xs`, `q4_k`, `q5_k`, and `q6_k`, 8-bit layouts otherwise.
pub inline fn formatRowPart(comptime format: quant.Format, row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype, member: u32) f32 {
    return switch (format) {
        .iq4_xs => iq4.rowPartXs(row, elems, acts, act_scales, member),
        .g8i8 => g8i8.rowPartG8(row, elems, acts, act_scales, member),
        .q4_k => k_quants.rowPartQ4(row, elems, acts, act_scales, act_sums, member),
        .q5_k => k_quants.rowPartQ5(row, elems, acts, act_scales, act_sums, member),
        .q6_k => q6_k.rowPartQ6(row, elems, acts, act_scales, member),
        .q8_0, .q5_0, .iq4_nl => rowPart(comptime format.deviceLayout(), row, elems, acts, act_scales, act_sums, member),
        .f32, .f16, .bf16, .q4_1, .nvfp4 => @compileError("no row kernel for " ++ @tagName(format)),
    };
}

/// Dispatches `rowLoad` for any `.natural`-order quantised weight format.
pub inline fn formatRowLoad(comptime format: quant.Format, row: anytype, comptime elems: u32, member: u32) FormatShare(format, elems) {
    return switch (format) {
        .iq4_xs => iq4.rowLoadXs(row, elems, member),
        .g8i8 => g8i8.rowLoadG8(row, elems, member),
        .q4_k => k_quants.rowLoadQ4(row, elems, member),
        .q5_k => k_quants.rowLoadQ5(row, elems, member),
        .q6_k => q6_k.rowLoadQ6(row, elems, member),
        .q8_0, .q5_0, .iq4_nl => rowLoad(comptime format.deviceLayout(), row, elems, member),
        .f32, .f16, .bf16, .q4_1, .nvfp4 => @compileError("no row kernel for " ++ @tagName(format)),
    };
}

/// Dispatches `rowUse` for any `.natural`-order quantised weight format.
pub inline fn formatRowUse(comptime format: quant.Format, row: anytype, comptime elems: u32, share: FormatShare(format, elems), acts: anytype, act_scales: anytype, act_sums: anytype, member: u32) f32 {
    return switch (format) {
        .iq4_xs => iq4.rowUseXs(elems, share, acts, act_scales, member),
        .g8i8 => g8i8.rowUseG8(elems, share, acts, act_scales, member),
        .q4_k => k_quants.rowUseQ4(elems, share, acts, act_scales, act_sums, member),
        .q5_k => k_quants.rowUseQ5(elems, share, acts, act_scales, act_sums, member),
        .q6_k => q6_k.rowUseQ6(elems, share, acts, act_scales, member),
        .q8_0, .q5_0, .iq4_nl => rowUse(comptime format.deviceLayout(), row, elems, share, acts, act_scales, act_sums, member),
        .f32, .f16, .bf16, .q4_1, .nvfp4 => @compileError("no row kernel for " ++ @tagName(format)),
    };
}

/// Dispatches `dotRow` for any `.natural`-order quantised weight format.
pub inline fn formatDotRow(comptime format: quant.Format, row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype) f32 {
    return switch (format) {
        .iq4_xs => iq4.dotRowXs(row, elems, acts, act_scales),
        .g8i8 => g8i8.dotRowG8(row, elems, acts, act_scales),
        .q4_k => k_quants.dotRowQ4(row, elems, acts, act_scales, act_sums),
        .q5_k => k_quants.dotRowQ5(row, elems, acts, act_scales, act_sums),
        .q6_k => q6_k.dotRowQ6(row, elems, acts, act_scales),
        .q8_0, .q5_0, .iq4_nl => dotRow(comptime format.deviceLayout(), row, elems, acts, act_scales, act_sums),
        .f32, .f16, .bf16, .q4_1, .nvfp4 => @compileError("no row kernel for " ++ @tagName(format)),
    };
}

const testing = std.testing;

/// Builds a random row in `layout`, quantises a random operand, and checks
/// the product against the same product in f64 on the layout's values.
fn expectCloseToExact(comptime layout: quant.DeviceLayout, comptime elems: u32) !void {
    var prng: std.Random.DefaultPrng = .init(@backingInt(layout) + elems);
    const random = prng.random();
    const row_bytes = comptime layout.rowBytes(elems);
    var row: [row_bytes]u8 align(16) = undefined;
    const periods = comptime elems / layout.scalePeriod();

    var values: [elems]f64 = undefined;
    var scales: [periods]f32 = undefined;
    var minima: [periods]f32 = @splat(0);
    for (0..periods) |idx| {
        scales[idx] = 0.001 + random.float(f32) * 0.01;
        if (layout == .i8a32_rows) minima[idx] = random.float(f32) * 0.2;
        if (layout == .q8_0_rows) {
            const half: f16 = @floatCast(scales[idx]);
            scales[idx] = half;
            std.mem.writeInt(u16, row[elems + 2 * idx ..][0..2], @bitCast(half), .little);
        } else {
            std.mem.writeInt(u32, row[elems + 4 * idx ..][0..4], @bitCast(scales[idx]), .little);
            if (layout == .i8a32_rows) std.mem.writeInt(u32, row[elems + 4 * periods + 4 * idx ..][0..4], @bitCast(minima[idx]), .little);
        }
    }
    for (0..elems) |idx| {
        const weight: i8 = if (layout == .i8a32_rows) random.intRangeAtMost(i8, 0, 31) else random.intRangeAtMost(i8, -127, 127);
        row[idx] = @bitCast(weight);
        const period = idx / layout.scalePeriod();
        values[idx] = @as(f64, scales[period]) * @as(f64, @floatFromInt(weight)) - minima[period];
    }

    var x: [elems]f32 = undefined;
    for (&x) |*value| value.* = random.floatNorm(f32);
    const subs = elems / act.sub_elems;
    var acts: [subs * act.words]u32 = undefined;
    var act_scales: [subs]f32 = undefined;
    var act_sums: [subs]i32 = undefined;
    for (0..subs) |sub| act.quantizeSub(act_order, x[sub * 16 ..].ptr, acts[sub * act.words ..].ptr, &act_scales[sub], &act_sums[sub]);

    var exact: f64 = 0;
    var magnitude: f64 = 0;
    for (values, x) |weight, value| {
        exact += weight * value;
        magnitude += @abs(weight * value);
    }
    const row_ptr: [*]align(16) const u8 = &row;
    const acts_ptr: [*]const u32 = &acts;
    const scales_ptr: [*]const f32 = &act_scales;
    const sums_ptr: [*]const i32 = &act_sums;
    const got = dotRow(layout, row_ptr, elems, acts_ptr, scales_ptr, sums_ptr);
    const tol: f64 = if (act.bits == 8) 2e-2 else 1e-4;
    try testing.expect(@abs(got - exact) < tol * magnitude);
    try testing.expect(magnitude > 0);
}

test "row products are within the 16-bit quantisation error of the exact ones" {
    inline for (.{ quant.DeviceLayout.q8_0_rows, .i8s16_rows, .i8s32_rows, .i8a32_rows }) |layout| {
        try expectCloseToExact(layout, 2304);
        try expectCloseToExact(layout, 1152);
    }
}
