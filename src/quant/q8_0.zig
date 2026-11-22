//! Q8_0: signed 8-bit weights with one F16 scale per 32 elements.
//!
//! In the file (ggml `block_q8_0`, 34 bytes): the F16 scale, then 32 weights.
//! The weights of a block therefore start 2 bytes into it and a row cannot be
//! read as aligned 32-bit words. On the device a row is rearranged, without
//! loss, into
//!
//!   bytes 0 .. n            the n weights, in order
//!   bytes n .. n + n / 16   the n / 32 scales, F16
//!
//! which is the same size (a multiple of 16 bytes for the row lengths in use).
//! `repackRow` and `unpackRow` are exact inverses.
//!
//! Shared by host and device code.

const std = @import("std");
const group = @import("group.zig");
const act = @import("act.zig");

/// Elements per block.
pub const block_elems = 32;
/// Bytes per block, in the file and on average on the device.
pub const block_bytes = 34;
/// Lanes that share one row (see `nvfp4.row_lanes`).
pub const row_lanes = 32;
/// Order in which the operand of a Q8_0 product is quantised.
pub const act_order: act.Order = .natural;

/// Decodes whole blocks in file layout to floats, exactly as ggml does
/// (`dequantize_row_q8_0`: weight times scale, in float).
pub fn dequantize(src: []const u8, out: []f32) void {
    std.debug.assert(src.len % block_bytes == 0);
    std.debug.assert(out.len == src.len / block_bytes * block_elems);
    for (0..src.len / block_bytes) |block| {
        const bytes = src[block * block_bytes ..][0..block_bytes];
        const scale: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bytes[0..2], .little)));
        for (bytes[2..], out[block * block_elems ..][0..block_elems]) |code, *value| {
            value.* = @as(f32, @floatFromInt(@as(i8, @bitCast(code)))) * scale;
        }
    }
}

/// Rearranges one row from the file layout to the device layout.
pub fn repackRow(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len == device_row.len and file_row.len % block_bytes == 0);
    const blocks = file_row.len / block_bytes;
    for (0..blocks) |block| {
        const bytes = file_row[block * block_bytes ..][0..block_bytes];
        @memcpy(device_row[block * block_elems ..][0..block_elems], bytes[2..]);
        @memcpy(device_row[blocks * block_elems + 2 * block ..][0..2], bytes[0..2]);
    }
}

/// Inverse of `repackRow`.
pub fn unpackRow(device_row: []const u8, file_row: []u8) void {
    std.debug.assert(file_row.len == device_row.len and file_row.len % block_bytes == 0);
    const blocks = file_row.len / block_bytes;
    for (0..blocks) |block| {
        const bytes = file_row[block * block_bytes ..][0..block_bytes];
        @memcpy(bytes[2..], device_row[block * block_elems ..][0..block_elems]);
        @memcpy(bytes[0..2], device_row[blocks * block_elems + 2 * block ..][0..2]);
    }
}

/// What lane `member` of `row_lanes` contributes to a row dot product: a
/// contiguous share of the row's 16-element sub-blocks, each an exact integer
/// sum converted to float, multiplied by the product of the block's scale and
/// the operand's, and accumulated in order with a fused multiply-add.
///
/// `words` is the row in device layout as little-endian 32-bit words;
/// `scales` points at its F16 scales (`words` advanced by `elems` bytes).
/// `acts` and `act_scales` are the operand as written by `act.quantizeSub` in
/// `act_order`.
pub inline fn rowPart(words: anytype, scales: anytype, acts: anytype, act_scales: anytype, sub_blocks: u32, member: u32) f32 {
    var acc: f32 = 0;
    var sub = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    while (sub < end) : (sub += 1) {
        const scale = @as(f32, scales[sub / 2]) * act_scales[sub];
        const weights: [4]u32 = .{ words[4 * sub], words[4 * sub + 1], words[4 * sub + 2], words[4 * sub + 3] };
        acc = @mulAdd(f32, @floatFromInt(act.subSum(weights, acts + sub * act.words)), scale, acc);
    }
    return acc;
}

/// Dot product of one Q8_0 row with a quantised operand: the definition every
/// kernel and the CPU twin must reproduce bit for bit. The butterfly sum of
/// the `row_lanes` partial sums of `rowPart`.
pub inline fn dotRow(words: anytype, scales: anytype, acts: anytype, act_scales: anytype, sub_blocks: u32) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPart(words, scales, acts, act_scales, sub_blocks, @intCast(member));
    return group.sum(row_lanes, &parts);
}

test "dequantize matches ggml on real rows" {
    const raw = @embedFile("testdata/q8_0.raw");
    const expected = @embedFile("testdata/q8_0.f32");
    const count = raw.len / block_bytes * block_elems;
    const decoded = try std.testing.allocator.alloc(f32, count);
    defer std.testing.allocator.free(decoded);
    dequantize(raw, decoded);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(decoded));
}

test "repack is lossless and puts weights then scales" {
    const raw = @embedFile("testdata/q8_0.raw");
    const row = raw[0 .. 2304 / block_elems * block_bytes];
    var device: [2448]u8 = undefined;
    var back: [2448]u8 = undefined;
    repackRow(row, &device);
    unpackRow(&device, &back);
    try std.testing.expectEqualSlices(u8, row, &back);
    // Weight 0 of block 1 and the scale of block 1.
    try std.testing.expectEqual(row[block_bytes + 2], device[block_elems]);
    try std.testing.expectEqualSlices(u8, row[block_bytes..][0..2], device[2304 + 2 ..][0..2]);
}

test "dotRow is within the 16-bit quantisation error of the exact product" {
    const raw = @embedFile("testdata/q8_0.raw");
    const elems = 2304;
    const row = raw[0 .. elems / block_elems * block_bytes];
    var device: [elems + elems / 16]u8 align(4) = undefined;
    repackRow(row, &device);

    var prng: std.Random.DefaultPrng = .init(5);
    const random = prng.random();
    var x: [elems]f32 = undefined;
    for (&x) |*value| value.* = random.floatNorm(f32);
    var acts: [elems / 16 * act.words]u32 = undefined;
    var act_scales: [elems / 16]f32 = undefined;
    for (0..elems / 16) |sub| act.quantizeSub(act_order, x[sub * 16 ..].ptr, acts[sub * act.words ..].ptr, &act_scales[sub]);

    var weights: [elems]f32 = undefined;
    dequantize(row, &weights);
    var exact: f64 = 0;
    var magnitude: f64 = 0;
    for (weights, x) |weight, value| {
        exact += @as(f64, weight) * value;
        magnitude += @abs(@as(f64, weight) * value);
    }

    const words: [*]const u32 = @ptrCast(&device);
    const scales: [*]const f16 = @ptrCast(@alignCast(device[elems..].ptr));
    const acts_ptr: [*]const u32 = &acts;
    const scales_ptr: [*]const f32 = &act_scales;
    const got = dotRow(words, scales, acts_ptr, scales_ptr, elems / 16);
    try std.testing.expect(@abs(got - exact) < 1e-4 * magnitude);
    try std.testing.expect(magnitude > 0);
}
