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
//! `repackRow` and `unpackRow` are exact inverses. Products on this layout
//! are in `rows.zig`.
//!
//! Shared by host and device code.

const std = @import("std");

/// Elements per block.
pub const block_elems = 32;
/// Bytes per block, in the file and on average on the device.
pub const block_bytes = 34;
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
