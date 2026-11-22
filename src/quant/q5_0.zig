//! Q5_0: 5-bit weights with one F16 scale per 32 elements.
//!
//! In the file (ggml `block_q5_0`, `ggml/src/ggml-common.h`, 22 bytes):
//!
//!   bytes 0 .. 2    d, F16 scale
//!   bytes 2 .. 6    qh, the fifth bit of each weight; bit `e` of this
//!                   little-endian u32 belongs to element `e`
//!   bytes 6 .. 22   qs, nibbles: byte `j` holds element `j` in its low
//!                   nibble and element `j + 16` in its high nibble
//!
//! A weight is the 5-bit code minus 16, in -16 .. 15, and its value is
//! `weight * d` in float (`dequantize_row_q5_0`, `ggml/src/ggml-quants.c`,
//! llama.cpp 690b87d88). The weights fit in i8 and the scale is already F16,
//! so on the device a row takes the Q8_0 layout (`quant.DeviceLayout.q8_0_rows`)
//! without loss: same integers, same scale, same product.
//!
//! Shared by host and device code.

const std = @import("std");

/// Elements per block.
pub const block_elems = 32;
/// Bytes per block in the file.
pub const block_bytes = 22;

/// Signed weights of one block, in element order; returns the F16 scale.
fn decodeBlock(bytes: *const [block_bytes]u8, weights: *[block_elems]i8) f16 {
    const high = std.mem.readInt(u32, bytes[2..6], .little);
    for (bytes[6..22], 0..) |pair, pos| {
        // ggml: `((qh >> j) << 4) & 0x10` and `(qh >> (j + 12)) & 0x10`,
        // i.e. bits `j` and `j + 16` of qh.
        const low_code: u8 = (pair & 0x0f) | @as(u8, @intCast((high >> @intCast(pos)) & 1)) << 4;
        const high_code: u8 = (pair >> 4) | @as(u8, @intCast((high >> @intCast(pos + 16)) & 1)) << 4;
        weights[pos] = @as(i8, @intCast(low_code)) - 16;
        weights[pos + 16] = @as(i8, @intCast(high_code)) - 16;
    }
    return @bitCast(std.mem.readInt(u16, bytes[0..2], .little));
}

/// Decodes whole blocks in file layout to floats, exactly as ggml does
/// (`dequantize_row_q5_0`: `x0 * d`, the integer converted to float).
pub fn dequantize(src: []const u8, out: []f32) void {
    std.debug.assert(src.len % block_bytes == 0);
    std.debug.assert(out.len == src.len / block_bytes * block_elems);
    for (0..src.len / block_bytes) |block| {
        var weights: [block_elems]i8 = undefined;
        const scale: f32 = decodeBlock(src[block * block_bytes ..][0..block_bytes], &weights);
        for (weights, out[block * block_elems ..][0..block_elems]) |weight, *value| {
            value.* = @as(f32, @floatFromInt(weight)) * scale;
        }
    }
}

/// Converts one row from the file layout to the `q8_0_rows` device layout:
/// the row's weights as i8, then one F16 scale (the file's bits) per block.
pub fn unpackRow(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len % block_bytes == 0);
    const blocks = file_row.len / block_bytes;
    const elems = blocks * block_elems;
    std.debug.assert(device_row.len == elems + blocks * 2);
    for (0..blocks) |block| {
        const bytes = file_row[block * block_bytes ..][0..block_bytes];
        const scale = decodeBlock(bytes, @ptrCast(device_row[block * block_elems ..][0..block_elems]));
        std.mem.writeInt(u16, device_row[elems + 2 * block ..][0..2], @bitCast(scale), .little);
    }
}

test "dequantize matches ggml on real rows" {
    const raw = @embedFile("testdata/q5_0.raw");
    const expected = @embedFile("testdata/q5_0.f32");
    const decoded = try std.testing.allocator.alloc(f32, raw.len / block_bytes * block_elems);
    defer std.testing.allocator.free(decoded);
    dequantize(raw, decoded);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(decoded));
}
