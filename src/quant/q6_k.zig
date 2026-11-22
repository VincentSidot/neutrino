//! Q6_K: 6-bit weights, 16 sub-blocks of 16 with an 8-bit scale each, and one
//! F16 super-block scale per 256 elements.
//!
//! In the file (ggml `block_q6_K`, `ggml/src/ggml-common.h`, 210 bytes):
//!
//!   bytes   0 .. 128   ql, low 4 bits of the codes
//!   bytes 128 .. 192   qh, high 2 bits of the codes
//!   bytes 192 .. 208   scales, i8, one per 16 elements
//!   bytes 208 .. 210   d, F16
//!
//! The block is two halves of 128 elements; half `h` uses ql bytes
//! `64 h ..`, qh bytes `32 h ..`. Within a half, element `32 k + l`
//! (k in 0 .. 3, l in 0 .. 31) takes its low nibble from ql byte `l` (k = 0, 2)
//! or `l + 32` (k = 1, 3), low nibble for k < 2 and high nibble otherwise, and
//! its high 2 bits from bits `2 k .. 2 k + 1` of qh byte `l`. The weight is
//! the 6-bit code minus 32, in -32 .. 31. The scale of element `e` of the
//! block is `scales[e / 16]` (ggml indexes it as `8 h + 2 k + l / 16`).
//!
//! value = `d * sc * q`, evaluated left to right in float: the scale product
//! `d * sc` is rounded once, then multiplied by the weight
//! (`dequantize_row_q6_K`, `ggml/src/ggml-quants.c`, llama.cpp 690b87d88).
//! On the device: the `i8s16_rows` layout, the weights as i8 and that rounded
//! product `d * sc` as the F32 scale of each 16 elements, so that
//! `scale * weight` is ggml's value bit for bit.
//!
//! Shared by host and device code.

const std = @import("std");

/// Elements per block.
pub const block_elems = 256;
/// Bytes per block in the file.
pub const block_bytes = 210;
/// Elements one 8-bit scale covers.
pub const sub_elems = 16;

/// Signed weights of one block, in element order.
fn decodeWeights(bytes: *const [block_bytes]u8, weights: *[block_elems]i8) void {
    for (0..2) |half| {
        const low = bytes[64 * half ..][0..64];
        const high = bytes[128 + 32 * half ..][0..32];
        for (0..4) |quarter| {
            for (0..32) |pos| {
                const byte = low[pos + 32 * (quarter % 2)];
                const nibble = if (quarter < 2) byte & 0x0f else byte >> 4;
                const top = (high[pos] >> @intCast(2 * quarter)) & 3;
                weights[128 * half + 32 * quarter + pos] = @as(i8, @intCast(nibble | top << 4)) - 32;
            }
        }
    }
}

/// Scale of sub-block `sub` (0 .. 15): ggml's `d * sc[is]`, the i8 converted
/// to float and the product rounded once.
fn subScale(bytes: *const [block_bytes]u8, sub: usize) f32 {
    const delta: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bytes[208..210], .little)));
    return delta * @as(f32, @floatFromInt(@as(i8, @bitCast(bytes[192 + sub]))));
}

/// Decodes whole blocks in file layout to floats, exactly as ggml does
/// (`dequantize_row_q6_K`: `(d * sc) * q`).
pub fn dequantize(src: []const u8, out: []f32) void {
    std.debug.assert(src.len % block_bytes == 0);
    std.debug.assert(out.len == src.len / block_bytes * block_elems);
    for (0..src.len / block_bytes) |block| {
        const bytes = src[block * block_bytes ..][0..block_bytes];
        var weights: [block_elems]i8 = undefined;
        decodeWeights(bytes, &weights);
        for (weights, out[block * block_elems ..][0..block_elems], 0..) |weight, *value, pos| {
            value.* = subScale(bytes, pos / sub_elems) * @as(f32, @floatFromInt(weight));
        }
    }
}

/// Converts one row from the file layout to the `i8s16_rows` device layout:
/// the weights as i8, then one F32 scale per 16 elements, ggml's `d * sc`.
pub fn unpackRow(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len % block_bytes == 0);
    const blocks = file_row.len / block_bytes;
    const elems = blocks * block_elems;
    std.debug.assert(device_row.len == elems + elems / sub_elems * 4);
    const subs_per_block = block_elems / sub_elems;
    for (0..blocks) |block| {
        const bytes = file_row[block * block_bytes ..][0..block_bytes];
        decodeWeights(bytes, @ptrCast(device_row[block * block_elems ..][0..block_elems]));
        for (0..subs_per_block) |sub| {
            const index = block * subs_per_block + sub;
            std.mem.writeInt(u32, device_row[elems + 4 * index ..][0..4], @bitCast(subScale(bytes, sub)), .little);
        }
    }
}

test "dequantize matches ggml on real rows" {
    const raw = @embedFile("testdata/q6_k.raw");
    const expected = @embedFile("testdata/q6_k.f32");
    const decoded = try std.testing.allocator.alloc(f32, raw.len / block_bytes * block_elems);
    defer std.testing.allocator.free(decoded);
    dequantize(raw, decoded);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(decoded));
}
