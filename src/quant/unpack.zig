//! File layout to device layout, one row at a time.
//!
//! When the weights arena is filled, each row of a tensor is converted from
//! its GGUF layout to the device layout of its format
//! (`quant.Format.deviceLayout`). For the formats without a kernel of their
//! own, the conversion keeps the file's integer weights and the exact float
//! scales ggml multiplies them by, so that `value` recomputes every weight
//! bit for bit as ggml's `to_float` does. The tests check this on the
//! fixtures of `testdata/`.
//!
//! Shared by host and device code.

const std = @import("std");
const quant = @import("root.zig");
const q8_0 = @import("q8_0.zig");
const q5_0 = @import("q5_0.zig");
const iq4 = @import("iq4.zig");
const q6_k = @import("q6_k.zig");
const k_quants = @import("k_quants.zig");

/// Converts one row of `format` from its file layout to its device layout.
/// `file_row` is `format.bytesFor(n)` bytes and `device_row`
/// `format.deviceBytes(n, 1)` bytes for a row of `n` elements.
pub fn rowToDevice(format: quant.Format, file_row: []const u8, device_row: []u8) void {
    const geom = format.geometry();
    std.debug.assert(file_row.len % geom.block_bytes == 0);
    const elems = file_row.len / geom.block_bytes * geom.block_elems;
    std.debug.assert(device_row.len == format.deviceBytes(elems, 1));
    switch (format) {
        .f32, .f16, .bf16, .nvfp4 => @memcpy(device_row, file_row),
        .q8_0 => q8_0.repackRow(file_row, device_row),
        .q5_0 => q5_0.unpackRow(file_row, device_row),
        .iq4_nl => iq4.unpackRowNl(file_row, device_row),
        .iq4_xs => iq4.unpackRowXs(file_row, device_row),
        .q6_k => q6_k.unpackRow(file_row, device_row),
        .q4_k => k_quants.unpackRowQ4(file_row, device_row),
        .q5_k => k_quants.unpackRowQ5(file_row, device_row),
    }
}

fn readF32(bytes: []const u8, offset: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[offset..][0..4], .little));
}

/// Value of element `index` of a row of `row_elems` elements in device
/// layout `layout`: the definition every kernel reading that layout must
/// reproduce. Each operation is rounded to f32; the affine layout is a
/// multiply then a subtract, never a fused multiply-add. Not for `verbatim`.
pub fn value(layout: quant.DeviceLayout, device_row: []const u8, row_elems: usize, index: usize) f32 {
    std.debug.assert(device_row.len == layout.rowBytes(row_elems) and index < row_elems);
    const weight: f32 = @floatFromInt(@as(i8, @bitCast(device_row[index])));
    switch (layout) {
        .verbatim => unreachable,
        .q8_0_rows => {
            const scale: f16 = @bitCast(std.mem.readInt(u16, device_row[row_elems + index / 32 * 2 ..][0..2], .little));
            return weight * @as(f32, scale);
        },
        .i8s16_rows => return readF32(device_row, row_elems + index / 16 * 4) * weight,
        .i8s32_rows => return readF32(device_row, row_elems + index / 32 * 4) * weight,
        .i8a32_rows => {
            const scale = readF32(device_row, row_elems + index / 32 * 4);
            const minimum = readF32(device_row, row_elems + row_elems / 32 * 4 + index / 32 * 4);
            return scale * weight - minimum;
        },
    }
}

/// Converts every row of a fixture and checks every value against ggml's,
/// bit for bit (so -0.0 and +0.0 differ), and the device row sizes.
fn expectFixture(format: quant.Format, raw: []const u8, expected: []const u8) !void {
    const rows = 3;
    const row_bytes = raw.len / rows;
    const row_elems = expected.len / 4 / rows;
    try std.testing.expectEqual(raw.len, row_bytes * rows);
    try std.testing.expectEqual(@as(u64, row_bytes), format.bytesFor(row_elems));
    const device_bytes = format.deviceBytes(row_elems, 1);
    const device = try std.testing.allocator.alloc(u8, device_bytes);
    defer std.testing.allocator.free(device);
    const layout = format.deviceLayout();
    try std.testing.expectEqual(@as(u64, layout.rowBytes(row_elems)), device_bytes);
    for (0..rows) |row| {
        @memset(device, 0xaa);
        rowToDevice(format, raw[row * row_bytes ..][0..row_bytes], device);
        if (layout == .i8a32_rows) {
            for (device[0..row_elems]) |byte| try std.testing.expect(@as(i8, @bitCast(byte)) >= 0);
        }
        for (0..row_elems) |index| {
            const want = std.mem.readInt(u32, expected[(row * row_elems + index) * 4 ..][0..4], .little);
            const got: u32 = @bitCast(value(layout, device, row_elems, index));
            if (want != got) {
                std.debug.print("{t} row {d} element {d}: want 0x{x:0>8}, got 0x{x:0>8}\n", .{ format, row, index, want, got });
                return error.TestExpectedEqual;
            }
        }
    }
}

test "q8_0 rows reproduce ggml" {
    try expectFixture(.q8_0, @embedFile("testdata/q8_0.raw"), @embedFile("testdata/q8_0.f32"));
}

test "q5_0 rows reproduce ggml" {
    try expectFixture(.q5_0, @embedFile("testdata/q5_0.raw"), @embedFile("testdata/q5_0.f32"));
}

test "iq4_nl rows reproduce ggml" {
    try expectFixture(.iq4_nl, @embedFile("testdata/iq4_nl.raw"), @embedFile("testdata/iq4_nl.f32"));
}

test "iq4_xs rows reproduce ggml" {
    try expectFixture(.iq4_xs, @embedFile("testdata/iq4_xs.raw"), @embedFile("testdata/iq4_xs.f32"));
}

test "q6_k rows reproduce ggml" {
    try expectFixture(.q6_k, @embedFile("testdata/q6_k.raw"), @embedFile("testdata/q6_k.f32"));
}

test "q4_k rows reproduce ggml" {
    try expectFixture(.q4_k, @embedFile("testdata/q4_k.raw"), @embedFile("testdata/q4_k.f32"));
}

test "q5_k rows reproduce ggml" {
    try expectFixture(.q5_k, @embedFile("testdata/q5_k.raw"), @embedFile("testdata/q5_k.f32"));
}

test "verbatim formats copy the file bytes" {
    const raw = @embedFile("testdata/nvfp4.raw");
    const row = raw[0 .. raw.len / 3];
    const device = try std.testing.allocator.alloc(u8, row.len);
    defer std.testing.allocator.free(device);
    rowToDevice(.nvfp4, row, device);
    try std.testing.expectEqualSlices(u8, row, device);
}
