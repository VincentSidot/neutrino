//! IQ4_NL and IQ4_XS: 4-bit indices into a fixed non-linear codebook.
//!
//! Both formats store, per element, a nibble that indexes `codebook`
//! (ggml `kvalues_iq4nl`, `ggml/src/ggml-common.h`, llama.cpp 690b87d88).
//! Within a run of 32 elements, byte `j` of the 16 index bytes holds element
//! `j` in its low nibble and element `j + 16` in its high nibble.
//!
//! IQ4_NL (ggml `block_iq4_nl`, 18 bytes, 32 elements):
//!
//!   bytes 0 .. 2    d, F16 scale
//!   bytes 2 .. 18   indices
//!
//! value = `d * codebook[index]` in float (`dequantize_row_iq4_nl`,
//! `ggml/src/ggml-quants.c`). On the device: the `q8_0_rows` layout, the
//! codebook entries as i8 weights and `d` as the F16 scale, without loss.
//!
//! IQ4_XS (ggml `block_iq4_xs`, 136 bytes, 256 elements in 8 runs of 32):
//!
//!   bytes 0 .. 2      d, F16 super-block scale
//!   bytes 2 .. 4      scales_h, little-endian u16: bits `2 r .. 2 r + 1` are
//!                     the high 2 bits of run `r`'s scale
//!   bytes 4 .. 8      scales_l: byte `r / 2`, nibble `r % 2` (low first), is
//!                     the low 4 bits of run `r`'s scale
//!   bytes 8 .. 136    indices, 16 bytes per run
//!
//! The 6-bit scale `ls` gives the run scale `dl = d * (ls - 32)`, a float
//! product rounded once, and value = `dl * codebook[index]`
//! (`dequantize_row_iq4_xs`). On the device: the `i8s32_rows` layout, the
//! codebook entries as i8 weights and `dl`, exactly as ggml computes it, as
//! the F32 scale of the run.
//!
//! Shared by host and device code.

const std = @import("std");

/// ggml `kvalues_iq4nl`. Entries span -127 .. 113, so they fit in i8.
pub const codebook = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

/// Elements per IQ4_NL block.
pub const nl_block_elems = 32;
/// Bytes per IQ4_NL block in the file.
pub const nl_block_bytes = 18;
/// Elements per IQ4_XS block.
pub const xs_block_elems = 256;
/// Bytes per IQ4_XS block in the file.
pub const xs_block_bytes = 136;
/// Elements one IQ4_XS run scale covers.
pub const xs_run_elems = 32;

/// Codebook entries of a run of 32 elements from its 16 index bytes.
fn decodeRun(indices: *const [16]u8, weights: *[32]i8) void {
    for (indices, 0..) |pair, pos| {
        weights[pos] = codebook[pair & 0x0f];
        weights[pos + 16] = codebook[pair >> 4];
    }
}

/// 6-bit scale of run `run` (0 .. 7) of an IQ4_XS block, as ggml assembles
/// it: `((scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((scales_h >> 2*ib) & 3) << 4)`.
fn xsRunScale(bytes: *const [xs_block_bytes]u8, run: usize) i32 {
    const scales_h = std.mem.readInt(u16, bytes[2..4], .little);
    const low = (bytes[4 + run / 2] >> @intCast(4 * (run % 2))) & 0x0f;
    const high = (scales_h >> @intCast(2 * run)) & 3;
    return @as(i32, low) | @as(i32, high) << 4;
}

/// Scale of run `run` of an IQ4_XS block: ggml's `dl = d * (ls - 32)`, the
/// integer converted to float and the product rounded once.
fn xsRunFactor(bytes: *const [xs_block_bytes]u8, run: usize) f32 {
    const delta: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bytes[0..2], .little)));
    return delta * @as(f32, @floatFromInt(xsRunScale(bytes, run) - 32));
}

/// Decodes whole IQ4_NL blocks in file layout to floats, exactly as ggml
/// does (`dequantize_row_iq4_nl`: `d * kvalues_iq4nl[index]`).
pub fn dequantizeNl(src: []const u8, out: []f32) void {
    std.debug.assert(src.len % nl_block_bytes == 0);
    std.debug.assert(out.len == src.len / nl_block_bytes * nl_block_elems);
    for (0..src.len / nl_block_bytes) |block| {
        const bytes = src[block * nl_block_bytes ..][0..nl_block_bytes];
        const delta: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bytes[0..2], .little)));
        var weights: [nl_block_elems]i8 = undefined;
        decodeRun(bytes[2..18], &weights);
        for (weights, out[block * nl_block_elems ..][0..nl_block_elems]) |weight, *value| {
            value.* = delta * @as(f32, @floatFromInt(weight));
        }
    }
}

/// Converts one IQ4_NL row from the file layout to the `q8_0_rows` device
/// layout: codebook entries as i8, then one F16 scale (the file's bits) per
/// block.
pub fn unpackRowNl(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len % nl_block_bytes == 0);
    const blocks = file_row.len / nl_block_bytes;
    const elems = blocks * nl_block_elems;
    std.debug.assert(device_row.len == elems + blocks * 2);
    for (0..blocks) |block| {
        const bytes = file_row[block * nl_block_bytes ..][0..nl_block_bytes];
        decodeRun(bytes[2..18], @ptrCast(device_row[block * nl_block_elems ..][0..nl_block_elems]));
        @memcpy(device_row[elems + 2 * block ..][0..2], bytes[0..2]);
    }
}

/// Decodes whole IQ4_XS blocks in file layout to floats, exactly as ggml
/// does (`dequantize_row_iq4_xs`: `dl * kvalues_iq4nl[index]`).
pub fn dequantizeXs(src: []const u8, out: []f32) void {
    std.debug.assert(src.len % xs_block_bytes == 0);
    std.debug.assert(out.len == src.len / xs_block_bytes * xs_block_elems);
    for (0..src.len / xs_block_bytes) |block| {
        const bytes = src[block * xs_block_bytes ..][0..xs_block_bytes];
        for (0..xs_block_elems / xs_run_elems) |run| {
            const factor = xsRunFactor(bytes, run);
            var weights: [xs_run_elems]i8 = undefined;
            decodeRun(bytes[8 + 16 * run ..][0..16], &weights);
            const dst = out[block * xs_block_elems + run * xs_run_elems ..][0..xs_run_elems];
            for (weights, dst) |weight, *value| value.* = factor * @as(f32, @floatFromInt(weight));
        }
    }
}

/// Converts one IQ4_XS row from the file layout to the `i8s32_rows` device
/// layout: codebook entries as i8, then one F32 scale per run of 32, ggml's
/// `dl` bit for bit.
pub fn unpackRowXs(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len % xs_block_bytes == 0);
    const blocks = file_row.len / xs_block_bytes;
    const elems = blocks * xs_block_elems;
    std.debug.assert(device_row.len == elems + elems / xs_run_elems * 4);
    const runs_per_block = xs_block_elems / xs_run_elems;
    for (0..blocks) |block| {
        const bytes = file_row[block * xs_block_bytes ..][0..xs_block_bytes];
        for (0..runs_per_block) |run| {
            const index = block * runs_per_block + run;
            decodeRun(bytes[8 + 16 * run ..][0..16], @ptrCast(device_row[index * xs_run_elems ..][0..xs_run_elems]));
            std.mem.writeInt(u32, device_row[elems + 4 * index ..][0..4], @bitCast(xsRunFactor(bytes, run)), .little);
        }
    }
}

test "IQ4_NL dequantize matches ggml on real rows" {
    const raw = @embedFile("testdata/iq4_nl.raw");
    const expected = @embedFile("testdata/iq4_nl.f32");
    const decoded = try std.testing.allocator.alloc(f32, raw.len / nl_block_bytes * nl_block_elems);
    defer std.testing.allocator.free(decoded);
    dequantizeNl(raw, decoded);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(decoded));
}

test "IQ4_XS dequantize matches ggml on real rows" {
    const raw = @embedFile("testdata/iq4_xs.raw");
    const expected = @embedFile("testdata/iq4_xs.f32");
    const decoded = try std.testing.allocator.alloc(f32, raw.len / xs_block_bytes * xs_block_elems);
    defer std.testing.allocator.free(decoded);
    dequantizeXs(raw, decoded);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(decoded));
}
