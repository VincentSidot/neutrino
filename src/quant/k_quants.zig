//! Q4_K and Q5_K: affine 4- and 5-bit weights, 8 sub-blocks of 32 with a
//! 6-bit scale and a 6-bit minimum each, and two F16 super-block factors per
//! 256 elements.
//!
//! Q4_K (ggml `block_q4_K`, `ggml/src/ggml-common.h`, 144 bytes):
//!
//!   bytes  0 ..   2   d, F16 factor of the scales
//!   bytes  2 ..   4   dmin, F16 factor of the minima
//!   bytes  4 ..  16   scales: 8 scales and 8 minima of 6 bits, packed as
//!                     ggml's `get_scale_min_k4` reads them
//!   bytes 16 .. 144   qs, nibbles
//!
//! Q5_K (ggml `block_q5_K`, 176 bytes) is the same with 32 more bytes,
//! qh, between the scales and the nibbles (bytes 16 .. 48; nibbles 48 .. 176):
//! bit `s` of qh byte `l` is the fifth bit of element `l` of sub-block `s`.
//!
//! Sub-blocks go in pairs: pair `p` (0 .. 3) reads nibble bytes `32 p ..
//! 32 p + 31`, sub-block `2 p` from their low nibbles and `2 p + 1` from their
//! high nibbles. The weights are unsigned: 0 .. 15 (Q4_K), 0 .. 31 (Q5_K).
//!
//! value = `d1 * q - m1` with `d1 = d * sc` and `m1 = dmin * m`, each product
//! rounded to float, then a separate multiply and subtract (no fused
//! multiply-add) (`dequantize_row_q4_K`, `dequantize_row_q5_K`,
//! `ggml/src/ggml-quants.c`, llama.cpp 690b87d88). On the device: the
//! `i8a32_rows` layout, the weights as (non-negative) i8, `d1` as the F32
//! scale and `m1` as the F32 minimum of each sub-block, so that
//! `scale * weight - minimum` is ggml's value bit for bit.
//!
//! Shared by host and device code.

const std = @import("std");

/// Elements per block (both formats).
pub const block_elems = 256;
/// Bytes per Q4_K block in the file.
pub const q4_block_bytes = 144;
/// Bytes per Q5_K block in the file.
pub const q5_block_bytes = 176;
/// Elements one scale and minimum cover.
pub const sub_elems = 32;
const subs_per_block = block_elems / sub_elems;

/// The two formats of this file.
const Kind = enum { q4_k, q5_k };

fn blockBytes(comptime kind: Kind) usize {
    return switch (kind) {
        .q4_k => q4_block_bytes,
        .q5_k => q5_block_bytes,
    };
}

/// 6-bit scale and minimum of sub-block `sub`, as ggml's `get_scale_min_k4`.
fn scaleMin(packed_scales: *const [12]u8, sub: usize) struct { scale: u8, min: u8 } {
    if (sub < 4) return .{ .scale = packed_scales[sub] & 63, .min = packed_scales[sub + 4] & 63 };
    return .{
        .scale = (packed_scales[sub + 4] & 0x0f) | (packed_scales[sub - 4] >> 6) << 4,
        .min = (packed_scales[sub + 4] >> 4) | (packed_scales[sub] >> 6) << 4,
    };
}

/// Sub-block factors as ggml computes them: `d1 = d * sc`, `m1 = dmin * m`,
/// the 6-bit integers converted to float, each product rounded once.
fn subFactors(bytes: []const u8, sub: usize) struct { scale: f32, min: f32 } {
    const delta: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bytes[0..2], .little)));
    const delta_min: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bytes[2..4], .little)));
    const codes = scaleMin(bytes[4..16], sub);
    return .{
        .scale = delta * @as(f32, @floatFromInt(codes.scale)),
        .min = delta_min * @as(f32, @floatFromInt(codes.min)),
    };
}

/// Unsigned weights of one block, in element order.
fn decodeWeights(comptime kind: Kind, bytes: *const [blockBytes(kind)]u8, weights: *[block_elems]u8) void {
    const nibbles = bytes[blockBytes(kind) - 128 ..][0..128];
    for (0..subs_per_block) |sub| {
        const pair = nibbles[32 * (sub / 2) ..][0..32];
        for (pair, 0..) |byte, pos| {
            var code = if (sub % 2 == 0) byte & 0x0f else byte >> 4;
            if (kind == .q5_k) code |= ((bytes[16 + pos] >> @intCast(sub)) & 1) << 4;
            weights[sub * sub_elems + pos] = code;
        }
    }
}

fn dequantizeKind(comptime kind: Kind, src: []const u8, out: []f32) void {
    const size = comptime blockBytes(kind);
    std.debug.assert(src.len % size == 0);
    std.debug.assert(out.len == src.len / size * block_elems);
    for (0..src.len / size) |block| {
        const bytes = src[block * size ..][0..size];
        var weights: [block_elems]u8 = undefined;
        decodeWeights(kind, bytes, &weights);
        for (0..subs_per_block) |sub| {
            const factors = subFactors(bytes, sub);
            const dst = out[block * block_elems + sub * sub_elems ..][0..sub_elems];
            for (weights[sub * sub_elems ..][0..sub_elems], dst) |weight, *value| {
                // Strict float mode: a multiply then a subtract, as ggml.
                value.* = factors.scale * @as(f32, @floatFromInt(weight)) - factors.min;
            }
        }
    }
}

fn unpackRowKind(comptime kind: Kind, file_row: []const u8, device_row: []u8) void {
    const size = comptime blockBytes(kind);
    std.debug.assert(file_row.len % size == 0);
    const blocks = file_row.len / size;
    const elems = blocks * block_elems;
    const subs = elems / sub_elems;
    std.debug.assert(device_row.len == elems + subs * 8);
    for (0..blocks) |block| {
        const bytes = file_row[block * size ..][0..size];
        // Weights are at most 31: as i8 they are the same bytes.
        decodeWeights(kind, bytes, device_row[block * block_elems ..][0..block_elems]);
        for (0..subs_per_block) |sub| {
            const index = block * subs_per_block + sub;
            const factors = subFactors(bytes, sub);
            std.mem.writeInt(u32, device_row[elems + 4 * index ..][0..4], @bitCast(factors.scale), .little);
            std.mem.writeInt(u32, device_row[elems + 4 * subs + 4 * index ..][0..4], @bitCast(factors.min), .little);
        }
    }
}

/// Decodes whole Q4_K blocks in file layout to floats, exactly as ggml does
/// (`dequantize_row_q4_K`: `d1 * q - m1`).
pub fn dequantizeQ4(src: []const u8, out: []f32) void {
    dequantizeKind(.q4_k, src, out);
}

/// Decodes whole Q5_K blocks in file layout to floats, exactly as ggml does
/// (`dequantize_row_q5_K`: `d1 * q - m1`).
pub fn dequantizeQ5(src: []const u8, out: []f32) void {
    dequantizeKind(.q5_k, src, out);
}

/// Converts one Q4_K row from the file layout to the `i8a32_rows` device
/// layout: weights 0 .. 15, then the F32 scales `d1`, then the F32 minima
/// `m1`, one each per 32 elements.
pub fn unpackRowQ4(file_row: []const u8, device_row: []u8) void {
    unpackRowKind(.q4_k, file_row, device_row);
}

/// Converts one Q5_K row from the file layout to the `i8a32_rows` device
/// layout: weights 0 .. 31, then the F32 scales `d1`, then the F32 minima
/// `m1`, one each per 32 elements.
pub fn unpackRowQ5(file_row: []const u8, device_row: []u8) void {
    unpackRowKind(.q5_k, file_row, device_row);
}

test "Q4_K dequantize matches ggml on real rows" {
    const raw = @embedFile("testdata/q4_k.raw");
    const expected = @embedFile("testdata/q4_k.f32");
    const decoded = try std.testing.allocator.alloc(f32, raw.len / q4_block_bytes * block_elems);
    defer std.testing.allocator.free(decoded);
    dequantizeQ4(raw, decoded);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(decoded));
}

test "Q5_K dequantize matches ggml on real rows" {
    const raw = @embedFile("testdata/q5_k.raw");
    const expected = @embedFile("testdata/q5_k.f32");
    const decoded = try std.testing.allocator.alloc(f32, raw.len / q5_block_bytes * block_elems);
    defer std.testing.allocator.free(decoded);
    dequantizeQ5(raw, decoded);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(decoded));
}
