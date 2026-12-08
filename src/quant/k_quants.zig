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
const act = @import("act.zig");
const group = @import("group.zig");

/// Lanes that share one row in the canonical Q4_K dot product.
pub const row_lanes = 32;
/// Order in which the operand of a Q4_K product is quantised.
pub const act_order: act.Order = .natural;

fn spaceOf(comptime Pointer: type) std.lang.AddressSpace {
    return @typeInfo(Pointer).pointer.attrs.@"addrspace" orelse .generic;
}

const SubQ4 = struct {
    header: @Vector(4, u32),
    nibbles: @Vector(4, u32),
};

/// Loads one 16-element sub-block and its 16-byte block header from a verbatim
/// Q4_K row (`144` bytes per 256-element block, always 16-byte aligned).
inline fn loadSubQ4(row: anytype, sub: u32) SubQ4 {
    const Wide = *align(16) addrspace(spaceOf(@TypeOf(row))) const @Vector(4, u32);
    const block: usize = sub / 16;
    const sub32: usize = (sub % 16) / 2;
    const pair: usize = sub32 / 2;
    const half: usize = sub & 1;
    const base = row + block * q4_block_bytes;
    return .{
        .header = @as(Wide, @ptrCast(@alignCast(base))).*,
        .nibbles = @as(Wide, @ptrCast(@alignCast(base + 16 + 32 * pair + 16 * half))).*,
    };
}

inline fn unpackSubQ4(raw: SubQ4, sub: u32) struct { weights: [4]u32, scale: f32, min: f32 } {
    const sub32: u32 = (sub % 16) / 2;
    const high_nibble = (sub32 & 1) != 0;
    const shift: u5 = if (high_nibble) 4 else 0;
    var weights: [4]u32 = undefined;
    inline for (0..4) |grp| weights[grp] = (raw.nibbles[grp] >> shift) & 0x0f0f0f0f;

    const hdr0 = raw.header[0];
    const hdr1 = raw.header[1];
    const hdr2 = raw.header[2];
    const hdr3 = raw.header[3];
    const delta: f32 = @as(f16, @bitCast(@as(u16, @truncate(hdr0))));
    const delta_min: f32 = @as(f16, @bitCast(@as(u16, @truncate(hdr0 >> 16))));

    var scale_code: u32 = undefined;
    var min_code: u32 = undefined;
    if (sub32 < 4) {
        const bit: u5 = @intCast(8 * sub32);
        scale_code = (hdr1 >> bit) & 63;
        min_code = (hdr2 >> bit) & 63;
    } else {
        const bit: u5 = @intCast(8 * (sub32 - 4));
        const b_hi = (hdr3 >> bit) & 0xff;
        const b_s = (hdr1 >> bit) & 0xff;
        const b_m = (hdr2 >> bit) & 0xff;
        scale_code = (b_hi & 0x0f) | ((b_s >> 6) << 4);
        min_code = (b_hi >> 4) | ((b_m >> 6) << 4);
    }
    return .{
        .weights = weights,
        .scale = delta * @as(f32, @floatFromInt(scale_code)),
        .min = delta_min * @as(f32, @floatFromInt(min_code)),
    };
}

/// A lane's loaded share of a verbatim Q4_K row, reusable across token rows.
pub fn RowShareQ4(comptime elems: u32) type {
    const most = (elems / act.sub_elems + row_lanes - 1) / row_lanes;
    return struct { weights: [most][4]u32, scales: [most]f32, mins: [most]f32 };
}

/// Loads lane `member`'s share of a verbatim Q4_K row (128-bit loads issued
/// together before unpacking).
pub inline fn rowLoadQ4(row: anytype, comptime elems: u32, member: u32) RowShareQ4(elems) {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var raw: [most]SubQ4 = undefined;
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        raw[turn] = loadSubQ4(row, sub);
    }
    var share: RowShareQ4(elems) = undefined;
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        const decoded = unpackSubQ4(raw[turn], sub);
        share.weights[turn] = decoded.weights;
        share.scales[turn] = decoded.scale;
        share.mins[turn] = decoded.min;
    }
    return share;
}

/// Computes lane `member`'s contribution from an already-loaded Q4_K share.
pub inline fn rowUseQ4(comptime elems: u32, share: RowShareQ4(elems), acts: anytype, act_scales: anytype, act_sums: anytype, member: u32) f32 {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var acc: f32 = 0;
    inline for (0..most) |turn| {
        const sub = first + turn;
        if ((comptime sub_blocks >= row_lanes and turn == 0) or sub < end) {
            acc = @mulAdd(f32, @floatFromInt(act.subSum(share.weights[turn], acts + sub * act.words)), share.scales[turn] * act_scales[sub], acc);
            acc = @mulAdd(f32, @floatFromInt(act_sums[sub]), -(share.mins[turn] * act_scales[sub]), acc);
        }
    }
    return acc;
}

/// What lane `member` contributes to the dot product of one verbatim Q4_K row
/// with a 16-bit quantised operand in `.natural` order.
/// Bit-identical to `rows.rowPart(.i8a32_rows, ...)` at 4.5 bpw instead of 10.
pub inline fn rowPartQ4(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype, member: u32) f32 {
    const share = rowLoadQ4(row, elems, member);
    return rowUseQ4(elems, share, acts, act_scales, act_sums, member);
}

/// Canonical dot product of one verbatim Q4_K row with a 16-bit operand.
pub inline fn dotRowQ4(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPartQ4(row, elems, acts, act_scales, act_sums, @intCast(member));
    return group.sum(row_lanes, &parts);
}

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

test "Q4_K native dotRowQ4 matches unpacked i8a32_rows bit for bit (512 and 2048)" {
    const rows = @import("rows.zig");
    const raw = @embedFile("testdata/q4_k.raw");

    inline for (.{ 512, 2048 }) |elems| {
        const row_bytes = elems / block_elems * q4_block_bytes;
        const row_count = raw.len / row_bytes;
        try std.testing.expect(row_count >= 1);

        var prng: std.Random.DefaultPrng = .init(0x40_4b + elems);
        const random = prng.random();
        var x: [elems]f32 = undefined;
        for (&x) |*v| v.* = random.floatNorm(f32) * 0.5;
        const subs = elems / act.sub_elems;
        var acts: [subs * act.words]u32 = undefined;
        var act_scales: [subs]f32 = undefined;
        var act_sums: [subs]i32 = undefined;
        for (0..subs) |s| act.quantizeSub(.natural, x[s * act.sub_elems ..], acts[s * act.words ..], &act_scales[s], &act_sums[s]);

        var unpacked: [elems + elems / sub_elems * 8]u8 align(16) = undefined;
        var aligned_raw: [row_bytes]u8 align(16) = undefined;
        for (0..@min(row_count, 8)) |r| {
            @memcpy(&aligned_raw, raw[r * row_bytes ..][0..row_bytes]);
            unpackRowQ4(&aligned_raw, &unpacked);
            const unpacked_ptr: [*]const u8 = &unpacked;
            const raw_ptr: [*]const u8 = &aligned_raw;
            const acts_ptr: [*]const u32 = &acts;
            const want = rows.dotRow(.i8a32_rows, unpacked_ptr, elems, acts_ptr, &act_scales, &act_sums);
            const got = dotRowQ4(raw_ptr, elems, acts_ptr, &act_scales, &act_sums);
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
    }
}
