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
    ql: @Vector(2, u32),
};

/// Loads one 16-element sub-block and its 16-byte block header from a repacked
/// SoA Q4_K row (`144 * B` bytes = `0` overhead vs GGUF):
/// - `[0 .. 128*B)`: `ql_sub` (8 bytes per 16-elem sub-block, 8-byte aligned)
/// - `[128*B .. 144*B)`: `headers` (16 bytes per 256-elem block, 16-byte aligned)
inline fn loadSubQ4(row: anytype, comptime elems: u32, sub: u32) SubQ4 {
    const space = comptime spaceOf(@TypeOf(row));
    const Wide16 = *align(16) addrspace(space) const @Vector(4, u32);
    const Wide8 = *align(8) addrspace(space) const @Vector(2, u32);
    const blocks: usize = comptime elems / block_elems;
    const block: usize = sub / 16;
    return .{
        .header = @as(Wide16, @ptrCast(@alignCast(row + 128 * blocks + block * 16))).*,
        .ql = @as(Wide8, @ptrCast(@alignCast(row + @as(usize, sub) * 8))).*,
    };
}

/// Decodes the `(scale, min)` pair for 32-element sub-block `sub32` (`0..7`)
/// from a 16-byte Q4_K / Q5_K super-block header.
pub inline fn decodeHeaderK4(header: @Vector(4, u32), sub32: u32) struct { scale: f32, min: f32 } {
    const hdr0 = header[0];
    const hdr1 = header[1];
    const hdr2 = header[2];
    const hdr3 = header[3];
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
        .scale = delta * @as(f32, @floatFromInt(scale_code)),
        .min = delta_min * @as(f32, @floatFromInt(min_code)),
    };
}

inline fn unpackSubQ4(raw: SubQ4, sub: u32) struct { weights: [4]u32, scale: f32, min: f32 } {
    const sub32: u32 = (sub % 16) / 2;
    const ql0 = raw.ql[0];
    const ql1 = raw.ql[1];
    const weights = [4]u32{
        ql0 & 0x0f0f0f0f,
        ql1 & 0x0f0f0f0f,
        (ql0 >> 4) & 0x0f0f0f0f,
        (ql1 >> 4) & 0x0f0f0f0f,
    };
    const factors = decodeHeaderK4(raw.header, sub32);
    return .{ .weights = weights, .scale = factors.scale, .min = factors.min };
}

/// A lane's loaded share of a repacked Q4_K row, reusable across token rows.
pub fn RowShareQ4(comptime elems: u32) type {
    const most = (elems / act.sub_elems + row_lanes - 1) / row_lanes;
    return struct { weights: [most][4]u32, scales: [most]f32, mins: [most]f32 };
}

/// Loads lane `member`'s share of a repacked Q4_K row.
pub inline fn rowLoadQ4(row: anytype, comptime elems: u32, member: u32) RowShareQ4(elems) {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var raw: [most]SubQ4 = undefined;
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        raw[turn] = loadSubQ4(row, elems, sub);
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

/// Unpacked 16-element Q4_K sub-block ready for `dp4a` against one or more rows.
pub const DecodedSubQ4 = struct {
    weights: [4]u32,
    scale: f32,
    min: f32,
};

/// Unpacks one 16-element Q4_K sub-block from already-loaded repacked `ql` (8 B)
/// and `header` (16 B) once so multi-row kernels reuse it across active tokens.
pub inline fn decodeSubQ4(ql: @Vector(2, u32), header: @Vector(4, u32), sub32: u32) DecodedSubQ4 {
    const factors = decodeHeaderK4(header, sub32);
    return .{
        .weights = .{
            ql[0] & 0x0f0f0f0f,
            ql[1] & 0x0f0f0f0f,
            (ql[0] >> 4) & 0x0f0f0f0f,
            (ql[1] >> 4) & 0x0f0f0f0f,
        },
        .scale = factors.scale,
        .min = factors.min,
    };
}

/// Computes one 16-element Q4_K sub-block dot product from a `DecodedSubQ4`.
pub inline fn dotDecodedSubQ4(decoded: DecodedSubQ4, act_words: anytype, act_s: f32, act_n: i32) f32 {
    var acc: f32 = @as(f32, @floatFromInt(act.subSum(decoded.weights, act_words))) * (decoded.scale * act_s);
    acc = @mulAdd(f32, @floatFromInt(act_n), -(decoded.min * act_s), acc);
    return acc;
}

/// Computes one 16-element Q4_K sub-block contribution from already-loaded
/// repacked `ql` (8 B) and `header` (16 B). Allows callers (e.g. batched MoE
/// down) to overlap loads of several experts before decoding.
pub inline fn dotSubQ4(ql: @Vector(2, u32), header: @Vector(4, u32), sub32: u32, act_words: anytype, act_s: f32, act_n: i32) f32 {
    return dotDecodedSubQ4(decodeSubQ4(ql, header, sub32), act_words, act_s, act_n);
}

/// What lane `member` contributes to the dot product of one repacked SoA Q4_K
/// row with a 16-bit quantised operand in `.natural` order.
/// Bit-identical to `rows.rowPart(.i8a32_rows, ...)` with 100% coalesced loads.
pub inline fn rowPartQ4(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype, member: u32) f32 {
    const space = comptime spaceOf(@TypeOf(row));
    const Wide16 = *align(16) addrspace(space) const @Vector(4, u32);
    const Wide8 = *align(8) addrspace(space) const @Vector(2, u32);
    const blocks: usize = comptime elems / block_elems;
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var acc: f32 = 0;
    var cached_block: usize = std.math.maxInt(usize);
    var header: @Vector(4, u32) = @splat(0);
    inline for (0..most) |turn| {
        const sub: u32 = first + @as(u32, @intCast(turn));
        if ((comptime sub_blocks >= row_lanes and turn == 0) or sub < end) {
            const block: usize = sub / 16;
            const sub32: u32 = (sub % 16) / 2;
            if (turn == 0 or block != cached_block) {
                header = @as(Wide16, @ptrCast(@alignCast(row + 128 * blocks + block * 16))).*;
                cached_block = block;
            }
            const ql = @as(Wide8, @ptrCast(@alignCast(row + @as(usize, sub) * 8))).*;
            const weights = [4]u32{
                ql[0] & 0x0f0f0f0f,
                ql[1] & 0x0f0f0f0f,
                (ql[0] >> 4) & 0x0f0f0f0f,
                (ql[1] >> 4) & 0x0f0f0f0f,
            };
            const factors = decodeHeaderK4(header, sub32);
            const act_s = act_scales[sub];
            acc = @mulAdd(f32, @floatFromInt(act.subSum(weights, acts + sub * act.words)), factors.scale * act_s, acc);
            acc = @mulAdd(f32, @floatFromInt(act_sums[sub]), -(factors.min * act_s), acc);
        }
    }
    return acc;
}

/// Canonical dot product of one repacked Q4_K row with a 16-bit operand.
pub inline fn dotRowQ4(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPartQ4(row, elems, acts, act_scales, act_sums, @intCast(member));
    return group.sum(row_lanes, &parts);
}

/// Raw 16-element sub-block loaded from a verbatim Q5_K row.
pub const SubQ5 = struct {
    header: @Vector(4, u32),
    high_bits: @Vector(4, u32),
    nibbles: @Vector(4, u32),
};

/// Loads one 16-element sub-block and its 16-byte block header from a verbatim
/// Q5_K row (`176` bytes per 256-element block, always 16-byte aligned).
pub inline fn loadSubQ5(row: anytype, sub: u32) SubQ5 {
    const Wide = *align(16) addrspace(spaceOf(@TypeOf(row))) const @Vector(4, u32);
    const block: usize = sub / 16;
    const sub32: usize = (sub % 16) / 2;
    const pair: usize = sub32 / 2;
    const half: usize = sub & 1;
    const base = row + block * q5_block_bytes;
    return .{
        .header = @as(Wide, @ptrCast(@alignCast(base))).*,
        .high_bits = @as(Wide, @ptrCast(@alignCast(base + 16 + 16 * half))).*,
        .nibbles = @as(Wide, @ptrCast(@alignCast(base + 48 + 32 * pair + 16 * half))).*,
    };
}

/// Unpacks one loaded Q5_K sub-block into 16 5-bit weights and its (scale, min).
pub inline fn unpackSubQ5(raw: SubQ5, sub: u32) struct { weights: [4]u32, scale: f32, min: f32 } {
    const sub32: u32 = (sub % 16) / 2;
    const nibble_shift: u5 = if ((sub32 & 1) != 0) 4 else 0;
    const qh_shift: u5 = @intCast(sub32);
    var weights: [4]u32 = undefined;
    inline for (0..4) |grp| {
        const low = (raw.nibbles[grp] >> nibble_shift) & 0x0f0f0f0f;
        const high = ((raw.high_bits[grp] >> qh_shift) & 0x01010101) << 4;
        weights[grp] = low | high;
    }
    const factors = decodeHeaderK4(raw.header, sub32);
    return .{ .weights = weights, .scale = factors.scale, .min = factors.min };
}

/// A lane's loaded share of a verbatim Q5_K row, reusable across token rows.
pub fn RowShareQ5(comptime elems: u32) type {
    return RowShareQ4(elems);
}

/// Loads lane `member`'s share of a verbatim Q5_K row.
pub inline fn rowLoadQ5(row: anytype, comptime elems: u32, member: u32) RowShareQ5(elems) {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var share: RowShareQ5(elems) = undefined;
    // Fast coalesced path when `elems == 2048` (`most == 4` sub-blocks/lane):
    // 5x LDG.E.128 per lane instead of 12.
    if (comptime sub_blocks == row_lanes * 4) {
        const Wide = *align(16) addrspace(spaceOf(@TypeOf(row))) const @Vector(4, u32);
        const block: usize = first / 16;
        const base = row + block * q5_block_bytes;
        const sub32_0: u32 = (first % 16) / 2;
        const pair: usize = sub32_0 / 2;
        const header = @as(Wide, @ptrCast(@alignCast(base))).*;
        const qh_lo = @as(Wide, @ptrCast(@alignCast(base + 16))).*;
        const qh_hi = @as(Wide, @ptrCast(@alignCast(base + 32))).*;
        const qs_lo = @as(Wide, @ptrCast(@alignCast(base + 48 + 32 * pair))).*;
        const qs_hi = @as(Wide, @ptrCast(@alignCast(base + 48 + 32 * pair + 16))).*;
        const f0 = decodeHeaderK4(header, sub32_0);
        const f1 = decodeHeaderK4(header, sub32_0 + 1);
        inline for (0..4) |turn| {
            const is_hi = comptime (turn >= 2);
            const qh_shift: u5 = @intCast(sub32_0 + @as(u32, if (is_hi) 1 else 0));
            const nibs = if (comptime (turn & 1) == 0) qs_lo else qs_hi;
            const qh = if (comptime (turn & 1) == 0) qh_lo else qh_hi;
            const factors = if (is_hi) f1 else f0;
            inline for (0..4) |grp| {
                const low = if (is_hi) (nibs[grp] >> 4) & 0x0f0f0f0f else nibs[grp] & 0x0f0f0f0f;
                const high = ((qh[grp] >> qh_shift) & 0x01010101) << 4;
                share.weights[turn][grp] = low | high;
            }
            share.scales[turn] = factors.scale;
            share.mins[turn] = factors.min;
        }
        return share;
    }
    var raw: [most]SubQ5 = undefined;
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        raw[turn] = loadSubQ5(row, sub);
    }
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        const decoded = unpackSubQ5(raw[turn], sub);
        share.weights[turn] = decoded.weights;
        share.scales[turn] = decoded.scale;
        share.mins[turn] = decoded.min;
    }
    return share;
}

/// Computes lane `member`'s contribution from an already-loaded Q5_K share.
pub inline fn rowUseQ5(comptime elems: u32, share: RowShareQ5(elems), acts: anytype, act_scales: anytype, act_sums: anytype, member: u32) f32 {
    return rowUseQ4(elems, share, acts, act_scales, act_sums, member);
}

/// What lane `member` contributes to the dot product of one verbatim Q5_K row
/// with a 16-bit quantised operand in `.natural` order.
/// Bit-identical to `rows.rowPart(.i8a32_rows, ...)` at 5.5 bpw instead of 10.
pub inline fn rowPartQ5(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype, member: u32) f32 {
    const Wide = *align(16) addrspace(spaceOf(@TypeOf(row))) const @Vector(4, u32);
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    // Fast path for `elems == 2048` (`most == 4` sub-blocks per lane, all in
    // one 256-element block): `first` is a multiple of 4 so `sub32_0 = (first % 16) / 2`
    // is always even (0, 2, 4, 6). Issue all 5 128-bit loads in the same 176-byte
    // block together (zero cross-region cache split) and decode headers 2x vs 4x.
    if (comptime sub_blocks == row_lanes * 4) {
        const block: usize = first / 16;
        const base = row + block * q5_block_bytes;
        const sub32_0: u32 = (first % 16) / 2;
        const pair: usize = sub32_0 / 2;
        const header = @as(Wide, @ptrCast(@alignCast(base))).*;
        const qh_lo = @as(Wide, @ptrCast(@alignCast(base + 16))).*;
        const qh_hi = @as(Wide, @ptrCast(@alignCast(base + 32))).*;
        const qs_lo = @as(Wide, @ptrCast(@alignCast(base + 48 + 32 * pair))).*;
        const qs_hi = @as(Wide, @ptrCast(@alignCast(base + 48 + 32 * pair + 16))).*;
        const f0 = decodeHeaderK4(header, sub32_0);
        const f1 = decodeHeaderK4(header, sub32_0 + 1);
        var acc: f32 = 0;
        inline for (0..4) |turn| {
            const sub: u32 = first + @as(u32, @intCast(turn));
            const is_hi = comptime (turn >= 2);
            const qh_shift: u5 = @intCast(sub32_0 + @as(u32, if (is_hi) 1 else 0));
            const nibs = if (comptime (turn & 1) == 0) qs_lo else qs_hi;
            const qh = if (comptime (turn & 1) == 0) qh_lo else qh_hi;
            const factors = if (is_hi) f1 else f0;
            var weights: [4]u32 = undefined;
            inline for (0..4) |grp| {
                const low = if (is_hi) (nibs[grp] >> 4) & 0x0f0f0f0f else nibs[grp] & 0x0f0f0f0f;
                const high = ((qh[grp] >> qh_shift) & 0x01010101) << 4;
                weights[grp] = low | high;
            }
            const act_s = act_scales[sub];
            acc = @mulAdd(f32, @floatFromInt(act.subSum(weights, acts + sub * act.words)), factors.scale * act_s, acc);
            acc = @mulAdd(f32, @floatFromInt(act_sums[sub]), -(factors.min * act_s), acc);
        }
        return acc;
    }
    var acc: f32 = 0;
    var cached_block: usize = std.math.maxInt(usize);
    var header: @Vector(4, u32) = @splat(0);
    var qh_lo: @Vector(4, u32) = @splat(0);
    var qh_hi: @Vector(4, u32) = @splat(0);
    inline for (0..most) |turn| {
        const sub: u32 = first + @as(u32, @intCast(turn));
        if ((comptime sub_blocks >= row_lanes and turn == 0) or sub < end) {
            const block: usize = sub / 16;
            const sub32: u32 = (sub % 16) / 2;
            const pair: usize = sub32 / 2;
            const half: usize = sub & 1;
            const base = row + block * q5_block_bytes;
            if (turn == 0 or block != cached_block) {
                header = @as(Wide, @ptrCast(@alignCast(base))).*;
                qh_lo = @as(Wide, @ptrCast(@alignCast(base + 16))).*;
                qh_hi = @as(Wide, @ptrCast(@alignCast(base + 32))).*;
                cached_block = block;
            }
            const nibs = @as(Wide, @ptrCast(@alignCast(base + 48 + 32 * pair + 16 * half))).*;
            const qh = if (half == 0) qh_lo else qh_hi;
            const nibble_shift: u5 = if ((sub32 & 1) != 0) 4 else 0;
            const qh_shift: u5 = @intCast(sub32);
            var weights: [4]u32 = undefined;
            inline for (0..4) |grp| {
                const low = (nibs[grp] >> nibble_shift) & 0x0f0f0f0f;
                const high = ((qh[grp] >> qh_shift) & 0x01010101) << 4;
                weights[grp] = low | high;
            }
            const factors = decodeHeaderK4(header, sub32);
            const act_s = act_scales[sub];
            acc = @mulAdd(f32, @floatFromInt(act.subSum(weights, acts + sub * act.words)), factors.scale * act_s, acc);
            acc = @mulAdd(f32, @floatFromInt(act_sums[sub]), -(factors.min * act_s), acc);
        }
    }
    return acc;
}

/// Canonical dot product of one verbatim Q5_K row with a 16-bit operand.
pub inline fn dotRowQ5(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, act_sums: anytype) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPartQ5(row, elems, acts, act_scales, act_sums, @intCast(member));
    return group.sum(row_lanes, &parts);
}

/// Decodes a single element `idx` from a verbatim Q5_K row (for embedding
/// lookup), bit-identical to `dequantizeQ5`.
pub inline fn elemQ5(row: anytype, comptime _: u32, idx: u32) f32 {
    const Wide = *align(16) addrspace(spaceOf(@TypeOf(row))) const @Vector(4, u32);
    const block: usize = idx / block_elems;
    const in_block: u32 = idx % block_elems;
    const sub32: u32 = in_block / sub_elems;
    const pos: usize = in_block % sub_elems;
    const pair: usize = sub32 / 2;
    const base = row + block * q5_block_bytes;
    const header = @as(Wide, @ptrCast(@alignCast(base))).*;
    const factors = decodeHeaderK4(header, sub32);
    const nibble_byte = base[48 + 32 * pair + pos];
    const low: u8 = if ((sub32 & 1) != 0) nibble_byte >> 4 else nibble_byte & 0x0f;
    const high: u8 = ((base[16 + pos] >> @as(u3, @intCast(sub32))) & 1) << 4;
    const weight: f32 = @floatFromInt(low | high);
    return factors.scale * weight - factors.min;
}

/// Repacks one Q4_K row from GGUF AoS layout to 0-overhead coalesced SoA layout
/// (`144 * blocks` bytes, exact same size as GGUF).
pub fn repackRowQ4(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len % q4_block_bytes == 0 and device_row.len == file_row.len);
    const blocks = file_row.len / q4_block_bytes;
    const ql_out = device_row[0 .. 128 * blocks];
    const hdr_out = device_row[128 * blocks .. 144 * blocks];
    for (0..blocks) |block| {
        const src = file_row[block * q4_block_bytes ..][0..q4_block_bytes];
        @memcpy(hdr_out[block * 16 ..][0..16], src[0..16]);
        for (0..16) |sub_in_blk| {
            const sub = block * 16 + sub_in_blk;
            const sub32 = sub_in_blk / 2;
            const pair = sub32 / 2;
            const half = sub_in_blk & 1;
            const shift: u3 = if ((sub32 & 1) != 0) 4 else 0;
            const qs_src = src[16 + 32 * pair + 16 * half ..][0..16];
            for (0..8) |j| {
                const lo = (qs_src[j] >> shift) & 0x0f;
                const hi = (qs_src[j + 8] >> shift) & 0x0f;
                ql_out[sub * 8 + j] = lo | (hi << 4);
            }
        }
    }
}

fn quantRange(val: f32, comptime max_v: f32) u8 {
    if (val <= 0.0) return 0;
    if (val >= max_v) return @intFromFloat(max_v);
    return @intFromFloat(val + 0.5);
}

noinline fn quantizeBlockToSoaQ4(blk_src: *const [block_elems]f32, ql_block: *[128]u8, hdr_block: *[16]u8) void {
    var sub_scales: [subs_per_block]f32 = undefined;
    var sub_mins: [subs_per_block]f32 = undefined;
    var max_scale: f32 = 0;
    var max_min: f32 = 0;
    for (0..subs_per_block) |sub32| {
        const vals = blk_src[sub32 * sub_elems ..][0..sub_elems];
        var mn: f32 = 0;
        var mx: f32 = vals[0];
        for (vals) |v| {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        const m_val: f32 = -mn;
        const s_val: f32 = if (mx > mn) (mx - mn) / 15.0 else 0;
        sub_scales[sub32] = s_val;
        sub_mins[sub32] = m_val;
        if (s_val > max_scale) max_scale = s_val;
        if (m_val > max_min) max_min = m_val;
    }

    const d_f16: f16 = @floatCast(max_scale / 63.0);
    const dmin_f16: f16 = @floatCast(max_min / 63.0);
    const d: f32 = d_f16;
    const dmin: f32 = dmin_f16;
    const inv_d: f32 = if (d > 0) 1.0 / d else 0;
    const inv_dmin: f32 = if (dmin > 0) 1.0 / dmin else 0;

    var sc_q: [subs_per_block]u8 = undefined;
    var m_q: [subs_per_block]u8 = undefined;
    for (0..subs_per_block) |sub32| {
        sc_q[sub32] = quantRange(sub_scales[sub32] * inv_d, 63.0);
        m_q[sub32] = quantRange(sub_mins[sub32] * inv_dmin, 63.0);
    }

    @memset(hdr_block, 0);
    std.mem.writeInt(u16, hdr_block[0..2], @bitCast(d_f16), .little);
    std.mem.writeInt(u16, hdr_block[2..4], @bitCast(dmin_f16), .little);
    for (0..4) |s| {
        hdr_block[4 + s] = sc_q[s] | ((sc_q[s + 4] >> 4) << 6);
        hdr_block[8 + s] = m_q[s] | ((m_q[s + 4] >> 4) << 6);
        hdr_block[12 + s] = (sc_q[s + 4] & 0x0f) | ((m_q[s + 4] & 0x0f) << 4);
    }

    for (0..subs_per_block) |sub32| {
        const eff_s = d * @as(f32, @floatFromInt(sc_q[sub32]));
        const eff_m = dmin * @as(f32, @floatFromInt(m_q[sub32]));
        const inv_s: f32 = if (eff_s > 0) 1.0 / eff_s else 0;
        const vals = blk_src[sub32 * sub_elems ..][0..sub_elems];
        for (0..2) |half| {
            const dst = ql_block[(sub32 * 2 + half) * 8 ..][0..8];
            const base = half * 16;
            for (0..8) |j| {
                const q_lo = quantRange((vals[base + j] + eff_m) * inv_s, 15.0);
                const q_hi = quantRange((vals[base + j + 8] + eff_m) * inv_s, 15.0);
                dst[j] = q_lo | (q_hi << 4);
            }
        }
    }
}

/// Quantizes one float row (multiple of 256 elements) directly into repacked
/// coalesced SoA Q4_K device layout (`144` bytes per 256 elements, matching
/// `repackRowQ4` and `rowPartQ4`). Used to requantize a `Q6_K` LM head into a
/// compact full-vocab `Q4_K` draft head on host at model load time.
pub fn quantizeRowToSoaQ4(src: []const f32, device_row: []u8) void {
    std.debug.assert(src.len % block_elems == 0);
    const blocks = src.len / block_elems;
    std.debug.assert(device_row.len == blocks * q4_block_bytes);
    const ql_out = device_row[0 .. 128 * blocks];
    const hdr_out = device_row[128 * blocks .. 144 * blocks];

    for (0..blocks) |block| {
        quantizeBlockToSoaQ4(
            src[block * block_elems ..][0..block_elems],
            ql_out[block * 128 ..][0..128],
            hdr_out[block * 16 ..][0..16],
        );
    }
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
        var repacked: [row_bytes]u8 align(16) = undefined;
        for (0..@min(row_count, 8)) |r| {
            const raw_slice = raw[r * row_bytes ..][0..row_bytes];
            repackRowQ4(raw_slice, &repacked);
            unpackRowQ4(raw_slice, &unpacked);
            const unpacked_ptr: [*]const u8 = &unpacked;
            const rep_ptr: [*]const u8 = &repacked;
            const acts_ptr: [*]const u32 = &acts;
            const want = rows.dotRow(.i8a32_rows, unpacked_ptr, elems, acts_ptr, &act_scales, &act_sums);
            const got = dotRowQ4(rep_ptr, elems, acts_ptr, &act_scales, &act_sums);
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
    }
}

test "Q5_K native dotRowQ5 and elemQ5 match unpacked/dequant bit for bit (256, 512, 2048)" {
    const rows = @import("rows.zig");
    const raw = @embedFile("testdata/q5_k.raw");
    const expected = @embedFile("testdata/q5_k.f32");

    inline for (.{ 256, 512, 2048 }) |elems| {
        const row_bytes = elems / block_elems * q5_block_bytes;
        const row_count = raw.len / row_bytes;
        try std.testing.expect(row_count >= 1);

        var prng: std.Random.DefaultPrng = .init(0x50_4b + elems);
        const random = prng.random();
        var x: [elems]f32 = undefined;
        for (&x) |*val| val.* = random.floatNorm(f32) * 0.5;
        const subs = elems / act.sub_elems;
        var acts: [subs * act.words]u32 = undefined;
        var act_scales: [subs]f32 = undefined;
        var act_sums: [subs]i32 = undefined;
        for (0..subs) |sub| act.quantizeSub(.natural, x[sub * act.sub_elems ..], acts[sub * act.words ..], &act_scales[sub], &act_sums[sub]);

        var unpacked: [elems + elems / sub_elems * 8]u8 align(16) = undefined;
        var aligned_raw: [row_bytes]u8 align(16) = undefined;
        for (0..@min(row_count, 8)) |row_idx| {
            @memcpy(&aligned_raw, raw[row_idx * row_bytes ..][0..row_bytes]);
            unpackRowQ5(&aligned_raw, &unpacked);
            const unpacked_ptr: [*]const u8 = &unpacked;
            const raw_ptr: [*]const u8 = &aligned_raw;
            const acts_ptr: [*]const u32 = &acts;
            const want = rows.dotRow(.i8a32_rows, unpacked_ptr, elems, acts_ptr, &act_scales, &act_sums);
            const got = dotRowQ5(raw_ptr, elems, acts_ptr, &act_scales, &act_sums);
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            if (elems == 256) {
                for (0..elems) |elem_idx| {
                    const want_bits = std.mem.readInt(u32, expected[(row_idx * elems + elem_idx) * 4 ..][0..4], .little);
                    const got_bits: u32 = @bitCast(elemQ5(raw_ptr, elems, @intCast(elem_idx)));
                    try std.testing.expectEqual(want_bits, got_bits);
                }
            }
        }
    }
}

test "quantizeRowToSoaQ4 round-trips accurately through dotRowQ4" {
    const elems = 2048;
    var prng: std.Random.DefaultPrng = .init(0x94_4b_01);
    const random = prng.random();
    var weights: [elems]f32 = undefined;
    var x: [elems]f32 = undefined;
    var exact: f64 = 0;
    var mag: f64 = 0;
    for (&weights, &x) |*w, *v| {
        w.* = random.floatNorm(f32) * 0.04;
        v.* = random.floatNorm(f32) * 0.5;
        exact += @as(f64, w.*) * @as(f64, v.*);
        mag += @abs(@as(f64, w.*) * @as(f64, v.*));
    }

    var soa: [elems / block_elems * q4_block_bytes]u8 align(16) = undefined;
    quantizeRowToSoaQ4(&weights, &soa);

    const subs = elems / act.sub_elems;
    var acts: [subs * act.words]u32 = undefined;
    var act_scales: [subs]f32 = undefined;
    var act_sums: [subs]i32 = undefined;
    for (0..subs) |sub| act.quantizeSub(.natural, x[sub * act.sub_elems ..], acts[sub * act.words ..], &act_scales[sub], &act_sums[sub]);

    const raw_ptr: [*]const u8 = &soa;
    const acts_ptr: [*]const u32 = &acts;
    const got = dotRowQ4(raw_ptr, elems, acts_ptr, &act_scales, &act_sums);
    try std.testing.expect(@abs(@as(f64, got) - exact) < 0.02 * mag);
}
