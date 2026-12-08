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
const builtin = @import("builtin");
const act = @import("act.zig");
const group = @import("group.zig");

const on_device = builtin.cpu.arch == .nvptx64;

/// Lanes that share one row in the canonical Q6_K dot product.
pub const row_lanes = 32;
/// Order in which the operand of a Q6_K product is quantised.
pub const act_order: act.Order = .natural;

fn spaceOf(comptime Pointer: type) std.lang.AddressSpace {
    return @typeInfo(Pointer).pointer.attrs.@"addrspace" orelse .generic;
}

/// Reads `count` little-endian `u32` words starting at any 2-byte-aligned address
/// (used for odd-block Q6_K rows such as 256-elem `hc_*_up`).
inline fn loadWordsAlign2(comptime count: usize, ptr: anytype) [count]u32 {
    if (comptime !on_device) {
        var out: [count]u32 = undefined;
        inline for (0..count) |grp| {
            out[grp] = std.mem.readInt(u32, ptr[grp * 4 ..][0..4], .little);
        }
        return out;
    }
    const space = comptime spaceOf(@TypeOf(ptr));
    const addr = @intFromPtr(ptr);
    const words: [*]align(4) addrspace(space) const u32 = @ptrFromInt(addr & ~@as(usize, 3));
    var raw: [count + 1]u32 = undefined;
    inline for (0..count + 1) |idx| raw[idx] = words[idx];
    // Branchless 0-or-16 bit funnel shift avoids creating a local stack array (`STACK: 64`).
    const shift: u32 = @intCast((addr & 2) * 8);
    var out: [count]u32 = undefined;
    inline for (0..count) |idx| {
        out[idx] = asm volatile ("shf.r.wrap.b32 %[out], %[lo], %[hi], %[s];"
            : [out] "=r" (-> u32),
            : [lo] "r" (raw[idx]),
              [hi] "r" (raw[idx + 1]),
              [s] "r" (shift),
        );
    }
    return out;
}

/// Raw bytes of one 16-element repacked Q6_K sub-block loaded from memory
/// (`ql`: 8 bytes = 2 u32s, `qh`: 4 bytes = 1 u32, `scale_i8`, `delta`).
pub const SubQ6 = struct {
    ql: [2]u32,
    qh: u32,
    scale_i8: i8,
    delta: f16,
};

/// Loads one 16-element Q6_K sub-block from a repacked SoA row of `elems`
/// elements (`210 * blocks` bytes = `0` overhead vs GGUF):
/// - `[0 .. 128*B)`: `ql_sub` (8 bytes per 16-elem sub-block)
/// - `[128*B .. 192*B)`: `qh_sub` (4 bytes per 16-elem sub-block)
/// - `[192*B .. 208*B)`: `scales` (`i8`)
/// - `[208*B .. 210*B)`: `d` (`f16`)
pub inline fn loadSubQ6(row: anytype, comptime elems: u32, sub: u32) SubQ6 {
    const space = comptime spaceOf(@TypeOf(row));
    const blocks: usize = comptime elems / block_elems;
    const block: usize = sub / 16;
    const ql_ptr = row + @as(usize, sub) * 8;
    const qh_ptr = row + 128 * blocks + @as(usize, sub) * 4;
    const row_bytes = comptime blocks * block_bytes;
    const ql: [2]u32 = if (comptime (row_bytes % 8) == 0) blk: {
        const w = @as(*align(8) addrspace(space) const @Vector(2, u32), @ptrCast(@alignCast(ql_ptr))).*;
        break :blk .{ w[0], w[1] };
    } else loadWordsAlign2(2, ql_ptr);
    const qh: u32 = if (comptime (row_bytes % 4) == 0)
        @as(*align(4) addrspace(space) const u32, @ptrCast(@alignCast(qh_ptr))).*
    else
        loadWordsAlign2(1, qh_ptr)[0];
    return .{
        .ql = ql,
        .qh = qh,
        .scale_i8 = @bitCast(row[192 * blocks + sub]),
        .delta = @as(*align(2) addrspace(space) const f16, @ptrCast(@alignCast(row + 208 * blocks + block * 2))).*,
    };
}

/// Decodes a packed Q6_K sub-block (`ql[0..2]` + `qh`) into 16 signed `i8`
/// weights (4 words) and its F32 scale (`d * sc`).
pub inline fn unpackSubQ6(raw: SubQ6, _: u32) struct { weights: [4]u32, scale: f32 } {
    const ql0 = raw.ql[0];
    const ql1 = raw.ql[1];
    const qh = raw.qh;
    const c0 = (ql0 & 0x0f0f0f0f) | ((qh & 0x03030303) << 4);
    const c1 = (ql1 & 0x0f0f0f0f) | ((qh & 0x0c0c0c0c) << 2);
    const c2 = ((ql0 >> 4) & 0x0f0f0f0f) | (qh & 0x30303030);
    const c3 = ((ql1 >> 4) & 0x0f0f0f0f) | ((qh >> 2) & 0x30303030);
    // Borrow-free SWAR `code - 32` for unsigned 6-bit lanes in 0..63 -> i8 in -32..31.
    const weights = [4]u32{
        ((c0 | 0x80808080) - 0x20202020) ^ 0x80808080,
        ((c1 | 0x80808080) - 0x20202020) ^ 0x80808080,
        ((c2 | 0x80808080) - 0x20202020) ^ 0x80808080,
        ((c3 | 0x80808080) - 0x20202020) ^ 0x80808080,
    };
    return .{
        .weights = weights,
        .scale = @as(f32, raw.delta) * @as(f32, @floatFromInt(raw.scale_i8)),
    };
}

/// A lane's loaded share of a repacked Q6_K row, reusable across token rows.
pub fn RowShareQ6(comptime elems: u32) type {
    const most = (elems / act.sub_elems + row_lanes - 1) / row_lanes;
    return struct { weights: [most][4]u32, scales: [most]f32 };
}

/// Loads lane `member`'s share of a repacked Q6_K row.
pub inline fn rowLoadQ6(row: anytype, comptime elems: u32, member: u32) RowShareQ6(elems) {
    const sub_blocks = elems / act.sub_elems;
    const blocks: usize = comptime elems / block_elems;
    const row_bytes: usize = comptime blocks * block_bytes;
    const first = member * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var share: RowShareQ6(elems) = undefined;
    // Fast coalesced path when `elems == 2048` (`most == 4` sub-blocks/lane,
    // `row_bytes = 1680 % 16 == 0`): 5 loads total instead of 16.
    if (comptime sub_blocks == row_lanes * 4 and (row_bytes % 16) == 0) {
        const space = comptime spaceOf(@TypeOf(row));
        const Wide = *align(16) addrspace(space) const @Vector(4, u32);
        const block: usize = first / 16;
        const ql_a = @as(Wide, @ptrCast(@alignCast(row + @as(usize, first) * 8))).*;
        const ql_b = @as(Wide, @ptrCast(@alignCast(row + @as(usize, first) * 8 + 16))).*;
        const qh_v = @as(Wide, @ptrCast(@alignCast(row + 128 * blocks + @as(usize, first) * 4))).*;
        const scales_u32 = @as(*align(4) addrspace(space) const u32, @ptrCast(@alignCast(row + 192 * blocks + first))).*;
        const delta: f32 = @as(*align(2) addrspace(space) const f16, @ptrCast(@alignCast(row + 208 * blocks + block * 2))).*;
        inline for (0..4) |turn| {
            const ql0 = switch (turn) {
                0 => ql_a[0],
                1 => ql_a[2],
                2 => ql_b[0],
                3 => ql_b[2],
                else => unreachable,
            };
            const ql1 = switch (turn) {
                0 => ql_a[1],
                1 => ql_a[3],
                2 => ql_b[1],
                3 => ql_b[3],
                else => unreachable,
            };
            const qh = qh_v[turn];
            const c0 = (ql0 & 0x0f0f0f0f) | ((qh & 0x03030303) << 4);
            const c1 = (ql1 & 0x0f0f0f0f) | ((qh & 0x0c0c0c0c) << 2);
            const c2 = ((ql0 >> 4) & 0x0f0f0f0f) | (qh & 0x30303030);
            const c3 = ((ql1 >> 4) & 0x0f0f0f0f) | ((qh >> 2) & 0x30303030);
            share.weights[turn] = .{
                ((c0 | 0x80808080) - 0x20202020) ^ 0x80808080,
                ((c1 | 0x80808080) - 0x20202020) ^ 0x80808080,
                ((c2 | 0x80808080) - 0x20202020) ^ 0x80808080,
                ((c3 | 0x80808080) - 0x20202020) ^ 0x80808080,
            };
            const scale_i8: i8 = @bitCast(@as(u8, @truncate(scales_u32 >> @intCast(8 * turn))));
            share.scales[turn] = delta * @as(f32, @floatFromInt(scale_i8));
        }
        return share;
    }
    var raw: [most]SubQ6 = undefined;
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        raw[turn] = loadSubQ6(row, elems, sub);
    }
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        const decoded = unpackSubQ6(raw[turn], sub);
        share.weights[turn] = decoded.weights;
        share.scales[turn] = decoded.scale;
    }
    return share;
}

/// Computes lane `member`'s contribution from an already-loaded Q6_K share.
pub inline fn rowUseQ6(comptime elems: u32, share: RowShareQ6(elems), acts: anytype, act_scales: anytype, member: u32) f32 {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var acc: f32 = 0;
    inline for (0..most) |turn| {
        const sub: u32 = first + @as(u32, @intCast(turn));
        if ((comptime sub_blocks >= row_lanes and turn == 0) or sub < end) {
            acc = @mulAdd(f32, @floatFromInt(act.subSum(share.weights[turn], acts + sub * act.words)), share.scales[turn] * act_scales[sub], acc);
        }
    }
    return acc;
}

/// What lane `member` contributes to the dot product of one repacked SoA Q6_K
/// row with a 16-bit quantised operand in `.natural` order.
/// Bit-identical to `rows.rowPart(.i8s16_rows, ...)` at 6.56 bpw with 100%
/// coalesced `LDG.E.128` loads on 16-byte-aligned row widths (e.g. 2048).
pub inline fn rowPartQ6(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, member: u32) f32 {
    const sub_blocks = elems / act.sub_elems;
    const blocks: usize = comptime elems / block_elems;
    const row_bytes: usize = comptime blocks * block_bytes;
    const first = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    // Fast coalesced path when `elems == 2048` (`most == 4` sub-blocks/lane,
    // `row_bytes = 1680 % 16 == 0`): 2x LDG.E.128 (`ql`) + 1x LDG.E.128 (`qh`)
    // + 1x LDG.E (`scales`) + 1x LDG.E.U16 (`d`) = 5 loads total, zero shifts!
    if (comptime sub_blocks == row_lanes * 4 and (row_bytes % 16) == 0) {
        const space = comptime spaceOf(@TypeOf(row));
        const Wide = *align(16) addrspace(space) const @Vector(4, u32);
        const block: usize = first / 16;
        const ql_a = @as(Wide, @ptrCast(@alignCast(row + @as(usize, first) * 8))).*;
        const ql_b = @as(Wide, @ptrCast(@alignCast(row + @as(usize, first) * 8 + 16))).*;
        const qh_v = @as(Wide, @ptrCast(@alignCast(row + 128 * blocks + @as(usize, first) * 4))).*;
        const scales_u32 = @as(*align(4) addrspace(space) const u32, @ptrCast(@alignCast(row + 192 * blocks + first))).*;
        const delta: f32 = @as(*align(2) addrspace(space) const f16, @ptrCast(@alignCast(row + 208 * blocks + block * 2))).*;
        var acc: f32 = 0;
        inline for (0..4) |turn| {
            const sub: u32 = first + @as(u32, @intCast(turn));
            const ql0 = switch (turn) {
                0 => ql_a[0],
                1 => ql_a[2],
                2 => ql_b[0],
                3 => ql_b[2],
                else => unreachable,
            };
            const ql1 = switch (turn) {
                0 => ql_a[1],
                1 => ql_a[3],
                2 => ql_b[1],
                3 => ql_b[3],
                else => unreachable,
            };
            const qh = qh_v[turn];
            const c0 = (ql0 & 0x0f0f0f0f) | ((qh & 0x03030303) << 4);
            const c1 = (ql1 & 0x0f0f0f0f) | ((qh & 0x0c0c0c0c) << 2);
            const c2 = ((ql0 >> 4) & 0x0f0f0f0f) | (qh & 0x30303030);
            const c3 = ((ql1 >> 4) & 0x0f0f0f0f) | ((qh >> 2) & 0x30303030);
            const weights = [4]u32{
                ((c0 | 0x80808080) - 0x20202020) ^ 0x80808080,
                ((c1 | 0x80808080) - 0x20202020) ^ 0x80808080,
                ((c2 | 0x80808080) - 0x20202020) ^ 0x80808080,
                ((c3 | 0x80808080) - 0x20202020) ^ 0x80808080,
            };
            const scale_i8: i8 = @bitCast(@as(u8, @truncate(scales_u32 >> @intCast(8 * turn))));
            const scale = delta * @as(f32, @floatFromInt(scale_i8));
            acc = @mulAdd(f32, @floatFromInt(act.subSum(weights, acts + sub * act.words)), scale * act_scales[sub], acc);
        }
        return acc;
    }
    var acc: f32 = 0;
    inline for (0..most) |turn| {
        const sub: u32 = first + @as(u32, @intCast(turn));
        if ((comptime sub_blocks >= row_lanes and turn == 0) or sub < end) {
            const decoded = unpackSubQ6(loadSubQ6(row, elems, sub), sub);
            acc = @mulAdd(f32, @floatFromInt(act.subSum(decoded.weights, acts + sub * act.words)), decoded.scale * act_scales[sub], acc);
        }
    }
    return acc;
}

/// Canonical dot product of one verbatim Q6_K row with a 16-bit operand.
pub inline fn dotRowQ6(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPartQ6(row, elems, acts, act_scales, @intCast(member));
    return group.sum(row_lanes, &parts);
}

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

/// Repacks one Q6_K row from GGUF AoS layout to 0-overhead coalesced SoA layout
/// (`210 * blocks` bytes, exact same size as GGUF).
pub fn repackRow(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len % block_bytes == 0 and device_row.len == file_row.len);
    const blocks = file_row.len / block_bytes;
    const ql_out = device_row[0 .. 128 * blocks];
    const qh_out = device_row[128 * blocks .. 192 * blocks];
    const sc_out = device_row[192 * blocks .. 208 * blocks];
    const d_out = device_row[208 * blocks .. 210 * blocks];
    for (0..blocks) |block| {
        const src = file_row[block * block_bytes ..][0..block_bytes];
        @memcpy(sc_out[block * 16 ..][0..16], src[192..208]);
        @memcpy(d_out[block * 2 ..][0..2], src[208..210]);
        for (0..2) |half| {
            for (0..4) |quarter| {
                const lo_shift: u3 = if (quarter < 2) 0 else 4;
                const hi_shift: u3 = @intCast(2 * quarter);
                for (0..2) |side| {
                    const sub = block * 16 + half * 8 + quarter * 2 + side;
                    const pos_base = side * 16;
                    const ql_src = src[64 * half + 32 * (quarter % 2) + pos_base ..][0..16];
                    const qh_src = src[128 + 32 * half + pos_base ..][0..16];
                    var lo: [16]u8 = undefined;
                    var hi: [16]u8 = undefined;
                    for (0..16) |elem| {
                        lo[elem] = (ql_src[elem] >> lo_shift) & 0x0f;
                        hi[elem] = (qh_src[elem] >> hi_shift) & 3;
                    }
                    for (0..8) |j| {
                        ql_out[sub * 8 + j] = lo[j] | (lo[j + 8] << 4);
                    }
                    for (0..4) |i| {
                        qh_out[sub * 4 + i] = hi[i] | (hi[4 + i] << 2) | (hi[8 + i] << 4) | (hi[12 + i] << 6);
                    }
                }
            }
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

test "Q6_K native dotRowQ6 matches unpacked i8s16_rows bit for bit (256 and 2048, odd and even alignment)" {
    const rows = @import("rows.zig");
    const raw = @embedFile("testdata/q6_k.raw");

    inline for (.{ 256, 2048 }) |elems| {
        const row_bytes = elems / block_elems * block_bytes;
        const row_count = raw.len / row_bytes;
        try std.testing.expect(row_count >= 2);

        var prng: std.Random.DefaultPrng = .init(0x60_4b + elems);
        const random = prng.random();
        var vec_x: [elems]f32 = undefined;
        for (&vec_x) |*val| val.* = random.floatNorm(f32) * 0.5;
        const subs = elems / act.sub_elems;
        var acts: [subs * act.words]u32 = undefined;
        var act_scales: [subs]f32 = undefined;
        var act_sums: [subs]i32 = undefined;
        for (0..subs) |sub| act.quantizeSub(.natural, vec_x[sub * act.sub_elems ..], acts[sub * act.words ..], &act_scales[sub], &act_sums[sub]);

        var unpacked: [elems + elems / sub_elems * 4]u8 align(16) = undefined;
        // Keep repacked rows contiguous in an align(16) buffer so odd 256-elem rows
        // test the 2-mod-4 alignment path directly (row 1 starts at offset 210).
        var buf: [8 * row_bytes]u8 align(16) = undefined;
        const count: usize = @min(row_count, 8);
        for (0..count) |row_idx| {
            const raw_slice = raw[row_idx * row_bytes ..][0..row_bytes];
            const rep_slice = buf[row_idx * row_bytes ..][0..row_bytes];
            repackRow(raw_slice, rep_slice);
            unpackRow(raw_slice, &unpacked);
            const unpacked_ptr: [*]const u8 = &unpacked;
            const rep_ptr: [*]const u8 = rep_slice.ptr;
            const acts_ptr: [*]const u32 = &acts;
            const want = rows.dotRow(.i8s16_rows, unpacked_ptr, elems, acts_ptr, &act_scales, &act_sums);
            const got = dotRowQ6(rep_ptr, elems, acts_ptr, &act_scales);
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
    }
}
