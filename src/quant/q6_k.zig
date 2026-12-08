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
const act = @import("act.zig");
const group = @import("group.zig");

/// Lanes that share one row in the canonical Q6_K dot product.
pub const row_lanes = 32;
/// Order in which the operand of a Q6_K product is quantised.
pub const act_order: act.Order = .natural;

fn spaceOf(comptime Pointer: type) std.lang.AddressSpace {
    return @typeInfo(Pointer).pointer.attrs.@"addrspace" orelse .generic;
}

/// Reads 16 consecutive bytes starting at any 2-byte-aligned address inside a
/// 4-byte-aligned allocation into 4 little-endian u32 words, branchlessly and
/// without misaligned 32-bit loads. For Q6_K `ql` (max offset 112) and `qh`
/// (max offset 176), the 5th word ends at most at byte 195 of the 210-byte
/// block, always in-bounds.
inline fn load4WordsAlign2(ptr: anytype) [4]u32 {
    const space = comptime spaceOf(@TypeOf(ptr));
    const addr = @intFromPtr(ptr);
    const words: [*]align(4) addrspace(space) const u32 = @ptrFromInt(addr & ~@as(usize, 3));
    const w0 = words[0];
    const w1 = words[1];
    const w2 = words[2];
    const w3 = words[3];
    const w4 = words[4];
    if ((addr & 2) == 0) return .{ w0, w1, w2, w3 };
    return .{
        (w0 >> 16) | (w1 << 16),
        (w1 >> 16) | (w2 << 16),
        (w2 >> 16) | (w3 << 16),
        (w3 >> 16) | (w4 << 16),
    };
}

/// Raw bytes of one 16-element Q6_K sub-block loaded from memory.
pub const SubQ6 = struct {
    low: [4]u32,
    high: [4]u32,
    scale_i8: i8,
    delta: f16,
};

/// Loads one 16-element Q6_K sub-block (`ql`, `qh`, scale, super-block `d`).
pub inline fn loadSubQ6(row: anytype, sub: u32) SubQ6 {
    const space = comptime spaceOf(@TypeOf(row));
    const block: usize = sub / 16;
    const sub_in_blk: usize = sub % 16;
    const half: usize = sub_in_blk / 8;
    const quarter: usize = (sub_in_blk % 8) / 2;
    const pos_base: usize = (sub_in_blk & 1) * 16;
    const base = row + block * block_bytes;
    return .{
        .low = load4WordsAlign2(base + 64 * half + 32 * (quarter & 1) + pos_base),
        .high = load4WordsAlign2(base + 128 + 32 * half + pos_base),
        .scale_i8 = @bitCast(base[192 + sub_in_blk]),
        .delta = @as(*align(2) addrspace(space) const f16, @ptrCast(@alignCast(base + 208))).*,
    };
}

/// Decodes a loaded Q6_K sub-block into 16 signed `i8` weights (4 words) and
/// its F32 scale (`d * sc`).
pub inline fn unpackSubQ6(raw: SubQ6, sub: u32) struct { weights: [4]u32, scale: f32 } {
    const quarter: u32 = ((sub % 16) % 8) / 2;
    const lo_shift: u5 = if (quarter >= 2) 4 else 0;
    const hi_shift: u5 = @intCast(2 * quarter);
    var weights: [4]u32 = undefined;
    inline for (0..4) |grp| {
        const low = (raw.low[grp] >> lo_shift) & 0x0f0f0f0f;
        const high = ((raw.high[grp] >> hi_shift) & 0x03030303) << 4;
        const code = low | high;
        // Borrow-free SWAR `code - 32` for unsigned 6-bit lanes in 0..63 -> i8 in -32..31.
        weights[grp] = ((code | 0x80808080) - 0x20202020) ^ 0x80808080;
    }
    return .{
        .weights = weights,
        .scale = @as(f32, raw.delta) * @as(f32, @floatFromInt(raw.scale_i8)),
    };
}

/// A lane's loaded share of a verbatim Q6_K row, reusable across token rows.
pub fn RowShareQ6(comptime elems: u32) type {
    const most = (elems / act.sub_elems + row_lanes - 1) / row_lanes;
    return struct { weights: [most][4]u32, scales: [most]f32 };
}

/// Loads lane `member`'s share of a verbatim Q6_K row (all loads issued before
/// unpacking).
pub inline fn rowLoadQ6(row: anytype, comptime elems: u32, member: u32) RowShareQ6(elems) {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var raw: [most]SubQ6 = undefined;
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        raw[turn] = loadSubQ6(row, sub);
    }
    var share: RowShareQ6(elems) = undefined;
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

/// What lane `member` contributes to the dot product of one verbatim Q6_K row
/// with a 16-bit quantised operand in `.natural` order.
/// Bit-identical to `rows.rowPart(.i8s16_rows, ...)` at 6.56 bpw instead of 10.
pub inline fn rowPartQ6(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, member: u32) f32 {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    // Fast path for `elems == 2048` (`most == 4` sub-blocks per lane, all in
    // one 256-element block and one 128-element half): `qh` (32 B) is shared by
    // both quarters (2x fewer `qh` loads) and `d` is loaded once instead of 4x.
    if (comptime sub_blocks == row_lanes * 4) {
        const space = comptime spaceOf(@TypeOf(row));
        const block: usize = first / 16;
        const sub_in_blk: usize = first % 16; // 0, 4, 8, or 12
        const half: usize = sub_in_blk / 8;
        const base = row + block * block_bytes;
        const ql_base = base + 64 * half;
        const qh_base = base + 128 + 32 * half;
        const q0_lo = load4WordsAlign2(ql_base);
        const q0_hi = load4WordsAlign2(ql_base + 16);
        const q1_lo = load4WordsAlign2(ql_base + 32);
        const q1_hi = load4WordsAlign2(ql_base + 48);
        const qh_lo = load4WordsAlign2(qh_base);
        const qh_hi = load4WordsAlign2(qh_base + 16);
        const delta: f32 = @as(*align(2) addrspace(space) const f16, @ptrCast(@alignCast(base + 208))).*;
        const qls = [4][4]u32{ q0_lo, q0_hi, q1_lo, q1_hi };
        const qhs = [2][4]u32{ qh_lo, qh_hi };
        const q_start: u32 = @intCast((sub_in_blk % 8) / 2); // 0 or 2
        const lo_shift: u5 = if (q_start >= 2) 4 else 0;
        var acc: f32 = 0;
        inline for (0..4) |turn| {
            const sub: u32 = first + @as(u32, @intCast(turn));
            const quarter: u32 = q_start + @as(u32, @intCast(turn / 2));
            const hi_shift: u5 = @intCast(2 * quarter);
            const low_words = qls[turn];
            const high_words = qhs[turn & 1];
            var weights: [4]u32 = undefined;
            inline for (0..4) |grp| {
                const low = (low_words[grp] >> lo_shift) & 0x0f0f0f0f;
                const high = ((high_words[grp] >> hi_shift) & 0x03030303) << 4;
                const code = low | high;
                weights[grp] = ((code | 0x80808080) - 0x20202020) ^ 0x80808080;
            }
            const scale_i8: i8 = @bitCast(base[192 + sub_in_blk + turn]);
            const scale = delta * @as(f32, @floatFromInt(scale_i8));
            acc = @mulAdd(f32, @floatFromInt(act.subSum(weights, acts + sub * act.words)), scale * act_scales[sub], acc);
        }
        return acc;
    }
    const wave = comptime @min(most, 2);
    var acc: f32 = 0;
    comptime var base_turn: u32 = 0;
    inline while (base_turn < most) : (base_turn += wave) {
        const count = comptime @min(wave, most - base_turn);
        var raw: [count]SubQ6 = undefined;
        inline for (0..count) |step| {
            const sub: u32 = @min(first + base_turn + @as(u32, @intCast(step)), sub_blocks - 1);
            raw[step] = loadSubQ6(row, sub);
        }
        inline for (0..count) |step| {
            const turn = base_turn + step;
            const sub: u32 = first + @as(u32, @intCast(turn));
            if ((comptime sub_blocks >= row_lanes and turn == 0) or sub < end) {
                const decoded = unpackSubQ6(raw[step], sub);
                acc = @mulAdd(f32, @floatFromInt(act.subSum(decoded.weights, acts + sub * act.words)), decoded.scale * act_scales[sub], acc);
            }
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
        // Keep raw rows contiguous in an align(16) buffer so odd 256-elem rows
        // test the 2-mod-4 alignment path directly (row 1 starts at offset 210).
        var buf: [8 * row_bytes]u8 align(16) = undefined;
        const count: usize = @min(row_count, 8);
        @memcpy(buf[0 .. count * row_bytes], raw[0 .. count * row_bytes]);
        for (0..count) |row_idx| {
            const row_slice = buf[row_idx * row_bytes ..][0..row_bytes];
            unpackRow(row_slice, &unpacked);
            const unpacked_ptr: [*]const u8 = &unpacked;
            const raw_ptr: [*]const u8 = row_slice.ptr;
            const acts_ptr: [*]const u32 = &acts;
            const want = rows.dotRow(.i8s16_rows, unpacked_ptr, elems, acts_ptr, &act_scales, &act_sums);
            const got = dotRowQ6(raw_ptr, elems, acts_ptr, &act_scales);
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
    }
}
