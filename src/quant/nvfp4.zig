//! NVFP4: 4-bit E2M1 codes with one unsigned E4M3 scale per 16 elements.
//!
//! Layout of a block of 64 elements, as ggml stores it (`block_nvfp4`,
//! `ggml-common.h`; decode in `ggml-quants.c` `dequantize_row_nvfp4`,
//! llama.cpp 690b87d88):
//!
//!   bytes 0..4    one scale per 16-element sub-block
//!   bytes 4..36   32 code bytes, 8 per sub-block: byte j holds element j in
//!                 its low nibble and element j + 8 in its high nibble
//!
//! value = code_value[nibble] * scale(byte). ggml keeps the code values
//! doubled and folds the 0.5 into the scale; so do we, to match it bit for bit.
//!
//! Expert tensors carry one more factor, a per-expert F32 scale in a companion
//! tensor, applied to the result of the product. It is not part of this file.
//!
//! Shared by host and device code.

const std = @import("std");
const group = @import("group.zig");

/// Elements per block.
pub const block_elems = 64;
/// Elements per scale.
pub const sub_elems = 16;
/// Bytes per block.
pub const block_bytes = 36;
/// 32-bit words per block: one of scales, eight of codes.
pub const block_words = 9;

/// E2M1 values, doubled, indexed by nibble. Bit 3 is the sign.
pub const code_values: [16]f32 = .{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

/// Value of a scale byte, halved (see the file comment). Unsigned E4M3: 4
/// exponent bits with bias 7, 3 mantissa bits, subnormals when the exponent
/// field is 0. As in ggml, bit 7 is ignored and the NaN pattern 0x7f gives 0.
pub fn scaleOf(byte: u8) f32 {
    if (byte == 0 or byte == 0x7f) return 0;
    const exp: i32 = (byte >> 3) & 0xf;
    const man: f32 = @floatFromInt(byte & 0x7);
    const raw = if (exp == 0) std.math.ldexp(man, -9) else std.math.ldexp(1.0 + man / 8.0, exp - 7);
    return raw * 0.5;
}

/// `scaleOf` for every byte. All entries are exact in f32.
pub const scale_table: [256]f32 = blk: {
    @setEvalBranchQuota(100_000);
    var table: [256]f32 = undefined;
    for (&table, 0..) |*entry, byte| entry.* = scaleOf(@intCast(byte));
    break :blk table;
};

/// Decodes whole blocks to floats, exactly as ggml does. Reference only: the
/// kernels never materialise the weights.
pub fn dequantize(src: []const u8, out: []f32) void {
    std.debug.assert(src.len % block_bytes == 0);
    std.debug.assert(out.len == src.len / block_bytes * block_elems);
    for (0..src.len / block_bytes) |block| {
        const bytes = src[block * block_bytes ..][0..block_bytes];
        for (0..block_elems / sub_elems) |sub| {
            const scale = scaleOf(bytes[sub]);
            const codes = bytes[4 + sub * 8 ..][0..8];
            const dst = out[block * block_elems + sub * sub_elems ..][0..sub_elems];
            for (codes, 0..) |code, idx| {
                dst[idx] = code_values[code & 0xf] * scale;
                dst[idx + 8] = code_values[code >> 4] * scale;
            }
        }
    }
}

/// Lanes that share one row: the canonical dot product is defined as the
/// butterfly sum of this many partial sums. 32 is a warp; splitting a row over
/// a warp is what lets the device request all the cache lines of a row at
/// once instead of one after the other (measured 2026-11-22: a single thread
/// per row is latency-bound at ~18 % of the memory bandwidth).
pub const row_lanes = 32;

/// Sum over one 16-element sub-block, before its scale: byte by byte, low
/// nibble then high nibble, fused multiply-adds from zero. `x` points at the
/// sub-block's 16 operands in natural order.
inline fn subSum(word0: u32, word1: u32, x: anytype) f32 {
    var sum: f32 = 0;
    inline for (.{ word0, word1 }, 0..) |word, word_idx| {
        inline for (0..4) |byte_idx| {
            const code = (word >> (8 * byte_idx)) & 0xff;
            sum = @mulAdd(f32, code_values[code & 0xf], x[word_idx * 4 + byte_idx], sum);
            sum = @mulAdd(f32, code_values[code >> 4], x[word_idx * 4 + byte_idx + 8], sum);
        }
    }
    return sum;
}

/// `subSum` with its operands laid out for speed: `pairs` holds the 16
/// operands permuted by `stagedIndex`, `lut[byte]` is `pairOf(byte)`. Same
/// operations in the same order, so the same bits, with one table load per
/// code byte instead of two per element.
inline fn subSumStaged(word0: u32, word1: u32, pairs: anytype, lut: anytype) f32 {
    var sum: f32 = 0;
    inline for (.{ word0, word1 }, 0..) |word, word_idx| {
        inline for (0..4) |byte_idx| {
            const values = lut[(word >> (8 * byte_idx)) & 0xff];
            sum = @mulAdd(f32, values[0], pairs[2 * (word_idx * 4 + byte_idx)], sum);
            sum = @mulAdd(f32, values[1], pairs[2 * (word_idx * 4 + byte_idx) + 1], sum);
        }
    }
    return sum;
}

/// What lane `member` of `row_lanes` contributes to a row dot product: the
/// sub-blocks `member`, `member + row_lanes`, ..., each sum multiplied by its
/// scale and accumulated in order with a fused multiply-add.
///
/// `words` is the row as little-endian 32-bit words (a row is a whole number
/// of 36-byte blocks, so it is 4-byte aligned); `x` has `sub_blocks * 16`
/// elements. The scale is applied once per 16 elements rather than per
/// element: exact for the scale itself, up to the rounding of one
/// multiply-add.
pub inline fn rowPart(words: anytype, x: anytype, sub_blocks: u32, member: u32) f32 {
    var acc: f32 = 0;
    var sub = member;
    while (sub < sub_blocks) : (sub += row_lanes) {
        const base = (sub / 4) * block_words;
        const within = sub % 4;
        const scale = scale_table[(words[base] >> @intCast(8 * within)) & 0xff];
        acc = @mulAdd(f32, subSum(words[base + 1 + 2 * within], words[base + 2 + 2 * within], x + sub * sub_elems), scale, acc);
    }
    return acc;
}

/// `rowPart` on staged operands (see `subSumStaged`).
pub inline fn rowPartStaged(words: anytype, pairs: anytype, lut: anytype, sub_blocks: u32, member: u32) f32 {
    var acc: f32 = 0;
    var sub = member;
    while (sub < sub_blocks) : (sub += row_lanes) {
        const base = (sub / 4) * block_words;
        const within = sub % 4;
        const scale = scale_table[(words[base] >> @intCast(8 * within)) & 0xff];
        acc = @mulAdd(f32, subSumStaged(words[base + 1 + 2 * within], words[base + 2 + 2 * within], pairs + sub * sub_elems, lut), scale, acc);
    }
    return acc;
}

/// Dot product of one NVFP4 row with `x`: the definition every kernel and the
/// CPU twin must reproduce bit for bit. The butterfly sum of the `row_lanes`
/// partial sums of `rowPart`. `x` has `blocks * 64` elements.
pub inline fn dotRow(words: anytype, x: anytype, blocks: u32) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPart(words, x, blocks * 4, @intCast(member));
    return group.sum(row_lanes, &parts);
}

/// Decoded values of the two elements a code byte holds: low nibble, then high.
pub fn pairOf(byte: u8) [2]f32 {
    return .{ code_values[byte & 0xf], code_values[byte >> 4] };
}

/// Where element `index` of a row goes when the row's other operand is staged
/// for `rowPartStaged`: the two elements of a code byte side by side.
pub fn stagedIndex(index: u32) u32 {
    const within = index % sub_elems;
    return index - within + if (within < 8) 2 * within else 2 * (within - 8) + 1;
}

test "staged partial sums give the bits of the plain ones" {
    var prng: std.Random.DefaultPrng = .init(7);
    const random = prng.random();
    const blocks = 36;
    var row: [blocks * block_bytes]u8 align(4) = undefined;
    random.bytes(&row);
    var x: [blocks * block_elems]f32 = undefined;
    for (&x) |*value| value.* = random.floatNorm(f32);

    var pairs: [blocks * block_elems]f32 = undefined;
    for (x, 0..) |value, index| pairs[stagedIndex(@intCast(index))] = value;
    var lut: [256][2]f32 = undefined;
    for (&lut, 0..) |*entry, byte| entry.* = pairOf(@intCast(byte));

    const words: [*]const u32 = @ptrCast(&row);
    const x_ptr: [*]const f32 = &x;
    const pairs_ptr: [*]const f32 = &pairs;
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| {
        const plain = rowPart(words, x_ptr, blocks * 4, @intCast(member));
        part.* = rowPartStaged(words, pairs_ptr, &lut, blocks * 4, @intCast(member));
        try std.testing.expectEqual(@as(u32, @bitCast(plain)), @as(u32, @bitCast(part.*)));
    }
    try std.testing.expectEqual(dotRow(words, x_ptr, blocks), group.sum(row_lanes, &parts));
}

test "scale decode: normal, subnormal, special bytes" {
    // exp 7, mantissa 0: 1.0, halved.
    try std.testing.expectEqual(@as(f32, 0.5), scaleOf(0x38));
    // exp 8, mantissa 4: 1.5 * 2, halved.
    try std.testing.expectEqual(@as(f32, 1.5), scaleOf(0x44));
    // Subnormal: mantissa 1 * 2^-9, halved.
    try std.testing.expectEqual(@as(f32, 1.0 / 1024.0), scaleOf(0x01));
    // Largest: exp 15, mantissa 6: 1.75 * 2^8, halved.
    try std.testing.expectEqual(@as(f32, 224), scaleOf(0x7e));
    try std.testing.expectEqual(@as(f32, 0), scaleOf(0x00));
    try std.testing.expectEqual(@as(f32, 0), scaleOf(0x7f));
    // Bit 7 is ignored.
    try std.testing.expectEqual(scaleOf(0x38), scaleOf(0xb8));
    try std.testing.expectEqual(scaleOf(0x44), scale_table[0x44]);
}

test "dequantize: nibble order and scale per sub-block" {
    var block: [block_bytes]u8 = @splat(0);
    block[0] = 0x38; // sub-block 0: scale 0.5
    block[1] = 0x40; // sub-block 1: scale 1.0
    block[4] = 0x21; // sub-block 0, byte 0: element 0 = code 1, element 8 = code 2
    block[4 + 7] = 0xf0; // sub-block 0, byte 7: element 15 = code 15 (-12)
    block[4 + 8] = 0x09; // sub-block 1, byte 0: element 16 = code 9 (-1)
    var out: [block_elems]f32 = undefined;
    dequantize(&block, &out);
    try std.testing.expectEqual(@as(f32, 0.5), out[0]);
    try std.testing.expectEqual(@as(f32, 1.0), out[8]);
    try std.testing.expectEqual(@as(f32, -6.0), out[15]);
    try std.testing.expectEqual(@as(f32, -1.0), out[16]);
    try std.testing.expectEqual(@as(f32, 0), out[1]);
    try std.testing.expectEqual(@as(f32, 0), out[32]);
}

test "dotRow agrees with dequantize-then-dot on values where both are exact" {
    // Small integers and power-of-two scales: every product and sum is exact
    // in f32, so the two orders of operations must give the same number.
    var prng: std.Random.DefaultPrng = .init(42);
    const random = prng.random();
    const blocks = 3;
    var row: [blocks * block_bytes]u8 align(4) = undefined;
    random.bytes(&row);
    for (0..blocks) |block| {
        for (0..4) |sub| row[block * block_bytes + sub] = @as(u8, 0x30) + (@as(u8, random.int(u2)) << 3);
    }
    var x: [blocks * block_elems]f32 = undefined;
    for (&x) |*value| value.* = @floatFromInt(random.intRangeAtMost(i8, -4, 4));

    var weights: [blocks * block_elems]f32 = undefined;
    dequantize(&row, &weights);
    var expected: f32 = 0;
    for (weights, x) |weight, value| expected += weight * value;

    const words: [*]const u32 = @ptrCast(&row);
    const x_ptr: [*]const f32 = &x;
    try std.testing.expectEqual(expected, dotRow(words, x_ptr, blocks));
}

/// Compares `dequantize` with ggml's own decoder on a fixture, bit for bit
/// (signed zeros included). Fixtures: `testdata/README.md`.
fn expectMatchesGgml(comptime raw: []const u8, comptime expected_bytes: []const u8) !void {
    const count = raw.len / block_bytes * block_elems;
    const decoded = try std.testing.allocator.alloc(f32, count);
    defer std.testing.allocator.free(decoded);
    dequantize(raw, decoded);
    try std.testing.expectEqual(count * @sizeOf(f32), expected_bytes.len);
    try std.testing.expectEqualSlices(u8, expected_bytes, std.mem.sliceAsBytes(decoded));
}

test "dequantize matches ggml on real expert rows" {
    try expectMatchesGgml(@embedFile("testdata/nvfp4.raw"), @embedFile("testdata/nvfp4.f32"));
}

test "dequantize matches ggml on every scale byte and every code" {
    try expectMatchesGgml(@embedFile("testdata/nvfp4_all.raw"), @embedFile("testdata/nvfp4_all.f32"));
}
