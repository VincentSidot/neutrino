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
const builtin = @import("builtin");
const group = @import("group.zig");

const on_device = builtin.cpu.arch == .nvptx64;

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

// ---- Integer arithmetic of the row dot product ------------------------------
//
// Exact float arithmetic costs ~4 instructions per weight on sm_86, three
// times what the memory bandwidth allows (measured 2026-11-22,
// docs/design/architecture.md section 13). So, like llama.cpp, the product is
// done in integers with the 4-way dot product instruction; unlike llama.cpp,
// the other operand is quantised to 16 bits rather than 8, as two signed
// 8-bit limbs. Per 16-element sub-block:
//
//   x[i] ~ q[i] * xscale,   q[i] = hi[i] * 256 + lo[i],   |q[i]| <= 32512
//   sum  = (dot(w, hi) << 8) + dot(w, lo)          an exact 32-bit integer
//   part += float(sum) * (wscale * xscale)
//
// |sum| <= 16 * 12 * 32512 < 2^24, so the conversion to float is exact, and
// integer sums do not depend on the order of additions.

/// Code values as integers, doubled, indexed by nibble.
pub const code_ints: [16]i8 = .{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

/// Largest magnitude of a quantised operand: both limbs fit a signed byte.
pub const act_max = 127 * 256;
/// 32-bit words of quantised operands per sub-block: for each of the four
/// groups of four elements, the high limbs then the low limbs.
pub const act_words = 8;

/// Byte permute (`prmt.b32`): byte j of the result is byte `sel.nibble[j]` of
/// the eight bytes of `{b, a}`. Selector nibbles must be below 8.
inline fn permute(a: u32, b: u32, sel: u32) u32 {
    return asm volatile ("prmt.b32 %[out], %[a], %[b], %[sel];"
        : [out] "=r" (-> u32),
        : [a] "r" (a),
          [b] "r" (b),
          [sel] "r" (sel),
    );
}

/// Decodes four codes (nibble j of the low 16 bits of `codes`) into four
/// signed bytes (byte j of the result). On the device this is three byte
/// permutes used as a table in registers, as in llama.cpp
/// (`get_int_from_table_16`, `ggml-cuda/vecdotq.cuh`): no memory access.
pub inline fn decode4(codes: u32) u32 {
    if (on_device) {
        const index = codes & 0x7777;
        const plus = permute(0x03020100, 0x0c080604, index);
        const minus = permute(0xfdfeff00, 0xf4f8fafc, index);
        // Byte j comes from `minus` (bytes 4-7 of the pair) when code j has its sign bit.
        return permute(plus, minus, 0x3210 | ((codes & 0x8888) >> 1));
    }
    var out: u32 = 0;
    inline for (0..4) |idx| {
        const value: u8 = @bitCast(code_ints[(codes >> (4 * idx)) & 0xf]);
        out |= @as(u32, value) << (8 * idx);
    }
    return out;
}

/// `acc` plus the dot product of the four signed bytes of `lhs` and `rhs`
/// (`dp4a`, SASS `IDP4A.S8.S8`).
pub inline fn dot4(lhs: u32, rhs: u32, acc: i32) i32 {
    if (on_device) {
        return asm volatile ("dp4a.s32.s32 %[out], %[lhs], %[rhs], %[acc];"
            : [out] "=r" (-> i32),
            : [lhs] "r" (lhs),
              [rhs] "r" (rhs),
              [acc] "r" (acc),
        );
    }
    var sum = acc;
    inline for (0..4) |idx| {
        const left: i8 = @bitCast(@as(u8, @truncate(lhs >> (8 * idx))));
        const right: i8 = @bitCast(@as(u8, @truncate(rhs >> (8 * idx))));
        sum += @as(i32, left) * right;
    }
    return sum;
}

/// Where element `index` of a sub-block sits among its quantised operands:
/// the two elements of a code byte side by side, which is the order `decode4`
/// produces weights in.
pub fn stagedIndex(index: u32) u32 {
    const within = index % sub_elems;
    return index - within + if (within < 8) 2 * within else 2 * (within - 8) + 1;
}

/// Quantises the 16 operands of one sub-block to 16 bits against their
/// largest magnitude. Writes `act_words` words and the scale such that
/// `x[i] ~ q[i] * scale`.
///
/// Rounding is "add a half towards the sign, then truncate": plain IEEE
/// operations with the same result on the host and on the device.
pub inline fn quantizeSub(x: anytype, words: anytype, scale: anytype) void {
    var most: f32 = 0;
    inline for (0..sub_elems) |idx| most = @max(most, @abs(x[idx]));
    // Also taken for a sub-block of NaNs: `@max` ignores them.
    if (!(most > 0)) {
        inline for (0..act_words) |idx| words[idx] = 0;
        scale.* = 0;
        return;
    }
    const inverse = @as(f32, act_max) / most;
    var out: [act_words]u32 = @splat(0);
    inline for (0..sub_elems) |idx| {
        const scaled = x[idx] * inverse;
        const half: f32 = if (scaled < 0) -0.5 else 0.5;
        const value: i32 = @intFromFloat(scaled + half);
        const high = (value + 128) >> 8;
        const low = value - (high << 8);
        const pos = comptime stagedIndex(idx);
        const shift = 8 * (pos % 4);
        out[2 * (pos / 4)] |= (@as(u32, @bitCast(high)) & 0xff) << shift;
        out[2 * (pos / 4) + 1] |= (@as(u32, @bitCast(low)) & 0xff) << shift;
    }
    inline for (0..act_words) |idx| words[idx] = out[idx];
    scale.* = most / @as(f32, act_max);
}

/// What lane `member` of `row_lanes` contributes to a row dot product: a
/// contiguous share of the row's sub-blocks (lane m takes sub-blocks
/// `m * n / 32` up to `(m + 1) * n / 32`), each an exact integer sum converted
/// to float, multiplied by the product of its two scales and accumulated in
/// order with a fused multiply-add. Contiguous shares make the first loads of
/// a warp touch the whole row, so that all its cache lines are requested at
/// once.
///
/// `words` is the row as little-endian 32-bit words (a row is a whole number
/// of 36-byte blocks, so it is 4-byte aligned). `acts` and `act_scales` are
/// the other operand as written by `quantizeSub`: `act_words` words and one
/// scale per sub-block.
pub inline fn rowPart(words: anytype, acts: anytype, act_scales: anytype, sub_blocks: u32, member: u32) f32 {
    var acc: f32 = 0;
    var sub = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    while (sub < end) : (sub += 1) {
        const base = (sub / 4) * block_words;
        const within = sub % 4;
        const scale = scale_table[(words[base] >> @intCast(8 * within)) & 0xff] * act_scales[sub];
        var high: i32 = 0;
        var low: i32 = 0;
        inline for (0..2) |word_idx| {
            const codes = words[base + 1 + 2 * within + word_idx];
            inline for (0..2) |half| {
                const weights = decode4(codes >> (16 * half));
                const pos = sub * act_words + 2 * (2 * word_idx + half);
                high = dot4(weights, acts[pos], high);
                low = dot4(weights, acts[pos + 1], low);
            }
        }
        acc = @mulAdd(f32, @floatFromInt((high << 8) + low), scale, acc);
    }
    return acc;
}

/// Dot product of one NVFP4 row with a quantised operand: the definition
/// every kernel and the CPU twin must reproduce bit for bit. The butterfly sum
/// of the `row_lanes` partial sums of `rowPart`.
pub inline fn dotRow(words: anytype, acts: anytype, act_scales: anytype, sub_blocks: u32) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPart(words, acts, act_scales, sub_blocks, @intCast(member));
    return group.sum(row_lanes, &parts);
}

test "decode4 and dot4 on the host follow the code table" {
    // Codes 1, 7, 9, 15 -> 1, 12, -1, -12.
    const decoded = decode4(0xf971);
    try std.testing.expectEqual(@as(u32, 0xf4ff0c01), decoded);
    // (1, 12, -1, -12) . (10, 1, 10, 1) = 10 + 12 - 10 - 12 = 0, plus 5.
    try std.testing.expectEqual(@as(i32, 5), dot4(decoded, 0x010a010a, 5));
    try std.testing.expectEqual(@as(i32, -127 * 127 * 4), dot4(0x81818181, 0x7f7f7f7f, 0));
}

test "quantizeSub: limbs rebuild the operands within half a step" {
    var prng: std.Random.DefaultPrng = .init(3);
    const random = prng.random();
    var x: [sub_elems]f32 = undefined;
    for (&x) |*value| value.* = random.floatNorm(f32) * 3;
    x[5] = 0;
    var words: [act_words]u32 = undefined;
    var scale: f32 = undefined;
    quantizeSub(&x, &words, &scale);

    var largest: f32 = 0;
    for (x) |value| largest = @max(largest, @abs(value));
    try std.testing.expectEqual(largest / act_max, scale);
    for (x, 0..) |value, idx| {
        const pos = stagedIndex(@intCast(idx));
        const high: i8 = @bitCast(@as(u8, @truncate(words[2 * (pos / 4)] >> @intCast(8 * (pos % 4)))));
        const low: i8 = @bitCast(@as(u8, @truncate(words[2 * (pos / 4) + 1] >> @intCast(8 * (pos % 4)))));
        const rebuilt = @as(f32, @floatFromInt(@as(i32, high) * 256 + low)) * scale;
        try std.testing.expect(@abs(rebuilt - value) <= scale * 0.5001);
    }

    const zeros: [sub_elems]f32 = @splat(0);
    quantizeSub(&zeros, &words, &scale);
    try std.testing.expectEqual(@as(f32, 0), scale);
    try std.testing.expectEqual(@as(u32, 0), words[3]);
}

test "dotRow is within the 16-bit quantisation error of the exact product" {
    var prng: std.Random.DefaultPrng = .init(11);
    const random = prng.random();
    const blocks = 36;
    var row: [blocks * block_bytes]u8 align(4) = undefined;
    random.bytes(&row);
    // Scales as in real rows (bytes 0x66 to 0x7b).
    for (0..blocks) |block| {
        for (0..4) |sub| row[block * block_bytes + sub] = random.intRangeAtMost(u8, 0x66, 0x7b);
    }
    var x: [blocks * block_elems]f32 = undefined;
    for (&x) |*value| value.* = random.floatNorm(f32);

    var acts: [blocks * 4 * act_words]u32 = undefined;
    var act_scales: [blocks * 4]f32 = undefined;
    for (0..blocks * 4) |sub| quantizeSub(x[sub * sub_elems ..].ptr, acts[sub * act_words ..].ptr, &act_scales[sub]);

    var weights: [blocks * block_elems]f32 = undefined;
    dequantize(&row, &weights);
    var exact: f64 = 0;
    var magnitude: f64 = 0;
    for (weights, x) |weight, value| {
        exact += @as(f64, weight) * value;
        magnitude += @abs(@as(f64, weight) * value);
    }

    const words: [*]const u32 = @ptrCast(&row);
    const acts_ptr: [*]const u32 = &acts;
    const scales_ptr: [*]const f32 = &act_scales;
    const got = dotRow(words, acts_ptr, scales_ptr, blocks * 4);
    // Each operand is off by at most half a step of 1/32512 of its
    // sub-block's largest: far below 1e-4 of the sum of magnitudes.
    try std.testing.expect(@abs(got - exact) < 1e-4 * magnitude);
    try std.testing.expect(@abs(exact) > 1);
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
