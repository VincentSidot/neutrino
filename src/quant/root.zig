//! Quantisation formats: identity and block geometry.
//!
//! Shared by host and device code: no allocator, no OS. Decoders live next to
//! the kernels that use them; this file only says how many bytes a tensor takes.
//! Block sizes are those of ggml (`ggml/src/ggml-common.h`, llama.cpp 690b87d88).

const std = @import("std");

/// Fixed order in which a group of threads adds up partial results.
pub const group = @import("group.zig");
/// 16-bit quantisation of a product's vector operand, integer dot product.
pub const act = @import("act.zig");
/// Row dot products on unquantised weights (F32, BF16).
pub const float = @import("float.zig");
/// Row dot products on the 8-bit device layouts.
pub const rows = @import("rows.zig");
/// Q8_0 layout, reference decoder, device layout and canonical row dot product.
pub const q8_0 = @import("q8_0.zig");
/// NVFP4 layout, reference decoder and canonical row dot product.
pub const nvfp4 = @import("nvfp4.zig");
/// OCP MXFP4 layout (even=lo, odd=hi E2M1 + UE8M0 block-32) and BF16->Q8_0 helper.
pub const mxfp4 = @import("mxfp4.zig");
/// Q5_0 layout, reference decoder and conversion to the Q8_0 device layout.
pub const q5_0 = @import("q5_0.zig");
/// IQ4_NL and IQ4_XS layouts, reference decoders and device conversions.
pub const iq4 = @import("iq4.zig");
/// Q6_K layout, reference decoder and conversion to `i8s16_rows`.
pub const q6_k = @import("q6_k.zig");
/// Q4_K and Q5_K layouts, reference decoders and conversion to `i8a32_rows`.
pub const k_quants = @import("k_quants.zig");
/// Gauss8D-i8-63 (`g8i8`) 2.0625 bpw 8D vector-quantised Ampere-native format.
pub const g8i8 = @import("g8i8.zig");
/// Shared 256-bit AVX2 / portable SIMD primitives and MXFP4 LUTs for CPU MoE pools (`#167`).
pub const avx2 = @import("avx2.zig");
/// Row conversion from file layout to device layout, and the value formula
/// of each device layout.
pub const unpack = @import("unpack.zig");

/// Storage format of a tensor, on disk or on the device.
pub const Format = enum {
    f32,
    f16,
    bf16,
    q4_1,
    q8_0,
    q5_0,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    nvfp4,
    g8i8,

    /// Block geometry of the format.
    pub fn geometry(self: Format) Geometry {
        return switch (self) {
            .f32 => .{ .block_elems = 1, .block_bytes = 4 },
            .f16, .bf16 => .{ .block_elems = 1, .block_bytes = 2 },
            // 16 bytes of unsigned 4-bit nibbles + f16 scale + f16 min (SealKV QSA KV)
            .q4_1 => .{ .block_elems = 32, .block_bytes = 20 },
            // f16 scale + 32 x i8
            .q8_0 => .{ .block_elems = 32, .block_bytes = 34 },
            // f16 scale + 4 bytes of high bits + 16 bytes of nibbles
            .q5_0 => .{ .block_elems = 32, .block_bytes = 22 },
            // 2 x f16 + 12 bytes of 6-bit scales/mins + 128 bytes of nibbles
            .q4_k => .{ .block_elems = 256, .block_bytes = 144 },
            // q4_k + 32 bytes of high bits
            .q5_k => .{ .block_elems = 256, .block_bytes = 176 },
            // 128 bytes low nibbles + 64 bytes high 2 bits + 16 x i8 scales + f16
            .q6_k => .{ .block_elems = 256, .block_bytes = 210 },
            // f16 scale + 16 bytes of 4-bit codebook indices
            .iq4_nl => .{ .block_elems = 32, .block_bytes = 18 },
            // f16 + u16 scales_h + 4 bytes scales_l + 128 bytes of indices
            .iq4_xs => .{ .block_elems = 256, .block_bytes = 136 },
            // 4 x UE4M3 scales (one per 16 elements) + 32 bytes of E2M1 nibbles
            .nvfp4 => .{ .block_elems = 64, .block_bytes = 36 },
            // f16 scale + 32 x (u8 idx, u8 sign) 8D codebook vectors (2.0625 bpw)
            .g8i8 => .{ .block_elems = 256, .block_bytes = 66 },
        };
    }

    /// Bytes taken by `n_elems` elements. `n_elems` must be a whole number of
    /// blocks, which holds for every tensor row ggml quantises.
    pub fn bytesFor(self: Format, n_elems: u64) u64 {
        const geom = self.geometry();
        std.debug.assert(n_elems % geom.block_elems == 0);
        return n_elems / geom.block_elems * geom.block_bytes;
    }

    /// How a tensor of this format is laid out in the weights arena.
    pub fn deviceLayout(self: Format) DeviceLayout {
        return switch (self) {
            .f32, .f16, .bf16, .q4_1, .nvfp4, .q5_k => .verbatim,
            .q4_k, .q6_k, .iq4_xs, .g8i8 => .repacked,
            .q8_0, .q5_0, .iq4_nl => .q8_0_rows,
        };
    }

    /// Bytes of `row_count` rows of `row_elems` elements in the weights arena.
    pub fn deviceBytes(self: Format, row_elems: u64, row_count: u64) u64 {
        return row_count * switch (self.deviceLayout()) {
            .verbatim, .repacked => self.bytesFor(row_elems),
            .q8_0_rows, .i8s16_rows, .i8s32_rows, .i8a32_rows => |layout| layout.rowBytes(row_elems),
        };
    }

    /// Average bits per weight, for reports.
    pub fn bitsPerWeight(self: Format) f64 {
        const geom = self.geometry();
        return @as(f64, @floatFromInt(@as(u32, geom.block_bytes) * 8)) / @as(f64, @floatFromInt(geom.block_elems));
    }
};

/// Layout of a tensor in the weights arena.
///
/// Formats without a kernel of their own yet are converted, when the arena is
/// filled, to rows of signed 8-bit weights followed by their scales. The
/// conversion keeps the exact integer weights and the exact scales of the
/// file; it costs bytes (8.5 to 10 bits per weight instead of 4.25 to 6.6),
/// which native kernels will give back (architecture.md section 15).
pub const DeviceLayout = enum {
    /// The bytes of the file.
    verbatim,
    /// Same byte size per row as the file (0 bytes overhead), repacked into
    /// coalesced structure-of-arrays order (`rowToDevice`) for wide `LDG.E.128`
    /// loads without misaligned shifts or redundant header/high-bit reads.
    repacked,
    /// Row: `n` weights (i8), then `n / 32` scales (F16).
    /// value = weight * scale. Q8_0, and losslessly Q5_0 and IQ4_NL.
    q8_0_rows,
    /// Row: `n` weights (i8), then `n / 16` scales (F32).
    /// value = scale * weight. Q6_K.
    i8s16_rows,
    /// Row: `n` weights (i8), then `n / 32` scales (F32).
    /// value = scale * weight. IQ4_XS.
    i8s32_rows,
    /// Row: `n` weights (i8, non-negative), then `n / 32` scales (F32), then
    /// `n / 32` minima (F32). value = scale * weight - minimum. Q4_K, Q5_K.
    i8a32_rows,

    /// Bytes of one row of `row_elems` elements. Not for `verbatim` or `repacked`.
    pub fn rowBytes(self: DeviceLayout, row_elems: u64) u64 {
        return switch (self) {
            .verbatim, .repacked => unreachable,
            .q8_0_rows => row_elems + row_elems / 32 * 2,
            .i8s16_rows => row_elems + row_elems / 16 * 4,
            .i8s32_rows => row_elems + row_elems / 32 * 4,
            .i8a32_rows => row_elems + row_elems / 32 * 8,
        };
    }

    /// Elements one scale covers. Not for `verbatim` or `repacked`.
    pub fn scalePeriod(self: DeviceLayout) u32 {
        return switch (self) {
            .verbatim, .repacked => unreachable,
            .i8s16_rows => 16,
            .q8_0_rows, .i8s32_rows, .i8a32_rows => 32,
        };
    }
};

/// Elements and bytes of one quantisation block.
pub const Geometry = struct {
    block_elems: u16,
    block_bytes: u16,
};

test "block geometry matches ggml" {
    try std.testing.expectEqual(@as(u64, 36), Format.nvfp4.bytesFor(64));
    try std.testing.expectEqual(@as(u64, 34 * 72), Format.q8_0.bytesFor(2304));
    try std.testing.expectEqual(@as(u64, 210 * 9), Format.q6_k.bytesFor(2304));
    try std.testing.expectEqual(@as(f64, 4.5), Format.nvfp4.bitsPerWeight());
    try std.testing.expectEqual(@as(f64, 4.25), Format.iq4_xs.bitsPerWeight());
    try std.testing.expectEqual(@as(f64, 5.5), Format.q5_0.bitsPerWeight());
}

test {
    _ = act;
    _ = float;
    _ = group;
    _ = nvfp4;
    _ = mxfp4;
    _ = q8_0;
    _ = rows;
    _ = q5_0;
    _ = iq4;
    _ = q6_k;
    _ = k_quants;
    _ = g8i8;
    _ = avx2;
    _ = unpack;
}

test "device layouts: sizes" {
    // Q8_0 keeps its size; IQ4_XS, Q4_K, Q5_K, Q6_K and NVFP4 stay verbatim; Q5_0 and IQ4_NL grow to q8_0_rows.
    try std.testing.expectEqual(Format.q8_0.bytesFor(2304), Format.q8_0.deviceBytes(2304, 1));
    try std.testing.expectEqual(@as(u64, 2448), Format.q5_0.deviceBytes(2304, 1));
    try std.testing.expectEqual(Format.q6_k.bytesFor(2304) * 2, Format.q6_k.deviceBytes(2304, 2));
    try std.testing.expectEqual(Format.iq4_xs.bytesFor(2304), Format.iq4_xs.deviceBytes(2304, 1));
    try std.testing.expectEqual(Format.q4_k.bytesFor(2304), Format.q4_k.deviceBytes(2304, 1));
    try std.testing.expectEqual(Format.q5_k.bytesFor(2304), Format.q5_k.deviceBytes(2304, 1));
    try std.testing.expectEqual(Format.nvfp4.bytesFor(2304) * 3, Format.nvfp4.deviceBytes(2304, 3));
    // Every row size in use keeps rows aligned for 32-bit word loads (and
    // for 128-bit ones except Q8_0-layout rows of 1152 elements: 1224 bytes).
    inline for (.{ 1152, 2304, 3072 }) |elems| {
        inline for (comptime std.enums.values(DeviceLayout)) |layout| {
            if (layout != .verbatim and layout != .repacked) try std.testing.expectEqual(@as(u64, 0), layout.rowBytes(elems) % 8);
        }
    }
}
