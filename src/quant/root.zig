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
/// Q8_0 layout, reference decoder, device layout and canonical row dot product.
pub const q8_0 = @import("q8_0.zig");
/// NVFP4 layout, reference decoder and canonical row dot product.
pub const nvfp4 = @import("nvfp4.zig");

/// Storage format of a tensor, on disk or on the device.
pub const Format = enum {
    f32,
    f16,
    bf16,
    q8_0,
    q5_0,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    nvfp4,

    /// Block geometry of the format.
    pub fn geometry(self: Format) Geometry {
        return switch (self) {
            .f32 => .{ .block_elems = 1, .block_bytes = 4 },
            .f16, .bf16 => .{ .block_elems = 1, .block_bytes = 2 },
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
        };
    }

    /// Bytes taken by `n_elems` elements. `n_elems` must be a whole number of
    /// blocks, which holds for every tensor row ggml quantises.
    pub fn bytesFor(self: Format, n_elems: u64) u64 {
        const geom = self.geometry();
        std.debug.assert(n_elems % geom.block_elems == 0);
        return n_elems / geom.block_elems * geom.block_bytes;
    }

    /// Whether rows are rearranged on the device (losslessly, in place in
    /// the weights arena), and how. `verbatim` keeps the file layout.
    pub fn deviceLayout(self: Format) DeviceLayout {
        return switch (self) {
            .q8_0 => .q8_0_rows,
            .f32, .f16, .bf16, .q5_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs, .nvfp4 => .verbatim,
        };
    }

    /// Average bits per weight, for reports.
    pub fn bitsPerWeight(self: Format) f64 {
        const geom = self.geometry();
        return @as(f64, @floatFromInt(@as(u32, geom.block_bytes) * 8)) / @as(f64, @floatFromInt(geom.block_elems));
    }
};

/// Layout of a tensor in the weights arena.
pub const DeviceLayout = enum {
    /// The bytes of the file.
    verbatim,
    /// Each row (`shape[0]` elements) rearranged by `q8_0.repackRow`.
    q8_0_rows,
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
    _ = q8_0;
}
