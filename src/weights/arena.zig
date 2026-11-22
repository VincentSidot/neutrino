//! Fills a weights arena from a weights file: each tensor the model consumes
//! is copied verbatim from its place in the file to its place in the arena.

const std = @import("std");
const quant = @import("quant");
const model = @import("model");

/// Errors of `read`.
pub const ReadError = std.Io.File.ReadPositionalError || error{
    /// The file ended inside a tensor.
    Truncated,
};

/// Copies the tensors of `placements` from `file` into `arena`, each in its
/// device layout (`quant.Format.deviceLayout`). `data_offset` is the start of
/// the file's tensor data section. The caller checks the file against the
/// profile first (`gguf.verify`): offsets are trusted here.
pub fn read(io: std.Io, file: std.Io.File, data_offset: u64, placements: []const model.resolve.Placed, arena: []u8) ReadError!void {
    for (placements) |placed| {
        const dest = arena[placed.arena_offset..][0..placed.tensor.bytes];
        const got = try file.readPositionalAll(io, dest, data_offset + placed.tensor.offset);
        if (got != dest.len) return error.Truncated;
        toDeviceLayout(placed.tensor, dest);
    }
}

/// Rearranges a tensor's bytes from the file layout to its device layout, in
/// place.
pub fn toDeviceLayout(tensor: model.profile.Tensor, bytes: []u8) void {
    switch (tensor.format.deviceLayout()) {
        .verbatim => {},
        .q8_0_rows => {
            const row_bytes = quant.Format.q8_0.bytesFor(tensor.shape[0]);
            // The longest row in use is 3072 elements (3264 bytes).
            var scratch: [8192]u8 = undefined;
            std.debug.assert(row_bytes <= scratch.len);
            var offset: usize = 0;
            while (offset < bytes.len) : (offset += row_bytes) {
                const row = bytes[offset..][0..row_bytes];
                @memcpy(scratch[0..row_bytes], row);
                quant.q8_0.repackRow(scratch[0..row_bytes], row);
            }
        },
    }
}
