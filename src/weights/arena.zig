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
/// device layout (`quant.Format.deviceLayout`): verbatim, or converted row by
/// row (`quant.unpack.rowToDevice`). `data_offset` is the start of the file's
/// tensor data section. `scratch` holds file bytes on their way to a converted
/// layout: any size from one row up, a few MiB to keep the reads large.
///
/// The caller checks the file against the profile first (`gguf.verify`):
/// offsets are trusted here.
pub fn read(io: std.Io, file: std.Io.File, data_offset: u64, placements: []const model.resolve.Placed, arena: []u8, scratch: []u8) ReadError!void {
    for (placements) |placed| {
        const tensor = placed.tensor;
        const dest = arena[placed.arena_offset..][0..placed.device_bytes];
        const start = data_offset + tensor.offset;
        if (tensor.format.deviceLayout() == .verbatim) {
            if (try file.readPositionalAll(io, dest, start) != dest.len) return error.Truncated;
            continue;
        }
        const row_elems = tensor.shape[0];
        const file_row = tensor.format.bytesFor(row_elems);
        const device_row = tensor.format.deviceBytes(row_elems, 1);
        const rows = tensor.bytes / file_row;
        const per_read = scratch.len / file_row;
        std.debug.assert(per_read != 0);
        var row: u64 = 0;
        while (row < rows) {
            const count = @min(per_read, rows - row);
            const chunk = scratch[0 .. count * file_row];
            if (try file.readPositionalAll(io, chunk, start + row * file_row) != chunk.len) return error.Truncated;
            for (0..count) |idx| {
                quant.unpack.rowToDevice(tensor.format, chunk[idx * file_row ..][0..file_row], dest[(row + idx) * device_row ..][0..device_row]);
            }
            row += count;
        }
    }
}

/// Reads one `Q6_K` matrix from `file` at byte offset `start` (`rows` rows of
/// `row_elems` elements) and requantizes it row by row into coalesced SoA
/// `Q4_K` device layout in `dest` (e.g. a full-vocab `Q4_K` MTP draft LM head).
pub fn requantQ6ToSoaQ4(io: std.Io, file: std.Io.File, start: u64, dest: []u8, row_elems: usize, rows: u64, scratch: []u8) ReadError!void {
    const file_row: usize = @intCast(quant.Format.q6_k.bytesFor(row_elems));
    const device_row: usize = @intCast(quant.Format.q4_k.deviceBytes(row_elems, 1));
    std.debug.assert(dest.len == rows * device_row and row_elems <= 4096);
    const per_read = scratch.len / file_row;
    std.debug.assert(per_read != 0);
    var f32_buf: [4096]f32 = undefined;
    var row: u64 = 0;
    while (row < rows) {
        const count = @min(per_read, rows - row);
        const chunk = scratch[0 .. count * file_row];
        if (try file.readPositionalAll(io, chunk, start + row * file_row) != chunk.len) return error.Truncated;
        for (0..count) |idx| {
            quant.q6_k.dequantize(chunk[idx * file_row ..][0..file_row], f32_buf[0..row_elems]);
            quant.k_quants.quantizeRowToSoaQ4(f32_buf[0..row_elems], dest[(row + idx) * device_row ..][0..device_row]);
        }
        row += count;
    }
}
