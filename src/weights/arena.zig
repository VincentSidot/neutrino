//! Fills a weights arena from a weights file: each tensor the model consumes
//! is copied verbatim from its place in the file to its place in the arena.

const std = @import("std");
const model = @import("model");

/// Errors of `read`.
pub const ReadError = std.Io.File.ReadPositionalError || error{
    /// The file ended inside a tensor.
    Truncated,
};

/// Copies the tensors of `placements` from `file` into `arena`. `data_offset`
/// is the start of the file's tensor data section. The caller checks the file
/// against the profile first (`gguf.verify`): offsets are trusted here.
pub fn read(io: std.Io, file: std.Io.File, data_offset: u64, placements: []const model.resolve.Placed, arena: []u8) ReadError!void {
    for (placements) |placed| {
        const dest = arena[placed.arena_offset..][0..placed.tensor.bytes];
        const got = try file.readPositionalAll(io, dest, data_offset + placed.tensor.offset);
        if (got != dest.len) return error.Truncated;
    }
}
