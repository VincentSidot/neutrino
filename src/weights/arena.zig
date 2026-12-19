//! Fills a weights arena from a weights file: each tensor the model consumes
//! is copied verbatim from its place in the file to its place in the arena.

const std = @import("std");
const quant = @import("quant");
const model = @import("model");
const gguf = @import("gguf.zig");
const lora = @import("lora.zig");

/// Errors of `read`.
pub const ReadError = std.Io.File.ReadPositionalError || error{
    /// The file ended inside a tensor.
    Truncated,
};

/// Errors of `readFromHeader`.
pub const ReadFromHeaderError = ReadError || error{
    TensorMissing,
    TensorFormatMismatch,
    TensorShapeMismatch,
    TensorBytesMismatch,
};

/// Errors of `readFromHeaderWithLora`.
pub const ReadFromHeaderWithLoraError = ReadFromHeaderError || lora.Error;

/// Optional load-time LoRA merge context passed to `readFromHeaderWithLora` (`#153`).
pub const LoraLoadContext = struct {
    tracker: *lora.MatchTracker,
    scale: f32,
    mode: lora.ApplyMode,
    /// Scratch buffer for decoded FP32 `A` (`>= max_rank * max_in_dim`), reused across tensors.
    a_scratch: []f32,
    /// Scratch buffer for one decoded FP32 row (`>= max_in_dim`).
    row_scratch: []f32,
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
        try readOne(io, file, data_offset + placed.tensor.offset, placed, arena, scratch);
    }
}

/// Like `read`, resolving each placement's file offset at runtime from a parsed
/// `gguf.Header` rather than trusting comptime profile offsets.
///
/// Enables loading any layout-compatible GGUF derivative (same architecture,
/// tensor formats, and shapes; arbitrary tensor ordering, offsets, or metadata)
/// validated via `gguf.verifyCompatible`.
pub fn readFromHeader(
    io: std.Io,
    file: std.Io.File,
    header: *const gguf.Header,
    placements: []const model.resolve.Placed,
    arena: []u8,
    scratch: []u8,
) ReadFromHeaderError!void {
    for (placements) |placed| {
        const want = placed.tensor;
        const got = header.findTensor(want.name) orelse return error.TensorMissing;
        if (got.format != want.format) return error.TensorFormatMismatch;
        if (!std.mem.eql(u64, got.shape, want.shape)) return error.TensorShapeMismatch;
        if (got.bytes != want.bytes) return error.TensorBytesMismatch;
        try readOne(io, file, header.data_offset + got.offset, placed, arena, scratch);
    }
}

/// Like `readFromHeader`, optionally merging matched load-time LoRA adapters into
/// `>= 8`-bit tensors (`Q8_0`, `F32`, `F16`, `BF16`) before device-layout packing (`#153`).
/// When `lora_ctx == null` this behaves identically to `readFromHeader`.
pub fn readFromHeaderWithLora(
    io: std.Io,
    file: std.Io.File,
    header: *const gguf.Header,
    placements: []const model.resolve.Placed,
    arena: []u8,
    scratch: []u8,
    lora_ctx: ?*LoraLoadContext,
) ReadFromHeaderWithLoraError!void {
    for (placements) |placed| {
        const want = placed.tensor;
        const got = header.findTensor(want.name) orelse return error.TensorMissing;
        if (got.format != want.format) return error.TensorFormatMismatch;
        if (!std.mem.eql(u64, got.shape, want.shape)) return error.TensorShapeMismatch;
        if (got.bytes != want.bytes) return error.TensorBytesMismatch;
        const pair = if (lora_ctx) |ctx| ctx.tracker.take(want.name) else null;
        if (pair == null) {
            try readOne(io, file, header.data_offset + got.offset, placed, arena, scratch);
        } else {
            try readOneWithLora(io, file, header, header.data_offset + got.offset, placed, arena, scratch, pair.?, lora_ctx.?);
        }
    }
}

fn readOneWithLora(
    io: std.Io,
    file: std.Io.File,
    header: *const gguf.Header,
    start: u64,
    placed: model.resolve.Placed,
    arena: []u8,
    scratch: []u8,
    pair: *const lora.LoraPair,
    ctx: *LoraLoadContext,
) ReadFromHeaderWithLoraError!void {
    const tensor = placed.tensor;
    if (ctx.mode.resolve(tensor.format) != .loadtime) {
        return error.UnsupportedMergeFormat;
    }
    const dest = arena[placed.arena_offset..][0..placed.device_bytes];
    const row_elems = tensor.shape[0];
    const file_row = tensor.format.bytesFor(row_elems);
    const rows = tensor.bytes / file_row;
    const in_transpose = lora.gdnInputTransposeFromGguf(
        header,
        ctx.tracker.adapter.source_format,
        tensor.name,
        @intCast(row_elems),
    );

    if (tensor.format.deviceLayout() == .verbatim) {
        if (try file.readPositionalAll(io, dest, start) != dest.len) return error.Truncated;
        const mdt: lora.MatrixDType = switch (tensor.format) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            .q4_1, .q8_0, .q5_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs, .nvfp4 => return error.UnsupportedMergeFormat,
        };
        if (in_transpose != null) return error.UnsupportedMergeFormat;
        try lora.mergeFloatRows(
            pair,
            ctx.scale,
            mdt,
            dest,
            0,
            @intCast(rows),
            @intCast(row_elems),
            ctx.a_scratch,
            ctx.row_scratch,
        );
        return;
    }

    if (tensor.format != .q8_0) return error.UnsupportedMergeFormat;
    const device_row = tensor.format.deviceBytes(row_elems, 1);
    const per_read = scratch.len / file_row;
    std.debug.assert(per_read != 0);
    var row: u64 = 0;
    while (row < rows) {
        const count = @min(per_read, rows - row);
        const chunk = scratch[0 .. count * file_row];
        if (try file.readPositionalAll(io, chunk, start + row * file_row) != chunk.len) return error.Truncated;
        try lora.mergeGgufQ80Rows(
            pair,
            ctx.scale,
            in_transpose,
            chunk,
            @intCast(row),
            @intCast(count),
            @intCast(row_elems),
            ctx.a_scratch,
            ctx.row_scratch,
        );
        for (0..count) |idx| {
            quant.unpack.rowToDevice(tensor.format, chunk[idx * file_row ..][0..file_row], dest[(row + idx) * device_row ..][0..device_row]);
        }
        row += count;
    }
}

fn readOne(
    io: std.Io,
    file: std.Io.File,
    start: u64,
    placed: model.resolve.Placed,
    arena: []u8,
    scratch: []u8,
) ReadError!void {
    const tensor = placed.tensor;
    const dest = arena[placed.arena_offset..][0..placed.device_bytes];
    if (tensor.format.deviceLayout() == .verbatim) {
        if (try file.readPositionalAll(io, dest, start) != dest.len) return error.Truncated;
        return;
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
