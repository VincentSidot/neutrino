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

/// Errors of `readFromHeaderParallel`.
pub const ReadParallelError = ReadFromHeaderError || std.mem.Allocator.Error;

/// Errors of `readFromHeaderWithLoraParallel`.
pub const ReadLoraParallelError = ReadFromHeaderWithLoraError || std.mem.Allocator.Error;

/// Errors of `requantQ6ToSoaQ4Parallel`.
pub const RequantParallelError = ReadError || std.mem.Allocator.Error;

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
            .q4_1, .q8_0, .q5_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs, .nvfp4, .g8i8 => return error.UnsupportedMergeFormat,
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

/// Multi-threaded variant of `readFromHeader` (`#155`): validates all placements
/// upfront, splits large tensors into balanced row chunks, and reads/repacks in
/// parallel using thread-safe positional `pread`.
pub fn readFromHeaderParallel(
    gpa: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    header: *const gguf.Header,
    placements: []const model.resolve.Placed,
    arena: []u8,
) ReadParallelError!void {
    readFromHeaderWithLoraParallel(gpa, io, file, header, placements, arena, null) catch |err| switch (err) {
        error.OutOfMemory,
        error.TensorMissing,
        error.TensorFormatMismatch,
        error.TensorShapeMismatch,
        error.TensorBytesMismatch,
        error.Truncated,
        => |e| return e,
        else => |e| {
            if (@TypeOf(e) == ReadParallelError) return e;
            return error.Truncated;
        },
    };
}

/// Optional byte-level progress callback for multi-threaded GGUF arena loading (`#188`).
pub const ByteProgressHook = struct {
    ctx: *anyopaque,
    onBytesFn: *const fn (ctx: *anyopaque, done_bytes: u64, total_bytes: u64) void,

    /// Reports cumulative `done_bytes` read out of `total_bytes`.
    pub fn report(self: ByteProgressHook, done_bytes: u64, total_bytes: u64) void {
        self.onBytesFn(self.ctx, done_bytes, total_bytes);
    }
};

/// Multi-threaded variant of `readFromHeaderWithLora` (`#155`): resolves all
/// LoRA matches upfront on the calling thread (`MatchTracker` remains single-threaded),
/// then runs GGUF reads, load-time LoRA merges, and device-layout repacking in
/// parallel across `min(cpu_count, 12)` worker threads.
pub fn readFromHeaderWithLoraParallel(
    gpa: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    header: *const gguf.Header,
    placements: []const model.resolve.Placed,
    arena: []u8,
    lora_ctx: ?*LoraLoadContext,
) ReadLoraParallelError!void {
    return readFromHeaderWithLoraParallelProgress(gpa, io, file, header, placements, arena, lora_ctx, null);
}

/// Like `readFromHeaderWithLoraParallel`, reporting cumulative bytes read via `on_bytes` (`#188`).
pub fn readFromHeaderWithLoraParallelProgress(
    gpa: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    header: *const gguf.Header,
    placements: []const model.resolve.Placed,
    arena: []u8,
    lora_ctx: ?*LoraLoadContext,
    on_bytes: ?ByteProgressHook,
) ReadLoraParallelError!void {
    const RowTask = struct {
        placed_idx: usize,
        file_start: u64,
        row_start: u64,
        row_count: u64,
        pair: ?*const lora.LoraPair,
        in_transpose: ?lora.InputBlockTranspose,
    };

    var tasks: std.ArrayList(RowTask) = .empty;
    defer tasks.deinit(gpa);
    try tasks.ensureTotalCapacity(gpa, placements.len * 2);

    var total_bytes: u64 = 0;
    for (placements, 0..) |placed, pi| {
        const want = placed.tensor;
        const got = header.findTensor(want.name) orelse return error.TensorMissing;
        if (got.format != want.format) return error.TensorFormatMismatch;
        if (!std.mem.eql(u64, got.shape, want.shape)) return error.TensorShapeMismatch;
        if (got.bytes != want.bytes) return error.TensorBytesMismatch;
        total_bytes += got.bytes;

        const pair = if (lora_ctx) |ctx| ctx.tracker.take(want.name) else null;
        const in_transpose = if (pair != null and lora_ctx != null)
            lora.gdnInputTransposeFromGguf(header, lora_ctx.?.tracker.adapter.source_format, want.name, @intCast(want.shape[0]))
        else
            null;
        if (pair != null and lora_ctx != null) {
            if (lora_ctx.?.mode.resolve(want.format) != .loadtime) return error.UnsupportedMergeFormat;
            if (want.format.deviceLayout() == .verbatim) {
                switch (want.format) {
                    .f32, .f16, .bf16 => {},
                    .q4_1, .q8_0, .q5_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs, .nvfp4, .g8i8 => return error.UnsupportedMergeFormat,
                }
                if (in_transpose != null) return error.UnsupportedMergeFormat;
            } else if (want.format != .q8_0) {
                return error.UnsupportedMergeFormat;
            }
        }

        const file_start = header.data_offset + got.offset;
        const row_elems = want.shape[0];
        const file_row = want.format.bytesFor(row_elems);
        const rows = want.bytes / file_row;
        const target_chunk_bytes: u64 = if (pair != null) (2 << 20) else (8 << 20);
        const max_rows_per_task: u64 = if (pair != null)
            @max(@as(u64, 1), @min(@as(u64, 512), target_chunk_bytes / @max(file_row, 1)))
        else
            @max(@as(u64, 1), target_chunk_bytes / @max(file_row, 1));

        var r: u64 = 0;
        while (r < rows) {
            const cnt = @min(max_rows_per_task, rows - r);
            try tasks.append(gpa, .{
                .placed_idx = pi,
                .file_start = file_start,
                .row_start = r,
                .row_count = cnt,
                .pair = pair,
                .in_transpose = in_transpose,
            });
            r += cnt;
        }
    }
    if (tasks.items.len == 0) return;

    const hw = std.Thread.getCpuCount() catch 4;
    const n_threads: usize = if (total_bytes < (16 << 20) or tasks.items.len <= 1)
        1
    else
        @min(tasks.items.len, @min(hw, 12));

    const Shared = struct {
        gpa: std.mem.Allocator,
        io: std.Io,
        file: std.Io.File,
        placements: []const model.resolve.Placed,
        arena: []u8,
        tasks: []const RowTask,
        lora_scale: f32,
        a_scratch_len: usize,
        row_scratch_len: usize,
        next_idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        err_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        done_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        total_bytes: u64 = 0,
        on_bytes: ?ByteProgressHook = null,
        err_mu: std.Io.Mutex = .init,
        first_err: ?ReadLoraParallelError = null,

        fn recordErr(s: *@This(), err: ReadLoraParallelError) void {
            s.err_flag.store(true, .release);
            s.err_mu.lockUncancelable(s.io);
            if (s.first_err == null) s.first_err = err;
            s.err_mu.unlock(s.io);
        }

        fn worker(s: *@This()) void {
            const scratch = s.gpa.alloc(u8, 2 << 20) catch {
                s.recordErr(error.OutOfMemory);
                return;
            };
            defer s.gpa.free(scratch);
            const a_buf: []f32 = if (s.a_scratch_len > 0) (s.gpa.alloc(f32, s.a_scratch_len) catch {
                s.recordErr(error.OutOfMemory);
                return;
            }) else &.{};
            defer if (a_buf.len > 0) s.gpa.free(a_buf);
            const r_buf: []f32 = if (s.row_scratch_len > 0) (s.gpa.alloc(f32, s.row_scratch_len) catch {
                s.recordErr(error.OutOfMemory);
                return;
            }) else &.{};
            defer if (r_buf.len > 0) s.gpa.free(r_buf);

            while (!s.err_flag.load(.acquire)) {
                const ti = s.next_idx.fetchAdd(1, .monotonic);
                if (ti >= s.tasks.len) break;
                const t = s.tasks[ti];
                const placed = s.placements[t.placed_idx];
                runTask(s.io, s.file, placed, s.arena, t.file_start, t.row_start, t.row_count, t.pair, t.in_transpose, s.lora_scale, scratch, a_buf, r_buf) catch |err| {
                    s.recordErr(err);
                    return;
                };
                if (s.on_bytes) |cb| {
                    const row_bytes = placed.tensor.format.bytesFor(placed.tensor.shape[0]);
                    const task_bytes = t.row_count * row_bytes;
                    const done = s.done_bytes.fetchAdd(task_bytes, .monotonic) + task_bytes;
                    cb.report(done, s.total_bytes);
                }
            }
        }

        fn runTask(
            t_io: std.Io,
            t_file: std.Io.File,
            placed: model.resolve.Placed,
            t_arena: []u8,
            file_start: u64,
            row_start: u64,
            row_count: u64,
            pair_opt: ?*const lora.LoraPair,
            in_transpose: ?lora.InputBlockTranspose,
            lora_scale: f32,
            scratch: []u8,
            a_buf: []f32,
            r_buf: []f32,
        ) ReadFromHeaderWithLoraError!void {
            const tensor = placed.tensor;
            const dest = t_arena[placed.arena_offset..][0..placed.device_bytes];
            const row_elems = tensor.shape[0];
            const file_row = tensor.format.bytesFor(row_elems);

            if (tensor.format.deviceLayout() == .verbatim) {
                const byte_off = row_start * file_row;
                const byte_len = row_count * file_row;
                const dst_slice = dest[byte_off..][0..byte_len];
                if (try t_file.readPositionalAll(t_io, dst_slice, file_start + byte_off) != byte_len) return error.Truncated;
                if (pair_opt) |pair| {
                    const mdt: lora.MatrixDType = switch (tensor.format) {
                        .f32 => .f32,
                        .f16 => .f16,
                        .bf16 => .bf16,
                        .q4_1, .q8_0, .q5_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs, .nvfp4, .g8i8 => return error.UnsupportedMergeFormat,
                    };
                    try lora.mergeFloatRows(
                        pair,
                        lora_scale,
                        mdt,
                        dst_slice,
                        @intCast(row_start),
                        @intCast(row_count),
                        @intCast(row_elems),
                        a_buf,
                        r_buf,
                    );
                }
                return;
            }

            const device_row = tensor.format.deviceBytes(row_elems, 1);
            const per_read = @max(@as(u64, 1), scratch.len / file_row);
            var done: u64 = 0;
            while (done < row_count) {
                const count = @min(per_read, row_count - done);
                const cur_row = row_start + done;
                const chunk = scratch[0 .. count * file_row];
                if (try t_file.readPositionalAll(t_io, chunk, file_start + cur_row * file_row) != chunk.len) return error.Truncated;
                if (pair_opt) |pair| {
                    try lora.mergeGgufQ80Rows(
                        pair,
                        lora_scale,
                        in_transpose,
                        chunk,
                        @intCast(cur_row),
                        @intCast(count),
                        @intCast(row_elems),
                        a_buf,
                        r_buf,
                    );
                }
                for (0..count) |idx| {
                    quant.unpack.rowToDevice(tensor.format, chunk[idx * file_row ..][0..file_row], dest[(cur_row + idx) * device_row ..][0..device_row]);
                }
                done += count;
            }
        }
    };

    var shared: Shared = .{
        .gpa = gpa,
        .io = io,
        .file = file,
        .placements = placements,
        .arena = arena,
        .tasks = tasks.items,
        .lora_scale = if (lora_ctx) |c| c.scale else 0.0,
        .a_scratch_len = if (lora_ctx) |c| c.a_scratch.len else 0,
        .row_scratch_len = if (lora_ctx) |c| c.row_scratch.len else 0,
        .total_bytes = total_bytes,
        .on_bytes = on_bytes,
    };
    if (on_bytes) |cb| cb.report(0, total_bytes);

    var handles: [12]?std.Thread = @splat(null);
    var spawned: usize = 0;
    for (1..n_threads) |_| {
        handles[spawned] = std.Thread.spawn(.{}, Shared.worker, .{&shared}) catch null;
        if (handles[spawned] != null) spawned += 1;
    }
    shared.worker();
    for (handles[0..spawned]) |maybe_h| {
        if (maybe_h) |h| h.join();
    }
    if (shared.first_err) |err| return err;
}

/// Multi-threaded variant of `requantQ6ToSoaQ4` (`#155`): splits `rows` across
/// up to 12 CPU threads using thread-safe positional `pread`.
pub fn requantQ6ToSoaQ4Parallel(
    gpa: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    start: u64,
    dest: []u8,
    row_elems: usize,
    rows: u64,
) RequantParallelError!void {
    const hw = std.Thread.getCpuCount() catch 4;
    const chunk_rows: u64 = 1024;
    const n_chunks: usize = @intCast((rows + chunk_rows - 1) / chunk_rows);
    const n_threads: usize = if (rows < 2048 or n_chunks <= 1) 1 else @min(n_chunks, @min(hw, 12));

    const Shared = struct {
        gpa: std.mem.Allocator,
        io: std.Io,
        file: std.Io.File,
        start: u64,
        dest: []u8,
        row_elems: usize,
        rows: u64,
        next_chunk: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        n_chunks: usize,
        err_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        done_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        total_bytes: u64 = 0,
        on_bytes: ?ByteProgressHook = null,
        err_mu: std.Io.Mutex = .init,
        first_err: ?RequantParallelError = null,

        fn recordErr(s: *@This(), err: RequantParallelError) void {
            s.err_flag.store(true, .release);
            s.err_mu.lockUncancelable(s.io);
            if (s.first_err == null) s.first_err = err;
            s.err_mu.unlock(s.io);
        }

        fn worker(s: *@This()) void {
            const file_row: usize = @intCast(quant.Format.q6_k.bytesFor(s.row_elems));
            const device_row: usize = @intCast(quant.Format.q4_k.deviceBytes(s.row_elems, 1));
            const scratch = s.gpa.alloc(u8, @max(@as(usize, 1 << 20), file_row * 64)) catch {
                s.recordErr(error.OutOfMemory);
                return;
            };
            defer s.gpa.free(scratch);
            while (!s.err_flag.load(.acquire)) {
                const ci = s.next_chunk.fetchAdd(1, .monotonic);
                if (ci >= s.n_chunks) break;
                const row0: u64 = @as(u64, ci) * chunk_rows;
                const cnt: u64 = @min(chunk_rows, s.rows - row0);
                const dst_slice = s.dest[row0 * device_row ..][0 .. cnt * device_row];
                requantQ6ToSoaQ4(s.io, s.file, s.start + row0 * file_row, dst_slice, s.row_elems, cnt, scratch) catch |err| {
                    s.recordErr(err);
                    return;
                };
            }
        }
    };

    var shared: Shared = .{
        .gpa = gpa,
        .io = io,
        .file = file,
        .start = start,
        .dest = dest,
        .row_elems = row_elems,
        .rows = rows,
        .n_chunks = n_chunks,
    };

    var handles: [12]?std.Thread = @splat(null);
    var spawned: usize = 0;
    for (1..n_threads) |_| {
        handles[spawned] = std.Thread.spawn(.{}, Shared.worker, .{&shared}) catch null;
        if (handles[spawned] != null) spawned += 1;
    }
    shared.worker();
    for (handles[0..spawned]) |maybe_h| {
        if (maybe_h) |h| h.join();
    }
    if (shared.first_err) |err| return err;
}
