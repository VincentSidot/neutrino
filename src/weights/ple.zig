//! Host-resident Per-Layer N-Gram Embedding (PLE / Engram) table and hash.
//!
//! Qwen4 (`qwen4exp`) keeps a ~20.5B-parameter lookup table
//! (`per_layer_token_embd.weight`, ~11.5 GB in IQ4_NL) in a separate GGUF
//! shard. Each token reads only 16 tiny rows (8 bigram + 8 trigram heads,
//! 128 elements = 72 bytes each in IQ4_NL, 1.15 KiB total per token), so the
//! table stays on host storage / OS page cache and never occupies GPU VRAM.
//!
//! Hash semantics match llama.cpp `src/models/qwen4exp.cpp`
//! (`llm_graph_input_qwen4exp_ple::set_input`, commit 4e79b8616).

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const gguf = @import("gguf.zig");

/// Maximum n-gram order supported without heap allocation.
pub const max_ngram = 4;
/// Maximum total PLE hash heads (`(ngram_size - 1) * heads_per_ngram`).
pub const max_heads = 32;

/// Errors returned when loading PLE metadata from a GGUF header.
pub const ConfigError = gguf.LookupError || error{
    InvalidPleConfig,
};

/// Errors returned when opening a PLE shard file.
pub const OpenError = gguf.ParseFileError || error{
    MissingTensor,
    InvalidShape,
    UnsupportedFormat,
    DirectIoUnsupported,
};

/// Errors returned when reading rows from a PLE shard file.
pub const ReadError = std.Io.File.ReadPositionalError || error{
    RowOutOfRange,
    Truncated,
    DirectIoFailed,
};

/// Host-side storage backend for a PLE shard table.
pub const Mode = enum {
    /// Read-only `mmap` via the OS page cache (`~4-10 us` warm, sync faults when cold).
    mmap,
    /// Read-only `mmap` + `madvise(MADV_WILLNEED)` asynchronous page-cache warm-up
    /// (recommended on hosts with >= 32 GiB RAM).
    prefetch,
    /// Zero-RAM Linux `O_DIRECT` + `io_uring` parallel QD=16 backend (`~341 us`
    /// median directly from NVMe, 0 bytes of OS page cache).
    direct_uring,
};

/// PLE hashing parameters read from the main GGUF header (`<arch>.ple.*`).
pub const Config = struct {
    /// Largest n-gram order (3 for bigrams + trigrams).
    ngram_size: u32,
    /// Hash heads per n-gram order (8 -> 16 heads total for ngram_size = 3).
    heads_per_ngram: u32,
    /// Embedding dimension per head (128).
    head_dim: u32,
    /// Token id that resets the n-gram window (and stands in before position 0).
    eos_token_id: u32,
    /// Multiplicative hash constants `[0 .. ngram_size)`.
    multipliers: [max_ngram]u64 = @splat(0),
    /// Base row offset per head `[0 .. headCount())`.
    head_offsets: [max_heads]u64 = @splat(0),
    /// Prime bucket count per head `[0 .. headCount())`.
    head_vocab_sizes: [max_heads]u64 = @splat(0),

    /// Total number of hash heads `(ngram_size - 1) * heads_per_ngram`.
    pub fn headCount(self: Config) u32 {
        return (self.ngram_size - 1) * self.heads_per_ngram;
    }

    /// Total flattened embedding width (`headCount() * head_dim`).
    pub fn totalWidth(self: Config) u32 {
        return self.headCount() * self.head_dim;
    }

    /// Extracts PLE hashing parameters from the main GGUF header.
    pub fn fromHeader(header: *const gguf.Header) ConfigError!Config {
        const arch = try header.getString("general.architecture");
        var key_buf: [128]u8 = undefined;

        const ngram_size = try header.getInt(u32, try formatKey(&key_buf, arch, "ple.ngram_size"));
        const heads_per_ngram = try header.getInt(u32, try formatKey(&key_buf, arch, "ple.heads_per_ngram"));
        const head_dim = try header.getInt(u32, try formatKey(&key_buf, arch, "embedding_length_per_layer_input"));
        const eos_token_id = try header.getInt(u32, try formatKey(&key_buf, arch, "ple.eos_token_id"));
        if (ngram_size < 2 or ngram_size > max_ngram or heads_per_ngram == 0) return error.InvalidPleConfig;
        const n_heads = (ngram_size - 1) * heads_per_ngram;
        if (n_heads > max_heads or head_dim == 0) return error.InvalidPleConfig;

        var cfg: Config = .{
            .ngram_size = ngram_size,
            .heads_per_ngram = heads_per_ngram,
            .head_dim = head_dim,
            .eos_token_id = eos_token_id,
        };
        try readU64Array(header, try formatKey(&key_buf, arch, "ple.layer_multipliers"), cfg.multipliers[0..ngram_size]);
        try readU64Array(header, try formatKey(&key_buf, arch, "ple.head_offsets"), cfg.head_offsets[0..n_heads]);
        try readU64Array(header, try formatKey(&key_buf, arch, "ple.head_vocab_sizes"), cfg.head_vocab_sizes[0..n_heads]);
        for (cfg.head_vocab_sizes[0..n_heads]) |vocab| {
            if (vocab == 0) return error.InvalidPleConfig;
        }
        return cfg;
    }

    /// Computes the `headCount()` row indices for `tokens[pos]`, matching
    /// llama.cpp `llm_graph_input_qwen4exp_ple::set_input`:
    ///
    ///   mixed_n = (ctx[0] * m[0]) ^ ... ^ (ctx[n-1] * m[n-1])
    ///   row     = mixed_n % vocab[h] + offset[h]
    ///
    /// An EOS token in the predecessor window resets all earlier positions in
    /// the window to EOS; an EOS at `pos` itself does not cut its own context.
    pub fn hashRows(self: *const Config, tokens: []const u32, pos: usize, out: []u32) void {
        const n_heads = self.headCount();
        std.debug.assert(pos < tokens.len and out.len == n_heads);

        var ctx: [max_ngram]u64 = @splat(self.eos_token_id);
        ctx[0] = tokens[pos];
        var cut = false;
        for (1..self.ngram_size) |back| {
            if (cut or back > pos) {
                cut = true;
                ctx[back] = self.eos_token_id;
            } else {
                const tok = tokens[pos - back];
                if (tok == self.eos_token_id) {
                    cut = true;
                    ctx[back] = self.eos_token_id;
                } else {
                    ctx[back] = tok;
                }
            }
        }

        for (2..self.ngram_size + 1) |n| {
            var mixed: u64 = ctx[0] *% self.multipliers[0];
            for (1..n) |j| mixed ^= ctx[j] *% self.multipliers[j];
            const base = (n - 2) * self.heads_per_ngram;
            for (0..self.heads_per_ngram) |grp| {
                const head = base + grp;
                out[head] = @intCast(mixed % self.head_vocab_sizes[head] + self.head_offsets[head]);
            }
        }
    }
};

fn formatKey(buf: []u8, arch: []const u8, suffix: []const u8) ConfigError![]const u8 {
    return std.mem.print(buf, "{s}.{s}", .{ arch, suffix }) catch return error.InvalidPleConfig;
}

fn readU64Array(header: *const gguf.Header, key: []const u8, dest: []u64) ConfigError!void {
    const arr = try header.getArray(key);
    if (arr.len() != dest.len) return error.InvalidPleConfig;
    switch (arr) {
        .uint64 => |items| @memcpy(dest, items),
        .int64 => |items| for (items, dest) |v, *slot| {
            slot.* = std.math.cast(u64, v) orelse return error.OutOfRange;
        },
        .uint32 => |items| for (items, dest) |v, *slot| {
            slot.* = v;
        },
        .int32 => |items| for (items, dest) |v, *slot| {
            slot.* = std.math.cast(u64, v) orelse return error.OutOfRange;
        },
        else => return error.WrongType,
    }
}

const direct_page_bytes: usize = 4096;
/// Two 4 KiB pages per head so any row crossing a page boundary fits in one SQE.
const direct_slot_bytes: usize = 2 * direct_page_bytes;

const DirectUring = if (builtin.os.tag == .linux) struct {
    fd: std.os.linux.fd_t,
    ring: std.os.linux.IoUring,
    buf: []align(std.heap.page_size_min) u8,

    fn init(dir: std.Io.Dir, path: []const u8) OpenError!@This() {
        var path_buf: [std.posix.PATH_MAX]u8 = undefined;
        if (path.len >= path_buf.len) return error.DirectIoUnsupported;
        @memcpy(path_buf[0..path.len], path);
        path_buf[path.len] = 0;
        const path_z: [*:0]const u8 = @ptrCast(&path_buf);

        const open_rc = std.os.linux.openat(
            dir.handle,
            path_z,
            .{ .ACCMODE = .RDONLY, .DIRECT = true, .CLOEXEC = true },
            0,
        );
        if (std.os.linux.errno(open_rc) != .SUCCESS) return error.DirectIoUnsupported;
        const fd: std.os.linux.fd_t = @intCast(open_rc);
        errdefer _ = std.os.linux.close(fd);

        var ring = std.os.linux.IoUring.init(64, 0) catch return error.DirectIoUnsupported;
        errdefer ring.deinit();

        const buf = std.posix.mmap(
            null,
            max_heads * direct_slot_bytes,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        ) catch return error.DirectIoUnsupported;

        return .{ .fd = fd, .ring = ring, .buf = buf };
    }

    fn deinit(self: *@This()) void {
        std.posix.munmap(self.buf);
        self.ring.deinit();
        _ = std.os.linux.close(self.fd);
        self.* = undefined;
    }
} else struct {
    fn init(_: std.Io.Dir, _: []const u8) OpenError!@This() {
        return error.DirectIoUnsupported;
    }
    fn deinit(_: *@This()) void {
        // Non-Linux stub: no resources to release.
    }
};

/// Host-side lookup table backed by a GGUF shard file (`mmap`, `mmap` +
/// `MADV_WILLNEED`, or Linux 0-RAM `O_DIRECT` + `io_uring` QD=16, zero GPU VRAM).
pub const Table = struct {
    file: std.Io.File,
    /// Read-only memory map of `file` when using `.mmap` or `.prefetch`.
    mapped: ?[]align(std.heap.page_size_min) const u8 = null,
    /// Active 0-RAM `O_DIRECT` + `io_uring` backend when using `.direct_uring`.
    direct: ?DirectUring = null,
    /// Byte offset of row 0 in `file` (`header.data_offset + tensor.offset`).
    tensor_start: u64,
    /// Elements per row (`head_dim`, e.g. 128).
    head_dim: u32,
    /// Number of rows in the table (e.g. 160_003_584).
    row_count: u64,
    /// Encoded bytes per row in the file.
    row_bytes: u64,
    format: quant.Format,
    mode: Mode = .mmap,

    /// Opens `path` and locates `tensor_name` using the default `.mmap` backend.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, tensor_name: []const u8) OpenError!Table {
        return openWithMode(gpa, io, dir, path, tensor_name, .mmap);
    }

    /// Opens `path` and locates `tensor_name` with an explicit storage `mode`.
    /// Only the tiny shard header is parsed.
    pub fn openWithMode(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, tensor_name: []const u8, mode: Mode) OpenError!Table {
        var diag: gguf.Diagnostic = .{};
        var header = try gguf.parseFile(gpa, io, dir, path, &diag);
        defer header.deinit();

        const tensor = header.findTensor(tensor_name) orelse return error.MissingTensor;
        if (tensor.shape.len != 2) return error.InvalidShape;
        const head_dim = std.math.cast(u32, tensor.shape[0]) orelse return error.InvalidShape;
        const row_count = tensor.shape[1];
        if (head_dim == 0 or row_count == 0) return error.InvalidShape;
        switch (tensor.format) {
            .iq4_nl, .f16, .f32 => {},
            else => return error.UnsupportedFormat,
        }

        const file = try dir.openFile(io, path, .{});
        errdefer file.close(io);
        const tensor_start = header.data_offset + tensor.offset;
        const row_bytes = tensor.format.bytesFor(head_dim);

        var table: Table = .{
            .file = file,
            .mapped = null,
            .direct = null,
            .tensor_start = tensor_start,
            .head_dim = head_dim,
            .row_count = row_count,
            .row_bytes = row_bytes,
            .format = tensor.format,
            .mode = mode,
        };
        switch (mode) {
            .mmap => {
                table.mapped = mapReadOnly(file, tensor_start + row_count * row_bytes);
            },
            .prefetch => {
                table.mapped = mapReadOnly(file, tensor_start + row_count * row_bytes);
                table.prefetch();
            },
            .direct_uring => {
                table.direct = try DirectUring.init(dir, path);
            },
        }
        return table;
    }

    fn mapReadOnly(file: std.Io.File, need_bytes: u64) ?[]align(std.heap.page_size_min) const u8 {
        if (comptime builtin.os.tag != .linux) return null;
        const len = std.math.cast(usize, need_bytes) orelse return null;
        const ptr = std.posix.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0) catch return null;
        return ptr;
    }

    /// Asynchronously asks the OS to fault only the mapped PLE tensor byte range
    /// into the page cache (`MADV_WILLNEED`, no-op when unmapped or non-Linux).
    /// Bounding to `[tensor_start .. tensor_end)` avoids needlessly faulting
    /// preceding GPU weight tensors on single-file GGUFs.
    pub fn prefetch(self: *const Table) void {
        if (comptime builtin.os.tag != .linux) return;
        const mem = self.mapped orelse return;
        const start = std.math.cast(usize, self.tensor_start) orelse return;
        if (start >= mem.len) return;
        const table_bytes = std.math.cast(usize, self.row_count * self.row_bytes) orelse mem.len;
        const end = @min(mem.len, start +| table_bytes);
        const page_start = start & ~@as(usize, direct_page_bytes - 1);
        const len = end - page_start;
        if (len == 0) return;
        _ = std.os.linux.madvise(@constCast(mem.ptr + page_start), len, std.os.linux.MADV.WILLNEED);
    }

    /// Asynchronously prefetches only the pages backing `rows` (`MADV_WILLNEED`,
    /// no-op when unmapped or non-Linux).
    pub fn prefetchRows(self: *const Table, rows: []const u32) void {
        if (comptime builtin.os.tag != .linux) return;
        const mem = self.mapped orelse return;
        const row_len: usize = @intCast(self.row_bytes);
        for (rows) |row| {
            if (@as(u64, row) >= self.row_count) continue;
            const offset: usize = @intCast(self.tensor_start + @as(u64, row) * self.row_bytes);
            if (offset + row_len > mem.len) continue;
            const page_start = offset & ~@as(usize, direct_page_bytes - 1);
            const page_end = std.mem.alignForward(usize, offset + row_len, direct_page_bytes);
            const len = @min(page_end, mem.len) - page_start;
            _ = std.os.linux.madvise(@constCast(mem.ptr + page_start), len, std.os.linux.MADV.WILLNEED);
        }
    }

    /// Closes the backing file, unmaps any mapping, and releases any `io_uring`.
    pub fn close(self: *Table, io: std.Io) void {
        if (self.direct) |*dir_ring| dir_ring.deinit();
        if (comptime builtin.os.tag == .linux) {
            if (self.mapped) |mem| std.posix.munmap(mem);
        }
        self.file.close(io);
        self.* = undefined;
    }

    fn decodeRow(self: *const Table, raw: []const u8, dst: []f32) void {
        switch (self.format) {
            .iq4_nl => quant.iq4.dequantizeNl(raw, dst),
            .f16 => {
                for (dst, 0..) |*slot, elem| {
                    slot.* = @as(f16, @bitCast(std.mem.readInt(u16, raw[2 * elem ..][0..2], .little)));
                }
            },
            .f32 => {
                for (dst, 0..) |*slot, elem| {
                    slot.* = @bitCast(std.mem.readInt(u32, raw[4 * elem ..][0..4], .little));
                }
            },
            .bf16, .q4_1, .q8_0, .q5_0, .q4_k, .q5_k, .q6_k, .iq4_xs, .nvfp4 => unreachable,
        }
    }

    fn gatherDirect(self: *Table, rows: []const u32, out: []f32) ReadError!void {
        if (comptime builtin.os.tag != .linux) return error.DirectIoFailed;
        const dir_ring = &(self.direct.?);
        const row_len: usize = @intCast(self.row_bytes);
        std.debug.assert(rows.len <= max_heads and row_len <= direct_page_bytes);

        var in_pages: [max_heads]usize = undefined;
        for (rows, 0..) |row, idx| {
            if (@as(u64, row) >= self.row_count) return error.RowOutOfRange;
            const offset = self.tensor_start + @as(u64, row) * self.row_bytes;
            const aligned_off = offset & ~@as(u64, direct_page_bytes - 1);
            const in_page: usize = @intCast(offset - aligned_off);
            const read_len: usize = if (in_page + row_len > direct_page_bytes) direct_slot_bytes else direct_page_bytes;
            in_pages[idx] = in_page;
            _ = dir_ring.ring.read(
                idx,
                dir_ring.fd,
                .{ .buffer = dir_ring.buf[idx * direct_slot_bytes ..][0..read_len] },
                aligned_off,
            ) catch return error.DirectIoFailed;
        }

        const n_reqs: u32 = @intCast(rows.len);
        _ = dir_ring.ring.submit_and_wait(n_reqs) catch return error.DirectIoFailed;

        var cqes: [max_heads]std.os.linux.io_uring_cqe = undefined;
        var reaped: u32 = 0;
        var first_err: ?ReadError = null;
        // Drain every submitted CQE before returning an error so the ring stays synchronized (#57).
        while (reaped < n_reqs) {
            const got = dir_ring.ring.copy_cqes(cqes[0 .. n_reqs - reaped], n_reqs - reaped) catch return error.DirectIoFailed;
            for (cqes[0..got]) |cqe| {
                const idx: usize = @intCast(cqe.user_data);
                if (cqe.res < 0) {
                    if (first_err == null) first_err = error.DirectIoFailed;
                } else if (@as(usize, @intCast(cqe.res)) < in_pages[idx] + row_len) {
                    if (first_err == null) first_err = error.Truncated;
                }
            }
            reaped += got;
        }
        if (first_err) |err| return err;

        for (0..rows.len) |idx| {
            const raw = dir_ring.buf[idx * direct_slot_bytes + in_pages[idx] ..][0..row_len];
            self.decodeRow(raw, out[idx * self.head_dim ..][0..self.head_dim]);
        }
    }

    /// Reads and decodes `rows` into `out` (`rows.len * head_dim` floats),
    /// laid out head-major (`rows[h]` → `out[h * head_dim ..][0..head_dim]`).
    pub fn gather(self: *Table, io: std.Io, rows: []const u32, out: []f32) ReadError!void {
        std.debug.assert(out.len == rows.len * self.head_dim);
        if (self.direct != null) return self.gatherDirect(rows, out);

        // Up to 512 floats in F32 (2 KiB) fits on stack; Qwen4 IQ4_NL row is 72 B.
        var raw_buf: [2048]u8 = undefined;
        std.debug.assert(self.row_bytes <= raw_buf.len);
        const row_len: usize = @intCast(self.row_bytes);

        for (rows, 0..) |row, idx| {
            if (@as(u64, row) >= self.row_count) return error.RowOutOfRange;
            const offset = self.tensor_start + @as(u64, row) * self.row_bytes;
            const raw: []const u8 = if (self.mapped) |mem| blk: {
                const start: usize = @intCast(offset);
                if (start + row_len > mem.len) return error.Truncated;
                break :blk mem[start..][0..row_len];
            } else blk: {
                const slice = raw_buf[0..row_len];
                if (try self.file.readPositionalAll(io, slice, offset) != slice.len) return error.Truncated;
                break :blk slice;
            };
            self.decodeRow(raw, out[idx * self.head_dim ..][0..self.head_dim]);
        }
    }
};

test "hashRows: EOS window reset and multiplicative-XOR formula" {
    var cfg: Config = .{
        .ngram_size = 3,
        .heads_per_ngram = 2,
        .head_dim = 128,
        .eos_token_id = 999,
    };
    cfg.multipliers[0] = 3;
    cfg.multipliers[1] = 5;
    cfg.multipliers[2] = 7;
    cfg.head_vocab_sizes[0] = 101;
    cfg.head_vocab_sizes[1] = 103;
    cfg.head_vocab_sizes[2] = 107;
    cfg.head_vocab_sizes[3] = 109;
    cfg.head_offsets[0] = 0;
    cfg.head_offsets[1] = 101;
    cfg.head_offsets[2] = 204;
    cfg.head_offsets[3] = 311;

    // Position 0: both predecessors are EOS.
    const seq = [_]u32{ 10, 20, 999, 30, 40 };
    var rows: [4]u32 = undefined;
    cfg.hashRows(&seq, 0, &rows);
    const bi0 = (10 * 3) ^ (999 * 5);
    const tri0 = bi0 ^ (999 * 7);
    try std.testing.expectEqual(@as(u32, @intCast(bi0 % 101 + 0)), rows[0]);
    try std.testing.expectEqual(@as(u32, @intCast(bi0 % 103 + 101)), rows[1]);
    try std.testing.expectEqual(@as(u32, @intCast(tri0 % 107 + 204)), rows[2]);
    try std.testing.expectEqual(@as(u32, @intCast(tri0 % 109 + 311)), rows[3]);

    // Position 2 is EOS itself: its own predecessors (20, 10) are NOT cut.
    cfg.hashRows(&seq, 2, &rows);
    const bi2 = (999 * 3) ^ (20 * 5);
    const tri2 = bi2 ^ (10 * 7);
    try std.testing.expectEqual(@as(u32, @intCast(bi2 % 101 + 0)), rows[0]);
    try std.testing.expectEqual(@as(u32, @intCast(tri2 % 107 + 204)), rows[2]);

    // Position 3 follows EOS at pos 2: both predecessors reset to EOS.
    cfg.hashRows(&seq, 3, &rows);
    const bi3 = (30 * 3) ^ (999 * 5);
    const tri3 = bi3 ^ (999 * 7);
    try std.testing.expectEqual(@as(u32, @intCast(bi3 % 101 + 0)), rows[0]);
    try std.testing.expectEqual(@as(u32, @intCast(tri3 % 107 + 204)), rows[2]);

    // Position 4: predecessor 1 is 30, predecessor 2 is EOS (pos 2).
    cfg.hashRows(&seq, 4, &rows);
    const bi4 = (40 * 3) ^ (30 * 5);
    const tri4 = bi4 ^ (999 * 7);
    try std.testing.expectEqual(@as(u32, @intCast(bi4 % 101 + 0)), rows[0]);
    try std.testing.expectEqual(@as(u32, @intCast(tri4 % 107 + 204)), rows[2]);
}

test "Table direct_uring gather matches mmap bit for bit including page-crossing rows" {
    if (comptime builtin.os.tag != .linux) return;
    const io = std.testing.io;
    const gpa = std.testing.allocator;

    // Build a tiny synthetic f32 GGUF shard in the current directory's `.zig-cache`
    // (real ext4/btrfs filesystem so O_DIRECT works; falls back to skip if unsupported).
    const path = ".zig-cache/ple_direct_test.gguf";
    const head_dim: u32 = 16; // 64 bytes/row in f32
    const row_count: u64 = 200; // 12,800 bytes -> spans multiple 4 KiB pages
    const tensor_name = "ple.test";

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    // GGUF v3 header: magic, version=3, n_tensors=1, n_kv=0
    try buf.appendSlice(gpa, "GGUF");
    var tmp4: [4]u8 = undefined;
    var tmp8: [8]u8 = undefined;
    std.mem.writeInt(u32, &tmp4, 3, .little);
    try buf.appendSlice(gpa, &tmp4);
    std.mem.writeInt(u64, &tmp8, 1, .little);
    try buf.appendSlice(gpa, &tmp8);
    std.mem.writeInt(u64, &tmp8, 0, .little);
    try buf.appendSlice(gpa, &tmp8);
    // Tensor info: name, ndims=2, shape=[16, 200], type=0 (F32), offset=0
    std.mem.writeInt(u64, &tmp8, tensor_name.len, .little);
    try buf.appendSlice(gpa, &tmp8);
    try buf.appendSlice(gpa, tensor_name);
    std.mem.writeInt(u32, &tmp4, 2, .little);
    try buf.appendSlice(gpa, &tmp4);
    std.mem.writeInt(u64, &tmp8, head_dim, .little);
    try buf.appendSlice(gpa, &tmp8);
    std.mem.writeInt(u64, &tmp8, row_count, .little);
    try buf.appendSlice(gpa, &tmp8);
    std.mem.writeInt(u32, &tmp4, 0, .little);
    try buf.appendSlice(gpa, &tmp4);
    std.mem.writeInt(u64, &tmp8, 0, .little);
    try buf.appendSlice(gpa, &tmp8);
    // Pad header to 32-byte GGUF alignment (data_offset = 64 -> row 63 crosses 4096!)
    while (buf.items.len % 32 != 0) try buf.append(gpa, 0);
    for (0..row_count) |r| {
        for (0..head_dim) |c| {
            const val: f32 = @floatFromInt(r * 100 + c);
            std.mem.writeInt(u32, &tmp4, @bitCast(val), .little);
            try buf.appendSlice(gpa, &tmp4);
        }
    }
    // Pad file end to 4 KiB multiple for O_DIRECT tail safety.
    while (buf.items.len % 4096 != 0) try buf.append(gpa, 0);

    {
        const out_file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer out_file.close(io);
        try out_file.writePositionalAll(io, buf.items, 0);
    }
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var t_mmap = try Table.openWithMode(gpa, io, .cwd(), path, tensor_name, .prefetch);
    defer t_mmap.close(io);
    var t_direct = Table.openWithMode(gpa, io, .cwd(), path, tensor_name, .direct_uring) catch |err| switch (err) {
        error.DirectIoUnsupported => return,
        else => return err,
    };
    defer t_direct.close(io);

    // Include row 63 (straddles 4096-byte page boundary when data_offset == 64).
    const picks = [_]u32{ 0, 1, 62, 63, 64, 127, 128, 199 };
    var out_mmap: [picks.len * head_dim]f32 = undefined;
    var out_direct: [picks.len * head_dim]f32 = undefined;
    t_mmap.prefetchRows(&picks);
    try t_mmap.gather(io, &picks, &out_mmap);
    try t_direct.gather(io, &picks, &out_direct);
    try std.testing.expectEqualSlices(f32, &out_mmap, &out_direct);
}
