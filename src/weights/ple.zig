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
};

/// Errors returned when reading rows from a PLE shard file.
pub const ReadError = std.Io.File.ReadPositionalError || error{
    RowOutOfRange,
    Truncated,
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

/// Host-side lookup table backed by a GGUF shard file (`mmap` read-only through
/// the OS page cache with `pread` fallback, zero GPU VRAM).
pub const Table = struct {
    file: std.Io.File,
    /// Read-only memory map of `file` when supported by the OS (eliminates
    /// per-head `pread` syscalls during decode).
    mapped: ?[]align(std.heap.page_size_min) const u8 = null,
    /// Byte offset of row 0 in `file` (`header.data_offset + tensor.offset`).
    tensor_start: u64,
    /// Elements per row (`head_dim`, e.g. 128).
    head_dim: u32,
    /// Number of rows in the table (e.g. 160_003_584).
    row_count: u64,
    /// Encoded bytes per row in the file.
    row_bytes: u64,
    format: quant.Format,

    /// Opens `path` and locates `tensor_name` (typically
    /// `"per_layer_token_embd.weight"`). Only the tiny shard header is parsed.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, tensor_name: []const u8) OpenError!Table {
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
        const tensor_start = header.data_offset + tensor.offset;
        const row_bytes = tensor.format.bytesFor(head_dim);
        const mapped = mapReadOnly(file, tensor_start + row_count * row_bytes);
        return .{
            .file = file,
            .mapped = mapped,
            .tensor_start = tensor_start,
            .head_dim = head_dim,
            .row_count = row_count,
            .row_bytes = row_bytes,
            .format = tensor.format,
        };
    }

    fn mapReadOnly(file: std.Io.File, need_bytes: u64) ?[]align(std.heap.page_size_min) const u8 {
        if (comptime builtin.os.tag != .linux) return null;
        const len = std.math.cast(usize, need_bytes) orelse return null;
        const ptr = std.posix.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0) catch return null;
        return ptr;
    }

    /// Closes the backing file and unmaps it if mapped.
    pub fn close(self: *Table, io: std.Io) void {
        if (comptime builtin.os.tag == .linux) {
            if (self.mapped) |mem| std.posix.munmap(mem);
        }
        self.file.close(io);
        self.* = undefined;
    }

    /// Reads and decodes `rows` into `out` (`rows.len * head_dim` floats),
    /// laid out head-major (`rows[h]` → `out[h * head_dim ..][0..head_dim]`).
    pub fn gather(self: *const Table, io: std.Io, rows: []const u32, out: []f32) ReadError!void {
        std.debug.assert(out.len == rows.len * self.head_dim);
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
            const dst = out[idx * self.head_dim ..][0..self.head_dim];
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
                .bf16, .q8_0, .q5_0, .q4_k, .q5_k, .q6_k, .iq4_xs, .nvfp4 => unreachable,
            }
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
