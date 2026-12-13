//! Multi-stack GGUF v3 checkpoint validator for **VoXtream3** (`#74`).
//!
//! Validates all four quantized `Q8_0` GGUF stacks in a VoXtream3 directory
//! (~330 MB total) plus `phoneme_vocab.json` using `weights.gguf`:
//! - `temp_former-q8_0.gguf` (`llama`, 12L, d=1024, 16Q/4KV, vocab=13324)
//! - `dep_former-q8_0.gguf` (`llama`, 2L, d=1024, 8Q/2KV, vocab=1024)
//! - `mog_head-q8_0.gguf` (`gemma2`, 3L, d=1024, ffn=4096)
//! - `mimi_decoder_transformer-q8_0.gguf` (`gptneox`, 8L, d=576, 9H, d_head=64)

const std = @import("std");
const weights = @import("weights");
const phonemizer = @import("phonemizer.zig");

const Allocator = std.mem.Allocator;
const gguf = weights.gguf;

/// Validated metadata & byte footprint of one VoXtream3 GGUF transformer stack.
pub const StackInfo = struct {
    arch: []u8,
    n_layers: u32,
    d_model: u32,
    ffn_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    rope_theta: f32,
    norm_eps: f32,
    data_offset: u64,
    weights_bytes: u64,
    tensor_count: u32,

    /// Releases owned `arch` string.
    pub fn deinit(self: *StackInfo, gpa: Allocator) void {
        gpa.free(self.arch);
        self.* = undefined;
    }
};

/// Complete validated VoXtream3 checkpoint descriptor (4 GGUF stacks + phoneme vocab).
pub const Voxtream3Manifest = struct {
    temp_former: StackInfo,
    dep_former: StackInfo,
    mog_head: StackInfo,
    mimi_transformer: StackInfo,
    vocab: phonemizer.PhonemeVocab,
    total_gguf_weights_bytes: u64,

    /// Releases all CPU metadata owned by this manifest.
    pub fn deinit(self: *Voxtream3Manifest, gpa: Allocator) void {
        self.temp_former.deinit(gpa);
        self.dep_former.deinit(gpa);
        self.mog_head.deinit(gpa);
        self.mimi_transformer.deinit(gpa);
        self.vocab.deinit();
        self.* = undefined;
    }
};

/// Errors returned while validating a VoXtream3 snapshot directory.
pub const Error = error{
    ArchMismatch,
    MissingMetadata,
    InvalidHyperParams,
    ReadFailed,
    OutOfMemory,
} || gguf.ParseFileError || phonemizer.Error;

/// Opens and validates the 4 VoXtream3 GGUF stacks + `phoneme_vocab.json` inside `model_dir`.
pub fn loadDir(gpa: Allocator, io: std.Io, model_dir: []const u8) Error!Voxtream3Manifest {
    var temp = try inspectStack(gpa, io, model_dir, "temp_former-q8_0.gguf", "llama");
    errdefer temp.deinit(gpa);
    var dep = try inspectStack(gpa, io, model_dir, "dep_former-q8_0.gguf", "llama");
    errdefer dep.deinit(gpa);
    var mog = try inspectStack(gpa, io, model_dir, "mog_head-q8_0.gguf", "gemma2");
    errdefer mog.deinit(gpa);
    var mimi = try inspectStack(gpa, io, model_dir, "mimi_decoder_transformer-q8_0.gguf", "gptneox");
    errdefer mimi.deinit(gpa);

    const vocab_path = try gpa.print("{s}/phoneme_vocab.json", .{model_dir});
    defer gpa.free(vocab_path);
    const raw_vocab = std.Io.Dir.cwd().readFileAlloc(io, vocab_path, gpa, .limited(256 * 1024)) catch return error.ReadFailed;
    defer gpa.free(raw_vocab);
    var vocab = try phonemizer.PhonemeVocab.parseJson(gpa, raw_vocab);
    errdefer vocab.deinit();

    const total = temp.weights_bytes + dep.weights_bytes + mog.weights_bytes + mimi.weights_bytes;
    return .{
        .temp_former = temp,
        .dep_former = dep,
        .mog_head = mog,
        .mimi_transformer = mimi,
        .vocab = vocab,
        .total_gguf_weights_bytes = total,
    };
}

fn inspectStack(
    gpa: Allocator,
    io: std.Io,
    dir: []const u8,
    filename: []const u8,
    expected_arch: []const u8,
) Error!StackInfo {
    const path = try gpa.print("{s}/{s}", .{ dir, filename });
    defer gpa.free(path);

    var diag: gguf.Diagnostic = .{};
    var header = try gguf.parseFile(gpa, io, std.Io.Dir.cwd(), path, &diag);
    defer header.deinit();

    const arch = header.getString("general.architecture") catch return error.MissingMetadata;
    if (!std.mem.eql(u8, arch, expected_arch)) return error.ArchMismatch;

    var kbuf: [64]u8 = undefined;
    const n_layers = header.getInt(u32, try keyFmt(&kbuf, "{s}.block_count", .{arch})) catch return error.MissingMetadata;
    const d_model = header.getInt(u32, try keyFmt(&kbuf, "{s}.embedding_length", .{arch})) catch return error.MissingMetadata;
    const ffn_dim = header.getInt(u32, try keyFmt(&kbuf, "{s}.feed_forward_length", .{arch})) catch return error.MissingMetadata;
    const n_heads = header.getInt(u32, try keyFmt(&kbuf, "{s}.attention.head_count", .{arch})) catch return error.MissingMetadata;
    const n_kv_heads = header.getInt(u32, try keyFmt(&kbuf, "{s}.attention.head_count_kv", .{arch})) catch n_heads;
    const head_dim = header.getInt(u32, try keyFmt(&kbuf, "{s}.attention.key_length", .{arch})) catch (d_model / n_heads);
    const vocab_size = header.getInt(u32, try keyFmt(&kbuf, "{s}.vocab_size", .{arch})) catch 0;
    const rope_theta: f32 = @floatCast(header.getFloat(try keyFmt(&kbuf, "{s}.rope.freq_base", .{arch})) catch 10000.0);

    const norm_eps_f64 = header.getFloat(try keyFmt(&kbuf, "{s}.attention.layer_norm_rms_epsilon", .{arch})) catch
        (header.getFloat(try keyFmt(&kbuf, "{s}.attention.layer_norm_epsilon", .{arch})) catch 1.0e-5);

    if (n_layers == 0 or d_model == 0 or n_heads == 0) return error.InvalidHyperParams;

    return .{
        .arch = try gpa.dupe(u8, arch),
        .n_layers = n_layers,
        .d_model = d_model,
        .ffn_dim = ffn_dim,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .vocab_size = vocab_size,
        .rope_theta = rope_theta,
        .norm_eps = @floatCast(norm_eps_f64),
        .data_offset = header.data_offset,
        .weights_bytes = header.file_size - header.data_offset,
        .tensor_count = @intCast(header.tensors.len),
    };
}

fn keyFmt(buf: *[64]u8, comptime fmt: []const u8, args: anytype) Error![]const u8 {
    return std.mem.print(buf, fmt, args) catch return error.MissingMetadata;
}

test "loadDir validates real VoXtream3 4-GGUF snapshot when present" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = "/home/vsidot/.cache/huggingface/hub/models--herimor--voxtream3/snapshots/85b52c66842b2b6547455be1c258a25d306b09b4";
    const probe_path = dir ++ "/temp_former-q8_0.gguf";
    const probe = std.Io.Dir.cwd().openFile(io, probe_path, .{ .mode = .read_only }) catch return;
    probe.close(io);

    var m = try loadDir(gpa, io, dir);
    defer m.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 12), m.temp_former.n_layers);
    try std.testing.expectEqual(@as(u32, 1024), m.temp_former.d_model);
    try std.testing.expectEqual(@as(u32, 2), m.dep_former.n_layers);
    try std.testing.expectEqual(@as(u32, 3), m.mog_head.n_layers);
    try std.testing.expectEqual(@as(u32, 8), m.mimi_transformer.n_layers);
    try std.testing.expectEqual(@as(u32, 576), m.mimi_transformer.d_model);
    try std.testing.expectEqual(@as(usize, 157), m.vocab.roots.len);
    // Combined 4-GGUF Q8_0 payload should be ~330 MB (< 360 MB).
    try std.testing.expect(m.total_gguf_weights_bytes > 300_000_000);
    try std.testing.expect(m.total_gguf_weights_bytes < 360_000_000);
}
