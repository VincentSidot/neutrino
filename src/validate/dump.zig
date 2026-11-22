//! Reader of reference dumps (format 1, written by `tools/refdump`): a
//! directory with `manifest.json`, `tensors.bin` and `logits.bin`.

const std = @import("std");

/// One dumped tensor, as listed in the manifest.
pub const Tensor = struct {
    /// Order of observation over the whole run.
    seq: u32,
    /// Index of the first token of the evaluation call that produced it.
    position: u32,
    /// Index of the node in its graph.
    node: u32,
    /// Name in the reference graph, e.g. `l_out-29`. Not unique.
    name: []const u8,
    /// Cache slot from the name's suffix, or -1.
    slot: i32,
    op: []const u8,
    /// `f32`, `f16`, `i32`, or the reference's own type name.
    dtype: []const u8,
    /// Dimensions, innermost first.
    shape: [4]u64,
    offset: u64,
    bytes: u64,

    /// Number of elements.
    pub fn elems(self: Tensor) u64 {
        return self.shape[0] * self.shape[1] * self.shape[2] * self.shape[3];
    }

    /// The name without its slot suffix: `l_out-29` gives `l_out`.
    pub fn baseName(self: Tensor) []const u8 {
        if (self.slot < 0) return self.name;
        const dash = std.mem.findScalarLast(u8, self.name, '-') orelse return self.name;
        return self.name[0..dash];
    }
};

/// Where the logits are and which positions they cover.
pub const Logits = struct {
    file: []const u8,
    dtype: []const u8,
    first_position: u32,
    positions: u32,
    vocab: u32,
};

/// Contents of `manifest.json`.
pub const Manifest = struct {
    format: u32,
    model_file: []const u8,
    header_sha256: []const u8,
    llama_cpp_commit: []const u8,
    backend: []const u8,
    /// `true`, `false` or `"partial"`.
    fusion: std.json.Value,
    flash_attn: bool,
    kv_type: []const u8,
    n_ctx: u32,
    mode: []const u8,
    taps: []const u8,
    tokens: []const i32,
    logits: Logits,
    tensors: []const Tensor,
};

/// Errors of `Dump.fromParts`.
pub const ParseError = std.json.ParseError(std.json.Scanner) || error{
    UnsupportedFormat,
    /// A tensor or the logits do not fit in the data given.
    Truncated,
    /// A tensor's size does not match its shape and type.
    InconsistentTensor,
};

/// Errors of `Dump.open`.
pub const OpenError = ParseError || std.Io.Dir.ReadFileAllocError || std.Io.Dir.OpenError;

/// Alignment of the tensor data, enough for any element type.
pub const data_alignment = 64;

/// A loaded dump. Owns its memory through an arena.
pub const Dump = struct {
    arena: *std.heap.ArenaAllocator,
    manifest: Manifest,
    tensors: []align(data_alignment) const u8,
    logits: []const f32,

    /// Reads a dump directory. Whole files are read: the reference set is
    /// kept small on purpose (under 1 GB in total).
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) OpenError!Dump {
        const arena = try gpa.create(std.heap.ArenaAllocator);
        errdefer gpa.destroy(arena);
        arena.* = .init(gpa);
        errdefer arena.deinit();
        const alloc = arena.allocator();

        var sub = try dir.openDir(io, path, .{});
        defer sub.close(io);
        const limit: std.Io.Limit = .limited(4 << 30);
        const manifest_text = try sub.readFileAlloc(io, "manifest.json", alloc, limit);
        const tensors = sub.readFileAllocOptions(io, "tensors.bin", alloc, limit, .fromByteUnits(data_alignment), null) catch |err| switch (err) {
            // A dump made without taps has no tensor file.
            error.FileNotFound => try alloc.alignedAlloc(u8, .fromByteUnits(data_alignment), 0),
            else => |other| return other,
        };
        const logits = try sub.readFileAllocOptions(io, "logits.bin", alloc, limit, .of(f32), null);
        return fromArena(arena, manifest_text, tensors, logits);
    }

    /// Builds a dump from the contents of its three files. The slices must
    /// outlive the dump; `deinit` frees only what this call allocated.
    pub fn fromParts(gpa: std.mem.Allocator, manifest_json: []const u8, tensors: []align(data_alignment) const u8, logits: []align(@alignOf(f32)) const u8) ParseError!Dump {
        const arena = try gpa.create(std.heap.ArenaAllocator);
        errdefer gpa.destroy(arena);
        arena.* = .init(gpa);
        errdefer arena.deinit();
        return fromArena(arena, manifest_json, tensors, logits);
    }

    fn fromArena(arena: *std.heap.ArenaAllocator, manifest_json: []const u8, tensors: []align(data_alignment) const u8, logits: []align(@alignOf(f32)) const u8) ParseError!Dump {
        const manifest = try std.json.parseFromSliceLeaky(Manifest, arena.allocator(), manifest_json, .{ .ignore_unknown_fields = true });
        if (manifest.format != 1) return error.UnsupportedFormat;
        for (manifest.tensors) |tensor| {
            if (tensor.offset + tensor.bytes > tensors.len) return error.Truncated;
            if (tensor.offset % data_alignment != 0) return error.InconsistentTensor;
            if (elemBytes(tensor.dtype)) |size| {
                if (tensor.bytes != tensor.elems() * size) return error.InconsistentTensor;
            }
        }
        const expected = @as(u64, manifest.logits.positions) * manifest.logits.vocab * @sizeOf(f32);
        if (logits.len < expected) return error.Truncated;
        return .{
            .arena = arena,
            .manifest = manifest,
            .tensors = tensors,
            .logits = std.mem.bytesAsSlice(f32, logits[0..expected]),
        };
    }

    /// Frees the dump.
    pub fn deinit(self: *Dump) void {
        const gpa = self.arena.child_allocator;
        self.arena.deinit();
        gpa.destroy(self.arena);
    }

    /// Raw bytes of a tensor.
    pub fn bytes(self: *const Dump, tensor: Tensor) []align(data_alignment) const u8 {
        return @alignCast(self.tensors[tensor.offset..][0..tensor.bytes]);
    }

    /// A tensor of dtype `f32`.
    pub fn floats(self: *const Dump, tensor: Tensor) []const f32 {
        std.debug.assert(std.mem.eql(u8, tensor.dtype, "f32"));
        return std.mem.bytesAsSlice(f32, self.bytes(tensor));
    }

    /// Logits of an absolute token position, or null if the dump lacks it.
    pub fn logitsAt(self: *const Dump, position: u32) ?[]const f32 {
        const info = self.manifest.logits;
        if (position < info.first_position or position - info.first_position >= info.positions) return null;
        return self.logits[@as(usize, position - info.first_position) * info.vocab ..][0..info.vocab];
    }
};

/// Element size of the dtypes whose layout we know.
pub fn elemBytes(dtype: []const u8) ?u64 {
    if (std.mem.eql(u8, dtype, "f32") or std.mem.eql(u8, dtype, "i32")) return 4;
    if (std.mem.eql(u8, dtype, "f16")) return 2;
    return null;
}

/// Test fixture: a dump of two positions and one named tap per position.
pub const fixture = struct {
    /// Manifest of the fixture.
    pub const manifest =
        \\{ "format": 1, "model_file": "toy.gguf", "header_sha256": "00", "llama_cpp_commit": "abc",
        \\  "backend": "cuda", "fusion": "partial", "flash_attn": true, "kv_type": "f16", "n_ctx": 16,
        \\  "mode": "decode", "taps": "named", "tokens": [5, 7], "extra_field": 1,
        \\  "logits": { "file": "logits.bin", "dtype": "f32", "first_position": 0, "positions": 2, "vocab": 3 },
        \\  "tensors": [
        \\    { "seq": 0, "position": 0, "node": 3, "name": "l_out-0", "slot": 0, "op": "ADD", "dtype": "f32", "shape": [4, 1, 1, 1], "offset": 0, "bytes": 16 },
        \\    { "seq": 1, "position": 0, "node": 9, "name": "ffn_moe_topk-0", "slot": 0, "op": "VIEW", "dtype": "i32", "shape": [2, 1, 1, 1], "offset": 64, "bytes": 8 },
        \\    { "seq": 2, "position": 1, "node": 3, "name": "l_out-0", "slot": 0, "op": "ADD", "dtype": "f32", "shape": [4, 1, 1, 1], "offset": 128, "bytes": 16 } ] }
    ;

    /// Tensor data of the fixture, with `scale` applied to the float taps.
    pub fn tensors(scale: f32) [192]u8 {
        var out: [192]u8 align(data_alignment) = @splat(0);
        const first = [_]f32{ 1 * scale, 2 * scale, 3 * scale, 4 * scale };
        const second = [_]f32{ -1 * scale, 0.5 * scale, 0, 8 * scale };
        @memcpy(out[0..16], std.mem.sliceAsBytes(&first));
        @memcpy(out[64..72], std.mem.sliceAsBytes(&[_]i32{ 7, 3 }));
        @memcpy(out[128..144], std.mem.sliceAsBytes(&second));
        return out;
    }

    /// Logits of the fixture: two positions over a vocabulary of three.
    pub const logits = [_]f32{ 0, 1, 2, 2, 1, 0 };
};

test "a dump parses and gives its tensors and logits" {
    const data: [192]u8 align(data_alignment) = fixture.tensors(1);
    var dump = try Dump.fromParts(std.testing.allocator, fixture.manifest, &data, std.mem.sliceAsBytes(&fixture.logits));
    defer dump.deinit();

    try std.testing.expectEqual(@as(usize, 3), dump.manifest.tensors.len);
    try std.testing.expectEqualStrings("partial", dump.manifest.fusion.string);
    const last = dump.manifest.tensors[2];
    try std.testing.expectEqualStrings("l_out", last.baseName());
    try std.testing.expectEqualSlices(f32, &.{ -1, 0.5, 0, 8 }, dump.floats(last));
    try std.testing.expectEqualSlices(f32, &.{ 2, 1, 0 }, dump.logitsAt(1).?);
    try std.testing.expect(dump.logitsAt(2) == null);
}

test "a dump whose data is too short or inconsistent is refused" {
    const data: [192]u8 align(data_alignment) = fixture.tensors(1);
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.Truncated, Dump.fromParts(gpa, fixture.manifest, data[0..128], std.mem.sliceAsBytes(&fixture.logits)));
    try std.testing.expectError(error.Truncated, Dump.fromParts(gpa, fixture.manifest, &data, std.mem.sliceAsBytes(fixture.logits[0..5])));

    const wrong_size = try std.mem.replaceOwned(u8, gpa, fixture.manifest, "\"offset\": 128, \"bytes\": 16", "\"offset\": 128, \"bytes\": 12");
    defer gpa.free(wrong_size);
    try std.testing.expectError(error.InconsistentTensor, Dump.fromParts(gpa, wrong_size, &data, std.mem.sliceAsBytes(&fixture.logits)));

    const wrong_format = try std.mem.replaceOwned(u8, gpa, fixture.manifest, "\"format\": 1", "\"format\": 2");
    defer gpa.free(wrong_format);
    try std.testing.expectError(error.UnsupportedFormat, Dump.fromParts(gpa, wrong_format, &data, std.mem.sliceAsBytes(&fixture.logits)));
}
