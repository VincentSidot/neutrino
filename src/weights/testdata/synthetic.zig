//! Builds small GGUF files in memory for the parser tests. Test-only: a writer
//! independent of the parser (it follows gguf.h directly), so that the parser
//! is not checked against itself.

const std = @import("std");
const quant = @import("quant");

const Allocator = std.mem.Allocator;

/// One tensor to put in the file.
pub const TensorSpec = struct {
    name: []const u8,
    /// ggml type id written to the file (need not be a `quant.Format`).
    ggml_type: u32,
    shape: []const u64,
    /// Bytes of data reserved for the tensor; offsets are packed from these.
    bytes: u64,
    /// Overrides the packed offset (relative to the data section).
    offset: ?u64 = null,
};

/// What to build.
pub const Spec = struct {
    alignment: u32,
    tensors: []const TensorSpec,
    /// Bytes appended after the last tensor, so that tests can move a tensor.
    slack: u64 = 0,
};

/// A built file and where its parts are.
pub const Built = struct {
    bytes: []u8,
    data_offset: u64,
    /// Data offsets actually written, per tensor.
    offsets: []u64,

    /// Frees the file.
    pub fn deinit(self: *Built, gpa: Allocator) void {
        gpa.free(self.bytes);
        gpa.free(self.offsets);
    }
};

/// Strings of the `tokenizer.ggml.tokens` array; tests patch one of them.
pub const tokens = [_][]const u8{ "<s>", "hello", "world", "zig" };

const Out = struct {
    list: std.ArrayList(u8) = .empty,
    gpa: Allocator,

    fn int(self: *Out, comptime T: type, value: T) Allocator.Error!void {
        var bytes: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &bytes, value, .little);
        try self.list.appendSlice(self.gpa, &bytes);
    }

    fn float(self: *Out, comptime T: type, value: T) Allocator.Error!void {
        try self.int(@Int(.unsigned, @bitSizeOf(T)), @bitCast(value));
    }

    fn string(self: *Out, text: []const u8) Allocator.Error!void {
        try self.int(u64, text.len);
        try self.list.appendSlice(self.gpa, text);
    }

    fn key(self: *Out, name: []const u8, value_type: u32) Allocator.Error!void {
        try self.string(name);
        try self.int(u32, value_type);
    }
};

/// Number of metadata keys written by `build`.
const kv_count = 14;

/// Builds a GGUF v3 file: fixed metadata covering every value type (nested
/// arrays included), then the tensors of `spec`, data filled with a pattern.
pub fn build(gpa: Allocator, spec: Spec) Allocator.Error!Built {
    var out: Out = .{ .gpa = gpa };
    errdefer out.list.deinit(gpa);

    try out.list.appendSlice(gpa, "GGUF");
    try out.int(u32, 3);
    try out.int(u64, spec.tensors.len);
    try out.int(u64, kv_count);

    // Type ids from gguf.h `enum gguf_type`.
    try out.key("general.architecture", 8);
    try out.string("toy");
    try out.key("general.alignment", 4);
    try out.int(u32, spec.alignment);
    try out.key("toy.block_count", 4);
    try out.int(u32, 3);
    try out.key("toy.u8", 0);
    try out.int(u8, 200);
    try out.key("toy.i8", 1);
    try out.int(i8, -5);
    try out.key("toy.u16", 2);
    try out.int(u16, 65000);
    try out.key("toy.i16", 3);
    try out.int(i16, -300);
    try out.key("toy.i32", 5);
    try out.int(i32, -70000);
    try out.key("toy.eps", 6);
    try out.float(f32, 1e-6);
    try out.key("toy.flag", 7);
    try out.int(u8, 1);
    try out.key("toy.u64", 10);
    try out.int(u64, 1 << 40);
    try out.key("toy.f64", 12);
    try out.float(f64, 0.125);
    // Array of strings.
    try out.key("tokenizer.ggml.tokens", 9);
    try out.int(u32, 8);
    try out.int(u64, tokens.len);
    for (tokens) |token| try out.string(token);
    // Array of arrays: [[1, 2], [3]] as int64.
    try out.key("toy.nested", 9);
    try out.int(u32, 9);
    try out.int(u64, 2);
    try out.int(u32, 11);
    try out.int(u64, 2);
    try out.int(i64, 1);
    try out.int(i64, 2);
    try out.int(u32, 11);
    try out.int(u64, 1);
    try out.int(i64, 3);

    const offsets = try gpa.alloc(u64, spec.tensors.len);
    errdefer gpa.free(offsets);
    var next: u64 = 0;
    var data_end: u64 = 0;
    for (spec.tensors, offsets) |tensor, *offset| {
        offset.* = tensor.offset orelse next;
        next = std.mem.alignForward(u64, offset.* + tensor.bytes, spec.alignment);
        data_end = @max(data_end, offset.* + tensor.bytes);
        try out.string(tensor.name);
        try out.int(u32, @intCast(tensor.shape.len));
        for (tensor.shape) |dim| try out.int(i64, @intCast(dim));
        try out.int(u32, tensor.ggml_type);
        try out.int(u64, offset.*);
    }

    const data_offset = std.mem.alignForward(u64, out.list.items.len, spec.alignment);
    // Non-zero padding, so the digest test sees that padding is hashed.
    try out.list.appendNTimes(gpa, 0xAA, data_offset - out.list.items.len);
    const data_len = data_end + spec.slack;
    try out.list.ensureUnusedCapacity(gpa, data_len);
    for (0..data_len) |index| out.list.appendAssumeCapacity(@truncate(index *% 31 +% 7));

    return .{ .bytes = try out.list.toOwnedSlice(gpa), .data_offset = data_offset, .offsets = offsets };
}

/// A tensor spec of a real format, its byte size derived from the shape.
pub fn tensorOf(name: []const u8, format: quant.Format, shape: []const u64, ggml_type: u32) TensorSpec {
    var elems: u64 = 1;
    for (shape) |dim| elems *= dim;
    return .{ .name = name, .ggml_type = ggml_type, .shape = shape, .bytes = format.bytesFor(elems) };
}
