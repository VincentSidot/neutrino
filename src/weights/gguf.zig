//! GGUF header parser: metadata key/values and the tensor directory.
//!
//! Only the header is read, in one streaming pass: the tensor data section is
//! never touched (the Inkling file is 15.7 GB, its header 12 MB, most of it a
//! 200k-entry token array and a 424k-entry merge list). The same pass hashes the
//! bytes `[0, data_offset)` for the profile digest (architecture.md §4.3).
//!
//! Layout and validation rules follow llama.cpp `ggml/src/gguf.cpp` and
//! `ggml/include/gguf.h` (690b87d88): little-endian, v3, strings are a u64
//! length followed by bytes, `general.alignment` must be a power-of-two u32.

const std = @import("std");
const quant = @import("quant");
const model = @import("model");

const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// File magic, the first four bytes.
pub const magic = "GGUF";
/// The only version accepted. v2 has the same layout, but nothing we load is
/// v2 and accepting it would be untested.
pub const supported_version: u32 = 3;
/// Alignment of the data section when `general.alignment` is absent
/// (`GGUF_DEFAULT_ALIGNMENT`).
pub const default_alignment: u32 = 32;
/// `GGML_MAX_DIMS`.
pub const max_dims = 4;
/// `GGML_MAX_NAME`: gguf.cpp rejects names of this length or longer.
pub const max_name_len = 64;
/// gguf.cpp rejects arrays of arrays outright and gguf-py accepts any depth;
/// we accept a little nesting but bound the recursion.
pub const max_array_depth = 8;

/// GGUF metadata value types (`enum gguf_type`). Names follow gguf.h, except
/// `boolean`, since `bool` would shadow the primitive.
pub const ValueType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    boolean = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
};

/// One metadata value.
pub const Value = union(ValueType) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    boolean: bool,
    string: []const u8,
    array: Array,
    uint64: u64,
    int64: i64,
    float64: f64,
};

/// A metadata array: one typed slice per element type. Arrays of arrays nest.
pub const Array = union(ValueType) {
    uint8: []const u8,
    int8: []const i8,
    uint16: []const u16,
    int16: []const i16,
    uint32: []const u32,
    int32: []const i32,
    float32: []const f32,
    boolean: []const bool,
    string: []const []const u8,
    array: []const Array,
    uint64: []const u64,
    int64: []const i64,
    float64: []const f64,

    /// Number of elements.
    pub fn len(self: Array) usize {
        return switch (self) {
            inline else => |items| items.len,
        };
    }
};

/// Errors of `parse`.
pub const ParseError = error{
    BadMagic,
    UnsupportedVersion,
    /// The file ends inside the header.
    EndOfStream,
    /// The underlying reader failed (I/O error).
    ReadFailed,
    OutOfMemory,
    /// A count or a length cannot fit in the rest of the file.
    LengthTooLarge,
    InvalidValueType,
    ArrayTooDeep,
    EmptyKey,
    DuplicateKey,
    /// `general.alignment` is not a u32, or not a power of two.
    InvalidAlignment,
    TensorNameTooLong,
    DuplicateTensorName,
    TooManyDims,
    NegativeDim,
    ShapeOverflow,
    /// The ggml type has no `quant.Format` member. The diagnostic names the
    /// tensor and the type id.
    UnsupportedTensorType,
    /// The first dimension is not a whole number of quantisation blocks.
    RowNotBlockAligned,
    MisalignedTensorOffset,
    OverlappingTensors,
    /// A tensor ends past the end of the file.
    TensorOutOfFile,
};

/// Errors of the metadata accessors.
pub const LookupError = error{
    MissingKey,
    /// The value exists but has another type.
    WrongType,
    /// An integer value does not fit the requested type.
    OutOfRange,
};

/// Errors of `verify` and `verifyCompatible`.
pub const VerifyError = error{
    ArchMismatch,
    DataOffsetMismatch,
    TensorCountMismatch,
    /// A tensor required by the model layout is absent from the GGUF header.
    TensorMissing,
    TensorNameMismatch,
    TensorFormatMismatch,
    TensorShapeMismatch,
    TensorOffsetMismatch,
    TensorBytesMismatch,
    /// The header bytes differ from the ones the profile was generated from,
    /// although every tensor matches: some metadata changed.
    DigestMismatch,
};

/// Errors of `parseFile`.
pub const ParseFileError = ParseError || std.Io.File.OpenError || std.Io.File.LengthError;

/// Where and on what a parse or verification failed. Errors carry no payload
/// in Zig, so callers that want to report "tensor X has type 2" pass one.
pub const Diagnostic = struct {
    /// Byte position in the file where the error was detected (parse only).
    pos: u64 = 0,
    /// Index of the tensor involved, in file order.
    tensor_index: ?usize = null,
    /// ggml type id involved (`UnsupportedTensorType`).
    ggml_type: ?u32 = null,
    /// Name of the key or tensor involved, truncated to the buffer.
    subject_buf: [max_name_len]u8 = undefined,
    subject_len: usize = 0,

    /// Name of the key or tensor involved, empty if none.
    pub fn subject(self: *const Diagnostic) []const u8 {
        return self.subject_buf[0..self.subject_len];
    }

    /// Sets the diagnostic subject key or tensor name (truncated to `max_name_len`).
    pub fn setSubject(self: *Diagnostic, name: []const u8) void {
        self.subject_len = @min(name.len, self.subject_buf.len);
        @memcpy(self.subject_buf[0..self.subject_len], name[0..self.subject_len]);
    }

    /// Writes a one-line description, for error messages.
    pub fn format(self: *const Diagnostic, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("at byte {d}", .{self.pos});
        if (self.tensor_index) |index| try writer.print(", tensor #{d}", .{index});
        if (self.subject_len > 0) try writer.print(" '{s}'", .{self.subject()});
        if (self.ggml_type) |id| try writer.print(", ggml type {d}", .{id});
    }
};

/// ggml type id (`enum ggml_type`, ggml/include/ggml.h at 690b87d88) of a
/// format. Exhaustive: a new `quant.Format` member must be given its id here.
pub fn ggmlTypeOf(format: quant.Format) u32 {
    return switch (format) {
        .f32 => 0,
        .f16 => 1,
        .q4_1 => 3,
        .q5_0 => 6,
        .q8_0 => 8,
        .q4_k => 12,
        .q5_k => 13,
        .q6_k => 14,
        .iq4_nl => 20,
        .iq4_xs => 23,
        .bf16 => 30,
        .nvfp4 => 40,
        .g8i8 => 41,
    };
}

/// Format of a ggml type id, or null if `quant.Format` has no such member.
pub fn formatOf(ggml_type: u32) ?quant.Format {
    inline for (comptime std.enums.values(quant.Format)) |format| {
        if (ggmlTypeOf(format) == ggml_type) return format;
    }
    return null;
}

/// File byte range of a top-level `uint8` metadata array (e.g. `audiocpp.embedded_files.data`, `#166`).
pub const ByteRange = struct {
    offset: u64,
    len: u64,
};

/// A parsed GGUF header. Owns its memory; release it with `deinit`.
pub const Header = struct {
    arena: std.heap.ArenaAllocator,
    version: u32,
    alignment: u32,
    /// Absolute offset of the tensor data section.
    data_offset: u64,
    /// Size of the whole file, as given to `parse`.
    file_size: u64,
    /// Metadata in file order.
    metadata: std.array_hash_map.String(Value),
    /// File byte ranges for top-level `uint8` metadata arrays (`#166`).
    byte_array_ranges: std.StringHashMapUnmanaged(ByteRange) = .empty,
    /// Tensor directory in file order; offsets are relative to `data_offset`.
    tensors: []const model.profile.Tensor,
    /// SHA-256 of the file bytes `[0, data_offset)`.
    sha256: [Sha256.digest_length]u8,
    /// Same digest, lower-case hex.
    sha256_hex: []const u8,

    /// Frees everything the header owns, including every slice it returned.
    pub fn deinit(self: *Header) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Raw metadata value, or null if the key is absent.
    pub fn get(self: *const Header, key: []const u8) ?Value {
        return self.metadata.get(key);
    }

    /// Returns the raw file byte range `(offset, len)` of a top-level `uint8` metadata array, if present (`#166`).
    pub fn findByteArrayRange(self: *const Header, key: []const u8) ?ByteRange {
        return self.byte_array_ranges.get(key);
    }

    /// Integer metadata value converted to `T`. Accepts any GGUF integer type,
    /// since writers are not consistent (gguf-py writes `int32` head counts and
    /// `uint32` block counts).
    pub fn getInt(self: *const Header, comptime T: type, key: []const u8) LookupError!T {
        const value = self.get(key) orelse return error.MissingKey;
        return switch (value) {
            inline .uint8, .int8, .uint16, .int16, .uint32, .int32, .uint64, .int64 => |int| std.math.cast(T, int) orelse error.OutOfRange,
            else => error.WrongType,
        };
    }

    /// Float metadata value, from either float type.
    pub fn getFloat(self: *const Header, key: []const u8) LookupError!f64 {
        const value = self.get(key) orelse return error.MissingKey;
        return switch (value) {
            .float32 => |float| float,
            .float64 => |float| float,
            else => error.WrongType,
        };
    }

    /// Boolean metadata value.
    pub fn getBool(self: *const Header, key: []const u8) LookupError!bool {
        const value = self.get(key) orelse return error.MissingKey;
        return switch (value) {
            .boolean => |flag| flag,
            else => error.WrongType,
        };
    }

    /// String metadata value. Owned by the header.
    pub fn getString(self: *const Header, key: []const u8) LookupError![]const u8 {
        const value = self.get(key) orelse return error.MissingKey;
        return switch (value) {
            .string => |text| text,
            else => error.WrongType,
        };
    }

    /// Array metadata value. Owned by the header.
    pub fn getArray(self: *const Header, key: []const u8) LookupError!Array {
        const value = self.get(key) orelse return error.MissingKey;
        return switch (value) {
            .array => |array| array,
            else => error.WrongType,
        };
    }

    /// Looks a tensor up by name (linear).
    pub fn findTensor(self: *const Header, name: []const u8) ?model.profile.Tensor {
        for (self.tensors) |tensor| {
            if (std.mem.eql(u8, tensor.name, name)) return tensor;
        }
        return null;
    }

    /// The profile of this file. `file_name` is informative (the base name of
    /// the file). The result borrows from the header and from `file_name`.
    pub fn profile(self: *const Header, file_name: []const u8) LookupError!model.Profile {
        return .{
            .arch = try self.getString("general.architecture"),
            .file = file_name,
            .header_sha256 = self.sha256_hex,
            .data_offset = self.data_offset,
            .tensors = self.tensors,
        };
    }
};

/// Parses a GGUF header from `reader`, which must be positioned at the start
/// of the file. `file_size` is the size of the whole file: every count and
/// length is checked against it before anything is allocated, and tensors must
/// end within it. Reads exactly `data_offset` bytes. `gpa` backs the header's
/// arena and a little scratch memory.
pub fn parse(gpa: Allocator, reader: *std.Io.Reader, file_size: u64, diag: ?*Diagnostic) ParseError!Header {
    var local_diag: Diagnostic = .{};
    const out_diag = diag orelse &local_diag;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    var parser: Parser = .{
        .reader = reader,
        .arena = arena.allocator(),
        .file_size = file_size,
        .diag = out_diag,
    };
    var header = try parser.run(gpa);
    header.arena = arena;
    return header;
}

/// Opens `path` (relative to `dir`) and parses its header with a buffered
/// streaming reader. See `parse`.
pub fn parseFile(gpa: Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, diag: ?*Diagnostic) ParseFileError!Header {
    const file = try dir.openFile(io, path, .{});
    defer file.close(io);
    const file_size = try file.length(io);
    // 1 MiB: the 12 MB Inkling header then takes a dozen reads.
    const buffer = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(buffer);
    var file_reader = file.readerStreaming(io, buffer);
    return parse(gpa, &file_reader.interface, file_size, diag);
}

/// Checks that a parsed file matches a profile: same tensors (name, format,
/// shape, offset, bytes, in file order), same data offset, same architecture,
/// then the same header digest. Tensors are compared before the digest so that
/// a changed tensor is reported as such rather than as a digest mismatch; the
/// digest then catches any change to the metadata. This is what the loader
/// calls before anything reaches the GPU.
pub fn verify(header: *const Header, expected: model.Profile, diag: ?*Diagnostic) VerifyError!void {
    var local_diag: Diagnostic = .{};
    const out_diag = diag orelse &local_diag;
    if (header.data_offset != expected.data_offset) return error.DataOffsetMismatch;
    if (header.tensors.len != expected.tensors.len) return error.TensorCountMismatch;
    for (header.tensors, expected.tensors, 0..) |got, want, index| {
        out_diag.tensor_index = index;
        out_diag.setSubject(want.name);
        if (!std.mem.eql(u8, got.name, want.name)) return error.TensorNameMismatch;
        if (got.format != want.format) return error.TensorFormatMismatch;
        if (!std.mem.eql(u64, got.shape, want.shape)) return error.TensorShapeMismatch;
        if (got.offset != want.offset) return error.TensorOffsetMismatch;
        if (got.bytes != want.bytes) return error.TensorBytesMismatch;
    }
    out_diag.tensor_index = null;
    out_diag.subject_len = 0;
    const arch = header.getString("general.architecture") catch return error.ArchMismatch;
    if (!std.mem.eql(u8, arch, expected.arch)) return error.ArchMismatch;
    if (!std.ascii.eqlIgnoreCase(header.sha256_hex, expected.header_sha256)) return error.DigestMismatch;
}

/// Checks that a parsed file is layout-compatible with a compiled model's
/// `placements`: same architecture, and every consumed tensor exists in
/// `header` with the exact same format, shape, and byte size.
///
/// Unlike `verify`, this ignores `data_offset`, tensor file ordering, tensor
/// file offsets, extra unused tensors (e.g. an embedded PLE table), and
/// `header_sha256`, allowing fine-tuned derivatives (such as Swift-Qwen4-35B-A3B)
/// with the same quantisation recipe to load at runtime via `--model` without
/// recompiling. Callers must load weights using `arena.readFromHeader` so
/// runtime offsets from `header` are used.
pub fn verifyCompatible(
    header: *const Header,
    expected_arch: []const u8,
    placements: []const model.resolve.Placed,
    diag: ?*Diagnostic,
) VerifyError!void {
    var local_diag: Diagnostic = .{};
    const out_diag = diag orelse &local_diag;
    const arch = header.getString("general.architecture") catch return error.ArchMismatch;
    if (!std.mem.eql(u8, arch, expected_arch)) return error.ArchMismatch;

    for (placements, 0..) |placed, index| {
        const want = placed.tensor;
        out_diag.tensor_index = index;
        out_diag.setSubject(want.name);
        const got = header.findTensor(want.name) orelse return error.TensorMissing;
        if (got.format != want.format) return error.TensorFormatMismatch;
        if (!std.mem.eql(u64, got.shape, want.shape)) return error.TensorShapeMismatch;
        if (got.bytes != want.bytes) return error.TensorBytesMismatch;
    }
    out_diag.tensor_index = null;
    out_diag.subject_len = 0;
}

/// Streaming reader state: position, running digest, bounds.
const Parser = struct {
    reader: *std.Io.Reader,
    arena: Allocator,
    file_size: u64,
    diag: *Diagnostic,
    pos: u64 = 0,
    hasher: Sha256 = .init(.{}),
    last_uint8_range: ?ByteRange = null,

    fn remaining(self: *const Parser) u64 {
        return self.file_size -| self.pos;
    }

    /// Fails unless `count` items of at least `min_bytes` each fit in the rest
    /// of the file. Run before any allocation sized by a count from the file.
    fn checkFits(self: *Parser, count: u64, min_bytes: u64) ParseError!void {
        const total = std.math.mul(u64, count, min_bytes) catch return error.LengthTooLarge;
        if (total > self.remaining()) return error.LengthTooLarge;
    }

    fn readInto(self: *Parser, dest: []u8) ParseError!void {
        self.diag.pos = self.pos;
        try self.reader.readSliceAll(dest);
        self.hasher.update(dest);
        self.pos += dest.len;
    }

    fn readInt(self: *Parser, comptime T: type) ParseError!T {
        var bytes: [@sizeOf(T)]u8 = undefined;
        try self.readInto(&bytes);
        return std.mem.readInt(T, &bytes, .little);
    }

    fn readString(self: *Parser) ParseError![]const u8 {
        const len = try self.readInt(u64);
        try self.checkFits(len, 1);
        const text = try self.arena.alloc(u8, @intCast(len));
        try self.readInto(text);
        return text;
    }

    fn readValueType(self: *Parser) ParseError!ValueType {
        const raw = try self.readInt(u32);
        return std.enums.fromInt(ValueType, raw) orelse error.InvalidValueType;
    }

    fn readValue(self: *Parser, value_type: ValueType) ParseError!Value {
        return switch (value_type) {
            .string => .{ .string = try self.readString() },
            .array => .{ .array = try self.readArray(0) },
            .boolean => .{ .boolean = try self.readInt(u8) != 0 },
            inline .uint8, .int8, .uint16, .int16, .uint32, .int32, .float32, .uint64, .int64, .float64 => |tag| @unionInit(
                Value,
                @tagName(tag),
                try self.readScalar(@FieldType(Value, @tagName(tag))),
            ),
        };
    }

    fn readScalar(self: *Parser, comptime T: type) ParseError!T {
        return switch (@typeInfo(T)) {
            .float => @bitCast(try self.readInt(@Int(.unsigned, @bitSizeOf(T)))),
            .int => try self.readInt(T),
            else => comptime unreachable,
        };
    }

    /// Reads an array header (element type, count) and its elements.
    fn readArray(self: *Parser, depth: usize) ParseError!Array {
        if (depth >= max_array_depth) return error.ArrayTooDeep;
        const elem_type = try self.readValueType();
        const count = try self.readInt(u64);
        switch (elem_type) {
            .string => {
                try self.checkFits(count, 8);
                const items = try self.arena.alloc([]const u8, @intCast(count));
                for (items) |*item| item.* = try self.readString();
                return .{ .string = items };
            },
            .array => {
                try self.checkFits(count, 12);
                const items = try self.arena.alloc(Array, @intCast(count));
                for (items) |*item| item.* = try self.readArray(depth + 1);
                return .{ .array = items };
            },
            .boolean => {
                try self.checkFits(count, 1);
                const raw = try self.arena.alloc(u8, @intCast(count));
                try self.readInto(raw);
                // gguf.cpp reads bools as raw bytes without checking them.
                const items = try self.arena.alloc(bool, raw.len);
                for (items, raw) |*item, byte| item.* = byte != 0;
                return .{ .boolean = items };
            },
            inline .uint8, .int8, .uint16, .int16, .uint32, .int32, .float32, .uint64, .int64, .float64 => |tag| {
                const Elem = @typeInfo(@FieldType(Array, @tagName(tag))).pointer.child;
                try self.checkFits(count, @sizeOf(Elem));
                if (comptime tag == .uint8) {
                    if (depth == 0) self.last_uint8_range = .{ .offset = self.pos, .len = count };
                }
                const items = try self.arena.alloc(Elem, @intCast(count));
                try self.readInto(std.mem.sliceAsBytes(items));
                if (@import("builtin").cpu.arch.endian() == .big) {
                    for (items) |*item| item.* = fromLittle(Elem, item.*);
                }
                return @unionInit(Array, @tagName(tag), items);
            },
        }
    }

    fn fromLittle(comptime T: type, value: T) T {
        const Bits = @Int(.unsigned, @bitSizeOf(T));
        return @bitCast(std.mem.littleToNative(Bits, @bitCast(value)));
    }

    fn run(self: *Parser, gpa: Allocator) ParseError!Header {
        var file_magic: [4]u8 = undefined;
        try self.readInto(&file_magic);
        if (!std.mem.eql(u8, &file_magic, magic)) return error.BadMagic;
        // A big-endian file reads as 0x03000000 here and is rejected too.
        const version = try self.readInt(u32);
        if (version != supported_version) return error.UnsupportedVersion;
        const tensor_count = try self.readInt(u64);
        const kv_count = try self.readInt(u64);

        // Smallest key/value: 8-byte length, 1-byte key, 4-byte type, 1 byte.
        try self.checkFits(kv_count, 14);
        var metadata: std.array_hash_map.String(Value) = .empty;
        errdefer metadata.deinit(self.arena);
        try metadata.ensureTotalCapacity(self.arena, @intCast(kv_count));
        var byte_array_ranges: std.StringHashMapUnmanaged(ByteRange) = .empty;
        errdefer byte_array_ranges.deinit(self.arena);
        for (0..@intCast(kv_count)) |_| {
            const key_pos = self.pos;
            const key = try self.readString();
            self.diag.setSubject(key);
            if (key.len == 0) return error.EmptyKey;
            const entry = metadata.getOrPutAssumeCapacity(key);
            if (entry.found_existing) {
                self.diag.pos = key_pos;
                return error.DuplicateKey;
            }
            self.last_uint8_range = null;
            entry.value_ptr.* = try self.readValue(try self.readValueType());
            if (self.last_uint8_range) |rng| {
                try byte_array_ranges.put(self.arena, key, rng);
            }
        }
        self.diag.subject_len = 0;

        const alignment: u32 = if (metadata.get("general.alignment")) |value| switch (value) {
            .uint32 => |raw| raw,
            else => return error.InvalidAlignment,
        } else default_alignment;
        if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment;

        const tensors = try self.readTensorInfos(gpa, tensor_count);

        // gguf.cpp pads to the alignment only when there are tensors.
        const header_end = self.pos;
        const data_offset = if (tensors.len > 0) std.mem.alignForward(u64, header_end, alignment) else header_end;
        var padding: [256]u8 = undefined;
        var left = data_offset - header_end;
        while (left > 0) {
            const chunk = @min(left, padding.len);
            try self.readInto(padding[0..@intCast(chunk)]);
            left -= chunk;
        }

        try self.checkLayout(gpa, tensors, alignment, data_offset);

        var digest: [Sha256.digest_length]u8 = undefined;
        self.hasher.final(&digest);
        const digest_hex = try self.arena.dupe(u8, &std.fmt.bytesToHex(digest, .lower));

        return .{
            .arena = undefined,
            .version = version,
            .alignment = alignment,
            .data_offset = data_offset,
            .file_size = self.file_size,
            .metadata = metadata,
            .byte_array_ranges = byte_array_ranges,
            .tensors = tensors,
            .sha256 = digest,
            .sha256_hex = digest_hex,
        };
    }

    fn readTensorInfos(self: *Parser, gpa: Allocator, tensor_count: u64) ParseError![]model.profile.Tensor {
        // Smallest tensor info: name length, n_dims, type, offset.
        try self.checkFits(tensor_count, 8 + 4 + 4 + 8);
        const tensors = try self.arena.alloc(model.profile.Tensor, @intCast(tensor_count));
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(gpa);
        try seen.ensureTotalCapacity(gpa, @intCast(tensor_count));

        for (tensors, 0..) |*tensor, index| {
            self.diag.tensor_index = index;
            const name = try self.readString();
            self.diag.setSubject(name);
            if (name.len >= max_name_len) return error.TensorNameTooLong;
            if (seen.getOrPutAssumeCapacity(name).found_existing) return error.DuplicateTensorName;

            const n_dims = try self.readInt(u32);
            if (n_dims > max_dims) return error.TooManyDims;
            const shape = try self.arena.alloc(u64, n_dims);
            var elems: u64 = 1;
            for (shape) |*dim| {
                const signed = try self.readInt(i64);
                if (signed < 0) return error.NegativeDim;
                dim.* = @intCast(signed);
                elems = std.math.mul(u64, elems, dim.*) catch return error.ShapeOverflow;
            }
            if (elems > std.math.maxInt(i64)) return error.ShapeOverflow;

            const ggml_type = try self.readInt(u32);
            const format = formatOf(ggml_type) orelse {
                self.diag.ggml_type = ggml_type;
                return error.UnsupportedTensorType;
            };
            const row = if (shape.len > 0) shape[0] else 1;
            if (row % format.geometry().block_elems != 0) return error.RowNotBlockAligned;

            tensor.* = .{
                .name = name,
                .format = format,
                .shape = shape,
                .offset = try self.readInt(u64),
                .bytes = format.bytesFor(elems),
            };
        }
        self.diag.tensor_index = null;
        self.diag.subject_len = 0;
        return tensors;
    }

    /// Offsets aligned, tensors disjoint, all inside the file. gguf.cpp is
    /// stricter (tensors packed in file order); disjointness is what loading
    /// actually needs.
    fn checkLayout(self: *Parser, gpa: Allocator, tensors: []const model.profile.Tensor, alignment: u32, data_offset: u64) ParseError!void {
        const data_size = self.file_size -| data_offset;
        for (tensors, 0..) |tensor, index| {
            self.diag.tensor_index = index;
            self.diag.setSubject(tensor.name);
            if (tensor.offset % alignment != 0) return error.MisalignedTensorOffset;
            const end = std.math.add(u64, tensor.offset, tensor.bytes) catch return error.TensorOutOfFile;
            if (end > data_size) return error.TensorOutOfFile;
        }

        const order = try gpa.alloc(usize, tensors.len);
        defer gpa.free(order);
        for (order, 0..) |*slot, index| slot.* = index;
        std.sort.heap(usize, order, tensors, struct {
            fn lessThan(list: []const model.profile.Tensor, lhs: usize, rhs: usize) bool {
                return list[lhs].offset < list[rhs].offset;
            }
        }.lessThan);
        var prev_end: u64 = 0;
        for (order) |index| {
            const tensor = tensors[index];
            if (tensor.offset < prev_end) {
                self.diag.tensor_index = index;
                self.diag.setSubject(tensor.name);
                return error.OverlappingTensors;
            }
            prev_end = tensor.offset + tensor.bytes;
        }
        self.diag.tensor_index = null;
        self.diag.subject_len = 0;
    }
};

test "ggml type ids round trip through quant.Format" {
    for (std.enums.values(quant.Format)) |format| {
        try std.testing.expectEqual(format, formatOf(ggmlTypeOf(format)).?);
    }
    // Q4_0 (2) and MXFP4 (39) exist in ggml but have no quant.Format member.
    try std.testing.expect(formatOf(2) == null);
    try std.testing.expect(formatOf(39) == null);
    try std.testing.expectEqual(quant.Format.iq4_xs, formatOf(23).?);
    try std.testing.expectEqual(quant.Format.nvfp4, formatOf(40).?);
}
