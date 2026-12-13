//! Zero-dependency Safetensors header parser and byte-range reader (`#74`).
//!
//! Used by VoXtream3 (`model_cpu.safetensors`: `phone_former`, embeddings,
//! `mog_ar_head`, `mog_codebooks`, Q8 MoG tables) and Kyutai Mimi
//! (`tokenizer-e351c8d8-checkpoint125.safetensors`: `rvq_first`, `rvq_rest`,
//! `upsample`, `decoder_transformer`, and SEANet causal `decoder.model.*`).

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Tensor element type stored inside a Safetensors file.
pub const DType = enum {
    f32,
    f16,
    bf16,
    i8,
    u8,
    i16,
    i32,
    i64,

    /// Element width in bytes.
    pub fn elemBytes(self: DType) usize {
        return switch (self) {
            .i8, .u8 => 1,
            .f16, .bf16, .i16 => 2,
            .f32, .i32 => 4,
            .i64 => 8,
        };
    }

    fn parse(raw: []const u8) ?DType {
        if (std.mem.eql(u8, raw, "F32")) return .f32;
        if (std.mem.eql(u8, raw, "F16")) return .f16;
        if (std.mem.eql(u8, raw, "BF16")) return .bf16;
        if (std.mem.eql(u8, raw, "I8")) return .i8;
        if (std.mem.eql(u8, raw, "U8")) return .u8;
        if (std.mem.eql(u8, raw, "I16")) return .i16;
        if (std.mem.eql(u8, raw, "I32")) return .i32;
        if (std.mem.eql(u8, raw, "I64")) return .i64;
        return null;
    }
};

/// Metadata and relative byte offsets for one tensor in a Safetensors archive.
pub const TensorInfo = struct {
    dtype: DType,
    ndim: u8,
    shape: [4]u64,
    /// Offset in bytes relative to `SafetensorsFile.data_offset`.
    offset: u64,
    /// Payload size in bytes (`end - start`).
    byte_len: u64,

    /// Total number of scalar elements in the tensor.
    pub fn numel(self: TensorInfo) u64 {
        if (self.ndim == 0) return 1;
        var n: u64 = 1;
        for (0..self.ndim) |i| n *= self.shape[i];
        return n;
    }
};

/// Errors returned while parsing or reading a Safetensors file.
pub const Error = error{
    OpenFailed,
    ReadFailed,
    InvalidHeader,
    UnsupportedDType,
    UnsupportedRank,
    TensorNotFound,
    OutOfBounds,
    OutOfMemory,
};

/// Parsed Safetensors archive index (keeps zero tensor bytes in RAM).
pub const SafetensorsFile = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    path: []u8,
    file_size: u64,
    data_offset: u64,
    tensors: std.StringHashMapUnmanaged(TensorInfo),

    /// Parses the Safetensors JSON header at `path` and indexes all tensors.
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) Error!SafetensorsFile {
        const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);

        const stat = file.stat(io) catch return error.ReadFailed;
        if (stat.size < 8) return error.InvalidHeader;

        var len_buf: [8]u8 = undefined;
        const n_len = file.readPositionalAll(io, &len_buf, 0) catch return error.ReadFailed;
        if (n_len != 8) return error.InvalidHeader;

        const header_len = std.mem.readInt(u64, &len_buf, .little);
        if (header_len == 0 or header_len > 64 * 1024 * 1024 or 8 + header_len > stat.size) {
            return error.InvalidHeader;
        }
        const data_offset = 8 + header_len;
        const data_bytes = stat.size - data_offset;

        const header_json = try gpa.alloc(u8, @intCast(header_len));
        defer gpa.free(header_json);
        const n_hdr = file.readPositionalAll(io, header_json, 8) catch return error.ReadFailed;
        if (n_hdr != header_len) return error.ReadFailed;

        var parsed = std.json.parseFromSlice(std.json.Value, gpa, header_json, .{}) catch return error.InvalidHeader;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidHeader;

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();

        var tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty;
        errdefer tensors.deinit(gpa);

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (entry.value_ptr.* != .object) return error.InvalidHeader;
            const obj = entry.value_ptr.*.object;

            const dtype_val = obj.get("dtype") orelse return error.InvalidHeader;
            if (dtype_val != .string) return error.InvalidHeader;
            const dtype = DType.parse(dtype_val.string) orelse return error.UnsupportedDType;

            const shape_val = obj.get("shape") orelse return error.InvalidHeader;
            if (shape_val != .array) return error.InvalidHeader;
            if (shape_val.array.items.len > 4) return error.UnsupportedRank;
            var shape: [4]u64 = .{ 1, 1, 1, 1 };
            for (shape_val.array.items, 0..) |dim_v, idx| {
                if (dim_v != .integer or dim_v.integer < 0) return error.InvalidHeader;
                shape[idx] = @intCast(dim_v.integer);
            }

            const off_val = obj.get("data_offsets") orelse return error.InvalidHeader;
            if (off_val != .array or off_val.array.items.len != 2) return error.InvalidHeader;
            const s_v = off_val.array.items[0];
            const e_v = off_val.array.items[1];
            if (s_v != .integer or e_v != .integer or s_v.integer < 0 or e_v.integer < s_v.integer) {
                return error.InvalidHeader;
            }
            const start: u64 = @intCast(s_v.integer);
            const end: u64 = @intCast(e_v.integer);
            if (end > data_bytes) return error.OutOfBounds;

            const key_dup = try aa.dupe(u8, name);
            try tensors.put(gpa, key_dup, .{
                .dtype = dtype,
                .ndim = @intCast(shape_val.array.items.len),
                .shape = shape,
                .offset = start,
                .byte_len = end - start,
            });
        }

        const path_dup = try gpa.dupe(u8, path);
        errdefer gpa.free(path_dup);

        return .{
            .gpa = gpa,
            .arena = arena,
            .path = path_dup,
            .file_size = stat.size,
            .data_offset = data_offset,
            .tensors = tensors,
        };
    }

    /// Releases the tensor index and path copy.
    pub fn deinit(self: *SafetensorsFile) void {
        self.tensors.deinit(self.gpa);
        self.arena.deinit();
        self.gpa.free(self.path);
        self.* = undefined;
    }

    /// Looks up `name` in the parsed Safetensors directory.
    pub fn get(self: *const SafetensorsFile, name: []const u8) Error!TensorInfo {
        return self.tensors.get(name) orelse error.TensorNotFound;
    }

    /// Total payload byte length after the JSON header.
    pub fn payloadBytes(self: *const SafetensorsFile) u64 {
        return self.file_size - self.data_offset;
    }

    /// Reads the entire tensor data payload into `dst` (must be `payloadBytes()`).
    pub fn readAllPayload(self: *const SafetensorsFile, io: std.Io, dst: []u8) Error!void {
        if (dst.len != self.payloadBytes()) return error.OutOfBounds;
        const file = std.Io.Dir.cwd().openFile(io, self.path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);
        const n = file.readPositionalAll(io, dst, self.data_offset) catch return error.ReadFailed;
        if (n != dst.len) return error.ReadFailed;
    }

    /// Reads one tensor's raw bytes into a newly allocated buffer owned by `gpa`.
    pub fn readTensorBytes(self: *const SafetensorsFile, gpa: Allocator, io: std.Io, name: []const u8) Error![]u8 {
        const info = try self.get(name);
        const buf = try gpa.alloc(u8, @intCast(info.byte_len));
        errdefer gpa.free(buf);
        const file = std.Io.Dir.cwd().openFile(io, self.path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);
        const n = file.readPositionalAll(io, buf, self.data_offset + info.offset) catch return error.ReadFailed;
        if (n != buf.len) return error.ReadFailed;
        return buf;
    }

    /// Reads a tensor and converts it to contiguous `[]f32` (`F32`, `BF16`, or `F16`).
    pub fn readTensorF32(self: *const SafetensorsFile, gpa: Allocator, io: std.Io, name: []const u8) Error![]f32 {
        const info = try self.get(name);
        const raw = try self.readTensorBytes(gpa, io, name);
        defer gpa.free(raw);

        const n: usize = @intCast(info.numel());
        const out = try gpa.alloc(f32, n);
        errdefer gpa.free(out);
        switch (info.dtype) {
            .f32 => {
                for (0..n) |i| {
                    out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                }
            },
            .bf16 => {
                for (0..n) |i| {
                    const bits: u32 = @as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16;
                    out[i] = @bitCast(bits);
                }
            },
            .f16 => {
                for (0..n) |i| {
                    const bits: u16 = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    out[i] = @floatCast(@as(f16, @bitCast(bits)));
                }
            },
            else => return error.UnsupportedDType,
        }
        return out;
    }
};

test "SafetensorsFile parses synthetic archive and converts BF16/F32" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const header =
        \\{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}}
    ;
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();

    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, header.len, .little);
    try bytes.appendSlice(gpa, &len_le);
    try bytes.appendSlice(gpa, header);

    // a = [1.5, -2.0] f32
    var f4: [4]u8 = undefined;
    std.mem.writeInt(u32, &f4, @bitCast(@as(f32, 1.5)), .little);
    try bytes.appendSlice(gpa, &f4);
    std.mem.writeInt(u32, &f4, @bitCast(@as(f32, -2.0)), .little);
    try bytes.appendSlice(gpa, &f4);
    // b = [3.0, -0.5] bf16 (top 16 bits of f32)
    var f2: [2]u8 = undefined;
    std.mem.writeInt(u16, &f2, @truncate(@as(u32, @bitCast(@as(f32, 3.0))) >> 16), .little);
    try bytes.appendSlice(gpa, &f2);
    std.mem.writeInt(u16, &f2, @truncate(@as(u32, @bitCast(@as(f32, -0.5))) >> 16), .little);
    try bytes.appendSlice(gpa, &f2);

    try tmp_dir.dir.writeFile(io, .{ .sub_path = "tiny.safetensors", .data = bytes.items });
    const full_path = try tmp_dir.dir.realPathFileAlloc(io, "tiny.safetensors", gpa);
    defer gpa.free(full_path);

    var sf = try SafetensorsFile.open(gpa, io, full_path);
    defer sf.deinit();

    const a = try sf.readTensorF32(gpa, io, "a");
    defer gpa.free(a);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), a[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), a[1], 1e-6);

    const b = try sf.readTensorF32(gpa, io, "b");
    defer gpa.free(b);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), b[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), b[1], 1e-6);
}

test "SafetensorsFile validates real VoXtream3 model_cpu.safetensors when present" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const path = "/home/vsidot/.cache/huggingface/hub/models--herimor--voxtream3/snapshots/85b52c66842b2b6547455be1c258a25d306b09b4/model_cpu.safetensors";
    var sf = SafetensorsFile.open(gpa, io, path) catch return;
    defer sf.deinit();

    try std.testing.expectEqual(@as(usize, 75), sf.tensors.count());
    const pe = try sf.get("phone_embeddings.weight");
    try std.testing.expectEqual(DType.bf16, pe.dtype);
    try std.testing.expectEqual(@as(u64, 162), pe.shape[0]);
    try std.testing.expectEqual(@as(u64, 1024), pe.shape[1]);
}
