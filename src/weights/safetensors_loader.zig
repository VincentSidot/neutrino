//! Shared multi-shard / single-file Safetensors `mmap` loader, multi-threaded
//! streaming quantization pool (`BF16/F16 -> Q8_0 / Q4_0 / per-row INT8`), and
//! pre-allocation VRAM budget guard (`#127`).
//!
//! Host-only (zero CUDA dependency so CPU unit tests run without `libcuda`).
//! Keeps zero pinned RAM for cold tensors (`tok_embeddings`, cold MoE experts)
//! via read-only `MAP.SHARED` memory mapping.

const std = @import("std");
const builtin = @import("builtin");
const log = std.log.scoped(.safetensors);
const quant = @import("quant");
const safetensors = @import("safetensors.zig");

const Allocator = std.mem.Allocator;
const SafetensorsFile = safetensors.SafetensorsFile;
const TensorInfo = safetensors.TensorInfo;

/// Upper bound on concurrent quantization workers (auto-clamped to CPU count).
pub const max_workers: usize = 8;

/// Quantization block size for `Q8_0` and `Q4_0` row layouts.
pub const block_elems: usize = 32;

const min_parallel_elems: usize = 128 * 1024;
const min_parallel_rows: usize = 32;

/// Source floating-point element format for online weight quantization.
pub const SrcFloat = enum {
    bf16,
    f16,
};

/// Errors returned while opening, querying, or checking VRAM budgets on a Safetensors checkpoint.
pub const Error = error{
    OpenFailed,
    ReadFailed,
    MmapFailed,
    InvalidJson,
    TensorNotFound,
    UnsupportedDType,
    OutOfBounds,
    VramLimitExceeded,
    OutOfMemory,
} || safetensors.Error;

/// Returns the default worker count: detected CPU count clamped to `1..max_workers` (`8`).
pub fn defaultWorkerCount() usize {
    const hw = std.Thread.getCpuCount() catch 4;
    return @max(@as(usize, 1), @min(hw, max_workers));
}

/// Resolves an optional thread count (`0` = auto) clamped to `1..max_workers`.
pub fn resolveWorkerCount(requested: usize) usize {
    if (requested == 0) return defaultWorkerCount();
    return @min(requested, max_workers);
}

/// Byte width of one `Q8_0` device row (`cols` signed `i8` + `cols/32` `f16` scales).
pub fn q8RowBytes(cols: usize) usize {
    std.debug.assert(cols % block_elems == 0);
    return cols + (cols / block_elems) * 2;
}

/// Byte width of one compact symmetric `Q4_0` device row (`cols/2` packed nibbles + `cols/32` `f16` scales).
pub fn q4RowBytes(cols: usize) usize {
    std.debug.assert(cols % block_elems == 0);
    return (cols / 2) + (cols / block_elems) * 2;
}

/// Tracks planned GPU VRAM reservations against a hard safety ceiling
/// (`ceiling_bytes`) before any `cuMemAlloc` is issued, failing fast with
/// `error.VramLimitExceeded` before hitting driver OOM.
pub const VramBudgetTracker = struct {
    ceiling_bytes: u64,
    baseline_used_bytes: u64,
    reserved_bytes: u64 = 0,

    /// Initializes a tracker from current device usage (`baseline_used_bytes`)
    /// and a hard ceiling (`ceiling_bytes`).
    pub fn init(ceiling_bytes: u64, baseline_used_bytes: u64) VramBudgetTracker {
        return .{
            .ceiling_bytes = ceiling_bytes,
            .baseline_used_bytes = baseline_used_bytes,
            .reserved_bytes = 0,
        };
    }

    /// Total projected VRAM bytes (`baseline_used_bytes + reserved_bytes`, saturating).
    pub fn totalBytes(self: VramBudgetTracker) u64 {
        return self.baseline_used_bytes +| self.reserved_bytes;
    }

    /// Remaining VRAM headroom before reaching `ceiling_bytes`.
    pub fn remainingBytes(self: VramBudgetTracker) u64 {
        const total = self.totalBytes();
        return if (total >= self.ceiling_bytes) 0 else self.ceiling_bytes - total;
    }

    /// Checks whether `bytes` fits within `ceiling_bytes` without mutating state.
    pub fn check(self: VramBudgetTracker, bytes: u64) error{VramLimitExceeded}!void {
        const cur = std.math.add(u64, self.baseline_used_bytes, self.reserved_bytes) catch return error.VramLimitExceeded;
        const next = std.math.add(u64, cur, bytes) catch return error.VramLimitExceeded;
        if (next > self.ceiling_bytes) return error.VramLimitExceeded;
    }

    /// Reserves `bytes` against `ceiling_bytes`, leaving `reserved_bytes`
    /// unchanged if the reservation would exceed the ceiling.
    pub fn reserve(self: *VramBudgetTracker, bytes: u64) error{VramLimitExceeded}!void {
        try self.check(bytes);
        self.reserved_bytes += bytes;
    }

    /// Releases `bytes` previously reserved (saturating at `0`).
    pub fn release(self: *VramBudgetTracker, bytes: u64) void {
        self.reserved_bytes -|= bytes;
    }
};

/// One `mmap`'d Safetensors shard (zero pinned RAM, read-only `MAP.SHARED`).
pub const MappedShard = struct {
    name: []u8,
    sf: SafetensorsFile,
    mapped: []align(std.heap.page_size_min) const u8,
};

/// Resolved tensor metadata and direct `mmap` byte slice.
pub const TensorSlice = struct {
    info: TensorInfo,
    bytes: []const u8,
};

fn pathExists(io: std.Io, path: []const u8) bool {
    const f = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return false;
    f.close(io);
    return true;
}

fn openAndMmapShard(gpa: Allocator, io: std.Io, full_path: []const u8, label: []const u8) Error!MappedShard {
    var sf = try SafetensorsFile.open(gpa, io, full_path);
    errdefer sf.deinit();

    const shard_file = std.Io.Dir.cwd().openFile(io, full_path, .{ .mode = .read_only }) catch return error.OpenFailed;
    defer shard_file.close(io);

    const mapped = std.posix.mmap(
        null,
        @intCast(sf.file_size),
        .{ .READ = true },
        .{ .TYPE = .SHARED },
        shard_file.handle,
        0,
    ) catch return error.MmapFailed;
    errdefer std.posix.munmap(mapped);

    const name_dup = try gpa.dupe(u8, label);
    errdefer gpa.free(name_dup);

    return .{ .name = name_dup, .sf = sf, .mapped = mapped };
}

/// Unified multi-shard (`*.safetensors.index.json`) and single-file (`.safetensors`)
/// read-only `mmap` reader.
///
/// Cold tensors (e.g., `tok_embeddings`, routed MXFP4 experts) stay directly in
/// `MAP.SHARED` virtual memory with zero pinned host RAM and zero copies.
pub const SafetensorsLoader = struct {
    gpa: Allocator,
    shards: []MappedShard,
    tensor_to_shard: std.StringHashMapUnmanaged(u16),
    name_arena: std.heap.ArenaAllocator,

    /// Opens either a single `.safetensors` file, an explicit `*.index.json` file,
    /// or a checkpoint directory (probing `consolidated.safetensors.index.json`,
    /// `model.safetensors.index.json`, `consolidated.safetensors`, `model.safetensors`).
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) Error!SafetensorsLoader {
        if (std.mem.endsWith(u8, path, ".safetensors")) return openSingle(gpa, io, path);
        if (std.mem.endsWith(u8, path, ".index.json")) return openSharded(gpa, io, path);

        const dir = if (path.len > 1) std.mem.trimEnd(u8, path, "/") else path;
        const sharded_candidates = [_][]const u8{
            "consolidated.safetensors.index.json",
            "model.safetensors.index.json",
        };
        for (sharded_candidates) |cand| {
            const full = try gpa.print("{s}/{s}", .{ dir, cand });
            defer gpa.free(full);
            if (pathExists(io, full)) return openSharded(gpa, io, full);
        }

        const single_candidates = [_][]const u8{
            "consolidated.safetensors",
            "model.safetensors",
        };
        for (single_candidates) |cand| {
            const full = try gpa.print("{s}/{s}", .{ dir, cand });
            defer gpa.free(full);
            if (pathExists(io, full)) return openSingle(gpa, io, full);
        }

        return error.OpenFailed;
    }

    /// Opens and `mmap`s a single `.safetensors` archive.
    pub fn openSingle(gpa: Allocator, io: std.Io, file_path: []const u8) Error!SafetensorsLoader {
        const shards = try gpa.alloc(MappedShard, 1);
        errdefer gpa.free(shards);

        const label = std.Io.Dir.path.basename(file_path);
        shards[0] = try openAndMmapShard(gpa, io, file_path, label);

        return .{
            .gpa = gpa,
            .shards = shards,
            .tensor_to_shard = .empty,
            .name_arena = std.heap.ArenaAllocator.init(gpa),
        };
    }

    /// Parses a HuggingFace/Mistral `*.safetensors.index.json` and `mmap`s every referenced shard.
    pub fn openSharded(gpa: Allocator, io: std.Io, index_path: []const u8) Error!SafetensorsLoader {
        const idx_file = std.Io.Dir.cwd().openFile(io, index_path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer idx_file.close(io);

        const idx_stat = idx_file.stat(io) catch return error.ReadFailed;
        const idx_raw = try gpa.alloc(u8, @intCast(idx_stat.size));
        defer gpa.free(idx_raw);
        if ((idx_file.readPositionalAll(io, idx_raw, 0) catch return error.ReadFailed) != idx_raw.len) {
            return error.ReadFailed;
        }

        var parsed = std.json.parseFromSlice(std.json.Value, gpa, idx_raw, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidJson,
        };
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const wm_v = parsed.value.object.get("weight_map") orelse return error.InvalidJson;
        if (wm_v != .object or wm_v.object.count() == 0) return error.InvalidJson;

        var name_arena = std.heap.ArenaAllocator.init(gpa);
        errdefer name_arena.deinit();
        const aa = name_arena.allocator();

        var shard_names: std.ArrayList([]const u8) = .empty;
        defer shard_names.deinit(gpa);
        var shard_lookup: std.StringHashMapUnmanaged(u16) = .empty;
        defer shard_lookup.deinit(gpa);

        var tensor_to_shard: std.StringHashMapUnmanaged(u16) = .empty;
        errdefer tensor_to_shard.deinit(gpa);
        try tensor_to_shard.ensureTotalCapacity(gpa, @intCast(wm_v.object.count()));

        var it = wm_v.object.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.* != .string) return error.InvalidJson;
            const fn_str = entry.value_ptr.*.string;
            const sid = shard_lookup.get(fn_str) orelse blk: {
                if (shard_names.items.len >= std.math.maxInt(u16)) return error.InvalidJson;
                const new_id: u16 = @intCast(shard_names.items.len);
                const fn_dup = try aa.dupe(u8, fn_str);
                try shard_names.append(gpa, fn_dup);
                try shard_lookup.put(gpa, fn_dup, new_id);
                break :blk new_id;
            };
            const k_dup = try aa.dupe(u8, entry.key_ptr.*);
            tensor_to_shard.putAssumeCapacity(k_dup, sid);
        }
        if (shard_names.items.len == 0) return error.InvalidJson;

        const shards = try gpa.alloc(MappedShard, shard_names.items.len);
        var opened_count: usize = 0;
        errdefer {
            for (shards[0..opened_count]) |*sh| {
                std.posix.munmap(sh.mapped);
                sh.sf.deinit();
                gpa.free(sh.name);
            }
            gpa.free(shards);
        }

        const dir_opt = std.Io.Dir.path.dirname(index_path);
        for (shard_names.items, 0..) |fn_str, si| {
            const full_path = if (dir_opt) |d|
                try gpa.print("{s}/{s}", .{ d, fn_str })
            else
                try gpa.dupe(u8, fn_str);
            defer gpa.free(full_path);

            shards[si] = try openAndMmapShard(gpa, io, full_path, fn_str);
            opened_count += 1;
        }

        return .{
            .gpa = gpa,
            .shards = shards,
            .tensor_to_shard = tensor_to_shard,
            .name_arena = name_arena,
        };
    }

    /// Unmaps every shard (hinting `MADV_DONTNEED` on Linux so PTEs drop immediately)
    /// and frees all host metadata.
    pub fn deinit(self: *SafetensorsLoader) void {
        for (self.shards) |*sh| {
            if (comptime builtin.os.tag == .linux) {
                std.posix.madvise(@constCast(sh.mapped.ptr), sh.mapped.len, std.posix.MADV.DONTNEED) catch |err| {
                    log.debug("madvise DONTNEED failed on shard {s}: {t}", .{ sh.name, err });
                };
            }
            std.posix.munmap(sh.mapped);
            sh.sf.deinit();
            self.gpa.free(sh.name);
        }
        self.gpa.free(self.shards);
        self.tensor_to_shard.deinit(self.gpa);
        self.name_arena.deinit();
        self.* = undefined;
    }

    /// Number of memory-mapped shards currently open.
    pub fn shardCount(self: *const SafetensorsLoader) usize {
        return self.shards.len;
    }

    /// Total number of indexed tensors across all open shards.
    pub fn tensorCount(self: *const SafetensorsLoader) usize {
        if (self.shards.len == 1 and self.tensor_to_shard.count() == 0) {
            return self.shards[0].sf.tensors.count();
        }
        return self.tensor_to_shard.count();
    }

    /// Returns `true` if `name` is present in the checkpoint.
    pub fn contains(self: *const SafetensorsLoader, name: []const u8) bool {
        if (self.shards.len == 1 and self.tensor_to_shard.count() == 0) {
            return self.shards[0].sf.tensors.contains(name);
        }
        return self.tensor_to_shard.contains(name);
    }

    /// Returns metadata and direct zero-copy `mmap` bytes for tensor `name`.
    pub fn getTensor(self: *const SafetensorsLoader, name: []const u8) Error!TensorSlice {
        const sid: usize = if (self.shards.len == 1 and self.tensor_to_shard.count() == 0)
            0
        else
            self.tensor_to_shard.get(name) orelse return error.TensorNotFound;
        const sh = &self.shards[sid];
        const info = try sh.sf.get(name);
        const start: usize = @intCast(sh.sf.data_offset + info.offset);
        const len: usize = @intCast(info.byte_len);
        if (start > sh.mapped.len or len > sh.mapped.len - start) return error.OutOfBounds;
        return .{ .info = info, .bytes = sh.mapped[start..][0..len] };
    }

    /// Returns the direct zero-copy `mmap` byte slice for tensor `name`.
    pub fn getTensorBytes(self: *const SafetensorsLoader, name: []const u8) Error![]const u8 {
        return (try self.getTensor(name)).bytes;
    }

    /// Returns `TensorInfo` for tensor `name`.
    pub fn getTensorInfo(self: *const SafetensorsLoader, name: []const u8) Error!TensorInfo {
        return (try self.getTensor(name)).info;
    }

    /// Decodes tensor `name` (`F32`, `BF16`, or `F16`) directly into `dst`.
    pub fn copyTensorToF32(self: *const SafetensorsLoader, name: []const u8, dst: []f32) Error!void {
        const ts = try self.getTensor(name);
        const n: usize = @intCast(ts.info.numel());
        if (dst.len != n) return error.OutOfBounds;
        try convertBytesToF32(ts.info.dtype, ts.bytes, dst);
    }
};

/// Decodes contiguous BF16 bytes into FP32 `dst` using 8-wide SIMD.
pub fn bf16BytesToF32(raw: []const u8, dst: []f32) void {
    std.debug.assert(raw.len == dst.len * 2);
    const n = dst.len;
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) dst[i..][0..8].* = load8F32(.bf16, raw, i * 2);
    while (i < n) : (i += 1) {
        const hi: u32 = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
        dst[i] = @bitCast(hi << 16);
    }
}

/// Decodes raw Safetensors `F32`, `BF16`, or `F16` bytes into `dst`.
pub fn convertBytesToF32(dtype: safetensors.DType, raw: []const u8, dst: []f32) Error!void {
    const n = dst.len;
    switch (dtype) {
        .f32 => {
            if (raw.len != n * 4) return error.OutOfBounds;
            if (comptime builtin.cpu.arch.endian() == .little) {
                @memcpy(std.mem.sliceAsBytes(dst), raw);
            } else {
                for (0..n) |i| dst[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            }
        },
        .bf16 => {
            if (raw.len != n * 2) return error.OutOfBounds;
            bf16BytesToF32(raw, dst);
        },
        .f16 => {
            if (raw.len != n * 2) return error.OutOfBounds;
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) dst[i..][0..8].* = load8F32(.f16, raw, i * 2);
            while (i < n) : (i += 1) {
                const bits: u16 = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                dst[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .i8, .u8, .i16, .i32, .i64 => return error.UnsupportedDType,
    }
}

const V8u16 = @Vector(8, u16);
const V8u32 = @Vector(8, u32);
const V8f16 = @Vector(8, f16);
const V8f32 = @Vector(8, f32);
const V8i32 = @Vector(8, i32);
const V8i8 = @Vector(8, i8);

inline fn load8F32(comptime fmt: SrcFloat, src: []const u8, byte_off: usize) V8f32 {
    const u16_vec: V8u16 = if (comptime builtin.cpu.arch.endian() == .little)
        @bitCast(src[byte_off..][0..16].*)
    else blk: {
        var tmp: [8]u16 = undefined;
        inline for (0..8) |j| tmp[j] = std.mem.readInt(u16, src[byte_off + j * 2 ..][0..2], .little);
        break :blk tmp;
    };
    return switch (fmt) {
        .bf16 => blk: {
            const wide: V8u32 = u16_vec;
            break :blk @bitCast(wide << @as(V8u32, @splat(16)));
        },
        .f16 => blk: {
            const f16_vec: V8f16 = @bitCast(u16_vec);
            break :blk @floatCast(f16_vec);
        },
    };
}

/// Bit-exact ties-away-from-zero rounding for bounded `|x| <= 128` using pure
/// AVX2 SIMD (`vaddps` + `vcvttps2dq`) instead of 8 scalar `roundf` calls.
/// Adding `copysign(0.5 - 2^-25, x)` (`0x3effffff`) then truncating matches
/// IEEE `roundf(x)` bit-for-bit across all finite values in `[-limit, limit]`.
inline fn roundClampI32Vec(x: V8f32, comptime limit: f32) V8i32 {
    const zero: V8f32 = @splat(0.0);
    const half_minus_ulp: V8f32 = @splat(@bitCast(@as(u32, 0x3eff_ffff)));
    const neg_half_minus_ulp: V8f32 = @splat(@bitCast(@as(u32, 0xbeff_ffff)));
    const clamped = @max(@min(x, @as(V8f32, @splat(limit))), @as(V8f32, @splat(-limit)));
    const bias = @select(f32, clamped >= zero, half_minus_ulp, neg_half_minus_ulp);
    return @intFromFloat(clamped + bias);
}

inline fn quantizeBlockQ80(vecs: [4]V8f32, amax: f32, w_blk: *[32]u8, s_blk: *[2]u8) void {
    // Matches `quant.mxfp4.quantizeBf16RowToQ8Device` bit-for-bit:
    // scale is rounded to f16 first, then inverted in f32.
    const scale: f32 = amax / 127.0;
    const scale_f16: f16 = @floatCast(scale);
    const scale_exact: f32 = @floatCast(scale_f16);
    const inv: f32 = if (scale_exact > 0.0) 1.0 / scale_exact else 0.0;
    std.mem.writeInt(u16, s_blk, @bitCast(scale_f16), .little);

    const inv_v: V8f32 = @splat(inv);
    inline for (0..4) |k| {
        const q: V8i8 = @intCast(roundClampI32Vec(vecs[k] * inv_v, 127.0));
        w_blk[k * 8 ..][0..8].* = @bitCast(q);
    }
}

inline fn quantizeBlockQ40(vecs: [4]V8f32, amax: f32, q_blk: *[16]u8, s_blk: *[2]u8) void {
    // Matches NemoChonk's compact Q4_0 draft LM head quantizer bit-for-bit:
    // `sc = amax * (1.0 / 7.0)`, `inv = 1.0 / sc` in f32, split-8 lo/hi nibbles + 8.
    const sc: f32 = amax * (1.0 / 7.0);
    const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
    const sc_f16: u16 = @bitCast(@as(f16, @floatCast(sc)));
    std.mem.writeInt(u16, s_blk, sc_f16, .little);

    const inv_v: V8f32 = @splat(inv);
    const bias_u8: V8i32 = @splat(8);
    inline for (0..4) |k| {
        const qi = roundClampI32Vec(vecs[k] * inv_v, 7.0) + bias_u8;
        const qu: [8]u8 = @as(@Vector(8, u8), @intCast(qi));
        inline for (0..4) |j| {
            q_blk[k * 4 + j] = qu[j] | (qu[4 + j] << 4);
        }
    }
}

inline fn loadBlock32(comptime fmt: SrcFloat, src_row: []const u8, base: usize) struct { vecs: [4]V8f32, amax: f32 } {
    const zero_v: V8f32 = @splat(0.0);
    const vecs = [4]V8f32{
        load8F32(fmt, src_row, (base + 0) * 2),
        load8F32(fmt, src_row, (base + 8) * 2),
        load8F32(fmt, src_row, (base + 16) * 2),
        load8F32(fmt, src_row, (base + 24) * 2),
    };
    const m01 = @max(@max(zero_v, @abs(vecs[0])), @max(zero_v, @abs(vecs[1])));
    const m23 = @max(@max(zero_v, @abs(vecs[2])), @max(zero_v, @abs(vecs[3])));
    return .{ .vecs = vecs, .amax = @reduce(.Max, @max(m01, m23)) };
}

fn quantizeRowToQ80Impl(comptime fmt: SrcFloat, src_row: []const u8, q8_row: []u8) void {
    std.debug.assert(src_row.len % (block_elems * 2) == 0);
    const cols = src_row.len / 2;
    const n_blocks = cols / block_elems;
    std.debug.assert(q8_row.len == cols + n_blocks * 2);

    const w_out = q8_row[0..cols];
    const s_out = q8_row[cols..];
    for (0..n_blocks) |b| {
        const blk = loadBlock32(fmt, src_row, b * block_elems);
        quantizeBlockQ80(blk.vecs, blk.amax, w_out[b * 32 ..][0..32], s_out[b * 2 ..][0..2]);
    }
}

fn quantizeRowToQ40Impl(comptime fmt: SrcFloat, src_row: []const u8, q4_row: []u8) void {
    std.debug.assert(src_row.len % (block_elems * 2) == 0);
    const cols = src_row.len / 2;
    const n_blocks = cols / block_elems;
    const row_q_bytes = cols / 2;
    std.debug.assert(q4_row.len == row_q_bytes + n_blocks * 2);

    const dst_q = q4_row[0..row_q_bytes];
    const dst_s = q4_row[row_q_bytes..];
    for (0..n_blocks) |b| {
        const blk = loadBlock32(fmt, src_row, b * block_elems);
        quantizeBlockQ40(blk.vecs, blk.amax, dst_q[b * 16 ..][0..16], dst_s[b * 2 ..][0..2]);
    }
}

fn quantizeRowToQ80AndQ40Impl(comptime fmt: SrcFloat, src_row: []const u8, q8_row: []u8, q4_row: []u8) void {
    std.debug.assert(src_row.len % (block_elems * 2) == 0);
    const cols = src_row.len / 2;
    const n_blocks = cols / block_elems;
    const q4_q_bytes = cols / 2;
    std.debug.assert(q8_row.len == cols + n_blocks * 2);
    std.debug.assert(q4_row.len == q4_q_bytes + n_blocks * 2);

    const w8 = q8_row[0..cols];
    const s8 = q8_row[cols..];
    const q4 = q4_row[0..q4_q_bytes];
    const s4 = q4_row[q4_q_bytes..];
    for (0..n_blocks) |b| {
        const blk = loadBlock32(fmt, src_row, b * block_elems);
        quantizeBlockQ80(blk.vecs, blk.amax, w8[b * 32 ..][0..32], s8[b * 2 ..][0..2]);
        quantizeBlockQ40(blk.vecs, blk.amax, q4[b * 16 ..][0..16], s4[b * 2 ..][0..2]);
    }
}

fn quantizeRowToInt8Impl(comptime fmt: SrcFloat, src_row: []const u8, dst_q: []i8) f32 {
    const cols = dst_q.len;
    std.debug.assert(src_row.len == cols * 2);

    var amax_v: V8f32 = @splat(0.0);
    var c: usize = 0;
    while (c + 8 <= cols) : (c += 8) {
        amax_v = @max(amax_v, @abs(load8F32(fmt, src_row, c * 2)));
    }
    var max_abs: f32 = @reduce(.Max, amax_v);
    while (c < cols) : (c += 1) {
        const raw_u16 = std.mem.readInt(u16, src_row[c * 2 ..][0..2], .little);
        const v: f32 = switch (fmt) {
            .bf16 => @bitCast(@as(u32, raw_u16) << 16),
            .f16 => @floatCast(@as(f16, @bitCast(raw_u16))),
        };
        const av = @abs(v);
        if (av > max_abs) max_abs = av;
    }

    const scale: f32 = if (max_abs > 0.0) max_abs / 127.0 else 1.0;
    const inv_scale: f32 = if (max_abs > 0.0) 127.0 / max_abs else 0.0;
    const inv_v: V8f32 = @splat(inv_scale);

    c = 0;
    while (c + 8 <= cols) : (c += 8) {
        const v = load8F32(fmt, src_row, c * 2);
        const q8: V8i8 = @intCast(roundClampI32Vec(v * inv_v, 127.0));
        dst_q[c..][0..8].* = q8;
    }
    while (c < cols) : (c += 1) {
        const raw_u16 = std.mem.readInt(u16, src_row[c * 2 ..][0..2], .little);
        const v: f32 = switch (fmt) {
            .bf16 => @bitCast(@as(u32, raw_u16) << 16),
            .f16 => @floatCast(@as(f16, @bitCast(raw_u16))),
        };
        dst_q[c] = @intFromFloat(std.math.clamp(@round(v * inv_scale), -127.0, 127.0));
    }
    return scale;
}

/// Quantizes one BF16 row (`cols % 32 == 0`) into `Q8_0` device layout,
/// bit-exact with `quant.mxfp4.quantizeBf16RowToQ8Device`.
pub fn quantizeBf16RowToQ80(bf16_row: []const u8, q8_row: []u8) void {
    quantizeRowToQ80Impl(.bf16, bf16_row, q8_row);
}

/// Quantizes one F16 row (`cols % 32 == 0`) into `Q8_0` device layout.
pub fn quantizeF16RowToQ80(f16_row: []const u8, q8_row: []u8) void {
    quantizeRowToQ80Impl(.f16, f16_row, q8_row);
}

/// Quantizes one BF16 row (`cols % 32 == 0`) into compact symmetric `Q4_0`
/// split-8 device layout, bit-exact with NemoChonk's draft LM head quantizer.
pub fn quantizeBf16RowToQ40(bf16_row: []const u8, q4_row: []u8) void {
    quantizeRowToQ40Impl(.bf16, bf16_row, q4_row);
}

/// Quantizes one F16 row (`cols % 32 == 0`) into compact symmetric `Q4_0` layout.
pub fn quantizeF16RowToQ40(f16_row: []const u8, q4_row: []u8) void {
    quantizeRowToQ40Impl(.f16, f16_row, q4_row);
}

/// Quantizes one BF16 row into symmetric per-row `i8` weights and returns its `f32` scale.
pub fn quantizeBf16RowToInt8(bf16_row: []const u8, dst_q: []i8) f32 {
    return quantizeRowToInt8Impl(.bf16, bf16_row, dst_q);
}

const QuantJobKind = enum {
    bf16_to_q80,
    f16_to_q80,
    bf16_to_q40,
    f16_to_q40,
    bf16_to_q80_and_q40,
    bf16_to_int8_per_row,
};

const QuantJob = struct {
    kind: QuantJobKind,
    src: []const u8,
    dst_u8: []u8 = &.{},
    dst_u8_aux: []u8 = &.{},
    dst_i8: []i8 = &.{},
    dst_scales: []f32 = &.{},
    rows: usize,
    cols: usize,
    total_workers: usize = 1,
};

fn executeJobRange(job: QuantJob, row_start: usize, row_end: usize) void {
    const row_src_bytes = job.cols * 2;
    switch (job.kind) {
        .bf16_to_q80 => {
            const row_dst = q8RowBytes(job.cols);
            for (row_start..row_end) |r| {
                quantizeRowToQ80Impl(.bf16, job.src[r * row_src_bytes ..][0..row_src_bytes], job.dst_u8[r * row_dst ..][0..row_dst]);
            }
        },
        .f16_to_q80 => {
            const row_dst = q8RowBytes(job.cols);
            for (row_start..row_end) |r| {
                quantizeRowToQ80Impl(.f16, job.src[r * row_src_bytes ..][0..row_src_bytes], job.dst_u8[r * row_dst ..][0..row_dst]);
            }
        },
        .bf16_to_q40 => {
            const row_dst = q4RowBytes(job.cols);
            for (row_start..row_end) |r| {
                quantizeRowToQ40Impl(.bf16, job.src[r * row_src_bytes ..][0..row_src_bytes], job.dst_u8[r * row_dst ..][0..row_dst]);
            }
        },
        .f16_to_q40 => {
            const row_dst = q4RowBytes(job.cols);
            for (row_start..row_end) |r| {
                quantizeRowToQ40Impl(.f16, job.src[r * row_src_bytes ..][0..row_src_bytes], job.dst_u8[r * row_dst ..][0..row_dst]);
            }
        },
        .bf16_to_q80_and_q40 => {
            const row_q8 = q8RowBytes(job.cols);
            const row_q4 = q4RowBytes(job.cols);
            for (row_start..row_end) |r| {
                quantizeRowToQ80AndQ40Impl(
                    .bf16,
                    job.src[r * row_src_bytes ..][0..row_src_bytes],
                    job.dst_u8[r * row_q8 ..][0..row_q8],
                    job.dst_u8_aux[r * row_q4 ..][0..row_q4],
                );
            }
        },
        .bf16_to_int8_per_row => {
            for (row_start..row_end) |r| {
                job.dst_scales[r] = quantizeRowToInt8Impl(
                    .bf16,
                    job.src[r * row_src_bytes ..][0..row_src_bytes],
                    job.dst_i8[r * job.cols ..][0..job.cols],
                );
            }
        },
    }
}

fn runAdHocParallel(job: QuantJob, num_threads: usize) void {
    if (job.rows == 0) return;
    const requested = resolveWorkerCount(num_threads);
    const use_parallel = requested > 1 and
        job.rows >= min_parallel_rows and
        job.rows * job.cols >= min_parallel_elems;
    const workers: usize = if (use_parallel) @min(requested, job.rows) else 1;
    if (workers <= 1) {
        executeJobRange(job, 0, job.rows);
        return;
    }

    var threads: [max_workers - 1]?std.Thread = @splat(null);
    for (1..workers) |tid| {
        const r0 = (tid * job.rows) / workers;
        const r1 = ((tid + 1) * job.rows) / workers;
        if (r0 >= r1) continue;
        threads[tid - 1] = std.Thread.spawn(.{}, executeJobRange, .{ job, r0, r1 }) catch null;
        if (threads[tid - 1] == null) executeJobRange(job, r0, r1);
    }
    executeJobRange(job, 0, job.rows / workers);
    for (0..workers - 1) |i| {
        if (threads[i]) |th| th.join();
    }
}

/// Multi-threaded BF16 `[rows, cols]` -> `Q8_0` device layout quantization.
/// `num_threads == 0` auto-detects CPU cores up to `max_workers` (`8`).
/// Bit-exact with `quant.mxfp4.quantizeBf16RowToQ8Device`.
pub fn quantizeBf16ToQ80Parallel(
    bf16_bytes: []const u8,
    dst_q8: []u8,
    rows: usize,
    cols: usize,
    num_threads: usize,
) void {
    std.debug.assert(cols % block_elems == 0);
    std.debug.assert(bf16_bytes.len == rows * cols * 2);
    std.debug.assert(dst_q8.len == rows * q8RowBytes(cols));
    runAdHocParallel(.{
        .kind = .bf16_to_q80,
        .src = bf16_bytes,
        .dst_u8 = dst_q8,
        .rows = rows,
        .cols = cols,
    }, num_threads);
}

/// Multi-threaded F16 `[rows, cols]` -> `Q8_0` device layout quantization.
/// `num_threads == 0` auto-detects CPU cores up to `max_workers` (`8`).
pub fn quantizeF16ToQ80Parallel(
    f16_bytes: []const u8,
    dst_q8: []u8,
    rows: usize,
    cols: usize,
    num_threads: usize,
) void {
    std.debug.assert(cols % block_elems == 0);
    std.debug.assert(f16_bytes.len == rows * cols * 2);
    std.debug.assert(dst_q8.len == rows * q8RowBytes(cols));
    runAdHocParallel(.{
        .kind = .f16_to_q80,
        .src = f16_bytes,
        .dst_u8 = dst_q8,
        .rows = rows,
        .cols = cols,
    }, num_threads);
}

/// Multi-threaded BF16 `[rows, cols]` -> compact symmetric `Q4_0` quantization.
/// `num_threads == 0` auto-detects CPU cores up to `max_workers` (`8`).
/// Bit-exact with NemoChonk's draft LM head quantizer.
pub fn quantizeBf16ToQ40Parallel(
    bf16_bytes: []const u8,
    dst_q4: []u8,
    rows: usize,
    cols: usize,
    num_threads: usize,
) void {
    std.debug.assert(cols % block_elems == 0);
    std.debug.assert(bf16_bytes.len == rows * cols * 2);
    std.debug.assert(dst_q4.len == rows * q4RowBytes(cols));
    runAdHocParallel(.{
        .kind = .bf16_to_q40,
        .src = bf16_bytes,
        .dst_u8 = dst_q4,
        .rows = rows,
        .cols = cols,
    }, num_threads);
}

/// Multi-threaded F16 `[rows, cols]` -> compact symmetric `Q4_0` quantization.
/// `num_threads == 0` auto-detects CPU cores up to `max_workers` (`8`).
pub fn quantizeF16ToQ40Parallel(
    f16_bytes: []const u8,
    dst_q4: []u8,
    rows: usize,
    cols: usize,
    num_threads: usize,
) void {
    std.debug.assert(cols % block_elems == 0);
    std.debug.assert(f16_bytes.len == rows * cols * 2);
    std.debug.assert(dst_q4.len == rows * q4RowBytes(cols));
    runAdHocParallel(.{
        .kind = .f16_to_q40,
        .src = f16_bytes,
        .dst_u8 = dst_q4,
        .rows = rows,
        .cols = cols,
    }, num_threads);
}

/// Multi-threaded BF16 `[rows, cols]` -> symmetric per-row `INT8` (`i8` weights
/// + one `f32` scale per row), for Pixtral Vision (`#128`) and dense INT8 encoders.
/// `num_threads == 0` auto-detects CPU cores up to `max_workers` (`8`).
pub fn quantizeBf16ToInt8PerRowParallel(
    bf16_bytes: []const u8,
    dst_q: []i8,
    dst_scales: []f32,
    rows: usize,
    cols: usize,
    num_threads: usize,
) void {
    std.debug.assert(bf16_bytes.len == rows * cols * 2);
    std.debug.assert(dst_q.len == rows * cols);
    std.debug.assert(dst_scales.len == rows);
    runAdHocParallel(.{
        .kind = .bf16_to_int8_per_row,
        .src = bf16_bytes,
        .dst_i8 = dst_q,
        .dst_scales = dst_scales,
        .rows = rows,
        .cols = cols,
    }, num_threads);
}

/// Reusable persistent worker pool for streaming weight quantization across
/// hundreds of tensors with zero per-tensor thread spawn overhead.
///
/// The calling thread participates as worker `0`, so `n_workers` total
/// parallelism requires only `n_workers - 1` background threads.
pub const QuantPool = struct {
    gpa: Allocator,
    io: std.Io,
    n_workers: usize,
    threads: [max_workers - 1]?std.Thread = @splat(null),

    mu: std.Io.Mutex = .init,
    wake_cv: std.Io.Condition = .init,
    done_cv: std.Io.Condition = .init,
    stop: bool = false,
    job_gen: u64 = 0,
    active_bg: usize = 0,
    done_bg: usize = 0,
    job: QuantJob = undefined,

    /// Allocates and starts a reusable quantization pool (`num_threads == 0` auto-detects up to `8`).
    /// Falls back gracefully to fewer workers if OS thread spawn hits a quota.
    pub fn init(gpa: Allocator, io: std.Io, num_threads: usize) Allocator.Error!*QuantPool {
        const target_w = resolveWorkerCount(num_threads);
        const self = try gpa.create(QuantPool);
        errdefer gpa.destroy(self);
        self.* = .{ .gpa = gpa, .io = io, .n_workers = 1 };

        var spawned: usize = 0;
        for (0..target_w - 1) |bg_idx| {
            self.threads[bg_idx] = std.Thread.spawn(.{}, workerMain, .{ self, bg_idx }) catch break;
            spawned += 1;
        }
        self.n_workers = spawned + 1;
        return self;
    }

    /// Signals every worker to exit, joins all background threads, and frees the pool.
    pub fn deinit(self: *QuantPool) void {
        self.mu.lockUncancelable(self.io);
        self.stop = true;
        self.wake_cv.broadcast(self.io);
        self.mu.unlock(self.io);

        for (&self.threads) |*slot| {
            if (slot.*) |th| {
                th.join();
                slot.* = null;
            }
        }
        self.gpa.destroy(self);
    }

    /// Quantizes BF16 `[rows, cols]` -> `Q8_0` using the persistent worker pool.
    pub fn quantizeBf16ToQ80(self: *QuantPool, bf16_bytes: []const u8, dst_q8: []u8, rows: usize, cols: usize) void {
        std.debug.assert(cols % block_elems == 0);
        std.debug.assert(bf16_bytes.len == rows * cols * 2);
        std.debug.assert(dst_q8.len == rows * q8RowBytes(cols));
        self.dispatch(.{ .kind = .bf16_to_q80, .src = bf16_bytes, .dst_u8 = dst_q8, .rows = rows, .cols = cols });
    }

    /// Quantizes F16 `[rows, cols]` -> `Q8_0` using the persistent worker pool.
    pub fn quantizeF16ToQ80(self: *QuantPool, f16_bytes: []const u8, dst_q8: []u8, rows: usize, cols: usize) void {
        std.debug.assert(cols % block_elems == 0);
        std.debug.assert(f16_bytes.len == rows * cols * 2);
        std.debug.assert(dst_q8.len == rows * q8RowBytes(cols));
        self.dispatch(.{ .kind = .f16_to_q80, .src = f16_bytes, .dst_u8 = dst_q8, .rows = rows, .cols = cols });
    }

    /// Quantizes BF16 `[rows, cols]` -> `Q4_0` using the persistent worker pool.
    pub fn quantizeBf16ToQ40(self: *QuantPool, bf16_bytes: []const u8, dst_q4: []u8, rows: usize, cols: usize) void {
        std.debug.assert(cols % block_elems == 0);
        std.debug.assert(bf16_bytes.len == rows * cols * 2);
        std.debug.assert(dst_q4.len == rows * q4RowBytes(cols));
        self.dispatch(.{ .kind = .bf16_to_q40, .src = bf16_bytes, .dst_u8 = dst_q4, .rows = rows, .cols = cols });
    }

    /// Quantizes F16 `[rows, cols]` -> `Q4_0` using the persistent worker pool.
    pub fn quantizeF16ToQ40(self: *QuantPool, f16_bytes: []const u8, dst_q4: []u8, rows: usize, cols: usize) void {
        std.debug.assert(cols % block_elems == 0);
        std.debug.assert(f16_bytes.len == rows * cols * 2);
        std.debug.assert(dst_q4.len == rows * q4RowBytes(cols));
        self.dispatch(.{ .kind = .f16_to_q40, .src = f16_bytes, .dst_u8 = dst_q4, .rows = rows, .cols = cols });
    }

    /// Quantizes BF16 `[rows, cols]` into both `Q8_0` and `Q4_0` in a single read pass.
    pub fn quantizeBf16ToQ80AndQ40(
        self: *QuantPool,
        bf16_bytes: []const u8,
        dst_q8: []u8,
        dst_q4: []u8,
        rows: usize,
        cols: usize,
    ) void {
        std.debug.assert(cols % block_elems == 0);
        std.debug.assert(bf16_bytes.len == rows * cols * 2);
        std.debug.assert(dst_q8.len == rows * q8RowBytes(cols));
        std.debug.assert(dst_q4.len == rows * q4RowBytes(cols));
        self.dispatch(.{
            .kind = .bf16_to_q80_and_q40,
            .src = bf16_bytes,
            .dst_u8 = dst_q8,
            .dst_u8_aux = dst_q4,
            .rows = rows,
            .cols = cols,
        });
    }

    /// Quantizes BF16 `[rows, cols]` -> per-row `INT8` using the persistent worker pool.
    pub fn quantizeBf16ToInt8PerRow(
        self: *QuantPool,
        bf16_bytes: []const u8,
        dst_q: []i8,
        dst_scales: []f32,
        rows: usize,
        cols: usize,
    ) void {
        std.debug.assert(bf16_bytes.len == rows * cols * 2);
        std.debug.assert(dst_q.len == rows * cols);
        std.debug.assert(dst_scales.len == rows);
        self.dispatch(.{
            .kind = .bf16_to_int8_per_row,
            .src = bf16_bytes,
            .dst_i8 = dst_q,
            .dst_scales = dst_scales,
            .rows = rows,
            .cols = cols,
        });
    }

    fn dispatch(self: *QuantPool, job_in: QuantJob) void {
        if (job_in.rows == 0) return;
        const use_parallel = self.n_workers > 1 and
            job_in.rows >= min_parallel_rows and
            job_in.rows * job_in.cols >= min_parallel_elems;
        if (!use_parallel) {
            executeJobRange(job_in, 0, job_in.rows);
            return;
        }

        const total_w = @min(self.n_workers, job_in.rows);
        const bg_w = total_w - 1;
        var job = job_in;
        job.total_workers = total_w;

        self.mu.lockUncancelable(self.io);
        self.job = job;
        self.active_bg = bg_w;
        self.done_bg = 0;
        self.job_gen += 1;
        self.wake_cv.broadcast(self.io);
        self.mu.unlock(self.io);

        executeJobRange(job, 0, job.rows / total_w);

        self.mu.lockUncancelable(self.io);
        while (self.done_bg < bg_w) {
            self.done_cv.waitUncancelable(self.io, &self.mu);
        }
        self.mu.unlock(self.io);
    }

    fn workerMain(self: *QuantPool, bg_idx: usize) void {
        var last_gen: u64 = 0;
        while (true) {
            self.mu.lockUncancelable(self.io);
            while (!self.stop and self.job_gen == last_gen) {
                self.wake_cv.waitUncancelable(self.io, &self.mu);
            }
            if (self.stop) {
                self.mu.unlock(self.io);
                return;
            }
            last_gen = self.job_gen;
            const participate = bg_idx < self.active_bg;
            const job = self.job;
            self.mu.unlock(self.io);

            if (participate) {
                const tid = bg_idx + 1;
                const r0 = (tid * job.rows) / job.total_workers;
                const r1 = ((tid + 1) * job.rows) / job.total_workers;
                executeJobRange(job, r0, r1);

                self.mu.lockUncancelable(self.io);
                self.done_bg += 1;
                if (self.done_bg == self.active_bg) self.done_cv.signal(self.io);
                self.mu.unlock(self.io);
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Unit tests
// -----------------------------------------------------------------------------

fn buildTestSafetensors(gpa: Allocator, header_json: []const u8, payload: []const u8) ![]u8 {
    var out = try gpa.alloc(u8, 8 + header_json.len + payload.len);
    std.mem.writeInt(u64, out[0..8], header_json.len, .little);
    @memcpy(out[8..][0..header_json.len], header_json);
    @memcpy(out[8 + header_json.len ..], payload);
    return out;
}

fn scalarQ40Ref(src_row: []const u8, dst_row: []u8, cols: usize) void {
    const n_blocks = cols / 32;
    const row_q_bytes = cols / 2;
    const dst_q = dst_row[0..row_q_bytes];
    const dst_s = dst_row[row_q_bytes..][0 .. n_blocks * 2];
    for (0..n_blocks) |b| {
        var vals: [32]f32 = undefined;
        var amax: f32 = 0.0;
        inline for (0..32) |j| {
            const elem = b * 32 + j;
            const hi: u32 = std.mem.readInt(u16, src_row[elem * 2 ..][0..2], .little);
            const v: f32 = @bitCast(hi << 16);
            vals[j] = v;
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const sc: f32 = amax * (1.0 / 7.0);
        const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
        const sc_f16: u16 = @bitCast(@as(f16, @floatCast(sc)));
        std.mem.writeInt(u16, dst_s[b * 2 ..][0..2], sc_f16, .little);
        inline for (0..4) |k| {
            const base = k * 8;
            inline for (0..4) |j| {
                const q_lo: i32 = @intFromFloat(std.math.clamp(@round(vals[base + j] * inv), -7.0, 7.0));
                const q_hi: i32 = @intFromFloat(std.math.clamp(@round(vals[base + 4 + j] * inv), -7.0, 7.0));
                const u_lo: u8 = @intCast(q_lo + 8);
                const u_hi: u8 = @intCast(q_hi + 8);
                dst_q[b * 16 + k * 4 + j] = u_lo | (u_hi << 4);
            }
        }
    }
}

fn scalarInt8PerRowRef(src_row: []const u8, dst_q: []i8, cols: usize) f32 {
    var max_abs: f32 = 0.0;
    for (0..cols) |c| {
        const hi: u32 = std.mem.readInt(u16, src_row[c * 2 ..][0..2], .little);
        const v: f32 = @bitCast(hi << 16);
        const av = @abs(v);
        if (av > max_abs) max_abs = av;
    }
    const scale: f32 = if (max_abs > 0.0) max_abs / 127.0 else 1.0;
    const inv_scale: f32 = if (max_abs > 0.0) 127.0 / max_abs else 0.0;
    for (0..cols) |c| {
        const hi: u32 = std.mem.readInt(u16, src_row[c * 2 ..][0..2], .little);
        const v: f32 = @bitCast(hi << 16);
        dst_q[c] = @intFromFloat(std.math.clamp(@round(v * inv_scale), -127.0, 127.0));
    }
    return scale;
}

fn writeBf16(dst: []u8, v: f32) void {
    const bits: u32 = @bitCast(v);
    std.mem.writeInt(u16, dst[0..2], @truncate(bits >> 16), .little);
}

test "SafetensorsLoader opens multi-shard index.json and single-file fallback" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();

    var p0: [8]u8 = undefined;
    std.mem.writeInt(u32, p0[0..4], @bitCast(@as(f32, 1.25)), .little);
    std.mem.writeInt(u32, p0[4..8], @bitCast(@as(f32, -3.5)), .little);
    const s0_bytes = try buildTestSafetensors(
        gpa,
        \\{"w0":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ,
        &p0,
    );
    defer gpa.free(s0_bytes);
    try tmp_dir.dir.writeFile(io, .{ .sub_path = "consolidated-00001-of-00002.safetensors", .data = s0_bytes });

    var p1: [4]u8 = undefined;
    writeBf16(p1[0..2], 2.5);
    writeBf16(p1[2..4], -0.75);
    const s1_bytes = try buildTestSafetensors(
        gpa,
        \\{"w1":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}
    ,
        &p1,
    );
    defer gpa.free(s1_bytes);
    try tmp_dir.dir.writeFile(io, .{ .sub_path = "consolidated-00002-of-00002.safetensors", .data = s1_bytes });

    const index_json =
        \\{"metadata":{"total_size":12},"weight_map":{"w0":"consolidated-00001-of-00002.safetensors","w1":"consolidated-00002-of-00002.safetensors"}}
    ;
    try tmp_dir.dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data = index_json });

    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    // 1. Directory auto-detect -> multi-shard index.json
    var loader = try SafetensorsLoader.open(gpa, io, dir_path);
    defer loader.deinit();

    try std.testing.expectEqual(@as(usize, 2), loader.shardCount());
    try std.testing.expectEqual(@as(usize, 2), loader.tensorCount());
    try std.testing.expect(loader.contains("w0"));
    try std.testing.expect(loader.contains("w1"));
    try std.testing.expect(!loader.contains("missing"));

    var out0: [2]f32 = undefined;
    try loader.copyTensorToF32("w0", &out0);
    try std.testing.expectEqual(@as(f32, 1.25), out0[0]);
    try std.testing.expectEqual(@as(f32, -3.5), out0[1]);

    var out1: [2]f32 = undefined;
    try loader.copyTensorToF32("w1", &out1);
    try std.testing.expectEqual(@as(f32, 2.5), out1[0]);
    try std.testing.expectEqual(@as(f32, -0.75), out1[1]);
    try std.testing.expectError(error.TensorNotFound, loader.getTensor("does_not_exist"));

    // 2. Single-file fallback directory (no index.json, only model.safetensors)
    var single_dir = std.testing.tmpDir(.{});
    defer single_dir.cleanup();
    try single_dir.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = s1_bytes });
    const single_dir_path = try single_dir.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(single_dir_path);

    var single_loader = try SafetensorsLoader.open(gpa, io, single_dir_path);
    defer single_loader.deinit();
    try std.testing.expectEqual(@as(usize, 1), single_loader.shardCount());
    try std.testing.expectEqual(@as(usize, 1), single_loader.tensorCount());
    try std.testing.expect(single_loader.contains("w1"));
    var single_out: [2]f32 = undefined;
    try single_loader.copyTensorToF32("w1", &single_out);
    try std.testing.expectEqual(@as(f32, 2.5), single_out[0]);
    try std.testing.expectEqual(@as(f32, -0.75), single_out[1]);

    // 3. Direct single .safetensors file path
    const direct_file = try gpa.print("{s}/model.safetensors", .{single_dir_path});
    defer gpa.free(direct_file);
    var direct_loader = try SafetensorsLoader.open(gpa, io, direct_file);
    defer direct_loader.deinit();
    try std.testing.expectEqual(@as(usize, 1), direct_loader.shardCount());
    try std.testing.expectEqual(@as(usize, 4), (try direct_loader.getTensorBytes("w1")).len);
}

test "parallel Q8_0, Q4_0, and per-row INT8 quantization match scalar references bit-for-bit" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const rows: usize = 160;
    const cols: usize = 1024;
    const row_bf16_bytes = cols * 2;
    const src = try gpa.alloc(u8, rows * row_bf16_bytes);
    defer gpa.free(src);

    var prng: std.Random.DefaultPrng = .init(0x127_BEEF);
    const rng = prng.random();
    for (0..rows) |r| {
        const row_dst = src[r * row_bf16_bytes ..][0..row_bf16_bytes];
        if (r == 0) {
            @memset(row_dst, 0);
        } else if (r == 1) {
            const specials = [_]f32{
                0.0,   -0.0,   0.5,   -0.5,   1.0,    -1.0,  1.5,   -1.5,
                2.5,   -2.5,   3.5,   -3.5,   6.5,    -6.5,  7.0,   -7.0,
                126.5, -126.5, 127.0, -127.0, 0.0001, -0.01, 42.25, -42.25,
                0.25,  -0.25,  0.125, -0.125, 3.0,    -3.0,  5.5,   -5.5,
            };
            for (0..cols) |c| writeBf16(row_dst[c * 2 ..][0..2], specials[c % specials.len]);
        } else {
            const scale = if (r % 5 == 0) @as(f32, 1e-4) else @as(f32, 0.25);
            for (0..cols) |c| writeBf16(row_dst[c * 2 ..][0..2], rng.floatNorm(f32) * scale);
        }
    }

    const row_q8 = q8RowBytes(cols);
    const ref_q8 = try gpa.alloc(u8, rows * row_q8);
    defer gpa.free(ref_q8);
    const par_q8 = try gpa.alloc(u8, rows * row_q8);
    defer gpa.free(par_q8);
    const pool_q8 = try gpa.alloc(u8, rows * row_q8);
    defer gpa.free(pool_q8);
    const fused_q8 = try gpa.alloc(u8, rows * row_q8);
    defer gpa.free(fused_q8);

    for (0..rows) |r| {
        quant.mxfp4.quantizeBf16RowToQ8Device(
            src[r * row_bf16_bytes ..][0..row_bf16_bytes],
            ref_q8[r * row_q8 ..][0..row_q8],
        );
    }
    quantizeBf16ToQ80Parallel(src, par_q8, rows, cols, 4);
    try std.testing.expectEqualSlices(u8, ref_q8, par_q8);

    const row_q4 = q4RowBytes(cols);
    const ref_q4 = try gpa.alloc(u8, rows * row_q4);
    defer gpa.free(ref_q4);
    const par_q4 = try gpa.alloc(u8, rows * row_q4);
    defer gpa.free(par_q4);
    const pool_q4 = try gpa.alloc(u8, rows * row_q4);
    defer gpa.free(pool_q4);
    const fused_q4 = try gpa.alloc(u8, rows * row_q4);
    defer gpa.free(fused_q4);

    for (0..rows) |r| {
        scalarQ40Ref(src[r * row_bf16_bytes ..][0..row_bf16_bytes], ref_q4[r * row_q4 ..][0..row_q4], cols);
    }
    quantizeBf16ToQ40Parallel(src, par_q4, rows, cols, 4);
    try std.testing.expectEqualSlices(u8, ref_q4, par_q4);

    const ref_i8 = try gpa.alloc(i8, rows * cols);
    defer gpa.free(ref_i8);
    const ref_sc = try gpa.alloc(f32, rows);
    defer gpa.free(ref_sc);
    const par_i8 = try gpa.alloc(i8, rows * cols);
    defer gpa.free(par_i8);
    const par_sc = try gpa.alloc(f32, rows);
    defer gpa.free(par_sc);
    const pool_i8 = try gpa.alloc(i8, rows * cols);
    defer gpa.free(pool_i8);
    const pool_sc = try gpa.alloc(f32, rows);
    defer gpa.free(pool_sc);

    for (0..rows) |r| {
        ref_sc[r] = scalarInt8PerRowRef(src[r * row_bf16_bytes ..][0..row_bf16_bytes], ref_i8[r * cols ..][0..cols], cols);
    }
    quantizeBf16ToInt8PerRowParallel(src, par_i8, par_sc, rows, cols, 4);
    try std.testing.expectEqualSlices(i8, ref_i8, par_i8);
    try std.testing.expectEqualSlices(f32, ref_sc, par_sc);

    var pool = try QuantPool.init(gpa, io, 4);
    defer pool.deinit();
    pool.quantizeBf16ToQ80(src, pool_q8, rows, cols);
    pool.quantizeBf16ToQ40(src, pool_q4, rows, cols);
    pool.quantizeBf16ToQ80AndQ40(src, fused_q8, fused_q4, rows, cols);
    pool.quantizeBf16ToInt8PerRow(src, pool_i8, pool_sc, rows, cols);

    try std.testing.expectEqualSlices(u8, ref_q8, pool_q8);
    try std.testing.expectEqualSlices(u8, ref_q4, pool_q4);
    try std.testing.expectEqualSlices(u8, ref_q8, fused_q8);
    try std.testing.expectEqualSlices(u8, ref_q4, fused_q4);
    try std.testing.expectEqualSlices(i8, ref_i8, pool_i8);
    try std.testing.expectEqualSlices(f32, ref_sc, pool_sc);

    // Exhaustive finite-BF16 pattern sweep (normal & subnormal values across 0..65535)
    const sweep_cols: usize = 64;
    var sweep_src: [sweep_cols * 2]u8 = undefined;
    var sweep_ref_q8: [q8RowBytes(sweep_cols)]u8 = undefined;
    var sweep_got_q8: [q8RowBytes(sweep_cols)]u8 = undefined;
    var sweep_ref_q4: [q4RowBytes(sweep_cols)]u8 = undefined;
    var sweep_got_q4: [q4RowBytes(sweep_cols)]u8 = undefined;
    var sweep_ref_i8: [sweep_cols]i8 = undefined;
    var sweep_got_i8: [sweep_cols]i8 = undefined;
    var code: usize = 0;
    while (code < 65536) : (code += sweep_cols) {
        for (0..sweep_cols) |j| {
            const raw_u16: u16 = @intCast(code + j);
            // Skip NaN/Inf exponent (0xff) so scalar/vector clamp behavior is well-defined.
            const safe_u16: u16 = if ((raw_u16 & 0x7f80) == 0x7f80) 0 else raw_u16;
            std.mem.writeInt(u16, sweep_src[j * 2 ..][0..2], safe_u16, .little);
        }
        quant.mxfp4.quantizeBf16RowToQ8Device(&sweep_src, &sweep_ref_q8);
        quantizeBf16RowToQ80(&sweep_src, &sweep_got_q8);
        try std.testing.expectEqualSlices(u8, &sweep_ref_q8, &sweep_got_q8);

        scalarQ40Ref(&sweep_src, &sweep_ref_q4, sweep_cols);
        quantizeBf16RowToQ40(&sweep_src, &sweep_got_q4);
        try std.testing.expectEqualSlices(u8, &sweep_ref_q4, &sweep_got_q4);

        const s_ref = scalarInt8PerRowRef(&sweep_src, &sweep_ref_i8, sweep_cols);
        const s_got = quantizeBf16RowToInt8(&sweep_src, &sweep_got_i8);
        try std.testing.expectEqual(s_ref, s_got);
        try std.testing.expectEqualSlices(i8, &sweep_ref_i8, &sweep_got_i8);
    }

    // Non-multiple-of-8 column tail check for per-row INT8
    const tail_cols: usize = 13;
    var tail_src: [tail_cols * 2]u8 = undefined;
    for (0..tail_cols) |c| writeBf16(tail_src[c * 2 ..][0..2], @as(f32, @floatFromInt(c)) - 6.5);
    var tail_ref: [tail_cols]i8 = undefined;
    var tail_got: [tail_cols]i8 = undefined;
    const ref_tail_sc = scalarInt8PerRowRef(&tail_src, &tail_ref, tail_cols);
    const got_tail_sc = quantizeBf16RowToInt8(&tail_src, &tail_got);
    try std.testing.expectEqual(ref_tail_sc, got_tail_sc);
    try std.testing.expectEqualSlices(i8, &tail_ref, &tail_got);
}

test "VramBudgetTracker enforces ceiling and rejects overflow without mutating state" {
    const gib: u64 = 1024 * 1024 * 1024;
    var budget = VramBudgetTracker.init(22 * gib, 4 * gib);

    try std.testing.expectEqual(@as(u64, 4 * gib), budget.totalBytes());
    try std.testing.expectEqual(@as(u64, 18 * gib), budget.remainingBytes());

    try budget.reserve(10 * gib);
    try std.testing.expectEqual(@as(u64, 14 * gib), budget.totalBytes());
    try std.testing.expectEqual(@as(u64, 8 * gib), budget.remainingBytes());

    try budget.check(8 * gib);
    try std.testing.expectError(error.VramLimitExceeded, budget.reserve(8 * gib + 1));
    try std.testing.expectEqual(@as(u64, 14 * gib), budget.totalBytes());

    try std.testing.expectError(error.VramLimitExceeded, budget.check(std.math.maxInt(u64)));

    // Release restores headroom and allows subsequent reservation.
    budget.release(4 * gib);
    try std.testing.expectEqual(@as(u64, 10 * gib), budget.totalBytes());
    try budget.reserve(12 * gib);
    try std.testing.expectEqual(@as(u64, 22 * gib), budget.totalBytes());
    try std.testing.expectEqual(@as(u64, 0), budget.remainingBytes());
}

fn checkShardedOpenOom(gpa: Allocator, io: std.Io, dir_path: []const u8) error{OutOfMemory}!void {
    var loader = SafetensorsLoader.open(gpa, io, dir_path) catch |err| switch (err) {
        // `SafetensorsFile.open` maps JSON-parser OOM to `InvalidHeader`.
        error.OutOfMemory, error.InvalidHeader => return error.OutOfMemory,
        else => unreachable,
    };
    defer loader.deinit();
}

test "SafetensorsLoader handles every allocation failure without leaking" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();

    var p0: [4]u8 = undefined;
    writeBf16(p0[0..2], 1.0);
    writeBf16(p0[2..4], -1.0);
    const s0 = try buildTestSafetensors(gpa,
        \\{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}
    , &p0);
    defer gpa.free(s0);
    try tmp_dir.dir.writeFile(io, .{ .sub_path = "s1.safetensors", .data = s0 });
    try tmp_dir.dir.writeFile(io, .{
        .sub_path = "consolidated.safetensors.index.json",
        .data =
        \\{"weight_map":{"a":"s1.safetensors"}}
        ,
    });

    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);
    try std.testing.checkAllAllocationFailures(gpa, checkShardedOpenOom, .{ io, dir_path });
}
