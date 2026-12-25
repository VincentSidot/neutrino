//! Shared L3 NVMe disk-cache primitives (`#161`): unified `Stats`, atomic
//! scatter-gather `.tmp` + POSIX `rename` I/O, streaming `Wyhash`, hex naming,
//! namespace hashing, and in-place flag patching.
//!
//! Used by Qwen4 (`src/serve/disk_cache.zig`), NemoChonk (`src/nemochonk/disk_cache.zig`),
//! and Muse-Glimmer (`src/glimmer/disk_cache.zig`), and provides the single
//! storage/framing seam where `#160` plugs in streaming AEAD encryption.

const std = @import("std");
const log = std.log.scoped(.l3_cache);

/// Errors returned by L3 NVMe disk cache operations.
pub const Error = error{
    OutOfMemory,
    CorruptOrMissing,
    IoFailed,
    Incompatible,
    KeyLocked,
};

/// Unified live telemetry snapshot for any L3 NVMe KV disk cache
/// (`/v1/cache/stats` & `/health`, `#161`).
pub const Stats = struct {
    enabled: bool = false,
    blocks: u32 = 0,
    snaps: u32 = 0,
    used_bytes: u64 = 0,
    max_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    writes: u64 = 0,
    evictions: u64 = 0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,
    pending_writes: u32 = 0,
    encrypted_entries: u32 = 0,
    locked_entries: u32 = 0,
    keys_loaded: u32 = 0,
    require_key: bool = false,
};

/// Hashes a user-provided namespace string into a non-zero `u64` (`0` = default).
pub fn hashNamespace(ns: ?[]const u8) u64 {
    const s = ns orelse return 0;
    if (s.len == 0) return 0;
    const v = std.hash.Wyhash.hash(0x6e73_3639_7461_7531, s);
    return if (v == 0) 1 else v;
}

/// Formats a 64-bit hash key as `<16-lowercase-hex><ext>` into `buf` (zero alloc).
pub fn formatHexName(buf: []u8, key_hash: u64, ext: []const u8) []const u8 {
    const digits = "0123456789abcdef";
    std.debug.assert(buf.len >= 16 + ext.len);
    for (0..16) |i| {
        const shift: u6 = @intCast((15 - i) * 4);
        buf[i] = digits[@intCast((key_hash >> shift) & 0xf)];
    }
    @memcpy(buf[16 .. 16 + ext.len], ext);
    return buf[0 .. 16 + ext.len];
}

/// Returns current real wall-clock timestamp in milliseconds (clamped >= 0).
pub fn nowWallMs(io: std.Io) u64 {
    const ns = std.Io.Clock.real.now(io).nanoseconds;
    if (ns <= 0) return 0;
    return @intCast(@divTrunc(ns, std.time.ns_per_ms));
}

/// Writes `data` at positional offset `off.*` and advances `off.*`.
pub fn writeAllAt(io: std.Io, file: std.Io.File, data: []const u8, off: *u64) Error!void {
    if (data.len == 0) return;
    file.writePositionalAll(io, data, off.*) catch return error.IoFailed;
    off.* += data.len;
}

/// Reads `dst.len` bytes at positional offset `off.*` and advances `off.*`.
pub fn readAllAt(io: std.Io, file: std.Io.File, dst: []u8, off: *u64) Error!void {
    if (dst.len == 0) return;
    const n = file.readPositionalAll(io, dst, off.*) catch return error.CorruptOrMissing;
    if (n != dst.len) return error.CorruptOrMissing;
    off.* += dst.len;
}

/// Computes an incremental `Wyhash` across scatter-gather slices with zero copies.
pub fn hashSlices(seed: u64, slices: []const []const u8) u64 {
    var h = std.hash.Wyhash.init(seed);
    for (slices) |s| {
        if (s.len > 0) h.update(s);
    }
    return h.final();
}

/// Atomically persists scatter-gather `slices` to `dir/final_name` via `dir/tmp_name`
/// + POSIX `rename`, cleaning up `tmp_name` on any write or rename error.
/// Returns total bytes written.
pub fn writeSlicesAtomic(
    io: std.Io,
    dir: std.Io.Dir,
    tmp_name: []const u8,
    final_name: []const u8,
    slices: []const []const u8,
) Error!u64 {
    const file = dir.createFile(io, tmp_name, .{ .truncate = true }) catch return error.IoFailed;
    var off: u64 = 0;
    var write_ok = true;
    for (slices) |s| {
        writeAllAt(io, file, s, &off) catch {
            write_ok = false;
            break;
        };
    }
    file.close(io);
    if (!write_ok) {
        dir.deleteFile(io, tmp_name) catch |err| log.debug("delete failed .tmp {s}: {t}", .{ tmp_name, err });
        return error.IoFailed;
    }

    std.Io.Dir.rename(dir, tmp_name, dir, final_name, io) catch |err| {
        log.warn("atomic rename {s} -> {s} failed: {t}", .{ tmp_name, final_name, err });
        dir.deleteFile(io, tmp_name) catch |derr| log.debug("delete .tmp after rename failure: {t}", .{derr});
        return error.IoFailed;
    };
    return off;
}

/// Patches a single little-endian `u32` flag word at `byte_offset` in `dir/name`
/// (used for `pinNamespace` persistence without re-hashing multi-hundred-MB payloads).
pub fn patchU32Flag(
    io: std.Io,
    dir: std.Io.Dir,
    name: []const u8,
    byte_offset: u64,
    mask: u32,
    set_bit: bool,
) void {
    const file = dir.openFile(io, name, .{ .mode = .read_write }) catch |err| {
        log.debug("patchU32Flag open {s} failed: {t}", .{ name, err });
        return;
    };
    defer file.close(io);
    var flag_bytes: [4]u8 = undefined;
    const n = file.readPositionalAll(io, &flag_bytes, byte_offset) catch return;
    if (n != 4) return;
    var flags = std.mem.readInt(u32, &flag_bytes, .little);
    if (set_bit) flags |= mask else flags &= ~mask;
    std.mem.writeInt(u32, &flag_bytes, flags, .little);
    file.writePositionalAll(io, &flag_bytes, byte_offset) catch |err| {
        log.debug("patchU32Flag write {s} failed: {t}", .{ name, err });
    };
}

test "blob_io formatHexName, hashNamespace, and atomic scatter write" {
    const io = std.testing.io;
    const dir_path = "zig-out/test_l3_blob_io";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    var nbuf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("000000000000002a.nl3", formatHexName(&nbuf, 0x2a, ".nl3"));
    try std.testing.expectEqual(@as(u64, 0), hashNamespace(null));
    try std.testing.expectEqual(@as(u64, 0), hashNamespace(""));
    try std.testing.expect(hashNamespace("ns-a") != hashNamespace("ns-b"));

    const parts = [_][]const u8{ "ABCD", "1234", "xyz" };
    const written = try writeSlicesAtomic(io, dir, "item.tmp", "item.bin", &parts);
    try std.testing.expectEqual(@as(u64, 11), written);

    const f = try dir.openFile(io, "item.bin", .{});
    defer f.close(io);
    var got: [11]u8 = undefined;
    var off: u64 = 0;
    try readAllAt(io, f, &got, &off);
    try std.testing.expectEqualStrings("ABCD1234xyz", &got);
}
