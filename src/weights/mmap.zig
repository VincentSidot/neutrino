//! Shared POSIX read-only `mmap` helpers and Linux `/proc/meminfo` host-RAM
//! reader reused across `weights`, `dflash`, `glimmer`, `nemochonk`, `vision`,
//! and `serve` (`#166`).

const std = @import("std");
const builtin = @import("builtin");

const log = std.log.scoped(.weights_mmap);

/// Errors returned by read-only `mmap` helpers.
pub const Error = error{
    OpenFailed,
    MmapFailed,
    EmptyMapping,
};

/// POSIX mapping visibility mode.
pub const MapType = enum {
    shared,
    private,
};

/// Optional `madvise` access pattern hint applied immediately after mapping.
pub const Advice = enum {
    none,
    random,
    sequential,
};

/// Page-aligned read-only mapping together with the exact requested sub-slice.
pub const MappedSpan = struct {
    mapping: []align(std.heap.page_size_min) const u8,
    slice: []const u8,

    /// Unmaps the underlying pages, optionally advising `MADV_DONTNEED` first.
    pub fn deinit(self: *MappedSpan, dontneed: bool) void {
        unmapReadOnly(self.mapping, dontneed);
        self.* = undefined;
    }
};

/// Opens `path` read-only and maps `[0, len)` into virtual memory (`0` heap allocations).
pub fn mapFileReadOnly(
    io: std.Io,
    path: []const u8,
    len: usize,
    map_type: MapType,
) Error![]align(std.heap.page_size_min) const u8 {
    if (len == 0) return error.EmptyMapping;
    const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.OpenFailed;
    defer file.close(io);
    const flags: std.posix.MAP = switch (map_type) {
        .shared => .{ .TYPE = .SHARED },
        .private => .{ .TYPE = .PRIVATE },
    };
    return std.posix.mmap(null, len, .{ .READ = true }, flags, file.handle, 0) catch return error.MmapFailed;
}

/// Opens `path` read-only and maps the page-aligned span covering `[file_off, file_off + n_bytes)`.
pub fn mapSpanReadOnly(
    io: std.Io,
    path: []const u8,
    file_off: u64,
    n_bytes: u64,
    map_type: MapType,
    advice: Advice,
) Error!MappedSpan {
    if (n_bytes == 0) return error.EmptyMapping;
    const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.OpenFailed;
    defer file.close(io);

    const page: u64 = std.heap.page_size_min;
    const aligned_off: u64 = file_off & ~(page - 1);
    const delta: usize = @intCast(file_off - aligned_off);
    const map_len: usize = @intCast(@as(u64, delta) + n_bytes);
    const flags: std.posix.MAP = switch (map_type) {
        .shared => .{ .TYPE = .SHARED },
        .private => .{ .TYPE = .PRIVATE },
    };
    const mapped = std.posix.mmap(
        null,
        map_len,
        .{ .READ = true },
        flags,
        file.handle,
        @intCast(aligned_off),
    ) catch return error.MmapFailed;

    switch (advice) {
        .none => {},
        .random => std.posix.madvise(mapped.ptr, mapped.len, std.posix.MADV.RANDOM) catch |err| {
            log.debug("madvise(RANDOM) skipped: {t}", .{err});
        },
        .sequential => std.posix.madvise(mapped.ptr, mapped.len, std.posix.MADV.SEQUENTIAL) catch |err| {
            log.debug("madvise(SEQUENTIAL) skipped: {t}", .{err});
        },
    }

    return .{
        .mapping = mapped,
        .slice = mapped[delta..][0..@intCast(n_bytes)],
    };
}

/// Releases a read-only mapping created by `mapFileReadOnly` or `mapSpanReadOnly`.
pub fn unmapReadOnly(mapping: []align(std.heap.page_size_min) const u8, dontneed: bool) void {
    if (dontneed) {
        std.posix.madvise(@constCast(mapping.ptr), mapping.len, std.posix.MADV.DONTNEED) catch |err| {
            log.debug("madvise(DONTNEED) skipped: {t}", .{err});
        };
    }
    std.posix.munmap(mapping);
}

/// Parsed Linux `/proc/meminfo` snapshot in KiB (`#166`, `#205`).
pub const MemInfo = struct {
    total_kib: ?u64 = null,
    available_kib: ?u64 = null,
    free_kib: ?u64 = null,
    cached_kib: u64 = 0,

    /// Total system RAM in MiB (`0` when unavailable).
    pub fn totalMib(self: MemInfo) u64 {
        return (self.total_kib orelse 0) >> 10;
    }

    /// Used system RAM in MiB (`MemTotal - MemAvailable`, matching `free`/`htop`/`btop`).
    pub fn usedMib(self: MemInfo) u64 {
        const tot = self.total_kib orelse return 0;
        const av = self.available_kib orelse self.free_kib orelse 0;
        return (tot -| av) >> 10;
    }

    /// Available system RAM in MiB (`MemAvailable` falling back to `MemFree`).
    pub fn availableMib(self: MemInfo) u64 {
        return (self.available_kib orelse self.free_kib orelse 0) >> 10;
    }

    /// Linux page-cache size in MiB (`Cached:` field from `/proc/meminfo`).
    pub fn cachedMib(self: MemInfo) u64 {
        return self.cached_kib >> 10;
    }
};

/// Parses `MemTotal`, `MemAvailable`, `MemFree`, and `Cached` (in KiB) from `/proc/meminfo` bytes.
pub fn parseProcMeminfo(raw: []const u8) MemInfo {
    var out: MemInfo = .{};
    var found_cached = false;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemTotal:")) {
            out.total_kib = parseKibValue(line["MemTotal:".len..]);
        } else if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            out.available_kib = parseKibValue(line["MemAvailable:".len..]);
        } else if (std.mem.startsWith(u8, line, "MemFree:")) {
            out.free_kib = parseKibValue(line["MemFree:".len..]);
        } else if (std.mem.startsWith(u8, line, "Cached:")) {
            if (parseKibValue(line["Cached:".len..])) |v| {
                out.cached_kib = v;
                found_cached = true;
            }
        }
        if (out.total_kib != null and out.available_kib != null and out.free_kib != null and found_cached) break;
    }
    return out;
}

fn parseKibValue(rest: []const u8) ?u64 {
    const trimmed = std.mem.trimStart(u8, rest, " \t");
    var end: usize = 0;
    while (end < trimmed.len and trimmed[end] >= '0' and trimmed[end] <= '9') : (end += 1) {}
    if (end == 0) return null;
    return std.fmt.parseInt(u64, trimmed[0..end], 10) catch null;
}

/// Reads `/proc/meminfo` on Linux via `std.Io` (returns empty `MemInfo` on non-Linux/error).
pub fn readProcMeminfo(io: std.Io) MemInfo {
    if (comptime builtin.os.tag != .linux) return .{};
    const file = std.Io.Dir.openFileAbsolute(io, "/proc/meminfo", .{}) catch return .{};
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var reader = file.readerStreaming(io, &.{});
    var filled: usize = 0;
    while (filled < buf.len) {
        var slices = [_][]u8{buf[filled..]};
        const n = reader.interface.readVec(&slices) catch break;
        if (n == 0) break;
        filled += n;
    }
    return parseProcMeminfo(buf[0..filled]);
}

/// Direct Linux syscall `/proc/meminfo` reader for contexts without a `std.Io` handle.
pub fn readProcMeminfoDirect() MemInfo {
    if (comptime builtin.os.tag != .linux) return .{};
    const fd = std.os.linux.open("/proc/meminfo", .{ .ACCMODE = .RDONLY }, 0);
    if (@as(isize, @bitCast(fd)) < 0) return .{};
    defer _ = std.os.linux.close(@intCast(fd));

    var buf: [4096]u8 = undefined;
    const n_raw = std.os.linux.read(@intCast(fd), &buf, buf.len);
    const n_signed: isize = @bitCast(n_raw);
    if (n_signed <= 0) return .{};
    return parseProcMeminfo(buf[0..@intCast(n_signed)]);
}

/// Hints Linux to immediately drop clean page-cache pages for `path` (`POSIX_FADV_DONTNEED`, `#205`).
pub fn adviseFileDontNeed(path: []const u8) void {
    if (comptime builtin.os.tag != .linux) return;
    if (path.len == 0 or path.len >= std.os.linux.PATH_MAX) return;
    if (std.mem.findScalar(u8, path, 0) != null) return;
    var path_buf: [std.os.linux.PATH_MAX]u8 = undefined;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const path_z: [:0]const u8 = path_buf[0..path.len :0];
    const fd_raw = std.os.linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, 0);
    const fd_signed: isize = @bitCast(fd_raw);
    if (fd_signed < 0) return;
    const fd: std.os.linux.fd_t = @intCast(fd_signed);
    defer _ = std.os.linux.close(fd);
    const posix_fadv_dontneed: usize = 4;
    _ = std.os.linux.syscall4(.fadvise64, @intCast(fd_signed), 0, 0, posix_fadv_dontneed);
}

test "parseProcMeminfo extracts total, available, cached, and used MiB accurately (#166, #205)" {
    const sample =
        \\MemTotal:       65536000 kB
        \\MemFree:        10240000 kB
        \\MemAvailable:   40960000 kB
        \\Buffers:          512000 kB
        \\Cached:         24576000 kB
        \\SwapCached:       128000 kB
        \\
    ;
    const info = parseProcMeminfo(sample);
    try std.testing.expectEqual(@as(?u64, 65_536_000), info.total_kib);
    try std.testing.expectEqual(@as(?u64, 40_960_000), info.available_kib);
    try std.testing.expectEqual(@as(u64, 24_576_000), info.cached_kib);
    try std.testing.expectEqual(@as(u64, 64_000), info.totalMib());
    try std.testing.expectEqual(@as(u64, 40_000), info.availableMib());
    try std.testing.expectEqual(@as(u64, 24_000), info.usedMib());
    try std.testing.expectEqual(@as(u64, 24_000), info.cachedMib());
}
