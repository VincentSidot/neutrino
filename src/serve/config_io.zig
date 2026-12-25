//! Shared ZON/JSON config file I/O, tilde expansion, strict schema parsing,
//! and NemoChonk parameter validation shared by `config.zig` and `daemon_config.zig` (`#165`).

const std = @import("std");
const log = std.log.scoped(.serve);

const Allocator = std.mem.Allocator;

/// Config file format supported by `--config` and `--daemon`.
pub const Format = enum {
    zon,
    json,
};

/// Errors returned by shared config file I/O, parsing, and parameter checks.
pub const Error = error{
    OutOfMemory,
    ConfigReadFailed,
    InvalidConfig,
};

/// Expands a leading `~` or `~/` using `home_dir`.
/// Leaves paths without a leading `~`, `~user/...` paths, and all paths when
/// `home_dir` is null/empty unchanged.
pub fn expandTilde(arena: Allocator, path: []const u8, home_dir: ?[]const u8) Allocator.Error![]const u8 {
    const home = home_dir orelse return path;
    if (home.len == 0 or path.len == 0 or path[0] != '~') return path;
    if (path.len == 1) return try arena.dupe(u8, home);
    if (path[1] != '/') return path;

    const trimmed_home = std.mem.trimEnd(u8, home, "/");
    return arena.print("{s}{s}", .{ trimmed_home, path[1..] });
}

/// Applies `expandTilde` to an optional path slice.
pub fn expandOptionalTilde(arena: Allocator, path: ?[]const u8, home_dir: ?[]const u8) Allocator.Error!?[]const u8 {
    const p = path orelse return null;
    return try expandTilde(arena, p, home_dir);
}

/// Detects config format from the file extension (`.zon` / `.json`), falling
/// back to inspecting the first non-whitespace token.
pub fn detectFormat(path_hint: []const u8, bytes: []const u8) ?Format {
    if (std.mem.endsWith(u8, path_hint, ".zon")) return .zon;
    if (std.mem.endsWith(u8, path_hint, ".json")) return .json;

    const trimmed = std.mem.trimStart(u8, bytes, " \t\r\n");
    if (trimmed.len == 0) return null;
    if (trimmed[0] == '{') return .json;
    if (trimmed[0] == '.' or (trimmed.len >= 2 and trimmed[0] == '/' and trimmed[1] == '/')) return .zon;
    return null;
}

/// Reads a config file up to `max_bytes` into `aa`.
pub fn readFileAll(
    aa: Allocator,
    io: std.Io,
    path: []const u8,
    max_bytes: u64,
    log_errors: bool,
) Error![]u8 {
    const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch |err| {
        if (log_errors) log.err("failed to open config '{s}': {t}", .{ path, err });
        return error.ConfigReadFailed;
    };
    defer file.close(io);
    const st = file.stat(io) catch |err| {
        if (log_errors) log.err("failed to stat config '{s}': {t}", .{ path, err });
        return error.ConfigReadFailed;
    };
    if (st.size > max_bytes) {
        if (log_errors) log.err("config '{s}' exceeds {d} byte limit ({d} bytes)", .{ path, max_bytes, st.size });
        return error.InvalidConfig;
    }
    const buf = try aa.alloc(u8, @intCast(st.size));
    const n = file.readPositionalAll(io, buf, 0) catch |err| {
        if (log_errors) log.err("failed to read config '{s}': {t}", .{ path, err });
        return error.ConfigReadFailed;
    };
    if (n != buf.len) return error.ConfigReadFailed;
    return buf;
}

/// Strictly parses a ZON buffer into `T` (rejecting unknown fields).
pub fn parseZonStruct(
    comptime T: type,
    gpa: Allocator,
    arena: Allocator,
    path_hint: []const u8,
    source: [:0]const u8,
    log_errors: bool,
) Error!T {
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    return std.zon.parse.fromSlice(T, .{
        .gpa = gpa,
        .arena = arena,
        .source = source,
        .diagnostics = &diagnostics,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ParseZon => {
            if (log_errors) {
                log.err("invalid ZON config '{s}':\n{f}", .{ path_hint, diagnostics.fmt(path_hint) });
            }
            return error.InvalidConfig;
        },
    };
}

/// Strictly parses a JSON buffer into `T` (rejecting unknown fields).
pub fn parseJsonStruct(
    comptime T: type,
    arena: Allocator,
    path_hint: []const u8,
    source: []const u8,
    log_errors: bool,
) Error!T {
    return std.json.parseFromSliceLeaky(T, arena, source, .{
        .ignore_unknown_fields = false,
        .allocate = .alloc_always,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            if (log_errors) log.err("invalid JSON config '{s}' ({t})", .{ path_hint, err });
            return error.InvalidConfig;
        },
    };
}

/// Parses either ZON or JSON bytes into `T` according to `path_hint` or content.
pub fn parseStructBytes(
    comptime T: type,
    gpa: Allocator,
    arena: Allocator,
    path_hint: []const u8,
    bytes: []const u8,
    log_errors: bool,
) Error!T {
    const fmt = detectFormat(path_hint, bytes) orelse {
        if (log_errors) log.err("unrecognized config format for '{s}' (expected .zon or .json)", .{path_hint});
        return error.InvalidConfig;
    };
    return switch (fmt) {
        .zon => blk: {
            const z = try arena.dupeSentinel(u8, bytes, 0);
            break :blk parseZonStruct(T, gpa, arena, path_hint, z, log_errors);
        },
        .json => parseJsonStruct(T, arena, path_hint, bytes, log_errors),
    };
}

/// Validates shared NemoChonk runtime parameters (`ctx`, `mtp`, `cold_policy`, `kv_mode`).
pub fn validateNemoChonkParams(
    ctx: u32,
    mtp: u32,
    cold_policy: []const u8,
    kv_mode: []const u8,
    label: []const u8,
    log_errors: bool,
) error{InvalidConfig}!void {
    if (ctx < 512 or ctx > 1_048_576) {
        if (log_errors) log.err("{s}: nemochonk ctx ({d}) must be in 512..1048576", .{ label, ctx });
        return error.InvalidConfig;
    }
    if (mtp > 3) {
        if (log_errors) log.err("{s}: nemochonk mtp ({d}) must be in 0..3", .{ label, mtp });
        return error.InvalidConfig;
    }
    if (!std.mem.eql(u8, cold_policy, "silent") and
        !std.mem.eql(u8, cold_policy, "balanced") and
        !std.mem.eql(u8, cold_policy, "max"))
    {
        if (log_errors) log.err("{s}: invalid nemochonk cold_policy '{s}' (expected silent, balanced, or max)", .{ label, cold_policy });
        return error.InvalidConfig;
    }
    if (!std.mem.eql(u8, kv_mode, "auto") and
        !std.mem.eql(u8, kv_mode, "f16") and
        !std.mem.eql(u8, kv_mode, "q8_0") and
        !std.mem.eql(u8, kv_mode, "sealkv_q4_1"))
    {
        if (log_errors) log.err("{s}: invalid nemochonk kv_mode '{s}' (expected auto, f16, q8_0, or sealkv_q4_1)", .{ label, kv_mode });
        return error.InvalidConfig;
    }
}
