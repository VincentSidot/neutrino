//! Zero-allocation structured logger (`std_options.logFn`, `#103`).
//!
//! Compiles with `.log_level = .debug` in `neutrino-serve` and filters at
//! runtime via `NEUTRINO_LOG` / `--log-level` (e.g. `"info,vram=debug,tts=debug"`).
//! Every log line is formatted into a stack `[1024]u8` buffer (`0` heap
//! allocations) and flushed in a single atomic `write(2, ...)` syscall so
//! concurrent HTTP/GPU/audio worker threads never interleave mid-line.

const std = @import("std");
const builtin = @import("builtin");

/// Errors returned while parsing a `NEUTRINO_LOG` / `--log-level` filter spec.
pub const Error = error{
    InvalidLogLevel,
    TooManyScopeRules,
};

/// Maximum number of per-scope level overrides in a single filter spec.
pub const max_scope_rules: usize = 16;

/// Single scope override (`scope=level`, e.g. `vram=debug`).
pub const ScopeRule = struct {
    name_buf: [24]u8 = @splat(0),
    name_len: u8 = 0,
    level: std.log.Level = .info,

    /// Returns the stored scope name slice.
    pub fn name(self: *const ScopeRule) []const u8 {
        return self.name_buf[0..self.name_len];
    }
};

/// Parsed runtime log filter (default level + optional per-scope overrides).
pub const Filter = struct {
    default_level: std.log.Level = .info,
    rules: [max_scope_rules]ScopeRule = @splat(.{}),
    rule_count: usize = 0,

    /// Parses a comma-separated log filter spec (e.g. `"info,vram=debug,http=warn"`).
    /// Empty or whitespace-only specs leave the default `.info` filter unchanged.
    pub fn parse(spec: []const u8) Error!Filter {
        var f: Filter = .{};
        var it = std.mem.splitScalar(u8, spec, ',');
        while (it.next()) |raw_part| {
            const part = std.mem.trim(u8, raw_part, " \t\r\n");
            if (part.len == 0) continue;
            if (std.mem.findScalar(u8, part, '=')) |eq| {
                const scope_name = std.mem.trim(u8, part[0..eq], " \t");
                const level_str = std.mem.trim(u8, part[eq + 1 ..], " \t");
                if (scope_name.len == 0 or scope_name.len > 24) return error.InvalidLogLevel;
                const lvl = parseLevel(level_str) orelse return error.InvalidLogLevel;
                var updated = false;
                for (f.rules[0..f.rule_count]) |*existing| {
                    if (std.mem.eql(u8, existing.name(), scope_name)) {
                        existing.level = lvl;
                        updated = true;
                        break;
                    }
                }
                if (!updated) {
                    if (f.rule_count >= max_scope_rules) return error.TooManyScopeRules;
                    var rule: ScopeRule = .{ .level = lvl, .name_len = @intCast(scope_name.len) };
                    @memcpy(rule.name_buf[0..scope_name.len], scope_name);
                    f.rules[f.rule_count] = rule;
                    f.rule_count += 1;
                }
            } else {
                f.default_level = parseLevel(part) orelse return error.InvalidLogLevel;
            }
        }
        return f;
    }

    /// Returns `true` if a record with `(level, scope_name)` passes this filter.
    pub fn allows(self: *const Filter, level: std.log.Level, scope_name: []const u8) bool {
        const limit = self.levelForScope(scope_name);
        return @backingInt(level) <= @backingInt(limit);
    }

    /// Returns the active threshold for `scope_name`.
    pub fn levelForScope(self: *const Filter, scope_name: []const u8) std.log.Level {
        for (self.rules[0..self.rule_count]) |*r| {
            if (std.mem.eql(u8, r.name(), scope_name)) return r.level;
        }
        return self.default_level;
    }
};

/// Parses a single level name (`err`/`error`, `warn`/`warning`, `info`, `debug`).
pub fn parseLevel(s: []const u8) ?std.log.Level {
    if (std.ascii.eqlIgnoreCase(s, "err") or std.ascii.eqlIgnoreCase(s, "error")) return .err;
    if (std.ascii.eqlIgnoreCase(s, "warn") or std.ascii.eqlIgnoreCase(s, "warning")) return .warn;
    if (std.ascii.eqlIgnoreCase(s, "info")) return .info;
    if (std.ascii.eqlIgnoreCase(s, "debug")) return .debug;
    return null;
}

/// Output mode for formatted lines (`auto` uses ANSI colors only on a TTY).
pub const ColorMode = enum(u8) {
    auto = 0,
    never = 1,
    always = 2,
};

// Process-wide immutable-after-startup logger configuration (configured once in `main` before spawning threads).
// zlinter-disable-next-line no_host_global_vars - Process-wide std_options.logFn state required by std.log ABI
var g_default_level: std.atomic.Value(u8) = .init(@backingInt(std.log.Level.info));
// zlinter-disable-next-line no_host_global_vars - Process-wide std_options.logFn state required by std.log ABI
var g_rule_count: std.atomic.Value(usize) = .init(0);
// zlinter-disable-next-line no_host_global_vars - Process-wide std_options.logFn state required by std.log ABI
var g_rules: [max_scope_rules]ScopeRule = @splat(.{});
// zlinter-disable-next-line no_host_global_vars - Process-wide std_options.logFn state required by std.log ABI
var g_use_color: std.atomic.Value(u8) = .init(0); // 0 = unset/auto, 1 = plain, 2 = ansi

/// Configures the process-wide runtime log filter from `spec` (called at startup before spawning threads).
pub fn configure(spec: ?[]const u8, no_color: bool) Error!void {
    const f = if (spec) |s| try Filter.parse(s) else Filter{};
    g_rule_count.store(0, .release);
    for (0..f.rule_count) |i| g_rules[i] = f.rules[i];
    g_default_level.store(@backingInt(f.default_level), .release);
    g_rule_count.store(f.rule_count, .release);

    const color_state: u8 = if (no_color) 1 else if (stderrIsTty()) 2 else 1;
    g_use_color.store(color_state, .release);
}

fn activeAllows(level: std.log.Level, scope_name: []const u8) bool {
    const count = g_rule_count.load(.acquire);
    for (g_rules[0..count]) |*r| {
        if (std.mem.eql(u8, r.name(), scope_name)) {
            return @backingInt(level) <= @backingInt(r.level);
        }
    }
    const def_lvl: std.log.Level = @fromBackingInt(@intCast(g_default_level.load(.acquire)));
    return @backingInt(level) <= @backingInt(def_lvl);
}

fn stderrIsTty() bool {
    if (builtin.os.tag == .linux) {
        var termios: std.os.linux.termios = undefined;
        const rc = std.os.linux.ioctl(2, std.os.linux.T.CGETS, @intFromPtr(&termios));
        return rc == 0;
    }
    return false;
}

fn wallClockHmsMs() struct { h: u32, m: u32, s: u32, ms: u32 } {
    if (builtin.os.tag == .linux) {
        var ts: std.os.linux.timespec = .{ .sec = 0, .nsec = 0 };
        _ = std.os.linux.clock_gettime(.REALTIME, &ts);
        const sec_u: u64 = if (ts.sec > 0) @intCast(ts.sec) else 0;
        const nsec_u: u64 = if (ts.nsec > 0) @intCast(ts.nsec) else 0;
        const day_sec: u32 = @intCast(sec_u % 86_400);
        return .{
            .h = day_sec / 3600,
            .m = (day_sec % 3600) / 60,
            .s = day_sec % 60,
            .ms = @intCast((nsec_u / 1_000_000) % 1000),
        };
    }
    return .{ .h = 0, .m = 0, .s = 0, .ms = 0 };
}

fn levelTag(level: std.log.Level) []const u8 {
    return switch (level) {
        .err => "ERR",
        .warn => "WRN",
        .info => "INF",
        .debug => "DBG",
    };
}

fn levelAnsi(level: std.log.Level) []const u8 {
    return switch (level) {
        .err => "\x1b[31m",
        .warn => "\x1b[33m",
        .info => "\x1b[36m",
        .debug => "\x1b[90m",
    };
}

/// Formats one structured log line into caller-provided `buf` (`0` heap allocations).
/// Truncates cleanly with `...\n` if the formatted message exceeds `buf.len`.
pub fn formatLine(
    buf: []u8,
    h: u32,
    m: u32,
    s: u32,
    ms: u32,
    level: std.log.Level,
    scope_name: []const u8,
    use_color: bool,
    comptime fmt: []const u8,
    args: anytype,
) []const u8 {
    if (buf.len < 8) return buf[0..0];
    const max_body = buf.len - 1; // reserve trailing '\n'
    const prefix = if (use_color)
        std.mem.print(buf[0..max_body], "\x1b[90m{d:0>2}:{d:0>2}:{d:0>2}.{d:0>3}\x1b[0m {s}{s}\x1b[0m \x1b[1m({s})\x1b[0m ", .{
            h, m, s, ms, levelAnsi(level), levelTag(level), scope_name,
        }) catch buf[0..0]
    else
        std.mem.print(buf[0..max_body], "{d:0>2}:{d:0>2}:{d:0>2}.{d:0>3} {s} ({s}) ", .{
            h, m, s, ms, levelTag(level), scope_name,
        }) catch buf[0..0];

    const rem = buf[prefix.len..max_body];
    const body = std.mem.print(rem, fmt, args) catch blk: {
        // Truncate cleanly without failing or allocating.
        var fbs = std.Io.Writer.fixed(rem);
        fbs.print(fmt, args) catch |err| switch (err) {
            error.WriteFailed => {},
        };
        const used = fbs.end;
        if (rem.len >= 3) {
            const cut = @min(used, rem.len - 3);
            @memcpy(rem[cut .. cut + 3], "...");
            break :blk rem[0 .. cut + 3];
        }
        break :blk rem[0..used];
    };

    const total = prefix.len + body.len;
    buf[total] = '\n';
    return buf[0 .. total + 1];
}

fn writeStderrAll(bytes: []const u8) void {
    if (builtin.os.tag == .linux) {
        var off: usize = 0;
        while (off < bytes.len) {
            const rc = std.os.linux.write(2, bytes.ptr + off, bytes.len - off);
            if (@as(isize, @bitCast(rc)) <= 0) break;
            off += rc;
        }
    }
}

/// Zero-allocation `std.Options.logFn` implementation for `neutrino-serve` (`#103`).
pub fn logFn(
    comptime message_level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    const scope_name = @tagName(scope);
    if (!activeAllows(message_level, scope_name)) return;

    var color_state = g_use_color.load(.acquire);
    if (color_state == 0) {
        color_state = if (stderrIsTty()) 2 else 1;
        g_use_color.store(color_state, .release);
    }
    const clk = wallClockHmsMs();
    var stack_buf: [1024]u8 = undefined;
    const line = formatLine(
        &stack_buf,
        clk.h,
        clk.m,
        clk.s,
        clk.ms,
        message_level,
        scope_name,
        color_state == 2,
        format,
        args,
    );
    writeStderrAll(line);
}

test "Filter.parse handles global levels, per-scope overrides, and rejects invalid specs" {
    const f = try Filter.parse("info,vram=debug, http=warn , tts=error");
    try std.testing.expectEqual(std.log.Level.info, f.default_level);
    try std.testing.expect(f.allows(.info, "serve"));
    try std.testing.expect(!f.allows(.debug, "serve"));
    try std.testing.expect(f.allows(.debug, "vram"));
    try std.testing.expect(!f.allows(.info, "http"));
    try std.testing.expect(f.allows(.warn, "http"));
    try std.testing.expect(!f.allows(.warn, "tts"));
    try std.testing.expect(f.allows(.err, "tts"));

    // Duplicate scope updates in place.
    const dup = try Filter.parse("warn,vram=debug,vram=err");
    try std.testing.expectEqual(@as(usize, 1), dup.rule_count);
    try std.testing.expectEqual(std.log.Level.err, dup.levelForScope("vram"));

    try std.testing.expectError(error.InvalidLogLevel, Filter.parse("trace"));
    try std.testing.expectError(error.InvalidLogLevel, Filter.parse("=debug"));
    try std.testing.expectError(error.InvalidLogLevel, Filter.parse("vram=loud"));
}

test "formatLine formats plain and ANSI lines in stack buffer without allocating" {
    var buf: [256]u8 = undefined;
    const plain = formatLine(&buf, 9, 4, 5, 42, .info, "vram", false, "shrink ceil={d}", .{22000});
    try std.testing.expectEqualStrings("09:04:05.042 INF (vram) shrink ceil=22000\n", plain);

    var tiny: [36]u8 = undefined;
    const trunc = formatLine(&tiny, 1, 2, 3, 4, .warn, "http", false, "a very long message that overflows", .{});
    try std.testing.expect(std.mem.endsWith(u8, trunc, "...\n"));
    try std.testing.expectEqual(@as(usize, 36), trunc.len);
}
