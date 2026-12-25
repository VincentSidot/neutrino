//! Build profile loader (`-Dprofile=<name>` from `profiles/<name>.zon`, `#90`).

const std = @import("std");

/// Reusable build configuration loaded via `-Dprofile=<name>` (`profiles/<name>.zon`)
/// or `-Dprofile=<path.zon>`. Any explicit `-D...` flag on the command line overrides
/// the value from the profile.
pub const BuildProfile = struct {
    description: []const u8 = "",
    target_model: ?[]const u8 = null,
    pack: ?bool = null,
    clock: ?bool = null,
    max_rows: ?u32 = null,
    max_slots: ?u32 = null,
    prefill_rows: ?u32 = null,
    max_ctx: ?u32 = null,
    kv_q8_0: ?bool = null,
    kv_q4_1: ?bool = null,
    kv_host: ?bool = null,
    elastic_vram: ?bool = null,
    kv_hot_blocks: ?u32 = null,
    act_bits: ?u8 = null,
    mtp_draft_vocab: ?u32 = null,
    mtp_head_q4k: ?bool = null,
    moe_g8i8: ?bool = null,
    mtp_ple: ?[]const u8 = null,
    enable_stt: ?bool = null,
    enable_tts: ?bool = null,
};

fn resolveProfilePath(b: *std.Build, arg: []const u8) []const u8 {
    if (std.mem.endsWith(u8, arg, ".zon") or std.mem.findScalar(u8, arg, '/') != null) {
        return arg;
    }
    return b.fmt("profiles/{s}.zon", .{arg});
}

/// Parses a ZON build profile from `profiles/<arg>.zon` or an explicit file path.
pub fn load(b: *std.Build, arg: []const u8) BuildProfile {
    const path = resolveProfilePath(b, arg);
    const dir = if (std.Io.Dir.path.isAbsolute(path)) std.Io.Dir.cwd() else b.root.root_dir.handle;
    const raw = dir.readFileAllocOptions(b.graph.io, path, b.allocator, .limited(64 * 1024), .of(u8), 0) catch |err| {
        std.debug.panic("failed to read build profile '{s}' ({t}); run `zig build profiles` to list available profiles", .{ path, err });
    };
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    return std.zon.parse.fromSlice(BuildProfile, .{
        .gpa = b.allocator,
        .arena = b.allocator,
        .source = raw,
        .diagnostics = &diagnostics,
    }) catch |err| {
        std.debug.panic("invalid ZON in build profile '{s}' ({t}): {any}", .{ path, err, diagnostics });
    };
}

/// Formats a human-readable summary of every `profiles/*.zon` file (`zig build profiles`).
pub fn formatListing(b: *std.Build) []const u8 {
    const io = b.graph.io;
    var dir = b.root.root_dir.handle.openDir(io, "profiles", .{ .iterate = true }) catch return "No profiles/ directory found.\n";
    defer dir.close(io);

    var names: std.ArrayList([]const u8) = .empty;
    var iter = dir.iterate();
    while (iter.next(io) catch null) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".zon")) continue;
        names.append(b.allocator, b.allocator.dupe(u8, entry.name) catch @panic("OOM")) catch @panic("OOM");
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.lessThan);

    var out: std.ArrayList(u8) = .empty;
    out.appendSlice(b.allocator, "Available build profiles (use `-Dprofile=<name>`, explicit `-D...` flags override):\n") catch @panic("OOM");
    for (names.items) |file_name| {
        const stem = file_name[0 .. file_name.len - ".zon".len];
        const prof = load(b, stem);
        const line = b.fmt(
            "  {s: <18} slots={d} rows={d} prefill={d} ctx={d} act={d} kv_q4_1={} kv_host={} hot={d} elastic={} mtp_q4k={} shortlist={d}\n",
            .{
                stem,
                prof.max_slots orelse 1,
                prof.max_rows orelse 1,
                prof.prefill_rows orelse 32,
                prof.max_ctx orelse 0,
                prof.act_bits orelse 16,
                prof.kv_q4_1 orelse false,
                prof.kv_host orelse false,
                prof.kv_hot_blocks orelse 0,
                prof.elastic_vram orelse false,
                prof.mtp_head_q4k orelse false,
                prof.mtp_draft_vocab orelse 0,
            },
        );
        out.appendSlice(b.allocator, line) catch @panic("OOM");
        if (prof.description.len > 0) {
            out.appendSlice(b.allocator, b.fmt("                     {s}\n", .{prof.description})) catch @panic("OOM");
        }
    }
    return out.items;
}
