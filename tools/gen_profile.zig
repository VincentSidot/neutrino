//! Quantisation profiles of GGUF files (architecture.md §4.3).
//!
//!     zig build profile -- <file.gguf> [out.zon]
//!         Writes the profile of the file as ZON, to `out.zon` or to stdout.
//!     zig build profile -- --check <profile.zon> <file.gguf>
//!         Parses the profile at run time and verifies the file against it,
//!         as the loader will: exit status 0 only if everything matches.
//!
//! Both print a summary of the file to stderr: tensors and bytes per format,
//! and where the data section ends relative to the end of the file.

const std = @import("std");
const model = @import("model");
const quant = @import("quant");
const weights = @import("weights");

const gguf = weights.gguf;

const usage =
    \\usage: gen-profile <file.gguf> [out.zon]
    \\       gen-profile --check <profile.zon> <file.gguf>
    \\
;

const Error = gguf.ParseFileError || gguf.LookupError || weights.profile_zon.WriteError ||
    std.Io.Dir.WriteFileError || std.Io.Dir.ReadFileAllocError || std.process.Args.ToSliceError ||
    error{ Usage, ParseFailed, ParseZon, VerifyFailed };

/// Entry point. Exit status 1 on any error, 2 on bad usage.
pub fn main(init: std.process.Init) u8 {
    run(init) catch |err| switch (err) {
        error.Usage => {
            std.debug.print("{s}", .{usage});
            return 2;
        },
        // Already reported with details.
        error.ParseFailed, error.ParseZon, error.VerifyFailed => return 1,
        else => {
            std.debug.print("gen-profile: {t}\n", .{err});
            return 1;
        },
    };
    return 0;
}

fn run(init: std.process.Init) Error!void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--check")) {
        if (args.len != 4) return error.Usage;
        return check(init, args[2], args[3]);
    }
    if (args.len < 2 or args.len > 3 or std.mem.startsWith(u8, args[1], "-")) return error.Usage;
    return generate(init, args[1], if (args.len == 3) args[2] else null);
}

fn parseGguf(init: std.process.Init, path: []const u8) Error!gguf.Header {
    var diag: gguf.Diagnostic = .{};
    return gguf.parseFile(init.gpa, init.io, .cwd(), path, &diag) catch |err| {
        std.debug.print("gen-profile: {s}: {t} ({f})\n", .{ path, err, diag });
        return error.ParseFailed;
    };
}

fn generate(init: std.process.Init, gguf_path: []const u8, out_path: ?[]const u8) Error!void {
    var header = try parseGguf(init, gguf_path);
    defer header.deinit();
    const profile = try header.profile(std.Io.Dir.path.basename(gguf_path));

    var text: std.Io.Writer.Allocating = .init(init.gpa);
    defer text.deinit();
    try weights.profile_zon.write(init.gpa, &text.writer, profile);

    if (out_path) |path| {
        try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = path, .data = text.written() });
        std.debug.print("wrote {s}\n", .{path});
    } else {
        try std.Io.File.stdout().writeStreamingAll(init.io, text.written());
    }
    summarise(&header);
}

fn check(init: std.process.Init, zon_path: []const u8, gguf_path: []const u8) Error!void {
    const arena = init.arena.allocator();
    const source = try std.Io.Dir.cwd().readFileAllocOptions(init.io, zon_path, arena, .limited(64 << 20), .of(u8), 0);
    var zon_diag: std.zon.parse.Diagnostics = undefined;
    const profile = std.zon.parse.fromSlice(model.Profile, .{
        .gpa = init.gpa,
        .arena = arena,
        .source = source,
        .diagnostics = &zon_diag,
    }) catch |err| {
        if (err == error.ParseZon) zon_diag.log(zon_path);
        return err;
    };

    var header = try parseGguf(init, gguf_path);
    defer header.deinit();
    var diag: gguf.Diagnostic = .{};
    gguf.verify(&header, profile, &diag) catch |err| {
        std.debug.print("gen-profile: {s} does not match {s}: {t}", .{ gguf_path, zon_path, err });
        if (diag.tensor_index) |index| std.debug.print(" (tensor #{d} '{s}')", .{ index, diag.subject() });
        std.debug.print("\n", .{});
        return error.VerifyFailed;
    };
    summarise(&header);
    std.debug.print("OK: {s} matches {s} ({d} tensors, header sha256 {s})\n", .{
        gguf_path, zon_path, profile.tensors.len, profile.header_sha256,
    });
}

fn summarise(header: *const gguf.Header) void {
    const formats = comptime std.enums.values(quant.Format);
    var counts: [formats.len]u64 = @splat(0);
    var bytes: [formats.len]u64 = @splat(0);
    var data_end: u64 = 0;
    var total: u64 = 0;
    for (header.tensors) |tensor| {
        counts[@backingInt(tensor.format)] += 1;
        bytes[@backingInt(tensor.format)] += tensor.bytes;
        total += tensor.bytes;
        data_end = @max(data_end, tensor.offset + tensor.bytes);
    }
    std.debug.print("arch {s}, {d} tensors, {d} metadata keys, alignment {d}, data_offset {d}\n", .{
        header.getString("general.architecture") catch "?",
        header.tensors.len,
        header.metadata.count(),
        header.alignment,
        header.data_offset,
    });
    for (formats, counts, bytes) |format, count, size| {
        if (count == 0) continue;
        std.debug.print("  {s:<7} {d:>5} tensors {d:>14} bytes\n", .{ @tagName(format), count, size });
    }
    const end = header.data_offset + data_end;
    std.debug.print("  total   {d:>5} tensors {d:>14} bytes; data ends at {d}, file size {d}, gap {d}\n", .{
        header.tensors.len, total, end, header.file_size, header.file_size - end,
    });
}
