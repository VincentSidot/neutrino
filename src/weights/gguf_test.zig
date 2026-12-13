//! Tests of the GGUF header parser, the profile writer and `verify`, on small
//! synthetic files built in memory by `testdata/synthetic.zig`.

const std = @import("std");
const quant = @import("quant");
const model = @import("model");
const gguf = @import("gguf.zig");
const arena_mod = @import("arena.zig");
const profile_zon = @import("profile_zon.zig");
const synthetic = @import("testdata/synthetic.zig");

const testing = std.testing;
const gpa = testing.allocator;

/// Non-default, so that a parser ignoring `general.alignment` fails.
const alignment = 64;

/// ggml type ids written by hand from ggml.h, independently of `gguf.ggmlTypeOf`.
const tensors = [_]synthetic.TensorSpec{
    synthetic.tensorOf("token_embd.weight", .q8_0, &.{ 64, 4 }, 8),
    synthetic.tensorOf("blk.0.attn_norm.weight", .f32, &.{64}, 0),
    synthetic.tensorOf("blk.0.ffn_up.weight", .iq4_xs, &.{ 256, 2 }, 23),
    synthetic.tensorOf("blk.0.ffn_gate_exps.weight", .nvfp4, &.{ 128, 2, 2 }, 40),
    synthetic.tensorOf("blk.0.attn_q.weight", .bf16, &.{ 64, 2 }, 30),
    synthetic.tensorOf("output.weight", .q6_k, &.{ 256, 1 }, 14),
};

fn buildDefault() !synthetic.Built {
    return synthetic.build(gpa, .{ .alignment = alignment, .tensors = &tensors, .slack = 2 * alignment });
}

fn parseBytes(bytes: []const u8, diag: ?*gguf.Diagnostic) gguf.ParseError!gguf.Header {
    var reader: std.Io.Reader = .fixed(bytes);
    return gguf.parse(gpa, &reader, bytes.len, diag);
}

/// Generated ZON text of a header's profile.
fn zonOf(header: *const gguf.Header) ![:0]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try profile_zon.write(gpa, &out.writer, try header.profile("toy.gguf"));
    return out.toOwnedSliceSentinel(0);
}

fn parseZon(arena: std.mem.Allocator, source: [:0]const u8) !model.Profile {
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    return std.zon.parse.fromSlice(model.Profile, .{
        .gpa = gpa,
        .arena = arena,
        .source = source,
        .diagnostics = &diagnostics,
    });
}

test "parses metadata of every type" {
    var built = try buildDefault();
    defer built.deinit(gpa);
    var header = try parseBytes(built.bytes, null);
    defer header.deinit();

    try testing.expectEqual(@as(u32, 3), header.version);
    try testing.expectEqual(@as(u32, alignment), header.alignment);
    try testing.expectEqual(built.data_offset, header.data_offset);
    try testing.expectEqual(@as(u64, 0), header.data_offset % alignment);
    try testing.expectEqual(@as(usize, 14), header.metadata.count());
    // File order is kept.
    try testing.expectEqualStrings("general.architecture", header.metadata.keys()[0]);

    try testing.expectEqualStrings("toy", try header.getString("general.architecture"));
    try testing.expectEqual(@as(u32, 3), try header.getInt(u32, "toy.block_count"));
    try testing.expectEqual(@as(u8, 200), try header.getInt(u8, "toy.u8"));
    try testing.expectEqual(@as(i32, -5), try header.getInt(i32, "toy.i8"));
    try testing.expectEqual(@as(u16, 65000), try header.getInt(u16, "toy.u16"));
    try testing.expectEqual(@as(i16, -300), try header.getInt(i16, "toy.i16"));
    try testing.expectEqual(@as(i64, -70000), try header.getInt(i64, "toy.i32"));
    try testing.expectEqual(@as(u64, 1 << 40), try header.getInt(u64, "toy.u64"));
    try testing.expectEqual(@as(f64, @as(f32, 1e-6)), try header.getFloat("toy.eps"));
    try testing.expectEqual(@as(f64, 0.125), try header.getFloat("toy.f64"));
    try testing.expect(try header.getBool("toy.flag"));

    const token_list = try header.getArray("tokenizer.ggml.tokens");
    try testing.expectEqual(synthetic.tokens.len, token_list.len());
    for (synthetic.tokens, token_list.string) |want, got| try testing.expectEqualStrings(want, got);

    const nested = (try header.getArray("toy.nested")).array;
    try testing.expectEqual(@as(usize, 2), nested.len);
    try testing.expectEqualSlices(i64, &.{ 1, 2 }, nested[0].int64);
    try testing.expectEqualSlices(i64, &.{3}, nested[1].int64);

    try testing.expectError(error.MissingKey, header.getInt(u32, "toy.absent"));
    try testing.expectError(error.WrongType, header.getString("toy.block_count"));
    try testing.expectError(error.WrongType, header.getInt(u32, "toy.eps"));
    try testing.expectError(error.OutOfRange, header.getInt(u8, "toy.u16"));
    try testing.expectError(error.OutOfRange, header.getInt(u32, "toy.i8"));
}

test "parses the tensor directory" {
    var built = try buildDefault();
    defer built.deinit(gpa);
    var header = try parseBytes(built.bytes, null);
    defer header.deinit();

    const formats = [_]quant.Format{ .q8_0, .f32, .iq4_xs, .nvfp4, .bf16, .q6_k };
    const sizes = [_]u64{ 34 * 8, 4 * 64, 136 * 2, 36 * 8, 2 * 128, 210 };
    try testing.expectEqual(tensors.len, header.tensors.len);
    for (tensors, header.tensors, formats, sizes, built.offsets) |spec, got, format, size, offset| {
        try testing.expectEqualStrings(spec.name, got.name);
        try testing.expectEqual(format, got.format);
        try testing.expectEqualSlices(u64, spec.shape, got.shape);
        try testing.expectEqual(offset, got.offset);
        try testing.expectEqual(size, got.bytes);
        try testing.expectEqual(@as(u64, 0), got.offset % alignment);
    }
    try testing.expectEqual(quant.Format.nvfp4, header.findTensor("blk.0.ffn_gate_exps.weight").?.format);
    try testing.expect(header.findTensor("absent") == null);
}

test "digest covers exactly the bytes before the data section" {
    var built = try buildDefault();
    defer built.deinit(gpa);
    var header = try parseBytes(built.bytes, null);
    defer header.deinit();

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(built.bytes[0..built.data_offset], &digest, .{});
    try testing.expectEqualSlices(u8, &digest, &header.sha256);
    try testing.expectEqualStrings(&std.fmt.bytesToHex(digest, .lower), header.sha256_hex);

    // Tensor data is not part of the digest.
    built.bytes[built.bytes.len - 1] ^= 0xFF;
    var again = try parseBytes(built.bytes, null);
    defer again.deinit();
    try testing.expectEqualStrings(header.sha256_hex, again.sha256_hex);
}

test "profile round trip: ZON text, std.zon parse, verify" {
    var built = try buildDefault();
    defer built.deinit(gpa);
    var header = try parseBytes(built.bytes, null);
    defer header.deinit();

    const text = try zonOf(&header);
    defer gpa.free(text);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const parsed = try parseZon(arena.allocator(), text);

    try testing.expectEqualStrings("toy", parsed.arch);
    try testing.expectEqualStrings("toy.gguf", parsed.file);
    try testing.expectEqual(tensors.len, parsed.tensors.len);
    try testing.expectEqual(quant.Format.iq4_xs, parsed.find("blk.0.ffn_up.weight").?.format);
    try gguf.verify(&header, parsed, null);

    // Stable: regenerating from the parsed profile gives the same bytes, and
    // the text is already in `zig fmt` form.
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try profile_zon.write(gpa, &out.writer, parsed);
    try testing.expectEqualStrings(text, out.written());
    var tree = try std.zig.Ast.parse(gpa, text, .{ .mode = .zon });
    defer tree.deinit(gpa);
    const rendered = try tree.renderAlloc(gpa);
    defer gpa.free(rendered);
    try testing.expectEqualStrings(text, rendered);
}

test "verify: one metadata byte changed is a digest mismatch" {
    var built = try buildDefault();
    defer built.deinit(gpa);
    var header = try parseBytes(built.bytes, null);
    defer header.deinit();
    const expected = try header.profile("toy.gguf");

    const pos = std.mem.find(u8, built.bytes, "world").?;
    built.bytes[pos] = 'W';
    var altered = try parseBytes(built.bytes, null);
    defer altered.deinit();
    try testing.expectError(error.DigestMismatch, gguf.verify(&altered, expected, null));
}

test "verify: architecture changed" {
    var built = try buildDefault();
    defer built.deinit(gpa);
    var header = try parseBytes(built.bytes, null);
    defer header.deinit();
    const expected = try header.profile("toy.gguf");

    const pos = std.mem.find(u8, built.bytes, "\x03\x00\x00\x00\x00\x00\x00\x00toy").?;
    built.bytes[pos + 8] = 'b';
    var altered = try parseBytes(built.bytes, null);
    defer altered.deinit();
    try testing.expectError(error.ArchMismatch, gguf.verify(&altered, expected, null));
}

test "verify: one tensor format changed in the file" {
    var built = try buildDefault();
    defer built.deinit(gpa);
    var header = try parseBytes(built.bytes, null);
    defer header.deinit();
    const expected = try header.profile("toy.gguf");

    // token_embd: Q8_0 (8) -> Q5_0 (6), same block of 32, fewer bytes.
    var specs = tensors;
    specs[0] = synthetic.tensorOf("token_embd.weight", .q5_0, &.{ 64, 4 }, 6);
    var other = try synthetic.build(gpa, .{ .alignment = alignment, .tensors = &specs, .slack = 2 * alignment });
    defer other.deinit(gpa);
    var altered = try parseBytes(other.bytes, null);
    defer altered.deinit();
    var diag: gguf.Diagnostic = .{};
    try testing.expectError(error.TensorFormatMismatch, gguf.verify(&altered, expected, &diag));
    try testing.expectEqual(@as(?usize, 0), diag.tensor_index);
    try testing.expectEqualStrings("token_embd.weight", diag.subject());
}

test "verify: one tensor offset changed in the file" {
    var built = try buildDefault();
    defer built.deinit(gpa);
    var header = try parseBytes(built.bytes, null);
    defer header.deinit();
    const expected = try header.profile("toy.gguf");

    // Move the last tensor one alignment unit into the slack.
    var specs = tensors;
    specs[specs.len - 1].offset = built.offsets[specs.len - 1] + alignment;
    var other = try synthetic.build(gpa, .{ .alignment = alignment, .tensors = &specs, .slack = alignment });
    defer other.deinit(gpa);
    var altered = try parseBytes(other.bytes, null);
    defer altered.deinit();
    var diag: gguf.Diagnostic = .{};
    try testing.expectError(error.TensorOffsetMismatch, gguf.verify(&altered, expected, &diag));
    try testing.expectEqual(@as(?usize, tensors.len - 1), diag.tensor_index);
}

test "verify: each profile field is checked" {
    var built = try buildDefault();
    defer built.deinit(gpa);
    var header = try parseBytes(built.bytes, null);
    defer header.deinit();
    const good = try header.profile("toy.gguf");

    var entries: [tensors.len]model.profile.Tensor = undefined;
    const Case = struct { err: gguf.VerifyError, edit: *const fn (*model.Profile, []model.profile.Tensor) void };
    const cases = [_]Case{
        .{ .err = error.DataOffsetMismatch, .edit = struct {
            fn edit(p: *model.Profile, _: []model.profile.Tensor) void {
                p.data_offset += alignment;
            }
        }.edit },
        .{ .err = error.TensorCountMismatch, .edit = struct {
            fn edit(p: *model.Profile, list: []model.profile.Tensor) void {
                p.tensors = list[1..];
            }
        }.edit },
        .{ .err = error.TensorNameMismatch, .edit = struct {
            fn edit(_: *model.Profile, list: []model.profile.Tensor) void {
                list[2].name = "blk.0.ffn_down.weight";
            }
        }.edit },
        .{ .err = error.TensorFormatMismatch, .edit = struct {
            fn edit(_: *model.Profile, list: []model.profile.Tensor) void {
                list[2].format = .iq4_nl;
            }
        }.edit },
        .{ .err = error.TensorShapeMismatch, .edit = struct {
            fn edit(_: *model.Profile, list: []model.profile.Tensor) void {
                list[2].shape = &.{ 512, 1 };
            }
        }.edit },
        .{ .err = error.TensorOffsetMismatch, .edit = struct {
            fn edit(_: *model.Profile, list: []model.profile.Tensor) void {
                list[2].offset += alignment;
            }
        }.edit },
        .{ .err = error.TensorBytesMismatch, .edit = struct {
            fn edit(_: *model.Profile, list: []model.profile.Tensor) void {
                list[2].bytes += 1;
            }
        }.edit },
        .{ .err = error.DigestMismatch, .edit = struct {
            fn edit(p: *model.Profile, _: []model.profile.Tensor) void {
                p.header_sha256 = "0000000000000000000000000000000000000000000000000000000000000000";
            }
        }.edit },
    };
    for (cases) |case| {
        @memcpy(&entries, good.tensors);
        var altered = good;
        altered.tensors = &entries;
        case.edit(&altered, &entries);
        try testing.expectError(case.err, gguf.verify(&header, altered, null));
    }
}

test "a ggml type without a quant.Format names the tensor and the id" {
    var specs = tensors;
    // Q4_0 (2): 18 bytes per 32 elements.
    specs[2] = .{ .name = "blk.0.ffn_up.weight", .ggml_type = 2, .shape = &.{ 256, 2 }, .bytes = 18 * 16 };
    var built = try synthetic.build(gpa, .{ .alignment = alignment, .tensors = &specs });
    defer built.deinit(gpa);
    var diag: gguf.Diagnostic = .{};
    try testing.expectError(error.UnsupportedTensorType, parseBytes(built.bytes, &diag));
    try testing.expectEqualStrings("blk.0.ffn_up.weight", diag.subject());
    try testing.expectEqual(@as(?u32, 2), diag.ggml_type);
    try testing.expectEqual(@as(?usize, 2), diag.tensor_index);
}

test "layout errors" {
    {
        var specs = tensors;
        specs[1].offset = built_offset_misaligned;
        var built = try synthetic.build(gpa, .{ .alignment = alignment, .tensors = &specs });
        defer built.deinit(gpa);
        try testing.expectError(error.MisalignedTensorOffset, parseBytes(built.bytes, null));
    }
    {
        // Second tensor starts where the first one does.
        var specs = tensors;
        specs[1].offset = 0;
        var built = try synthetic.build(gpa, .{ .alignment = alignment, .tensors = &specs });
        defer built.deinit(gpa);
        var diag: gguf.Diagnostic = .{};
        try testing.expectError(error.OverlappingTensors, parseBytes(built.bytes, &diag));
    }
    {
        // File cut one byte before the end of the last tensor.
        var built = try buildDefault();
        defer built.deinit(gpa);
        const last = built.offsets[tensors.len - 1] + tensors[tensors.len - 1].bytes;
        var reader: std.Io.Reader = .fixed(built.bytes);
        try testing.expectError(error.TensorOutOfFile, gguf.parse(gpa, &reader, built.data_offset + last - 1, null));
    }
    {
        // Q8_0 rows must be a multiple of 32 elements.
        var specs = tensors;
        specs[0] = .{ .name = "token_embd.weight", .ggml_type = 8, .shape = &.{ 48, 2 }, .bytes = 34 * 3 };
        var built = try synthetic.build(gpa, .{ .alignment = alignment, .tensors = &specs });
        defer built.deinit(gpa);
        try testing.expectError(error.RowNotBlockAligned, parseBytes(built.bytes, null));
    }
}

/// An offset that is a multiple of 32 but not of the synthetic alignment.
const built_offset_misaligned = 512 + 32;

test "header errors" {
    var built = try buildDefault();
    defer built.deinit(gpa);

    try testing.expectError(error.EndOfStream, parseBytes(built.bytes[0 .. built.data_offset / 2], null));
    try testing.expectError(error.EndOfStream, parseBytes(built.bytes[0 .. built.data_offset - 1], null));

    const copy = try gpa.dupe(u8, built.bytes);
    defer gpa.free(copy);
    copy[0] = 'X';
    try testing.expectError(error.BadMagic, parseBytes(copy, null));
    copy[0] = 'G';
    copy[4] = 2;
    try testing.expectError(error.UnsupportedVersion, parseBytes(copy, null));
    copy[4] = 3;
    // An absurd key/value count is rejected before anything is allocated.
    copy[16 + 7] = 0x7F;
    try testing.expectError(error.LengthTooLarge, parseBytes(copy, null));
}

test "parseFile streams the header from disk" {
    var built = try buildDefault();
    defer built.deinit(gpa);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "toy.gguf", .data = built.bytes });

    var from_disk = try gguf.parseFile(gpa, testing.io, tmp.dir, "toy.gguf", null);
    defer from_disk.deinit();
    var in_memory = try parseBytes(built.bytes, null);
    defer in_memory.deinit();
    try testing.expectEqualStrings(in_memory.sha256_hex, from_disk.sha256_hex);
    try gguf.verify(&from_disk, try in_memory.profile("toy.gguf"), null);
}

test "verifyCompatible accepts reordered tensors, shifted offsets, extra tensors, and changed digest" {
    var base_built = try buildDefault();
    defer base_built.deinit(gpa);
    var base_hdr = try parseBytes(base_built.bytes, null);
    defer base_hdr.deinit();

    // Build placements from the first 3 tensors of the base file.
    var placements: [3]model.resolve.Placed = undefined;
    var arena_off: u64 = 0;
    for (0..3) |i| {
        const t = base_hdr.tensors[i];
        const dev_bytes = model.resolve.deviceBytes(t);
        placements[i] = .{ .tensor = t, .arena_offset = arena_off, .device_bytes = dev_bytes };
        arena_off = std.mem.alignForward(u64, arena_off + dev_bytes, model.resolve.arena_align);
    }

    // Derivative GGUF: different alignment (shifts data_offset and tensor offsets),
    // reversed tensor order, plus an extra unused tensor (like embedded PLE).
    const deriv_tensors = [_]synthetic.TensorSpec{
        synthetic.tensorOf("per_layer_token_embd.weight", .f32, &.{ 64, 2 }, 0),
        tensors[2],
        tensors[1],
        tensors[0],
    };
    var deriv_built = try synthetic.build(gpa, .{ .alignment = 128, .tensors = &deriv_tensors, .slack = 256 });
    defer deriv_built.deinit(gpa);
    var deriv_hdr = try parseBytes(deriv_built.bytes, null);
    defer deriv_hdr.deinit();

    // Strict verify rejects it, while verifyCompatible accepts it.
    try testing.expectError(error.DataOffsetMismatch, gguf.verify(&deriv_hdr, try base_hdr.profile("base.gguf"), null));
    var diag: gguf.Diagnostic = .{};
    try gguf.verifyCompatible(&deriv_hdr, "toy", &placements, &diag);

    // Rejects wrong arch, missing tensor, format mismatch, shape mismatch, bytes mismatch.
    try testing.expectError(error.ArchMismatch, gguf.verifyCompatible(&deriv_hdr, "qwen4exp", &placements, &diag));

    var missing = placements;
    missing[1].tensor.name = "blk.99.missing.weight";
    try testing.expectError(error.TensorMissing, gguf.verifyCompatible(&deriv_hdr, "toy", &missing, &diag));
    try testing.expectEqualStrings("blk.99.missing.weight", diag.subject());

    var bad_fmt = placements;
    bad_fmt[2].tensor.format = .q4_k;
    try testing.expectError(error.TensorFormatMismatch, gguf.verifyCompatible(&deriv_hdr, "toy", &bad_fmt, &diag));

    var bad_shape = placements;
    bad_shape[1].tensor.shape = &.{ 32, 2 };
    try testing.expectError(error.TensorShapeMismatch, gguf.verifyCompatible(&deriv_hdr, "toy", &bad_shape, &diag));

    var bad_bytes = placements;
    bad_bytes[1].tensor.bytes += 4;
    try testing.expectError(error.TensorBytesMismatch, gguf.verifyCompatible(&deriv_hdr, "toy", &bad_bytes, &diag));
}

test "arena.readFromHeader loads identical device bytes regardless of GGUF tensor order or data_offset" {
    var base_built = try buildDefault();
    defer base_built.deinit(gpa);
    var base_hdr = try parseBytes(base_built.bytes, null);
    defer base_hdr.deinit();

    // Build a derivative GGUF with different alignment and reversed tensor order,
    // copying each tensor's exact payload bytes from base_built into its new location.
    const deriv_tensors = [_]synthetic.TensorSpec{
        synthetic.tensorOf("extra.unused.weight", .f32, &.{32}, 0),
        tensors[2], // iq4_xs (repacked device layout)
        tensors[1], // f32 (verbatim device layout)
        tensors[0], // q8_0 (q8_0_rows device layout)
    };
    var deriv_built = try synthetic.build(gpa, .{ .alignment = 128, .tensors = &deriv_tensors });
    defer deriv_built.deinit(gpa);
    for (0..3) |i| {
        const src_off = base_built.data_offset + base_built.offsets[i];
        const dst_idx = 3 - i;
        const dst_off = deriv_built.data_offset + deriv_built.offsets[dst_idx];
        const nbytes = tensors[i].bytes;
        @memcpy(deriv_built.bytes[dst_off..][0..nbytes], base_built.bytes[src_off..][0..nbytes]);
    }
    var deriv_hdr = try parseBytes(deriv_built.bytes, null);
    defer deriv_hdr.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "base.gguf", .data = base_built.bytes });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "deriv.gguf", .data = deriv_built.bytes });

    var placements: [3]model.resolve.Placed = undefined;
    var arena_bytes: u64 = 0;
    for (0..3) |i| {
        const t = base_hdr.tensors[i];
        const dev_bytes = model.resolve.deviceBytes(t);
        placements[i] = .{ .tensor = t, .arena_offset = arena_bytes, .device_bytes = dev_bytes };
        arena_bytes = std.mem.alignForward(u64, arena_bytes + dev_bytes, model.resolve.arena_align);
    }

    const arena_base = try gpa.alloc(u8, arena_bytes);
    defer gpa.free(arena_base);
    @memset(arena_base, 0);
    const arena_deriv = try gpa.alloc(u8, arena_bytes);
    defer gpa.free(arena_deriv);
    @memset(arena_deriv, 0);
    const scratch = try gpa.alloc(u8, 64 << 10);
    defer gpa.free(scratch);

    const base_file = try tmp.dir.openFile(testing.io, "base.gguf", .{});
    defer base_file.close(testing.io);
    try arena_mod.read(testing.io, base_file, base_hdr.data_offset, &placements, arena_base, scratch);

    const deriv_file = try tmp.dir.openFile(testing.io, "deriv.gguf", .{});
    defer deriv_file.close(testing.io);
    try arena_mod.readFromHeader(testing.io, deriv_file, &deriv_hdr, &placements, arena_deriv, scratch);

    try testing.expectEqualSlices(u8, arena_base, arena_deriv);
}
