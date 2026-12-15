//! Compares two dumps: tensor by tensor, then logits.
//!
//! Tensors are matched by (position, name, occurrence): names repeat inside a
//! step (`norm-5` appears several times), and two dumps need not hold the same
//! set of taps.

const std = @import("std");
const dump = @import("dump.zig");
const metrics = @import("metrics.zig");

/// All tensors sharing a base name (`l_out`, `Qcur`, ...), summarised.
pub const Tap = struct {
    name: []const u8,
    /// Tensors compared.
    count: u32 = 0,
    /// Matched by name but not comparable: other shape or element type.
    incomparable: u32 = 0,
    worst_rel_rms: f64 = 0,
    sum_rel_rms: f64 = 0,
    worst_max_abs: f64 = 0,
    /// Lowest cosine seen.
    worst_cosine: f64 = 1,
    /// Where the worst relative RMS was.
    worst_position: u32 = 0,
    worst_slot: i32 = -1,
    /// Integer tensors (indices): elements that differ, and how many there were.
    int_differ: u64 = 0,
    int_total: u64 = 0,
    non_finite: u64 = 0,

    /// Mean relative RMS over the compared tensors.
    pub fn meanRelRms(self: Tap) f64 {
        return if (self.count == 0) 0 else self.sum_rel_rms / @as(f64, @floatFromInt(self.count));
    }
};

/// Result of `tensors`.
pub const Report = struct {
    /// One entry per base name, in order of first appearance in the reference.
    taps: []Tap,
    /// Reference tensors with no counterpart, and the reverse.
    only_reference: u32,
    only_other: u32,
};

fn key(arena: std.mem.Allocator, tensor: dump.Tensor, occurrence: u32) std.mem.Allocator.Error![]const u8 {
    return arena.print("{d}\x00{s}\x00{d}", .{ tensor.position, tensor.name, occurrence });
}

/// Keys of a dump's tensors, in manifest order. Occurrence numbers count the
/// tensors of the same position and name seen so far.
fn keys(arena: std.mem.Allocator, tensors_list: []const dump.Tensor) std.mem.Allocator.Error![]const []const u8 {
    var seen: std.StringHashMapUnmanaged(u32) = .empty;
    errdefer seen.deinit(arena);
    const out = try arena.alloc([]const u8, tensors_list.len);
    for (tensors_list, out) |tensor, *slot| {
        const entry = try seen.getOrPut(arena, try key(arena, tensor, std.math.maxInt(u32)));
        if (!entry.found_existing) entry.value_ptr.* = 0;
        slot.* = try key(arena, tensor, entry.value_ptr.*);
        entry.value_ptr.* += 1;
    }
    return out;
}

/// Compares the tensors two dumps have in common. `arena` owns the result.
pub fn tensors(arena: std.mem.Allocator, reference: *const dump.Dump, other: *const dump.Dump) std.mem.Allocator.Error!Report {
    const ref_list = reference.manifest.tensors;
    const other_list = other.manifest.tensors;
    const ref_keys = try keys(arena, ref_list);
    const other_keys = try keys(arena, other_list);

    var by_key: std.StringHashMapUnmanaged(u32) = .empty;
    errdefer by_key.deinit(arena);
    for (other_keys, 0..) |other_key, index| try by_key.put(arena, other_key, @intCast(index));

    var taps: std.ArrayList(Tap) = .empty;
    errdefer taps.deinit(arena);
    var tap_index: std.StringHashMapUnmanaged(u32) = .empty;
    errdefer tap_index.deinit(arena);
    var matched: u32 = 0;
    var scratch_ref: std.ArrayList(f32) = .empty;
    errdefer scratch_ref.deinit(arena);
    var scratch_other: std.ArrayList(f32) = .empty;
    errdefer scratch_other.deinit(arena);

    for (ref_list, ref_keys) |ref_tensor, ref_key| {
        const other_tensor = other_list[by_key.get(ref_key) orelse continue];
        matched += 1;

        const base = ref_tensor.baseName();
        const found = try tap_index.getOrPut(arena, base);
        if (!found.found_existing) {
            found.value_ptr.* = @intCast(taps.items.len);
            try taps.append(arena, .{ .name = base });
        }
        const tap = &taps.items[found.value_ptr.*];

        const same_shape = std.mem.eql(u64, &ref_tensor.shape, &other_tensor.shape);
        const same_type = std.mem.eql(u8, ref_tensor.dtype, other_tensor.dtype);
        if (!same_shape or !same_type) {
            tap.incomparable += 1;
            continue;
        }

        if (std.mem.eql(u8, ref_tensor.dtype, "i32")) {
            const want = std.mem.bytesAsSlice(i32, reference.bytes(ref_tensor));
            const have = std.mem.bytesAsSlice(i32, other.bytes(other_tensor));
            for (want, have) |lhs, rhs| tap.int_differ += @intFromBool(lhs != rhs);
            tap.int_total += want.len;
            tap.count += 1;
            continue;
        }

        const want = try asFloats(arena, &scratch_ref, reference, ref_tensor) orelse {
            tap.incomparable += 1;
            continue;
        };
        const have = (try asFloats(arena, &scratch_other, other, other_tensor)).?;
        const result = metrics.diff(want, have);
        tap.count += 1;
        tap.sum_rel_rms += result.rel_rms;
        tap.non_finite += result.non_finite;
        tap.worst_max_abs = if (std.math.isNan(tap.worst_max_abs) or std.math.isNan(result.max_abs)) std.math.nan(f64) else @max(tap.worst_max_abs, result.max_abs);
        tap.worst_cosine = if (std.math.isNan(tap.worst_cosine) or std.math.isNan(result.cosine)) std.math.nan(f64) else @min(tap.worst_cosine, result.cosine);
        if (std.math.isNan(result.rel_rms) or (!std.math.isNan(tap.worst_rel_rms) and result.rel_rms >= tap.worst_rel_rms)) {
            tap.worst_rel_rms = result.rel_rms;
            tap.worst_position = ref_tensor.position;
            tap.worst_slot = ref_tensor.slot;
        }
    }

    return .{
        .taps = taps.items,
        .only_reference = @as(u32, @intCast(ref_list.len)) - matched,
        .only_other = @as(u32, @intCast(other_list.len)) - matched,
    };
}

/// A float tensor as f32, widened into `scratch` if it is stored as f16. Null
/// for element types that are not floats we know.
fn asFloats(arena: std.mem.Allocator, scratch: *std.ArrayList(f32), source: *const dump.Dump, tensor: dump.Tensor) std.mem.Allocator.Error!?[]const f32 {
    if (std.mem.eql(u8, tensor.dtype, "f32")) return source.floats(tensor);
    if (!std.mem.eql(u8, tensor.dtype, "f16")) return null;
    const halves = std.mem.bytesAsSlice(f16, source.bytes(tensor));
    scratch.clearRetainingCapacity();
    try scratch.ensureTotalCapacity(arena, halves.len);
    for (halves) |half| scratch.appendAssumeCapacity(half);
    return scratch.items;
}

/// Agreement of two dumps on next-token distributions.
pub const LogitsReport = struct {
    /// Positions both dumps hold.
    positions: u32 = 0,
    mean_kl: f64 = 0,
    max_kl: f64 = 0,
    max_kl_position: u32 = 0,
    /// Positions where both pick the same token greedily.
    same_top: u32 = 0,
    /// Largest absolute difference between logits.
    max_abs: f64 = 0,
};

/// Compares the logits of the positions two dumps have in common.
pub fn logits(reference: *const dump.Dump, other: *const dump.Dump) LogitsReport {
    var report: LogitsReport = .{};
    if (reference.manifest.logits.vocab != other.manifest.logits.vocab) return report;
    const info = reference.manifest.logits;
    var sum_kl: f64 = 0;
    var position = info.first_position;
    while (position < info.first_position + info.positions) : (position += 1) {
        const want = reference.logitsAt(position).?;
        const have = other.logitsAt(position) orelse continue;
        const result = metrics.logitsDiff(want, have);
        report.positions += 1;
        sum_kl += result.kl_div;
        report.same_top += @intFromBool(result.sameTop());
        report.max_abs = if (std.math.isNan(report.max_abs) or std.math.isNan(result.max_abs)) std.math.nan(f64) else @max(report.max_abs, result.max_abs);
        if (std.math.isNan(result.kl_div) or (!std.math.isNan(report.max_kl) and result.kl_div >= report.max_kl)) {
            report.max_kl = result.kl_div;
            report.max_kl_position = position;
        }
    }
    if (report.positions != 0) report.mean_kl = sum_kl / @as(f64, @floatFromInt(report.positions));
    return report;
}

test "compare: identical dumps, then one scaled by 1 %" {
    const gpa = std.testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const base: [192]u8 align(dump.data_alignment) = dump.fixture.tensors(1);
    var scaled: [192]u8 align(dump.data_alignment) = dump.fixture.tensors(1.01);
    // The scaled dump also disagrees on one index of the integer tap.
    @memcpy(scaled[64..68], std.mem.asBytes(&@as(i32, 9)));
    const logits_bytes = std.mem.sliceAsBytes(&dump.fixture.logits);
    const flipped = [_]f32{ 2, 1, 0, 2, 1, 0 };

    var reference = try dump.Dump.fromParts(gpa, dump.fixture.manifest, &base, logits_bytes);
    defer reference.deinit();
    var same = try dump.Dump.fromParts(gpa, dump.fixture.manifest, &base, logits_bytes);
    defer same.deinit();
    var off = try dump.Dump.fromParts(gpa, dump.fixture.manifest, &scaled, std.mem.sliceAsBytes(&flipped));
    defer off.deinit();

    const exact = try tensors(arena, &reference, &same);
    try std.testing.expectEqual(@as(usize, 2), exact.taps.len);
    try std.testing.expectEqualStrings("l_out", exact.taps[0].name);
    try std.testing.expectEqual(@as(u32, 2), exact.taps[0].count);
    try std.testing.expectEqual(@as(f64, 0), exact.taps[0].worst_rel_rms);
    try std.testing.expectEqual(@as(u64, 0), exact.taps[1].int_differ);
    try std.testing.expectEqual(@as(u32, 0), exact.only_reference + exact.only_other);
    try std.testing.expectEqual(@as(f64, 0), logits(&reference, &same).max_kl);
    try std.testing.expectEqual(@as(u32, 2), logits(&reference, &same).same_top);

    const drift = try tensors(arena, &reference, &off);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), drift.taps[0].worst_rel_rms, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), drift.taps[0].meanRelRms(), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 0.08), drift.taps[0].worst_max_abs, 1e-5);
    try std.testing.expectEqual(@as(u64, 1), drift.taps[1].int_differ);
    try std.testing.expectEqual(@as(u64, 2), drift.taps[1].int_total);

    // Position 0 has its logits reversed, position 1 is unchanged.
    const moved = logits(&reference, &off);
    try std.testing.expectEqual(@as(u32, 2), moved.positions);
    try std.testing.expectEqual(@as(u32, 1), moved.same_top);
    try std.testing.expectEqual(@as(u32, 0), moved.max_kl_position);
    try std.testing.expect(moved.max_kl > 0.5);
}
