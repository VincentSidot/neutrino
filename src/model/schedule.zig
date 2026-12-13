//! Flattens a program into the ordered list of visits of one token step.

const std = @import("std");
const desc = @import("desc.zig");

/// One block instance of the flattened program.
pub const Visit = struct {
    block: desc.Block,
    /// Physical layer whose weights the visit uses; null outside layer ranges.
    layer: ?u32,
    /// Pass of the innermost enclosing loop; 0 outside loops.
    pass: u32,
    /// Index of the visit's state, in execution order, among visits that have
    /// state. Null when the block declares none.
    state_slot: ?u32,
    /// Slot index the numerical reference uses for this visit, if it differs.
    ref_slot: ?u32,
};

/// Flattens `model.program`. Compile error if a block reads a register that is
/// undeclared, not yet written, or clobbered by another `alias_group`, or writes
/// an undeclared one.
pub fn flatten(comptime model: desc.Desc) []const Visit {
    comptime {
        @setEvalBranchQuota(1_000_000);
        return switch (check(model)) {
            .ok => |visits| visits,
            .err => |msg| @compileError(msg),
        };
    }
}

/// Result of `check`: either the flattened visit list or a diagnostic string.
pub const CheckResult = union(enum) {
    ok: []const Visit,
    err: []const u8,
};

/// Validates and flattens `model.program` at comptime, returning a diagnostic
/// instead of `@compileError` so invalid schedules can be unit-tested (`#49`).
pub fn check(comptime model: desc.Desc) CheckResult {
    comptime {
        @setEvalBranchQuota(1_000_000);
        var walker: Walker = .{ .model = model };
        for (model.registers) |reg| {
            if (reg.input) {
                if (reg.alias_group != 0) {
                    return .{ .err = std.fmt.comptimePrint(
                        "input register '{s}' cannot use alias_group {d} (host inputs must stay in group 0, #49)",
                        .{ reg.name, reg.alias_group },
                    ) };
                }
                walker.written = walker.written ++ [_][]const u8{reg.name};
            }
        }
        walker.walk(model.program, 0);
        if (walker.err) |msg| return .{ .err = msg };
        const done = walker.visits;
        return .{ .ok = done };
    }
}

const Walker = struct {
    model: desc.Desc,
    visits: []const Visit = &.{},
    written: []const []const u8 = &.{},
    state_slots: u32 = 0,
    active_alias_group: u8 = 0,
    last_alias_reg: []const u8 = "",
    last_alias_block: []const u8 = "",
    err: ?[]const u8 = null,

    fn walk(comptime self: *Walker, comptime nodes: []const desc.Node, comptime pass: u32) void {
        for (nodes) |node| {
            if (self.err != null) return;
            switch (node) {
                .block => |blk| self.add(blk, null, pass),
                .per_pass => |make| self.add(make(pass), null, pass),
                .layers => |range| {
                    if (range.from >= range.end) {
                        self.err = "empty layer range";
                        return;
                    }
                    for (range.from..range.end) |layer| {
                        self.add(range.make(layer, pass), layer, pass);
                        if (self.err != null) return;
                    }
                },
                .loop => |loop| {
                    if (loop.times == 0) {
                        self.err = "loop with zero passes";
                        return;
                    }
                    for (0..loop.times) |iter| {
                        self.walk(loop.each, iter);
                        if (self.err != null) return;
                    }
                },
            }
        }
    }

    fn add(comptime self: *Walker, comptime blk: desc.Block, comptime layer: ?u32, comptime pass: u32) void {
        for (blk.reads) |name| {
            const reg = self.model.register(name) orelse {
                self.err = self.where(blk) ++ " reads undeclared register '" ++ name ++ "'";
                return;
            };
            if (!contains(self.written, name)) {
                self.err = self.where(blk) ++ " reads register '" ++ name ++ "' before anything wrote it";
                return;
            }
            if (reg.alias_group != 0 and self.active_alias_group != reg.alias_group) {
                self.err = std.fmt.comptimePrint(
                    "{s} reads aliased register '{s}' (group {d}), but bytes were last written by '{s}' (group {d}) in {s} (#49)",
                    .{ self.where(blk), name, reg.alias_group, self.last_alias_reg, self.active_alias_group, self.last_alias_block },
                );
                return;
            }
        }
        var block_write_group: u8 = 0;
        for (blk.writes) |name| {
            const reg = self.model.register(name) orelse {
                self.err = self.where(blk) ++ " writes undeclared register '" ++ name ++ "'";
                return;
            };
            if (!contains(self.written, name)) self.written = self.written ++ [_][]const u8{name};
            if (reg.alias_group != 0) {
                if (block_write_group != 0 and block_write_group != reg.alias_group) {
                    self.err = std.fmt.comptimePrint(
                        "{s} writes registers in conflicting alias groups {d} and {d} ('{s}', #49)",
                        .{ self.where(blk), block_write_group, reg.alias_group, name },
                    );
                    return;
                }
                block_write_group = reg.alias_group;
                self.active_alias_group = reg.alias_group;
                self.last_alias_reg = name;
                self.last_alias_block = self.where(blk);
            }
        }
        var slot: ?u32 = null;
        if (blk.state.len != 0) {
            slot = self.state_slots;
            self.state_slots += 1;
        }
        const ref_slot: ?u32 = if (layer) |idx| (if (self.model.refSlot) |map| map(idx, pass) else null) else null;
        self.visits = self.visits ++ [_]Visit{.{
            .block = blk,
            .layer = layer,
            .pass = pass,
            .state_slot = slot,
            .ref_slot = ref_slot,
        }};
    }

    // Only built on the error paths: formatting at comptime is slow.
    fn where(comptime self: *const Walker, comptime blk: desc.Block) []const u8 {
        return std.fmt.comptimePrint("{s} (visit {d})", .{ blk.kind, self.visits.len });
    }
};

fn contains(comptime names: []const []const u8, comptime name: []const u8) bool {
    for (names) |have| {
        if (std.mem.eql(u8, have, name)) return true;
    }
    return false;
}

/// Number of visits that carry state.
pub fn stateSlotCount(comptime visits: []const Visit) u32 {
    var count: u32 = 0;
    for (visits) |visit| {
        if (visit.state_slot != null) count += 1;
    }
    return count;
}

/// Number of visits bound to a physical layer.
pub fn layerVisitCount(comptime visits: []const Visit) u32 {
    var count: u32 = 0;
    for (visits) |visit| {
        if (visit.layer != null) count += 1;
    }
    return count;
}

const toy = @import("toy.zig");

test "flatten: ranges, loops, state slots, reference slots" {
    const visits = comptime flatten(toy.model);
    // embed, layers 0-1, 2 passes x (boundary + layers 2-3), layer 4, head
    try std.testing.expectEqual(@as(usize, 1 + 2 + 2 * 3 + 1 + 1), visits.len);
    try std.testing.expectEqual(@as(u32, 7), comptime layerVisitCount(visits));
    try std.testing.expectEqual(@as(u32, 7), comptime stateSlotCount(visits));

    // Second pass of layer 2: same weights (layer), other state, other variant.
    const first = visits[4];
    const again = visits[7];
    try std.testing.expectEqual(@as(?u32, 2), first.layer);
    try std.testing.expectEqual(@as(?u32, 2), again.layer);
    try std.testing.expectEqual(@as(u32, 0), first.pass);
    try std.testing.expectEqual(@as(u32, 1), again.pass);
    try std.testing.expect(first.state_slot.? != again.state_slot.?);
    try std.testing.expect(first.block.Impl != again.block.Impl);
    try std.testing.expectEqual(@as(?u32, 2), first.ref_slot);
    try std.testing.expectEqual(@as(?u32, 5), again.ref_slot);

    // Same config on different layers is the same variant.
    try std.testing.expect(visits[1].block.Impl == visits[2].block.Impl);
}

test "check rejects aliased register read after clobber by another alias_group (#49)" {
    const writer_a = struct {
        /// Test block kind identifier.
        pub const kind = "writer_a";
        /// Registers written by `writer_a`.
        pub const writes: []const []const u8 = &.{"scratch_a"};
    };
    const writer_b = struct {
        /// Test block kind identifier.
        pub const kind = "writer_b";
        /// Registers written by `writer_b`.
        pub const writes: []const []const u8 = &.{"scratch_b"};
    };
    const reader_a = struct {
        /// Test block kind identifier.
        pub const kind = "reader_a";
        /// Registers read by `reader_a`.
        pub const reads: []const []const u8 = &.{"scratch_a"};
    };

    const bad_model: desc.Desc = .{
        .name = "alias_clobber_test",
        .arch = "test",
        .registers = &.{
            .{ .name = "scratch_a", .width = 16, .alias_group = 1 },
            .{ .name = "scratch_b", .width = 16, .alias_group = 2 },
        },
        .program = &.{
            .{ .block = desc.Block.of(writer_a) },
            .{ .block = desc.Block.of(writer_b) },
            .{ .block = desc.Block.of(reader_a) },
        },
    };
    const bad = comptime check(bad_model);
    try std.testing.expect(bad == .err);
    try std.testing.expect(std.mem.find(u8, bad.err, "scratch_a") != null);
    try std.testing.expect(std.mem.find(u8, bad.err, "scratch_b") != null);
    try std.testing.expect(std.mem.find(u8, bad.err, "reader_a") != null);

    // Disjoint order (read before B clobbers) is valid.
    const good_model: desc.Desc = .{
        .name = "alias_disjoint_test",
        .arch = "test",
        .registers = bad_model.registers,
        .program = &.{
            .{ .block = desc.Block.of(writer_a) },
            .{ .block = desc.Block.of(reader_a) },
            .{ .block = desc.Block.of(writer_b) },
        },
    };
    const good = comptime check(good_model);
    try std.testing.expect(good == .ok);
}
