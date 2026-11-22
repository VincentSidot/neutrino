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
/// undeclared or not yet written, or writes an undeclared one.
pub fn flatten(comptime model: desc.Desc) []const Visit {
    comptime {
        @setEvalBranchQuota(1_000_000);
        var walker: Walker = .{ .model = model };
        for (model.registers) |reg| {
            if (reg.input) walker.written = walker.written ++ [_][]const u8{reg.name};
        }
        walker.walk(model.program, 0);
        const done = walker.visits;
        return done;
    }
}

const Walker = struct {
    model: desc.Desc,
    visits: []const Visit = &.{},
    written: []const []const u8 = &.{},
    state_slots: u32 = 0,

    fn walk(comptime self: *Walker, comptime nodes: []const desc.Node, comptime pass: u32) void {
        for (nodes) |node| switch (node) {
            .block => |blk| self.add(blk, null, pass),
            .per_pass => |make| self.add(make(pass), null, pass),
            .layers => |range| {
                if (range.from >= range.end) @compileError("empty layer range");
                for (range.from..range.end) |layer| self.add(range.make(layer, pass), layer, pass);
            },
            .loop => |loop| {
                if (loop.times == 0) @compileError("loop with zero passes");
                for (0..loop.times) |iter| self.walk(loop.each, iter);
            },
        };
    }

    fn add(comptime self: *Walker, comptime blk: desc.Block, comptime layer: ?u32, comptime pass: u32) void {
        for (blk.reads) |name| {
            if (self.model.register(name) == null) @compileError(self.where(blk) ++ " reads undeclared register '" ++ name ++ "'");
            if (!contains(self.written, name)) @compileError(self.where(blk) ++ " reads register '" ++ name ++ "' before anything wrote it");
        }
        for (blk.writes) |name| {
            if (self.model.register(name) == null) @compileError(self.where(blk) ++ " writes undeclared register '" ++ name ++ "'");
            if (!contains(self.written, name)) self.written = self.written ++ [_][]const u8{name};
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
