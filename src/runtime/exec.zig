//! How a phase is run, on the device and on the host.
//!
//! A phase (`model.desc.Phase`) computes independent items. The code here
//! hands items to threads: thread `index` of `count` computes items `index`,
//! `index + count`, ... one per round. Before each round the threads of a CTA
//! fill their scratch memory together (`prepare`), behind a CTA barrier.
//!
//! The same phase bodies run in a kernel of their own, between two grid
//! barriers of the megakernel, and serially on the host (the CPU twin).

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const desc = @import("model").desc;

const on_device = builtin.cpu.arch == .nvptx64;

/// Address space of a CTA's scratch memory: shared memory on the device.
pub const scratch_space: std.lang.AddressSpace = if (on_device) .shared else .generic;
/// Alignment of the scratch memory.
pub const scratch_align = 16;

/// One thread among those running a phase.
pub const Thread = struct {
    /// Index of this thread among all threads running the phase.
    index: u32,
    /// Number of threads running the phase.
    count: u32,
    /// Index of this thread in its CTA.
    lane: u32,
    /// Threads in its CTA.
    lanes: u32,
    /// The CTA's scratch memory (`Phase.scratch_bytes` bytes).
    scratch: [*]align(scratch_align) addrspace(scratch_space) u8,

    /// The scratch memory from byte `offset`, as elements of `T`.
    pub inline fn staged(self: Thread, comptime T: type, comptime offset: usize) [*]addrspace(scratch_space) T {
        comptime std.debug.assert(offset % @alignOf(T) == 0 and @alignOf(T) <= scratch_align);
        return @ptrCast(@alignCast(self.scratch + offset));
    }
};

/// Checks at comptime that a phase is well formed.
fn check(comptime phase: desc.Phase) void {
    if (phase.stages.len != 0) @compileError("phase '" ++ phase.name ++ "' is a sequence: its stages are run one by one");
    if (phase.width == 1) {
        if (phase.run == null or phase.part != null or phase.store != null or phase.after != null or phase.afterPart != null or phase.afterStore != null or phase.batchParts != null or phase.batchStores != null) @compileError("phase '" ++ phase.name ++ "': a phase of width 1 has `run` only");
    } else {
        if (!std.math.isPowerOfTwo(phase.width) or phase.width > 32) @compileError("phase '" ++ phase.name ++ "': width must be a power of two up to 32");
        if (phase.sums == 1) {
            if (phase.run != null or phase.part == null or phase.store == null) @compileError("phase '" ++ phase.name ++ "': a phase of width > 1 has `part` and `store`");
            if (phase.parts != null or phase.stores != null or phase.batchParts != null or phase.batchStores != null) @compileError("phase '" ++ phase.name ++ "': `parts` and `stores` are for a phase of several sums");
            if ((phase.afterPart != null) != (phase.afterStore != null)) @compileError("phase '" ++ phase.name ++ "': `afterPart` and `afterStore` must be set together");
            if (phase.after != null and phase.afterPart != null) @compileError("phase '" ++ phase.name ++ "': use either `after` or `afterPart`/`afterStore`");
        } else if (phase.sums == 0) {
            @compileError("phase '" ++ phase.name ++ "': a phase of width > 1 computes at least one sum");
        } else if (phase.batchParts != null or phase.batchStores != null) {
            if (phase.run != null or phase.part != null or phase.store != null or phase.after != null or phase.afterPart != null or phase.afterStore != null or phase.parts != null or phase.stores != null or phase.batchParts == null or phase.batchStores == null) @compileError("phase '" ++ phase.name ++ "': a batch-sum phase has `batchParts` and `batchStores` only");
        } else {
            if (phase.sums > 4 or phase.run != null or phase.part != null or phase.store != null or phase.after != null or phase.afterPart != null or phase.afterStore != null or phase.parts == null or phase.stores == null) @compileError("phase '" ++ phase.name ++ "': a phase of several sums has `parts` and `stores` only, four sums at most");
        }
    }
    if (phase.lanes % @max(phase.width, 32) != 0) @compileError("phase '" ++ phase.name ++ "': lanes must be whole warps and whole groups");
}

/// What the device provides to `runOnDevice`.
pub fn DeviceOps(comptime width: u32) type {
    _ = width;
    return struct {
        /// Synchronises the threads of the CTA.
        barrier: fn () callconv(.@"inline") void,
        /// Sum over the calling thread's group of `width` lanes, in butterfly
        /// order. Every lane of the warp must call it.
        groupSum: fn (comptime width: u32, value: f32) callconv(.@"inline") f32,
        /// The grid can hold more CTAs than the phase has items for (it is
        /// not the phase's own grid): such a CTA must not prepare anything,
        /// its first item does not exist. A kernel on its own grid has none
        /// and keeps the code without the test.
        surplus: bool = false,
        /// The grid holds a group of threads for every item: the phase is
        /// alone in a kernel launched on a grid of its size. It then makes
        /// one round, and says so: a loop over rounds keeps its counters
        /// alive across the whole body, registers a product's threads have
        /// better use for (architecture.md section 42).
        one_round: bool = false,
    };
}

/// Runs `phase` for the calling device thread. Every thread of a CTA makes
/// the same calls to the barrier and to the group sum.
pub inline fn runOnDevice(comptime phase: desc.Phase, x: Thread, b: anytype, comptime ops: DeviceOps(phase.width)) void {
    comptime check(phase);
    const pb = b.forPhase(phase);
    const width = phase.width;
    const total = phase.items(pb.step().rows);
    // Items handed out per round: one per group of `width` threads.
    const per_round = x.count / width;
    if (ops.one_round) {
        round(phase, x, pb, ops, 0, total, true);
        return;
    }
    var first: u32 = 0;
    while (first < total) : (first +|= per_round) round(phase, x, pb, ops, first, total, first +| per_round >= total);
}

/// One round of `runOnDevice`: the items from `first` on, one per group of
/// `width` threads. `last` says no round follows.
inline fn round(comptime phase: desc.Phase, x: Thread, b: anytype, comptime ops: DeviceOps(phase.width), first: u32, total: u32, last: bool) void {
    const width = phase.width;
    {
        if (phase.prepare) |prepare| {
            const cta_first = first + (x.index - x.lane) / width;
            if (!ops.surplus or cta_first < total) prepare(x, b, cta_first);
            ops.barrier();
            if (phase.prepareAfter) |prepare_after| {
                if (!ops.surplus or cta_first < total) prepare_after(x, b, cta_first);
                ops.barrier();
            }
        }
        const item = first + x.index / width;
        if (width == 1) {
            if (item < total) phase.run.?(x, b, item);
        } else {
            const member = x.index % width;
            if (phase.sums != 1) {
                if (phase.batchParts) |batch_parts| {
                    var values: [phase.sums]f32 = @splat(0);
                    if (item < total) batch_parts(x, b, item, member, &values);
                    var totals: [phase.sums]f32 = undefined;
                    inline for (0..phase.sums) |which| totals[which] = ops.groupSum(width, values[which]);
                    if (item < total and member == 0) phase.batchStores.?(x, b, item, &totals);
                } else {
                    const values: @Vector(4, f32) = if (item < total) phase.parts.?(x, b, item, member) else @splat(0);
                    var totals: @Vector(4, f32) = @splat(0);
                    inline for (0..phase.sums) |which| totals[which] = ops.groupSum(width, values[which]);
                    if (item < total and member == 0) phase.stores.?(x, b, item, totals);
                }
            } else {
                const value: f32 = if (item < total) phase.part.?(x, b, item, member) else 0;
                const sum = ops.groupSum(width, value);
                if (item < total and member == 0) phase.store.?(x, b, item, sum);
                if (phase.after) |after| {
                    if (item < total) after(x, b, item, member, sum);
                } else if (phase.afterPart) |after_part| {
                    const value2: f32 = if (item < total) after_part(x, b, item, member, sum) else 0;
                    const sum2 = ops.groupSum(width, value2);
                    if (item < total and member == 0) phase.afterStore.?(x, b, item, sum2);
                }
            }
        }
        if (phase.ctaAfter) |cta_after| {
            ops.barrier();
            const cta_first = first + (x.index - x.lane) / width;
            if (!ops.surplus or cta_first < total) cta_after(x, b, cta_first);
        }
        // The next round overwrites the scratch memory: its users must be
        // done. After the last round nothing does, and the whole CTA would
        // wait there for the slowest store (architecture.md section 23).
        if ((phase.prepare != null or phase.ctaAfter != null) and !last) ops.barrier();
    }
}

/// Runs `phase` on the host with `threads` emulated threads (rounded up to
/// whole CTAs), one after the other. `scratch` stands for each CTA's scratch
/// memory in turn.
pub fn runOnHost(comptime phase: desc.Phase, b: anytype, threads: u32, scratch: [*]align(scratch_align) u8) void {
    // A sequence: its stages in order. Their barriers have no host equivalent.
    if (phase.stages.len != 0) {
        inline for (phase.stages) |stage| runOnHost(stage, b, threads, scratch);
        return;
    }
    comptime check(phase);
    const pb = b.forPhase(phase);
    const lanes = phase.lanes;
    const width = phase.width;
    // Whole CTAs. Not `alignForward`: `lanes` is any multiple of a warp.
    const count = (@max(threads, 1) + lanes - 1) / lanes * lanes;
    const per_round = count / width;
    const per_cta = lanes / width;
    const total = phase.items(pb.step().rows);
    var first: u32 = 0;
    while (first < total) : (first +|= per_round) {
        var cta: u32 = 0;
        while (cta * per_cta < per_round and first + cta * per_cta < total) : (cta += 1) {
            const cta_first = first + cta * per_cta;
            if (phase.prepare) |prepare| {
                for (0..lanes) |lane| prepare(thread(cta, @intCast(lane), lanes, count, scratch), pb, cta_first);
                if (phase.prepareAfter) |prepare_after| {
                    for (0..lanes) |lane| prepare_after(thread(cta, @intCast(lane), lanes, count, scratch), pb, cta_first);
                }
            }
            for (0..per_cta) |slot| {
                const item = cta_first + @as(u32, @intCast(slot));
                if (item >= total) break;
                const lane: u32 = @as(u32, @intCast(slot)) * width;
                if (width == 1) {
                    phase.run.?(thread(cta, lane, lanes, count, scratch), pb, item);
                } else if (phase.sums != 1) {
                    if (phase.batchParts) |batch_parts| {
                        var parts: [phase.sums][width]f32 = undefined;
                        for (0..width) |member| {
                            var values: [phase.sums]f32 = @splat(0);
                            batch_parts(thread(cta, lane + @as(u32, @intCast(member)), lanes, count, scratch), pb, item, @intCast(member), &values);
                            inline for (0..phase.sums) |which| parts[which][member] = values[which];
                        }
                        var totals: [phase.sums]f32 = undefined;
                        inline for (0..phase.sums) |which| totals[which] = quant.group.sum(width, &parts[which]);
                        phase.batchStores.?(thread(cta, lane, lanes, count, scratch), pb, item, &totals);
                    } else {
                        var parts: [4][width]f32 = undefined;
                        for (0..width) |member| {
                            const values = phase.parts.?(thread(cta, lane + @as(u32, @intCast(member)), lanes, count, scratch), pb, item, @intCast(member));
                            inline for (0..4) |which| parts[which][member] = values[which];
                        }
                        var totals: @Vector(4, f32) = @splat(0);
                        inline for (0..phase.sums) |which| totals[which] = quant.group.sum(width, &parts[which]);
                        phase.stores.?(thread(cta, lane, lanes, count, scratch), pb, item, totals);
                    }
                } else {
                    var parts: [width]f32 = undefined;
                    for (&parts, 0..) |*part, member| {
                        part.* = phase.part.?(thread(cta, lane + @as(u32, @intCast(member)), lanes, count, scratch), pb, item, @intCast(member));
                    }
                    const sum = quant.group.sum(width, &parts);
                    phase.store.?(thread(cta, lane, lanes, count, scratch), pb, item, sum);
                    if (phase.after) |after| {
                        for (0..width) |member| after(thread(cta, lane + @as(u32, @intCast(member)), lanes, count, scratch), pb, item, @intCast(member), sum);
                    } else if (phase.afterPart) |after_part| {
                        var parts2: [width]f32 = undefined;
                        for (&parts2, 0..) |*part2, member| {
                            part2.* = after_part(thread(cta, lane + @as(u32, @intCast(member)), lanes, count, scratch), pb, item, @intCast(member), sum);
                        }
                        const sum2 = quant.group.sum(width, &parts2);
                        phase.afterStore.?(thread(cta, lane, lanes, count, scratch), pb, item, sum2);
                    }
                }
            }
            if (phase.ctaAfter) |cta_after| {
                for (0..lanes) |lane| cta_after(thread(cta, @intCast(lane), lanes, count, scratch), pb, cta_first);
            }
        }
    }
}

fn thread(cta: u32, lane: u32, lanes: u32, count: u32, scratch: [*]align(scratch_align) u8) Thread {
    return .{ .index = cta * lanes + lane, .count = count, .lane = lane, .lanes = lanes, .scratch = scratch };
}
