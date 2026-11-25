//! GPU stress test of the grid barrier (`zig build test-gpu`).
//!
//! Every stage of a sequence kernel or of a megakernel reads, with ordinary
//! loads, what threads of other CTAs wrote with ordinary stores before the
//! barrier in front of it. That rests on an argument (docs/STATE.md, known
//! holes), and this is its empirical side: `BarrierExchange` exchanges
//! words between CTAs across barriers and compares each one read with the
//! one that must have been written. A pass is coverage, not a proof.
//!
//! The test of the test: one wrong word written on purpose must be reported
//! once, at its place; and the same kernel without the barrier's fence must
//! report stale reads, as the whole model gave wrong logits without it
//! (docs/design/architecture.md, section 33).
//!
//! Machine safety (AGENTS.md): one CUDA context (~260 MiB) and under 4 MiB
//! of buffers. A barrier that never completes gives up within a second.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const abi = runtime.abi;
const exchange = abi.exchange;

const ptx: [:0]const u8 = @embedFile("kernels_ptx");
const vram_limit: usize = 22 << 30;
/// The largest grid a batch may ask for, in threads.
const max_threads = 1 << 17;
const none = std.math.maxInt(u32);

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

const Variant = enum {
    /// Arrivals counted from a launch argument, as the megakernel does.
    grid,
    /// Arrivals counted from the base the kernel before left on the device,
    /// as the sequence kernels do.
    sequence,
    /// `grid` without the fence: expected to fail.
    bare,

    fn symbol(self: Variant) [:0]const u8 {
        return switch (self) {
            .grid => "neutrino_exchange_grid",
            .sequence => "neutrino_exchange_sequence",
            .bare => "neutrino_exchange_bare",
        };
    }
};

const Batch = struct {
    workers: u32,
    lanes: u32,
    rounds: u32,
    /// Kernels queued one behind the other without the host in between.
    launches: u32 = 1,
    /// Whether the thread read changes every round.
    vary: bool = true,
    delay_mask: u32 = 0,
    bad_round: u32 = none,
    /// Where the arrival count starts.
    base: u32 = 0,
};

const Outcome = struct {
    report: [exchange.report.len]u32,
    /// Words the batch must have compared.
    words: u64,
    wall_ms: f64,
};

const Error = cuda.Error || error{ KernelGaveUp, TestUnexpectedResult, TestExpectedEqual };

const Rig = struct {
    module: cuda.Module,
    stream: cuda.Stream,
    control: cuda.DevicePtr,
    cells: cuda.DevicePtr,
    report: cuda.DevicePtr,
    epoch: u32 = 0x1234_5678,

    const cells_bytes = 2 * max_threads * exchange.words * @sizeOf(u32);
    const report_bytes = exchange.report.len * @sizeOf(u32);

    fn init() Error!Rig {
        const before = try cuda.memInfo();
        if (before.used() + cells_bytes + (64 << 20) > vram_limit) return error.TestUnexpectedResult;
        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(ptx, &jit);
        errdefer release(module.unload());
        const stream = try cuda.Stream.create(.{});
        errdefer release(stream.destroy());
        const control = try cuda.memory.alloc(@sizeOf(abi.Step));
        errdefer release(cuda.memory.free(control));
        const cells = try cuda.memory.alloc(cells_bytes);
        errdefer release(cuda.memory.free(cells));
        const report = try cuda.memory.alloc(report_bytes);
        return .{ .module = module, .stream = stream, .control = control, .cells = cells, .report = report };
    }

    fn deinit(self: Rig) void {
        release(cuda.memory.free(self.report));
        release(cuda.memory.free(self.cells));
        release(cuda.memory.free(self.control));
        release(self.stream.destroy());
        release(self.module.unload());
    }

    /// Runs one batch and returns what its kernels reported. Fails if a
    /// barrier gave up or if the kernels did not compare every word.
    fn run(self: *Rig, io: std.Io, variant: Variant, batch: Batch) Error!Outcome {
        std.debug.assert(batch.workers >= 2 and batch.workers * batch.lanes <= max_threads);
        const function = try self.module.function(variant.symbol());
        const step: abi.Step = .{ .barrier = batch.base, .seq_arrivals = batch.base, .seq_base = batch.base };
        try cuda.memory.copyHtoD(self.control, std.mem.asBytes(&step));
        try cuda.memory.memsetD32(self.report, 0, exchange.report.len);
        // Whatever the cells hold from the batch before is never read: a
        // launch reads a side only after its own round wrote it.
        const start = std.Io.Timestamp.now(io, .awake);
        var base = batch.base;
        for (0..batch.launches) |_| {
            self.epoch +%= 0x0101_0101;
            try cuda.launch(function, .{ .grid = .{ .x = batch.workers }, .block = .{ .x = batch.lanes }, .stream = self.stream }, .{
                self.control,     base,
                batch.rounds,     self.cells,
                self.report,      self.epoch,
                self.epoch >> 8,  @as(u32, @intFromBool(batch.vary)),
                batch.delay_mask, batch.bad_round,
            });
            base +%= batch.workers *% batch.rounds;
        }
        try self.stream.synchronize();
        const wall_ms = @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / 1e6;

        var outcome: Outcome = .{
            .report = undefined,
            .words = @as(u64, batch.launches) * batch.rounds * batch.workers * batch.lanes * exchange.words,
            .wall_ms = wall_ms,
        };
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&outcome.report), self.report);
        var after: abi.Step = undefined;
        try cuda.memory.copyDtoH(std.mem.asBytes(&after), self.control);
        if (after.abort != 0) return error.KernelGaveUp;
        // A kernel that returned early, or rounds that did not run, would
        // pass for a clean batch.
        std.debug.assert(outcome.words <= std.math.maxInt(u32));
        try std.testing.expectEqual(@as(u32, @intCast(outcome.words)), outcome.report[exchange.report.checked]);
        const arrived = if (variant == .sequence) after.seq_arrivals else after.barrier;
        try std.testing.expectEqual(base, arrived);
        if (variant == .sequence) try std.testing.expectEqual(base, after.seq_base);
        return outcome;
    }
};

fn expectClean(outcome: Outcome, what: []const u8) error{TestUnexpectedResult}!void {
    const seen = outcome.report;
    if (seen[exchange.report.mismatches] == 0) return;
    std.debug.print("{s}: {d} words of {d} were not the ones written; first: round {d}, thread {d} reading thread {d}, expected {x:0>8}, found {x:0>8}\n", .{
        what,                           seen[exchange.report.mismatches], outcome.words,
        seen[exchange.report.round],    seen[exchange.report.reader],     seen[exchange.report.source],
        seen[exchange.report.expected], seen[exchange.report.found],
    });
    return error.TestUnexpectedResult;
}

test "grid barrier: words exchanged between CTAs across barriers are the ones written" {
    const io = std.testing.io;
    try cuda.init();
    const device = try cuda.Device.get(0);
    const context = try cuda.Context.create(device, .{});
    defer release(context.destroy());
    const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));

    var rig = try Rig.init();
    defer rig.deinit();

    var words: u64 = 0;
    var barriers: u64 = 0;
    var wall_ms: f64 = 0;

    // The shapes the engine runs barriers on (one CTA of 32 threads per SM
    // for the sequences, one of 128 for the megakernel), and around them:
    // several CTAs per SM, large CTAs, a grid smaller than the card.
    const shapes = [_][2]u32{ .{ sms, 32 }, .{ sms, 128 }, .{ 2 * sms, 32 }, .{ 4 * sms, 64 }, .{ sms, 1024 }, .{ sms / 2, 256 }, .{ 2, 32 } };
    inline for (.{ Variant.grid, Variant.sequence }) |variant| {
        for (shapes) |shape| {
            const threads = shape[0] * shape[1];
            // About 40 million words per batch, whatever the shape.
            const rounds: u32 = @max(64, (10 << 20) / threads);
            for ([_]bool{ true, false }) |vary| {
                const outcome = try rig.run(io, variant, .{ .workers = shape[0], .lanes = shape[1], .rounds = rounds / 4, .launches = 4, .vary = vary });
                try expectClean(outcome, @tagName(variant));
                words += outcome.words;
                barriers += rounds;
                wall_ms += outcome.wall_ms;
            }
            // CTAs that arrive late, each by its own delay, a few and many turns.
            for ([_]u32{ 0x1f, 0x3ff }) |delay_mask| {
                const outcome = try rig.run(io, variant, .{ .workers = shape[0], .lanes = shape[1], .rounds = rounds / 64, .launches = 2, .delay_mask = delay_mask });
                try expectClean(outcome, @tagName(variant));
                words += outcome.words;
                barriers += rounds / 32;
                wall_ms += outcome.wall_ms;
            }
            // The arrival count wraps around 2^32 in the middle of a launch.
            const wrap_rounds = rounds / 16;
            const outcome = try rig.run(io, variant, .{ .workers = shape[0], .lanes = shape[1], .rounds = wrap_rounds, .launches = 2, .base = 0 -% (shape[0] * wrap_rounds + shape[0] * (wrap_rounds / 2)) });
            try expectClean(outcome, @tagName(variant));
            words += outcome.words;
            barriers += 2 * wrap_rounds;
            wall_ms += outcome.wall_ms;
        }
    }
    std.debug.print("  grid barrier: {d} million words exchanged across {d} thousand barriers in {d:.0} ms, none wrong\n", .{
        words / 1_000_000, barriers / 1000, wall_ms,
    });
}

test "grid barrier: a wrong word is reported, once and at its place" {
    const io = std.testing.io;
    try cuda.init();
    const device = try cuda.Device.get(0);
    const context = try cuda.Context.create(device, .{});
    defer release(context.destroy());
    const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));

    var rig = try Rig.init();
    defer rig.deinit();

    inline for (.{ Variant.grid, Variant.sequence }) |variant| {
        const bad_round = 777;
        const outcome = try rig.run(io, variant, .{ .workers = sms, .lanes = 32, .rounds = 2000, .bad_round = bad_round });
        const seen = outcome.report;
        try std.testing.expectEqual(@as(u32, 1), seen[exchange.report.mismatches]);
        try std.testing.expectEqual(@as(u32, bad_round), seen[exchange.report.round]);
        try std.testing.expectEqual(@as(u32, 0), seen[exchange.report.source]);
        try std.testing.expectEqual(exchange.word(rig.epoch, bad_round, 0, 0), seen[exchange.report.expected]);
        try std.testing.expectEqual(~exchange.word(rig.epoch, bad_round, 0, 0), seen[exchange.report.found]);
    }
    std.debug.print("  grid barrier: one wrong word among {d} million reported once, with its round and its thread\n", .{
        @as(u64, 2000) * sms * 32 * exchange.words / 1_000_000,
    });
}

test "grid barrier: without the fence, stale words are read and the test sees them" {
    const io = std.testing.io;
    try cuda.init();
    const device = try cuda.Device.get(0);
    const context = try cuda.Context.create(device, .{});
    defer release(context.destroy());
    const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));

    var rig = try Rig.init();
    defer rig.deinit();

    var wrong: u64 = 0;
    var words: u64 = 0;
    for ([_]bool{ false, true }) |vary| {
        const outcome = try rig.run(io, .bare, .{ .workers = sms, .lanes = 32, .rounds = 20000, .vary = vary });
        const seen = outcome.report;
        std.debug.print("  no fence, {s}: {d} stale words of {d}; first: round {d}, thread {d} reading thread {d}\n", .{
            if (vary) "a different thread read every round" else "the same thread read every round",
            seen[exchange.report.mismatches],
            outcome.words,
            seen[exchange.report.round],
            seen[exchange.report.reader],
            seen[exchange.report.source],
        });
        wrong += seen[exchange.report.mismatches];
        words += outcome.words;
    }
    try std.testing.expect(wrong != 0);
}

test "kernel to kernel: words a launch wrote are the ones the next launch reads" {
    try cuda.init();
    const device = try cuda.Device.get(0);
    const context = try cuda.Context.create(device, .{});
    defer release(context.destroy());
    const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));

    var rig = try Rig.init();
    defer rig.deinit();
    const function = try rig.module.function("neutrino_exchange_launches");

    for ([_][2]u32{ .{ sms, 32 }, .{ sms, 128 }, .{ 4 * sms, 64 }, .{ sms, 1024 }, .{ 24, 256 } }) |shape| {
        const launches: u32 = 2000;
        try cuda.memory.memsetD32(rig.report, 0, exchange.report.len);
        rig.epoch +%= 0x0101_0101;
        for (0..launches) |launch| {
            try cuda.launch(function, .{ .grid = .{ .x = shape[0] }, .block = .{ .x = shape[1] }, .stream = rig.stream }, .{
                rig.cells, rig.report, rig.epoch, @as(u32, @intCast(launch)), rig.epoch >> 8,
            });
        }
        try rig.stream.synchronize();
        var seen: [exchange.report.len]u32 = undefined;
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&seen), rig.report);
        const words = @as(u64, launches - 1) * shape[0] * shape[1] * exchange.words;
        std.debug.print("  {d} launches of {d} x {d} threads back to back: {d} stale words of {d}; first: launch {d}, thread {d} reading thread {d}\n", .{
            launches, shape[0], shape[1], seen[exchange.report.mismatches], words, seen[exchange.report.round] + 1, seen[exchange.report.reader], seen[exchange.report.source],
        });
        try std.testing.expectEqual(@as(u32, @intCast(words)), seen[exchange.report.checked]);
        try std.testing.expectEqual(@as(u32, 0), seen[exchange.report.mismatches]);
    }
}
