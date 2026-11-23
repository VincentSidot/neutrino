//! GPU test of the fusion levels (`zig build test-gpu`): the toy model must
//! leave the same bits whether a token step runs as one kernel per op, as
//! fused phases, as CUDA graphs of either, or as one megakernel, and those
//! bits must be the CPU twin's.
//!
//! Machine safety (AGENTS.md): expected peak is one CUDA context (~260 MiB)
//! plus under 2 MiB of buffers; the engine refuses to allocate past the limit.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const toy = @import("models").toy;

const ptx: [:0]const u8 = @embedFile("kernels_ptx");
const vram_limit: u64 = 22 << 30;
const layout = toy.layout;
const tokens = 12;

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

test "toy: every fusion level gives the bits of the CPU twin" {
    const gpa = std.testing.allocator;
    const weights = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), layout.weights_bytes);
    defer gpa.free(weights);
    toy.fillWeights(weights);

    // Reference: the CPU twin, unfused, single thread.
    const twin = try runtime.cpu.Engine(layout).create(gpa, weights);
    defer twin.destroy();
    var expected: [tokens][toy.dims.vocab]f32 = undefined;
    for (&expected) |*logits| {
        twin.run(.ops, 1);
        @memcpy(logits, twin.register("logits"));
    }

    try cuda.init();
    const device = try cuda.Device.get(0);
    const context = try cuda.Context.create(device, .{});
    defer release(context.destroy());
    const workers: u32 = @intCast(try device.attribute(.multiprocessor_count));

    var gpu = try engine.Engine(layout).init(&.{ptx}, weights, .{ .vram_limit = vram_limit, .mega = .{ .workers = workers } });
    defer gpu.deinit();
    std.debug.print("toy: {d} kernels, {d} KiB on device, mega grid {d} x {d}\n", .{
        layout.kernels.len, layout.device_bytes / 1024, gpu.mega.workers, gpu.mega.lanes,
    });

    const state = try gpa.alloc(u8, layout.state_bytes);
    defer gpa.free(state);
    var logits: [toy.dims.vocab]f32 = undefined;

    inline for (comptime std.enums.values(engine.Mode)) |mode| {
        try gpu.reset();
        for (expected, 0..) |want, token| {
            try gpu.run(mode);
            try gpu.readRegister("logits", &logits);
            std.testing.expectEqualSlices(u32, @ptrCast(&want), @ptrCast(&logits)) catch |err| {
                std.debug.print("mode {t}, token {d}: logits differ from the CPU twin\n", .{ mode, token });
                return err;
            };
        }
        try gpu.readState(state);
        try std.testing.expectEqualSlices(u8, twin.state, state);
        const step = try gpu.readStep();
        try std.testing.expectEqual(@as(u32, tokens), step.pos);
        try std.testing.expectEqual(@as(u32, 0), step.abort);
        std.debug.print("  {t:<12} exact over {d} tokens ({s})\n", .{ mode, tokens, comptime switch (mode) {
            .ops => std.fmt.comptimePrint("{d} launches per token", .{layout.launches(.ops).len}),
            .phases => std.fmt.comptimePrint("{d} launches per token", .{layout.launches(.phases).len}),
            .ops_graph => std.fmt.comptimePrint("1 graph of {d} nodes", .{layout.launches(.ops).len}),
            .phases_graph => std.fmt.comptimePrint("1 graph of {d} nodes", .{layout.launches(.phases).len}),
            .mega => std.fmt.comptimePrint("1 launch, {d} grid barriers", .{layout.barriers_per_step}),
        } });
    }
}

test "toy: a megakernel grid that cannot all arrive gives up instead of hanging" {
    const gpa = std.testing.allocator;
    const weights = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), layout.weights_bytes);
    defer gpa.free(weights);
    toy.fillWeights(weights);

    try cuda.init();
    const device = try cuda.Device.get(0);
    const context = try cuda.Context.create(device, .{});
    defer release(context.destroy());

    var gpu = try engine.Engine(layout).init(&.{ptx}, weights, .{ .vram_limit = vram_limit, .mega = .{ .workers = 8 } });
    defer gpu.deinit();

    // The host lies about where the barrier count starts: the arrivals of the
    // first barrier can never reach the target, as with a CTA that never runs.
    gpu.barrier_base = 1;
    const start = std.Io.Timestamp.now(std.testing.io, .awake);
    try std.testing.expectError(error.KernelGaveUp, gpu.run(.mega));
    std.debug.print("  stuck barrier gave up after {d} ms\n", .{start.untilNow(std.testing.io, .awake).toMilliseconds()});
}
