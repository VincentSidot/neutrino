//! The expert products of one Inkling layer on the real weights
//! (`zig build test-ref`): the CPU twin against llama.cpp's dumps, then the
//! GPU kernels against the CPU twin, then their timing.
//!
//! Needs the weights file and the reference dumps (paths: `-Dmodel`, `-Dref`);
//! skipped when either is missing. Machine safety (AGENTS.md): 573 MB of
//! weights plus one CUDA context, about 0.9 GiB on the card; the engine refuses
//! to allocate past 22 GiB.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const validate = @import("validate");
const options = @import("ref_options");
const probe = @import("models").expert_probe;

const layout = probe.layout;
const dims = probe.dims;
const ptx: [:0]const u8 = @embedFile("kernels_ptx");
const vram_limit: u64 = 22 << 30;
/// Bytes of expert weights the two products read for one token.
const bytes_per_step = dims.top_k * (2 * dims.d_ff * dims.d_model + dims.d_model * dims.d_ff) / 64 * 36;
/// Memory bandwidth of the RTX 3090 in bytes per second (AGENTS.md).
const bandwidth = 936e9;

const testing = std.testing;
const io = testing.io;

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

/// The weights arena of the probe, read from the file after checking the file
/// against the profile. Null (and a message) when the file is not there.
fn loadArena(gpa: std.mem.Allocator) !?[]align(runtime.layout.buffer_align) u8 {
    var diag: weights.gguf.Diagnostic = .{};
    var header = weights.gguf.parseFile(gpa, io, .cwd(), options.model_path, &diag) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print("skipped: no weights file at {s}\n", .{options.model_path});
            return null;
        },
        else => |other| return other,
    };
    defer header.deinit();
    try weights.verify(&header, probe.bound.prof, &diag);

    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), layout.weights_bytes);
    errdefer gpa.free(arena);
    @memset(arena, 0);
    const file = try std.Io.Dir.cwd().openFile(io, options.model_path, .{});
    defer file.close(io);
    try weights.arena.read(io, file, header.data_offset, layout.placements, arena);
    return arena;
}

/// A tensor of the arena, by file name.
fn arenaFloats(arena: []align(runtime.layout.buffer_align) u8, comptime name: []const u8) []const f32 {
    inline for (layout.placements) |placed| {
        if (comptime std.mem.eql(u8, placed.tensor.name, name)) {
            const bytes: []align(4) const u8 = @alignCast(arena[placed.arena_offset..][0..placed.tensor.bytes]);
            return std.mem.bytesAsSlice(f32, bytes);
        }
    }
    @compileError("the probe does not load " ++ name);
}

/// What the reference computed around the expert products at one position.
const Case = struct {
    position: u32,
    /// Output of the FFN RMS norm, before its weight.
    norm: []const f32,
    topk: []const i32,
    hidden: []const f32,
    gate_up: []const f32,
    down: []const f32,
};

/// The taps of the probed layer at `position`. On the first loop pass the
/// reference's cache slot is the layer index.
fn caseAt(dump: *const validate.Dump, position: u32) !Case {
    const slot: i32 = probe.probed_layer;
    var found: Case = .{ .position = position, .norm = &.{}, .topk = &.{}, .hidden = &.{}, .gate_up = &.{}, .down = &.{} };
    for (dump.manifest.tensors) |tensor| {
        if (tensor.position != position or tensor.slot != slot) continue;
        const base = tensor.baseName();
        // `norm` appears once per normalised input; the last one before the
        // router is the FFN's.
        if (std.mem.eql(u8, base, "norm")) found.norm = dump.floats(tensor);
        if (std.mem.eql(u8, base, "ffn_moe_topk")) found.topk = std.mem.bytesAsSlice(i32, dump.bytes(tensor));
        if (std.mem.eql(u8, base, "ffn_moe_situ")) found.hidden = dump.floats(tensor);
        if (std.mem.eql(u8, base, "ffn_moe_gate_up_scaled")) found.gate_up = dump.floats(tensor);
        if (std.mem.eql(u8, base, "ffn_moe_down_scaled")) found.down = dump.floats(tensor);
    }
    if (found.norm.len != dims.d_model or found.topk.len != dims.top_k or
        found.hidden.len != dims.top_k * dims.d_ff or found.gate_up.len != dims.top_k * 2 * dims.d_ff or
        found.down.len != dims.top_k * dims.d_model) return error.ReferenceTapsMissing;
    return found;
}

/// The three inputs of the probe for a reference case.
const Inputs = struct {
    x: [dims.d_model]f32,
    topk: [dims.top_k]u32,

    fn of(case: Case, ffn_norm: []const f32) Inputs {
        var inputs: Inputs = undefined;
        // The reference multiplies the unweighted norm by the norm's weight.
        for (&inputs.x, case.norm, ffn_norm) |*value, normed, weight| value.* = normed * weight;
        for (&inputs.topk, case.topk) |*expert, index| expert.* = @intCast(index);
        return inputs;
    }
};

fn openDump(gpa: std.mem.Allocator) !?validate.Dump {
    const path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "p1" });
    defer gpa.free(path);
    return validate.Dump.open(gpa, io, .cwd(), path) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print("skipped: no reference dump at {s}\n", .{path});
            return null;
        },
        else => |other| return other,
    };
}

test "experts: the CPU twin is within the reference's noise, the GPU gives the twin's bits" {
    const gpa = testing.allocator;
    const arena = try loadArena(gpa) orelse return error.SkipZigTest;
    defer gpa.free(arena);
    var dump = try openDump(gpa) orelse return error.SkipZigTest;
    defer dump.deinit();
    const ffn_norm = arenaFloats(arena, std.fmt.comptimePrint("blk.{d}.ffn_norm.weight", .{probe.probed_layer}));

    const twin = try runtime.cpu.Engine(layout).create(gpa, arena);
    defer twin.destroy();

    try cuda.init();
    const device = try cuda.Device.get(0);
    const context = try cuda.Context.create(device, .{});
    defer release(context.destroy());
    const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));
    std.debug.print("expert probe, layer {d}: {d} MB of weights on the device\n", .{ probe.probed_layer, layout.weights_bytes / 1_000_000 });
    var gpu = try engine.Engine(layout).init(ptx, arena, .{ .vram_limit = vram_limit, .mega = .{ .workers = sms } });
    defer gpu.deinit();

    const gate_up = try gpa.alloc(f32, dims.top_k * 2 * dims.d_ff);
    defer gpa.free(gate_up);
    const down = try gpa.alloc(f32, dims.top_k * dims.d_model);
    defer gpa.free(down);

    std.debug.print("  position   CPU twin vs llama.cpp (rel RMS)      GPU vs CPU twin\n", .{});
    for ([_]u32{ 0, 3, 7 }) |position| {
        const case = try caseAt(&dump, position);
        const inputs = Inputs.of(case, ffn_norm);

        @memcpy(twin.register("moe_x"), &inputs.x);
        @memcpy(std.mem.sliceAsBytes(twin.register("moe_topk")), std.mem.asBytes(&inputs.topk));
        @memcpy(twin.register("moe_hidden"), case.hidden);
        twin.run(.ops, 1);

        // Tier 1: against the reference, which quantises activations to 8
        // bits: agreement within a few percent, never bit for bit (§12).
        const gate_up_diff = validate.metrics.diff(case.gate_up, twin.register("moe_gate_up"));
        const down_diff = validate.metrics.diff(case.down, twin.register("moe_down"));
        try testing.expect(gate_up_diff.rel_rms < 0.05 and gate_up_diff.cosine > 0.998);
        try testing.expect(down_diff.rel_rms < 0.05 and down_diff.cosine > 0.998);

        // Tier 2: every level, on the host and on the device, gives the bits
        // of the unfused CPU twin.
        const want_gate_up = try gpa.dupe(f32, twin.register("moe_gate_up"));
        defer gpa.free(want_gate_up);
        const want_down = try gpa.dupe(f32, twin.register("moe_down"));
        defer gpa.free(want_down);

        twin.run(.phases, 1000);
        try testing.expectEqualSlices(u32, @ptrCast(want_gate_up), @ptrCast(twin.register("moe_gate_up")));
        try testing.expectEqualSlices(u32, @ptrCast(want_down), @ptrCast(twin.register("moe_down")));

        try gpu.writeRegister("moe_x", std.mem.asBytes(&inputs.x));
        try gpu.writeRegister("moe_topk", std.mem.asBytes(&inputs.topk));
        try gpu.writeRegister("moe_hidden", std.mem.sliceAsBytes(case.hidden));
        inline for (.{ engine.Mode.ops, engine.Mode.phases, engine.Mode.mega }) |mode| {
            try gpu.run(mode);
            try gpu.readRegister("moe_gate_up", gate_up);
            try gpu.readRegister("moe_down", down);
            try testing.expectEqualSlices(u32, @ptrCast(want_gate_up), @ptrCast(gate_up));
            try testing.expectEqualSlices(u32, @ptrCast(want_down), @ptrCast(down));
        }

        std.debug.print("  {d:>8}   gate_up {e:.2}, down {e:.2}            exact\n", .{ position, gate_up_diff.rel_rms, down_diff.rel_rms });
    }

    // Timing, on the inputs of the last position. Device time between two
    // events around `steps` queued steps; the first batch brings the clock up.
    // The second round makes every pick the same expert: 4.5 MB instead of
    // 35.8 MB, which stays in the L2 cache, so its time is the cost of the
    // arithmetic alone.
    const steps = 200;
    inline for (.{ "8 experts", "1 expert, cached" }, 0..) |label, round| {
        if (round == 1) {
            const same: [dims.top_k]u32 = @splat(5);
            try gpu.writeRegister("moe_topk", std.mem.asBytes(&same));
        }
        std.debug.print("  -- {s}\n", .{label});
        try timeLevels(&gpu, steps);
    }
}

fn timeLevels(gpu: *engine.Engine(layout), comptime steps: u32) !void {
    const step_bytes: f64 = bytes_per_step;
    // The megakernel: both products in one launch on a persistent grid.
    for ([_]u32{ 128, 256, 512, 1024 }) |lanes| {
        gpu.mega.lanes = lanes;
        var micros: f64 = 0;
        for (0..2) |_| {
            const start = try cuda.Event.create(.{});
            defer release(start.destroy());
            const end = try cuda.Event.create(.{});
            defer release(end.destroy());
            try start.record(gpu.stream);
            for (0..steps) |_| try gpu.enqueue(.mega);
            try end.record(gpu.stream);
            try end.synchronize();
            micros = @as(f64, try cuda.Event.elapsedMs(start, end)) * 1000.0 / steps;
        }
        if ((try gpu.readStep()).abort != 0) return error.KernelGaveUp;
        std.debug.print("  mega    {d:>3} x {d:<4}        {d:>7.1} us   {d:>5.1} GB/s   {d:>4.1} % of {d:.0} GB/s\n", .{
            gpu.mega.workers, lanes, micros, step_bytes / micros / 1e3, 100.0 * step_bytes / (micros * 1e-6) / bandwidth, bandwidth / 1e9,
        });
    }
    gpu.mega.lanes = 128;

    inline for (.{ runtime.Level.ops, runtime.Level.phases }) |level| {
        inline for (.{ .{ "gate_up + down", 0, 2 }, .{ "gate_up", 0, 1 }, .{ "down", 1, 1 } }) |part| {
            var micros: f64 = 0;
            for (0..2) |_| {
                const start = try cuda.Event.create(.{});
                defer release(start.destroy());
                const end = try cuda.Event.create(.{});
                defer release(end.destroy());
                try start.record(gpu.stream);
                for (0..steps) |_| try gpu.enqueuePart(level, part[1], part[2]);
                try end.record(gpu.stream);
                try end.synchronize();
                micros = @as(f64, try cuda.Event.elapsedMs(start, end)) * 1000.0 / steps;
            }
            const bytes: f64 = switch (part[1] + part[2] * 10) {
                20 => bytes_per_step,
                10 => bytes_per_step * 2 / 3,
                else => bytes_per_step / 3,
            };
            std.debug.print("  {t:<7} {s:<15} {d:>7.1} us   {d:>5.1} GB/s   {d:>4.1} % of {d:.0} GB/s\n", .{
                level, part[0], micros, bytes / micros / 1e3, 100.0 * bytes / (micros * 1e-6) / bandwidth, bandwidth / 1e9,
            });
        }
    }
}
