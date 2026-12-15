//! GPU smoke test of the driver bindings (`zig build test-gpu`).
//!
//! Machine safety (AGENTS.md): every test creates its own context, reads
//! `memInfo()` and refuses to allocate if the card would pass 22 GiB used.
//! Buffers are a few MiB; kernels are a single short saxpy.

const std = @import("std");
const cuda = @import("cuda");

const ptx: [:0]const u8 = @embedFile("kernels_ptx");
const kernel_name = "neutrino_smoke_saxpy";

const mib = 1 << 20;
/// Hard VRAM ceiling for the whole card, peak included (AGENTS.md).
const vram_limit: usize = 22 << 30;
/// 1M floats = 4 MiB per buffer.
const n_elems: u32 = 1 << 20;
const block_size: u32 = 256;
const scale: f32 = 1.7;

const FixtureError = cuda.Error || error{ NoCudaDevice, VramLimit };

/// One context per test, with the VRAM guard.
const Fixture = struct {
    device: cuda.Device,
    context: cuda.Context,
    /// Device memory right after context creation.
    baseline: cuda.MemInfo,

    /// Creates a context on device 0 and checks that `planned_bytes` more
    /// still keeps the card under `vram_limit`. Allocates nothing else.
    fn init(planned_bytes: usize) FixtureError!Fixture {
        try cuda.init();
        if (try cuda.Device.count() == 0) return error.NoCudaDevice;
        const device = try cuda.Device.get(0);
        const context = try cuda.Context.create(device, .{});
        errdefer release(context.destroy());
        const baseline = try cuda.memInfo();
        if (baseline.used() + planned_bytes > vram_limit) {
            // zlinter-disable-next-line no_debug_print - GPU smoke test harness diagnostic
            std.debug.print("VRAM guard: {d} MiB used + {d} MiB planned > {d} MiB\n", .{
                baseline.used() / mib, planned_bytes / mib, vram_limit / mib,
            });
            return error.VramLimit;
        }
        return .{ .device = device, .context = context, .baseline = baseline };
    }

    fn deinit(self: Fixture) void {
        release(self.context.destroy());
    }
};

/// Cleanup in `defer`: a failure is logged as an error, which fails the test
/// run (the test runner counts logged errors).
fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

fn loadKernels(jit: *cuda.Jit) cuda.Error!cuda.Module {
    return cuda.Module.loadPtx(ptx, jit);
}

/// Deterministic inputs, with a spread of exponents and signs.
fn fillInputs(x: []f32, y: []f32) void {
    var prng: std.Random.DefaultPrng = .init(0x5eed_cafe);
    const random = prng.random();
    for (x, y) |*xi, *yi| {
        xi.* = (random.float(f32) - 0.5) * 64.0;
        yi.* = (random.float(f32) - 0.5) * 0.125;
    }
}

/// `y = fma(a, x, y)`, as the kernel computes it.
fn saxpyCpu(a: f32, x: []const f32, y: []f32) void {
    for (x, y) |xi, *yi| yi.* = @mulAdd(f32, a, xi, yi.*);
}

/// Bitwise comparison; reports the first mismatch.
fn expectSameBits(expected: []const f32, actual: []const f32) error{TestUnexpectedResult}!void {
    if (expected.len != actual.len) return error.TestUnexpectedResult;
    for (expected, actual, 0..) |e, a, i| {
        if (@as(u32, @bitCast(e)) != @as(u32, @bitCast(a))) {
            // zlinter-disable-next-line no_debug_print - GPU smoke test harness diagnostic
            std.debug.print("mismatch at {d}: expected {e} got {e}\n", .{ i, e, a });
            return error.TestUnexpectedResult;
        }
    }
}

fn saxpyConfig(n: u32, stream: ?cuda.Stream) cuda.LaunchConfig {
    return .{
        .grid = .{ .x = (n + block_size - 1) / block_size },
        .block = .{ .x = block_size },
        .stream = stream,
    };
}

test "1: device is found, compute capability 8.6" {
    // Planned: a second context to measure the per-context overhead.
    const fixture = try Fixture.init(512 * mib);
    defer fixture.deinit();

    var name_buf: [256]u8 = undefined;
    const name = try fixture.device.name(&name_buf);
    const capability = try fixture.device.computeCapability();
    const sms = try fixture.device.attribute(.multiprocessor_count);
    const total = try fixture.device.totalMemory();
    std.debug.print("\n[1] device 0: {s}, sm_{d}{d}, {d} SMs, {d} MiB, driver API {d}\n", .{
        name, capability.major, capability.minor, sms, total / mib, try cuda.driverVersion(),
    });
    std.debug.print("[1] after context creation: {d} MiB used, {d} MiB free\n", .{
        fixture.baseline.used() / mib, fixture.baseline.free / mib,
    });

    try std.testing.expectEqual(@as(u32, 8), capability.major);
    try std.testing.expectEqual(@as(u32, 6), capability.minor);
    try std.testing.expect(name.len > 0);
    try std.testing.expectEqual(fixture.baseline.total, total);

    // Overhead of one more context on the same device, measured directly.
    const before = try cuda.memInfo();
    const second = try cuda.Context.create(fixture.device, .{});
    const with_second = try cuda.memInfo();
    try second.destroy();
    try fixture.context.setCurrent();
    std.debug.print("[1] context overhead: {d} MiB\n", .{(before.free -| with_second.free) / mib});
}

test "2: JIT the embedded PTX, saxpy on 1M floats matches the CPU bit for bit" {
    const bytes = @as(usize, n_elems) * @sizeOf(f32);
    const fixture = try Fixture.init(2 * bytes);
    defer fixture.deinit();

    var info_log: [4096]u8 = undefined;
    var error_log: [4096]u8 = undefined;
    var jit: cuda.Jit = .{ .info_log = &info_log, .error_log = &error_log, .verbose = true };
    const io = std.testing.io;
    const start = std.Io.Timestamp.now(io, .awake);
    const module = loadKernels(&jit) catch |err| {
        std.debug.print("JIT failed: {t}\n{s}\n", .{ err, jit.errorText() });
        return err;
    };
    const host_us = start.untilNow(io, .awake).toMicroseconds();
    defer release(module.unload());
    std.debug.print("\n[2] PTX ({d} bytes) JIT: {d:.3} ms (driver), {d:.3} ms (host, load call)\n", .{
        ptx.len, jit.wall_time_ms, @as(f64, @floatFromInt(host_us)) / 1000.0,
    });
    std.debug.print("[2] JIT info log ({d} bytes): {s}\n", .{ jit.info_len, jit.infoText() });
    const saxpy = try module.function(kernel_name);

    const gpa = std.testing.allocator;
    const x = try gpa.alloc(f32, n_elems);
    defer gpa.free(x);
    const y = try gpa.alloc(f32, n_elems);
    defer gpa.free(y);
    const out = try gpa.alloc(f32, n_elems);
    defer gpa.free(out);
    fillInputs(x, y);

    const dev_x = try cuda.memory.alloc(bytes);
    defer release(cuda.memory.free(dev_x));
    const dev_y = try cuda.memory.alloc(bytes);
    defer release(cuda.memory.free(dev_y));
    try cuda.memory.copyHtoD(dev_x, std.mem.sliceAsBytes(x));
    try cuda.memory.copyHtoD(dev_y, std.mem.sliceAsBytes(y));

    try cuda.launch(saxpy, saxpyConfig(n_elems, null), .{ dev_x, dev_y, n_elems, scale });
    try cuda.Context.synchronize();
    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), dev_y);

    saxpyCpu(scale, x, y);
    try expectSameBits(y, out);
}

test "3: capture the launch in a graph, one node, three exact replays" {
    const bytes = @as(usize, n_elems) * @sizeOf(f32);
    const fixture = try Fixture.init(2 * bytes);
    defer fixture.deinit();

    var jit: cuda.Jit = .{};
    const module = try loadKernels(&jit);
    defer release(module.unload());
    const saxpy = try module.function(kernel_name);

    const gpa = std.testing.allocator;
    const x = try gpa.alloc(f32, n_elems);
    defer gpa.free(x);
    const y = try gpa.alloc(f32, n_elems);
    defer gpa.free(y);
    const out = try gpa.alloc(f32, n_elems);
    defer gpa.free(out);
    fillInputs(x, y);

    const dev_x = try cuda.memory.alloc(bytes);
    defer release(cuda.memory.free(dev_x));
    const dev_y = try cuda.memory.alloc(bytes);
    defer release(cuda.memory.free(dev_y));
    try cuda.memory.copyHtoD(dev_x, std.mem.sliceAsBytes(x));
    try cuda.memory.copyHtoD(dev_y, std.mem.sliceAsBytes(y));

    const stream = try cuda.Stream.create(.{ .non_blocking = true });
    defer release(stream.destroy());

    try stream.beginCapture(.global);
    cuda.launch(saxpy, saxpyConfig(n_elems, stream), .{ dev_x, dev_y, n_elems, scale }) catch |err| {
        // End the capture so the stream is usable for cleanup; the launch
        // error is the one to report, whatever ending the capture returns.
        const partial = stream.endCapture() catch return err;
        release(partial.destroy());
        return err;
    };
    const graph = try stream.endCapture();
    defer release(graph.destroy());

    const nodes = try graph.nodeCount();
    std.debug.print("\n[3] captured graph: {d} node(s)\n", .{nodes});
    try std.testing.expectEqual(@as(usize, 1), nodes);

    const exec = try graph.instantiate(.{});
    defer release(exec.destroy());

    // Each replay accumulates: y_k = fma(a, x, y_{k-1}). Checking every step
    // proves each replay ran exactly once.
    for (1..4) |replay| {
        try exec.launch(stream);
        try stream.synchronize();
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), dev_y);
        saxpyCpu(scale, x, y);
        try expectSameBits(y, out);
        std.debug.print("[3] replay {d}: exact\n", .{replay});
    }
}

test "4: invalid PTX returns an error and fills the JIT error log" {
    const fixture = try Fixture.init(0);
    defer fixture.deinit();

    const bad_ptx =
        \\.version 8.0
        \\.target sm_86
        \\.address_size 64
        \\.visible .entry broken()
        \\{
        \\    this_is_not_an_instruction %r1;
        \\}
    ;
    var error_log: [4096]u8 = undefined;
    var info_log: [4096]u8 = undefined;
    var jit: cuda.Jit = .{ .info_log = &info_log, .error_log = &error_log };
    if (cuda.Module.loadPtx(bad_ptx, &jit)) |module| {
        release(module.unload());
        return error.TestUnexpectedResult;
    } else |err| {
        std.debug.print("\n[4] loadPtx: error.{t}; error log ({d} bytes):\n{s}\n", .{ err, jit.error_len, jit.errorText() });
    }
    try std.testing.expect(jit.errorText().len > 0);

    // Garbage that is not PTX at all must fail cleanly too.
    var jit2: cuda.Jit = .{ .error_log = &error_log };
    if (cuda.Module.loadPtx("\x01\x02 not ptx", &jit2)) |module| {
        release(module.unload());
        return error.TestUnexpectedResult;
    } else |err| {
        std.debug.print("[4] garbage image: error.{t}\n", .{err});
    }

    // The context is still healthy afterwards.
    try cuda.Context.synchronize();
}

test "5: async copies from pinned memory, event timing, mapped host memory" {
    const bytes = @as(usize, n_elems) * @sizeOf(f32);
    const fixture = try Fixture.init(bytes);
    defer fixture.deinit();

    const src = try cuda.memory.allocHost(bytes);
    defer release(cuda.memory.freeHost(src));
    const dst = try cuda.memory.allocHost(bytes);
    defer release(cuda.memory.freeHost(dst));
    const src_f: []f32 = std.mem.bytesAsSlice(f32, src);
    for (src_f, 0..) |*v, i| v.* = @floatFromInt(i);
    @memset(dst, 0);

    const dev = try cuda.memory.alloc(bytes);
    defer release(cuda.memory.free(dev));

    const stream = try cuda.Stream.create(.{ .non_blocking = true });
    defer release(stream.destroy());
    const ev_start = try cuda.Event.create(.{});
    defer release(ev_start.destroy());
    const ev_mid = try cuda.Event.create(.{});
    defer release(ev_mid.destroy());
    const ev_end = try cuda.Event.create(.{});
    defer release(ev_end.destroy());

    try ev_start.record(stream);
    try cuda.memory.copyHtoDAsync(dev, src, stream);
    try ev_mid.record(stream);
    try cuda.memory.copyDtoHAsync(dst, dev, stream);
    try ev_end.record(stream);
    try ev_end.synchronize();
    try std.testing.expect(try ev_end.query());
    try std.testing.expect(try stream.query());

    const h2d_ms = try cuda.Event.elapsedMs(ev_start, ev_mid);
    const d2h_ms = try cuda.Event.elapsedMs(ev_mid, ev_end);
    const gigabytes = @as(f64, @floatFromInt(bytes)) / 1e9;
    std.debug.print("\n[5] 4 MiB pinned H2D: {d:.3} ms ({d:.1} GB/s), D2H: {d:.3} ms ({d:.1} GB/s)\n", .{
        h2d_ms, gigabytes / (h2d_ms / 1e3), d2h_ms, gigabytes / (d2h_ms / 1e3),
    });
    // Sane: positive and far below a second for 4 MiB over PCIe.
    try std.testing.expect(h2d_ms > 0 and h2d_ms < 100);
    try std.testing.expect(d2h_ms > 0 and d2h_ms < 100);
    try std.testing.expectEqualSlices(u8, src, dst);

    // memsetD32Async: fill with 1.0f and read back.
    try cuda.memory.memsetD32Async(dev, @bitCast(@as(f32, 1.0)), n_elems, stream);
    try cuda.memory.copyDtoHAsync(dst, dev, stream);
    try stream.synchronize();
    for (std.mem.bytesAsSlice(f32, dst)) |v| try std.testing.expectEqual(@as(f32, 1.0), v);

    // Mapped (zero-copy) host memory: the kernel reads and writes it directly.
    const n_mapped: u32 = 16 * 1024;
    const mapped_bytes = @as(usize, n_mapped) * @sizeOf(f32);
    const host_x = try cuda.memory.hostAlloc(mapped_bytes, .{ .devicemap = true });
    defer release(cuda.memory.freeHost(host_x));
    const host_y = try cuda.memory.hostAlloc(mapped_bytes, .{ .devicemap = true });
    defer release(cuda.memory.freeHost(host_y));
    const x: []f32 = std.mem.bytesAsSlice(f32, host_x);
    const y: []f32 = std.mem.bytesAsSlice(f32, host_y);
    fillInputs(x, y);
    const expected = try std.testing.allocator.dupe(f32, y);
    defer std.testing.allocator.free(expected);
    saxpyCpu(scale, x, expected);

    var jit: cuda.Jit = .{};
    const module = try loadKernels(&jit);
    defer release(module.unload());
    const saxpy = try module.function(kernel_name);
    const mapped_x = try cuda.memory.hostDevicePointer(host_x);
    const mapped_y = try cuda.memory.hostDevicePointer(host_y);
    try cuda.launch(saxpy, saxpyConfig(n_mapped, stream), .{ mapped_x, mapped_y, n_mapped, scale });
    try stream.synchronize();
    try expectSameBits(expected, y);
    std.debug.print("[5] mapped host memory saxpy ({d} floats): exact\n", .{n_mapped});
}

test "6: everything is freed, memInfo returns to the post-context value" {
    const bytes = @as(usize, n_elems) * @sizeOf(f32);
    const fixture = try Fixture.init(3 * bytes);
    defer fixture.deinit();

    {
        var jit: cuda.Jit = .{};
        const module = try loadKernels(&jit);
        defer release(module.unload());
        const saxpy = try module.function(kernel_name);

        const dev_x = try cuda.memory.alloc(bytes);
        defer release(cuda.memory.free(dev_x));
        const dev_y = try cuda.memory.alloc(bytes);
        defer release(cuda.memory.free(dev_y));
        const dev_z = try cuda.memory.alloc(bytes);
        defer release(cuda.memory.free(dev_z));
        try cuda.memory.memsetD8(dev_x, 0, bytes);
        try cuda.memory.memsetD32(dev_y, 0, n_elems);
        try cuda.memory.memsetD8Async(dev_z, 0, bytes, null);

        const pinned = try cuda.memory.allocHost(bytes);
        defer release(cuda.memory.freeHost(pinned));
        const mapped = try cuda.memory.hostAlloc(bytes, .{ .devicemap = true });
        defer release(cuda.memory.freeHost(mapped));

        const stream = try cuda.Stream.create(.{});
        defer release(stream.destroy());
        const event = try cuda.Event.create(.{ .disable_timing = true });
        defer release(event.destroy());

        try stream.beginCapture(.thread_local);
        try cuda.launch(saxpy, saxpyConfig(n_elems, stream), .{ dev_x, dev_y, n_elems, scale });
        const graph = try stream.endCapture();
        defer release(graph.destroy());
        const exec = try graph.instantiate(.{});
        defer release(exec.destroy());
        try exec.launch(stream);
        try cuda.memory.copyDtoHAsync(pinned, dev_y, stream);
        try event.record(stream);
        try event.synchronize();

        const during = try cuda.memInfo();
        std.debug.print("\n[6] while allocated: {d} MiB used ({d} MiB above baseline)\n", .{
            during.used() / mib, (fixture.baseline.free -| during.free) / mib,
        });
    }

    const after = try cuda.memInfo();
    const delta: i64 = @as(i64, @intCast(fixture.baseline.free)) - @as(i64, @intCast(after.free));
    std.debug.print("[6] free after cleanup vs after context creation: {d} KiB less\n", .{@divTrunc(delta, 1024)});
    // Other processes (the desktop) share the card, so allow a few MiB.
    try std.testing.expect(@abs(delta) <= 4 * mib);
}
