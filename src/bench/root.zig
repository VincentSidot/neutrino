//! Measurements of the machine itself, independent of any model: what a
//! kernel launch costs, what a grid barrier costs, what the JIT costs. They
//! decide how phases are cut (docs/design/architecture.md, section 10).
//!
//! Every function needs a current CUDA context. Numbers depend on the SM
//! clock: record it with each run (AGENTS.md, performance methodology).

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");

/// Errors of this module.
pub const Error = cuda.Error || error{KernelGaveUp};

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

fn elapsedUs(io: std.Io, since: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(since.untilNow(io, .awake).toNanoseconds())) / 1000.0;
}

/// Device time of whatever `body` queues on `stream`, in microseconds.
const Span = struct {
    start: cuda.Event,
    end: cuda.Event,

    fn begin(stream: cuda.Stream) cuda.Error!Span {
        const start = try cuda.Event.create(.{});
        errdefer release(start.destroy());
        const end = try cuda.Event.create(.{});
        try start.record(stream);
        return .{ .start = start, .end = end };
    }

    fn finish(self: Span, stream: cuda.Stream) cuda.Error!f64 {
        defer release(self.start.destroy());
        defer release(self.end.destroy());
        try self.end.record(stream);
        try self.end.synchronize();
        return @as(f64, try cuda.Event.elapsedMs(self.start, self.end)) * 1000.0;
    }
};

/// Cost of grid barriers for one grid shape.
pub const Barrier = struct {
    workers: u32,
    lanes: u32,
    fenced: bool,
    /// Device time per barrier, in nanoseconds.
    ns_each: f64,
};

/// E1. Runs `count` consecutive grid barriers on a `workers` x `lanes` grid
/// and nothing else. `control` is a zeroed device buffer holding an
/// `abi.Step`; `base` tracks its barrier count across calls.
pub fn barrier(module: cuda.Module, stream: cuda.Stream, control: cuda.DevicePtr, base: *u32, workers: u32, lanes: u32, fenced: bool, count: u32) Error!Barrier {
    const function = try module.function(if (fenced) "neutrino_barrier_fenced" else "neutrino_barrier_bare");
    const span = try Span.begin(stream);
    try cuda.launch(function, .{ .grid = .{ .x = workers }, .block = .{ .x = lanes }, .stream = stream }, .{ control, base.*, count });
    const device_us = try span.finish(stream);
    base.* +%= workers *% count;

    var step: runtime.abi.Step = undefined;
    try cuda.memory.copyDtoH(std.mem.asBytes(&step), control);
    if (step.abort != 0) return error.KernelGaveUp;
    return .{ .workers = workers, .lanes = lanes, .fenced = fenced, .ns_each = device_us * 1000.0 / @as(f64, @floatFromInt(count)) };
}

/// Cost of launching kernels that do nothing.
pub const Launches = struct {
    workers: u32,
    lanes: u32,
    count: u32,
    /// Host time to queue one launch, in microseconds.
    queue_us: f64,
    /// Wall time per launch until the last one has finished.
    wall_us: f64,
    /// Device time per launch (first start to last end).
    device_us: f64,
};

/// E2, stream part. Queues `count` empty kernels of the given grid shape one
/// by one and waits for them.
pub fn launches(io: std.Io, module: cuda.Module, stream: cuda.Stream, workers: u32, lanes: u32, count: u32) Error!Launches {
    const function = try module.function("neutrino_empty");
    const config: cuda.LaunchConfig = .{ .grid = .{ .x = workers }, .block = .{ .x = lanes }, .stream = stream };
    const per: f64 = @floatFromInt(count);

    const span = try Span.begin(stream);
    const start = std.Io.Timestamp.now(io, .awake);
    for (0..count) |_| try cuda.launch(function, config, .{});
    const queued = elapsedUs(io, start);
    try stream.synchronize();
    const wall = elapsedUs(io, start);
    const device = try span.finish(stream);
    return .{ .workers = workers, .lanes = lanes, .count = count, .queue_us = queued / per, .wall_us = wall / per, .device_us = device / per };
}

/// Cost of replaying a CUDA graph of empty kernels.
pub const GraphReplay = struct {
    workers: u32,
    lanes: u32,
    nodes: u32,
    /// One-time cost of capture and instantiation, in milliseconds.
    build_ms: f64,
    /// Host time of the replay call, per node, in microseconds.
    queue_us: f64,
    /// Wall time per node until the replay has finished (best of the repeats).
    wall_us: f64,
    /// Device time per node (best of the repeats).
    device_us: f64,
};

/// E2, graph part. Captures `nodes` empty kernels in one graph and replays it
/// `repeats` times.
pub fn graphReplay(io: std.Io, module: cuda.Module, stream: cuda.Stream, workers: u32, lanes: u32, nodes: u32, repeats: u32) Error!GraphReplay {
    const function = try module.function("neutrino_empty");
    const config: cuda.LaunchConfig = .{ .grid = .{ .x = workers }, .block = .{ .x = lanes }, .stream = stream };
    const per: f64 = @floatFromInt(nodes);

    const build_start = std.Io.Timestamp.now(io, .awake);
    try stream.beginCapture(.global);
    for (0..nodes) |_| {
        cuda.launch(function, config, .{}) catch |err| {
            // Leave capture mode; the launch error is the one to report.
            const partial = stream.endCapture() catch return err;
            release(partial.destroy());
            return err;
        };
    }
    const graph = try stream.endCapture();
    defer release(graph.destroy());
    const exec = try graph.instantiate(.{});
    defer release(exec.destroy());
    const build_ms = elapsedUs(io, build_start) / 1000.0;

    var result: GraphReplay = .{
        .workers = workers,
        .lanes = lanes,
        .nodes = nodes,
        .build_ms = build_ms,
        .queue_us = std.math.inf(f64),
        .wall_us = std.math.inf(f64),
        .device_us = std.math.inf(f64),
    };
    for (0..repeats) |_| {
        const span = try Span.begin(stream);
        const start = std.Io.Timestamp.now(io, .awake);
        try exec.launch(stream);
        const queued = elapsedUs(io, start);
        try stream.synchronize();
        const wall = elapsedUs(io, start);
        const device = try span.finish(stream);
        result.queue_us = @min(result.queue_us, queued / per);
        result.wall_us = @min(result.wall_us, wall / per);
        result.device_us = @min(result.device_us, device / per);
    }
    return result;
}

/// Cost of loading a PTX module.
pub const Jit = struct {
    ptx_bytes: usize,
    /// As reported by the driver; 0 on a JIT cache hit.
    driver_ms: f64,
    /// Host time of the load call.
    wall_ms: f64,
};

/// E3. Loads `ptx` and unloads it. Meaningful with `CUDA_CACHE_DISABLE=1`:
/// otherwise the driver serves the module from `~/.nv/ComputeCache`.
pub fn jit(io: std.Io, ptx: [:0]const u8) Error!Jit {
    var info: cuda.Jit = .{};
    const start = std.Io.Timestamp.now(io, .awake);
    const module = try cuda.Module.loadPtx(ptx, &info);
    const wall = elapsedUs(io, start) / 1000.0;
    release(module.unload());
    return .{ .ptx_bytes = ptx.len, .driver_ms = info.wall_time_ms, .wall_ms = wall };
}
