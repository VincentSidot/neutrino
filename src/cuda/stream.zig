//! Streams, events, and CUDA graphs captured from a stream.

const driver = @import("driver.zig");

const Error = driver.Error;
const check = driver.check;

/// A CUDA stream. APIs taking `?Stream` use `null` for the legacy default
/// stream.
pub const Stream = struct {
    handle: driver.Stream,

    /// Raw handle of an optional stream (`null`: legacy default stream).
    pub fn raw(stream: ?Stream) ?driver.Stream {
        return if (stream) |s| s.handle else null;
    }

    /// `cuStreamCreate`.
    pub fn create(flags: driver.StreamFlags) Error!Stream {
        var handle: ?driver.Stream = null;
        try check(driver.cuStreamCreate(&handle, flags));
        return .{ .handle = handle orelse return error.Unknown };
    }

    /// `cuStreamCreateWithPriority` (lower `priority` = higher hardware priority).
    pub fn createWithPriority(flags: driver.StreamFlags, priority: i32) Error!Stream {
        var handle: ?driver.Stream = null;
        try check(driver.cuStreamCreateWithPriority(&handle, flags, @intCast(priority)));
        return .{ .handle = handle orelse return error.Unknown };
    }

    /// Creates a stream at the context's highest scheduling priority (e.g. `-5`
    /// on sm_86 so real-time audio kernels preempt background LLM CTAs), falling
    /// back to a normal-priority stream if priority ranges are unsupported.
    pub fn createHighPriority(flags: driver.StreamFlags) Error!Stream {
        var least: c_int = 0;
        var greatest: c_int = 0;
        if (driver.cuCtxGetStreamPriorityRange(&least, &greatest) == .success and greatest < least) {
            return createWithPriority(flags, @intCast(greatest)) catch create(flags);
        }
        return create(flags);
    }

    /// `cuStreamDestroy`. Pending work still completes.
    pub fn destroy(self: Stream) Error!void {
        try check(driver.cuStreamDestroy_v2(self.handle));
    }

    /// Blocks until all work queued on the stream is done.
    pub fn synchronize(self: Stream) Error!void {
        try check(driver.cuStreamSynchronize(self.handle));
    }

    /// True when all queued work is done, false while some is pending.
    pub fn query(self: Stream) Error!bool {
        const result = driver.cuStreamQuery(self.handle);
        if (result == .not_ready) return false;
        try check(result);
        return true;
    }

    /// Makes all subsequent operations queued on `self` wait for `event` on the GPU.
    pub fn waitEvent(self: Stream, event: Event) Error!void {
        try check(driver.cuStreamWaitEvent(self.handle, event.handle, 0));
    }

    /// Starts capturing the work queued on this stream into a graph instead
    /// of running it. The legacy default stream cannot be captured.
    pub fn beginCapture(self: Stream, mode: driver.StreamCaptureMode) Error!void {
        try check(driver.cuStreamBeginCapture_v2(self.handle, mode));
    }

    /// Ends the capture started by `beginCapture` and returns the graph.
    pub fn endCapture(self: Stream) Error!Graph {
        var handle: ?driver.Graph = null;
        try check(driver.cuStreamEndCapture(self.handle, &handle));
        return .{ .handle = handle orelse return error.Unknown };
    }
};

/// A CUDA event.
pub const Event = struct {
    handle: driver.Event,

    /// `cuEventCreate`. Timing needs `disable_timing = false` (the default).
    pub fn create(flags: driver.EventFlags) Error!Event {
        var handle: ?driver.Event = null;
        try check(driver.cuEventCreate(&handle, flags));
        return .{ .handle = handle orelse return error.Unknown };
    }

    /// `cuEventDestroy`.
    pub fn destroy(self: Event) Error!void {
        try check(driver.cuEventDestroy_v2(self.handle));
    }

    /// Records the event at the current tail of `stream`.
    pub fn record(self: Event, stream: ?Stream) Error!void {
        try check(driver.cuEventRecord(self.handle, Stream.raw(stream)));
    }

    /// Blocks until the work before the last `record` is done.
    pub fn synchronize(self: Event) Error!void {
        try check(driver.cuEventSynchronize(self.handle));
    }

    /// True once the work before the last `record` is done.
    pub fn query(self: Event) Error!bool {
        const result = driver.cuEventQuery(self.handle);
        if (result == .not_ready) return false;
        try check(result);
        return true;
    }

    /// Milliseconds between two completed events (about 0.5 us resolution).
    pub fn elapsedMs(start: Event, end: Event) Error!f32 {
        var millis: f32 = 0;
        try check(driver.cuEventElapsedTime_v2(&millis, start.handle, end.handle));
        return millis;
    }
};

/// A CUDA graph (the template; run it through a `GraphExec`).
pub const Graph = struct {
    handle: driver.Graph,

    /// `cuGraphDestroy`.
    pub fn destroy(self: Graph) Error!void {
        try check(driver.cuGraphDestroy(self.handle));
    }

    /// Number of nodes in the graph.
    pub fn nodeCount(self: Graph) Error!usize {
        var count: usize = 0;
        try check(driver.cuGraphGetNodes(self.handle, null, &count));
        return count;
    }

    /// `cuGraphInstantiateWithFlags`. The graph may be destroyed afterwards;
    /// the executable graph does not reference it.
    pub fn instantiate(self: Graph, flags: driver.GraphInstantiateFlags) Error!GraphExec {
        var handle: ?driver.GraphExec = null;
        try check(driver.cuGraphInstantiateWithFlags(&handle, self.handle, flags));
        return .{ .handle = handle orelse return error.Unknown };
    }
};

/// An executable (instantiated) CUDA graph.
pub const GraphExec = struct {
    handle: driver.GraphExec,

    /// `cuGraphExecDestroy`.
    pub fn destroy(self: GraphExec) Error!void {
        try check(driver.cuGraphExecDestroy(self.handle));
    }

    /// Queues one run of the graph on `stream`.
    pub fn launch(self: GraphExec, stream: ?Stream) Error!void {
        try check(driver.cuGraphLaunch(self.handle, Stream.raw(stream)));
    }
};
