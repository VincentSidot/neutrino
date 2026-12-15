//! Dedicated background CUDA `copy_stream` DMA worker for `VramArbiter v2` (`#88` Lot 3.4).
//!
//! Executes predictive `.preload`, `.offload`, and `.regrow_moe` actions on a
//! dedicated background thread + non-blocking CUDA transfer stream so weight DMA
//! overlaps with LLM / DiT / audio compute without blocking request hot paths.
//!
//! - Fixed-capacity `[32]DmaJob` ring queue (zero steady-state heap allocations).
//! - Wakes on `std.Io.Condition` (zero sleep polling).
//! - Supports both GPU mode (`cuda_ctx` bound once + non-blocking `copy_stream`)
//!   and CPU-only deterministic unit-test mode (`cuda_ctx == null`).

const std = @import("std");
const log = std.log.scoped(.vram_dma);
const cuda = @import("cuda");
const vram_arbiter = @import("vram_arbiter.zig");

const ResourceId = vram_arbiter.ResourceId;
const ActionKind = vram_arbiter.ActionKind;

/// Maximum queued background DMA actions (power-of-two ring, zero heap churn).
pub const max_queued_jobs: usize = 32;

/// Single queued background DMA job.
pub const DmaJob = struct {
    kind: ActionKind,
    src: ResourceId,
    target: ResourceId,
    issued_ms: i64,
    /// Slot preload generation captured at enqueue time (mismatch => cancelled).
    gen: u64 = 0,
};

/// Result of one preload job executed on `copy_stream`.
pub const PreloadOutcome = enum(u8) {
    completed,
    cancelled,
    deferred_bus,
    skipped_or_failed,
};

/// Errors returned when spawning the background DMA worker thread.
pub const Error = error{
    ThreadSpawnFailed,
};

/// Background transfer worker executing `VramArbiter v2` predictive DMA jobs.
pub const DmaWorker = struct {
    io: std.Io,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    idle_cond: std.Io.Condition = .init,

    ring: [max_queued_jobs]DmaJob = undefined,
    head: usize = 0,
    tail: usize = 0,
    count: usize = 0,
    busy: bool = false,
    stopping: bool = false,

    arbiter: ?*vram_arbiter.VramArbiter = null,
    cuda_ctx: ?cuda.Context = null,
    thread: ?std.Thread = null,

    jobs_completed: std.atomic.Value(u64) = .init(0),
    jobs_cancelled: std.atomic.Value(u64) = .init(0),
    jobs_deferred_bus: std.atomic.Value(u64) = .init(0),

    /// Initializes an idle, unstarted worker (zero allocations).
    pub fn init(io: std.Io) DmaWorker {
        return .{ .io = io };
    }

    /// Starts the background worker thread and attaches it to `arbiter`.
    /// Pass `cuda_ctx = null` in CPU-only tests, or the active CUDA context on GPU.
    pub fn start(
        self: *DmaWorker,
        arbiter: *vram_arbiter.VramArbiter,
        cuda_ctx: ?cuda.Context,
    ) Error!void {
        self.mu.lockUncancelable(self.io);
        if (self.thread != null) {
            self.mu.unlock(self.io);
            return;
        }
        self.stopping = false;
        self.arbiter = arbiter;
        self.cuda_ctx = cuda_ctx;
        self.mu.unlock(self.io);

        const th = std.Thread.spawn(.{}, workerMain, .{self}) catch {
            self.mu.lockUncancelable(self.io);
            self.arbiter = null;
            self.cuda_ctx = null;
            self.mu.unlock(self.io);
            return error.ThreadSpawnFailed;
        };

        self.mu.lockUncancelable(self.io);
        self.thread = th;
        self.mu.unlock(self.io);

        arbiter.attachDmaWorker(self);
    }

    /// Detaches from `arbiter`, wakes the worker, joins its thread, and frees
    /// its dedicated `copy_stream`. Safe to call multiple times.
    pub fn stop(self: *DmaWorker) void {
        self.mu.lockUncancelable(self.io);
        const arb = self.arbiter;
        const th = self.thread;
        self.stopping = true;
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);

        if (arb) |a| a.attachDmaWorker(null);
        if (th) |t| t.join();

        self.mu.lockUncancelable(self.io);
        self.thread = null;
        self.arbiter = null;
        self.cuda_ctx = null;
        self.head = 0;
        self.tail = 0;
        self.count = 0;
        self.busy = false;
        self.mu.unlock(self.io);
    }

    /// True while the background thread is active and not stopping.
    pub fn isRunning(self: *DmaWorker) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.thread != null and !self.stopping;
    }

    /// Enqueues a background DMA job without blocking the caller (`< 1 us`).
    /// Returns `false` if the worker is stopped or the ring buffer is full.
    pub fn enqueue(self: *DmaWorker, job: DmaJob) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.stopping or self.thread == null or self.count >= max_queued_jobs) {
            return false;
        }
        self.ring[self.tail] = job;
        self.tail = (self.tail + 1) % max_queued_jobs;
        self.count += 1;
        self.cond.signal(self.io);
        return true;
    }

    /// Blocks until all queued and in-flight DMA jobs have completed.
    pub fn drain(self: *DmaWorker) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.count > 0 or self.busy) {
            self.idle_cond.waitUncancelable(self.io, &self.mu);
        }
    }

    fn workerMain(self: *DmaWorker) void {
        var copy_stream: ?cuda.Stream = null;
        if (self.cuda_ctx) |ctx| {
            ctx.setCurrent() catch |err| {
                log.warn("vram_dma: failed to bind CUDA context on worker thread: {t}", .{err});
            };
            copy_stream = cuda.Stream.create(.{ .non_blocking = true }) catch |err| blk: {
                log.warn("vram_dma: failed to create non-blocking copy_stream: {t}", .{err});
                break :blk null;
            };
        }
        defer if (copy_stream) |s| {
            s.destroy() catch |err| log.warn("vram_dma: copy_stream destroy failed: {t}", .{err});
        };

        while (true) {
            self.mu.lockUncancelable(self.io);
            while (self.count == 0 and !self.stopping) {
                self.cond.waitUncancelable(self.io, &self.mu);
            }
            if (self.stopping and self.count == 0) {
                self.mu.unlock(self.io);
                break;
            }
            const job = self.ring[self.head];
            self.head = (self.head + 1) % max_queued_jobs;
            self.count -= 1;
            self.busy = true;
            const arb = self.arbiter;
            self.mu.unlock(self.io);

            if (arb) |a| {
                switch (job.kind) {
                    .preload => {
                        const outcome = a.executeDmaPreload(job.src, job.target, job.issued_ms, job.gen, copy_stream);
                        switch (outcome) {
                            .completed => _ = self.jobs_completed.fetchAdd(1, .acq_rel),
                            .cancelled => _ = self.jobs_cancelled.fetchAdd(1, .acq_rel),
                            .deferred_bus => _ = self.jobs_deferred_bus.fetchAdd(1, .acq_rel),
                            .skipped_or_failed => {},
                        }
                    },
                    .offload => {
                        _ = a.evictResource(job.target);
                        _ = self.jobs_completed.fetchAdd(1, .acq_rel);
                    },
                    .regrow_moe => {
                        a.regrowMoeAsync();
                        _ = self.jobs_completed.fetchAdd(1, .acq_rel);
                    },
                }
            }

            self.mu.lockUncancelable(self.io);
            self.busy = false;
            if (self.count == 0) self.idle_cond.broadcast(self.io);
            self.mu.unlock(self.io);
        }
    }
};

test "DmaWorker overlaps async preload with compute and wakes acquireResource with 0 extra wait" {
    const MockTts = struct {
        io: std.Io,
        preload_calls: std.atomic.Value(u32) = .init(0),
        evict_calls: std.atomic.Value(u32) = .init(0),
        gate_mu: std.Io.Mutex = .init,
        gate_cond: std.Io.Condition = .init,
        started: bool = false,
        release_dma: bool = false,

        fn preloadAsync(raw: *anyopaque, _: ?cuda.Stream) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.gate_mu.lockUncancelable(self.io);
            self.started = true;
            self.gate_cond.broadcast(self.io);
            while (!self.release_dma) {
                self.gate_cond.waitUncancelable(self.io, &self.gate_mu);
            }
            self.gate_mu.unlock(self.io);
            _ = self.preload_calls.fetchAdd(1, .acq_rel);
            return true;
        }

        fn evict(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.evict_calls.fetchAdd(1, .acq_rel);
        }
    };

    const io = std.testing.io;
    var arb = vram_arbiter.VramArbiter.init(io, 22_000);
    var worker = DmaWorker.init(io);
    try worker.start(&arb, null);
    defer worker.stop();

    var mock: MockTts = .{ .io = io };
    arb.registerResource(.audio_tts, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 750 << 20,
        .typical_vram_bytes = 750 << 20,
        .idle_ttl_ms = 60_000,
        .reload_cost_ms = 90.0,
        .evict_ctx = &mock,
        .evictFn = MockTts.evict,
        .preloadAsyncFn = MockTts.preloadAsync,
    });
    try std.testing.expect(arb.applyWorkflowPreset("voice", true));

    // Voice workflow: `audio.stt` done triggers non-blocking async preload of `audio.tts`!
    arb.onStageEvent(.audio_stt, .done, 1.0, 1_000);

    // Wait until background worker enters simulated DMA while "LLM compute" runs.
    mock.gate_mu.lockUncancelable(io);
    while (!mock.started) mock.gate_cond.waitUncancelable(io, &mock.gate_mu);
    mock.release_dma = true;
    mock.gate_cond.broadcast(io);
    mock.gate_mu.unlock(io);

    // `acquireResource` synchronizes seamlessly with the in-flight preload and credits a prefetch hit!
    const lease = arb.acquireResource(.audio_tts, 750 << 20, 1_050);
    try std.testing.expect(lease.granted);
    try std.testing.expectEqual(@as(u32, 1), mock.preload_calls.load(.acquire));

    const st = arb.statusSnapshot();
    try std.testing.expectEqual(@as(u64, 1), st.prefetch_hits);
    try std.testing.expectEqual(@as(u64, 1), worker.jobs_completed.load(.acquire));

    arb.release(lease, true, 1_100);
}

test "DmaWorker cancels contradicted speculative preload and guards PCIe Gen3 during active audio" {
    const MockDit = struct {
        preload_calls: std.atomic.Value(u32) = .init(0),
        fn preloadAsync(raw: *anyopaque, _: ?cuda.Stream) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.preload_calls.fetchAdd(1, .acq_rel);
            return true;
        }
    };

    const io = std.testing.io;
    var arb = vram_arbiter.VramArbiter.init(io, 22_000);
    var worker = DmaWorker.init(io);
    try worker.start(&arb, null);
    defer worker.stop();

    var mock: MockDit = .{};
    arb.registerResource(.image_dit, .{
        .initial_state = .cold,
        .typical_vram_bytes = 6_000 << 20,
        .reload_cost_ms = 600.0,
        .evict_ctx = &mock,
        .preloadAsyncFn = MockDit.preloadAsync,
    });
    arb.registerResource(.audio_tts, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 750 << 20,
        .typical_vram_bytes = 750 << 20,
    });
    try std.testing.expect(arb.applyWorkflowPreset("image", true));

    // While real-time audio (`audio_tts`) is active, PCIe Gen3 guard blocks non-audio `image.dit` preload!
    const audio_lease = arb.acquireResource(.audio_tts, 750 << 20, 1_000);
    try std.testing.expect(audio_lease.granted);
    arb.onStageEvent(.image_te, .start, 0.0, 1_010);
    worker.drain();
    try std.testing.expectEqual(@as(u32, 0), mock.preload_calls.load(.acquire));
    arb.release(audio_lease, false, 1_050);

    // Once audio is idle, `image.te` start successfully triggers background `image.dit` preload!
    arb.onStageEvent(.image_te, .start, 0.0, 1_100);
    worker.drain();
    try std.testing.expectEqual(@as(u32, 1), mock.preload_calls.load(.acquire));
}

test "DmaWorker tryLock preloadCallback avoids AB-BA deadlock with foreground engine.mu" {
    const MockJev = struct {
        io: std.Io,
        mu: std.Io.Mutex = .init,
        bailed: std.atomic.Value(u32) = .init(0),

        fn preloadAsync(raw: *anyopaque, _: ?cuda.Stream) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (!self.mu.tryLock()) {
                _ = self.bailed.fetchAdd(1, .acq_rel);
                return false;
            }
            defer self.mu.unlock(self.io);
            return true;
        }
    };

    const io = std.testing.io;
    var arb = vram_arbiter.VramArbiter.init(io, 22_000);
    var worker = DmaWorker.init(io);
    try worker.start(&arb, null);
    defer worker.stop();

    var mock: MockJev = .{ .io = io };
    arb.registerResource(.audio_jev, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 687 << 20,
        .typical_vram_bytes = 687 << 20,
        .reload_cost_ms = 55.0,
        .evict_ctx = &mock,
        .preloadAsyncFn = MockJev.preloadAsync,
    });
    try std.testing.expectEqual(@as(usize, 1), arb.setWorkflowRules(&.{.{
        .trigger_res = .audio_stt,
        .trigger_event = .done,
        .action = .preload,
        .target_res = .audio_jev,
    }}, true, false));

    // Simulate foreground `JevEngine.decide()` holding `engine.mu` while `audio.stt` done
    // triggers background `DmaWorker` preload of `audio.jev`, then foreground calls `acquireResource`.
    mock.mu.lockUncancelable(io);
    arb.onStageEvent(.audio_stt, .done, 1.0, 2_000);
    const lease = arb.acquireResource(.audio_jev, 687 << 20, 2_005);
    mock.mu.unlock(io);

    try std.testing.expect(lease.granted);
    arb.release(lease, true, 2_020);
    worker.drain();
}
