//! Per-request lifecycle progress tracking, lock-free multi-request telemetry table,
//! adaptive slow-client `ProgressDropper`, and OpenAI SSE progress framing (`#188`).
//!
//! Tracks each in-flight request independently across:
//! `queued -> room -> load -> restore -> vision -> prefill -> decode -> save`.
//!
//! Design invariants:
//! - Zero steady-state heap allocations: fixed-capacity lock-free atomic slot table
//!   (`max_requests = 64`) with inline `detail` buffers and seqlock snapshots.
//! - Never slows down the engine: `ProgressDropper` emits immediately on stage changes,
//!   throttles within-stage ticks to ~4 Hz (`250 ms`), checks `poll(fd, POLLOUT, 0)`
//!   so a full TCP send buffer drops the progress frame instead of blocking, and backs
//!   off exponentially if a write ever exceeds its latency budget.

const std = @import("std");
const builtin = @import("builtin");
const dflash = @import("dflash");
const openai = @import("openai.zig");

const Allocator = std.mem.Allocator;

/// Maximum concurrent in-flight requests tracked in `RequestTable`.
pub const max_requests: usize = 64;

/// Maximum UTF-8 byte length stored inline in `DetailBuf` (e.g. model/resource name).
pub const max_detail_len: usize = 48;

/// Execution stage reported per request in SSE progress chunks and `GET /v1/metrics`.
pub const Stage = enum(u8) {
    none = 0,
    queued = 1,
    room = 2,
    load = 3,
    restore = 4,
    vision = 5,
    prefill = 6,
    decode = 7,
    save = 8,

    /// Canonical lowercase JSON string for this stage.
    pub fn asStr(self: Stage) []const u8 {
        return switch (self) {
            .none => "",
            .queued => "queued",
            .room => "room",
            .load => "load",
            .restore => "restore",
            .vision => "vision",
            .prefill => "prefill",
            .decode => "decode",
            .save => "save",
        };
    }

    /// Default unit for `done` / `total` counters in this stage.
    pub fn defaultUnit(self: Stage) Unit {
        return switch (self) {
            .none => .none,
            .queued => .position,
            .room => .none,
            .load => .bytes,
            .restore => .tokens,
            .vision => .images,
            .prefill => .tokens,
            .decode => .tokens,
            .save => .tokens,
        };
    }

    /// Converts a raw backing integer back to a valid `Stage`.
    pub fn fromRaw(raw: u8) Stage {
        return switch (raw) {
            @backingInt(Stage.queued) => .queued,
            @backingInt(Stage.room) => .room,
            @backingInt(Stage.load) => .load,
            @backingInt(Stage.restore) => .restore,
            @backingInt(Stage.vision) => .vision,
            @backingInt(Stage.prefill) => .prefill,
            @backingInt(Stage.decode) => .decode,
            @backingInt(Stage.save) => .save,
            else => .none,
        };
    }
};

/// Counter unit for `progress.unit`.
pub const Unit = enum(u8) {
    none = 0,
    position = 1,
    bytes = 2,
    tokens = 3,
    images = 4,
    parts = 5,

    /// Canonical lowercase JSON string for this unit.
    pub fn asStr(self: Unit) []const u8 {
        return switch (self) {
            .none => "",
            .position => "position",
            .bytes => "bytes",
            .tokens => "tokens",
            .images => "images",
            .parts => "parts",
        };
    }

    /// Converts a raw backing integer back to a valid `Unit`.
    pub fn fromRaw(raw: u8) Unit {
        return switch (raw) {
            @backingInt(Unit.position) => .position,
            @backingInt(Unit.bytes) => .bytes,
            @backingInt(Unit.tokens) => .tokens,
            @backingInt(Unit.images) => .images,
            @backingInt(Unit.parts) => .parts,
            else => .none,
        };
    }
};

/// Fixed-capacity inline UTF-8 detail string (zero heap allocations).
pub const DetailBuf = struct {
    buf: [max_detail_len]u8 = @splat(0),
    len: u8 = 0,

    /// Copies up to `max_detail_len` bytes of `s` into a `DetailBuf`, trimming on a UTF-8 boundary.
    pub fn fromSlice(s: []const u8) DetailBuf {
        var out: DetailBuf = .{};
        if (s.len == 0) return out;
        var n = @min(s.len, max_detail_len);
        while (n > 0 and !std.unicode.utf8ValidateSlice(s[0..n])) {
            n -= 1;
        }
        @memcpy(out.buf[0..n], s[0..n]);
        out.len = @intCast(n);
        return out;
    }

    /// Returns the stored detail slice.
    pub fn slice(self: *const DetailBuf) []const u8 {
        return self.buf[0..self.len];
    }
};

/// Point-in-time snapshot of one active request's progress.
pub const Snapshot = struct {
    id: u64 = 0,
    start_ms: i64 = 0,
    stage: Stage = .none,
    done: u64 = 0,
    total: u64 = 0,
    unit: Unit = .none,
    cached: u32 = 0,
    elapsed_ms: u64 = 0,
    stage_ms: u64 = 0,
    tps: f64 = 0.0,
    prefill_done: u32 = 0,
    prefill_total: u32 = 0,
    decode_tokens: u32 = 0,
    detail: DetailBuf = .{},
};

/// Callback sink receiving per-request `Snapshot` updates (e.g. SSE writer or hub channel).
pub const Sink = struct {
    ctx: *anyopaque,
    onProgressFn: *const fn (ctx: *anyopaque, snap: Snapshot) void,

    /// Forwards `snap` to the bound receiver.
    pub fn emit(self: Sink, snap: Snapshot) void {
        self.onProgressFn(self.ctx, snap);
    }
};

/// Byte-level progress callback used during model weight loading (`load` stage).
pub const ByteProgressHook = struct {
    ctx: *anyopaque,
    onBytesFn: *const fn (ctx: *anyopaque, done_bytes: u64, total_bytes: u64) void,

    /// Reports cumulative `done_bytes` out of `total_bytes`.
    pub fn report(self: ByteProgressHook, done_bytes: u64, total_bytes: u64) void {
        self.onBytesFn(self.ctx, done_bytes, total_bytes);
    }
};

/// Vision-encoder progress callback (`vision` stage: images or tiles/parts + per-layer ticks).
pub const VisionProgressHook = struct {
    ctx: *anyopaque,
    onProgressFn: *const fn (ctx: *anyopaque, done: u32, total: u32, is_parts: bool) void,

    /// Reports vision encoding progress.
    pub fn report(self: VisionProgressHook, done: u32, total: u32, is_parts: bool) void {
        self.onProgressFn(self.ctx, done, total, is_parts);
    }
};

/// Room/eviction callback invoked when `VramArbiter` or `ModelManager` frees card memory.
pub const RoomProgressHook = struct {
    ctx: *anyopaque,
    onEvictFn: *const fn (ctx: *anyopaque, detail: []const u8) void,

    /// Reports that `detail` is leaving VRAM to make room for this request.
    pub fn report(self: RoomProgressHook, detail: []const u8) void {
        self.onEvictFn(self.ctx, detail);
    }
};

/// Single lock-free seqlock slot inside `RequestTable`.
const RequestSlot = struct {
    active: std.atomic.Value(bool) = .init(false),
    seq: std.atomic.Value(u32) = .init(0),
    id: std.atomic.Value(u64) = .init(0),
    start_ms: std.atomic.Value(i64) = .init(0),
    stage: std.atomic.Value(u8) = .init(@backingInt(Stage.none)),
    unit: std.atomic.Value(u8) = .init(@backingInt(Unit.none)),
    done: std.atomic.Value(u64) = .init(0),
    total: std.atomic.Value(u64) = .init(0),
    cached: std.atomic.Value(u32) = .init(0),
    stage_start_ms: std.atomic.Value(i64) = .init(0),
    last_update_ms: std.atomic.Value(i64) = .init(0),
    prefill_done: std.atomic.Value(u32) = .init(0),
    prefill_total: std.atomic.Value(u32) = .init(0),
    decode_tokens: std.atomic.Value(u32) = .init(0),
    detail_len: std.atomic.Value(u8) = .init(0),
    detail_buf: [max_detail_len]u8 = @splat(0),

    fn readSnapshot(self: *const RequestSlot, now_ms: i64) ?Snapshot {
        if (!self.active.load(.acquire)) return null;
        var id: u64 = 0;
        var start_ms: i64 = 0;
        var raw_stage: u8 = 0;
        var raw_unit: u8 = 0;
        var done: u64 = 0;
        var total: u64 = 0;
        var cached: u32 = 0;
        var stage_start_ms: i64 = 0;
        var last_ms: i64 = 0;
        var pf_done: u32 = 0;
        var pf_total: u32 = 0;
        var dec_toks: u32 = 0;
        var detail: DetailBuf = .{};
        var is_active = false;

        for (0..8) |_| {
            const s1 = self.seq.load(.acquire);
            if ((s1 & 1) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            is_active = self.active.load(.acquire);
            if (!is_active) return null;
            id = self.id.load(.acquire);
            start_ms = self.start_ms.load(.acquire);
            raw_stage = self.stage.load(.acquire);
            raw_unit = self.unit.load(.acquire);
            done = self.done.load(.acquire);
            total = self.total.load(.acquire);
            cached = self.cached.load(.acquire);
            stage_start_ms = self.stage_start_ms.load(.acquire);
            last_ms = self.last_update_ms.load(.acquire);
            pf_done = self.prefill_done.load(.acquire);
            pf_total = self.prefill_total.load(.acquire);
            dec_toks = self.decode_tokens.load(.acquire);
            const dlen = @min(self.detail_len.load(.acquire), @as(u8, max_detail_len));
            detail.len = dlen;
            if (dlen > 0) @memcpy(detail.buf[0..dlen], self.detail_buf[0..dlen]);
            const s2 = self.seq.load(.acquire);
            if (s1 == s2) break;
        }

        const stage = Stage.fromRaw(raw_stage);
        if (stage == .none) return null;
        const unit = Unit.fromRaw(raw_unit);
        const eff_now = @max(now_ms, last_ms);
        const elapsed_i64: i64 = if (eff_now > start_ms) eff_now - start_ms else 0;
        const stage_i64: i64 = if (eff_now > stage_start_ms) eff_now - stage_start_ms else 0;
        const tps_win_i64: i64 = if (last_ms > stage_start_ms) last_ms - stage_start_ms else stage_i64;
        const tps: f64 = computeTps(stage, done, tps_win_i64);

        return .{
            .id = id,
            .start_ms = start_ms,
            .stage = stage,
            .done = done,
            .total = total,
            .unit = unit,
            .cached = cached,
            .elapsed_ms = @intCast(elapsed_i64),
            .stage_ms = @intCast(stage_i64),
            .tps = tps,
            .prefill_done = pf_done,
            .prefill_total = pf_total,
            .decode_tokens = dec_toks,
            .detail = detail,
        };
    }
};

fn computeTps(stage: Stage, done: u64, window_ms: i64) f64 {
    if (done == 0 or window_ms <= 0) return 0.0;
    return switch (stage) {
        .prefill, .decode => @as(f64, @floatFromInt(done)) * 1000.0 / @as(f64, @floatFromInt(window_ms)),
        .none, .queued, .room, .load, .restore, .vision, .save => 0.0,
    };
}

/// Fixed-capacity lock-free table of active in-flight requests embedded in `MetricsStore`.
pub const RequestTable = struct {
    slots: [max_requests]RequestSlot = @splat(.{}),
    next_fallback_id: std.atomic.Value(u64) = .init(1),

    /// Acquires a free slot for `req_id` stamped with `now_ms`. Returns `null` if all 64 slots are full.
    pub fn register(self: *RequestTable, req_id: u64, now_ms: i64) ?u32 {
        const eff_id = if (req_id != 0) req_id else self.next_fallback_id.fetchAdd(1, .monotonic);
        for (&self.slots, 0..) |*slot, i| {
            if (slot.active.cmpxchgStrong(false, true, .acq_rel, .monotonic) == null) {
                _ = slot.seq.fetchAdd(1, .acq_rel);
                slot.id.store(eff_id, .monotonic);
                slot.start_ms.store(now_ms, .monotonic);
                slot.stage.store(@backingInt(Stage.none), .monotonic);
                slot.unit.store(@backingInt(Unit.none), .monotonic);
                slot.done.store(0, .monotonic);
                slot.total.store(0, .monotonic);
                slot.cached.store(0, .monotonic);
                slot.stage_start_ms.store(now_ms, .monotonic);
                slot.last_update_ms.store(now_ms, .monotonic);
                slot.prefill_done.store(0, .monotonic);
                slot.prefill_total.store(0, .monotonic);
                slot.decode_tokens.store(0, .monotonic);
                slot.detail_len.store(0, .monotonic);
                _ = slot.seq.fetchAdd(1, .release);
                return @intCast(i);
            }
        }
        return null;
    }

    /// Releases a previously registered slot.
    pub fn unregister(self: *RequestTable, slot_idx: u32) void {
        if (slot_idx >= max_requests) return;
        const slot = &self.slots[slot_idx];
        _ = slot.seq.fetchAdd(1, .acq_rel);
        slot.stage.store(@backingInt(Stage.none), .monotonic);
        slot.active.store(false, .monotonic);
        _ = slot.seq.fetchAdd(1, .release);
    }

    /// Updates a registered request slot and returns its fresh consistent `Snapshot`.
    pub fn update(
        self: *RequestTable,
        slot_idx: u32,
        stage: Stage,
        done: u64,
        total: u64,
        unit_opt: ?Unit,
        cached_opt: ?u32,
        detail_opt: ?[]const u8,
        now_ms: i64,
    ) Snapshot {
        const slot = &self.slots[slot_idx];
        const unit = unit_opt orelse stage.defaultUnit();
        _ = slot.seq.fetchAdd(1, .acq_rel);
        const prev_stage = Stage.fromRaw(slot.stage.load(.monotonic));
        const stage_changed = (prev_stage != stage);
        if (stage_changed) {
            slot.stage.store(@backingInt(stage), .monotonic);
            slot.stage_start_ms.store(now_ms, .monotonic);
            if (stage == .decode) {
                const pt = slot.prefill_total.load(.monotonic);
                if (pt > 0) slot.prefill_done.store(pt, .monotonic);
            }
        }
        slot.unit.store(@backingInt(unit), .monotonic);
        slot.done.store(done, .monotonic);
        slot.total.store(total, .monotonic);
        if (cached_opt) |c| slot.cached.store(c, .monotonic);
        slot.last_update_ms.store(now_ms, .monotonic);

        switch (stage) {
            .prefill => {
                slot.prefill_done.store(@intCast(@min(done, std.math.maxInt(u32))), .monotonic);
                slot.prefill_total.store(@intCast(@min(total, std.math.maxInt(u32))), .monotonic);
            },
            .decode => {
                slot.decode_tokens.store(@intCast(@min(done, std.math.maxInt(u32))), .monotonic);
            },
            .none, .queued, .room, .load, .restore, .vision, .save => {},
        }

        if (detail_opt) |d| {
            const db = DetailBuf.fromSlice(d);
            if (db.len > 0) @memcpy(slot.detail_buf[0..db.len], db.buf[0..db.len]);
            slot.detail_len.store(db.len, .monotonic);
        } else if (stage_changed) {
            slot.detail_len.store(0, .monotonic);
        }

        const id = slot.id.load(.monotonic);
        const start_ms = slot.start_ms.load(.monotonic);
        const stage_start_ms = slot.stage_start_ms.load(.monotonic);
        const cached = slot.cached.load(.monotonic);
        const pf_done = slot.prefill_done.load(.monotonic);
        const pf_total = slot.prefill_total.load(.monotonic);
        const dec_toks = slot.decode_tokens.load(.monotonic);
        const dlen = slot.detail_len.load(.monotonic);
        var detail: DetailBuf = .{ .len = dlen };
        if (dlen > 0) @memcpy(detail.buf[0..dlen], slot.detail_buf[0..dlen]);
        _ = slot.seq.fetchAdd(1, .release);

        const elapsed_i64: i64 = if (now_ms > start_ms) now_ms - start_ms else 0;
        const stage_i64: i64 = if (now_ms > stage_start_ms) now_ms - stage_start_ms else 0;
        return .{
            .id = id,
            .start_ms = start_ms,
            .stage = stage,
            .done = done,
            .total = total,
            .unit = unit,
            .cached = cached,
            .elapsed_ms = @intCast(elapsed_i64),
            .stage_ms = @intCast(stage_i64),
            .tps = computeTps(stage, done, stage_i64),
            .prefill_done = pf_done,
            .prefill_total = pf_total,
            .decode_tokens = dec_toks,
            .detail = detail,
        };
    }

    /// Snapshots all active requests with a reported stage, sorted oldest-first by `(start_ms, id)`.
    pub fn snapshotAll(self: *const RequestTable, out: *[max_requests]Snapshot, now_ms: i64) usize {
        var count: usize = 0;
        for (&self.slots) |*slot| {
            if (slot.readSnapshot(now_ms)) |snap| {
                out[count] = snap;
                count += 1;
            }
        }
        std.sort.insertion(Snapshot, out[0..count], {}, struct {
            fn lessThan(_: void, a: Snapshot, b: Snapshot) bool {
                if (a.start_ms != b.start_ms) return a.start_ms < b.start_ms;
                return a.id < b.id;
            }
        }.lessThan);
        return count;
    }
};

/// Adaptive slow-client progress gate matching `FrameDropper` (`#171`, `#188`):
/// - Emits immediately on stage change (when the socket is writable).
/// - Throttles within-stage updates to `interval_ms` (default `250 ms` ~= 4 Hz).
/// - Uses a non-blocking `poll(fd, POLLOUT, 0)` probe when `socket_fd >= 0` so a
///   stalled reader drops progress chunks instead of stalling the engine.
/// - Applies exponential backoff if a write ever exceeds `budget_ms`.
pub const ProgressDropper = struct {
    interval_ms: u64 = 250,
    budget_ms: u64 = 25,
    max_backoff_ms: u64 = 4_000,
    last_stage: Stage = .none,
    last_emit_ms: i64 = 0,
    cooldown_until_ms: i64 = 0,
    backoff_ms: u64 = 0,
    emitted_count: u64 = 0,
    dropped_count: u64 = 0,

    /// Returns `true` if a progress event for `stage` at `now_ms` should be written now.
    pub fn shouldEmit(self: *ProgressDropper, stage: Stage, now_ms: i64, socket_fd: ?std.posix.fd_t) bool {
        if (stage == .none) return false;
        if (socket_fd) |fd| {
            if (!isFdWritableNow(fd)) {
                self.bumpBackoff(now_ms);
                self.dropped_count += 1;
                return false;
            }
        }
        const stage_changed = (stage != self.last_stage);
        if (stage_changed) return true;
        if (now_ms < self.cooldown_until_ms) {
            self.dropped_count += 1;
            return false;
        }
        if (self.last_emit_ms > 0 and now_ms >= self.last_emit_ms) {
            const dt: u64 = @intCast(now_ms - self.last_emit_ms);
            if (dt < self.interval_ms) return false;
        }
        return true;
    }

    /// Records a completed progress write and updates adaptive slow-client backoff.
    pub fn recordEmit(self: *ProgressDropper, stage: Stage, now_ms: i64, write_ms: u64) void {
        self.last_stage = stage;
        self.last_emit_ms = now_ms;
        self.emitted_count += 1;
        if (write_ms > self.budget_ms) {
            self.bumpBackoff(now_ms);
        } else if (write_ms * 2 <= self.budget_ms) {
            self.backoff_ms = 0;
            self.cooldown_until_ms = 0;
        }
    }

    fn bumpBackoff(self: *ProgressDropper, now_ms: i64) void {
        const next: u64 = if (self.backoff_ms == 0) 500 else @min(self.backoff_ms * 2, self.max_backoff_ms);
        self.backoff_ms = next;
        self.cooldown_until_ms = now_ms + @as(i64, @intCast(next));
    }
};

/// Non-blocking 0-ms `poll(fd, POLLOUT)` check: returns `false` if the kernel send buffer is full.
pub fn isFdWritableNow(fd: std.posix.fd_t) bool {
    if (comptime builtin.os.tag != .linux) return true;
    if (fd < 0) return true;
    var fds = [_]std.posix.pollfd{.{
        .fd = fd,
        .events = std.posix.POLL.OUT,
        .revents = 0,
    }};
    const rc = std.os.linux.poll(&fds, 1, 0);
    const signed: isize = @bitCast(rc);
    if (signed <= 0) return false;
    return (fds[0].revents & std.posix.POLL.OUT) != 0 and
        (fds[0].revents & (std.posix.POLL.ERR | std.posix.POLL.HUP | std.posix.POLL.NVAL)) == 0;
}

/// Per-request progress handle wired into `RequestTable` and an optional stream `Sink`.
pub const RequestProgress = struct {
    table: ?*RequestTable = null,
    slot_idx: ?u32 = null,
    io: std.Io,
    req_id: u64,
    start_ms: i64,
    stage: Stage = .none,
    stage_start_ms: i64 = 0,
    cached: u32 = 0,
    prefill_total: u32 = 0,
    sink: ?Sink = null,
    /// Optional mutex serializing concurrent sink notifications (e.g. shared model load).
    sink_mu: std.Io.Mutex = .init,

    /// Registers a request in `table` (if non-null) and returns an initialized handle.
    pub fn init(table: ?*RequestTable, io: std.Io, req_id: u64, sink: ?Sink) RequestProgress {
        const t0 = nowMs(io);
        const slot = if (table) |t| t.register(req_id, t0) else null;
        return .{
            .table = table,
            .slot_idx = slot,
            .io = io,
            .req_id = req_id,
            .start_ms = t0,
            .stage_start_ms = t0,
            .sink = sink,
        };
    }

    /// Unregisters the slot from `RequestTable`.
    pub fn deinit(self: *RequestProgress) void {
        if (self.table) |t| {
            if (self.slot_idx) |idx| {
                t.unregister(idx);
                self.slot_idx = null;
            }
        }
    }

    /// Replaces or clears the stream sink (e.g. once SSE writer is opened).
    pub fn setSink(self: *RequestProgress, sink: ?Sink) void {
        self.sink_mu.lockUncancelable(self.io);
        defer self.sink_mu.unlock(self.io);
        self.sink = sink;
    }

    /// Reports a stage update, updating the lock-free metrics table and forwarding to `sink`.
    pub fn report(
        self: *RequestProgress,
        stage: Stage,
        done: u64,
        total: u64,
        unit_opt: ?Unit,
        cached_opt: ?u32,
        detail_opt: ?[]const u8,
    ) void {
        const now = nowMs(self.io);
        self.reportAt(stage, done, total, unit_opt, cached_opt, detail_opt, now);
    }

    /// Reports a stage update stamped at explicit `now_ms` (useful in deterministic tests).
    pub fn reportAt(
        self: *RequestProgress,
        stage: Stage,
        done: u64,
        total: u64,
        unit_opt: ?Unit,
        cached_opt: ?u32,
        detail_opt: ?[]const u8,
        now_ms: i64,
    ) void {
        if (cached_opt) |c| self.cached = c;
        if (stage == .prefill) self.prefill_total = @intCast(@min(total, std.math.maxInt(u32)));
        const snap: Snapshot = if (self.table != null and self.slot_idx != null)
            self.table.?.update(self.slot_idx.?, stage, done, total, unit_opt, cached_opt, detail_opt, now_ms)
        else blk: {
            if (self.stage != stage) {
                self.stage = stage;
                self.stage_start_ms = now_ms;
            }
            const elapsed_i64: i64 = if (now_ms > self.start_ms) now_ms - self.start_ms else 0;
            const stage_i64: i64 = if (now_ms > self.stage_start_ms) now_ms - self.stage_start_ms else 0;
            break :blk .{
                .id = self.req_id,
                .start_ms = self.start_ms,
                .stage = stage,
                .done = done,
                .total = total,
                .unit = unit_opt orelse stage.defaultUnit(),
                .cached = self.cached,
                .elapsed_ms = @intCast(elapsed_i64),
                .stage_ms = @intCast(stage_i64),
                .tps = computeTps(stage, done, stage_i64),
                .detail = if (detail_opt) |d| DetailBuf.fromSlice(d) else .{},
            };
        };

        self.sink_mu.lockUncancelable(self.io);
        const maybe_sink = self.sink;
        self.sink_mu.unlock(self.io);
        if (maybe_sink) |s| s.emit(snap);
    }

    /// Convenience: enters/updates `queued` (`position` in line out of `queue_len`).
    pub fn queued(self: *RequestProgress, pos: u32, total_queued: u32) void {
        self.report(.queued, pos, total_queued, .position, null, null);
    }

    /// Convenience: enters `room` waiting for card memory (with optional `detail` of what leaves).
    pub fn room(self: *RequestProgress, detail: ?[]const u8) void {
        self.report(.room, 0, 0, .none, null, detail);
    }

    /// Convenience: enters/updates `load` in bytes.
    pub fn loadBytes(self: *RequestProgress, done_bytes: u64, total_bytes: u64) void {
        self.report(.load, done_bytes, total_bytes, .bytes, null, null);
    }

    /// Convenience: enters/updates `restore` in tokens.
    pub fn restoreTokens(self: *RequestProgress, done_tokens: u32, total_tokens: u32) void {
        self.report(.restore, done_tokens, total_tokens, .tokens, done_tokens, null);
    }

    /// Convenience: enters/updates `vision` in images or parts.
    pub fn visionStep(self: *RequestProgress, done: u32, total: u32, is_parts: bool) void {
        self.report(.vision, done, total, if (is_parts) .parts else .images, null, null);
    }

    /// Convenience: enters/updates `prefill` (new tokens processed out of `total_new`, plus `cached`).
    pub fn prefillTokens(self: *RequestProgress, done_new: u32, total_new: u32, cached: u32) void {
        self.report(.prefill, done_new, total_new, .tokens, cached, null);
    }

    /// Convenience: enters/updates `decode` (`total = 0` per `#188` decision).
    pub fn decodeTokens(self: *RequestProgress, generated: u32) void {
        self.report(.decode, generated, 0, .tokens, null, null);
    }

    /// Convenience: enters/updates `save` after the last token when persisting cache delays completion.
    pub fn saveTokens(self: *RequestProgress, done_tokens: u32, total_tokens: u32) void {
        self.report(.save, done_tokens, total_tokens, .tokens, null, null);
    }

    /// Returns a `dflash.serve_hooks.ProgressHook` forwarding prefill/decode/restore/save events into `self`.
    pub fn asDflashHook(self: *RequestProgress) dflash.serve_hooks.ProgressHook {
        return .{
            .ctx = self,
            .onPrefillStartFn = onPrefillStartTrampoline,
            .onPrefillChunkFn = onPrefillChunkTrampoline,
            .onDecodeStartFn = onDecodeStartTrampoline,
            .onDecodeTokenFn = onDecodeTokenTrampoline,
            .onRestoreFn = onRestoreTrampoline,
            .onSaveFn = onSaveTrampoline,
        };
    }

    /// Returns a `ByteProgressHook` forwarding weight-loading byte progress into `self`.
    pub fn asByteHook(self: *RequestProgress) ByteProgressHook {
        return .{ .ctx = self, .onBytesFn = onBytesTrampoline };
    }

    /// Returns a `VisionProgressHook` forwarding image/part progress into `self`.
    pub fn asVisionHook(self: *RequestProgress) VisionProgressHook {
        return .{ .ctx = self, .onProgressFn = onVisionTrampoline };
    }

    /// Returns a `RoomProgressHook` forwarding VRAM eviction details into `self`.
    pub fn asRoomHook(self: *RequestProgress) RoomProgressHook {
        return .{ .ctx = self, .onEvictFn = onRoomTrampoline };
    }

    fn onPrefillStartTrampoline(raw: *anyopaque, total_new: u32, cached: u32) void {
        const self: *RequestProgress = @ptrCast(@alignCast(raw));
        self.prefillTokens(0, total_new, cached);
    }

    fn onPrefillChunkTrampoline(raw: *anyopaque, done: u32, total: u32) void {
        const self: *RequestProgress = @ptrCast(@alignCast(raw));
        const eff_total = if (total > 0) total else self.prefill_total;
        self.prefillTokens(done, eff_total, self.cached);
    }

    fn onDecodeStartTrampoline(raw: *anyopaque) void {
        const self: *RequestProgress = @ptrCast(@alignCast(raw));
        self.decodeTokens(0);
    }

    fn onDecodeTokenTrampoline(raw: *anyopaque, generated: u32) void {
        const self: *RequestProgress = @ptrCast(@alignCast(raw));
        self.decodeTokens(generated);
    }

    fn onRestoreTrampoline(raw: *anyopaque, done: u32, total: u32) void {
        const self: *RequestProgress = @ptrCast(@alignCast(raw));
        self.restoreTokens(done, total);
    }

    fn onSaveTrampoline(raw: *anyopaque, done: u32, total: u32) void {
        const self: *RequestProgress = @ptrCast(@alignCast(raw));
        self.saveTokens(done, total);
    }

    fn onBytesTrampoline(raw: *anyopaque, done_bytes: u64, total_bytes: u64) void {
        const self: *RequestProgress = @ptrCast(@alignCast(raw));
        self.loadBytes(done_bytes, total_bytes);
    }

    fn onVisionTrampoline(raw: *anyopaque, done: u32, total: u32, is_parts: bool) void {
        const self: *RequestProgress = @ptrCast(@alignCast(raw));
        self.visionStep(done, total, is_parts);
    }

    fn onRoomTrampoline(raw: *anyopaque, detail: []const u8) void {
        const self: *RequestProgress = @ptrCast(@alignCast(raw));
        self.room(if (detail.len > 0) detail else null);
    }
};

/// Appends the inner `"progress"` JSON object:
/// `{"stage":"...","done":...,"total":...,"unit":"...","cached":...,"elapsed_ms":...,"stage_ms":...,"tps":...}`
/// plus optional `"detail":"..."` when non-empty.
pub fn appendProgressObjectJson(gpa: Allocator, out: *std.ArrayList(u8), snap: Snapshot) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"stage\":\"{s}\",\"done\":{d},\"total\":{d},\"unit\":\"{s}\",\"cached\":{d},\"elapsed_ms\":{d},\"stage_ms\":{d},\"tps\":",
        .{
            snap.stage.asStr(),
            snap.done,
            snap.total,
            snap.unit.asStr(),
            snap.cached,
            snap.elapsed_ms,
            snap.stage_ms,
        },
    );
    if (snap.tps <= 0.0 or !std.math.isFinite(snap.tps)) {
        try out.append(gpa, '0');
    } else {
        try out.print(gpa, "{d:.2}", .{snap.tps});
    }
    const detail = snap.detail.slice();
    if (detail.len > 0) {
        try out.appendSlice(gpa, ",\"detail\":");
        try openai.appendJsonString(gpa, out, detail);
    }
    try out.append(gpa, '}');
}

/// Formats one SSE `data: {...}\n\n` progress chunk for `/v1/chat/completions` (`choices: []`).
pub fn formatChatProgressSseChunk(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    model: []const u8,
    req_id: u64,
    created: i64,
    snap: Snapshot,
) Allocator.Error!void {
    try out.print(
        gpa,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":",
        .{ req_id, created },
    );
    try openai.appendJsonString(gpa, out, model);
    try out.appendSlice(gpa, ",\"choices\":[],\"progress\":");
    try appendProgressObjectJson(gpa, out, snap);
    try out.appendSlice(gpa, "}\n\n");
}

/// Formats one SSE `data: {...}\n\n` progress chunk for `/v1/completions` (`choices: []`).
pub fn formatCompletionProgressSseChunk(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    model: []const u8,
    req_id: u64,
    created: i64,
    snap: Snapshot,
) Allocator.Error!void {
    try out.print(
        gpa,
        "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":",
        .{ req_id, created },
    );
    try openai.appendJsonString(gpa, out, model);
    try out.appendSlice(gpa, ",\"choices\":[],\"progress\":");
    try appendProgressObjectJson(gpa, out, snap);
    try out.appendSlice(gpa, "}\n\n");
}

/// Appends one active-request entry for `GET /v1/metrics` `"requests"` array.
pub fn appendMetricsRequestJson(gpa: Allocator, out: *std.ArrayList(u8), snap: Snapshot) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"id\":{d},\"stage\":\"{s}\",\"done\":{d},\"total\":{d},\"cached\":{d},\"tps\":",
        .{ snap.id, snap.stage.asStr(), snap.done, snap.total, snap.cached },
    );
    if (snap.tps <= 0.0 or !std.math.isFinite(snap.tps)) {
        try out.append(gpa, '0');
    } else {
        try out.print(gpa, "{d:.2}", .{snap.tps});
    }
    try out.print(gpa, ",\"elapsed_ms\":{d}", .{snap.elapsed_ms});
    const detail = snap.detail.slice();
    if (detail.len > 0) {
        try out.appendSlice(gpa, ",\"detail\":");
        try openai.appendJsonString(gpa, out, detail);
    }
    try out.append(gpa, '}');
}

/// Returns current monotonic timestamp in milliseconds (for elapsed/stage timing and dropper).
pub fn nowMs(io: std.Io) i64 {
    const ts = std.Io.Clock.awake.now(io);
    return @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_ms));
}

// =============================================================================
// Unit tests
// =============================================================================

test "RequestTable tracks multiple concurrent requests independently and sorts oldest-first" {
    var table: RequestTable = .{};
    const s2 = table.register(200, 1_500).?;
    const s1 = table.register(100, 1_000).?;
    defer table.unregister(s1);
    defer table.unregister(s2);

    _ = table.update(s1, .vision, 1, 2, .images, null, null, 1_250);
    _ = table.update(s2, .prefill, 512, 1024, .tokens, 256, null, 1_750);

    var snaps: [max_requests]Snapshot = undefined;
    const n = table.snapshotAll(&snaps, 2_000);
    try std.testing.expectEqual(@as(usize, 2), n);
    // Oldest request (100) comes first.
    try std.testing.expectEqual(@as(u64, 100), snaps[0].id);
    try std.testing.expectEqual(Stage.vision, snaps[0].stage);
    try std.testing.expectEqual(@as(u64, 1), snaps[0].done);
    try std.testing.expectEqual(@as(u64, 2), snaps[0].total);
    try std.testing.expectEqual(@as(u64, 1_000), snaps[0].elapsed_ms);

    try std.testing.expectEqual(@as(u64, 200), snaps[1].id);
    try std.testing.expectEqual(Stage.prefill, snaps[1].stage);
    try std.testing.expectEqual(@as(u64, 512), snaps[1].done);
    try std.testing.expectEqual(@as(u64, 1024), snaps[1].total);
    try std.testing.expectEqual(@as(u32, 256), snaps[1].cached);
    try std.testing.expect(snaps[1].tps > 2000.0);
}

test "ProgressDropper emits immediately on stage change, throttles within stage, and backs off slow writes" {
    var d: ProgressDropper = .{ .interval_ms = 250, .budget_ms = 25 };

    // First stage emits immediately.
    try std.testing.expect(d.shouldEmit(.vision, 1_000, null));
    d.recordEmit(.vision, 1_000, 1);

    // Same stage < 250 ms is throttled.
    try std.testing.expect(!d.shouldEmit(.vision, 1_100, null));
    try std.testing.expect(!d.shouldEmit(.vision, 1_249, null));
    try std.testing.expect(d.shouldEmit(.vision, 1_250, null));
    d.recordEmit(.vision, 1_250, 2);

    // Stage change emits immediately even 10 ms later.
    try std.testing.expect(d.shouldEmit(.prefill, 1_260, null));
    d.recordEmit(.prefill, 1_260, 60); // Slow write (> 25 ms budget) triggers 500 ms backoff!

    // During cooldown, within-stage updates are dropped.
    try std.testing.expect(!d.shouldEmit(.prefill, 1_550, null));
    try std.testing.expectEqual(@as(u64, 1), d.dropped_count);
    // After cooldown expires, writes resume and fast write clears backoff.
    try std.testing.expect(d.shouldEmit(.prefill, 1_760, null));
    d.recordEmit(.prefill, 1_760, 1);
    try std.testing.expectEqual(@as(u64, 0), d.backoff_ms);
}

test "formatChatProgressSseChunk produces valid OpenAI chunk with empty choices and progress payload" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    try formatChatProgressSseChunk(gpa, &out, "qwen4-35b-a3b", 42, 1700000100, .{
        .id = 42,
        .stage = .vision,
        .done = 1,
        .total = 2,
        .unit = .images,
        .cached = 0,
        .elapsed_ms = 840,
        .stage_ms = 610,
        .tps = 0.0,
    });
    try std.testing.expect(std.mem.startsWith(u8, out.items, "data: {"));
    try std.testing.expect(std.mem.endsWith(u8, out.items, "\n\n"));
    const json_slice = out.items["data: ".len .. out.items.len - 2];
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_slice, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqual(@as(usize, 0), obj.get("choices").?.array.items.len);
    const prog = obj.get("progress").?.object;
    try std.testing.expectEqualStrings("vision", prog.get("stage").?.string);
    try std.testing.expectEqual(@as(i64, 1), prog.get("done").?.integer);
    try std.testing.expectEqual(@as(i64, 2), prog.get("total").?.integer);
    try std.testing.expectEqualStrings("images", prog.get("unit").?.string);
    try std.testing.expectEqual(@as(i64, 0), prog.get("cached").?.integer);
    try std.testing.expectEqual(@as(i64, 840), prog.get("elapsed_ms").?.integer);
    try std.testing.expectEqual(@as(i64, 610), prog.get("stage_ms").?.integer);
    try std.testing.expectEqual(@as(i64, 0), prog.get("tps").?.integer);
    try std.testing.expect(prog.get("detail") == null);

    // Room stage includes `detail` when non-empty.
    out.clearRetainingCapacity();
    try formatCompletionProgressSseChunk(gpa, &out, "nemochonk-nano-95b-a7b", 7, 1700000101, .{
        .id = 7,
        .stage = .room,
        .done = 0,
        .total = 0,
        .unit = .none,
        .elapsed_ms = 120,
        .stage_ms = 40,
        .detail = DetailBuf.fromSlice("qwen4-35b-a3b"),
    });
    const json2 = out.items["data: ".len .. out.items.len - 2];
    var p2 = try std.json.parseFromSlice(std.json.Value, gpa, json2, .{});
    defer p2.deinit();
    try std.testing.expectEqualStrings("qwen4-35b-a3b", p2.value.object.get("progress").?.object.get("detail").?.string);
}
