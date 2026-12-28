//! Fixed-size VRAM transition event ring, full `/v1/vram/status` JSON formatter,
//! and `GET /v1/vram/events?after=<seq>` SSE endpoint (`#174`).
//!
//! Zero steady-state heap allocations on event recording: `EventRing` is a
//! fixed 256-slot circular buffer embedded directly inside `VramArbiter`.

const std = @import("std");
const vram_predictor = @import("vram_predictor.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const openai = @import("openai.zig");
const transport = @import("http_transport.zig");
const llm_backend = @import("llm_backend.zig");

const Allocator = std.mem.Allocator;
const ResourceId = vram_predictor.ResourceId;
const LlmBackend = llm_backend.LlmBackend;

/// Number of transition events retained in the fixed circular buffer.
pub const ring_capacity: usize = 256;

/// Cause of a VRAM / pinned-RAM residency transition (`#174`).
pub const EventCause = enum(u8) {
    request,
    preload,
    idle_ttl,
    pressure,
    policy,
    swap,
    unload,

    /// Canonical lowercase wire string.
    pub fn asStr(self: EventCause) []const u8 {
        return @tagName(self);
    }
};

/// Single resource residency transition stored in `EventRing` (`#174`).
pub const VramEvent = struct {
    seq: u64 = 0,
    ts_ms: i64 = 0,
    resource: ResourceId = .llm_moe,
    from: vram_arbiter.Residency = .cold,
    to: vram_arbiter.Residency = .cold,
    vram_mib: u64 = 0,
    pinned_mib: u64 = 0,
    cause: EventCause = .request,
};

/// Result of reading buffered transition events after a sequence number.
pub const EventReadResult = struct {
    /// Number of events written into the caller's slice.
    count: usize = 0,
    /// Lowest sequence number still present in the ring (`0` if empty).
    oldest_seq: u64 = 0,
    /// Highest sequence number written into the ring (`0` if empty).
    latest_seq: u64 = 0,
    /// True when `after_seq` fell behind `oldest_seq - 1` (ring overflowed).
    overflow: bool = false,
};

/// Fixed-size lock-external circular buffer of `VramEvent` (zero heap allocations).
pub const EventRing = struct {
    entries: [ring_capacity]VramEvent = @splat(.{}),
    next_seq: u64 = 1,

    /// Appends one transition event, assigning the next monotonic sequence number.
    pub fn push(self: *EventRing, ev: VramEvent) u64 {
        const seq = self.next_seq;
        var stored = ev;
        stored.seq = seq;
        self.entries[@intCast((seq - 1) % ring_capacity)] = stored;
        self.next_seq = seq + 1;
        return seq;
    }

    /// Highest sequence number currently in the ring (`0` when empty).
    pub fn latestSeq(self: *const EventRing) u64 {
        return self.next_seq - 1;
    }

    /// Oldest sequence number still retained in the ring (`0` when empty).
    pub fn oldestSeq(self: *const EventRing) u64 {
        const latest = self.latestSeq();
        if (latest == 0) return 0;
        if (latest <= ring_capacity) return 1;
        return latest - ring_capacity + 1;
    }

    /// Copies events with `seq > after_seq` in ascending order into `out`.
    pub fn readAfter(self: *const EventRing, after_seq: u64, out: []VramEvent) EventReadResult {
        const latest = self.latestSeq();
        const oldest = self.oldestSeq();
        if (latest == 0 or after_seq >= latest) {
            return .{
                .count = 0,
                .oldest_seq = oldest,
                .latest_seq = latest,
                .overflow = false,
            };
        }
        const overflow = after_seq > 0 and (after_seq + 1) < oldest;
        const start_seq: u64 = if (after_seq + 1 < oldest) oldest else after_seq + 1;
        var n: usize = 0;
        var s = start_seq;
        while (s <= latest and n < out.len) : (s += 1) {
            out[n] = self.entries[@intCast((s - 1) % ring_capacity)];
            n += 1;
        }
        return .{
            .count = n,
            .oldest_seq = oldest,
            .latest_seq = latest,
            .overflow = overflow,
        };
    }
};

/// Parses optional `after=<u64>` from a URL query string (`"after=42&..."` -> `42`).
pub fn parseAfterSeq(query: []const u8) u64 {
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |part| {
        if (std.mem.startsWith(u8, part, "after=")) {
            const val = part["after=".len..];
            return std.fmt.parseInt(u64, val, 10) catch 0;
        }
    }
    return 0;
}

/// Appends one `VramEvent` as compact JSON (no trailing newline).
pub fn appendEventJson(gpa: Allocator, out: *std.ArrayList(u8), ev: VramEvent) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"seq\":{d},\"ts_ms\":{d},\"resource\":\"{s}\",\"from\":\"{s}\",\"to\":\"{s}\"," ++
            "\"vram_mib\":{d},\"pinned_mib\":{d},\"cause\":\"{s}\"}}",
        .{
            ev.seq,
            ev.ts_ms,
            ev.resource.asStr(),
            ev.from.asStr(),
            ev.to.asStr(),
            ev.vram_mib,
            ev.pinned_mib,
            ev.cause.asStr(),
        },
    );
}

/// Formats a `VramArbiter v2` `StatusSnapshot` as JSON for `GET /v1/vram/status` and SSE (`#88`, `#174`).
pub fn renderVramStatusJson(gpa: Allocator, st: vram_arbiter.StatusSnapshot) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try appendVramStatusJson(gpa, &out, st);
    try out.append(gpa, '\n');
    return out.toOwnedSlice(gpa);
}

/// Appends the full `StatusSnapshot` JSON object without trailing newline.
pub fn appendVramStatusJson(gpa: Allocator, out: *std.ArrayList(u8), st: vram_arbiter.StatusSnapshot) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"card_used_mib\":{d},\"card_total_mib\":{d},\"other_vram_mib\":{d}," ++
            "\"ram_used_mib\":{d},\"ram_total_mib\":{d}," ++
            "\"vram_ceiling_mib\":{d},\"hard_ceiling_mib\":{d}," ++
            "\"auto_vram\":{},\"active_model\":",
        .{
            st.card_used_mib,
            st.card_total_mib,
            st.other_vram_mib,
            st.ram_used_mib,
            st.ram_total_mib,
            st.vram_ceiling_mib,
            st.hard_ceiling_mib,
            st.auto_vram_enabled,
        },
    );
    if (st.activeModel()) |am| {
        try openai.appendJsonString(gpa, out, am);
    } else {
        try out.appendSlice(gpa, "null");
    }
    try out.appendSlice(gpa, ",\"loading_model\":");
    if (st.loadingModel()) |lm| {
        try openai.appendJsonString(gpa, out, lm);
    } else {
        try out.appendSlice(gpa, "null");
    }
    try out.print(
        gpa,
        ",\"moe_vram_mib\":{d},\"moe_max_mib\":{d},\"moe_min_mib\":{d},\"moe_hit_rate\":{d:.4}," ++
            "\"kv_hot_mib\":{d},\"kv_hot_min_mib\":{d},\"total_aux_vram_mib\":{d},\"total_pinned_mib\":{d}," ++
            "\"max_pinned_mib\":{d},\"prefetch_hits\":{d},\"prefetch_wasted\":{d},\"workflow_rules\":{d},\"resources\":[",
        .{
            st.moe_vram_mib,
            st.moe_max_mib,
            st.moe_min_mib,
            st.moe_hit_rate,
            st.kv_hot_mib,
            st.kv_hot_min_mib,
            st.total_aux_vram_mib,
            st.total_pinned_mib,
            st.max_pinned_mib,
            st.prefetch_hits,
            st.prefetch_wasted,
            st.workflow_rules,
        },
    );
    for (st.resources, 0..) |r, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try out.print(
            gpa,
            "{{\"id\":\"{s}\",\"registered\":{},\"state\":\"{s}\",\"mode\":\"{s}\"," ++
                "\"vram_mib\":{d},\"pinned_mib\":{d},\"idle_ttl_ms\":{d},\"last_used_ms_ago\":",
            .{
                r.id.asStr(),
                r.registered,
                r.state.asStr(),
                r.mode.asStr(),
                r.vram_bytes >> 20,
                r.pinned_bytes >> 20,
                r.idle_ttl_ms,
            },
        );
        if (r.last_used_ms_ago) |ago| {
            try out.print(gpa, "{d}", .{ago});
        } else {
            try out.appendSlice(gpa, "null");
        }
        try out.appendSlice(gpa, ",\"expires_in_ms\":");
        if (r.expires_in_ms) |exp| {
            try out.print(gpa, "{d}", .{exp});
        } else {
            try out.appendSlice(gpa, "null");
        }
        try out.print(
            gpa,
            ",\"active_leases\":{d},\"reloads\":{d},\"evictions\":{d},\"gdsf_score\":{d:.3}}}",
            .{
                r.active_leases,
                r.total_reloads,
                r.total_evictions,
                r.gdsf_score,
            },
        );
    }
    try out.appendSlice(gpa, "]}");
}

/// Computes a fast hash over compact status fields to suppress unchanged SSE status frames.
pub fn statusFingerprint(st: vram_arbiter.StatusSnapshot) u64 {
    var h = std.hash.Wyhash.init(0x7672616d_73746174);
    const hdr = [_]u64{
        st.card_used_mib,
        st.card_total_mib,
        st.other_vram_mib,
        st.ram_used_mib,
        st.ram_total_mib,
        st.vram_ceiling_mib,
        st.moe_vram_mib,
        st.kv_hot_mib,
        st.total_aux_vram_mib,
        st.total_pinned_mib,
        @intFromBool(st.auto_vram_enabled),
    };
    h.update(std.mem.sliceAsBytes(&hdr));
    if (st.activeModel()) |am| h.update(am);
    h.update(&.{0xff});
    if (st.loadingModel()) |lm| h.update(lm);
    h.update(&.{0xfe});
    for (st.resources) |r| {
        const exp_bucket: u64 = if (r.expires_in_ms) |e| (e / 1000) + 1 else 0;
        const fields = [_]u64{
            @intFromBool(r.registered),
            @backingInt(r.state),
            @backingInt(r.mode),
            r.vram_bytes >> 20,
            r.pinned_bytes >> 20,
            r.active_leases,
            exp_bucket,
        };
        h.update(std.mem.sliceAsBytes(&fields));
    }
    return h.final();
}

/// Options controlling `streamEvents` (used by both live HTTP SSE and deterministic tests).
pub const StreamOptions = struct {
    /// Minimum interval between compact `status` SSE frames (default `500 ms` = max 2 Hz).
    status_interval_ms: u64 = 500,
    /// Poll interval while waiting for new transitions or status updates.
    poll_interval_ms: u64 = 100,
    /// Optional hard cap on emitted SSE frames (`0` = stream until disconnect or `stop_flag`).
    max_frames: usize = 0,
    /// Optional cooperative shutdown flag.
    stop_flag: ?*const std.atomic.Value(bool) = null,
};

/// Status snapshot provider passed to `streamEvents`.
pub const StatusProvider = struct {
    ctx: *anyopaque,
    statusFn: *const fn (ctx: *anyopaque) ?vram_arbiter.StatusSnapshot,
};

/// Streams transition events and change-only compact status snapshots as SSE to `writer` (tests).
pub fn streamEvents(
    gpa: Allocator,
    io: std.Io,
    arbiter: *vram_arbiter.VramArbiter,
    status_provider: StatusProvider,
    writer: *std.Io.Writer,
    after_seq: u64,
    opts: StreamOptions,
) Allocator.Error!void {
    return streamEventsWithSse(gpa, io, arbiter, status_provider, .{ .raw_writer = writer }, after_seq, opts);
}

/// Streams transition events and change-only compact status snapshots through `transport.SseWriter`,
/// flushing both `BodyWriter` layers on every frame (`#174`, `#180`).
pub fn streamEventsWithSse(
    gpa: Allocator,
    io: std.Io,
    arbiter: *vram_arbiter.VramArbiter,
    status_provider: StatusProvider,
    sse: transport.SseWriter,
    after_seq: u64,
    opts: StreamOptions,
) Allocator.Error!void {
    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(gpa);

    var ev_buf: [ring_capacity]VramEvent = undefined;
    var cursor: u64 = after_seq;
    var frames_sent: usize = 0;

    // 1. Replay buffered transition events after `after_seq`.
    const initial = arbiter.readEventsAfter(cursor, &ev_buf);
    if (initial.overflow) {
        scratch.clearRetainingCapacity();
        try scratch.print(
            gpa,
            "event: overflow\ndata: {{\"requested_after\":{d},\"oldest_seq\":{d},\"latest_seq\":{d}}}\n\n",
            .{ after_seq, initial.oldest_seq, initial.latest_seq },
        );
        if (!sse.writeAndFlush(scratch.items)) return;
        frames_sent += 1;
        if (opts.max_frames > 0 and frames_sent >= opts.max_frames) return;
    }
    for (ev_buf[0..initial.count]) |ev| {
        if (!try writeEventFrame(gpa, &scratch, sse, ev)) return;
        cursor = ev.seq;
        frames_sent += 1;
        if (opts.max_frames > 0 and frames_sent >= opts.max_frames) return;
    }
    if (initial.latest_seq > cursor) cursor = initial.latest_seq;

    // 2. Emit initial compact status snapshot.
    var last_fp: u64 = 0;
    var has_last_fp = false;
    var last_status_ms: i64 = monotonicMs(io);
    if (status_provider.statusFn(status_provider.ctx)) |st| {
        if (!try writeStatusFrame(gpa, &scratch, sse, st)) return;
        last_fp = statusFingerprint(st);
        has_last_fp = true;
        frames_sent += 1;
        if (opts.max_frames > 0 and frames_sent >= opts.max_frames) return;
    }

    // 3. Follow live transitions and emit status at most twice per second when changed.
    const status_iv: i64 = @intCast(@max(@as(u64, 1), opts.status_interval_ms));
    const poll_ms: i64 = @intCast(@max(@as(u64, 1), opts.poll_interval_ms));
    while (true) {
        if (opts.stop_flag) |sf| {
            if (sf.load(.acquire)) return;
        }
        io.sleep(.fromMilliseconds(poll_ms), .awake) catch return;
        if (opts.stop_flag) |sf| {
            if (sf.load(.acquire)) return;
        }

        const batch = arbiter.readEventsAfter(cursor, &ev_buf);
        for (ev_buf[0..batch.count]) |ev| {
            if (!try writeEventFrame(gpa, &scratch, sse, ev)) return;
            cursor = ev.seq;
            frames_sent += 1;
            if (opts.max_frames > 0 and frames_sent >= opts.max_frames) return;
        }

        const now_ms = monotonicMs(io);
        if (now_ms - last_status_ms >= status_iv) {
            last_status_ms = now_ms;
            if (status_provider.statusFn(status_provider.ctx)) |st| {
                const fp = statusFingerprint(st);
                if (!has_last_fp or fp != last_fp) {
                    if (!try writeStatusFrame(gpa, &scratch, sse, st)) return;
                    last_fp = fp;
                    has_last_fp = true;
                    frames_sent += 1;
                    if (opts.max_frames > 0 and frames_sent >= opts.max_frames) return;
                }
            }
        }
    }
}

fn writeEventFrame(
    gpa: Allocator,
    scratch: *std.ArrayList(u8),
    sse: transport.SseWriter,
    ev: VramEvent,
) Allocator.Error!bool {
    scratch.clearRetainingCapacity();
    try scratch.print(gpa, "id: {d}\nevent: transition\ndata: ", .{ev.seq});
    try appendEventJson(gpa, scratch, ev);
    try scratch.appendSlice(gpa, "\n\n");
    return sse.writeAndFlush(scratch.items);
}

fn writeStatusFrame(
    gpa: Allocator,
    scratch: *std.ArrayList(u8),
    sse: transport.SseWriter,
    st: vram_arbiter.StatusSnapshot,
) Allocator.Error!bool {
    scratch.clearRetainingCapacity();
    try scratch.appendSlice(gpa, "event: status\ndata: ");
    try appendVramStatusJson(gpa, scratch, st);
    try scratch.appendSlice(gpa, "\n\n");
    return sse.writeAndFlush(scratch.items);
}

/// Handles `GET /v1/vram/events?after=<seq>` SSE stream (`#174`).
pub fn handleVramEvents(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    req: *std.http.Server.Request,
    method: std.http.Method,
    query: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    if (method != .GET) {
        try transport.respondControlError(req, .method_not_allowed, "use GET");
        return;
    }
    const arb = backend.arbiter() orelse {
        try transport.respondControlError(req, .bad_request, "VRAM events API requires a VramArbiter-enabled backend");
        return;
    };

    const after_seq = parseAfterSeq(query);
    var stream_buf: [4096]u8 = undefined;
    var bw = try req.respondStreaming(&stream_buf, .{
        .respond_options = .{
            .status = .ok,
            .extra_headers = &transport.sse_headers,
        },
    });

    const StatusAdapter = struct {
        backend: LlmBackend,
        fn status(raw: *anyopaque) ?vram_arbiter.StatusSnapshot {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.backend.vramStatus();
        }
    };
    var ctx: StatusAdapter = .{ .backend = backend };

    try streamEventsWithSse(
        gpa,
        io,
        arb,
        .{ .ctx = &ctx, .statusFn = StatusAdapter.status },
        .{ .body_writer = &bw },
        after_seq,
        .{},
    );
    bw.end() catch return;
}

fn monotonicMs(io: std.Io) i64 {
    const ts = std.Io.Clock.awake.now(io);
    return @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_ms));
}

// =============================================================================
// Unit tests
// =============================================================================

test "EventRing records monotonic seqs, handles overflow and after_seq too old (#174)" {
    var ring: EventRing = .{};
    var out: [ring_capacity]VramEvent = undefined;

    const empty = ring.readAfter(0, &out);
    try std.testing.expectEqual(@as(usize, 0), empty.count);
    try std.testing.expectEqual(@as(u64, 0), empty.oldest_seq);
    try std.testing.expect(!empty.overflow);

    // Push more than ring_capacity events to trigger wrap-around.
    const total: usize = ring_capacity + 40;
    for (0..total) |i| {
        const seq = ring.push(.{
            .ts_ms = @intCast(1000 + i),
            .resource = .image_dit,
            .from = .cold,
            .to = .gpu_resident,
            .vram_mib = @intCast(i),
            .cause = .request,
        });
        try std.testing.expectEqual(@as(u64, i + 1), seq);
    }

    try std.testing.expectEqual(@as(u64, 41), ring.oldestSeq());
    try std.testing.expectEqual(@as(u64, total), ring.latestSeq());

    // `after_seq = 5` is too old -> overflow=true and replays from oldest_seq (41).
    const stale = ring.readAfter(5, &out);
    try std.testing.expect(stale.overflow);
    try std.testing.expectEqual(ring_capacity, stale.count);
    try std.testing.expectEqual(@as(u64, 41), out[0].seq);
    try std.testing.expectEqual(@as(u64, total), out[stale.count - 1].seq);

    // Exact boundary `after_seq = 40` has no gap.
    const exact = ring.readAfter(40, &out);
    try std.testing.expect(!exact.overflow);
    try std.testing.expectEqual(ring_capacity, exact.count);

    // Recent cursor replays only newer events.
    const tail = ring.readAfter(total - 3, &out);
    try std.testing.expect(!tail.overflow);
    try std.testing.expectEqual(@as(usize, 3), tail.count);
    try std.testing.expectEqual(@as(u64, total - 2), out[0].seq);
    try std.testing.expectEqual(@as(u64, total), out[2].seq);
}

test "parseAfterSeq extracts after query parameter safely (#174)" {
    try std.testing.expectEqual(@as(u64, 0), parseAfterSeq(""));
    try std.testing.expectEqual(@as(u64, 42), parseAfterSeq("after=42"));
    try std.testing.expectEqual(@as(u64, 99), parseAfterSeq("foo=1&after=99&bar=2"));
    try std.testing.expectEqual(@as(u64, 0), parseAfterSeq("after=notanumber"));
}

test "streamEvents SSE framing replays events, emits status, and exits cleanly when client stops reading (#174)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arb = vram_arbiter.VramArbiter.init(io, 22_000);
    arb.registerResource(.image_dit, .{ .initial_state = .cold, .idle_ttl_ms = 0 });
    const lease = arb.acquireResource(.image_dit, 4_000 << 20, 1_000);
    arb.release(lease, false, 1_500);

    // 1. Capture full replay + initial status into an in-memory buffer.
    const StatusCtx = struct {
        arb: *vram_arbiter.VramArbiter,
        fn get(raw: *anyopaque) ?vram_arbiter.StatusSnapshot {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.arb.statusSnapshotAt(2_000);
        }
    };
    var sctx: StatusCtx = .{ .arb = &arb };

    var cap_buf: [16384]u8 = undefined;
    var cap_w = std.Io.Writer.fixed(&cap_buf);
    try streamEvents(gpa, io, &arb, .{ .ctx = &sctx, .statusFn = StatusCtx.get }, &cap_w, 0, .{
        .max_frames = 3,
    });
    const sse_out = cap_buf[0..cap_w.end];
    try std.testing.expect(std.mem.find(u8, sse_out, "id: 1\nevent: transition\ndata: ") != null);
    try std.testing.expect(std.mem.find(u8, sse_out, "\"resource\":\"image.dit\"") != null);
    try std.testing.expect(std.mem.find(u8, sse_out, "\"cause\":\"request\"") != null);
    try std.testing.expect(std.mem.find(u8, sse_out, "event: status\ndata: ") != null);
    try std.testing.expect(std.mem.find(u8, sse_out, "\"other_vram_mib\":") != null);

    // 2. Client that stops reading immediately (tiny fixed buffer causes error.WriteFailed):
    // streamEvents must exit cleanly with zero leaks and no error propagation.
    var tiny_buf: [16]u8 = undefined;
    var failing_w = std.Io.Writer.fixed(&tiny_buf);
    try streamEvents(gpa, io, &arb, .{ .ctx = &sctx, .statusFn = StatusCtx.get }, &failing_w, 0, .{
        .max_frames = 10,
    });
}
