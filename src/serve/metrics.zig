//! Thread-safe in-memory metrics ring buffer for `neutrino-serve` (`GET /v1/metrics`
//! and `GET /metrics` live dashboard). Records per-request timings, MTP acceptance,
//! prefix cache hits, tool call counts, and VRAM telemetry.

const std = @import("std");
const openai = @import("openai.zig");
const progress = @import("progress.zig");
const Allocator = std.mem.Allocator;

/// Single completed request telemetry entry.
pub const RequestRecord = struct {
    id: u64 = 0,
    timestamp_ms: i64 = 0,
    stream: bool = true,
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    prompt_ms: f64 = 0,
    prompt_tps: f64 = 0,
    ttft_ms: f64 = 0,
    decode_ms: f64 = 0,
    decode_tps: f64 = 0,
    mtp_accepted: u32 = 0,
    mtp_drafted: u32 = 0,
    tool_calls: u32 = 0,
    vram_used_mib: u64 = 0,
    finish_reason: [16]u8 = @splat(0),
    finish_reason_len: u8 = 0,

    /// Copies a finish reason string (`"stop"`, `"length"`, `"tool_calls"`) into the fixed buffer.
    pub fn setFinishReason(self: *RequestRecord, s: []const u8) void {
        const n = @min(s.len, self.finish_reason.len);
        @memcpy(self.finish_reason[0..n], s[0..n]);
        self.finish_reason_len = @intCast(n);
    }

    /// Returns the stored finish reason string slice.
    pub fn finishReasonSlice(self: *const RequestRecord) []const u8 {
        return self.finish_reason[0..self.finish_reason_len];
    }
};

/// Detailed VRAM + host-mmap breakdown exposed by hybrid MoE backends (e.g. NemoChonk).
pub const VramBreakdown = struct {
    dense_mib: u64 = 0,
    kv_dsa_mib: u64 = 0,
    hot_slabs_mib: u64 = 0,
    cold_mmap_mib: u64 = 0,
    hot_hit_pct: f64 = 0.0,
};

/// Live server snapshot passed into `renderJson` alongside historical metrics.
pub const ServerSnapshot = struct {
    model: []const u8,
    max_ctx: u32,
    prefill_rows: u32,
    vram_used_mib: u64,
    vram_total_mib: u64,
    active_slots: u32,
    max_slots: u32,
    queued_requests: u32,
    kv_used_tokens: u64,
    kv_total_tokens: u64,
    shared_prefix_pages: u32,
    aggregate_decode_tps: f64,
    aggregate_prefill_tps: f64 = 0.0,
    elastic_enabled: bool,
    auto_vram: bool,
    vram_ceiling_mib: u64 = 0,
    moe_vram_mib: u64,
    moe_resident_pct: f64,
    moe_hit_rate: f64,
    moe_policy: []const u8,
    aux_vram_mib: u64 = 0,
    aux_pinned_mib: u64 = 0,
    prefetch_hits: u64 = 0,
    prefetch_wasted: u64 = 0,
    vram_breakdown: ?VramBreakdown = null,
};

/// Active execution phase of the current in-flight inference request (`#134`).
pub const Phase = enum(u8) {
    idle = 0,
    prefilling = 1,
    decoding = 2,

    /// Returns the lowercase JSON tag for this phase (`"idle"`, `"prefilling"`, `"decoding"`).
    pub fn asStr(self: Phase) []const u8 {
        return switch (self) {
            .idle => "idle",
            .prefilling => "prefilling",
            .decoding => "decoding",
        };
    }
};

/// Point-in-time snapshot of the currently active request's live progress (`#134`).
pub const LiveSnapshot = struct {
    task_id: u64 = 0,
    phase: Phase = .idle,
    prefill_done: u32 = 0,
    prefill_total: u32 = 0,
    cached_tokens: u32 = 0,
    decode_tokens: u32 = 0,
    elapsed_ms: u64 = 0,
    live_tps: f64 = 0.0,
};

/// Lock-free atomic progress tracker for the active request (`#134`).
///
/// Uses an atomic seqlock counter (`seq`, even = stable, odd = writer active) with
/// bounded reader retries so writers never block and `/v1/metrics` reads remain
/// tear-free, allocation-free, and wait-free.
pub const LiveProgress = struct {
    seq: std.atomic.Value(u32) = .init(0),
    task_id: std.atomic.Value(u64) = .init(0),
    phase: std.atomic.Value(u8) = .init(@backingInt(Phase.idle)),
    prefill_done: std.atomic.Value(u32) = .init(0),
    prefill_total: std.atomic.Value(u32) = .init(0),
    cached_tokens: std.atomic.Value(u32) = .init(0),
    decode_tokens: std.atomic.Value(u32) = .init(0),
    phase_start_ms: std.atomic.Value(i64) = .init(0),
    last_update_ms: std.atomic.Value(i64) = .init(0),

    /// Marks the start of a prefill phase for `total_tokens` (with `cached_tokens` reused).
    pub fn beginPrefill(self: *LiveProgress, total_tokens: u32, cached_tokens: u32, now_ms: i64) void {
        _ = self.seq.fetchAdd(1, .acq_rel);
        _ = self.task_id.fetchAdd(1, .monotonic);
        self.phase.store(@backingInt(Phase.prefilling), .monotonic);
        self.prefill_done.store(0, .monotonic);
        self.prefill_total.store(total_tokens, .monotonic);
        self.cached_tokens.store(cached_tokens, .monotonic);
        self.decode_tokens.store(0, .monotonic);
        self.phase_start_ms.store(now_ms, .monotonic);
        self.last_update_ms.store(now_ms, .monotonic);
        _ = self.seq.fetchAdd(1, .release);
    }

    /// Updates the completed prefill token count and timestamp after a prefill chunk.
    pub fn updatePrefill(self: *LiveProgress, done_tokens: u32, now_ms: i64) void {
        _ = self.seq.fetchAdd(1, .acq_rel);
        self.prefill_done.store(done_tokens, .monotonic);
        self.last_update_ms.store(now_ms, .monotonic);
        _ = self.seq.fetchAdd(1, .release);
    }

    /// Transitions the active request into the decode phase and resets the decode timer.
    pub fn beginDecode(self: *LiveProgress, now_ms: i64) void {
        _ = self.seq.fetchAdd(1, .acq_rel);
        const total = self.prefill_total.load(.monotonic);
        if (total > 0) self.prefill_done.store(total, .monotonic);
        self.decode_tokens.store(0, .monotonic);
        self.phase_start_ms.store(now_ms, .monotonic);
        self.last_update_ms.store(now_ms, .monotonic);
        self.phase.store(@backingInt(Phase.decoding), .monotonic);
        _ = self.seq.fetchAdd(1, .release);
    }

    /// Updates the generated decode token count and timestamp after a decode step.
    pub fn updateDecode(self: *LiveProgress, generated_tokens: u32, now_ms: i64) void {
        _ = self.seq.fetchAdd(1, .acq_rel);
        self.decode_tokens.store(generated_tokens, .monotonic);
        self.last_update_ms.store(now_ms, .monotonic);
        _ = self.seq.fetchAdd(1, .release);
    }

    /// Fallback live-decode bump for backends that emit per-token text deltas without
    /// driving `live_metrics` directly (e.g. Qwen4 multi-client `#149`).
    pub fn noteFallbackDecodeDelta(self: *LiveProgress, now_ms: i64) void {
        _ = self.seq.fetchAdd(1, .acq_rel);
        if (self.phase.load(.monotonic) != @backingInt(Phase.decoding)) {
            const total = self.prefill_total.load(.monotonic);
            if (total > 0) self.prefill_done.store(total, .monotonic);
            self.phase_start_ms.store(now_ms, .monotonic);
            self.phase.store(@backingInt(Phase.decoding), .monotonic);
            self.decode_tokens.store(1, .monotonic);
        } else {
            _ = self.decode_tokens.fetchAdd(1, .monotonic);
        }
        self.last_update_ms.store(now_ms, .monotonic);
        _ = self.seq.fetchAdd(1, .release);
    }

    /// Resets the live progress tracker back to `.idle`.
    pub fn finish(self: *LiveProgress) void {
        _ = self.seq.fetchAdd(1, .acq_rel);
        self.phase.store(@backingInt(Phase.idle), .monotonic);
        self.prefill_done.store(0, .monotonic);
        self.prefill_total.store(0, .monotonic);
        self.cached_tokens.store(0, .monotonic);
        self.decode_tokens.store(0, .monotonic);
        self.phase_start_ms.store(0, .monotonic);
        self.last_update_ms.store(0, .monotonic);
        _ = self.seq.fetchAdd(1, .release);
    }

    /// Reads a consistent lock-free snapshot of the active request progress at `now_ms`.
    pub fn snapshot(self: *const LiveProgress, now_ms: i64) LiveSnapshot {
        var tid: u64 = 0;
        var raw_phase: u8 = @backingInt(Phase.idle);
        var prefill_done: u32 = 0;
        var prefill_total: u32 = 0;
        var cached_tokens: u32 = 0;
        var decode_tokens: u32 = 0;
        var start_ms: i64 = 0;
        var last_ms: i64 = 0;

        for (0..8) |_| {
            const s1 = self.seq.load(.acquire);
            if ((s1 & 1) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            tid = self.task_id.load(.acquire);
            raw_phase = self.phase.load(.acquire);
            prefill_done = self.prefill_done.load(.acquire);
            prefill_total = self.prefill_total.load(.acquire);
            cached_tokens = self.cached_tokens.load(.acquire);
            decode_tokens = self.decode_tokens.load(.acquire);
            start_ms = self.phase_start_ms.load(.acquire);
            last_ms = self.last_update_ms.load(.acquire);
            const s2 = self.seq.load(.acquire);
            if (s1 == s2) break;
        }

        const phase: Phase = switch (raw_phase) {
            @backingInt(Phase.prefilling) => .prefilling,
            @backingInt(Phase.decoding) => .decoding,
            else => .idle,
        };
        if (phase == .idle) return .{ .task_id = tid };

        const effective_now: i64 = @max(now_ms, last_ms);
        const elapsed_i64: i64 = if (effective_now > start_ms) effective_now - start_ms else 0;
        const elapsed_ms: u64 = @intCast(elapsed_i64);
        const tps_window_i64: i64 = if (last_ms > start_ms) last_ms - start_ms else elapsed_i64;
        const active_tokens: u32 = switch (phase) {
            .prefilling => prefill_done,
            .decoding => decode_tokens,
            .idle => 0,
        };
        const live_tps: f64 = if (active_tokens > 0 and tps_window_i64 > 0)
            @as(f64, @floatFromInt(active_tokens)) * 1000.0 / @as(f64, @floatFromInt(tps_window_i64))
        else
            0.0;

        return .{
            .task_id = tid,
            .phase = phase,
            .prefill_done = prefill_done,
            .prefill_total = prefill_total,
            .cached_tokens = cached_tokens,
            .decode_tokens = if (phase == .decoding) decode_tokens else 0,
            .elapsed_ms = elapsed_ms,
            .live_tps = live_tps,
        };
    }
};

/// Fixed-capacity ring buffer of recent requests + lifetime counters.
pub const MetricsStore = struct {
    /// Maximum number of recent requests retained in the ring buffer.
    pub const capacity: usize = 200;

    io: std.Io,
    mu: std.Io.Mutex = .init,
    live: LiveProgress = .{},
    /// Lock-free per-request progress table backing `GET /v1/metrics` `"requests"` and oldest-first `"live"` (`#188`).
    requests: progress.RequestTable = .{},
    start_ms: i64,
    next_id: u64 = 1,
    total_requests: u64 = 0,
    total_prompt_tokens: u64 = 0,
    total_cached_tokens: u64 = 0,
    total_completion_tokens: u64 = 0,
    total_mtp_accepted: u64 = 0,
    total_mtp_drafted: u64 = 0,
    total_tool_calls: u64 = 0,
    ring: [capacity]RequestRecord = @splat(.{}),
    write_idx: usize = 0,
    count: usize = 0,

    /// Initializes an empty `MetricsStore` stamped with the current server start time.
    pub fn init(io: std.Io) MetricsStore {
        return .{
            .io = io,
            .start_ms = nowMs(io),
        };
    }

    /// Lock-free: starts tracking a live prefill phase (`total_tokens`, `cached_tokens`).
    pub fn beginPrefill(self: *MetricsStore, total_tokens: u32, cached_tokens: u32, now_ms: i64) void {
        self.live.beginPrefill(total_tokens, cached_tokens, now_ms);
    }

    /// Lock-free: records completed prefill tokens after a prefill chunk.
    pub fn updatePrefill(self: *MetricsStore, done_tokens: u32, now_ms: i64) void {
        self.live.updatePrefill(done_tokens, now_ms);
    }

    /// Lock-free: transitions the live tracker from prefill into decode.
    pub fn beginDecode(self: *MetricsStore, now_ms: i64) void {
        self.live.beginDecode(now_ms);
    }

    /// Lock-free: records generated decode tokens after a decode step.
    pub fn updateDecode(self: *MetricsStore, generated_tokens: u32, now_ms: i64) void {
        self.live.updateDecode(generated_tokens, now_ms);
    }

    /// Lock-free: fallback decode progress increment for backends without direct `live_metrics` hooks.
    pub fn noteFallbackDecodeDelta(self: *MetricsStore, now_ms: i64) void {
        self.live.noteFallbackDecodeDelta(now_ms);
    }

    /// Lock-free: resets the live request tracker back to `.idle`.
    pub fn finishLive(self: *MetricsStore) void {
        self.live.finish();
    }

    /// Registers a per-request progress tracker in this store's lock-free `RequestTable` (`#188`).
    pub fn beginRequest(self: *MetricsStore, req_id: u64, sink: ?progress.Sink) progress.RequestProgress {
        return progress.RequestProgress.init(&self.requests, self.io, req_id, sink);
    }

    /// Lock-free: snapshots all active tracked requests sorted oldest-first (`#188`).
    pub fn snapshotActiveRequests(self: *const MetricsStore, out: *[progress.max_requests]progress.Snapshot, now_ms: i64) usize {
        return self.requests.snapshotAll(out, now_ms);
    }

    /// Lock-free: returns a consistent snapshot of the oldest active request (falling back to legacy `live`, `#188`).
    pub fn liveSnapshot(self: *const MetricsStore, now_ms: i64) LiveSnapshot {
        var reqs: [progress.max_requests]progress.Snapshot = undefined;
        const n = self.requests.snapshotAll(&reqs, progress.nowMs(self.io));
        if (n > 0) return liveFromProgress(reqs[0]);
        return self.live.snapshot(now_ms);
    }

    /// Appends a completed request record to the ring buffer and updates lifetime totals.
    pub fn record(self: *MetricsStore, rec_in: RequestRecord) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        var rec = rec_in;
        rec.id = self.next_id;
        self.next_id += 1;
        if (rec.timestamp_ms == 0) rec.timestamp_ms = nowMs(self.io);

        self.total_requests += 1;
        self.total_prompt_tokens += rec.prompt_tokens;
        self.total_cached_tokens += rec.cached_tokens;
        self.total_completion_tokens += rec.completion_tokens;
        self.total_mtp_accepted += rec.mtp_accepted;
        self.total_mtp_drafted += rec.mtp_drafted;
        self.total_tool_calls += rec.tool_calls;

        self.ring[self.write_idx] = rec;
        self.write_idx = (self.write_idx + 1) % capacity;
        if (self.count < capacity) self.count += 1;
    }

    /// Renders a complete JSON metrics document (`GET /v1/metrics`).
    pub fn renderJson(self: *MetricsStore, gpa: Allocator, srv: ServerSnapshot) Allocator.Error![]u8 {
        self.mu.lockUncancelable(self.io);
        var snap_records: [capacity]RequestRecord = undefined;
        const n = self.count;
        const oldest = if (n < capacity) 0 else self.write_idx;
        for (0..n) |i| {
            snap_records[i] = self.ring[(oldest + i) % capacity];
        }
        const tot_req = self.total_requests;
        const tot_prompt = self.total_prompt_tokens;
        const tot_cached = self.total_cached_tokens;
        const tot_comp = self.total_completion_tokens;
        const tot_mtp_acc = self.total_mtp_accepted;
        const tot_mtp_drf = self.total_mtp_drafted;
        const tot_tools = self.total_tool_calls;
        const now_ms = nowMs(self.io);
        const mono_now_ms = progress.nowMs(self.io);
        const uptime_s: f64 = @as(f64, @floatFromInt(@max(@as(i64, 0), now_ms - self.start_ms))) / 1000.0;
        self.mu.unlock(self.io);
        var active_reqs: [progress.max_requests]progress.Snapshot = undefined;
        const active_n = self.requests.snapshotAll(&active_reqs, mono_now_ms);
        const live: LiveSnapshot = if (active_n > 0) liveFromProgress(active_reqs[0]) else self.live.snapshot(now_ms);

        var ttfts: [capacity]f64 = undefined;
        var dec_tps: [capacity]f64 = undefined;
        var pre_tps: [capacity]f64 = undefined;
        var n_ttft: usize = 0;
        var n_dec: usize = 0;
        var n_pre: usize = 0;
        var sum_ttft: f64 = 0;
        var sum_dec: f64 = 0;
        var sum_pre: f64 = 0;
        for (snap_records[0..n]) |r| {
            if (r.ttft_ms > 0) {
                ttfts[n_ttft] = r.ttft_ms;
                sum_ttft += r.ttft_ms;
                n_ttft += 1;
            }
            if (r.decode_tps > 0) {
                dec_tps[n_dec] = r.decode_tps;
                sum_dec += r.decode_tps;
                n_dec += 1;
            }
            if (r.prompt_tps > 0) {
                pre_tps[n_pre] = r.prompt_tps;
                sum_pre += r.prompt_tps;
                n_pre += 1;
            }
        }
        std.sort.heap(f64, ttfts[0..n_ttft], {}, std.sort.asc(f64));
        std.sort.heap(f64, dec_tps[0..n_dec], {}, std.sort.asc(f64));
        std.sort.heap(f64, pre_tps[0..n_pre], {}, std.sort.asc(f64));

        const avg_ttft = if (n_ttft > 0) sum_ttft / @as(f64, @floatFromInt(n_ttft)) else 0.0;
        const p50_ttft = percentile(ttfts[0..n_ttft], 0.50);
        const p95_ttft = percentile(ttfts[0..n_ttft], 0.95);
        const avg_dec = if (n_dec > 0) sum_dec / @as(f64, @floatFromInt(n_dec)) else 0.0;
        const p50_dec = percentile(dec_tps[0..n_dec], 0.50);
        const avg_pre = if (n_pre > 0) sum_pre / @as(f64, @floatFromInt(n_pre)) else 0.0;
        const cache_pct = if (tot_prompt > 0) 100.0 * @as(f64, @floatFromInt(tot_cached)) / @as(f64, @floatFromInt(tot_prompt)) else 0.0;
        const mtp_pct = if (tot_mtp_drf > 0) 100.0 * @as(f64, @floatFromInt(tot_mtp_acc)) / @as(f64, @floatFromInt(tot_mtp_drf)) else 0.0;

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);

        try out.appendSlice(gpa, "{\"server\":{\"model\":");
        try openai.appendJsonString(gpa, &out, srv.model);
        try out.print(
            gpa,
            ",\"uptime_s\":{d:.1},\"max_ctx\":{d},\"prefill_rows\":{d}," ++
                "\"vram_used_mib\":{d},\"vram_total_mib\":{d},\"active_slots\":{d},\"max_slots\":{d}," ++
                "\"queued_requests\":{d},\"kv_used_tokens\":{d},\"kv_total_tokens\":{d}," ++
                "\"shared_prefix_pages\":{d},\"aggregate_decode_tps\":{d:.2},\"aggregate_prefill_tps\":{d:.1}," ++
                "\"elastic_enabled\":{},\"auto_vram\":{},\"vram_ceiling_mib\":{d},\"moe_vram_mib\":{d}," ++
                "\"moe_resident_pct\":{d:.1},\"moe_hit_rate\":{d:.4},\"moe_policy\":\"{s}\"," ++
                "\"aux_vram_mib\":{d},\"aux_pinned_mib\":{d},\"prefetch_hits\":{d},\"prefetch_wasted\":{d}",
            .{
                uptime_s,                  srv.max_ctx,             srv.prefill_rows,
                srv.vram_used_mib,         srv.vram_total_mib,      srv.active_slots,
                srv.max_slots,             srv.queued_requests,     srv.kv_used_tokens,
                srv.kv_total_tokens,       srv.shared_prefix_pages, srv.aggregate_decode_tps,
                srv.aggregate_prefill_tps, srv.elastic_enabled,     srv.auto_vram,
                srv.vram_ceiling_mib,      srv.moe_vram_mib,        srv.moe_resident_pct,
                srv.moe_hit_rate,          srv.moe_policy,          srv.aux_vram_mib,
                srv.aux_pinned_mib,        srv.prefetch_hits,       srv.prefetch_wasted,
            },
        );
        if (srv.vram_breakdown) |vb| {
            try out.print(
                gpa,
                ",\"vram_breakdown\":{{\"dense_mib\":{d},\"kv_dsa_mib\":{d},\"hot_slabs_mib\":{d},\"cold_mmap_mib\":{d},\"hot_hit_pct\":{d:.2}}}",
                .{ vb.dense_mib, vb.kv_dsa_mib, vb.hot_slabs_mib, vb.cold_mmap_mib, vb.hot_hit_pct },
            );
        }
        try out.appendSlice(gpa, "},");

        try out.print(
            gpa,
            "\"live\":{{\"phase\":\"{s}\",\"prefill_done\":{d},\"prefill_total\":{d}," ++
                "\"cached_tokens\":{d},\"decode_tokens\":{d},\"elapsed_ms\":{d},\"live_tps\":{d:.2}}},\"requests\":[",
            .{
                live.phase.asStr(),
                live.prefill_done,
                live.prefill_total,
                live.cached_tokens,
                live.decode_tokens,
                live.elapsed_ms,
                live.live_tps,
            },
        );
        for (active_reqs[0..active_n], 0..) |rs, ridx| {
            if (ridx > 0) try out.append(gpa, ',');
            try progress.appendMetricsRequestJson(gpa, &out, rs);
        }
        try out.appendSlice(gpa, "],");

        try out.print(
            gpa,
            "\"summary\":{{\"total_requests\":{d},\"total_prompt_tokens\":{d},\"total_cached_tokens\":{d}," ++
                "\"cache_hit_pct\":{d:.2},\"total_completion_tokens\":{d},\"total_tool_calls\":{d}," ++
                "\"mtp_accepted\":{d},\"mtp_drafted\":{d},\"mtp_accept_pct\":{d:.2}," ++
                "\"avg_ttft_ms\":{d:.2},\"p50_ttft_ms\":{d:.2},\"p95_ttft_ms\":{d:.2}," ++
                "\"avg_prefill_tps\":{d:.2},\"avg_decode_tps\":{d:.2},\"p50_decode_tps\":{d:.2}}},\"recent\":[",
            .{
                tot_req,   tot_prompt,  tot_cached,  cache_pct, tot_comp,
                tot_tools, tot_mtp_acc, tot_mtp_drf, mtp_pct,   avg_ttft,
                p50_ttft,  p95_ttft,    avg_pre,     avg_dec,   p50_dec,
            },
        );

        for (snap_records[0..n], 0..) |r, idx| {
            if (idx > 0) try out.append(gpa, ',');
            try out.print(
                gpa,
                "{{\"id\":{d},\"ts_ms\":{d},\"stream\":{},\"prompt_tokens\":{d},\"cached_tokens\":{d}," ++
                    "\"completion_tokens\":{d},\"prompt_ms\":{d:.2},\"prompt_tps\":{d:.2},\"ttft_ms\":{d:.2}," ++
                    "\"decode_ms\":{d:.2},\"decode_tps\":{d:.2},\"mtp_accepted\":{d},\"mtp_drafted\":{d}," ++
                    "\"tool_calls\":{d},\"vram_used_mib\":{d},\"finish_reason\":\"{s}\"}}",
                .{
                    r.id,            r.timestamp_ms,      r.stream,        r.prompt_tokens,
                    r.cached_tokens, r.completion_tokens, r.prompt_ms,     r.prompt_tps,
                    r.ttft_ms,       r.decode_ms,         r.decode_tps,    r.mtp_accepted,
                    r.mtp_drafted,   r.tool_calls,        r.vram_used_mib, r.finishReasonSlice(),
                },
            );
        }
        try out.appendSlice(gpa, "]}\n");
        return out.toOwnedSlice(gpa);
    }

    /// Renders a wait-free llama.cpp-compatible `/slots` JSON array for live prefill/decode
    /// progress widgets (e.g. `alfred` waybar module, `#149`). Never triggers autoload.
    pub fn renderSlotsJson(self: *const MetricsStore, gpa: Allocator, srv: ServerSnapshot) Allocator.Error![]u8 {
        const live = self.liveSnapshot(nowMs(self.io));
        const n_slots: u32 = @min(@max(srv.max_slots, @as(u32, 1)), 8);
        const slot0_busy = live.phase != .idle or srv.active_slots > 0;
        const prompt_done: u32 = if (live.phase == .prefilling or live.phase == .decoding) live.prefill_done else 0;
        const n_decoded: u32 = if (live.phase == .decoding) live.decode_tokens else 0;

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try out.append(gpa, '[');
        for (0..n_slots) |idx| {
            if (idx > 0) try out.append(gpa, ',');
            if (idx == 0) {
                try out.print(
                    gpa,
                    "{{\"id\":0,\"id_task\":{d},\"is_processing\":{},\"n_prompt_tokens_processed\":{d},\"next_token\":[{{\"n_decoded\":{d}}}]}}",
                    .{ live.task_id, slot0_busy, prompt_done, n_decoded },
                );
            } else {
                const busy_i = idx < srv.active_slots;
                try out.print(
                    gpa,
                    "{{\"id\":{d},\"id_task\":-1,\"is_processing\":{},\"n_prompt_tokens_processed\":0,\"next_token\":[{{\"n_decoded\":0}}]}}",
                    .{ idx, busy_i },
                );
            }
        }
        try out.appendSlice(gpa, "]\n");
        return out.toOwnedSlice(gpa);
    }

    /// Renders Prometheus text exposition (`GET /metrics?autoload=false&model=...`, `#149`)
    /// compatible with `alfred` (`llamacpp:*` metrics) plus native `neutrino_*` VRAM/KV gauges.
    pub fn renderPrometheus(self: *MetricsStore, gpa: Allocator, srv: ServerSnapshot) Allocator.Error![]u8 {
        self.mu.lockUncancelable(self.io);
        const tot_req = self.total_requests;
        const tot_prompt = self.total_prompt_tokens;
        const tot_comp = self.total_completion_tokens;
        var sum_pre: f64 = 0.0;
        var n_pre: usize = 0;
        var sum_dec: f64 = 0.0;
        var n_dec: usize = 0;
        const n = self.count;
        const oldest = if (n < capacity) 0 else self.write_idx;
        for (0..n) |i| {
            const r = self.ring[(oldest + i) % capacity];
            if (r.prompt_tps > 0) {
                sum_pre += r.prompt_tps;
                n_pre += 1;
            }
            if (r.decode_tps > 0) {
                sum_dec += r.decode_tps;
                n_dec += 1;
            }
        }
        self.mu.unlock(self.io);

        const live = self.liveSnapshot(nowMs(self.io));
        const req_processing: u32 = @max(srv.active_slots, @as(u32, if (live.phase != .idle) 1 else 0));
        const live_prompt: u64 = if (live.phase == .prefilling) live.prefill_done else 0;
        const live_decoded: u64 = if (live.phase == .decoding) live.decode_tokens else 0;
        const prompt_total: u64 = tot_prompt + live_prompt;
        const predicted_total: u64 = tot_comp + live_decoded;
        const n_decode_total: u64 = tot_req + predicted_total;

        const avg_pre: f64 = if (n_pre > 0) sum_pre / @as(f64, @floatFromInt(n_pre)) else 0.0;
        const avg_dec: f64 = if (n_dec > 0) sum_dec / @as(f64, @floatFromInt(n_dec)) else 0.0;
        const prompt_tps: f64 = if (live.phase == .prefilling and live.live_tps > 0)
            live.live_tps
        else if (srv.aggregate_prefill_tps > 0)
            srv.aggregate_prefill_tps
        else
            avg_pre;
        const decode_tps: f64 = if (live.phase == .decoding and live.live_tps > 0)
            live.live_tps
        else if (srv.aggregate_decode_tps > 0)
            srv.aggregate_decode_tps
        else
            avg_dec;

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try out.print(
            gpa,
            "# HELP llamacpp:requests_processing Number of requests currently processing.\n" ++
                "# TYPE llamacpp:requests_processing gauge\n" ++
                "llamacpp:requests_processing {d}\n" ++
                "# HELP llamacpp:requests_deferred Number of queued requests waiting for a slot.\n" ++
                "# TYPE llamacpp:requests_deferred gauge\n" ++
                "llamacpp:requests_deferred {d}\n" ++
                "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.\n" ++
                "# TYPE llamacpp:prompt_tokens_total counter\n" ++
                "llamacpp:prompt_tokens_total {d}\n" ++
                "# HELP llamacpp:tokens_predicted_total Number of generated tokens predicted.\n" ++
                "# TYPE llamacpp:tokens_predicted_total counter\n" ++
                "llamacpp:tokens_predicted_total {d}\n" ++
                "# HELP llamacpp:n_decode_total Total decode steps executed.\n" ++
                "# TYPE llamacpp:n_decode_total counter\n" ++
                "llamacpp:n_decode_total {d}\n" ++
                "# HELP llamacpp:prompt_tokens_seconds Prompt evaluation throughput in tokens per second.\n" ++
                "# TYPE llamacpp:prompt_tokens_seconds gauge\n" ++
                "llamacpp:prompt_tokens_seconds {d:.2}\n" ++
                "# HELP llamacpp:predicted_tokens_seconds Generation throughput in tokens per second.\n" ++
                "# TYPE llamacpp:predicted_tokens_seconds gauge\n" ++
                "llamacpp:predicted_tokens_seconds {d:.2}\n" ++
                "# HELP neutrino_vram_used_mib Current card VRAM usage in MiB.\n" ++
                "# TYPE neutrino_vram_used_mib gauge\n" ++
                "neutrino_vram_used_mib {d}\n" ++
                "# HELP neutrino_vram_total_mib Total card VRAM in MiB.\n" ++
                "# TYPE neutrino_vram_total_mib gauge\n" ++
                "neutrino_vram_total_mib {d}\n" ++
                "# HELP neutrino_kv_used_tokens Active KV cache token occupancy.\n" ++
                "# TYPE neutrino_kv_used_tokens gauge\n" ++
                "neutrino_kv_used_tokens {d}\n" ++
                "# HELP neutrino_kv_total_tokens Maximum configured KV cache capacity in tokens.\n" ++
                "# TYPE neutrino_kv_total_tokens gauge\n" ++
                "neutrino_kv_total_tokens {d}\n",
            .{
                req_processing,
                srv.queued_requests,
                prompt_total,
                predicted_total,
                n_decode_total,
                prompt_tps,
                decode_tps,
                srv.vram_used_mib,
                srv.vram_total_mib,
                srv.kv_used_tokens,
                srv.kv_total_tokens,
            },
        );
        return out.toOwnedSlice(gpa);
    }
};

fn liveFromProgress(s: progress.Snapshot) LiveSnapshot {
    const phase: Phase = switch (s.stage) {
        .none => .idle,
        .decode, .save => .decoding,
        .queued, .room, .load, .restore, .vision, .prefill => .prefilling,
    };
    return .{
        .task_id = s.id,
        .phase = phase,
        .prefill_done = s.prefill_done,
        .prefill_total = s.prefill_total,
        .cached_tokens = s.cached,
        .decode_tokens = if (phase == .decoding) s.decode_tokens else 0,
        .elapsed_ms = s.elapsed_ms,
        .live_tps = s.tps,
    };
}

fn percentile(sorted: []const f64, p: f64) f64 {
    if (sorted.len == 0) return 0.0;
    const idx_f = p * @as(f64, @floatFromInt(sorted.len - 1));
    const idx: usize = @intFromFloat(@round(idx_f));
    return sorted[@min(idx, sorted.len - 1)];
}

/// Returns current wall-clock time in milliseconds.
pub fn nowMs(io: std.Io) i64 {
    const ts = std.Io.Timestamp.now(io, .real);
    return @intCast(@divTrunc(ts.toNanoseconds(), 1_000_000));
}

test "MetricsStore records ring buffer and renders valid JSON" {
    const gpa = std.testing.allocator;
    var store = MetricsStore.init(std.testing.io);
    var rec: RequestRecord = .{
        .prompt_tokens = 1000,
        .cached_tokens = 400,
        .completion_tokens = 120,
        .prompt_ms = 250.0,
        .prompt_tps = 4000.0,
        .ttft_ms = 255.0,
        .decode_ms = 500.0,
        .decode_tps = 240.0,
        .mtp_accepted = 80,
        .mtp_drafted = 100,
        .tool_calls = 1,
        .vram_used_mib = 21200,
    };
    rec.setFinishReason("tool_calls");
    store.record(rec);

    const json = try store.renderJson(gpa, .{
        .model = "ukisai/Swift-Qwen4 \"35B\"",
        .max_ctx = 32768,
        .prefill_rows = 1024,
        .vram_used_mib = 21200,
        .vram_total_mib = 24122,
        .active_slots = 0,
        .max_slots = 1,
        .queued_requests = 0,
        .kv_used_tokens = 0,
        .kv_total_tokens = 32768,
        .shared_prefix_pages = 0,
        .aggregate_decode_tps = 0,
        .elastic_enabled = false,
        .auto_vram = false,
        .moe_vram_mib = 0,
        .moe_resident_pct = 100,
        .moe_hit_rate = 1,
        .moe_policy = "auto",
    });
    defer gpa.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
    defer parsed.deinit();
    const server_obj = parsed.value.object.get("server").?.object;
    try std.testing.expectEqualStrings("ukisai/Swift-Qwen4 \"35B\"", server_obj.get("model").?.string);
    const summary = parsed.value.object.get("summary").?.object;
    try std.testing.expectEqual(@as(i64, 1), summary.get("total_requests").?.integer);
    try std.testing.expectEqual(@as(i64, 1), summary.get("total_tool_calls").?.integer);
    try std.testing.expectEqual(@as(usize, 1), parsed.value.object.get("recent").?.array.items.len);
    const live_obj = parsed.value.object.get("live").?.object;
    try std.testing.expectEqualStrings("idle", live_obj.get("phase").?.string);
    try std.testing.expectEqual(@as(i64, 0), live_obj.get("prefill_done").?.integer);
    try std.testing.expectEqual(@as(i64, 0), live_obj.get("prefill_total").?.integer);
    try std.testing.expectEqual(@as(i64, 0), live_obj.get("cached_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 0), live_obj.get("decode_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 0), live_obj.get("elapsed_ms").?.integer);
}

fn testServerSnapshot() ServerSnapshot {
    return .{
        .model = "mistralai/NemoChonk-Nano-95B",
        .max_ctx = 262144,
        .prefill_rows = 1024,
        .vram_used_mib = 21360,
        .vram_total_mib = 24576,
        .active_slots = 1,
        .max_slots = 1,
        .queued_requests = 0,
        .kv_used_tokens = 40419,
        .kv_total_tokens = 262144,
        .shared_prefix_pages = 0,
        .aggregate_decode_tps = 0,
        .elastic_enabled = true,
        .auto_vram = true,
        .moe_vram_mib = 13000,
        .moe_resident_pct = 33.0,
        .moe_hit_rate = 0.92,
        .moe_policy = "wtinylfu",
    };
}

test "MetricsStore live progress transitions idle -> prefilling -> decoding -> idle" {
    var store = MetricsStore.init(std.testing.io);

    // 1. Initial state is idle with zero counters.
    const s0 = store.liveSnapshot(1000);
    try std.testing.expectEqual(Phase.idle, s0.phase);
    try std.testing.expectEqual(@as(u32, 0), s0.prefill_done);
    try std.testing.expectEqual(@as(u32, 0), s0.prefill_total);
    try std.testing.expectEqual(@as(u32, 0), s0.cached_tokens);
    try std.testing.expectEqual(@as(u32, 0), s0.decode_tokens);
    try std.testing.expectEqual(@as(u64, 0), s0.elapsed_ms);
    try std.testing.expectEqual(@as(f64, 0.0), s0.live_tps);

    // 2. Begin prefill: elapsed ticks up before the first chunk completes, tps stays 0.
    store.beginPrefill(40419, 10240, 10_000);
    const s1 = store.liveSnapshot(10_500);
    try std.testing.expectEqual(Phase.prefilling, s1.phase);
    try std.testing.expectEqual(@as(u32, 0), s1.prefill_done);
    try std.testing.expectEqual(@as(u32, 40419), s1.prefill_total);
    try std.testing.expectEqual(@as(u32, 10240), s1.cached_tokens);
    try std.testing.expectEqual(@as(u32, 0), s1.decode_tokens);
    try std.testing.expectEqual(@as(u64, 500), s1.elapsed_ms);
    try std.testing.expectEqual(@as(f64, 0.0), s1.live_tps);

    // 3. Update prefill after chunks: live_tps uses measured chunk window while elapsed advances.
    store.updatePrefill(12288, 20_000);
    const s2 = store.liveSnapshot(20_500);
    try std.testing.expectEqual(Phase.prefilling, s2.phase);
    try std.testing.expectEqual(@as(u32, 12288), s2.prefill_done);
    try std.testing.expectEqual(@as(u32, 40419), s2.prefill_total);
    try std.testing.expectEqual(@as(u32, 10240), s2.cached_tokens);
    try std.testing.expectEqual(@as(u64, 10_500), s2.elapsed_ms);
    try std.testing.expectApproxEqAbs(@as(f64, 1228.8), s2.live_tps, 1e-6);

    // 4. Transition to decoding: timer resets to decode start, prefill_done snaps to total.
    store.beginDecode(35_000);
    const s3 = store.liveSnapshot(35_200);
    try std.testing.expectEqual(Phase.decoding, s3.phase);
    try std.testing.expectEqual(@as(u32, 40419), s3.prefill_done);
    try std.testing.expectEqual(@as(u32, 40419), s3.prefill_total);
    try std.testing.expectEqual(@as(u32, 10240), s3.cached_tokens);
    try std.testing.expectEqual(@as(u32, 0), s3.decode_tokens);
    try std.testing.expectEqual(@as(u64, 200), s3.elapsed_ms);
    try std.testing.expectEqual(@as(f64, 0.0), s3.live_tps);

    // 5. Update decode steps: live_tps reflects decode throughput.
    store.updateDecode(120, 36_200);
    const s4 = store.liveSnapshot(36_200);
    try std.testing.expectEqual(Phase.decoding, s4.phase);
    try std.testing.expectEqual(@as(u32, 120), s4.decode_tokens);
    try std.testing.expectEqual(@as(u64, 1_200), s4.elapsed_ms);
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), s4.live_tps, 1e-6);

    // 6. Finish live: returns cleanly to idle with all fields cleared.
    store.finishLive();
    const s5 = store.liveSnapshot(40_000);
    try std.testing.expectEqual(Phase.idle, s5.phase);
    try std.testing.expectEqual(@as(u32, 0), s5.prefill_done);
    try std.testing.expectEqual(@as(u32, 0), s5.prefill_total);
    try std.testing.expectEqual(@as(u32, 0), s5.cached_tokens);
    try std.testing.expectEqual(@as(u32, 0), s5.decode_tokens);
    try std.testing.expectEqual(@as(u64, 0), s5.elapsed_ms);
    try std.testing.expectEqual(@as(f64, 0.0), s5.live_tps);
}

test "MetricsStore.renderJson serializes live prefilling and decoding state" {
    const gpa = std.testing.allocator;
    var store = MetricsStore.init(std.testing.io);
    const t0 = nowMs(std.testing.io) - 2_000;

    // Prefilling phase JSON
    store.beginPrefill(32768, 8192, t0);
    store.updatePrefill(16384, t0 + 2_000);
    {
        const json = try store.renderJson(gpa, testServerSnapshot());
        defer gpa.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
        defer parsed.deinit();
        const live_obj = parsed.value.object.get("live").?.object;
        try std.testing.expectEqualStrings("prefilling", live_obj.get("phase").?.string);
        try std.testing.expectEqual(@as(i64, 16384), live_obj.get("prefill_done").?.integer);
        try std.testing.expectEqual(@as(i64, 32768), live_obj.get("prefill_total").?.integer);
        try std.testing.expectEqual(@as(i64, 8192), live_obj.get("cached_tokens").?.integer);
        try std.testing.expectEqual(@as(i64, 0), live_obj.get("decode_tokens").?.integer);
        try std.testing.expect(live_obj.get("elapsed_ms").?.integer >= 2_000);
        const tps = switch (live_obj.get("live_tps").?) {
            .float => |f| f,
            .integer => |i| @as(f64, @floatFromInt(i)),
            else => return error.TestUnexpectedResult,
        };
        try std.testing.expectApproxEqAbs(@as(f64, 8192.0), tps, 0.05);
    }

    // Decoding phase JSON
    store.beginDecode(t0);
    store.updateDecode(200, t0 + 2_000);
    {
        const json = try store.renderJson(gpa, testServerSnapshot());
        defer gpa.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
        defer parsed.deinit();
        const live_obj = parsed.value.object.get("live").?.object;
        try std.testing.expectEqualStrings("decoding", live_obj.get("phase").?.string);
        try std.testing.expectEqual(@as(i64, 32768), live_obj.get("prefill_done").?.integer);
        try std.testing.expectEqual(@as(i64, 32768), live_obj.get("prefill_total").?.integer);
        try std.testing.expectEqual(@as(i64, 8192), live_obj.get("cached_tokens").?.integer);
        try std.testing.expectEqual(@as(i64, 200), live_obj.get("decode_tokens").?.integer);
        try std.testing.expect(live_obj.get("elapsed_ms").?.integer >= 2_000);
        const tps = switch (live_obj.get("live_tps").?) {
            .float => |f| f,
            .integer => |i| @as(f64, @floatFromInt(i)),
            else => return error.TestUnexpectedResult,
        };
        try std.testing.expectApproxEqAbs(@as(f64, 100.0), tps, 0.05);
    }

    // Back to idle
    store.finishLive();
    {
        const json = try store.renderJson(gpa, testServerSnapshot());
        defer gpa.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
        defer parsed.deinit();
        const live_obj = parsed.value.object.get("live").?.object;
        try std.testing.expectEqualStrings("idle", live_obj.get("phase").?.string);
        try std.testing.expectEqual(@as(i64, 0), live_obj.get("decode_tokens").?.integer);
    }
}

test "MetricsStore live progress handles clock skew and direct decode" {
    var store = MetricsStore.init(std.testing.io);

    // Direct decode without prior beginPrefill keeps prefill counters at 0.
    store.beginDecode(5_000);
    const s0 = store.liveSnapshot(4_000); // now_ms behind start_ms (clock skew)
    try std.testing.expectEqual(Phase.decoding, s0.phase);
    try std.testing.expectEqual(@as(u32, 0), s0.prefill_done);
    try std.testing.expectEqual(@as(u32, 0), s0.prefill_total);
    try std.testing.expectEqual(@as(u64, 0), s0.elapsed_ms);
    try std.testing.expectEqual(@as(f64, 0.0), s0.live_tps);

    // Update at same ms as start falls back to now_ms - start_ms for live_tps.
    store.updateDecode(25, 5_000);
    const s1 = store.liveSnapshot(5_500);
    try std.testing.expectEqual(@as(u32, 25), s1.decode_tokens);
    try std.testing.expectEqual(@as(u64, 500), s1.elapsed_ms);
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), s1.live_tps, 1e-6);

    store.finishLive();
}

test "MetricsStore renderSlotsJson and renderPrometheus match alfred router contract" {
    const gpa = std.testing.allocator;
    var store = MetricsStore.init(std.testing.io);
    const t0 = nowMs(std.testing.io) - 1_000;

    store.beginPrefill(4096, 0, t0);
    store.updatePrefill(2048, t0 + 500);
    {
        const slots_json = try store.renderSlotsJson(gpa, testServerSnapshot());
        defer gpa.free(slots_json);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, slots_json, .{});
        defer parsed.deinit();
        const arr = parsed.value.array.items;
        try std.testing.expect(arr.len >= 1);
        const s0 = arr[0].object;
        try std.testing.expectEqual(@as(i64, 0), s0.get("id").?.integer);
        try std.testing.expectEqual(@as(i64, 1), s0.get("id_task").?.integer);
        try std.testing.expect(s0.get("is_processing").?.bool);
        try std.testing.expectEqual(@as(i64, 2048), s0.get("n_prompt_tokens_processed").?.integer);
        try std.testing.expectEqual(@as(i64, 0), s0.get("next_token").?.array.items[0].object.get("n_decoded").?.integer);
    }

    store.noteFallbackDecodeDelta(t0 + 1_000);
    store.noteFallbackDecodeDelta(t0 + 1_020);
    {
        const slots_json = try store.renderSlotsJson(gpa, testServerSnapshot());
        defer gpa.free(slots_json);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, slots_json, .{});
        defer parsed.deinit();
        const s0 = parsed.value.array.items[0].object;
        try std.testing.expect(s0.get("is_processing").?.bool);
        try std.testing.expectEqual(@as(i64, 4096), s0.get("n_prompt_tokens_processed").?.integer);
        try std.testing.expectEqual(@as(i64, 2), s0.get("next_token").?.array.items[0].object.get("n_decoded").?.integer);

        const prom = try store.renderPrometheus(gpa, testServerSnapshot());
        defer gpa.free(prom);
        try std.testing.expect(std.mem.find(u8, prom, "llamacpp:requests_processing ") != null);
        try std.testing.expect(std.mem.find(u8, prom, "llamacpp:prompt_tokens_total ") != null);
        try std.testing.expect(std.mem.find(u8, prom, "llamacpp:tokens_predicted_total ") != null);
        try std.testing.expect(std.mem.find(u8, prom, "llamacpp:n_decode_total ") != null);
        try std.testing.expect(std.mem.find(u8, prom, "llamacpp:prompt_tokens_seconds ") != null);
        try std.testing.expect(std.mem.find(u8, prom, "llamacpp:predicted_tokens_seconds ") != null);
        try std.testing.expect(std.mem.find(u8, prom, "neutrino_vram_used_mib ") != null);
    }

    store.finishLive();
}
