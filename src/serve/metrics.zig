//! Thread-safe in-memory metrics ring buffer for `neutrino-serve` (`GET /v1/metrics`
//! and `GET /metrics` live dashboard). Records per-request timings, MTP acceptance,
//! prefix cache hits, tool call counts, and VRAM telemetry.

const std = @import("std");
const openai = @import("openai.zig");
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

/// Fixed-capacity ring buffer of recent requests + lifetime counters.
pub const MetricsStore = struct {
    /// Maximum number of recent requests retained in the ring buffer.
    pub const capacity: usize = 200;

    io: std.Io,
    mu: std.Io.Mutex = .init,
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
        const uptime_s: f64 = @as(f64, @floatFromInt(@max(@as(i64, 0), nowMs(self.io) - self.start_ms))) / 1000.0;
        self.mu.unlock(self.io);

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
                "\"elastic_enabled\":{},\"auto_vram\":{},\"moe_vram_mib\":{d}," ++
                "\"moe_resident_pct\":{d:.1},\"moe_hit_rate\":{d:.4},\"moe_policy\":\"{s}\"," ++
                "\"aux_vram_mib\":{d},\"aux_pinned_mib\":{d},\"prefetch_hits\":{d},\"prefetch_wasted\":{d}",
            .{
                uptime_s,                  srv.max_ctx,             srv.prefill_rows,
                srv.vram_used_mib,         srv.vram_total_mib,      srv.active_slots,
                srv.max_slots,             srv.queued_requests,     srv.kv_used_tokens,
                srv.kv_total_tokens,       srv.shared_prefix_pages, srv.aggregate_decode_tps,
                srv.aggregate_prefill_tps, srv.elastic_enabled,     srv.auto_vram,
                srv.moe_vram_mib,          srv.moe_resident_pct,    srv.moe_hit_rate,
                srv.moe_policy,            srv.aux_vram_mib,        srv.aux_pinned_mib,
                srv.prefetch_hits,         srv.prefetch_wasted,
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
};

fn percentile(sorted: []const f64, p: f64) f64 {
    if (sorted.len == 0) return 0.0;
    const idx_f = p * @as(f64, @floatFromInt(sorted.len - 1));
    const idx: usize = @intFromFloat(@round(idx_f));
    return sorted[@min(idx, sorted.len - 1)];
}

fn nowMs(io: std.Io) i64 {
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
}
