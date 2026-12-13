//! OpenAI-compatible HTTP/1.1 + SSE server for `Qwen4Session`.
//!
//! Endpoints:
//! - `GET /health` — liveness, model name, max context, and VRAM usage.
//! - `GET /v1/models` — OpenAI model list (`qwen4-35b-a3b`).
//! - `POST /v1/chat/completions` — chat completions with optional SSE streaming
//!   and `reasoning_content` / `content` split.
//! - `POST /v1/completions` — raw prompt completions with optional SSE streaming.
//! - `OPTIONS *` — CORS preflight for browser / OpenWebUI clients.

const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const spec_mod = @import("spec.zig");
const session = @import("session.zig");
const scheduler = @import("scheduler.zig");
const elastic_moe = @import("elastic_moe.zig");
const page_cache = @import("page_cache.zig");
const disk_cache = @import("disk_cache.zig");
const tool_call = @import("tool_call.zig");
const metrics = @import("metrics.zig");

const Allocator = std.mem.Allocator;

/// Maximum accepted HTTP request body size (32 MiB, sized for base64 multimodal screenshots).
const max_body_bytes: usize = 32 << 20;

/// Public model identifier advertised by `/v1/models` and responses.
pub const model_id: []const u8 = spec_mod.default.model_id;

/// Embedded zero-dependency single-file Web UI served on `GET /`.
pub const ui_html: []const u8 = @embedFile("ui.html");

/// Embedded live metrics dashboard served on `GET /metrics`.
pub const metrics_html: []const u8 = @embedFile("metrics.html");

/// Errors returned while starting or running the HTTP server.
pub const Error = error{
    OutOfMemory,
    InvalidAddress,
} || std.Io.net.IpAddress.ListenError;

/// Configuration for the HTTP listener.
pub const Config = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8081,
    default_reasoning_effort: tokenizer.ReasoningEffort = .high,
    /// Enable proactive VRAM Auto-Guard (`--auto-vram`, `#29`): monitors card
    /// VRAM every 200 ms and adapts elastic MoE slabs to keep total card VRAM
    /// right below `vram_high_water_mib`.
    auto_vram: bool = false,
    vram_high_water_mib: u64 = 22_000,
    vram_low_water_mib: u64 = 21_200,
    vram_step_mib: u64 = 520,
    vram_grow_cooldown_ms: u64 = 2_000,
    /// Optional directory serving `ui.html` and `metrics.html` directly from disk
    /// for 0-second UI iteration (`--ui-dir`, `#63`). Falls back to embedded HTML.
    ui_dir: ?[]const u8 = null,
    /// Optional Bearer token required on all `/v1/*` endpoints (`--api-key`, `#44`).
    api_key: ?[]const u8 = null,
    /// Hard safety cap on card VRAM ceiling writable via `/v1/vram/budget` (`#44`).
    max_vram_ceiling_mib: u64 = 22 * 1024,
    /// Maximum concurrent live TCP connections in multi-client mode (`#50`).
    max_connections: u32 = 64,
    /// Socket read timeout in seconds for idle/slow clients (`#50`).
    read_timeout_sec: u32 = 30,
};

const cors_headers = [_]std.http.Header{
    .{ .name = "access-control-allow-origin", .value = "*" },
    .{ .name = "access-control-allow-methods", .value = "GET, POST, DELETE, OPTIONS" },
    .{ .name = "access-control-allow-headers", .value = "content-type, authorization" },
};

const json_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
};

/// Same-origin JSON headers (no wildcard CORS) for state-changing control routes
/// (`/v1/vram/budget`, `/v1/sessions*`, `#44`).
const control_json_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
};

const html_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "text/html; charset=utf-8" },
    .{ .name = "cache-control", .value = "no-cache" },
};

const sse_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
    .{ .name = "cache-control", .value = "no-cache" },
    .{ .name = "x-accel-buffering", .value = "no" },
};

const ToolCallFunctionJson = struct {
    name: []const u8,
    arguments: ?std.json.Value = null,
};

const ToolCallJson = struct {
    id: ?[]const u8 = null,
    type: ?[]const u8 = null,
    function: ToolCallFunctionJson,
};

const MessageJson = struct {
    role: []const u8,
    content: ?std.json.Value = null,
    reasoning_content: ?[]const u8 = null,
    tool_calls: ?[]const ToolCallJson = null,
    tool_call_id: ?[]const u8 = null,
    name: ?[]const u8 = null,
};

/// Parsed OpenAI `/v1/chat/completions` request payload.
pub const ChatRequest = struct {
    model: ?[]const u8 = null,
    messages: []const MessageJson,
    tools: ?[]const std.json.Value = null,
    tool_choice: ?std.json.Value = null,
    max_tokens: ?u32 = null,
    max_completion_tokens: ?u32 = null,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    stream: ?bool = null,
    reasoning_effort: ?[]const u8 = null,
    enable_thinking: ?bool = null,
    seed: ?u64 = null,
    stop: ?std.json.Value = null,
    /// Optional persistent session ID (`#28`) to continue from (delta tokens only).
    session_id: ?scheduler.SessionId = null,
    /// Optional cache namespace identifier (`#69`) for `/v1/cache/*` lifecycle control.
    cache_namespace: ?[]const u8 = null,
    /// Harness alias for `cache_namespace` (e.g. Pi / tau, `#69`).
    session_key: ?[]const u8 = null,
    /// Optional prefix cache policy (`"normal"`, `"ephemeral"`, `"pin"`, `#69`).
    cache_policy: ?[]const u8 = null,
};

/// Parsed OpenAI `/v1/completions` request payload.
pub const CompletionRequest = struct {
    model: ?[]const u8 = null,
    prompt: []const u8,
    max_tokens: ?u32 = null,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    stream: ?bool = null,
    seed: ?u64 = null,
    stop: ?std.json.Value = null,
    /// Optional persistent session ID (`#28`) to continue from (delta prompt only).
    session_id: ?scheduler.SessionId = null,
    /// Optional cache namespace identifier (`#69`) for `/v1/cache/*` lifecycle control.
    cache_namespace: ?[]const u8 = null,
    /// Harness alias for `cache_namespace` (`#69`).
    session_key: ?[]const u8 = null,
    /// Optional prefix cache policy (`"normal"`, `"ephemeral"`, `"pin"`, `#69`).
    cache_policy: ?[]const u8 = null,
};

/// Parsed `POST /v1/cache/pin` request payload (`#69`).
pub const CachePinRequest = struct {
    namespace: []const u8,
    pinned: ?bool = null,
};

/// Parsed `POST /v1/sessions` payload (creates a persistent branchable session).
pub const CreateSessionRequest = struct {
    prompt: ?[]const u8 = null,
    messages: ?[]const MessageJson = null,
    reasoning_effort: ?[]const u8 = null,
    enable_thinking: ?bool = null,
};

/// Parsed `POST /v1/sessions/merge` payload (Longest-Branch CoW + Exact Delta Replay).
pub const MergeSessionsRequest = struct {
    session_ids: []const scheduler.SessionId,
    separator: ?[]const u8 = null,
};

/// Parsed `POST /v1/vram/budget` payload (`#22` dynamic elastic MoE VRAM resize).
pub const VramBudgetRequest = struct {
    /// Target MoE VRAM budget in MiB (`0..16640`). Mutually optional with `free_mib` / `vram_ceiling_mib`.
    moe_vram_mib: ?u64 = null,
    /// Convenience: target MiB of MoE VRAM to free relative to full `16,640 MiB`.
    free_mib: ?u64 = null,
    /// Target maximum total GPU card VRAM in MiB (Auto-Guard adapts MoE slabs to stay under this ceiling).
    vram_ceiling_mib: ?u64 = null,
    /// Dynamically toggle proactive Auto-Guard VRAM adaptation on or off.
    auto_vram: ?bool = null,
    /// Optional cache policy override (`auto`, `wtinylfu`, `decay_lfu`, `lru`, `pinned`).
    policy: ?[]const u8 = null,
    /// When growing, hydrate newly allocated slabs synchronously before returning.
    sync_hydrate: ?bool = null,
};

/// Maximum number of user-supplied stop sequences honored per request.
const max_stop_sequences: usize = 8;

/// Extracts up to `max_stop_sequences` non-empty UTF-8 stop strings from an
/// OpenAI `stop` field (either a single JSON string or a JSON array of strings).
pub fn extractStopSequences(val: ?std.json.Value, out: *[max_stop_sequences][]const u8) []const []const u8 {
    const v = val orelse return &.{};
    var count: usize = 0;
    switch (v) {
        .string => |s| {
            if (s.len > 0) {
                out[0] = s;
                count = 1;
            }
        },
        .array => |arr| {
            for (arr.items) |item| {
                if (count >= max_stop_sequences) break;
                switch (item) {
                    .string => |s| {
                        if (s.len > 0) {
                            out[count] = s;
                            count += 1;
                        }
                    },
                    else => {},
                }
            }
        },
        else => {},
    }
    return out[0..count];
}

/// Live server telemetry returned by `GET /health`.
pub const TelemetrySnapshot = struct {
    max_ctx: u32,
    prefill_rows: u32,
    vram_used_mib: u64,
    vram_total_mib: u64,
    active_slots: u32 = 0,
    max_slots: u32 = 1,
    queued_requests: u32 = 0,
    kv_used_tokens: u64 = 0,
    kv_total_tokens: u64 = 0,
    shared_prefix_pages: u32 = 0,
    aggregate_decode_tps: f64 = 0.0,
    elastic_enabled: bool = false,
    auto_vram: bool = false,
    vram_ceiling_mib: u64 = 22_000,
    moe_vram_mib: u64 = 0,
    moe_resident_pct: f64 = 100.0,
    moe_hit_rate: f64 = 1.0,
    moe_policy: elastic_moe.Policy = .auto,
    vision_enabled: bool = false,
};

const DeltaItem = struct {
    kind: session.DeltaKind,
    text: []u8,
};

/// Thread-safe, ref-counted per-request delta channel bridging an HTTP worker
/// thread and the GPU `ContinuousScheduler` thread.
const Channel = struct {
    ref_count: std.atomic.Value(u32) = .init(2),
    cancelled: std.atomic.Value(bool) = .init(false),
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    queue: std.ArrayListUnmanaged(DeltaItem) = .empty,
    done: bool = false,
    err: ?session.Error = null,
    stats: session.GenerateStats = .{},

    fn release(self: *Channel, gpa: Allocator) void {
        if (self.ref_count.fetchSub(1, .acq_rel) == 1) {
            for (self.queue.items) |item| gpa.free(item.text);
            self.queue.deinit(gpa);
            gpa.destroy(self);
        }
    }

    fn pushDelta(self: *Channel, gpa: Allocator, io: std.Io, kind: session.DeltaKind, text: []const u8) session.Error!void {
        if (self.cancelled.load(.acquire)) return;
        const copy = gpa.dupe(u8, text) catch return error.OutOfMemory;
        self.mu.lockUncancelable(io);
        self.queue.append(gpa, .{ .kind = kind, .text = copy }) catch {
            self.mu.unlock(io);
            gpa.free(copy);
            return error.OutOfMemory;
        };
        self.cond.signal(io);
        self.mu.unlock(io);
    }

    fn finish(self: *Channel, io: std.Io, stats: session.GenerateStats, err: ?session.Error) void {
        self.mu.lockUncancelable(io);
        self.stats = stats;
        self.err = err;
        self.done = true;
        self.cond.signal(io);
        self.mu.unlock(io);
    }
};

const Submission = struct {
    channel: *Channel,
    prompt_ids: []u32,
    opts: session.GenerateOptions,
    owned_stops: [][]u8,
    raw_images: []vision.RgbImage = &.{},
    session_id: ?scheduler.SessionId = null,

    fn freeOwned(self: *Submission, gpa: Allocator) void {
        gpa.free(self.prompt_ids);
        for (self.owned_stops) |s| gpa.free(s);
        if (self.owned_stops.len > 0) gpa.free(self.owned_stops);
        for (self.raw_images) |*img| img.deinit(gpa);
        if (self.raw_images.len > 0) gpa.free(self.raw_images);
    }
};

const ControlOp = union(enum) {
    list_sessions,
    create_session: []const u32,
    fork_session: scheduler.SessionId,
    merge_sessions: struct {
        ids: []const scheduler.SessionId,
        sep: []const u32,
    },
    delete_session: scheduler.SessionId,
    get_vram_budget,
    set_vram_budget: struct {
        target_moe_mib: ?u64,
        vram_ceiling_mib: ?u64,
        auto_vram: ?bool,
        policy: ?elastic_moe.Policy,
        sync_hydrate: bool,
    },
    get_cache_stats,
    evict_cache_namespace: u64,
    pin_cache_namespace: struct {
        ns_hash: u64,
        pinned: bool,
    },
};

const ControlResult = union(enum) {
    none,
    list: []scheduler.SessionInfo,
    created: scheduler.SessionInfo,
    forked: scheduler.ForkResult,
    merged: scheduler.MergeResult,
    deleted,
    vram_stats: ?elastic_moe.Stats,
    vram_budget: elastic_moe.BudgetResult,
    cache_stats: scheduler.CacheStats,
    cache_evicted: scheduler.CacheEvictResult,
    cache_pinned: scheduler.CachePinResult,
    err: scheduler.Error,
};

const ControlRequest = struct {
    op: ControlOp,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    result: ControlResult = .none,
};

const ActiveEntry = struct {
    sched_id: scheduler.RequestId,
    channel: *Channel,
    owned_stops: [][]u8,
    hub: *MultiClientHub,

    fn sink(self: *ActiveEntry) session.DeltaSink {
        return .{ .ctx = self, .emitFn = onDelta };
    }

    fn onDelta(ctx: *anyopaque, kind: session.DeltaKind, text: []const u8) session.Error!void {
        const self: *ActiveEntry = @ptrCast(@alignCast(ctx));
        return self.channel.pushDelta(self.hub.gpa, self.hub.io, kind, text);
    }

    fn freeStops(self: *ActiveEntry, gpa: Allocator) void {
        for (self.owned_stops) |s| gpa.free(s);
        if (self.owned_stops.len > 0) gpa.free(self.owned_stops);
    }
};

/// Shared coordinator between the HTTP accept/worker threads and the GPU
/// `ContinuousScheduler` thread.
const MultiClientHub = struct {
    gpa: Allocator,
    io: std.Io,
    sched: *scheduler.ContinuousScheduler,
    config: Config,
    req_seq: std.atomic.Value(u64) = .init(0),
    active_connections: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(bool) = .init(false),
    auto_vram_tick_pending: std.atomic.Value(bool) = .init(false),
    auto_vram_enabled: bool = false,
    vram_ceiling_mib: u64 = 22_000,
    low_water_since: ?std.Io.Timestamp = null,

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    inbox: std.ArrayListUnmanaged(Submission) = .empty,
    control_inbox: std.ArrayListUnmanaged(*ControlRequest) = .empty,

    telemetry_mu: std.Io.Mutex = .init,
    telemetry: TelemetrySnapshot,
    metrics_store: metrics.MetricsStore,

    fn init(gpa: Allocator, io: std.Io, sched: *scheduler.ContinuousScheduler, config: Config) MultiClientHub {
        const ps = sched.poolStats();
        const es = sched.elasticStats();
        return .{
            .gpa = gpa,
            .io = io,
            .sched = sched,
            .config = config,
            .auto_vram_enabled = config.auto_vram and es != null,
            .vram_ceiling_mib = config.vram_high_water_mib,
            .metrics_store = metrics.MetricsStore.init(io),
            .telemetry = .{
                .max_ctx = scheduler.ContinuousScheduler.max_ctx,
                .prefill_rows = scheduler.ContinuousScheduler.max_prefill_rows,
                .vram_used_mib = ps.vram_used_mib,
                .vram_total_mib = ps.vram_total_mib,
                .active_slots = ps.active_slots,
                .max_slots = ps.max_slots,
                .queued_requests = 0,
                .kv_used_tokens = @as(u64, ps.used_pages) * page_cache.page_size,
                .kv_total_tokens = @as(u64, ps.total_pages) * page_cache.page_size,
                .shared_prefix_pages = ps.radix_cached_pages,
                .aggregate_decode_tps = 0.0,
                .elastic_enabled = es != null,
                .auto_vram = config.auto_vram and es != null,
                .vram_ceiling_mib = config.vram_high_water_mib,
                .moe_vram_mib = if (es) |s| s.vram_moe_mib else 0,
                .moe_resident_pct = if (es) |s| 100.0 * @as(f64, @floatFromInt(s.allocated_slabs)) / @as(f64, @floatFromInt(s.max_slabs)) else 100.0,
                .moe_hit_rate = if (es) |s| s.hit_rate else 1.0,
                .moe_policy = if (es) |s| s.active_policy else .auto,
                .vision_enabled = sched.hasVision(),
            },
        };
    }

    fn deinit(self: *MultiClientHub) void {
        for (self.inbox.items) |*sub| {
            sub.freeOwned(self.gpa);
            sub.channel.release(self.gpa);
        }
        self.inbox.deinit(self.gpa);
        self.control_inbox.deinit(self.gpa);
    }

    fn runControl(self: *MultiClientHub, op: ControlOp) ControlResult {
        var req: ControlRequest = .{ .op = op };
        self.mu.lockUncancelable(self.io);
        self.control_inbox.append(self.gpa, &req) catch {
            self.mu.unlock(self.io);
            return .{ .err = error.OutOfMemory };
        };
        self.cond.signal(self.io);
        self.mu.unlock(self.io);

        req.mu.lockUncancelable(self.io);
        while (!req.done) {
            req.cond.waitUncancelable(self.io, &req.mu);
        }
        const res = req.result;
        req.mu.unlock(self.io);
        return res;
    }

    fn snapshotTelemetry(self: *MultiClientHub) TelemetrySnapshot {
        self.telemetry_mu.lockUncancelable(self.io);
        defer self.telemetry_mu.unlock(self.io);
        return self.telemetry;
    }

    fn updateTelemetry(self: *MultiClientHub, queued: u32, agg_tps: f64) void {
        const ps = self.sched.poolStats();
        const es = self.sched.elasticStats();
        self.telemetry_mu.lockUncancelable(self.io);
        self.telemetry = .{
            .max_ctx = scheduler.ContinuousScheduler.max_ctx,
            .prefill_rows = scheduler.ContinuousScheduler.max_prefill_rows,
            .vram_used_mib = ps.vram_used_mib,
            .vram_total_mib = ps.vram_total_mib,
            .active_slots = ps.active_slots,
            .max_slots = ps.max_slots,
            .queued_requests = queued,
            .kv_used_tokens = @as(u64, ps.used_pages) * page_cache.page_size,
            .kv_total_tokens = @as(u64, ps.total_pages) * page_cache.page_size,
            .shared_prefix_pages = ps.radix_cached_pages,
            .aggregate_decode_tps = agg_tps,
            .elastic_enabled = es != null,
            .auto_vram = self.auto_vram_enabled and es != null,
            .vram_ceiling_mib = self.vram_ceiling_mib,
            .moe_vram_mib = if (es) |s| s.vram_moe_mib else 0,
            .moe_resident_pct = if (es) |s| 100.0 * @as(f64, @floatFromInt(s.allocated_slabs)) / @as(f64, @floatFromInt(s.max_slabs)) else 100.0,
            .moe_hit_rate = if (es) |s| s.hit_rate else 1.0,
            .moe_policy = if (es) |s| s.active_policy else .auto,
            .vision_enabled = self.sched.hasVision(),
        };
        self.telemetry_mu.unlock(self.io);
    }

    fn computeTargetMoeForCeiling(self: *MultiClientHub, ceiling_mib: u64, es: elastic_moe.Stats) u64 {
        const mi = cuda.memInfo() catch return es.vram_moe_mib;
        const card_used_mib = mi.used() >> 20;
        self.sched.vram_used_mib = card_used_mib;
        self.sched.vram_total_mib = mi.total >> 20;

        const headroom_mib: u64 = 384;
        const target_card_mib = if (ceiling_mib > headroom_mib) ceiling_mib - headroom_mib else 0;
        const max_moe_mib: u64 = elastic_moe.host_mirror_bytes >> 20;
        const slab_mib: u64 = elastic_moe.slab_bytes >> 20;

        if (card_used_mib > target_card_mib) {
            const raw_excess = card_used_mib - target_card_mib;
            const excess = ((raw_excess + slab_mib - 1) / slab_mib) * slab_mib;
            return if (excess >= es.vram_moe_mib) 0 else es.vram_moe_mib - excess;
        }
        const headroom = target_card_mib - card_used_mib;
        return @min(max_moe_mib, es.vram_moe_mib + headroom);
    }

    fn applyVramControl(
        self: *MultiClientHub,
        req_b: anytype,
    ) scheduler.Error!elastic_moe.BudgetResult {
        const es = self.sched.elasticStats() orelse return error.ElasticVramNotEnabled;
        const hard_ceil = @max(@as(u64, 4096), self.config.max_vram_ceiling_mib);
        if (req_b.vram_ceiling_mib) |ceil| {
            // Clamp against the server's configured VRAM safety ceiling (#44).
            self.vram_ceiling_mib = std.math.clamp(ceil, @as(u64, 4096), hard_ceil);
            self.auto_vram_enabled = req_b.auto_vram orelse true;
            self.low_water_since = null;
            const target_moe = self.computeTargetMoeForCeiling(self.vram_ceiling_mib, es);
            return self.sched.setVramBudget(target_moe, req_b.policy, req_b.sync_hydrate);
        }
        if (req_b.target_moe_mib) |manual_moe| {
            self.auto_vram_enabled = req_b.auto_vram orelse false;
            self.low_water_since = null;
            // Clamp manual growth so total card VRAM cannot exceed `max_vram_ceiling_mib` (#44).
            const safe_moe = blk: {
                const mi = cuda.memInfo() catch break :blk manual_moe;
                const card_used_mib = mi.used() >> 20;
                if (card_used_mib >= hard_ceil) {
                    const excess = card_used_mib - hard_ceil;
                    const max_allowed = if (excess >= es.vram_moe_mib) 0 else es.vram_moe_mib - excess;
                    break :blk @min(manual_moe, max_allowed);
                }
                const headroom = hard_ceil - card_used_mib;
                break :blk @min(manual_moe, es.vram_moe_mib + headroom);
            };
            return self.sched.setVramBudget(safe_moe, req_b.policy, req_b.sync_hydrate);
        }
        if (req_b.auto_vram) |en| {
            self.auto_vram_enabled = en;
            self.low_water_since = null;
            if (en) {
                const target_moe = self.computeTargetMoeForCeiling(self.vram_ceiling_mib, es);
                return self.sched.setVramBudget(target_moe, req_b.policy, req_b.sync_hydrate);
            }
        }
        return self.sched.setVramBudget(es.vram_moe_mib, req_b.policy, req_b.sync_hydrate);
    }

    fn handleAutoVramTick(self: *MultiClientHub, ema_decode_tps: f64) void {
        const es = self.sched.elasticStats() orelse return;
        const mi = cuda.memInfo() catch return;
        const card_used_mib = mi.used() >> 20;
        self.sched.vram_used_mib = card_used_mib;
        self.sched.vram_total_mib = mi.total >> 20;

        if (!self.auto_vram_enabled) {
            self.updateTelemetry(0, ema_decode_tps);
            return;
        }

        const slab_mib: u64 = elastic_moe.slab_bytes >> 20;
        const headroom_mib: u64 = 384;
        const ceiling_mib = self.vram_ceiling_mib;
        const target_card_mib = if (ceiling_mib > headroom_mib) ceiling_mib - headroom_mib else 0;
        const low_water_mib = if (target_card_mib > 4 * slab_mib) target_card_mib - 4 * slab_mib else 0;

        if (card_used_mib > ceiling_mib and es.allocated_slabs > 0) {
            // Pressure detected: shrink precisely enough slabs to land at `target_card_mib`.
            const excess = card_used_mib - target_card_mib;
            const drop = @max(slab_mib, ((excess + slab_mib - 1) / slab_mib) * slab_mib);
            const next_mib = if (drop >= es.vram_moe_mib) 0 else es.vram_moe_mib - drop;
            if (self.sched.setVramBudget(next_mib, null, false)) |br| {
                std.debug.print(
                    "[auto-vram] shrink (ceil={d} MiB): card={d} MiB -> moe={d} MiB ({d}/160 slabs) in {d:.1} ms\n",
                    .{ ceiling_mib, card_used_mib, br.actual_moe_mib, br.allocated_slabs, br.elapsed_ms },
                );
            } else |err| {
                std.log.warn("auto-vram shrink failed: {t}", .{err});
            }
            self.low_water_since = null;
            self.updateTelemetry(0, ema_decode_tps);
            return;
        }

        if (card_used_mib < low_water_mib and es.allocated_slabs < es.max_slabs) {
            const now = std.Io.Timestamp.now(self.io, .awake);
            if (self.low_water_since) |since| {
                const elapsed_ms: u64 = @intCast(@divTrunc(@max(@as(i96, 0), since.untilNow(self.io, .awake).toNanoseconds()), std.time.ns_per_ms));
                if (elapsed_ms >= self.config.vram_grow_cooldown_ms) {
                    const headroom = if (target_card_mib > card_used_mib) target_card_mib - card_used_mib else 0;
                    const add = @min(headroom, self.config.vram_step_mib);
                    if (add >= slab_mib) {
                        const next_mib = es.vram_moe_mib + add;
                        if (self.sched.setVramBudget(next_mib, null, false)) |br| {
                            std.debug.print(
                                "[auto-vram] grow (ceil={d} MiB): card={d} MiB -> moe={d} MiB ({d}/160 slabs, async hydrate) in {d:.1} ms\n",
                                .{ ceiling_mib, card_used_mib, br.actual_moe_mib, br.allocated_slabs, br.elapsed_ms },
                            );
                        } else |err| {
                            std.log.warn("auto-vram grow failed: {t}", .{err});
                        }
                        self.low_water_since = now;
                        self.updateTelemetry(0, ema_decode_tps);
                    }
                }
            } else {
                self.low_water_since = now;
            }
        } else {
            self.low_water_since = null;
        }
        self.updateTelemetry(0, ema_decode_tps);
    }

    fn generate(
        self: *MultiClientHub,
        prompt_ids: []const u32,
        opts: session.GenerateOptions,
        sink: ?session.DeltaSink,
        session_id: ?scheduler.SessionId,
        raw_images: []vision.RgbImage,
    ) session.Error!session.GenerateStats {
        const ch = self.gpa.create(Channel) catch return error.OutOfMemory;
        ch.* = .{};
        defer ch.release(self.gpa);

        const prompt_copy = self.gpa.dupe(u32, prompt_ids) catch {
            ch.release(self.gpa);
            return error.OutOfMemory;
        };
        var owned_stops: [][]u8 = &.{};
        if (opts.stop_sequences.len > 0) {
            owned_stops = self.gpa.alloc([]u8, opts.stop_sequences.len) catch {
                self.gpa.free(prompt_copy);
                ch.release(self.gpa);
                return error.OutOfMemory;
            };
            @memset(owned_stops, &.{});
            for (opts.stop_sequences, 0..) |s, i| {
                owned_stops[i] = self.gpa.dupe(u8, s) catch {
                    for (owned_stops[0..i]) |prev| self.gpa.free(prev);
                    self.gpa.free(owned_stops);
                    self.gpa.free(prompt_copy);
                    ch.release(self.gpa);
                    return error.OutOfMemory;
                };
            }
        }
        // Take ownership of raw_images by copying the slice header + pixels into hub-owned slice.
        var owned_imgs: []vision.RgbImage = &.{};
        if (raw_images.len > 0) {
            owned_imgs = self.gpa.dupe(vision.RgbImage, raw_images) catch {
                for (owned_stops) |s| self.gpa.free(s);
                if (owned_stops.len > 0) self.gpa.free(owned_stops);
                self.gpa.free(prompt_copy);
                ch.release(self.gpa);
                return error.OutOfMemory;
            };
        }

        var owned_opts = opts;
        owned_opts.stop_sequences = owned_stops;

        self.mu.lockUncancelable(self.io);
        self.inbox.append(self.gpa, .{
            .channel = ch,
            .prompt_ids = prompt_copy,
            .opts = owned_opts,
            .owned_stops = owned_stops,
            .raw_images = owned_imgs,
            .session_id = session_id,
        }) catch {
            self.mu.unlock(self.io);
            if (owned_imgs.len > 0) self.gpa.free(owned_imgs);
            for (owned_stops) |s| self.gpa.free(s);
            if (owned_stops.len > 0) self.gpa.free(owned_stops);
            self.gpa.free(prompt_copy);
            ch.release(self.gpa);
            return error.OutOfMemory;
        };
        // Ownership of each pixel buffer has transferred into `self.inbox`.
        for (raw_images) |*img| img.pixels = &.{};
        self.cond.signal(self.io);
        self.mu.unlock(self.io);

        // Stream deltas to the HTTP client as soon as each GPU step emits them.
        var local_batch: std.ArrayListUnmanaged(DeltaItem) = .empty;
        defer {
            for (local_batch.items) |item| {
                if (item.text.len > 0) self.gpa.free(item.text);
            }
            local_batch.deinit(self.gpa);
        }

        while (true) {
            ch.mu.lockUncancelable(self.io);
            while (ch.queue.items.len == 0 and !ch.done) {
                ch.cond.waitUncancelable(self.io, &ch.mu);
            }
            const is_done = ch.done;
            const final_err = ch.err;
            const final_stats = ch.stats;
            // Swap queued items into our thread-local batch so we never hold `ch.mu` during TCP I/O.
            const tmp = local_batch;
            local_batch = ch.queue;
            ch.queue = tmp;
            ch.queue.clearRetainingCapacity();
            ch.mu.unlock(self.io);

            for (local_batch.items) |*item| {
                const text = item.text;
                item.text = &.{};
                defer self.gpa.free(text);
                if (sink) |s| {
                    s.emit(item.kind, text) catch |err| {
                        // Client disconnected (`BrokenPipe` / `CallbackFailed`): cancel immediately.
                        ch.cancelled.store(true, .release);
                        self.mu.lockUncancelable(self.io);
                        self.cond.signal(self.io);
                        self.mu.unlock(self.io);
                        return err;
                    };
                }
            }
            local_batch.clearRetainingCapacity();

            if (is_done) {
                if (final_err) |e| return e;
                return final_stats;
            }
        }
    }

    fn runSchedulerLoop(self: *MultiClientHub) void {
        var active: std.ArrayListUnmanaged(*ActiveEntry) = .empty;
        defer {
            for (active.items) |entry| {
                self.sched.cancel(entry.sched_id);
                self.sched.reapFinished(entry.sched_id);
                entry.channel.finish(self.io, .{}, error.CallbackFailed);
                entry.freeStops(self.gpa);
                entry.channel.release(self.gpa);
                self.gpa.destroy(entry);
            }
            active.deinit(self.gpa);
        }

        var local_inbox: std.ArrayListUnmanaged(Submission) = .empty;
        defer local_inbox.deinit(self.gpa);
        var local_ctrl: std.ArrayListUnmanaged(*ControlRequest) = .empty;
        defer local_ctrl.deinit(self.gpa);

        var ema_decode_tps: f64 = 0.0;
        var idle_steps: u32 = 0;

        while (!self.stopping.load(.acquire)) {
            // 1. Drain newly submitted requests and control RPCs (blocking only when idle).
            self.mu.lockUncancelable(self.io);
            while (self.inbox.items.len == 0 and
                self.control_inbox.items.len == 0 and
                !self.auto_vram_tick_pending.load(.acquire) and
                !self.sched.hasPending() and
                !self.stopping.load(.acquire))
            {
                self.cond.waitUncancelable(self.io, &self.mu);
            }
            const swapped = local_inbox;
            local_inbox = self.inbox;
            self.inbox = swapped;
            self.inbox.clearRetainingCapacity();

            const swapped_ctrl = local_ctrl;
            local_ctrl = self.control_inbox;
            self.control_inbox = swapped_ctrl;
            self.control_inbox.clearRetainingCapacity();
            self.mu.unlock(self.io);

            // 1a. Run proactive Auto-Guard VRAM check if signaled by the watchdog thread.
            if (self.auto_vram_tick_pending.swap(false, .acq_rel)) {
                self.handleAutoVramTick(ema_decode_tps);
            }

            // 1a. Execute any pending session control RPCs (`create`/`fork`/`merge`/`delete`/`list`).
            for (local_ctrl.items) |ctrl| {
                const res: ControlResult = switch (ctrl.op) {
                    .list_sessions => if (self.sched.listSessions(self.gpa)) |list| .{ .list = list } else |err| .{ .err = err },
                    .create_session => |toks| if (self.sched.createSession(toks)) |info| .{ .created = info } else |err| .{ .err = err },
                    .fork_session => |sid| if (self.sched.forkSession(sid)) |fr| .{ .forked = fr } else |err| .{ .err = err },
                    .merge_sessions => |m| if (self.sched.mergeSessions(m.ids, m.sep)) |mr| .{ .merged = mr } else |err| .{ .err = err },
                    .delete_session => |sid| if (self.sched.deleteSession(sid)) |_| .deleted else |err| .{ .err = err },
                    .get_vram_budget => .{ .vram_stats = self.sched.elasticStats() },
                    .set_vram_budget => |b| if (self.applyVramControl(b)) |br| .{ .vram_budget = br } else |err| .{ .err = err },
                    .get_cache_stats => .{ .cache_stats = self.sched.cacheStats() },
                    .evict_cache_namespace => |ns_hash| .{ .cache_evicted = self.sched.evictCacheNamespace(ns_hash) },
                    .pin_cache_namespace => |p| .{ .cache_pinned = self.sched.pinCacheNamespace(p.ns_hash, p.pinned) },
                };
                ctrl.mu.lockUncancelable(self.io);
                ctrl.result = res;
                ctrl.done = true;
                ctrl.cond.signal(self.io);
                ctrl.mu.unlock(self.io);
                self.updateTelemetry(0, ema_decode_tps);
            }
            local_ctrl.clearRetainingCapacity();

            for (local_inbox.items) |*sub| {
                if (sub.channel.cancelled.load(.acquire)) {
                    sub.freeOwned(self.gpa);
                    sub.channel.finish(self.io, .{}, error.CallbackFailed);
                    sub.channel.release(self.gpa);
                    continue;
                }
                const entry = self.gpa.create(ActiveEntry) catch {
                    sub.freeOwned(self.gpa);
                    sub.channel.finish(self.io, .{}, error.OutOfMemory);
                    sub.channel.release(self.gpa);
                    continue;
                };
                entry.* = .{
                    .sched_id = 0,
                    .channel = sub.channel,
                    .owned_stops = sub.owned_stops,
                    .hub = self,
                };
                var final_prompt: []const u32 = sub.prompt_ids;
                var spliced_mm: ?scheduler.MultimodalPrompt = null;
                if (sub.raw_images.len > 0) {
                    const enc_res = self.sched.encodeAndSpliceImages(sub.prompt_ids, sub.raw_images);
                    for (sub.raw_images) |*img| img.deinit(self.gpa);
                    self.gpa.free(sub.raw_images);
                    sub.raw_images = &.{};
                    spliced_mm = enc_res catch |err| {
                        std.log.err("vision encode failed: {t}", .{err});
                        const mapped: session.Error = switch (err) {
                            error.OutOfMemory => error.OutOfMemory,
                            error.ContextExceeded => error.ContextExceeded,
                            else => error.CallbackFailed,
                        };
                        self.gpa.free(sub.prompt_ids);
                        entry.freeStops(self.gpa);
                        entry.channel.finish(self.io, .{}, mapped);
                        entry.channel.release(self.gpa);
                        self.gpa.destroy(entry);
                        continue;
                    };
                    final_prompt = spliced_mm.?.tokens;
                }

                const submit_res = if (spliced_mm) |mm|
                    self.sched.submitMultimodal(mm.tokens, mm.images, sub.opts, entry.sink())
                else if (sub.session_id) |sid|
                    self.sched.submitOnSession(sid, final_prompt, sub.opts, entry.sink())
                else
                    self.sched.submit(final_prompt, sub.opts, entry.sink());
                const sched_id = submit_res catch |err| {
                    const mapped: session.Error = switch (err) {
                        error.EmptyPrompt => error.EmptyPrompt,
                        error.ContextExceeded => error.ContextExceeded,
                        error.OutOfMemory => error.OutOfMemory,
                        else => error.CallbackFailed,
                    };
                    if (spliced_mm) |*mm| mm.deinit(self.gpa);
                    self.gpa.free(sub.prompt_ids);
                    entry.freeStops(self.gpa);
                    entry.channel.finish(self.io, .{}, mapped);
                    entry.channel.release(self.gpa);
                    self.gpa.destroy(entry);
                    continue;
                };
                if (spliced_mm) |mm| self.gpa.free(mm.tokens);
                self.gpa.free(sub.prompt_ids);
                entry.sched_id = sched_id;
                active.append(self.gpa, entry) catch {
                    self.sched.cancel(sched_id);
                    self.sched.reapFinished(sched_id);
                    entry.freeStops(self.gpa);
                    entry.channel.finish(self.io, .{}, error.OutOfMemory);
                    entry.channel.release(self.gpa);
                    self.gpa.destroy(entry);
                    continue;
                };
            }
            local_inbox.clearRetainingCapacity();

            // 2. Cancel any disconnected clients immediately before the next GPU step.
            var ai: usize = 0;
            while (ai < active.items.len) {
                const entry = active.items[ai];
                if (entry.channel.cancelled.load(.acquire)) {
                    self.sched.cancel(entry.sched_id);
                    self.sched.reapFinished(entry.sched_id);
                    entry.channel.finish(self.io, .{}, error.CallbackFailed);
                    entry.freeStops(self.gpa);
                    entry.channel.release(self.gpa);
                    self.gpa.destroy(entry);
                    _ = active.swapRemove(ai);
                } else {
                    ai += 1;
                }
            }

            if (!self.sched.hasPending()) {
                ema_decode_tps = 0.0;
                self.updateTelemetry(0, 0.0);
                continue;
            }

            // 3. Run 1 iteration of the continuous batching scheduler.
            const t_step = std.Io.Timestamp.now(self.io, .awake);
            const summary = self.sched.step() catch |err| {
                std.log.err("scheduler step failed: {t}", .{err});
                // Fail all active requests cleanly and continue serving.
                for (active.items) |entry| {
                    self.sched.cancel(entry.sched_id);
                    self.sched.reapFinished(entry.sched_id);
                    entry.channel.finish(self.io, .{}, error.CallbackFailed);
                    entry.freeStops(self.gpa);
                    entry.channel.release(self.gpa);
                    self.gpa.destroy(entry);
                }
                active.clearRetainingCapacity();
                ema_decode_tps = 0.0;
                self.updateTelemetry(0, 0.0);
                continue;
            };
            const step_ns: u64 = @intCast(@max(@as(i96, 1), t_step.untilNow(self.io, .awake).toNanoseconds()));
            if (summary.decoded_tokens > 0) {
                const inst_tps = @as(f64, @floatFromInt(summary.decoded_tokens)) / (@as(f64, @floatFromInt(step_ns)) / 1e9);
                ema_decode_tps = if (ema_decode_tps == 0.0) inst_tps else (0.75 * ema_decode_tps + 0.25 * inst_tps);
                idle_steps = 0;
            } else {
                idle_steps += 1;
                if (idle_steps > 4) ema_decode_tps = 0.0;
            }

            // 4. Signal any finished/cancelled channels and reap their scheduler entries.
            ai = 0;
            while (ai < active.items.len) {
                const entry = active.items[ai];
                const info = self.sched.requestInfo(entry.sched_id);
                if (info == null or info.?.status == .finished or info.?.status == .cancelled) {
                    const stats = if (info) |inf| inf.stats else session.GenerateStats{};
                    self.sched.reapFinished(entry.sched_id);
                    entry.channel.finish(self.io, stats, null);
                    entry.freeStops(self.gpa);
                    entry.channel.release(self.gpa);
                    self.gpa.destroy(entry);
                    _ = active.swapRemove(ai);
                } else {
                    ai += 1;
                }
            }

            self.updateTelemetry(summary.queued + summary.swapped, ema_decode_tps);
        }
    }
};

/// Comptime-specialized backend handle so multi-client builds never compile or
/// instantiate `Qwen4Session` (and solo builds never compile `ContinuousScheduler`, `#63`).
const Backend = if (scheduler.is_multi_client) struct {
    hub: *MultiClientHub,

    fn tok(self: @This()) *const tokenizer.Tokenizer {
        return &self.hub.sched.tok;
    }

    fn maxContext(_: @This()) u32 {
        return scheduler.ContinuousScheduler.max_ctx;
    }

    fn telemetry(self: @This()) TelemetrySnapshot {
        return self.hub.snapshotTelemetry();
    }

    fn hasVision(self: @This()) bool {
        return self.hub.sched.hasVision();
    }

    fn generate(
        self: @This(),
        prompt_ids: []const u32,
        opts: session.GenerateOptions,
        sink: ?session.DeltaSink,
        session_id: ?scheduler.SessionId,
        raw_images: []vision.RgbImage,
    ) session.Error!session.GenerateStats {
        return self.hub.generate(prompt_ids, opts, sink, session_id, raw_images);
    }

    fn multiHub(self: @This()) *MultiClientHub {
        return self.hub;
    }
} else struct {
    sess: *session.Qwen4Session,

    fn tok(self: @This()) *const tokenizer.Tokenizer {
        return &self.sess.tok;
    }

    fn maxContext(_: @This()) u32 {
        return session.Qwen4Session.maxContext();
    }

    fn telemetry(self: @This()) TelemetrySnapshot {
        return .{
            .max_ctx = session.Qwen4Session.maxContext(),
            .prefill_rows = spec_mod.default.prefill_model.limits.max_rows,
            .vram_used_mib = self.sess.vram_used_mib,
            .vram_total_mib = self.sess.vram_total_mib,
            .active_slots = 0,
            .max_slots = 1,
            .queued_requests = 0,
            .kv_used_tokens = self.sess.live_tokens.items.len,
            .kv_total_tokens = session.Qwen4Session.maxContext(),
            .shared_prefix_pages = 0,
            .aggregate_decode_tps = 0.0,
        };
    }

    fn hasVision(_: @This()) bool {
        return false;
    }

    fn generate(
        self: @This(),
        prompt_ids: []const u32,
        opts: session.GenerateOptions,
        sink: ?session.DeltaSink,
        _: ?scheduler.SessionId,
        raw_images: []vision.RgbImage,
    ) session.Error!session.GenerateStats {
        if (raw_images.len > 0) return error.CallbackFailed;
        return self.sess.generate(prompt_ids, opts, sink);
    }
};

/// Starts the concurrent multi-client HTTP/1.1 + SSE server backed by
/// `ContinuousScheduler`. Runs the GPU scheduler loop on the calling thread
/// (preserving CUDA context affinity) while spawning a TCP accept thread and
/// one worker thread per client connection.
pub fn serveMultiClient(
    gpa: Allocator,
    io: std.Io,
    sched: *scheduler.ContinuousScheduler,
    config: Config,
) Error!void {
    const addr = std.Io.net.IpAddress.parse(config.host, config.port) catch return error.InvalidAddress;
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    var hub = MultiClientHub.init(gpa, io, sched, config);
    defer hub.deinit();

    const ps = sched.poolStats();
    std.debug.print(
        "neutrino-serve (multi-client) listening on http://{s}:{d} (model={s}, max_ctx={d}, slots={d}, vram={d}/{d} MiB)\n",
        .{ config.host, config.port, model_id, scheduler.ContinuousScheduler.max_ctx, ps.max_slots, ps.vram_used_mib, ps.vram_total_mib },
    );

    const accept_thread = std.Thread.spawn(.{}, acceptLoop, .{ &hub, &listener }) catch return error.OutOfMemory;
    defer {
        hub.stopping.store(true, .release);
        accept_thread.detach();
    }

    if (sched.elasticStats() != null) {
        if (config.auto_vram) {
            std.debug.print(
                "auto-vram guard enabled (ceiling={d} MiB, step={d} MiB, cooldown={d} ms)\n",
                .{ config.vram_high_water_mib, config.vram_step_mib, config.vram_grow_cooldown_ms },
            );
        }
        const guard_thread = std.Thread.spawn(.{}, autoVramWatchdogLoop, .{&hub}) catch return error.OutOfMemory;
        guard_thread.detach();
    }

    // Run GPU scheduler on the main thread (owns the CUDA context).
    hub.runSchedulerLoop();
}

fn autoVramWatchdogLoop(hub: *MultiClientHub) void {
    while (!hub.stopping.load(.acquire)) {
        hub.io.sleep(.fromMilliseconds(200), .awake) catch {};
        if (hub.stopping.load(.acquire)) break;
        hub.auto_vram_tick_pending.store(true, .release);
        hub.mu.lockUncancelable(hub.io);
        hub.cond.signal(hub.io);
        hub.mu.unlock(hub.io);
    }
}

fn setSocketReadTimeout(stream: std.Io.net.Stream, timeout_sec: u32) void {
    if (comptime builtin.os.tag == .linux) {
        if (timeout_sec == 0) return;
        const tv: std.posix.timeval = .{ .sec = @intCast(timeout_sec), .usec = 0 };
        std.posix.setsockopt(
            stream.socket.handle,
            std.posix.SOL.SOCKET,
            std.posix.SO.RCVTIMEO,
            std.mem.asBytes(&tv),
        ) catch {};
    }
}

fn writeRawHttpAndClose(io: std.Io, stream: std.Io.net.Stream, raw: []const u8) void {
    var wbuf: [256]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    sw.interface.writeAll(raw) catch {};
    sw.interface.flush() catch {};
    stream.close(io);
}

fn acceptLoop(hub: *MultiClientHub, listener: *std.Io.net.Server) void {
    const busy_resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: 45\r\n\r\n{\"error\":{\"message\":\"too many connections\"}}\n";
    while (!hub.stopping.load(.acquire)) {
        const stream = listener.accept(hub.io) catch |err| {
            std.log.err("accept failed: {t}", .{err});
            continue;
        };
        const cur = hub.active_connections.fetchAdd(1, .acq_rel);
        if (cur >= hub.config.max_connections) {
            _ = hub.active_connections.fetchSub(1, .acq_rel);
            writeRawHttpAndClose(hub.io, stream, busy_resp);
            continue;
        }
        const worker = std.Thread.spawn(.{}, handleMultiConnection, .{ hub, stream }) catch |err| {
            _ = hub.active_connections.fetchSub(1, .acq_rel);
            std.log.err("worker spawn failed: {t}", .{err});
            stream.close(hub.io);
            continue;
        };
        worker.detach();
    }
}

fn handleMultiConnection(hub: *MultiClientHub, stream: std.Io.net.Stream) void {
    defer _ = hub.active_connections.fetchSub(1, .acq_rel);
    defer stream.close(hub.io);
    setSocketReadTimeout(stream, hub.config.read_timeout_sec);
    handleConnection(hub.gpa, hub.io, .{ .hub = hub }, &hub.metrics_store, hub.config, stream, &hub.req_seq, true);
}

/// Starts the blocking HTTP/1.1 server loop and serves requests sequentially
/// against `sess`.
pub fn serve(
    gpa: Allocator,
    io: std.Io,
    sess: *session.Qwen4Session,
    config: Config,
) Error!void {
    const addr = std.Io.net.IpAddress.parse(config.host, config.port) catch return error.InvalidAddress;
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    std.debug.print(
        "neutrino-serve listening on http://{s}:{d} (model={s}, max_ctx={d}, vram={d}/{d} MiB)\n",
        .{ config.host, config.port, model_id, session.Qwen4Session.maxContext(), sess.vram_used_mib, sess.vram_total_mib },
    );

    var mstore = metrics.MetricsStore.init(io);
    var req_seq: std.atomic.Value(u64) = .init(0);
    while (true) {
        const stream = listener.accept(io) catch |err| {
            std.log.err("accept failed: {t}", .{err});
            continue;
        };
        defer stream.close(io);
        // Short read timeout + single request per connection in solo mode so an
        // idle keep-alive browser tab cannot block other clients (#50).
        setSocketReadTimeout(stream, @min(config.read_timeout_sec, 10));
        handleConnection(gpa, io, .{ .sess = sess }, &mstore, config, stream, &req_seq, false);
    }
}

fn handleConnection(
    gpa: Allocator,
    io: std.Io,
    backend: Backend,
    mstore: *metrics.MetricsStore,
    config: Config,
    stream: std.Io.net.Stream,
    req_seq: *std.atomic.Value(u64),
    allow_keep_alive: bool,
) void {
    var read_buf: [16384]u8 = undefined;
    var write_buf: [16384]u8 = undefined;
    var stream_reader = stream.reader(io, &read_buf);
    var stream_writer = stream.writer(io, &write_buf);
    var http_srv = std.http.Server.init(&stream_reader.interface, &stream_writer.interface);

    while (true) {
        var req = http_srv.receiveHead() catch |err| switch (err) {
            error.HttpConnectionClosing => return,
            error.HttpHeadersOversize => {
                // Reply 431 instead of silently dropping the socket (#51).
                const resp_431 = "HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: 55\r\n\r\n{\"error\":{\"message\":\"request headers exceed 16 KiB\"}}\n";
                stream_writer.interface.writeAll(resp_431) catch {};
                stream_writer.interface.flush() catch {};
                return;
            },
            else => {
                std.log.warn("receiveHead failed: {t}", .{err});
                return;
            },
        };
        if (!allow_keep_alive) req.head.keep_alive = false;
        const method = req.head.method;
        // Copy `target` before reading body because `readerExpectContinue` invalidates head strings.
        var target_buf: [256]u8 = undefined;
        const raw_target = req.head.target;
        const target_len = @min(raw_target.len, target_buf.len);
        @memcpy(target_buf[0..target_len], raw_target[0..target_len]);
        const full_target = target_buf[0..target_len];
        const path = if (std.mem.findScalar(u8, full_target, '?')) |q| full_target[0..q] else full_target;

        const req_id = req_seq.fetchAdd(1, .monotonic) + 1;
        dispatchRequest(gpa, io, backend, mstore, config, &req, method, path, req_id) catch |err| {
            std.log.err("request #{d} {s} {s} failed: {t}", .{ req_id, @tagName(method), path, err });
            return;
        };
        if (!allow_keep_alive) return;
    }
}

fn isControlPath(path: []const u8) bool {
    return std.mem.eql(u8, path, "/v1/vram/budget") or
        std.mem.eql(u8, path, "/v1/sessions") or
        std.mem.startsWith(u8, path, "/v1/sessions/") or
        std.mem.eql(u8, path, "/v1/cache") or
        std.mem.startsWith(u8, path, "/v1/cache/");
}

fn isLoopbackHost(host: []const u8) bool {
    return std.mem.eql(u8, host, "127.0.0.1") or
        std.mem.eql(u8, host, "localhost") or
        std.mem.eql(u8, host, "::1") or
        std.mem.eql(u8, host, "[::1]");
}

/// Validates HTTP `Host` header against the bound address to block DNS rebinding (#44).
pub fn isAllowedHost(host_hdr: ?[]const u8, bound_host: []const u8, bound_port: u16) bool {
    if (std.mem.eql(u8, bound_host, "0.0.0.0") or std.mem.eql(u8, bound_host, "::")) return true;
    const raw = host_hdr orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0) return false;
    // Strip optional `:port` (taking care with IPv6 `[::1]:port`).
    var name = trimmed;
    var port_str: ?[]const u8 = null;
    if (trimmed[0] == '[') {
        if (std.mem.findScalar(u8, trimmed, ']')) |rb| {
            name = trimmed[0 .. rb + 1];
            if (rb + 1 < trimmed.len and trimmed[rb + 1] == ':') port_str = trimmed[rb + 2 ..];
        } else return false;
    } else if (std.mem.findScalar(u8, trimmed, ':')) |colon| {
        name = trimmed[0..colon];
        port_str = trimmed[colon + 1 ..];
    }
    if (port_str) |ps| {
        const parsed = std.fmt.parseInt(u16, ps, 10) catch return false;
        if (parsed != bound_port) return false;
    }
    if (std.ascii.eqlIgnoreCase(name, bound_host)) return true;
    if (isLoopbackHost(bound_host) and isLoopbackHost(name)) return true;
    return false;
}

/// Validates `Origin` header for state-changing control endpoints (`#44`):
/// absent `Origin` (CLI / non-browser) or same-origin (`http://<bound_host>:<port>`).
pub fn isAllowedControlOrigin(origin_hdr: ?[]const u8, bound_host: []const u8, bound_port: u16) bool {
    const raw = origin_hdr orelse return true;
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0) return true;
    const after_scheme = if (std.mem.startsWith(u8, trimmed, "http://"))
        trimmed["http://".len..]
    else if (std.mem.startsWith(u8, trimmed, "https://"))
        trimmed["https://".len..]
    else
        return false;
    return isAllowedHost(after_scheme, bound_host, bound_port);
}

/// Checks that a POST `Content-Type` header specifies `application/json` (#44).
pub fn isJsonContentType(ct_hdr: ?[]const u8) bool {
    const raw = ct_hdr orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t");
    const semi = std.mem.findScalar(u8, trimmed, ';') orelse trimmed.len;
    const media = std.mem.trim(u8, trimmed[0..semi], " \t");
    return std.ascii.eqlIgnoreCase(media, "application/json");
}

/// Constant-time check for `Authorization: Bearer <api_key>` (#44).
pub fn checkBearerAuth(auth_hdr: ?[]const u8, expected_key: []const u8) bool {
    const raw = auth_hdr orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t");
    const prefix = "Bearer ";
    if (trimmed.len < prefix.len or !std.ascii.eqlIgnoreCase(trimmed[0..prefix.len], prefix)) return false;
    const token = std.mem.trim(u8, trimmed[prefix.len..], " \t");
    if (token.len != expected_key.len) return false;
    var diff: u8 = 0;
    for (token, expected_key) |a, b| diff |= (a ^ b);
    return diff == 0;
}

fn findRequestHeader(req: *const std.http.Server.Request, name: []const u8) ?[]const u8 {
    var it = req.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, name)) return h.value;
    }
    return null;
}

fn copyRequestHeader(req: *const std.http.Server.Request, name: []const u8, buf: []u8) ?[]const u8 {
    const val = findRequestHeader(req, name) orelse return null;
    const trimmed = std.mem.trim(u8, val, " \t");
    if (trimmed.len == 0) return null;
    const n = @min(trimmed.len, buf.len);
    @memcpy(buf[0..n], trimmed[0..n]);
    return buf[0..n];
}

fn dispatchRequest(
    gpa: Allocator,
    io: std.Io,
    backend: Backend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const host_hdr = findRequestHeader(req, "host");
    if (!isAllowedHost(host_hdr, config.host, config.port)) {
        try respondControlError(req, .forbidden, "invalid Host header");
        return;
    }

    const control = isControlPath(path);
    const origin_hdr = findRequestHeader(req, "origin");
    if (control and !isAllowedControlOrigin(origin_hdr, config.host, config.port)) {
        try respondControlError(req, .forbidden, "cross-origin access forbidden on control endpoint");
        return;
    }

    if (method == .OPTIONS) {
        if (control) {
            try req.respond("", .{ .status = .no_content });
        } else {
            try req.respond("", .{ .status = .no_content, .extra_headers = &cors_headers });
        }
        return;
    }

    if (config.api_key) |key| {
        if (std.mem.startsWith(u8, path, "/v1/")) {
            const auth_hdr = findRequestHeader(req, "authorization");
            if (!checkBearerAuth(auth_hdr, key)) {
                try respondControlError(req, .unauthorized, "invalid or missing API key");
                return;
            }
        }
    }

    if (method == .POST and std.mem.startsWith(u8, path, "/v1/")) {
        // Require `Content-Type: application/json` on state-changing/inference POSTs
        // (blocks `text/plain` simple-request CSRF, `#44`). Skip for body-less fork POSTs.
        const is_fork = std.mem.startsWith(u8, path, "/v1/sessions/") and std.mem.endsWith(u8, path, "/fork");
        if (!is_fork and !isJsonContentType(req.head.content_type)) {
            if (control) {
                try respondControlError(req, .unsupported_media_type, "Content-Type must be application/json");
            } else {
                try respondError(req, .unsupported_media_type, "Content-Type must be application/json");
            }
            return;
        }
    }

    if (method == .GET and (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/index.html"))) {
        try respondUiFile(gpa, io, config, req, "ui.html", ui_html);
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/metrics")) {
        try respondUiFile(gpa, io, config, req, "metrics.html", metrics_html);
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/v1/metrics")) {
        const body = try mstore.renderJson(gpa, serverSnapshotFromTelemetry(backend.telemetry()));
        defer gpa.free(body);
        try req.respond(body, .{ .status = .ok, .extra_headers = &json_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/health")) {
        const t = backend.telemetry();
        var buf: [896]u8 = undefined;
        const body = std.fmt.bufPrint(
            &buf,
            "{{\"status\":\"ok\",\"model\":\"{s}\",\"max_ctx\":{d},\"prefill_rows\":{d}," ++
                "\"vram_used_mib\":{d},\"vram_total_mib\":{d}," ++
                "\"active_slots\":{d},\"max_slots\":{d},\"queued_requests\":{d}," ++
                "\"kv_used_tokens\":{d},\"kv_total_tokens\":{d}," ++
                "\"shared_prefix_pages\":{d},\"aggregate_decode_tps\":{d:.2}," ++
                "\"elastic_enabled\":{},\"auto_vram\":{},\"vram_ceiling_mib\":{d},\"moe_vram_mib\":{d}," ++
                "\"moe_resident_pct\":{d:.1},\"moe_hit_rate\":{d:.4},\"moe_policy\":\"{s}\",\"vision\":{}}}\n",
            .{
                model_id,
                t.max_ctx,
                t.prefill_rows,
                t.vram_used_mib,
                t.vram_total_mib,
                t.active_slots,
                t.max_slots,
                t.queued_requests,
                t.kv_used_tokens,
                t.kv_total_tokens,
                t.shared_prefix_pages,
                t.aggregate_decode_tps,
                t.elastic_enabled,
                t.auto_vram,
                t.vram_ceiling_mib,
                t.moe_vram_mib,
                t.moe_resident_pct,
                t.moe_hit_rate,
                t.moe_policy.asStr(),
                t.vision_enabled,
            },
        ) catch "{\"status\":\"ok\"}\n";
        try req.respond(body, .{ .status = .ok, .extra_headers = &json_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/v1/models")) {
        const has_vis = backend.hasVision();
        const input_json = if (has_vis) "[\"text\",\"image\"]" else "[\"text\"]";
        var buf: [640]u8 = undefined;
        const body = std.fmt.bufPrint(
            &buf,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"neutrino\",\"max_model_len\":{d},\"input\":{s},\"capabilities\":{{\"vision\":{}}}}}]}}\n",
            .{ model_id, backend.maxContext(), input_json, has_vis },
        ) catch "{\"object\":\"list\",\"data\":[]}\n";
        try req.respond(body, .{ .status = .ok, .extra_headers = &json_headers });
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/chat/completions")) {
        try handleChatCompletions(gpa, io, backend, mstore, config, req, req_id);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/completions")) {
        try handleCompletions(gpa, io, backend, mstore, req, req_id);
        return;
    }

    if (std.mem.eql(u8, path, "/v1/sessions") or std.mem.startsWith(u8, path, "/v1/sessions/")) {
        if (comptime scheduler.is_multi_client) {
            try handleSessions(gpa, backend, config, req, method, path);
        } else {
            try respondError(req, .bad_request, "sessions API requires multi-client build (-Dmax-slots > 1)");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/budget")) {
        if (comptime scheduler.is_multi_client) {
            try handleVramBudget(gpa, backend, req, method);
        } else {
            try respondError(req, .bad_request, "VRAM budget API requires multi-client build (-Dmax-slots > 1 -Delastic-vram=true)");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/cache") or std.mem.startsWith(u8, path, "/v1/cache/")) {
        if (comptime scheduler.is_multi_client) {
            try handleCache(gpa, backend, req, method, path);
        } else {
            try respondControlError(req, .bad_request, "cache lifecycle API requires multi-client build (-Dmax-slots > 1)");
        }
        return;
    }

    try respondError(req, .not_found, "unknown endpoint");
}

fn respondUiFile(
    gpa: Allocator,
    io: std.Io,
    config: Config,
    req: *std.http.Server.Request,
    filename: []const u8,
    fallback: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (config.ui_dir) |dir_path| {
        const full_path = try std.fs.path.join(gpa, &.{ dir_path, filename });
        defer gpa.free(full_path);
        if (std.Io.Dir.cwd().readFileAlloc(io, full_path, gpa, .limited(2 << 20))) |disk_html| {
            defer gpa.free(disk_html);
            try req.respond(disk_html, .{ .status = .ok, .extra_headers = &html_headers });
            return;
        } else |_| {
            // Fall back to embedded HTML if the override file is absent or unreadable.
        }
    }
    try req.respond(fallback, .{ .status = .ok, .extra_headers = &html_headers });
}

fn handleVramBudget(
    gpa: Allocator,
    backend: Backend,
    req: *std.http.Server.Request,
    method: std.http.Method,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const hub = backend.multiHub();

    if (method == .GET) {
        switch (hub.runControl(.get_vram_budget)) {
            .vram_stats => |maybe_st| {
                if (maybe_st) |st| {
                    var buf: [512]u8 = undefined;
                    const body = std.fmt.bufPrint(
                        &buf,
                        "{{\"enabled\":true,\"vram_moe_mib\":{d},\"host_mirror_mib\":{d},\"allocated_slabs\":{d},\"max_slabs\":{d}," ++
                            "\"resident_experts\":{d},\"total_experts\":{d},\"policy\":\"{s}\",\"active_policy\":\"{s}\"," ++
                            "\"hit_rate\":{d:.4},\"total_hits\":{d},\"total_misses\":{d},\"total_promotions\":{d}}}\n",
                        .{
                            st.vram_moe_mib,
                            st.host_mirror_mib,
                            st.allocated_slabs,
                            st.max_slabs,
                            st.resident_experts,
                            st.total_experts,
                            st.policy.asStr(),
                            st.active_policy.asStr(),
                            st.hit_rate,
                            st.total_hits,
                            st.total_misses,
                            st.total_promotions,
                        },
                    ) catch "{\"enabled\":true}\n";
                    try req.respond(body, .{ .status = .ok, .extra_headers = &control_json_headers });
                } else {
                    try req.respond("{\"enabled\":false}\n", .{ .status = .ok, .extra_headers = &control_json_headers });
                }
            },
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    if (method == .POST) {
        const body = (try readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(VramBudgetRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        defer parsed.deinit();
        const p = parsed.value;

        const max_moe_mib: u64 = elastic_moe.host_mirror_bytes >> 20;
        const target_moe_mib: ?u64 = if (p.moe_vram_mib) |m|
            m
        else if (p.free_mib) |f|
            (if (f >= max_moe_mib) 0 else max_moe_mib - f)
        else
            null;

        var pol: ?elastic_moe.Policy = null;
        if (p.policy) |raw_pol| {
            pol = elastic_moe.Policy.parse(raw_pol) orelse {
                try respondControlError(req, .bad_request, "invalid policy (expected auto|wtinylfu|decay_lfu|lru|pinned)");
                return;
            };
        }

        switch (hub.runControl(.{ .set_vram_budget = .{
            .target_moe_mib = target_moe_mib,
            .vram_ceiling_mib = p.vram_ceiling_mib,
            .auto_vram = p.auto_vram,
            .policy = pol,
            .sync_hydrate = p.sync_hydrate orelse false,
        } })) {
            .vram_budget => |br| {
                const snap = hub.snapshotTelemetry();
                var buf: [512]u8 = undefined;
                const resp_body = std.fmt.bufPrint(
                    &buf,
                    "{{\"target_moe_mib\":{d},\"actual_moe_mib\":{d},\"allocated_slabs\":{d},\"resident_experts\":{d},\"elapsed_ms\":{d:.2},\"policy\":\"{s}\",\"auto_vram\":{},\"vram_ceiling_mib\":{d},\"vram_used_mib\":{d}}}\n",
                    .{ br.target_moe_mib, br.actual_moe_mib, br.allocated_slabs, br.resident_experts, br.elapsed_ms, br.policy.asStr(), snap.auto_vram, snap.vram_ceiling_mib, snap.vram_used_mib },
                ) catch "{}\n";
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            .err => |err| switch (err) {
                error.ElasticVramNotEnabled => try respondControlError(req, .bad_request, "server was built without -Delastic-vram=true"),
                else => try respondControlError(req, .internal_server_error, "failed to resize VRAM budget"),
            },
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    try respondControlError(req, .method_not_allowed, "use GET or POST");
}

fn handleSessions(
    gpa: Allocator,
    backend: Backend,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const hub = backend.multiHub();

    // GET /v1/sessions
    if (method == .GET and std.mem.eql(u8, path, "/v1/sessions")) {
        switch (hub.runControl(.list_sessions)) {
            .list => |list| {
                defer gpa.free(list);
                var out: std.ArrayListUnmanaged(u8) = .empty;
                defer out.deinit(gpa);
                try out.appendSlice(gpa, "{\"object\":\"list\",\"data\":[");
                for (list, 0..) |s, i| {
                    if (i > 0) try out.append(gpa, ',');
                    try out.print(gpa, "{{\"id\":{d},\"parent_id\":", .{s.id});
                    if (s.parent_id) |pid| try out.print(gpa, "{d}", .{pid}) else try out.appendSlice(gpa, "null");
                    try out.print(gpa, ",\"token_count\":{d},\"kv_pos\":{d},\"total_pages\":{d},\"shared_pages\":{d},\"private_pages\":{d},\"resident_slot\":", .{
                        s.token_count, s.kv_pos, s.total_pages, s.shared_pages, s.private_pages,
                    });
                    if (s.resident_slot) |sl| try out.print(gpa, "{d}", .{sl}) else try out.appendSlice(gpa, "null");
                    try out.print(gpa, ",\"busy\":{}}}", .{s.busy});
                }
                try out.appendSlice(gpa, "]}\n");
                try req.respond(out.items, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            .err => try respondControlError(req, .internal_server_error, "failed to list sessions"),
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    // POST /v1/sessions (create new persistent session from `prompt` or `messages`)
    if (method == .POST and std.mem.eql(u8, path, "/v1/sessions")) {
        const body = (try readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(CreateSessionRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        defer parsed.deinit();
        const p = parsed.value;

        var prompt_ids: []u32 = &.{};
        defer if (prompt_ids.len > 0) gpa.free(prompt_ids);
        if (p.messages) |raw_msgs| {
            if (raw_msgs.len == 0) {
                try respondError(req, .bad_request, "messages must not be empty");
                return;
            }
            var built = buildChatMessages(gpa, raw_msgs, null) catch {
                try respondError(req, .bad_request, "invalid message content");
                return;
            };
            defer built.deinit(gpa);
            const effort = resolveReasoningEffort(.{
                .messages = raw_msgs,
                .reasoning_effort = p.reasoning_effort,
                .enable_thinking = p.enable_thinking,
            }, config.default_reasoning_effort);
            prompt_ids = backend.tok().encodeChat(gpa, built.msgs, .{ .reasoning_effort = effort, .add_generation_prompt = false }) catch {
                try respondError(req, .bad_request, "failed to tokenize messages");
                return;
            };
        } else if (p.prompt) |raw_prompt| {
            prompt_ids = backend.tok().encode(gpa, raw_prompt, true) catch {
                try respondError(req, .bad_request, "failed to tokenize prompt");
                return;
            };
        } else {
            try respondError(req, .bad_request, "either prompt or messages is required");
            return;
        }
        if (prompt_ids.len == 0) {
            try respondError(req, .bad_request, "empty prompt");
            return;
        }

        switch (hub.runControl(.{ .create_session = prompt_ids })) {
            .created => |info| {
                var buf: [384]u8 = undefined;
                const resp_body = std.fmt.bufPrint(
                    &buf,
                    "{{\"id\":{d},\"token_count\":{d},\"kv_pos\":{d},\"total_pages\":{d},\"shared_pages\":{d},\"private_pages\":{d}}}\n",
                    .{ info.id, info.token_count, info.kv_pos, info.total_pages, info.shared_pages, info.private_pages },
                ) catch "{}\n";
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            .err => |err| try respondSessionError(req, err),
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    // POST /v1/sessions/merge
    if (method == .POST and std.mem.eql(u8, path, "/v1/sessions/merge")) {
        const body = (try readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(MergeSessionsRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        defer parsed.deinit();
        if (parsed.value.session_ids.len == 0) {
            try respondError(req, .bad_request, "session_ids must not be empty");
            return;
        }
        var sep_ids: []u32 = &.{};
        defer if (sep_ids.len > 0) gpa.free(sep_ids);
        if (parsed.value.separator) |sep| {
            if (sep.len > 0) {
                sep_ids = backend.tok().encode(gpa, sep, false) catch {
                    try respondError(req, .bad_request, "failed to tokenize separator");
                    return;
                };
            }
        }
        switch (hub.runControl(.{ .merge_sessions = .{ .ids = parsed.value.session_ids, .sep = sep_ids } })) {
            .merged => |mr| {
                var buf: [384]u8 = undefined;
                const resp_body = std.fmt.bufPrint(
                    &buf,
                    "{{\"id\":{d},\"base_session_id\":{d},\"token_count\":{d},\"reused_tokens\":{d},\"replayed_tokens\":{d},\"merge_ms\":{d:.3}}}\n",
                    .{ mr.id, mr.base_session_id, mr.token_count, mr.reused_tokens, mr.replayed_tokens, mr.merge_ms },
                ) catch "{}\n";
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            .err => |err| try respondSessionError(req, err),
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    // POST /v1/sessions/{id}/fork or DELETE /v1/sessions/{id}
    if (std.mem.startsWith(u8, path, "/v1/sessions/")) {
        const rest = path["/v1/sessions/".len..];
        if (method == .POST and std.mem.endsWith(u8, rest, "/fork")) {
            const id_str = rest[0 .. rest.len - "/fork".len];
            const sid = std.fmt.parseInt(scheduler.SessionId, id_str, 10) catch {
                try respondControlError(req, .bad_request, "invalid session id");
                return;
            };
            switch (hub.runControl(.{ .fork_session = sid })) {
                .forked => |fr| {
                    var buf: [384]u8 = undefined;
                    const resp_body = std.fmt.bufPrint(
                        &buf,
                        "{{\"id\":{d},\"parent_id\":{d},\"token_count\":{d},\"shared_pages\":{d},\"private_pages\":{d},\"fork_us\":{d:.1},\"in_vram\":{}}}\n",
                        .{ fr.id, fr.parent_id, fr.token_count, fr.shared_pages, fr.private_pages, fr.fork_us, fr.in_vram },
                    ) catch "{}\n";
                    try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
                },
                .err => |err| try respondSessionError(req, err),
                else => try respondControlError(req, .internal_server_error, "unexpected response"),
            }
            return;
        }
        if (method == .DELETE) {
            const sid = std.fmt.parseInt(scheduler.SessionId, rest, 10) catch {
                try respondControlError(req, .bad_request, "invalid session id");
                return;
            };
            switch (hub.runControl(.{ .delete_session = sid })) {
                .deleted => {
                    var buf: [128]u8 = undefined;
                    const resp_body = std.fmt.bufPrint(&buf, "{{\"deleted\":true,\"id\":{d}}}\n", .{sid}) catch "{\"deleted\":true}\n";
                    try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
                },
                .err => |err| try respondSessionError(req, err),
                else => try respondControlError(req, .internal_server_error, "unexpected response"),
            }
            return;
        }
    }

    try respondError(req, .not_found, "unknown sessions endpoint");
}

fn handleCache(
    gpa: Allocator,
    backend: Backend,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const hub = backend.multiHub();

    // GET /v1/cache/stats (or GET /v1/cache)
    if (method == .GET and (std.mem.eql(u8, path, "/v1/cache/stats") or std.mem.eql(u8, path, "/v1/cache"))) {
        switch (hub.runControl(.get_cache_stats)) {
            .cache_stats => |cs| {
                var buf: [1024]u8 = undefined;
                const resp_body = std.fmt.bufPrint(
                    &buf,
                    "{{\"radix\":{{\"cached_pages\":{d},\"pinned_pages\":{d},\"checkpoints\":{d},\"checkpoint_bytes\":{d},\"max_checkpoint_bytes\":{d}}}," ++
                        "\"disk\":{{\"enabled\":{},\"blocks\":{d},\"snaps\":{d},\"used_bytes\":{d},\"max_bytes\":{d},\"hits\":{d},\"misses\":{d},\"evictions\":{d},\"bytes_read\":{d},\"bytes_written\":{d},\"pending_writes\":{d}}}}}\n",
                    .{
                        cs.radix.cached_pages,
                        cs.radix.pinned_pages,
                        cs.radix.checkpoints,
                        cs.radix.checkpoint_bytes,
                        cs.radix.max_checkpoint_bytes,
                        cs.disk.enabled,
                        cs.disk.blocks,
                        cs.disk.snaps,
                        cs.disk.used_bytes,
                        cs.disk.max_bytes,
                        cs.disk.hits,
                        cs.disk.misses,
                        cs.disk.evictions,
                        cs.disk.bytes_read,
                        cs.disk.bytes_written,
                        cs.disk.pending_writes,
                    },
                ) catch "{}\n";
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    // DELETE /v1/cache/namespace/<id>
    if (method == .DELETE and std.mem.startsWith(u8, path, "/v1/cache/namespace/")) {
        const ns = path["/v1/cache/namespace/".len..];
        if (ns.len == 0 or !std.unicode.utf8ValidateSlice(ns)) {
            try respondControlError(req, .bad_request, "invalid or empty namespace");
            return;
        }
        const ns_hash = disk_cache.hashNamespace(ns);
        switch (hub.runControl(.{ .evict_cache_namespace = ns_hash })) {
            .cache_evicted => |ev| {
                var out: std.ArrayListUnmanaged(u8) = .empty;
                defer out.deinit(gpa);
                try out.appendSlice(gpa, "{\"namespace\":");
                try appendJsonString(gpa, &out, ns);
                try out.print(
                    gpa,
                    ",\"ram_pages_freed\":{d},\"ram_checkpoints_freed\":{d},\"ram_bytes_freed\":{d},\"disk_bytes_freed\":{d}}}\n",
                    .{ ev.ram_pages_freed, ev.ram_checkpoints_freed, ev.ram_bytes_freed, ev.disk_bytes_freed },
                );
                try req.respond(out.items, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    // POST /v1/cache/pin
    if (method == .POST and std.mem.eql(u8, path, "/v1/cache/pin")) {
        const body = (try readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(CachePinRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        defer parsed.deinit();
        const ns = parsed.value.namespace;
        if (ns.len == 0 or !std.unicode.utf8ValidateSlice(ns)) {
            try respondControlError(req, .bad_request, "namespace must not be empty");
            return;
        }
        const pinned = parsed.value.pinned orelse true;
        const ns_hash = disk_cache.hashNamespace(ns);
        switch (hub.runControl(.{ .pin_cache_namespace = .{ .ns_hash = ns_hash, .pinned = pinned } })) {
            .cache_pinned => |pr| {
                var out: std.ArrayListUnmanaged(u8) = .empty;
                defer out.deinit(gpa);
                try out.appendSlice(gpa, "{\"namespace\":");
                try appendJsonString(gpa, &out, ns);
                try out.print(
                    gpa,
                    ",\"pinned\":{},\"ram_nodes_updated\":{d},\"disk_blocks_updated\":{d}}}\n",
                    .{ pinned, pr.ram_nodes_updated, pr.disk_blocks_updated },
                );
                try req.respond(out.items, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    try respondControlError(req, .not_found, "unknown cache endpoint");
}

fn respondSessionError(
    req: *std.http.Server.Request,
    err: scheduler.Error,
) std.http.Server.Request.ExpectContinueError!void {
    switch (err) {
        error.SessionNotFound => try respondControlError(req, .not_found, "session not found"),
        error.SessionBusy => try respondControlError(req, .conflict, "session is busy or all VRAM slots are active"),
        error.EmptyPrompt => try respondControlError(req, .bad_request, "empty prompt"),
        error.EmptyMerge => try respondControlError(req, .bad_request, "session_ids must not be empty"),
        error.ContextExceeded => try respondControlError(req, .bad_request, "prompt exceeds max_ctx"),
        error.OutOfPages => try respondControlError(req, .service_unavailable, "physical KV page pool exhausted"),
        else => try respondControlError(req, .internal_server_error, "session operation failed"),
    }
}

fn readRequestBody(gpa: Allocator, req: *std.http.Server.Request) (std.http.Server.Request.ExpectContinueError || std.Io.Reader.LimitedAllocError)![]u8 {
    var transfer_buf: [8192]u8 = undefined;
    const reader = req.readerExpectContinue(&transfer_buf) catch |err| return err;
    return try reader.allocRemaining(gpa, .limited(max_body_bytes));
}

/// Reads the request body up to `max_body_bytes`, answering HTTP `413 Payload Too Large`
/// instead of dropping the connection when exceeded (`#51`).
fn readBodyOr413(
    gpa: Allocator,
    req: *std.http.Server.Request,
    is_control: bool,
) (std.http.Server.Request.ExpectContinueError || std.Io.Reader.LimitedAllocError)!?[]u8 {
    if (req.head.content_length) |cl| {
        if (cl > max_body_bytes) {
            req.head.keep_alive = false;
            if (is_control) {
                try respondControlError(req, .payload_too_large, "request body exceeds 32 MiB limit");
            } else {
                try respondError(req, .payload_too_large, "request body exceeds 32 MiB limit");
            }
            return null;
        }
    }
    return readRequestBody(gpa, req) catch |err| switch (err) {
        error.StreamTooLong => {
            req.head.keep_alive = false;
            if (is_control) {
                try respondControlError(req, .payload_too_large, "request body exceeds 32 MiB limit");
            } else {
                try respondError(req, .payload_too_large, "request body exceeds 32 MiB limit");
            }
            return null;
        },
        else => return err,
    };
}

fn respondErrorWithHeaders(
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
    headers: []const std.http.Header,
) std.http.Server.Request.ExpectContinueError!void {
    var buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(
        &buf,
        "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\"}}}}\n",
        .{message},
    ) catch "{\"error\":{\"message\":\"request error\"}}\n";
    try req.respond(body, .{ .status = status, .extra_headers = headers });
}

fn respondError(
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
) std.http.Server.Request.ExpectContinueError!void {
    try respondErrorWithHeaders(req, status, message, &json_headers);
}

fn respondControlError(
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
) std.http.Server.Request.ExpectContinueError!void {
    try respondErrorWithHeaders(req, status, message, &control_json_headers);
}

fn writeSseErrorAndEnd(bw: *std.http.BodyWriter, err: session.Error) std.Io.Writer.Error!void {
    const msg = switch (err) {
        error.ContextExceeded => "prompt exceeds max_ctx",
        error.EmptyPrompt => "empty prompt",
        else => "generation failed",
    };
    var buf: [256]u8 = undefined;
    const event = std.fmt.bufPrint(
        &buf,
        "data: {{\"error\":{{\"message\":\"{s}\",\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
        .{msg},
    ) catch "data: {\"error\":{\"message\":\"generation failed\"}}\n\ndata: [DONE]\n\n";
    try bw.writer.writeAll(event);
    try bw.flush();
    try bw.end();
}

fn resolveReasoningEffort(req: ChatRequest, default_effort: tokenizer.ReasoningEffort) tokenizer.ReasoningEffort {
    if (req.reasoning_effort) |raw| {
        if (tokenizer.ReasoningEffort.parse(raw)) |parsed| return parsed;
    }
    if (req.enable_thinking) |enable| {
        return if (enable) .low else .off;
    }
    return default_effort;
}

const OwnedChatMessages = struct {
    msgs: []tokenizer.ChatMessage,
    owned: std.ArrayListUnmanaged([]u8) = .empty,
    owned_body_slices: std.ArrayListUnmanaged([][]const u8) = .empty,
    owned_part_slices: std.ArrayListUnmanaged([]tokenizer.ContentPart) = .empty,

    fn deinit(self: *OwnedChatMessages, gpa: Allocator) void {
        for (self.owned_part_slices.items) |slice| gpa.free(slice);
        self.owned_part_slices.deinit(gpa);
        for (self.owned_body_slices.items) |slice| gpa.free(slice);
        self.owned_body_slices.deinit(gpa);
        for (self.owned.items) |buf| gpa.free(buf);
        self.owned.deinit(gpa);
        gpa.free(self.msgs);
    }
};

/// Extracts UTF-8 text and optional `image_url` data URIs from an OpenAI message
/// `content` field. When images are present, populates `parts_out` with structured
/// `tokenizer.ContentPart`s so user text remains anti-injection safe while images
/// emit native `<|vision_start|><|image_pad|><|vision_end|>` control tokens (`#67`).
fn extractMessageContent(
    gpa: Allocator,
    val: ?std.json.Value,
    raw_images: ?*std.ArrayListUnmanaged(vision.RgbImage),
    parts_out: ?*std.ArrayListUnmanaged(tokenizer.ContentPart),
) (Allocator.Error || vision.image.Error)!?[]u8 {
    const v = val orelse return null;
    switch (v) {
        .null => return null,
        .string => |s| return try gpa.dupe(u8, s),
        .array => |arr| {
            var out: std.ArrayListUnmanaged(u8) = .empty;
            errdefer out.deinit(gpa);
            var first = true;
            var has_img = false;
            for (arr.items) |item| {
                if (item != .object) continue;
                const ptype = if (item.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (std.mem.eql(u8, ptype, "image_url")) {
                    if (raw_images) |imgs| {
                        const iu = item.object.get("image_url") orelse return error.InvalidImage;
                        const url: []const u8 = switch (iu) {
                            .string => |s| s,
                            .object => |obj| blk: {
                                const u = obj.get("url") orelse return error.InvalidImage;
                                if (u != .string) return error.InvalidImage;
                                break :blk u.string;
                            },
                            else => return error.InvalidImage,
                        };
                        var rgb = try vision.image.decodeDataUri(gpa, url);
                        errdefer rgb.deinit(gpa);
                        try imgs.append(gpa, rgb);
                        if (parts_out) |po| try po.append(gpa, .image);
                        has_img = true;
                        first = false;
                    }
                    continue;
                }
                if (item.object.get("text")) |t| {
                    if (t == .string and t.string.len > 0) {
                        if (parts_out) |po| try po.append(gpa, .{ .text = t.string });
                        if (!first and out.items.len > 0) try out.append(gpa, '\n');
                        try out.appendSlice(gpa, t.string);
                        first = false;
                    }
                }
            }
            if (!has_img) {
                if (parts_out) |po| po.clearRetainingCapacity();
            }
            if (out.items.len == 0) {
                out.deinit(gpa);
                return null;
            }
            return try out.toOwnedSlice(gpa);
        },
        else => return null,
    }
}

/// Extracts plain UTF-8 text from an OpenAI message `content` field (string,
/// array of `{"type":"text","text":"..."}` parts, or null).
pub fn extractMessageText(gpa: Allocator, val: ?std.json.Value) Allocator.Error!?[]u8 {
    return extractMessageContent(gpa, val, null, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => unreachable,
    };
}

fn buildChatMessages(
    gpa: Allocator,
    raw_msgs: []const MessageJson,
    raw_images: ?*std.ArrayListUnmanaged(vision.RgbImage),
) (Allocator.Error || vision.image.Error)!OwnedChatMessages {
    var result: OwnedChatMessages = .{
        .msgs = try gpa.alloc(tokenizer.ChatMessage, raw_msgs.len),
    };
    errdefer result.deinit(gpa);

    for (raw_msgs, result.msgs) |src, *dst| {
        var parts_list: std.ArrayListUnmanaged(tokenizer.ContentPart) = .empty;
        errdefer parts_list.deinit(gpa);
        const content_slice: []const u8 = if (try extractMessageContent(gpa, src.content, raw_images, &parts_list)) |owned_txt| blk: {
            try result.owned.append(gpa, owned_txt);
            break :blk owned_txt;
        } else "";
        const content_parts: []const tokenizer.ContentPart = if (parts_list.items.len > 0) blk: {
            const owned_p = try parts_list.toOwnedSlice(gpa);
            errdefer gpa.free(owned_p);
            try result.owned_part_slices.append(gpa, owned_p);
            break :blk owned_p;
        } else blk: {
            parts_list.deinit(gpa);
            break :blk &.{};
        };

        var tool_bodies: []const []const u8 = &.{};
        if (src.tool_calls) |calls| {
            if (calls.len > 0) {
                var tmp_args: std.ArrayListUnmanaged([]u8) = .empty;
                defer {
                    for (tmp_args.items) |a| gpa.free(a);
                    tmp_args.deinit(gpa);
                }
                const bodies = try gpa.alloc([]const u8, calls.len);
                errdefer gpa.free(bodies);
                for (calls, 0..) |c, ci| {
                    const args_str: []const u8 = if (c.function.arguments) |av| switch (av) {
                        .string => |s| s,
                        .null => "{}",
                        else => blk: {
                            const js = try std.json.Stringify.valueAlloc(gpa, av, .{});
                            try tmp_args.append(gpa, js);
                            break :blk js;
                        },
                    } else "{}";
                    const body_buf = try tool_call.formatHistoryToolCallBody(gpa, .{
                        .name = c.function.name,
                        .arguments_json = args_str,
                    });
                    try result.owned.append(gpa, body_buf);
                    bodies[ci] = body_buf;
                }
                try result.owned_body_slices.append(gpa, bodies);
                tool_bodies = bodies;
            }
        }

        dst.* = .{
            .role = src.role,
            .content = content_slice,
            .content_parts = content_parts,
            .reasoning_content = src.reasoning_content orelse "",
            .tool_call_bodies = tool_bodies,
        };
    }
    return result;
}

fn toolsEnabled(payload: ChatRequest) bool {
    const tools = payload.tools orelse return false;
    if (tools.len == 0) return false;
    if (payload.tool_choice) |tc| {
        if (tc == .string and std.mem.eql(u8, tc.string, "none")) return false;
    }
    return true;
}

fn serverSnapshotFromTelemetry(t: TelemetrySnapshot) metrics.ServerSnapshot {
    return .{
        .model = model_id,
        .max_ctx = t.max_ctx,
        .prefill_rows = t.prefill_rows,
        .vram_used_mib = t.vram_used_mib,
        .vram_total_mib = t.vram_total_mib,
        .active_slots = @intCast(t.active_slots),
        .max_slots = @intCast(t.max_slots),
        .queued_requests = @intCast(t.queued_requests),
        .kv_used_tokens = t.kv_used_tokens,
        .kv_total_tokens = t.kv_total_tokens,
        .shared_prefix_pages = @intCast(t.shared_prefix_pages),
        .aggregate_decode_tps = t.aggregate_decode_tps,
        .elastic_enabled = t.elastic_enabled,
        .auto_vram = t.auto_vram,
        .moe_vram_mib = t.moe_vram_mib,
        .moe_resident_pct = t.moe_resident_pct,
        .moe_hit_rate = t.moe_hit_rate,
        .moe_policy = t.moe_policy.asStr(),
    };
}

fn recordRequestMetrics(
    mstore: *metrics.MetricsStore,
    backend: Backend,
    stats: session.GenerateStats,
    streamed: bool,
    tool_calls_count: u32,
    finish_reason: []const u8,
) void {
    var rec: metrics.RequestRecord = .{
        .stream = streamed,
        .prompt_tokens = stats.prompt_tokens,
        .cached_tokens = stats.cached_tokens,
        .completion_tokens = stats.completion_tokens,
        .prompt_ms = stats.ttft_ms,
        .prompt_tps = stats.prompt_per_second,
        .ttft_ms = stats.ttft_ms,
        .decode_ms = stats.decode_ms,
        .decode_tps = stats.tok_per_sec,
        .mtp_accepted = stats.mtp_accepted,
        .mtp_drafted = stats.mtp_drafted,
        .tool_calls = tool_calls_count,
        .vram_used_mib = backend.telemetry().vram_used_mib,
    };
    rec.setFinishReason(finish_reason);
    mstore.record(rec);
}

fn handleChatCompletions(
    gpa: Allocator,
    io: std.Io,
    backend: Backend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    // Capture optional cache headers before reading body (readerExpectContinue invalidates head strings).
    var hdr_policy_buf: [32]u8 = undefined;
    const hdr_policy = copyRequestHeader(req, "x-neutrino-cache-policy", &hdr_policy_buf);
    var hdr_ns_buf: [128]u8 = undefined;
    const hdr_ns = copyRequestHeader(req, "x-neutrino-namespace", &hdr_ns_buf) orelse
        copyRequestHeader(req, "x-session-key", &hdr_ns_buf);

    const body = (try readBodyOr413(gpa, req, false)) orelse return;
    defer gpa.free(body);

    const parsed = std.json.parseFromSlice(ChatRequest, gpa, body, .{
        .ignore_unknown_fields = true,
    }) catch {
        try respondError(req, .bad_request, "invalid JSON payload");
        return;
    };
    defer parsed.deinit();
    const payload = parsed.value;

    if (payload.messages.len == 0) {
        try respondError(req, .bad_request, "messages must not be empty");
        return;
    }

    var raw_images: std.ArrayListUnmanaged(vision.RgbImage) = .empty;
    defer {
        for (raw_images.items) |*img| {
            if (img.pixels.len > 0) img.deinit(gpa);
        }
        raw_images.deinit(gpa);
    }

    var built = buildChatMessages(gpa, payload.messages, &raw_images) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try respondError(req, .bad_request, "invalid or unsupported image in image_url (supported: base64 PNG, baseline JPEG, BMP, PPM)");
            return;
        },
    };
    defer built.deinit(gpa);

    if (raw_images.items.len > 0 and !backend.hasVision()) {
        try respondError(req, .bad_request, "vision input requires starting neutrino-serve with --mmproj <mmproj.gguf>");
        return;
    }

    const has_tools = toolsEnabled(payload);
    var tools_block: ?[]u8 = null;
    defer if (tools_block) |tb| gpa.free(tb);
    if (has_tools) {
        tools_block = try tool_call.formatToolsSection(gpa, payload.tools.?);
    }

    // Early byte-length context check before BPE tokenization (#52).
    var total_input_bytes: usize = if (tools_block) |tb| tb.len else 0;
    for (built.msgs) |m| total_input_bytes += m.content.len + m.reasoning_content.len + m.tool_calls_xml.len;
    if (backend.tok().exceedsMaxContextBytes(total_input_bytes, backend.maxContext())) {
        try respondError(req, .bad_request, "prompt exceeds max_ctx");
        return;
    }

    const effort = resolveReasoningEffort(payload, config.default_reasoning_effort);
    const prompt_ids = backend.tok().encodeChat(gpa, built.msgs, .{
        .reasoning_effort = effort,
        .add_generation_prompt = true,
        .tools_block = tools_block,
    }) catch |err| {
        const msg = switch (err) {
            error.InvalidRole => "unsupported message role for this chat template",
            error.UnsupportedTools => "tools are not supported by this model's chat template",
            else => "failed to tokenize messages",
        };
        try respondError(req, .bad_request, msg);
        return;
    };
    defer gpa.free(prompt_ids);
    if (prompt_ids.len >= backend.maxContext()) {
        try respondError(req, .bad_request, "prompt exceeds max_ctx");
        return;
    }

    var stop_buf: [max_stop_sequences][]const u8 = undefined;
    const stop_seqs = extractStopSequences(payload.stop, &stop_buf);

    const raw_policy = payload.cache_policy orelse hdr_policy;
    const cache_policy: page_cache.CachePolicy = if (raw_policy) |rp|
        page_cache.CachePolicy.parse(rp) orelse {
            try respondError(req, .bad_request, "invalid cache_policy (expected: normal, ephemeral, pin)");
            return;
        }
    else
        .normal;
    const cache_ns_hash = disk_cache.hashNamespace(payload.cache_namespace orelse payload.session_key orelse hdr_ns);

    const gen_opts: session.GenerateOptions = .{
        .max_tokens = payload.max_completion_tokens orelse payload.max_tokens orelse 10240,
        .sampling = .{
            .temperature = payload.temperature orelse 0.0,
            .top_p = payload.top_p orelse 0.95,
            .top_k = payload.top_k orelse 40,
            .seed = payload.seed orelse 0,
        },
        .reasoning_effort = effort,
        .stop_sequences = stop_seqs,
        .cache_policy = cache_policy,
        .cache_namespace_hash = cache_ns_hash,
    };
    const is_stream = payload.stream orelse false;
    const created: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).toNanoseconds(), std.time.ns_per_s));

    if (is_stream) {
        var stream_buf: [4096]u8 = undefined;
        var bw = try req.respondStreaming(&stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &sse_headers,
            },
        });
        var sse_ctx: SseChatContext = .{
            .gpa = gpa,
            .bw = &bw,
            .req_id = req_id,
            .created = created,
            .scratch = .empty,
            .tool_parser = tool_call.StreamParser.initWithTools(gpa, has_tools, payload.tools),
        };
        defer sse_ctx.scratch.deinit(gpa);
        defer sse_ctx.tool_parser.deinit();

        // Emit initial role chunk per OpenAI streaming spec.
        sse_ctx.writeRoleHeader() catch return;

        const stats = backend.generate(prompt_ids, gen_opts, .{
            .ctx = &sse_ctx,
            .emitFn = SseChatContext.onDelta,
        }, payload.session_id, raw_images.items) catch |err| {
            std.log.err("chat stream #{d} failed: {t}", .{ req_id, err });
            // Always terminate the chunked SSE stream with an error event (#51).
            writeSseErrorAndEnd(&bw, err) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        };

        const finish_str = sse_ctx.writeFinal(stats) catch {
            req.head.keep_alive = false;
            return error.WriteFailed;
        };
        bw.end() catch {
            req.head.keep_alive = false;
            return error.WriteFailed;
        };
        logStats("chat", true, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, true, sse_ctx.tool_parser.call_count, finish_str);
    } else {
        var acc: CollectContext = .{ .gpa = gpa };
        defer acc.deinit();

        const stats = backend.generate(prompt_ids, gen_opts, .{
            .ctx = &acc,
            .emitFn = CollectContext.onDelta,
        }, payload.session_id, raw_images.items) catch |err| {
            const msg = switch (err) {
                error.ContextExceeded => "prompt exceeds max_ctx",
                error.EmptyPrompt => "empty prompt",
                else => "generation failed",
            };
            try respondError(req, .bad_request, msg);
            return;
        };

        var clean_content: std.ArrayListUnmanaged(u8) = .empty;
        defer clean_content.deinit(gpa);
        var parsed_calls: std.ArrayListUnmanaged(tool_call.ToolCall) = .empty;
        defer {
            for (parsed_calls.items) |*tc| tc.deinit(gpa);
            parsed_calls.deinit(gpa);
        }

        const content_to_emit: []const u8 = if (has_tools) blk: {
            var sp = tool_call.StreamParser.initWithTools(gpa, true, payload.tools);
            defer sp.deinit();
            const CollectSink = struct {
                gpa: Allocator,
                text: *std.ArrayListUnmanaged(u8),
                calls: *std.ArrayListUnmanaged(tool_call.ToolCall),

                fn onText(self: *@This(), s: []const u8) anyerror!void {
                    try self.text.appendSlice(self.gpa, s);
                }

                fn onCall(self: *@This(), _: u32, call: *const tool_call.ToolCall) anyerror!void {
                    const id_dup = try self.gpa.dupe(u8, call.id);
                    errdefer self.gpa.free(id_dup);
                    const name_dup = try self.gpa.dupe(u8, call.name);
                    errdefer self.gpa.free(name_dup);
                    const args_dup = try self.gpa.dupe(u8, call.arguments);
                    errdefer self.gpa.free(args_dup);
                    try self.calls.append(self.gpa, .{
                        .id = id_dup,
                        .name = name_dup,
                        .arguments = args_dup,
                    });
                }
            };
            var sink: CollectSink = .{ .gpa = gpa, .text = &clean_content, .calls = &parsed_calls };
            sp.feed(acc.content.items, &sink, CollectSink.onText, CollectSink.onCall) catch return error.OutOfMemory;
            sp.finish(&sink, CollectSink.onText, CollectSink.onCall) catch return error.OutOfMemory;
            break :blk clean_content.items;
        } else acc.content.items;

        var out: std.ArrayListUnmanaged(u8) = .empty;
        defer out.deinit(gpa);
        try formatChatResponse(gpa, &out, req_id, created, content_to_emit, acc.reasoning.items, parsed_calls.items, stats);
        try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
        const finish_str = if (stats.finish_reason == .length)
            "length"
        else if (parsed_calls.items.len > 0)
            "tool_calls"
        else
            stats.finish_reason.asStr();
        logStats("chat", false, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, false, @intCast(parsed_calls.items.len), finish_str);
    }
}

fn handleCompletions(
    gpa: Allocator,
    io: std.Io,
    backend: Backend,
    mstore: *metrics.MetricsStore,
    req: *std.http.Server.Request,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    var hdr_policy_buf: [32]u8 = undefined;
    const hdr_policy = copyRequestHeader(req, "x-neutrino-cache-policy", &hdr_policy_buf);
    var hdr_ns_buf: [128]u8 = undefined;
    const hdr_ns = copyRequestHeader(req, "x-neutrino-namespace", &hdr_ns_buf) orelse
        copyRequestHeader(req, "x-session-key", &hdr_ns_buf);

    const body = (try readBodyOr413(gpa, req, false)) orelse return;
    defer gpa.free(body);

    const parsed = std.json.parseFromSlice(CompletionRequest, gpa, body, .{
        .ignore_unknown_fields = true,
    }) catch {
        try respondError(req, .bad_request, "invalid JSON payload");
        return;
    };
    defer parsed.deinit();
    const payload = parsed.value;

    if (backend.tok().exceedsMaxContextBytes(payload.prompt.len, backend.maxContext())) {
        try respondError(req, .bad_request, "prompt exceeds max_ctx");
        return;
    }

    const prompt_ids = backend.tok().encode(gpa, payload.prompt, true) catch {
        try respondError(req, .bad_request, "failed to tokenize prompt");
        return;
    };
    defer gpa.free(prompt_ids);
    if (prompt_ids.len == 0) {
        try respondError(req, .bad_request, "prompt must not be empty");
        return;
    }
    if (prompt_ids.len >= backend.maxContext()) {
        try respondError(req, .bad_request, "prompt exceeds max_ctx");
        return;
    }

    var stop_buf: [max_stop_sequences][]const u8 = undefined;
    const stop_seqs = extractStopSequences(payload.stop, &stop_buf);

    const raw_policy = payload.cache_policy orelse hdr_policy;
    const cache_policy: page_cache.CachePolicy = if (raw_policy) |rp|
        page_cache.CachePolicy.parse(rp) orelse {
            try respondError(req, .bad_request, "invalid cache_policy (expected: normal, ephemeral, pin)");
            return;
        }
    else
        .normal;
    const cache_ns_hash = disk_cache.hashNamespace(payload.cache_namespace orelse payload.session_key orelse hdr_ns);

    const gen_opts: session.GenerateOptions = .{
        .max_tokens = payload.max_tokens orelse 256,
        .sampling = .{
            .temperature = payload.temperature orelse 0.0,
            .top_p = payload.top_p orelse 0.95,
            .top_k = payload.top_k orelse 40,
            .seed = payload.seed orelse 0,
        },
        .reasoning_effort = .off,
        .stop_sequences = stop_seqs,
        .cache_policy = cache_policy,
        .cache_namespace_hash = cache_ns_hash,
    };
    const is_stream = payload.stream orelse false;
    const created: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).toNanoseconds(), std.time.ns_per_s));

    if (is_stream) {
        var stream_buf: [4096]u8 = undefined;
        var bw = try req.respondStreaming(&stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &sse_headers,
            },
        });
        var sse_ctx: SseCompletionContext = .{
            .gpa = gpa,
            .bw = &bw,
            .req_id = req_id,
            .created = created,
            .scratch = .empty,
        };
        defer sse_ctx.scratch.deinit(gpa);

        const stats = backend.generate(prompt_ids, gen_opts, .{
            .ctx = &sse_ctx,
            .emitFn = SseCompletionContext.onDelta,
        }, payload.session_id, &.{}) catch |err| {
            std.log.err("completion stream #{d} failed: {t}", .{ req_id, err });
            writeSseErrorAndEnd(&bw, err) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        };

        sse_ctx.writeFinal(stats) catch {
            req.head.keep_alive = false;
            return error.WriteFailed;
        };
        bw.end() catch {
            req.head.keep_alive = false;
            return error.WriteFailed;
        };
        logStats("cmpl", true, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, true, 0, stats.finish_reason.asStr());
    } else {
        var acc: CollectContext = .{ .gpa = gpa };
        defer acc.deinit();

        const stats = backend.generate(prompt_ids, gen_opts, .{
            .ctx = &acc,
            .emitFn = CollectContext.onDelta,
        }, payload.session_id, &.{}) catch |err| {
            const msg = switch (err) {
                error.ContextExceeded => "prompt exceeds max_ctx",
                else => "generation failed",
            };
            try respondError(req, .bad_request, msg);
            return;
        };

        var out: std.ArrayListUnmanaged(u8) = .empty;
        defer out.deinit(gpa);
        try formatCompletionResponse(gpa, &out, req_id, created, acc.content.items, stats);
        try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
        logStats("cmpl", false, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, false, 0, stats.finish_reason.asStr());
    }
}

fn logStats(kind: []const u8, streamed: bool, req_id: u64, stats: session.GenerateStats) void {
    const acc_pct: f64 = if (stats.mtp_drafted > 0)
        100.0 * @as(f64, @floatFromInt(stats.mtp_accepted)) / @as(f64, @floatFromInt(stats.mtp_drafted))
    else
        0.0;
    std.debug.print(
        "[#{d}] {s} stream={} prompt={d} ({d:.1} tok/s) gen={d} ttft={d:.1}ms dec={d:.1}ms ({d:.1} tok/s) mtp_acc={d:.1}% ({d}/{d}) stop={s}\n",
        .{
            req_id,
            kind,
            streamed,
            stats.prompt_tokens,
            stats.prompt_per_second,
            stats.completion_tokens,
            stats.ttft_ms,
            stats.decode_ms,
            stats.tok_per_sec,
            acc_pct,
            stats.mtp_accepted,
            stats.mtp_drafted,
            stats.finish_reason.asStr(),
        },
    );
}

const CollectContext = struct {
    gpa: Allocator,
    content: std.ArrayListUnmanaged(u8) = .empty,
    reasoning: std.ArrayListUnmanaged(u8) = .empty,

    fn deinit(self: *CollectContext) void {
        self.content.deinit(self.gpa);
        self.reasoning.deinit(self.gpa);
    }

    fn onDelta(ctx: *anyopaque, kind: session.DeltaKind, text: []const u8) session.Error!void {
        const self: *CollectContext = @ptrCast(@alignCast(ctx));
        switch (kind) {
            .content => try self.content.appendSlice(self.gpa, text),
            .reasoning => try self.reasoning.appendSlice(self.gpa, text),
        }
    }
};

const SseChatContext = struct {
    gpa: Allocator,
    bw: *std.http.BodyWriter,
    req_id: u64,
    created: i64,
    scratch: std.ArrayListUnmanaged(u8),
    tool_parser: tool_call.StreamParser,

    fn writeRoleHeader(self: *SseChatContext) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
            .{ self.req_id, self.created, model_id },
        );
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.flush();
    }

    fn emitTextChunk(self: *SseChatContext, text: []const u8) anyerror!void {
        self.scratch.clearRetainingCapacity();
        try formatChatSseChunk(self.gpa, &self.scratch, self.req_id, self.created, .content, text);
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.flush();
    }

    fn emitToolCallChunk(self: *SseChatContext, index: u32, call: *const tool_call.ToolCall) anyerror!void {
        self.scratch.clearRetainingCapacity();
        try formatChatToolCallSseChunk(self.gpa, &self.scratch, self.req_id, self.created, index, call);
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.flush();
    }

    fn onDelta(ctx: *anyopaque, kind: session.DeltaKind, text: []const u8) session.Error!void {
        const self: *SseChatContext = @ptrCast(@alignCast(ctx));
        switch (kind) {
            .reasoning => {
                self.scratch.clearRetainingCapacity();
                try formatChatSseChunk(self.gpa, &self.scratch, self.req_id, self.created, .reasoning, text);
                self.bw.writer.writeAll(self.scratch.items) catch return error.CallbackFailed;
                self.bw.flush() catch return error.CallbackFailed;
            },
            .content => {
                self.tool_parser.feed(text, self, emitTextChunk, emitToolCallChunk) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.CallbackFailed,
                };
            },
        }
    }

    fn writeFinal(self: *SseChatContext, stats: session.GenerateStats) (Allocator.Error || std.Io.Writer.Error)![]const u8 {
        self.tool_parser.finish(self, emitTextChunk, emitToolCallChunk) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.WriteFailed,
        };
        const finish_str = if (stats.finish_reason == .length)
            "length"
        else if (self.tool_parser.call_count > 0)
            "tool_calls"
        else
            stats.finish_reason.asStr();
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"cached_tokens\":{d},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"mtp_accepted\":{d},\"mtp_drafted\":{d}}}}}\n\ndata: [DONE]\n\n",
            .{
                self.req_id,
                self.created,
                model_id,
                finish_str,
                stats.prompt_tokens,
                stats.completion_tokens,
                stats.prompt_tokens + stats.completion_tokens,
                stats.ttft_ms,
                stats.prompt_per_second,
                stats.cached_tokens,
                stats.ttft_ms,
                stats.decode_ms,
                stats.tok_per_sec,
                stats.mtp_accepted,
                stats.mtp_drafted,
            },
        );
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.flush();
        return finish_str;
    }
};

const SseCompletionContext = struct {
    gpa: Allocator,
    bw: *std.http.BodyWriter,
    req_id: u64,
    created: i64,
    scratch: std.ArrayListUnmanaged(u8),

    fn onDelta(ctx: *anyopaque, _: session.DeltaKind, text: []const u8) session.Error!void {
        const self: *SseCompletionContext = @ptrCast(@alignCast(ctx));
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":",
            .{ self.req_id, self.created, model_id },
        );
        try appendJsonString(self.gpa, &self.scratch, text);
        try self.scratch.appendSlice(self.gpa, ",\"finish_reason\":null}]}\n\n");
        self.bw.writer.writeAll(self.scratch.items) catch return error.CallbackFailed;
        self.bw.flush() catch return error.CallbackFailed;
    }

    fn writeFinal(self: *SseCompletionContext, stats: session.GenerateStats) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2}}}}}\n\ndata: [DONE]\n\n",
            .{
                self.req_id,
                self.created,
                model_id,
                stats.finish_reason.asStr(),
                stats.prompt_tokens,
                stats.completion_tokens,
                stats.prompt_tokens + stats.completion_tokens,
                stats.ttft_ms,
                stats.prompt_per_second,
                stats.ttft_ms,
                stats.decode_ms,
                stats.tok_per_sec,
            },
        );
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.flush();
    }
};

/// Formats one SSE `data: {...}\n\n` chunk for `/v1/chat/completions`.
pub fn formatChatSseChunk(
    gpa: Allocator,
    out: *std.ArrayListUnmanaged(u8),
    req_id: u64,
    created: i64,
    kind: session.DeltaKind,
    text: []const u8,
) Allocator.Error!void {
    const field = switch (kind) {
        .content => "content",
        .reasoning => "reasoning_content",
    };
    try out.print(
        gpa,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":",
        .{ req_id, created, model_id, field },
    );
    try appendJsonString(gpa, out, text);
    try out.appendSlice(gpa, "},\"finish_reason\":null}]}\n\n");
}

/// Formats one SSE `data: {...}\n\n` chunk carrying a parsed OpenAI tool call.
pub fn formatChatToolCallSseChunk(
    gpa: Allocator,
    out: *std.ArrayListUnmanaged(u8),
    req_id: u64,
    created: i64,
    index: u32,
    call: *const tool_call.ToolCall,
) Allocator.Error!void {
    try out.print(
        gpa,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":",
        .{ req_id, created, model_id, index },
    );
    try appendJsonString(gpa, out, call.id);
    try out.appendSlice(gpa, ",\"type\":\"function\",\"function\":{\"name\":");
    try appendJsonString(gpa, out, call.name);
    try out.appendSlice(gpa, ",\"arguments\":");
    try appendJsonString(gpa, out, call.arguments);
    try out.appendSlice(gpa, "}}]},\"finish_reason\":null}]}\n\n");
}

/// Formats a non-streaming `/v1/chat/completions` JSON response.
pub fn formatChatResponse(
    gpa: Allocator,
    out: *std.ArrayListUnmanaged(u8),
    req_id: u64,
    created: i64,
    content: []const u8,
    reasoning: []const u8,
    tool_calls: []const tool_call.ToolCall,
    stats: session.GenerateStats,
) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":",
        .{ req_id, created, model_id },
    );
    if (tool_calls.len > 0 and std.mem.trim(u8, content, " \t\r\n").len == 0) {
        try out.appendSlice(gpa, "null");
    } else {
        try appendJsonString(gpa, out, content);
    }
    if (reasoning.len > 0) {
        try out.appendSlice(gpa, ",\"reasoning_content\":");
        try appendJsonString(gpa, out, reasoning);
    }
    if (tool_calls.len > 0) {
        try out.appendSlice(gpa, ",\"tool_calls\":[");
        for (tool_calls, 0..) |tc, idx| {
            if (idx > 0) try out.append(gpa, ',');
            try out.appendSlice(gpa, "{\"id\":");
            try appendJsonString(gpa, out, tc.id);
            try out.appendSlice(gpa, ",\"type\":\"function\",\"function\":{\"name\":");
            try appendJsonString(gpa, out, tc.name);
            try out.appendSlice(gpa, ",\"arguments\":");
            try appendJsonString(gpa, out, tc.arguments);
            try out.appendSlice(gpa, "}}");
        }
        try out.append(gpa, ']');
    }
    const finish_str = if (stats.finish_reason == .length)
        "length"
    else if (tool_calls.len > 0)
        "tool_calls"
    else
        stats.finish_reason.asStr();
    try out.print(
        gpa,
        "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"cached_tokens\":{d},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"mtp_accepted\":{d},\"mtp_drafted\":{d}}}}}\n",
        .{
            finish_str,
            stats.prompt_tokens,
            stats.completion_tokens,
            stats.prompt_tokens + stats.completion_tokens,
            stats.ttft_ms,
            stats.prompt_per_second,
            stats.cached_tokens,
            stats.ttft_ms,
            stats.decode_ms,
            stats.tok_per_sec,
            stats.mtp_accepted,
            stats.mtp_drafted,
        },
    );
}

/// Formats a non-streaming `/v1/completions` JSON response.
pub fn formatCompletionResponse(
    gpa: Allocator,
    out: *std.ArrayListUnmanaged(u8),
    req_id: u64,
    created: i64,
    text: []const u8,
    stats: session.GenerateStats,
) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":",
        .{ req_id, created, model_id },
    );
    try appendJsonString(gpa, out, text);
    try out.print(
        gpa,
        ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2}}}}}\n",
        .{
            stats.finish_reason.asStr(),
            stats.prompt_tokens,
            stats.completion_tokens,
            stats.prompt_tokens + stats.completion_tokens,
            stats.ttft_ms,
            stats.prompt_per_second,
            stats.ttft_ms,
            stats.decode_ms,
            stats.tok_per_sec,
        },
    );
}

/// Appends `s` as a valid RFC 8259 JSON string literal (including surrounding quotes).
pub fn appendJsonString(gpa: Allocator, out: *std.ArrayListUnmanaged(u8), s: []const u8) Allocator.Error!void {
    // Callers must pass valid UTF-8 (`StreamDecoder` guarantees this for model output, `#53`).
    std.debug.assert(std.unicode.utf8ValidateSlice(s));
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0x08 => try out.appendSlice(gpa, "\\b"),
            0x0c => try out.appendSlice(gpa, "\\f"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try out.print(gpa, "\\u{x:0>4}", .{c}),
            else => try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
}

test "appendJsonString escapes control characters and quotes" {
    const gpa = std.testing.allocator;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(gpa);
    try appendJsonString(gpa, &out, "hi \"zig\"\n\\tab\t\x01é");
    try std.testing.expectEqualStrings("\"hi \\\"zig\\\"\\n\\\\tab\\t\\u0001é\"", out.items);
}

test "formatChatSseChunk produces valid JSON for content and reasoning" {
    const gpa = std.testing.allocator;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(gpa);
    try formatChatSseChunk(gpa, &out, 7, 1700000001, .reasoning, "step 1\n");
    try std.testing.expect(std.mem.startsWith(u8, out.items, "data: {"));
    try std.testing.expect(std.mem.endsWith(u8, out.items, "\n\n"));
    const json_slice = out.items["data: ".len .. out.items.len - 2];
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_slice, .{});
    defer parsed.deinit();
    const choices = parsed.value.object.get("choices").?.array;
    const delta = choices.items[0].object.get("delta").?.object;
    try std.testing.expectEqualStrings("step 1\n", delta.get("reasoning_content").?.string);
}

test "ChatRequest parses OpenAI payload with unknown fields" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Bonjour"}],"max_tokens":64,"temperature":0.6,"stream":true,"reasoning_effort":"low","extra_field":123}
    ;
    const parsed = try std.json.parseFromSlice(ChatRequest, gpa, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 1), parsed.value.messages.len);
    const txt = (try extractMessageText(gpa, parsed.value.messages[0].content)).?;
    defer gpa.free(txt);
    try std.testing.expectEqualStrings("Bonjour", txt);
    try std.testing.expectEqual(@as(u32, 64), parsed.value.max_tokens.?);
    try std.testing.expectEqual(true, parsed.value.stream.?);
    try std.testing.expectEqual(tokenizer.ReasoningEffort.low, resolveReasoningEffort(parsed.value, .off));
}

test "extractStopSequences handles string, array, empty, and null" {
    const gpa = std.testing.allocator;
    var stop_buf: [max_stop_sequences][]const u8 = undefined;
    try std.testing.expectEqual(@as(usize, 0), extractStopSequences(null, &stop_buf).len);

    const single_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"stop":"###"}
    ;
    const single = try std.json.parseFromSlice(ChatRequest, gpa, single_raw, .{ .ignore_unknown_fields = true });
    defer single.deinit();
    const s1 = extractStopSequences(single.value.stop, &stop_buf);
    try std.testing.expectEqual(@as(usize, 1), s1.len);
    try std.testing.expectEqualStrings("###", s1[0]);

    const arr_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"stop":["","\nUser:","END"]}
    ;
    const arr = try std.json.parseFromSlice(ChatRequest, gpa, arr_raw, .{ .ignore_unknown_fields = true });
    defer arr.deinit();
    const s2 = extractStopSequences(arr.value.stop, &stop_buf);
    try std.testing.expectEqual(@as(usize, 2), s2.len);
    try std.testing.expectEqualStrings("\nUser:", s2[0]);
    try std.testing.expectEqualStrings("END", s2[1]);
}

test "formatChatResponse emits prompt_per_second and predicted_per_second timings" {
    const gpa = std.testing.allocator;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(gpa);
    try formatChatResponse(gpa, &out, 42, 1700000002, "Salut", "plan", &.{}, .{
        .prompt_tokens = 256,
        .completion_tokens = 64,
        .ttft_ms = 160.0,
        .prompt_per_second = 1600.0,
        .decode_ms = 300.0,
        .tok_per_sec = 213.33,
        .mtp_accepted = 30,
        .mtp_drafted = 40,
        .finish_reason = .stop,
    });
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();
    const timings = parsed.value.object.get("timings").?.object;
    try std.testing.expectApproxEqAbs(@as(f64, 1600.0), timings.get("prompt_per_second").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 160.0), timings.get("prompt_ms").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 213.33), timings.get("predicted_per_second").?.float, 0.01);
}

test "formatChatResponse serializes tool_calls and finish_reason tool_calls" {
    const gpa = std.testing.allocator;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(gpa);
    const tc = tool_call.ToolCall{
        .id = @constCast("call_1"),
        .name = @constCast("run_bash"),
        .arguments = @constCast("{\"command\":\"ls -la\"}"),
    };
    try formatChatToolCallSseChunk(gpa, &out, 9, 1700000003, 0, &tc);
    const sse_json = out.items["data: ".len .. out.items.len - 2];
    var sse_parsed = try std.json.parseFromSlice(std.json.Value, gpa, sse_json, .{});
    defer sse_parsed.deinit();
    const sse_calls = sse_parsed.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("tool_calls").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), sse_calls.len);
    try std.testing.expectEqualStrings("run_bash", sse_calls[0].object.get("function").?.object.get("name").?.string);

    out.clearRetainingCapacity();
    try formatChatResponse(gpa, &out, 9, 1700000003, "", "checking dir", &.{tc}, .{
        .prompt_tokens = 128,
        .completion_tokens = 20,
        .finish_reason = .stop,
    });
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();
    const choice = parsed.value.object.get("choices").?.array.items[0].object;
    try std.testing.expectEqualStrings("tool_calls", choice.get("finish_reason").?.string);
    const msg = choice.get("message").?.object;
    try std.testing.expect(msg.get("content").? == .null);
    const calls = msg.get("tool_calls").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), calls.len);
    const fn_obj = calls[0].object.get("function").?.object;
    try std.testing.expectEqualStrings("run_bash", fn_obj.get("name").?.string);
    try std.testing.expectEqualStrings("{\"command\":\"ls -la\"}", fn_obj.get("arguments").?.string);
}

test "extractMessageText supports array content parts" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"messages":[{"role":"user","content":[{"type":"text","text":"line 1"},{"type":"text","text":"line 2"}]}]}
    ;
    const parsed = try std.json.parseFromSlice(ChatRequest, gpa, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const txt = (try extractMessageText(gpa, parsed.value.messages[0].content)).?;
    defer gpa.free(txt);
    try std.testing.expectEqualStrings("line 1\nline 2", txt);
}

test "embedded Web UI and metrics HTML are present" {
    try std.testing.expect(std.mem.startsWith(u8, ui_html, "<!doctype html>"));
    try std.testing.expect(std.mem.find(u8, ui_html, "/v1/chat/completions") != null);
    try std.testing.expect(std.mem.startsWith(u8, metrics_html, "<!doctype html>"));
    try std.testing.expect(std.mem.find(u8, metrics_html, "/v1/metrics") != null);
}

test "security validators block DNS rebinding, cross-origin control, non-JSON POST, and bad Bearer (#44)" {
    // Host validation
    try std.testing.expect(isAllowedHost("127.0.0.1:8081", "127.0.0.1", 8081));
    try std.testing.expect(isAllowedHost("localhost:8081", "127.0.0.1", 8081));
    try std.testing.expect(isAllowedHost("[::1]:8081", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedHost("evil.com:8081", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedHost("127.0.0.1:9999", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedHost(null, "127.0.0.1", 8081));
    try std.testing.expect(isAllowedHost("anything.lan:8081", "0.0.0.0", 8081));

    // Control Origin validation
    try std.testing.expect(isAllowedControlOrigin(null, "127.0.0.1", 8081));
    try std.testing.expect(isAllowedControlOrigin("http://127.0.0.1:8081", "127.0.0.1", 8081));
    try std.testing.expect(isAllowedControlOrigin("http://localhost:8081", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedControlOrigin("https://evil.example", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedControlOrigin("http://127.0.0.1:3000", "127.0.0.1", 8081));

    // Content-Type JSON enforcement
    try std.testing.expect(isJsonContentType("application/json"));
    try std.testing.expect(isJsonContentType("Application/JSON; charset=utf-8"));
    try std.testing.expect(!isJsonContentType("text/plain"));
    try std.testing.expect(!isJsonContentType(null));

    // Bearer token auth
    try std.testing.expect(checkBearerAuth("Bearer secret123", "secret123"));
    try std.testing.expect(checkBearerAuth("bearer secret123", "secret123"));
    try std.testing.expect(!checkBearerAuth("Bearer wrong", "secret123"));
    try std.testing.expect(!checkBearerAuth("Basic abc", "secret123"));
    try std.testing.expect(!checkBearerAuth(null, "secret123"));

    // Control path classification includes /v1/cache/* (#69)
    try std.testing.expect(isControlPath("/v1/cache"));
    try std.testing.expect(isControlPath("/v1/cache/stats"));
    try std.testing.expect(isControlPath("/v1/cache/pin"));
    try std.testing.expect(isControlPath("/v1/cache/namespace/sess-1"));
    try std.testing.expect(!isControlPath("/v1/chat/completions"));
}

test "ChatRequest parses cache_namespace, session_key, and cache_policy (#69)" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"messages":[{"role":"user","content":"hi"}],"cache_namespace":"sess-42","cache_policy":"pin"}
    ;
    const parsed = try std.json.parseFromSlice(ChatRequest, gpa, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expectEqualStrings("sess-42", parsed.value.cache_namespace.?);
    try std.testing.expectEqual(page_cache.CachePolicy.pin, page_cache.CachePolicy.parse(parsed.value.cache_policy.?).?);
    try std.testing.expect(page_cache.CachePolicy.parse("invalid") == null);
    try std.testing.expectEqual(disk_cache.hashNamespace("sess-42"), disk_cache.hashNamespace("sess-42"));
    try std.testing.expect(disk_cache.hashNamespace("sess-42") != disk_cache.hashNamespace("sess-43"));
    try std.testing.expectEqual(@as(u64, 0), disk_cache.hashNamespace(null));
}
