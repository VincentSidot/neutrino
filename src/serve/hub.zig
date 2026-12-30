//! Multi-client HTTP-to-GPU coordinator (`MultiClientHub`), lock-protected
//! delta channels, control-plane RPCs, and proactive Auto-VRAM guard.

const std = @import("std");
const log = std.log.scoped(.http);
const vram_log = std.log.scoped(.vram);
const cuda = @import("cuda");
const l3_cache = @import("l3_cache");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const session = @import("common.zig");
const scheduler = @import("scheduler.zig");
const elastic_moe = @import("elastic_moe.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const audio_http = @import("audio_http.zig");
const image_http = @import("image_http.zig");
const rag_http = @import("rag_http.zig");
const guard_http = @import("guard_http.zig");
const page_cache = @import("page_cache.zig");
const metrics = @import("metrics.zig");
const progress = @import("progress.zig");
const mm_vision = @import("mm_vision.zig");
const sampling_presets = @import("sampling_presets.zig");

const Allocator = std.mem.Allocator;

/// Configuration for the HTTP listener.
pub const Config = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8081,
    default_reasoning_effort: tokenizer.ReasoningEffort = .high,
    /// Optional server-level `.zon` sampling overrides (`#169`; overridden by per-model presets and HTTP fields).
    sampling_presets: sampling_presets.PresetOverrides = .{},
    /// Enable proactive VRAM Auto-Guard (`--auto-vram`, `#29`): monitors card
    /// VRAM every 200 ms and adapts elastic MoE slabs to keep total card VRAM
    /// right below `vram_high_water_mib`.
    auto_vram: bool = false,
    vram_high_water_mib: u64 = cuda.transfer.fallback_vram_ceiling_mib,
    vram_low_water_mib: u64 = cuda.transfer.fallback_vram_ceiling_mib - 800,
    vram_step_mib: u64 = 520,
    vram_grow_cooldown_ms: u64 = 2_000,
    /// Optional directory serving `ui.html` and `metrics.html` directly from disk
    /// for 0-second UI iteration (`--ui-dir`, `#63`). Falls back to embedded HTML.
    ui_dir: ?[]const u8 = null,
    /// Optional Bearer token required on all `/v1/*` endpoints (`--api-key`, `#44`).
    api_key: ?[]const u8 = null,
    /// Hard safety cap on card VRAM ceiling writable via `/v1/vram/budget` (`#44`, `#192`).
    max_vram_ceiling_mib: u64 = cuda.transfer.fallback_vram_max_mib,
    /// Maximum concurrent live TCP connections in multi-client mode (`#50`).
    max_connections: u32 = 64,
    /// Socket read timeout in seconds for idle/slow clients (`#50`).
    read_timeout_sec: u32 = 30,
    /// Optional runtime STT/TTS audio handler context (`#72`).
    audio_ctx: audio_http.AudioContext = .{},
    /// Optional runtime ephemeral image generation handler context (`#83`).
    image_ctx: image_http.ImageContext = .{},
    /// Optional runtime local RAG embedding & reranking context (`0 MiB` at rest, `#145`).
    rag_ctx: rag_http.RagContext = .{},
    /// Optional runtime zero-VRAM CPU prompt-injection guard context (`#142`).
    guard_ctx: guard_http.GuardContext = .{},
    /// Optional daemon-scoped L3 NVMe `KeyRing` for `POST/DELETE/GET /v1/cache/key` (`#160`).
    kv_key_ring: ?*l3_cache.KeyRing = null,
};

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
    aggregate_prefill_tps: f64 = 0.0,
    elastic_enabled: bool = false,
    auto_vram: bool = false,
    vram_ceiling_mib: u64 = 22_000,
    moe_vram_mib: u64 = 0,
    moe_host_mib: u64 = 0,
    kv_vram_mib: u64 = 0,
    kv_host_mib: u64 = 0,
    moe_resident_pct: f64 = 100.0,
    moe_hit_rate: f64 = 1.0,
    moe_policy: elastic_moe.Policy = .auto,
    vision_enabled: bool = false,
    aux: vram_arbiter.Snapshot = .{},
    vram_breakdown: ?metrics.VramBreakdown = null,
};

/// Thread-safe, ref-counted per-request delta channel bridging an HTTP worker
/// thread and the GPU `ContinuousScheduler` thread via a contiguous 16 KiB
/// inline byte buffer (`0` heap allocs/token in steady state, `#77`, `#92`).
///
/// Frame layout: `[kind: u8][len: u32 LE][payload: len bytes]`.
/// Oversized bursts (> 16 KiB unread) spill into a single contiguous `overflow`
/// buffer rather than per-token heap allocations.
const Channel = struct {
    const inline_cap: usize = 16 * 1024;
    const frame_hdr_len: usize = 5;
    const prog_ring_cap: usize = 8;

    ref_count: std.atomic.Value(u32) = .init(2),
    cancelled: std.atomic.Value(bool) = .init(false),
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    inline_buf: [inline_cap]u8 = undefined,
    inline_len: usize = 0,
    overflow: std.ArrayList(u8) = .empty,
    /// Coalescing per-request progress mailbox drained on the HTTP worker thread (`#188`).
    prog_ring: [prog_ring_cap]progress.Snapshot = undefined,
    prog_len: usize = 0,
    done: bool = false,
    err: ?session.Error = null,
    stats: session.GenerateStats = .{},

    fn release(self: *Channel, gpa: Allocator) void {
        if (self.ref_count.fetchSub(1, .acq_rel) == 1) {
            self.overflow.deinit(gpa);
            gpa.destroy(self);
        }
    }

    fn hasData(self: *const Channel) bool {
        return self.inline_len > 0 or self.overflow.items.len > 0 or self.prog_len > 0;
    }

    /// Non-blocking latest-wins progress enqueue called from the GPU scheduler thread (`#188`).
    /// Coalesces consecutive updates within the same stage so a stalled client never grows memory.
    fn pushProgress(self: *Channel, io: std.Io, snap: progress.Snapshot) void {
        if (self.cancelled.load(.acquire)) return;
        self.mu.lockUncancelable(io);
        if (self.prog_len > 0 and self.prog_ring[self.prog_len - 1].stage == snap.stage) {
            self.prog_ring[self.prog_len - 1] = snap;
        } else if (self.prog_len < prog_ring_cap) {
            self.prog_ring[self.prog_len] = snap;
            self.prog_len += 1;
        } else {
            self.prog_ring[prog_ring_cap - 1] = snap;
        }
        self.cond.signal(io);
        self.mu.unlock(io);
    }

    fn pushDelta(self: *Channel, gpa: Allocator, io: std.Io, kind: session.DeltaKind, text: []const u8) session.Error!void {
        if (self.cancelled.load(.acquire)) return;
        const need = frame_hdr_len + text.len;
        const len_u32: u32 = @intCast(text.len);

        self.mu.lockUncancelable(io);
        if (self.overflow.items.len == 0 and self.inline_len + need <= inline_cap) {
            // Fast path: 0 heap allocations, single contiguous write into inline buffer.
            var dst = self.inline_buf[self.inline_len..][0..need];
            dst[0] = @backingInt(kind);
            std.mem.writeInt(u32, dst[1..5], len_u32, .little);
            if (text.len > 0) @memcpy(dst[5..], text);
            self.inline_len += need;
        } else {
            // Slow-consumer burst fallback: single contiguous overflow buffer.
            self.overflow.ensureUnusedCapacity(gpa, need) catch {
                self.mu.unlock(io);
                return error.OutOfMemory;
            };
            self.overflow.appendAssumeCapacity(@backingInt(kind));
            var len_bytes: [4]u8 = undefined;
            std.mem.writeInt(u32, &len_bytes, len_u32, .little);
            self.overflow.appendSliceAssumeCapacity(&len_bytes);
            if (text.len > 0) self.overflow.appendSliceAssumeCapacity(text);
        }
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

    fn emitFramedBatch(bytes: []const u8, sink: ?session.DeltaSink) session.Error!void {
        const s = sink orelse return;
        var pos: usize = 0;
        while (pos + frame_hdr_len <= bytes.len) {
            const kind: session.DeltaKind = @fromBackingInt(@intCast(bytes[pos]));
            const payload_len = std.mem.readInt(u32, bytes[pos + 1 ..][0..4], .little);
            pos += frame_hdr_len;
            const end = pos + payload_len;
            if (end > bytes.len) break;
            try s.emit(kind, bytes[pos..end]);
            pos = end;
        }
    }
};

const Submission = struct {
    channel: *Channel,
    prompt_ids: []u32,
    opts: session.GenerateOptions,
    owned_stops: [][]u8,
    owned_allowed_tools: [][]u8 = &.{},
    owned_kv_key_id: ?[]u8 = null,
    raw_images: []vision.RgbImage = &.{},
    session_id: ?scheduler.SessionId = null,
    progress: ?*progress.RequestProgress = null,

    fn freeOwned(self: *Submission, gpa: Allocator) void {
        gpa.free(self.prompt_ids);
        for (self.owned_stops) |s| gpa.free(s);
        if (self.owned_stops.len > 0) gpa.free(self.owned_stops);
        for (self.owned_allowed_tools) |s| gpa.free(s);
        if (self.owned_allowed_tools.len > 0) gpa.free(self.owned_allowed_tools);
        if (self.owned_kv_key_id) |kid| gpa.free(kid);
        for (self.raw_images) |*img| img.deinit(gpa);
        if (self.raw_images.len > 0) gpa.free(self.raw_images);
    }
};

/// Control-plane RPC operation dispatched to the GPU scheduler thread.
pub const ControlOp = union(enum) {
    list_sessions,
    create_session: struct {
        tokens: []const u32,
        raw_images: []const vision.RgbImage = &.{},
        no_disk_cache: bool = false,
        kv_key_id: ?[]const u8 = null,
    },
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
    get_vram_status,
    set_vram_policy: struct {
        ceiling_mib: ?u64 = null,
        moe_min_mib: ?u64 = null,
        kv_hot_min_mib: ?u64 = null,
        max_pinned_mib: ?u64 = null,
        auto_vram: ?bool = null,
        preset: ?[]const u8 = null,
        modes: []const ModeUpdate = &.{},
        preload: []const vram_arbiter.ResourceId = &.{},
        evict: []const vram_arbiter.ResourceId = &.{},
    },
    set_vram_workflows: struct {
        preset: ?[]const u8 = null,
        rules: []const vram_arbiter.WorkflowRule = &.{},
        replace: bool = true,
        reset_learning: bool = false,
    },
    get_cache_stats,
    evict_cache_namespace: u64,
    pin_cache_namespace: struct {
        ns_hash: u64,
        pinned: bool,
    },
    unlock_cache_key: u64,
    lock_cache_key: ?u64,
};

/// Per-resource mode update submitted via `POST /v1/vram/policy` (`#88`).
pub const ModeUpdate = struct {
    res: vram_arbiter.ResourceId,
    mode: vram_arbiter.ResourceMode,
};

/// Result of a `ControlOp` executed on the GPU scheduler thread.
pub const ControlResult = union(enum) {
    none,
    list: []scheduler.SessionInfo,
    created: scheduler.SessionInfo,
    forked: scheduler.ForkResult,
    merged: scheduler.MergeResult,
    deleted,
    vram_stats: ?elastic_moe.Stats,
    vram_budget: elastic_moe.BudgetResult,
    vram_status: vram_arbiter.StatusSnapshot,
    cache_stats: scheduler.CacheStats,
    cache_evicted: scheduler.CacheEvictResult,
    cache_pinned: scheduler.CachePinResult,
    cache_key_unlocked: u32,
    cache_key_locked: u32,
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
    owned_allowed_tools: [][]u8 = &.{},
    owned_kv_key_id: ?[]u8 = null,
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
        for (self.owned_allowed_tools) |s| gpa.free(s);
        if (self.owned_allowed_tools.len > 0) gpa.free(self.owned_allowed_tools);
        if (self.owned_kv_key_id) |kid| gpa.free(kid);
    }
};

/// Shared coordinator between the HTTP accept/worker threads and the GPU
/// `ContinuousScheduler` thread.
pub const MultiClientHub = struct {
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
    inbox: std.ArrayList(Submission) = .empty,
    control_inbox: std.ArrayList(*ControlRequest) = .empty,

    telemetry_mu: std.Io.Mutex = .init,
    telemetry: TelemetrySnapshot,
    metrics_store: metrics.MetricsStore,

    /// Creates a new `MultiClientHub` bound to `sched` and `config`.
    pub fn init(gpa: Allocator, io: std.Io, sched: *scheduler.ContinuousScheduler, config: Config) MultiClientHub {
        sched.bindArbiterElastic();
        const ps = sched.poolStats();
        const es = sched.elasticStats();
        const arb = sched.activeArbiter();
        if (sched.ext_arbiter == null) {
            arb.configureAutoVram(
                config.auto_vram and es != null,
                config.vram_high_water_mib,
                config.max_vram_ceiling_mib,
                config.vram_step_mib,
                config.vram_grow_cooldown_ms,
            );
        }
        const bounds = arb.livePolicyBounds();
        const live_auto = bounds.auto_vram and es != null;
        const live_ceil = bounds.ceiling_mib;
        arb.setModelState(sched.model_name, null);
        arb.setLlmFootprintHook(.{
            .ctx = sched,
            .queryFn = qwen4LlmFootprintHook,
        });
        return .{
            .gpa = gpa,
            .io = io,
            .sched = sched,
            .config = config,
            .auto_vram_enabled = live_auto,
            .vram_ceiling_mib = live_ceil,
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
                .auto_vram = live_auto,
                .vram_ceiling_mib = live_ceil,
                .moe_vram_mib = if (es) |s| s.vram_moe_mib else 0,
                .moe_host_mib = if (es != null) elastic_moe.host_mirror_bytes >> 20 else 0,
                .kv_vram_mib = scheduler.ContinuousScheduler.main_layout.state_bytes >> 20,
                .kv_host_mib = scheduler.ContinuousScheduler.main_layout.host_state_bytes >> 20,
                .moe_resident_pct = if (es) |s| 100.0 * @as(f64, @floatFromInt(s.allocated_slabs)) / @as(f64, @floatFromInt(s.max_slabs)) else 100.0,
                .moe_hit_rate = if (es) |s| s.hit_rate else 1.0,
                .moe_policy = if (es) |s| s.active_policy else .auto,
                .vision_enabled = sched.hasVision(),
                .aux = sched.auxTelemetry(),
            },
        };
    }

    /// Releases queued submissions and hub containers.
    pub fn deinit(self: *MultiClientHub) void {
        const arb = self.sched.activeArbiter();
        arb.setElasticHook(null);
        arb.setKvElasticHook(null);
        arb.setLlmFootprintHook(null);
        arb.setModelState(null, null);
        for (self.inbox.items) |*sub| {
            sub.freeOwned(self.gpa);
            sub.channel.release(self.gpa);
        }
        self.inbox.deinit(self.gpa);
        self.control_inbox.deinit(self.gpa);
    }

    fn qwen4LlmFootprintHook(raw: *anyopaque) vram_arbiter.LlmFootprint {
        const sched: *scheduler.ContinuousScheduler = @ptrCast(@alignCast(raw));
        const es = sched.elasticStats();
        const layout = scheduler.ContinuousScheduler.main_layout;
        const dense_bytes = layout.weights_bytes + layout.registers_bytes + layout.page_table_bytes;
        return .{
            .dense_vram_mib = dense_bytes >> 20,
            .moe_host_mib = if (es != null) elastic_moe.host_mirror_bytes >> 20 else 0,
            .kv_vram_mib = layout.state_bytes >> 20,
            .kv_host_mib = layout.host_state_bytes >> 20,
        };
    }

    /// Synchronously executes a control-plane RPC on the GPU scheduler thread.
    pub fn runControl(self: *MultiClientHub, op: ControlOp) ControlResult {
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

    /// Returns a lock-protected snapshot of current server telemetry (with live arbiter ceiling, `#191`).
    pub fn snapshotTelemetry(self: *MultiClientHub) TelemetrySnapshot {
        self.telemetry_mu.lockUncancelable(self.io);
        var snap = self.telemetry;
        self.telemetry_mu.unlock(self.io);
        const bounds = self.sched.activeArbiter().livePolicyBounds();
        snap.vram_ceiling_mib = bounds.ceiling_mib;
        snap.auto_vram = bounds.auto_vram and snap.elastic_enabled;
        return snap;
    }

    fn updateTelemetry(self: *MultiClientHub, queued: u32, agg_tps: f64, agg_prefill_tps: f64) void {
        const ps = self.sched.poolStats();
        const es = self.sched.elasticStats();
        const bounds = self.sched.activeArbiter().livePolicyBounds();
        self.vram_ceiling_mib = bounds.ceiling_mib;
        self.auto_vram_enabled = bounds.auto_vram and es != null;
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
            .aggregate_prefill_tps = agg_prefill_tps,
            .elastic_enabled = es != null,
            .auto_vram = self.auto_vram_enabled,
            .vram_ceiling_mib = self.vram_ceiling_mib,
            .moe_vram_mib = if (es) |s| s.vram_moe_mib else 0,
            .moe_host_mib = if (es != null) elastic_moe.host_mirror_bytes >> 20 else 0,
            .kv_vram_mib = scheduler.ContinuousScheduler.main_layout.state_bytes >> 20,
            .kv_host_mib = scheduler.ContinuousScheduler.main_layout.host_state_bytes >> 20,
            .moe_resident_pct = if (es) |s| 100.0 * @as(f64, @floatFromInt(s.allocated_slabs)) / @as(f64, @floatFromInt(s.max_slabs)) else 100.0,
            .moe_hit_rate = if (es) |s| s.hit_rate else 1.0,
            .moe_policy = if (es) |s| s.active_policy else .auto,
            .vision_enabled = self.sched.hasVision(),
            .aux = self.sched.auxTelemetry(),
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
        const arb = self.sched.activeArbiter();
        const hard_ceil = @max(@as(u64, 4096), arb.livePolicyBounds().hard_ceiling_mib);
        if (req_b.vram_ceiling_mib) |ceil| {
            // Clamp against the server's configured VRAM safety ceiling (#44).
            self.vram_ceiling_mib = std.math.clamp(ceil, @as(u64, 4096), hard_ceil);
            self.auto_vram_enabled = req_b.auto_vram orelse true;
            self.low_water_since = null;
            self.sched.activeArbiter().setBounds(self.vram_ceiling_mib, null, null, null, self.auto_vram_enabled);
            const target_moe = self.computeTargetMoeForCeiling(self.vram_ceiling_mib, es);
            return self.sched.setVramBudget(target_moe, req_b.policy, req_b.sync_hydrate);
        }
        if (req_b.target_moe_mib) |manual_moe| {
            self.auto_vram_enabled = req_b.auto_vram orelse false;
            self.low_water_since = null;
            self.sched.activeArbiter().setBounds(null, null, null, null, self.auto_vram_enabled);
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
            self.sched.activeArbiter().setBounds(null, null, null, null, en);
            if (en) {
                const target_moe = self.computeTargetMoeForCeiling(self.vram_ceiling_mib, es);
                return self.sched.setVramBudget(target_moe, req_b.policy, req_b.sync_hydrate);
            }
        }
        return self.sched.setVramBudget(es.vram_moe_mib, req_b.policy, req_b.sync_hydrate);
    }

    fn handleAutoVramTick(self: *MultiClientHub, ema_decode_tps: f64, ema_prefill_tps: f64) void {
        self.sched.bindArbiterElastic();
        const ts = std.Io.Clock.awake.now(self.io);
        const now_ms: i64 = @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_ms));
        const arb = self.sched.activeArbiter();
        const tick = arb.tickAutoVram(now_ms);
        if (tick.card_total_mib > 0) {
            self.sched.vram_used_mib = tick.card_used_mib;
            self.sched.vram_total_mib = tick.card_total_mib;
        }
        if (tick.shrunk_moe) {
            vram_log.info(
                "shrink (ceil={d} MiB): card={d} MiB -> moe={d} MiB",
                .{ arb.vram_ceiling_mib, tick.card_used_mib, tick.new_moe_mib },
            );
        } else if (tick.grew_moe) {
            vram_log.info(
                "grow (ceil={d} MiB): card={d} MiB -> moe={d} MiB (async hydrate)",
                .{ arb.vram_ceiling_mib, tick.card_used_mib, tick.new_moe_mib },
            );
        }
        self.updateTelemetry(0, ema_decode_tps, ema_prefill_tps);
    }

    /// Enqueues a generation request and streams deltas back until completion.
    pub fn generate(
        self: *MultiClientHub,
        prompt_ids: []const u32,
        opts: session.GenerateOptions,
        sink: ?session.DeltaSink,
        session_id: ?scheduler.SessionId,
        raw_images: []vision.RgbImage,
    ) session.Error!session.GenerateStats {
        return self.generateWithProgress(prompt_ids, opts, sink, session_id, raw_images, null);
    }

    /// Like `generate`, forwarding per-request lifecycle stages through `Channel`'s
    /// coalescing mailbox so the GPU thread never touches any client socket (`#188`).
    pub fn generateWithProgress(
        self: *MultiClientHub,
        prompt_ids: []const u32,
        opts: session.GenerateOptions,
        sink: ?session.DeltaSink,
        session_id: ?scheduler.SessionId,
        raw_images: []vision.RgbImage,
        req_prog: ?*progress.RequestProgress,
    ) session.Error!session.GenerateStats {
        const ch = self.gpa.create(Channel) catch return error.OutOfMemory;
        ch.* = .{};
        defer ch.release(self.gpa);

        // Route GPU-thread progress notifications through `ch.prog_ring` and drain on this HTTP worker thread.
        const ChannelRelay = struct {
            ch: *Channel,
            io: std.Io,
            fn onProgress(raw: *anyopaque, snap: progress.Snapshot) void {
                const r: *@This() = @ptrCast(@alignCast(raw));
                r.ch.pushProgress(r.io, snap);
            }
        };
        var ch_relay: ChannelRelay = .{ .ch = ch, .io = self.io };
        const orig_prog_sink: ?progress.Sink = if (req_prog) |rp| blk: {
            rp.sink_mu.lockUncancelable(self.io);
            const s = rp.sink;
            rp.sink = if (s != null) .{ .ctx = &ch_relay, .onProgressFn = ChannelRelay.onProgress } else null;
            rp.sink_mu.unlock(self.io);
            break :blk s;
        } else null;
        defer if (req_prog) |rp| rp.setSink(orig_prog_sink);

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
        var owned_allowed_tools: [][]u8 = &.{};
        if (opts.allowed_tools.len > 0) {
            owned_allowed_tools = self.gpa.alloc([]u8, opts.allowed_tools.len) catch {
                for (owned_stops) |s| self.gpa.free(s);
                if (owned_stops.len > 0) self.gpa.free(owned_stops);
                self.gpa.free(prompt_copy);
                ch.release(self.gpa);
                return error.OutOfMemory;
            };
            @memset(owned_allowed_tools, &.{});
            for (opts.allowed_tools, 0..) |t, i| {
                owned_allowed_tools[i] = self.gpa.dupe(u8, t) catch {
                    for (owned_allowed_tools[0..i]) |prev| self.gpa.free(prev);
                    self.gpa.free(owned_allowed_tools);
                    for (owned_stops) |s| self.gpa.free(s);
                    if (owned_stops.len > 0) self.gpa.free(owned_stops);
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
                for (owned_allowed_tools) |s| self.gpa.free(s);
                if (owned_allowed_tools.len > 0) self.gpa.free(owned_allowed_tools);
                for (owned_stops) |s| self.gpa.free(s);
                if (owned_stops.len > 0) self.gpa.free(owned_stops);
                self.gpa.free(prompt_copy);
                ch.release(self.gpa);
                return error.OutOfMemory;
            };
        }

        var owned_kv_key_id: ?[]u8 = null;
        if (opts.kv_key_id) |kid| {
            if (kid.len > 0) {
                owned_kv_key_id = self.gpa.dupe(u8, kid) catch {
                    if (owned_imgs.len > 0) self.gpa.free(owned_imgs);
                    for (owned_allowed_tools) |s| self.gpa.free(s);
                    if (owned_allowed_tools.len > 0) self.gpa.free(owned_allowed_tools);
                    for (owned_stops) |s| self.gpa.free(s);
                    if (owned_stops.len > 0) self.gpa.free(owned_stops);
                    self.gpa.free(prompt_copy);
                    ch.release(self.gpa);
                    return error.OutOfMemory;
                };
            }
        }

        var owned_opts = opts;
        owned_opts.stop_sequences = owned_stops;
        owned_opts.allowed_tools = owned_allowed_tools;
        owned_opts.kv_key_id = owned_kv_key_id;

        self.mu.lockUncancelable(self.io);
        self.inbox.append(self.gpa, .{
            .channel = ch,
            .prompt_ids = prompt_copy,
            .opts = owned_opts,
            .owned_stops = owned_stops,
            .owned_allowed_tools = owned_allowed_tools,
            .owned_kv_key_id = owned_kv_key_id,
            .raw_images = owned_imgs,
            .session_id = session_id,
            .progress = req_prog,
        }) catch {
            self.mu.unlock(self.io);
            if (owned_kv_key_id) |kid| self.gpa.free(kid);
            if (owned_imgs.len > 0) self.gpa.free(owned_imgs);
            for (owned_allowed_tools) |s| self.gpa.free(s);
            if (owned_allowed_tools.len > 0) self.gpa.free(owned_allowed_tools);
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

        // Stream deltas and coalesced progress updates to the HTTP client on this worker thread (0 allocs/token, #92, #188).
        var local_inline: [Channel.inline_cap]u8 = undefined;
        var local_overflow: std.ArrayList(u8) = .empty;
        defer local_overflow.deinit(self.gpa);
        var local_progs: [Channel.prog_ring_cap]progress.Snapshot = undefined;

        while (true) {
            ch.mu.lockUncancelable(self.io);
            while (!ch.hasData() and !ch.done) {
                ch.cond.waitUncancelable(self.io, &ch.mu);
            }
            const is_done = ch.done;
            const final_err = ch.err;
            const final_stats = ch.stats;
            const prog_n = ch.prog_len;
            if (prog_n > 0) {
                @memcpy(local_progs[0..prog_n], ch.prog_ring[0..prog_n]);
                ch.prog_len = 0;
            }
            const inline_n = ch.inline_len;
            if (inline_n > 0) {
                @memcpy(local_inline[0..inline_n], ch.inline_buf[0..inline_n]);
                ch.inline_len = 0;
            }
            if (ch.overflow.items.len > 0) {
                const tmp = local_overflow;
                local_overflow = ch.overflow;
                ch.overflow = tmp;
                ch.overflow.clearRetainingCapacity();
            }
            ch.mu.unlock(self.io);

            if (orig_prog_sink) |ps| {
                for (local_progs[0..prog_n]) |snap| ps.emit(snap);
            }
            if (inline_n > 0) {
                Channel.emitFramedBatch(local_inline[0..inline_n], sink) catch |err| {
                    ch.cancelled.store(true, .release);
                    self.mu.lockUncancelable(self.io);
                    self.cond.signal(self.io);
                    self.mu.unlock(self.io);
                    return err;
                };
            }
            if (local_overflow.items.len > 0) {
                Channel.emitFramedBatch(local_overflow.items, sink) catch |err| {
                    ch.cancelled.store(true, .release);
                    self.mu.lockUncancelable(self.io);
                    self.cond.signal(self.io);
                    self.mu.unlock(self.io);
                    return err;
                };
                local_overflow.clearRetainingCapacity();
            }

            if (is_done) {
                if (final_err) |e| return e;
                return final_stats;
            }
        }
    }

    /// Runs the blocking GPU continuous-batching loop on the calling thread.
    pub fn runSchedulerLoop(self: *MultiClientHub) void {
        var active: std.ArrayList(*ActiveEntry) = .empty;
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

        var local_inbox: std.ArrayList(Submission) = .empty;
        defer local_inbox.deinit(self.gpa);
        var local_ctrl: std.ArrayList(*ControlRequest) = .empty;
        defer local_ctrl.deinit(self.gpa);

        var ema_decode_tps: f64 = 0.0;
        var ema_prefill_tps: f64 = 0.0;
        var last_decode_ms: i64 = 0;
        var last_prefill_ms: i64 = 0;
        const tps_hold_ms: i64 = 10_000;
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
                const now_ms: i64 = @intCast(@divTrunc(std.Io.Clock.awake.now(self.io).nanoseconds, std.time.ns_per_ms));
                if (ema_decode_tps > 0.0 and now_ms - last_decode_ms > tps_hold_ms) ema_decode_tps = 0.0;
                if (ema_prefill_tps > 0.0 and now_ms - last_prefill_ms > tps_hold_ms) ema_prefill_tps = 0.0;
                self.handleAutoVramTick(ema_decode_tps, ema_prefill_tps);
            }

            // 1a. Execute any pending session control RPCs (`create`/`fork`/`merge`/`delete`/`list`).
            for (local_ctrl.items) |ctrl| {
                const res: ControlResult = switch (ctrl.op) {
                    .list_sessions => if (self.sched.listSessions(self.gpa)) |list| .{ .list = list } else |err| .{ .err = err },
                    .create_session => |cs| blk: {
                        if (cs.raw_images.len > 0) {
                            var mm = self.sched.encodeAndSpliceImages(cs.tokens, cs.raw_images) catch |err| {
                                log.err("session vision encode failed: {t}", .{err});
                                break :blk .{ .err = err };
                            };
                            const info = self.sched.createSessionMultimodal(mm.tokens, mm.images) catch |err| {
                                mm.deinit(self.gpa);
                                break :blk .{ .err = err };
                            };
                            self.gpa.free(mm.tokens);
                            break :blk .{ .created = info };
                        }
                        break :blk if (self.sched.createSession(cs.tokens)) |info| .{ .created = info } else |err| .{ .err = err };
                    },
                    .fork_session => |sid| if (self.sched.forkSession(sid)) |fr| .{ .forked = fr } else |err| .{ .err = err },
                    .merge_sessions => |m| if (self.sched.mergeSessions(m.ids, m.sep)) |mr| .{ .merged = mr } else |err| .{ .err = err },
                    .delete_session => |sid| if (self.sched.deleteSession(sid)) |_| .deleted else |err| .{ .err = err },
                    .get_vram_budget => .{ .vram_stats = self.sched.elasticStats() },
                    .set_vram_budget => |b| if (self.applyVramControl(b)) |br| .{ .vram_budget = br } else |err| .{ .err = err },
                    .get_vram_status => blk: {
                        self.sched.bindArbiterElastic();
                        break :blk .{ .vram_status = self.sched.activeArbiter().statusSnapshot() };
                    },
                    .set_vram_policy => |pol| blk: {
                        self.sched.bindArbiterElastic();
                        const arb = self.sched.activeArbiter();
                        if (pol.preset) |pr| _ = arb.applyPreset(pr);
                        arb.setBounds(pol.ceiling_mib, pol.moe_min_mib, pol.kv_hot_min_mib, pol.max_pinned_mib, pol.auto_vram);
                        if (pol.ceiling_mib != null) self.vram_ceiling_mib = arb.vram_ceiling_mib;
                        if (pol.auto_vram != null) self.auto_vram_enabled = arb.auto_vram_enabled;
                        for (pol.modes) |mu| arb.setResourceMode(mu.res, mu.mode);
                        for (pol.evict) |ev_r| _ = arb.evictResource(ev_r);
                        const now_ms: i64 = @intCast(@divTrunc(std.Io.Clock.awake.now(self.io).nanoseconds, std.time.ns_per_ms));
                        for (pol.preload) |pl_r| _ = arb.preloadResource(pl_r, now_ms);
                        break :blk .{ .vram_status = arb.statusSnapshot() };
                    },
                    .set_vram_workflows => |wf| blk: {
                        const arb = self.sched.activeArbiter();
                        if (wf.preset) |pr| {
                            _ = arb.applyWorkflowPreset(pr, wf.replace);
                        } else {
                            _ = arb.setWorkflowRules(wf.rules, wf.replace, wf.reset_learning);
                        }
                        break :blk .{ .vram_status = arb.statusSnapshot() };
                    },
                    .get_cache_stats => .{ .cache_stats = self.sched.cacheStats() },
                    .evict_cache_namespace => |ns_hash| .{ .cache_evicted = self.sched.evictCacheNamespace(ns_hash) },
                    .pin_cache_namespace => |p| .{ .cache_pinned = self.sched.pinCacheNamespace(p.ns_hash, p.pinned) },
                    .unlock_cache_key => |kid_hash| .{ .cache_key_unlocked = self.sched.unlockCacheKey(kid_hash) },
                    .lock_cache_key => |kid_hash| .{ .cache_key_locked = self.sched.lockCacheKey(kid_hash) },
                };
                ctrl.mu.lockUncancelable(self.io);
                ctrl.result = res;
                ctrl.done = true;
                ctrl.cond.signal(self.io);
                ctrl.mu.unlock(self.io);
                self.updateTelemetry(0, ema_decode_tps, ema_prefill_tps);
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
                    .owned_allowed_tools = sub.owned_allowed_tools,
                    .owned_kv_key_id = sub.owned_kv_key_id,
                    .hub = self,
                };
                var final_prompt: []const u32 = sub.prompt_ids;
                var spliced_mm: ?scheduler.MultimodalPrompt = null;
                if (sub.raw_images.len > 0) {
                    const enc_res = mm_vision.encodeAndSpliceImagesWithProgress(self.sched, sub.prompt_ids, sub.raw_images, sub.progress);
                    for (sub.raw_images) |*img| img.deinit(self.gpa);
                    self.gpa.free(sub.raw_images);
                    sub.raw_images = &.{};
                    spliced_mm = enc_res catch |err| {
                        log.err("vision encode failed: {t}", .{err});
                        const mapped: session.Error = switch (err) {
                            error.OutOfMemory => error.OutOfMemory,
                            error.VramLimitExceeded => error.VramLimitExceeded,
                            error.ContextExceeded => error.ContextExceeded,
                            error.ImageCountMismatch => error.ImageCountMismatch,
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

                const submit_res = if (sub.session_id) |sid| (if (spliced_mm) |mm|
                    self.sched.submitOnSessionMultimodal(sid, mm.tokens, mm.images, sub.opts, entry.sink())
                else
                    self.sched.submitOnSession(sid, final_prompt, sub.opts, entry.sink())) else if (spliced_mm) |mm|
                    self.sched.submitMultimodal(mm.tokens, mm.images, sub.opts, entry.sink())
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
                if (self.sched.findReqIndex(sched_id)) |ridx| {
                    self.sched.requests.items[ridx].progress = sub.progress;
                }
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
                const now_ms: i64 = @intCast(@divTrunc(std.Io.Clock.awake.now(self.io).nanoseconds, std.time.ns_per_ms));
                if (ema_decode_tps > 0.0 and now_ms - last_decode_ms > tps_hold_ms) ema_decode_tps = 0.0;
                if (ema_prefill_tps > 0.0 and now_ms - last_prefill_ms > tps_hold_ms) ema_prefill_tps = 0.0;
                self.updateTelemetry(0, ema_decode_tps, ema_prefill_tps);
                continue;
            }

            // 3. Run 1 iteration of the continuous batching scheduler.
            const t_step = std.Io.Timestamp.now(self.io, .awake);
            const summary = self.sched.step() catch |err| {
                log.err("scheduler step failed: {t}", .{err});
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
                ema_prefill_tps = 0.0;
                self.updateTelemetry(0, 0.0, 0.0);
                continue;
            };
            const step_ns: u64 = @intCast(@max(@as(i96, 1), t_step.untilNow(self.io, .awake).toNanoseconds()));
            const step_s: f64 = @as(f64, @floatFromInt(step_ns)) / 1e9;
            const now_ms: i64 = @intCast(@divTrunc(std.Io.Clock.awake.now(self.io).nanoseconds, std.time.ns_per_ms));
            if (summary.prefilled_tokens > 0) {
                const inst_pre = @as(f64, @floatFromInt(summary.prefilled_tokens)) / step_s;
                ema_prefill_tps = if (ema_prefill_tps == 0.0) inst_pre else (0.65 * ema_prefill_tps + 0.35 * inst_pre);
                last_prefill_ms = now_ms;
            } else if (ema_prefill_tps > 0.0 and now_ms - last_prefill_ms > tps_hold_ms) {
                ema_prefill_tps = 0.0;
            }
            if (summary.decoded_tokens > 0) {
                const inst_tps = @as(f64, @floatFromInt(summary.decoded_tokens)) / step_s;
                ema_decode_tps = if (ema_decode_tps == 0.0 or idle_steps > 0) inst_tps else (0.75 * ema_decode_tps + 0.25 * inst_tps);
                last_decode_ms = now_ms;
                idle_steps = 0;
            } else {
                idle_steps += 1;
                if (ema_decode_tps > 0.0 and now_ms - last_decode_ms > tps_hold_ms) ema_decode_tps = 0.0;
            }

            // 4. Signal any finished/cancelled channels, reap entries, and refresh queued positions (#188).
            var total_queued: u32 = 0;
            for (self.sched.requests.items) |*r| {
                if (r.status == .queued or r.status == .swapped) total_queued += 1;
            }
            if (total_queued > 0) {
                var q_pos: u32 = 0;
                for (self.sched.requests.items) |*r| {
                    if (r.status == .queued or r.status == .swapped) {
                        q_pos += 1;
                        if (r.progress) |p| p.queued(q_pos, total_queued);
                    }
                }
            }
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

            self.updateTelemetry(summary.queued + summary.swapped, ema_decode_tps, ema_prefill_tps);
        }
    }
};

test "Channel contiguous byte ring: zero steady-state allocs and exact overflow ordering (#92)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const ch = try gpa.create(Channel);
    ch.* = .{ .ref_count = .init(1) };
    defer ch.release(gpa);

    // 1. Steady-state inline path: 100 token deltas fit inside the 16 KiB buffer with 0 overflow allocs.
    var rec: std.ArrayList(u8) = .empty;
    defer rec.deinit(gpa);
    const Collector = struct {
        gpa: Allocator,
        out: *std.ArrayList(u8),
        count: usize = 0,
        fn onEmit(raw: *anyopaque, kind: session.DeltaKind, text: []const u8) session.Error!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = kind;
            self.out.appendSlice(self.gpa, text) catch return error.OutOfMemory;
            self.count += 1;
        }
    };
    var col: Collector = .{ .gpa = gpa, .out = &rec };
    const sink: session.DeltaSink = .{ .ctx = &col, .emitFn = Collector.onEmit };

    for (0..100) |_| {
        try ch.pushDelta(gpa, io, .content, "tok ");
    }
    try std.testing.expectEqual(@as(usize, 0), ch.overflow.capacity);
    try Channel.emitFramedBatch(ch.inline_buf[0..ch.inline_len], sink);
    ch.inline_len = 0;
    try std.testing.expectEqual(@as(usize, 100), col.count);
    try std.testing.expectEqual(@as(usize, 400), rec.items.len);

    // 2. Overflow burst (> 16 KiB unread): preserves strict FIFO order across inline + overflow.
    rec.clearRetainingCapacity();
    col.count = 0;
    const chunk: [512]u8 = @splat('x');
    for (0..40) |_| {
        try ch.pushDelta(gpa, io, .content, &chunk);
    }
    try std.testing.expect(ch.overflow.items.len > 0);
    try Channel.emitFramedBatch(ch.inline_buf[0..ch.inline_len], sink);
    try Channel.emitFramedBatch(ch.overflow.items, sink);
    ch.inline_len = 0;
    ch.overflow.clearRetainingCapacity();
    try std.testing.expectEqual(@as(usize, 40), col.count);
    try std.testing.expectEqual(@as(usize, 40 * chunk.len), rec.items.len);
}
