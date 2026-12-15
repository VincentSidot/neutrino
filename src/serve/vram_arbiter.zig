//! Sovereign Atomic VRAM & Pinned-RAM Resource Orchestrator (`VramArbiter v2`, `#88`).
//!
//! Unifies auxiliary GPU residency (`#72`), `--auto-vram` pressure control (`#29`),
//! global pinned host RAM budgeting, GDSF cost-aware eviction cascade, lazy
//! `.reclaimable` soft-eviction, explicit policy/preset controls, and online
//! EWMA Markov + workflow prefetch orchestration (`vram_predictor.zig`) under
//! a single zero-split-brain controller.

const std = @import("std");
const cuda = @import("cuda");
const predictor_mod = @import("vram_predictor.zig");

/// Atomic GPU/Pinned-RAM resource identifier (`llm.moe`, `audio.tts`, `image.dit`, ...).
pub const ResourceId = predictor_mod.ResourceId;
/// Stage lifecycle phase (`start`, `progress`, `done`).
pub const StageEvent = predictor_mod.StageEvent;
/// Declarative workflow rule for predictive preload/offload.
pub const WorkflowRule = predictor_mod.WorkflowRule;
/// Predictive action kind (`preload`, `offload`, `regrow_moe`).
pub const ActionKind = predictor_mod.ActionKind;

/// Legacy v1 auxiliary engine category (mapped 1:1 onto `ResourceId`).
pub const AuxKind = enum(u8) {
    vision = 0,
    stt = 1,
    tts = 2,
    image_gen = 3,
    audio_decide = 4,

    /// Number of legacy auxiliary slots.
    pub const count: usize = 5;

    /// Stable lowercase JSON/telemetry name.
    pub fn asStr(self: AuxKind) []const u8 {
        return switch (self) {
            .vision => "vision",
            .stt => "stt",
            .tts => "tts",
            .image_gen => "image_gen",
            .audio_decide => "audio_decide",
        };
    }

    /// Maps a legacy `AuxKind` onto its canonical atomic `ResourceId`.
    pub fn toResourceId(self: AuxKind) ResourceId {
        return switch (self) {
            .vision => .vision_vit,
            .stt => .audio_stt,
            .tts => .audio_tts,
            .image_gen => .image_dit,
            .audio_decide => .audio_jev,
        };
    }
};

/// Residency tier of a resource managed by `VramArbiter v2`.
pub const Residency = enum(u8) {
    /// On disk only (`0 MiB` pinned RAM, `0 MiB` VRAM).
    cold,
    /// Staged in page-locked host RAM (`0 MiB` VRAM).
    pinned_host,
    /// Soft-evicted in VRAM: zero DMA cost to reuse if uncontested, immediately
    /// evicted on GDSF priority when another resource or `llm.moe` needs space.
    reclaimable,
    /// Active or within warm TTL in GPU VRAM.
    gpu_resident,

    /// Stable lowercase JSON/telemetry name.
    pub fn asStr(self: Residency) []const u8 {
        return switch (self) {
            .cold => "cold",
            .pinned_host => "pinned_host",
            .reclaimable => "reclaimable",
            .gpu_resident => "gpu_resident",
        };
    }
};

/// Explicit per-resource residency policy (`POST /v1/vram/policy`).
pub const ResourceMode = enum(u8) {
    /// Managed automatically by GDSF eviction, TTL, and Markov/workflow prefetch.
    auto,
    /// Strictly protected from automatic eviction (counts against ceiling).
    pinned,
    /// Immediately freed on lease release (`0 MiB` at rest).
    ephemeral,
    /// Disabled: `acquire` returns `granted = false` and existing residency is evicted.
    off,

    /// Parses `"auto"`, `"pinned"`, `"ephemeral"`, or `"off"`.
    pub fn parse(raw: []const u8) ?ResourceMode {
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        if (std.mem.eql(u8, raw, "pinned")) return .pinned;
        if (std.mem.eql(u8, raw, "ephemeral")) return .ephemeral;
        if (std.mem.eql(u8, raw, "off")) return .off;
        return null;
    }

    /// Canonical lowercase JSON string.
    pub fn asStr(self: ResourceMode) []const u8 {
        return @tagName(self);
    }
};

/// Callback invoked when `VramArbiter` evicts a `.gpu_resident` / `.reclaimable`
/// resource's GPU buffers back to `.pinned_host` / `.cold`.
pub const EvictFn = *const fn (ctx: *anyopaque) void;

/// Optional callback invoked when `VramArbiter` drops pinned host RAM (`max_pinned_mib`).
pub const EvictPinnedFn = *const fn (ctx: *anyopaque) void;

/// Optional callback invoked to preload a resource onto GPU (or async stream).
pub const PreloadFn = *const fn (ctx: *anyopaque) bool;

/// Card-wide VRAM sample returned by `MemInfoHook`.
pub const CardMemSample = struct {
    used_mib: u64,
    total_mib: u64,
};

/// Injectable card VRAM probe (`cuda.memInfo()` in production, deterministic mock in tests).
pub const MemInfoHook = struct {
    ctx: *anyopaque,
    queryFn: *const fn (ctx: *anyopaque) ?CardMemSample,
};

/// Bridge to `ElasticExpertPool` (`llm.moe`) for sovereign shrink/grow control.
pub const ElasticHook = struct {
    ctx: *anyopaque,
    /// Returns current resident MoE VRAM budget in MiB.
    currentMoeMib: *const fn (ctx: *anyopaque) u64,
    /// Adjusts resident MoE VRAM budget to `target_mib`.
    setMoeMib: *const fn (ctx: *anyopaque, target_mib: u64, sync: bool) void,
    /// Single elastic slab granularity in bytes.
    slab_bytes: u64,
    /// Maximum possible resident MoE VRAM in MiB (`0` = unknown / do not auto-grow past current).
    max_moe_mib: u64 = 16_640,
    /// Optional live cache hit-rate probe (`[0.0, 1.0]`) for cheap-knee & PCIe congestion checks.
    hitRateFn: ?*const fn (ctx: *anyopaque) f64 = null,
};

/// Optional bridge to elastic `llm.kv_hot` VRAM hot-pool sizing.
pub const KvElasticHook = struct {
    ctx: *anyopaque,
    currentKvMib: *const fn (ctx: *anyopaque) u64,
    setKvMib: *const fn (ctx: *anyopaque, target_mib: u64) void,
};

/// Registration parameters for a managed resource slot.
pub const RegisterConfig = struct {
    /// Initial residency tier.
    initial_state: Residency = .pinned_host,
    /// Policy mode (`auto`, `pinned`, `ephemeral`, `off`).
    mode: ResourceMode = .auto,
    /// Bytes held in page-locked host RAM (`0` if `.cold`).
    pinned_bytes: u64 = 0,
    /// Expected GPU VRAM footprint when resident (used for preload headroom planning).
    typical_vram_bytes: u64 = 0,
    /// Idle timeout in ms before transitioning `.gpu_resident -> .reclaimable` (`0` = ephemeral).
    idle_ttl_ms: u64 = 0,
    /// Estimated PCIe/NVMe reload cost in ms (drives GDSF eviction priority and prefetch lead window).
    reload_cost_ms: f32 = 40.0,
    /// Optional layer-streaming fallback VRAM footprint in bytes (e.g. `120 MiB` for `audio.jev`).
    streaming_fallback_bytes: u64 = 0,
    /// Callback releasing GPU VRAM buffers.
    evict_ctx: ?*anyopaque = null,
    evictFn: ?EvictFn = null,
    /// Optional callback releasing pinned host RAM buffers.
    evictPinnedFn: ?EvictPinnedFn = null,
    /// Optional callback preloading GPU VRAM buffers ahead of use.
    preloadFn: ?PreloadFn = null,
};

/// Active VRAM lease token returned by `acquire` / `acquireResource`.
pub const Lease = struct {
    res: ResourceId = .vision_vit,
    kind: AuxKind = .vision,
    requested_bytes: u64 = 0,
    granted: bool = true,
    /// True when the full footprint could not fit and the caller should run in
    /// low-VRAM layer-streaming fallback mode (e.g. `audio.jev` `< 120 MiB`).
    streaming_fallback: bool = false,
};

/// Read-only telemetry for one resource slot.
pub const SlotTelemetry = struct {
    id: ResourceId = .vision_vit,
    registered: bool = false,
    state: Residency = .cold,
    mode: ResourceMode = .auto,
    pinned_bytes: u64 = 0,
    vram_bytes: u64 = 0,
    idle_ttl_ms: u64 = 0,
    active_leases: u32 = 0,
    total_reloads: u64 = 0,
    total_evictions: u64 = 0,
    gdsf_score: f32 = 0.0,
};

/// Legacy 5-slot telemetry snapshot for `/health` & `/v1/metrics` backward compatibility.
pub const Snapshot = struct {
    vision: SlotTelemetry = .{},
    stt: SlotTelemetry = .{},
    tts: SlotTelemetry = .{},
    image_gen: SlotTelemetry = .{},
    audio_decide: SlotTelemetry = .{},
    total_aux_vram_mib: u64 = 0,
    total_aux_pinned_mib: u64 = 0,
    prefetch_hits: u64 = 0,
    prefetch_wasted: u64 = 0,
};

/// Full `GET /v1/vram/status` telemetry snapshot covering all 9 atomic resources.
pub const StatusSnapshot = struct {
    card_used_mib: u64 = 0,
    card_total_mib: u64 = 0,
    vram_ceiling_mib: u64 = 22_000,
    hard_ceiling_mib: u64 = 22 * 1024,
    auto_vram_enabled: bool = false,
    moe_vram_mib: u64 = 0,
    moe_max_mib: u64 = 0,
    moe_min_mib: u64 = 0,
    moe_hit_rate: f64 = 1.0,
    kv_hot_mib: u64 = 0,
    kv_hot_min_mib: u64 = 0,
    total_aux_vram_mib: u64 = 0,
    total_pinned_mib: u64 = 0,
    max_pinned_mib: u64 = 0,
    prefetch_hits: u64 = 0,
    prefetch_wasted: u64 = 0,
    workflow_rules: usize = 0,
    resources: [ResourceId.count]SlotTelemetry = undefined,
};

/// Result of one `tickAutoVram` periodic governance cycle.
pub const AutoVramTickResult = struct {
    card_used_mib: u64 = 0,
    card_total_mib: u64 = 0,
    evicted_aux: u32 = 0,
    shrunk_moe: bool = false,
    grew_moe: bool = false,
    new_moe_mib: u64 = 0,
};

const ResourceSlot = struct {
    registered: bool = false,
    state: Residency = .cold,
    mode: ResourceMode = .auto,
    pinned_bytes: u64 = 0,
    typical_vram_bytes: u64 = 0,
    vram_bytes: u64 = 0,
    idle_ttl_ms: u64 = 0,
    reload_cost_ms: f32 = 40.0,
    streaming_fallback_bytes: u64 = 0,
    last_used_ms: i64 = 0,
    active_leases: u32 = 0,
    total_reloads: u64 = 0,
    total_evictions: u64 = 0,
    ewma_freq: f32 = 0.25,
    evict_ctx: ?*anyopaque = null,
    evictFn: ?EvictFn = null,
    evictPinnedFn: ?EvictPinnedFn = null,
    preloadFn: ?PreloadFn = null,

    fn gdsfScore(self: ResourceSlot) f32 {
        const vram_mib: f32 = @max(1.0, @as(f32, @floatFromInt(self.vram_bytes >> 20)));
        return (self.ewma_freq * @max(1.0, self.reload_cost_ms)) / vram_mib;
    }

    fn pinnedGdsfScore(self: ResourceSlot) f32 {
        const pin_mib: f32 = @max(1.0, @as(f32, @floatFromInt(self.pinned_bytes >> 20)));
        return (self.ewma_freq * @max(1.0, self.reload_cost_ms)) / pin_mib;
    }
};

/// Thread-safe sovereign GPU VRAM & Pinned-RAM orchestrator (`#88`).
pub const VramArbiter = struct {
    io: std.Io,
    mu: std.Io.Mutex = .init,

    /// Active card-wide VRAM ceiling in MiB (adjustable via `/v1/vram/policy`).
    vram_ceiling_mib: u64,
    /// Hard safety ceiling in MiB that policy updates cannot exceed.
    hard_ceiling_mib: u64,
    /// Enables sovereign periodic `--auto-vram` pressure shrink / idle MoE grow.
    auto_vram_enabled: bool = false,
    /// Safety reserve kept free below `vram_ceiling_mib` for desktop / transient scratch.
    headroom_mib: u64 = 384,
    /// Step size for gradual MoE slab regrowth in MiB.
    vram_step_mib: u64 = 520,
    /// Cooldown in ms before growing MoE slabs back after card VRAM falls below low-water.
    vram_grow_cooldown_ms: u64 = 2_000,
    low_water_since_ms: ?i64 = null,

    /// Hard minimum MoE VRAM floor in MiB (never auto-shrunk below this).
    moe_min_mib: u64 = 0,
    /// Cheap MoE knee drop (MiB) used before evicting warm auxiliary engines when hit_rate >= 0.98.
    moe_knee_drop_mib: u64 = 4_096,
    /// Hard minimum `llm.kv_hot` VRAM floor in MiB.
    kv_hot_min_mib: u64 = 0,

    /// Global pinned host RAM budget in MiB (`0` = unlimited) and eviction hysteresis.
    max_pinned_mib: u64 = 0,
    pinned_hysteresis_mib: u64 = 1_024,

    elastic: ?ElasticHook = null,
    kv_elastic: ?KvElasticHook = null,
    mem_info: ?MemInfoHook = null,

    slots: [ResourceId.count]ResourceSlot = @splat(.{}),
    predictor: predictor_mod.Predictor = predictor_mod.Predictor.init(),

    /// Last observed card VRAM sample (cached for `/v1/vram/status`).
    last_card_used_mib: u64 = 0,
    last_card_total_mib: u64 = 0,

    /// Lock-free count of active real-time audio (`stt`/`tts`/`jev`) GPU leases.
    audio_active: std.atomic.Value(u32) = .init(0),

    /// Initializes a sovereign `VramArbiter v2` with all resource slots `.cold`.
    pub fn init(io: std.Io, vram_ceiling_mib: u64) VramArbiter {
        return .{
            .io = io,
            .vram_ceiling_mib = vram_ceiling_mib,
            .hard_ceiling_mib = @max(vram_ceiling_mib, 22 * 1024),
        };
    }

    /// True while any real-time STT, TTS, or Jev lease is actively executing on the GPU.
    pub fn isAudioActive(self: *const VramArbiter) bool {
        return self.audio_active.load(.acquire) > 0;
    }

    /// Configures `--auto-vram` governance parameters inside the single sovereign controller.
    pub fn configureAutoVram(
        self: *VramArbiter,
        enabled: bool,
        ceiling_mib: u64,
        hard_ceiling_mib: u64,
        step_mib: u64,
        cooldown_ms: u64,
    ) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.hard_ceiling_mib = @max(@as(u64, 4096), hard_ceiling_mib);
        self.vram_ceiling_mib = std.math.clamp(ceiling_mib, @as(u64, 4096), self.hard_ceiling_mib);
        self.auto_vram_enabled = enabled;
        self.vram_step_mib = @max(@as(u64, 104), step_mib);
        self.vram_grow_cooldown_ms = cooldown_ms;
        self.low_water_since_ms = null;
    }

    /// Attaches or clears the live card VRAM probe (pass `defaultCudaMemInfoHook()` on GPU).
    pub fn setMemInfoHook(self: *VramArbiter, hook: ?MemInfoHook) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.mem_info = hook;
    }

    /// Returns a production `MemInfoHook` backed by `cuda.memInfo()`.
    pub fn defaultCudaMemInfoHook() MemInfoHook {
        const adapter = struct {
            // zlinter-disable-next-line no_host_global_vars - Stateless non-null ctx sentinel for C-style MemInfoHook vtable
            var sentinel: u8 = 0;
            fn query(_: *anyopaque) ?CardMemSample {
                const mi = cuda.memInfo() catch return null;
                return .{
                    .used_mib = mi.used() >> 20,
                    .total_mib = mi.total >> 20,
                };
            }
        };
        return .{ .ctx = &adapter.sentinel, .queryFn = adapter.query };
    }

    /// Attaches or clears the `ElasticExpertPool` (`llm.moe`) slab handoff hook.
    pub fn setElasticHook(self: *VramArbiter, hook: ?ElasticHook) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.elastic = hook;
        const s = &self.slots[@backingInt(ResourceId.llm_moe)];
        s.registered = hook != null;
        if (hook) |h| {
            s.state = .gpu_resident;
            s.vram_bytes = h.currentMoeMib(h.ctx) << 20;
        }
    }

    /// Attaches or clears the optional elastic `llm.kv_hot` VRAM pool hook.
    pub fn setKvElasticHook(self: *VramArbiter, hook: ?KvElasticHook) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.kv_elastic = hook;
        const s = &self.slots[@backingInt(ResourceId.llm_kv_hot)];
        s.registered = hook != null;
        if (hook) |h| {
            s.state = .gpu_resident;
            s.vram_bytes = h.currentKvMib(h.ctx) << 20;
        }
    }

    /// Registers a resource by legacy `AuxKind`.
    pub fn register(self: *VramArbiter, kind: AuxKind, cfg: RegisterConfig) void {
        self.registerResource(kind.toResourceId(), cfg);
    }

    /// Registers an atomic `ResourceId` with its footprint, policy, TTL, and callbacks.
    pub fn registerResource(self: *VramArbiter, res: ResourceId, cfg: RegisterConfig) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const s = &self.slots[@backingInt(res)];
        s.* = .{
            .registered = true,
            .state = cfg.initial_state,
            .mode = cfg.mode,
            .pinned_bytes = cfg.pinned_bytes,
            .typical_vram_bytes = cfg.typical_vram_bytes,
            .vram_bytes = 0,
            .idle_ttl_ms = cfg.idle_ttl_ms,
            .reload_cost_ms = cfg.reload_cost_ms,
            .streaming_fallback_bytes = cfg.streaming_fallback_bytes,
            .last_used_ms = 0,
            .active_leases = 0,
            .total_reloads = 0,
            .total_evictions = 0,
            .ewma_freq = 0.25,
            .evict_ctx = cfg.evict_ctx,
            .evictFn = cfg.evictFn,
            .evictPinnedFn = cfg.evictPinnedFn,
            .preloadFn = cfg.preloadFn,
        };
        self.enforcePinnedBudgetLocked(res);
    }

    /// Unregisters a legacy `AuxKind` slot.
    pub fn unregister(self: *VramArbiter, kind: AuxKind) void {
        self.unregisterResource(kind.toResourceId());
    }

    /// Unregisters an atomic `ResourceId` and allows MoE to regrow if VRAM was freed.
    pub fn unregisterResource(self: *VramArbiter, res: ResourceId) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const s = &self.slots[@backingInt(res)];
        const had_vram = s.vram_bytes > 0;
        s.* = .{};
        if (had_vram) self.regrowMoeToCeilingLocked(true);
    }

    /// Legacy v1 `acquire(AuxKind, ...)` wrapper delegating to `acquireResource`.
    pub fn acquire(self: *VramArbiter, kind: AuxKind, need_bytes: u64, now_ms: i64) Lease {
        var lease = self.acquireResource(kind.toResourceId(), need_bytes, now_ms);
        lease.kind = kind;
        return lease;
    }

    /// Acquires GPU VRAM for `res` via the cost-aware eviction cascade:
    /// 1. Free card headroom under `vram_ceiling_mib`.
    /// 2. Cheap `llm.moe` knee shrink (`hit_rate >= 0.98`, up to `moe_knee_drop_mib`).
    /// 3. Evict idle non-pinned `.reclaimable` / `.gpu_resident` discrete units in ascending GDSF order.
    /// 4. Shrink `llm.moe` to `moe_min_mib` and `llm.kv_hot` to `kv_hot_min_mib`.
    /// 5. Streaming-fallback lease if supported, else `granted = false`.
    pub fn acquireResource(self: *VramArbiter, res: ResourceId, need_bytes: u64, now_ms: i64) Lease {
        self.mu.lockUncancelable(self.io);

        const idx = @backingInt(res);
        const s = &self.slots[idx];
        if (s.mode == .off) {
            self.mu.unlock(self.io);
            return .{ .res = res, .requested_bytes = need_bytes, .granted = false };
        }

        // Update EWMA access frequency for GDSF scoring.
        const dt_s: f32 = if (s.last_used_ms > 0 and now_ms > s.last_used_ms)
            @as(f32, @floatFromInt(now_ms - s.last_used_ms)) / 1000.0
        else
            10.0;
        const decay_f: f32 = @exp(-dt_s / 60.0);
        s.ewma_freq = s.ewma_freq * decay_f + 1.0;

        const was_in_vram = (s.state == .gpu_resident or s.state == .reclaimable);
        const extra_bytes: u64 = if (need_bytes > s.vram_bytes) need_bytes - s.vram_bytes else 0;
        const extra_mib: u64 = (extra_bytes + (1 << 20) - 1) >> 20;

        // Notify predictor of stage start so prefetch hits are credited and transitions learned.
        const bus = self.buildBusContextLocked();
        _ = self.predictor.onStageEvent(res, .start, 0.0, now_ms, bus);

        if (extra_mib > 0) {
            const ok = self.ensureVramRoomLocked(res, extra_mib);
            if (!ok) {
                // Step 5: try layer-streaming fallback (e.g. audio.jev < 120 MiB) if configured.
                if (s.streaming_fallback_bytes > 0 and s.streaming_fallback_bytes < need_bytes) {
                    const fb_extra: u64 = if (s.streaming_fallback_bytes > s.vram_bytes) s.streaming_fallback_bytes - s.vram_bytes else 0;
                    const fb_mib: u64 = (fb_extra + (1 << 20) - 1) >> 20;
                    if (fb_mib == 0 or self.ensureVramRoomLocked(res, fb_mib)) {
                        s.registered = true;
                        s.active_leases += 1;
                        if (res.isRealTimeAudio()) _ = self.audio_active.fetchAdd(1, .acq_rel);
                        s.last_used_ms = now_ms;
                        s.vram_bytes = @max(s.vram_bytes, s.streaming_fallback_bytes);
                        if (!was_in_vram) {
                            s.state = .gpu_resident;
                            s.total_reloads += 1;
                        } else {
                            s.state = .gpu_resident;
                        }
                        self.mu.unlock(self.io);
                        return .{
                            .res = res,
                            .requested_bytes = s.streaming_fallback_bytes,
                            .granted = true,
                            .streaming_fallback = true,
                        };
                    }
                }
                self.mu.unlock(self.io);
                return .{ .res = res, .requested_bytes = need_bytes, .granted = false };
            }
        }

        s.registered = true;
        s.active_leases += 1;
        if (res.isRealTimeAudio()) _ = self.audio_active.fetchAdd(1, .acq_rel);
        s.last_used_ms = now_ms;
        if (need_bytes > s.vram_bytes) s.vram_bytes = need_bytes;
        if (!was_in_vram) {
            s.total_reloads += 1;
        }
        s.state = .gpu_resident;
        self.mu.unlock(self.io);

        return .{
            .res = res,
            .requested_bytes = need_bytes,
            .granted = true,
        };
    }

    /// Releases an active `Lease`. When `stay_resident == false` (or `mode == .ephemeral`)
    /// and no other leases remain, immediately drops GPU residency and lets `llm.moe`
    /// regrow up to live card ceiling (never exceeding `vram_ceiling_mib`).
    pub fn release(self: *VramArbiter, lease: Lease, stay_resident: bool, now_ms: i64) void {
        if (!lease.granted) return;
        const res = lease.res;

        self.mu.lockUncancelable(self.io);
        const s = &self.slots[@backingInt(res)];
        if (s.active_leases > 0) {
            s.active_leases -= 1;
            if (res.isRealTimeAudio()) _ = self.audio_active.fetchSub(1, .acq_rel);
        }
        s.last_used_ms = now_ms;

        const force_ephemeral = (!stay_resident) or (s.mode == .ephemeral) or (s.mode == .off);
        if (force_ephemeral and s.active_leases == 0 and (s.state == .gpu_resident or s.state == .reclaimable)) {
            s.vram_bytes = 0;
            s.state = if (s.pinned_bytes > 0) .pinned_host else .cold;
            s.total_evictions += 1;
            self.regrowMoeToCeilingLocked(true);
        }

        const bus = self.buildBusContextLocked();
        const acts = self.predictor.onStageEvent(res, .done, 1.0, now_ms, bus);
        self.mu.unlock(self.io);

        self.executePredictedActions(res, acts.slice(), now_ms);
    }

    /// Records an explicit atomic stage lifecycle event (`start`, `progress`, `done`)
    /// and triggers any eligible workflow / Markov predictive actions.
    pub fn onStageEvent(self: *VramArbiter, res: ResourceId, ev: StageEvent, progress: f32, now_ms: i64) void {
        self.mu.lockUncancelable(self.io);
        const bus = self.buildBusContextLocked();
        const acts = self.predictor.onStageEvent(res, ev, progress, now_ms, bus);
        self.mu.unlock(self.io);
        self.executePredictedActions(res, acts.slice(), now_ms);
    }

    /// Legacy v1 `evict(AuxKind)` wrapper.
    pub fn evict(self: *VramArbiter, kind: AuxKind) bool {
        return self.evictResource(kind.toResourceId());
    }

    /// Explicitly evicts an idle GPU-resident or `.reclaimable` resource back to
    /// `.pinned_host` (or `.cold`), invoking its `evictFn` and regrowing MoE up to
    /// the live card ceiling.
    pub fn evictResource(self: *VramArbiter, res: ResourceId) bool {
        var evict_hook: struct { ctx: ?*anyopaque = null, cb: ?EvictFn = null } = .{};

        self.mu.lockUncancelable(self.io);
        {
            const s = &self.slots[@backingInt(res)];
            if ((s.state != .gpu_resident and s.state != .reclaimable) or s.active_leases > 0) {
                self.mu.unlock(self.io);
                return false;
            }
            evict_hook = .{ .ctx = s.evict_ctx, .cb = s.evictFn };
            s.vram_bytes = 0;
            s.state = if (s.pinned_bytes > 0) .pinned_host else .cold;
            s.total_evictions += 1;
            self.predictor.recordPrefetchWasted(res);
        }
        self.mu.unlock(self.io);

        if (evict_hook.cb) |cb| {
            if (evict_hook.ctx) |ctx| cb(ctx);
        }

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.regrowMoeToCeilingLocked(true);
        return true;
    }

    /// Explicitly preloads a registered discrete resource if it has a `preloadFn`
    /// and fits under `vram_ceiling_mib`.
    pub fn preloadResource(self: *VramArbiter, res: ResourceId, now_ms: i64) bool {
        var preload_hook: struct { ctx: ?*anyopaque = null, cb: ?PreloadFn = null } = .{};
        var need_bytes: u64 = 0;

        self.mu.lockUncancelable(self.io);
        const s = &self.slots[@backingInt(res)];
        if (!s.registered or s.mode == .off or s.state == .gpu_resident or s.state == .reclaimable) {
            self.mu.unlock(self.io);
            return s.state == .gpu_resident or s.state == .reclaimable;
        }
        need_bytes = if (s.typical_vram_bytes > 0) s.typical_vram_bytes else s.pinned_bytes;
        const need_mib = (need_bytes + (1 << 20) - 1) >> 20;
        if (need_mib > 0 and !self.ensureVramRoomLocked(res, need_mib)) {
            self.mu.unlock(self.io);
            return false;
        }
        preload_hook = .{ .ctx = s.evict_ctx, .cb = s.preloadFn };
        self.mu.unlock(self.io);

        if (preload_hook.cb) |cb| {
            if (preload_hook.ctx) |ctx| {
                if (!cb(ctx)) return false;
            }
        }

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const slot = &self.slots[@backingInt(res)];
        slot.state = .reclaimable;
        slot.vram_bytes = need_bytes;
        slot.last_used_ms = now_ms;
        slot.total_reloads += 1;
        return true;
    }

    /// Updates a resource's explicit residency policy (`auto`, `pinned`, `ephemeral`, `off`).
    pub fn setResourceMode(self: *VramArbiter, res: ResourceId, mode: ResourceMode) void {
        self.mu.lockUncancelable(self.io);
        self.slots[@backingInt(res)].mode = mode;
        const should_evict = (mode == .off or mode == .ephemeral) and
            self.slots[@backingInt(res)].active_leases == 0 and
            (self.slots[@backingInt(res)].state == .gpu_resident or self.slots[@backingInt(res)].state == .reclaimable);
        self.mu.unlock(self.io);
        if (should_evict) _ = self.evictResource(res);
    }

    /// Updates global VRAM / Pinned-RAM bounds (`POST /v1/vram/policy`).
    pub fn setBounds(
        self: *VramArbiter,
        ceiling_mib: ?u64,
        moe_min_mib: ?u64,
        kv_hot_min_mib: ?u64,
        max_pinned_mib: ?u64,
        auto_vram: ?bool,
    ) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (ceiling_mib) |c| {
            self.vram_ceiling_mib = std.math.clamp(c, @as(u64, 4096), self.hard_ceiling_mib);
            self.low_water_since_ms = null;
        }
        if (moe_min_mib) |m| self.moe_min_mib = m;
        if (kv_hot_min_mib) |k| self.kv_hot_min_mib = k;
        if (max_pinned_mib) |p| {
            self.max_pinned_mib = p;
            self.enforcePinnedBudgetLocked(null);
        }
        if (auto_vram) |a| {
            self.auto_vram_enabled = a;
            self.low_water_since_ms = null;
        }
    }

    /// Applies a named workload preset (`"auto"`, `"voice"`, `"code"`, `"image"`).
    pub fn applyPreset(self: *VramArbiter, preset: []const u8) bool {
        self.mu.lockUncancelable(self.io);
        if (std.mem.eql(u8, preset, "auto")) {
            for (&self.slots) |*s| s.mode = .auto;
            self.moe_min_mib = 0;
            self.predictor.clearWorkflows(false);
            self.mu.unlock(self.io);
            return true;
        }
        if (std.mem.eql(u8, preset, "voice")) {
            for (&self.slots) |*s| s.mode = .auto;
            self.slots[@backingInt(ResourceId.audio_stt)].mode = .pinned;
            self.slots[@backingInt(ResourceId.audio_tts)].mode = .pinned;
            self.slots[@backingInt(ResourceId.audio_jev)].mode = .pinned;
            self.slots[@backingInt(ResourceId.image_te)].mode = .ephemeral;
            self.slots[@backingInt(ResourceId.image_dit)].mode = .ephemeral;
            self.slots[@backingInt(ResourceId.image_vae)].mode = .ephemeral;
            self.predictor.clearWorkflows(false);
            _ = self.predictor.applyPresetWorkflow("voice");
            self.mu.unlock(self.io);
            return true;
        }
        if (std.mem.eql(u8, preset, "code")) {
            for (&self.slots) |*s| s.mode = .ephemeral;
            self.slots[@backingInt(ResourceId.llm_moe)].mode = .pinned;
            self.slots[@backingInt(ResourceId.llm_kv_hot)].mode = .pinned;
            self.predictor.clearWorkflows(false);
            self.mu.unlock(self.io);
            // Reclaim any idle audio/image resources immediately for maximum MoE residency.
            inline for (.{ ResourceId.audio_stt, ResourceId.audio_tts, ResourceId.audio_jev, ResourceId.image_te, ResourceId.image_dit, ResourceId.image_vae }) |r| {
                _ = self.evictResource(r);
            }
            return true;
        }
        if (std.mem.eql(u8, preset, "image")) {
            for (&self.slots) |*s| s.mode = .auto;
            self.slots[@backingInt(ResourceId.image_te)].mode = .ephemeral;
            self.slots[@backingInt(ResourceId.image_dit)].mode = .ephemeral;
            self.slots[@backingInt(ResourceId.image_vae)].mode = .ephemeral;
            self.predictor.clearWorkflows(false);
            _ = self.predictor.applyPresetWorkflow("image");
            self.mu.unlock(self.io);
            return true;
        }
        self.mu.unlock(self.io);
        return false;
    }

    /// Replaces or appends declarative workflow rules (`POST /v1/vram/workflows`).
    pub fn setWorkflowRules(self: *VramArbiter, rules: []const WorkflowRule, replace: bool, reset_learning: bool) usize {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (replace) self.predictor.clearWorkflows(reset_learning);
        var added: usize = 0;
        for (rules) |r| {
            if (self.predictor.addRule(r)) added += 1;
        }
        return added;
    }

    /// Installs a named workflow preset (`"voice"`, `"image"`, `"vision"`).
    pub fn applyWorkflowPreset(self: *VramArbiter, name: []const u8, replace: bool) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (replace) self.predictor.clearWorkflows(false);
        return self.predictor.applyPresetWorkflow(name);
    }

    /// Scans idle `.gpu_resident` slots whose `idle_ttl_ms` expired at `now_ms`.
    /// When `llm.moe` has headroom to grow (or no live `mem_info` probe is attached),
    /// physically evicts expired non-pinned slots and returns MoE slabs; otherwise
    /// soft-evicts them to `.reclaimable` (0 wasted DMA until space is needed).
    pub fn tickEvictions(self: *VramArbiter, now_ms: i64) u32 {
        var to_evict: [ResourceId.count]bool = @splat(false);

        self.mu.lockUncancelable(self.io);
        const moe_wants_space = blk: {
            const h = self.elastic orelse break :blk true;
            break :blk h.currentMoeMib(h.ctx) < h.max_moe_mib;
        };
        for (&self.slots, 0..) |*s, idx| {
            const res: ResourceId = @fromBackingInt(@intCast(idx));
            if (res.isElastic() or s.mode == .pinned) continue;
            if (s.state == .gpu_resident and s.active_leases == 0 and s.idle_ttl_ms > 0) {
                const elapsed: i64 = now_ms - s.last_used_ms;
                if (elapsed >= @as(i64, @intCast(s.idle_ttl_ms))) {
                    if (moe_wants_space or self.mem_info == null) {
                        to_evict[idx] = true;
                    } else {
                        // Soft-evict: zero DMA wasted while card has spare headroom.
                        s.state = .reclaimable;
                    }
                }
            }
        }
        self.mu.unlock(self.io);

        var evicted: u32 = 0;
        for (to_evict, 0..) |do_evict, idx| {
            if (do_evict) {
                if (self.evictResource(@fromBackingInt(@intCast(idx)))) evicted += 1;
            }
        }
        return evicted;
    }

    /// Sovereign periodic governance tick (replaces `MultiClientHub.handleAutoVramTick`):
    /// 1. Processes TTL expirations (`tickEvictions`).
    /// 2. Queries live card VRAM (`MemInfoHook`).
    /// 3. If `card_used_mib > vram_ceiling_mib`, evicts `.reclaimable` units first then
    ///    shrinks `llm.moe` cleanly down to `target_card_mib`.
    /// 4. If idle & `card_used_mib < low_water_mib` for `vram_grow_cooldown_ms`, grows
    ///    `llm.moe` smoothly up to `min(max_moe_mib, target_card_mib)` (never exceeding ceiling).
    pub fn tickAutoVram(self: *VramArbiter, now_ms: i64) AutoVramTickResult {
        var res: AutoVramTickResult = .{};
        res.evicted_aux = self.tickEvictions(now_ms);

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        const sample = self.queryCardMemLocked() orelse return res;
        res.card_used_mib = sample.used_mib;
        res.card_total_mib = sample.total_mib;

        const hook = self.elastic orelse return res;
        const cur_moe_mib = hook.currentMoeMib(hook.ctx);
        res.new_moe_mib = cur_moe_mib;
        self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = cur_moe_mib << 20;

        if (!self.auto_vram_enabled) return res;

        const slab_mib: u64 = @max(@as(u64, 1), hook.slab_bytes >> 20);
        const ceiling_mib = self.vram_ceiling_mib;
        const target_card_mib = if (ceiling_mib > self.headroom_mib) ceiling_mib - self.headroom_mib else 0;
        const low_water_mib = if (target_card_mib > 4 * slab_mib) target_card_mib - 4 * slab_mib else 0;

        if (sample.used_mib > ceiling_mib) {
            const raw_excess = sample.used_mib - target_card_mib;
            // First try evicting any `.reclaimable` discrete slots before hurting MoE.
            const reclaimed = self.evictReclaimableLocked(null, raw_excess);
            const rem_excess = raw_excess -| reclaimed;
            if (rem_excess > 0 and cur_moe_mib > self.moe_min_mib) {
                const drop = @max(slab_mib, ((rem_excess + slab_mib - 1) / slab_mib) * slab_mib);
                const next_mib = @max(self.moe_min_mib, cur_moe_mib -| drop);
                if (next_mib < cur_moe_mib) {
                    hook.setMoeMib(hook.ctx, next_mib, false);
                    res.shrunk_moe = true;
                    res.new_moe_mib = next_mib;
                    self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = next_mib << 20;
                }
            }
            self.low_water_since_ms = null;
            return res;
        }

        if (sample.used_mib < low_water_mib and cur_moe_mib < hook.max_moe_mib) {
            if (self.low_water_since_ms) |since| {
                const elapsed: u64 = if (now_ms > since) @intCast(now_ms - since) else 0;
                if (elapsed >= self.vram_grow_cooldown_ms) {
                    const avail = target_card_mib -| sample.used_mib;
                    const add = @min(avail, self.vram_step_mib);
                    if (add >= slab_mib) {
                        const next_mib = @min(hook.max_moe_mib, cur_moe_mib + add);
                        if (next_mib > cur_moe_mib) {
                            hook.setMoeMib(hook.ctx, next_mib, false);
                            res.grew_moe = true;
                            res.new_moe_mib = next_mib;
                            self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = next_mib << 20;
                            self.low_water_since_ms = now_ms;
                        }
                    }
                }
            } else {
                self.low_water_since_ms = now_ms;
            }
        } else {
            self.low_water_since_ms = null;
        }
        return res;
    }

    /// Returns a legacy 5-slot telemetry snapshot for `/health`.
    pub fn snapshot(self: *VramArbiter) Snapshot {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        var total_vram: u64 = 0;
        var total_pinned: u64 = 0;
        for (self.slots, 0..) |s, i| {
            const rid: ResourceId = @fromBackingInt(@intCast(i));
            if (!rid.isElastic()) total_vram += s.vram_bytes;
            total_pinned += s.pinned_bytes;
        }
        return .{
            .vision = self.slotTelemetryLocked(.vision_vit),
            .stt = self.slotTelemetryLocked(.audio_stt),
            .tts = self.slotTelemetryLocked(.audio_tts),
            .image_gen = self.slotTelemetryLocked(.image_dit),
            .audio_decide = self.slotTelemetryLocked(.audio_jev),
            .total_aux_vram_mib = total_vram >> 20,
            .total_aux_pinned_mib = total_pinned >> 20,
            .prefetch_hits = self.predictor.total_prefetch_hits,
            .prefetch_wasted = self.predictor.total_prefetch_wasted,
        };
    }

    /// Returns the full unified `GET /v1/vram/status` snapshot across all 9 atomic resources.
    pub fn statusSnapshot(self: *VramArbiter) StatusSnapshot {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        _ = self.queryCardMemLocked();
        var out: StatusSnapshot = .{
            .card_used_mib = self.last_card_used_mib,
            .card_total_mib = self.last_card_total_mib,
            .vram_ceiling_mib = self.vram_ceiling_mib,
            .hard_ceiling_mib = self.hard_ceiling_mib,
            .auto_vram_enabled = self.auto_vram_enabled,
            .moe_min_mib = self.moe_min_mib,
            .kv_hot_min_mib = self.kv_hot_min_mib,
            .max_pinned_mib = self.max_pinned_mib,
            .prefetch_hits = self.predictor.total_prefetch_hits,
            .prefetch_wasted = self.predictor.total_prefetch_wasted,
            .workflow_rules = self.predictor.rule_count,
        };
        if (self.elastic) |h| {
            out.moe_vram_mib = h.currentMoeMib(h.ctx);
            out.moe_max_mib = h.max_moe_mib;
            out.moe_hit_rate = if (h.hitRateFn) |fn_hr| fn_hr(h.ctx) else 1.0;
            self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = out.moe_vram_mib << 20;
        }
        if (self.kv_elastic) |kh| {
            out.kv_hot_mib = kh.currentKvMib(kh.ctx);
            self.slots[@backingInt(ResourceId.llm_kv_hot)].vram_bytes = out.kv_hot_mib << 20;
        }

        var aux_vram: u64 = 0;
        var total_pinned: u64 = 0;
        for (0..ResourceId.count) |i| {
            const rid: ResourceId = @fromBackingInt(@intCast(i));
            const tel = self.slotTelemetryLocked(rid);
            out.resources[i] = tel;
            if (!rid.isElastic()) aux_vram += tel.vram_bytes;
            total_pinned += tel.pinned_bytes;
        }
        out.total_aux_vram_mib = aux_vram >> 20;
        out.total_pinned_mib = total_pinned >> 20;
        return out;
    }

    /// Returns a `cuda.transfer.ResourceHook` bound to `kind` on this arbiter.
    pub fn asResourceHook(self: *VramArbiter, comptime kind: AuxKind) cuda.transfer.ResourceHook {
        const adapter = struct {
            fn acquire(raw_ctx: *anyopaque, need_bytes: u64) bool {
                const arb: *VramArbiter = @ptrCast(@alignCast(raw_ctx));
                const lease = arb.acquire(kind, need_bytes, monotonicMs(arb.io));
                return lease.granted;
            }
            fn release(raw_ctx: *anyopaque, stay_resident: bool) void {
                const arb: *VramArbiter = @ptrCast(@alignCast(raw_ctx));
                arb.release(.{ .res = kind.toResourceId(), .kind = kind, .requested_bytes = 0, .granted = true }, stay_resident, monotonicMs(arb.io));
            }
        };
        return .{
            .ctx = self,
            .acquireFn = adapter.acquire,
            .releaseFn = adapter.release,
        };
    }

    // ---- Internal Orchestration Helpers -------------------------------------

    fn slotTelemetryLocked(self: *const VramArbiter, rid: ResourceId) SlotTelemetry {
        const s = self.slots[@backingInt(rid)];
        return .{
            .id = rid,
            .registered = s.registered,
            .state = s.state,
            .mode = s.mode,
            .pinned_bytes = s.pinned_bytes,
            .vram_bytes = s.vram_bytes,
            .idle_ttl_ms = s.idle_ttl_ms,
            .active_leases = s.active_leases,
            .total_reloads = s.total_reloads,
            .total_evictions = s.total_evictions,
            .gdsf_score = s.gdsfScore(),
        };
    }

    fn queryCardMemLocked(self: *VramArbiter) ?CardMemSample {
        const probe = self.mem_info orelse return null;
        const sample = probe.queryFn(probe.ctx) orelse return null;
        self.last_card_used_mib = sample.used_mib;
        self.last_card_total_mib = sample.total_mib;
        return sample;
    }

    fn buildBusContextLocked(self: *const VramArbiter) predictor_mod.BusContext {
        var ctx: predictor_mod.BusContext = .{
            .audio_active = self.audio_active.load(.acquire) > 0,
            .moe_hit_rate = if (self.elastic) |h| (if (h.hitRateFn) |f| f(h.ctx) else 1.0) else 1.0,
        };
        for (self.slots, 0..) |s, i| {
            ctx.dma_ms[i] = s.reload_cost_ms;
        }
        return ctx;
    }

    /// Computes how many MiB must be freed to fit `need_mib` under `vram_ceiling_mib`.
    fn computeDeficitMibLocked(self: *VramArbiter, need_mib: u64) u64 {
        if (self.queryCardMemLocked()) |sample| {
            const avail = self.vram_ceiling_mib -| sample.used_mib;
            return need_mib -| avail;
        }
        // Fallback when no card VRAM probe is wired (e.g. standalone unit tests without mock card):
        // reserve `need_mib + 1 slab` out of MoE budget relative to `max_moe_mib` when elastic hook is attached.
        if (self.elastic) |h| {
            const slab_mib = @max(@as(u64, 1), h.slab_bytes >> 20);
            const cur_aux = self.totalAuxVramMibLocked();
            const cur_moe = h.currentMoeMib(h.ctx);
            const virtual_used = cur_moe + cur_aux;
            const cap = @min(self.vram_ceiling_mib, h.max_moe_mib);
            const target = virtual_used + need_mib + slab_mib;
            return target -| cap;
        }
        return 0;
    }

    /// Cost-aware eviction cascade attempting to free `need_mib` without exceeding `vram_ceiling_mib`.
    fn ensureVramRoomLocked(self: *VramArbiter, requester: ResourceId, need_mib: u64) bool {
        var deficit = self.computeDeficitMibLocked(need_mib);
        if (deficit == 0) return true;

        // Pass 1: Shrink `llm.moe` within its cheap knee (hit_rate >= 0.98, up to moe_knee_drop_mib).
        if (self.elastic) |h| {
            const hr = if (h.hitRateFn) |f| f(h.ctx) else 1.0;
            const cur_moe = h.currentMoeMib(h.ctx);
            if (hr >= 0.98 and cur_moe > self.moe_min_mib) {
                const knee_floor = @max(self.moe_min_mib, h.max_moe_mib -| self.moe_knee_drop_mib);
                if (cur_moe > knee_floor) {
                    const slab_mib = @max(@as(u64, 1), h.slab_bytes >> 20);
                    const avail_knee = cur_moe - knee_floor;
                    const want = @min(avail_knee, ((deficit + slab_mib - 1) / slab_mib) * slab_mib);
                    const next_moe = cur_moe -| want;
                    if (next_moe < cur_moe) {
                        h.setMoeMib(h.ctx, next_moe, false);
                        self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = next_moe << 20;
                        deficit -|= (cur_moe - next_moe);
                    }
                }
            }
        }
        if (deficit == 0) return true;

        // Pass 2: Evict idle non-pinned discrete units in ascending GDSF score order
        // (`.reclaimable` first, then idle `.gpu_resident`).
        deficit -|= self.evictDiscreteByGdsfLocked(requester, deficit, true);
        if (deficit == 0) return true;
        deficit -|= self.evictDiscreteByGdsfLocked(requester, deficit, false);
        if (deficit == 0) return true;

        // Pass 3: Shrink `llm.moe` down to hard floor `moe_min_mib`, then `llm.kv_hot` to `kv_hot_min_mib`.
        if (self.elastic) |h| {
            const cur_moe = h.currentMoeMib(h.ctx);
            if (cur_moe > self.moe_min_mib) {
                const slab_mib = @max(@as(u64, 1), h.slab_bytes >> 20);
                const max_drop = cur_moe - self.moe_min_mib;
                const want = @min(max_drop, ((deficit + slab_mib - 1) / slab_mib) * slab_mib);
                const next_moe = cur_moe -| want;
                if (next_moe < cur_moe) {
                    h.setMoeMib(h.ctx, next_moe, false);
                    self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = next_moe << 20;
                    deficit -|= (cur_moe - next_moe);
                }
            }
        }
        if (deficit == 0) return true;

        if (self.kv_elastic) |kh| {
            const cur_kv = kh.currentKvMib(kh.ctx);
            if (cur_kv > self.kv_hot_min_mib) {
                const drop = @min(cur_kv - self.kv_hot_min_mib, deficit);
                const next_kv = cur_kv - drop;
                kh.setKvMib(kh.ctx, next_kv);
                self.slots[@backingInt(ResourceId.llm_kv_hot)].vram_bytes = next_kv << 20;
                deficit -|= drop;
            }
        }

        // Re-verify against live card VRAM if a probe is present.
        if (self.queryCardMemLocked()) |sample| {
            return sample.used_mib + need_mib <= self.vram_ceiling_mib;
        }
        return deficit == 0;
    }

    fn evictReclaimableLocked(self: *VramArbiter, skip: ?ResourceId, need_mib: u64) u64 {
        return self.evictDiscreteByGdsfLocked(skip, need_mib, true);
    }

    fn evictDiscreteByGdsfLocked(self: *VramArbiter, skip: ?ResourceId, need_mib: u64, reclaimable_only: bool) u64 {
        const Candidate = struct { idx: usize, score: f32 };
        var cands: [ResourceId.count]Candidate = undefined;
        var n_cands: usize = 0;

        for (self.slots, 0..) |s, i| {
            const rid: ResourceId = @fromBackingInt(@intCast(i));
            if (rid.isElastic()) continue;
            if (skip != null and rid == skip.?) continue;
            if (s.mode == .pinned or s.active_leases > 0 or s.vram_bytes == 0) continue;
            if (reclaimable_only) {
                if (s.state != .reclaimable) continue;
            } else {
                if (s.state != .gpu_resident and s.state != .reclaimable) continue;
            }
            cands[n_cands] = .{ .idx = i, .score = s.gdsfScore() };
            n_cands += 1;
        }

        // Insertion sort ascending by GDSF score (`N <= 7`).
        var i: usize = 1;
        while (i < n_cands) : (i += 1) {
            const key = cands[i];
            var j = i;
            while (j > 0 and cands[j - 1].score > key.score) : (j -= 1) {
                cands[j] = cands[j - 1];
            }
            cands[j] = key;
        }

        var freed_mib: u64 = 0;
        for (cands[0..n_cands]) |c| {
            if (freed_mib >= need_mib) break;
            const s = &self.slots[c.idx];
            const bytes = s.vram_bytes;
            const cb = s.evictFn;
            const ctx = s.evict_ctx;
            s.vram_bytes = 0;
            s.state = if (s.pinned_bytes > 0) .pinned_host else .cold;
            s.total_evictions += 1;
            self.predictor.recordPrefetchWasted(@fromBackingInt(@intCast(c.idx)));
            if (cb) |f| {
                if (ctx) |cx| f(cx);
            }
            freed_mib += (bytes + (1 << 20) - 1) >> 20;
        }
        return freed_mib;
    }

    /// Enforces `max_pinned_mib` with hysteresis by demoting lowest-GDSF idle
    /// `.pinned_host` resources to `.cold` (`evictPinnedFn`).
    fn enforcePinnedBudgetLocked(self: *VramArbiter, protect: ?ResourceId) void {
        if (self.max_pinned_mib == 0) return;
        var total_mib: u64 = 0;
        for (self.slots) |s| total_mib += s.pinned_bytes >> 20;
        if (total_mib <= self.max_pinned_mib) return;

        const target_mib = self.max_pinned_mib -| self.pinned_hysteresis_mib;
        const Candidate = struct { idx: usize, score: f32 };
        var cands: [ResourceId.count]Candidate = undefined;
        var n_cands: usize = 0;
        for (self.slots, 0..) |s, i| {
            const rid: ResourceId = @fromBackingInt(@intCast(i));
            if (protect != null and rid == protect.?) continue;
            if (s.mode == .pinned or s.active_leases > 0 or s.pinned_bytes == 0) continue;
            cands[n_cands] = .{ .idx = i, .score = s.pinnedGdsfScore() };
            n_cands += 1;
        }

        var i: usize = 1;
        while (i < n_cands) : (i += 1) {
            const key = cands[i];
            var j = i;
            while (j > 0 and cands[j - 1].score > key.score) : (j -= 1) {
                cands[j] = cands[j - 1];
            }
            cands[j] = key;
        }

        for (cands[0..n_cands]) |c| {
            if (total_mib <= target_mib) break;
            const s = &self.slots[c.idx];
            const dropped_mib = s.pinned_bytes >> 20;
            if (s.evictPinnedFn) |f| {
                if (s.evict_ctx) |cx| f(cx);
            }
            s.pinned_bytes = 0;
            if (s.state == .pinned_host) s.state = .cold;
            total_mib -|= dropped_mib;
        }
    }

    /// Sovereign MoE reconciliation: never relies on a stale `saved_moe_mib`! Always
    /// computes the exact safe MoE budget from live card VRAM (or virtual total when
    /// unprobed) under `vram_ceiling_mib` — shrinking immediately if an external spike
    /// pushed the card above ceiling, or regrowing into available headroom.
    fn regrowMoeToCeilingLocked(self: *VramArbiter, sync: bool) void {
        const h = self.elastic orelse return;
        const cur_moe = h.currentMoeMib(h.ctx);
        const slab_mib = @max(@as(u64, 1), h.slab_bytes >> 20);

        if (self.queryCardMemLocked()) |sample| {
            const target_card = self.vram_ceiling_mib -| self.headroom_mib;
            if (sample.used_mib > self.vram_ceiling_mib) {
                const floor = @min(cur_moe, self.moe_min_mib);
                const raw_excess = sample.used_mib - target_card;
                const aligned_excess = ((raw_excess + slab_mib - 1) / slab_mib) * slab_mib;
                const next_moe = @max(floor, cur_moe -| aligned_excess);
                if (next_moe < cur_moe) {
                    h.setMoeMib(h.ctx, next_moe, false);
                    self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = next_moe << 20;
                }
                return;
            }
            if (cur_moe >= h.max_moe_mib or sample.used_mib >= target_card) return;
            const avail = target_card - sample.used_mib;
            if (avail < slab_mib) return;
            const aligned_add = (avail / slab_mib) * slab_mib;
            const next_moe = @min(h.max_moe_mib, cur_moe + aligned_add);
            if (next_moe > cur_moe) {
                h.setMoeMib(h.ctx, next_moe, sync);
                self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = next_moe << 20;
            }
            return;
        }

        if (cur_moe >= h.max_moe_mib) return;

        // Unprobed fallback (unit tests without a MemInfoHook): regrow up to `max_moe_mib - aux`.
        const aux_mib = self.totalAuxVramMibLocked();
        const cap = @min(self.vram_ceiling_mib, h.max_moe_mib);
        const target_moe = if (aux_mib == 0) cap else cap -| (aux_mib + slab_mib);
        if (target_moe != cur_moe) {
            h.setMoeMib(h.ctx, target_moe, sync);
            self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = target_moe << 20;
        }
    }

    fn executePredictedActions(self: *VramArbiter, src: ResourceId, actions: []const predictor_mod.Action, now_ms: i64) void {
        for (actions) |act| {
            switch (act.kind) {
                .offload => {
                    _ = self.evictResource(act.target);
                },
                .preload => {
                    if (self.preloadResource(act.target, now_ms)) {
                        self.mu.lockUncancelable(self.io);
                        self.predictor.recordPrefetchIssued(src, act.target, now_ms);
                        self.mu.unlock(self.io);
                    }
                },
                .regrow_moe => {
                    self.mu.lockUncancelable(self.io);
                    self.regrowMoeToCeilingLocked(false);
                    self.mu.unlock(self.io);
                },
            }
        }
    }

    fn totalAuxVramMibLocked(self: *const VramArbiter) u64 {
        var sum: u64 = 0;
        for (self.slots, 0..) |s, i| {
            const rid: ResourceId = @fromBackingInt(@intCast(i));
            if (!rid.isElastic()) sum += s.vram_bytes;
        }
        return (sum + (1 << 20) - 1) >> 20;
    }
};

fn monotonicMs(io: std.Io) i64 {
    const ts = std.Io.Clock.awake.now(io);
    return @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_ms));
}

// ============================================================================
// Unit Tests (CPU-only, deterministic mocks covering all #88 exit criteria)
// ============================================================================

const MockCard = struct {
    total_mib: u64 = 24_576,
    external_mib: u64 = 1_500,
    moe_mib: u64 = 16_640,
    max_moe_mib: u64 = 16_640,
    moe_hit_rate: f64 = 0.995,
    kv_mib: u64 = 2_000,
    aux_vram_mib: [ResourceId.count]u64 = @splat(0),
    last_sync: bool = false,

    fn usedMib(self: *const MockCard) u64 {
        var sum = self.external_mib + self.moe_mib + self.kv_mib;
        for (self.aux_vram_mib) |v| sum += v;
        return sum;
    }

    fn queryMem(raw: *anyopaque) ?CardMemSample {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        return .{ .used_mib = m.usedMib(), .total_mib = m.total_mib };
    }

    fn currentMoe(raw: *anyopaque) u64 {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        return m.moe_mib;
    }

    fn setMoe(raw: *anyopaque, target_mib: u64, sync: bool) void {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        m.moe_mib = @min(m.max_moe_mib, target_mib);
        m.last_sync = sync;
    }

    fn hitRate(raw: *anyopaque) f64 {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        return m.moe_hit_rate;
    }

    fn currentKv(raw: *anyopaque) u64 {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        return m.kv_mib;
    }

    fn setKv(raw: *anyopaque, target_mib: u64) void {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        m.kv_mib = target_mib;
    }
};

test "VramArbiter v2 zero split-brain: external desktop VRAM spike blocks over-ceiling MoE restore" {
    var card: MockCard = .{ .external_mib = 2_000, .moe_mib = 16_640, .kv_mib = 2_000 };
    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.setMemInfoHook(.{ .ctx = &card, .queryFn = MockCard.queryMem });
    arb.setElasticHook(.{
        .ctx = &card,
        .currentMoeMib = MockCard.currentMoe,
        .setMoeMib = MockCard.setMoe,
        .hitRateFn = MockCard.hitRate,
        .slab_bytes = 104 << 20,
        .max_moe_mib = 16_640,
    });
    arb.setKvElasticHook(.{
        .ctx = &card,
        .currentKvMib = MockCard.currentKv,
        .setKvMib = MockCard.setKv,
    });
    arb.kv_hot_min_mib = 1_000;
    arb.register(.vision, .{ .initial_state = .pinned_host, .pinned_bytes = 454 << 20, .idle_ttl_ms = 0 });

    // Borrow 2000 MiB for vision -> MoE shrinks so card fits <= 22,000 MiB.
    const l = arb.acquire(.vision, 2_000 << 20, 1_000);
    try std.testing.expect(l.granted);
    card.aux_vram_mib[@backingInt(ResourceId.vision_vit)] = 2_000;
    try std.testing.expect(card.usedMib() <= 22_000);

    // Simulate Blender / desktop grabbing +3,000 MiB while vision is running!
    card.external_mib += 3_000;

    // Release vision: v1 would have blindly restored saved_moe_mib=16,640 (OOM: 23,640 MiB!).
    // Sovereign v2 recomputes from live card VRAM and NEVER exceeds ceiling.
    card.aux_vram_mib[@backingInt(ResourceId.vision_vit)] = 0;
    arb.release(l, false, 1_500);
    try std.testing.expect(card.usedMib() <= 22_000);
}

test "VramArbiter v2 eviction cascade: MoE knee -> GDSF discrete -> MoE floor -> streaming fallback" {
    const AuxMock = struct {
        card: *MockCard,
        rid: ResourceId,
        evicts: u32 = 0,
        fn onEvict(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.card.aux_vram_mib[@backingInt(self.rid)] = 0;
            self.evicts += 1;
        }
    };

    var card: MockCard = .{ .external_mib = 4_000, .moe_mib = 16_640, .kv_mib = 1_000 };
    var stt_m: AuxMock = .{ .card = &card, .rid = .audio_stt };
    var tts_m: AuxMock = .{ .card = &card, .rid = .audio_tts };

    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.moe_min_mib = 10_000;
    arb.setMemInfoHook(.{ .ctx = &card, .queryFn = MockCard.queryMem });
    arb.setElasticHook(.{
        .ctx = &card,
        .currentMoeMib = MockCard.currentMoe,
        .setMoeMib = MockCard.setMoe,
        .hitRateFn = MockCard.hitRate,
        .slab_bytes = 104 << 20,
        .max_moe_mib = 16_640,
    });
    arb.setKvElasticHook(.{
        .ctx = &card,
        .currentKvMib = MockCard.currentKv,
        .setKvMib = MockCard.setKv,
    });
    arb.kv_hot_min_mib = 1_000;
    arb.registerResource(.audio_stt, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 500 << 20,
        .idle_ttl_ms = 60_000,
        .reload_cost_ms = 20.0, // lower reload cost -> lower GDSF score -> evicted first
        .evict_ctx = &stt_m,
        .evictFn = AuxMock.onEvict,
    });
    arb.registerResource(.audio_tts, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 800 << 20,
        .idle_ttl_ms = 60_000,
        .reload_cost_ms = 300.0, // much higher reload cost -> higher GDSF score -> preserved longer
        .evict_ctx = &tts_m,
        .evictFn = AuxMock.onEvict,
    });
    arb.registerResource(.audio_jev, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 680 << 20,
        .streaming_fallback_bytes = 120 << 20,
    });

    // Warm up STT (1000 MiB) and TTS (1000 MiB), both idle resident.
    const ls = arb.acquireResource(.audio_stt, 1_000 << 20, 1_000);
    try std.testing.expect(ls.granted);
    card.aux_vram_mib[@backingInt(ResourceId.audio_stt)] = 1_000;
    arb.release(ls, true, 1_100);

    const lt = arb.acquireResource(.audio_tts, 1_000 << 20, 1_200);
    try std.testing.expect(lt.granted);
    card.aux_vram_mib[@backingInt(ResourceId.audio_tts)] = 1_000;
    arb.release(lt, true, 1_300);

    // Now MoE hit rate drops (knee no longer cheap) and ImageDiT wants 4,500 MiB:
    // STT (low GDSF score) must be evicted before TTS (high GDSF score).
    card.moe_hit_rate = 0.90;
    const li = arb.acquireResource(.image_dit, 4_500 << 20, 2_000);
    try std.testing.expect(li.granted);
    try std.testing.expectEqual(@as(u32, 1), stt_m.evicts);
    card.aux_vram_mib[@backingInt(ResourceId.image_dit)] = 4_500;
    try std.testing.expect(card.usedMib() <= 22_000);
    try std.testing.expect(card.moe_mib >= arb.moe_min_mib);

    // Pin TTS + external spike so full 800 MiB Jev cannot fit, but 120 MiB streaming fallback fits!
    arb.setResourceMode(.audio_tts, .pinned);
    card.moe_mib = arb.moe_min_mib;
    card.external_mib = 22_000 - card.moe_mib - card.kv_mib - 4_500 - 300; // only 300 MiB free!
    card.aux_vram_mib[@backingInt(ResourceId.audio_tts)] = 0;
    const lj = arb.acquireResource(.audio_jev, 800 << 20, 2_500);
    try std.testing.expect(lj.granted);
    try std.testing.expect(lj.streaming_fallback);
    try std.testing.expectEqual(@as(u64, 120 << 20), lj.requested_bytes);
}

test "VramArbiter v2 global pinned RAM budget evicts lowest-GDSF resource with hysteresis" {
    const PinMock = struct {
        pin_evicts: u32 = 0,
        fn onEvictPinned(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.pin_evicts += 1;
        }
    };
    var m1: PinMock = .{};
    var m2: PinMock = .{};

    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.setBounds(null, null, null, 2_000, null);
    arb.pinned_hysteresis_mib = 500;

    arb.registerResource(.audio_stt, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 1_200 << 20,
        .reload_cost_ms = 10.0,
        .evict_ctx = &m1,
        .evictPinnedFn = PinMock.onEvictPinned,
    });
    // Adding TTS (1,200 MiB) exceeds 2,000 MiB max_pinned -> STT (lower GDSF) demoted to .cold!
    arb.registerResource(.audio_tts, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 1_200 << 20,
        .reload_cost_ms = 200.0,
        .evict_ctx = &m2,
        .evictPinnedFn = PinMock.onEvictPinned,
    });

    try std.testing.expectEqual(@as(u32, 1), m1.pin_evicts);
    try std.testing.expectEqual(@as(u32, 0), m2.pin_evicts);
    const st = arb.statusSnapshot();
    try std.testing.expectEqual(Residency.cold, st.resources[@backingInt(ResourceId.audio_stt)].state);
    try std.testing.expectEqual(Residency.pinned_host, st.resources[@backingInt(ResourceId.audio_tts)].state);
    try std.testing.expectEqual(@as(u64, 1_200), st.total_pinned_mib);
}

test "VramArbiter v2 voice preset preloads audio.tts on audio.stt done and credits prefetch hit" {
    const PreloadMock = struct {
        preloads: u32 = 0,
        fn onPreload(raw: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.preloads += 1;
            return true;
        }
    };
    var tts_p: PreloadMock = .{};
    var arb = VramArbiter.init(std.testing.io, 22_000);
    try std.testing.expect(arb.applyPreset("voice"));
    arb.registerResource(.audio_tts, .{
        .initial_state = .pinned_host,
        .mode = .pinned,
        .pinned_bytes = 750 << 20,
        .typical_vram_bytes = 750 << 20,
        .evict_ctx = &tts_p,
        .preloadFn = PreloadMock.onPreload,
    });

    // STT completes -> voice workflow triggers preload(audio.tts)!
    arb.onStageEvent(.audio_stt, .done, 1.0, 1_000);
    try std.testing.expectEqual(@as(u32, 1), tts_p.preloads);
    try std.testing.expectEqual(Residency.reclaimable, arb.statusSnapshot().resources[@backingInt(ResourceId.audio_tts)].state);

    // TTS now acquires -> 0 extra reload, transitions to .gpu_resident and increments prefetch_hits!
    const lt = arb.acquireResource(.audio_tts, 750 << 20, 1_050);
    try std.testing.expect(lt.granted);
    const st = arb.statusSnapshot();
    try std.testing.expectEqual(@as(u64, 1), st.prefetch_hits);
    try std.testing.expectEqual(@as(u64, 1), st.resources[@backingInt(ResourceId.audio_tts)].total_reloads);
}

test "VramArbiter v2 sovereign tickAutoVram shrinks on spike and regrows after cooldown" {
    var card: MockCard = .{ .external_mib = 2_000, .moe_mib = 16_640, .kv_mib = 2_000 };
    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.setMemInfoHook(.{ .ctx = &card, .queryFn = MockCard.queryMem });
    arb.setElasticHook(.{
        .ctx = &card,
        .currentMoeMib = MockCard.currentMoe,
        .setMoeMib = MockCard.setMoe,
        .hitRateFn = MockCard.hitRate,
        .slab_bytes = 104 << 20,
        .max_moe_mib = 16_640,
    });
    arb.setKvElasticHook(.{
        .ctx = &card,
        .currentKvMib = MockCard.currentKv,
        .setKvMib = MockCard.setKv,
    });
    arb.kv_hot_min_mib = 1_000;
    arb.configureAutoVram(true, 22_000, 22_528, 520, 2_000);

    // External app grabs +3,000 MiB (total 23,640 > 22,000) -> immediate shrink!
    card.external_mib = 5_000;
    const t1 = arb.tickAutoVram(1_000);
    try std.testing.expect(t1.shrunk_moe);
    try std.testing.expect(card.usedMib() <= 22_000);

    // External app closes -> first low-water tick arms cooldown (no grow yet).
    card.external_mib = 2_000;
    const t2 = arb.tickAutoVram(2_000);
    try std.testing.expect(!t2.grew_moe);

    // After 2,000 ms cooldown -> grows MoE smoothly by 1 step!
    const t3 = arb.tickAutoVram(4_100);
    try std.testing.expect(t3.grew_moe);
    try std.testing.expect(t3.new_moe_mib > t1.new_moe_mib);
    try std.testing.expect(card.usedMib() <= 22_000);
}
