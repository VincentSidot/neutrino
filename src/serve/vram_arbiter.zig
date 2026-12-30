//! Sovereign Atomic VRAM & Pinned-RAM Resource Orchestrator (`VramArbiter v2`, `#88`).
//!
//! Unifies auxiliary GPU residency (`#72`), `--auto-vram` pressure control (`#29`),
//! global pinned host RAM budgeting, GDSF cost-aware eviction cascade, lazy
//! `.reclaimable` soft-eviction, explicit policy/preset controls, and online
//! EWMA Markov + workflow prefetch orchestration (`vram_predictor.zig`) under
//! a single zero-split-brain controller.

const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights");
const predictor_mod = @import("vram_predictor.zig");
const dma_worker_mod = @import("vram_dma_worker.zig");
const types = @import("vram_types.zig");
const events_mod = @import("vram_events.zig");
const progress_mod = @import("progress.zig");

/// Atomic GPU/Pinned-RAM resource identifier (`llm.moe`, `llm.dense`, `audio.tts`, `image.dit`, ...).
pub const ResourceId = predictor_mod.ResourceId;
/// Stage lifecycle phase (`start`, `progress`, `done`).
pub const StageEvent = predictor_mod.StageEvent;
/// Declarative workflow rule for predictive preload/offload.
pub const WorkflowRule = predictor_mod.WorkflowRule;
/// Predictive action kind (`preload`, `offload`, `regrow_moe`).
pub const ActionKind = predictor_mod.ActionKind;
/// Transition cause recorded in the VRAM event ring (`#174`).
pub const EventCause = events_mod.EventCause;
/// Single resource residency transition event (`#174`).
pub const VramEvent = events_mod.VramEvent;
/// Fixed-size zero-alloc circular buffer of `VramEvent` (`#174`).
pub const EventRing = events_mod.EventRing;
/// Result returned by `readEventsAfter` (`#174`).
pub const EventReadResult = events_mod.EventReadResult;

/// Legacy v1 auxiliary engine category.
pub const AuxKind = types.AuxKind;
/// Residency tier of a managed resource (`cold`, `pinned_host`, `reclaimable`, `gpu_resident`).
pub const Residency = types.Residency;
/// Explicit per-resource residency policy (`auto`, `pinned`, `ephemeral`, `off`).
pub const ResourceMode = types.ResourceMode;
/// GPU eviction callback signature.
pub const EvictFn = types.EvictFn;
/// Pinned host-RAM eviction callback signature.
pub const EvictPinnedFn = types.EvictPinnedFn;
/// Synchronous GPU preload callback signature.
pub const PreloadFn = types.PreloadFn;
/// Asynchronous `DmaWorker` GPU preload callback signature.
pub const PreloadAsyncFn = types.PreloadAsyncFn;
/// Card-wide VRAM sample (`used_mib`, `total_mib`).
pub const CardMemSample = types.CardMemSample;
/// Injectable card VRAM probe hook.
pub const MemInfoHook = types.MemInfoHook;
/// System host RAM sample (`used_mib`, `total_mib`).
pub const RamInfoSample = types.RamInfoSample;
/// Injectable host RAM probe hook.
pub const RamInfoHook = types.RamInfoHook;
/// Live GPU + host-RAM footprint of the active LLM.
pub const LlmFootprint = types.LlmFootprint;
/// Live probe reporting dense + host-RAM copies of the active LLM.
pub const LlmFootprintHook = types.LlmFootprintHook;
/// Bridge to `ElasticExpertPool` (`llm.moe`).
pub const ElasticHook = types.ElasticHook;
/// Bridge to elastic `llm.kv_hot` VRAM pool sizing.
pub const KvElasticHook = types.KvElasticHook;
/// Registration parameters for a managed resource slot.
pub const RegisterConfig = types.RegisterConfig;
/// Active VRAM lease token returned by `acquire` / `acquireResource`.
pub const Lease = types.Lease;
/// Read-only telemetry for one resource slot.
pub const SlotTelemetry = types.SlotTelemetry;
/// Legacy 5-slot telemetry snapshot for `/health`.
pub const Snapshot = types.Snapshot;
/// Full `GET /v1/vram/status` telemetry snapshot covering all atomic resources.
pub const StatusSnapshot = types.StatusSnapshot;
/// Result of one `tickAutoVram` periodic governance cycle.
pub const AutoVramTickResult = types.AutoVramTickResult;
/// Live policy bounds snapshot read atomically from `VramArbiter` (`#191`).
pub const PolicyBounds = types.PolicyBounds;
/// Structured refusal diagnostics when a model cannot fit under the live VRAM limit (`#191`).
pub const VramLoadRefusal = types.VramLoadRefusal;
/// Structured VRAM shortage diagnostics when an ephemeral stage fails with `VramLimitExceeded` (`#208`).
pub const VramShortage = types.VramShortage;
/// Probes live GPU `card_total_mib` from CUDA (`#192`).
pub const probeCardTotalMib = cuda.transfer.probeCardTotalMib;

const ResourceSlot = types.ResourceSlot;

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
    ram_info: ?RamInfoHook = null,
    llm_footprint: ?LlmFootprintHook = null,
    slots: [ResourceId.count]ResourceSlot = @splat(.{}),
    predictor: predictor_mod.Predictor = predictor_mod.Predictor.init(),
    event_ring: EventRing = .{},
    swap_in_progress: bool = false,
    active_model_buf: [128]u8 = @splat(0),
    active_model_len: u8 = 0,
    loading_model_buf: [128]u8 = @splat(0),
    loading_model_len: u8 = 0,
    last_card_used_mib: u64 = 0,
    last_card_total_mib: u64 = 0,
    audio_active: std.atomic.Value(u32) = .init(0),
    last_shortage_packed: std.atomic.Value(u64) = .init(0),
    grow_hold_count: u32 = 0,
    preload_cond: std.Io.Condition = .init,
    dma_worker: ?*dma_worker_mod.DmaWorker = null,
    room_hook: ?progress_mod.RoomProgressHook = null,

    /// Inhibits (`true`) or re-enables (`false`) elastic MoE regrowth across multi-stage jobs (`#183`).
    pub fn setGrowHold(self: *VramArbiter, hold: bool) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (hold) {
            self.grow_hold_count += 1;
            self.low_water_since_ms = null;
        } else if (self.grow_hold_count > 0) {
            self.grow_hold_count -= 1;
            if (self.grow_hold_count == 0) self.regrowMoeToCeilingLocked(true);
        }
    }

    /// Records an ephemeral stage VRAM shortage (`need_mib`, `available_mib`) for HTTP `507` reporting (`#208`).
    pub fn recordShortage(self: *VramArbiter, need_mib: u64, available_mib: u64) void {
        self.last_shortage_packed.store(types.VramShortage.pack(need_mib, available_mib), .release);
    }

    /// Returns the most recent recorded VRAM shortage, if any (`#208`).
    pub fn lastShortage(self: *const VramArbiter) ?VramShortage {
        return types.VramShortage.unpack(self.last_shortage_packed.load(.acquire), self.vram_ceiling_mib);
    }

    /// Attaches or detaches the background `copy_stream` DMA worker (`#88` Lot 3.4).
    pub fn attachDmaWorker(self: *VramArbiter, worker: ?*dma_worker_mod.DmaWorker) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.dma_worker = worker;
    }

    /// Initializes a sovereign `VramArbiter v2` with all resource slots `.cold`.
    pub fn init(io: std.Io, vram_ceiling_mib: u64) VramArbiter {
        return .{
            .io = io,
            .vram_ceiling_mib = vram_ceiling_mib,
            .hard_ceiling_mib = @max(vram_ceiling_mib, cuda.transfer.fallback_vram_max_mib),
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

    /// Attaches or clears the live card VRAM probe (prefer `cudaContextMemInfoHook` on GPU, `#190`).
    pub fn setMemInfoHook(self: *VramArbiter, hook: ?MemInfoHook) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.mem_info = hook;
    }

    /// Atomically replaces the active `MemInfoHook` and returns the previous hook (`#190`).
    pub fn swapMemInfoHook(self: *VramArbiter, hook: ?MemInfoHook) ?MemInfoHook {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const prev = self.mem_info;
        self.mem_info = hook;
        return prev;
    }

    /// Refreshes cached `last_card_used_mib` / `last_card_total_mib` from the active `MemInfoHook` (`#190`).
    pub fn refreshCardMem(self: *VramArbiter) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        _ = self.queryCardMemLocked();
    }

    /// Returns the live runtime VRAM policy bounds (`#191`: single source of truth across routes and loads).
    pub fn livePolicyBounds(self: *VramArbiter) PolicyBounds {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return .{
            .ceiling_mib = self.vram_ceiling_mib,
            .hard_ceiling_mib = self.hard_ceiling_mib,
            .auto_vram = self.auto_vram_enabled,
            .moe_min_mib = self.moe_min_mib,
            .kv_hot_min_mib = self.kv_hot_min_mib,
            .max_pinned_mib = self.max_pinned_mib,
        };
    }

    /// Attaches or clears a custom host RAM probe (defaults to `/proc/meminfo` when `null`, `#174`).
    pub fn setRamInfoHook(self: *VramArbiter, hook: ?RamInfoHook) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.ram_info = hook;
    }

    /// Marks whether an active model hot-swap is in progress so detach/attach events emit `cause="swap"` (`#174`).
    pub fn setSwapInProgress(self: *VramArbiter, active: bool) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.swap_in_progress = active;
    }

    /// Records the currently loaded and/or loading LLM model IDs for `/v1/vram/status` (`#174`).
    pub fn setModelState(self: *VramArbiter, active_model: ?[]const u8, loading_model: ?[]const u8) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        types.copyFixedLabel(&self.active_model_buf, &self.active_model_len, active_model);
        types.copyFixedLabel(&self.loading_model_buf, &self.loading_model_len, loading_model);
    }

    /// Reads buffered transition events with `seq > after_seq` (non-blocking, `#174`).
    pub fn readEventsAfter(self: *VramArbiter, after_seq: u64, out: []VramEvent) EventReadResult {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.event_ring.readAfter(after_seq, out);
    }

    /// Attaches or clears the live LLM dense + host-copy footprint probe (`#174`).
    pub fn setLlmFootprintHook(self: *VramArbiter, hook: ?LlmFootprintHook) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = monotonicMs(self.io);
        const cause: EventCause = if (self.swap_in_progress) .swap else if (hook == null) .unload else .request;
        self.llm_footprint = hook;
        if (hook) |h| {
            self.applyLlmFootprintLocked(h.queryFn(h.ctx), cause, now_ms);
        } else {
            // Clear dense slot and host-copy accounting on unload/detach.
            self.clearLlmSlotLocked(.llm_dense, cause, now_ms);
            self.slots[@backingInt(ResourceId.llm_moe)].pinned_bytes = 0;
            if (self.kv_elastic == null) {
                self.clearLlmSlotLocked(.llm_kv_hot, cause, now_ms);
            } else {
                self.slots[@backingInt(ResourceId.llm_kv_hot)].pinned_bytes = 0;
            }
        }
    }

    /// Returns a context-aware `MemInfoHook` that binds `ctx_ptr.*` before `cuda.memInfo()` (`#190`).
    pub fn cudaContextMemInfoHook(ctx_ptr: *const cuda.Context) MemInfoHook {
        const adapter = struct {
            fn query(raw: *anyopaque) ?CardMemSample {
                const c: *const cuda.Context = @ptrCast(@alignCast(raw));
                c.setCurrent() catch return null;
                const mi = cuda.memInfo() catch return null;
                return .{ .used_mib = mi.used() >> 20, .total_mib = mi.total >> 20 };
            }
        };
        return .{ .ctx = @constCast(ctx_ptr), .queryFn = adapter.query };
    }

    /// Returns a production `MemInfoHook` backed by bare `cuda.memInfo()`.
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
    /// Detaching (`null`) clears stale VRAM/state so unloaded models never report resident VRAM (`#174`).
    pub fn setElasticHook(self: *VramArbiter, hook: ?ElasticHook) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = monotonicMs(self.io);
        self.elastic = hook;
        const s = &self.slots[@backingInt(ResourceId.llm_moe)];
        if (hook) |h| {
            const prev = s.state;
            s.registered = true;
            s.state = .gpu_resident;
            s.vram_bytes = h.currentMoeMib(h.ctx) << 20;
            s.last_used_ms = now_ms;
            if (prev != .gpu_resident) {
                self.pushEventLocked(.llm_moe, prev, .gpu_resident, s.vram_bytes, s.pinned_bytes, if (self.swap_in_progress) .swap else .request, now_ms);
            }
        } else {
            self.clearLlmSlotLocked(.llm_moe, if (self.swap_in_progress) .swap else .unload, now_ms);
        }
    }

    /// Attaches or clears the optional elastic `llm.kv_hot` VRAM pool hook.
    /// Detaching (`null`) clears stale VRAM/state so unloaded models never report resident VRAM (`#174`).
    pub fn setKvElasticHook(self: *VramArbiter, hook: ?KvElasticHook) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const now_ms = monotonicMs(self.io);
        self.kv_elastic = hook;
        const s = &self.slots[@backingInt(ResourceId.llm_kv_hot)];
        if (hook) |h| {
            const prev = s.state;
            s.registered = true;
            s.state = .gpu_resident;
            s.vram_bytes = h.currentKvMib(h.ctx) << 20;
            s.last_used_ms = now_ms;
            if (prev != .gpu_resident) {
                self.pushEventLocked(.llm_kv_hot, prev, .gpu_resident, s.vram_bytes, s.pinned_bytes, if (self.swap_in_progress) .swap else .request, now_ms);
            }
        } else {
            self.clearLlmSlotLocked(.llm_kv_hot, if (self.swap_in_progress) .swap else .unload, now_ms);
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
        const keep_mode = if (s.mode_override) s.mode else cfg.mode;
        const keep_override = s.mode_override;
        s.* = .{
            .registered = true,
            .state = cfg.initial_state,
            .mode = keep_mode,
            .mode_override = keep_override,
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
            .preloadAsyncFn = cfg.preloadAsyncFn,
        };
        self.enforcePinnedBudgetLocked(res);
    }

    /// Unregisters a legacy `AuxKind` slot.
    pub fn unregister(self: *VramArbiter, kind: AuxKind) void {
        self.unregisterResource(kind.toResourceId());
    }

    /// Unregisters an atomic `ResourceId`, emitting a `.cold` transition event (`#190`),
    /// preserving any user-overridden `mode` (`#191`), and allowing MoE regrowth if VRAM was freed.
    pub fn unregisterResource(self: *VramArbiter, res: ResourceId) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const s = &self.slots[@backingInt(res)];
        const prev = s.state;
        const had_vram = s.vram_bytes > 0;
        const saved_mode = s.mode;
        const saved_override = s.mode_override;
        const now_ms = monotonicMs(self.io);
        s.* = .{ .mode = saved_mode, .mode_override = saved_override };
        if (prev != .cold) {
            const cause: EventCause = if (self.swap_in_progress) .swap else .unload;
            self.pushEventLocked(res, prev, .cold, 0, 0, cause, now_ms);
        }
        if (had_vram) self.regrowMoeToCeilingLocked(true);
    }

    /// Legacy v1 `acquire(AuxKind, ...)` wrapper delegating to `acquireResource`.
    pub fn acquire(self: *VramArbiter, kind: AuxKind, need_bytes: u64, now_ms: i64) Lease {
        return self.acquireWithRoom(kind, need_bytes, now_ms, null);
    }
    /// Acquires GPU VRAM for `kind`, notifying `room_hook` if eviction/shrink runs (`#188`).
    pub fn acquireWithRoom(self: *VramArbiter, kind: AuxKind, need_bytes: u64, now_ms: i64, room_hook: ?progress_mod.RoomProgressHook) Lease {
        var lease = self.acquireResourceWithRoom(kind.toResourceId(), need_bytes, now_ms, room_hook);
        lease.kind = kind;
        return lease;
    }
    /// Acquires GPU VRAM for `res` via the cost-aware eviction cascade.
    pub fn acquireResource(self: *VramArbiter, res: ResourceId, need_bytes: u64, now_ms: i64) Lease {
        return self.acquireResourceWithRoom(res, need_bytes, now_ms, null);
    }
    /// Like `acquireResource`, notifying `room_hook` whenever a victim leaves VRAM (`#188`).
    pub fn acquireResourceWithRoom(self: *VramArbiter, res: ResourceId, need_bytes: u64, now_ms: i64, room_hook: ?progress_mod.RoomProgressHook) Lease {
        self.mu.lockUncancelable(self.io);

        const idx = @backingInt(res);
        const s = &self.slots[idx];
        while (s.in_flight_preload) self.preload_cond.waitUncancelable(self.io, &self.mu);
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

        const prev_state = s.state;
        const was_in_vram = (prev_state == .gpu_resident or prev_state == .reclaimable);
        const extra_bytes: u64 = if (need_bytes > s.vram_bytes) need_bytes - s.vram_bytes else 0;
        const extra_mib: u64 = (extra_bytes + (1 << 20) - 1) >> 20;

        // Notify predictor of stage start so prefetch hits are credited and transitions learned.
        const bus = self.buildBusContextLocked();
        _ = self.predictor.onStageEvent(res, .start, 0.0, now_ms, bus);

        if (extra_mib > 0) {
            self.room_hook = room_hook;
            const ok = self.ensureVramRoomLocked(res, extra_mib, now_ms);
            if (!ok) {
                if (s.streaming_fallback_bytes > 0 and s.streaming_fallback_bytes < need_bytes) {
                    const fb_extra: u64 = if (s.streaming_fallback_bytes > s.vram_bytes) s.streaming_fallback_bytes - s.vram_bytes else 0;
                    const fb_mib: u64 = (fb_extra + (1 << 20) - 1) >> 20;
                    const fb_ok = fb_mib == 0 or self.ensureVramRoomLocked(res, fb_mib, now_ms);
                    if (fb_ok) {
                        self.room_hook = null;
                        s.registered = true;
                        s.active_leases += 1;
                        if (res.isRealTimeAudio()) _ = self.audio_active.fetchAdd(1, .acq_rel);
                        s.last_used_ms = now_ms;
                        s.vram_bytes = @max(s.vram_bytes, s.streaming_fallback_bytes);
                        s.state = .gpu_resident;
                        if (!was_in_vram) s.total_reloads += 1;
                        if (prev_state != .gpu_resident) {
                            self.pushEventLocked(res, prev_state, .gpu_resident, s.vram_bytes, s.pinned_bytes, .request, now_ms);
                        }
                        self.mu.unlock(self.io);
                        return .{ .res = res, .requested_bytes = s.streaming_fallback_bytes, .granted = true, .streaming_fallback = true };
                    }
                }
                const avail_mib: u64 = if (self.queryCardMemLocked()) |sm| self.vram_ceiling_mib -| sm.used_mib else self.vram_ceiling_mib -| self.last_card_used_mib;
                self.last_shortage_packed.store(types.VramShortage.pack((need_bytes + (1 << 20) - 1) >> 20, avail_mib), .release);
                self.room_hook = null;
                self.mu.unlock(self.io);
                return .{ .res = res, .requested_bytes = need_bytes, .granted = false };
            }
            self.room_hook = null;
        }
        self.last_shortage_packed.store(0, .release);
        s.registered = true;
        s.active_leases += 1;
        if (res.isRealTimeAudio()) _ = self.audio_active.fetchAdd(1, .acq_rel);
        s.last_used_ms = now_ms;
        if (need_bytes > s.vram_bytes) s.vram_bytes = need_bytes;
        if (!was_in_vram) s.total_reloads += 1;
        s.state = .gpu_resident;
        if (prev_state != .gpu_resident) self.pushEventLocked(res, prev_state, .gpu_resident, s.vram_bytes, s.pinned_bytes, .request, now_ms);
        self.mu.unlock(self.io);
        return .{ .res = res, .requested_bytes = need_bytes, .granted = true };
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
            const prev_state = s.state;
            const next_state: Residency = if (s.pinned_bytes > 0) .pinned_host else .cold;
            s.vram_bytes = 0;
            s.state = next_state;
            s.total_evictions += 1;
            const cause: EventCause = if (!stay_resident) .request else .policy;
            self.pushEventLocked(res, prev_state, next_state, 0, s.pinned_bytes, cause, now_ms);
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
        return self.evictResourceWithCause(res, .policy, monotonicMs(self.io));
    }

    fn evictResourceWithCause(self: *VramArbiter, res: ResourceId, cause: EventCause, now_ms: i64) bool {
        var evict_hook: struct { ctx: ?*anyopaque = null, cb: ?EvictFn = null } = .{};

        self.mu.lockUncancelable(self.io);
        {
            const s = &self.slots[@backingInt(res)];
            if (s.in_flight_preload) s.preload_gen +%= 1;
            if ((s.state != .gpu_resident and s.state != .reclaimable) or s.active_leases > 0) {
                self.mu.unlock(self.io);
                return false;
            }
            const prev_state = s.state;
            const next_state: Residency = if (s.pinned_bytes > 0) .pinned_host else .cold;
            evict_hook = .{ .ctx = s.evict_ctx, .cb = s.evictFn };
            s.vram_bytes = 0;
            s.state = next_state;
            s.total_evictions += 1;
            self.predictor.recordPrefetchWasted(res);
            self.pushEventLocked(res, prev_state, next_state, 0, s.pinned_bytes, cause, now_ms);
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
        if (need_mib > 0 and !self.ensureVramRoomLocked(res, need_mib, now_ms)) {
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
        const prev_state = slot.state;
        slot.state = .reclaimable;
        slot.vram_bytes = need_bytes;
        slot.last_used_ms = now_ms;
        slot.total_reloads += 1;
        if (prev_state != .reclaimable) {
            self.pushEventLocked(res, prev_state, .reclaimable, need_bytes, slot.pinned_bytes, .preload, now_ms);
        }
        return true;
    }

    /// Updates a resource's explicit residency policy (`auto`, `pinned`, `ephemeral`, `off`).
    pub fn setResourceMode(self: *VramArbiter, res: ResourceId, mode: ResourceMode) void {
        self.mu.lockUncancelable(self.io);
        self.slots[@backingInt(res)].mode = mode;
        self.slots[@backingInt(res)].mode_override = true;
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
        const kind = types.applySlotPreset(&self.slots, preset);
        switch (kind) {
            .unknown => {
                self.mu.unlock(self.io);
                return false;
            },
            .auto => {
                self.moe_min_mib = 0;
                self.predictor.clearWorkflows(false);
                self.mu.unlock(self.io);
                return true;
            },
            .voice, .image => {
                self.predictor.clearWorkflows(false);
                _ = self.predictor.applyPresetWorkflow(preset);
                self.mu.unlock(self.io);
                return true;
            },
            .code => {
                self.predictor.clearWorkflows(false);
                self.mu.unlock(self.io);
                inline for (.{ ResourceId.audio_stt, ResourceId.audio_tts, ResourceId.audio_jev, ResourceId.image_te, ResourceId.image_dit, ResourceId.image_vae }) |r| {
                    _ = self.evictResource(r);
                }
                return true;
            },
        }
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
            if (res.isLlm() or s.mode == .pinned) continue;
            if (s.state == .gpu_resident and s.active_leases == 0 and s.idle_ttl_ms > 0) {
                const elapsed: i64 = now_ms - s.last_used_ms;
                if (elapsed >= @as(i64, @intCast(s.idle_ttl_ms))) {
                    if (moe_wants_space or self.mem_info == null) {
                        to_evict[idx] = true;
                    } else {
                        // Soft-evict: zero DMA wasted while card has spare headroom.
                        s.state = .reclaimable;
                        self.pushEventLocked(res, .gpu_resident, .reclaimable, s.vram_bytes, s.pinned_bytes, .idle_ttl, now_ms);
                    }
                }
            }
        }
        self.mu.unlock(self.io);

        var evicted: u32 = 0;
        for (to_evict, 0..) |do_evict, idx| {
            if (do_evict) {
                if (self.evictResourceWithCause(@fromBackingInt(@intCast(idx)), .idle_ttl, now_ms)) evicted += 1;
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
        const target_card_mib = ceiling_mib -| self.headroom_mib;
        const grow_target_mib = ceiling_mib -| @max(self.headroom_mib, hook.min_headroom_mib);
        const low_water_mib = grow_target_mib -| 4 * slab_mib;

        if (sample.used_mib > ceiling_mib) {
            const raw_excess = sample.used_mib - target_card_mib;
            // First try evicting any `.reclaimable` discrete slots before hurting MoE.
            const reclaimed = self.evictReclaimableLocked(null, raw_excess, now_ms);
            const rem_excess = raw_excess -| reclaimed;
            if (rem_excess > 0 and cur_moe_mib > self.moe_min_mib) {
                const drop = @max(slab_mib, ((rem_excess + slab_mib - 1) / slab_mib) * slab_mib);
                const next_mib = @max(self.moe_min_mib, cur_moe_mib -| drop);
                if (next_mib < cur_moe_mib) {
                    hook.setMoeMib(hook.ctx, next_mib, false);
                    const actual_moe = hook.currentMoeMib(hook.ctx);
                    res.shrunk_moe = actual_moe < cur_moe_mib;
                    res.new_moe_mib = actual_moe;
                    self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = actual_moe << 20;
                }
            }
            self.low_water_since_ms = null;
            return res;
        }

        if (self.grow_hold_count == 0 and sample.used_mib < low_water_mib and cur_moe_mib < hook.max_moe_mib) {
            if (self.low_water_since_ms) |since| {
                const elapsed: u64 = if (now_ms > since) @intCast(now_ms - since) else 0;
                if (elapsed >= self.vram_grow_cooldown_ms) {
                    const avail = grow_target_mib -| sample.used_mib;
                    const add = @min(avail, self.vram_step_mib);
                    if (add >= slab_mib) {
                        const next_mib = @min(hook.max_moe_mib, cur_moe_mib + add);
                        if (next_mib > cur_moe_mib) {
                            hook.setMoeMib(hook.ctx, next_mib, false);
                            const actual_moe = hook.currentMoeMib(hook.ctx);
                            res.grew_moe = actual_moe > cur_moe_mib;
                            res.new_moe_mib = actual_moe;
                            self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = actual_moe << 20;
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
        const now_ms = monotonicMs(self.io);

        var total_vram: u64 = 0;
        var total_pinned: u64 = 0;
        for (self.slots, 0..) |s, i| {
            const rid: ResourceId = @fromBackingInt(@intCast(i));
            if (!rid.isLlm()) {
                total_vram += s.vram_bytes;
                total_pinned += s.pinned_bytes;
            }
        }
        return .{
            .vision = self.slotTelemetryLocked(.vision_vit, now_ms),
            .stt = self.slotTelemetryLocked(.audio_stt, now_ms),
            .tts = self.slotTelemetryLocked(.audio_tts, now_ms),
            .image_gen = self.slotTelemetryLocked(.image_dit, now_ms),
            .audio_decide = self.slotTelemetryLocked(.audio_jev, now_ms),
            .total_aux_vram_mib = total_vram >> 20,
            .total_aux_pinned_mib = total_pinned >> 20,
            .prefetch_hits = self.predictor.total_prefetch_hits,
            .prefetch_wasted = self.predictor.total_prefetch_wasted,
        };
    }

    /// Returns the full unified `GET /v1/vram/status` snapshot across all atomic resources (`#88`, `#174`).
    pub fn statusSnapshot(self: *VramArbiter) StatusSnapshot {
        return self.statusSnapshotAt(monotonicMs(self.io));
    }

    /// Deterministic variant of `statusSnapshot` evaluated at `now_ms` (for TTL countdown & activity tests, `#174`).
    pub fn statusSnapshotAt(self: *VramArbiter, now_ms: i64) StatusSnapshot {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        _ = self.queryCardMemLocked();
        const ram = self.queryRamLocked();
        var out: StatusSnapshot = .{
            .card_used_mib = self.last_card_used_mib,
            .card_total_mib = self.last_card_total_mib,
            .ram_used_mib = ram.used_mib,
            .ram_total_mib = ram.total_mib,
            .vram_ceiling_mib = self.vram_ceiling_mib,
            .hard_ceiling_mib = self.hard_ceiling_mib,
            .auto_vram_enabled = self.auto_vram_enabled,
            .active_model_buf = self.active_model_buf,
            .active_model_len = self.active_model_len,
            .loading_model_buf = self.loading_model_buf,
            .loading_model_len = self.loading_model_len,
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
        if (self.llm_footprint) |fh| {
            self.applyLlmFootprintLocked(fh.queryFn(fh.ctx), null, now_ms);
            if (self.kv_elastic == null) {
                out.kv_hot_mib = self.slots[@backingInt(ResourceId.llm_kv_hot)].vram_bytes >> 20;
            }
        }

        var aux_vram: u64 = 0;
        var total_pinned: u64 = 0;
        var accounted_vram_mib: u64 = 0;
        for (0..ResourceId.count) |i| {
            const rid: ResourceId = @fromBackingInt(@intCast(i));
            const tel = self.slotTelemetryLocked(rid, now_ms);
            out.resources[i] = tel;
            accounted_vram_mib += tel.vram_bytes >> 20;
            if (!rid.isLlm()) aux_vram += tel.vram_bytes;
            total_pinned += tel.pinned_bytes;
        }
        out.other_vram_mib = out.card_used_mib -| accounted_vram_mib;
        out.total_aux_vram_mib = aux_vram >> 20;
        out.total_pinned_mib = total_pinned >> 20;
        return out;
    }

    /// Returns a `cuda.transfer.ResourceHook` bound to `kind` on this arbiter.
    pub fn asResourceHook(self: *VramArbiter, comptime kind: AuxKind) cuda.transfer.ResourceHook {
        return self.asResourceIdHook(kind.toResourceId());
    }

    /// Returns the maximum VRAM bytes `res` can currently acquire under `vram_ceiling_mib` (`#178`).
    pub fn maxAvailableBytes(self: *VramArbiter, res: ResourceId) u64 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.slots[@backingInt(res)].mode == .off) return 0;
        var reclaim_mib: u64 = 0;
        if (self.elastic) |h| reclaim_mib += h.currentMoeMib(h.ctx) -| self.moe_min_mib;
        if (self.kv_elastic) |kh| reclaim_mib += kh.currentKvMib(kh.ctx) -| self.kv_hot_min_mib;
        for (self.slots, 0..) |slot, i| {
            const rid: ResourceId = @fromBackingInt(@intCast(i));
            if (rid.isLlm() or rid == res or slot.mode == .pinned or slot.active_leases > 0) continue;
            if (slot.state == .gpu_resident or slot.state == .reclaimable) reclaim_mib += slot.vram_bytes >> 20;
        }
        if (self.queryCardMemLocked()) |sample| return ((self.vram_ceiling_mib -| sample.used_mib) + reclaim_mib) << 20;
        if (self.elastic) |h| {
            const cap = @min(self.vram_ceiling_mib, h.max_moe_mib);
            return ((cap -| (h.currentMoeMib(h.ctx) + self.totalAuxVramMibLocked())) + reclaim_mib) << 20;
        }
        return self.vram_ceiling_mib << 20;
    }

    /// Returns a `cuda.transfer.ResourceHook` bound to any atomic `ResourceId` on this arbiter.
    pub fn asResourceIdHook(self: *VramArbiter, comptime res: ResourceId) cuda.transfer.ResourceHook {
        const adapter = struct {
            fn acquire(raw_ctx: *anyopaque, need_bytes: u64) bool {
                const arb: *VramArbiter = @ptrCast(@alignCast(raw_ctx));
                return arb.acquireResource(res, need_bytes, monotonicMs(arb.io)).granted;
            }
            fn release(raw_ctx: *anyopaque, stay_resident: bool) void {
                const arb: *VramArbiter = @ptrCast(@alignCast(raw_ctx));
                arb.release(.{ .res = res, .requested_bytes = 0, .granted = true }, stay_resident, monotonicMs(arb.io));
            }
            fn maxAvail(raw_ctx: *anyopaque) u64 {
                return (@as(*VramArbiter, @ptrCast(@alignCast(raw_ctx)))).maxAvailableBytes(res);
            }
            fn setHold(raw_ctx: *anyopaque, hold: bool) void {
                (@as(*VramArbiter, @ptrCast(@alignCast(raw_ctx)))).setGrowHold(hold);
            }
        };
        return .{ .ctx = self, .acquireFn = adapter.acquire, .releaseFn = adapter.release, .maxAvailableBytesFn = adapter.maxAvail, .setGrowHoldFn = adapter.setHold };
    }

    // ---- Internal Orchestration Helpers -------------------------------------

    fn slotTelemetryLocked(self: *const VramArbiter, rid: ResourceId, now_ms: i64) SlotTelemetry {
        const s = self.slots[@backingInt(rid)];
        const ago: ?u64 = if (s.last_used_ms > 0)
            (if (now_ms > s.last_used_ms) @intCast(now_ms - s.last_used_ms) else 0)
        else
            null;
        const expires: ?u64 = if (!rid.isLlm() and s.state == .gpu_resident and s.active_leases == 0 and s.idle_ttl_ms > 0 and s.mode != .pinned and ago != null)
            s.idle_ttl_ms -| ago.?
        else
            null;
        return .{
            .id = rid,
            .registered = s.registered,
            .state = s.state,
            .mode = s.mode,
            .pinned_bytes = s.pinned_bytes,
            .vram_bytes = s.vram_bytes,
            .idle_ttl_ms = s.idle_ttl_ms,
            .last_used_ms_ago = ago,
            .expires_in_ms = expires,
            .active_leases = s.active_leases,
            .total_reloads = s.total_reloads,
            .total_evictions = s.total_evictions,
            .gdsf_score = s.gdsfScore(),
        };
    }

    fn queryRamLocked(self: *const VramArbiter) RamInfoSample {
        if (self.ram_info) |hook| return hook.queryFn(hook.ctx);
        const info = weights.mmap.readProcMeminfo(self.io);
        return .{ .used_mib = info.usedMib(), .total_mib = info.totalMib() };
    }

    fn pushEventLocked(
        self: *VramArbiter,
        res: ResourceId,
        from: Residency,
        to: Residency,
        vram_bytes: u64,
        pinned_bytes: u64,
        cause: EventCause,
        now_ms: i64,
    ) void {
        _ = self.event_ring.push(.{
            .ts_ms = now_ms,
            .resource = res,
            .from = from,
            .to = to,
            .vram_mib = vram_bytes >> 20,
            .pinned_mib = pinned_bytes >> 20,
            .cause = cause,
        });
    }

    fn clearLlmSlotLocked(self: *VramArbiter, res: ResourceId, cause: EventCause, now_ms: i64) void {
        const s = &self.slots[@backingInt(res)];
        const prev = s.state;
        const had_res = prev != .cold or s.vram_bytes > 0 or s.pinned_bytes > 0;
        s.registered = false;
        s.state = .cold;
        s.vram_bytes = 0;
        s.pinned_bytes = 0;
        s.active_leases = 0;
        s.last_used_ms = 0;
        if (had_res and prev != .cold) {
            self.pushEventLocked(res, prev, .cold, 0, 0, cause, now_ms);
        }
    }

    fn applyLlmFootprintLocked(self: *VramArbiter, fp: LlmFootprint, emit_cause: ?EventCause, now_ms: i64) void {
        // 1. llm.dense: covers dense models (Glimmer) and non-MoE weights of MoE models (Qwen4/NemoChonk).
        const sd = &self.slots[@backingInt(ResourceId.llm_dense)];
        const prev_d = sd.state;
        const next_d: Residency = if (fp.dense_vram_mib > 0)
            .gpu_resident
        else if (fp.dense_host_mib > 0)
            .pinned_host
        else
            .cold;
        sd.registered = (next_d != .cold);
        sd.state = next_d;
        sd.vram_bytes = fp.dense_vram_mib << 20;
        sd.pinned_bytes = fp.dense_host_mib << 20;
        if (next_d != .cold and sd.last_used_ms == 0) sd.last_used_ms = now_ms;
        if (emit_cause) |c| {
            if (prev_d != next_d) {
                self.pushEventLocked(.llm_dense, prev_d, next_d, sd.vram_bytes, sd.pinned_bytes, c, now_ms);
            }
        }

        // 2. llm.moe host copy (`moe_host_mib` / `cold_mmap_mib`).
        const sm = &self.slots[@backingInt(ResourceId.llm_moe)];
        sm.pinned_bytes = fp.moe_host_mib << 20;
        if (self.elastic == null and fp.moe_host_mib > 0 and sm.state == .cold) {
            sm.registered = true;
            sm.state = .pinned_host;
        }

        // 3. llm.kv_hot VRAM (when no KvElasticHook) & host copy (`kv_host_mib`).
        const sk = &self.slots[@backingInt(ResourceId.llm_kv_hot)];
        sk.pinned_bytes = fp.kv_host_mib << 20;
        if (self.kv_elastic == null) {
            const prev_k = sk.state;
            const next_k: Residency = if (fp.kv_vram_mib > 0)
                .gpu_resident
            else if (fp.kv_host_mib > 0)
                .pinned_host
            else
                .cold;
            sk.registered = (next_k != .cold);
            sk.state = next_k;
            sk.vram_bytes = fp.kv_vram_mib << 20;
            if (next_k != .cold and sk.last_used_ms == 0) sk.last_used_ms = now_ms;
            if (emit_cause) |c| {
                if (prev_k != next_k) {
                    self.pushEventLocked(.llm_kv_hot, prev_k, next_k, sk.vram_bytes, sk.pinned_bytes, c, now_ms);
                }
            }
        }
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
    fn ensureVramRoomLocked(self: *VramArbiter, requester: ResourceId, need_mib: u64, now_ms: i64) bool {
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
                        if (self.room_hook) |rh| rh.report("llm.moe");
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
        deficit -|= self.evictDiscreteByGdsfLocked(requester, deficit, true, now_ms);
        if (deficit == 0) return true;
        deficit -|= self.evictDiscreteByGdsfLocked(requester, deficit, false, now_ms);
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
                if (self.room_hook) |rh| rh.report("llm.kv_hot");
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

    fn evictReclaimableLocked(self: *VramArbiter, skip: ?ResourceId, need_mib: u64, now_ms: i64) u64 {
        return self.evictDiscreteByGdsfLocked(skip, need_mib, true, now_ms);
    }

    fn evictDiscreteByGdsfLocked(self: *VramArbiter, skip: ?ResourceId, need_mib: u64, reclaimable_only: bool, now_ms: i64) u64 {
        const Candidate = struct { idx: usize, score: f32 };
        var cands: [ResourceId.count]Candidate = undefined;
        var n_cands: usize = 0;

        for (self.slots, 0..) |s, i| {
            const rid: ResourceId = @fromBackingInt(@intCast(i));
            if (rid.isLlm()) continue;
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

        // Insertion sort ascending by GDSF score (`N <= 9`).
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
            const rid: ResourceId = @fromBackingInt(@intCast(c.idx));
            const s = &self.slots[c.idx];
            const prev_state = s.state;
            const next_state: Residency = if (s.pinned_bytes > 0) .pinned_host else .cold;
            const bytes = s.vram_bytes;
            const cb = s.evictFn;
            const ctx = s.evict_ctx;
            s.vram_bytes = 0;
            s.state = next_state;
            s.total_evictions += 1;
            self.predictor.recordPrefetchWasted(rid);
            self.pushEventLocked(rid, prev_state, next_state, 0, s.pinned_bytes, .pressure, now_ms);
            if (self.room_hook) |rh| rh.report(rid.asStr());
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
            const rid: ResourceId = @fromBackingInt(@intCast(c.idx));
            const s = &self.slots[c.idx];
            const dropped_mib = s.pinned_bytes >> 20;
            if (s.evictPinnedFn) |f| {
                if (s.evict_ctx) |cx| f(cx);
            }
            s.pinned_bytes = 0;
            if (s.state == .pinned_host) {
                s.state = .cold;
                self.pushEventLocked(rid, .pinned_host, .cold, 0, 0, .pressure, monotonicMs(self.io));
            }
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
                    self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = h.currentMoeMib(h.ctx) << 20;
                }
                return;
            }
            const grow_target = self.vram_ceiling_mib -| @max(self.headroom_mib, h.min_headroom_mib);
            if (self.grow_hold_count > 0 or cur_moe >= h.max_moe_mib or sample.used_mib >= grow_target) return;
            const avail = grow_target - sample.used_mib;
            if (avail < slab_mib) return;
            const next_moe = @min(h.max_moe_mib, cur_moe + (avail / slab_mib) * slab_mib);
            if (next_moe > cur_moe) {
                h.setMoeMib(h.ctx, next_moe, sync);
                self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = h.currentMoeMib(h.ctx) << 20;
            }
            return;
        }
        if (self.grow_hold_count > 0 or cur_moe >= h.max_moe_mib) return;
        const aux_mib = self.totalAuxVramMibLocked();
        const cap = @min(self.vram_ceiling_mib, h.max_moe_mib);
        const target_moe = if (aux_mib == 0) cap else cap -| (aux_mib + slab_mib);
        if (target_moe > cur_moe) {
            h.setMoeMib(h.ctx, target_moe, sync);
            self.slots[@backingInt(ResourceId.llm_moe)].vram_bytes = target_moe << 20;
        }
    }

    /// Non-blocking MoE slab regrow entry point invoked by `DmaWorker`.
    pub fn regrowMoeAsync(self: *VramArbiter) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.regrowMoeToCeilingLocked(false);
    }

    /// Executes one queued speculative preload on `DmaWorker`'s `copy_stream` (`#88` Lot 3.4).
    pub fn executeDmaPreload(
        self: *VramArbiter,
        src: ResourceId,
        target: ResourceId,
        issued_ms: i64,
        gen: u64,
        copy_stream: ?cuda.Stream,
    ) dma_worker_mod.PreloadOutcome {
        self.mu.lockUncancelable(self.io);
        const slot = &self.slots[@backingInt(target)];
        const finish_abort = struct {
            fn f(arb: *VramArbiter, sl: *ResourceSlot, out: dma_worker_mod.PreloadOutcome) dma_worker_mod.PreloadOutcome {
                sl.in_flight_preload = false;
                arb.preload_cond.broadcast(arb.io);
                arb.mu.unlock(arb.io);
                return out;
            }
        }.f;

        if (slot.preload_gen != gen) return finish_abort(self, slot, .cancelled);
        if (!slot.registered or slot.mode == .off or slot.state == .gpu_resident or slot.state == .reclaimable) {
            return finish_abort(self, slot, .skipped_or_failed);
        }
        const bus = self.buildBusContextLocked();
        if (!target.isRealTimeAudio() and (bus.audio_active or bus.moe_hit_rate < self.predictor.min_moe_hit_rate_for_bg)) {
            return finish_abort(self, slot, .deferred_bus);
        }
        const need_bytes = if (slot.typical_vram_bytes > 0) slot.typical_vram_bytes else slot.pinned_bytes;
        const need_mib = (need_bytes + (1 << 20) - 1) >> 20;
        if (need_mib > 0 and !self.ensureVramRoomLocked(target, need_mib, issued_ms)) return finish_abort(self, slot, .skipped_or_failed);
        const ctx_opt = slot.evict_ctx;
        const async_cb = slot.preloadAsyncFn;
        const sync_cb = slot.preloadFn;
        self.mu.unlock(self.io);

        var ok = true;
        if (ctx_opt) |ctx| {
            if (async_cb) |f| ok = f(ctx, copy_stream) else if (sync_cb) |f| ok = f(ctx);
        }
        var cancel_hook: struct { ctx: ?*anyopaque = null, cb: ?EvictFn = null } = .{};
        self.mu.lockUncancelable(self.io);
        const sl = &self.slots[@backingInt(target)];
        var outcome: dma_worker_mod.PreloadOutcome = .skipped_or_failed;
        if (ok) {
            if (sl.preload_gen != gen or sl.mode == .off) {
                cancel_hook = .{ .ctx = sl.evict_ctx, .cb = sl.evictFn };
                self.predictor.recordPrefetchWasted(target);
                outcome = .cancelled;
            } else {
                const prev_state = sl.state;
                sl.state = .reclaimable;
                sl.vram_bytes = need_bytes;
                sl.last_used_ms = issued_ms;
                sl.total_reloads += 1;
                if (prev_state != .reclaimable) self.pushEventLocked(target, prev_state, .reclaimable, need_bytes, sl.pinned_bytes, .preload, issued_ms);
                self.predictor.recordPrefetchIssued(src, target, issued_ms);
                outcome = .completed;
            }
        }
        sl.in_flight_preload = false;
        self.preload_cond.broadcast(self.io);
        self.mu.unlock(self.io);
        if (cancel_hook.cb) |cb| if (cancel_hook.ctx) |cx| cb(cx);
        return outcome;
    }

    fn executePredictedActions(self: *VramArbiter, src: ResourceId, actions: []const predictor_mod.Action, now_ms: i64) void {
        self.mu.lockUncancelable(self.io);
        const worker_opt = self.dma_worker;
        self.mu.unlock(self.io);
        const use_async = if (worker_opt) |w| w.isRunning() else false;

        for (actions) |act| {
            if (use_async) {
                const w = worker_opt.?;
                if (act.kind == .preload) {
                    self.mu.lockUncancelable(self.io);
                    const s = &self.slots[@backingInt(act.target)];
                    if (!s.registered or s.mode == .off or s.state == .gpu_resident or s.state == .reclaimable or s.in_flight_preload) {
                        self.mu.unlock(self.io);
                        continue;
                    }
                    s.in_flight_preload = true;
                    const gen = s.preload_gen;
                    self.mu.unlock(self.io);
                    if (!w.enqueue(.{ .kind = .preload, .src = src, .target = act.target, .issued_ms = now_ms, .gen = gen })) {
                        self.mu.lockUncancelable(self.io);
                        self.slots[@backingInt(act.target)].in_flight_preload = false;
                        self.preload_cond.broadcast(self.io);
                        self.mu.unlock(self.io);
                    }
                } else {
                    _ = w.enqueue(.{ .kind = act.kind, .src = src, .target = act.target, .issued_ms = now_ms });
                }
                continue;
            }
            switch (act.kind) {
                .offload => _ = self.evictResource(act.target),
                .preload => if (self.preloadResource(act.target, now_ms)) {
                    self.mu.lockUncancelable(self.io);
                    self.predictor.recordPrefetchIssued(src, act.target, now_ms);
                    self.mu.unlock(self.io);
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
            if (!rid.isLlm()) sum += s.vram_bytes;
        }
        return (sum + (1 << 20) - 1) >> 20;
    }
};

fn monotonicMs(io: std.Io) i64 {
    return @intCast(@divTrunc(std.Io.Clock.awake.now(io).nanoseconds, std.time.ns_per_ms));
}
