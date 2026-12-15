//! Unified auxiliary GPU residency manager (`#72`).
//!
//! Coordinates VRAM residency across auxiliary GPU engines (`vision`, `stt`,
//! `tts`) and `ElasticExpertPool` under a single CUDA context and hard VRAM
//! ceiling (`<= 22 GiB` desktop safety).
//!
//! Each auxiliary engine moves across three states:
//! - `.cold`: on disk only (0 MiB RAM, 0 MiB VRAM).
//! - `.pinned_host`: weights staged in page-locked host RAM (0 MiB VRAM; ~12-28 ms
//!   PCIe 4.0 x16 DMA reload for 284-670 MiB audio/vision models).
//! - `.gpu_resident`: active on GPU. Borrows slabs from `ElasticExpertPool` as
//!   needed, and either releases them immediately (ephemeral mode, e.g. Vision
//!   `#67`) or holds them warm until `idle_ttl_ms` expires (`tickEvictions`),
//!   returning 100 % of MoE slabs to the LLM once voice/vision traffic is idle.

const std = @import("std");
const cuda = @import("cuda");

/// Auxiliary GPU engine category arbitrated alongside the main LLM.
pub const AuxKind = enum(u8) {
    vision = 0,
    stt = 1,
    tts = 2,
    image_gen = 3,
    audio_decide = 4,

    /// Number of auxiliary engine slots tracked by `VramArbiter`.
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
};

/// Residency tier of an auxiliary GPU engine.
pub const Residency = enum(u8) {
    cold,
    pinned_host,
    gpu_resident,

    /// Stable lowercase JSON/telemetry name.
    pub fn asStr(self: Residency) []const u8 {
        return switch (self) {
            .cold => "cold",
            .pinned_host => "pinned_host",
            .gpu_resident => "gpu_resident",
        };
    }
};

/// Callback invoked when `VramArbiter` evicts an idle `.gpu_resident` auxiliary
/// engine back to `.pinned_host` / `.cold` to reclaim its GPU buffers.
pub const EvictFn = *const fn (ctx: *anyopaque) void;

/// Optional bridge to `ElasticExpertPool` so auxiliary engines can borrow MoE
/// VRAM slabs and restore them cleanly once evicted.
pub const ElasticHook = struct {
    ctx: *anyopaque,
    /// Returns the current resident MoE budget in MiB.
    currentMoeMib: *const fn (ctx: *anyopaque) u64,
    /// Adjusts the resident MoE budget to `target_mib` (`sync=false` when
    /// shrinking before borrowing; `sync=true` when restoring after eviction).
    setMoeMib: *const fn (ctx: *anyopaque, target_mib: u64, sync: bool) void,
    /// Single elastic slab granularity in bytes (used as rounding headroom).
    slab_bytes: u64,
};

/// Registration parameters for an auxiliary engine slot.
pub const RegisterConfig = struct {
    /// Initial state (typically `.pinned_host` when weights are staged in pinned RAM).
    initial_state: Residency = .pinned_host,
    /// Bytes held in page-locked host RAM (`0` if unpinned / `.cold`).
    pinned_bytes: u64 = 0,
    /// Idle residency timeout in milliseconds before `tickEvictions` evicts an
    /// inactive `.gpu_resident` engine back to `.pinned_host` (`0` = ephemeral /
    /// manual eviction only).
    idle_ttl_ms: u64 = 0,
    /// Optional eviction callback to release GPU allocations when TTL expires.
    evict_ctx: ?*anyopaque = null,
    evictFn: ?EvictFn = null,
};

/// Active VRAM borrow token returned by `VramArbiter.acquire`.
pub const Lease = struct {
    kind: AuxKind,
    requested_bytes: u64,
};

/// Read-only telemetry for one auxiliary engine slot.
pub const SlotTelemetry = struct {
    state: Residency = .cold,
    pinned_bytes: u64 = 0,
    vram_bytes: u64 = 0,
    idle_ttl_ms: u64 = 0,
    active_leases: u32 = 0,
    total_reloads: u64 = 0,
    total_evictions: u64 = 0,
};

/// Point-in-time snapshot of all auxiliary engines for `/health` and `/v1/metrics`.
pub const Snapshot = struct {
    vision: SlotTelemetry = .{},
    stt: SlotTelemetry = .{},
    tts: SlotTelemetry = .{},
    image_gen: SlotTelemetry = .{},
    audio_decide: SlotTelemetry = .{},
    total_aux_vram_mib: u64 = 0,
    total_aux_pinned_mib: u64 = 0,
};

const AuxSlot = struct {
    registered: bool = false,
    state: Residency = .cold,
    pinned_bytes: u64 = 0,
    vram_bytes: u64 = 0,
    idle_ttl_ms: u64 = 0,
    last_used_ms: i64 = 0,
    active_leases: u32 = 0,
    total_reloads: u64 = 0,
    total_evictions: u64 = 0,
    evict_ctx: ?*anyopaque = null,
    evictFn: ?EvictFn = null,
};

/// Thread-safe unified VRAM residency arbiter for `vision`, `stt`, and `tts`.
pub const VramArbiter = struct {
    io: std.Io,
    mu: std.Io.Mutex = .init,
    vram_ceiling_mib: u64,
    elastic: ?ElasticHook = null,
    slots: [AuxKind.count]AuxSlot = @splat(.{}),
    /// MoE slab budget observed immediately before the first auxiliary borrow,
    /// restored cleanly once all auxiliary engines return to `0` VRAM bytes.
    saved_moe_mib: ?u64 = null,
    /// Lock-free count of active real-time audio (`stt`/`tts`) GPU leases,
    /// checked by `ContinuousScheduler` to cap LLM prefill chunks while audio runs.
    audio_active: std.atomic.Value(u32) = .init(0),

    /// True while any real-time STT or TTS lease is actively executing on the GPU.
    pub fn isAudioActive(self: *const VramArbiter) bool {
        return self.audio_active.load(.acquire) > 0;
    }

    /// Initializes an arbiter with all auxiliary slots `.cold`.
    pub fn init(io: std.Io, vram_ceiling_mib: u64) VramArbiter {
        return .{
            .io = io,
            .vram_ceiling_mib = vram_ceiling_mib,
        };
    }

    /// Attaches or clears the `ElasticExpertPool` slab handoff hook.
    pub fn setElasticHook(self: *VramArbiter, hook: ?ElasticHook) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.elastic = hook;
    }

    /// Registers an auxiliary engine with its pinned-host footprint and idle TTL.
    pub fn register(self: *VramArbiter, kind: AuxKind, cfg: RegisterConfig) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const s = &self.slots[@backingInt(kind)];
        s.* = .{
            .registered = true,
            .state = cfg.initial_state,
            .pinned_bytes = cfg.pinned_bytes,
            .vram_bytes = 0,
            .idle_ttl_ms = cfg.idle_ttl_ms,
            .last_used_ms = 0,
            .active_leases = 0,
            .total_reloads = 0,
            .total_evictions = 0,
            .evict_ctx = cfg.evict_ctx,
            .evictFn = cfg.evictFn,
        };
    }

    /// Unregisters an auxiliary engine and restores any borrowed MoE VRAM budget.
    pub fn unregister(self: *VramArbiter, kind: AuxKind) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const s = &self.slots[@backingInt(kind)];
        const had_vram = s.vram_bytes > 0;
        s.* = .{};
        if (had_vram) self.rebalanceElasticLocked(true);
    }

    /// Borrows GPU VRAM for `kind` (shrinking elastic MoE slabs if needed) and
    /// marks the slot `.gpu_resident` for the lifetime of the returned `Lease`.
    pub fn acquire(self: *VramArbiter, kind: AuxKind, need_bytes: u64, now_ms: i64) Lease {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        const s = &self.slots[@backingInt(kind)];
        const was_resident = (s.state == .gpu_resident);
        const prev_total = self.totalVramBytesLocked();

        if (prev_total == 0 and need_bytes > 0) {
            if (self.elastic) |hook| {
                self.saved_moe_mib = hook.currentMoeMib(hook.ctx);
            }
        }

        s.registered = true;
        s.active_leases += 1;
        if (kind == .tts or kind == .stt or kind == .audio_decide) {
            _ = self.audio_active.fetchAdd(1, .acq_rel);
        }
        s.last_used_ms = now_ms;
        if (need_bytes > s.vram_bytes) {
            s.vram_bytes = need_bytes;
        }
        if (!was_resident) {
            s.state = .gpu_resident;
            s.total_reloads += 1;
        }

        const new_total = self.totalVramBytesLocked();
        if (new_total > prev_total) {
            self.rebalanceElasticLocked(false);
        }

        return .{
            .kind = kind,
            .requested_bytes = need_bytes,
        };
    }

    /// Releases an active `Lease`. When `stay_resident == false` (ephemeral
    /// mode, e.g. Vision `#67`) and no other lease is active on `lease.kind`,
    /// transitions the slot back to `.pinned_host` / `.cold` and restores MoE
    /// slabs immediately. When `stay_resident == true`, keeps the slot warm
    /// until `tickEvictions` observes `idle_ttl_ms` elapsed.
    pub fn release(self: *VramArbiter, lease: Lease, stay_resident: bool, now_ms: i64) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        const s = &self.slots[@backingInt(lease.kind)];
        if (s.active_leases > 0) {
            s.active_leases -= 1;
            if (lease.kind == .tts or lease.kind == .stt or lease.kind == .audio_decide) {
                _ = self.audio_active.fetchSub(1, .acq_rel);
            }
        }
        s.last_used_ms = now_ms;

        if (!stay_resident and s.active_leases == 0 and s.state == .gpu_resident) {
            s.vram_bytes = 0;
            s.state = if (s.pinned_bytes > 0) .pinned_host else .cold;
            s.total_evictions += 1;
            self.rebalanceElasticLocked(true);
        }
    }

    /// Explicitly evicts an idle `.gpu_resident` engine back to `.pinned_host`
    /// (or `.cold`), invoking its registered `evict_fn` and restoring MoE slabs.
    /// Returns `false` if the slot is not resident or still has active leases.
    pub fn evict(self: *VramArbiter, kind: AuxKind) bool {
        var evict_hook: struct { ctx: ?*anyopaque = null, cb: ?EvictFn = null } = .{};

        self.mu.lockUncancelable(self.io);
        {
            const s = &self.slots[@backingInt(kind)];
            if (s.state != .gpu_resident or s.active_leases > 0) {
                self.mu.unlock(self.io);
                return false;
            }
            evict_hook = .{ .ctx = s.evict_ctx, .cb = s.evictFn };
            // Mark evicted before releasing the lock so no concurrent acquire
            // mistakes the freeing slot for resident; active_leases guards the call.
            s.vram_bytes = 0;
            s.state = if (s.pinned_bytes > 0) .pinned_host else .cold;
            s.total_evictions += 1;
        }
        self.mu.unlock(self.io);

        if (evict_hook.cb) |cb| {
            if (evict_hook.ctx) |ctx| cb(ctx);
        }

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.rebalanceElasticLocked(true);
        return true;
    }

    /// Scans all auxiliary slots and evicts any idle `.gpu_resident` engine
    /// whose `idle_ttl_ms > 0` has expired at `now_ms`. Returns the number of
    /// evicted engines. Safe to call periodically from the 200 ms watchdog loop.
    pub fn tickEvictions(self: *VramArbiter, now_ms: i64) u32 {
        var to_evict: [AuxKind.count]bool = @splat(false);

        self.mu.lockUncancelable(self.io);
        for (&self.slots, 0..) |*s, idx| {
            if (s.state == .gpu_resident and s.active_leases == 0 and s.idle_ttl_ms > 0) {
                const elapsed: i64 = now_ms - s.last_used_ms;
                if (elapsed >= @as(i64, @intCast(s.idle_ttl_ms))) {
                    to_evict[idx] = true;
                }
            }
        }
        self.mu.unlock(self.io);

        var evicted: u32 = 0;
        for (to_evict, 0..) |do_evict, idx| {
            if (do_evict) {
                if (self.evict(@fromBackingInt(@intCast(idx)))) evicted += 1;
            }
        }
        return evicted;
    }

    /// Returns a thread-safe telemetry snapshot of all auxiliary slots.
    pub fn snapshot(self: *VramArbiter) Snapshot {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        var total_vram: u64 = 0;
        var total_pinned: u64 = 0;
        var out_slots: [AuxKind.count]SlotTelemetry = undefined;
        for (self.slots, 0..) |s, i| {
            total_vram += s.vram_bytes;
            total_pinned += s.pinned_bytes;
            out_slots[i] = .{
                .state = s.state,
                .pinned_bytes = s.pinned_bytes,
                .vram_bytes = s.vram_bytes,
                .idle_ttl_ms = s.idle_ttl_ms,
                .active_leases = s.active_leases,
                .total_reloads = s.total_reloads,
                .total_evictions = s.total_evictions,
            };
        }
        return .{
            .vision = out_slots[@backingInt(AuxKind.vision)],
            .stt = out_slots[@backingInt(AuxKind.stt)],
            .tts = out_slots[@backingInt(AuxKind.tts)],
            .image_gen = out_slots[@backingInt(AuxKind.image_gen)],
            .audio_decide = out_slots[@backingInt(AuxKind.audio_decide)],
            .total_aux_vram_mib = total_vram >> 20,
            .total_aux_pinned_mib = total_pinned >> 20,
        };
    }

    /// Returns a `cuda.transfer.ResourceHook` bound to `kind` on this arbiter.
    /// Specialized at comptime per `AuxKind` so callers need no per-engine bridge struct.
    pub fn asResourceHook(self: *VramArbiter, comptime kind: AuxKind) cuda.transfer.ResourceHook {
        const adapter = struct {
            fn acquire(raw_ctx: *anyopaque, need_bytes: u64) bool {
                const arb: *VramArbiter = @ptrCast(@alignCast(raw_ctx));
                _ = arb.acquire(kind, need_bytes, monotonicMs(arb.io));
                return true;
            }
            fn release(raw_ctx: *anyopaque, stay_resident: bool) void {
                const arb: *VramArbiter = @ptrCast(@alignCast(raw_ctx));
                arb.release(.{ .kind = kind, .requested_bytes = 0 }, stay_resident, monotonicMs(arb.io));
            }
        };
        return .{
            .ctx = self,
            .acquireFn = adapter.acquire,
            .releaseFn = adapter.release,
        };
    }

    fn totalVramBytesLocked(self: *const VramArbiter) u64 {
        var sum: u64 = 0;
        for (self.slots) |s| sum += s.vram_bytes;
        return sum;
    }

    fn rebalanceElasticLocked(self: *VramArbiter, sync: bool) void {
        const hook = self.elastic orelse return;
        const base_mib = self.saved_moe_mib orelse return;
        const aux_bytes = self.totalVramBytesLocked();
        if (aux_bytes == 0) {
            hook.setMoeMib(hook.ctx, base_mib, sync);
            self.saved_moe_mib = null;
            return;
        }
        const headroom_mib = (aux_bytes + hook.slab_bytes + (1 << 20) - 1) >> 20;
        const target_mib = base_mib -| headroom_mib;
        hook.setMoeMib(hook.ctx, target_mib, sync);
    }
};

fn monotonicMs(io: std.Io) i64 {
    const ts = std.Io.Clock.awake.now(io);
    return @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_ms));
}

test "VramArbiter ephemeral borrow (vision) shrinks and restores Elastic MoE exactly" {
    const MockElastic = struct {
        moe_mib: u64 = 16640,
        last_sync: bool = false,
        calls: u32 = 0,
        fn current(raw: *anyopaque) u64 {
            const m: *@This() = @ptrCast(@alignCast(raw));
            return m.moe_mib;
        }
        fn set(raw: *anyopaque, target_mib: u64, sync: bool) void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.moe_mib = target_mib;
            m.last_sync = sync;
            m.calls += 1;
        }
    };

    var mock: MockElastic = .{};
    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.setElasticHook(.{
        .ctx = &mock,
        .currentMoeMib = MockElastic.current,
        .setMoeMib = MockElastic.set,
        .slab_bytes = 104 << 20,
    });
    arb.register(.vision, .{ .initial_state = .pinned_host, .pinned_bytes = 860 << 20, .idle_ttl_ms = 0 });

    const snap0 = arb.snapshot();
    try std.testing.expectEqual(Residency.pinned_host, snap0.vision.state);
    try std.testing.expectEqual(@as(u64, 0), snap0.total_aux_vram_mib);
    try std.testing.expectEqual(@as(u64, 860), snap0.total_aux_pinned_mib);

    // Borrow via unified ResourceHook adapter (900 MiB vision arena + 104 MiB slab headroom = 1004 MiB).
    const hook = arb.asResourceHook(.vision);
    try std.testing.expect(hook.acquire(900 << 20));
    try std.testing.expectEqual(@as(u64, 16640 - 1004), mock.moe_mib);
    try std.testing.expect(!mock.last_sync);
    const snap1 = arb.snapshot();
    try std.testing.expectEqual(Residency.gpu_resident, snap1.vision.state);
    try std.testing.expectEqual(@as(u64, 900), snap1.total_aux_vram_mib);
    try std.testing.expectEqual(@as(u64, 1), snap1.vision.total_reloads);

    hook.release(false);
    try std.testing.expectEqual(@as(u64, 16640), mock.moe_mib);
    try std.testing.expect(mock.last_sync);
    const snap2 = arb.snapshot();
    try std.testing.expectEqual(Residency.pinned_host, snap2.vision.state);
    try std.testing.expectEqual(@as(u64, 0), snap2.total_aux_vram_mib);
    try std.testing.expectEqual(@as(u64, 1), snap2.vision.total_evictions);
}

test "VramArbiter overlapping STT + TTS TTL residency restores exact base MoE budget on idle" {
    const MockElastic = struct {
        moe_mib: u64 = 16640,
        fn current(raw: *anyopaque) u64 {
            const m: *@This() = @ptrCast(@alignCast(raw));
            return m.moe_mib;
        }
        fn set(raw: *anyopaque, target_mib: u64, _: bool) void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.moe_mib = target_mib;
        }
    };
    const EvictCounter = struct {
        hits: u32 = 0,
        fn onEvict(raw: *anyopaque) void {
            const c: *@This() = @ptrCast(@alignCast(raw));
            c.hits += 1;
        }
    };

    var mock: MockElastic = .{};
    var stt_ev: EvictCounter = .{};
    var tts_ev: EvictCounter = .{};

    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.setElasticHook(.{
        .ctx = &mock,
        .currentMoeMib = MockElastic.current,
        .setMoeMib = MockElastic.set,
        .slab_bytes = 104 << 20,
    });
    arb.register(.stt, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 500 << 20,
        .idle_ttl_ms = 60_000,
        .evict_ctx = &stt_ev,
        .evictFn = EvictCounter.onEvict,
    });
    arb.register(.tts, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 700 << 20,
        .idle_ttl_ms = 120_000,
        .evict_ctx = &tts_ev,
        .evictFn = EvictCounter.onEvict,
    });

    // Turn 1: STT borrows 500 MiB and stays hot (TTL = 60s).
    try std.testing.expect(!arb.isAudioActive());
    const l_stt = arb.acquire(.stt, 500 << 20, 1_000);
    try std.testing.expect(arb.isAudioActive());
    try std.testing.expectEqual(@as(u64, 16640 - 604), mock.moe_mib);
    arb.release(l_stt, true, 1_200);
    try std.testing.expect(!arb.isAudioActive());
    try std.testing.expectEqual(Residency.gpu_resident, arb.snapshot().stt.state);

    // TTS borrows 700 MiB while STT is still warm (total aux = 1200 MiB + 104 MiB slab = 1304 MiB).
    const l_tts = arb.acquire(.tts, 700 << 20, 1_500);
    try std.testing.expect(arb.isAudioActive());
    try std.testing.expectEqual(@as(u64, 16640 - 1304), mock.moe_mib);
    arb.release(l_tts, true, 2_000);
    try std.testing.expect(!arb.isAudioActive());

    // At t = 50s: neither TTL expired.
    try std.testing.expectEqual(@as(u32, 0), arb.tickEvictions(50_000));

    // At t = 62s: STT TTL expired, TTS stays warm -> MoE grows back to 16640 - (700 + 104).
    try std.testing.expectEqual(@as(u32, 1), arb.tickEvictions(62_000));
    try std.testing.expectEqual(@as(u32, 1), stt_ev.hits);
    try std.testing.expectEqual(@as(u32, 0), tts_ev.hits);
    try std.testing.expectEqual(Residency.pinned_host, arb.snapshot().stt.state);
    try std.testing.expectEqual(Residency.gpu_resident, arb.snapshot().tts.state);
    try std.testing.expectEqual(@as(u64, 16640 - 804), mock.moe_mib);

    // At t = 125s: TTS TTL expires -> MoE restores to exact original 16640 MiB!
    try std.testing.expectEqual(@as(u32, 1), arb.tickEvictions(125_000));
    try std.testing.expectEqual(@as(u32, 1), tts_ev.hits);
    try std.testing.expectEqual(Residency.pinned_host, arb.snapshot().tts.state);
    try std.testing.expectEqual(@as(u64, 16640), mock.moe_mib);
}
