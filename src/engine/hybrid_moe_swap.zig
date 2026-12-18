//! CUDA zero-stall async PCIe swap engines for `HybridMoECache` (`#125`).
//!
//! Separated from pure-CPU policy/geometry (`hybrid_moe_cache.zig`) so host files
//! stay compact (`< 1200` lines) and CUDA stream/event/DMA transport stays cleanly
//! isolated from CPU unit-testable policy logic:
//! - `QuarantineSwapQueue`: `.non_blocking` `copy_stream`, non-blocking
//!   `cuEventQuery` completion commit, and 1-step race-free victim quarantine
//!   (used by Qwen4 `ElasticExpertPool`).
//! - `GpuSwapEngine`: unified GPU `slab_pool`, `.non_blocking` `copy_stream`,
//!   write-combined pinned staging (`vmovntdq`), non-blocking `cuEventQuery`
//!   async swap, ephemeral PCIe cold-streaming ring, and `VramArbiter`
//!   `resizeHotSlabs()` (used by NemoChonk `ExpertCache` and `HybridMoECache`).

const std = @import("std");
const log = std.log.scoped(.hybrid_moe_cache);
const cuda = @import("cuda");
const cache = @import("hybrid_moe_cache.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const ExpertLayout = cache.ExpertLayout;
const Candidate = cache.Candidate;
const CompletedSwap = cache.CompletedSwap;
const ResizeResult = cache.ResizeResult;
const SlotId = cache.SlotId;

/// Pure-CPU grouped multi-expert slab residency table & dynamic shrink/grow
/// tracker (shared by `ElasticExpertPool` and any grouped-slab MoE engine).
pub fn SlabSlotTable(comptime layout_cfg: ExpertLayout) type {
    const num_experts: usize = layout_cfg.num_experts;
    const total_experts: usize = layout_cfg.num_slots * layout_cfg.num_experts;
    const slab_experts: usize = layout_cfg.slab_experts;
    const max_slabs: usize = total_experts / slab_experts;

    return struct {
        const Self = @This();

        /// Map `expert_key -> packed VRAM slot_id` (`invalid_slot` = cold host mirror).
        expert_slot: []u32,
        /// Map `packed VRAM slot_id -> expert_key` (`invalid_slot` = free slot).
        slot_owner: []u32,
        /// Stack of currently free VRAM `slot_id`s (from newly grown or drained slabs).
        free_slots: std.ArrayList(u32) = .empty,
        /// Number of currently allocated grouped VRAM slabs (`0..max_slabs`).
        allocated_slabs: u32 = 0,

        inline fn encodeSlot(slab: usize, sub: usize) u32 {
            return @intCast(slab * slab_experts + sub);
        }

        inline fn decodeSlot(packed_id: u32) SlotId {
            return .{
                .slab = @intCast(packed_id / slab_experts),
                .sub = @intCast(packed_id % slab_experts),
            };
        }

        /// Allocates empty residency maps initialized to `invalid_slot`.
        pub fn init(gpa: Allocator) Allocator.Error!Self {
            const expert_slot = try gpa.alloc(u32, total_experts);
            errdefer gpa.free(expert_slot);
            @memset(expert_slot, cache.invalid_slot);

            const slot_owner = try gpa.alloc(u32, total_experts);
            errdefer gpa.free(slot_owner);
            @memset(slot_owner, cache.invalid_slot);

            return .{
                .expert_slot = expert_slot,
                .slot_owner = slot_owner,
            };
        }

        /// Frees residency maps and free-slot stack.
        pub fn deinit(self: *Self, gpa: Allocator) void {
            self.free_slots.deinit(gpa);
            gpa.free(self.slot_owner);
            gpa.free(self.expert_slot);
        }

        /// Returns true if `expert_key` currently resides in a VRAM slab slot.
        pub inline fn isResident(self: *const Self, expert_key: u32) bool {
            return self.expert_slot[expert_key] != cache.invalid_slot;
        }

        /// Counts total experts currently resident in VRAM slabs.
        pub fn residentCount(self: *const Self) u32 {
            var res: u32 = 0;
            for (self.expert_slot) |s| {
                if (s != cache.invalid_slot) res += 1;
            }
            return res;
        }

        /// Returns true when at least one free VRAM sub-slot is immediately available.
        pub inline fn hasFreeSlot(self: *const Self) bool {
            return self.free_slots.items.len > 0;
        }

        /// Pops a free VRAM sub-slot, or `null` if none are available.
        pub inline fn popFreeSlot(self: *Self) ?u32 {
            return self.free_slots.pop();
        }

        /// Pushes a free VRAM sub-slot onto the free stack.
        pub fn pushFreeSlot(self: *Self, gpa: Allocator, sid: u32) Allocator.Error!void {
            try self.free_slots.append(gpa, sid);
        }

        /// Binds `expert_key` to VRAM slot `sid`.
        pub inline fn assignSlot(self: *Self, expert_key: u32, sid: u32) void {
            self.expert_slot[expert_key] = sid;
            self.slot_owner[sid] = expert_key;
        }

        /// Evicts `expert_key` from VRAM, returning its former `slot_id` (or `null` if cold).
        pub inline fn evictKey(self: *Self, expert_key: u32) ?u32 {
            const sid = self.expert_slot[expert_key];
            if (sid == cache.invalid_slot) return null;
            self.expert_slot[expert_key] = cache.invalid_slot;
            self.slot_owner[sid] = cache.invalid_slot;
            return sid;
        }

        /// Demotes all experts living in slabs `[target_slabs .. allocated_slabs)`,
        /// invokes `onEvict(ctx, layer, expert)` for each evicted expert, prunes
        /// `free_slots` referencing freed slabs, and updates `allocated_slabs`.
        /// Returns the number of evicted experts.
        pub fn shrinkTo(
            self: *Self,
            target_slabs: u32,
            ctx: anytype,
            comptime onEvict: fn (@TypeOf(ctx), usize, usize) void,
        ) u32 {
            if (target_slabs >= self.allocated_slabs) return 0;
            var evicted: u32 = 0;
            for (target_slabs..self.allocated_slabs) |s| {
                for (0..slab_experts) |sub| {
                    const sid = encodeSlot(s, sub);
                    const owner = self.slot_owner[sid];
                    if (owner != cache.invalid_slot) {
                        const l = owner / num_experts;
                        const e = owner % num_experts;
                        self.expert_slot[owner] = cache.invalid_slot;
                        self.slot_owner[sid] = cache.invalid_slot;
                        onEvict(ctx, l, e);
                        evicted += 1;
                    }
                }
            }
            var fi: usize = 0;
            while (fi < self.free_slots.items.len) {
                const dec = decodeSlot(self.free_slots.items[fi]);
                if (dec.slab >= target_slabs) {
                    _ = self.free_slots.swapRemove(fi);
                } else {
                    fi += 1;
                }
            }
            self.allocated_slabs = target_slabs;
            return evicted;
        }

        /// Registers all sub-slots of a newly allocated slab `slab_idx` onto `free_slots`.
        pub fn appendGrownSlabSlots(self: *Self, gpa: Allocator, slab_idx: usize) Allocator.Error!void {
            for (0..slab_experts) |sub| {
                try self.free_slots.append(gpa, encodeSlot(slab_idx, sub));
            }
        }

        /// True when every slab is allocated, no sub-slots are empty, and no transfers are inflight.
        pub fn isFullyResident(self: *const Self, has_inflight: bool) bool {
            if (self.allocated_slabs < max_slabs) return false;
            if (self.free_slots.items.len > 0) return false;
            return !has_inflight;
        }
    };
}

/// Zero-stall async PCIe promotion queue with a dedicated `.non_blocking`
/// `copy_stream`, non-blocking `cuEventQuery` completion polling, and
/// race-free 1-step victim quarantine (shared by `ElasticExpertPool`).
pub fn QuarantineSwapQueue(comptime layout_cfg: ExpertLayout) type {
    const num_promote_bufs: usize = layout_cfg.num_promote_bufs;
    const expert_bytes: usize = layout_cfg.expert_bytes;
    const slab_experts: usize = layout_cfg.slab_experts;

    return struct {
        const Self = @This();

        /// State of one async promotion slot.
        pub const Slot = struct {
            active: bool = false,
            /// True while waiting 1 decode step after evicting the previous owner so
            /// no running GPU kernel can still read `slot_id`.
            quarantined: bool = false,
            expert_key: u32 = 0,
            slot_id: u32 = cache.invalid_slot,
            event: cuda.Event = undefined,
        };

        /// Counts returned by `drain`.
        pub const DrainResult = struct {
            completed: usize,
            cancelled: usize,
        };

        copy_stream: cuda.Stream,
        slots: [num_promote_bufs]Slot = @splat(.{}),

        inline fn decodeSlot(packed_id: u32) SlotId {
            return .{
                .slab = @intCast(packed_id / slab_experts),
                .sub = @intCast(packed_id % slab_experts),
            };
        }

        /// Creates the `.non_blocking` `copy_stream` and completion events.
        pub fn init() cuda.Error!Self {
            const copy_stream = try cuda.Stream.create(.{ .non_blocking = true });
            errdefer copy_stream.destroy() catch |err| log.warn("quarantine copy_stream destroy failed: {t}", .{err});

            var slots: [num_promote_bufs]Slot = @splat(.{});
            var ev_inited: usize = 0;
            errdefer for (0..ev_inited) |i| slots[i].event.destroy() catch |err| log.warn("quarantine event destroy failed: {t}", .{err});
            for (0..num_promote_bufs) |i| {
                slots[i].event = try cuda.Event.create(.{ .disable_timing = true });
                ev_inited = i + 1;
            }
            return .{
                .copy_stream = copy_stream,
                .slots = slots,
            };
        }

        /// Synchronizes `copy_stream` and destroys all CUDA events and stream handles.
        pub fn deinit(self: *Self) void {
            self.copy_stream.synchronize() catch |err| log.warn("quarantine copy_stream sync failed: {t}", .{err});
            for (&self.slots) |*s| {
                s.event.destroy() catch |err| log.warn("quarantine event destroy failed: {t}", .{err});
                s.active = false;
                s.quarantined = false;
            }
            self.copy_stream.destroy() catch |err| log.warn("quarantine copy_stream destroy failed: {t}", .{err});
        }

        /// Returns true if any promotion slot is active (in-flight or quarantined).
        pub fn hasActive(self: *const Self) bool {
            for (self.slots) |s| {
                if (s.active) return true;
            }
            return false;
        }

        /// Counts currently active (in-flight or quarantined) promotion slots.
        pub fn activeCount(self: *const Self) usize {
            var n: usize = 0;
            for (self.slots) |s| {
                if (s.active) n += 1;
            }
            return n;
        }

        /// Returns true if `expert_key` already has an active promotion in flight.
        pub fn isExpertInflight(self: *const Self, expert_key: u32) bool {
            for (self.slots) |s| {
                if (s.active and s.expert_key == expert_key) return true;
            }
            return false;
        }

        /// Returns true if at least one async promotion slot is currently idle.
        pub fn hasFreeSlot(self: *const Self) bool {
            for (self.slots) |s| {
                if (!s.active) return true;
            }
            return false;
        }

        fn findFreeSlot(self: *Self) ?*Slot {
            for (&self.slots) |*s| {
                if (!s.active) return s;
            }
            return null;
        }

        /// Non-blocking `cuEventQuery` poll of all active non-quarantined transfers.
        /// Writes completed `{ expert_key, slot_id }` pairs into `out_completed` and
        /// returns how many finished (`0.00 ms` stall).
        pub fn pollCompleted(
            self: *Self,
            out_completed: *[num_promote_bufs]CompletedSwap,
        ) cuda.Error!usize {
            var n: usize = 0;
            for (&self.slots) |*s| {
                if (!s.active or s.quarantined) continue;
                if (try s.event.query()) {
                    out_completed[n] = .{
                        .expert_key = s.expert_key,
                        .slot_id = s.slot_id,
                    };
                    n += 1;
                    s.active = false;
                }
            }
            return n;
        }

        /// Launches async HtoD DMA on `copy_stream` for all slots that finished their
        /// 1-step quarantine (guaranteed race-free because the previous step completed).
        pub fn launchQuarantined(
            self: *Self,
            slabs: []const DevicePtr,
            host_mirror_ptr: [*]const u8,
        ) cuda.Error!void {
            for (&self.slots) |*s| {
                if (!s.active or !s.quarantined) continue;
                const dec = decodeSlot(s.slot_id);
                const dst = slabs[dec.slab] + @as(u64, dec.sub) * expert_bytes;
                const src = host_mirror_ptr + @as(usize, s.expert_key) * expert_bytes;
                try cuda.memory.copyHtoDAsync(dst, src[0..expert_bytes], self.copy_stream);
                try s.event.record(self.copy_stream);
                s.quarantined = false;
            }
        }

        /// Enqueues an immediate async HtoD copy into a free (never-read) VRAM slot.
        /// Returns `false` if `expert_key` is already inflight or the ring is full.
        pub fn enqueueImmediate(
            self: *Self,
            expert_key: u32,
            slot_id: u32,
            dst_dev: DevicePtr,
            src: []const u8,
        ) cuda.Error!bool {
            if (self.isExpertInflight(expert_key)) return false;
            const s = self.findFreeSlot() orelse return false;
            try cuda.memory.copyHtoDAsync(dst_dev, src, self.copy_stream);
            try s.event.record(self.copy_stream);
            s.active = true;
            s.quarantined = false;
            s.expert_key = expert_key;
            s.slot_id = slot_id;
            return true;
        }

        /// Enqueues an evicted victim's slot into 1-step quarantine so `copy_stream`
        /// only overwrites it after the current GPU decode step finishes.
        /// Returns `false` if `expert_key` is already inflight or the ring is full.
        pub fn enqueueQuarantined(self: *Self, expert_key: u32, slot_id: u32) bool {
            if (self.isExpertInflight(expert_key)) return false;
            const s = self.findFreeSlot() orelse return false;
            s.active = true;
            s.quarantined = true;
            s.expert_key = expert_key;
            s.slot_id = slot_id;
            return true;
        }

        /// Synchronizes `main_stream` and `copy_stream`, flushing all active slots into
        /// `out_completed` (finished HtoD copies) and `out_cancelled_slots` (quarantined
        /// slots whose copy never started).
        pub fn drain(
            self: *Self,
            main_stream: ?cuda.Stream,
            out_completed: *[num_promote_bufs]CompletedSwap,
            out_cancelled_slots: *[num_promote_bufs]u32,
        ) cuda.Error!DrainResult {
            if (main_stream) |ms| try ms.synchronize();
            try self.copy_stream.synchronize();
            var n_comp: usize = 0;
            var n_canc: usize = 0;
            for (&self.slots) |*s| {
                if (!s.active) continue;
                if (s.quarantined) {
                    out_cancelled_slots[n_canc] = s.slot_id;
                    n_canc += 1;
                } else {
                    out_completed[n_comp] = .{
                        .expert_key = s.expert_key,
                        .slot_id = s.slot_id,
                    };
                    n_comp += 1;
                }
                s.active = false;
                s.quarantined = false;
            }
            return .{ .completed = n_comp, .cancelled = n_canc };
        }
    };
}

/// GPU-backed unified slab pool + zero-stall async PCIe swapper +
/// optional ephemeral PCIe DMA cold-streaming ring + `resizeHotSlabs()`.
pub fn GpuSwapEngine(comptime layout_cfg: ExpertLayout, comptime PolicyT: type) type {
    const total_experts: usize = layout_cfg.num_slots * layout_cfg.num_experts;
    const expert_bytes: usize = layout_cfg.expert_bytes;
    const max_ring_slabs: u32 = layout_cfg.max_ring_slabs;
    const num_cold_stage_bufs: usize = layout_cfg.num_cold_stage_bufs;
    const num_promote_bufs: usize = layout_cfg.num_promote_bufs;
    const priority_slot: ?u8 = layout_cfg.priority_slot;

    return struct {
        const Self = @This();

        /// Returned by `GpuSwapEngine.init`.
        pub const InitPair = struct {
            gpu: Self,
            policy: PolicyT,
        };

        gpa: Allocator,
        slab_pool: DevicePtr,

        copy_stream: cuda.Stream,
        promote_stage: cuda.memory.HostBuffer,
        promote_events: [num_promote_bufs]cuda.Event,
        ev_compute_safe: cuda.Event,

        cold_stage: if (num_cold_stage_bufs > 0) cuda.memory.HostBuffer else void,
        ev_cold_stage_done: [num_cold_stage_bufs]cuda.Event,
        cold_stage_armed: [num_cold_stage_bufs]bool = if (num_cold_stage_bufs > 0) @splat(false) else .{},
        ev_cold_h2d: [max_ring_slabs]cuda.Event,
        ev_cold_comp: [max_ring_slabs]cuda.Event,
        cold_comp_armed: [max_ring_slabs]bool = if (max_ring_slabs > 0) @splat(false) else .{},
        cold_stage_cursor: usize = 0,

        /// Reusable scratch buffer for prefill warm-start ranking (allocated once, 0 steady-state allocs).
        warm_buf: []Candidate,

        inline fn isPrioritySlot(moe_slot: u8) bool {
            if (comptime priority_slot) |ps| return moe_slot == ps;
            return false;
        }

        fn computeSlabBudget(
            hot_budget_mib: u32,
            vram_ceiling_bytes: u64,
        ) cuda.Error!struct { num_cache_slabs: u32, actual_ring: u32 } {
            const mem_info = try cuda.memInfo();
            const used_now = mem_info.total - mem_info.free;
            const headroom: u64 = 640 * 1024 * 1024;
            const max_avail = if (vram_ceiling_bytes > used_now + headroom)
                vram_ceiling_bytes - used_now - headroom
            else
                0;

            const ring_bytes: u64 = @as(u64, max_ring_slabs) * expert_bytes;
            const actual_ring: u32 = if (max_ring_slabs > 0 and max_avail >= ring_bytes) max_ring_slabs else 0;
            const avail_for_cache = max_avail -| (@as(u64, actual_ring) * expert_bytes);

            const want_bytes: u64 = @as(u64, hot_budget_mib) * 1024 * 1024;
            const cache_budget = @min(want_bytes, avail_for_cache);
            const max_possible: u32 = @intCast(total_experts);
            const num_cache_slabs: u32 = @intCast(@min(max_possible, cache_budget / expert_bytes));
            return .{
                .num_cache_slabs = num_cache_slabs,
                .actual_ring = actual_ring,
            };
        }

        /// Allocates the unified GPU slab pool (cache + optional ephemeral cold ring),
        /// write-combined pinned staging buffers, `.non_blocking` `copy_stream`, events,
        /// and paired `PolicyT`.
        pub fn init(
            gpa: Allocator,
            hot_budget_mib: u32,
            vram_ceiling_bytes: u64,
            want_priority_pin: u32,
        ) (Allocator.Error || cuda.Error)!InitPair {
            const budget = try computeSlabBudget(hot_budget_mib, vram_ceiling_bytes);
            const total_slabs: u32 = budget.num_cache_slabs + budget.actual_ring;

            const slab_pool: DevicePtr = if (total_slabs > 0)
                try cuda.memory.alloc(@as(usize, total_slabs) * expert_bytes)
            else
                0;
            errdefer if (slab_pool != 0) cuda.memory.free(slab_pool) catch |err| log.warn("hybrid_moe_cache slab_pool free failed: {t}", .{err});

            var policy = try PolicyT.init(gpa, budget.num_cache_slabs, budget.actual_ring, want_priority_pin);
            errdefer policy.deinit();

            const copy_stream = try cuda.Stream.create(.{ .non_blocking = true });
            errdefer copy_stream.destroy() catch |err| log.warn("hybrid_moe_cache copy_stream destroy failed: {t}", .{err});

            // Write-combined pinned staging RAM: CPU writes sequentially via `vmovntdq` and
            // GPU PCIe DMA reads sequentially -> faster HtoD throughput + zero L3 snooping.
            const promote_stage = try cuda.memory.hostAlloc(num_promote_bufs * expert_bytes, .{ .writecombined = true });
            errdefer cuda.memory.freeHost(promote_stage) catch |err| log.warn("hybrid_moe_cache promote_stage free failed: {t}", .{err});

            const cold_stage: if (num_cold_stage_bufs > 0) cuda.memory.HostBuffer else void = if (comptime num_cold_stage_bufs > 0)
                try cuda.memory.hostAlloc(num_cold_stage_bufs * expert_bytes, .{ .writecombined = true })
            else
                @as(void, {});
            errdefer if (comptime num_cold_stage_bufs > 0) {
                cuda.memory.freeHost(cold_stage) catch |err| log.warn("hybrid_moe_cache cold_stage free failed: {t}", .{err});
            };

            const ev_compute_safe = try cuda.Event.create(.{ .disable_timing = true });
            errdefer ev_compute_safe.destroy() catch |err| log.warn("hybrid_moe_cache ev_compute_safe destroy failed: {t}", .{err});

            var promote_events: [num_promote_bufs]cuda.Event = undefined;
            var pe_inited: usize = 0;
            errdefer for (0..pe_inited) |i| promote_events[i].destroy() catch |err| log.warn("hybrid_moe_cache promote_event destroy failed: {t}", .{err});
            for (0..num_promote_bufs) |i| {
                promote_events[i] = try cuda.Event.create(.{ .disable_timing = true });
                pe_inited = i + 1;
            }

            var ev_cold_stage_done: [num_cold_stage_bufs]cuda.Event = undefined;
            var cs_inited: usize = 0;
            errdefer for (0..cs_inited) |i| ev_cold_stage_done[i].destroy() catch |err| log.warn("hybrid_moe_cache ev_cold_stage destroy failed: {t}", .{err});
            for (0..num_cold_stage_bufs) |i| {
                ev_cold_stage_done[i] = try cuda.Event.create(.{ .disable_timing = true });
                cs_inited = i + 1;
            }

            var ev_cold_h2d: [max_ring_slabs]cuda.Event = undefined;
            var ev_cold_comp: [max_ring_slabs]cuda.Event = undefined;
            var h2d_inited: usize = 0;
            var comp_inited: usize = 0;
            errdefer {
                for (0..comp_inited) |i| ev_cold_comp[i].destroy() catch |err| log.warn("hybrid_moe_cache ev_cold_comp destroy failed: {t}", .{err});
                for (0..h2d_inited) |i| ev_cold_h2d[i].destroy() catch |err| log.warn("hybrid_moe_cache ev_cold_h2d destroy failed: {t}", .{err});
            }
            for (0..max_ring_slabs) |i| {
                ev_cold_h2d[i] = try cuda.Event.create(.{ .disable_timing = true });
                h2d_inited = i + 1;
                ev_cold_comp[i] = try cuda.Event.create(.{ .disable_timing = true });
                comp_inited = i + 1;
            }

            const warm_buf = try gpa.alloc(Candidate, total_experts);
            errdefer gpa.free(warm_buf);

            return .{
                .gpu = .{
                    .gpa = gpa,
                    .slab_pool = slab_pool,
                    .copy_stream = copy_stream,
                    .promote_stage = promote_stage,
                    .promote_events = promote_events,
                    .ev_compute_safe = ev_compute_safe,
                    .cold_stage = cold_stage,
                    .ev_cold_stage_done = ev_cold_stage_done,
                    .ev_cold_h2d = ev_cold_h2d,
                    .ev_cold_comp = ev_cold_comp,
                    .warm_buf = warm_buf,
                },
                .policy = policy,
            };
        }

        /// Drains pending async transfers and releases all GPU/host cache resources.
        pub fn deinit(self: *Self, policy: *PolicyT) void {
            self.drainAsync(policy) catch |err| log.warn("hybrid_moe_cache drainAsync failed: {t}", .{err});
            self.gpa.free(self.warm_buf);
            for (self.ev_cold_comp) |ev| ev.destroy() catch |err| log.warn("hybrid_moe_cache ev_cold_comp destroy failed: {t}", .{err});
            for (self.ev_cold_h2d) |ev| ev.destroy() catch |err| log.warn("hybrid_moe_cache ev_cold_h2d destroy failed: {t}", .{err});
            for (self.ev_cold_stage_done) |ev| ev.destroy() catch |err| log.warn("hybrid_moe_cache ev_cold_stage destroy failed: {t}", .{err});
            for (self.promote_events) |ev| ev.destroy() catch |err| log.warn("hybrid_moe_cache promote_event destroy failed: {t}", .{err});
            self.ev_compute_safe.destroy() catch |err| log.warn("hybrid_moe_cache ev_compute_safe destroy failed: {t}", .{err});
            if (comptime num_cold_stage_bufs > 0) {
                cuda.memory.freeHost(self.cold_stage) catch |err| log.warn("hybrid_moe_cache cold_stage free failed: {t}", .{err});
            }
            cuda.memory.freeHost(self.promote_stage) catch |err| log.warn("hybrid_moe_cache promote_stage free failed: {t}", .{err});
            self.copy_stream.destroy() catch |err| log.warn("hybrid_moe_cache copy_stream destroy failed: {t}", .{err});
            if (self.slab_pool != 0) cuda.memory.free(self.slab_pool) catch |err| log.warn("hybrid_moe_cache slab_pool free failed: {t}", .{err});
            self.slab_pool = 0;
        }

        /// Non-blocking `cuEventQuery` poll of all async promotion slots; publishes any
        /// finished transfer into `policy.slab_map` immediately (`0.00 ms` stall).
        pub fn pollAsync(self: *Self, policy: *PolicyT) cuda.Error!u32 {
            var published: u32 = 0;
            for (0..num_promote_bufs) |i| {
                if (!policy.pending[i].active) continue;
                if (try self.promote_events[i].query()) {
                    if (policy.finishAsyncSwap(i)) published += 1;
                }
            }
            return published;
        }

        /// Blocks until all in-flight async promotion transfers finish and publishes them.
        pub fn drainAsync(self: *Self, policy: *PolicyT) cuda.Error!void {
            for (0..num_promote_bufs) |i| {
                if (!policy.pending[i].active) continue;
                try self.promote_events[i].synchronize();
                _ = policy.finishAsyncSwap(i);
            }
        }

        /// Polls completed async promotions and launches up to `max_launches` new
        /// non-blocking HtoD swaps from the candidate queue onto `copy_stream`.
        /// Never calls `synchronize()` (`0.00 ms` PCIe decode stall).
        ///
        /// `packer` must provide `streamPackHtoD(dst_dev, stage, slot, eid, copy_stream)`.
        pub fn pumpAsync(
            self: *Self,
            policy: *PolicyT,
            packer: anytype,
            compute_stream: cuda.Stream,
            max_launches: u32,
            compute_already_synced: bool,
        ) cuda.Error!u32 {
            var published = try self.pollAsync(policy);
            if (policy.num_cache_slabs == 0 or max_launches == 0 or !policy.hasQueuedCandidates()) {
                return published;
            }

            var launched: u32 = 0;
            var recorded_safe = compute_already_synced;
            while (launched < max_launches and policy.hasQueuedCandidates()) {
                var free_buf: ?usize = null;
                for (0..num_promote_bufs) |bi| {
                    if (!policy.pending[bi].active) {
                        free_buf = bi;
                        break;
                    }
                }
                const bi = free_buf orelse break;

                const cand = policy.popCandidate() orelse break;
                const slab_idx = policy.beginAsyncSwap(bi, cand.slot, cand.eid, false) orelse continue;

                if (!recorded_safe) {
                    try self.ev_compute_safe.record(compute_stream);
                    try self.copy_stream.waitEvent(self.ev_compute_safe);
                    recorded_safe = true;
                }
                const stage = self.promote_stage[bi * expert_bytes ..][0..expert_bytes];
                const dst = self.slab_pool + @as(usize, slab_idx) * expert_bytes;
                try packer.streamPackHtoD(dst, stage, cand.slot, cand.eid, self.copy_stream);
                try self.promote_events[bi].record(self.copy_stream);
                launched += 1;
            }

            published += try self.pollAsync(policy);
            return published;
        }

        /// Synchronous single-expert promotion (used when `async_promotion = false` or
        /// filling empty slabs during bootstrap); respects W-TinyLFU admission & pinning.
        ///
        /// `packer` must provide `packToStage(stage, slot, eid)`.
        pub fn promoteSync(
            self: *Self,
            policy: *PolicyT,
            packer: anytype,
            moe_slot: u8,
            expert_id: u16,
            allow_single_hit: bool,
        ) cuda.Error!bool {
            if (policy.num_cache_slabs == 0) return false;
            try self.drainAsync(policy);
            const slab_idx = policy.beginAsyncSwap(0, moe_slot, expert_id, allow_single_hit) orelse return false;
            const stage = self.promote_stage[0..expert_bytes];
            packer.packToStage(stage, moe_slot, expert_id);
            const dst = self.slab_pool + @as(usize, slab_idx) * expert_bytes;
            try cuda.memory.copyHtoDAsync(dst, stage, self.copy_stream);
            try self.promote_events[0].record(self.copy_stream);
            try self.promote_events[0].synchronize();
            return policy.finishAsyncSwap(0);
        }

        /// Pipelined double-buffered bulk promotion of an explicit candidate list
        /// (`stop_when_regular_full`: stop once all free regular slabs are filled).
        pub fn promoteListPipelined(
            self: *Self,
            policy: *PolicyT,
            packer: anytype,
            compute_stream: cuda.Stream,
            cands: []const Candidate,
            allow_single_hit: bool,
            stop_when_regular_full: bool,
        ) cuda.Error!u32 {
            if (policy.num_cache_slabs == 0 or cands.len == 0) return 0;
            try self.drainAsync(policy);
            try self.ev_compute_safe.record(compute_stream);
            try self.copy_stream.waitEvent(self.ev_compute_safe);

            var promoted: u32 = 0;
            var next_buf: usize = 0;

            for (cands) |cand| {
                if (stop_when_regular_full and !isPrioritySlot(cand.slot) and policy.freeRegularSlabs() == 0) break;
                if (policy.pending[next_buf].active) {
                    try self.promote_events[next_buf].synchronize();
                    if (policy.finishAsyncSwap(next_buf)) promoted += 1;
                }
                const slab_idx = policy.beginAsyncSwap(next_buf, cand.slot, cand.eid, allow_single_hit) orelse continue;
                const stage = self.promote_stage[next_buf * expert_bytes ..][0..expert_bytes];
                packer.packToStage(stage, cand.slot, cand.eid);
                const dst = self.slab_pool + @as(usize, slab_idx) * expert_bytes;
                try cuda.memory.copyHtoDAsync(dst, stage, self.copy_stream);
                try self.promote_events[next_buf].record(self.copy_stream);
                next_buf = (next_buf + 1) % num_promote_bufs;
            }

            for (0..num_promote_bufs) |bi| {
                if (policy.pending[bi].active) {
                    try self.promote_events[bi].synchronize();
                    if (policy.finishAsyncSwap(bi)) promoted += 1;
                }
            }
            return promoted;
        }

        /// Pipelined double-buffered bulk warm-start of top prefill experts before decode
        /// token 0 (`max_promote == 0` promotes all admitted experts from the histogram).
        pub fn warmStartFromPrefill(
            self: *Self,
            policy: *PolicyT,
            packer: anytype,
            compute_stream: cuda.Stream,
            max_promote: u32,
            allow_single_hit: bool,
        ) cuda.Error!u32 {
            if (policy.num_cache_slabs == 0) return 0;
            const n_cand = policy.collectPrefillWarmStart(self.warm_buf);
            const cap: usize = if (max_promote == 0) n_cand else @min(n_cand, max_promote);
            return self.promoteListPipelined(policy, packer, compute_stream, self.warm_buf[0..cap], allow_single_hit, false);
        }

        fn waitEvent(ev: cuda.Event, quiet_wait: bool) cuda.Error!void {
            if (!quiet_wait) {
                try ev.synchronize();
                return;
            }
            while (!(try ev.query())) {
                var ts = std.os.linux.timespec{ .sec = 0, .nsec = 15_000 };
                _ = std.os.linux.nanosleep(&ts, null);
            }
        }

        /// Stages one cold expert into ephemeral PCIe ring slot `ring_pos`
        /// (`0..policy.num_ring-1`) and starts async HtoD DMA on `copy_stream`.
        /// Returns the GPU `slab_idx` inside `slab_pool`.
        pub fn stageColdToRing(
            self: *Self,
            policy: *const PolicyT,
            packer: anytype,
            ring_pos: usize,
            moe_slot: u8,
            expert_id: u16,
            quiet_wait: bool,
        ) cuda.Error!u32 {
            comptime std.debug.assert(max_ring_slabs > 0 and num_cold_stage_bufs > 0);
            std.debug.assert(ring_pos < policy.num_ring);
            const sbuf = self.cold_stage_cursor;
            self.cold_stage_cursor = (self.cold_stage_cursor + 1) % num_cold_stage_bufs;

            if (self.cold_stage_armed[sbuf]) {
                try waitEvent(self.ev_cold_stage_done[sbuf], quiet_wait);
            }
            if (self.cold_comp_armed[ring_pos]) {
                try self.copy_stream.waitEvent(self.ev_cold_comp[ring_pos]);
            }
            const stage = self.cold_stage[sbuf * expert_bytes ..][0..expert_bytes];
            const slab_idx = policy.ring_slabs[ring_pos];
            const dst = self.slab_pool + @as(usize, slab_idx) * expert_bytes;
            try packer.streamPackHtoD(dst, stage, moe_slot, expert_id, self.copy_stream);
            try self.ev_cold_stage_done[sbuf].record(self.copy_stream);
            self.cold_stage_armed[sbuf] = true;
            try self.ev_cold_h2d[ring_pos].record(self.copy_stream);
            return slab_idx;
        }

        /// Makes `compute_stream` wait on the GPU for ring slot `ring_pos`'s HtoD transfer.
        pub fn waitColdRingH2D(self: *const Self, compute_stream: cuda.Stream, ring_pos: usize) cuda.Error!void {
            comptime std.debug.assert(max_ring_slabs > 0);
            try compute_stream.waitEvent(self.ev_cold_h2d[ring_pos]);
        }

        /// Records completion of GPU compute reading ring slot `ring_pos` on `compute_stream`.
        pub fn recordColdRingComp(self: *Self, compute_stream: cuda.Stream, ring_pos: usize) cuda.Error!void {
            comptime std.debug.assert(max_ring_slabs > 0);
            try self.ev_cold_comp[ring_pos].record(compute_stream);
            self.cold_comp_armed[ring_pos] = true;
        }

        /// Dynamically shrinks or grows the unified GPU `slab_pool` for `VramArbiter`
        /// while keeping `copy_stream`, write-combined staging buffers, events, AND all
        /// learned W-TinyLFU `scores` & `hits` alive.
        ///
        /// Frees the old `slab_pool` BEFORE allocating the new pool so peak VRAM never
        /// doubles (strictly obeys the `<= 22 GiB` ceiling).
        pub fn resizeHotSlabs(
            self: *Self,
            policy: *PolicyT,
            target_budget_mib: u32,
            vram_ceiling_bytes: u64,
            want_priority_pin: u32,
            compute_stream: ?cuda.Stream,
        ) (Allocator.Error || cuda.Error)!ResizeResult {
            if (compute_stream) |cs| try cs.synchronize();
            try self.drainAsync(policy);
            try self.copy_stream.synchronize();

            const old_pool = self.slab_pool;
            if (old_pool != 0) {
                try cuda.memory.free(old_pool);
                self.slab_pool = 0;
            }

            const budget = try computeSlabBudget(target_budget_mib, vram_ceiling_bytes);
            const new_total: u32 = budget.num_cache_slabs + budget.actual_ring;
            const new_pool: DevicePtr = if (new_total > 0)
                try cuda.memory.alloc(@as(usize, new_total) * expert_bytes)
            else
                0;
            errdefer if (new_pool != 0) cuda.memory.free(new_pool) catch |err| log.warn("hybrid_moe_cache resize slab_pool free failed: {t}", .{err});

            const res = try policy.resizeHotSlabs(budget.num_cache_slabs, budget.actual_ring, want_priority_pin);
            // Old GPU pool bytes were freed; clear residency map while preserving W-TinyLFU scores/hits.
            policy.clearResidents();
            self.slab_pool = new_pool;
            if (comptime num_cold_stage_bufs > 0) self.cold_stage_armed = @splat(false);
            if (comptime max_ring_slabs > 0) self.cold_comp_armed = @splat(false);
            self.cold_stage_cursor = 0;
            return res;
        }
    };
}
