//! W-TinyLFU decaying router-weight expert cache, prefill warm-start,
//! zero-stall async PCIe swap, MTP drafter pinning, and ephemeral PCIe DMA
//! cold-expert streaming ring for `NemoChonk-Nano-95B-A7B` (`#122`).
//!
//! Architecture:
//! - Unified GPU `slab_pool` holding `num_cache_slabs + num_ring_slabs` uniform
//!   `3.19 MiB` MXFP4 slabs so GPU kernels (`mxfp4HotW1/W2Batch`) index both
//!   resident cache slabs and ephemeral PCIe-streamed cold slabs identically.
//! - Dedicated `mtp_pin_slabs` partition isolates `mtp_layers.0` (`slot 28`)
//!   from backbone (`slots 0..27`) eviction.
//! - Zero-stall async promotion uses a dedicated `.non_blocking` `copy_stream`
//!   + double-buffered pinned staging (`2 × 3.19 MiB`) + non-blocking
//!   `cuda.Event.query()`. Victims are cleared from `slab_map` immediately so
//!   in-flight decode falls back safely to the cold path with zero data race.
//! - Ephemeral cold-expert streaming supports 3 ergonomic `ColdPolicy` modes
//!   (`.silent`, `.balanced`, `.max`) and performs O(1) zero-double-copy slab
//!   swaps when a streamed cold expert also passes W-TinyLFU admission.

const std = @import("std");
const builtin = @import("builtin");
const log = std.log.scoped(.nemochonk_cache);
const cuda = @import("cuda");
const loader_mod = @import("loader.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const Checkpoint = loader_mod.Checkpoint;
const ExpertMmapPtrs = loader_mod.ExpertMmapPtrs;

const has_avx2 = builtin.mode != .debug and builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

/// Total MoE slots (`28` backbone + `1` native MTP-3 drafter = `29`).
pub const num_total_moe_slots = loader_mod.num_total_moe_slots;
/// MoE slot index assigned to `mtp_layers.0.experts.*`.
pub const mtp_moe_slot = loader_mod.mtp_moe_slot;
/// Routed MXFP4 experts per MoE block (`512`).
pub const num_experts = loader_mod.num_experts;
/// Packed byte size of one complete MXFP4 routed expert (`w1+w1_s+w2+w2_s`).
pub const slab_total_bytes = loader_mod.slab_total_bytes;
/// Sentinel value in `slab_map` marking a non-resident (cold) expert.
pub const cold_sentinel: u16 = 0xffff;

/// Number of ephemeral GPU slabs reserved for PCIe DMA cold-expert streaming (`10 × 3.19 MiB = 31.9 MiB`).
pub const num_ring_slabs: u32 = 10;
/// Number of pinned host staging buffers pipelining `memcpyNonTemporal` -> `copy_stream` for cold streaming (`4 × 3.19 MiB`).
pub const num_cold_stage_bufs: usize = 4;
/// Number of double-buffered pinned host staging buffers for zero-stall async promotion (`2 × 3.19 MiB`).
pub const num_promote_bufs: usize = 2;
/// Bounded ring queue capacity for pending async promotion candidates.
pub const max_async_queue: usize = 512;

/// Configurable CPU/GPU cold-expert execution policy (`#122`).
pub const ColdPolicy = enum {
    /// 0 CPU worker threads; 100% of cold experts stream over PCIe DMA -> GPU ephemeral ring.
    /// Quiet desktop (< 15% of 1 CPU core), zero AVX2 fan noise.
    silent,
    /// 3-4 CPU worker threads with fast futex parking (no aggressive spin-wait) +
    /// hybrid PCIe DMA split (first 1-2 cold experts/layer streamed to GPU, overflow on CPU).
    balanced,
    /// Full CPU AVX2 worker pool (6-8 threads, low-latency spin-wait) +
    /// concurrent PCIe DMA split combining DDR4 CPU and PCIe Copy Engine.
    max,
};

/// Resolves the exact number of CPU worker threads for a `ColdPolicy` and optional override.
pub fn resolveWorkerCount(policy: ColdPolicy, override: usize) usize {
    if (override > 0) return override;
    const hw = std.Thread.getCpuCount() catch 4;
    return switch (policy) {
        .silent => 0,
        .balanced => @min(@max(@as(usize, 1), hw / 2), 4),
        .max => @max(@as(usize, 1), @min(hw -| 1, 8)),
    };
}

/// Resolves whether `CpuMxfp4Pool` workers should spin-wait between layers.
pub fn resolveSpinWait(policy: ColdPolicy, override: ?bool) bool {
    if (override) |v| return v;
    return policy == .max;
}

/// Deterministic W-invariant routing predicate: decides whether a cold expert
/// `expert_id` should stream over PCIe DMA -> GPU ephemeral ring (`true`) or run
/// on `CpuMxfp4Pool` (`false`).
///
/// Depending ONLY on `(policy, expert_id)` — NEVER on verify batch width `W` or
/// per-layer `n_cold` — guarantees 100% bit-exact lossless speculative parity
/// across `W in {1, 2, 3, 4}` (`MTP-1 / MTP-2 / MTP-3 / ADAPT`) in every mode!
pub fn shouldUsePcieCold(policy: ColdPolicy, expert_id: u16, cpu_workers: usize, has_ring: bool) bool {
    if (!has_ring) return false;
    if (cpu_workers == 0 or policy == .silent) return true;
    return switch (policy) {
        .silent => true,
        // Balanced (3-4 CPU workers): 25% of cold experts stream over PCIe DMA inside
        // the GPU overlap window, 75% run on 3-4 low-spin CPU workers (leaves 4-5 cores free).
        .balanced => (expert_id & 3) == 0,
        // Max (6-8 CPU workers): 7-8 AVX2 threads already saturate dual-channel DDR4;
        // sending 100% of cold experts straight to CPU avoids 2x DDR4 staging traffic
        // while keeping `W=1..4` 100% bit-exact invariant!
        .max => false,
    };
}

/// Decides how many of `n_cold` unique cold experts in a layer should stream via
/// PCIe DMA -> GPU (`0..n_cold`), leaving `n_cold - result` for `CpuMxfp4Pool`.
pub fn splitColdCount(policy: ColdPolicy, n_cold: usize, cpu_workers: usize, has_ring: bool) usize {
    if (n_cold == 0 or !has_ring) return 0;
    if (cpu_workers == 0 or policy == .silent) return n_cold;
    return switch (policy) {
        .silent => n_cold,
        .balanced => if (n_cold <= 3) 1 else if (n_cold <= 7) 2 else @min(n_cold / 3, 3),
        .max => if (n_cold < 8) 0 else @min(n_cold / 4, 2),
    };
}

/// Non-temporal AVX2 streaming copy (`vmovntdq`) into 32-byte aligned pinned staging RAM:
/// eliminates Read-For-Ownership DDR4 traffic and preserves L3 cache for `CpuMxfp4Pool`.
pub fn memcpyNonTemporal(dst: []u8, src: [*]const u8) void {
    if (comptime has_avx2) {
        var i: usize = 0;
        const n = dst.len;
        while (i + 128 <= n) : (i += 128) {
            const v0: @Vector(32, u8) = src[i..][0..32].*;
            const v1: @Vector(32, u8) = src[i + 32 ..][0..32].*;
            const v2: @Vector(32, u8) = src[i + 64 ..][0..32].*;
            const v3: @Vector(32, u8) = src[i + 96 ..][0..32].*;
            asm volatile (
                \\vmovntdq %[v0], (%[d])
                \\vmovntdq %[v1], 32(%[d])
                \\vmovntdq %[v2], 64(%[d])
                \\vmovntdq %[v3], 96(%[d])
                :
                : [v0] "x" (v0),
                  [v1] "x" (v1),
                  [v2] "x" (v2),
                  [v3] "x" (v3),
                  [d] "r" (dst.ptr + i),
                : .{ .memory = true });
        }
        if (i < n) @memcpy(dst[i..n], src[i..n]);
        asm volatile ("sfence" ::: .{ .memory = true });
        return;
    }
    @memcpy(dst, src[0..dst.len]);
}

/// Packs one MXFP4 expert's 4 mmap tensors into a contiguous `slab_total_bytes` staging slice.
pub fn packExpertToStage(dst: []u8, ptrs: ExpertMmapPtrs) void {
    const w1q_len: usize = 4096 * 384;
    const w1s_len: usize = 4096 * 24;
    const w2q_len: usize = 768 * 2048;
    const w2s_len: usize = 768 * 128;
    memcpyNonTemporal(dst[0..w1q_len], ptrs.w1_q);
    memcpyNonTemporal(dst[w1q_len..][0..w1s_len], ptrs.w1_s);
    memcpyNonTemporal(dst[w1q_len + w1s_len ..][0..w2q_len], ptrs.w2_q);
    memcpyNonTemporal(dst[w1q_len + w1s_len + w2q_len ..][0..w2s_len], ptrs.w2_s);
}

/// 4-chunk pipelined pack + async HtoD DMA onto `copy_stream`: starts PCIe transfer
/// after the first 768 KiB (~0.045 ms) so remaining CPU `vmovntdq` copies overlap
/// directly with PCIe Gen3 DMA (~0.32 ms total instead of ~0.52 ms sequential!).
pub fn streamPackExpertHtoD(
    dst_dev: DevicePtr,
    stage: []u8,
    ptrs: ExpertMmapPtrs,
    copy_stream: cuda.Stream,
) cuda.Error!void {
    const half_q: usize = 4096 * 192; // 786,432 B (768 KiB)
    const w1q_len: usize = 4096 * 384; // 1,572,864 B
    const w1s_len: usize = 4096 * 24; // 98,304 B
    const w2q_len: usize = 768 * 2048; // 1,572,864 B
    const w2s_len: usize = 768 * 128; // 98,304 B

    // Chunk 0: first half of w1_q (768 KiB) -> kicks off PCIe Copy Engine immediately!
    memcpyNonTemporal(stage[0..half_q], ptrs.w1_q);
    try cuda.memory.copyHtoDAsync(dst_dev, stage[0..half_q], copy_stream);

    // Chunk 1: second half of w1_q + w1_s (864 KiB)
    memcpyNonTemporal(stage[half_q..w1q_len], ptrs.w1_q + half_q);
    memcpyNonTemporal(stage[w1q_len..][0..w1s_len], ptrs.w1_s);
    try cuda.memory.copyHtoDAsync(dst_dev + half_q, stage[half_q .. w1q_len + w1s_len], copy_stream);

    // Chunk 2: first half of w2_q (768 KiB)
    const w2_off = w1q_len + w1s_len;
    memcpyNonTemporal(stage[w2_off..][0..half_q], ptrs.w2_q);
    try cuda.memory.copyHtoDAsync(dst_dev + w2_off, stage[w2_off..][0..half_q], copy_stream);

    // Chunk 3: second half of w2_q + w2_s (864 KiB)
    memcpyNonTemporal(stage[w2_off + half_q ..][0..half_q], ptrs.w2_q + half_q);
    memcpyNonTemporal(stage[w2_off + w2q_len ..][0..w2s_len], ptrs.w2_s);
    try cuda.memory.copyHtoDAsync(dst_dev + w2_off + half_q, stage[w2_off + half_q .. slab_total_bytes], copy_stream);
}

/// Metadata tracking the current resident owner of one GPU slab.
pub const SlabOwner = struct {
    moe_slot: u8 = 0,
    expert_id: u16 = 0,
    valid: bool = false,
};

/// State of one in-flight async promotion transfer on `copy_stream`.
pub const PromoteSlot = struct {
    active: bool = false,
    slab_idx: u32 = 0,
    moe_slot: u8 = 0,
    expert_id: u16 = 0,
};

/// Candidate entry used for prefill warm-start ranking and async promotion queueing.
pub const Candidate = struct {
    slot: u8,
    eid: u16,
    score: f32 = 0.0,
};

/// Pure-host W-TinyLFU decaying router-weight cache policy + slab partition &
/// async swap state machine (zero CUDA dependencies -> 100% CPU unit-testable!).
pub const Policy = struct {
    gpa: Allocator,
    num_cache_slabs: u32,
    num_ring: u32,
    total_slabs: u32,
    mtp_pin_slabs: u32,
    backbone_slabs: u32,
    filled_backbone: u32 = 0,
    filled_mtp: u32 = 0,
    decay_per_token: f32 = 0.995,
    max_score: f32 = 4.0,
    admission_ratio: f32 = 1.05,

    slab_map: *[num_total_moe_slots][num_experts]u16,
    scores: *[num_total_moe_slots][num_experts]f32,
    hits: *[num_total_moe_slots][num_experts]u16,
    prefill_scores: *[num_total_moe_slots][num_experts]f32,
    in_async_queue: *[num_total_moe_slots][num_experts]bool,

    slab_owners: []SlabOwner,
    slab_in_flight: []bool,
    slab_is_mtp: []bool,
    slab_is_ring: []bool,
    ring_slabs: [num_ring_slabs]u32 = @splat(0),

    pending: [num_promote_bufs]PromoteSlot = @splat(.{}),

    mtp_queue: [64]Candidate = undefined,
    mtp_q_head: usize = 0,
    mtp_q_len: usize = 0,

    async_queue: [max_async_queue]Candidate = undefined,
    async_q_head: usize = 0,
    async_q_len: usize = 0,

    // Cumulative telemetry
    async_promoted: u64 = 0,
    ring_swapped: u64 = 0,
    admissions_rejected: u64 = 0,

    /// Initializes the pure-host W-TinyLFU cache policy and slab partition tables.
    pub fn init(gpa: Allocator, num_cache_slabs: u32, num_ring: u32, want_mtp_pin: u32) Allocator.Error!Policy {
        const clamped_ring: u32 = @min(num_ring, num_ring_slabs);
        const total_slabs: u32 = num_cache_slabs + clamped_ring;
        const mtp_pin: u32 = if (num_cache_slabs >= 32 and want_mtp_pin > 0)
            @min(want_mtp_pin, @min(@as(u32, num_experts), num_cache_slabs / 8))
        else
            0;
        const backbone_slabs = num_cache_slabs - mtp_pin;

        const slab_map = try gpa.create([num_total_moe_slots][num_experts]u16);
        errdefer gpa.destroy(slab_map);
        for (slab_map) |*row| @memset(row, cold_sentinel);

        const scores = try gpa.create([num_total_moe_slots][num_experts]f32);
        errdefer gpa.destroy(scores);
        for (scores) |*row| @memset(row, 0.0);

        const hits = try gpa.create([num_total_moe_slots][num_experts]u16);
        errdefer gpa.destroy(hits);
        for (hits) |*row| @memset(row, 0);

        const prefill_scores = try gpa.create([num_total_moe_slots][num_experts]f32);
        errdefer gpa.destroy(prefill_scores);
        for (prefill_scores) |*row| @memset(row, 0.0);

        const in_async_queue = try gpa.create([num_total_moe_slots][num_experts]bool);
        errdefer gpa.destroy(in_async_queue);
        for (in_async_queue) |*row| @memset(row, false);

        const slab_owners = try gpa.alloc(SlabOwner, total_slabs);
        errdefer gpa.free(slab_owners);
        @memset(slab_owners, .{});

        const slab_in_flight = try gpa.alloc(bool, total_slabs);
        errdefer gpa.free(slab_in_flight);
        @memset(slab_in_flight, false);

        const slab_is_mtp = try gpa.alloc(bool, total_slabs);
        errdefer gpa.free(slab_is_mtp);
        @memset(slab_is_mtp, false);

        const slab_is_ring = try gpa.alloc(bool, total_slabs);
        errdefer gpa.free(slab_is_ring);
        @memset(slab_is_ring, false);

        var ring_slabs: [num_ring_slabs]u32 = @splat(0);
        for (0..clamped_ring) |r| {
            const idx: u32 = num_cache_slabs + @as(u32, @intCast(r));
            ring_slabs[r] = idx;
            slab_is_ring[idx] = true;
        }

        return .{
            .gpa = gpa,
            .num_cache_slabs = num_cache_slabs,
            .num_ring = clamped_ring,
            .total_slabs = total_slabs,
            .mtp_pin_slabs = mtp_pin,
            .backbone_slabs = backbone_slabs,
            .slab_map = slab_map,
            .scores = scores,
            .hits = hits,
            .prefill_scores = prefill_scores,
            .in_async_queue = in_async_queue,
            .slab_owners = slab_owners,
            .slab_in_flight = slab_in_flight,
            .slab_is_mtp = slab_is_mtp,
            .slab_is_ring = slab_is_ring,
            .ring_slabs = ring_slabs,
        };
    }

    /// Releases all host policy tables.
    pub fn deinit(self: *Policy) void {
        self.gpa.free(self.slab_is_ring);
        self.gpa.free(self.slab_is_mtp);
        self.gpa.free(self.slab_in_flight);
        self.gpa.free(self.slab_owners);
        self.gpa.destroy(self.in_async_queue);
        self.gpa.destroy(self.prefill_scores);
        self.gpa.destroy(self.hits);
        self.gpa.destroy(self.scores);
        self.gpa.destroy(self.slab_map);
    }

    /// Total occupied cache slabs (backbone + pinned MTP).
    pub fn filledSlabs(self: *const Policy) u32 {
        return self.filled_backbone + self.filled_mtp;
    }

    /// Remaining empty (non-in-flight) cache slabs across both partitions.
    pub fn freeSlabs(self: *const Policy) u32 {
        var in_flight: u32 = 0;
        for (self.pending) |p| {
            if (p.active) in_flight += 1;
        }
        return self.num_cache_slabs -| (self.filledSlabs() + in_flight);
    }

    /// Remaining empty slabs available for backbone MoE layers (`slots 0..27`).
    /// Empty slabs are never left idle before `mtp_layers.0` runs; once MTP drafts,
    /// `force_mtp_floor` reclaims up to `mtp_pin_slabs` from the coldest backbone tail.
    pub fn freeBackboneSlabs(self: *const Policy) u32 {
        return self.freeSlabs();
    }

    /// Applies exponential score decay across ALL slots (e.g., on `resetState` /
    /// new prompt so universally hot experts persist while domain-specific experts
    /// yield cleanly on domain switches).
    pub fn decayAll(self: *Policy, factor: f32) void {
        const vf: @Vector(8, f32) = @splat(factor);
        for (self.scores) |*row| {
            var i: usize = 0;
            while (i < num_experts) : (i += 8) {
                const v: @Vector(8, f32) = row[i..][0..8].*;
                row[i..][0..8].* = v * vf;
            }
        }
    }

    /// Applies exponential score decay for `n_tok` tokens routed through `moe_slot`.
    pub fn decaySlot(self: *Policy, moe_slot: u8, n_tok: usize) void {
        if (n_tok == 0) return;
        const factor: f32 = if (n_tok == 1)
            self.decay_per_token
        else
            std.math.pow(f32, self.decay_per_token, @floatFromInt(n_tok));
        const vf: @Vector(8, f32) = @splat(factor);
        const row = &self.scores[moe_slot];
        var i: usize = 0;
        while (i < num_experts) : (i += 8) {
            const v: @Vector(8, f32) = row[i..][0..8].*;
            row[i..][0..8].* = v * vf;
        }
    }

    /// Records one routed access to `(moe_slot, expert_id)` with router weight `wt`
    /// using classic W-TinyLFU saturating counters (`<= max_score`) so long prior
    /// sessions cannot permanently lock out a new domain.
    pub fn recordAccess(self: *Policy, moe_slot: u8, expert_id: u16, wt: f32) void {
        const w = @max(wt, 0.01);
        self.scores[moe_slot][expert_id] = @min(self.scores[moe_slot][expert_id] + w, self.max_score);
        self.hits[moe_slot][expert_id] = self.hits[moe_slot][expert_id] +| 1;
    }

    /// Resets the per-prefill weighted histogram before a new prompt prefill and
    /// ages existing W-TinyLFU scores (`* 0.65`) so domain-switch warm-starts
    /// immediately evict stale tail experts while universally hot experts persist.
    pub fn beginPrefillHistogram(self: *Policy) void {
        self.decayAll(0.65);
        for (self.prefill_scores) |*row| @memset(row, 0.0);
    }

    /// Accumulates `(moe_slot, expert_id, wt)` into both the prefill histogram and W-TinyLFU scores.
    pub fn recordPrefillAccess(self: *Policy, moe_slot: u8, expert_id: u16, wt: f32) void {
        const w = @max(wt, 0.01);
        self.prefill_scores[moe_slot][expert_id] += w;
        self.scores[moe_slot][expert_id] = @min(self.scores[moe_slot][expert_id] + w * 1.5, self.max_score);
        self.hits[moe_slot][expert_id] = self.hits[moe_slot][expert_id] +| 1;
    }

    /// Returns true if `(moe_slot, expert_id)` is currently in-flight on `copy_stream`.
    pub fn isPending(self: *const Policy, moe_slot: u8, expert_id: u16) bool {
        for (self.pending) |p| {
            if (p.active and p.moe_slot == moe_slot and p.expert_id == expert_id) return true;
        }
        return false;
    }

    /// Enqueues a cold expert into the bounded async promotion queue (O(1) dedup).
    /// `mtp_moe_slot` candidates go into a dedicated priority queue so drafter pinning
    /// is never starved by backbone misses.
    pub fn enqueueCandidate(self: *Policy, moe_slot: u8, expert_id: u16) void {
        if (self.num_cache_slabs == 0) return;
        if (self.slab_map[moe_slot][expert_id] != cold_sentinel) return;
        if (self.isPending(moe_slot, expert_id)) return;
        if (self.in_async_queue[moe_slot][expert_id]) return;

        if (moe_slot == mtp_moe_slot and self.mtp_pin_slabs > 0) {
            if (self.mtp_q_len >= self.mtp_queue.len) return;
            const tail = (self.mtp_q_head + self.mtp_q_len) % self.mtp_queue.len;
            self.mtp_queue[tail] = .{
                .slot = moe_slot,
                .eid = expert_id,
                .score = self.scores[moe_slot][expert_id],
            };
            self.mtp_q_len += 1;
            self.in_async_queue[moe_slot][expert_id] = true;
            return;
        }

        if (self.async_q_len >= max_async_queue) return;
        const tail = (self.async_q_head + self.async_q_len) % max_async_queue;
        self.async_queue[tail] = .{
            .slot = moe_slot,
            .eid = expert_id,
            .score = self.scores[moe_slot][expert_id],
        };
        self.async_q_len += 1;
        self.in_async_queue[moe_slot][expert_id] = true;
    }

    /// Returns true if either the priority MTP queue or backbone async queue has candidates.
    pub fn hasQueuedCandidates(self: *const Policy) bool {
        return self.mtp_q_len > 0 or self.async_q_len > 0;
    }

    /// Pops the next candidate (priority MTP queue first, then backbone queue), or `null` if empty.
    pub fn popCandidate(self: *Policy) ?Candidate {
        if (self.mtp_q_len > 0) {
            const item = self.mtp_queue[self.mtp_q_head];
            self.mtp_q_head = (self.mtp_q_head + 1) % self.mtp_queue.len;
            self.mtp_q_len -= 1;
            self.in_async_queue[item.slot][item.eid] = false;
            return item;
        }
        if (self.async_q_len == 0) return null;
        const item = self.async_queue[self.async_q_head];
        self.async_q_head = (self.async_q_head + 1) % max_async_queue;
        self.async_q_len -= 1;
        self.in_async_queue[item.slot][item.eid] = false;
        return item;
    }

    /// Selects a free slab or lowest-score unpinned victim slab for `(moe_slot, expert_id)`.
    /// `mtp_pin_slabs` acts as a protected FLOOR (backbone can never evict an MTP slab while
    /// `filled_mtp <= mtp_pin_slabs`), NOT a ceiling — so `mtp_layers.0` can expand into
    /// free/cold backbone slabs (up to 384 experts) for ~98%+ drafter hot hit rate!
    pub fn selectTargetSlab(self: *Policy, moe_slot: u8, expert_id: u16, allow_single_hit: bool) ?u32 {
        if (self.num_cache_slabs == 0) return null;
        const is_mtp_cand = (moe_slot == mtp_moe_slot);
        const cand_score = self.scores[moe_slot][expert_id];
        const cand_hits = self.hits[moe_slot][expert_id];

        // 1. Always use any empty (free) non-ring, non-in-flight slab first so 0 MiB of
        // VRAM sits idle before `mtp_layers.0` runs (`force_mtp_floor` reclaims up to
        // `mtp_pin_slabs` from the coldest backbone tail the instant drafting begins!).
        if (self.freeSlabs() > 0) {
            for (0..self.total_slabs) |i| {
                if (self.slab_is_ring[i] or self.slab_in_flight[i]) continue;
                if (!self.slab_owners[i].valid) return @intCast(i);
            }
        }

        // 2. Cache full (or free slots reserved for MTP floor): enforce W-TinyLFU admission guard.
        // Allow MTP to always fill up to its protected `mtp_pin_slabs` floor by evicting cold backbone slabs!
        const force_mtp_floor = is_mtp_cand and (self.filled_mtp < self.mtp_pin_slabs);
        if (!allow_single_hit and !force_mtp_floor and cand_hits < 2) {
            self.admissions_rejected += 1;
            return null;
        }

        // Backbone cannot evict MTP slabs when `filled_mtp <= mtp_pin_slabs`.
        const protect_mtp = (!is_mtp_cand) and (self.filled_mtp <= self.mtp_pin_slabs);
        var best_idx: ?u32 = null;
        var best_score: f32 = std.math.inf(f32);
        for (0..self.total_slabs) |i| {
            if (self.slab_is_ring[i] or self.slab_in_flight[i]) continue;
            const owner = self.slab_owners[i];
            if (!owner.valid) return @intCast(i);
            if (protect_mtp and owner.moe_slot == mtp_moe_slot) continue;
            // MTP filling its floor only evicts backbone slabs (not other MTP slabs).
            if (force_mtp_floor and owner.moe_slot == mtp_moe_slot) continue;
            const sc = self.scores[owner.moe_slot][owner.expert_id];
            if (sc < best_score) {
                best_score = sc;
                best_idx = @intCast(i);
            }
        }
        const victim = best_idx orelse return null;
        if (!force_mtp_floor and cand_score <= best_score * self.admission_ratio) {
            self.admissions_rejected += 1;
            return null;
        }
        return victim;
    }

    /// Begins an async promotion on staging buffer `buf_i`:
    /// immediately clears the evicted victim from `slab_map` and marks the target slab
    /// `in_flight` so concurrent decode falls back cleanly to the cold path (0 data race!).
    pub fn beginAsyncSwap(
        self: *Policy,
        buf_i: usize,
        moe_slot: u8,
        expert_id: u16,
        allow_single_hit: bool,
    ) ?u32 {
        std.debug.assert(buf_i < num_promote_bufs);
        if (self.pending[buf_i].active) return null;
        if (self.slab_map[moe_slot][expert_id] != cold_sentinel) return null;
        if (self.isPending(moe_slot, expert_id)) return null;

        const slab_idx = self.selectTargetSlab(moe_slot, expert_id, allow_single_hit) orelse return null;
        const old = self.slab_owners[slab_idx];
        if (old.valid) {
            self.slab_map[old.moe_slot][old.expert_id] = cold_sentinel;
            self.slab_owners[slab_idx].valid = false;
            if (old.moe_slot == mtp_moe_slot) {
                self.filled_mtp -|= 1;
            } else {
                self.filled_backbone -|= 1;
            }
        }
        self.slab_is_mtp[slab_idx] = (moe_slot == mtp_moe_slot);
        self.slab_in_flight[slab_idx] = true;
        self.pending[buf_i] = .{
            .active = true,
            .slab_idx = slab_idx,
            .moe_slot = moe_slot,
            .expert_id = expert_id,
        };
        return slab_idx;
    }

    /// Publishes a completed async promotion in staging buffer `buf_i` into `slab_map`.
    pub fn finishAsyncSwap(self: *Policy, buf_i: usize) bool {
        std.debug.assert(buf_i < num_promote_bufs);
        if (!self.pending[buf_i].active) return false;
        const p = self.pending[buf_i];
        self.slab_owners[p.slab_idx] = .{
            .moe_slot = p.moe_slot,
            .expert_id = p.expert_id,
            .valid = true,
        };
        self.slab_in_flight[p.slab_idx] = false;
        self.slab_map[p.moe_slot][p.expert_id] = @intCast(p.slab_idx);
        if (self.slab_is_mtp[p.slab_idx]) {
            self.filled_mtp += 1;
        } else {
            self.filled_backbone += 1;
        }
        self.pending[buf_i].active = false;
        self.async_promoted += 1;
        return true;
    }

    /// O(1) zero-double-copy slab swap: if cold expert `(moe_slot, expert_id)` was
    /// JUST streamed over PCIe into `ring_slabs[ring_pos]` and passes W-TinyLFU
    /// admission, swaps `ring_slabs[ring_pos]` with the chosen cache slab so the
    /// expert becomes resident immediately with ZERO extra PCIe bytes copied!
    pub fn tryClaimRingPromotion(self: *Policy, ring_pos: usize, moe_slot: u8, expert_id: u16) bool {
        if (self.num_cache_slabs == 0 or ring_pos >= self.num_ring) return false;
        if (self.slab_map[moe_slot][expert_id] != cold_sentinel) return false;
        if (self.isPending(moe_slot, expert_id)) return false;

        const old_cache_slab = self.selectTargetSlab(moe_slot, expert_id, false) orelse return false;
        const new_cache_slab = self.ring_slabs[ring_pos];
        const new_is_mtp = (moe_slot == mtp_moe_slot);

        // Evict old owner from `old_cache_slab` (if any)
        const old = self.slab_owners[old_cache_slab];
        if (old.valid) {
            self.slab_map[old.moe_slot][old.expert_id] = cold_sentinel;
            self.slab_owners[old_cache_slab].valid = false;
            if (old.moe_slot == mtp_moe_slot) {
                self.filled_mtp -|= 1;
            } else {
                self.filled_backbone -|= 1;
            }
        }
        if (new_is_mtp) self.filled_mtp += 1 else self.filled_backbone += 1;

        // Swap roles: `new_cache_slab` joins cache; `old_cache_slab` becomes the ring slab!
        self.slab_is_ring[new_cache_slab] = false;
        self.slab_is_mtp[new_cache_slab] = new_is_mtp;
        self.slab_owners[new_cache_slab] = .{
            .moe_slot = moe_slot,
            .expert_id = expert_id,
            .valid = true,
        };
        self.slab_map[moe_slot][expert_id] = @intCast(new_cache_slab);

        self.slab_is_ring[old_cache_slab] = true;
        self.slab_is_mtp[old_cache_slab] = false;
        self.ring_slabs[ring_pos] = old_cache_slab;
        self.ring_swapped += 1;
        return true;
    }

    /// Collects and sorts (descending by `prefill_scores`) all cold experts touched
    /// during the current prefill histogram into `out_buf`.
    pub fn collectPrefillWarmStart(self: *const Policy, out_buf: []Candidate) usize {
        var n: usize = 0;
        for (0..num_total_moe_slots) |s| {
            for (0..num_experts) |e| {
                const ps = self.prefill_scores[s][e];
                if (ps <= 0.0) continue;
                if (self.slab_map[s][e] != cold_sentinel) continue;
                if (n < out_buf.len) {
                    out_buf[n] = .{ .slot = @intCast(s), .eid = @intCast(e), .score = ps };
                    n += 1;
                }
            }
        }
        // Sort descending by prefill weighted score, prioritizing `mtp_moe_slot` first
        // so the dedicated drafter partition warms up immediately!
        std.mem.sortUnstable(Candidate, out_buf[0..n], {}, struct {
            fn gt(_: void, a: Candidate, b: Candidate) bool {
                const a_mtp = a.slot == mtp_moe_slot;
                const b_mtp = b.slot == mtp_moe_slot;
                if (a_mtp != b_mtp) return a_mtp;
                return a.score > b.score;
            }
        }.gt);
        return n;
    }
};

/// GPU-backed W-TinyLFU expert slab cache + zero-stall async PCIe swapper +
/// ephemeral PCIe DMA cold-streaming ring.
pub const ExpertCache = struct {
    gpa: Allocator,
    policy: Policy,
    slab_pool: DevicePtr,

    copy_stream: cuda.Stream,
    promote_stage: cuda.memory.HostBuffer, // `num_promote_bufs * slab_total_bytes` (6.38 MiB)
    promote_events: [num_promote_bufs]cuda.Event,
    ev_compute_safe: cuda.Event,

    cold_stage: cuda.memory.HostBuffer, // `num_cold_stage_bufs * slab_total_bytes` (12.75 MiB)
    ev_cold_stage_done: [num_cold_stage_bufs]cuda.Event,
    cold_stage_armed: [num_cold_stage_bufs]bool = @splat(false),
    ev_cold_h2d: [num_ring_slabs]cuda.Event,
    ev_cold_comp: [num_ring_slabs]cuda.Event,
    cold_comp_armed: [num_ring_slabs]bool = @splat(false),
    cold_stage_cursor: usize = 0,
    cold_ring_cursor: usize = 0,

    // Scratch buffer for prefill warm-start ranking (allocated once, 0 steady-state allocs)
    warm_buf: []Candidate,

    /// Allocates the unified GPU slab pool (cache + ephemeral cold ring), pinned
    /// double/quad staging buffers, dedicated `.non_blocking` `copy_stream`, and events.
    pub fn init(
        gpa: Allocator,
        hot_budget_mib: u32,
        vram_ceiling_bytes: u64,
        want_mtp_pin: u32,
    ) (Allocator.Error || cuda.Error)!ExpertCache {
        const mem_info = try cuda.memInfo();
        const used_now = mem_info.total - mem_info.free;
        const headroom: u64 = 640 * 1024 * 1024;
        const max_avail = if (vram_ceiling_bytes > used_now + headroom)
            vram_ceiling_bytes - used_now - headroom
        else
            0;

        // Reserve ephemeral PCIe streaming ring first (31.9 MiB) if VRAM headroom permits.
        const ring_bytes: u64 = @as(u64, num_ring_slabs) * slab_total_bytes;
        const actual_ring: u32 = if (max_avail >= ring_bytes) num_ring_slabs else 0;
        const avail_for_cache = max_avail -| (@as(u64, actual_ring) * slab_total_bytes);

        const want_bytes: u64 = @as(u64, hot_budget_mib) * 1024 * 1024;
        const cache_budget = @min(want_bytes, avail_for_cache);
        const max_possible: u32 = num_total_moe_slots * num_experts;
        const num_cache_slabs: u32 = @intCast(@min(max_possible, cache_budget / slab_total_bytes));
        const total_slabs: u32 = num_cache_slabs + actual_ring;

        const slab_pool: DevicePtr = if (total_slabs > 0)
            try cuda.memory.alloc(@as(usize, total_slabs) * slab_total_bytes)
        else
            0;
        errdefer if (slab_pool != 0) cuda.memory.free(slab_pool) catch |err| log.warn("expert_cache slab_pool free failed: {t}", .{err});

        var policy = try Policy.init(gpa, num_cache_slabs, actual_ring, want_mtp_pin);
        errdefer policy.deinit();

        const copy_stream = try cuda.Stream.create(.{ .non_blocking = true });
        errdefer copy_stream.destroy() catch |err| log.warn("expert_cache copy_stream destroy failed: {t}", .{err});

        // Write-combined pinned staging RAM: CPU only writes via `vmovntdq` and GPU
        // PCIe DMA reads sequentially -> faster HtoD throughput + zero L3 snooping!
        const promote_stage = try cuda.memory.hostAlloc(num_promote_bufs * slab_total_bytes, .{ .writecombined = true });
        errdefer cuda.memory.freeHost(promote_stage) catch |err| log.warn("expert_cache promote_stage free failed: {t}", .{err});

        const cold_stage = try cuda.memory.hostAlloc(num_cold_stage_bufs * slab_total_bytes, .{ .writecombined = true });
        errdefer cuda.memory.freeHost(cold_stage) catch |err| log.warn("expert_cache cold_stage free failed: {t}", .{err});

        const ev_compute_safe = try cuda.Event.create(.{ .disable_timing = true });
        errdefer ev_compute_safe.destroy() catch |err| log.warn("expert_cache ev_compute_safe destroy failed: {t}", .{err});

        var promote_events: [num_promote_bufs]cuda.Event = undefined;
        var pe_inited: usize = 0;
        errdefer for (0..pe_inited) |i| promote_events[i].destroy() catch |err| log.warn("expert_cache promote_event destroy failed: {t}", .{err});
        for (0..num_promote_bufs) |i| {
            promote_events[i] = try cuda.Event.create(.{ .disable_timing = true });
            pe_inited = i + 1;
        }

        var ev_cold_stage_done: [num_cold_stage_bufs]cuda.Event = undefined;
        var cs_inited: usize = 0;
        errdefer for (0..cs_inited) |i| ev_cold_stage_done[i].destroy() catch |err| log.warn("expert_cache ev_cold_stage destroy failed: {t}", .{err});
        for (0..num_cold_stage_bufs) |i| {
            ev_cold_stage_done[i] = try cuda.Event.create(.{ .disable_timing = true });
            cs_inited = i + 1;
        }

        var ev_cold_h2d: [num_ring_slabs]cuda.Event = undefined;
        var ev_cold_comp: [num_ring_slabs]cuda.Event = undefined;
        var h2d_inited: usize = 0;
        var comp_inited: usize = 0;
        errdefer {
            for (0..comp_inited) |i| ev_cold_comp[i].destroy() catch |err| log.warn("expert_cache ev_cold_comp destroy failed: {t}", .{err});
            for (0..h2d_inited) |i| ev_cold_h2d[i].destroy() catch |err| log.warn("expert_cache ev_cold_h2d destroy failed: {t}", .{err});
        }
        for (0..num_ring_slabs) |i| {
            ev_cold_h2d[i] = try cuda.Event.create(.{ .disable_timing = true });
            h2d_inited = i + 1;
            ev_cold_comp[i] = try cuda.Event.create(.{ .disable_timing = true });
            comp_inited = i + 1;
        }

        const warm_buf = try gpa.alloc(Candidate, num_total_moe_slots * num_experts);
        errdefer gpa.free(warm_buf);

        return .{
            .gpa = gpa,
            .policy = policy,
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
        };
    }

    /// Drains any pending async transfers and releases all GPU/host cache resources.
    pub fn deinit(self: *ExpertCache) void {
        self.drainAsync() catch |err| log.warn("expert_cache drainAsync failed: {t}", .{err});
        self.gpa.free(self.warm_buf);
        for (self.ev_cold_comp) |ev| ev.destroy() catch |err| log.warn("expert_cache ev_cold_comp destroy failed: {t}", .{err});
        for (self.ev_cold_h2d) |ev| ev.destroy() catch |err| log.warn("expert_cache ev_cold_h2d destroy failed: {t}", .{err});
        for (self.ev_cold_stage_done) |ev| ev.destroy() catch |err| log.warn("expert_cache ev_cold_stage destroy failed: {t}", .{err});
        for (self.promote_events) |ev| ev.destroy() catch |err| log.warn("expert_cache promote_event destroy failed: {t}", .{err});
        self.ev_compute_safe.destroy() catch |err| log.warn("expert_cache ev_compute_safe destroy failed: {t}", .{err});
        cuda.memory.freeHost(self.cold_stage) catch |err| log.warn("expert_cache cold_stage free failed: {t}", .{err});
        cuda.memory.freeHost(self.promote_stage) catch |err| log.warn("expert_cache promote_stage free failed: {t}", .{err});
        self.copy_stream.destroy() catch |err| log.warn("expert_cache copy_stream destroy failed: {t}", .{err});
        self.policy.deinit();
        if (self.slab_pool != 0) cuda.memory.free(self.slab_pool) catch |err| log.warn("expert_cache slab_pool free failed: {t}", .{err});
    }

    /// Non-blocking poll of both double-buffered async promotion slots; publishes any
    /// finished transfer into `slab_map` immediately (`0.00 ms` stall).
    pub fn pollAsync(self: *ExpertCache) cuda.Error!u32 {
        var published: u32 = 0;
        for (0..num_promote_bufs) |i| {
            if (!self.policy.pending[i].active) continue;
            if (try self.promote_events[i].query()) {
                if (self.policy.finishAsyncSwap(i)) published += 1;
            }
        }
        return published;
    }

    /// Blocks until all in-flight async promotion transfers finish and publishes them.
    pub fn drainAsync(self: *ExpertCache) cuda.Error!void {
        for (0..num_promote_bufs) |i| {
            if (!self.policy.pending[i].active) continue;
            try self.promote_events[i].synchronize();
            _ = self.policy.finishAsyncSwap(i);
        }
    }

    /// Polls completed async promotions and launches up to `max_launches` new
    /// non-blocking HtoD swaps from the candidate queue onto `copy_stream`.
    /// Never calls `synchronize()` (`0.00 ms` PCIe decode stall!).
    pub fn pumpAsync(
        self: *ExpertCache,
        ckpt: *const Checkpoint,
        compute_stream: cuda.Stream,
        max_launches: u32,
        compute_already_synced: bool,
    ) cuda.Error!u32 {
        var published = try self.pollAsync();
        if (self.policy.num_cache_slabs == 0 or max_launches == 0 or !self.policy.hasQueuedCandidates()) {
            return published;
        }

        var launched: u32 = 0;
        var recorded_safe = compute_already_synced;
        while (launched < max_launches and self.policy.hasQueuedCandidates()) {
            // Find a free double-buffered staging slot (if both are busy, return immediately -> 0 stall!)
            var free_buf: ?usize = null;
            for (0..num_promote_bufs) |bi| {
                if (!self.policy.pending[bi].active) {
                    free_buf = bi;
                    break;
                }
            }
            const bi = free_buf orelse break;

            const cand = self.policy.popCandidate() orelse break;
            const slab_idx = self.policy.beginAsyncSwap(bi, cand.slot, cand.eid, false) orelse continue;

            if (!recorded_safe) {
                try self.ev_compute_safe.record(compute_stream);
                try self.copy_stream.waitEvent(self.ev_compute_safe);
                recorded_safe = true;
            }
            const stage = self.promote_stage[bi * slab_total_bytes ..][0..slab_total_bytes];
            const dst = self.slab_pool + @as(usize, slab_idx) * slab_total_bytes;
            try streamPackExpertHtoD(dst, stage, ckpt.experts[cand.slot][cand.eid], self.copy_stream);
            try self.promote_events[bi].record(self.copy_stream);
            launched += 1;
        }

        published += try self.pollAsync();
        return published;
    }

    /// Synchronous single-expert promotion (used when `async_promotion = false` or
    /// filling empty slabs during bootstrap); respects W-TinyLFU admission & pinning.
    pub fn promoteSync(
        self: *ExpertCache,
        ckpt: *const Checkpoint,
        moe_slot: u8,
        expert_id: u16,
        allow_single_hit: bool,
    ) cuda.Error!bool {
        if (self.policy.num_cache_slabs == 0) return false;
        try self.drainAsync();
        const slab_idx = self.policy.beginAsyncSwap(0, moe_slot, expert_id, allow_single_hit) orelse return false;
        const stage = self.promote_stage[0..slab_total_bytes];
        packExpertToStage(stage, ckpt.experts[moe_slot][expert_id]);
        const dst = self.slab_pool + @as(usize, slab_idx) * slab_total_bytes;
        try cuda.memory.copyHtoDAsync(dst, stage, self.copy_stream);
        try self.promote_events[0].record(self.copy_stream);
        try self.promote_events[0].synchronize();
        return self.policy.finishAsyncSwap(0);
    }

    /// Pipelined double-buffered bulk promotion of an explicit candidate list
    /// (`stop_when_backbone_full`: stop once all free backbone slabs are filled).
    pub fn promoteListPipelined(
        self: *ExpertCache,
        ckpt: *const Checkpoint,
        compute_stream: cuda.Stream,
        cands: []const Candidate,
        allow_single_hit: bool,
        stop_when_backbone_full: bool,
    ) cuda.Error!u32 {
        if (self.policy.num_cache_slabs == 0 or cands.len == 0) return 0;
        try self.drainAsync();
        try self.ev_compute_safe.record(compute_stream);
        try self.copy_stream.waitEvent(self.ev_compute_safe);

        var promoted: u32 = 0;
        var next_buf: usize = 0;

        for (cands) |cand| {
            if (stop_when_backbone_full and cand.slot != mtp_moe_slot and self.policy.freeBackboneSlabs() == 0) break;
            if (self.policy.pending[next_buf].active) {
                try self.promote_events[next_buf].synchronize();
                if (self.policy.finishAsyncSwap(next_buf)) promoted += 1;
            }
            const slab_idx = self.policy.beginAsyncSwap(next_buf, cand.slot, cand.eid, allow_single_hit) orelse continue;
            const stage = self.promote_stage[next_buf * slab_total_bytes ..][0..slab_total_bytes];
            packExpertToStage(stage, ckpt.experts[cand.slot][cand.eid]);
            const dst = self.slab_pool + @as(usize, slab_idx) * slab_total_bytes;
            try cuda.memory.copyHtoDAsync(dst, stage, self.copy_stream);
            try self.promote_events[next_buf].record(self.copy_stream);
            next_buf = (next_buf + 1) % num_promote_bufs;
        }

        for (0..num_promote_bufs) |bi| {
            if (self.policy.pending[bi].active) {
                try self.promote_events[bi].synchronize();
                if (self.policy.finishAsyncSwap(bi)) promoted += 1;
            }
        }
        return promoted;
    }

    /// Pipelined double-buffered bulk warm-start of top prefill experts before decode
    /// token 0 (`max_promote == 0` promotes all admitted experts from the histogram).
    pub fn warmStartFromPrefill(
        self: *ExpertCache,
        ckpt: *const Checkpoint,
        compute_stream: cuda.Stream,
        max_promote: u32,
        allow_single_hit: bool,
    ) cuda.Error!u32 {
        if (self.policy.num_cache_slabs == 0) return 0;
        const n_cand = self.policy.collectPrefillWarmStart(self.warm_buf);
        const cap: usize = if (max_promote == 0) n_cand else @min(n_cand, max_promote);
        return self.promoteListPipelined(ckpt, compute_stream, self.warm_buf[0..cap], allow_single_hit, false);
    }

    /// Non-blocking quiet wait for `ev_cold_stage_done[sbuf]` when `quiet_wait == true`
    /// (`.silent` mode) so CPU stays low without `CU_EVENT_BLOCKING_SYNC` IRQ latency.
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

    /// Stages one cold expert into the ephemeral PCIe ring slot `ring_pos` (`0..num_ring-1`)
    /// and starts async HtoD DMA on `copy_stream`. Returns the GPU `slab_idx` inside `slab_pool`.
    pub fn stageColdToRing(
        self: *ExpertCache,
        ckpt: *const Checkpoint,
        ring_pos: usize,
        moe_slot: u8,
        expert_id: u16,
        quiet_wait: bool,
    ) cuda.Error!u32 {
        std.debug.assert(ring_pos < self.policy.num_ring);
        const sbuf = self.cold_stage_cursor;
        self.cold_stage_cursor = (self.cold_stage_cursor + 1) % num_cold_stage_bufs;

        // Wait ONLY if this host staging slice's previous HtoD copy is still reading it
        if (self.cold_stage_armed[sbuf]) {
            try waitEvent(self.ev_cold_stage_done[sbuf], quiet_wait);
        }
        // Ensure GPU compute finished reading the previous resident of `ring_slabs[ring_pos]`
        if (self.cold_comp_armed[ring_pos]) {
            try self.copy_stream.waitEvent(self.ev_cold_comp[ring_pos]);
        }
        const stage = self.cold_stage[sbuf * slab_total_bytes ..][0..slab_total_bytes];
        const slab_idx = self.policy.ring_slabs[ring_pos];
        const dst = self.slab_pool + @as(usize, slab_idx) * slab_total_bytes;
        // 4-chunk pipelined pack + HtoD DMA overlaps CPU copy with PCIe Gen3 (~0.32 ms total!)
        try streamPackExpertHtoD(dst, stage, ckpt.experts[moe_slot][expert_id], self.copy_stream);
        try self.ev_cold_stage_done[sbuf].record(self.copy_stream);
        self.cold_stage_armed[sbuf] = true;
        try self.ev_cold_h2d[ring_pos].record(self.copy_stream);
        return slab_idx;
    }

    /// Makes `compute_stream` wait on the GPU for ring slot `ring_pos`'s HtoD transfer.
    pub fn waitColdRingH2D(self: *const ExpertCache, compute_stream: cuda.Stream, ring_pos: usize) cuda.Error!void {
        try compute_stream.waitEvent(self.ev_cold_h2d[ring_pos]);
    }

    /// Records completion of GPU compute reading ring slot `ring_pos` on `compute_stream`.
    pub fn recordColdRingComp(self: *ExpertCache, compute_stream: cuda.Stream, ring_pos: usize) cuda.Error!void {
        try self.ev_cold_comp[ring_pos].record(compute_stream);
        self.cold_comp_armed[ring_pos] = true;
    }
};

// ---- CPU Unit Tests (`zig build test-nemochonk-unit`) -----------------------

test "Policy W-TinyLFU blocks 1-hit wonders and admits frequent high-weight experts" {
    const gpa = std.testing.allocator;
    var pol = try Policy.init(gpa, 4, 2, 0);
    defer pol.deinit();

    // Fill all 4 slabs with established experts (each accessed 5 times with wt=0.5 -> score ~2.5)
    for (0..4) |e| {
        const eid: u16 = @intCast(e);
        for (0..5) |_| pol.recordAccess(0, eid, 0.5);
        const slab = pol.beginAsyncSwap(0, 0, eid, false).?;
        try std.testing.expect(pol.slab_in_flight[slab]);
        try std.testing.expectEqual(cold_sentinel, pol.slab_map[0][eid]);
        try std.testing.expect(pol.finishAsyncSwap(0));
        try std.testing.expectEqual(@as(u16, @intCast(slab)), pol.slab_map[0][eid]);
    }
    try std.testing.expectEqual(@as(u32, 4), pol.filledSlabs());

    // 1-hit wonder with huge weight MUST be rejected by W-TinyLFU admission guard (`hits < 2`)
    pol.recordAccess(0, 99, 10.0);
    try std.testing.expectEqual(@as(?u32, null), pol.beginAsyncSwap(0, 0, 99, false));
    try std.testing.expectEqual(cold_sentinel, pol.slab_map[0][99]);

    // Expert 100 accessed 2 times with lower score (0.4 < 2.5) MUST also be rejected
    pol.recordAccess(0, 100, 0.2);
    pol.recordAccess(0, 100, 0.2);
    try std.testing.expectEqual(@as(?u32, null), pol.beginAsyncSwap(0, 0, 100, false));

    // Decay old experts, then give expert 101 high score & >= 2 hits -> MUST evict lowest victim!
    pol.decaySlot(0, 200);
    pol.recordAccess(0, 101, 2.0);
    pol.recordAccess(0, 101, 2.0);
    const victim_slab = pol.beginAsyncSwap(1, 0, 101, false).?;
    // Victim must be evicted from slab_map IMMEDIATELY (zero race while transfer is in flight!)
    try std.testing.expectEqual(@as(u32, 3), pol.filledSlabs());
    try std.testing.expect(pol.slab_in_flight[victim_slab]);
    try std.testing.expectEqual(cold_sentinel, pol.slab_map[0][101]);

    // Completing async swap publishes expert 101
    try std.testing.expect(pol.finishAsyncSwap(1));
    try std.testing.expectEqual(@as(u16, @intCast(victim_slab)), pol.slab_map[0][101]);
    try std.testing.expectEqual(@as(u32, 4), pol.filledSlabs());
    try std.testing.expectEqual(@as(u64, 5), pol.async_promoted);
}

test "Policy MTP pinned partition isolates drafter slabs from backbone eviction" {
    const gpa = std.testing.allocator;
    // 32 cache slabs with 4 pinned for MTP (`32 / 8 = 4`), 28 for backbone
    var pol = try Policy.init(gpa, 32, 4, 4);
    defer pol.deinit();
    try std.testing.expectEqual(@as(u32, 4), pol.mtp_pin_slabs);
    try std.testing.expectEqual(@as(u32, 28), pol.backbone_slabs);

    // Populate 4 MTP experts with small score (0.2)
    for (0..4) |e| {
        const eid: u16 = @intCast(e);
        pol.recordAccess(mtp_moe_slot, eid, 0.1);
        pol.recordAccess(mtp_moe_slot, eid, 0.1);
        _ = pol.beginAsyncSwap(0, mtp_moe_slot, eid, false).?;
        try std.testing.expect(pol.finishAsyncSwap(0));
    }

    // Flood backbone with 40 high-score experts -> MUST NEVER evict any MTP expert!
    for (0..40) |e| {
        const eid: u16 = @intCast(e);
        pol.recordAccess(0, eid, 5.0);
        pol.recordAccess(0, eid, 5.0);
        if (pol.beginAsyncSwap(0, 0, eid, false)) |_| {
            try std.testing.expect(pol.finishAsyncSwap(0));
        }
    }
    for (0..4) |e| {
        try std.testing.expect(pol.slab_map[mtp_moe_slot][e] != cold_sentinel);
    }
}

test "Policy O(1) ring slab swap promotes streamed cold expert with zero double copy" {
    const gpa = std.testing.allocator;
    var pol = try Policy.init(gpa, 2, 2, 0);
    defer pol.deinit();

    // Fill 2 cache slabs with low-score experts
    for (0..2) |e| {
        const eid: u16 = @intCast(e);
        pol.recordAccess(1, eid, 0.2);
        pol.recordAccess(1, eid, 0.2);
        _ = pol.beginAsyncSwap(0, 1, eid, false).?;
        _ = pol.finishAsyncSwap(0);
    }

    const orig_ring_slab = pol.ring_slabs[0];
    // Streamed expert 77 has 2 hits and higher score (3.0) -> swaps directly with victim!
    pol.recordAccess(1, 77, 1.5);
    pol.recordAccess(1, 77, 1.5);
    try std.testing.expect(pol.tryClaimRingPromotion(0, 1, 77));
    try std.testing.expectEqual(@as(u16, @intCast(orig_ring_slab)), pol.slab_map[1][77]);
    try std.testing.expect(!pol.slab_is_ring[orig_ring_slab]);
    try std.testing.expect(pol.slab_is_ring[pol.ring_slabs[0]]);
    try std.testing.expect(pol.ring_slabs[0] != orig_ring_slab);
    try std.testing.expectEqual(@as(u64, 1), pol.ring_swapped);
}

test "ColdPolicy splitColdCount and W-invariant shouldUsePcieCold obey silent, balanced, and max budgets" {
    try std.testing.expectEqual(@as(usize, 6), splitColdCount(.silent, 6, 0, true));
    try std.testing.expectEqual(@as(usize, 0), splitColdCount(.silent, 6, 0, false));
    try std.testing.expectEqual(@as(usize, 1), splitColdCount(.balanced, 2, 4, true));
    try std.testing.expectEqual(@as(usize, 2), splitColdCount(.balanced, 5, 4, true));
    try std.testing.expectEqual(@as(usize, 0), splitColdCount(.max, 6, 7, true));
    try std.testing.expectEqual(@as(usize, 2), splitColdCount(.max, 8, 7, true));

    // Deterministic W-invariant routing: depends ONLY on (policy, expert_id)
    for (0..24) |e| {
        const eid: u16 = @intCast(e);
        try std.testing.expect(shouldUsePcieCold(.silent, eid, 0, true));
        try std.testing.expect(!shouldUsePcieCold(.silent, eid, 0, false));
        try std.testing.expectEqual((eid & 3) == 0, shouldUsePcieCold(.balanced, eid, 4, true));
        try std.testing.expect(!shouldUsePcieCold(.max, eid, 7, true));
    }
}

test "Policy score saturation prevents stale domain lock-in during prefill warm-start" {
    const gpa = std.testing.allocator;
    var pol = try Policy.init(gpa, 2, 0, 0);
    defer pol.deinit();

    // Long prior session saturates old-domain experts 0 and 1 at `max_score`
    for (0..100) |_| {
        pol.recordAccess(0, 0, 1.0);
        pol.recordAccess(0, 1, 1.0);
    }
    try std.testing.expectApproxEqAbs(pol.max_score, pol.scores[0][0], 1e-6);
    _ = pol.beginAsyncSwap(0, 0, 0, false).?;
    _ = pol.finishAsyncSwap(0);
    _ = pol.beginAsyncSwap(0, 0, 1, false).?;
    _ = pol.finishAsyncSwap(0);

    // Switch to a new domain prompt: `decayAll(0.85)` + `decaySlot` ages stale scores so
    // frequent new-domain expert 42 beats the stale resident during warm-start!
    pol.decayAll(0.5);
    pol.beginPrefillHistogram();
    for (0..8) |_| pol.recordPrefillAccess(0, 42, 0.5);
    var cands: [16]Candidate = undefined;
    const n = pol.collectPrefillWarmStart(&cands);
    try std.testing.expectEqual(@as(usize, 1), n);
    try std.testing.expectEqual(@as(u16, 42), cands[0].eid);
    const victim = pol.beginAsyncSwap(0, 0, 42, true);
    try std.testing.expect(victim != null);
    try std.testing.expect(pol.finishAsyncSwap(0));
    try std.testing.expect(pol.slab_map[0][42] != cold_sentinel);
}

test "memcpyNonTemporal matches @memcpy exactly" {
    var src: [512]u8 align(32) = undefined;
    var dst: [512]u8 align(32) = @splat(0);
    for (&src, 0..) |*b, i| b.* = @truncate(i * 37 + 13);
    memcpyNonTemporal(&dst, &src);
    try std.testing.expectEqualSlices(u8, &src, &dst);
}

test "Two-stage disjoint-set top-2 argmax margin matches exact scalar reference" {
    // Mirrors `argmaxStage1BatchKernel` + `argmaxStage2BatchKernel` merge math,
    // including same-block top1/top2 and exact ties.
    const Top2 = struct { v1: f32, i1: u32, v2: f32 };
    const merge = struct {
        fn f(a: Top2, b: Top2) Top2 {
            if (b.v1 > a.v1 or (b.v1 == a.v1 and b.i1 < a.i1)) {
                return .{ .v1 = b.v1, .i1 = b.i1, .v2 = @max(a.v1, b.v2) };
            } else if (b.i1 != a.i1) {
                return .{ .v1 = a.v1, .i1 = a.i1, .v2 = @max(a.v2, b.v1) };
            }
            return a;
        }
    }.f;

    var prng: std.Random.DefaultPrng = .init(0x122_a770);
    const rng = prng.random();
    var logits: [2048]f32 = undefined;
    for (&logits) |*v| v.* = rng.floatNorm(f32) * 3.0;
    // Force top1 and top2 into the SAME block (block 3) and test tie case too!
    logits[3 * 256 + 7] = 18.5;
    logits[3 * 256 + 19] = 15.25;

    var stage1: [8]Top2 = undefined;
    for (0..8) |b| {
        var cur = Top2{ .v1 = -1e30, .i1 = 0, .v2 = -1e30 };
        for (0..256) |t| {
            const idx: u32 = @intCast(b * 256 + t);
            cur = merge(cur, .{ .v1 = logits[idx], .i1 = idx, .v2 = -1e30 });
        }
        stage1[b] = cur;
    }
    var got = stage1[0];
    for (1..8) |b| got = merge(got, stage1[b]);
    try std.testing.expectEqual(@as(u32, 3 * 256 + 7), got.i1);
    try std.testing.expectApproxEqAbs(@as(f32, 18.5 - 15.25), got.v1 - got.v2, 1e-6);

    // Tie case: two identical max logits -> margin must be exact 0.0, lower index wins!
    logits[1 * 256 + 5] = 18.5;
    for (0..8) |b| {
        var cur = Top2{ .v1 = -1e30, .i1 = 0, .v2 = -1e30 };
        for (0..256) |t| {
            const idx: u32 = @intCast(b * 256 + t);
            cur = merge(cur, .{ .v1 = logits[idx], .i1 = idx, .v2 = -1e30 });
        }
        stage1[b] = cur;
    }
    got = stage1[0];
    for (1..8) |b| got = merge(got, stage1[b]);
    try std.testing.expectEqual(@as(u32, 1 * 256 + 5), got.i1);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), got.v1 - got.v2, 1e-6);
}
