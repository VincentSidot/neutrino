//! Generic, comptime-parameterized Hybrid GPU/CPU MoE Expert Cache (`#125`).
//!
//! Unifies Qwen4's `ElasticExpertPool` (`src/serve/elastic_moe.zig`) and
//! NemoChonk's `ExpertCache` (`src/nemochonk/expert_cache.zig`) behind a single
//! model-agnostic `HybridMoECache(ExpertLayout)` core so every MoE architecture
//! (`MXFP4`, `IQ4_XS`, `Q4_K`, `NVFP4`, `FP8`) shares:
//! - Parameterized slab geometry & residency tables (`Policy` for uniform
//!   single-expert slabs, `SlabSlotTable` for grouped multi-expert slabs).
//! - W-TinyLFU decaying router-weight scoring with saturating counters,
//!   `hits >= min_admission_hits` admission guard, priority layer pinning
//!   (protected floor), and prefill frequency warm-start.
//! - Zero-stall async PCIe swap engines:
//!   - `GpuSwapEngine`: `.non_blocking` `copy_stream`, write-combined pinned
//!     staging (`vmovntdq`), non-blocking `cuEventQuery` commit, race-free
//!     immediate victim demotion, and O(1) zero-double-copy ephemeral ring swaps.
//!   - `QuarantineSwapQueue`: `.non_blocking` `copy_stream` + 1-step quarantine
//!     async HtoD promotion ring for zero-copy host-mirrored slab pools.
//! - Configurable `ColdPolicy` (`.silent` / `.balanced` / `.max`) worker &
//!   W-invariant PCIe/CPU cold routing helpers.
//! - Dynamic `VramArbiter` `resizeHotSlabs()` shrink/grow support.

const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const swap = @import("hybrid_moe_swap.zig");

const Allocator = std.mem.Allocator;

const has_avx2 = builtin.mode != .debug and builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

/// Quantization format of packed routed MoE expert weights stored in GPU slabs.
pub const ExpertQuant = enum {
    /// Native OCP 4-bit microscaling format (e.g. NemoChonk-Nano-95B).
    mxfp4,
    /// GGUF 4-bit importance-quantized format (e.g. Qwen4 gate/up experts).
    iq4_xs,
    /// GGUF 4-bit K-quant format (e.g. Qwen4 down experts).
    q4_k,
    /// NVIDIA FP4 block-scaled format (e.g. Inkling 2 Mini).
    nvfp4,
    /// 8-bit floating-point expert weights.
    fp8,
    /// Ampere-native 2.0625 bpw Gauss8D-i8-63 8D vector-quantized experts (`g8i8`).
    g8i8,
};

/// Comptime geometry and cache policy descriptor for `HybridMoECache`.
pub const ExpertLayout = struct {
    /// Quantization format of routed expert payloads.
    quant: ExpertQuant = .mxfp4,
    /// Total number of MoE layer slots (e.g. `29` for NemoChonk, `40` for Qwen4).
    num_slots: usize,
    /// Routed experts per MoE layer slot (e.g. `512` for NemoChonk, `256` for Qwen4).
    num_experts: usize,
    /// Packed byte size of one complete routed expert.
    expert_bytes: usize,
    /// Experts grouped into one individually allocated VRAM slab (`1` for uniform slabs, `64` for grouped elastic slabs).
    slab_experts: usize = 1,
    /// Optional priority layer slot (e.g. native MTP drafter) protected by a pinned floor.
    priority_slot: ?u8 = null,
    /// Maximum ephemeral GPU ring slabs reserved for PCIe DMA cold-expert streaming (`0` disables ring).
    max_ring_slabs: u32 = 0,
    /// Number of write-combined pinned host staging buffers for cold streaming (`0` disables).
    num_cold_stage_bufs: usize = 0,
    /// Number of concurrent async promotion staging/inflight slots.
    num_promote_bufs: usize = 2,
    /// Bounded FIFO queue capacity for pending async promotion candidates.
    max_async_queue: usize = 512,
    /// Bounded priority queue capacity for `priority_slot` promotion candidates.
    max_priority_queue: usize = 64,
    /// Minimum access hits required before evicting a resident expert from a full cache.
    min_admission_hits: u16 = 2,
    /// Default per-token exponential decay factor applied to W-TinyLFU scores.
    decay_per_token: f32 = 0.995,
    /// Saturating score ceiling preventing long prior sessions from locking out domain shifts.
    max_score: f32 = 4.0,
    /// Candidate score must exceed `victim_score * admission_ratio` to replace a resident victim.
    admission_ratio: f32 = 1.05,
};

/// Sentinel value in `slab_map` marking a non-resident (cold) expert.
pub const cold_sentinel: u16 = 0xffff;

/// Sentinel slot ID indicating an expert resides only in host memory (`SlabSlotTable`).
pub const invalid_slot: u32 = 0xFFFF_FFFF;

/// Configurable CPU/GPU cold-expert execution policy (`#122`, `#125`).
pub const ColdPolicy = enum {
    /// 0 CPU worker threads; 100% of cold experts execute via PCIe DMA / Zero-Copy on GPU.
    /// Quiet desktop (< 15% of 1 CPU core), zero AVX2 fan noise.
    silent,
    /// 3-4 CPU worker threads with fast futex parking (no aggressive spin-wait) +
    /// hybrid PCIe DMA split (25% of cold experts streamed to GPU, 75% on CPU).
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

/// Resolves whether CPU cold-expert workers should spin-wait between layers.
pub fn resolveSpinWait(policy: ColdPolicy, override: ?bool) bool {
    if (override) |v| return v;
    return policy == .max;
}

/// Deterministic W-invariant routing predicate: decides whether a cold expert
/// `expert_id` should stream over PCIe DMA -> GPU ephemeral ring (`true`) or run
/// on the CPU AVX2 pool (`false`).
///
/// Depending ONLY on `(policy, expert_id)` — never on verify batch width `W` or
/// per-layer `n_cold` — guarantees 100% bit-exact lossless speculative parity
/// across `W in {1, 2, 3, 4}` in every mode.
pub fn shouldUsePcieCold(policy: ColdPolicy, expert_id: u16, cpu_workers: usize, has_ring: bool) bool {
    if (!has_ring) return false;
    if (cpu_workers == 0 or policy == .silent) return true;
    return switch (policy) {
        .silent => true,
        // Balanced (3-4 CPU workers): 25% of cold experts stream over PCIe DMA inside
        // the GPU overlap window, 75% run on 3-4 low-spin CPU workers.
        .balanced => (expert_id & 3) == 0,
        // Max (6-8 CPU workers): 7-8 AVX2 threads saturate dual-channel DDR4;
        // routing 100% of cold experts to CPU avoids 2x DDR4 staging traffic.
        .max => false,
    };
}

/// Decides how many of `n_cold` unique cold experts in a layer should stream via
/// PCIe DMA -> GPU (`0..n_cold`), leaving `n_cold - result` for the CPU pool.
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
/// eliminates Read-For-Ownership DDR4 traffic and preserves L3 cache for CPU cold workers.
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

/// Decoded `(slab, sub)` coordinates for a grouped multi-expert VRAM slab.
pub const SlotId = struct {
    slab: u16,
    sub: u16,
};

/// Completed async promotion returned by `QuarantineSwapQueue.pollCompleted` / `drain`.
pub const CompletedSwap = struct {
    expert_key: u32,
    slot_id: u32,
};

/// Outcome of `Policy.resizeHotSlabs` / `GpuSwapEngine.resizeHotSlabs`.
pub const ResizeResult = struct {
    old_cache_slabs: u32,
    new_cache_slabs: u32,
    old_ring_slabs: u32,
    new_ring_slabs: u32,
    evicted: u32,
    relocated: u32,
    kept: u32,
};

/// Comptime-parameterized Hybrid GPU/CPU MoE Expert Cache (`#125`).
///
/// Instantiates a model-specialized cache core for any `ExpertLayout`:
/// - `Policy`: pure-CPU W-TinyLFU + priority pinning + prefill warm-start +
///   async swap state machine + `resizeHotSlabs()` (100% GPU-free unit-testable).
/// - `SlabSlotTable`: pure-CPU grouped multi-expert slab residency table +
///   `shrinkTo` / `appendGrownSlabSlots` (used by `ElasticExpertPool`).
/// - `QuarantineSwapQueue`: `.non_blocking` `copy_stream` + 1-step quarantine
///   async HtoD promotion ring (used by `ElasticExpertPool`).
/// - `GpuSwapEngine`: unified GPU `slab_pool` + `.non_blocking` `copy_stream` +
///   write-combined pinned staging + ephemeral PCIe cold ring + `resizeHotSlabs`.
/// - `Self`: all-in-one handle combining `policy: Policy` + `gpu: GpuSwapEngine`.
pub fn HybridMoECache(comptime layout_cfg: ExpertLayout) type {
    comptime {
        std.debug.assert(layout_cfg.num_slots > 0 and layout_cfg.num_slots <= 255);
        std.debug.assert(layout_cfg.num_experts > 0 and layout_cfg.num_experts < cold_sentinel);
        std.debug.assert(layout_cfg.expert_bytes > 0);
        std.debug.assert(layout_cfg.slab_experts > 0);
        std.debug.assert((layout_cfg.num_slots * layout_cfg.num_experts) % layout_cfg.slab_experts == 0);
        std.debug.assert(layout_cfg.num_promote_bufs > 0);
        std.debug.assert(layout_cfg.max_async_queue > 0);
        std.debug.assert(layout_cfg.max_priority_queue > 0);
    }

    return struct {
        const Self = @This();

        /// Comptime layout descriptor for this specialization.
        pub const layout: ExpertLayout = layout_cfg;
        /// Quantization format of packed routed expert weights.
        pub const quant: ExpertQuant = layout_cfg.quant;
        /// Total MoE layer slots (backbone + optional priority slot).
        pub const num_slots: usize = layout_cfg.num_slots;
        /// Routed experts per MoE layer slot.
        pub const num_experts: usize = layout_cfg.num_experts;
        /// Total routed experts across all slots (`num_slots * num_experts`).
        pub const total_experts: usize = num_slots * num_experts;
        /// Packed byte size of one complete routed expert.
        pub const expert_bytes: usize = layout_cfg.expert_bytes;
        /// Experts grouped into one VRAM slab (`1` for uniform slabs, `64` for grouped slabs).
        pub const slab_experts: usize = layout_cfg.slab_experts;
        /// Byte size of one VRAM slab (`slab_experts * expert_bytes`).
        pub const slab_bytes: usize = slab_experts * expert_bytes;
        /// Maximum VRAM slabs required for 100% residency.
        pub const max_slabs: usize = total_experts / slab_experts;
        /// Optional priority layer slot protected by a pinned floor.
        pub const priority_slot: ?u8 = layout_cfg.priority_slot;
        /// Maximum ephemeral GPU ring slabs for PCIe cold-expert streaming.
        pub const max_ring_slabs: u32 = layout_cfg.max_ring_slabs;
        /// Number of write-combined pinned staging buffers for cold streaming.
        pub const num_cold_stage_bufs: usize = layout_cfg.num_cold_stage_bufs;
        /// Number of concurrent async promotion staging/inflight slots.
        pub const num_promote_bufs: usize = layout_cfg.num_promote_bufs;
        /// Bounded FIFO queue capacity for pending async promotion candidates.
        pub const max_async_queue: usize = layout_cfg.max_async_queue;
        /// Bounded priority queue capacity for `priority_slot` candidates.
        pub const max_priority_queue: usize = layout_cfg.max_priority_queue;

        /// Returns true if `moe_slot` matches the layout's configured `priority_slot`.
        pub inline fn isPrioritySlot(moe_slot: u8) bool {
            if (comptime priority_slot) |ps| {
                return moe_slot == ps;
            }
            return false;
        }

        /// Encodes `(slab, sub)` into a packed slot ID (`slab * slab_experts + sub`).
        pub inline fn encodeSlot(slab: usize, sub: usize) u32 {
            return @intCast(slab * slab_experts + sub);
        }

        /// Decodes a packed slot ID back into `(slab, sub)` coordinates.
        pub inline fn decodeSlot(packed_id: u32) SlotId {
            return .{
                .slab = @intCast(packed_id / slab_experts),
                .sub = @intCast(packed_id % slab_experts),
            };
        }

        /// Converts a VRAM budget in MiB into a clamped slab count (`0..max_slabs`).
        pub fn slabsForMib(mib: u64) u32 {
            const target_bytes: u64 = mib << 20;
            const n = target_bytes / slab_bytes;
            return @intCast(@min(n, @as(u64, max_slabs)));
        }

        /// Pure-host W-TinyLFU decaying router-weight cache policy, priority layer
        /// pinning, prefill warm-start ranking, async swap state machine, and
        /// `resizeHotSlabs()` (zero CUDA dependencies -> 100% CPU unit-testable).
        pub const Policy = struct {
            gpa: Allocator,
            num_cache_slabs: u32,
            num_ring: u32,
            total_slabs: u32,
            priority_pin_slabs: u32,
            regular_slabs: u32,
            filled_regular: u32 = 0,
            filled_priority: u32 = 0,
            decay_per_token: f32 = layout_cfg.decay_per_token,
            max_score: f32 = layout_cfg.max_score,
            admission_ratio: f32 = layout_cfg.admission_ratio,

            slab_map: *[num_slots][num_experts]u16,
            scores: *[num_slots][num_experts]f32,
            hits: *[num_slots][num_experts]u16,
            prefill_scores: *[num_slots][num_experts]f32,
            in_async_queue: *[num_slots][num_experts]bool,

            slab_owners: []SlabOwner,
            slab_in_flight: []bool,
            slab_is_priority: []bool,
            slab_is_ring: []bool,
            ring_slabs: [max_ring_slabs]u32 = if (max_ring_slabs > 0) @splat(0) else .{},

            pending: [num_promote_bufs]PromoteSlot = @splat(.{}),

            priority_queue: [max_priority_queue]Candidate = undefined,
            priority_q_head: usize = 0,
            priority_q_len: usize = 0,

            async_queue: [max_async_queue]Candidate = undefined,
            async_q_head: usize = 0,
            async_q_len: usize = 0,

            // Cumulative telemetry
            async_promoted: u64 = 0,
            ring_swapped: u64 = 0,
            admissions_rejected: u64 = 0,

            fn computePriorityPin(num_cache_slabs: u32, want_priority_pin: u32) u32 {
                if (comptime priority_slot == null) return 0;
                if (num_cache_slabs >= 32 and want_priority_pin > 0) {
                    return @min(want_priority_pin, @min(@as(u32, num_experts), num_cache_slabs / 8));
                }
                return 0;
            }

            /// Initializes the pure-host W-TinyLFU cache policy and slab partition tables.
            pub fn init(gpa: Allocator, num_cache_slabs: u32, num_ring: u32, want_priority_pin: u32) Allocator.Error!Policy {
                const clamped_ring: u32 = @min(num_ring, max_ring_slabs);
                const total_slabs: u32 = num_cache_slabs + clamped_ring;
                const pri_pin = computePriorityPin(num_cache_slabs, want_priority_pin);
                const regular_slabs = num_cache_slabs - pri_pin;

                const slab_map = try gpa.create([num_slots][num_experts]u16);
                errdefer gpa.destroy(slab_map);
                for (slab_map) |*row| @memset(row, cold_sentinel);

                const scores = try gpa.create([num_slots][num_experts]f32);
                errdefer gpa.destroy(scores);
                for (scores) |*row| @memset(row, 0.0);

                const hits = try gpa.create([num_slots][num_experts]u16);
                errdefer gpa.destroy(hits);
                for (hits) |*row| @memset(row, 0);

                const prefill_scores = try gpa.create([num_slots][num_experts]f32);
                errdefer gpa.destroy(prefill_scores);
                for (prefill_scores) |*row| @memset(row, 0.0);

                const in_async_queue = try gpa.create([num_slots][num_experts]bool);
                errdefer gpa.destroy(in_async_queue);
                for (in_async_queue) |*row| @memset(row, false);

                const slab_owners = try gpa.alloc(SlabOwner, total_slabs);
                errdefer gpa.free(slab_owners);
                @memset(slab_owners, .{});

                const slab_in_flight = try gpa.alloc(bool, total_slabs);
                errdefer gpa.free(slab_in_flight);
                @memset(slab_in_flight, false);

                const slab_is_priority = try gpa.alloc(bool, total_slabs);
                errdefer gpa.free(slab_is_priority);
                @memset(slab_is_priority, false);

                const slab_is_ring = try gpa.alloc(bool, total_slabs);
                errdefer gpa.free(slab_is_ring);
                @memset(slab_is_ring, false);

                var ring_slabs: [max_ring_slabs]u32 = if (comptime max_ring_slabs > 0) @splat(0) else .{};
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
                    .priority_pin_slabs = pri_pin,
                    .regular_slabs = regular_slabs,
                    .slab_map = slab_map,
                    .scores = scores,
                    .hits = hits,
                    .prefill_scores = prefill_scores,
                    .in_async_queue = in_async_queue,
                    .slab_owners = slab_owners,
                    .slab_in_flight = slab_in_flight,
                    .slab_is_priority = slab_is_priority,
                    .slab_is_ring = slab_is_ring,
                    .ring_slabs = ring_slabs,
                };
            }

            /// Releases all host policy tables.
            pub fn deinit(self: *Policy) void {
                self.gpa.free(self.slab_is_ring);
                self.gpa.free(self.slab_is_priority);
                self.gpa.free(self.slab_in_flight);
                self.gpa.free(self.slab_owners);
                self.gpa.destroy(self.in_async_queue);
                self.gpa.destroy(self.prefill_scores);
                self.gpa.destroy(self.hits);
                self.gpa.destroy(self.scores);
                self.gpa.destroy(self.slab_map);
            }

            /// Total occupied cache slabs (regular + pinned priority).
            pub fn filledSlabs(self: *const Policy) u32 {
                return self.filled_regular + self.filled_priority;
            }

            /// Remaining empty (non-in-flight) cache slabs across all partitions.
            pub fn freeSlabs(self: *const Policy) u32 {
                var in_flight: u32 = 0;
                for (self.pending) |p| {
                    if (p.active) in_flight += 1;
                }
                return self.num_cache_slabs -| (self.filledSlabs() + in_flight);
            }

            /// Remaining empty slabs available for regular (backbone) MoE layers.
            /// Empty slabs are never left idle before the priority layer runs; once
            /// active, `force_pri_floor` reclaims up to `priority_pin_slabs` from the
            /// coldest regular tail.
            pub fn freeRegularSlabs(self: *const Policy) u32 {
                return self.freeSlabs();
            }

            /// Applies exponential score decay across ALL slots (e.g., on `resetState` /
            /// new prompt so universally hot experts persist while domain-specific experts
            /// yield cleanly on domain switches).
            pub fn decayAll(self: *Policy, factor: f32) void {
                const vf: @Vector(8, f32) = @splat(factor);
                for (self.scores) |*row| {
                    var i: usize = 0;
                    while (i + 8 <= num_experts) : (i += 8) {
                        const v: @Vector(8, f32) = row[i..][0..8].*;
                        row[i..][0..8].* = v * vf;
                    }
                    while (i < num_experts) : (i += 1) {
                        row[i] *= factor;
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
                while (i + 8 <= num_experts) : (i += 8) {
                    const v: @Vector(8, f32) = row[i..][0..8].*;
                    row[i..][0..8].* = v * vf;
                }
                while (i < num_experts) : (i += 1) {
                    row[i] *= factor;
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
            /// `priority_slot` candidates go into a dedicated priority queue so pinned-layer
            /// promotion is never starved by regular-layer misses.
            pub fn enqueueCandidate(self: *Policy, moe_slot: u8, expert_id: u16) void {
                if (self.num_cache_slabs == 0) return;
                if (self.slab_map[moe_slot][expert_id] != cold_sentinel) return;
                if (self.isPending(moe_slot, expert_id)) return;
                if (self.in_async_queue[moe_slot][expert_id]) return;

                if (isPrioritySlot(moe_slot) and self.priority_pin_slabs > 0) {
                    if (self.priority_q_len >= self.priority_queue.len) return;
                    const tail = (self.priority_q_head + self.priority_q_len) % self.priority_queue.len;
                    self.priority_queue[tail] = .{
                        .slot = moe_slot,
                        .eid = expert_id,
                        .score = self.scores[moe_slot][expert_id],
                    };
                    self.priority_q_len += 1;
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

            /// Returns true if either the priority queue or regular async queue has candidates.
            pub fn hasQueuedCandidates(self: *const Policy) bool {
                return self.priority_q_len > 0 or self.async_q_len > 0;
            }

            /// Pops the next candidate (priority queue first, then regular queue), or `null` if empty.
            pub fn popCandidate(self: *Policy) ?Candidate {
                if (self.priority_q_len > 0) {
                    const item = self.priority_queue[self.priority_q_head];
                    self.priority_q_head = (self.priority_q_head + 1) % self.priority_queue.len;
                    self.priority_q_len -= 1;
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
            /// `priority_pin_slabs` acts as a protected FLOOR (regular layers can never evict a
            /// priority slab while `filled_priority <= priority_pin_slabs`), NOT a ceiling — so
            /// the priority layer can expand into free/cold regular slabs.
            pub fn selectTargetSlab(self: *Policy, moe_slot: u8, expert_id: u16, allow_single_hit: bool) ?u32 {
                if (self.num_cache_slabs == 0) return null;
                const is_pri_cand = isPrioritySlot(moe_slot);
                const cand_score = self.scores[moe_slot][expert_id];
                const cand_hits = self.hits[moe_slot][expert_id];

                // 1. Always use any empty (free) non-ring, non-in-flight slab first so 0 MiB of
                // VRAM sits idle before the priority layer runs.
                if (self.freeSlabs() > 0) {
                    for (0..self.total_slabs) |i| {
                        if (self.slab_is_ring[i] or self.slab_in_flight[i]) continue;
                        if (!self.slab_owners[i].valid) return @intCast(i);
                    }
                }

                // 2. Cache full: enforce W-TinyLFU admission guard (`hits >= min_admission_hits`).
                // Allow priority slot to fill up to its protected `priority_pin_slabs` floor
                // by evicting cold regular slabs.
                const force_pri_floor = is_pri_cand and (self.filled_priority < self.priority_pin_slabs);
                if (!allow_single_hit and !force_pri_floor and cand_hits < layout_cfg.min_admission_hits) {
                    self.admissions_rejected += 1;
                    return null;
                }

                // Regular slots cannot evict priority slabs when `filled_priority <= priority_pin_slabs`.
                const protect_pri = (!is_pri_cand) and (self.filled_priority <= self.priority_pin_slabs);
                var best_idx: ?u32 = null;
                var best_score: f32 = std.math.inf(f32);
                for (0..self.total_slabs) |i| {
                    if (self.slab_is_ring[i] or self.slab_in_flight[i]) continue;
                    const owner = self.slab_owners[i];
                    if (!owner.valid) return @intCast(i);
                    const owner_is_pri = isPrioritySlot(owner.moe_slot);
                    if (protect_pri and owner_is_pri) continue;
                    if (force_pri_floor and owner_is_pri) continue;
                    const sc = self.scores[owner.moe_slot][owner.expert_id];
                    if (sc < best_score) {
                        best_score = sc;
                        best_idx = @intCast(i);
                    }
                }
                const victim = best_idx orelse return null;
                if (!force_pri_floor and cand_score <= best_score * self.admission_ratio) {
                    self.admissions_rejected += 1;
                    return null;
                }
                return victim;
            }

            /// Begins an async promotion on staging buffer `buf_i`:
            /// immediately clears the evicted victim from `slab_map` and marks the target slab
            /// `in_flight` so concurrent decode falls back cleanly to the cold path (0 data race).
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
                    if (isPrioritySlot(old.moe_slot)) {
                        self.filled_priority -|= 1;
                    } else {
                        self.filled_regular -|= 1;
                    }
                }
                self.slab_is_priority[slab_idx] = isPrioritySlot(moe_slot);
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
                if (self.slab_is_priority[p.slab_idx]) {
                    self.filled_priority += 1;
                } else {
                    self.filled_regular += 1;
                }
                self.pending[buf_i].active = false;
                self.async_promoted += 1;
                return true;
            }

            /// O(1) zero-double-copy slab swap: if cold expert `(moe_slot, expert_id)` was
            /// just streamed over PCIe into `ring_slabs[ring_pos]` and passes W-TinyLFU
            /// admission, swaps `ring_slabs[ring_pos]` with the chosen cache slab so the
            /// expert becomes resident immediately with zero extra PCIe bytes copied.
            pub fn tryClaimRingPromotion(self: *Policy, ring_pos: usize, moe_slot: u8, expert_id: u16) bool {
                if (comptime max_ring_slabs == 0) return false;
                if (self.num_cache_slabs == 0 or ring_pos >= self.num_ring) return false;
                if (self.slab_map[moe_slot][expert_id] != cold_sentinel) return false;
                if (self.isPending(moe_slot, expert_id)) return false;

                const old_cache_slab = self.selectTargetSlab(moe_slot, expert_id, false) orelse return false;
                const new_cache_slab = self.ring_slabs[ring_pos];
                const new_is_pri = isPrioritySlot(moe_slot);

                // Evict old owner from `old_cache_slab` (if any).
                const old = self.slab_owners[old_cache_slab];
                if (old.valid) {
                    self.slab_map[old.moe_slot][old.expert_id] = cold_sentinel;
                    self.slab_owners[old_cache_slab].valid = false;
                    if (isPrioritySlot(old.moe_slot)) {
                        self.filled_priority -|= 1;
                    } else {
                        self.filled_regular -|= 1;
                    }
                }
                if (new_is_pri) self.filled_priority += 1 else self.filled_regular += 1;

                // Swap roles: `new_cache_slab` joins cache; `old_cache_slab` becomes the ring slab.
                self.slab_is_ring[new_cache_slab] = false;
                self.slab_is_priority[new_cache_slab] = new_is_pri;
                self.slab_owners[new_cache_slab] = .{
                    .moe_slot = moe_slot,
                    .expert_id = expert_id,
                    .valid = true,
                };
                self.slab_map[moe_slot][expert_id] = @intCast(new_cache_slab);

                self.slab_is_ring[old_cache_slab] = true;
                self.slab_is_priority[old_cache_slab] = false;
                self.ring_slabs[ring_pos] = old_cache_slab;
                self.ring_swapped += 1;
                return true;
            }

            /// Collects and sorts (descending by `prefill_scores`) all cold experts touched
            /// during the current prefill histogram into `out_buf`. Priority-slot experts
            /// sort ahead of regular-slot experts so pinned partitions warm immediately.
            pub fn collectPrefillWarmStart(self: *const Policy, out_buf: []Candidate) usize {
                var n: usize = 0;
                for (0..num_slots) |s| {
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
                std.mem.sortUnstable(Candidate, out_buf[0..n], {}, struct {
                    fn gt(_: void, a: Candidate, b: Candidate) bool {
                        const a_pri = isPrioritySlot(a.slot);
                        const b_pri = isPrioritySlot(b.slot);
                        if (a_pri != b_pri) return a_pri;
                        return a.score > b.score;
                    }
                }.gt);
                return n;
            }

            /// Marks all resident experts cold while preserving learned W-TinyLFU
            /// `scores` and `hits` (used after reallocating a contiguous GPU `slab_pool`).
            pub fn clearResidents(self: *Policy) void {
                for (&self.pending) |*p| p.active = false;
                for (self.slab_map) |*row| @memset(row, cold_sentinel);
                @memset(self.slab_owners, .{});
                @memset(self.slab_in_flight, false);
                @memset(self.slab_is_priority, false);
                self.filled_regular = 0;
                self.filled_priority = 0;
                self.priority_q_head = 0;
                self.priority_q_len = 0;
                self.async_q_head = 0;
                self.async_q_len = 0;
                for (self.in_async_queue) |*row| @memset(row, false);
            }

            /// Dynamically shrinks or grows the hot slab table (`VramArbiter` hook).
            ///
            /// - Preserves all learned W-TinyLFU `scores` and `hits`.
            /// - On shrink below current occupancy, evicts the lowest-score victims first
            ///   while honoring the new `priority_pin_slabs` floor.
            /// - Preserves existing slab indices `< new_cache_slabs` in place and relocates
            ///   only hot survivors living at `>= new_cache_slabs` (e.g. former ring-swapped
            ///   slabs) into free slots `< new_cache_slabs`.
            /// - Strongly OOM-safe: on allocation failure, leaves `self` completely intact.
            pub fn resizeHotSlabs(
                self: *Policy,
                new_cache_slabs: u32,
                new_ring: u32,
                want_priority_pin: u32,
            ) Allocator.Error!ResizeResult {
                const old_cache_slabs = self.num_cache_slabs;
                const old_ring_slabs = self.num_ring;
                const clamped_ring: u32 = @min(new_ring, max_ring_slabs);
                const new_total_slabs: u32 = new_cache_slabs + clamped_ring;
                const new_pri_pin = computePriorityPin(new_cache_slabs, want_priority_pin);
                const new_regular_slabs = new_cache_slabs - new_pri_pin;

                // Allocate all new metadata slices before mutating any state (OOM-safe).
                const new_owners = try self.gpa.alloc(SlabOwner, new_total_slabs);
                errdefer self.gpa.free(new_owners);
                @memset(new_owners, .{});

                const new_in_flight = try self.gpa.alloc(bool, new_total_slabs);
                errdefer self.gpa.free(new_in_flight);
                @memset(new_in_flight, false);

                const new_is_priority = try self.gpa.alloc(bool, new_total_slabs);
                errdefer self.gpa.free(new_is_priority);
                @memset(new_is_priority, false);

                const new_is_ring = try self.gpa.alloc(bool, new_total_slabs);
                errdefer self.gpa.free(new_is_ring);
                @memset(new_is_ring, false);

                const Resident = struct {
                    old_slab: u32,
                    slot: u8,
                    eid: u16,
                    score: f32,
                    is_pri: bool,
                    keep: bool = false,
                };
                const max_res: usize = self.filledSlabs();
                const residents = try self.gpa.alloc(Resident, max_res);
                defer self.gpa.free(residents);

                var n_res: usize = 0;
                for (0..self.total_slabs) |i| {
                    if (self.slab_is_ring[i]) continue;
                    const owner = self.slab_owners[i];
                    if (!owner.valid) continue;
                    if (n_res < residents.len) {
                        residents[n_res] = .{
                            .old_slab = @intCast(i),
                            .slot = owner.moe_slot,
                            .eid = owner.expert_id,
                            .score = self.scores[owner.moe_slot][owner.expert_id],
                            .is_pri = isPrioritySlot(owner.moe_slot),
                        };
                        n_res += 1;
                    }
                }
                const live = residents[0..n_res];

                // Cancel any lingering pending async swaps cleanly (caller drains GPU first).
                for (&self.pending) |*p| {
                    p.active = false;
                }

                // Select survivors: when shrinking below occupancy, protect up to `new_pri_pin`
                // highest-score priority-slot experts first, then fill remaining capacity by score.
                var evicted: u32 = 0;
                var kept: u32 = 0;
                if (live.len <= new_cache_slabs) {
                    for (live) |*r| r.keep = true;
                    kept = @intCast(live.len);
                } else if (new_cache_slabs > 0) {
                    std.mem.sortUnstable(Resident, live, {}, struct {
                        fn gt(_: void, a: Resident, b: Resident) bool {
                            if (a.score != b.score) return a.score > b.score;
                            return a.old_slab < b.old_slab;
                        }
                    }.gt);
                    var pri_kept: u32 = 0;
                    for (live) |*r| {
                        if (r.is_pri and pri_kept < new_pri_pin and kept < new_cache_slabs) {
                            r.keep = true;
                            pri_kept += 1;
                            kept += 1;
                        }
                    }
                    for (live) |*r| {
                        if (!r.keep and kept < new_cache_slabs) {
                            r.keep = true;
                            kept += 1;
                        }
                    }
                    evicted = @as(u32, @intCast(live.len)) - kept;
                } else {
                    evicted = @intCast(live.len);
                }

                // Clear evicted experts from `slab_map`.
                for (live) |r| {
                    if (!r.keep) {
                        self.slab_map[r.slot][r.eid] = cold_sentinel;
                    }
                }

                // Pass 1: preserve survivors whose `old_slab < new_cache_slabs` in place.
                var new_filled_reg: u32 = 0;
                var new_filled_pri: u32 = 0;
                for (live) |r| {
                    if (!r.keep) continue;
                    if (r.old_slab < new_cache_slabs and !new_owners[r.old_slab].valid) {
                        new_owners[r.old_slab] = .{
                            .moe_slot = r.slot,
                            .expert_id = r.eid,
                            .valid = true,
                        };
                        new_is_priority[r.old_slab] = r.is_pri;
                        self.slab_map[r.slot][r.eid] = @intCast(r.old_slab);
                        if (r.is_pri) new_filled_pri += 1 else new_filled_reg += 1;
                    }
                }

                // Pass 2: relocate survivors that lived at `>= new_cache_slabs` into free slots.
                var relocated: u32 = 0;
                var cursor: u32 = 0;
                for (live) |r| {
                    if (!r.keep) continue;
                    if (r.old_slab < new_cache_slabs and new_owners[r.old_slab].valid and
                        new_owners[r.old_slab].moe_slot == r.slot and
                        new_owners[r.old_slab].expert_id == r.eid)
                    {
                        continue;
                    }
                    while (cursor < new_cache_slabs and new_owners[cursor].valid) : (cursor += 1) {}
                    std.debug.assert(cursor < new_cache_slabs);
                    new_owners[cursor] = .{
                        .moe_slot = r.slot,
                        .expert_id = r.eid,
                        .valid = true,
                    };
                    new_is_priority[cursor] = r.is_pri;
                    self.slab_map[r.slot][r.eid] = @intCast(cursor);
                    if (r.is_pri) new_filled_pri += 1 else new_filled_reg += 1;
                    relocated += 1;
                    cursor += 1;
                }

                // Install ring slabs at `[new_cache_slabs .. new_total_slabs)`.
                var new_ring_slabs: [max_ring_slabs]u32 = if (comptime max_ring_slabs > 0) @splat(0) else .{};
                for (0..clamped_ring) |r| {
                    const idx: u32 = new_cache_slabs + @as(u32, @intCast(r));
                    new_ring_slabs[r] = idx;
                    new_is_ring[idx] = true;
                }

                // Commit atomically by swapping slices and freeing old buffers.
                self.gpa.free(self.slab_is_ring);
                self.gpa.free(self.slab_is_priority);
                self.gpa.free(self.slab_in_flight);
                self.gpa.free(self.slab_owners);

                self.slab_owners = new_owners;
                self.slab_in_flight = new_in_flight;
                self.slab_is_priority = new_is_priority;
                self.slab_is_ring = new_is_ring;
                self.ring_slabs = new_ring_slabs;
                self.num_cache_slabs = new_cache_slabs;
                self.num_ring = clamped_ring;
                self.total_slabs = new_total_slabs;
                self.priority_pin_slabs = new_pri_pin;
                self.regular_slabs = new_regular_slabs;
                self.filled_regular = new_filled_reg;
                self.filled_priority = new_filled_pri;

                return .{
                    .old_cache_slabs = old_cache_slabs,
                    .new_cache_slabs = new_cache_slabs,
                    .old_ring_slabs = old_ring_slabs,
                    .new_ring_slabs = clamped_ring,
                    .evicted = evicted,
                    .relocated = relocated,
                    .kept = kept,
                };
            }
        };

        /// Pure-CPU grouped multi-expert slab residency table & dynamic shrink/grow
        /// tracker (shared by `ElasticExpertPool` and any grouped-slab MoE engine).
        pub const SlabSlotTable = swap.SlabSlotTable(layout_cfg);

        /// Zero-stall async PCIe promotion queue with `.non_blocking` `copy_stream`
        /// and 1-step race-free victim quarantine (shared by `ElasticExpertPool`).
        pub const QuarantineSwapQueue = swap.QuarantineSwapQueue(layout_cfg);

        /// GPU-backed unified slab pool + zero-stall async PCIe swapper +
        /// optional ephemeral PCIe DMA cold-streaming ring + `resizeHotSlabs()`.
        pub const GpuSwapEngine = swap.GpuSwapEngine(layout_cfg, Policy);

        policy: Policy,
        gpu: GpuSwapEngine,

        /// Initializes both the W-TinyLFU `Policy` and GPU `GpuSwapEngine`.
        pub fn init(
            gpa: Allocator,
            hot_budget_mib: u32,
            vram_ceiling_bytes: u64,
            want_priority_pin: u32,
        ) (Allocator.Error || cuda.Error)!Self {
            const pair = try GpuSwapEngine.init(gpa, hot_budget_mib, vram_ceiling_bytes, want_priority_pin);
            return .{
                .policy = pair.policy,
                .gpu = pair.gpu,
            };
        }

        /// Drains pending transfers and frees all GPU and host resources.
        pub fn deinit(self: *Self) void {
            self.gpu.deinit(&self.policy);
            self.policy.deinit();
        }

        /// Non-blocking `cuEventQuery` poll publishing finished async swaps.
        pub fn pollAsync(self: *Self) cuda.Error!u32 {
            return self.gpu.pollAsync(&self.policy);
        }

        /// Synchronizes and publishes all in-flight async swaps.
        pub fn drainAsync(self: *Self) cuda.Error!void {
            return self.gpu.drainAsync(&self.policy);
        }

        /// Launches up to `max_launches` non-blocking HtoD swaps on `copy_stream`.
        pub fn pumpAsync(
            self: *Self,
            packer: anytype,
            compute_stream: cuda.Stream,
            max_launches: u32,
            compute_already_synced: bool,
        ) cuda.Error!u32 {
            return self.gpu.pumpAsync(&self.policy, packer, compute_stream, max_launches, compute_already_synced);
        }

        /// Synchronously promotes one expert into VRAM.
        pub fn promoteSync(
            self: *Self,
            packer: anytype,
            moe_slot: u8,
            expert_id: u16,
            allow_single_hit: bool,
        ) cuda.Error!bool {
            return self.gpu.promoteSync(&self.policy, packer, moe_slot, expert_id, allow_single_hit);
        }

        /// Pipelined bulk promotion of an explicit candidate list.
        pub fn promoteListPipelined(
            self: *Self,
            packer: anytype,
            compute_stream: cuda.Stream,
            cands: []const Candidate,
            allow_single_hit: bool,
            stop_when_regular_full: bool,
        ) cuda.Error!u32 {
            return self.gpu.promoteListPipelined(&self.policy, packer, compute_stream, cands, allow_single_hit, stop_when_regular_full);
        }

        /// Pipelined prefill frequency warm-start before decode token 0.
        pub fn warmStartFromPrefill(
            self: *Self,
            packer: anytype,
            compute_stream: cuda.Stream,
            max_promote: u32,
            allow_single_hit: bool,
        ) cuda.Error!u32 {
            return self.gpu.warmStartFromPrefill(&self.policy, packer, compute_stream, max_promote, allow_single_hit);
        }

        /// Stages a cold expert into ephemeral PCIe ring slot `ring_pos`.
        pub fn stageColdToRing(
            self: *Self,
            packer: anytype,
            ring_pos: usize,
            moe_slot: u8,
            expert_id: u16,
            quiet_wait: bool,
        ) cuda.Error!u32 {
            return self.gpu.stageColdToRing(&self.policy, packer, ring_pos, moe_slot, expert_id, quiet_wait);
        }

        /// Makes `compute_stream` wait on ring slot `ring_pos`'s HtoD transfer.
        pub fn waitColdRingH2D(self: *const Self, compute_stream: cuda.Stream, ring_pos: usize) cuda.Error!void {
            return self.gpu.waitColdRingH2D(compute_stream, ring_pos);
        }

        /// Records completion of GPU compute reading ring slot `ring_pos`.
        pub fn recordColdRingComp(self: *Self, compute_stream: cuda.Stream, ring_pos: usize) cuda.Error!void {
            return self.gpu.recordColdRingComp(compute_stream, ring_pos);
        }

        /// Dynamically resizes GPU hot slabs for `VramArbiter` while preserving W-TinyLFU scores/hits.
        pub fn resizeHotSlabs(
            self: *Self,
            target_budget_mib: u32,
            vram_ceiling_bytes: u64,
            want_priority_pin: u32,
            compute_stream: ?cuda.Stream,
        ) (Allocator.Error || cuda.Error)!ResizeResult {
            return self.gpu.resizeHotSlabs(&self.policy, target_budget_mib, vram_ceiling_bytes, want_priority_pin, compute_stream);
        }
    };
}

// ---- CPU Unit Tests (`zig build test-engine` / `zig build test`) ------------

const test_mxfp4_layout: ExpertLayout = .{
    .quant = .mxfp4,
    .num_slots = 4,
    .num_experts = 32,
    .expert_bytes = 3_342_336,
    .slab_experts = 1,
    .priority_slot = 3,
    .max_ring_slabs = 4,
    .num_cold_stage_bufs = 2,
    .num_promote_bufs = 2,
    .max_async_queue = 64,
    .max_priority_queue = 16,
};

const test_grouped_layout: ExpertLayout = .{
    .quant = .iq4_xs,
    .num_slots = 4,
    .num_experts = 16,
    .expert_bytes = 1_703_936,
    .slab_experts = 8,
    .priority_slot = null,
    .max_ring_slabs = 0,
    .num_cold_stage_bufs = 0,
    .num_promote_bufs = 4,
};

test "HybridMoECache W-TinyLFU decay, saturation, admission guard, and victim selection" {
    const Cache = HybridMoECache(test_mxfp4_layout);
    const gpa = std.testing.allocator;
    var pol = try Cache.Policy.init(gpa, 4, 2, 0);
    defer pol.deinit();

    // Fill all 4 slabs with distinct established scores: e0=1.0, e1=2.0, e2=3.0, e3=4.0 (saturated).
    for (0..4) |e| {
        const eid: u16 = @intCast(e);
        const w: f32 = @floatFromInt(e + 1);
        pol.recordAccess(0, eid, w * 0.5);
        pol.recordAccess(0, eid, w * 0.5);
        const slab = pol.beginAsyncSwap(0, 0, eid, false).?;
        try std.testing.expect(pol.slab_in_flight[slab]);
        try std.testing.expectEqual(cold_sentinel, pol.slab_map[0][eid]);
        try std.testing.expect(pol.finishAsyncSwap(0));
        try std.testing.expectEqual(@as(u16, @intCast(slab)), pol.slab_map[0][eid]);
    }
    try std.testing.expectEqual(@as(u32, 4), pol.filledSlabs());
    try std.testing.expectApproxEqAbs(pol.max_score, pol.scores[0][3], 1e-6);

    // 1-hit wonder with huge weight MUST be blocked by `hits >= 2` admission guard.
    pol.recordAccess(0, 20, 10.0);
    try std.testing.expectEqual(@as(?u32, null), pol.beginAsyncSwap(0, 0, 20, false));
    try std.testing.expectEqual(@as(u64, 1), pol.admissions_rejected);

    // 2-hit candidate whose score (0.8) fails `> 1.0 * 1.05` MUST also be rejected.
    pol.recordAccess(0, 21, 0.4);
    pol.recordAccess(0, 21, 0.4);
    try std.testing.expectEqual(@as(?u32, null), pol.beginAsyncSwap(0, 0, 21, false));
    try std.testing.expectEqual(@as(u64, 2), pol.admissions_rejected);

    // Decay slot 0 so old residents age, then admit expert 22 (score 3.0, 2 hits):
    // MUST evict the lowest-score resident (expert 0) immediately before transfer finishes.
    pol.decaySlot(0, 100);
    const e0_slab = pol.slab_map[0][0];
    pol.recordAccess(0, 22, 1.5);
    pol.recordAccess(0, 22, 1.5);
    const victim_slab = pol.beginAsyncSwap(1, 0, 22, false).?;
    try std.testing.expectEqual(@as(u32, e0_slab), victim_slab);
    try std.testing.expectEqual(cold_sentinel, pol.slab_map[0][0]);
    try std.testing.expectEqual(cold_sentinel, pol.slab_map[0][22]);
    try std.testing.expect(pol.slab_in_flight[victim_slab]);
    try std.testing.expect(pol.finishAsyncSwap(1));
    try std.testing.expectEqual(@as(u16, @intCast(victim_slab)), pol.slab_map[0][22]);
    try std.testing.expectEqual(@as(u64, 5), pol.async_promoted);
}

test "HybridMoECache priority layer pinning protects floor and prioritizes queue" {
    const Cache = HybridMoECache(test_mxfp4_layout);
    const gpa = std.testing.allocator;
    // 32 cache slabs with 4 pinned for priority_slot=3 (`32 / 8 = 4`).
    var pol = try Cache.Policy.init(gpa, 32, 4, 4);
    defer pol.deinit();
    try std.testing.expectEqual(@as(u32, 4), pol.priority_pin_slabs);
    try std.testing.expectEqual(@as(u32, 28), pol.regular_slabs);

    // Priority queue drains ahead of regular async queue even when enqueued later.
    pol.recordAccess(0, 5, 2.0);
    pol.enqueueCandidate(0, 5);
    pol.recordAccess(3, 1, 0.2);
    pol.enqueueCandidate(3, 1);
    const first = pol.popCandidate().?;
    try std.testing.expectEqual(@as(u8, 3), first.slot);
    try std.testing.expectEqual(@as(u16, 1), first.eid);
    const second = pol.popCandidate().?;
    try std.testing.expectEqual(@as(u8, 0), second.slot);
    try std.testing.expectEqual(@as(u16, 5), second.eid);

    // Populate 4 priority experts with low score (0.2).
    for (0..4) |e| {
        const eid: u16 = @intCast(e);
        pol.recordAccess(3, eid, 0.1);
        pol.recordAccess(3, eid, 0.1);
        _ = pol.beginAsyncSwap(0, 3, eid, false).?;
        try std.testing.expect(pol.finishAsyncSwap(0));
    }
    try std.testing.expectEqual(@as(u32, 4), pol.filled_priority);

    // Flood regular slots with 60 saturated-score experts -> MUST NEVER evict any priority expert.
    for (0..3) |s| {
        for (0..20) |e| {
            const slot: u8 = @intCast(s);
            const eid: u16 = @intCast(e);
            pol.recordAccess(slot, eid, 4.0);
            pol.recordAccess(slot, eid, 4.0);
            if (pol.beginAsyncSwap(0, slot, eid, false)) |_| {
                try std.testing.expect(pol.finishAsyncSwap(0));
            }
        }
    }
    for (0..4) |e| {
        try std.testing.expect(pol.slab_map[3][e] != cold_sentinel);
    }
    try std.testing.expectEqual(@as(u32, 4), pol.filled_priority);
    try std.testing.expectEqual(@as(u32, 28), pol.filled_regular);
}

test "HybridMoECache prefill frequency warm-start ranks priority first then score descending" {
    const Cache = HybridMoECache(test_mxfp4_layout);
    const gpa = std.testing.allocator;
    var pol = try Cache.Policy.init(gpa, 4, 0, 0);
    defer pol.deinit();

    // Pre-saturate stale residents, then begin new prefill histogram (decays by 0.65).
    for (0..2) |e| {
        const eid: u16 = @intCast(e);
        pol.recordAccess(0, eid, 4.0);
        pol.recordAccess(0, eid, 4.0);
        _ = pol.beginAsyncSwap(0, 0, eid, false).?;
        _ = pol.finishAsyncSwap(0);
    }
    pol.beginPrefillHistogram();
    try std.testing.expectApproxEqAbs(@as(f32, 4.0 * 0.65), pol.scores[0][0], 1e-5);

    // Record prefill hits: regular slot 1 eid 7 (score 2.0), slot 1 eid 3 (score 0.5),
    // priority slot 3 eid 9 (score 0.4), and already-resident slot 0 eid 0 (skipped).
    pol.recordPrefillAccess(0, 0, 5.0);
    pol.recordPrefillAccess(1, 3, 0.5);
    pol.recordPrefillAccess(1, 7, 2.0);
    pol.recordPrefillAccess(3, 9, 0.4);

    var out: [16]Candidate = undefined;
    const n = pol.collectPrefillWarmStart(&out);
    try std.testing.expectEqual(@as(usize, 3), n);
    // Priority slot 3 comes first, then slot 1 eid 7 (2.0), then slot 1 eid 3 (0.5).
    try std.testing.expectEqual(@as(u8, 3), out[0].slot);
    try std.testing.expectEqual(@as(u16, 9), out[0].eid);
    try std.testing.expectEqual(@as(u8, 1), out[1].slot);
    try std.testing.expectEqual(@as(u16, 7), out[1].eid);
    try std.testing.expectEqual(@as(u8, 1), out[2].slot);
    try std.testing.expectEqual(@as(u16, 3), out[2].eid);
}

test "HybridMoECache O(1) ring swap and Policy resizeHotSlabs shrink/grow preserve scores & priority floor" {
    const Cache = HybridMoECache(test_mxfp4_layout);
    const gpa = std.testing.allocator;
    // Start with 32 cache slabs (4 priority pinned) + 2 ring slabs = 34 total.
    var pol = try Cache.Policy.init(gpa, 32, 2, 4);
    defer pol.deinit();

    // Populate 4 low-score priority experts (slot 3, eids 0..3, score=0.2)
    // and 28 regular experts (slot 0, eids 0..27, scores 0.1..2.8).
    for (0..4) |e| {
        const eid: u16 = @intCast(e);
        pol.recordAccess(3, eid, 0.1);
        pol.recordAccess(3, eid, 0.1);
        _ = pol.beginAsyncSwap(0, 3, eid, false).?;
        _ = pol.finishAsyncSwap(0);
    }
    for (0..28) |e| {
        const eid: u16 = @intCast(e);
        const w: f32 = 0.05 * @as(f32, @floatFromInt(e + 1));
        pol.recordAccess(0, eid, w);
        pol.recordAccess(0, eid, w);
        _ = pol.beginAsyncSwap(0, 0, eid, false).?;
        _ = pol.finishAsyncSwap(0);
    }

    // Exercise O(1) ring swap: expert (slot 1, eid 31) enters via ring slab >= 32!
    pol.recordAccess(1, 31, 2.0);
    pol.recordAccess(1, 31, 2.0);
    try std.testing.expect(pol.tryClaimRingPromotion(0, 1, 31));
    try std.testing.expect(pol.slab_map[1][31] >= 32);

    // 1. Shrink from 32 -> 16 slabs (want_priority_pin=4 -> 16 < 32 so pin floor drops to 0;
    //    test shrink to 32 -> 32 first? No, test shrink 32 -> 16 and verify hottest 16 survive
    //    AND relocated ring-swapped expert (1, 31) moves cleanly into `< 16`!).
    const r_shrink = try pol.resizeHotSlabs(16, 2, 4);
    try std.testing.expectEqual(@as(u32, 32), r_shrink.old_cache_slabs);
    try std.testing.expectEqual(@as(u32, 16), r_shrink.new_cache_slabs);
    try std.testing.expectEqual(@as(u32, 16), r_shrink.kept);
    try std.testing.expectEqual(@as(u32, 16), r_shrink.evicted);
    try std.testing.expect(r_shrink.relocated >= 1);
    try std.testing.expectEqual(@as(u32, 16), pol.filledSlabs());
    // Hottest expert (slot 1, eid 31, score 4.0) MUST survive and have slab index < 16!
    try std.testing.expect(pol.slab_map[1][31] < 16);
    // Learned score of evicted cold expert (0, 0) MUST still be preserved!
    try std.testing.expectEqual(cold_sentinel, pol.slab_map[0][0]);
    try std.testing.expect(pol.scores[0][0] > 0.0);

    // 2. Grow from 16 -> 40 slabs with 4 priority pin slabs:
    //    All 16 surviving residents MUST stay at their exact slab indices, and 24 slabs are free!
    const saved_slab = pol.slab_map[1][31];
    const r_grow = try pol.resizeHotSlabs(40, 2, 4);
    try std.testing.expectEqual(@as(u32, 16), r_grow.kept);
    try std.testing.expectEqual(@as(u32, 0), r_grow.evicted);
    try std.testing.expectEqual(@as(u32, 0), r_grow.relocated);
    try std.testing.expectEqual(saved_slab, pol.slab_map[1][31]);
    try std.testing.expectEqual(@as(u32, 4), pol.priority_pin_slabs);
    try std.testing.expectEqual(@as(u32, 24), pol.freeSlabs());

    // 3. Shrink to 0 cache slabs (e.g. VramArbiter reclaiming 100% for ImageGen) while keeping ring.
    const r_zero = try pol.resizeHotSlabs(0, 2, 4);
    try std.testing.expectEqual(@as(u32, 0), r_zero.kept);
    try std.testing.expectEqual(@as(u32, 16), r_zero.evicted);
    try std.testing.expectEqual(@as(u32, 0), pol.filledSlabs());
    try std.testing.expectEqual(@as(u32, 2), pol.num_ring);
    try std.testing.expectEqual(cold_sentinel, pol.slab_map[1][31]);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), pol.scores[1][31], 1e-6);
}

test "HybridMoECache SlabSlotTable grouped multi-expert slab shrink/grow" {
    const Cache = HybridMoECache(test_grouped_layout);
    const gpa = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 64), Cache.total_experts);
    try std.testing.expectEqual(@as(usize, 8), Cache.max_slabs);

    var tbl = try Cache.SlabSlotTable.init(gpa);
    defer tbl.deinit(gpa);

    // Grow 2 slabs (16 sub-slots), assign 10 experts across slab 0 (8) and slab 1 (2).
    for (0..2) |s| try tbl.appendGrownSlabSlots(gpa, s);
    tbl.allocated_slabs = 2;
    try std.testing.expectEqual(@as(usize, 16), tbl.free_slots.items.len);

    for (0..10) |e| {
        const sid = Cache.encodeSlot(e / 8, e % 8);
        // Remove sid from free_slots by popping in test order via manual assign.
        tbl.assignSlot(@intCast(e), sid);
    }
    tbl.free_slots.clearRetainingCapacity();
    for (2..8) |sub| try tbl.pushFreeSlot(gpa, Cache.encodeSlot(1, sub));
    try std.testing.expectEqual(@as(u32, 10), tbl.residentCount());

    // Shrink from 2 slabs -> 1 slab: must evict the 2 experts on slab 1 and prune all 6 free slots on slab 1.
    const Ctx = struct { evicted_calls: u32 = 0 };
    var ctx: Ctx = .{};
    const evicted = tbl.shrinkTo(1, &ctx, struct {
        fn onEvict(c: *Ctx, _: usize, _: usize) void {
            c.evicted_calls += 1;
        }
    }.onEvict);
    try std.testing.expectEqual(@as(u32, 2), evicted);
    try std.testing.expectEqual(@as(u32, 2), ctx.evicted_calls);
    try std.testing.expectEqual(@as(u32, 1), tbl.allocated_slabs);
    try std.testing.expectEqual(@as(u32, 8), tbl.residentCount());
    try std.testing.expectEqual(@as(usize, 0), tbl.free_slots.items.len);
    try std.testing.expect(!tbl.isResident(8));
    try std.testing.expect(!tbl.isResident(9));
    try std.testing.expect(tbl.isResident(7));
}

test "ColdPolicy routing predicates and memcpyNonTemporal parity" {
    try std.testing.expectEqual(@as(usize, 0), resolveWorkerCount(.silent, 0));
    try std.testing.expectEqual(@as(usize, 3), resolveWorkerCount(.silent, 3));
    try std.testing.expect(!resolveSpinWait(.balanced, null));
    try std.testing.expect(resolveSpinWait(.max, null));
    try std.testing.expect(resolveSpinWait(.silent, true));

    try std.testing.expectEqual(@as(usize, 6), splitColdCount(.silent, 6, 0, true));
    try std.testing.expectEqual(@as(usize, 0), splitColdCount(.silent, 6, 0, false));
    try std.testing.expectEqual(@as(usize, 1), splitColdCount(.balanced, 2, 4, true));
    try std.testing.expectEqual(@as(usize, 2), splitColdCount(.balanced, 5, 4, true));
    try std.testing.expectEqual(@as(usize, 0), splitColdCount(.max, 6, 7, true));
    try std.testing.expectEqual(@as(usize, 2), splitColdCount(.max, 8, 7, true));

    for (0..16) |e| {
        const eid: u16 = @intCast(e);
        try std.testing.expect(shouldUsePcieCold(.silent, eid, 0, true));
        try std.testing.expect(!shouldUsePcieCold(.silent, eid, 0, false));
        try std.testing.expectEqual((eid & 3) == 0, shouldUsePcieCold(.balanced, eid, 4, true));
        try std.testing.expect(!shouldUsePcieCold(.max, eid, 7, true));
    }

    var src: [512]u8 align(32) = undefined;
    var dst: [512]u8 align(32) = @splat(0);
    for (&src, 0..) |*b, i| b.* = @truncate(i * 37 + 13);
    memcpyNonTemporal(&dst, &src);
    try std.testing.expectEqualSlices(u8, &src, &dst);
}
