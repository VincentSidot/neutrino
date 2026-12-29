//! W-TinyLFU decaying router-weight expert cache, prefill warm-start,
//! zero-stall async PCIe swap, MTP drafter pinning, and ephemeral PCIe DMA
//! cold-expert streaming ring for `NemoChonk-Nano-95B-A7B` (`#122`, `#125`).
//!
//! Backed by the generic `engine.hybrid_moe_cache.HybridMoECache` core so
//! W-TinyLFU policy, priority-layer pinning, prefill warm-start, async PCIe
//! swap, `ColdPolicy`, and `VramArbiter` `resizeHotSlabs()` are shared with
//! Qwen4 (`src/serve/elastic_moe.zig`) and every future MoE model.

const std = @import("std");
const cuda = @import("cuda");
const engine = @import("engine");
const loader_mod = @import("loader.zig");
const pinned_l2 = @import("pinned_l2.zig");

const hybrid_cache = engine.hybrid_moe_cache;
const log = std.log.scoped(.nemochonk_cache);
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const Checkpoint = loader_mod.Checkpoint;
const ExpertMmapPtrs = loader_mod.ExpertMmapPtrs;
const G8i8ExpertMmapPtrs = loader_mod.G8i8ExpertMmapPtrs;
/// Lazy chunked `cuMemAllocHost` L2 expert cache (`#138`).
pub const PinnedHostL2Cache = pinned_l2.PinnedHostL2Cache;

/// Total MoE slots (`28` backbone + `1` native MTP-3 drafter = `29`).
pub const num_total_moe_slots = loader_mod.num_total_moe_slots;
/// MoE slot index assigned to `mtp_layers.0.experts.*`.
pub const mtp_moe_slot = loader_mod.mtp_moe_slot;
/// Routed MXFP4 experts per MoE block (`512`).
pub const num_experts = loader_mod.num_experts;
/// Packed byte size of one complete MXFP4 routed expert (`w1+w1_s+w2+w2_s`).
pub const slab_total_bytes = loader_mod.slab_total_bytes;
/// Packed byte size of one complete `g8i8` routed expert (`w1+w2` = `1,622,016 B`).
pub const g8i8_slab_bytes = loader_mod.g8i8_slab_bytes;
/// Sentinel value in `slab_map` marking a non-resident (cold) expert.
pub const cold_sentinel: u16 = hybrid_cache.cold_sentinel;

/// Number of ephemeral GPU slabs reserved for PCIe DMA cold-expert streaming (`10 × 3.19 MiB = 31.9 MiB`).
pub const num_ring_slabs: u32 = 10;
/// Number of pinned host staging buffers pipelining `memcpyNonTemporal` -> `copy_stream` for cold streaming (`4 × 3.19 MiB`).
pub const num_cold_stage_bufs: usize = 4;
/// Number of double-buffered pinned host staging buffers for zero-stall async promotion (`2 × 3.19 MiB`).
pub const num_promote_bufs: usize = 2;
/// Bounded ring queue capacity for pending async promotion candidates.
pub const max_async_queue: usize = 512;

/// Comptime `ExpertLayout` specializing `HybridMoECache` for NemoChonk-Nano-95B MXFP4 experts.
pub const layout: hybrid_cache.ExpertLayout = .{
    .quant = .mxfp4,
    .num_slots = num_total_moe_slots,
    .num_experts = num_experts,
    .expert_bytes = slab_total_bytes,
    .slab_experts = 1,
    .priority_slot = mtp_moe_slot,
    .max_ring_slabs = num_ring_slabs,
    .num_cold_stage_bufs = num_cold_stage_bufs,
    .num_promote_bufs = num_promote_bufs,
    .max_async_queue = max_async_queue,
    .max_priority_queue = 64,
};

/// Unified `HybridMoECache` specialization for NemoChonk-Nano-95B (`MXFP4`).
pub const CoreCache: type = hybrid_cache.HybridMoECache(layout);

/// Comptime `ExpertLayout` specializing `HybridMoECache` for NemoChonk-Nano-95B `g8i8` experts (`1.55 MiB`).
pub const g8i8_layout: hybrid_cache.ExpertLayout = .{
    .quant = .g8i8,
    .num_slots = num_total_moe_slots,
    .num_experts = num_experts,
    .expert_bytes = g8i8_slab_bytes,
    .slab_experts = 1,
    .priority_slot = mtp_moe_slot,
    .max_ring_slabs = num_ring_slabs,
    .num_cold_stage_bufs = num_cold_stage_bufs,
    .num_promote_bufs = num_promote_bufs,
    .max_async_queue = max_async_queue,
    .max_priority_queue = 64,
};

/// Unified `HybridMoECache` specialization for NemoChonk-Nano-95B (`g8i8`).
pub const CoreG8i8Cache: type = hybrid_cache.HybridMoECache(g8i8_layout);

/// Configurable CPU/GPU cold-expert execution policy (`#122`, `#125`).
pub const ColdPolicy = hybrid_cache.ColdPolicy;
/// Resolves the exact number of CPU worker threads for a `ColdPolicy` and optional override.
pub const resolveWorkerCount = hybrid_cache.resolveWorkerCount;
/// Resolves whether `CpuMxfp4Pool` workers should spin-wait between layers.
pub const resolveSpinWait = hybrid_cache.resolveSpinWait;
/// Deterministic W-invariant predicate deciding whether a cold expert streams via PCIe DMA.
pub const shouldUsePcieCold = hybrid_cache.shouldUsePcieCold;
/// Decides how many of `n_cold` unique cold experts in a layer stream via PCIe DMA.
pub const splitColdCount = hybrid_cache.splitColdCount;
/// Non-temporal AVX2 streaming copy (`vmovntdq`) into 32-byte aligned pinned staging RAM.
pub const memcpyNonTemporal = hybrid_cache.memcpyNonTemporal;
/// Metadata tracking the current resident owner of one GPU slab.
pub const SlabOwner = hybrid_cache.SlabOwner;
/// State of one in-flight async promotion transfer on `copy_stream`.
pub const PromoteSlot = hybrid_cache.PromoteSlot;
/// Candidate entry used for prefill warm-start ranking and async promotion queueing.
pub const Candidate = hybrid_cache.Candidate;
/// Outcome returned by `resizeHotSlabs`.
pub const ResizeResult = hybrid_cache.ResizeResult;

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
/// directly with PCIe Gen3 DMA (~0.32 ms total instead of ~0.52 ms sequential).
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

    // Chunk 0: first half of w1_q (768 KiB) -> kicks off PCIe Copy Engine immediately.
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

fn repackG8i8MatrixToSoa(dst_codes: []u8, dst_scales: []u8, src: [*]const u8, n_rows: usize, n_blks: usize) void {
    const Vec32 = @Vector(32, u8);
    const row_in_bytes = n_blks * 66;
    const row_code_bytes = n_blks * 64;
    const row_scale_bytes = n_blks * 2;
    const scales_bytes = n_rows * row_scale_bytes;
    std.debug.assert(scales_bytes <= 24_576 and dst_scales.len == scales_bytes);
    // Stage 2-byte scales in L1d stack RAM while streaming 2x32B SIMD code stores
    // sequentially to write-combined pinned memory (`dst_codes`), avoiding WC stream
    // flushes 786 KiB apart, then flush `sc_tmp` sequentially in 32B SIMD chunks (`#198`, `#205`).
    var sc_tmp: [24_576]u8 align(32) = undefined;
    for (0..n_rows) |r| {
        const s_row = src + r * row_in_bytes;
        const dc_row = dst_codes[r * row_code_bytes ..][0..row_code_bytes];
        const ds_row = sc_tmp[r * row_scale_bytes ..][0..row_scale_bytes];
        for (0..n_blks) |b| {
            const sb = s_row + b * 66;
            ds_row[b * 2] = sb[0];
            ds_row[b * 2 + 1] = sb[1];
            const v0: Vec32 = sb[2..][0..32].*;
            const v1: Vec32 = sb[34..][0..32].*;
            const dst_b = dc_row.ptr + b * 64;
            @as(*align(1) Vec32, @ptrCast(dst_b)).* = v0;
            @as(*align(1) Vec32, @ptrCast(dst_b + 32)).* = v1;
        }
    }
    var sc_off: usize = 0;
    while (sc_off + 32 <= scales_bytes) : (sc_off += 32) {
        const v: Vec32 = sc_tmp[sc_off..][0..32].*;
        @as(*align(1) Vec32, @ptrCast(dst_scales.ptr + sc_off)).* = v;
    }
    if (sc_off < scales_bytes) {
        @memcpy(dst_scales[sc_off..], sc_tmp[sc_off..scales_bytes]);
    }
}

/// Repacks one `g8i8` expert from disk AoS `[scale(2B), codes(64B)]` into contiguous
/// Matrix-level SoA `[w1_codes][w1_scales][w2_codes][w2_scales]` (`1,622,016 B` exact, 64B-aligned code rows).
pub fn packG8i8ExpertToStage(dst: []u8, ptrs: G8i8ExpertMmapPtrs) void {
    repackG8i8MatrixToSoa(
        dst[loader_mod.g8i8_w1_codes_off..][0 .. 4096 * 3 * 64],
        dst[loader_mod.g8i8_w1_scales_off..][0 .. 4096 * 3 * 2],
        ptrs.w1,
        4096,
        3,
    );
    repackG8i8MatrixToSoa(
        dst[loader_mod.g8i8_w2_codes_off..][0 .. 768 * 16 * 64],
        dst[loader_mod.g8i8_w2_scales_off..][0 .. 768 * 16 * 2],
        ptrs.w2,
        768,
        16,
    );
}

/// 2-chunk pipelined repack + async HtoD DMA onto `copy_stream` for one `g8i8` expert (`1.55 MiB`):
/// starts PCIe transfer of `w1` (`811 KiB`) immediately while CPU repacks `w2` (`811 KiB`).
pub fn streamPackG8i8ExpertHtoD(
    dst_dev: DevicePtr,
    stage: []u8,
    ptrs: G8i8ExpertMmapPtrs,
    copy_stream: cuda.Stream,
) cuda.Error!void {
    repackG8i8MatrixToSoa(
        stage[loader_mod.g8i8_w1_codes_off..][0 .. 4096 * 3 * 64],
        stage[loader_mod.g8i8_w1_scales_off..][0 .. 4096 * 3 * 2],
        ptrs.w1,
        4096,
        3,
    );
    try cuda.memory.copyHtoDAsync(dst_dev, stage[0..loader_mod.g8i8_w1_bytes], copy_stream);

    repackG8i8MatrixToSoa(
        stage[loader_mod.g8i8_w2_codes_off..][0 .. 768 * 16 * 64],
        stage[loader_mod.g8i8_w2_scales_off..][0 .. 768 * 16 * 2],
        ptrs.w2,
        768,
        16,
    );
    try cuda.memory.copyHtoDAsync(
        dst_dev + loader_mod.g8i8_w1_bytes,
        stage[loader_mod.g8i8_w1_bytes..g8i8_slab_bytes],
        copy_stream,
    );
}

const G8i8Packer = struct {
    ckpt: *const Checkpoint,
    l2: ?*PinnedHostL2Cache = null,

    /// Repacks one `g8i8` expert into `dst` (fast-path from pinned L2 if resident).
    pub inline fn packToStage(self: G8i8Packer, dst: []u8, slot: u8, eid: u16) void {
        if (self.l2) |l2| {
            if (l2.lookup(slot, eid)) |pinned| {
                l2.hits += 1;
                @memcpy(dst, pinned);
                return;
            }
        }
        packG8i8ExpertToStage(dst, self.ckpt.g8i8_experts.?[slot][eid]);
    }

    /// Streams one `g8i8` expert onto `copy_stream` via pinned L2 DMA or 2-chunk staging.
    pub inline fn streamPackHtoD(
        self: G8i8Packer,
        dst_dev: DevicePtr,
        stage: []u8,
        slot: u8,
        eid: u16,
        copy_stream: cuda.Stream,
    ) cuda.Error!void {
        if (self.l2) |l2| {
            if ((try l2.streamG8i8ToDevice(dst_dev, self.ckpt.g8i8_experts.?[slot][eid], slot, eid, copy_stream)) != null) {
                return;
            }
        }
        try streamPackG8i8ExpertHtoD(dst_dev, stage, self.ckpt.g8i8_experts.?[slot][eid], copy_stream);
    }
};

const Mxfp4Packer = struct {
    ckpt: *const Checkpoint,
    l2: ?*PinnedHostL2Cache = null,

    /// Packs one MXFP4 expert's 4 tensors into `dst` (fast-path from pinned L2 if resident).
    pub inline fn packToStage(self: Mxfp4Packer, dst: []u8, slot: u8, eid: u16) void {
        if (self.l2) |l2| {
            if (l2.lookup(slot, eid)) |pinned| {
                l2.hits += 1;
                @memcpy(dst, pinned);
                return;
            }
        }
        packExpertToStage(dst, self.ckpt.experts[slot][eid]);
    }

    /// Streams one MXFP4 expert onto `copy_stream` using direct zero-CPU pinned L2 DMA (`#138`)
    /// when available, falling back to 4-chunk pipelined staging on low-RAM hosts.
    pub inline fn streamPackHtoD(
        self: Mxfp4Packer,
        dst_dev: DevicePtr,
        stage: []u8,
        slot: u8,
        eid: u16,
        copy_stream: cuda.Stream,
    ) cuda.Error!void {
        if (self.l2) |l2| {
            if ((try l2.streamToDevice(dst_dev, self.ckpt.experts[slot][eid], slot, eid, copy_stream)) != null) {
                return;
            }
        }
        try streamPackExpertHtoD(dst_dev, stage, self.ckpt.experts[slot][eid], copy_stream);
    }
};

const PolicyCore = union(enum) {
    mxfp4: CoreCache.Policy,
    g8i8: CoreG8i8Cache.Policy,
};

const GpuSwap = union(enum) {
    mxfp4: CoreCache.GpuSwapEngine,
    g8i8: CoreG8i8Cache.GpuSwapEngine,
};

/// NemoChonk compatibility facade over `CoreCache.Policy` / `CoreG8i8Cache.Policy`
/// preserving all exact field names (`mtp_pin_slabs`, `backbone_slabs`, `filled_backbone`,
/// `filled_mtp`, `slab_map`, etc.) for `engine.zig`, `mtp.zig`, `prefill.zig`,
/// `serve_adapter.zig`, and `tests/nemochonk.zig`.
pub const Policy = struct {
    core: PolicyCore,

    num_cache_slabs: u32,
    num_ring: u32,
    total_slabs: u32,
    mtp_pin_slabs: u32,
    backbone_slabs: u32,
    filled_backbone: u32 = 0,
    filled_mtp: u32 = 0,
    max_score: f32 = layout.max_score,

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

    async_promoted: u64 = 0,
    ring_swapped: u64 = 0,
    admissions_rejected: u64 = 0,

    fn fromCore(core: PolicyCore) Policy {
        switch (core) {
            inline else => |c| return .{
                .core = core,
                .num_cache_slabs = c.num_cache_slabs,
                .num_ring = c.num_ring,
                .total_slabs = c.total_slabs,
                .mtp_pin_slabs = c.priority_pin_slabs,
                .backbone_slabs = c.regular_slabs,
                .filled_backbone = c.filled_regular,
                .filled_mtp = c.filled_priority,
                .max_score = c.max_score,
                .slab_map = c.slab_map,
                .scores = c.scores,
                .hits = c.hits,
                .prefill_scores = c.prefill_scores,
                .in_async_queue = c.in_async_queue,
                .slab_owners = c.slab_owners,
                .slab_in_flight = c.slab_in_flight,
                .slab_is_mtp = c.slab_is_priority,
                .slab_is_ring = c.slab_is_ring,
                .ring_slabs = c.ring_slabs,
                .pending = c.pending,
                .async_promoted = c.async_promoted,
                .ring_swapped = c.ring_swapped,
                .admissions_rejected = c.admissions_rejected,
            },
        }
    }

    inline fn syncView(self: *Policy) void {
        switch (self.core) {
            inline else => |c| {
                self.num_cache_slabs = c.num_cache_slabs;
                self.num_ring = c.num_ring;
                self.total_slabs = c.total_slabs;
                self.mtp_pin_slabs = c.priority_pin_slabs;
                self.backbone_slabs = c.regular_slabs;
                self.filled_backbone = c.filled_regular;
                self.filled_mtp = c.filled_priority;
                self.slab_owners = c.slab_owners;
                self.slab_in_flight = c.slab_in_flight;
                self.slab_is_mtp = c.slab_is_priority;
                self.slab_is_ring = c.slab_is_ring;
                self.ring_slabs = c.ring_slabs;
                self.pending = c.pending;
                self.async_promoted = c.async_promoted;
                self.ring_swapped = c.ring_swapped;
                self.admissions_rejected = c.admissions_rejected;
            },
        }
    }

    /// Initializes the pure-host W-TinyLFU cache policy and slab partition tables.
    pub fn init(gpa: Allocator, num_cache_slabs: u32, num_ring: u32, want_mtp_pin: u32) Allocator.Error!Policy {
        const core = try CoreCache.Policy.init(gpa, num_cache_slabs, num_ring, want_mtp_pin);
        return fromCore(.{ .mxfp4 = core });
    }

    /// Releases all host policy tables.
    pub fn deinit(self: *Policy) void {
        switch (self.core) {
            inline else => |*c| c.deinit(),
        }
    }

    /// Total occupied cache slabs (backbone + pinned MTP).
    pub fn filledSlabs(self: *const Policy) u32 {
        return switch (self.core) {
            inline else => |*c| c.filledSlabs(),
        };
    }

    /// Remaining empty (non-in-flight) cache slabs across both partitions.
    pub fn freeSlabs(self: *const Policy) u32 {
        return switch (self.core) {
            inline else => |*c| c.freeSlabs(),
        };
    }

    /// Remaining empty slabs available for backbone MoE layers (`slots 0..27`).
    pub fn freeBackboneSlabs(self: *const Policy) u32 {
        return switch (self.core) {
            inline else => |*c| c.freeRegularSlabs(),
        };
    }

    /// Applies exponential score decay across ALL slots.
    pub fn decayAll(self: *Policy, factor: f32) void {
        switch (self.core) {
            inline else => |*c| c.decayAll(factor),
        }
    }

    /// Applies exponential score decay for `n_tok` tokens routed through `moe_slot`.
    pub fn decaySlot(self: *Policy, moe_slot: u8, n_tok: usize) void {
        switch (self.core) {
            inline else => |*c| c.decaySlot(moe_slot, n_tok),
        }
    }

    /// Records one routed access to `(moe_slot, expert_id)` with router weight `wt`.
    pub fn recordAccess(self: *Policy, moe_slot: u8, expert_id: u16, wt: f32) void {
        switch (self.core) {
            inline else => |*c| c.recordAccess(moe_slot, expert_id, wt),
        }
    }

    /// Resets the per-prefill weighted histogram before a new prompt prefill.
    pub fn beginPrefillHistogram(self: *Policy) void {
        switch (self.core) {
            inline else => |*c| c.beginPrefillHistogram(),
        }
    }

    /// Accumulates `(moe_slot, expert_id, wt)` into both prefill histogram and W-TinyLFU scores.
    pub fn recordPrefillAccess(self: *Policy, moe_slot: u8, expert_id: u16, wt: f32) void {
        switch (self.core) {
            inline else => |*c| c.recordPrefillAccess(moe_slot, expert_id, wt),
        }
    }

    /// Returns true if `(moe_slot, expert_id)` is currently in-flight on `copy_stream`.
    pub fn isPending(self: *const Policy, moe_slot: u8, expert_id: u16) bool {
        return switch (self.core) {
            inline else => |*c| c.isPending(moe_slot, expert_id),
        };
    }

    /// Enqueues a cold expert into the bounded async promotion queue (O(1) dedup).
    pub fn enqueueCandidate(self: *Policy, moe_slot: u8, expert_id: u16) void {
        switch (self.core) {
            inline else => |*c| c.enqueueCandidate(moe_slot, expert_id),
        }
    }

    /// Returns true if either the priority MTP queue or backbone async queue has candidates.
    pub fn hasQueuedCandidates(self: *const Policy) bool {
        return switch (self.core) {
            inline else => |*c| c.hasQueuedCandidates(),
        };
    }

    /// Pops the next candidate (priority MTP queue first, then backbone queue), or `null` if empty.
    pub fn popCandidate(self: *Policy) ?Candidate {
        return switch (self.core) {
            inline else => |*c| c.popCandidate(),
        };
    }

    /// Selects a free slab or lowest-score unpinned victim slab for `(moe_slot, expert_id)`.
    pub fn selectTargetSlab(self: *Policy, moe_slot: u8, expert_id: u16, allow_single_hit: bool) ?u32 {
        const res = switch (self.core) {
            inline else => |*c| c.selectTargetSlab(moe_slot, expert_id, allow_single_hit),
        };
        self.admissions_rejected = switch (self.core) {
            inline else => |c| c.admissions_rejected,
        };
        return res;
    }

    /// Begins an async promotion on staging buffer `buf_i` with race-free victim eviction.
    pub fn beginAsyncSwap(
        self: *Policy,
        buf_i: usize,
        moe_slot: u8,
        expert_id: u16,
        allow_single_hit: bool,
    ) ?u32 {
        const res = switch (self.core) {
            inline else => |*c| c.beginAsyncSwap(buf_i, moe_slot, expert_id, allow_single_hit),
        };
        self.syncView();
        return res;
    }

    /// Publishes a completed async promotion in staging buffer `buf_i` into `slab_map`.
    pub fn finishAsyncSwap(self: *Policy, buf_i: usize) bool {
        const ok = switch (self.core) {
            inline else => |*c| c.finishAsyncSwap(buf_i),
        };
        self.syncView();
        return ok;
    }

    /// O(1) zero-double-copy slab swap promoting a freshly ring-streamed cold expert.
    pub fn tryClaimRingPromotion(self: *Policy, ring_pos: usize, moe_slot: u8, expert_id: u16) bool {
        const ok = switch (self.core) {
            inline else => |*c| c.tryClaimRingPromotion(ring_pos, moe_slot, expert_id),
        };
        self.syncView();
        return ok;
    }

    /// Finds an unoccupied, non-ring, non-in-flight cache slab for `(moe_slot, expert_id)`
    /// without mutating policy state (returns `null` if full, already hot, or pending).
    pub fn findFreeSlab(self: *const Policy, moe_slot: u8, expert_id: u16) ?u32 {
        return switch (self.core) {
            inline else => |*c| blk: {
                if (c.num_cache_slabs == 0) break :blk null;
                if (c.slab_map[moe_slot][expert_id] != cold_sentinel) break :blk null;
                if (c.isPending(moe_slot, expert_id)) break :blk null;
                if (c.freeRegularSlabs() == 0 or c.total_slabs == 0) break :blk null;
                const n = c.total_slabs;
                const start = c.filledSlabs() % n;
                var off: u32 = 0;
                while (off < n) : (off += 1) {
                    const i = (start + off) % n;
                    if (c.slab_is_ring[i] or c.slab_in_flight[i]) continue;
                    if (!c.slab_owners[i].valid) break :blk i;
                }
                break :blk null;
            },
        };
    }

    /// Atomically finds and reserves an unoccupied cache slab for `(moe_slot, expert_id)`
    /// so batched uploaders can never assign two experts to the same slab (`#207`).
    /// Call `uncommitFreeSlab` if a subsequent async copy fails.
    pub fn reserveFreeSlab(self: *Policy, moe_slot: u8, expert_id: u16) ?u32 {
        const slab_idx = self.findFreeSlab(moe_slot, expert_id) orelse return null;
        if (!self.commitFreeSlabChecked(slab_idx, moe_slot, expert_id)) return null;
        return slab_idx;
    }

    /// Commits a previously unoccupied `slab_idx` returned by `findFreeSlab` as hot for
    /// `(moe_slot, expert_id)` after an in-stream GPU `copyDtoDAsync` completes.
    pub fn commitFreeSlab(self: *Policy, slab_idx: u32, moe_slot: u8, expert_id: u16) void {
        _ = self.commitFreeSlabChecked(slab_idx, moe_slot, expert_id);
    }

    fn commitFreeSlabChecked(self: *Policy, slab_idx: u32, moe_slot: u8, expert_id: u16) bool {
        const committed = switch (self.core) {
            inline else => |*c| blk: {
                // Runtime guard (not just debug assert, which is stripped in ReleaseFast, #207).
                if (slab_idx >= c.total_slabs or c.slab_owners[slab_idx].valid or c.slab_is_ring[slab_idx] or c.slab_in_flight[slab_idx]) {
                    log.err("refusing duplicate/invalid slab commit: slab={d} slot={d} eid={d}", .{ slab_idx, moe_slot, expert_id });
                    break :blk false;
                }
                const is_pri = (moe_slot == mtp_moe_slot);
                c.slab_owners[slab_idx] = .{
                    .moe_slot = moe_slot,
                    .expert_id = expert_id,
                    .valid = true,
                };
                c.slab_is_priority[slab_idx] = is_pri;
                c.slab_map[moe_slot][expert_id] = @intCast(slab_idx);
                if (is_pri) {
                    c.filled_priority += 1;
                } else {
                    c.filled_regular += 1;
                }
                c.async_promoted += 1;
                break :blk true;
            },
        };
        if (committed) self.syncView();
        return committed;
    }

    /// Rolls back a slab reservation from `reserveFreeSlab` when its async HtoD copy fails (`#207`).
    pub fn uncommitFreeSlab(self: *Policy, slab_idx: u32, moe_slot: u8, expert_id: u16) void {
        switch (self.core) {
            inline else => |*c| {
                if (slab_idx >= c.total_slabs) return;
                const owner = c.slab_owners[slab_idx];
                if (!owner.valid or owner.moe_slot != moe_slot or owner.expert_id != expert_id) return;
                c.slab_owners[slab_idx] = .{};
                if (c.slab_map[moe_slot][expert_id] == @as(u16, @intCast(slab_idx))) {
                    c.slab_map[moe_slot][expert_id] = cold_sentinel;
                }
                if (c.slab_is_priority[slab_idx]) {
                    c.filled_priority -|= 1;
                } else {
                    c.filled_regular -|= 1;
                }
                c.slab_is_priority[slab_idx] = false;
                c.async_promoted -|= 1;
            },
        }
        self.syncView();
    }

    /// Collects and sorts (descending by `prefill_scores`) all cold experts touched in prefill.
    pub fn collectPrefillWarmStart(self: *const Policy, out_buf: []Candidate) usize {
        return switch (self.core) {
            inline else => |*c| c.collectPrefillWarmStart(out_buf),
        };
    }

    /// Dynamically shrinks or grows hot slabs while preserving learned W-TinyLFU scores/hits.
    pub fn resizeHotSlabs(
        self: *Policy,
        new_cache_slabs: u32,
        new_ring: u32,
        want_mtp_pin: u32,
    ) Allocator.Error!ResizeResult {
        const res = switch (self.core) {
            inline else => |*c| try c.resizeHotSlabs(new_cache_slabs, new_ring, want_mtp_pin),
        };
        self.syncView();
        return res;
    }
};

/// GPU-backed W-TinyLFU expert slab cache + zero-stall async PCIe swapper +
/// ephemeral PCIe DMA cold-streaming ring (delegating to `CoreCache` / `CoreG8i8Cache`).
pub const ExpertCache = struct {
    policy: Policy,
    gpu: GpuSwap,
    l2: PinnedHostL2Cache,
    is_g8i8: bool = false,
    slab_pool: DevicePtr,
    copy_stream: cuda.Stream,
    cold_ring_cursor: usize = 0,
    warm_buf: []Candidate,

    /// Allocates the unified GPU slab pool (MXFP4) and L2 host cache.
    pub fn init(
        gpa: Allocator,
        hot_budget_mib: u32,
        vram_ceiling_bytes: u64,
        want_mtp_pin: u32,
    ) (Allocator.Error || cuda.Error)!ExpertCache {
        return initFormat(gpa, hot_budget_mib, vram_ceiling_bytes, want_mtp_pin, false);
    }

    /// Allocates the unified GPU slab pool (`MXFP4` `3.19 MiB` or `g8i8` `1.55 MiB`),
    /// pinned write-combined staging buffers, lazy pinned L2 host cache (`#138`),
    /// dedicated `.non_blocking` `copy_stream`, and events.
    pub fn initFormat(
        gpa: Allocator,
        hot_budget_mib: u32,
        vram_ceiling_bytes: u64,
        want_mtp_pin: u32,
        is_g8i8: bool,
    ) (Allocator.Error || cuda.Error)!ExpertCache {
        if (is_g8i8) {
            var pair = try CoreG8i8Cache.GpuSwapEngine.init(gpa, hot_budget_mib, vram_ceiling_bytes, want_mtp_pin);
            errdefer {
                pair.gpu.deinit(&pair.policy);
                pair.policy.deinit();
            }
            const l2 = try PinnedHostL2Cache.initFormat(gpa, null, true);
            return .{
                .policy = Policy.fromCore(.{ .g8i8 = pair.policy }),
                .gpu = .{ .g8i8 = pair.gpu },
                .l2 = l2,
                .is_g8i8 = true,
                .slab_pool = pair.gpu.slab_pool,
                .copy_stream = pair.gpu.copy_stream,
                .warm_buf = pair.gpu.warm_buf,
            };
        }
        var pair = try CoreCache.GpuSwapEngine.init(gpa, hot_budget_mib, vram_ceiling_bytes, want_mtp_pin);
        errdefer {
            pair.gpu.deinit(&pair.policy);
            pair.policy.deinit();
        }
        const l2 = try PinnedHostL2Cache.initFormat(gpa, null, false);
        return .{
            .policy = Policy.fromCore(.{ .mxfp4 = pair.policy }),
            .gpu = .{ .mxfp4 = pair.gpu },
            .l2 = l2,
            .is_g8i8 = false,
            .slab_pool = pair.gpu.slab_pool,
            .copy_stream = pair.gpu.copy_stream,
            .warm_buf = pair.gpu.warm_buf,
        };
    }

    /// Drains any pending async transfers and releases all GPU/host cache resources.
    pub fn deinit(self: *ExpertCache) void {
        switch (self.gpu) {
            .mxfp4 => |*g| g.deinit(&self.policy.core.mxfp4),
            .g8i8 => |*g| g.deinit(&self.policy.core.g8i8),
        }
        self.l2.deinit();
        self.policy.deinit();
        self.slab_pool = 0;
    }

    /// Non-blocking poll of both double-buffered async promotion slots; publishes any
    /// finished transfer into `slab_map` immediately (`0.00 ms` stall).
    pub fn pollAsync(self: *ExpertCache) cuda.Error!u32 {
        const published = switch (self.gpu) {
            .mxfp4 => |*g| try g.pollAsync(&self.policy.core.mxfp4),
            .g8i8 => |*g| try g.pollAsync(&self.policy.core.g8i8),
        };
        if (published > 0) self.policy.syncView();
        return published;
    }

    /// Blocks until all in-flight async promotion transfers finish and publishes them.
    pub fn drainAsync(self: *ExpertCache) cuda.Error!void {
        switch (self.gpu) {
            .mxfp4 => |*g| try g.drainAsync(&self.policy.core.mxfp4),
            .g8i8 => |*g| try g.drainAsync(&self.policy.core.g8i8),
        }
        self.policy.syncView();
    }

    /// Polls completed async promotions and launches up to `max_launches` new
    /// non-blocking HtoD swaps from the candidate queue onto `copy_stream`.
    pub fn pumpAsync(
        self: *ExpertCache,
        ckpt: *const Checkpoint,
        compute_stream: cuda.Stream,
        max_launches: u32,
        compute_already_synced: bool,
    ) cuda.Error!u32 {
        const published = switch (self.gpu) {
            .mxfp4 => |*g| try g.pumpAsync(
                &self.policy.core.mxfp4,
                Mxfp4Packer{ .ckpt = ckpt, .l2 = &self.l2 },
                compute_stream,
                max_launches,
                compute_already_synced,
            ),
            .g8i8 => |*g| try g.pumpAsync(
                &self.policy.core.g8i8,
                G8i8Packer{ .ckpt = ckpt, .l2 = &self.l2 },
                compute_stream,
                max_launches,
                compute_already_synced,
            ),
        };
        self.policy.syncView();
        return published;
    }

    /// Synchronous single-expert promotion respecting W-TinyLFU admission & pinning.
    pub fn promoteSync(
        self: *ExpertCache,
        ckpt: *const Checkpoint,
        moe_slot: u8,
        expert_id: u16,
        allow_single_hit: bool,
    ) cuda.Error!bool {
        const ok = switch (self.gpu) {
            .mxfp4 => |*g| try g.promoteSync(
                &self.policy.core.mxfp4,
                Mxfp4Packer{ .ckpt = ckpt, .l2 = &self.l2 },
                moe_slot,
                expert_id,
                allow_single_hit,
            ),
            .g8i8 => |*g| try g.promoteSync(
                &self.policy.core.g8i8,
                G8i8Packer{ .ckpt = ckpt, .l2 = &self.l2 },
                moe_slot,
                expert_id,
                allow_single_hit,
            ),
        };
        self.policy.syncView();
        return ok;
    }

    /// Pipelined double-buffered bulk promotion of an explicit candidate list.
    pub fn promoteListPipelined(
        self: *ExpertCache,
        ckpt: *const Checkpoint,
        compute_stream: cuda.Stream,
        cands: []const Candidate,
        allow_single_hit: bool,
        stop_when_backbone_full: bool,
    ) cuda.Error!u32 {
        const promoted = switch (self.gpu) {
            .mxfp4 => |*g| try g.promoteListPipelined(
                &self.policy.core.mxfp4,
                Mxfp4Packer{ .ckpt = ckpt, .l2 = &self.l2 },
                compute_stream,
                cands,
                allow_single_hit,
                stop_when_backbone_full,
            ),
            .g8i8 => |*g| try g.promoteListPipelined(
                &self.policy.core.g8i8,
                G8i8Packer{ .ckpt = ckpt, .l2 = &self.l2 },
                compute_stream,
                cands,
                allow_single_hit,
                stop_when_backbone_full,
            ),
        };
        self.policy.syncView();
        return promoted;
    }

    /// Pipelined double-buffered bulk warm-start of top prefill experts before decode token 0.
    pub fn warmStartFromPrefill(
        self: *ExpertCache,
        ckpt: *const Checkpoint,
        compute_stream: cuda.Stream,
        max_promote: u32,
        allow_single_hit: bool,
    ) cuda.Error!u32 {
        const promoted = switch (self.gpu) {
            .mxfp4 => |*g| try g.warmStartFromPrefill(
                &self.policy.core.mxfp4,
                Mxfp4Packer{ .ckpt = ckpt, .l2 = &self.l2 },
                compute_stream,
                max_promote,
                allow_single_hit,
            ),
            .g8i8 => |*g| try g.warmStartFromPrefill(
                &self.policy.core.g8i8,
                G8i8Packer{ .ckpt = ckpt, .l2 = &self.l2 },
                compute_stream,
                max_promote,
                allow_single_hit,
            ),
        };
        self.policy.syncView();
        return promoted;
    }

    /// Stages one cold expert into ephemeral PCIe ring slot `ring_pos` and starts async HtoD DMA.
    pub fn stageColdToRing(
        self: *ExpertCache,
        ckpt: *const Checkpoint,
        ring_pos: usize,
        moe_slot: u8,
        expert_id: u16,
        quiet_wait: bool,
    ) cuda.Error!u32 {
        switch (self.gpu) {
            .mxfp4 => |*g| {
                if (self.l2.isEnabled()) {
                    std.debug.assert(ring_pos < self.policy.core.mxfp4.num_ring);
                    if (g.cold_comp_armed[ring_pos]) {
                        try g.copy_stream.waitEvent(g.ev_cold_comp[ring_pos]);
                    }
                    const slab_idx = self.policy.core.mxfp4.ring_slabs[ring_pos];
                    const dst = g.slab_pool + @as(usize, slab_idx) * slab_total_bytes;
                    if ((try self.l2.streamToDevice(dst, ckpt.experts[moe_slot][expert_id], moe_slot, expert_id, g.copy_stream)) != null) {
                        try g.ev_cold_h2d[ring_pos].record(g.copy_stream);
                        return slab_idx;
                    }
                }
                return g.stageColdToRing(
                    &self.policy.core.mxfp4,
                    Mxfp4Packer{ .ckpt = ckpt, .l2 = &self.l2 },
                    ring_pos,
                    moe_slot,
                    expert_id,
                    quiet_wait,
                );
            },
            .g8i8 => |*g| {
                if (self.l2.isEnabled()) {
                    std.debug.assert(ring_pos < self.policy.core.g8i8.num_ring);
                    if (g.cold_comp_armed[ring_pos]) {
                        try g.copy_stream.waitEvent(g.ev_cold_comp[ring_pos]);
                    }
                    const slab_idx = self.policy.core.g8i8.ring_slabs[ring_pos];
                    const dst = g.slab_pool + @as(usize, slab_idx) * g8i8_slab_bytes;
                    if ((try self.l2.streamG8i8ToDevice(dst, ckpt.g8i8_experts.?[moe_slot][expert_id], moe_slot, expert_id, g.copy_stream)) != null) {
                        try g.ev_cold_h2d[ring_pos].record(g.copy_stream);
                        return slab_idx;
                    }
                }
                return g.stageColdToRing(
                    &self.policy.core.g8i8,
                    G8i8Packer{ .ckpt = ckpt, .l2 = &self.l2 },
                    ring_pos,
                    moe_slot,
                    expert_id,
                    quiet_wait,
                );
            },
        }
    }

    /// Makes `compute_stream` wait on the GPU for ring slot `ring_pos`'s HtoD transfer.
    pub fn waitColdRingH2D(self: *const ExpertCache, compute_stream: cuda.Stream, ring_pos: usize) cuda.Error!void {
        return switch (self.gpu) {
            inline else => |*g| g.waitColdRingH2D(compute_stream, ring_pos),
        };
    }

    /// Records completion of GPU compute reading ring slot `ring_pos` on `compute_stream`.
    pub fn recordColdRingComp(self: *ExpertCache, compute_stream: cuda.Stream, ring_pos: usize) cuda.Error!void {
        return switch (self.gpu) {
            inline else => |*g| g.recordColdRingComp(compute_stream, ring_pos),
        };
    }

    /// Directly promotes an already-staged GPU expert slab (`src_dev`) into a free
    /// backbone slab via `copyDtoDAsync` on `compute_stream` (936 GB/s HBM, zero extra
    /// mmap read, repack, or PCIe DMA) and registers `(moe_slot, expert_id)` resident.
    pub fn tryDirectPromoteDtoD(
        self: *ExpertCache,
        src_dev: DevicePtr,
        moe_slot: u8,
        expert_id: u16,
        compute_stream: cuda.Stream,
    ) cuda.Error!bool {
        if (self.slab_pool == 0) return false;
        const slab_idx = self.policy.findFreeSlab(moe_slot, expert_id) orelse return false;
        const slab_bytes: usize = if (self.is_g8i8) g8i8_slab_bytes else slab_total_bytes;
        const dst_dev = self.slab_pool + @as(usize, slab_idx) * slab_bytes;
        try cuda.memory.copyDtoDAsync(dst_dev, src_dev, slab_bytes, compute_stream);
        self.policy.commitFreeSlab(slab_idx, moe_slot, expert_id);
        return true;
    }

    /// Dynamically shrinks or grows the GPU slab pool for `VramArbiter` while preserving
    /// `copy_stream`, write-combined staging buffers, events, and learned W-TinyLFU scores/hits.
    pub fn resizeHotSlabs(
        self: *ExpertCache,
        target_budget_mib: u32,
        vram_ceiling_bytes: u64,
        want_mtp_pin: u32,
        compute_stream: ?cuda.Stream,
    ) (Allocator.Error || cuda.Error)!ResizeResult {
        const res = switch (self.gpu) {
            .mxfp4 => |*g| try g.resizeHotSlabs(
                &self.policy.core.mxfp4,
                target_budget_mib,
                vram_ceiling_bytes,
                want_mtp_pin,
                compute_stream,
            ),
            .g8i8 => |*g| try g.resizeHotSlabs(
                &self.policy.core.g8i8,
                target_budget_mib,
                vram_ceiling_bytes,
                want_mtp_pin,
                compute_stream,
            ),
        };
        self.slab_pool = switch (self.gpu) {
            inline else => |g| g.slab_pool,
        };
        self.cold_ring_cursor = 0;
        self.policy.syncView();
        return res;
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

    // Switch to a new domain prompt: `decayAll(0.5)` + `beginPrefillHistogram` ages stale scores so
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

test "repackG8i8MatrixToSoa SIMD repack is bit-exact for w1 and w2 shapes (#205)" {
    const gpa = std.testing.allocator;
    const Case = struct { rows: usize, blks: usize };
    for ([_]Case{ .{ .rows = 19, .blks = 3 }, .{ .rows = 7, .blks = 16 } }) |tc| {
        const src = try gpa.alloc(u8, tc.rows * tc.blks * 66);
        defer gpa.free(src);
        for (src, 0..) |*b, i| b.* = @truncate(i *% 131 +% 17);

        const codes = try gpa.alloc(u8, tc.rows * tc.blks * 64 + 1);
        defer gpa.free(codes);
        const scales = try gpa.alloc(u8, tc.rows * tc.blks * 2 + 1);
        defer gpa.free(scales);
        // Deliberately test unaligned +1 slice offset to verify alignment safety.
        repackG8i8MatrixToSoa(codes[1..], scales[1..], src.ptr, tc.rows, tc.blks);

        for (0..tc.rows) |r| {
            for (0..tc.blks) |b| {
                const s_off = (r * tc.blks + b) * 66;
                const sc_off = 1 + (r * tc.blks + b) * 2;
                const c_off = 1 + (r * tc.blks + b) * 64;
                try std.testing.expectEqual(src[s_off], scales[sc_off]);
                try std.testing.expectEqual(src[s_off + 1], scales[sc_off + 1]);
                try std.testing.expectEqualSlices(u8, src[s_off + 2 ..][0..64], codes[c_off..][0..64]);
            }
        }
    }
}

test "Two-stage disjoint-set top-2 argmax margin matches exact scalar reference" {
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
