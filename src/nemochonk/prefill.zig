//! High-throughput Batched Prefill (`r = 32..1024`) for NemoChonk-Nano-95B-A7B (`#121`).
//!
//! Combines:
//! - `sm_86` INT8 Tensor Core `IMMA.16832` Q8_0 GEMMs (`gemmQ8Imma32/64Kernel`)
//!   aligning 1-to-1 with NemoChonk's 32-element Q8_0 weight scale blocks
//! - High-occupancy register-resident GDP linear attention (`gdpDeltaPrefillKernel`,
//!   `384` CTAs = `1536` warps, zero snapshots, zero `barSync`)
//! - Exact batched causal NoPE MQA KV-write & attention (`mqaWriteKvBatch` + `mqaAttnPrefill`)
//! - `O(R * 10)` counting-sort CSR deduplication for Shortcut Latent MoE:
//!   - Bounded-VRAM wave-tiled GPU Hot MXFP4 (`mxfp4HotW1Prefill` + `mxfp4HotW2Prefill`)
//!   - Overlapped 8-core AVX2 Cold MXFP4 (`CpuMxfp4Pool.dispatchPrefill`) reading `mmap`
//!     at `1x` DDR4 traffic with dynamic work-stealing and once-per-row L1d unpacking
//! - Thrash-free frequency-prioritized hot-cache promotion
//! - Fast KV-only batched MTP-3 cache population (`prefillForMtpBatched`)

const std = @import("std");
const builtin = @import("builtin");
const log = std.log.scoped(.nemochonk_prefill);
const cuda = @import("cuda");
const engine_mod = @import("engine.zig");
const loader_mod = @import("loader.zig");
const pool_mod = @import("cpu_mxfp4_pool.zig");
const dsa_mod = @import("dsa_indexer.zig");

const has_avx2 = builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const ExpertMmapPtrs = loader_mod.ExpertMmapPtrs;
const ColdPrefillJob = pool_mod.ColdPrefillJob;

const dim = engine_mod.dim;
const vocab_size = engine_mod.vocab_size;
const num_experts = engine_mod.num_experts;
const num_moe_blocks = engine_mod.num_moe_blocks;
const slab_total_bytes = engine_mod.slab_total_bytes;

const eps: f32 = 1e-5;
const routed_scale: f32 = 3.16;
const cold_sentinel: u16 = 0xffff;

/// Default batched prefill chunk size (tokens per forward pass).
pub const default_chunk_size: u32 = 512;
/// Maximum supported prefill chunk size (`2048` tokens fits in `~495 MiB` VRAM scratch).
pub const max_supported_chunk: u32 = 2048;
/// Fixed GPU hot-MoE wave slot cap (`>= max_supported_chunk` so no single expert can overflow!).
const max_hot_wave_slots: u32 = max_supported_chunk;
/// Minimum tokens routed to a cold expert to be eligible for ring-buffered PCIe GPU streaming.
const default_stream_min_cnt: u32 = 8;
/// Number of ring-buffered PCIe streaming slabs (`4 × 3.19 MiB = 12.75 MiB` VRAM).
const num_stream_slabs: usize = 4;

/// Optional visual embedding overrides for multimodal prefill (`#128`).
/// Each occurrence of `image_token_id` (`10`, `[IMG]`) in `prompt_ids` is
/// substituted in order by the next `[3072]` row of `embeds`.
pub const VisionOverride = struct {
    /// Contiguous `[N_img][3072]` F32 projected Pixtral vision embeddings.
    embeds: []const [dim]f32,
    /// Placeholder token ID to replace (`10` = `[IMG]` in Tekken v15).
    image_token_id: u32 = 10,
};

/// Configuration for `prefillBatched`.
pub const PrefillConfig = struct {
    /// Tokens processed per chunk (`1..2048`; `512..2048` recommended for max throughput).
    chunk_size: u32 = default_chunk_size,
    /// Minimum tokens per cold expert to stream over PCIe to GPU (`0` disables PCIe streaming).
    pcie_stream_min_cnt: u32 = default_stream_min_cnt,
    /// When true, synchronizes between stages to populate per-stage GPU timing telemetry.
    profile_stages: bool = false,
    /// When true, also populates `eng.mtp_k_cache` / `eng.mtp_v_cache` for `pos0 .. pos0 + P - 2`
    /// and leaves `target_h[P - 1]` in `eng.d_target_h[0]` ready for `mtp.decodeMtpLoop`.
    populate_mtp: bool = false,
    /// When true, runs `lm_head` + argmax on the final prompt token (`P - 1`).
    compute_last_logits: bool = true,
    /// Optional visual embedding overrides for multimodal prompts (`#128`).
    vision: ?VisionOverride = null,
    /// Optional capture buffer for final token's `[3072]` post-readout `final_norm`.
    capture_final_norm: ?[]f32 = null,
    /// Optional capture buffer for final token's `[262144]` FP32 logits.
    capture_logits: ?[]f32 = null,
    /// Optional per-block `[3 * 3072]` stream captures for the final token of the final chunk.
    capture_block_streams: ?*const [engine_mod.num_blocks]?[]f32 = null,
    /// Optional cooperative cancellation flag polled between prefill chunks (`POST /v1/cancel`).
    cancel_flag: ?*const std.atomic.Value(bool) = null,
};

/// Telemetry returned by `prefillBatched` / `prefillForMtpBatched`.
pub const PrefillStats = struct {
    next_token: u32 = 0,
    max_logit: f32 = 0.0,
    cancelled: bool = false,
    tokens_processed: u32 = 0,
    chunks: u32 = 0,
    hot_experts: u64 = 0,
    cold_experts: u64 = 0,
    uniq_hot: u64 = 0,
    uniq_stream: u64 = 0,
    uniq_cold: u64 = 0,
    promoted: u32 = 0,
    cpu_wait_us: u64 = 0,
    stream_sync_us: u64 = 0,
    stream_memcpy_us: u64 = 0,
    stage_moe_pro_us: u64 = 0,
    stage_gdp_us: u64 = 0,
    stage_mqa_us: u64 = 0,
    stage_ffn_dense_us: u64 = 0,
    stage_hot_moe_us: u64 = 0,
    stage_stream_moe_us: u64 = 0,
    stage_epilogue_us: u64 = 0,
    total_ns: i96 = 0,
};

const PromoteItem = struct { slot: u8, eid: u16, count: u32 };

fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}

/// Reusable GPU + pinned-host + CPU-routing scratch workspace for batched prefill.
/// Lazily allocated on first `prefillBatched` call and freed by `NemoChonkEngine.deinit`.
pub const PrefillWorkspace = struct {
    max_chunk: u32,
    vram_bytes: usize,
    scratch_buf: DevicePtr,

    // Persistent across a block
    d_streams: DevicePtr, // [R * 3 * 3072] F32
    d_x_f32: DevicePtr, // [R * 3072] F32
    d_x_q8: DevicePtr, // [R * 12288] u8 (aligned)
    d_x_sc: DevicePtr, // [R * 384] F32
    d_router_logits: DevicePtr, // [R * 512] F32
    d_top_ids: DevicePtr, // [R * 10] u32
    d_top_weights: DevicePtr, // [R * 10] F32
    d_routed_in: DevicePtr, // [R * 768] F32 (contiguous with top_ids/top_weights!)
    o_rel_top_weights: usize,
    o_rel_routed_in: usize,
    d_routed_in_q8: DevicePtr, // [R * 768] u8
    d_routed_in_sc: DevicePtr, // [R * 24] F32
    d_hot_meta: DevicePtr, // contiguous CSR hot routing tables
    d_hot_slabs: DevicePtr, // [512] u32
    d_hot_offsets: DevicePtr, // [513] u32
    d_hot_masks: DevicePtr, // [R] u32 (bit `k` set iff router slot `k` is hot)
    d_hot_tiles: DevicePtr, // [max_tiles] u32 packed `(s0 << 15) | ((cnt - 1) << 10) | u`
    d_hot_toks: DevicePtr, // [R * 10] u32 (packed `(tok << 4) | kslot`)
    o_rel_hot_offsets: usize,
    o_rel_hot_masks: usize,
    o_rel_hot_tiles: usize,
    o_rel_hot_toks: usize,
    max_hot_tiles: usize,
    hot_meta_bytes: usize,
    d_cpu_acc: DevicePtr, // [R * 768] F32
    d_target_h: DevicePtr, // [(R + 1) * 3072] F32 (slot 0 = prev chunk tail for MTP)
    d_stream_slabs: [num_stream_slabs]DevicePtr, // 4 ring PCIe streaming slabs (`12.75 MiB` persistent)

    // Aliased Section B (Mixer) buffers
    d_q_raw: DevicePtr, // [R * 4096] F32
    d_k_raw: DevicePtr, // [R * 9216] F32
    d_v_raw: DevicePtr, // [R * 4608] F32
    d_gate: DevicePtr, // [R * 1536] F32
    d_decay: DevicePtr, // [R * 24] F32
    d_beta: DevicePtr, // [R * 72] F32
    d_qkv_act: DevicePtr, // [R * 16896] F32
    d_attn_out: DevicePtr, // [R * 4096] F32
    d_mixer_out: DevicePtr, // [R * 3072] F32

    // Aliased Section C (FFN) buffers
    d_ffn_h1: DevicePtr, // [R * 12288] F32
    d_shared_out: DevicePtr, // [R * 3072] F32
    d_routed_out: DevicePtr, // [R * 3072] F32
    d_hot_out: DevicePtr, // [R * 10 * 768] F32 (deterministic per-slot hot + streamed-cold outputs)
    d_hot_h1: DevicePtr, // [max_hot_wave_slots * 4096] F32
    d_hot_h1_q8: DevicePtr, // [max_hot_wave_slots * 4096] u8
    d_hot_h1_sc: DevicePtr, // [max_hot_wave_slots * 128] F32

    // Aliased MTP KV-only buffers
    d_mtp_emb: DevicePtr, // [R * 3072] F32
    d_mtp_res: DevicePtr, // [R * 3072] F32
    d_mtp_k_raw: DevicePtr, // [R * 256] F32
    d_mtp_v_raw: DevicePtr, // [R * 256] F32

    // Pinned host staging buffer partitioned into non-overlapping regions
    host_buf: cuda.memory.HostBuffer,
    h_emb_off: usize,
    h_dtoh_off: usize,
    h_hot_off: usize,
    h_cpu_off: usize,
    h_stream_off: [num_stream_slabs]usize,
    copy_stream: cuda.Stream,
    ev_h2d_done: [num_stream_slabs]cuda.Event,
    ev_comp_done: [num_stream_slabs]cuda.Event,
    h2d_armed: [num_stream_slabs]bool = @splat(false),
    comp_armed: [num_stream_slabs]bool = @splat(false),

    // Host CSR routing scratch (zero per-layer allocations!)
    cold_jobs: [num_experts]ColdPrefillJob = undefined,
    stream_ptrs: [num_experts]ExpertMmapPtrs = undefined,
    tile_starts: [num_experts + 1]u32 = undefined,
    cold_toks: []u16,
    cold_weights: []f32,
    promote_queue: []PromoteItem,

    /// Allocates a prefill workspace sized for chunks up to `max_chunk` tokens,
    /// strictly enforcing `vram_ceiling_bytes`.
    pub fn init(gpa: Allocator, max_chunk: u32, vram_ceiling_bytes: u64) engine_mod.Error!*PrefillWorkspace {
        const r: usize = @intCast(max_chunk);
        var off: usize = 0;
        const alloc_off = struct {
            fn f(cur: *usize, bytes: usize) usize {
                const start = cur.*;
                cur.* = align256(start + bytes);
                return start;
            }
        }.f;

        // Persistent buffers
        const o_streams = alloc_off(&off, r * 3 * dim * 4);
        const o_x_f32 = alloc_off(&off, r * dim * 4);
        const o_x_q8 = alloc_off(&off, r * 12288);
        const o_x_sc = alloc_off(&off, r * (12288 / 32) * 4);
        const o_router_logits = alloc_off(&off, r * num_experts * 4);

        // Contiguous DtoH block: top_ids -> top_weights -> routed_in
        const o_top_ids = alloc_off(&off, r * 10 * 4);
        const o_top_weights = alloc_off(&off, r * 10 * 4);
        const o_routed_in = alloc_off(&off, r * 768 * 4);
        const o_rel_top_weights = o_top_weights - o_top_ids;
        const o_rel_routed_in = o_routed_in - o_top_ids;

        const o_routed_in_q8 = alloc_off(&off, r * 768);
        const o_routed_in_sc = alloc_off(&off, r * 24 * 4);

        // Contiguous HtoD block: hot_slabs -> hot_offsets -> hot_masks -> hot_tiles -> hot_toks
        const max_hot_tiles: usize = num_experts + (r * 10) / 32 + 16;
        const o_hot_slabs = alloc_off(&off, num_experts * 4);
        const o_hot_offsets = alloc_off(&off, (num_experts + 1) * 4);
        const o_hot_masks = alloc_off(&off, r * 4);
        const o_hot_tiles = alloc_off(&off, max_hot_tiles * 4);
        const o_hot_toks = alloc_off(&off, r * 10 * 4);
        const hot_meta_bytes = off - o_hot_slabs;
        const o_rel_hot_offsets = o_hot_offsets - o_hot_slabs;
        const o_rel_hot_masks = o_hot_masks - o_hot_slabs;
        const o_rel_hot_tiles = o_hot_tiles - o_hot_slabs;
        const o_rel_hot_toks = o_hot_toks - o_hot_slabs;

        const o_cpu_acc = alloc_off(&off, r * 768 * 4);
        const o_target_h = alloc_off(&off, (r + 1) * dim * 4);
        var o_stream_slabs: [num_stream_slabs]usize = undefined;
        for (&o_stream_slabs) |*os| os.* = alloc_off(&off, slab_total_bytes);

        // Aliased stage union: max(Mixer, FFN, MTP-KV)
        const union_base = off;

        var u_mix = union_base;
        const o_q_raw = alloc_off(&u_mix, r * 4096 * 4);
        const o_k_raw = alloc_off(&u_mix, r * 9216 * 4);
        const o_v_raw = alloc_off(&u_mix, r * 4608 * 4);
        const o_gate = alloc_off(&u_mix, r * 1536 * 4);
        const o_decay = alloc_off(&u_mix, r * 24 * 4);
        const o_beta = alloc_off(&u_mix, r * 72 * 4);
        const o_qkv_act = alloc_off(&u_mix, r * 16896 * 4);
        const o_attn_out = alloc_off(&u_mix, r * 4096 * 4);
        const o_mixer_out = alloc_off(&u_mix, r * dim * 4);

        var u_ffn = union_base;
        const o_ffn_h1 = alloc_off(&u_ffn, r * 12288 * 4);
        const o_shared_out = alloc_off(&u_ffn, r * dim * 4);
        const o_routed_out = alloc_off(&u_ffn, r * dim * 4);
        const o_hot_out = alloc_off(&u_ffn, r * 10 * 768 * 4);
        const o_hot_h1 = alloc_off(&u_ffn, @as(usize, max_hot_wave_slots) * 4096 * 4);
        const o_hot_h1_q8 = alloc_off(&u_ffn, @as(usize, max_hot_wave_slots) * 4096);
        const o_hot_h1_sc = alloc_off(&u_ffn, @as(usize, max_hot_wave_slots) * 128 * 4);

        var u_mtp = union_base;
        const o_mtp_emb = alloc_off(&u_mtp, r * dim * 4);
        const o_mtp_res = alloc_off(&u_mtp, r * dim * 4);
        const o_mtp_k_raw = alloc_off(&u_mtp, r * 256 * 4);
        const o_mtp_v_raw = alloc_off(&u_mtp, r * 256 * 4);

        const total_vram = @max(u_mix, @max(u_ffn, u_mtp));

        // Strict VRAM ceiling check before allocating GPU scratch!
        const mem = try cuda.memInfo();
        const used_now = mem.total - mem.free;
        if (used_now + total_vram > vram_ceiling_bytes) {
            log.err("prefill workspace ({d} MiB) would exceed VRAM ceiling ({d} + {d} > {d} MiB)", .{
                total_vram / (1024 * 1024),
                used_now / (1024 * 1024),
                total_vram / (1024 * 1024),
                vram_ceiling_bytes / (1024 * 1024),
            });
            return error.VramLimitExceeded;
        }

        const scratch_buf = try cuda.memory.alloc(total_vram);
        errdefer cuda.memory.free(scratch_buf) catch |err| log.warn("prefill scratch free failed: {t}", .{err});

        // Pinned host staging layout
        var h_off: usize = 0;
        const h_emb_off = alloc_off(&h_off, r * dim * 4);
        const h_dtoh_off = alloc_off(&h_off, o_rel_routed_in + r * 768 * 4);
        const h_hot_off = alloc_off(&h_off, hot_meta_bytes);
        const h_cpu_off = alloc_off(&h_off, r * 768 * 4);
        var h_stream_off: [num_stream_slabs]usize = undefined;
        for (&h_stream_off) |*hs| hs.* = alloc_off(&h_off, slab_total_bytes);
        const host_buf = try cuda.memory.allocHost(h_off);
        errdefer cuda.memory.freeHost(host_buf) catch |err| log.warn("prefill host_buf free failed: {t}", .{err});

        const copy_stream = try cuda.Stream.create(.{ .non_blocking = true });
        errdefer copy_stream.destroy() catch |err| log.warn("prefill copy_stream destroy failed: {t}", .{err});

        var ev_h2d_done: [num_stream_slabs]cuda.Event = undefined;
        var ev_comp_done: [num_stream_slabs]cuda.Event = undefined;
        var h2d_inited: usize = 0;
        var comp_inited: usize = 0;
        errdefer {
            for (0..comp_inited) |i| ev_comp_done[i].destroy() catch |err| log.warn("prefill ev_comp destroy failed: {t}", .{err});
            for (0..h2d_inited) |i| ev_h2d_done[i].destroy() catch |err| log.warn("prefill ev_h2d destroy failed: {t}", .{err});
        }
        for (0..num_stream_slabs) |i| {
            ev_h2d_done[i] = try cuda.Event.create(.{ .disable_timing = true });
            h2d_inited = i + 1;
            ev_comp_done[i] = try cuda.Event.create(.{ .disable_timing = true });
            comp_inited = i + 1;
        }

        const cold_toks = try gpa.alloc(u16, r * 10);
        errdefer gpa.free(cold_toks);
        const cold_weights = try gpa.alloc(f32, r * 10);
        errdefer gpa.free(cold_weights);
        const promote_queue = try gpa.alloc(PromoteItem, num_moe_blocks * num_experts);
        errdefer gpa.free(promote_queue);

        const self = try gpa.create(PrefillWorkspace);
        errdefer gpa.destroy(self);

        var d_stream_slabs: [num_stream_slabs]DevicePtr = undefined;
        for (0..num_stream_slabs) |i| d_stream_slabs[i] = scratch_buf + o_stream_slabs[i];

        self.* = .{
            .max_chunk = max_chunk,
            .vram_bytes = total_vram,
            .scratch_buf = scratch_buf,
            .d_streams = scratch_buf + o_streams,
            .d_x_f32 = scratch_buf + o_x_f32,
            .d_x_q8 = scratch_buf + o_x_q8,
            .d_x_sc = scratch_buf + o_x_sc,
            .d_router_logits = scratch_buf + o_router_logits,
            .d_top_ids = scratch_buf + o_top_ids,
            .d_top_weights = scratch_buf + o_top_weights,
            .d_routed_in = scratch_buf + o_routed_in,
            .o_rel_top_weights = o_rel_top_weights,
            .o_rel_routed_in = o_rel_routed_in,
            .d_routed_in_q8 = scratch_buf + o_routed_in_q8,
            .d_routed_in_sc = scratch_buf + o_routed_in_sc,
            .d_hot_meta = scratch_buf + o_hot_slabs,
            .d_hot_slabs = scratch_buf + o_hot_slabs,
            .d_hot_offsets = scratch_buf + o_hot_offsets,
            .d_hot_masks = scratch_buf + o_hot_masks,
            .d_hot_tiles = scratch_buf + o_hot_tiles,
            .d_hot_toks = scratch_buf + o_hot_toks,
            .o_rel_hot_offsets = o_rel_hot_offsets,
            .o_rel_hot_masks = o_rel_hot_masks,
            .o_rel_hot_tiles = o_rel_hot_tiles,
            .o_rel_hot_toks = o_rel_hot_toks,
            .max_hot_tiles = max_hot_tiles,
            .hot_meta_bytes = hot_meta_bytes,
            .d_cpu_acc = scratch_buf + o_cpu_acc,
            .d_target_h = scratch_buf + o_target_h,
            .d_stream_slabs = d_stream_slabs,
            .d_q_raw = scratch_buf + o_q_raw,
            .d_k_raw = scratch_buf + o_k_raw,
            .d_v_raw = scratch_buf + o_v_raw,
            .d_gate = scratch_buf + o_gate,
            .d_decay = scratch_buf + o_decay,
            .d_beta = scratch_buf + o_beta,
            .d_qkv_act = scratch_buf + o_qkv_act,
            .d_attn_out = scratch_buf + o_attn_out,
            .d_mixer_out = scratch_buf + o_mixer_out,
            .d_ffn_h1 = scratch_buf + o_ffn_h1,
            .d_shared_out = scratch_buf + o_shared_out,
            .d_routed_out = scratch_buf + o_routed_out,
            .d_hot_out = scratch_buf + o_hot_out,
            .d_hot_h1 = scratch_buf + o_hot_h1,
            .d_hot_h1_q8 = scratch_buf + o_hot_h1_q8,
            .d_hot_h1_sc = scratch_buf + o_hot_h1_sc,
            .d_mtp_emb = scratch_buf + o_mtp_emb,
            .d_mtp_res = scratch_buf + o_mtp_res,
            .d_mtp_k_raw = scratch_buf + o_mtp_k_raw,
            .d_mtp_v_raw = scratch_buf + o_mtp_v_raw,
            .host_buf = host_buf,
            .h_emb_off = h_emb_off,
            .h_dtoh_off = h_dtoh_off,
            .h_hot_off = h_hot_off,
            .h_cpu_off = h_cpu_off,
            .h_stream_off = h_stream_off,
            .copy_stream = copy_stream,
            .ev_h2d_done = ev_h2d_done,
            .ev_comp_done = ev_comp_done,
            .cold_toks = cold_toks,
            .cold_weights = cold_weights,
            .promote_queue = promote_queue,
        };
        log.info("prefill workspace ready: max_chunk={d}, scratch_vram={d} MiB, pinned_host={d} KiB", .{
            max_chunk,
            total_vram / (1024 * 1024),
            h_off / 1024,
        });
        return self;
    }

    /// Releases GPU scratch, pinned host staging buffer, and CPU routing scratch.
    pub fn deinit(self: *PrefillWorkspace, gpa: Allocator) void {
        gpa.free(self.promote_queue);
        gpa.free(self.cold_weights);
        gpa.free(self.cold_toks);
        for (self.ev_comp_done) |ev| ev.destroy() catch |err| log.warn("prefill ev_comp destroy failed: {t}", .{err});
        for (self.ev_h2d_done) |ev| ev.destroy() catch |err| log.warn("prefill ev_h2d destroy failed: {t}", .{err});
        self.copy_stream.destroy() catch |err| log.warn("prefill copy_stream destroy failed: {t}", .{err});
        cuda.memory.freeHost(self.host_buf) catch |err| log.warn("prefill host_buf free failed: {t}", .{err});
        cuda.memory.free(self.scratch_buf) catch |err| log.warn("prefill scratch free failed: {t}", .{err});
        gpa.destroy(self);
    }
};

fn ensureWorkspace(eng: *NemoChonkEngine, want_chunk: u32) engine_mod.Error!*PrefillWorkspace {
    const capped: u32 = @max(@as(u32, 1), @min(want_chunk, max_supported_chunk));
    try eng.cpu_pool.ensurePrefillCapacity(capped);
    if (eng.prefill_ws) |ws| {
        if (ws.max_chunk >= capped) return ws;
        const next = try PrefillWorkspace.init(eng.gpa, capped, eng.cfg.vram_ceiling_bytes);
        ws.deinit(eng.gpa);
        eng.prefill_ws = next;
        return next;
    }
    const ws = try PrefillWorkspace.init(eng.gpa, capped, eng.cfg.vram_ceiling_bytes);
    eng.prefill_ws = ws;
    return ws;
}

/// Dispatches a Q8_0 dense projection over `n_tok` tokens:
/// `n_tok <= 4` uses warp-coalesced GEMV, `5..32` uses `IMMA.16832 (BM=32)`,
/// and `> 32` uses `IMMA.16832 (BM=64)`.
fn launchGemmQ8(
    eng: *NemoChonkEngine,
    w: DevicePtr,
    x_q8: DevicePtr,
    x_sc: DevicePtr,
    out: DevicePtr,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
    act_mode: u32,
) cuda.Error!void {
    if (n_tok <= 4) {
        return eng.launchGemvQ8Batch(w, x_q8, x_sc, out, n_rows, k_cols, n_tok, act_mode);
    }
    const grid_x = (n_rows + 63) / 64;
    if (n_tok <= 32) {
        try cuda.launch(eng.k.gemm_q8_imma32, .{
            .grid = .{ .x = grid_x, .y = (n_tok + 31) / 32 },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ w, x_q8, x_sc, out, n_rows, k_cols, n_tok, act_mode });
    } else {
        try cuda.launch(eng.k.gemm_q8_imma64, .{
            .grid = .{ .x = grid_x, .y = (n_tok + 63) / 64 },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ w, x_q8, x_sc, out, n_rows, k_cols, n_tok, act_mode });
    }
}

/// `O(R * 10)` counting-sort CSR partition into:
/// - VRAM-Hot GPU experts (`0 .. n_uniq_hot - 1`),
/// - Heavy Cold experts streamed via 2-slab ping-pong PCIe to RTX 3090 (`n_uniq_hot .. n_uniq_hot + n_stream - 1`),
/// - Light Cold experts dispatched immediately to 8-core AVX2 `CpuMxfp4Pool`!
fn routeAndDispatchPrefillMoE(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    moe_slot: u8,
    n_tok: usize,
    free_slabs_at_start: u32,
    pcie_stream_min_cnt: u32,
    top_ids: []const u32,
    top_weights: []const f32,
    routed_in: []const [768]f32,
    promote_len: *usize,
    stats: *PrefillStats,
) cuda.Error!struct { n_uniq_hot: u32, n_stream: u32, n_cold_jobs: usize } {
    // Gentle bounded decay per prefill chunk so multi-chunk prefills of the same
    // prompt do not wipe out chunk 0's scores on chunk 1.
    eng.cache.policy.decaySlot(moe_slot, @min(n_tok, 16));

    // Pass 1: O(R * 10) histogram over 512 experts + W-TinyLFU prefill score accumulation
    var counts: [num_experts]u32 = @splat(0);
    var active_eids: [num_experts]u16 = undefined;
    var n_active: usize = 0;

    for (top_ids[0 .. n_tok * 10], top_weights[0 .. n_tok * 10]) |raw_eid, wt| {
        const eid: u16 = @intCast(raw_eid);
        eng.cache.policy.recordPrefillAccess(moe_slot, eid, wt);
        if (counts[eid] == 0) {
            active_eids[n_active] = eid;
            n_active += 1;
        }
        counts[eid] += 1;
    }

    // Pass 2: Partition active experts into Hot CSR and Cold list (sorted descending by `cnt`)
    const h_base = ws.host_buf[ws.h_hot_off..];
    const h_slabs: []u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[0 .. num_experts * 4]));
    const h_offsets: []u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_offsets..][0 .. (num_experts + 1) * 4]));
    const h_masks: []u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_masks..][0 .. n_tok * 4]));
    const h_tiles: []u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_tiles..][0 .. ws.max_hot_tiles * 4]));
    const h_toks: []u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_toks..][0 .. n_tok * 10 * 4]));

    var is_gpu: [num_experts]bool = @splat(false);
    var cursor: [num_experts]u32 = @splat(0);

    var n_uniq_hot: u32 = 0;
    var gpu_slot_cur: u32 = 0;

    const ColdCand = struct { eid: u16, cnt: u32 };
    var cold_list: [num_experts]ColdCand = undefined;
    var n_cold_total: usize = 0;

    for (active_eids[0..n_active]) |eid| {
        const cnt = counts[eid];
        const slab = eng.cache.policy.slab_map[moe_slot][eid];
        if (slab != cold_sentinel) {
            is_gpu[eid] = true;
            h_slabs[n_uniq_hot] = slab;
            h_offsets[n_uniq_hot] = gpu_slot_cur;
            cursor[eid] = gpu_slot_cur;
            gpu_slot_cur += cnt;
            n_uniq_hot += 1;
        } else {
            cold_list[n_cold_total] = .{ .eid = eid, .cnt = cnt };
            n_cold_total += 1;
        }
    }

    // Sort `cold_list[0..n_cold_total]` descending by `cnt` so:
    // 1. Heaviest cold experts (`cnt >= stream_min_cnt`) can be streamed via PCIe to RTX 3090,
    // 2. Remaining CPU dynamic work-stealing starts heavy experts first,
    // 3. Promotion selects the highest-frequency cold experts!
    if (n_cold_total > 1) {
        for (1..n_cold_total) |i| {
            const key = cold_list[i];
            var j: usize = i;
            while (j > 0 and cold_list[j - 1].cnt < key.cnt) : (j -= 1) {
                cold_list[j] = cold_list[j - 1];
            }
            cold_list[j] = key;
        }
    }

    // Adaptive GPU/CPU cold split: offload heavy cold experts (`cnt >= pcie_stream_min_cnt`)
    // to 4-slab dedicated `copy_stream` PCIe streaming (`~0.55 ms/expert` overlapped with
    // Mixer + Shared + Hot GPU + previous streamed expert's `w1/w2`!) vs 8-core CPU AVX2.
    const effective_pcie_min: u32 = if (eng.cpu_pool.n_workers == 0) 1 else pcie_stream_min_cnt;
    var n_stream: u32 = 0;
    if (effective_pcie_min == 1) {
        // Force ALL cold experts onto GPU PCIe streaming (diagnostic / pure-PCIe mode!)
        for (cold_list[0..n_cold_total]) |c| {
            is_gpu[c.eid] = true;
            const u_idx = n_uniq_hot + n_stream;
            h_slabs[u_idx] = 0;
            h_offsets[u_idx] = gpu_slot_cur;
            cursor[c.eid] = gpu_slot_cur;
            gpu_slot_cur += c.cnt;
            ws.stream_ptrs[n_stream] = eng.ckpt.experts[moe_slot][c.eid];
            n_stream += 1;
        }
    } else if (effective_pcie_min > 1) {
        var rem_cpu_ms: f32 = 0.0;
        for (cold_list[0..n_cold_total]) |c| {
            rem_cpu_ms += 0.085 + 0.015 * @as(f32, @floatFromInt(c.cnt));
        }
        var gpu_stream_ms: f32 = 0.0;
        for (cold_list[0..n_cold_total]) |c| {
            if (c.cnt < effective_pcie_min) break;
            const c_cpu_ms = 0.085 + 0.015 * @as(f32, @floatFromInt(c.cnt));
            const next_gpu_ms = gpu_stream_ms + 0.44;
            if (next_gpu_ms > rem_cpu_ms - c_cpu_ms) break;
            gpu_stream_ms = next_gpu_ms;
            rem_cpu_ms -= c_cpu_ms;
            is_gpu[c.eid] = true;
            const u_idx = n_uniq_hot + n_stream;
            h_slabs[u_idx] = 0; // relative to `d_stream_slabs[slot]`
            h_offsets[u_idx] = gpu_slot_cur;
            cursor[c.eid] = gpu_slot_cur;
            gpu_slot_cur += c.cnt;
            ws.stream_ptrs[n_stream] = eng.ckpt.experts[moe_slot][c.eid];
            n_stream += 1;
        }
    }
    const n_gpu_total = n_uniq_hot + n_stream;
    h_offsets[n_gpu_total] = gpu_slot_cur;

    // Build flat 32-token IMMA tile descriptors for all GPU experts (`0 .. n_gpu_total - 1`)
    var tile_cur: u32 = 0;
    for (0..n_gpu_total) |u_idx| {
        ws.tile_starts[u_idx] = tile_cur;
        const s_beg = h_offsets[u_idx];
        const s_end = h_offsets[u_idx + 1];
        var s = s_beg;
        while (s < s_end) {
            const cnt: u32 = @min(@as(u32, 32), s_end - s);
            h_tiles[tile_cur] = (s << 15) | ((cnt - 1) << 10) | @as(u32, @intCast(u_idx));
            tile_cur += 1;
            s += cnt;
        }
    }
    ws.tile_starts[n_gpu_total] = tile_cur;

    const n_cold_cpu = n_cold_total - n_stream;
    var cold_slot_cur: u32 = 0;
    for (0..n_cold_cpu) |i| {
        const c = cold_list[n_stream + i];
        const ptrs = eng.ckpt.experts[moe_slot][c.eid];
        ws.cold_jobs[i] = .{
            .w1_q = ptrs.w1_q,
            .w1_s = ptrs.w1_s,
            .w2_q = ptrs.w2_q,
            .w2_s = ptrs.w2_s,
            .offset = cold_slot_cur,
            .count = c.cnt,
        };
        cursor[c.eid] = cold_slot_cur;
        cold_slot_cur += c.cnt;
    }

    // Pass 3: O(R * 10) scatter into GPU (Hot + Streamed-Cold) and CPU Cold CSR flat arrays
    for (0..n_tok) |tok| {
        const tok_u32: u32 = @intCast(tok);
        const tok_u16: u16 = @intCast(tok);
        const base = tok * 10;
        var hot_mask: u32 = 0;
        for (0..10) |ki| {
            const eid: u16 = @intCast(top_ids[base + ki]);
            const wt = top_weights[base + ki];
            const pos = cursor[eid];
            cursor[eid] = pos + 1;
            if (is_gpu[eid]) {
                h_toks[pos] = (tok_u32 << 4) | @as(u32, @intCast(ki));
                hot_mask |= (@as(u32, 1) << @as(u5, @intCast(ki)));
            } else {
                ws.cold_toks[pos] = tok_u16;
                ws.cold_weights[pos] = wt;
            }
        }
        h_masks[tok] = hot_mask;
    }

    // Frequency-prioritized, thrash-free promotion candidates (already sorted descending by `cnt`!)
    if (eng.cfg.enable_promotion and eng.num_slabs > 0 and n_cold_total > 0) {
        const per_layer_cap: usize = if (free_slabs_at_start > 0)
            @max(@as(usize, 1), @as(usize, free_slabs_at_start) / num_moe_blocks)
        else
            4;
        const min_cnt: u32 = if (free_slabs_at_start > 0) 1 else 4;
        const take = @min(n_cold_total, per_layer_cap);
        for (0..take) |i| {
            if (cold_list[i].cnt < min_cnt) break;
            if (promote_len.* < ws.promote_queue.len) {
                ws.promote_queue[promote_len.*] = .{
                    .slot = moe_slot,
                    .eid = cold_list[i].eid,
                    .count = cold_list[i].cnt,
                };
                promote_len.* += 1;
            }
        }
    }

    const vram_hot_slots = h_offsets[n_uniq_hot];
    const all_cold_slots = (gpu_slot_cur - vram_hot_slots) + cold_slot_cur;
    stats.hot_experts += vram_hot_slots;
    stats.cold_experts += all_cold_slots;
    stats.uniq_hot += n_uniq_hot;
    stats.uniq_stream += n_stream;
    stats.uniq_cold += n_cold_cpu;
    eng.total_hot += vram_hot_slots;
    eng.total_cold += all_cold_slots;

    // DISPATCH CPU COLD EXPERTS IMMEDIATELY — OVERLAPS WITH ATTENTION + SHARED + HOT GPU + STREAMED COLD!
    if (n_cold_cpu > 0) {
        eng.cpu_pool.dispatchPrefill(
            routed_in,
            ws.cold_jobs[0..n_cold_cpu],
            ws.cold_toks[0..cold_slot_cur],
            ws.cold_weights[0..cold_slot_cur],
        );
    }

    // Upload Hot + Streamed-Cold CSR tables in ONE async HtoD DMA!
    if (n_gpu_total > 0) {
        const upload_bytes = ws.o_rel_hot_toks + @as(usize, gpu_slot_cur) * 4;
        try cuda.memory.copyHtoDAsync(ws.d_hot_meta, ws.host_buf[ws.h_hot_off..][0..upload_bytes], eng.stream);
    }

    return .{
        .n_uniq_hot = n_uniq_hot,
        .n_stream = n_stream,
        .n_cold_jobs = n_cold_cpu,
    };
}

/// Non-temporal streaming copy (`vmovntdq`) into 32-byte aligned pinned staging RAM:
/// eliminates Read-For-Ownership DDR4 reads (`-25%` DDR4 traffic) and prevents evicting
/// `CpuMxfp4Pool`'s `h1_q`/`x_q` working set from the shared 16 MiB L3 cache!
fn memcpyNonTemporal(dst: []u8, src: [*]const u8) void {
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

/// Stages one cold expert `s` into pinned host ring slot `s & 3` and enqueues
/// async HtoD DMA on the dedicated `ws.copy_stream` (overlapped with `eng.stream` compute!).
fn stageAndCopyColdExpert(eng: *NemoChonkEngine, ws: *PrefillWorkspace, s: usize, stats: *PrefillStats) cuda.Error!void {
    const slot = s & (num_stream_slabs - 1);
    if (ws.h2d_armed[slot]) {
        const ts0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        try ws.ev_h2d_done[slot].synchronize();
        const ts1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        if (ts1 > ts0) stats.stream_sync_us += @intCast(@divTrunc(ts1 - ts0, 1000));
    }
    const w1q_len: usize = 4096 * 384;
    const w1s_len: usize = 4096 * 24;
    const w2q_len: usize = 768 * 2048;
    const w2s_len: usize = 768 * 128;
    const dst = ws.host_buf[ws.h_stream_off[slot]..][0..slab_total_bytes];
    const ptrs = ws.stream_ptrs[s];
    const tm0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    memcpyNonTemporal(dst[0..w1q_len], ptrs.w1_q);
    memcpyNonTemporal(dst[w1q_len..][0..w1s_len], ptrs.w1_s);
    memcpyNonTemporal(dst[w1q_len + w1s_len ..][0..w2q_len], ptrs.w2_q);
    memcpyNonTemporal(dst[w1q_len + w1s_len + w2q_len ..][0..w2s_len], ptrs.w2_s);
    const tm1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    if (tm1 > tm0) stats.stream_memcpy_us += @intCast(@divTrunc(tm1 - tm0, 1000));

    if (ws.comp_armed[slot]) {
        try ws.copy_stream.waitEvent(ws.ev_comp_done[slot]);
    }
    try cuda.memory.copyHtoDAsync(ws.d_stream_slabs[slot], dst, ws.copy_stream);
    try ws.ev_h2d_done[slot].record(ws.copy_stream);
    ws.h2d_armed[slot] = true;
}

/// Streams `n_stream` heavy cold experts via 4-slab ring PCIe DMA on `ws.copy_stream`
/// overlapped with `mxfp4HotW1/W2Prefill` on `eng.stream` AND CPU `CpuMxfp4Pool`!
/// Assumes the first `min(4, n_stream)` experts were already pre-staged before Mixer!
fn launchStreamedColdExperts(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    n_tok: u32,
    n_uniq_hot: u32,
    n_stream: u32,
    stats: *PrefillStats,
) cuda.Error!void {
    if (n_stream == 0) return;

    const h_base = ws.host_buf[ws.h_hot_off..];
    const h_offsets: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_offsets..][0 .. (num_experts + 1) * 4]));

    for (0..n_stream) |s| {
        const slot = s & (num_stream_slabs - 1);
        try eng.stream.waitEvent(ws.ev_h2d_done[slot]);

        const d_slab = ws.d_stream_slabs[slot];
        const u: u32 = n_uniq_hot + @as(u32, @intCast(s));
        const slot_base = h_offsets[u];
        const n_slots = h_offsets[u + 1] - slot_base;

        if (n_tok > 4) {
            const t_start = ws.tile_starts[u];
            const n_tiles = ws.tile_starts[u + 1] - t_start;
            const d_tiles = ws.d_hot_tiles + @as(usize, t_start) * 4;
            try cuda.launch(eng.k.mxfp4_hot_w1_imma, .{
                .grid = .{ .x = 64, .y = n_tiles },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ d_slab, ws.d_hot_slabs, d_tiles, ws.d_hot_toks, ws.d_routed_in_q8, ws.d_routed_in_sc, ws.d_hot_h1, slot_base });

            try eng.launchQuantQ8(ws.d_hot_h1, ws.d_hot_h1_q8, ws.d_hot_h1_sc, n_slots * 4096);

            try cuda.launch(eng.k.mxfp4_hot_w2_imma, .{
                .grid = .{ .x = 12, .y = n_tiles },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ d_slab, ws.d_hot_slabs, d_tiles, ws.d_hot_toks, ws.d_hot_h1_q8, ws.d_hot_h1_sc, ws.d_hot_out, slot_base });
        } else {
            try cuda.launch(eng.k.mxfp4_hot_w1_prefill, .{
                .grid = .{ .x = 1024, .y = 1 },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ d_slab, ws.d_hot_slabs, ws.d_hot_offsets, ws.d_hot_toks, ws.d_routed_in_q8, ws.d_routed_in_sc, ws.d_hot_h1, u, slot_base });

            try eng.launchQuantQ8(ws.d_hot_h1, ws.d_hot_h1_q8, ws.d_hot_h1_sc, n_slots * 4096);

            try cuda.launch(eng.k.mxfp4_hot_w2_prefill, .{
                .grid = .{ .x = 192, .y = 1 },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ d_slab, ws.d_hot_slabs, ws.d_hot_offsets, ws.d_hot_toks, ws.d_hot_h1_q8, ws.d_hot_h1_sc, ws.d_hot_out, u, slot_base });
        }

        try ws.ev_comp_done[slot].record(eng.stream);
        ws.comp_armed[slot] = true;

        if (s + num_stream_slabs < n_stream) {
            try stageAndCopyColdExpert(eng, ws, s + num_stream_slabs, stats);
        }
    }
}

/// Launches wave-tiled GPU Hot-Expert MXFP4 `w1 -> quant -> w2` bounded to
/// `max_hot_wave_slots` slots per wave (`IMMA.16832` Tensor Cores for `n_tok > 4`,
/// bit-exact `dp4a` GEMV for `n_tok <= 4`).
fn launchHotMoePrefillWaves(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    n_tok: u32,
    n_uniq_hot: u32,
) cuda.Error!void {
    if (n_uniq_hot == 0) return;

    const h_base = ws.host_buf[ws.h_hot_off..];
    const h_offsets: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_offsets..][0 .. (num_experts + 1) * 4]));

    var u_start: u32 = 0;
    while (u_start < n_uniq_hot) {
        const slot_base = h_offsets[u_start];
        var u_end = u_start + 1;
        while (u_end < n_uniq_hot and (h_offsets[u_end + 1] - slot_base) <= max_hot_wave_slots) {
            u_end += 1;
        }
        const n_wave_u = u_end - u_start;
        const n_wave_slots = h_offsets[u_end] - slot_base;

        if (n_tok > 4) {
            const t_start = ws.tile_starts[u_start];
            const n_wave_tiles = ws.tile_starts[u_end] - t_start;
            const d_tiles = ws.d_hot_tiles + @as(usize, t_start) * 4;
            try cuda.launch(eng.k.mxfp4_hot_w1_imma, .{
                .grid = .{ .x = 64, .y = n_wave_tiles },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ eng.slab_pool, ws.d_hot_slabs, d_tiles, ws.d_hot_toks, ws.d_routed_in_q8, ws.d_routed_in_sc, ws.d_hot_h1, slot_base });

            try eng.launchQuantQ8(ws.d_hot_h1, ws.d_hot_h1_q8, ws.d_hot_h1_sc, n_wave_slots * 4096);

            try cuda.launch(eng.k.mxfp4_hot_w2_imma, .{
                .grid = .{ .x = 12, .y = n_wave_tiles },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ eng.slab_pool, ws.d_hot_slabs, d_tiles, ws.d_hot_toks, ws.d_hot_h1_q8, ws.d_hot_h1_sc, ws.d_hot_out, slot_base });
        } else {
            try cuda.launch(eng.k.mxfp4_hot_w1_prefill, .{
                .grid = .{ .x = 1024, .y = n_wave_u },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ eng.slab_pool, ws.d_hot_slabs, ws.d_hot_offsets, ws.d_hot_toks, ws.d_routed_in_q8, ws.d_routed_in_sc, ws.d_hot_h1, u_start, slot_base });

            try eng.launchQuantQ8(ws.d_hot_h1, ws.d_hot_h1_q8, ws.d_hot_h1_sc, n_wave_slots * 4096);

            try cuda.launch(eng.k.mxfp4_hot_w2_prefill, .{
                .grid = .{ .x = 192, .y = n_wave_u },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ eng.slab_pool, ws.d_hot_slabs, ws.d_hot_offsets, ws.d_hot_toks, ws.d_hot_h1_q8, ws.d_hot_h1_sc, ws.d_hot_out, u_start, slot_base });
        }

        u_start = u_end;
    }
}

fn fillEmbedChunk(
    eng: *const NemoChonkEngine,
    tokens: []const u32,
    emb_dst: [][dim]f32,
    vis_opt: ?VisionOverride,
    vis_cursor: *usize,
) void {
    if (vis_opt) |vis| {
        for (tokens, 0..) |tid, t| {
            if (tid == vis.image_token_id and vis_cursor.* < vis.embeds.len) {
                emb_dst[t] = vis.embeds[vis_cursor.*];
                vis_cursor.* += 1;
            } else {
                eng.ckpt.lookupEmbedF32(tid, &emb_dst[t]);
            }
        }
    } else {
        for (tokens, 0..) |tid, t| eng.ckpt.lookupEmbedF32(tid, &emb_dst[t]);
    }
}

/// Fast batched KV-only MTP-3 cache population for positions `mtp_pos0 .. mtp_pos0 + m_tok - 1`.
fn mtpPopulateKvChunk(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    tokens: []const u32,
    d_h_in: DevicePtr,
    mtp_pos0: u32,
    vis_opt: ?VisionOverride,
    vis_start: usize,
) cuda.Error!void {
    const m_tok = tokens.len;
    if (m_tok == 0) return;
    const m_u32: u32 = @intCast(m_tok);
    const mtp = eng.ckpt.mtp;

    const emb_dst: [][dim]f32 = @alignCast(std.mem.bytesAsSlice([dim]f32, ws.host_buf[ws.h_emb_off..][0 .. m_tok * dim * 4]));
    var mtp_vis_cur = vis_start;
    fillEmbedChunk(eng, tokens, emb_dst, vis_opt, &mtp_vis_cur);
    try cuda.memory.copyHtoDAsync(ws.d_mtp_emb, ws.host_buf[ws.h_emb_off..][0 .. m_tok * dim * 4], eng.stream);

    try cuda.launch(eng.k.mtp_input_prep, .{
        .grid = .{ .x = m_u32, .y = 2 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ ws.d_mtp_emb, d_h_in, mtp.norm_e, mtp.norm_h, ws.d_x_q8, ws.d_x_sc, eps });
    try launchGemmQ8(eng, mtp.linear, ws.d_x_q8, ws.d_x_sc, ws.d_mtp_res, dim, dim * 2, m_u32, 0);

    try cuda.launch(eng.k.rms_norm_q8_batch, .{
        .grid = .{ .x = m_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ ws.d_mtp_res, ws.d_mtp_res, ws.d_mtp_res, mtp.attn_norm, ws.d_x_f32, ws.d_x_q8, ws.d_x_sc, @as(u32, 0), eps });
    try launchGemmQ8(eng, mtp.wk, ws.d_x_q8, ws.d_x_sc, ws.d_mtp_k_raw, 256, dim, m_u32, 0);
    try launchGemmQ8(eng, mtp.wv, ws.d_x_q8, ws.d_x_sc, ws.d_mtp_v_raw, 256, dim, m_u32, 0);
    try eng.dsa_state.writeMqaKv(eng, ws.d_mtp_k_raw, ws.d_mtp_v_raw, eng.mtp_k_cache, eng.mtp_v_cache, mtp_pos0, m_u32);
    // Also populate MTP DSA indexer K cache (slot 8) so MTP works seamlessly past ctx > 2048!
    try launchGemmQ8(eng, mtp.indexer.wk_wproj, ws.d_x_q8, ws.d_x_sc, ws.d_mtp_k_raw, dsa_mod.head_dim + dsa_mod.n_heads, dim, m_u32, 0);
    try cuda.launch(eng.dsa_k.prep_qk_write_cache_batch, .{
        .grid = .{ .x = m_u32 },
        .block = .{ .x = 128 },
        .stream = eng.stream,
    }, .{
        ws.d_mtp_k_raw,
        ws.d_mtp_emb,
        mtp.indexer.k_ln_w,
        mtp.indexer.k_ln_b,
        eng.dsa_state.layerKCacheQ8(dsa_mod.mtp_slot),
        eng.dsa_state.layerKCacheSc(dsa_mod.mtp_slot),
        ws.d_mtp_emb + m_tok * 512 * 4,
        ws.d_mtp_v_raw,
        mtp_pos0,
        dsa_mod.norm_eps,
    });
}

/// Runs fast batched prefill over `prompt_ids` starting at `pos0`, processing chunks
/// of up to `cfg.chunk_size` tokens (`IMMA.16832` dense GEMMs + register-resident GDP
/// + exact causal MQA + overlapped GPU-Hot / CPU-AVX2 Shortcut MoE).
pub fn prefillBatched(
    eng: *NemoChonkEngine,
    prompt_ids: []const u32,
    pos0: u32,
    cfg: PrefillConfig,
) engine_mod.Error!PrefillStats {
    if (prompt_ids.len == 0) return .{};
    if (@as(usize, pos0) + prompt_ids.len > eng.cfg.max_ctx) return error.ContextFull;

    const t0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    try eng.cache.drainAsync();
    const chunk_cap: u32 = @max(@as(u32, 1), @min(cfg.chunk_size, max_supported_chunk));
    const ws = try ensureWorkspace(eng, @intCast(@min(prompt_ids.len, chunk_cap)));

    var stats = PrefillStats{};
    var offset: usize = 0;
    var vision_cursor: usize = 0;
    if (eng.cfg.enable_promotion and eng.num_slabs > 0) {
        eng.cache.policy.beginPrefillHistogram();
    }

    while (offset < prompt_ids.len) {
        if (cfg.cancel_flag) |flag| {
            if (flag.load(.acquire)) {
                stats.cancelled = true;
                break;
            }
        }
        const n_tok: usize = @min(@as(usize, chunk_cap), prompt_ids.len - offset);
        const r_u32: u32 = @intCast(n_tok);
        const chunk_pos0: u32 = pos0 + @as(u32, @intCast(offset));
        const is_last_chunk = (offset + n_tok == prompt_ids.len);
        const chunk_toks = prompt_ids[offset .. offset + n_tok];

        const free_slabs_at_start: u32 = eng.cache.policy.freeBackboneSlabs();
        var promote_len: usize = 0;

        // 1. CPU mmap embeddings (with optional Pixtral visual substitutions) -> pinned async HtoD -> GPU 3-stream broadcast
        const chunk_vis_start = vision_cursor;
        const emb_dst: [][dim]f32 = @alignCast(std.mem.bytesAsSlice([dim]f32, ws.host_buf[ws.h_emb_off..][0 .. n_tok * dim * 4]));
        fillEmbedChunk(eng, chunk_toks, emb_dst, cfg.vision, &vision_cursor);
        try cuda.memory.copyHtoDAsync(ws.d_x_f32, ws.host_buf[ws.h_emb_off..][0 .. n_tok * dim * 4], eng.stream);
        try cuda.launch(eng.k.embed_broadcast_prefill, .{
            .grid = .{ .x = 12, .y = r_u32 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ ws.d_x_f32, ws.d_streams });

        // 2. Run all 40 decoder blocks
        for (eng.ckpt.blocks, 0..) |bw, bi| {
            const sp = bw.spec;
            var n_uniq_hot: u32 = 0;
            var n_stream: u32 = 0;
            var n_cold_jobs: usize = 0;
            errdefer if (n_cold_jobs > 0) {
                _ = eng.cpu_pool.waitPrefill();
            };

            // --- A. Shortcut MoE Prologue (PRE-attention!) -> dispatch CPU cold experts EARLY ---
            if (sp.ffn == .moe) {
                const tp0 = if (cfg.profile_stages) std.Io.Clock.awake.now(eng.io).nanoseconds else 0;
                try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
                    .grid = .{ .x = r_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ ws.d_streams, bw.moe_ffn.shortcut_read_logit, bw.moe_ffn.shortcut_norm, ws.d_x_f32, ws.d_x_q8, ws.d_x_sc, eps });

                try launchGemmQ8(eng, bw.moe_ffn.gate, ws.d_x_q8, ws.d_x_sc, ws.d_router_logits, 512, dim, r_u32, 0);
                try cuda.launch(eng.k.router_topk_batch, .{
                    .grid = .{ .x = r_u32 },
                    .block = .{ .x = 512 },
                    .stream = eng.stream,
                }, .{ ws.d_router_logits, bw.moe_ffn.router_biases, ws.d_top_ids, ws.d_top_weights, routed_scale });
                try launchGemmQ8(eng, bw.moe_ffn.down_proj, ws.d_x_q8, ws.d_x_sc, ws.d_routed_in, 768, dim, r_u32, 0);
                try eng.launchQuantQ8(ws.d_routed_in, ws.d_routed_in_q8, ws.d_routed_in_sc, r_u32 * 768);

                const rin_bytes = n_tok * 768 * 4;
                const dtoh_bytes = ws.o_rel_routed_in + rin_bytes;
                try cuda.memory.copyDtoHAsync(ws.host_buf[ws.h_dtoh_off..][0..dtoh_bytes], ws.d_top_ids, eng.stream);
                try eng.stream.synchronize();

                const d_base = ws.host_buf[ws.h_dtoh_off..];
                const top_ids: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, d_base[0 .. n_tok * 10 * 4]));
                const top_wts: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, d_base[ws.o_rel_top_weights..][0 .. n_tok * 10 * 4]));
                const routed_in: []const [768]f32 = @alignCast(std.mem.bytesAsSlice([768]f32, d_base[ws.o_rel_routed_in..][0..rin_bytes]));

                const route = try routeAndDispatchPrefillMoE(
                    eng,
                    ws,
                    sp.moe_slot,
                    n_tok,
                    free_slabs_at_start,
                    cfg.pcie_stream_min_cnt,
                    top_ids,
                    top_wts,
                    routed_in,
                    &promote_len,
                    &stats,
                );
                n_uniq_hot = route.n_uniq_hot;
                n_stream = route.n_stream;
                n_cold_jobs = route.n_cold_jobs;

                // Pre-stage up to 4 heavy cold experts onto `ws.copy_stream` RIGHT NOW so
                // PCIe DMA overlaps with the entire GDP/MQA Mixer + Shared FFN + Hot GPU MoE!
                const prefill_n = @min(@as(usize, n_stream), num_stream_slabs);
                for (0..prefill_n) |s| {
                    try stageAndCopyColdExpert(eng, ws, s, &stats);
                }
                if (cfg.profile_stages) {
                    const tp1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    if (tp1 > tp0) stats.stage_moe_pro_us += @intCast(@divTrunc(tp1 - tp0, 1000));
                }
            }

            // --- B. Mixer (GDP linear attention or NoPE MQA) ---
            const tm_0 = if (cfg.profile_stages) std.Io.Clock.awake.now(eng.io).nanoseconds else 0;
            try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
                .grid = .{ .x = r_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ ws.d_streams, bw.attn_read_logit, bw.attn_norm, ws.d_x_f32, ws.d_x_q8, ws.d_x_sc, eps });

            if (sp.mixer == .gdp) {
                try launchGemmQ8(eng, bw.gdp.wq, ws.d_x_q8, ws.d_x_sc, ws.d_q_raw, 3072, dim, r_u32, 0);
                try launchGemmQ8(eng, bw.gdp.wk, ws.d_x_q8, ws.d_x_sc, ws.d_k_raw, 9216, dim, r_u32, 0);
                try launchGemmQ8(eng, bw.gdp.wv, ws.d_x_q8, ws.d_x_sc, ws.d_v_raw, 4608, dim, r_u32, 0);
                try launchGemmQ8(eng, bw.gdp.wo_gate, ws.d_x_q8, ws.d_x_sc, ws.d_gate, 1536, dim, r_u32, 0);
                try launchGemmQ8(eng, bw.gdp.w_decay, ws.d_x_q8, ws.d_x_sc, ws.d_decay, 24, dim, r_u32, 0);
                try launchGemmQ8(eng, bw.gdp.w_beta, ws.d_x_q8, ws.d_x_sc, ws.d_beta, 72, dim, r_u32, 0);

                const conv_ptr = eng.gdp_conv_state + @as(usize, sp.mixer_slot) * 16896 * 3 * 4;
                const ssm_ptr = eng.gdp_ssm_state + @as(usize, sp.mixer_slot) * 24 * 64 * 128 * 4;

                try cuda.launch(eng.k.gdp_conv_silu_prefill, .{
                    .grid = .{ .x = 66 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ ws.d_q_raw, ws.d_k_raw, ws.d_v_raw, conv_ptr, bw.gdp.conv_w, ws.d_qkv_act, r_u32 });

                try cuda.launch(eng.k.gdp_delta_prefill, .{
                    .grid = .{ .x = 24, .y = 16 },
                    .block = .{ .x = 128 },
                    .stream = eng.stream,
                }, .{ ws.d_qkv_act, ws.d_decay, ws.d_beta, bw.gdp.a_log, bw.gdp.dt_bias, ssm_ptr, ws.d_attn_out, r_u32 });

                try cuda.launch(eng.k.gdp_o_norm_q8, .{
                    .grid = .{ .x = 24, .y = r_u32 },
                    .block = .{ .x = 64 },
                    .stream = eng.stream,
                }, .{ ws.d_attn_out, ws.d_gate, bw.gdp.o_norm, ws.d_x_q8, ws.d_x_sc, eps });
                try launchGemmQ8(eng, bw.gdp.wo, ws.d_x_q8, ws.d_x_sc, ws.d_mixer_out, dim, 1536, r_u32, 0);
            } else {
                const kc_ptr = eng.mqa_k_cache + @as(usize, sp.mixer_slot) * eng.mqa_kv_layer_stride;
                const vc_ptr = eng.mqa_v_cache + @as(usize, sp.mixer_slot) * eng.mqa_kv_layer_stride;

                if (eng.kv_mode == .f16 and chunk_pos0 + r_u32 <= dsa_mod.topk) {
                    // Populate DSA indexer K cache (int8) in 2 batched launches before wq overwrites d_q_raw
                    try launchGemmQ8(eng, bw.mqa.indexer.wk_wproj, ws.d_x_q8, ws.d_x_sc, ws.d_q_raw, dsa_mod.head_dim + dsa_mod.n_heads, dim, r_u32, 0);
                    try cuda.launch(eng.dsa_k.prep_qk_write_cache_batch, .{
                        .grid = .{ .x = r_u32 },
                        .block = .{ .x = 128 },
                        .stream = eng.stream,
                    }, .{
                        ws.d_q_raw,
                        ws.d_attn_out,
                        bw.mqa.indexer.k_ln_w,
                        bw.mqa.indexer.k_ln_b,
                        eng.dsa_state.layerKCacheQ8(sp.mixer_slot),
                        eng.dsa_state.layerKCacheSc(sp.mixer_slot),
                        ws.d_mixer_out,
                        ws.d_k_raw,
                        chunk_pos0,
                        dsa_mod.norm_eps,
                    });

                    try launchGemmQ8(eng, bw.mqa.wq, ws.d_x_q8, ws.d_x_sc, ws.d_q_raw, 4096, dim, r_u32, 0);
                    try launchGemmQ8(eng, bw.mqa.wk, ws.d_x_q8, ws.d_x_sc, ws.d_k_raw, 256, dim, r_u32, 0);
                    try launchGemmQ8(eng, bw.mqa.wv, ws.d_x_q8, ws.d_x_sc, ws.d_v_raw, 256, dim, r_u32, 0);

                    try cuda.launch(eng.k.mqa_write_kv_batch, .{
                        .grid = .{ .x = r_u32 },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ ws.d_k_raw, ws.d_v_raw, kc_ptr, vc_ptr, chunk_pos0 });
                    try cuda.launch(eng.k.mqa_attn_prefill, .{
                        .grid = .{ .x = 2, .y = r_u32 },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ ws.d_q_raw, ws.d_k_raw, ws.d_v_raw, kc_ptr, vc_ptr, ws.d_attn_out, chunk_pos0 });
                } else {
                    // Compact Q8_0 KV and/or sparse DSA top-2048 path (`ctx > 2048` up to `1M`!)
                    try launchGemmQ8(eng, bw.mqa.wq, ws.d_x_q8, ws.d_x_sc, ws.d_q_raw, 4096, dim, r_u32, 0);
                    try launchGemmQ8(eng, bw.mqa.wk, ws.d_x_q8, ws.d_x_sc, ws.d_k_raw, 256, dim, r_u32, 0);
                    try launchGemmQ8(eng, bw.mqa.wv, ws.d_x_q8, ws.d_x_sc, ws.d_v_raw, 256, dim, r_u32, 0);

                    var st: usize = 0;
                    const r_len: usize = @intCast(r_u32);
                    while (st < r_len) {
                        const sub: usize = @min(engine_mod.max_batch, r_len - st);
                        const sub_u32: u32 = @intCast(sub);
                        const sub_pos = chunk_pos0 + @as(u32, @intCast(st));
                        const use_sparse = try eng.dsa_state.scoreAndSelectTopK(
                            eng,
                            bw.mqa.indexer,
                            sp.mixer_slot,
                            ws.d_x_f32 + st * dim * 4,
                            ws.d_x_q8 + st * dim,
                            ws.d_x_sc + st * (dim / 32) * 4,
                            sub_pos,
                            sub_u32,
                        );
                        try eng.dsa_state.runMqaAttention(
                            eng,
                            ws.d_q_raw + st * 4096 * 4,
                            ws.d_k_raw + st * 256 * 4,
                            ws.d_v_raw + st * 256 * 4,
                            kc_ptr,
                            vc_ptr,
                            ws.d_attn_out + st * 4096 * 4,
                            sub_pos,
                            sub_u32,
                            use_sparse,
                        );
                        st += sub;
                    }
                }

                try eng.launchQuantQ8(ws.d_attn_out, ws.d_x_q8, ws.d_x_sc, r_u32 * 4096);
                try launchGemmQ8(eng, bw.mqa.wo, ws.d_x_q8, ws.d_x_sc, ws.d_mixer_out, dim, 4096, r_u32, 0);
            }

            try cuda.launch(eng.k.wide_write_batch, .{
                .grid = .{ .x = 12, .y = r_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ ws.d_streams, ws.d_mixer_out, ws.d_mixer_out, bw.attn_write_logit, bw.attn_ret_logit, @as(u32, 0) });
            if (cfg.profile_stages) {
                try eng.stream.synchronize();
                const tm_1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                if (tm_1 > tm_0) {
                    const dt: u64 = @intCast(@divTrunc(tm_1 - tm_0, 1000));
                    if (sp.mixer == .gdp) stats.stage_gdp_us += dt else stats.stage_mqa_us += dt;
                }
            }

            // --- C. FFN (Dense or Shared + Wave-Tiled Hot GPU MoE + CPU Cold MoE join) ---
            if (sp.ffn == .dense) {
                const tf0 = if (cfg.profile_stages) std.Io.Clock.awake.now(eng.io).nanoseconds else 0;
                try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
                    .grid = .{ .x = r_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ ws.d_streams, bw.dense_ffn.read_logit, bw.dense_ffn.norm, ws.d_x_f32, ws.d_x_q8, ws.d_x_sc, eps });
                try launchGemmQ8(eng, bw.dense_ffn.w1, ws.d_x_q8, ws.d_x_sc, ws.d_ffn_h1, 12288, dim, r_u32, 1);
                try eng.launchQuantQ8(ws.d_ffn_h1, ws.d_x_q8, ws.d_x_sc, r_u32 * 12288);
                try launchGemmQ8(eng, bw.dense_ffn.w2, ws.d_x_q8, ws.d_x_sc, ws.d_shared_out, dim, 12288, r_u32, 0);
                try cuda.launch(eng.k.wide_write_batch, .{
                    .grid = .{ .x = 12, .y = r_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ ws.d_streams, ws.d_shared_out, ws.d_shared_out, bw.dense_ffn.write_logit, bw.dense_ffn.ret_logit, @as(u32, 0) });
                if (cfg.profile_stages) {
                    try eng.stream.synchronize();
                    const tf1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    if (tf1 > tf0) stats.stage_ffn_dense_us += @intCast(@divTrunc(tf1 - tf0, 1000));
                }
            } else if (sp.ffn == .moe) {
                const tf0 = if (cfg.profile_stages) std.Io.Clock.awake.now(eng.io).nanoseconds else 0;
                try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
                    .grid = .{ .x = r_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ ws.d_streams, bw.moe_ffn.ffn_read_logit, bw.moe_ffn.ffn_norm, ws.d_x_f32, ws.d_x_q8, ws.d_x_sc, eps });
                try launchGemmQ8(eng, bw.moe_ffn.shared_w1, ws.d_x_q8, ws.d_x_sc, ws.d_ffn_h1, 4096, dim, r_u32, 1);
                try eng.launchQuantQ8(ws.d_ffn_h1, ws.d_x_q8, ws.d_x_sc, r_u32 * 4096);
                try launchGemmQ8(eng, bw.moe_ffn.shared_w2, ws.d_x_q8, ws.d_x_sc, ws.d_shared_out, dim, 4096, r_u32, 0);
                if (cfg.profile_stages) {
                    try eng.stream.synchronize();
                    const tf1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    if (tf1 > tf0) stats.stage_ffn_dense_us += @intCast(@divTrunc(tf1 - tf0, 1000));
                }

                // GPU Hot-Cache MXFP4 experts + 4-slab ring streamed heavy cold experts
                // (all running concurrently with CPU AVX2 light cold experts!)
                const th0 = if (cfg.profile_stages) std.Io.Clock.awake.now(eng.io).nanoseconds else 0;
                if (n_uniq_hot > 0) {
                    try launchHotMoePrefillWaves(eng, ws, r_u32, n_uniq_hot);
                }
                if (cfg.profile_stages) {
                    try eng.stream.synchronize();
                    const th1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    if (th1 > th0) stats.stage_hot_moe_us += @intCast(@divTrunc(th1 - th0, 1000));
                }
                const ts_0 = if (cfg.profile_stages) std.Io.Clock.awake.now(eng.io).nanoseconds else 0;
                if (n_stream > 0) {
                    try launchStreamedColdExperts(eng, ws, r_u32, n_uniq_hot, n_stream, &stats);
                }
                if (cfg.profile_stages) {
                    try eng.stream.synchronize();
                    const ts_1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    if (ts_1 > ts_0) stats.stage_stream_moe_us += @intCast(@divTrunc(ts_1 - ts_0, 1000));
                }

                // Join CPU cold experts
                const had_cpu_cold: u32 = if (n_cold_jobs > 0) 1 else 0;
                if (n_cold_jobs > 0) {
                    const t_w0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    const cpu_acc = eng.cpu_pool.waitPrefill();
                    const t_w1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    if (t_w1 > t_w0) stats.cpu_wait_us += @intCast(@divTrunc(t_w1 - t_w0, 1000));
                    n_cold_jobs = 0;
                    const cpu_bytes = n_tok * 768 * 4;
                    @memcpy(ws.host_buf[ws.h_cpu_off..][0..cpu_bytes], std.mem.sliceAsBytes(cpu_acc));
                    try cuda.memory.copyHtoDAsync(ws.d_cpu_acc, ws.host_buf[ws.h_cpu_off..][0..cpu_bytes], eng.stream);
                }

                const te0 = if (cfg.profile_stages) std.Io.Clock.awake.now(eng.io).nanoseconds else 0;
                try cuda.launch(eng.k.routed_epilogue_prefill, .{
                    .grid = .{ .x = r_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ ws.d_hot_out, ws.d_hot_masks, ws.d_top_weights, ws.d_cpu_acc, bw.moe_ffn.latent_norm, ws.d_x_q8, ws.d_x_sc, @as(u32, if (n_uniq_hot + n_stream > 0) 1 else 0), had_cpu_cold, eps });
                try launchGemmQ8(eng, bw.moe_ffn.up_proj, ws.d_x_q8, ws.d_x_sc, ws.d_routed_out, dim, 768, r_u32, 0);
                try cuda.launch(eng.k.wide_write_batch, .{
                    .grid = .{ .x = 12, .y = r_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ ws.d_streams, ws.d_routed_out, ws.d_shared_out, bw.moe_ffn.ffn_write_logit, bw.moe_ffn.ffn_ret_logit, @as(u32, 1) });
                if (cfg.profile_stages) {
                    try eng.stream.synchronize();
                    const te1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    if (te1 > te0) stats.stage_epilogue_us += @intCast(@divTrunc(te1 - te0, 1000));
                }
            }

            if (is_last_chunk) {
                if (cfg.capture_block_streams) |cbs| {
                    if (cbs[bi]) |dst| {
                        try eng.stream.synchronize();
                        const last_st = ws.d_streams + (n_tok - 1) * 3 * dim * 4;
                        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), last_st);
                    }
                }
            }
        }

        // 3. Optional batched MTP KV cache population for this chunk (KV-only, < 0.1 ms/chunk!)
        if (cfg.populate_mtp) {
            const d_cur_h = ws.d_target_h + dim * 4;
            try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
                .grid = .{ .x = r_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ ws.d_streams, eng.ckpt.wide_readout_logit, eng.ckpt.final_norm, d_cur_h, ws.d_x_q8, ws.d_x_sc, eps });

            if (offset == 0) {
                if (n_tok > 1) {
                    const skip0: usize = if (cfg.vision) |v| (if (prompt_ids[0] == v.image_token_id) 1 else 0) else 0;
                    try mtpPopulateKvChunk(eng, ws, prompt_ids[1..n_tok], d_cur_h, chunk_pos0, cfg.vision, chunk_vis_start + skip0);
                }
            } else {
                try mtpPopulateKvChunk(eng, ws, chunk_toks, ws.d_target_h, chunk_pos0 - 1, cfg.vision, chunk_vis_start);
            }

            const d_last_h = d_cur_h + (n_tok - 1) * dim * 4;
            if (!is_last_chunk) {
                try cuda.memory.copyDtoDAsync(ws.d_target_h, d_last_h, dim * 4, eng.stream);
            } else {
                try cuda.memory.copyDtoDAsync(eng.d_target_h, d_last_h, dim * 4, eng.stream);
            }
        }

        // 4. Final token readout + LM Head + GPU Argmax (ONLY on the last token of the final chunk!)
        if (is_last_chunk and (cfg.compute_last_logits or cfg.capture_final_norm != null or cfg.capture_logits != null)) {
            const last_streams = ws.d_streams + (n_tok - 1) * 3 * dim * 4;
            try cuda.launch(eng.k.wide_read_norm_q8, .{
                .grid = .{ .x = 1 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ last_streams, eng.ckpt.wide_readout_logit, eng.ckpt.final_norm, eng.d_target_h, eng.d_x_q8, eng.d_x_sc, eps });

            if (cfg.compute_last_logits or cfg.capture_logits != null) {
                try eng.launchGemvQ8Batch(eng.ckpt.lm_head, eng.d_x_q8, eng.d_x_sc, eng.d_logits, vocab_size, dim, 1, 0);
                try cuda.launch(eng.k.argmax_stage1, .{
                    .grid = .{ .x = 256 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ eng.d_logits, eng.d_am_val, eng.d_am_idx, @as(u32, vocab_size) });
                try cuda.launch(eng.k.argmax_stage2, .{
                    .grid = .{ .x = 1 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ eng.d_am_val, eng.d_am_idx, eng.d_best_id, eng.d_best_val });
            }

            try eng.stream.synchronize();

            if (cfg.compute_last_logits or cfg.capture_logits != null) {
                var best_id: [1]u32 = undefined;
                var best_val: [1]f32 = undefined;
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&best_id), eng.d_best_id);
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&best_val), eng.d_best_val);
                stats.next_token = best_id[0];
                stats.max_logit = best_val[0];
            }
            if (cfg.capture_final_norm) |dst| {
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), eng.d_target_h);
            }
            if (cfg.capture_logits) |dst| {
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), eng.d_logits);
            }
        } else if (is_last_chunk) {
            try eng.stream.synchronize();
        }

        // 5. Layer-balanced W-TinyLFU prefill warm-start promotion:
        //    - While free slabs remain (`free_slabs_at_start > 0`), bulk-fill empty slabs synchronously.
        //    - Once full (`free_slabs_at_start == 0`) with `async_promotion` enabled, enqueue the
        //      top prefill candidates into the zero-stall async queue on the last chunk instead of
        //      synchronously thrashing PCIe for 1.2–25 s on every turn (`#134`).
        if (eng.cfg.enable_promotion and eng.num_slabs > 0 and promote_len > 0) {
            if (free_slabs_at_start > 0 or !eng.cfg.async_promotion) {
                const limit: usize = if (eng.cfg.max_promote_per_token == 0)
                    promote_len
                else
                    @min(promote_len, @as(usize, eng.cfg.max_promote_per_token) * n_tok);
                const cands = eng.cache.warm_buf[0..limit];
                for (ws.promote_queue[0..limit], 0..) |item, i| {
                    cands[i] = .{ .slot = item.slot, .eid = item.eid, .score = @floatFromInt(item.count) };
                }
                stats.promoted += try eng.cache.promoteListPipelined(
                    &eng.ckpt,
                    eng.stream,
                    cands,
                    free_slabs_at_start > 0,
                    free_slabs_at_start > 0,
                );
                eng.syncSlabTelemetry();
            } else if (is_last_chunk) {
                const enq_lim = @min(promote_len, @as(usize, 64));
                for (ws.promote_queue[0..enq_lim]) |item| {
                    eng.cache.policy.enqueueCandidate(item.slot, item.eid);
                }
            }
        }

        stats.tokens_processed += r_u32;
        stats.chunks += 1;
        offset += n_tok;
    }

    const t1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    stats.total_ns = t1 - t0;
    return stats;
}

/// Convenience wrapper for multimodal batched prefill: replaces each occurrence of
/// `image_token_id` (`10`) in `prompt_ids` with the corresponding `[3072]` row from
/// `vision_embeds` across both target backbone and MTP KV caches (`#128`).
pub fn prefillTokensWithVision(
    eng: *NemoChonkEngine,
    prompt_ids: []const u32,
    pos0: u32,
    vision_embeds: []const [dim]f32,
    image_token_id: u32,
    cfg: PrefillConfig,
) engine_mod.Error!PrefillStats {
    var mm_cfg = cfg;
    mm_cfg.vision = .{
        .embeds = vision_embeds,
        .image_token_id = image_token_id,
    };
    return prefillBatched(eng, prompt_ids, pos0, mm_cfg);
}

/// Batched drop-in replacement for `mtp.prefillForMtp`: prefills `prompt_ids` through
/// the 40-block target model AND populates the 1-layer MTP KV cache (`0 .. P - 2`),
/// leaving `eng.d_target_h[0]` holding `target_h[P - 1]` and returning `PrefillStats`
/// (with `next_token = pred[P - 1]`) ready for `mtp.decodeMtpLoop`!
pub fn prefillForMtpBatched(
    eng: *NemoChonkEngine,
    prompt_ids: []const u32,
    chunk_size: u32,
) engine_mod.Error!PrefillStats {
    return prefillBatched(eng, prompt_ids, 0, .{
        .chunk_size = chunk_size,
        .populate_mtp = true,
        .compute_last_logits = true,
    });
}
