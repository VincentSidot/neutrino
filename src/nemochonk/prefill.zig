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
const log = std.log.scoped(.nemochonk_prefill);
const cuda = @import("cuda");
const engine_mod = @import("engine.zig");
const loader_mod = @import("loader.zig");
const cache_mod = @import("expert_cache.zig");
const pool_mod = @import("cpu_mxfp4_pool.zig");
const dsa_mod = @import("dsa_indexer.zig");
const dflash_hooks = @import("dflash_hooks.zig");
const prefill_super = @import("prefill_super.zig");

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
const cold_sentinel: u16 = 0xffff;

/// Default batched prefill chunk size (tokens per forward pass).
pub const default_chunk_size: u32 = 512;
/// Maximum supported super-chunk size (`8192` tokens, sub-batched Mixer/Dense at `1024`, `#139`).
pub const max_supported_chunk: u32 = 8192;
/// Maximum sub-batch width for Mixer (GDP/MQA), Dense/Shared FFN, Prologue, Epilogue, and MTP-KV (`#139`).
pub const sub_batch_cap: u32 = 1024;
/// Fixed GPU hot-MoE wave slot cap (`2048` slots = `41 MiB`; tile-chunked so even a single
/// expert receiving `> 2048` tokens out of `8192` never overflows!).
pub const max_hot_wave_slots: u32 = 2048;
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

/// Optional GPU tap sink populated during `prefillBatched` for DFlash-2 context KV (`#151`).
pub const DFlashTapSink = struct {
    ctx: *anyopaque,
    /// Caller-owned GPU buffer `[5, max_tokens, dim]` FP32 (`5 * max_tokens * 3072 * 4` B).
    taps_dev: DevicePtr,
    /// Maximum tokens captured per chunk (`prefillBatched` caps chunk size to `max_tokens`).
    max_tokens: u32,
    /// Invoked once per chunk after block 39 (with `eng.stream` synchronized) so the caller
    /// can ingest `[5]DevicePtr` (each `[n_tok, dim]` FP32) into `DFlash2Engine`.
    onChunkFn: *const fn (
        ctx: *anyopaque,
        tap_ptrs: [dflash_hooks.num_taps]DevicePtr,
        n_tok: u32,
        start_pos: u32,
    ) cuda.Error!void,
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
    /// Optional per-chunk progress callback invoked after each chunk completes (`#134`).
    onChunkFn: ?*const fn (ctx: *anyopaque, done_tokens: u32, total_tokens: u32) void = null,
    /// Opaque user context pointer passed to `onChunkFn`.
    on_chunk_ctx: ?*anyopaque = null,
    /// Optional DFlash-2 prefill tap capture sink (`#151`).
    dflash_taps: ?DFlashTapSink = null,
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
    sub_cap: u32,
    vram_bytes: usize,
    scratch_buf: DevicePtr,

    // Persistent across a block (sized for `max_chunk` = up to `8192`, `#139`)
    d_streams: DevicePtr, // [R * 3 * 3072] F32
    d_x_f32: DevicePtr, // [sub_cap * 3072] F32
    d_x_q8: DevicePtr, // [sub_cap * 12288] u8 (aligned)
    d_x_sc: DevicePtr, // [sub_cap * 384] F32
    d_router_logits: DevicePtr, // [sub_cap * 512] F32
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
    d_prev_target_h: DevicePtr, // [3072] F32 (persistent 12 KiB tail for MTP across sub-batches/chunks)
    d_target_h: DevicePtr, // [(sub_cap + 1) * 3072] F32 (aliased inside `u_mtp`)
    d_stream_slabs: [num_stream_slabs]DevicePtr, // 4 ring PCIe streaming slabs (`12.75 MiB` persistent)

    // Aliased Section B (Mixer) buffers (sized for `sub_cap <= 1024`)
    d_q_raw: DevicePtr, // [sub_cap * 4096] F32
    d_k_raw: DevicePtr, // [sub_cap * 9216] F32
    d_v_raw: DevicePtr, // [sub_cap * 4608] F32
    d_gate: DevicePtr, // [sub_cap * 1536] F32
    d_decay: DevicePtr, // [sub_cap * 24] F32
    d_beta: DevicePtr, // [sub_cap * 72] F32
    d_qkv_act: DevicePtr, // [sub_cap * 16896] F32
    d_attn_out: DevicePtr, // [sub_cap * 4096] F32
    d_mixer_out: DevicePtr, // [sub_cap * 3072] F32

    // Aliased Section C (FFN) buffers (`d_hot_out` sized for `R`; dense/shared/hot_h1 aliased & sub-batched!)
    d_ffn_h1: DevicePtr, // [sub_cap * 12288] F32
    d_shared_out: DevicePtr, // [sub_cap * 3072] F32
    d_routed_out: DevicePtr, // [sub_cap * 3072] F32
    d_hot_out: DevicePtr, // [R * 10 * 768] F32 (deterministic per-slot hot + streamed-cold outputs)
    d_hot_h1: DevicePtr, // [max_hot_wave_slots * 4096] F32
    d_hot_h1_q8: DevicePtr, // [max_hot_wave_slots * 4096] u8
    d_hot_h1_sc: DevicePtr, // [max_hot_wave_slots * 128] F32

    // Aliased MTP KV-only buffers (sized for `sub_cap <= 1024`)
    d_mtp_emb: DevicePtr, // [sub_cap * 3072] F32
    d_mtp_res: DevicePtr, // [sub_cap * 3072] F32
    d_mtp_k_raw: DevicePtr, // [sub_cap * 256] F32
    d_mtp_v_raw: DevicePtr, // [sub_cap * 256] F32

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
    stream_eids: [num_experts]u16 = undefined,
    tile_starts: [num_experts + 1]u32 = undefined,
    cold_toks: []u16,
    cold_weights: []f32,
    promote_queue: []PromoteItem,

    /// Allocates a prefill workspace sized for chunks up to `max_chunk` tokens,
    /// strictly enforcing `vram_ceiling_bytes`.
    pub fn init(gpa: Allocator, max_chunk: u32, vram_ceiling_bytes: u64) engine_mod.Error!*PrefillWorkspace {
        const r: usize = @intCast(max_chunk);
        const sub_cap: u32 = @min(max_chunk, sub_batch_cap);
        const s: usize = @intCast(sub_cap);
        var off: usize = 0;
        const alloc_off = struct {
            fn f(cur: *usize, bytes: usize) usize {
                const start = cur.*;
                cur.* = align256(start + bytes);
                return start;
            }
        }.f;

        // Persistent buffers (super-chunk `R` for streams + compact MoE latent; `sub_cap` for dense scratch)
        const o_streams = alloc_off(&off, r * 3 * dim * 4);
        const o_x_f32 = alloc_off(&off, s * dim * 4);
        const o_x_q8 = alloc_off(&off, s * 12288);
        const o_x_sc = alloc_off(&off, s * (12288 / 32) * 4);
        const o_router_logits = alloc_off(&off, s * num_experts * 4);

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
        const o_prev_target_h = alloc_off(&off, dim * 4);
        var o_stream_slabs: [num_stream_slabs]usize = undefined;
        for (&o_stream_slabs) |*os| os.* = alloc_off(&off, slab_total_bytes);

        // Aliased stage union: max(Mixer[sub], FFN[hot_out(R) + max(dense/shared(sub), hot_wave)], MTP[sub])
        const union_base = off;

        var u_mix = union_base;
        const o_q_raw = alloc_off(&u_mix, s * 4096 * 4);
        const o_k_raw = alloc_off(&u_mix, s * 9216 * 4);
        const o_v_raw = alloc_off(&u_mix, s * 4608 * 4);
        const o_gate = alloc_off(&u_mix, s * 1536 * 4);
        const o_decay = alloc_off(&u_mix, s * 24 * 4);
        const o_beta = alloc_off(&u_mix, s * 72 * 4);
        const o_qkv_act = alloc_off(&u_mix, s * 16896 * 4);
        const o_attn_out = alloc_off(&u_mix, s * 4096 * 4);
        const o_mixer_out = alloc_off(&u_mix, s * dim * 4);

        var u_ffn = union_base;
        const o_hot_out = alloc_off(&u_ffn, r * 10 * 768 * 4);
        // Sub-union inside FFN: Hot/Streamed MoE wave (`hot_h1*`) never overlaps with Dense/Shared+Epilogue (`ffn_h1/shared/routed`)!
        var u_ffn_dense = u_ffn;
        const o_ffn_h1 = alloc_off(&u_ffn_dense, s * 12288 * 4);
        const o_shared_out = alloc_off(&u_ffn_dense, s * dim * 4);
        const o_routed_out = alloc_off(&u_ffn_dense, s * dim * 4);

        var u_ffn_wave = u_ffn;
        const o_hot_h1 = alloc_off(&u_ffn_wave, @as(usize, max_hot_wave_slots) * 4096 * 4);
        const o_hot_h1_q8 = alloc_off(&u_ffn_wave, @as(usize, max_hot_wave_slots) * 4096);
        const o_hot_h1_sc = alloc_off(&u_ffn_wave, @as(usize, max_hot_wave_slots) * 128 * 4);
        u_ffn = @max(u_ffn_dense, u_ffn_wave);

        var u_mtp = union_base;
        const o_target_h = alloc_off(&u_mtp, (s + 1) * dim * 4);
        const o_mtp_emb = alloc_off(&u_mtp, s * dim * 4);
        const o_mtp_res = alloc_off(&u_mtp, s * dim * 4);
        const o_mtp_k_raw = alloc_off(&u_mtp, s * 256 * 4);
        const o_mtp_v_raw = alloc_off(&u_mtp, s * 256 * 4);

        const total_vram = @max(u_mix, @max(u_ffn, u_mtp));

        // Strict VRAM ceiling check before allocating GPU scratch!
        const mem = try cuda.memInfo();
        const used_now = mem.total - mem.free;
        if (used_now + total_vram > vram_ceiling_bytes) {
            log.warn("prefill workspace chunk={d} ({d} MiB) exceeds VRAM ceiling ({d} + {d} > {d} MiB)", .{
                max_chunk,
                total_vram / (1024 * 1024),
                used_now / (1024 * 1024),
                total_vram / (1024 * 1024),
                vram_ceiling_bytes / (1024 * 1024),
            });
            return error.VramLimitExceeded;
        }

        const scratch_buf = try cuda.memory.alloc(total_vram);
        errdefer cuda.memory.free(scratch_buf) catch |err| log.warn("prefill scratch free failed: {t}", .{err});

        // Pinned host staging layout (`h_emb_off` sized for `sub_cap`)
        var h_off: usize = 0;
        const h_emb_off = alloc_off(&h_off, s * dim * 4);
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
            .sub_cap = sub_cap,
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
            .d_prev_target_h = scratch_buf + o_prev_target_h,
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
    if (eng.prefill_ws) |ws| {
        if (ws.max_chunk >= capped) {
            try eng.cpu_pool.ensurePrefillCapacity(ws.max_chunk);
            return ws;
        }
        ws.deinit(eng.gpa);
        eng.prefill_ws = null;
    }
    // Gracefully step down super-chunk size if remaining VRAM headroom is tight (`#139`).
    var try_chunk: u32 = capped;
    while (true) {
        if (PrefillWorkspace.init(eng.gpa, try_chunk, eng.cfg.vram_ceiling_bytes)) |ws| {
            errdefer ws.deinit(eng.gpa);
            try eng.cpu_pool.ensurePrefillCapacity(try_chunk);
            eng.prefill_ws = ws;
            return ws;
        } else |err| {
            if (err != error.VramLimitExceeded or try_chunk <= 512) return err;
            try_chunk = @max(@as(u32, 512), try_chunk / 2);
        }
    }
}

/// Dispatches a Q8_0 dense projection over `n_tok` tokens:
/// `n_tok <= 4` uses warp-coalesced GEMV, `5..32` uses `IMMA.16832 (BM=32)`,
/// and `> 32` uses `IMMA.16832 (BM=64)`.
pub fn launchGemmQ8(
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
            ws.stream_eids[n_stream] = c.eid;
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
            // Empirically calibrated on RTX 3090 (`#138`/`#139`): `0.28 ms` on pinned L2 hit,
            // `0.58 ms` on unpinned mmap pack+DMA so 8-core CPU and PCIe finish together!
            const slab_pcie_ms: f32 = if (eng.cache.l2.lookup(moe_slot, c.eid) != null) 0.28 else 0.58;
            const next_gpu_ms = gpu_stream_ms + slab_pcie_ms;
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
            ws.stream_eids[n_stream] = c.eid;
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
        if (eng.ckpt.is_g8i8) {
            const g8p = eng.ckpt.g8i8_experts.?[moe_slot][c.eid];
            ws.cold_jobs[i] = .{
                .w1_q = g8p.w1,
                .w1_s = g8p.w1,
                .w2_q = g8p.w2,
                .w2_s = g8p.w2,
                .offset = cold_slot_cur,
                .count = c.cnt,
            };
        } else {
            const ptrs = eng.ckpt.experts[moe_slot][c.eid];
            ws.cold_jobs[i] = .{
                .w1_q = ptrs.w1_q,
                .w1_s = ptrs.w1_s,
                .w2_q = ptrs.w2_q,
                .w2_s = ptrs.w2_s,
                .offset = cold_slot_cur,
                .count = c.cnt,
            };
        }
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

/// Stages one cold expert `s` onto `ws.copy_stream` (overlapped with `eng.stream` compute!).
/// Fast-paths via `eng.cache.l2` (`#138`, zero-CPU `12.54 GB/s` direct pinned DMA) when enabled.
fn stageAndCopyColdExpert(eng: *NemoChonkEngine, ws: *PrefillWorkspace, moe_slot: u8, s: usize, stats: *PrefillStats) cuda.Error!void {
    const slot = s & (num_stream_slabs - 1);
    // Zero-CPU direct DMA fast-path if already resident in pinned L2 (`#138`), without
    // polluting L2 with one-shot cold prefill experts!
    if (eng.cache.l2.lookup(moe_slot, ws.stream_eids[s])) |pinned| {
        eng.cache.l2.hits += 1;
        if (ws.comp_armed[slot]) {
            try ws.copy_stream.waitEvent(ws.ev_comp_done[slot]);
        }
        try cuda.memory.copyHtoDAsync(ws.d_stream_slabs[slot], pinned, ws.copy_stream);
        try ws.ev_h2d_done[slot].record(ws.copy_stream);
        ws.h2d_armed[slot] = false;
        return;
    }
    if (ws.h2d_armed[slot]) {
        const ts0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        try ws.ev_h2d_done[slot].synchronize();
        const ts1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        if (ts1 > ts0) stats.stream_sync_us += @intCast(@divTrunc(ts1 - ts0, 1000));
    }
    const dst = ws.host_buf[ws.h_stream_off[slot]..][0..slab_total_bytes];
    const ptrs = ws.stream_ptrs[s];
    if (ws.comp_armed[slot]) {
        try ws.copy_stream.waitEvent(ws.ev_comp_done[slot]);
    }
    const tm0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    if (eng.ckpt.is_g8i8) {
        try cache_mod.streamPackG8i8ExpertHtoD(
            ws.d_stream_slabs[slot],
            dst[0..loader_mod.g8i8_slab_bytes],
            eng.ckpt.g8i8_experts.?[moe_slot][ws.stream_eids[s]],
            ws.copy_stream,
        );
    } else {
        // 4-chunk pipelined pack + async HtoD DMA so PCIe Copy Engine starts after 768 KiB!
        try cache_mod.streamPackExpertHtoD(ws.d_stream_slabs[slot], dst, ptrs, ws.copy_stream);
    }
    const tm1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    if (tm1 > tm0) stats.stream_memcpy_us += @intCast(@divTrunc(tm1 - tm0, 1000));
    try ws.ev_h2d_done[slot].record(ws.copy_stream);
    ws.h2d_armed[slot] = true;
}

/// Launches tile-chunked `IMMA.16832` MXFP4 `w1 -> quant -> w2` across `h_tiles[t_beg..t_end]`
/// bounded strictly to `<= max_hot_wave_slots` (`2048`) slots per wave (`#139` safe even at `R = 8192`).
fn launchImmaTileWaves(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    slab_pool: DevicePtr,
    h_tiles: []const u32,
    t_beg_all: u32,
    t_end_all: u32,
) cuda.Error!void {
    var t_cur: u32 = t_beg_all;
    while (t_cur < t_end_all) {
        const first_desc = h_tiles[t_cur];
        const slot_base: u32 = first_desc >> 15;
        var t_next: u32 = t_cur + 1;
        var wave_end: u32 = slot_base + (((first_desc >> 10) & 0x1f) + 1);
        while (t_next < t_end_all) {
            const d = h_tiles[t_next];
            const end_s = (d >> 15) + (((d >> 10) & 0x1f) + 1);
            if (end_s - slot_base > max_hot_wave_slots) break;
            wave_end = end_s;
            t_next += 1;
        }
        const n_wave_tiles = t_next - t_cur;
        const n_wave_slots = wave_end - slot_base;
        const d_tiles = ws.d_hot_tiles + @as(usize, t_cur) * 4;

        try cuda.launch(eng.k.mxfp4_hot_w1_imma, .{
            .grid = .{ .x = 64, .y = n_wave_tiles },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ slab_pool, ws.d_hot_slabs, d_tiles, ws.d_hot_toks, ws.d_routed_in_q8, ws.d_routed_in_sc, ws.d_hot_h1, slot_base });

        try eng.launchQuantQ8(ws.d_hot_h1, ws.d_hot_h1_q8, ws.d_hot_h1_sc, n_wave_slots * 4096);

        try cuda.launch(eng.k.mxfp4_hot_w2_imma, .{
            .grid = .{ .x = 12, .y = n_wave_tiles },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ slab_pool, ws.d_hot_slabs, d_tiles, ws.d_hot_toks, ws.d_hot_h1_q8, ws.d_hot_h1_sc, ws.d_hot_out, slot_base });

        t_cur = t_next;
    }
}

/// One bounded CSR expert wave slice (`slot_limit - slot_base <= max_hot_wave_slots`).
pub const ExpertWave = struct {
    u_base: u32,
    n_u: u32,
    slot_base: u32,
    slot_limit: u32,
};

/// Slices CSR expert ranges `offsets[u_cur .. u_end_all]` into waves strictly
/// bounded to `<= max_wave_slots` slots so `d_hot_h1*` never overflows even when
/// a single expert receives `> 2048` tokens in a `2049..8192`-token super-chunk (`#168`).
pub fn nextPrefillWave(
    offsets: []const u32,
    u_end_all: u32,
    u_cur: *u32,
    slot_cur: *u32,
    max_wave_slots: u32,
) ?ExpertWave {
    while (u_cur.* < u_end_all) {
        const exp_end = offsets[u_cur.* + 1];
        if (slot_cur.* >= exp_end) {
            u_cur.* += 1;
            if (u_cur.* < u_end_all) slot_cur.* = offsets[u_cur.*];
            continue;
        }
        const slot_base = slot_cur.*;
        const u_base = u_cur.*;
        if (exp_end - slot_base > max_wave_slots) {
            const limit = slot_base + max_wave_slots;
            slot_cur.* = limit;
            return .{ .u_base = u_base, .n_u = 1, .slot_base = slot_base, .slot_limit = limit };
        }
        var u_end = u_base + 1;
        while (u_end < u_end_all and (offsets[u_end + 1] - slot_base) <= max_wave_slots) {
            u_end += 1;
        }
        const limit = offsets[u_end];
        u_cur.* = u_end;
        slot_cur.* = limit;
        return .{ .u_base = u_base, .n_u = u_end - u_base, .slot_base = slot_base, .slot_limit = limit };
    }
    return null;
}

/// Launches `w1 -> quant -> w2` across CSR experts `[u_beg .. u_end_all)` using
/// `slab_pool` with every wave strictly bounded to `<= max_hot_wave_slots` (`#168`).
fn launchScalarMoePrefillWaves(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    slab_pool: DevicePtr,
    h_offsets: []const u32,
    u_beg: u32,
    u_end_all: u32,
) cuda.Error!void {
    const k_w1_p = if (eng.ckpt.is_g8i8) eng.k.g8i8_hot_w1_prefill else eng.k.mxfp4_hot_w1_prefill;
    const k_w2_p = if (eng.ckpt.is_g8i8) eng.k.g8i8_hot_w2_prefill else eng.k.mxfp4_hot_w2_prefill;
    var u_cur: u32 = u_beg;
    var slot_cur: u32 = h_offsets[u_beg];
    while (nextPrefillWave(h_offsets, u_end_all, &u_cur, &slot_cur, max_hot_wave_slots)) |w| {
        const n_wave_slots = w.slot_limit - w.slot_base;
        try cuda.launch(k_w1_p, .{
            .grid = .{ .x = 1024, .y = w.n_u },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ slab_pool, ws.d_hot_slabs, ws.d_hot_offsets, ws.d_hot_toks, ws.d_routed_in_q8, ws.d_routed_in_sc, ws.d_hot_h1, w.u_base, w.slot_base, w.slot_limit });

        try eng.launchMoeInputQuant(ws.d_hot_h1, ws.d_hot_h1_q8, ws.d_hot_h1_sc, n_wave_slots * 4096);

        try cuda.launch(k_w2_p, .{
            .grid = .{ .x = 192, .y = w.n_u },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ slab_pool, ws.d_hot_slabs, ws.d_hot_offsets, ws.d_hot_toks, ws.d_hot_h1_q8, ws.d_hot_h1_sc, ws.d_hot_out, w.u_base, w.slot_base, w.slot_limit });
    }
}

/// Streams `n_stream` heavy cold experts via 4-slab ring PCIe DMA on `ws.copy_stream`
/// overlapped with `mxfp4HotW1/W2Prefill` on `eng.stream` AND CPU `CpuMxfp4Pool`!
/// Assumes the first `min(4, n_stream)` experts were already pre-staged before Mixer!
fn launchStreamedColdExperts(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    moe_slot: u8,
    n_tok: u32,
    n_uniq_hot: u32,
    n_stream: u32,
    stats: *PrefillStats,
) cuda.Error!void {
    if (n_stream == 0) return;

    const h_base = ws.host_buf[ws.h_hot_off..];
    const h_offsets: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_offsets..][0 .. (num_experts + 1) * 4]));
    const h_tiles: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_tiles..][0 .. ws.max_hot_tiles * 4]));

    for (0..n_stream) |s| {
        const slot = s & (num_stream_slabs - 1);
        try eng.stream.waitEvent(ws.ev_h2d_done[slot]);

        const d_slab = ws.d_stream_slabs[slot];
        const u: u32 = n_uniq_hot + @as(u32, @intCast(s));

        if (!eng.ckpt.is_g8i8 and n_tok > 4) {
            try launchImmaTileWaves(eng, ws, d_slab, h_tiles, ws.tile_starts[u], ws.tile_starts[u + 1]);
        } else {
            try launchScalarMoePrefillWaves(eng, ws, d_slab, h_offsets, u, u + 1);
        }

        try ws.ev_comp_done[slot].record(eng.stream);
        ws.comp_armed[slot] = true;

        if (s + num_stream_slabs < n_stream) {
            try stageAndCopyColdExpert(eng, ws, moe_slot, s + num_stream_slabs, stats);
        }
    }
}

/// Launches wave-tiled GPU Hot-Expert MXFP4 `w1 -> quant -> w2` bounded to
/// `max_hot_wave_slots` slots per wave (`IMMA.16832` Tensor Cores for `n_tok > 4`,
/// bit-exact `dp4a` GEMV for `n_tok <= 4` and `g8i8`).
fn launchHotMoePrefillWaves(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    n_tok: u32,
    n_uniq_hot: u32,
) cuda.Error!void {
    if (n_uniq_hot == 0) return;

    const h_base = ws.host_buf[ws.h_hot_off..];
    const h_offsets: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_offsets..][0 .. (num_experts + 1) * 4]));

    if (!eng.ckpt.is_g8i8 and n_tok > 4) {
        const h_tiles: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_tiles..][0 .. ws.max_hot_tiles * 4]));
        try launchImmaTileWaves(eng, ws, eng.slab_pool, h_tiles, 0, ws.tile_starts[n_uniq_hot]);
        return;
    }

    try launchScalarMoePrefillWaves(eng, ws, eng.slab_pool, h_offsets, 0, n_uniq_hot);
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
pub fn mtpPopulateKvChunk(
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
        .block = .{ .x = 768 },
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
    const end_pos_usize = @as(usize, pos0) + prompt_ids.len;
    if (end_pos_usize > eng.cfg.max_ctx) return error.ContextFull;

    const t0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    try eng.cache.drainAsync();
    try eng.ensureKvCapacity(@intCast(end_pos_usize));
    const raw_chunk_cap: u32 = @max(@as(u32, 1), @min(cfg.chunk_size, max_supported_chunk));
    const chunk_cap: u32 = if (cfg.dflash_taps) |sink| @max(@as(u32, 1), @min(raw_chunk_cap, sink.max_tokens)) else raw_chunk_cap;
    const ws = try ensureWorkspace(eng, @intCast(@min(prompt_ids.len, chunk_cap)));
    const eff_chunk_cap: u32 = @min(chunk_cap, ws.max_chunk);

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
        const n_tok: usize = @min(@as(usize, eff_chunk_cap), prompt_ids.len - offset);
        const r_u32: u32 = @intCast(n_tok);
        const chunk_pos0: u32 = pos0 + @as(u32, @intCast(offset));
        const is_last_chunk = (offset + n_tok == prompt_ids.len);
        const chunk_toks = prompt_ids[offset .. offset + n_tok];

        const free_slabs_at_start: u32 = eng.cache.policy.freeBackboneSlabs();
        var promote_len: usize = 0;

        // 1. Sub-batched CPU mmap embeddings -> pinned async HtoD -> GPU 3-stream broadcast (`#139`)
        const chunk_vis_start = vision_cursor;
        {
            const sub_cap: usize = @intCast(ws.sub_cap);
            var sub0: usize = 0;
            while (sub0 < n_tok) {
                const cur: usize = @min(sub_cap, n_tok - sub0);
                const emb_dst: [][dim]f32 = @alignCast(std.mem.bytesAsSlice([dim]f32, ws.host_buf[ws.h_emb_off..][0 .. cur * dim * 4]));
                fillEmbedChunk(eng, chunk_toks[sub0 .. sub0 + cur], emb_dst, cfg.vision, &vision_cursor);
                try cuda.memory.copyHtoDAsync(ws.d_x_f32, ws.host_buf[ws.h_emb_off..][0 .. cur * dim * 4], eng.stream);
                try cuda.launch(eng.k.embed_broadcast_prefill, .{
                    .grid = .{ .x = 12, .y = @intCast(cur) },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ ws.d_x_f32, ws.d_streams + sub0 * 3 * dim * 4 });
                // Ensure pinned `h_emb_off` is consumed before overwriting on the next sub-batch.
                if (sub0 + cur < n_tok) try eng.stream.synchronize();
                sub0 += cur;
            }
        }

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
                try prefill_super.runMoePrologueSubBatched(eng, ws, bw, n_tok);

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
                // PCIe DMA overlaps with the entire GDP/MQA Mixer + Hot GPU MoE!
                const prefill_n = @min(@as(usize, n_stream), num_stream_slabs);
                for (0..prefill_n) |s| {
                    try stageAndCopyColdExpert(eng, ws, sp.moe_slot, s, &stats);
                }
                if (cfg.profile_stages) {
                    const tp1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    if (tp1 > tp0) stats.stage_moe_pro_us += @intCast(@divTrunc(tp1 - tp0, 1000));
                }
            }

            // --- B. Mixer (GDP linear attention or NoPE MQA, sub-batched at `ws.sub_cap`) ---
            const tm_0 = if (cfg.profile_stages) std.Io.Clock.awake.now(eng.io).nanoseconds else 0;
            try prefill_super.runMixerSubBatched(eng, ws, bw, sp, chunk_pos0, n_tok);
            if (cfg.profile_stages) {
                try eng.stream.synchronize();
                const tm_1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                if (tm_1 > tm_0) {
                    const dt: u64 = @intCast(@divTrunc(tm_1 - tm_0, 1000));
                    if (sp.mixer == .gdp) stats.stage_gdp_us += dt else stats.stage_mqa_us += dt;
                }
            }

            // --- C. FFN (Dense or Super-Chunk Hot/Streamed MoE + CPU join + Sub-batched Shared & Epilogue) ---
            if (sp.ffn == .dense) {
                const tf0 = if (cfg.profile_stages) std.Io.Clock.awake.now(eng.io).nanoseconds else 0;
                try prefill_super.runDenseFfnSubBatched(eng, ws, bw, n_tok);
                if (cfg.profile_stages) {
                    try eng.stream.synchronize();
                    const tf1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    if (tf1 > tf0) stats.stage_ffn_dense_us += @intCast(@divTrunc(tf1 - tf0, 1000));
                }
            } else if (sp.ffn == .moe) {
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
                    try launchStreamedColdExperts(eng, ws, sp.moe_slot, r_u32, n_uniq_hot, n_stream, &stats);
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
                try prefill_super.runSharedAndEpilogueSubBatched(
                    eng,
                    ws,
                    bw,
                    n_tok,
                    @as(u32, if (n_uniq_hot + n_stream > 0) 1 else 0),
                    had_cpu_cold,
                );
                if (cfg.profile_stages) {
                    try eng.stream.synchronize();
                    const te1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                    if (te1 > te0) stats.stage_epilogue_us += @intCast(@divTrunc(te1 - te0, 1000));
                }
            }

            if (cfg.dflash_taps) |sink| {
                if (dflash_hooks.tapSlotForBlock(bi)) |tap_idx| {
                    const slot_stride_bytes: usize = @as(usize, sink.max_tokens) * dim * 4;
                    try cuda.launch(eng.k.wide_readout_tap_batch, .{
                        .grid = .{ .x = 12, .y = r_u32 },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ ws.d_streams, eng.ckpt.wide_readout_logit, sink.taps_dev + tap_idx * slot_stride_bytes });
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

        // 2b. Optional DFlash-2 context KV ingestion for this chunk (`#151`).
        if (cfg.dflash_taps) |sink| {
            try eng.stream.synchronize();
            const slot_stride_bytes: usize = @as(usize, sink.max_tokens) * dim * 4;
            var tap_ptrs: [dflash_hooks.num_taps]DevicePtr = undefined;
            inline for (0..dflash_hooks.num_taps) |ti| {
                tap_ptrs[ti] = sink.taps_dev + ti * slot_stride_bytes;
            }
            try sink.onChunkFn(sink.ctx, tap_ptrs, r_u32, chunk_pos0);
        }

        // 3. Optional batched MTP KV cache population for this chunk (sub-batched at `ws.sub_cap`)
        if (cfg.populate_mtp) {
            try prefill_super.runMtpPopulateSubBatched(
                eng,
                ws,
                chunk_toks,
                chunk_pos0,
                offset,
                is_last_chunk,
                cfg.vision,
                chunk_vis_start,
            );
        }

        // 4. Final token readout + LM Head + GPU Argmax (ONLY on the last token of the final chunk!)
        if (is_last_chunk and (cfg.compute_last_logits or cfg.capture_final_norm != null or cfg.capture_logits != null)) {
            const last_streams = ws.d_streams + (n_tok - 1) * 3 * dim * 4;
            try cuda.launch(eng.k.wide_read_norm_q8, .{
                .grid = .{ .x = 1 },
                .block = .{ .x = 768 },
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
        eng.kv_used_len = @max(eng.kv_used_len, pos0 + stats.tokens_processed);
        if (cfg.onChunkFn) |cb| {
            if (cfg.on_chunk_ctx) |cb_ctx| {
                cb(cb_ctx, stats.tokens_processed, @intCast(prompt_ids.len));
            }
        }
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

test "nextPrefillWave splits >2048-slot experts cleanly without overflowing wave buffer (#168)" {
    // Reproduces the #168 failure mode (max_chunk=2999 > max_hot_wave_slots=2048) plus multi-expert packing.
    const offsets = [_]u32{ 0, 2999, 3500, 7000, 7100 };
    var u_cur: u32 = 0;
    var slot_cur: u32 = 0;
    var covered: u32 = 0;
    var waves: usize = 0;
    while (nextPrefillWave(&offsets, 4, &u_cur, &slot_cur, max_hot_wave_slots)) |w| {
        const span = w.slot_limit - w.slot_base;
        try std.testing.expect(span > 0 and span <= max_hot_wave_slots);
        try std.testing.expectEqual(covered, w.slot_base);
        // Every expert in the wave must intersect [w.slot_base, w.slot_limit) cleanly.
        var ui: u32 = 0;
        while (ui < w.n_u) : (ui += 1) {
            const u = w.u_base + ui;
            const s = @max(offsets[u], w.slot_base);
            const e = @min(offsets[u + 1], w.slot_limit);
            try std.testing.expect(s < e);
            try std.testing.expect(e - w.slot_base <= max_hot_wave_slots);
        }
        covered = w.slot_limit;
        waves += 1;
    }
    try std.testing.expectEqual(@as(u32, 7100), covered);
    try std.testing.expectEqual(@as(usize, 4), waves);

    // Single streamed cold expert at 8192 slots -> 4 exact 2048-slot waves.
    const single = [_]u32{ 100, 8292 };
    u_cur = 0;
    slot_cur = 100;
    waves = 0;
    covered = 100;
    while (nextPrefillWave(&single, 1, &u_cur, &slot_cur, max_hot_wave_slots)) |w| {
        try std.testing.expectEqual(@as(u32, 1), w.n_u);
        try std.testing.expectEqual(@as(u32, max_hot_wave_slots), w.slot_limit - w.slot_base);
        try std.testing.expectEqual(covered, w.slot_base);
        covered = w.slot_limit;
        waves += 1;
    }
    try std.testing.expectEqual(@as(u32, 8292), covered);
    try std.testing.expectEqual(@as(usize, 4), waves);
}
