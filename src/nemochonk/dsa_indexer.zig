//! DeepSeek Sparse Attention (DSA) Lightning Indexer (`topk = 2048`, `4` heads,
//! `head_dim = 128`, NoPE) and Compact `Q8_0` MQA KV Cache (`<= 6 GiB` at `1M` ctx)
//! for Mistral Large 5 / NemoChonk-Nano-95B-A7B (`#121` Scope #2).
//!
//! Matches `vllm/models/mistral/mistral_large5/nvidia/indexer.py` (`MistralLarge5Indexer`):
//!   - `q_in = LayerNorm(x, q_input_norm.w, q_input_norm.b, eps=1e-6)`
//!   - `q = wq_b @ q_in` (`[4, 128]`, NoPE)
//!   - `[k_raw; w_raw] = [wk; weights_proj] @ x` (`[128 + 4]`)
//!   - `k = LayerNorm(k_raw, k_norm.w, k_norm.b, eps=1e-6)` -> stored in per-vector `int8 + f32` cache (`132 B/tok`)
//!   - `score[t] = sum_{h=0..3} (w_raw[h] * (128^-0.5 * 4^-0.5)) * ReLU(dot(q[h], k[t]))`
//!   - For `n_vis = pos + 1 > 2048`: exact 3-stage multi-CTA IEEE-754 radix top-2048
//!     selection + ascending Bitonic Sort (coalesced KV access & 100% bit-exact MTP parity).

const std = @import("std");
const log = std.log.scoped(.nemochonk_dsa);
const cuda = @import("cuda");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

/// Number of key-value positions selected by ML5 DSA (`params.json: dsa.topk`).
pub const topk: u32 = 2048;
/// Number of DSA Lightning Indexer query heads (`params.json: dsa.n_heads`).
pub const n_heads: u32 = 4;
/// DSA Lightning Indexer head dimension (`params.json: dsa.head_dim`, NoPE).
pub const head_dim: u32 = 128;
/// LayerNorm epsilon for `q_input_norm` and `k_norm` (`params.json: dsa.norm_eps`).
pub const norm_eps: f32 = 1e-6;
/// Exact ML5 head weight scaling `128^-0.5 * 4^-0.5 = 1 / sqrt(512)`.
pub const weights_scale: f32 = 0.044194173824159216;
/// Total DSA indexer layers (`8` backbone MQA layers + `1` native MTP MQA layer).
pub const num_indexers: usize = 9;
/// Indexer slot assigned to `mtp_layers.0.attention.indexer.*`.
pub const mtp_slot: usize = 8;
/// Maximum batch width supported by `stepBatch` / `verifyDraftBlock` (`W <= 8`).
pub const max_batch: usize = 8;
/// Model hidden dimension (`dim`).
pub const dim: u32 = 3072;
/// MQA KV cache storage format (`F16`, compact `Q8_0`, or `SealKV RHT256 + Q4_1 + Sink16`).
pub const KvMode = enum {
    f16,
    q8_0,
    sealkv_q4_1,
};

/// Byte stride per token of one compact `Q8_0` MQA K or V vector (`256 x i8 + 8 x f16`, 16-byte aligned).
pub const kv_q8_row_bytes: usize = 272;
/// Byte stride per token of one `F16` MQA K or V vector (`256 x f16`).
pub const kv_f16_row_bytes: usize = 512;
/// Byte stride per token of one SealKV `Q4_1` MQA K or V vector (`128 B` nibbles + `8 x (f16 scale, f16 min)`, 32-byte aligned).
pub const kv_sealkv_q4_row_bytes: usize = 160;
/// MQA head dimension (`head_dim = 256`, NoPE) handled by SealKV `RHT256` and `Q4_1`.
pub const sealkv_head_dim: u32 = 256;
/// Number of initial attention-sink tokens kept in exact rotated `F32` VRAM (`288 KiB` total across 9 layers).
pub const sealkv_sink_tokens: u32 = 16;
/// Elements per asymmetric `Q4_1` sub-block (`32`).
pub const sealkv_sub_elems: u32 = 32;
/// Sub-blocks per 256-dim MQA vector (`8`).
pub const sealkv_subs_per_head: u32 = sealkv_head_dim / sealkv_sub_elems;
/// Byte offset of the 8 `(f16 scale, f16 min)` pairs inside a 160-byte `Q4_1` vector.
pub const sealkv_params_offset: usize = sealkv_head_dim / 2;
/// Byte size of one layer's rotated `F32` Sink16 buffer (`16 * 256 * 4 = 16384 B`).
pub const sealkv_sink_layer_bytes: usize = sealkv_sink_tokens * sealkv_head_dim * @sizeOf(f32);
/// Number of Split-K FlashDecoding splits for SealKV `Q4_1` (`16` splits × `16` heads = `256` warp CTAs).
pub const sealkv_flash_splits: u32 = 16;
/// Maximum threshold-bucket candidates buffered between Filter and Finalize stages.
pub const max_eq_cands: u32 = 16384;
/// Default context length threshold above which `kv_q8` is enabled automatically.
pub const auto_kv_q8_threshold: u32 = 65_536;
/// Number of Split-K FlashDecoding splits for long/sparse NoPE MQA (`pos >= 512`).
pub const flash_splits: u32 = 8;
/// Context position threshold above which Split-K FlashDecoding activates (`128` CTAs on 82 SMs).
pub const flash_split_threshold: u32 = 512;

/// Returns the per-token byte stride for one K or V vector under `mode`.
pub fn kvRowBytes(mode: KvMode) usize {
    return switch (mode) {
        .f16 => kv_f16_row_bytes,
        .q8_0 => kv_q8_row_bytes,
        .sealkv_q4_1 => kv_sealkv_q4_row_bytes,
    };
}

/// Returns a short display label for `mode`.
pub fn kvModeName(mode: KvMode) []const u8 {
    return switch (mode) {
        .f16 => "F16",
        .q8_0 => "Q8_0",
        .sealkv_q4_1 => "SealKV-Q4_1",
    };
}

/// Device pointers for one layer's ML5 DSA Lightning Indexer weights.
pub const IndexerWeights = struct {
    q_ln_w: DevicePtr = 0, // F32 [3072]
    q_ln_b: DevicePtr = 0, // F32 [3072]
    wq_b: DevicePtr = 0, // Q8 [512, 3072]
    wk_wproj: DevicePtr = 0, // Q8 [132, 3072] concatenated [wk (128); weights_proj (4)]
    k_ln_w: DevicePtr = 0, // F32 [128]
    k_ln_b: DevicePtr = 0, // F32 [128]
};

/// Compiled NVPTX kernel handles for DSA Lightning Indexer + Compact `Q8_0` KV.
pub const DsaKernels = struct {
    layer_norm_q8_batch: cuda.Function,
    prep_qk_write_cache_batch: cuda.Function,
    score_batch: cuda.Function,
    score_imma64: cuda.Function,
    topk_hist: cuda.Function,
    topk_filter: cuda.Function,
    topk_finalize: cuda.Function,
    topk_single_cta: cuda.Function,
    mqa_write_kv_q8_batch: cuda.Function,
    mqa_attn_q8_batch: cuda.Function,
    mqa_attn_q8_prefill: cuda.Function,
    mqa_attn_q8_split: cuda.Function,
    mqa_attn_f16_split: cuda.Function,
    mqa_attn_reduce: cuda.Function,
    mqa_write_kv_q4_batch: cuda.Function,
    mqa_attn_q4_batch: cuda.Function,
    mqa_attn_q4_prefill: cuda.Function,
    mqa_attn_q4_split: cuda.Function,
    mqa_attn_q4_reduce: cuda.Function,

    /// Resolves all DSA, compact `Q8_0`, and SealKV `Q4_1` kernel handles from the compiled module.
    pub fn load(module: *cuda.Module) cuda.Error!DsaKernels {
        return .{
            .layer_norm_q8_batch = try module.function("dsaLayerNormQ8BatchKernel"),
            .prep_qk_write_cache_batch = try module.function("dsaPrepQKWriteCacheBatchKernel"),
            .score_batch = try module.function("dsaScoreBatchKernel"),
            .score_imma64 = try module.function("dsaScoreImma64Kernel"),
            .topk_hist = try module.function("dsaTopkHistKernel"),
            .topk_filter = try module.function("dsaTopkFilterKernel"),
            .topk_finalize = try module.function("dsaTopkFinalizeKernel"),
            .topk_single_cta = try module.function("dsaTopkSingleCtaKernel"),
            .mqa_write_kv_q8_batch = try module.function("mqaWriteKvQ8BatchKernel"),
            .mqa_attn_q8_batch = try module.function("mqaAttnQ8BatchKernel"),
            .mqa_attn_q8_prefill = try module.function("mqaAttnQ8PrefillKernel"),
            .mqa_attn_q8_split = try module.function("mqaAttnQ8SplitKernel"),
            .mqa_attn_f16_split = try module.function("mqaAttnF16SplitKernel"),
            .mqa_attn_reduce = try module.function("mqaAttnReduceKernel"),
            .mqa_write_kv_q4_batch = try module.function("mqaWriteKvQ4BatchKernel"),
            .mqa_attn_q4_batch = try module.function("mqaAttnQ4BatchKernel"),
            .mqa_attn_q4_prefill = try module.function("mqaAttnQ4PrefillKernel"),
            .mqa_attn_q4_split = try module.function("mqaAttnQ4SplitKernel"),
            .mqa_attn_q4_reduce = try module.function("mqaAttnQ4ReduceKernel"),
        };
    }
};

fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}

/// Computes the exact VRAM footprint (`bytes`) of the 9-layer indexer K cache +
/// DSA scoring/selection scratch for `max_ctx` tokens.
pub fn totalStateBytes(max_ctx: u32) usize {
    const k_q8_bytes = num_indexers * @as(usize, max_ctx) * head_dim;
    const k_sc_bytes = num_indexers * @as(usize, max_ctx) * 4;
    const stride_max: usize = (@as(usize, max_ctx) + 15) & ~@as(usize, 15);
    var scratch: usize = 0;
    scratch += align256(max_batch * (dim / 4) * 4); // d_q_in_q8
    scratch += align256(max_batch * (dim / 32) * 4); // d_q_in_sc
    scratch += align256(max_batch * n_heads * head_dim * 4); // d_q_raw
    scratch += align256(max_batch * (head_dim + n_heads) * 4); // d_kw_raw
    scratch += align256(max_batch * n_heads * (head_dim / 4) * 4); // d_q_q8
    scratch += align256(max_batch * n_heads * 4); // d_w_eff
    scratch += align256(max_batch * stride_max * 4); // d_scores
    scratch += align256(max_batch * topk * 4); // d_sel_pos
    scratch += align256(max_batch * 2048 * 4); // d_hist
    scratch += align256(max_batch * 16 * 4); // d_meta
    scratch += align256(max_batch * (topk + max_eq_cands) * 2 * 4); // d_cands
    scratch += align256(max_batch * 16 * sealkv_flash_splits * 256 * 4); // d_mqa_part_o (1 MiB)
    scratch += align256(max_batch * 16 * sealkv_flash_splits * 4); // d_mqa_part_m
    scratch += align256(max_batch * 16 * sealkv_flash_splits * 4); // d_mqa_part_l
    scratch += align256(num_indexers * sealkv_sink_layer_bytes); // d_sink_k (144 KiB)
    scratch += align256(num_indexers * sealkv_sink_layer_bytes); // d_sink_v (144 KiB)
    return k_q8_bytes + k_sc_bytes + scratch;
}

/// Computes the total VRAM footprint (`bytes`) of all 9 MQA layers' KV caches
/// (`8` backbone + `1` MTP) for `max_ctx` tokens in either `Q8_0` or `F16` mode.
pub fn totalKvCacheBytes(max_ctx: u32, use_kv_q8: bool) usize {
    return totalKvCacheBytesForMode(max_ctx, if (use_kv_q8) .q8_0 else .f16);
}

/// Computes the total VRAM footprint (`bytes`) of all 9 MQA layers' KV caches
/// (`8` backbone + `1` MTP) for `max_ctx` tokens under `mode`.
pub fn totalKvCacheBytesForMode(max_ctx: u32, mode: KvMode) usize {
    return num_indexers * 2 * @as(usize, max_ctx) * kvRowBytes(mode);
}

/// Holds the 9-layer per-vector `int8` indexer K cache (`132 B/tok/layer`) and
/// reusable GPU scratch buffers for batched DSA scoring & top-2048 selection.
pub const DsaState = struct {
    max_ctx: u32,
    score_stride_max: u32,
    k_cache_q8: DevicePtr, // [9 * max_ctx * 128] u8 (128-byte aligned per token!)
    k_cache_sc: DevicePtr, // [9 * max_ctx] f32
    scratch_buf: DevicePtr,

    d_q_in_q8: DevicePtr, // [4 * 768] u32
    d_q_in_sc: DevicePtr, // [4 * 96] f32
    d_q_raw: DevicePtr, // [4 * 512] f32
    d_kw_raw: DevicePtr, // [4 * 132] f32
    d_q_q8: DevicePtr, // [4 * 4 * 32] u32
    d_w_eff: DevicePtr, // [4 * 4] f32
    d_scores: DevicePtr, // [4 * score_stride_max] f32
    d_sel_pos: DevicePtr, // [4 * 2048] u32
    d_hist: DevicePtr, // [4 * 2048] u32
    d_meta: DevicePtr, // [4 * 16] u32
    d_cands: DevicePtr, // [4 * (2048 + 16384) * 2] u32
    d_mqa_part_o: DevicePtr, // [4 * 16 * 16 * 256] f32
    d_mqa_part_m: DevicePtr, // [4 * 16 * 16] f32
    d_mqa_part_l: DevicePtr, // [4 * 16 * 16] f32
    d_sink_k: DevicePtr, // [9 * 16 * 256] rotated f32 (144 KiB)
    d_sink_v: DevicePtr, // [9 * 16 * 256] rotated f32 (144 KiB)
    /// Number of initial sink tokens kept in rotated `F32` under SealKV (`16` default; `0` for pure-Q4 diagnostics).
    sealkv_sink_limit: u32 = sealkv_sink_tokens,

    /// Allocates the 9-layer indexer K cache and contiguous DSA scratch workspace.
    pub fn init(max_ctx: u32) cuda.Error!DsaState {
        const k_q8_bytes = num_indexers * @as(usize, max_ctx) * head_dim;
        const k_sc_bytes = num_indexers * @as(usize, max_ctx) * 4;
        const k_cache_q8 = try cuda.memory.alloc(k_q8_bytes);
        errdefer cuda.memory.free(k_cache_q8) catch |err| log.warn("dsa k_cache_q8 free failed: {t}", .{err});
        const k_cache_sc = try cuda.memory.alloc(k_sc_bytes);
        errdefer cuda.memory.free(k_cache_sc) catch |err| log.warn("dsa k_cache_sc free failed: {t}", .{err});

        const stride_max: u32 = (max_ctx + 15) & ~@as(u32, 15);
        var off: usize = 0;
        const alloc_off = struct {
            fn f(cur: *usize, bytes: usize) usize {
                const start = cur.*;
                cur.* = align256(start + bytes);
                return start;
            }
        }.f;

        const o_q_in_q8 = alloc_off(&off, max_batch * (dim / 4) * 4);
        const o_q_in_sc = alloc_off(&off, max_batch * (dim / 32) * 4);
        const o_q_raw = alloc_off(&off, max_batch * n_heads * head_dim * 4);
        const o_kw_raw = alloc_off(&off, max_batch * (head_dim + n_heads) * 4);
        const o_q_q8 = alloc_off(&off, max_batch * n_heads * (head_dim / 4) * 4);
        const o_w_eff = alloc_off(&off, max_batch * n_heads * 4);
        const o_scores = alloc_off(&off, max_batch * @as(usize, stride_max) * 4);
        const o_sel_pos = alloc_off(&off, max_batch * topk * 4);
        const o_hist = alloc_off(&off, max_batch * 2048 * 4);
        const o_meta = alloc_off(&off, max_batch * 16 * 4);
        const o_cands = alloc_off(&off, max_batch * (topk + max_eq_cands) * 2 * 4);
        const o_part_o = alloc_off(&off, max_batch * 16 * sealkv_flash_splits * 256 * 4);
        const o_part_m = alloc_off(&off, max_batch * 16 * sealkv_flash_splits * 4);
        const o_part_l = alloc_off(&off, max_batch * 16 * sealkv_flash_splits * 4);
        const o_sink_k = alloc_off(&off, num_indexers * sealkv_sink_layer_bytes);
        const o_sink_v = alloc_off(&off, num_indexers * sealkv_sink_layer_bytes);

        const scratch_buf = try cuda.memory.alloc(off);
        errdefer cuda.memory.free(scratch_buf) catch |err| log.warn("dsa scratch free failed: {t}", .{err});

        var st = DsaState{
            .max_ctx = max_ctx,
            .score_stride_max = stride_max,
            .k_cache_q8 = k_cache_q8,
            .k_cache_sc = k_cache_sc,
            .scratch_buf = scratch_buf,
            .d_q_in_q8 = scratch_buf + o_q_in_q8,
            .d_q_in_sc = scratch_buf + o_q_in_sc,
            .d_q_raw = scratch_buf + o_q_raw,
            .d_kw_raw = scratch_buf + o_kw_raw,
            .d_q_q8 = scratch_buf + o_q_q8,
            .d_w_eff = scratch_buf + o_w_eff,
            .d_scores = scratch_buf + o_scores,
            .d_sel_pos = scratch_buf + o_sel_pos,
            .d_hist = scratch_buf + o_hist,
            .d_meta = scratch_buf + o_meta,
            .d_cands = scratch_buf + o_cands,
            .d_mqa_part_o = scratch_buf + o_part_o,
            .d_mqa_part_m = scratch_buf + o_part_m,
            .d_mqa_part_l = scratch_buf + o_part_l,
            .d_sink_k = scratch_buf + o_sink_k,
            .d_sink_v = scratch_buf + o_sink_v,
        };
        try st.reset();
        return st;
    }

    /// Releases all GPU buffers owned by `DsaState`.
    pub fn deinit(self: *DsaState) void {
        cuda.memory.free(self.scratch_buf) catch |err| log.warn("dsa scratch free failed: {t}", .{err});
        cuda.memory.free(self.k_cache_sc) catch |err| log.warn("dsa k_cache_sc free failed: {t}", .{err});
        cuda.memory.free(self.k_cache_q8) catch |err| log.warn("dsa k_cache_q8 free failed: {t}", .{err});
        self.* = undefined;
    }

    /// Reallocates DSA indexer K caches & scoring scratch to `new_max_ctx`, preserving
    /// live `[0..copy_len)` per-layer indexer keys and rotated Sink16 buffers via `DtoDAsync` (`#140`).
    pub fn grow(self: *DsaState, new_max_ctx: u32, copy_len: u32, stream: cuda.Stream) cuda.Error!void {
        if (new_max_ctx == self.max_ctx) return;
        const sink_limit = self.sealkv_sink_limit;
        var next = try DsaState.init(new_max_ctx);
        errdefer next.deinit();
        next.sealkv_sink_limit = sink_limit;

        const keep = @min(copy_len, @min(self.max_ctx, new_max_ctx));
        if (keep > 0) {
            const q8_copy: usize = @as(usize, keep) * head_dim;
            const sc_copy: usize = @as(usize, keep) * 4;
            for (0..num_indexers) |l| {
                try cuda.memory.copyDtoDAsync(next.layerKCacheQ8(l), self.layerKCacheQ8(l), q8_copy, stream);
                try cuda.memory.copyDtoDAsync(next.layerKCacheSc(l), self.layerKCacheSc(l), sc_copy, stream);
            }
            const sink_bytes: usize = num_indexers * sealkv_sink_layer_bytes;
            try cuda.memory.copyDtoDAsync(next.d_sink_k, self.d_sink_k, sink_bytes, stream);
            try cuda.memory.copyDtoDAsync(next.d_sink_v, self.d_sink_v, sink_bytes, stream);
            try stream.synchronize();
        }
        self.deinit();
        self.* = next;
    }

    /// Zeroes global radix histogram and atomic arrival counters before a new sequence.
    pub fn reset(self: *DsaState) cuda.Error!void {
        try cuda.memory.memsetD8(self.d_hist, 0, max_batch * 2048 * 4);
        try cuda.memory.memsetD8(self.d_meta, 0, max_batch * 16 * 4);
    }

    /// Device pointer to `idx_slot`'s rotated `F16` Sink16 K buffer (`[16 * 256] u16`).
    pub fn layerSinkK(self: *const DsaState, idx_slot: usize) DevicePtr {
        return self.d_sink_k + idx_slot * sealkv_sink_layer_bytes;
    }

    /// Device pointer to `idx_slot`'s rotated `F16` Sink16 V buffer (`[16 * 256] u16`).
    pub fn layerSinkV(self: *const DsaState, idx_slot: usize) DevicePtr {
        return self.d_sink_v + idx_slot * sealkv_sink_layer_bytes;
    }

    fn inferLayerSlot(eng: anytype, kc_ptr: DevicePtr) usize {
        if (eng.mtp_k_cache != 0 and kc_ptr == eng.mtp_k_cache) return mtp_slot;
        return (kc_ptr - eng.mqa_k_cache) / eng.mqa_kv_layer_stride;
    }

    /// Device pointer to `idx_slot`'s `int8` indexer K cache (`[max_ctx * 128] u8`).
    pub fn layerKCacheQ8(self: *const DsaState, idx_slot: usize) DevicePtr {
        return self.k_cache_q8 + idx_slot * @as(usize, self.max_ctx) * head_dim;
    }

    /// Device pointer to `idx_slot`'s FP32 indexer K scales (`[max_ctx] f32`).
    pub fn layerKCacheSc(self: *const DsaState, idx_slot: usize) DevicePtr {
        return self.k_cache_sc + idx_slot * @as(usize, self.max_ctx) * 4;
    }

    /// Runs the full ML5 DSA Lightning Indexer for `n_tok` (`1..4`) tokens starting at
    /// `pos0` on layer `idx_slot` (`0..7` = backbone MQA, `8` = MTP MQA):
    ///   1. Projects `wk_wproj @ x` and `wq_b @ LayerNorm(x, eps=1e-6)`
    ///   2. Applies `k_norm` LayerNorm + writes quantized `k` into `k_cache[pos0..pos0+n_tok]`
    ///      (ALWAYS executed, even when `pos < 2048`, so cached keys are ready past `2048`!)
    ///   3. When `pos0 + n_tok > 2048`: scores `0..pos0+n_tok-1` and selects exact
    ///      ascending-sorted top-`2048` positions into `self.d_sel_pos`.
    /// Returns `true` iff sparse top-2048 selection was executed.
    pub fn scoreAndSelectTopK(
        self: *DsaState,
        eng: anytype,
        idx_w: IndexerWeights,
        idx_slot: usize,
        d_x_f32: DevicePtr,
        d_x_q8: DevicePtr,
        d_x_sc: DevicePtr,
        pos0: u32,
        n_tok: u32,
    ) cuda.Error!bool {
        std.debug.assert(n_tok >= 1 and n_tok <= max_batch);
        const dk = eng.dsa_k;
        const stream = eng.stream;

        // 1. Project [wk (128); weights_proj (4)] from already-quantized `normed_hidden_states`
        try eng.launchGemvQ8Batch(idx_w.wk_wproj, d_x_q8, d_x_sc, self.d_kw_raw, head_dim + n_heads, dim, n_tok, 0);

        // 2. Apply `q_input_norm` LayerNorm(3072, eps=1e-6) -> Q8_0 -> `wq_b` [512, 3072]
        try cuda.launch(dk.layer_norm_q8_batch, .{
            .grid = .{ .x = n_tok },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ d_x_f32, idx_w.q_ln_w, idx_w.q_ln_b, self.d_q_in_q8, self.d_q_in_sc, norm_eps });

        try eng.launchGemvQ8Batch(idx_w.wq_b, self.d_q_in_q8, self.d_q_in_sc, self.d_q_raw, n_heads * head_dim, dim, n_tok, 0);

        // 3. Fused K LayerNorm(128, eps=1e-6) + int8 cache write + Q per-head int8 quant + weight fold
        const kc_q8 = self.layerKCacheQ8(idx_slot);
        const kc_sc = self.layerKCacheSc(idx_slot);
        try cuda.launch(dk.prep_qk_write_cache_batch, .{
            .grid = .{ .x = n_tok },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ self.d_kw_raw, self.d_q_raw, idx_w.k_ln_w, idx_w.k_ln_b, kc_q8, kc_sc, self.d_q_q8, self.d_w_eff, pos0, norm_eps });

        // 4. Below topk=2048, dense causal attention is exact -> skip scoring & selection!
        if (pos0 + n_tok <= topk) return false;

        // 5. Score `0 .. pos0 + n_tok - 1` via LDG.E.128 + dp4a + ReLU
        const n_keys = pos0 + n_tok;
        const score_stride: u32 = (n_keys + 15) & ~@as(u32, 15);
        const score_ctas: u32 = @min((n_keys + 31) / 32, 256);
        try cuda.launch(dk.score_batch, .{
            .grid = .{ .x = score_ctas },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ self.d_q_q8, self.d_w_eff, kc_q8, kc_sc, self.d_scores, pos0, n_tok, score_stride });

        // 6. 3-stage bit-exact multi-CTA IEEE-754 radix top-2048 + ascending Bitonic Sort
        try cuda.launch(dk.topk_hist, .{
            .grid = .{ .x = 64, .y = n_tok },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ self.d_scores, self.d_hist, self.d_meta, self.d_sel_pos, pos0, score_stride });

        try cuda.launch(dk.topk_filter, .{
            .grid = .{ .x = 64, .y = n_tok },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ self.d_scores, self.d_meta, self.d_cands, pos0, score_stride });

        try cuda.launch(dk.topk_finalize, .{
            .grid = .{ .x = n_tok },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ self.d_scores, self.d_meta, self.d_cands, self.d_sel_pos, pos0, score_stride });

        return true;
    }

    /// Writes `n_tok` new `(k, v)` vectors at `pos0 .. pos0 + n_tok - 1` into the
    /// active MQA KV cache format (`F16`, `Q8_0`, or `SealKV RHT256 + Q4_1 + Sink16`).
    pub fn writeMqaKv(
        self: *const DsaState,
        eng: anytype,
        d_k_raw: DevicePtr,
        d_v_raw: DevicePtr,
        kc_ptr: DevicePtr,
        vc_ptr: DevicePtr,
        pos0: u32,
        n_tok: u32,
    ) cuda.Error!void {
        switch (eng.kv_mode) {
            .sealkv_q4_1 => {
                const layer_slot = inferLayerSlot(eng, kc_ptr);
                try cuda.launch(eng.dsa_k.mqa_write_kv_q4_batch, .{
                    .grid = .{ .x = n_tok, .y = 2 },
                    .block = .{ .x = 32 },
                    .stream = eng.stream,
                }, .{
                    d_k_raw,
                    d_v_raw,
                    kc_ptr,
                    vc_ptr,
                    self.layerSinkK(layer_slot),
                    self.layerSinkV(layer_slot),
                    pos0,
                    self.sealkv_sink_limit,
                });
            },
            .q8_0 => {
                try cuda.launch(eng.dsa_k.mqa_write_kv_q8_batch, .{
                    .grid = .{ .x = n_tok, .y = 2 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ d_k_raw, d_v_raw, kc_ptr, vc_ptr, pos0 });
            },
            .f16 => {
                try cuda.launch(eng.k.mqa_write_kv_batch, .{
                    .grid = .{ .x = n_tok },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ d_k_raw, d_v_raw, kc_ptr, vc_ptr, pos0 });
            },
        }
    }

    /// Dispatches KV cache write + dense/sparse NoPE MQA attention in `F16` (`512 B/vec`),
    /// compact `Q8_0` (`272 B/vec`), or `SealKV RHT256 + Q4_1 + Sink16` (`160 B/vec`).
    pub fn runMqaAttention(
        self: *const DsaState,
        eng: anytype,
        d_q_raw: DevicePtr,
        d_k_raw: DevicePtr,
        d_v_raw: DevicePtr,
        kc_ptr: DevicePtr,
        vc_ptr: DevicePtr,
        d_attn_out: DevicePtr,
        pos0: u32,
        n_tok: u32,
        use_sparse: bool,
    ) cuda.Error!void {
        const sparse_flag: u32 = if (use_sparse) 1 else 0;
        // Use Split-K FlashDecoding (`128 * W` CTAs) whenever `pos0 >= 512` (deterministic across W=1..4!).
        const use_split: bool = (pos0 >= flash_split_threshold);
        switch (eng.kv_mode) {
            .sealkv_q4_1 => {
                const layer_slot = inferLayerSlot(eng, kc_ptr);
                const sink_k = self.layerSinkK(layer_slot);
                const sink_v = self.layerSinkV(layer_slot);
                try cuda.launch(eng.dsa_k.mqa_write_kv_q4_batch, .{
                    .grid = .{ .x = n_tok, .y = 2 },
                    .block = .{ .x = 32 },
                    .stream = eng.stream,
                }, .{ d_k_raw, d_v_raw, kc_ptr, vc_ptr, sink_k, sink_v, pos0, self.sealkv_sink_limit });
                if (use_split) {
                    try cuda.launch(eng.dsa_k.mqa_attn_q4_split, .{
                        .grid = .{ .x = 16, .y = sealkv_flash_splits, .z = n_tok },
                        .block = .{ .x = 32 },
                        .stream = eng.stream,
                    }, .{ d_q_raw, kc_ptr, vc_ptr, sink_k, sink_v, self.d_sel_pos, self.d_mqa_part_o, self.d_mqa_part_m, self.d_mqa_part_l, pos0, sparse_flag, self.sealkv_sink_limit });
                    try cuda.launch(eng.dsa_k.mqa_attn_q4_reduce, .{
                        .grid = .{ .x = 16, .y = n_tok },
                        .block = .{ .x = 32 },
                        .stream = eng.stream,
                    }, .{ self.d_mqa_part_o, self.d_mqa_part_m, self.d_mqa_part_l, d_attn_out });
                } else {
                    try cuda.launch(eng.dsa_k.mqa_attn_q4_batch, .{
                        .grid = .{ .x = 16, .y = n_tok },
                        .block = .{ .x = 32 },
                        .stream = eng.stream,
                    }, .{ d_q_raw, kc_ptr, vc_ptr, sink_k, sink_v, self.d_sel_pos, d_attn_out, pos0, sparse_flag, self.sealkv_sink_limit });
                }
            },
            .q8_0 => {
                try cuda.launch(eng.dsa_k.mqa_write_kv_q8_batch, .{
                    .grid = .{ .x = n_tok, .y = 2 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ d_k_raw, d_v_raw, kc_ptr, vc_ptr, pos0 });
                if (use_split) {
                    try cuda.launch(eng.dsa_k.mqa_attn_q8_split, .{
                        .grid = .{ .x = 16, .y = flash_splits, .z = n_tok },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_q_raw, kc_ptr, vc_ptr, self.d_sel_pos, self.d_mqa_part_o, self.d_mqa_part_m, self.d_mqa_part_l, pos0, sparse_flag });
                    try cuda.launch(eng.dsa_k.mqa_attn_reduce, .{
                        .grid = .{ .x = 16, .y = n_tok },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ self.d_mqa_part_o, self.d_mqa_part_m, self.d_mqa_part_l, d_attn_out });
                } else {
                    try cuda.launch(eng.dsa_k.mqa_attn_q8_batch, .{
                        .grid = .{ .x = 16, .y = n_tok },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_q_raw, kc_ptr, vc_ptr, self.d_sel_pos, d_attn_out, pos0, sparse_flag });
                }
            },
            .f16 => {
                if (use_split) {
                    try cuda.launch(eng.k.mqa_write_kv_batch, .{
                        .grid = .{ .x = n_tok },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_k_raw, d_v_raw, kc_ptr, vc_ptr, pos0 });
                    try cuda.launch(eng.dsa_k.mqa_attn_f16_split, .{
                        .grid = .{ .x = 16, .y = flash_splits, .z = n_tok },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_q_raw, kc_ptr, vc_ptr, self.d_sel_pos, self.d_mqa_part_o, self.d_mqa_part_m, self.d_mqa_part_l, pos0, sparse_flag });
                    try cuda.launch(eng.dsa_k.mqa_attn_reduce, .{
                        .grid = .{ .x = 16, .y = n_tok },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ self.d_mqa_part_o, self.d_mqa_part_m, self.d_mqa_part_l, d_attn_out });
                } else if (n_tok == 1) {
                    const n_sel: u32 = if (use_sparse) topk else 0;
                    try cuda.launch(eng.k.mqa_attn, .{
                        .grid = .{ .x = 16 },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_q_raw, d_k_raw, d_v_raw, kc_ptr, vc_ptr, self.d_sel_pos, d_attn_out, pos0, n_sel });
                } else {
                    try cuda.launch(eng.k.mqa_write_kv_batch, .{
                        .grid = .{ .x = n_tok },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_k_raw, d_v_raw, kc_ptr, vc_ptr, pos0 });
                    try cuda.launch(eng.k.mqa_attn_batch, .{
                        .grid = .{ .x = 16, .y = n_tok },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_q_raw, kc_ptr, vc_ptr, self.d_sel_pos, d_attn_out, pos0, sparse_flag });
                }
            },
        }
    }
};

// ---- Pure-Zig CPU Reference Helpers (for unit tests & parity verification) --

/// CPU reference LayerNorm (`eps = 1e-6`) with affine `(w, b)`.
pub fn cpuLayerNorm(x: []const f32, w: []const f32, b: []const f32, eps: f32, out: []f32) void {
    std.debug.assert(x.len == w.len and x.len == b.len and x.len == out.len);
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(x.len));
    var sum: f64 = 0.0;
    for (x) |v| sum += v;
    const mean = sum * inv_n;
    var var_sum: f64 = 0.0;
    for (x) |v| {
        const d = @as(f64, v) - mean;
        var_sum += d * d;
    }
    const rstd = 1.0 / @sqrt(var_sum * inv_n + @as(f64, eps));
    for (0..x.len) |i| {
        out[i] = @floatCast((@as(f64, x[i]) - mean) * rstd * @as(f64, w[i]) + @as(f64, b[i]));
    }
}

/// CPU reference ML5 DSA indexer score `sum_h (w[h] * weights_scale) * ReLU(dot(q[h], k[t]))`
/// and exact top-`k` selection (smallest `pos` wins ties, sorted ascending).
pub fn cpuScoreAndTopK(
    gpa: Allocator,
    q: []const [head_dim]f32, // [4]
    w: [n_heads]f32,
    k_cache: []const [head_dim]f32, // [n_vis]
    k_sel: usize,
    scores_out: []f32,
    sel_out: []u32,
) Allocator.Error!void {
    const n_vis = k_cache.len;
    std.debug.assert(q.len == n_heads and scores_out.len == n_vis);
    for (0..n_vis) |t| {
        var total: f32 = 0.0;
        for (0..n_heads) |h| {
            var dot: f32 = 0.0;
            for (0..head_dim) |d| dot += q[h][d] * k_cache[t][d];
            if (dot > 0.0) {
                total += (w[h] * weights_scale) * dot;
            }
        }
        scores_out[t] = total;
    }

    if (n_vis <= k_sel) {
        for (0..n_vis) |i| sel_out[i] = @intCast(i);
        return;
    }

    const Pair = struct { score: f32, pos: u32 };
    const pairs = try gpa.alloc(Pair, n_vis);
    defer gpa.free(pairs);
    for (0..n_vis) |t| pairs[t] = .{ .score = scores_out[t], .pos = @intCast(t) };

    std.mem.sort(Pair, pairs, {}, struct {
        fn lessThan(_: void, a: Pair, b: Pair) bool {
            if (a.score != b.score) return a.score > b.score;
            return a.pos < b.pos;
        }
    }.lessThan);

    for (0..k_sel) |i| sel_out[i] = pairs[i].pos;
    std.mem.sort(u32, sel_out[0..k_sel], {}, std.sort.asc(u32));
}

test "DSA 1M-context VRAM budget fits strictly under 6.1 GiB in Q8_0 mode" {
    const ctx_1m: u32 = 1_048_576;
    const kv_q8_bytes = totalKvCacheBytes(ctx_1m, true);
    const dsa_bytes = totalStateBytes(ctx_1m);
    const combined_mib = (kv_q8_bytes + dsa_bytes) / (1024 * 1024);
    // 8 MQA + 1 MTP in Q8_0 (4896 MiB) + 9 Indexer K in int8 (1188 MiB) + 17 MiB scratch = ~6101 MiB (< 6.0 GiB!)
    try std.testing.expect(combined_mib <= 6_150);
    // Dense (4.7 GiB) + GDP (0.15 GiB) + Scratch (0.06 GiB) + 1M KV+DSA (6.0 GiB) = ~10.9 GiB -> >10 GiB left under 22 GiB!
    try std.testing.expect(kv_q8_bytes < totalKvCacheBytes(ctx_1m, false));
}

test "DSA CPU reference scoring, ReLU weighting, and deterministic top-2048 selection" {
    const gpa = std.testing.allocator;
    const n_vis: usize = 4096;
    const k_cache = try gpa.alloc([head_dim]f32, n_vis);
    defer gpa.free(k_cache);

    var prng = std.Random.DefaultPrng.init(0x5eed_1210);
    const rng = prng.random();

    var q: [n_heads][head_dim]f32 = undefined;
    for (0..n_heads) |h| {
        for (0..head_dim) |d| q[h][d] = (rng.float(f32) - 0.5) * 2.0;
    }
    const w = [n_heads]f32{ 1.5, -0.4, 0.9, 0.7 };

    for (0..n_vis) |t| {
        for (0..head_dim) |d| k_cache[t][d] = (rng.float(f32) - 0.5) * 2.0;
    }
    // Plant 3 strong needle keys matching q[0] at positions 17, 1337, 3999
    const needles = [_]usize{ 17, 1337, 3999 };
    for (needles) |np| {
        for (0..head_dim) |d| k_cache[np][d] = q[0][d] * 3.0;
    }

    const scores = try gpa.alloc(f32, n_vis);
    defer gpa.free(scores);
    var sel: [topk]u32 = undefined;
    try cpuScoreAndTopK(gpa, &q, w, k_cache, topk, scores, &sel);

    // Must be strictly sorted ascending and contain all 3 planted needles
    for (1..topk) |i| try std.testing.expect(sel[i - 1] < sel[i]);
    for (needles) |np| {
        var found = false;
        for (sel) |p| {
            if (p == np) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }
}

/// Deterministic `±1.0` RHT256 diagonal signs (`D`), bit-exact with `src/blocks/qwen4/sealkv.zig`.
pub const sealkv_signs: [sealkv_head_dim]f32 = blk: {
    var out: [sealkv_head_dim]f32 = undefined;
    var state: u32 = 0x5E41_4B56;
    for (&out) |*dst| {
        state = state *% 1664525 +% 1013904223;
        dst.* = if ((state >> 31) == 0) 1.0 else -1.0;
    }
    break :blk out;
};

fn cpuFwht256InPlace(v: *[sealkv_head_dim]f32) void {
    var step: usize = 1;
    while (step < sealkv_head_dim) : (step *= 2) {
        var base: usize = 0;
        while (base < sealkv_head_dim) : (base += step * 2) {
            for (0..step) |j| {
                const a = v[base + j];
                const b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
        }
    }
}

/// CPU reference forward `RHT256` (`H_256 D / 16`) in place.
pub fn cpuRht256(v: *[sealkv_head_dim]f32) void {
    for (0..sealkv_head_dim) |i| v[i] *= sealkv_signs[i];
    cpuFwht256InPlace(v);
    for (0..sealkv_head_dim) |i| v[i] *= 1.0 / 16.0;
}

/// CPU reference inverse `RHT256` (`D H_256 / 16`) in place.
pub fn cpuInvRht256(v: *[sealkv_head_dim]f32) void {
    cpuFwht256InPlace(v);
    for (0..sealkv_head_dim) |i| v[i] *= (1.0 / 16.0) * sealkv_signs[i];
}

/// CPU reference SealKV asymmetric `Q4_1` packer (`160 B/vec`), bit-exact with `mqaWriteKvQ4BatchKernel`.
pub fn cpuQuantQ4Row(v: *const [sealkv_head_dim]f32, out: *[kv_sealkv_q4_row_bytes]u8) void {
    const words: *[32]u32 = @ptrCast(@alignCast(out[0..sealkv_params_offset]));
    const params: *[sealkv_subs_per_head]u32 = @ptrCast(@alignCast(out[sealkv_params_offset..kv_sealkv_q4_row_bytes]));
    for (0..sealkv_subs_per_head) |sub| {
        const base = sub * sealkv_sub_elems;
        var bmin_raw: f32 = v[base];
        var bmax: f32 = v[base];
        for (1..sealkv_sub_elems) |k| {
            bmin_raw = @min(bmin_raw, v[base + k]);
            bmax = @max(bmax, v[base + k]);
        }
        const bmin_f16: f16 = @floatCast(bmin_raw);
        const bmin_q: f32 = @floatCast(bmin_f16);
        const span = @max(bmax - bmin_q, 0.0);
        const scale_f16: f16 = @floatCast(span * (1.0 / 15.0));
        const scale_q: f32 = @floatCast(scale_f16);
        const inv_s: f32 = if (scale_q > 0.0) 1.0 / scale_q else 0.0;
        const s_bits: u32 = @as(u16, @bitCast(scale_f16));
        const m_bits: u32 = @as(u16, @bitCast(bmin_f16));
        params[sub] = s_bits | (m_bits << 16);
        for (0..4) |lane_in_sub| {
            const lane = sub * 4 + lane_in_sub;
            var word: u32 = 0;
            for (0..8) |i| {
                const qf = @max(0.0, @min(15.0, @round((v[lane * 8 + i] - bmin_q) * inv_s)));
                const nib: u32 = @intFromFloat(qf);
                word |= nib << @as(u5, @intCast(i * 4));
            }
            words[lane] = word;
        }
    }
}

/// CPU reference SealKV asymmetric `Q4_1` unpacker (`160 B/vec -> 256 x f32`).
pub fn cpuDequantQ4Row(row: *const [kv_sealkv_q4_row_bytes]u8, out: *[sealkv_head_dim]f32) void {
    const words: *const [32]u32 = @ptrCast(@alignCast(row[0..sealkv_params_offset]));
    const params: *const [sealkv_subs_per_head]u32 = @ptrCast(@alignCast(row[sealkv_params_offset..kv_sealkv_q4_row_bytes]));
    for (0..sealkv_subs_per_head) |sub| {
        const raw = params[sub];
        const scale: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw)))));
        const xmin: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw >> 16)))));
        for (0..4) |lane_in_sub| {
            const lane = sub * 4 + lane_in_sub;
            const word = words[lane];
            for (0..8) |i| {
                const nib: f32 = @floatFromInt((word >> @as(u5, @intCast(i * 4))) & 0xF);
                out[lane * 8 + i] = nib * scale + xmin;
            }
        }
    }
}

test "SealKV RHT256 orthogonality (R^T R = I < 1e-5) and inner-product invariance" {
    var prng = std.Random.DefaultPrng.init(0x5E41_4B56);
    const rng = prng.random();
    var q: [sealkv_head_dim]f32 = undefined;
    var k: [sealkv_head_dim]f32 = undefined;
    for (&q, &k) |*qv, *kv| {
        qv.* = rng.floatNorm(f32);
        kv.* = rng.floatNorm(f32);
    }
    var dot_orig: f64 = 0.0;
    for (q, k) |qv, kv| dot_orig += @as(f64, qv) * @as(f64, kv);

    var q_rot = q;
    var k_rot = k;
    cpuRht256(&q_rot);
    cpuRht256(&k_rot);

    var dot_rot: f64 = 0.0;
    for (q_rot, k_rot) |qv, kv| dot_rot += @as(f64, qv) * @as(f64, kv);
    try std.testing.expectApproxEqAbs(dot_orig, dot_rot, 1e-4);

    var q_back = q_rot;
    cpuInvRht256(&q_back);
    for (q, q_back) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);

    // Check full basis columns: R^T R e_j == e_j to < 1e-5 for representative axes
    for ([_]usize{ 0, 1, 7, 31, 64, 127, 255 }) |axis| {
        var e: [sealkv_head_dim]f32 = @splat(0.0);
        e[axis] = 1.0;
        cpuRht256(&e);
        cpuInvRht256(&e);
        for (0..sealkv_head_dim) |i| {
            const expected: f32 = if (i == axis) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, e[i], 1e-5);
        }
    }
}

test "SealKV Q4_1 quant/dequant round-trip accuracy and 1M VRAM budget" {
    var prng = std.Random.DefaultPrng.init(0xCAFE_4100);
    const rng = prng.random();
    var v: [sealkv_head_dim]f32 = undefined;
    for (&v, 0..) |*slot, i| {
        // Include strong channel outliers (mimicking NoPE MQA KV spikes) to verify RHT256 spreading!
        const outlier: f32 = if (i == 3 or i == 117) 25.0 else 1.0;
        slot.* = rng.floatNorm(f32) * outlier + 0.75;
    }
    var v_rot = v;
    cpuRht256(&v_rot);

    var buf: [kv_sealkv_q4_row_bytes]u8 align(16) = undefined;
    cpuQuantQ4Row(&v_rot, &buf);

    var deq_rot: [sealkv_head_dim]f32 = undefined;
    cpuDequantQ4Row(&buf, &deq_rot);

    var deq = deq_rot;
    cpuInvRht256(&deq);

    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (v, deq) |a, b| {
        const d = @as(f64, a) - @as(f64, b);
        err_sq += d * d;
        ref_sq += @as(f64, a) * @as(f64, a);
    }
    const rel_l2 = @sqrt(err_sq / ref_sq);
    try std.testing.expect(rel_l2 < 0.08);

    // Verify 1M-context VRAM savings: Q4_1 (`2880 MiB`) saves `2016 MiB` (`+632` hot slabs) vs Q8_0 (`4896 MiB`)!
    const ctx_1m: u32 = 1_048_576;
    const q4_bytes = totalKvCacheBytesForMode(ctx_1m, .sealkv_q4_1);
    const q8_bytes = totalKvCacheBytesForMode(ctx_1m, .q8_0);
    try std.testing.expectEqual(@as(usize, 2880 * 1024 * 1024), q4_bytes);
    try std.testing.expectEqual(@as(usize, 2016 * 1024 * 1024), q8_bytes - q4_bytes);
}
