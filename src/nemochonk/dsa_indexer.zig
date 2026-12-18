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
/// Maximum batch width supported by `stepBatch` / `mtpStepBatch`.
pub const max_batch: usize = 4;
/// Model hidden dimension (`dim`).
pub const dim: u32 = 3072;
/// Byte stride per token of one compact `Q8_0` MQA K or V vector (`256 x i8 + 8 x f16`, 16-byte aligned).
pub const kv_q8_row_bytes: usize = 272;
/// Byte stride per token of one `F16` MQA K or V vector (`256 x f16`).
pub const kv_f16_row_bytes: usize = 512;
/// Maximum threshold-bucket candidates buffered between Filter and Finalize stages.
pub const max_eq_cands: u32 = 16384;
/// Default context length threshold above which `kv_q8` is enabled automatically.
pub const auto_kv_q8_threshold: u32 = 65_536;
/// Number of Split-K FlashDecoding splits for long/sparse NoPE MQA (`pos >= 512`).
pub const flash_splits: u32 = 8;
/// Context position threshold above which Split-K FlashDecoding activates (`128` CTAs on 82 SMs).
pub const flash_split_threshold: u32 = 512;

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
    topk_hist: cuda.Function,
    topk_filter: cuda.Function,
    topk_finalize: cuda.Function,
    mqa_write_kv_q8_batch: cuda.Function,
    mqa_attn_q8_batch: cuda.Function,
    mqa_attn_q8_split: cuda.Function,
    mqa_attn_f16_split: cuda.Function,
    mqa_attn_reduce: cuda.Function,

    /// Resolves all DSA and compact `Q8_0` KV kernel handles from the compiled module.
    pub fn load(module: *cuda.Module) cuda.Error!DsaKernels {
        return .{
            .layer_norm_q8_batch = try module.function("dsaLayerNormQ8BatchKernel"),
            .prep_qk_write_cache_batch = try module.function("dsaPrepQKWriteCacheBatchKernel"),
            .score_batch = try module.function("dsaScoreBatchKernel"),
            .topk_hist = try module.function("dsaTopkHistKernel"),
            .topk_filter = try module.function("dsaTopkFilterKernel"),
            .topk_finalize = try module.function("dsaTopkFinalizeKernel"),
            .mqa_write_kv_q8_batch = try module.function("mqaWriteKvQ8BatchKernel"),
            .mqa_attn_q8_batch = try module.function("mqaAttnQ8BatchKernel"),
            .mqa_attn_q8_split = try module.function("mqaAttnQ8SplitKernel"),
            .mqa_attn_f16_split = try module.function("mqaAttnF16SplitKernel"),
            .mqa_attn_reduce = try module.function("mqaAttnReduceKernel"),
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
    scratch += align256(max_batch * 16 * flash_splits * 256 * 4); // d_mqa_part_o (512 KiB)
    scratch += align256(max_batch * 16 * flash_splits * 4); // d_mqa_part_m
    scratch += align256(max_batch * 16 * flash_splits * 4); // d_mqa_part_l
    return k_q8_bytes + k_sc_bytes + scratch;
}

/// Computes the total VRAM footprint (`bytes`) of all 9 MQA layers' KV caches
/// (`8` backbone + `1` MTP) for `max_ctx` tokens in either `Q8_0` or `F16` mode.
pub fn totalKvCacheBytes(max_ctx: u32, use_kv_q8: bool) usize {
    const row_b: usize = if (use_kv_q8) kv_q8_row_bytes else kv_f16_row_bytes;
    return num_indexers * 2 * @as(usize, max_ctx) * row_b;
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
    d_mqa_part_o: DevicePtr, // [4 * 16 * 8 * 256] f32
    d_mqa_part_m: DevicePtr, // [4 * 16 * 8] f32
    d_mqa_part_l: DevicePtr, // [4 * 16 * 8] f32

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
        const o_part_o = alloc_off(&off, max_batch * 16 * flash_splits * 256 * 4);
        const o_part_m = alloc_off(&off, max_batch * 16 * flash_splits * 4);
        const o_part_l = alloc_off(&off, max_batch * 16 * flash_splits * 4);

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

    /// Zeroes global radix histogram and atomic arrival counters before a new sequence.
    pub fn reset(self: *DsaState) cuda.Error!void {
        try cuda.memory.memsetD8(self.d_hist, 0, max_batch * 2048 * 4);
        try cuda.memory.memsetD8(self.d_meta, 0, max_batch * 16 * 4);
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

    /// Dispatches KV cache write + dense/sparse NoPE MQA attention in either
    /// compact `Q8_0` (`272 B/vec`) or `F16` (`512 B/vec`) KV format.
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
        if (eng.use_kv_q8) {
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
        } else if (use_split) {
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
