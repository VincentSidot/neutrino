//! Batched MQA & DeepSeek Sparse Attention (DSA) Lightning Indexer prefill
//! helpers for NemoChonk-Nano-95B-A7B (`#134`).
//!
//! Eliminates the `sub = 4` sequential fallback for compact `Q8_0` and
//! `SealKV-Q4_1` (`256k` / `1M` ctx) by batching:
//! - Indexer `wk_wproj` + `q_input_norm` + `wq_b` via `IMMA.16832` GEMMs
//! - Indexer scoring via `BM=64, BN=64, K=128` `IMMA.16832` (`dsaScoreImma64Kernel`)
//!   with zero extra VRAM (sub-batch scratch carved from GDP-unused `ws.d_qkv_act`
//!   and `ws.d_mixer_out`!)
//! - Batched 3-stage multi-CTA IEEE-754 Radix Top-2048 selection
//! - Batched `writeMqaKv` + 8-Q-head × 8-KV-token tiled MQA attention across all
//!   three KV formats (`.f16`, `.q8_0`, `.sealkv_q4_1`) in both dense (`<= 2048`)
//!   and sparse (`> 2048`) regimes.

const cuda = @import("cuda");
const engine_mod = @import("engine.zig");
const loader_mod = @import("loader.zig");
const dsa_mod = @import("dsa_indexer.zig");
const prefill_mod = @import("prefill.zig");

const DevicePtr = cuda.DevicePtr;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const PrefillWorkspace = prefill_mod.PrefillWorkspace;
const BlockWeights = loader_mod.BlockWeights;

const dim = engine_mod.dim;

fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}

fn launchMqaAttentionPrefill(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    mixer_slot: usize,
    kc_ptr: DevicePtr,
    vc_ptr: DevicePtr,
    d_sel_pos: DevicePtr,
    chunk_pos0: u32,
    r_u32: u32,
    use_sparse: bool,
) cuda.Error!void {
    const sparse_flag: u32 = if (use_sparse) 1 else 0;
    switch (eng.kv_mode) {
        .f16 => {
            try cuda.launch(eng.k.mqa_attn_prefill, .{
                .grid = .{ .x = 2, .y = r_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ ws.d_q_raw, ws.d_k_raw, ws.d_v_raw, kc_ptr, vc_ptr, d_sel_pos, ws.d_attn_out, chunk_pos0, sparse_flag });
        },
        .q8_0 => {
            try cuda.launch(eng.dsa_k.mqa_attn_q8_prefill, .{
                .grid = .{ .x = 2, .y = r_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ ws.d_q_raw, kc_ptr, vc_ptr, d_sel_pos, ws.d_attn_out, chunk_pos0, sparse_flag });
        },
        .sealkv_q4_1 => {
            try cuda.launch(eng.dsa_k.mqa_attn_q4_prefill, .{
                .grid = .{ .x = 2, .y = r_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{
                ws.d_q_raw,
                kc_ptr,
                vc_ptr,
                eng.dsa_state.layerSinkK(mixer_slot),
                eng.dsa_state.layerSinkV(mixer_slot),
                d_sel_pos,
                ws.d_attn_out,
                chunk_pos0,
                sparse_flag,
                eng.dsa_state.sealkv_sink_limit,
            });
        },
    }
}

/// Runs one complete batched NoPE MQA + DSA Lightning Indexer mixer layer over
/// `r_u32` tokens starting at `chunk_pos0`, handling `.f16`, `.q8_0`, and
/// `.sealkv_q4_1` KV caches in both dense (`<= 2048`) and sparse (`> 2048`) regimes.
pub fn runMqaMixerPrefill(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    bw: BlockWeights,
    mixer_slot: usize,
    chunk_pos0: u32,
    r_u32: u32,
) cuda.Error!void {
    const r_usize: usize = @intCast(r_u32);
    const kc_ptr = eng.mqa_k_cache + mixer_slot * eng.mqa_kv_layer_stride;
    const vc_ptr = eng.mqa_v_cache + mixer_slot * eng.mqa_kv_layer_stride;
    const idx_w = bw.mqa.indexer;
    const kc_idx_q8 = eng.dsa_state.layerKCacheQ8(mixer_slot);
    const kc_idx_sc = eng.dsa_state.layerKCacheSc(mixer_slot);

    if (chunk_pos0 + r_u32 <= dsa_mod.topk) {
        // Dense causal regime (`0..2047`): skip DSA query projection, scoring, and top-K!
        // Populate DSA indexer K cache (int8) in 2 batched launches before `wq` overwrites `d_q_raw`.
        try prefill_mod.launchGemmQ8(eng, idx_w.wk_wproj, ws.d_x_q8, ws.d_x_sc, ws.d_q_raw, dsa_mod.head_dim + dsa_mod.n_heads, dim, r_u32, 0);
        try cuda.launch(eng.dsa_k.prep_qk_write_cache_batch, .{
            .grid = .{ .x = r_u32 },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{
            ws.d_q_raw,
            ws.d_attn_out,
            idx_w.k_ln_w,
            idx_w.k_ln_b,
            kc_idx_q8,
            kc_idx_sc,
            ws.d_mixer_out,
            ws.d_k_raw,
            chunk_pos0,
            dsa_mod.norm_eps,
        });

        try prefill_mod.launchGemmQ8(eng, bw.mqa.wq, ws.d_x_q8, ws.d_x_sc, ws.d_q_raw, 4096, dim, r_u32, 0);
        try prefill_mod.launchGemmQ8(eng, bw.mqa.wk, ws.d_x_q8, ws.d_x_sc, ws.d_k_raw, 256, dim, r_u32, 0);
        try prefill_mod.launchGemmQ8(eng, bw.mqa.wv, ws.d_x_q8, ws.d_x_sc, ws.d_v_raw, 256, dim, r_u32, 0);

        try eng.dsa_state.writeMqaKv(eng, ws.d_k_raw, ws.d_v_raw, kc_ptr, vc_ptr, chunk_pos0, r_u32);
        try launchMqaAttentionPrefill(eng, ws, mixer_slot, kc_ptr, vc_ptr, ws.d_mixer_out, chunk_pos0, r_u32, false);
    } else {
        // Sparse DSA regime (`chunk_pos0 + r_u32 > 2048`): 100% batched with ZERO extra VRAM!
        // Alias GDP-unused Section B buffers (`d_mixer_out`, `d_gate`, `d_qkv_act`):
        // - `d_mixer_out` (12 KiB * R) holds `d_sel_pos` (8 KiB * R) + `d_idx_q_q8` (0.5 KiB * R) + `d_idx_w_eff` (16 B * R)
        const d_sel_pos = ws.d_mixer_out;
        const d_idx_q_q8 = d_sel_pos + align256(r_usize * dsa_mod.topk * 4);
        const d_idx_w_eff = d_idx_q_q8 + align256(r_usize * dsa_mod.n_heads * (dsa_mod.head_dim / 4) * 4);
        // - `d_gate` (6 KiB * R) holds `q_input_norm` Q8 activations (3.375 KiB * R)
        const d_q_in_q8 = ws.d_gate;
        const d_q_in_sc = d_q_in_q8 + align256(r_usize * dim);
        // - `d_qkv_act` (67.5 KiB * max_chunk) temporarily holds `kw_raw` + `q_raw` before scoring
        const d_kw_raw = ws.d_qkv_act;
        const d_q_idx_raw = d_kw_raw + align256(r_usize * (dsa_mod.head_dim + dsa_mod.n_heads) * 4);

        // 1. Batched DSA Indexer projections + K cache write (`IMMA.16832` GEMMs!)
        try prefill_mod.launchGemmQ8(eng, idx_w.wk_wproj, ws.d_x_q8, ws.d_x_sc, d_kw_raw, dsa_mod.head_dim + dsa_mod.n_heads, dim, r_u32, 0);
        try cuda.launch(eng.dsa_k.layer_norm_q8_batch, .{
            .grid = .{ .x = r_u32 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ ws.d_x_f32, idx_w.q_ln_w, idx_w.q_ln_b, d_q_in_q8, d_q_in_sc, dsa_mod.norm_eps });
        try prefill_mod.launchGemmQ8(eng, idx_w.wq_b, d_q_in_q8, d_q_in_sc, d_q_idx_raw, dsa_mod.n_heads * dsa_mod.head_dim, dim, r_u32, 0);
        try cuda.launch(eng.dsa_k.prep_qk_write_cache_batch, .{
            .grid = .{ .x = r_u32 },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ d_kw_raw, d_q_idx_raw, idx_w.k_ln_w, idx_w.k_ln_b, kc_idx_q8, kc_idx_sc, d_idx_q_q8, d_idx_w_eff, chunk_pos0, dsa_mod.norm_eps });

        // 2. Sub-batched `IMMA.16832` DSA Scoring + Radix Top-2048 into `d_sel_pos[0..R*2048]`
        const n_keys_max: u32 = chunk_pos0 + r_u32;
        const score_stride_max: u32 = (n_keys_max + 15) & ~@as(u32, 15);
        const per_tok_scores: usize = @as(usize, score_stride_max) * 4;
        const qkv_bytes: usize = @as(usize, ws.max_chunk) * 16896 * 4;
        const max_s_single: usize = qkv_bytes / per_tok_scores;

        // When enough tokens run in parallel (`>= 16` CTAs) and `n_keys <= 131k`,
        // `dsaTopkSingleCtaKernel` (1 CTA/tok in SMEM) eliminates 64x CTA launches,
        // global histogram/meta/cands buffers, and `memsetD8Async`, while doubling `sub_cap`!
        const use_single_cta = (r_u32 >= 16) and (max_s_single >= 16) and (n_keys_max <= 131_072);

        var sub_cap: u32 = undefined;
        var d_scores: DevicePtr = undefined;
        var d_hist: DevicePtr = 0;
        var d_meta: DevicePtr = 0;
        var d_cands: DevicePtr = 0;

        if (use_single_cta) {
            sub_cap = @intCast(@min(r_usize, @min(max_s_single, @as(usize, 256))));
            d_scores = ws.d_qkv_act;
        } else {
            const per_tok_hist: usize = 2048 * 4;
            const per_tok_meta: usize = 16 * 4;
            const per_tok_cands: usize = (@as(usize, dsa_mod.topk) + @as(usize, dsa_mod.max_eq_cands)) * 2 * 4;
            const per_tok: usize = per_tok_scores + per_tok_hist + per_tok_meta + per_tok_cands;
            const max_s_ws: usize = if (qkv_bytes > 1024) (qkv_bytes - 1024) / per_tok else 0;
            if (max_s_ws >= 4) {
                sub_cap = @intCast(@min(r_usize, @min(max_s_ws, @as(usize, 128))));
                const sub_usize: usize = @intCast(sub_cap);
                var off: usize = 0;
                d_scores = ws.d_qkv_act + off;
                off += align256(sub_usize * per_tok_scores);
                d_hist = ws.d_qkv_act + off;
                off += align256(sub_usize * per_tok_hist);
                d_meta = ws.d_qkv_act + off;
                off += align256(sub_usize * per_tok_meta);
                d_cands = ws.d_qkv_act + off;
                try cuda.memory.memsetD8Async(d_hist, 0, sub_usize * per_tok_hist, eng.stream);
                try cuda.memory.memsetD8Async(d_meta, 0, sub_usize * per_tok_meta, eng.stream);
            } else {
                sub_cap = @min(r_u32, @as(u32, engine_mod.max_batch));
                d_scores = eng.dsa_state.d_scores;
                d_hist = eng.dsa_state.d_hist;
                d_meta = eng.dsa_state.d_meta;
                d_cands = eng.dsa_state.d_cands;
            }
        }

        var st: u32 = 0;
        while (st < r_u32) {
            const cur_s: u32 = @min(sub_cap, r_u32 - st);
            const sub_pos: u32 = chunk_pos0 + st;
            if (sub_pos + cur_s > dsa_mod.topk) {
                const n_sub_keys: u32 = sub_pos + cur_s;
                const sub_stride: u32 = (n_sub_keys + 15) & ~@as(u32, 15);
                const d_q_sub = d_idx_q_q8 + @as(usize, st) * dsa_mod.n_heads * (dsa_mod.head_dim / 4) * 4;
                const d_w_sub = d_idx_w_eff + @as(usize, st) * dsa_mod.n_heads * 4;
                const d_sel_sub = d_sel_pos + @as(usize, st) * dsa_mod.topk * 4;

                if (cur_s > 4) {
                    try cuda.launch(eng.dsa_k.score_imma64, .{
                        .grid = .{ .x = (n_sub_keys + 63) / 64, .y = (cur_s + 63) / 64 },
                        .block = .{ .x = 128 },
                        .stream = eng.stream,
                    }, .{ d_q_sub, d_w_sub, kc_idx_q8, kc_idx_sc, d_scores, sub_pos, cur_s, sub_stride });
                } else {
                    const score_ctas: u32 = @min((n_sub_keys + 31) / 32, 256);
                    try cuda.launch(eng.dsa_k.score_batch, .{
                        .grid = .{ .x = score_ctas },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_q_sub, d_w_sub, kc_idx_q8, kc_idx_sc, d_scores, sub_pos, cur_s, sub_stride });
                }

                if (use_single_cta) {
                    try cuda.launch(eng.dsa_k.topk_single_cta, .{
                        .grid = .{ .x = cur_s },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_scores, d_sel_sub, sub_pos, sub_stride });
                } else {
                    try cuda.launch(eng.dsa_k.topk_hist, .{
                        .grid = .{ .x = 64, .y = cur_s },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_scores, d_hist, d_meta, d_sel_sub, sub_pos, sub_stride });
                    try cuda.launch(eng.dsa_k.topk_filter, .{
                        .grid = .{ .x = 64, .y = cur_s },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_scores, d_meta, d_cands, sub_pos, sub_stride });
                    try cuda.launch(eng.dsa_k.topk_finalize, .{
                        .grid = .{ .x = cur_s },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ d_scores, d_meta, d_cands, d_sel_sub, sub_pos, sub_stride });
                }
            }
            st += cur_s;
        }

        // 3. Batched MQA Q/K/V projections + batched KV write + batched sparse tiled attention!
        try prefill_mod.launchGemmQ8(eng, bw.mqa.wq, ws.d_x_q8, ws.d_x_sc, ws.d_q_raw, 4096, dim, r_u32, 0);
        try prefill_mod.launchGemmQ8(eng, bw.mqa.wk, ws.d_x_q8, ws.d_x_sc, ws.d_k_raw, 256, dim, r_u32, 0);
        try prefill_mod.launchGemmQ8(eng, bw.mqa.wv, ws.d_x_q8, ws.d_x_sc, ws.d_v_raw, 256, dim, r_u32, 0);

        try eng.dsa_state.writeMqaKv(eng, ws.d_k_raw, ws.d_v_raw, kc_ptr, vc_ptr, chunk_pos0, r_u32);
        try launchMqaAttentionPrefill(eng, ws, mixer_slot, kc_ptr, vc_ptr, d_sel_pos, chunk_pos0, r_u32, true);
    }

    // 4. Quantize attention output -> `wo` projection (safe to write `ws.d_mixer_out` now!)
    try eng.launchQuantQ8(ws.d_attn_out, ws.d_x_q8, ws.d_x_sc, r_u32 * 4096);
    try prefill_mod.launchGemmQ8(eng, bw.mqa.wo, ws.d_x_q8, ws.d_x_sc, ws.d_mixer_out, dim, 4096, r_u32, 0);
}
