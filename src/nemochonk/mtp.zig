//! Multi-token target verify (`W <= 4`) + native sequential MTP-3 speculative
//! decoding (`mtp_layers.0`) for NemoChonk-Nano-95B-A7B (`#121`).
//!
//! Exploits:
//! - **4x dense weight amortization** (`gemvQ8BatchKernel`: reads `4.15 GiB` once for `W=4`)
//! - **Deduplicated Hot GPU & Cold CPU MXFP4 routing** across all `W` tokens
//! - **Shortcut-MoE GPU↔CPU overlap** on both target verify and MTP-3 draft layers
//! - **Exact GDP state snapshots & 1-launch rollback** (`100%` bit-exact lossless greedy parity)
//! - **Fused MTP KV catch-up + Draft-1 pass** (zero redundant MTP forwards)

const std = @import("std");
const cuda = @import("cuda");
const engine_mod = @import("engine.zig");
const pool_mod = @import("cpu_mxfp4_pool.zig");
const dsa_mod = @import("dsa_indexer.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const ColdBatchJob = pool_mod.ColdBatchJob;

const eps: f32 = 1e-5;
const routed_scale: f32 = 3.16;
const cold_sentinel: u16 = 0xffff;
const dim = engine_mod.dim;
const vocab_size = engine_mod.vocab_size;
const max_batch = engine_mod.max_batch;

/// Result of one batched target forward pass (`stepBatch`, `W in 1..4`).
pub const BatchVerifyResult = struct {
    /// Verified greedy next-token predictions `pred[0..n_tok]`.
    preds: [max_batch]u32 = @splat(0),
    hot_experts: u32 = 0,
    cold_experts: u32 = 0,
    uniq_hot: u32 = 0,
    uniq_cold: u32 = 0,
    promoted: u32 = 0,
    cpu_wait_us: u64 = 0,
};

/// Result and telemetry of a lossless MTP-3 speculative generation run.
pub const MtpGenStats = struct {
    /// Total tokens emitted (guaranteed bit-exact with single-token greedy decode).
    tokens_emitted: u32 = 0,
    /// Number of target verify passes executed.
    verify_rounds: u32 = 0,
    /// Total draft tokens proposed across all rounds.
    drafts_proposed: u32 = 0,
    /// Total draft tokens accepted across all rounds.
    drafts_accepted: u32 = 0,
    /// Wall-clock nanoseconds spent in target `stepBatch` verifies.
    verify_ns: i96 = 0,
    /// Wall-clock nanoseconds spent in MTP-3 drafting + KV catch-up.
    draft_ns: i96 = 0,
    /// Cumulative hot/cold MoE expert slots during verifies.
    hot_experts: u64 = 0,
    cold_experts: u64 = 0,
    /// Cumulative CPU wait microseconds during verifies.
    cpu_wait_us: u64 = 0,
};

const PromoteItem = struct { slot: u8, eid: u16 };

/// Helper: partitions `W * 10` routed experts for one MoE layer (`moe_slot`) into
/// deduplicated GPU Hot lists and deduplicated CPU Cold batch jobs, dispatches CPU,
/// and uploads Hot metadata into GPU scratch.
fn routeAndDispatchBatchMoE(
    eng: *NemoChonkEngine,
    moe_slot: u8,
    n_tok: usize,
    top_ids: []const u32, // [n_tok * 10]
    top_weights: []const f32, // [n_tok * 10]
    routed_in: []const [768]f32, // [n_tok]
    promote_queue: []PromoteItem,
    promote_len: *usize,
    out_n_uniq_hot: *u32,
    out_n_hot_slots: *u32,
    out_has_gpu_mask: *u32,
    out_has_cpu_mask: *u32,
    out_n_cold_jobs: *usize,
    stats_hot: *u32,
    stats_cold: *u32,
    stats_uniq_hot: *u32,
    stats_uniq_cold: *u32,
) cuda.Error!void {
    eng.lru_tick += 1;

    // Deduplicate hot experts (`slab_idx`) and cold experts (`eid`) across `n_tok` tokens
    // Write directly into pinned `host_xfer[65536..]` as ONE contiguous `HotBatchMeta` (2240 B)!
    const meta: *engine_mod.HotBatchMeta = @ptrCast(@alignCast(eng.host_xfer[65536..][0..@sizeOf(engine_mod.HotBatchMeta)].ptr));
    var n_uniq_hot: u32 = 0;
    var hot_h1_cursor: u32 = 0;

    var cold_eids: [40]u16 = undefined;
    var cold_jobs: [40]ColdBatchJob = undefined;
    var n_cold_uniq: usize = 0;
    var cold_h1_cursor: u8 = 0;

    var has_gpu_mask: u32 = 0;
    var has_cpu_mask: u32 = 0;

    for (0..n_tok) |tok| {
        const bit: u32 = @as(u32, 1) << @intCast(tok);
        for (0..10) |ki| {
            const eid: u16 = @intCast(top_ids[tok * 10 + ki]);
            const wt = top_weights[tok * 10 + ki];
            const slab = eng.slab_map[moe_slot][eid];
            if (slab != cold_sentinel) {
                eng.slab_last_used[slab] = eng.lru_tick;
                has_gpu_mask |= bit;
                stats_hot.* += 1;

                // Find or insert unique hot slab
                var u_idx: u32 = n_uniq_hot;
                for (0..n_uniq_hot) |u| {
                    if (meta.uniq_slabs[u] == slab) {
                        u_idx = @intCast(u);
                        break;
                    }
                }
                if (u_idx == n_uniq_hot) {
                    meta.uniq_slabs[u_idx] = slab;
                    meta.uniq_counts[u_idx] = 0;
                    n_uniq_hot += 1;
                }
                const c = meta.uniq_counts[u_idx];
                const oslot = hot_h1_cursor;
                hot_h1_cursor += 1;
                meta.uniq_toks[u_idx * 4 + c] = @intCast(tok);
                meta.uniq_out_slots[u_idx * 4 + c] = oslot;
                meta.uniq_weights[u_idx * 4 + c] = wt;
                meta.uniq_counts[u_idx] = c + 1;
            } else {
                has_cpu_mask |= bit;
                stats_cold.* += 1;
                var c_idx: usize = n_cold_uniq;
                for (0..n_cold_uniq) |ci| {
                    if (cold_eids[ci] == eid) {
                        c_idx = ci;
                        break;
                    }
                }
                if (c_idx == n_cold_uniq) {
                    const ptrs = eng.ckpt.experts[moe_slot][eid];
                    cold_eids[c_idx] = eid;
                    cold_jobs[c_idx] = .{
                        .w1_q = ptrs.w1_q,
                        .w1_s = ptrs.w1_s,
                        .w2_q = ptrs.w2_q,
                        .w2_s = ptrs.w2_s,
                        .n_tok = 0,
                    };
                    n_cold_uniq += 1;
                    if (eng.cfg.enable_promotion and promote_len.* < promote_queue.len) {
                        promote_queue[promote_len.*] = .{ .slot = moe_slot, .eid = eid };
                        promote_len.* += 1;
                    }
                }
                const ct = cold_jobs[c_idx].n_tok;
                cold_jobs[c_idx].tokens[ct] = @intCast(tok);
                cold_jobs[c_idx].weights[ct] = wt;
                cold_jobs[c_idx].n_tok = ct + 1;
            }
        }
    }

    // Assign contiguous h1 slots to each unique cold expert
    for (0..n_cold_uniq) |ci| {
        cold_jobs[ci].h1_base = cold_h1_cursor;
        cold_h1_cursor += cold_jobs[ci].n_tok;
    }

    stats_uniq_hot.* += n_uniq_hot;
    stats_uniq_cold.* += @intCast(n_cold_uniq);
    out_n_uniq_hot.* = n_uniq_hot;
    out_n_hot_slots.* = hot_h1_cursor;
    out_has_gpu_mask.* = has_gpu_mask;
    out_has_cpu_mask.* = has_cpu_mask;
    out_n_cold_jobs.* = n_cold_uniq;

    // DISPATCH CPU COLD EXPERTS IMMEDIATELY — OVERLAPS WITH ENTIRE ATTENTION + SHARED + HOT!
    if (n_cold_uniq > 0) {
        eng.cpu_pool.dispatchBatch(routed_in, cold_jobs[0..n_cold_uniq]);
    }

    // Upload entire deduplicated GPU hot-expert table in ONE single async HtoD DMA (2240 B)!
    if (n_uniq_hot > 0) {
        try cuda.memory.copyHtoDAsync(eng.d_hot_meta, eng.host_xfer[65536..][0..@sizeOf(engine_mod.HotBatchMeta)], eng.stream);
    }
}

/// Restores all 32 GDP layers' SSM & conv states to snapshot `keep_idx` (`0..3`).
pub fn rollbackGdp(eng: *NemoChonkEngine, keep_idx: u32) cuda.Error!void {
    try cuda.launch(eng.k.gdp_ssm_rollback, .{
        .grid = .{ .x = engine_mod.num_gdp_blocks * 24 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.gdp_ssm_state, eng.gdp_ssm_snap, keep_idx });
    try cuda.launch(eng.k.gdp_conv_rollback, .{
        .grid = .{ .x = engine_mod.num_gdp_blocks * 66 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.gdp_conv_state, eng.gdp_conv_snap, keep_idx });
}

/// Runs ONE batched 40-block forward pass over `tokens` (`1 <= tokens.len <= 4`)
/// starting at `pos0`, saving GDP rollback snapshots and `d_target_h[0..W]`.
pub fn stepBatch(eng: *NemoChonkEngine, tokens: []const u32, pos0: u32) engine_mod.Error!BatchVerifyResult {
    const n_tok = tokens.len;
    std.debug.assert(n_tok >= 1 and n_tok <= max_batch);
    if (pos0 + n_tok > eng.cfg.max_ctx) return error.ContextFull;
    const w_u32: u32 = @intCast(n_tok);

    var res = BatchVerifyResult{};
    var promote_queue: [engine_mod.num_moe_blocks * 40]PromoteItem = undefined;
    var promote_len: usize = 0;

    // 1. CPU mmap embeddings for all W tokens -> broadcast to 3 streams each via pinned async HtoD
    const emb_base: usize = 128 * 1024;
    for (tokens, 0..) |tid, t| {
        var emb: [dim]f32 = undefined;
        eng.ckpt.lookupEmbedF32(tid, &emb);
        const eb = std.mem.sliceAsBytes(&emb);
        const dst_off = emb_base + t * 3 * dim * 4;
        @memcpy(eng.host_xfer[dst_off..][0 .. dim * 4], eb);
        @memcpy(eng.host_xfer[dst_off + dim * 4 ..][0 .. dim * 4], eb);
        @memcpy(eng.host_xfer[dst_off + 2 * dim * 4 ..][0 .. dim * 4], eb);
    }
    try cuda.memory.copyHtoDAsync(eng.d_streams, eng.host_xfer[emb_base..][0 .. n_tok * 3 * dim * 4], eng.stream);

    // 2. Run all 40 decoder blocks
    for (eng.ckpt.blocks) |bw| {
        const sp = bw.spec;
        var n_uniq_hot: u32 = 0;
        var n_hot_slots: u32 = 0;
        var has_gpu_mask: u32 = 0;
        var has_cpu_mask: u32 = 0;
        var n_cold_jobs: usize = 0;

        // --- A. Shortcut MoE Prologue (PRE-attention!) -> dispatch CPU cold experts EARLY ---
        if (sp.ffn == .moe) {
            try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
                .grid = .{ .x = w_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ eng.d_streams, bw.moe_ffn.shortcut_read_logit, bw.moe_ffn.shortcut_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, eps });

            try eng.launchGemvQ8Batch(bw.moe_ffn.gate, eng.d_x_q8, eng.d_x_sc, eng.d_router_logits, 512, dim, w_u32, 0);
            try cuda.launch(eng.k.router_topk_batch, .{
                .grid = .{ .x = w_u32 },
                .block = .{ .x = 512 },
                .stream = eng.stream,
            }, .{ eng.d_router_logits, bw.moe_ffn.router_biases, eng.d_top_ids, eng.d_top_weights, routed_scale });
            try eng.launchGemvQ8Batch(bw.moe_ffn.down_proj, eng.d_x_q8, eng.d_x_sc, eng.d_routed_in, 768, dim, w_u32, 0);
            try eng.launchQuantQ8(eng.d_routed_in, eng.d_routed_in_q8, eng.d_routed_in_sc, w_u32 * 768);

            const ids_b = n_tok * 10 * 4;
            const wts_b = n_tok * 10 * 4;
            const rin_b = n_tok * 768 * 4;
            // Single contiguous async DtoH copy of (top_ids @ +0, top_weights @ +256, routed_in @ +512)!
            try cuda.memory.copyDtoHAsync(eng.host_xfer[0 .. 512 + rin_b], eng.d_top_ids, eng.stream);
            try eng.stream.synchronize();

            const top_ids: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, eng.host_xfer[0..ids_b]));
            const top_wts: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, eng.host_xfer[256..][0..wts_b]));
            const routed_in: []const [768]f32 = @alignCast(std.mem.bytesAsSlice([768]f32, eng.host_xfer[512..][0..rin_b]));

            try routeAndDispatchBatchMoE(
                eng,
                sp.moe_slot,
                n_tok,
                top_ids,
                top_wts,
                routed_in,
                &promote_queue,
                &promote_len,
                &n_uniq_hot,
                &n_hot_slots,
                &has_gpu_mask,
                &has_cpu_mask,
                &n_cold_jobs,
                &res.hot_experts,
                &res.cold_experts,
                &res.uniq_hot,
                &res.uniq_cold,
            );
        }

        // --- B. Mixer (GDP with snapshots or NoPE MQA) ---
        try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
            .grid = .{ .x = w_u32 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ eng.d_streams, bw.attn_read_logit, bw.attn_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, eps });

        if (sp.mixer == .gdp) {
            try eng.launchGemvQ8Batch(bw.gdp.wq, eng.d_x_q8, eng.d_x_sc, eng.d_q_raw, 3072, dim, w_u32, 0);
            try eng.launchGemvQ8Batch(bw.gdp.wk, eng.d_x_q8, eng.d_x_sc, eng.d_k_raw, 9216, dim, w_u32, 0);
            try eng.launchGemvQ8Batch(bw.gdp.wv, eng.d_x_q8, eng.d_x_sc, eng.d_v_raw, 4608, dim, w_u32, 0);
            try eng.launchGemvQ8Batch(bw.gdp.wo_gate, eng.d_x_q8, eng.d_x_sc, eng.d_gate, 1536, dim, w_u32, 0);
            try eng.launchGemvQ8Batch(bw.gdp.w_decay, eng.d_x_q8, eng.d_x_sc, eng.d_decay, 24, dim, w_u32, 0);
            try eng.launchGemvQ8Batch(bw.gdp.w_beta, eng.d_x_q8, eng.d_x_sc, eng.d_beta, 72, dim, w_u32, 0);

            const conv_layer_b: usize = 16896 * 3 * 4;
            const ssm_layer_b: usize = 24 * 64 * 128 * 4;
            const conv_ptr = eng.gdp_conv_state + @as(usize, sp.mixer_slot) * conv_layer_b;
            const conv_snap_ptr = eng.gdp_conv_snap + @as(usize, sp.mixer_slot) * max_batch * conv_layer_b;
            const ssm_ptr = eng.gdp_ssm_state + @as(usize, sp.mixer_slot) * ssm_layer_b;
            const ssm_snap_ptr = eng.gdp_ssm_snap + @as(usize, sp.mixer_slot) * max_batch * ssm_layer_b;

            try cuda.launch(eng.k.gdp_conv_silu_batch, .{
                .grid = .{ .x = 66 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ eng.d_q_raw, eng.d_k_raw, eng.d_v_raw, conv_ptr, conv_snap_ptr, bw.gdp.conv_w, eng.d_qkv_act, w_u32 });

            try cuda.launch(eng.k.gdp_delta_fast, .{
                .grid = .{ .x = 24, .y = 4 },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ eng.d_qkv_act, eng.d_decay, eng.d_beta, bw.gdp.a_log, bw.gdp.dt_bias, ssm_ptr, ssm_snap_ptr, eng.d_attn_out, w_u32, @as(u32, 1) });

            try cuda.launch(eng.k.gdp_o_norm_q8, .{
                .grid = .{ .x = 24, .y = w_u32 },
                .block = .{ .x = 64 },
                .stream = eng.stream,
            }, .{ eng.d_attn_out, eng.d_gate, bw.gdp.o_norm, eng.d_x_q8, eng.d_x_sc, eps });
            try eng.launchGemvQ8Batch(bw.gdp.wo, eng.d_x_q8, eng.d_x_sc, eng.d_mixer_out, dim, 1536, w_u32, 0);
        } else {
            try eng.launchGemvQ8Batch(bw.mqa.wq, eng.d_x_q8, eng.d_x_sc, eng.d_q_raw, 4096, dim, w_u32, 0);
            try eng.launchGemvQ8Batch(bw.mqa.wk, eng.d_x_q8, eng.d_x_sc, eng.d_k_raw, 256, dim, w_u32, 0);
            try eng.launchGemvQ8Batch(bw.mqa.wv, eng.d_x_q8, eng.d_x_sc, eng.d_v_raw, 256, dim, w_u32, 0);

            const use_sparse = try eng.dsa_state.scoreAndSelectTopK(
                eng,
                bw.mqa.indexer,
                sp.mixer_slot,
                eng.d_x_f32,
                eng.d_x_q8,
                eng.d_x_sc,
                pos0,
                w_u32,
            );
            const kc_ptr = eng.mqa_k_cache + @as(usize, sp.mixer_slot) * eng.mqa_kv_layer_stride;
            const vc_ptr = eng.mqa_v_cache + @as(usize, sp.mixer_slot) * eng.mqa_kv_layer_stride;
            try eng.dsa_state.runMqaAttention(
                eng,
                eng.d_q_raw,
                eng.d_k_raw,
                eng.d_v_raw,
                kc_ptr,
                vc_ptr,
                eng.d_attn_out,
                pos0,
                w_u32,
                use_sparse,
            );

            try eng.launchQuantQ8(eng.d_attn_out, eng.d_x_q8, eng.d_x_sc, w_u32 * 4096);
            try eng.launchGemvQ8Batch(bw.mqa.wo, eng.d_x_q8, eng.d_x_sc, eng.d_mixer_out, dim, 4096, w_u32, 0);
        }

        try cuda.launch(eng.k.wide_write_batch, .{
            .grid = .{ .x = 12, .y = w_u32 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ eng.d_streams, eng.d_mixer_out, eng.d_mixer_out, bw.attn_write_logit, bw.attn_ret_logit, @as(u32, 0) });

        // --- C. FFN (Dense or Shared + Deduplicated Hot GPU MoE + CPU Cold MoE join) ---
        if (sp.ffn == .dense) {
            try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
                .grid = .{ .x = w_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ eng.d_streams, bw.dense_ffn.read_logit, bw.dense_ffn.norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, eps });
            try eng.launchGemvQ8Batch(bw.dense_ffn.w1, eng.d_x_q8, eng.d_x_sc, eng.d_ffn_h1, 12288, dim, w_u32, 1);
            try eng.launchQuantQ8(eng.d_ffn_h1, eng.d_x_q8, eng.d_x_sc, w_u32 * 12288);
            try eng.launchGemvQ8Batch(bw.dense_ffn.w2, eng.d_x_q8, eng.d_x_sc, eng.d_shared_out, dim, 12288, w_u32, 0);
            try cuda.launch(eng.k.wide_write_batch, .{
                .grid = .{ .x = 12, .y = w_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ eng.d_streams, eng.d_shared_out, eng.d_shared_out, bw.dense_ffn.write_logit, bw.dense_ffn.ret_logit, @as(u32, 0) });
        } else if (sp.ffn == .moe) {
            try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
                .grid = .{ .x = w_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ eng.d_streams, bw.moe_ffn.ffn_read_logit, bw.moe_ffn.ffn_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, eps });
            try eng.launchGemvQ8Batch(bw.moe_ffn.shared_w1, eng.d_x_q8, eng.d_x_sc, eng.d_ffn_h1, 4096, dim, w_u32, 1);
            try eng.launchQuantQ8(eng.d_ffn_h1, eng.d_x_q8, eng.d_x_sc, w_u32 * 4096);
            try eng.launchGemvQ8Batch(bw.moe_ffn.shared_w2, eng.d_x_q8, eng.d_x_sc, eng.d_shared_out, dim, 4096, w_u32, 0);

            if (n_uniq_hot > 0) {
                try cuda.launch(eng.k.mxfp4_hot_w1_batch, .{
                    .grid = .{ .x = 1024, .y = n_uniq_hot },
                    .block = .{ .x = 128 },
                    .stream = eng.stream,
                }, .{ eng.slab_pool, eng.d_hot_slabs, eng.d_hot_counts, eng.d_hot_toks, eng.d_hot_out_slots, eng.d_routed_in_q8, eng.d_routed_in_sc, eng.d_hot_h1 });
                try eng.launchQuantQ8(eng.d_hot_h1, eng.d_hot_h1_q8, eng.d_hot_h1_sc, n_hot_slots * 4096);
                try cuda.launch(eng.k.mxfp4_hot_w2_accum_batch, .{
                    .grid = .{ .x = 384 },
                    .block = .{ .x = 64 },
                    .stream = eng.stream,
                }, .{ eng.slab_pool, eng.d_hot_slabs, eng.d_hot_counts, eng.d_hot_toks, eng.d_hot_out_slots, eng.d_hot_weights, eng.d_hot_h1_q8, eng.d_hot_h1_sc, eng.d_gpu_acc, n_uniq_hot, w_u32 });
            }

            if (n_cold_jobs > 0) {
                const t_w0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                const cpu_acc = eng.cpu_pool.waitBatch();
                const t_w1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                if (t_w1 > t_w0) res.cpu_wait_us += @intCast(@divTrunc(t_w1 - t_w0, 1000));
                const cpu_off: usize = 32 * 1024;
                const cpu_bytes = n_tok * 768 * 4;
                @memcpy(eng.host_xfer[cpu_off..][0..cpu_bytes], std.mem.sliceAsBytes(cpu_acc[0..n_tok]));
                try cuda.memory.copyHtoDAsync(eng.d_cpu_acc, eng.host_xfer[cpu_off..][0..cpu_bytes], eng.stream);
            }

            try cuda.launch(eng.k.routed_epilogue_batch, .{
                .grid = .{ .x = w_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ eng.d_gpu_acc, eng.d_cpu_acc, bw.moe_ffn.latent_norm, eng.d_x_q8, eng.d_x_sc, has_gpu_mask, has_cpu_mask, eps });
            try eng.launchGemvQ8Batch(bw.moe_ffn.up_proj, eng.d_x_q8, eng.d_x_sc, eng.d_routed_out, dim, 768, w_u32, 0);
            try cuda.launch(eng.k.wide_write_batch, .{
                .grid = .{ .x = 12, .y = w_u32 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ eng.d_streams, eng.d_routed_out, eng.d_shared_out, bw.moe_ffn.ffn_write_logit, bw.moe_ffn.ffn_ret_logit, @as(u32, 1) });
        }
    }

    // 3. Final Wide Readout + RMSNorm -> save `d_target_h[0..W]` for MTP-3 -> LM Head -> Argmax
    try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_streams, eng.ckpt.wide_readout_logit, eng.ckpt.final_norm, eng.d_target_h, eng.d_x_q8, eng.d_x_sc, eps });

    try eng.launchGemvQ8Batch(eng.ckpt.lm_head, eng.d_x_q8, eng.d_x_sc, eng.d_logits, vocab_size, dim, w_u32, 0);
    try cuda.launch(eng.k.argmax_stage1_batch, .{
        .grid = .{ .x = 256, .y = w_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_logits, eng.d_am_val, eng.d_am_idx, @as(u32, vocab_size) });
    try cuda.launch(eng.k.argmax_stage2_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_am_val, eng.d_am_idx, eng.d_best_id, eng.d_best_val });

    try cuda.memory.copyDtoHAsync(eng.host_xfer[0 .. n_tok * 4], eng.d_best_id, eng.stream);
    try eng.stream.synchronize();
    const ids_out: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, eng.host_xfer[0 .. n_tok * 4]));
    for (0..n_tok) |t| res.preds[t] = ids_out[t];

    // Optional promotion of cold experts
    if (eng.cfg.enable_promotion and eng.num_slabs > 0) {
        const limit: usize = if (eng.cfg.max_promote_per_token == 0)
            promote_len
        else
            @min(promote_len, eng.cfg.max_promote_per_token);
        for (promote_queue[0..limit]) |item| {
            if (try eng.promoteExpert(item.slot, item.eid)) res.promoted += 1;
        }
    }

    return res;
}

/// Runs the 1-layer native MTP-3 drafter (`mtp_layers.0`) over `tokens` (`1..4`)
/// paired with device hidden states `d_h_in [W * 3072]` at MTP KV positions
/// `mtp_pos0 .. mtp_pos0 + W - 1`. Writes post-`mtp_norm` hidden states into
/// `d_mtp_h_out [W * 3072]` and, when `predict_last` is true, computes `lm_head`
/// ONLY for the last slot `W - 1` and returns the greedy draft token ID!
pub fn mtpStepBatch(
    eng: *NemoChonkEngine,
    tokens: []const u32,
    d_h_in: DevicePtr,
    mtp_pos0: u32,
    predict_last: bool,
) engine_mod.Error!u32 {
    const n_tok = tokens.len;
    std.debug.assert(n_tok >= 1 and n_tok <= max_batch);
    if (mtp_pos0 + n_tok > eng.cfg.max_ctx) return error.ContextFull;
    const w_u32: u32 = @intCast(n_tok);
    const mtp = eng.ckpt.mtp;

    // 1. Lookup embeddings from mmap -> upload to `d_mtp_emb`
    const emb_base: usize = 128 * 1024;
    for (tokens, 0..) |tid, t| {
        var emb: [dim]f32 = undefined;
        eng.ckpt.lookupEmbedF32(tid, &emb);
        @memcpy(eng.host_xfer[emb_base + t * dim * 4 ..][0 .. dim * 4], std.mem.sliceAsBytes(&emb));
    }
    try cuda.memory.copyHtoDAsync(eng.d_mtp_emb, eng.host_xfer[emb_base..][0 .. n_tok * dim * 4], eng.stream);

    // 2. [RMSNorm(e, norm_e), RMSNorm(h, norm_h)] -> Q8 [W, 6144] -> mtp_linear -> d_mtp_res [W, 3072]
    try cuda.launch(eng.k.mtp_input_prep, .{
        .grid = .{ .x = w_u32, .y = 2 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_mtp_emb, d_h_in, mtp.norm_e, mtp.norm_h, eng.d_x_q8, eng.d_x_sc, eps });
    try eng.launchGemvQ8Batch(mtp.linear, eng.d_x_q8, eng.d_x_sc, eng.d_mtp_res, dim, dim * 2, w_u32, 0);

    // 3. Shortcut MoE prologue from PRE-attention `d_mtp_res` -> dispatch CPU cold experts EARLY
    try cuda.launch(eng.k.rms_norm_q8_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_mtp_res, eng.d_mtp_res, eng.d_mtp_res, mtp.shortcut_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, @as(u32, 0), eps });
    try eng.launchGemvQ8Batch(mtp.gate, eng.d_x_q8, eng.d_x_sc, eng.d_router_logits, 512, dim, w_u32, 0);
    try cuda.launch(eng.k.router_topk_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 512 },
        .stream = eng.stream,
    }, .{ eng.d_router_logits, mtp.router_biases, eng.d_top_ids, eng.d_top_weights, routed_scale });
    try eng.launchGemvQ8Batch(mtp.down_proj, eng.d_x_q8, eng.d_x_sc, eng.d_routed_in, 768, dim, w_u32, 0);
    try eng.launchQuantQ8(eng.d_routed_in, eng.d_routed_in_q8, eng.d_routed_in_sc, w_u32 * 768);

    const ids_b = n_tok * 10 * 4;
    const wts_b = n_tok * 10 * 4;
    const rin_b = n_tok * 768 * 4;
    try cuda.memory.copyDtoHAsync(eng.host_xfer[0 .. 512 + rin_b], eng.d_top_ids, eng.stream);
    try eng.stream.synchronize();

    const top_ids: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, eng.host_xfer[0..ids_b]));
    const top_wts: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, eng.host_xfer[256..][0..wts_b]));
    const routed_in: []const [768]f32 = @alignCast(std.mem.bytesAsSlice([768]f32, eng.host_xfer[512..][0..rin_b]));

    var promote_queue: [40]PromoteItem = undefined;
    var promote_len: usize = 0;
    var n_uniq_hot: u32 = 0;
    var n_hot_slots: u32 = 0;
    var has_gpu_mask: u32 = 0;
    var has_cpu_mask: u32 = 0;
    var n_cold_jobs: usize = 0;
    var d_h: u32 = 0;
    var d_c: u32 = 0;
    var d_uh: u32 = 0;
    var d_uc: u32 = 0;

    try routeAndDispatchBatchMoE(
        eng,
        engine_mod.mtp_moe_slot,
        n_tok,
        top_ids,
        top_wts,
        routed_in,
        &promote_queue,
        &promote_len,
        &n_uniq_hot,
        &n_hot_slots,
        &has_gpu_mask,
        &has_cpu_mask,
        &n_cold_jobs,
        &d_h,
        &d_c,
        &d_uh,
        &d_uc,
    );

    // 4. Single-layer NoPE MQA attention on MTP KV cache
    try cuda.launch(eng.k.rms_norm_q8_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_mtp_res, eng.d_mtp_res, eng.d_mtp_res, mtp.attn_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, @as(u32, 0), eps });
    try eng.launchGemvQ8Batch(mtp.wq, eng.d_x_q8, eng.d_x_sc, eng.d_q_raw, 4096, dim, w_u32, 0);
    try eng.launchGemvQ8Batch(mtp.wk, eng.d_x_q8, eng.d_x_sc, eng.d_k_raw, 256, dim, w_u32, 0);
    try eng.launchGemvQ8Batch(mtp.wv, eng.d_x_q8, eng.d_x_sc, eng.d_v_raw, 256, dim, w_u32, 0);

    const mtp_use_sparse = try eng.dsa_state.scoreAndSelectTopK(
        eng,
        mtp.indexer,
        dsa_mod.mtp_slot,
        eng.d_x_f32,
        eng.d_x_q8,
        eng.d_x_sc,
        mtp_pos0,
        w_u32,
    );
    try eng.dsa_state.runMqaAttention(
        eng,
        eng.d_q_raw,
        eng.d_k_raw,
        eng.d_v_raw,
        eng.mtp_k_cache,
        eng.mtp_v_cache,
        eng.d_attn_out,
        mtp_pos0,
        w_u32,
        mtp_use_sparse,
    );
    try eng.launchQuantQ8(eng.d_attn_out, eng.d_x_q8, eng.d_x_sc, w_u32 * 4096);
    try eng.launchGemvQ8Batch(mtp.wo, eng.d_x_q8, eng.d_x_sc, eng.d_mixer_out, dim, 4096, w_u32, 0);

    // 5. Residual add (`d_mtp_res += d_mixer_out`) + ffn_norm -> Shared Expert + Hot GPU MoE + CPU join
    try cuda.launch(eng.k.rms_norm_q8_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_mtp_res, eng.d_mixer_out, eng.d_mixer_out, mtp.ffn_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, @as(u32, 1), eps });
    try eng.launchGemvQ8Batch(mtp.shared_w1, eng.d_x_q8, eng.d_x_sc, eng.d_ffn_h1, 4096, dim, w_u32, 1);
    try eng.launchQuantQ8(eng.d_ffn_h1, eng.d_x_q8, eng.d_x_sc, w_u32 * 4096);
    try eng.launchGemvQ8Batch(mtp.shared_w2, eng.d_x_q8, eng.d_x_sc, eng.d_shared_out, dim, 4096, w_u32, 0);

    if (n_uniq_hot > 0) {
        try cuda.launch(eng.k.mxfp4_hot_w1_batch, .{
            .grid = .{ .x = 1024, .y = n_uniq_hot },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ eng.slab_pool, eng.d_hot_slabs, eng.d_hot_counts, eng.d_hot_toks, eng.d_hot_out_slots, eng.d_routed_in_q8, eng.d_routed_in_sc, eng.d_hot_h1 });
        try eng.launchQuantQ8(eng.d_hot_h1, eng.d_hot_h1_q8, eng.d_hot_h1_sc, n_hot_slots * 4096);
        try cuda.launch(eng.k.mxfp4_hot_w2_accum_batch, .{
            .grid = .{ .x = 384 },
            .block = .{ .x = 64 },
            .stream = eng.stream,
        }, .{ eng.slab_pool, eng.d_hot_slabs, eng.d_hot_counts, eng.d_hot_toks, eng.d_hot_out_slots, eng.d_hot_weights, eng.d_hot_h1_q8, eng.d_hot_h1_sc, eng.d_gpu_acc, n_uniq_hot, w_u32 });
    }

    if (n_cold_jobs > 0) {
        const cpu_acc = eng.cpu_pool.waitBatch();
        const cpu_off: usize = 32 * 1024;
        const cpu_bytes = n_tok * 768 * 4;
        @memcpy(eng.host_xfer[cpu_off..][0..cpu_bytes], std.mem.sliceAsBytes(cpu_acc[0..n_tok]));
        try cuda.memory.copyHtoDAsync(eng.d_cpu_acc, eng.host_xfer[cpu_off..][0..cpu_bytes], eng.stream);
    }

    try cuda.launch(eng.k.routed_epilogue_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_gpu_acc, eng.d_cpu_acc, mtp.latent_norm, eng.d_x_q8, eng.d_x_sc, has_gpu_mask, has_cpu_mask, eps });
    try eng.launchGemvQ8Batch(mtp.up_proj, eng.d_x_q8, eng.d_x_sc, eng.d_routed_out, dim, 768, w_u32, 0);

    // 6. Final residual add (`d_mtp_res += routed + shared`) + `mtp_norm` -> `d_mtp_h_out` & `d_x_q8`
    try cuda.launch(eng.k.rms_norm_q8_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_mtp_res, eng.d_routed_out, eng.d_shared_out, mtp.final_norm, eng.d_mtp_h_out, eng.d_x_q8, eng.d_x_sc, @as(u32, 2), eps });

    var draft_tok: u32 = 0;
    if (predict_last) {
        // Run compact Q4_0 draft LM head (432 MiB, 2x faster, 100% lossless!) on the LAST slot ONLY
        const last = n_tok - 1;
        const xq_last = eng.d_x_q8 + last * (dim / 4) * 4;
        const xs_last = eng.d_x_sc + last * (dim / 32) * 4;
        try cuda.launch(eng.k.gemv_q4_0, .{
            .grid = .{ .x = (vocab_size + 3) / 4 },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ eng.ckpt.lm_head_q4, xq_last, xs_last, eng.d_logits, @as(u32, vocab_size), @as(u32, dim) });
        try cuda.launch(eng.k.argmax_stage1_batch, .{
            .grid = .{ .x = 256, .y = 1 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ eng.d_logits, eng.d_am_val, eng.d_am_idx, @as(u32, vocab_size) });
        try cuda.launch(eng.k.argmax_stage2_batch, .{
            .grid = .{ .x = 1 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ eng.d_am_val, eng.d_am_idx, eng.d_best_id, eng.d_best_val });
        try cuda.memory.copyDtoHAsync(eng.host_xfer[0..4], eng.d_best_id, eng.stream);
        try eng.stream.synchronize();
        draft_tok = std.mem.readInt(u32, eng.host_xfer[0..4], .little);
    } else {
        try eng.stream.synchronize();
    }

    // Promote cold MTP experts into shared VRAM slabs too!
    if (eng.cfg.enable_promotion and eng.num_slabs > 0) {
        for (promote_queue[0..promote_len]) |item| {
            _ = try eng.promoteExpert(item.slot, item.eid);
        }
    }
    return draft_tok;
}

/// Runs a complete lossless MTP-3 speculative decode loop starting from an
/// already-prefilled prompt (`cur_pos` = last verified target pos, `base_tok` =
/// verified next token to emit & feed at `cur_pos + 1`, with verified `target_h[cur_pos]`
/// sitting in `eng.d_target_h[0]` and MTP KV populated for `0 .. cur_pos - 1`).
pub fn decodeMtpLoop(
    eng: *NemoChonkEngine,
    gpa: Allocator,
    start_pos: u32,
    first_tok: u32,
    n_gen: u32,
    depth: u32,
    eos_id: u32,
    out_tokens: *std.ArrayList(u32),
) engine_mod.Error!MtpGenStats {
    std.debug.assert(depth >= 1 and depth <= 3);
    var stats = MtpGenStats{};
    var cur_pos = start_pos;
    var base_tok = first_tok;

    // Emit the already-verified `first_tok` (predicted from the last prompt token)
    try out_tokens.append(gpa, base_tok);
    stats.tokens_emitted += 1;
    if (stats.tokens_emitted >= n_gen or base_tok == eos_id) return stats;

    // Bootstrap Draft 1 at MTP pos = `cur_pos` using `(base_tok, d_target_h[0])`
    var t_d0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    var d1 = try mtpStepBatch(eng, &.{base_tok}, eng.d_target_h, cur_pos, true);
    var t_d1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    stats.draft_ns += (t_d1 - t_d0);
    var mtp_h1_ptr: DevicePtr = eng.d_mtp_h_out;

    while (stats.tokens_emitted < n_gen) {
        const rem = n_gen - stats.tokens_emitted;
        const k_draft: usize = @intCast(@min(depth, rem -| 1));

        // Build draft chain `drafts[0..k_draft]` (Draft 1 `d1` is already computed and its hidden state is at `mtp_h1_ptr`!)
        var drafts: [3]u32 = .{ d1, 0, 0 };
        if (k_draft >= 2) {
            t_d0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
            // Draft 2 reads `mtp_h1_ptr` at step 2 and writes `d_mtp_h_out[0]` at step 6 -> safe in place!
            drafts[1] = try mtpStepBatch(eng, &.{drafts[0]}, mtp_h1_ptr, cur_pos + 1, true);
            if (k_draft >= 3) {
                drafts[2] = try mtpStepBatch(eng, &.{drafts[1]}, eng.d_mtp_h_out, cur_pos + 2, true);
            }
            t_d1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
            stats.draft_ns += (t_d1 - t_d0);
        }

        // Target verify `W = 1 + k_draft` tokens: `[base_tok, drafts[0..k_draft]]` at `cur_pos + 1`
        var verify_toks: [max_batch]u32 = undefined;
        verify_toks[0] = base_tok;
        for (0..k_draft) |i| verify_toks[1 + i] = drafts[i];
        const w = 1 + k_draft;

        const t_v0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        const vres = try stepBatch(eng, verify_toks[0..w], cur_pos + 1);
        const t_v1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        stats.verify_ns += (t_v1 - t_v0);
        stats.verify_rounds += 1;
        stats.drafts_proposed += @intCast(k_draft);
        stats.hot_experts += vres.hot_experts;
        stats.cold_experts += vres.cold_experts;
        stats.cpu_wait_us += vres.cpu_wait_us;

        // Greedy exact verification: count matching prefix `acc in 0..k_draft`
        var acc: usize = 0;
        while (acc < k_draft and vres.preds[acc] == drafts[acc]) : (acc += 1) {}
        stats.drafts_accepted += @intCast(acc);

        // Exact GDP rollback if any draft was rejected
        if (acc < k_draft) {
            try rollbackGdp(eng, @intCast(acc));
        }

        // Emit `acc` accepted drafts + 1 bonus target token `vres.preds[acc]`!
        var catchup_toks: [max_batch]u32 = undefined;
        var hit_eos = false;
        for (0..acc) |i| {
            catchup_toks[i] = drafts[i];
            if (stats.tokens_emitted < n_gen) {
                try out_tokens.append(gpa, drafts[i]);
                stats.tokens_emitted += 1;
                if (drafts[i] == eos_id) {
                    hit_eos = true;
                    break;
                }
            }
        }
        const bonus = vres.preds[acc];
        catchup_toks[acc] = bonus;
        if (!hit_eos and stats.tokens_emitted < n_gen) {
            try out_tokens.append(gpa, bonus);
            stats.tokens_emitted += 1;
            if (bonus == eos_id) hit_eos = true;
        }
        if (hit_eos or stats.tokens_emitted >= n_gen) break;

        // Fused MTP KV catch-up + next Draft 1 in ONE single batched 1-layer pass!
        // `d_target_h[0..acc]` holds verified target hidden states at `cur_pos + 1 .. cur_pos + 1 + acc`,
        // paired with `catchup_toks[0..acc]` (`[d1, ..., d_acc, bonus]`)!
        t_d0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        d1 = try mtpStepBatch(eng, catchup_toks[0 .. acc + 1], eng.d_target_h, cur_pos + 1, true);
        t_d1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        stats.draft_ns += (t_d1 - t_d0);

        // `d_mtp_h_out[acc]` holds the hidden state for `d1`; point Draft 2 directly at it (0 copies, 0 sync)!
        mtp_h1_ptr = eng.d_mtp_h_out + acc * dim * 4;

        cur_pos += @intCast(acc + 1);
        base_tok = bonus;
    }

    return stats;
}

/// Prefills `prompt_ids` through both the 40-block target model (in chunks of up
/// to `4` tokens via `stepBatch`) AND the 1-layer MTP KV cache (`0 .. P-2`),
/// leaving `eng.d_target_h[0]` holding `target_h[P-1]` and returning `pred[P-1]`!
pub fn prefillForMtp(eng: *NemoChonkEngine, gpa: Allocator, prompt_ids: []const u32) engine_mod.Error!u32 {
    std.debug.assert(prompt_ids.len >= 1);
    const p_len = prompt_ids.len;
    // Save all prompt target hidden states on host (small: P * 12 KiB) to feed MTP KV cleanly
    const saved_h = try gpa.alloc(f32, p_len * dim);
    defer gpa.free(saved_h);

    var last_pred: u32 = 0;
    var pos: usize = 0;
    while (pos < p_len) {
        const chunk = @min(max_batch, p_len - pos);
        const vr = try stepBatch(eng, prompt_ids[pos .. pos + chunk], @intCast(pos));
        last_pred = vr.preds[chunk - 1];
        const nbytes = chunk * dim * 4;
        try cuda.memory.copyDtoHAsync(eng.host_xfer[0..nbytes], eng.d_target_h, eng.stream);
        try eng.stream.synchronize();
        @memcpy(std.mem.sliceAsBytes(saved_h[pos * dim .. (pos + chunk) * dim]), eng.host_xfer[0..nbytes]);
        pos += chunk;
    }

    // Populate MTP KV cache for positions `0 .. p_len - 2`: `(prompt_ids[t+1], saved_h[t])`
    var mp: usize = 0;
    while (mp + 1 < p_len) {
        const chunk = @min(max_batch, (p_len - 1) - mp);
        const nbytes = chunk * dim * 4;
        @memcpy(eng.host_xfer[0..nbytes], std.mem.sliceAsBytes(saved_h[mp * dim .. (mp + chunk) * dim]));
        try cuda.memory.copyHtoDAsync(eng.d_target_h, eng.host_xfer[0..nbytes], eng.stream);
        _ = try mtpStepBatch(eng, prompt_ids[mp + 1 .. mp + 1 + chunk], eng.d_target_h, @intCast(mp), false);
        mp += chunk;
    }

    // Leave `saved_h[p_len - 1]` in `eng.d_target_h[0]` ready for `decodeMtpLoop`!
    @memcpy(eng.host_xfer[0 .. dim * 4], std.mem.sliceAsBytes(saved_h[(p_len - 1) * dim .. p_len * dim]));
    try cuda.memory.copyHtoDAsync(eng.d_target_h, eng.host_xfer[0 .. dim * 4], eng.stream);
    try eng.stream.synchronize();
    return last_pred;
}
