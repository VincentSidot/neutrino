//! Sub-batched Mixer, Dense/Shared FFN, MoE Prologue/Epilogue, and MTP-KV helpers
//! enabling `4096–8192`-token Super-Chunk Batched Prefill (`#139`) strictly within
//! the RTX 3090 `<= 22 GiB` VRAM ceiling.
//!
//! By running heavy activation-footprint stages (GDP/MQA Mixer, Dense/Shared FFN,
//! Prologue `d_x_*`, Epilogue, and MTP-KV) in `sub_cap <= 1024`-token sub-batches
//! while keeping ALL `R` (`4096..8192`) tokens alive across Shortcut Latent MoE
//! (`dim_latent = 768`), cold MXFP4 expert streaming is amortized `2x–4x` while
//! shrinking `PrefillWorkspace` VRAM (`4096` fits in `~425 MiB` < old `2048` `495 MiB`!).

const std = @import("std");
const cuda = @import("cuda");
const engine_mod = @import("engine.zig");
const loader_mod = @import("loader.zig");
const prefill_mod = @import("prefill.zig");
const prefill_dsa = @import("prefill_dsa.zig");

const NemoChonkEngine = engine_mod.NemoChonkEngine;
const BlockWeights = loader_mod.BlockWeights;
const BlockSpec = loader_mod.BlockSpec;
const PrefillWorkspace = prefill_mod.PrefillWorkspace;
const VisionOverride = prefill_mod.VisionOverride;

const dim = engine_mod.dim;
const eps: f32 = 1e-5;
const routed_scale: f32 = 3.16;

/// Sub-batches Shortcut MoE prologue (`wide_read_norm + gate + router_topk + down_proj + quant`)
/// across `n_tok` tokens in tiles of `ws.sub_cap`, writing contiguous `[n_tok]` outputs into
/// `ws.d_top_ids`, `ws.d_top_weights`, `ws.d_routed_in`, `ws.d_routed_in_q8`, and `ws.d_routed_in_sc`.
pub fn runMoePrologueSubBatched(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    bw: BlockWeights,
    n_tok: usize,
) cuda.Error!void {
    const sub_cap: usize = @intCast(ws.sub_cap);
    var sub0: usize = 0;
    while (sub0 < n_tok) {
        const cur: usize = @min(sub_cap, n_tok - sub0);
        const cur_u32: u32 = @intCast(cur);
        const d_streams_sub = ws.d_streams + sub0 * 3 * dim * 4;
        const d_top_ids_sub = ws.d_top_ids + sub0 * 10 * 4;
        const d_top_wts_sub = ws.d_top_weights + sub0 * 10 * 4;
        const d_rin_sub = ws.d_routed_in + sub0 * 768 * 4;
        const d_rin_q8_sub = ws.d_routed_in_q8 + sub0 * 768;
        const d_rin_sc_sub = ws.d_routed_in_sc + sub0 * 24 * 4;

        try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
            .grid = .{ .x = cur_u32 },
            .block = .{ .x = 768 },
            .stream = eng.stream,
        }, .{ d_streams_sub, bw.moe_ffn.shortcut_read_logit, bw.moe_ffn.shortcut_norm, ws.d_x_f32, ws.d_x_q8, ws.d_x_sc, eps });

        try prefill_mod.launchGemmQ8(eng, bw.moe_ffn.gate, ws.d_x_q8, ws.d_x_sc, ws.d_router_logits, 512, dim, cur_u32, 0);
        try cuda.launch(eng.k.router_topk_batch, .{
            .grid = .{ .x = cur_u32 },
            .block = .{ .x = 32 },
            .stream = eng.stream,
        }, .{ ws.d_router_logits, bw.moe_ffn.router_biases, d_top_ids_sub, d_top_wts_sub, routed_scale });
        try prefill_mod.launchGemmQ8(eng, bw.moe_ffn.down_proj, ws.d_x_q8, ws.d_x_sc, d_rin_sub, 768, dim, cur_u32, 0);
        try eng.launchMoeInputQuant(d_rin_sub, d_rin_q8_sub, d_rin_sc_sub, cur_u32 * 768);

        sub0 += cur;
    }
}

/// Sub-batches GDP or NoPE Sparse MQA Mixer + `wide_write_batch` in tiles of `ws.sub_cap`.
/// Strictly preserves recurrent GDP state order and causal MQA KV visibility (`100%` bit-exact).
/// Returns `true` when all sub-batches complete, or `false` if aborted early via `cancel_flag` (`#204`).
pub fn runMixerSubBatched(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    bw: BlockWeights,
    sp: BlockSpec,
    chunk_pos0: u32,
    n_tok: usize,
    cancel_flag: ?*const std.atomic.Value(bool),
) cuda.Error!bool {
    const sub_cap: usize = @intCast(ws.sub_cap);
    var sub0: usize = 0;
    while (sub0 < n_tok) {
        if (cancel_flag) |cf| if (cf.load(.acquire)) return false;
        const cur: usize = @min(sub_cap, n_tok - sub0);
        const cur_u32: u32 = @intCast(cur);
        const sub_pos0: u32 = chunk_pos0 + @as(u32, @intCast(sub0));
        const d_streams_sub = ws.d_streams + sub0 * 3 * dim * 4;

        try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
            .grid = .{ .x = cur_u32 },
            .block = .{ .x = 768 },
            .stream = eng.stream,
        }, .{ d_streams_sub, bw.attn_read_logit, bw.attn_norm, ws.d_x_f32, ws.d_x_q8, ws.d_x_sc, eps });

        if (sp.mixer == .gdp) {
            try prefill_mod.launchGemmQ8(eng, bw.gdp.wq, ws.d_x_q8, ws.d_x_sc, ws.d_q_raw, 3072, dim, cur_u32, 0);
            try prefill_mod.launchGemmQ8(eng, bw.gdp.wk, ws.d_x_q8, ws.d_x_sc, ws.d_k_raw, 9216, dim, cur_u32, 0);
            try prefill_mod.launchGemmQ8(eng, bw.gdp.wv, ws.d_x_q8, ws.d_x_sc, ws.d_v_raw, 4608, dim, cur_u32, 0);
            try prefill_mod.launchGemmQ8(eng, bw.gdp.wo_gate, ws.d_x_q8, ws.d_x_sc, ws.d_gate, 1536, dim, cur_u32, 0);
            try prefill_mod.launchGemmQ8(eng, bw.gdp.w_decay, ws.d_x_q8, ws.d_x_sc, ws.d_decay, 24, dim, cur_u32, 0);
            try prefill_mod.launchGemmQ8(eng, bw.gdp.w_beta, ws.d_x_q8, ws.d_x_sc, ws.d_beta, 72, dim, cur_u32, 0);

            const conv_ptr = eng.gdp_conv_state + @as(usize, sp.mixer_slot) * 16896 * 3 * 4;
            const ssm_ptr = eng.gdp_ssm_state + @as(usize, sp.mixer_slot) * 24 * 64 * 128 * 4;

            try cuda.launch(eng.k.gdp_conv_silu_prefill, .{
                .grid = .{ .x = 66 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ ws.d_q_raw, ws.d_k_raw, ws.d_v_raw, conv_ptr, bw.gdp.conv_w, ws.d_qkv_act, cur_u32 });

            try cuda.launch(eng.k.gdp_delta_prefill, .{
                .grid = .{ .x = 24, .y = 16 },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ ws.d_qkv_act, ws.d_decay, ws.d_beta, bw.gdp.a_log, bw.gdp.dt_bias, ssm_ptr, ws.d_attn_out, cur_u32 });

            try cuda.launch(eng.k.gdp_o_norm_q8, .{
                .grid = .{ .x = 24, .y = cur_u32 },
                .block = .{ .x = 64 },
                .stream = eng.stream,
            }, .{ ws.d_attn_out, ws.d_gate, bw.gdp.o_norm, ws.d_x_q8, ws.d_x_sc, eps });
            try prefill_mod.launchGemmQ8(eng, bw.gdp.wo, ws.d_x_q8, ws.d_x_sc, ws.d_mixer_out, dim, 1536, cur_u32, 0);
        } else {
            try prefill_dsa.runMqaMixerPrefill(eng, ws, bw, sp.mixer_slot, sub_pos0, cur_u32);
        }

        try cuda.launch(eng.k.wide_write_batch, .{
            .grid = .{ .x = 12, .y = cur_u32 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ d_streams_sub, ws.d_mixer_out, ws.d_mixer_out, bw.attn_write_logit, bw.attn_ret_logit, @as(u32, 0) });

        sub0 += cur;
    }
    return true;
}

/// Sub-batches Dense FFN (`w1 -> quant -> w2 -> wide_write`) in tiles of `ws.sub_cap`.
/// Returns `true` when all sub-batches complete, or `false` if aborted early via `cancel_flag` (`#204`).
pub fn runDenseFfnSubBatched(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    bw: BlockWeights,
    n_tok: usize,
    cancel_flag: ?*const std.atomic.Value(bool),
) cuda.Error!bool {
    const sub_cap: usize = @intCast(ws.sub_cap);
    var sub0: usize = 0;
    while (sub0 < n_tok) {
        if (cancel_flag) |cf| if (cf.load(.acquire)) return false;
        const cur: usize = @min(sub_cap, n_tok - sub0);
        const cur_u32: u32 = @intCast(cur);
        const d_streams_sub = ws.d_streams + sub0 * 3 * dim * 4;

        try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
            .grid = .{ .x = cur_u32 },
            .block = .{ .x = 768 },
            .stream = eng.stream,
        }, .{ d_streams_sub, bw.dense_ffn.read_logit, bw.dense_ffn.norm, ws.d_x_f32, ws.d_x_q8, ws.d_x_sc, eps });
        try prefill_mod.launchGemmQ8(eng, bw.dense_ffn.w1, ws.d_x_q8, ws.d_x_sc, ws.d_ffn_h1, 12288, dim, cur_u32, 1);
        try eng.launchQuantQ8(ws.d_ffn_h1, ws.d_x_q8, ws.d_x_sc, cur_u32 * 12288);
        try prefill_mod.launchGemmQ8(eng, bw.dense_ffn.w2, ws.d_x_q8, ws.d_x_sc, ws.d_shared_out, dim, 12288, cur_u32, 0);
        try cuda.launch(eng.k.wide_write_batch, .{
            .grid = .{ .x = 12, .y = cur_u32 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ d_streams_sub, ws.d_shared_out, ws.d_shared_out, bw.dense_ffn.write_logit, bw.dense_ffn.ret_logit, @as(u32, 0) });

        sub0 += cur;
    }
    return true;
}

/// Sub-batches post-MoE Shared Expert (`shared_w1/w2`) + Routed Epilogue (`latent_norm + up_proj`)
/// + `wide_write_batch` in tiles of `ws.sub_cap`, keeping `d_ffn_h1`/`d_shared_out`/`d_routed_out`
/// bounded to `sub_cap` (`<= 72 MiB` regardless of `R = 4096..8192`!).
pub fn runSharedAndEpilogueSubBatched(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    bw: BlockWeights,
    n_tok: usize,
    has_gpu: u32,
    had_cpu_cold: u32,
) cuda.Error!void {
    const sub_cap: usize = @intCast(ws.sub_cap);
    var sub0: usize = 0;
    while (sub0 < n_tok) {
        const cur: usize = @min(sub_cap, n_tok - sub0);
        const cur_u32: u32 = @intCast(cur);
        const d_streams_sub = ws.d_streams + sub0 * 3 * dim * 4;
        const d_hot_out_sub = ws.d_hot_out + sub0 * 10 * 768 * 4;
        const d_hot_masks_sub = ws.d_hot_masks + sub0 * 4;
        const d_top_wts_sub = ws.d_top_weights + sub0 * 10 * 4;
        const d_cpu_acc_sub = ws.d_cpu_acc + sub0 * 768 * 4;

        // 1. Post-attention Shared Expert for this sub-batch
        try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
            .grid = .{ .x = cur_u32 },
            .block = .{ .x = 768 },
            .stream = eng.stream,
        }, .{ d_streams_sub, bw.moe_ffn.ffn_read_logit, bw.moe_ffn.ffn_norm, ws.d_x_f32, ws.d_x_q8, ws.d_x_sc, eps });
        try prefill_mod.launchGemmQ8(eng, bw.moe_ffn.shared_w1, ws.d_x_q8, ws.d_x_sc, ws.d_ffn_h1, 4096, dim, cur_u32, 1);
        try eng.launchQuantQ8(ws.d_ffn_h1, ws.d_x_q8, ws.d_x_sc, cur_u32 * 4096);
        try prefill_mod.launchGemmQ8(eng, bw.moe_ffn.shared_w2, ws.d_x_q8, ws.d_x_sc, ws.d_shared_out, dim, 4096, cur_u32, 0);

        // 2. Routed MoE Epilogue (GPU hot/stream + CPU cold -> latent_norm -> Q8 -> up_proj)
        try cuda.launch(eng.k.routed_epilogue_prefill, .{
            .grid = .{ .x = cur_u32 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ d_hot_out_sub, d_hot_masks_sub, d_top_wts_sub, d_cpu_acc_sub, bw.moe_ffn.latent_norm, ws.d_x_q8, ws.d_x_sc, has_gpu, had_cpu_cold, eps });
        try prefill_mod.launchGemmQ8(eng, bw.moe_ffn.up_proj, ws.d_x_q8, ws.d_x_sc, ws.d_routed_out, dim, 768, cur_u32, 0);

        // 3. Fuse `routed_out + shared_out` into 3-stream Wide Residual
        try cuda.launch(eng.k.wide_write_batch, .{
            .grid = .{ .x = 12, .y = cur_u32 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ d_streams_sub, ws.d_routed_out, ws.d_shared_out, bw.moe_ffn.ffn_write_logit, bw.moe_ffn.ffn_ret_logit, @as(u32, 1) });

        sub0 += cur;
    }
}

/// Sub-batches MTP KV + DSA indexer population across `chunk_toks` in tiles of `ws.sub_cap`,
/// using a single persistent `ws.d_prev_target_h` (`12 KiB`) across sub-batches and chunks.
pub fn runMtpPopulateSubBatched(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    chunk_toks: []const u32,
    chunk_pos0: u32,
    chunk_offset: usize,
    is_last_chunk: bool,
    vision: ?VisionOverride,
    chunk_vis_start: usize,
) cuda.Error!void {
    const sub_cap: usize = @intCast(ws.sub_cap);
    const d_cur_h = ws.d_target_h + dim * 4;
    var vis_pos: usize = chunk_vis_start;
    var sub0: usize = 0;

    while (sub0 < chunk_toks.len) {
        const cur: usize = @min(sub_cap, chunk_toks.len - sub0);
        const cur_u32: u32 = @intCast(cur);
        const sub_toks = chunk_toks[sub0 .. sub0 + cur];
        const d_streams_sub = ws.d_streams + sub0 * 3 * dim * 4;

        try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
            .grid = .{ .x = cur_u32 },
            .block = .{ .x = 768 },
            .stream = eng.stream,
        }, .{ d_streams_sub, eng.ckpt.wide_readout_logit, eng.ckpt.final_norm, d_cur_h, ws.d_x_q8, ws.d_x_sc, eps });

        const global_off = chunk_offset + sub0;
        if (global_off == 0) {
            if (cur > 1) {
                const skip0: usize = if (vision) |v| (if (sub_toks[0] == v.image_token_id) 1 else 0) else 0;
                try prefill_mod.mtpPopulateKvChunk(eng, ws, sub_toks[1..cur], d_cur_h, chunk_pos0, vision, vis_pos + skip0);
            }
        } else {
            try cuda.memory.copyDtoDAsync(ws.d_target_h, ws.d_prev_target_h, dim * 4, eng.stream);
            try prefill_mod.mtpPopulateKvChunk(eng, ws, sub_toks, ws.d_target_h, chunk_pos0 + @as(u32, @intCast(sub0)) - 1, vision, vis_pos);
        }

        const d_last_h = d_cur_h + (cur - 1) * dim * 4;
        const is_final = is_last_chunk and (sub0 + cur == chunk_toks.len);
        if (is_final) {
            try cuda.memory.copyDtoDAsync(eng.d_target_h, d_last_h, dim * 4, eng.stream);
        } else {
            try cuda.memory.copyDtoDAsync(ws.d_prev_target_h, d_last_h, dim * 4, eng.stream);
        }

        if (vision) |v| {
            for (sub_toks) |tid| {
                if (tid == v.image_token_id) vis_pos += 1;
            }
        }
        sub0 += cur;
    }
}
