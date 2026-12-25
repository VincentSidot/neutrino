//! Qwen4-35B-A3B (`qwen4exp`) decoder layer register layout and phase assembly.
//!
//! Subsystem implementations live in focused companion modules:
//! - `hc.zig`: Embedding, Hyper-Connections (`mHC`) mixing/combining, split-K GEMV
//! - `qsa.zig`: Sparse Attention (QSA), k-pool indexer, SealKV / 2-tier KV
//! - `gdn.zig`: Per-Layer Embedding (`blk.1` PLE) and Gated DeltaNet
//! - `moe.zig`: 256-expert top-8 Sparse MoE + gated shared expert
//! - `head.zig`: LM Head, 2-stage on-device argmax, and native MTP prep

const quant = @import("quant");
const model = @import("model");
const desc = model.desc;
const family = @import("root.zig");
const hc = @import("hc.zig");
const qsa_mod = @import("qsa.zig");
const gdn_mod = @import("gdn.zig");
const moe_mod = @import("moe.zig");
const head = @import("head.zig");

/// Embedding lookup (`token_embd.weight`) + 4x stream replication into `res_hc`.
pub const EmbedOps = hc.EmbedOps;
/// Native MTP (`blk.40`) preparation operations.
pub const MtpPrepOps = head.MtpPrepOps;
/// Output LM head over a configurable vocabulary prefix (`vocab <= dims.vocab`).
pub const HeadOpsVocab = head.HeadOpsVocab;
/// Full-vocabulary output LM head.
pub const HeadOps = head.HeadOps;

/// Step-scoped activation registers required by a Qwen4 model.
pub fn registers(comptime dims: family.Dims, comptime max_ctx: u32, comptime max_slots: u32) []const desc.Register {
    const sub = quant.act.sub_elems;
    const words = quant.act.words;
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    const conv_ch = dims.ssmConvChannels();
    const qkvz_rows = conv_ch + dims.ssm_d_inner;
    const q_full_rows = dims.n_head * dims.head_dim * 2;
    const multi_regs: []const desc.Register = if (max_slots > 1) &.{
        .{ .name = "row_pos", .width = 1, .input = true },
        .{ .name = "row_rope_delta", .width = 1, .input = true },
        .{ .name = "row_slot", .width = 1, .input = true },
        .{ .name = "row_prev_slot", .width = 1, .input = true },
    } else &.{};

    return multi_regs ++ &[_]desc.Register{
        // Inputs written by host before each step.
        .{ .name = "tokens", .width = 1, .input = true },
        .{ .name = "ple_embd", .width = dims.ple_dim, .input = true },
        // PLE / Engram scratch (`blk.1`).
        .{ .name = "ple_k", .width = hc_dim },
        .{ .name = "ple_v", .width = width },
        .{ .name = "ple_k_scale", .width = dims.hc_mult },
        .{ .name = "ple_q_scale", .width = dims.hc_mult },
        .{ .name = "ple_kn", .width = hc_dim },
        .{ .name = "ple_qn", .width = hc_dim },
        .{ .name = "ple_gate", .width = dims.hc_mult },
        .{ .name = "ple_gated", .width = hc_dim },
        .{ .name = "ple_c_scale", .width = dims.hc_mult },
        .{ .name = "ple_cn", .width = hc_dim },
        .{ .name = "ple_conv_out", .width = hc_dim },
        // Embedding & wide residual stream [hc_mult, d_model].
        .{ .name = "embd", .width = width },
        .{ .name = "res_hc", .width = hc_dim },
        // Hyper-Connection mixer scratch (entry 0 = attn, entry 1 = ffn).
        .{ .name = "hc_norm_scale", .width = dims.hc_mult },
        .{ .name = "hc_xn", .width = hc_dim, .depth = 2 },
        .{ .name = "hc_xnq", .width = hc_dim / sub * words },
        .{ .name = "hc_xns", .width = hc_dim / sub },
        .{ .name = "hc_xnn", .width = hc_dim / sub },
        .{ .name = "hc_lo_inject_part", .width = 4 * (dims.hc_low_rank + dims.hc_mult) },
        .{ .name = "hc_lo_inject", .width = dims.hc_low_rank + dims.hc_mult },
        .{ .name = "hc_lo", .width = dims.hc_low_rank },
        .{ .name = "hc_loq", .width = dims.hc_low_rank / sub * words },
        .{ .name = "hc_los", .width = dims.hc_low_rank / sub },
        .{ .name = "hc_lon", .width = dims.hc_low_rank / sub },
        .{ .name = "hc_inject", .width = dims.hc_mult, .depth = 2 },
        .{ .name = "hc_gate_tmp", .width = hc_dim },
        .{ .name = "hc_gate", .width = hc_dim, .depth = 2 },
        .{ .name = "hc_combine_out", .width = hc_dim },
        .{ .name = "cur", .width = width, .depth = 2 },
        .{ .name = "cur_q", .width = width / sub * words },
        .{ .name = "cur_s", .width = width / sub },
        .{ .name = "cur_n", .width = width / sub },
        .{ .name = "moe_cur_q", .width = if (model.desc.moe_g8i8) width / sub * words else 1 },
        .{ .name = "moe_cur_s", .width = if (model.desc.moe_g8i8) width / sub else 1 },
        .{ .name = "moe_cur_n", .width = if (model.desc.moe_g8i8) width / sub else 1 },
        // DeltaNet scratch.
        .{ .name = "gdn_qkvz", .width = qkvz_rows },
        .{ .name = "gdn_conv_raw", .width = conv_ch },
        .{ .name = "gdn_conv_silu", .width = conv_ch },
        .{ .name = "gdn_q", .width = dims.ssm_n_group * dims.ssm_state_size },
        .{ .name = "gdn_k", .width = dims.ssm_n_group * dims.ssm_state_size },
        .{ .name = "gdn_qk_scale", .width = 2 * dims.ssm_n_group },
        .{ .name = "gdn_ba", .width = 2 * dims.ssm_dt_rank },
        .{ .name = "gdn_beta", .width = dims.ssm_dt_rank },
        .{ .name = "gdn_gate", .width = dims.ssm_dt_rank },
        .{ .name = "gdn_attn_out", .width = dims.ssm_d_inner },
        .{ .name = "gdn_head_done", .width = dims.ssm_dt_rank },
        .{ .name = "gdn_out_scale", .width = dims.ssm_dt_rank },
        .{ .name = "gdn_final", .width = dims.ssm_d_inner },
        .{ .name = "gdn_final_q", .width = dims.ssm_d_inner / sub * words },
        .{ .name = "gdn_final_s", .width = dims.ssm_d_inner / sub },
        .{ .name = "gdn_final_n", .width = dims.ssm_d_inner / sub },
        // QSA scratch (allocated for full model; fixed size independent of max_ctx).
        .{ .name = "qsa_q_full", .width = q_full_rows },
        .{ .name = "qsa_q", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_gate", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_k_raw", .width = dims.n_kv_head * dims.head_dim },
        .{ .name = "qsa_k", .width = dims.n_kv_head * dims.head_dim },
        .{ .name = "qsa_v", .width = dims.n_kv_head * dims.head_dim },
        .{ .name = "qsa_idx_k_raw", .width = dims.indexer_dim },
        .{ .name = "qsa_idx_q_raw", .width = dims.indexer_heads * dims.indexer_dim },
        .{ .name = "qsa_idx_q_scale", .width = dims.indexer_heads },
        .{ .name = "qsa_idx_q", .width = dims.indexer_heads * dims.indexer_dim },
        .{ .name = "qsa_q_scale", .width = dims.n_head },
        .{ .name = "qsa_k_scale", .width = dims.n_kv_head },
        .{ .name = "qsa_sel_count", .width = 1 },
        .{ .name = "qsa_idx_scores", .width = max_ctx / dims.compress_ratio },
        .{ .name = "qsa_sel_cells", .width = dims.indexer_top_k + dims.compress_ratio - 1 },
        .{ .name = "qsa_sel_slots", .width = dims.indexer_top_k / dims.compress_ratio },
        .{ .name = "qsa_idx_hist", .width = 2048 },
        .{ .name = "qsa_idx_meta", .width = 16 },
        .{ .name = "qsa_idx_cands", .width = 2 * (dims.indexer_top_k / dims.compress_ratio + 4096) },
        .{ .name = "qsa_scores", .width = dims.n_head * (dims.indexer_top_k + dims.compress_ratio - 1) },
        .{ .name = "qsa_bmax", .width = dims.n_head * ((dims.indexer_top_k + dims.compress_ratio - 1 + 63) / 64) },
        .{ .name = "qsa_stat", .width = 2 * dims.n_head },
        .{ .name = "qsa_weights", .width = dims.n_head * (dims.indexer_top_k + dims.compress_ratio - 1) },
        .{ .name = "qsa_v_part", .width = 8 * dims.n_head * dims.head_dim },
        .{ .name = "qsa_flash_out", .width = 32 * dims.n_head * dims.head_dim },
        .{ .name = "qsa_flash_ml", .width = 32 * dims.n_head * 2 },
        .{ .name = "qsa_pregate", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_gated", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_gated_q", .width = dims.n_head * dims.head_dim / sub * words },
        .{ .name = "qsa_gated_s", .width = dims.n_head * dims.head_dim / sub },
        .{ .name = "qsa_gated_n", .width = dims.n_head * dims.head_dim / sub },
        .{ .name = "block_out_part", .width = 2 * width },
        .{ .name = "block_out", .width = width },
        // MoE scratch (256 routed + 1 shared).
        .{ .name = "moe_logits", .width = dims.n_expert },
        .{ .name = "moe_router_done", .width = 1 },
        .{ .name = "moe_probs", .width = dims.n_expert },
        .{ .name = "moe_topk", .width = dims.top_k },
        .{ .name = "moe_weights", .width = dims.top_k },
        .{ .name = "moe_uniq_count", .width = 1 },
        .{ .name = "moe_uniq_exp", .width = 8 * dims.top_k },
        .{ .name = "moe_uniq_meta", .width = 8 * dims.top_k },
        .{ .name = "moe_gate", .width = dims.top_k * dims.d_ff },
        .{ .name = "moe_up", .width = dims.top_k * dims.d_ff },
        .{ .name = "moe_hidden", .width = dims.top_k * dims.d_ff },
        .{ .name = "moe_hq", .width = dims.top_k * dims.d_ff / sub * words },
        .{ .name = "moe_hs", .width = dims.top_k * dims.d_ff / sub },
        .{ .name = "moe_hn", .width = dims.top_k * dims.d_ff / sub },
        .{ .name = "moe_down", .width = dims.top_k * width },
        .{ .name = "moe_out", .width = width },
        // Shared expert scratch.
        .{ .name = "shexp_gate", .width = dims.d_ff_shared },
        .{ .name = "shexp_up", .width = dims.d_ff_shared },
        .{ .name = "shexp_hidden", .width = dims.d_ff_shared },
        .{ .name = "shexp_hq", .width = dims.d_ff_shared / sub * words },
        .{ .name = "shexp_hs", .width = dims.d_ff_shared / sub },
        .{ .name = "shexp_hn", .width = dims.d_ff_shared / sub },
        .{ .name = "shexp_out", .width = width },
        .{ .name = "shexp_g_logit", .width = 1 },
        .{ .name = "ffn_out", .width = width },
        // Head.
        .{ .name = "result_norm", .width = width },
        .{ .name = "logits", .width = dims.vocab },
        .{ .name = "argmax_part", .width = 3 * 256 },
        .{ .name = "top1", .width = 2 },
    };
}

/// Step-scoped activation registers required by the Qwen4 MTP (`blk.40`) block.
pub fn mtpRegisters(comptime dims: family.Dims, comptime max_ctx: u32) []const desc.Register {
    const sub = quant.act.sub_elems;
    const words = quant.act.words;
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    return registers(dims, max_ctx, 1) ++ &[_]desc.Register{
        // Hidden residual `res_hc` carried in from the backbone or prior draft.
        .{ .name = "mtp_h", .width = hc_dim, .input = true },
        .{ .name = "mtp_eq", .width = width / sub * words },
        .{ .name = "mtp_es", .width = width / sub },
        .{ .name = "mtp_en", .width = width / sub },
        .{ .name = "mtp_hq", .width = hc_dim / sub * words },
        .{ .name = "mtp_hs", .width = hc_dim / sub },
        .{ .name = "mtp_hn", .width = hc_dim / sub },
    };
}

/// Level-0 and Level-1 fused operations of one Qwen4 decoder layer.
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const dims = cfg.dims;
    const qsa_ops = qsa_mod.Ops(cfg);
    const gdn_ops = gdn_mod.Ops(cfg);
    const moe_ops = moe_mod.Ops(cfg);

    return struct {
        const no_phases: []const desc.Phase = &.{};

        /// Single-CTA radix selection for QSA indexer pools.
        pub const qsaIdxSelectRadix = qsa_ops.qsaIdxSelectRadix;
        /// Tiled radix selection used by both decode and batched prefill.
        pub const qsaIdxSelectRadixSlice = qsa_ops.qsaIdxSelectRadixSlice;

        /// Level-0 phases of the layer, in order.
        pub const list: []const desc.Phase =
            (if (cfg.has_ple) gdn_ops.ple_phases else no_phases) ++
            hc.hcMix(dims, 0, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", true, "cur", 0, "hc_mixed", cfg.max_rows, true) ++
            (switch (cfg.kind) {
                .delta_net => gdn_ops.deltanet_phases,
                .qsa => qsa_ops.qsa_phases,
            }) ++
            &[_]desc.Phase{hc.hcCombine(dims, 0, "hc_combine", "block_out", "hc_combine_out")} ++
            hc.hcMix(dims, 1, "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up", true, "cur", 1, "hc_mixed", cfg.max_rows, true) ++
            moe_ops.moe_phases ++
            &[_]desc.Phase{hc.hcCombine(dims, 1, "l_last", "ffn_out", null)};

        /// Level-1 fused plan: fuses gate+up+SwiGLU (routed & shared), Q/K/V and
        /// DeltaNet input projections (`gemvSet`), drops tap-only `copyGate`, and
        /// packs all small stages into grid-barrier sequences (`desc.pack`).
        /// Bit-for-bit identical to `list` on output and state.
        pub const fused: []const desc.Phase = desc.pack(
            (if (cfg.has_ple) gdn_ops.ple_phases else no_phases) ++
                hc.hcMixFused(dims, 0, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", true, false, "cur", 0, "hc_gate_mix", cfg.max_rows, false) ++
                (switch (cfg.kind) {
                    .delta_net => gdn_ops.deltanet_fused_phases,
                    .qsa => qsa_ops.qsa_fused_phases,
                }) ++
                hc.hcMixFused(dims, 1, "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up", true, true, "cur", 1, "hc_gate_mix", cfg.max_rows, false) ++
                moe_ops.moe_fused_phases,
        );
    };
}
