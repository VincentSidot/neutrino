//! Batched prefill kernel plan and register layout for Qwen4-35B-A3B (`rows = 32..1024`).
//!
//! Subsystem implementations live in focused companion modules:
//! - `prefill_tc.zig`: Tensor-Core (`IMMA.16832`/`HMMA.16816`/`TF32`) intrinsics, GEMM builders, `hcMixPrefill`
//! - `prefill_gdn.zig`: Batched PLE (`blk.1`) and chunk-parallel BF16 WY Gated DeltaNet
//! - `prefill_qsa.zig`: Sparse QSA (`IMMA.16832` indexer, HMMA FlashAttention, SealKV staging)
//! - `prefill_moe.zig`: Expert-grouped Sparse MoE + shared expert

const quant = @import("quant");
const model = @import("model");
const desc = model.desc;
const family = @import("root.zig");
const sealkv = @import("sealkv.zig");
const tc = @import("prefill_tc.zig");
const prefill_gdn = @import("prefill_gdn.zig");
const prefill_qsa = @import("prefill_qsa.zig");
const prefill_moe = @import("prefill_moe.zig");

/// Number of KV splits per QSA attention head during batched prefill.
pub const qsa_prefill_splits: u32 = tc.qsa_prefill_splits;
/// Token rows scored per IMMA.16832 tile in QSA indexer prefill.
pub const idx_score_tile_rows: u32 = tc.idx_score_tile_rows;
/// Max deduplicated 4-token SealKV pools staged per QSA layer in VRAM during
/// sparse `kv_host=true` prefill (`16,384` pools = `65,536` tokens = `40 MiB`, `#65`).
pub const kv_stage_max_pools_cap: u32 = tc.kv_stage_max_pools_cap;

/// Scratch `alias_group` ID for PLE/MTP registers (`#49`).
pub const grp_ple: u8 = 1;
/// Scratch `alias_group` ID for Gated DeltaNet registers (`#49`).
pub const grp_gdn: u8 = 2;
/// Scratch `alias_group` ID for QSA sparse attention registers (`#49`).
pub const grp_qsa: u8 = 3;
/// Scratch `alias_group` ID for Sparse MoE registers (`#49`).
pub const grp_moe: u8 = 4;
/// Scratch `alias_group` ID for Hyper-Connections mixing registers (`#49`).
pub const grp_hc: u8 = 5;

/// Registers allocated by `qwen4_prefill` using disjoint `alias_group`s
/// (`1=PLE/MTP`, `2=GDN`, `3=QSA`, `4=MoE`, `5=HC_MIX`).
/// Companion batched MTP prefill engine (`qwen4_mtp_prefill`) adds `MtpPrep`
/// input/quantized buffers in `grp_ple` (unused on the QSA-only `blk.40` layer).
pub fn mtpRegisters(comptime dims: family.Dims, comptime max_ctx: u32, comptime kv_host_stage: bool) []const desc.Register {
    const sub = quant.act.sub_elems;
    const words = quant.act.words;
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    return registers(dims, max_ctx, 1, kv_host_stage) ++ &[_]desc.Register{
        .{ .name = "mtp_h", .width = hc_dim, .input = true },
        .{ .name = "mtp_eq", .width = width / sub * words, .alias_group = grp_ple },
        .{ .name = "mtp_es", .width = width / sub, .alias_group = grp_ple },
        .{ .name = "mtp_en", .width = width / sub, .alias_group = grp_ple },
        .{ .name = "mtp_hq", .width = hc_dim / sub * words, .alias_group = grp_ple },
        .{ .name = "mtp_hs", .width = hc_dim / sub, .alias_group = grp_ple },
        .{ .name = "mtp_hn", .width = hc_dim / sub, .alias_group = grp_ple },
    };
}

/// (`1=PLE`, `2=GDN`, `3=QSA`, `4=MoE`, `5=HC_MIX`) so `r=512` (~156 MiB) and
/// `r=1024` (~312 MiB) stay strictly under the 22 GiB card VRAM ceiling.
pub fn registers(comptime dims: family.Dims, comptime max_ctx: u32, comptime max_slots: u32, comptime kv_host_stage: bool) []const desc.Register {
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    const conv_ch = dims.ssmConvChannels();
    const qkvz_rows = conv_ch + dims.ssm_d_inner;
    const q_full_rows = dims.n_head * dims.head_dim * 2;
    const sub = quant.act.sub_elems;
    const words = quant.act.words;
    const multi_regs: []const desc.Register = if (max_slots > 1) &.{
        .{ .name = "row_pos", .width = 1, .input = true },
        .{ .name = "row_slot", .width = 1, .input = true },
        .{ .name = "row_prev_slot", .width = 1, .input = true },
    } else &.{};
    const stage_pools: u32 = @min(kv_stage_max_pools_cap, max_ctx / dims.compress_ratio);
    const stage_pool_f32s: u32 = (dims.compress_ratio * dims.n_kv_head * 2 * sealkv.head_bytes) / @sizeOf(f32);
    const stage_regs: []const desc.Register = if (kv_host_stage) &.{
        .{ .name = "qsa_kv_stage", .width = stage_pools * stage_pool_f32s, .alias_group = grp_qsa, .max_rows_cap = 1 },
        .{ .name = "qsa_stage_map", .width = max_ctx / dims.compress_ratio, .alias_group = grp_qsa, .max_rows_cap = 1 },
        .{ .name = "qsa_stage_list", .width = stage_pools + 1, .alias_group = grp_qsa, .max_rows_cap = 1 },
    } else &.{};
    return multi_regs ++ stage_regs ++ &[_]desc.Register{
        // Persistent / cross-phase registers (group 0).
        .{ .name = "tokens", .width = 1, .input = true },
        .{ .name = "ple_embd", .width = dims.ple_dim, .input = true },
        .{ .name = "mrope_pos", .width = 3, .input = true },
        .{ .name = "mrope_prev_pos", .width = 12, .input = true, .max_rows_cap = 1 },
        .{ .name = "embd", .width = width },
        .{ .name = "res_hc", .width = hc_dim },
        .{ .name = "hc_inject", .width = dims.hc_mult, .depth = 2 },
        .{ .name = "cur", .width = width, .depth = 2 },
        .{ .name = "cur_q", .width = width / sub * words },
        .{ .name = "cur_s", .width = width / sub },
        .{ .name = "cur_n", .width = width / sub },
        .{ .name = "block_out_part", .width = 2 * width },
        // PLE / Engram scratch (`blk.1`, group 1).
        .{ .name = "ple_k", .width = hc_dim, .alias_group = grp_ple },
        .{ .name = "ple_v", .width = width, .alias_group = grp_ple },
        .{ .name = "ple_k_scale", .width = dims.hc_mult, .alias_group = grp_ple },
        .{ .name = "ple_q_scale", .width = dims.hc_mult, .alias_group = grp_ple },
        .{ .name = "ple_kn", .width = hc_dim, .alias_group = grp_ple },
        .{ .name = "ple_qn", .width = hc_dim, .alias_group = grp_ple },
        .{ .name = "ple_gate", .width = dims.hc_mult, .alias_group = grp_ple },
        .{ .name = "ple_gated", .width = hc_dim, .alias_group = grp_ple },
        .{ .name = "ple_c_scale", .width = dims.hc_mult, .alias_group = grp_ple },
        .{ .name = "ple_cn", .width = hc_dim, .alias_group = grp_ple },
        .{ .name = "ple_conv_out", .width = hc_dim, .alias_group = grp_ple },
        // Hyper-Connection mixer scratch (dead outside `hcMixPrefill`, group 5).
        .{ .name = "hc_xn", .width = hc_dim, .depth = 2, .alias_group = grp_hc },
        .{ .name = "hc_xnq", .width = hc_dim / sub * words, .alias_group = grp_hc },
        .{ .name = "hc_xns", .width = hc_dim / sub, .alias_group = grp_hc },
        .{ .name = "hc_xnn", .width = hc_dim / sub, .alias_group = grp_hc },
        .{ .name = "hc_lo_inject_part", .width = 4 * (dims.hc_low_rank + dims.hc_mult), .alias_group = grp_hc },
        .{ .name = "hc_loq", .width = dims.hc_low_rank / sub * words, .alias_group = grp_hc },
        .{ .name = "hc_los", .width = dims.hc_low_rank / sub, .alias_group = grp_hc },
        .{ .name = "hc_lon", .width = dims.hc_low_rank / sub, .alias_group = grp_hc },
        // DeltaNet scratch (group 2).
        .{ .name = "gdn_qkvz", .width = qkvz_rows, .alias_group = grp_gdn },
        .{ .name = "gdn_conv_silu", .width = conv_ch, .alias_group = grp_gdn },
        .{ .name = "gdn_q", .width = dims.ssm_n_group * dims.ssm_state_size, .alias_group = grp_gdn },
        .{ .name = "gdn_k", .width = dims.ssm_n_group * dims.ssm_state_size, .alias_group = grp_gdn },
        .{ .name = "gdn_ba", .width = 2 * dims.ssm_dt_rank, .alias_group = grp_gdn },
        .{ .name = "gdn_beta", .width = dims.ssm_dt_rank, .alias_group = grp_gdn },
        .{ .name = "gdn_gate", .width = dims.ssm_dt_rank, .alias_group = grp_gdn },
        .{ .name = "gdn_attn_out", .width = dims.ssm_d_inner, .alias_group = grp_gdn },
        .{ .name = "gdn_wy_tp", .width = dims.ssm_dt_rank * 32, .alias_group = grp_gdn },
        .{ .name = "gdn_final_q", .width = dims.ssm_d_inner / sub * words, .alias_group = grp_gdn },
        .{ .name = "gdn_final_s", .width = dims.ssm_d_inner / sub, .alias_group = grp_gdn },
        .{ .name = "gdn_final_n", .width = dims.ssm_d_inner / sub, .alias_group = grp_gdn },
        // QSA scratch (group 3).
        .{ .name = "qsa_q_full", .width = q_full_rows, .alias_group = grp_qsa },
        .{ .name = "qsa_q", .width = dims.n_head * dims.head_dim, .alias_group = grp_qsa },
        .{ .name = "qsa_gate", .width = dims.n_head * dims.head_dim, .alias_group = grp_qsa },
        .{ .name = "qsa_k_raw", .width = dims.n_kv_head * dims.head_dim, .alias_group = grp_qsa },
        .{ .name = "qsa_k", .width = dims.n_kv_head * dims.head_dim, .alias_group = grp_qsa },
        .{ .name = "qsa_v", .width = dims.n_kv_head * dims.head_dim, .alias_group = grp_qsa },
        .{ .name = "qsa_idx_k_raw", .width = dims.indexer_dim, .alias_group = grp_qsa },
        .{ .name = "qsa_idx_q_raw", .width = dims.indexer_heads * dims.indexer_dim, .alias_group = grp_qsa },
        .{ .name = "qsa_idx_q", .width = dims.indexer_heads * dims.indexer_dim, .alias_group = grp_qsa },
        .{ .name = "qsa_sel_count", .width = 1, .alias_group = grp_qsa },
        .{ .name = "qsa_idx_scores", .width = max_ctx / dims.compress_ratio, .alias_group = grp_qsa, .max_rows_cap = idx_score_tile_rows },
        .{ .name = "qsa_sel_cells", .width = dims.indexer_top_k + dims.compress_ratio - 1, .alias_group = grp_qsa },
        .{ .name = "qsa_flash_out", .width = qsa_prefill_splits * dims.n_head * dims.head_dim, .alias_group = grp_qsa },
        .{ .name = "qsa_flash_ml", .width = qsa_prefill_splits * dims.n_head * 2, .alias_group = grp_qsa },
        .{ .name = "qsa_gated_q", .width = dims.n_head * dims.head_dim / sub * words, .alias_group = grp_qsa },
        .{ .name = "qsa_gated_s", .width = dims.n_head * dims.head_dim / sub, .alias_group = grp_qsa },
        .{ .name = "qsa_gated_n", .width = dims.n_head * dims.head_dim / sub, .alias_group = grp_qsa },
        // MoE + shared expert scratch (group 4).
        .{ .name = "moe_logits", .width = dims.n_expert, .alias_group = grp_moe },
        .{ .name = "moe_topk", .width = dims.top_k, .alias_group = grp_moe },
        .{ .name = "moe_weights", .width = dims.top_k, .alias_group = grp_moe },
        .{ .name = "moe_exp_count", .width = dims.n_expert, .alias_group = grp_moe },
        .{ .name = "moe_exp_offset", .width = dims.n_expert, .alias_group = grp_moe },
        .{ .name = "moe_exp_active", .width = dims.n_expert + 1, .alias_group = grp_moe },
        .{ .name = "moe_exp_items", .width = dims.top_k, .alias_group = grp_moe },
        .{ .name = "moe_cur_q", .width = if (model.desc.moe_g8i8) width / sub * words else 1, .alias_group = grp_moe },
        .{ .name = "moe_cur_s", .width = if (model.desc.moe_g8i8) width / sub else 1, .alias_group = grp_moe },
        .{ .name = "moe_cur_n", .width = if (model.desc.moe_g8i8) width / sub else 1, .alias_group = grp_moe },
        .{ .name = "moe_hidden", .width = if (model.desc.moe_g8i8) dims.top_k * dims.d_ff else 1, .alias_group = grp_moe },
        .{ .name = "moe_hq", .width = dims.top_k * dims.d_ff / sub * words, .alias_group = grp_moe },
        .{ .name = "moe_hs", .width = dims.top_k * dims.d_ff / sub, .alias_group = grp_moe },
        .{ .name = "moe_hn", .width = dims.top_k * dims.d_ff / sub, .alias_group = grp_moe },
        .{ .name = "moe_down", .width = dims.top_k * width, .alias_group = grp_moe },
        .{ .name = "shexp_hq", .width = dims.d_ff_shared / sub * words, .alias_group = grp_moe },
        .{ .name = "shexp_hs", .width = dims.d_ff_shared / sub, .alias_group = grp_moe },
        .{ .name = "shexp_hn", .width = dims.d_ff_shared / sub, .alias_group = grp_moe },
        .{ .name = "shexp_out", .width = width, .alias_group = grp_moe },
        .{ .name = "shexp_g_logit", .width = 1, .alias_group = grp_moe },
    };
}

/// Batched prefill operations for one Qwen4 decoder layer (`cfg.is_prefill == true`).
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const dims = cfg.dims;
    const gdn_ops = prefill_gdn.Ops(cfg);
    const qsa_ops = prefill_qsa.Ops(cfg);
    const moe_ops = prefill_moe.Ops(cfg);

    return struct {
        const no_phases: []const desc.Phase = &.{};

        /// Batched prefill kernel plan (used for both Level 0 and Level 1 on `qwen4_prefill`).
        /// Every phase group is tagged with its `alias_group` so `runtime.Binding`
        /// rejects any cross-group register access at comptime (`#49`).
        pub const phases: []const desc.Phase =
            (if (cfg.has_ple) desc.inAliasGroup(grp_ple, gdn_ops.ple_phases) else no_phases) ++
            desc.inAliasGroup(grp_hc, tc.hcMixPrefill(dims, 0, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", false, 0)) ++
            (switch (cfg.kind) {
                .delta_net => desc.inAliasGroup(grp_gdn, gdn_ops.deltanet_phases),
                .qsa => desc.inAliasGroup(grp_qsa, qsa_ops.qsa_phases),
            }) ++
            desc.inAliasGroup(grp_hc, tc.hcMixPrefill(dims, 1, "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up", true, 1)) ++
            desc.inAliasGroup(grp_moe, moe_ops.moe_phases);
    };
}
