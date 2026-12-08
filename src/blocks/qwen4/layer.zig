//! Level-0 operations of Qwen4 (`qwen4exp`) blocks:
//! - Embed (Q5_K/i8a32_rows lookup + 4-stream Hyper-Connection replication)
//! - Hyper-Connections (`hc_mix`, `hc_combine`)
//! - Gated DeltaNet (`attn_qkv_gate`, `ssm_beta_alpha`, causal conv1d, SiLU,
//!   L2 norm, gated delta recurrence, sigmoid-gated RMSNorm, `ssm_out`)
//! - Sparse MoE (256 experts top-8 Softmax + native IQ4_XS gate/up + native
//!   Q4_K down + gated shared expert)
//! - Head (`output_hc_*` + `output.weight`)
//!
//! Reference: llama.cpp `4e79b8616` (`src/models/qwen4exp.cpp`,
//! `src/models/delta-net-base.cpp`, `ggml/src/ggml-cpu/ops.cpp`).

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const prim = @import("../prim.zig");
const family = @import("root.zig");

const each = prim.each;
const byWarp = prim.byWarp;
const squaresPart = prim.squaresPart;
const floatRowPart = prim.floatRowPart;
const tap = prim.tap;
const view = prim.view;
const rmsScale = prim.rmsScale;
const Operand = prim.Operand;
const quantise = prim.quantise;
const gemv = prim.gemv;
const floatGemv = prim.floatGemv;

fn withTap(comptime phase: desc.Phase, comptime output: desc.Output) desc.Phase {
    var out = phase;
    out.output = output;
    return out;
}

/// Step-scoped activation registers required by a Qwen4 model.
pub fn registers(comptime dims: family.Dims) []const desc.Register {
    const sub = quant.act.sub_elems;
    const words = quant.act.words;
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    const conv_ch = dims.ssmConvChannels();
    const qkvz_rows = conv_ch + dims.ssm_d_inner;
    const q_full_rows = dims.n_head * dims.head_dim * 2;

    return &.{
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
        .{ .name = "gdn_out_scale", .width = dims.ssm_dt_rank },
        .{ .name = "gdn_final", .width = dims.ssm_d_inner },
        .{ .name = "gdn_final_q", .width = dims.ssm_d_inner / sub * words },
        .{ .name = "gdn_final_s", .width = dims.ssm_d_inner / sub },
        .{ .name = "gdn_final_n", .width = dims.ssm_d_inner / sub },
        // QSA scratch (allocated for full model).
        .{ .name = "qsa_q_full", .width = q_full_rows },
        .{ .name = "qsa_q", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_gate", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_k_raw", .width = dims.n_kv_head * dims.head_dim },
        .{ .name = "qsa_k", .width = dims.n_kv_head * dims.head_dim },
        .{ .name = "qsa_v", .width = dims.n_kv_head * dims.head_dim },
        .{ .name = "qsa_idx_k_raw", .width = dims.indexer_dim },
        .{ .name = "qsa_idx_q_raw", .width = dims.indexer_heads * dims.indexer_dim },
        .{ .name = "qsa_idx_q", .width = dims.indexer_heads * dims.indexer_dim },
        .{ .name = "qsa_pregate", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_gated", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_gated_q", .width = dims.n_head * dims.head_dim / sub * words },
        .{ .name = "qsa_gated_s", .width = dims.n_head * dims.head_dim / sub },
        .{ .name = "qsa_gated_n", .width = dims.n_head * dims.head_dim / sub },
        .{ .name = "block_out", .width = width },
        // MoE scratch (256 routed + 1 shared).
        .{ .name = "moe_logits", .width = dims.n_expert },
        .{ .name = "moe_probs", .width = dims.n_expert },
        .{ .name = "moe_topk", .width = dims.top_k },
        .{ .name = "moe_weights", .width = dims.top_k },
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
    };
}

/// Embedding lookup (`token_embd.weight`) + 4× stream replication into `res_hc`.
pub fn EmbedOps(comptime dims: family.Dims) type {
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    return struct {
        /// Level-0 phases of `Embed`.
        pub const list: []const desc.Phase = &.{
            each("embd", width, tap("embd"), lookup),
            each("hc_init", hc_dim, tap("res_hc"), replicate),
        };

        fn lookup(b: anytype, token: u32, idx: u32) void {
            const token_id = b.regInts("tokens", token)[0];
            if (comptime builtin.cpu.arch != .nvptx64) std.debug.assert(token_id < dims.vocab);
            const row_idx: u64 = @min(token_id, dims.vocab - 1);
            switch (comptime @TypeOf(b).format("table").deviceLayout()) {
                .i8a32_rows => {
                    const row_bytes = comptime quant.DeviceLayout.i8a32_rows.rowBytes(width);
                    const row = b.tensor("table") + row_idx * row_bytes;
                    const weight: f32 = @floatFromInt(view(i8, row)[idx]);
                    const sub = idx / 32;
                    const scale = view(f32, row + width)[sub];
                    const minimum = view(f32, row + width + width / 32 * 4)[sub];
                    b.reg("embd", token)[idx] = scale * weight - minimum;
                },
                .q8_0_rows => {
                    const row_bytes = comptime quant.DeviceLayout.q8_0_rows.rowBytes(width);
                    const row = b.tensor("table") + row_idx * row_bytes;
                    const weight: f32 = @floatFromInt(view(i8, row)[idx]);
                    b.reg("embd", token)[idx] = weight * @as(f32, view(f16, row + width)[idx / 32]);
                },
                else => |layout| @compileError("no Qwen4 embedding lookup for layout " ++ @tagName(layout)),
            }
        }

        fn replicate(b: anytype, token: u32, idx: u32) void {
            b.reg("res_hc", token)[idx] = b.reg("embd", token)[idx % width];
        }
    };
}

/// Hyper-Connection pre-mix (`build_hc_mix` in `qwen4exp.cpp`):
/// grouped RMSNorm over each stream (`d_model`), low-rank projection (plus
/// optional `hc_mult` injection rows), SiLU, up-projection, sigmoid gate, mean.
fn hcMix(
    comptime dims: family.Dims,
    comptime slot_entry: u32,
    comptime norm_field: []const u8,
    comptime down_field: []const u8,
    comptime up_field: []const u8,
    comptime with_inject: bool,
    comptime out_reg: []const u8,
    comptime out_entry: u32,
    comptime out_tap: []const u8,
    comptime max_rows: u32,
) []const desc.Phase {
    const width = dims.d_model;
    const hc_mult = dims.hc_mult;
    const hc_dim = dims.hcDim();
    const low_rank = dims.hc_low_rank;
    const down_rows = if (with_inject) low_rank + hc_mult else low_rank;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc_mult));

    const xn_op: Operand = .{ .words = "hc_xnq", .scales = "hc_xns", .sums = "hc_xnn" };
    const lo_op: Operand = .{ .words = "hc_loq", .scales = "hc_los", .sums = "hc_lon" };

    const impl = struct {
        fn normSq(b: anytype, token: u32, stream: u32, member: u32) f32 {
            return squaresPart(b.reg("res_hc", token) + stream * width, width, member);
        }
        fn normScaleStore(b: anytype, token: u32, stream: u32, total: f32) void {
            b.reg("hc_norm_scale", token)[stream] = rmsScale(total, width, dims.norm_eps);
        }
        fn normApply(b: anytype, token: u32, idx: u32) void {
            const stream = idx / width;
            const val = b.reg("res_hc", token)[idx] * b.reg("hc_norm_scale", token)[stream];
            b.regEntry("hc_xn", token, slot_entry)[idx] = val * b.tensor(norm_field)[idx];
        }
        fn siluLo(b: anytype, token: u32, idx: u32) void {
            const scaled = b.reg("hc_lo_inject", token)[idx] * inv_hc;
            b.reg("hc_lo", token)[idx] = scaled * mathx.sigmoid(scaled);
        }
        fn splitInject(b: anytype, token: u32, stream: u32) void {
            b.regEntry("hc_inject", token, slot_entry)[stream] = b.reg("hc_lo_inject", token)[low_rank + stream] * inv_hc;
        }
        fn copyGate(b: anytype, token: u32, idx: u32) void {
            b.regEntry("hc_gate", token, slot_entry)[idx] = b.reg("hc_gate_tmp", token)[idx];
        }
        fn combineMixed(b: anytype, token: u32, idx: u32) void {
            const normed = b.regEntry("hc_xn", token, slot_entry);
            const gate = b.regEntry("hc_gate", token, slot_entry);
            var sum: f32 = 0;
            inline for (0..hc_mult) |stream| {
                const pos = stream * width + idx;
                sum += normed[pos] * mathx.sigmoid(gate[pos]);
            }
            b.regEntry(out_reg, token, out_entry)[idx] = sum * inv_hc;
        }
    };

    const inject_phase: []const desc.Phase = if (with_inject)
        &.{each("hc_inject", hc_mult, prim.tapOf("hc_inject", slot_entry), impl.splitInject)}
    else
        &.{};
    const gate_phases: []const desc.Phase = if (slot_entry == 0)
        &.{withTap(gemv("hc_gate", up_field, hc_dim, low_rank, lo_op, 0, "hc_gate", max_rows), prim.tapOf("hc_gate", 0))}
    else
        &.{
            gemv("hc_gate_raw", up_field, hc_dim, low_rank, lo_op, 0, "hc_gate_tmp", max_rows),
            each("hc_gate", hc_dim, prim.tapOf("hc_gate", slot_entry), impl.copyGate),
        };

    return &[_]desc.Phase{
        byWarp("hc_norm_sq", hc_mult, null, impl.normSq, impl.normScaleStore),
        each("hc_norm", hc_dim, prim.tapOf("hc_xn", slot_entry), impl.normApply),
        quantise("hc_xn_quant", "hc_xn", slot_entry, hc_dim, xn_op, 0),
        gemv("hc_down", down_field, down_rows, hc_dim, xn_op, 0, "hc_lo_inject", max_rows),
        each("hc_lo_silu", low_rank, null, impl.siluLo),
        quantise("hc_lo_quant", "hc_lo", 0, low_rank, lo_op, 0),
    } ++ gate_phases ++ &[_]desc.Phase{
        each(out_tap, width, prim.tapOf(out_reg, out_entry), impl.combineMixed),
    } ++ inject_phase;
}

/// Hyper-Connection post-combine (`build_hc_combine` in `qwen4exp.cpp`):
/// `res_hc[c, i] += 2 * sigmoid(inject[c]) * block_out[i]`.
fn hcCombine(comptime dims: family.Dims, comptime slot_entry: u32, comptime tap_name: []const u8, comptime src_reg: []const u8, comptime save_reg: ?[]const u8) desc.Phase {
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    const impl = struct {
        fn body(b: anytype, token: u32, idx: u32) void {
            const stream = idx / width;
            const col = idx % width;
            const weight = 2.0 * mathx.sigmoid(b.regEntry("hc_inject", token, slot_entry)[stream]);
            const updated = b.reg("res_hc", token)[idx] + b.reg(src_reg, token)[col] * weight;
            b.reg("res_hc", token)[idx] = updated;
            if (save_reg) |dst| b.reg(dst, token)[idx] = updated;
        }
    };
    return each(tap_name, hc_dim, tap(save_reg orelse "res_hc"), impl.body);
}

/// Level-0 operations of one Qwen4 decoder layer.
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const dims = cfg.dims;
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    const ple_lags = (dims.ple_conv_kernel - 1) * dims.ple_ngram_size;
    const ple_cells = desc.shiftCells(ple_lags, cfg.max_rows);
    const inv_sqrt_width: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
    const conv_ch = dims.ssmConvChannels();
    const conv_lags = dims.ssm_conv_kernel - 1;
    const conv_cells = desc.shiftCells(conv_lags, cfg.max_rows);
    const qkvz_rows = conv_ch + dims.ssm_d_inner;
    const head_dim = dims.ssm_state_size;
    const n_k_heads = dims.ssm_n_group;
    const n_v_heads = dims.ssm_dt_rank;
    const qk_width = n_k_heads * head_dim;
    const gdn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const qsa_head_dim = dims.head_dim;
    const qsa_n_head = dims.n_head;
    const qsa_n_kv = dims.n_kv_head;
    const qsa_gqa = qsa_n_head / qsa_n_kv;
    const qsa_q_width = qsa_n_head * qsa_head_dim;
    const qsa_q_full_rows = qsa_q_width * 2;
    const qsa_kv_width = qsa_n_kv * qsa_head_dim;
    const qsa_kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(qsa_head_dim)));
    const rope_dims = dims.rope_dims;
    const rope_half = rope_dims / 2;
    const idx_heads = dims.indexer_heads;
    const idx_dim = dims.indexer_dim;
    const idx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_dim)));
    const kpool = dims.compress_ratio;
    const max_pools = cfg.max_ctx / kpool;
    const max_top_pools = dims.indexer_top_k / kpool;
    const KvElem = f16;
    const inv_freqs: [rope_half]f32 = comptime blk: {
        @setEvalBranchQuota(100_000);
        var table: [rope_half]f32 = undefined;
        for (0..rope_half) |i| {
            const exp_val = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rope_dims));
            table[i] = @floatCast(std.math.pow(f64, @as(f64, dims.rope_freq_base), exp_val));
        }
        break :blk table;
    };
    const cur_op: Operand = .{ .words = "cur_q", .scales = "cur_s", .sums = "cur_n" };
    const gdn_op: Operand = .{ .words = "gdn_final_q", .scales = "gdn_final_s", .sums = "gdn_final_n" };
    const qsa_op: Operand = .{ .words = "qsa_gated_q", .scales = "qsa_gated_s", .sums = "qsa_gated_n" };
    const shexp_op: Operand = .{ .words = "shexp_hq", .scales = "shexp_hs", .sums = "shexp_hn" };

    return struct {
        const no_phases: []const desc.Phase = &.{};

        /// Level-0 phases of the layer, in order.
        pub const list: []const desc.Phase =
            (if (cfg.has_ple) ple_phases else no_phases) ++
            hcMix(dims, 0, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", true, "cur", 0, "hc_mixed", cfg.max_rows) ++
            (switch (cfg.kind) {
                .delta_net => deltanet_phases,
                .qsa => qsa_phases,
            }) ++
            &[_]desc.Phase{hcCombine(dims, 0, "hc_combine", "block_out", "hc_combine_out")} ++
            hcMix(dims, 1, "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up", true, "cur", 1, "hc_mixed", cfg.max_rows) ++
            moe_phases ++
            &[_]desc.Phase{hcCombine(dims, 1, "l_last", "ffn_out", null)};

        const ple_phases: []const desc.Phase = &.{
            floatGemv("ple_key", "ple_key", hc_dim, dims.ple_dim, "ple_embd", 0, "ple_k", null),
            floatGemv("ple_value", "ple_value", width, dims.ple_dim, "ple_embd", 0, "ple_v", null),
            byWarp("ple_k_sq", dims.hc_mult, null, pleKSq, pleKScale),
            byWarp("ple_q_sq", dims.hc_mult, null, pleQSq, pleQScale),
            each("ple_norm_kq", hc_dim, null, pleNormKq),
            byWarp("ple_gate", dims.hc_mult, tap("ple_gate"), pleDotPart, pleGateStore),
            each("ple_gated_value", hc_dim, tap("ple_gated"), pleGatedValue),
            byWarp("ple_c_sq", dims.hc_mult, null, pleCSq, pleCScale),
            each("ple_norm_conv", hc_dim, null, pleNormConv),
            each("ple_conv_out", hc_dim, tap("ple_conv_out"), pleConvSilu),
            each("ple_add", hc_dim, null, pleAdd),
        };

        const deltanet_phases: []const desc.Phase = &.{
            quantise("gdn_cur_quant", "cur", 0, width, cur_op, 0),
            withTap(gemv("linear_attn_qkvz", "attn_qkv_gate", qkvz_rows, width, cur_op, 0, "gdn_qkvz", cfg.max_rows), tap("gdn_qkvz")),
            withTap(gemv("beta_alpha", "ssm_beta_alpha", 2 * n_v_heads, width, cur_op, 0, "gdn_ba", cfg.max_rows), tap("gdn_ba")),
            each("gdn_beta_gate", n_v_heads, null, deltaBetaGate),
            each("conv_output_raw", conv_ch, tap("gdn_conv_raw"), deltaConv),
            each("conv_output_silu", conv_ch, tap("gdn_conv_silu"), deltaConvSilu),
            byWarp("gdn_qk_l2_sq", 2 * n_k_heads, null, deltaQkSq, deltaQkScale),
            each("gdn_qk_l2_apply", 2 * qk_width, null, deltaQkApply),
            // 32 V-heads * 128 state rows = 4096 completely independent items.
            each("attn_output", dims.ssm_d_inner, tap("gdn_attn_out"), deltaRecurrence),
            byWarp("gdn_out_norm_sq", n_v_heads, null, deltaOutSq, deltaOutScale),
            each("final_output", dims.ssm_d_inner, tap("gdn_final"), deltaOutNormGated),
            quantise("gdn_final_quant", "gdn_final", 0, dims.ssm_d_inner, gdn_op, 0),
            withTap(gemv("linear_attn_out", "ssm_out", width, dims.ssm_d_inner, gdn_op, 0, "block_out", cfg.max_rows), tap("block_out")),
        };

        const qsa_phases: []const desc.Phase = &.{
            // k-pool indexer: raw key projection + pool update + query projection/norm/RoPE + block selection.
            floatGemv("indexer_k_raw", "indexer_k_proj", idx_dim, width, "cur", 0, "qsa_idx_k_raw", tap("qsa_idx_k_raw")),
            each("qsa_idx_k_store", 1, null, qsaIdxKStore),
            floatGemv("qsa_idx_q_raw", "indexer_q_proj", idx_heads * idx_dim, width, "cur", 0, "qsa_idx_q_raw", null),
            each("indexer_q", idx_heads, tap("qsa_idx_q"), qsaIdxQNormRope),
            each("qsa_idx_select", 1, null, qsaIdxSelect),
            // Q/K/V projections, head RMSNorm, IMRoPE, KV store.
            quantise("qsa_cur_quant", "cur", 0, width, cur_op, 0),
            withTap(gemv("Qcur_full", "attn_q", qsa_q_full_rows, width, cur_op, 0, "qsa_q_full", cfg.max_rows), tap("qsa_q_full")),
            withTap(gemv("Kcur", "attn_k", qsa_kv_width, width, cur_op, 0, "qsa_k_raw", cfg.max_rows), tap("qsa_k_raw")),
            withTap(gemv("Vcur", "attn_v", qsa_kv_width, width, cur_op, 0, "qsa_v", cfg.max_rows), tap("qsa_v")),
            each("gate_reshaped", qsa_q_width, tap("qsa_gate"), qsaSplitGate),
            each("Qcur", qsa_n_head, tap("qsa_q"), qsaQNormRope),
            each("Kcur", qsa_n_kv, tap("qsa_k"), qsaKNormRope),
            each("qsa_kv_store", qsa_kv_width, null, qsaKvStore),
            // Sparse GQA attention, output sigmoid gate, output projection.
            each("attn_pregate", qsa_n_head, tap("qsa_pregate"), qsaAttend),
            each("attn_gated", qsa_q_width, tap("qsa_gated"), qsaGateApply),
            quantise("qsa_gated_quant", "qsa_gated", 0, qsa_q_width, qsa_op, 0),
            withTap(gemv("attn_output", "attn_output", width, qsa_q_width, qsa_op, 0, "block_out", cfg.max_rows), tap("block_out")),
        };

        const moe_phases: []const desc.Phase = &.{
            quantise("moe_cur_quant", "cur", 1, width, cur_op, 0),
            floatGemv("ffn_moe_logits", "ffn_gate_inp", dims.n_expert, width, "cur", 1, "moe_logits", tap("moe_logits")),
            each("ffn_moe_topk", 1, tap("moe_topk"), routeTopK),
            moeExpertGemv("ffn_moe_gate", "ffn_gate_exps", dims.d_ff, width, "cur_q", "cur_s", "cur_n", false, "moe_gate"),
            moeExpertGemv("ffn_moe_up", "ffn_up_exps", dims.d_ff, width, "cur_q", "cur_s", "cur_n", false, "moe_up"),
            each("ffn_moe_swiglu", dims.top_k * dims.d_ff, tap("moe_hidden"), moeSwiglu),
            each("moe_h_quant", dims.top_k * dims.d_ff / quant.act.sub_elems, null, quantiseMoeHidden),
            moeExpertGemv("ffn_moe_down", "ffn_down_exps", width, dims.d_ff, "moe_hq", "moe_hs", "moe_hn", true, "moe_down"),
            each("ffn_moe_out", width, tap("moe_out"), moeWeightedSum),
            // Shared expert + sigmoid gate.
            withTap(gemv("ffn_gate", "ffn_gate_shexp", dims.d_ff_shared, width, cur_op, 0, "shexp_gate", cfg.max_rows), tap("shexp_gate")),
            withTap(gemv("ffn_up", "ffn_up_shexp", dims.d_ff_shared, width, cur_op, 0, "shexp_up", cfg.max_rows), tap("shexp_up")),
            each("ffn_swiglu", dims.d_ff_shared, tap("shexp_hidden"), shexpSwiglu),
            quantise("shexp_h_quant", "shexp_hidden", 0, dims.d_ff_shared, shexp_op, 0),
            withTap(gemv("ffn_shexp", "ffn_down_shexp", width, dims.d_ff_shared, shexp_op, 0, "shexp_out", cfg.max_rows), tap("shexp_out")),
            byWarp("shared_expert_gate", 1, tap("shexp_g_logit"), shexpGatePart, shexpGateStore),
            each("ffn_out", width, tap("ffn_out"), combineFfnOut),
        };

        // ---- QSA (Qwen Sparse Attention + k-pool indexer + IMRoPE) ---------

        inline fn applyRope(vec_ptr: anytype, pos: u32) void {
            const pos_f: f32 = @floatFromInt(pos);
            for (0..rope_half) |pair| {
                const trig = mathx.sinCos(pos_f * inv_freqs[pair]);
                const val0 = vec_ptr[pair];
                const val1 = vec_ptr[pair + rope_half];
                vec_ptr[pair] = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                vec_ptr[pair + rope_half] = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
            }
        }

        inline fn qsaKeys(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return b.stateAs(KvElem, "kv") + @as(u64, pos) * 2 * qsa_kv_width;
        }

        inline fn qsaValues(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return b.stateAs(KvElem, "kv") + (@as(u64, pos) * 2 + 1) * qsa_kv_width;
        }

        fn qsaIdxKStore(b: anytype, token: u32, _: u32) void {
            const pos = b.step().pos + token;
            const buf = b.state("idx_k");
            const raw_dst = buf + @as(u64, pos) * idx_dim;
            const src = b.reg("qsa_idx_k_raw", token);
            for (0..idx_dim) |dim| raw_dst[dim] = src[dim];

            if ((pos + 1) % kpool == 0) {
                const blk_idx = pos / kpool;
                const blk_start = blk_idx * kpool;
                const pool_dst = buf + (@as(u64, cfg.max_ctx) + blk_idx) * idx_dim;
                const inv_pool: f32 = 1.0 / @as(f32, @floatFromInt(kpool));
                var sum_sq: f32 = 0;
                for (0..idx_dim) |dim| {
                    var avg: f32 = 0;
                    for (0..kpool) |off| {
                        avg += buf[@as(u64, blk_start + @as(u32, @intCast(off))) * idx_dim + dim];
                    }
                    avg *= inv_pool;
                    pool_dst[dim] = avg;
                    sum_sq = @mulAdd(f32, avg, avg, sum_sq);
                }
                const scale = rmsScale(sum_sq, idx_dim, dims.norm_eps);
                const norm_w = b.tensor("indexer_k_norm");
                for (0..idx_dim) |dim| pool_dst[dim] = pool_dst[dim] * scale * norm_w[dim];
                applyRope(pool_dst, blk_start);
            }
        }

        fn qsaIdxQNormRope(b: anytype, token: u32, head: u32) void {
            const src = b.reg("qsa_idx_q_raw", token) + head * idx_dim;
            const dst = b.reg("qsa_idx_q", token) + head * idx_dim;
            var sum_sq: f32 = 0;
            for (0..idx_dim) |dim| sum_sq = @mulAdd(f32, src[dim], src[dim], sum_sq);
            const scale = rmsScale(sum_sq, idx_dim, dims.norm_eps);
            const norm_w = b.tensor("indexer_q_norm");
            for (0..idx_dim) |dim| dst[dim] = src[dim] * scale * norm_w[dim];
            applyRope(dst, b.step().pos + token);
        }

        fn qsaIdxSelect(b: anytype, token: u32, _: u32) void {
            const pos = b.step().pos + token;
            const n_pools = (pos + 1) / kpool;
            if (n_pools <= max_top_pools) return;

            const buf = b.state("idx_k");
            const pool_base = @as(u64, cfg.max_ctx) * idx_dim;
            const score_base = pool_base + @as(u64, max_pools) * idx_dim;
            const keep_base = score_base + max_pools;
            const q_all = b.reg("qsa_idx_q", token);

            for (0..n_pools) |pool_idx| {
                const pool_key = buf + pool_base + @as(u64, pool_idx) * idx_dim;
                var total: f32 = 0;
                for (0..idx_heads) |head| {
                    const q_head = q_all + head * idx_dim;
                    var dot: f32 = 0;
                    for (0..idx_dim) |dim| dot = @mulAdd(f32, q_head[dim], pool_key[dim], dot);
                    if (dot > 0.0) total += dot;
                }
                buf[score_base + pool_idx] = total * idx_scale;
                buf[keep_base + pool_idx] = 0.0;
            }
            for (0..max_top_pools) |_| {
                var best_p: u32 = 0;
                var best_s: f32 = -std.math.inf(f32);
                for (0..n_pools) |pool_idx| {
                    if (buf[keep_base + pool_idx] != 0.0) continue;
                    const score = buf[score_base + pool_idx];
                    if (score > best_s) {
                        best_s = score;
                        best_p = @intCast(pool_idx);
                    }
                }
                buf[keep_base + best_p] = 1.0;
            }
        }

        fn qsaSplitGate(b: anytype, token: u32, idx: u32) void {
            const head = idx / qsa_head_dim;
            const col = idx % qsa_head_dim;
            const full = b.reg("qsa_q_full", token);
            b.reg("qsa_q", token)[idx] = full[head * (2 * qsa_head_dim) + col];
            b.reg("qsa_gate", token)[idx] = full[head * (2 * qsa_head_dim) + qsa_head_dim + col];
        }

        fn qsaQNormRope(b: anytype, token: u32, head: u32) void {
            const dst = b.reg("qsa_q", token) + head * qsa_head_dim;
            var sum_sq: f32 = 0;
            for (0..qsa_head_dim) |dim| sum_sq = @mulAdd(f32, dst[dim], dst[dim], sum_sq);
            const scale = rmsScale(sum_sq, qsa_head_dim, dims.norm_eps);
            const norm_w = b.tensor("attn_q_norm");
            for (0..qsa_head_dim) |dim| dst[dim] = dst[dim] * scale * norm_w[dim];
            applyRope(dst, b.step().pos + token);
        }

        fn qsaKNormRope(b: anytype, token: u32, head: u32) void {
            const src = b.reg("qsa_k_raw", token) + head * qsa_head_dim;
            const dst = b.reg("qsa_k", token) + head * qsa_head_dim;
            var sum_sq: f32 = 0;
            for (0..qsa_head_dim) |dim| sum_sq = @mulAdd(f32, src[dim], src[dim], sum_sq);
            const scale = rmsScale(sum_sq, qsa_head_dim, dims.norm_eps);
            const norm_w = b.tensor("attn_k_norm");
            for (0..qsa_head_dim) |dim| dst[dim] = src[dim] * scale * norm_w[dim];
            applyRope(dst, b.step().pos + token);
        }

        fn qsaKvStore(b: anytype, token: u32, idx: u32) void {
            const pos = b.step().pos + token;
            qsaKeys(b, pos)[idx] = @floatCast(b.reg("qsa_k", token)[idx]);
            qsaValues(b, pos)[idx] = @floatCast(b.reg("qsa_v", token)[idx]);
        }

        fn qsaAttend(b: anytype, token: u32, head: u32) void {
            const pos = b.step().pos + token;
            const n_vis = pos + 1;
            const n_pools = n_vis / kpool;
            const sparse = n_pools > max_top_pools;
            const keep_base = @as(u64, cfg.max_ctx) * idx_dim + @as(u64, max_pools) * idx_dim + max_pools;
            const idx_buf = b.state("idx_k");

            const kv_head = head / qsa_gqa;
            const q_vec = b.reg("qsa_q", token) + head * qsa_head_dim;
            const out = b.reg("qsa_pregate", token) + head * qsa_head_dim;
            for (0..qsa_head_dim) |dim| out[dim] = 0;

            var max_score: f32 = -std.math.inf(f32);
            for (0..n_vis) |cell_usize| {
                const cell: u32 = @intCast(cell_usize);
                if (sparse and cell < n_pools * kpool and idx_buf[keep_base + cell / kpool] == 0.0) continue;
                const k_vec = qsaKeys(b, cell) + kv_head * qsa_head_dim;
                var dot: f32 = 0;
                for (0..qsa_head_dim) |dim| dot = @mulAdd(f32, q_vec[dim], @as(f32, k_vec[dim]), dot);
                max_score = @max(max_score, dot * qsa_kq_scale);
            }

            var denom: f32 = 0;
            for (0..n_vis) |cell_usize| {
                const cell: u32 = @intCast(cell_usize);
                if (sparse and cell < n_pools * kpool and idx_buf[keep_base + cell / kpool] == 0.0) continue;
                const k_vec = qsaKeys(b, cell) + kv_head * qsa_head_dim;
                var dot: f32 = 0;
                for (0..qsa_head_dim) |dim| dot = @mulAdd(f32, q_vec[dim], @as(f32, k_vec[dim]), dot);
                const weight = mathx.exp(dot * qsa_kq_scale - max_score);
                denom += weight;
                const v_vec = qsaValues(b, cell) + kv_head * qsa_head_dim;
                for (0..qsa_head_dim) |dim| out[dim] = @mulAdd(f32, weight, @as(f32, v_vec[dim]), out[dim]);
            }

            const inv_denom = 1.0 / denom;
            for (0..qsa_head_dim) |dim| out[dim] *= inv_denom;
        }

        fn qsaGateApply(b: anytype, token: u32, idx: u32) void {
            b.reg("qsa_gated", token)[idx] = b.reg("qsa_pregate", token)[idx] * mathx.sigmoid(b.reg("qsa_gate", token)[idx]);
        }

        // ---- PLE / Engram (`blk.1`) ----------------------------------------

        fn pleKSq(b: anytype, token: u32, stream: u32, member: u32) f32 {
            return squaresPart(b.reg("ple_k", token) + stream * width, width, member);
        }

        fn pleKScale(b: anytype, token: u32, stream: u32, total: f32) void {
            b.reg("ple_k_scale", token)[stream] = rmsScale(total, width, dims.norm_eps);
        }

        fn pleQSq(b: anytype, token: u32, stream: u32, member: u32) f32 {
            return squaresPart(b.reg("res_hc", token) + stream * width, width, member);
        }

        fn pleQScale(b: anytype, token: u32, stream: u32, total: f32) void {
            b.reg("ple_q_scale", token)[stream] = rmsScale(total, width, dims.norm_eps);
        }

        fn pleNormKq(b: anytype, token: u32, idx: u32) void {
            const stream = idx / width;
            b.reg("ple_kn", token)[idx] = b.reg("ple_k", token)[idx] * b.reg("ple_k_scale", token)[stream] * b.tensor("ple_norm_key")[idx];
            b.reg("ple_qn", token)[idx] = b.reg("res_hc", token)[idx] * b.reg("ple_q_scale", token)[stream] * b.tensor("ple_norm_query")[idx];
        }

        fn pleDotPart(b: anytype, token: u32, stream: u32, member: u32) f32 {
            return floatRowPart(b.reg("ple_kn", token) + stream * width, b.reg("ple_qn", token) + stream * width, width, member);
        }

        fn pleGateStore(b: anytype, token: u32, stream: u32, total: f32) void {
            const scaled = total * inv_sqrt_width;
            const mag = @sqrt(@max(@abs(scaled), 1e-6));
            const sgn: f32 = if (scaled > 0.0) 1.0 else if (scaled < 0.0) -1.0 else 0.0;
            b.reg("ple_gate", token)[stream] = mathx.sigmoid(sgn * mag);
        }

        fn pleGatedValue(b: anytype, token: u32, idx: u32) void {
            const stream = idx / width;
            const col = idx % width;
            b.reg("ple_gated", token)[idx] = b.reg("ple_v", token)[col] * b.reg("ple_gate", token)[stream];
        }

        fn pleCSq(b: anytype, token: u32, stream: u32, member: u32) f32 {
            return squaresPart(b.reg("ple_gated", token) + stream * width, width, member);
        }

        fn pleCScale(b: anytype, token: u32, stream: u32, total: f32) void {
            b.reg("ple_c_scale", token)[stream] = rmsScale(total, width, dims.norm_eps);
        }

        fn pleNormConv(b: anytype, token: u32, idx: u32) void {
            const stream = idx / width;
            b.reg("ple_cn", token)[idx] = b.reg("ple_gated", token)[idx] * b.reg("ple_c_scale", token)[stream] * b.tensor("ple_norm_conv")[idx];
        }

        fn pleConvSilu(b: anytype, token: u32, ch: u32) void {
            const pos = b.step().pos + token;
            const ring = b.state("ple_conv") + @as(u64, ch) * ple_cells;
            const weights = view(f16, b.tensor("ple_conv1d")) + @as(u64, ch) * dims.ple_conv_kernel;
            const cur_val = b.reg("ple_cn", token)[ch];
            var acc: f32 = 0;
            inline for (0..dims.ple_conv_kernel - 1) |tap_idx| {
                const lag: u32 = @intCast((dims.ple_conv_kernel - 1 - tap_idx) * dims.ple_ngram_size);
                const past: f32 = if (pos >= lag) ring[(pos - lag) % ple_cells] else 0;
                acc = @mulAdd(f32, past, @as(f32, weights[tap_idx]), acc);
            }
            acc = @mulAdd(f32, cur_val, @as(f32, weights[dims.ple_conv_kernel - 1]), acc);
            ring[pos % ple_cells] = cur_val;
            b.reg("ple_conv_out", token)[ch] = acc * mathx.sigmoid(acc);
        }

        fn pleAdd(b: anytype, token: u32, idx: u32) void {
            b.reg("res_hc", token)[idx] = b.reg("res_hc", token)[idx] + b.reg("ple_gated", token)[idx] + b.reg("ple_conv_out", token)[idx];
        }

        // ---- Gated DeltaNet ------------------------------------------------

        fn deltaBetaGate(b: anytype, token: u32, head: u32) void {
            const beta_alpha = b.reg("gdn_ba", token);
            b.reg("gdn_beta", token)[head] = mathx.sigmoid(beta_alpha[head]);
            const alpha_biased = beta_alpha[n_v_heads + head] + b.tensor("ssm_dt_bias")[head];
            // Softplus: log(1 + exp(x)), numerically stable for large x.
            const softplus = if (alpha_biased > 20.0) alpha_biased else mathx.log(1.0 + mathx.exp(alpha_biased));
            b.reg("gdn_gate", token)[head] = softplus * b.tensor("ssm_a")[head];
        }

        fn deltaConv(b: anytype, token: u32, ch: u32) void {
            const pos = b.step().pos + token;
            const ring = b.state("ssm_conv") + @as(u64, ch) * conv_cells;
            const weights = b.tensor("ssm_conv1d") + @as(u64, ch) * dims.ssm_conv_kernel;
            const cur_val = b.reg("gdn_qkvz", token)[ch];
            var acc: f32 = 0;
            // Taps 0..conv_lags-1 read oldest to most recent past position.
            inline for (0..conv_lags) |tap_idx| {
                const lag: u32 = conv_lags - @as(u32, @intCast(tap_idx));
                const past: f32 = if (pos >= lag) ring[(pos - lag) % conv_cells] else 0;
                acc = @mulAdd(f32, past, weights[tap_idx], acc);
            }
            acc = @mulAdd(f32, cur_val, weights[conv_lags], acc);
            ring[pos % conv_cells] = cur_val;
            b.reg("gdn_conv_raw", token)[ch] = acc;
        }

        fn deltaConvSilu(b: anytype, token: u32, ch: u32) void {
            const x = b.reg("gdn_conv_raw", token)[ch];
            b.reg("gdn_conv_silu", token)[ch] = x * mathx.sigmoid(x);
        }

        fn deltaQkSq(b: anytype, token: u32, head: u32, member: u32) f32 {
            return squaresPart(b.reg("gdn_conv_silu", token) + head * head_dim, head_dim, member);
        }

        fn deltaQkScale(b: anytype, token: u32, head: u32, total: f32) void {
            // `build_gdn_l2_norm`: rms_norm(x, eps / n) / sqrt(n) == x / sqrt(sum(x^2) + eps).
            b.reg("gdn_qk_scale", token)[head] = 1.0 / @sqrt(total + dims.norm_eps);
        }

        fn deltaQkApply(b: anytype, token: u32, idx: u32) void {
            const head = idx / head_dim;
            const val = b.reg("gdn_conv_silu", token)[idx] * b.reg("gdn_qk_scale", token)[head];
            if (idx < qk_width) {
                b.reg("gdn_q", token)[idx] = val;
            } else {
                b.reg("gdn_k", token)[idx - qk_width] = val;
            }
        }

        /// One independent `(v_head, row_j)` update of Gated DeltaNet state `M[h][j][0..128]`.
        fn deltaRecurrence(b: anytype, token: u32, item: u32) void {
            const head = item / head_dim;
            const row = item % head_dim;
            // llama.cpp `ggml-cpu/ops.cpp:11378`: iq1 = iv1 % neq1, ik1 = iv1 % nek1.
            const qk_head = head % n_k_heads;
            const q_vec = b.reg("gdn_q", token) + qk_head * head_dim;
            const k_vec = b.reg("gdn_k", token) + qk_head * head_dim;
            const v_val = b.reg("gdn_conv_silu", token)[2 * qk_width + item];
            const decay = mathx.exp(b.reg("gdn_gate", token)[head]);
            const beta = b.reg("gdn_beta", token)[head];

            const state_row = b.state("ssm_state") + (@as(u64, head) * head_dim + row) * head_dim;
            // 1. Decay state row and dot with k.
            var dot_sk: f32 = 0;
            for (0..head_dim) |i| {
                const decayed = state_row[i] * decay;
                state_row[i] = decayed;
                dot_sk = @mulAdd(f32, decayed, k_vec[i], dot_sk);
            }
            // 2. Delta update and dot with q.
            const delta_j = (v_val - dot_sk) * beta;
            var dot_sq: f32 = 0;
            for (0..head_dim) |i| {
                const updated = @mulAdd(f32, k_vec[i], delta_j, state_row[i]);
                state_row[i] = updated;
                dot_sq = @mulAdd(f32, updated, q_vec[i], dot_sq);
            }
            b.reg("gdn_attn_out", token)[item] = dot_sq * gdn_scale;
        }

        fn deltaOutSq(b: anytype, token: u32, head: u32, member: u32) f32 {
            return squaresPart(b.reg("gdn_attn_out", token) + head * head_dim, head_dim, member);
        }

        fn deltaOutScale(b: anytype, token: u32, head: u32, total: f32) void {
            b.reg("gdn_out_scale", token)[head] = rmsScale(total, head_dim, dims.norm_eps);
        }

        fn deltaOutNormGated(b: anytype, token: u32, idx: u32) void {
            const head = idx / head_dim;
            const col = idx % head_dim;
            const normed = b.reg("gdn_attn_out", token)[idx] * b.reg("gdn_out_scale", token)[head] * b.tensor("ssm_norm")[col];
            // qwen4exp: sigmoid output gate (not SiLU).
            const z = b.reg("gdn_qkvz", token)[conv_ch + idx];
            b.reg("gdn_final", token)[idx] = normed * mathx.sigmoid(z);
        }

        // ---- Sparse MoE (256 experts top-8 Softmax + gated shared expert) --

        fn routeTopK(b: anytype, token: u32, _: u32) void {
            const logits = b.reg("moe_logits", token);
            const probs = b.reg("moe_probs", token);
            var top: f32 = logits[0];
            for (1..dims.n_expert) |e| top = @max(top, logits[e]);
            var sum_exp: f32 = 0;
            for (0..dims.n_expert) |exp_idx| {
                const exp_val = mathx.exp(logits[exp_idx] - top);
                probs[exp_idx] = exp_val;
                sum_exp += exp_val;
            }
            const inv_sum = 1.0 / sum_exp;
            for (0..dims.n_expert) |exp_idx| probs[exp_idx] *= inv_sum;

            // Select top_k distinct experts in descending probability order.
            var picked: [dims.top_k]u32 = undefined;
            var picked_w: [dims.top_k]f32 = undefined;
            var w_sum: f32 = 0;
            for (0..dims.top_k) |k_idx| {
                var best_e: u32 = 0;
                var best_p: f32 = -std.math.inf(f32);
                for (0..dims.n_expert) |e_usize| {
                    const exp_id: u32 = @intCast(e_usize);
                    var already = false;
                    for (0..k_idx) |prev| {
                        if (picked[prev] == exp_id) {
                            already = true;
                            break;
                        }
                    }
                    if (!already and probs[exp_id] > best_p) {
                        best_p = probs[exp_id];
                        best_e = exp_id;
                    }
                }
                picked[k_idx] = best_e;
                picked_w[k_idx] = best_p;
                w_sum += best_p;
            }
            const norm = 1.0 / @max(w_sum, 6.103515625e-5);
            const topk = b.regInts("moe_topk", token);
            const weights = b.reg("moe_weights", token);
            for (0..dims.top_k) |k_idx| {
                topk[k_idx] = picked[k_idx];
                weights[k_idx] = picked_w[k_idx] * norm;
            }
        }

        fn moeExpertGemv(
            comptime name: []const u8,
            comptime field: []const u8,
            comptime out_rows: u32,
            comptime in_elems: u32,
            comptime q_reg: []const u8,
            comptime s_reg: []const u8,
            comptime n_reg: []const u8,
            comptime per_pick_operand: bool,
            comptime out_reg: []const u8,
        ) desc.Phase {
            const subs = in_elems / quant.act.sub_elems;
            const total_per_tok = dims.top_k * out_rows;
            const impl = struct {
                fn part(b: anytype, token: u32, idx: u32, member: u32) f32 {
                    const pick = idx / out_rows;
                    const row = idx % out_rows;
                    const expert = b.regInts("moe_topk", token)[pick];
                    const fmt = comptime @TypeOf(b).format(field);
                    const row_bytes = comptime fmt.deviceBytes(in_elems, 1);
                    const weights = b.tensor(field) + (@as(u64, expert) * out_rows + row) * row_bytes;
                    const base = if (per_pick_operand) pick * subs else 0;
                    return quant.rows.formatRowPart(
                        fmt,
                        weights,
                        in_elems,
                        b.regInts(q_reg, token) + base * quant.act.words,
                        b.reg(s_reg, token) + base,
                        b.regAs(i32, n_reg, token) + base,
                        member,
                    );
                }
                fn store(b: anytype, token: u32, idx: u32, total: f32) void {
                    b.reg(out_reg, token)[idx] = total;
                }
            };
            return byWarp(name, total_per_tok, tap(out_reg), impl.part, impl.store);
        }

        fn moeSwiglu(b: anytype, token: u32, idx: u32) void {
            const gate_val = b.reg("moe_gate", token)[idx];
            const up_val = b.reg("moe_up", token)[idx];
            b.reg("moe_hidden", token)[idx] = (gate_val * mathx.sigmoid(gate_val)) * up_val;
        }

        fn quantiseMoeHidden(b: anytype, token: u32, idx: u32) void {
            quant.act.quantizeSub(
                quant.rows.act_order,
                b.reg("moe_hidden", token) + idx * quant.act.sub_elems,
                b.regInts("moe_hq", token) + idx * quant.act.words,
                &b.reg("moe_hs", token)[idx],
                &b.regAs(i32, "moe_hn", token)[idx],
            );
        }

        fn moeWeightedSum(b: anytype, token: u32, col: u32) void {
            const down = b.reg("moe_down", token);
            const weights = b.reg("moe_weights", token);
            var sum: f32 = 0;
            for (0..dims.top_k) |pick| {
                sum = @mulAdd(f32, down[pick * width + col], weights[pick], sum);
            }
            b.reg("moe_out", token)[col] = sum;
        }

        fn shexpSwiglu(b: anytype, token: u32, idx: u32) void {
            const gate_val = b.reg("shexp_gate", token)[idx];
            const up_val = b.reg("shexp_up", token)[idx];
            b.reg("shexp_hidden", token)[idx] = (gate_val * mathx.sigmoid(gate_val)) * up_val;
        }

        fn shexpGatePart(b: anytype, token: u32, _: u32, member: u32) f32 {
            return floatRowPart(b.tensor("ffn_gate_inp_shexp"), b.regEntry("cur", token, 1), width, member);
        }

        fn shexpGateStore(b: anytype, token: u32, _: u32, total: f32) void {
            b.reg("shexp_g_logit", token)[0] = total;
        }

        fn combineFfnOut(b: anytype, token: u32, col: u32) void {
            const gate = mathx.sigmoid(b.reg("shexp_g_logit", token)[0]);
            b.reg("ffn_out", token)[col] = b.reg("moe_out", token)[col] + b.reg("shexp_out", token)[col] * gate;
        }
    };
}

/// Level-0 operations of the output head (`output_hc_*` + `output.weight`).
pub fn HeadOps(comptime dims: family.Dims, comptime max_rows: u32) type {
    const cur_op: Operand = .{ .words = "cur_q", .scales = "cur_s", .sums = "cur_n" };
    return struct {
        /// Level-0 phases of `Head`.
        pub const list: []const desc.Phase =
            hcMix(dims, 0, "output_hc_norm", "output_hc_down", "output_hc_up", false, "result_norm", 0, "result_norm", max_rows) ++
            &[_]desc.Phase{
                quantise("head_quant", "result_norm", 0, dims.d_model, cur_op, 0),
                gemv("result_output", "output", dims.vocab, dims.d_model, cur_op, 0, "logits", max_rows),
            };
    };
}
