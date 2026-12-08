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
        .{ .name = "qsa_sel_cells", .width = dims.indexer_top_k + dims.compress_ratio - 1 },
        .{ .name = "qsa_scores", .width = dims.n_head * (dims.indexer_top_k + dims.compress_ratio - 1) },
        .{ .name = "qsa_bmax", .width = dims.n_head * ((dims.indexer_top_k + dims.compress_ratio - 1 + 63) / 64) },
        .{ .name = "qsa_stat", .width = 2 * dims.n_head },
        .{ .name = "qsa_weights", .width = dims.n_head * (dims.indexer_top_k + dims.compress_ratio - 1) },
        .{ .name = "qsa_v_part", .width = 8 * dims.n_head * dims.head_dim },
        .{ .name = "qsa_pregate", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_gated", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_gated_q", .width = dims.n_head * dims.head_dim / sub * words },
        .{ .name = "qsa_gated_s", .width = dims.n_head * dims.head_dim / sub },
        .{ .name = "qsa_gated_n", .width = dims.n_head * dims.head_dim / sub },
        .{ .name = "block_out_part", .width = 2 * width },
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
            const fmt = comptime @TypeOf(b).format("table");
            switch (comptime fmt) {
                .q5_k => {
                    const row_bytes = comptime fmt.deviceBytes(width, 1);
                    const row = b.tensor("table") + row_idx * row_bytes;
                    b.reg("embd", token)[idx] = quant.k_quants.elemQ5(row, idx);
                },
                .q8_0 => {
                    const row_bytes = comptime quant.DeviceLayout.q8_0_rows.rowBytes(width);
                    const row = b.tensor("table") + row_idx * row_bytes;
                    const weight: f32 = @floatFromInt(view(i8, row)[idx]);
                    b.reg("embd", token)[idx] = weight * @as(f32, view(f16, row + width)[idx / 32]);
                },
                else => @compileError("no Qwen4 embedding lookup for format " ++ @tagName(fmt)),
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
    comptime isolate_gate: bool,
) []const desc.Phase {
    const width = dims.d_model;
    const hc_mult = dims.hc_mult;
    const hc_dim = dims.hcDim();
    const low_rank = dims.hc_low_rank;
    const down_rows = if (with_inject) low_rank + hc_mult else low_rank;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc_mult));
    const gate_entry: u32 = if (isolate_gate) slot_entry else 0;

    const xn_op: Operand = .{ .words = "hc_xnq", .scales = "hc_xns", .sums = "hc_xnn" };
    const lo_op: Operand = .{ .words = "hc_loq", .scales = "hc_los", .sums = "hc_lon" };

    const hc_down_splits = 4;
    const hc_down_slice = hc_dim / hc_down_splits;
    comptime std.debug.assert(hc_dim % hc_down_splits == 0);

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
            const parts = b.reg("hc_lo_inject_part", token);
            const sum = (parts[idx] + parts[down_rows + idx]) + (parts[2 * down_rows + idx] + parts[3 * down_rows + idx]);
            const scaled = sum * inv_hc;
            b.reg("hc_lo", token)[idx] = scaled * mathx.sigmoid(scaled);
        }
        fn splitInject(b: anytype, token: u32, stream: u32) void {
            const parts = b.reg("hc_lo_inject_part", token);
            const idx = low_rank + stream;
            const sum = (parts[idx] + parts[down_rows + idx]) + (parts[2 * down_rows + idx] + parts[3 * down_rows + idx]);
            b.regEntry("hc_inject", token, slot_entry)[stream] = sum * inv_hc;
        }
        fn copyGate(b: anytype, token: u32, idx: u32) void {
            b.regEntry("hc_gate", token, slot_entry)[idx] = b.reg("hc_gate_tmp", token)[idx];
        }
        fn combineMixed(b: anytype, token: u32, idx: u32) void {
            const normed = b.regEntry("hc_xn", token, slot_entry);
            const gate = b.regEntry("hc_gate", token, gate_entry);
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
    const gate_phases: []const desc.Phase = if (gate_entry == 0)
        &.{withTap(gemv("hc_gate", up_field, hc_dim, low_rank, lo_op, 0, "hc_gate", max_rows), prim.tapOf("hc_gate", 0))}
    else
        &.{
            gemv("hc_gate_raw", up_field, hc_dim, low_rank, lo_op, 0, "hc_gate_tmp", max_rows),
            each("hc_gate", hc_dim, prim.tapOf("hc_gate", slot_entry), impl.copyGate),
        };

    // Split-K = 4 over the 8192-wide `hc_xn` input: 4 * 260 = 1040 warps
    // (130 CTAs x 8 warps across all 82 SMs, 5 KiB SMEM per CTA, 4 sub-blocks/lane).
    const hc_down_phase: desc.Phase = blk: {
        const slice_subs = hc_down_slice / quant.act.sub_elems;
        const per_cta = 4;
        comptime std.debug.assert(down_rows % per_cta == 0);
        const total_per_tok = hc_down_splits * down_rows;
        const down_impl = struct {
            fn items(rows: u32) u32 {
                return rows * total_per_tok;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const token = first / total_per_tok;
                const local = first % total_per_tok;
                const split = local / down_rows;
                const sub_off = split * slice_subs;
                prim.stageOperand(
                    x,
                    b.regInts(xn_op.words, token) + sub_off * quant.act.words,
                    b.reg(xn_op.scales, token) + sub_off,
                    b.regAs(i32, xn_op.sums, token) + sub_off,
                    slice_subs,
                );
            }
            fn part(x: anytype, b: anytype, item: u32, member: u32) f32 {
                const local = item % total_per_tok;
                const split = local / down_rows;
                const row = local % down_rows;
                const fmt = comptime @TypeOf(b).format(down_field);
                comptime std.debug.assert(fmt == .q8_0);
                // `q8_0_rows`: `hc_dim` i8 weights followed by `hc_dim / 32` f16 scales.
                const row_ptr = b.tensor(down_field) + @as(u64, row) * comptime fmt.deviceBytes(hc_dim, 1);
                const w_ptr = row_ptr + @as(u64, split) * hc_down_slice;
                const s_ptr = row_ptr + hc_dim + @as(u64, split) * (hc_down_slice / 32) * 2;
                const sub_blocks = slice_subs;
                const first_sub = member * sub_blocks / quant.rows.row_lanes;
                const most = comptime sub_blocks / quant.rows.row_lanes;
                var weights: [most][4]u32 = undefined;
                var weight_scales: [most]f32 = undefined;
                const space = comptime @typeInfo(@TypeOf(w_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const Wide = *align(16) addrspace(space) const @Vector(4, u32);
                const scales_f16: [*]align(2) addrspace(space) const f16 = @ptrCast(@alignCast(s_ptr));
                inline for (0..most) |turn| {
                    const sub = first_sub + turn;
                    weights[turn] = @as(Wide, @ptrCast(@alignCast(w_ptr + @as(usize, sub) * quant.act.sub_elems))).*;
                    weight_scales[turn] = scales_f16[sub / 2];
                }
                const sq = x.staged(u32, 0);
                const ss = x.staged(f32, slice_subs * quant.act.words * 4);
                var acc: f32 = 0;
                inline for (0..most) |turn| {
                    const sub = first_sub + turn;
                    acc = @mulAdd(f32, @floatFromInt(quant.act.subSum(weights[turn], sq + sub * quant.act.words)), weight_scales[turn] * ss[sub], acc);
                }
                return acc;
            }
            fn store(_: anytype, b: anytype, item: u32, total: f32) void {
                b.reg("hc_lo_inject_part", item / total_per_tok)[item % total_per_tok] = total;
            }
        };
        break :blk .{
            .name = "hc_down",
            .lanes = quant.float.row_lanes * per_cta,
            .width = quant.float.row_lanes,
            .items = down_impl.items,
            .part = down_impl.part,
            .store = down_impl.store,
            .scratch_bytes = prim.stagedBytes(slice_subs),
            .prepare = down_impl.prepare,
            .own_grid = true,
        };
    };

    return &[_]desc.Phase{
        byWarp("hc_norm_sq", hc_mult, null, impl.normSq, impl.normScaleStore),
        each("hc_norm", hc_dim, prim.tapOf("hc_xn", slot_entry), impl.normApply),
        quantise("hc_xn_quant", "hc_xn", slot_entry, hc_dim, xn_op, 0),
        hc_down_phase,
        each("hc_lo_silu", low_rank, null, impl.siluLo),
        quantise("hc_lo_quant", "hc_lo", 0, low_rank, lo_op, 0),
    } ++ gate_phases ++ &[_]desc.Phase{
        each(out_tap, width, prim.tapOf(out_reg, out_entry), impl.combineMixed),
    } ++ inject_phase;
}

/// Fused Hyper-Connection pre-mix for `phases` (level 1):
/// - `hc_norm_quant`: normalizes `res_hc` and quantises directly from registers.
/// - `hc_down`: 2-warp/CTA staged GEMV (130 CTAs saturate all 82 SMs).
/// - `hc_lo_silu_quant`: scales, applies SiLU, quantises directly from registers,
///   and writes `hc_inject` in one 16-thread stage.
/// - `hc_gate_mix`: 2048-warp `sums = 4` GEMV over `up_field` that computes all
///   4 streams for each column and writes the sigmoid-gated mean directly into
///   `out_reg`, eliminating the `hc_gate[8192]` round-trip and `hc_mixed` stage.
/// Bit-for-bit identical to `hcMix` on `out_reg` and `hc_inject`.
fn hcMixFused(
    comptime dims: family.Dims,
    comptime slot_entry: u32,
    comptime norm_field: []const u8,
    comptime down_field: []const u8,
    comptime up_field: []const u8,
    comptime with_inject: bool,
    comptime out_reg: []const u8,
    comptime out_entry: u32,
    comptime out_tap: []const u8,
    comptime _: u32,
) []const desc.Phase {
    const width = dims.d_model;
    const hc_mult = dims.hc_mult;
    const hc_dim = dims.hcDim();
    const low_rank = dims.hc_low_rank;
    const down_rows = if (with_inject) low_rank + hc_mult else low_rank;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc_mult));
    const sub_elems = quant.act.sub_elems;
    const lo_subs = low_rank / sub_elems;

    const hc_down_splits = 4;
    const hc_down_slice = hc_dim / hc_down_splits;
    const slice_subs = hc_down_slice / sub_elems;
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
        fn siluAndInject(b: anytype, token: u32, idx: u32) void {
            const parts = b.reg("hc_lo_inject_part", token);
            const sum = (parts[idx] + parts[down_rows + idx]) + (parts[2 * down_rows + idx] + parts[3 * down_rows + idx]);
            const scaled = sum * inv_hc;
            if (idx < low_rank) {
                b.reg("hc_lo", token)[idx] = scaled * mathx.sigmoid(scaled);
            } else {
                b.regEntry("hc_inject", token, slot_entry)[idx - low_rank] = scaled;
            }
        }
    };

    const hc_down_phase: desc.Phase = blk: {
        const per_cta = 4;
        comptime std.debug.assert(down_rows % per_cta == 0);
        const total_per_tok = hc_down_splits * down_rows;
        const down_impl = struct {
            fn items(rows: u32) u32 {
                return rows * total_per_tok;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const token = first / total_per_tok;
                const local = first % total_per_tok;
                const split = local / down_rows;
                const sub_off = split * slice_subs;
                prim.stageOperand(
                    x,
                    b.regInts(xn_op.words, token) + sub_off * quant.act.words,
                    b.reg(xn_op.scales, token) + sub_off,
                    b.regAs(i32, xn_op.sums, token) + sub_off,
                    slice_subs,
                );
            }
            fn part(x: anytype, b: anytype, item: u32, member: u32) f32 {
                const local = item % total_per_tok;
                const split = local / down_rows;
                const row = local % down_rows;
                const fmt = comptime @TypeOf(b).format(down_field);
                comptime std.debug.assert(fmt == .q8_0);
                const row_ptr = b.tensor(down_field) + @as(u64, row) * comptime fmt.deviceBytes(hc_dim, 1);
                const w_ptr = row_ptr + @as(u64, split) * hc_down_slice;
                const s_ptr = row_ptr + hc_dim + @as(u64, split) * (hc_down_slice / 32) * 2;
                const first_sub = member * slice_subs / quant.rows.row_lanes;
                const most = comptime slice_subs / quant.rows.row_lanes;
                var weights: [most][4]u32 = undefined;
                var weight_scales: [most]f32 = undefined;
                const space = comptime @typeInfo(@TypeOf(w_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const Wide = *align(16) addrspace(space) const @Vector(4, u32);
                const scales_f16: [*]align(2) addrspace(space) const f16 = @ptrCast(@alignCast(s_ptr));
                inline for (0..most) |turn| {
                    const sub = first_sub + turn;
                    weights[turn] = @as(Wide, @ptrCast(@alignCast(w_ptr + @as(usize, sub) * quant.act.sub_elems))).*;
                    weight_scales[turn] = scales_f16[sub / 2];
                }
                const sq = x.staged(u32, 0);
                const ss = x.staged(f32, slice_subs * quant.act.words * 4);
                var acc: f32 = 0;
                inline for (0..most) |turn| {
                    const sub = first_sub + turn;
                    acc = @mulAdd(f32, @floatFromInt(quant.act.subSum(weights[turn], sq + sub * quant.act.words)), weight_scales[turn] * ss[sub], acc);
                }
                return acc;
            }
            fn store(_: anytype, b: anytype, item: u32, total: f32) void {
                b.reg("hc_lo_inject_part", item / total_per_tok)[item % total_per_tok] = total;
            }
        };
        break :blk .{
            .name = "hc_down",
            .lanes = quant.float.row_lanes * per_cta,
            .width = quant.float.row_lanes,
            .items = down_impl.items,
            .part = down_impl.part,
            .store = down_impl.store,
            .scratch_bytes = prim.stagedBytes(slice_subs),
            .prepare = down_impl.prepare,
            .own_grid = true,
        };
    };

    const hc_gate_mix_phase: desc.Phase = blk: {
        comptime std.debug.assert(hc_mult == 4 and lo_subs == 16);
        // 16 lanes per column (1 sub-block per lane, zero idle lanes), 8 columns
        // per CTA -> 128 threads/CTA x 256 CTAs across all 82 SMs.
        const col_width = 16;
        const per_cta = 8;
        comptime std.debug.assert(width % per_cta == 0);
        const mix_impl = struct {
            fn items(rows: u32) u32 {
                return rows * width;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const token = first / width;
                prim.stageOperand(x, b.regInts(lo_op.words, token), b.reg(lo_op.scales, token), b.regAs(i32, lo_op.sums, token), lo_subs);
            }
            fn parts(x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
                const col = item % width;
                const fmt = comptime @TypeOf(b).format(up_field);
                const row_bytes = comptime fmt.deviceBytes(low_rank, 1);
                const base = b.tensor(up_field);
                const sq = x.staged(u32, 0);
                const ss = x.staged(f32, lo_subs * quant.act.words * 4);
                if (comptime fmt == .q6_k) {
                    var raws: [hc_mult]quant.q6_k.SubQ6 = undefined;
                    inline for (0..hc_mult) |stream| {
                        const row = stream * width + col;
                        raws[stream] = quant.q6_k.loadSubQ6(base + @as(u64, row) * row_bytes, member);
                    }
                    var out: @Vector(4, f32) = undefined;
                    inline for (0..hc_mult) |stream| {
                        const decoded = quant.q6_k.unpackSubQ6(raws[stream], member);
                        out[stream] = @as(f32, @floatFromInt(quant.act.subSum(decoded.weights, sq + member * quant.act.words))) * (decoded.scale * ss[member]);
                    }
                    return out;
                }
                if (comptime fmt == .q8_0) {
                    const space = comptime @typeInfo(@TypeOf(base)).pointer.attrs.@"addrspace" orelse .generic;
                    const Wide = *align(16) addrspace(space) const @Vector(4, u32);
                    var weights: [hc_mult][4]u32 = undefined;
                    var scales: [hc_mult]f32 = undefined;
                    inline for (0..hc_mult) |stream| {
                        const row_ptr = base + @as(u64, stream * width + col) * row_bytes;
                        weights[stream] = @as(Wide, @ptrCast(@alignCast(row_ptr + @as(usize, member) * quant.act.sub_elems))).*;
                        scales[stream] = @as([*]align(2) addrspace(space) const f16, @ptrCast(@alignCast(row_ptr + low_rank)))[member / 2];
                    }
                    var out: @Vector(4, f32) = undefined;
                    inline for (0..hc_mult) |stream| {
                        out[stream] = @as(f32, @floatFromInt(quant.act.subSum(weights[stream], sq + member * quant.act.words))) * (scales[stream] * ss[member]);
                    }
                    return out;
                }
                @compileError("hcMixFused expects Q6_K or Q8_0 up_field, got " ++ @tagName(fmt));
            }
            fn stores(_: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
                const token = item / width;
                const col = item % width;
                const normed = b.regEntry("hc_xn", token, slot_entry);
                var sum: f32 = 0;
                inline for (0..hc_mult) |stream| {
                    sum += normed[stream * width + col] * mathx.sigmoid(totals[stream]);
                }
                b.regEntry(out_reg, token, out_entry)[col] = sum * inv_hc;
            }
        };
        break :blk .{
            .name = out_tap,
            .lanes = col_width * per_cta,
            .width = col_width,
            .items = mix_impl.items,
            .sums = hc_mult,
            .parts = mix_impl.parts,
            .stores = mix_impl.stores,
            .scratch_bytes = prim.stagedBytes(lo_subs),
            .prepare = mix_impl.prepare,
            .own_grid = true,
        };
    };

    return &[_]desc.Phase{
        byWarp("hc_norm_sq", hc_mult, null, impl.normSq, impl.normScaleStore),
        each("hc_norm", hc_dim, null, impl.normApply),
        quantise("hc_xn_quant", "hc_xn", slot_entry, hc_dim, xn_op, 0),
        hc_down_phase,
        each("hc_lo_silu_inject", down_rows, null, impl.siluAndInject),
        quantise("hc_lo_quant", "hc_lo", 0, low_rank, lo_op, 0),
        hc_gate_mix_phase,
    };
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

/// Hyper-Connection post-combine reading a Split-K=2 `block_out_part` directly.
fn hcCombineSplit(comptime dims: family.Dims, comptime slot_entry: u32, comptime tap_name: []const u8) desc.Phase {
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    const impl = struct {
        fn body(b: anytype, token: u32, idx: u32) void {
            const stream = idx / width;
            const col = idx % width;
            const parts = b.reg("block_out_part", token);
            const block_val = parts[col] + parts[width + col];
            const weight = 2.0 * mathx.sigmoid(b.regEntry("hc_inject", token, slot_entry)[stream]);
            b.reg("res_hc", token)[idx] = b.reg("res_hc", token)[idx] + block_val * weight;
        }
    };
    return each(tap_name, hc_dim, null, impl.body);
}

/// Split-K = 2 staged Q8_0 GEMV for 4096-wide attention output projections
/// (`ssm_out` and `attn_output`): 4096 warps (256 CTAs x 16 warps, 5 KiB SMEM,
/// 4 sub-blocks/lane) writing two partial halves into `block_out_part`.
fn splitK2Q8Gemv(comptime name: []const u8, comptime field: []const u8, comptime out_rows: u32, comptime in_elems: u32, comptime op: Operand) desc.Phase {
    const slice = in_elems / 2;
    const slice_subs = slice / quant.act.sub_elems;
    const per_cta = 16;
    const total_per_tok = 2 * out_rows;
    comptime std.debug.assert(in_elems % 2 == 0 and out_rows % per_cta == 0);
    const impl = struct {
        fn items(rows: u32) u32 {
            return rows * total_per_tok;
        }
        fn prepare(x: anytype, b: anytype, first: u32) void {
            const token = first / total_per_tok;
            const split = (first % total_per_tok) / out_rows;
            const sub_off = split * slice_subs;
            prim.stageOperand(
                x,
                b.regInts(op.words, token) + sub_off * quant.act.words,
                b.reg(op.scales, token) + sub_off,
                b.regAs(i32, op.sums, token) + sub_off,
                slice_subs,
            );
        }
        fn part(x: anytype, b: anytype, item: u32, member: u32) f32 {
            const local = item % total_per_tok;
            const split = local / out_rows;
            const row = local % out_rows;
            const fmt = comptime @TypeOf(b).format(field);
            comptime std.debug.assert(fmt == .q8_0);
            const row_ptr = b.tensor(field) + @as(u64, row) * comptime fmt.deviceBytes(in_elems, 1);
            const w_ptr = row_ptr + @as(u64, split) * slice;
            const s_ptr = row_ptr + in_elems + @as(u64, split) * (slice / 32) * 2;
            const first_sub = member * slice_subs / quant.rows.row_lanes;
            const most = comptime slice_subs / quant.rows.row_lanes;
            var weights: [most][4]u32 = undefined;
            var weight_scales: [most]f32 = undefined;
            const space = comptime @typeInfo(@TypeOf(w_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const Wide = *align(16) addrspace(space) const @Vector(4, u32);
            const scales_f16: [*]align(2) addrspace(space) const f16 = @ptrCast(@alignCast(s_ptr));
            inline for (0..most) |turn| {
                const sub = first_sub + turn;
                weights[turn] = @as(Wide, @ptrCast(@alignCast(w_ptr + @as(usize, sub) * quant.act.sub_elems))).*;
                weight_scales[turn] = scales_f16[sub / 2];
            }
            const sq = x.staged(u32, 0);
            const ss = x.staged(f32, slice_subs * quant.act.words * 4);
            var acc: f32 = 0;
            inline for (0..most) |turn| {
                const sub = first_sub + turn;
                acc = @mulAdd(f32, @floatFromInt(quant.act.subSum(weights[turn], sq + sub * quant.act.words)), weight_scales[turn] * ss[sub], acc);
            }
            return acc;
        }
        fn store(_: anytype, b: anytype, item: u32, total: f32) void {
            b.reg("block_out_part", item / total_per_tok)[item % total_per_tok] = total;
        }
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .width = quant.float.row_lanes,
        .items = impl.items,
        .part = impl.part,
        .store = impl.store,
        .scratch_bytes = prim.stagedBytes(slice_subs),
        .prepare = impl.prepare,
        .own_grid = true,
    };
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
    const qsa_max_sel = dims.indexer_top_k + kpool - 1;
    const qsa_score_groups = qsa_n_head / 4;
    const qsa_bmax_width = 64;
    const qsa_bmax_blocks = (qsa_max_sel + qsa_bmax_width - 1) / qsa_bmax_width;
    const qsa_v_splits = 8;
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
            hcMix(dims, 0, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", true, "cur", 0, "hc_mixed", cfg.max_rows, true) ++
            (switch (cfg.kind) {
                .delta_net => deltanet_phases,
                .qsa => qsa_phases,
            }) ++
            &[_]desc.Phase{hcCombine(dims, 0, "hc_combine", "block_out", "hc_combine_out")} ++
            hcMix(dims, 1, "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up", true, "cur", 1, "hc_mixed", cfg.max_rows, true) ++
            moe_phases ++
            &[_]desc.Phase{hcCombine(dims, 1, "l_last", "ffn_out", null)};

        /// Level-1 fused plan: fuses gate+up+SwiGLU (routed & shared), Q/K/V and
        /// DeltaNet input projections (`gemvSet`), drops tap-only `copyGate`, and
        /// packs all small stages into grid-barrier sequences (`desc.pack`).
        /// Bit-for-bit identical to `list` on output and state.
        pub const fused: []const desc.Phase = desc.pack(
            (if (cfg.has_ple) ple_phases else no_phases) ++
                hcMixFused(dims, 0, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", true, "cur", 0, "hc_gate_mix", cfg.max_rows) ++
                (switch (cfg.kind) {
                    .delta_net => deltanet_fused_phases,
                    .qsa => qsa_fused_phases,
                }) ++
                &[_]desc.Phase{hcCombineSplit(dims, 0, "hc_combine")} ++
                hcMixFused(dims, 1, "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up", true, "cur", 1, "hc_gate_mix", cfg.max_rows) ++
                moe_fused_phases,
        );

        const ple_phases: []const desc.Phase = &.{
            prim.alone(floatGemv("ple_key", "ple_key", hc_dim, dims.ple_dim, "ple_embd", 0, "ple_k", null)),
            prim.alone(floatGemv("ple_value", "ple_value", width, dims.ple_dim, "ple_embd", 0, "ple_v", null)),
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
            // 32 V-heads * 128 state rows = 4096 warps, 128-bit coalesced state access.
            prim.alone(prim.byWarpThen("gdn_delta_update", dims.ssm_d_inner, null, deltaSkPart, deltaSkStore, deltaUpdateAfter)),
            prim.alone(byWarp("attn_output", dims.ssm_d_inner, tap("gdn_attn_out"), deltaSqPart, deltaSqStore)),
            byWarp("gdn_out_norm_sq", n_v_heads, null, deltaOutSq, deltaOutScale),
            each("final_output", dims.ssm_d_inner, tap("gdn_final"), deltaOutNormGated),
            quantise("gdn_final_quant", "gdn_final", 0, dims.ssm_d_inner, gdn_op, 0),
            splitK2Q8Gemv("linear_attn_out_part", "ssm_out", width, dims.ssm_d_inner, gdn_op),
            each("linear_attn_out", width, tap("block_out"), sumBlockOutPart),
        };

        const qsa_phases: []const desc.Phase = &.{
            // k-pool indexer: raw key projection + pool update + query projection/norm/RoPE + block selection.
            floatGemv("indexer_k_raw", "indexer_k_proj", idx_dim, width, "cur", 0, "qsa_idx_k_raw", tap("qsa_idx_k_raw")),
            each("qsa_idx_k_store", 1, null, qsaIdxKStore),
            floatGemv("qsa_idx_q_raw", "indexer_q_proj", idx_heads * idx_dim, width, "cur", 0, "qsa_idx_q_raw", null),
            byWarp("qsa_idx_q_sq", idx_heads, null, qsaIdxQSqPart, qsaIdxQSqStore),
            each("indexer_q", idx_heads * (idx_dim - rope_half), tap("qsa_idx_q"), qsaIdxQNormRopeItem),
            prim.alone(prim.byWarpSums("qsa_idx_score", max_pools, 4, qsaIdxScoreParts, qsaIdxScoreStore)),
            each("qsa_idx_select", max_pools, null, qsaIdxSelect),
            // Q/K/V projections, head RMSNorm, IMRoPE, KV store.
            quantise("qsa_cur_quant", "cur", 0, width, cur_op, 0),
            withTap(gemv("Qcur_full", "attn_q", qsa_q_full_rows, width, cur_op, 0, "qsa_q_full", cfg.max_rows), tap("qsa_q_full")),
            withTap(gemv("Kcur", "attn_k", qsa_kv_width, width, cur_op, 0, "qsa_k_raw", cfg.max_rows), tap("qsa_k_raw")),
            withTap(gemv("Vcur", "attn_v", qsa_kv_width, width, cur_op, 0, "qsa_v", cfg.max_rows), tap("qsa_v")),
            each("gate_reshaped", qsa_q_width, tap("qsa_gate"), qsaSplitGate),
            byWarp("qsa_q_sq", qsa_n_head, null, qsaQSqPart, qsaQSqStore),
            each("Qcur", qsa_n_head * (qsa_head_dim - rope_half), tap("qsa_q"), qsaQNormRopeItem),
            byWarp("qsa_k_sq", qsa_n_kv, null, qsaKSqPart, qsaKSqStore),
            each("Kcur", qsa_n_kv * (qsa_head_dim - rope_half), tap("qsa_k"), qsaKNormRopeItem),
            each("qsa_kv_store", qsa_kv_width, null, qsaKvStore),
            // Sparse GQA attention (warp-parallel scores & coalesced split-V), output gate, output projection.
            prim.alone(prim.byWarpSums("qsa_scores", qsa_score_groups * qsa_max_sel, 4, qsaScoreParts, qsaScoreStores)),
            each("qsa_bmax", qsa_n_head * qsa_bmax_blocks, null, qsaBlockMax),
            each("qsa_max", qsa_n_head, null, qsaScoreMax),
            each("qsa_exp", qsa_n_head * qsa_max_sel, null, qsaScoreExp),
            byWarp("qsa_sum", qsa_n_head, null, qsaWeightSumPart, qsaWeightSumStore),
            prim.alone(each("qsa_v_parts", qsa_v_splits * qsa_q_width, null, qsaValuePart)),
            each("attn_pregate", qsa_q_width, tap("qsa_pregate"), qsaValueReduce),
            each("attn_gated", qsa_q_width, tap("qsa_gated"), qsaGateApply),
            quantise("qsa_gated_quant", "qsa_gated", 0, qsa_q_width, qsa_op, 0),
            splitK2Q8Gemv("attn_output_part", "attn_output", width, qsa_q_width, qsa_op),
            each("attn_output", width, tap("block_out"), sumBlockOutPart),
        };

        const deltanet_fused_phases: []const desc.Phase = &.{
            quantise("gdn_cur_quant", "cur", 0, width, cur_op, 0),
            prim.gemvSet("gdn_proj", &.{
                .{ .field = "attn_qkv_gate", .rows = qkvz_rows, .entry = 0, .out = "gdn_qkvz" },
                .{ .field = "ssm_beta_alpha", .rows = 2 * n_v_heads, .entry = 0, .out = "gdn_ba" },
            }, width, cur_op, cfg.max_rows),
            each("gdn_conv_silu_ba", conv_ch + n_v_heads, null, deltaConvSiluAndBa),
            prim.byWarpThen("gdn_qk_l2", 2 * n_k_heads, null, deltaQkSq, deltaNoStore, deltaQkAfter),
            prim.alone(prim.byWarpThen("gdn_delta_update", dims.ssm_d_inner, null, deltaSkPart, deltaSkStore, deltaUpdateAfter)),
            prim.alone(byWarp("attn_output", dims.ssm_d_inner, null, deltaSqPart, deltaSqStore)),
            prim.byWarpThen("gdn_out_norm_gated", n_v_heads, null, deltaOutSq, deltaNoStore, deltaOutAfter),
            quantise("gdn_final_quant", "gdn_final", 0, dims.ssm_d_inner, gdn_op, 0),
            splitK2Q8Gemv("linear_attn_out", "ssm_out", width, dims.ssm_d_inner, gdn_op),
        };

        const qsa_fused_phases: []const desc.Phase = &.{
            prim.alone(floatGemv("indexer_k_raw", "indexer_k_proj", idx_dim, width, "cur", 0, "qsa_idx_k_raw", null)),
            each("qsa_idx_k_store", 1, null, qsaIdxKStore),
            prim.alone(floatGemv("qsa_idx_q_raw", "indexer_q_proj", idx_heads * idx_dim, width, "cur", 0, "qsa_idx_q_raw", null)),
            byWarp("qsa_idx_q_sq", idx_heads, null, qsaIdxQSqPart, qsaIdxQSqStore),
            each("indexer_q", idx_heads * (idx_dim - rope_half), null, qsaIdxQNormRopeItem),
            prim.alone(prim.byWarpSums("qsa_idx_score", max_pools, 4, qsaIdxScoreParts, qsaIdxScoreStore)),
            each("qsa_idx_select", max_pools, null, qsaIdxSelect),
            quantise("qsa_cur_quant", "cur", 0, width, cur_op, 0),
            prim.gemvSet("qsa_qkv", &.{
                .{ .field = "attn_q", .rows = qsa_q_full_rows, .entry = 0, .out = "qsa_q_full" },
                .{ .field = "attn_k", .rows = qsa_kv_width, .entry = 0, .out = "qsa_k_raw" },
                .{ .field = "attn_v", .rows = qsa_kv_width, .entry = 0, .out = "qsa_v" },
            }, width, cur_op, cfg.max_rows),
            each("gate_reshaped", qsa_q_width, null, qsaSplitGate),
            byWarp("qsa_q_sq", qsa_n_head, null, qsaQSqPart, qsaQSqStore),
            each("Qcur", qsa_n_head * (qsa_head_dim - rope_half), null, qsaQNormRopeItem),
            byWarp("qsa_k_sq", qsa_n_kv, null, qsaKSqPart, qsaKSqStore),
            each("Kcur", qsa_n_kv * (qsa_head_dim - rope_half), null, qsaKNormRopeItem),
            each("qsa_kv_store", qsa_kv_width, null, qsaKvStore),
            prim.alone(prim.byWarpSums("qsa_scores", qsa_score_groups * qsa_max_sel, 4, qsaScoreParts, qsaScoreStores)),
            each("qsa_bmax", qsa_n_head * qsa_bmax_blocks, null, qsaBlockMax),
            each("qsa_max", qsa_n_head, null, qsaScoreMax),
            each("qsa_exp", qsa_n_head * qsa_max_sel, null, qsaScoreExp),
            byWarp("qsa_sum", qsa_n_head, null, qsaWeightSumPart, qsaWeightSumStore),
            prim.alone(each("qsa_v_parts", qsa_v_splits * qsa_q_width, null, qsaValuePart)),
            each("attn_pregate", qsa_q_width, null, qsaValueReduce),
            each("attn_gated", qsa_q_width, null, qsaGateApply),
            quantise("qsa_gated_quant", "qsa_gated", 0, qsa_q_width, qsa_op, 0),
            splitK2Q8Gemv("attn_output", "attn_output", width, qsa_q_width, qsa_op),
        };

        const moe_fused_phases: []const desc.Phase = &.{
            prim.alone(byWarp("ffn_moe_router", dims.n_expert + 1, null, routerAndShexpPart, routerAndShexpStore)),
            each("moe_prep", dims.n_expert + width / quant.act.sub_elems, null, moePrepTopKAndQuant),
            moeAndShexpGateUpSwiglu(),
            each("moe_quant_weights", dims.top_k * dims.d_ff / quant.act.sub_elems + dims.d_ff_shared / quant.act.sub_elems + 1, null, moeQuantAndWeights),
            moeAndShexpDown(),
            each("moe_ffn_tail", width, null, moeFfnTail),
        };

        const moe_phases: []const desc.Phase = &.{
            quantise("moe_cur_quant", "cur", 1, width, cur_op, 0),
            floatGemv("ffn_moe_logits", "ffn_gate_inp", dims.n_expert, width, "cur", 1, "moe_logits", tap("moe_logits")),
            each("ffn_moe_topk", dims.n_expert, tap("moe_topk"), routeTopK),
            each("ffn_moe_weights", 1, null, routeWeights),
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

        fn qsaIdxQSqPart(b: anytype, token: u32, head: u32, member: u32) f32 {
            return squaresPart(b.reg("qsa_idx_q_raw", token) + head * idx_dim, idx_dim, member);
        }

        fn qsaIdxQSqStore(b: anytype, token: u32, head: u32, total: f32) void {
            b.reg("qsa_idx_q_scale", token)[head] = rmsScale(total, idx_dim, dims.norm_eps);
        }

        fn qsaIdxQNormRopeItem(b: anytype, token: u32, item: u32) void {
            const per_head = idx_dim - rope_half;
            const head = item / per_head;
            const local = item % per_head;
            const src = b.reg("qsa_idx_q_raw", token) + head * idx_dim;
            const dst = b.reg("qsa_idx_q", token) + head * idx_dim;
            const scale = b.reg("qsa_idx_q_scale", token)[head];
            const norm_w = b.tensor("indexer_q_norm");
            if (local < rope_half) {
                const pos_f: f32 = @floatFromInt(b.step().pos + token);
                const trig = mathx.sinCos(pos_f * inv_freqs[local]);
                const val0 = src[local] * scale * norm_w[local];
                const val1 = src[local + rope_half] * scale * norm_w[local + rope_half];
                dst[local] = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                dst[local + rope_half] = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
            } else {
                const dim = local + rope_half;
                dst[dim] = src[dim] * scale * norm_w[dim];
            }
        }

        /// Warp-parallel k-pool indexer scoring: 1 warp per pool reads 128 F32s
        /// (128-bit coalesced per lane) and dots against all 4 indexer Q heads.
        fn qsaIdxScoreParts(b: anytype, token: u32, pool_idx: u32, member: u32) @Vector(4, f32) {
            const pos = b.step().pos + token;
            const n_pools = (pos + 1) / kpool;
            var out: @Vector(4, f32) = @splat(0);
            if (n_pools <= max_top_pools or pool_idx >= n_pools) return out;

            const buf = b.state("idx_k");
            const pool_base = @as(u64, cfg.max_ctx) * idx_dim;
            const key_ptr = buf + pool_base + @as(u64, pool_idx) * idx_dim + member * 4;
            const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const key_vec = @as(*align(16) addrspace(key_space) const @Vector(4, f32), @ptrCast(@alignCast(key_ptr))).*;

            const q_base = b.reg("qsa_idx_q", token);
            const q_space = comptime @typeInfo(@TypeOf(q_base)).pointer.attrs.@"addrspace" orelse .generic;
            inline for (0..idx_heads) |head| {
                const q_ptr = q_base + head * idx_dim + member * 4;
                const q_vec = @as(*align(16) addrspace(q_space) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                var acc: f32 = 0;
                inline for (0..4) |lane| acc = @mulAdd(f32, q_vec[lane], key_vec[lane], acc);
                out[head] = acc;
            }
            return out;
        }

        fn qsaIdxScoreStore(b: anytype, token: u32, pool_idx: u32, totals: @Vector(4, f32)) void {
            const pos = b.step().pos + token;
            const n_pools = (pos + 1) / kpool;
            if (n_pools <= max_top_pools or pool_idx >= n_pools) return;
            var total: f32 = 0;
            inline for (0..idx_heads) |head| {
                if (totals[head] > 0.0) total += totals[head];
            }
            const buf = b.state("idx_k");
            const score_base = @as(u64, cfg.max_ctx + max_pools) * idx_dim;
            buf[score_base + pool_idx] = total * idx_scale;
        }

        /// Parallel exact top-512 pool selection by rank count (strict total
        /// order on `(score, -pool_idx)`): each winning pool writes its 4 KV
        /// cell indices directly to `qsa_sel_cells[rank * 4 ..]` with zero
        /// contention or serial scan.
        fn qsaIdxSelect(b: anytype, token: u32, pool_idx: u32) void {
            const pos = b.step().pos + token;
            const n_vis = pos + 1;
            const n_pools = n_vis / kpool;
            const sel_cells = b.regInts("qsa_sel_cells", token);

            if (n_pools <= max_top_pools) {
                if (pool_idx < n_pools) {
                    const base_cell = pool_idx * kpool;
                    inline for (0..kpool) |off| {
                        sel_cells[base_cell + @as(u32, @intCast(off))] = base_cell + @as(u32, @intCast(off));
                    }
                }
                if (pool_idx == 0) {
                    var tail_cell = n_pools * kpool;
                    while (tail_cell < n_vis) : (tail_cell += 1) {
                        sel_cells[tail_cell] = tail_cell;
                    }
                    b.regInts("qsa_sel_count", token)[0] = n_vis;
                }
                return;
            }

            if (pool_idx >= n_pools) return;
            const buf = b.state("idx_k");
            const score_base = @as(u64, cfg.max_ctx + max_pools) * idx_dim;
            const scores = buf + score_base;
            const my_score = scores[pool_idx];
            var rank: u32 = 0;
            var other: u32 = 0;
            while (other < n_pools) : (other += 1) {
                const os = scores[other];
                if (os > my_score or (os == my_score and other < pool_idx)) {
                    rank += 1;
                }
            }
            if (rank < max_top_pools) {
                const base_cell = pool_idx * kpool;
                const out_base = rank * kpool;
                inline for (0..kpool) |off| {
                    sel_cells[out_base + @as(u32, @intCast(off))] = base_cell + @as(u32, @intCast(off));
                }
            }
            if (pool_idx == 0) {
                var out_idx: u32 = max_top_pools * kpool;
                var tail_cell = n_pools * kpool;
                while (tail_cell < n_vis) : (tail_cell += 1) {
                    sel_cells[out_idx] = tail_cell;
                    out_idx += 1;
                }
                b.regInts("qsa_sel_count", token)[0] = out_idx;
            }
        }

        fn qsaSplitGate(b: anytype, token: u32, idx: u32) void {
            const head = idx / qsa_head_dim;
            const col = idx % qsa_head_dim;
            const full = b.reg("qsa_q_full", token);
            b.reg("qsa_q", token)[idx] = full[head * (2 * qsa_head_dim) + col];
            b.reg("qsa_gate", token)[idx] = full[head * (2 * qsa_head_dim) + qsa_head_dim + col];
        }

        fn qsaQSqPart(b: anytype, token: u32, head: u32, member: u32) f32 {
            return squaresPart(b.reg("qsa_q", token) + head * qsa_head_dim, qsa_head_dim, member);
        }

        fn qsaQSqStore(b: anytype, token: u32, head: u32, total: f32) void {
            b.reg("qsa_q_scale", token)[head] = rmsScale(total, qsa_head_dim, dims.norm_eps);
        }

        fn qsaQNormRopeItem(b: anytype, token: u32, item: u32) void {
            const per_head = qsa_head_dim - rope_half;
            const head = item / per_head;
            const local = item % per_head;
            const dst = b.reg("qsa_q", token) + head * qsa_head_dim;
            const scale = b.reg("qsa_q_scale", token)[head];
            const norm_w = b.tensor("attn_q_norm");
            if (local < rope_half) {
                const pos_f: f32 = @floatFromInt(b.step().pos + token);
                const trig = mathx.sinCos(pos_f * inv_freqs[local]);
                const val0 = dst[local] * scale * norm_w[local];
                const val1 = dst[local + rope_half] * scale * norm_w[local + rope_half];
                dst[local] = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                dst[local + rope_half] = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
            } else {
                const dim = local + rope_half;
                dst[dim] = dst[dim] * scale * norm_w[dim];
            }
        }

        fn qsaKSqPart(b: anytype, token: u32, head: u32, member: u32) f32 {
            return squaresPart(b.reg("qsa_k_raw", token) + head * qsa_head_dim, qsa_head_dim, member);
        }

        fn qsaKSqStore(b: anytype, token: u32, head: u32, total: f32) void {
            b.reg("qsa_k_scale", token)[head] = rmsScale(total, qsa_head_dim, dims.norm_eps);
        }

        fn qsaKNormRopeItem(b: anytype, token: u32, item: u32) void {
            const per_head = qsa_head_dim - rope_half;
            const head = item / per_head;
            const local = item % per_head;
            const src = b.reg("qsa_k_raw", token) + head * qsa_head_dim;
            const dst = b.reg("qsa_k", token) + head * qsa_head_dim;
            const scale = b.reg("qsa_k_scale", token)[head];
            const norm_w = b.tensor("attn_k_norm");
            if (local < rope_half) {
                const pos_f: f32 = @floatFromInt(b.step().pos + token);
                const trig = mathx.sinCos(pos_f * inv_freqs[local]);
                const val0 = src[local] * scale * norm_w[local];
                const val1 = src[local + rope_half] * scale * norm_w[local + rope_half];
                dst[local] = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                dst[local + rope_half] = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
            } else {
                const dim = local + rope_half;
                dst[dim] = src[dim] * scale * norm_w[dim];
            }
        }

        fn qsaKvStore(b: anytype, token: u32, idx: u32) void {
            const pos = b.step().pos + token;
            qsaKeys(b, pos)[idx] = @floatCast(b.reg("qsa_k", token)[idx]);
            qsaValues(b, pos)[idx] = @floatCast(b.reg("qsa_v", token)[idx]);
        }

        /// One warp computes 4 query-head dots against one cached F16 key (`8`
        /// contiguous F16 elements = 128-bit load per lane across 32 lanes).
        fn qsaScoreParts(b: anytype, token: u32, item: u32, member: u32) @Vector(4, f32) {
            const n_sel = b.regInts("qsa_sel_count", token)[0];
            const slot = item % qsa_max_sel;
            var out: @Vector(4, f32) = @splat(0);
            if (slot >= n_sel) return out;

            const grp = item / qsa_max_sel;
            const kv_head = grp / (qsa_gqa / 4);
            const cell = b.regInts("qsa_sel_cells", token)[slot];
            const key_ptr = qsaKeys(b, cell) + kv_head * qsa_head_dim + member * 8;
            const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const key_vec = @as(*align(16) addrspace(key_space) const @Vector(8, KvElem), @ptrCast(@alignCast(key_ptr))).*;
            const key_f32: @Vector(8, f32) = key_vec;

            const q_base = b.reg("qsa_q", token);
            const q_space = comptime @typeInfo(@TypeOf(q_base)).pointer.attrs.@"addrspace" orelse .generic;
            inline for (0..4) |which| {
                const head = grp * 4 + which;
                const q_ptr = q_base + head * qsa_head_dim + member * 8;
                const q_lo = @as(*align(16) addrspace(q_space) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                const q_hi = @as(*align(16) addrspace(q_space) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr + 4))).*;
                var acc: f32 = 0;
                inline for (0..4) |lane| acc = @mulAdd(f32, key_f32[lane], q_lo[lane], acc);
                inline for (0..4) |lane| acc = @mulAdd(f32, key_f32[lane + 4], q_hi[lane], acc);
                out[which] = acc;
            }
            return out;
        }

        fn qsaScoreStores(b: anytype, token: u32, item: u32, totals: @Vector(4, f32)) void {
            const n_sel = b.regInts("qsa_sel_count", token)[0];
            const slot = item % qsa_max_sel;
            if (slot >= n_sel) return;
            const grp = item / qsa_max_sel;
            const scores = b.reg("qsa_scores", token);
            inline for (0..4) |which| {
                const head = grp * 4 + which;
                scores[head * qsa_max_sel + slot] = totals[which] * qsa_kq_scale;
            }
        }

        fn qsaBlockMax(b: anytype, token: u32, item: u32) void {
            const n_sel = b.regInts("qsa_sel_count", token)[0];
            const head = item / qsa_bmax_blocks;
            const blk = item % qsa_bmax_blocks;
            const start = blk * qsa_bmax_width;
            if (start >= n_sel) {
                b.reg("qsa_bmax", token)[item] = -std.math.inf(f32);
                return;
            }
            const end = @min(start + qsa_bmax_width, n_sel);
            const row = b.reg("qsa_scores", token) + head * qsa_max_sel;
            var most: f32 = -std.math.inf(f32);
            var slot = start;
            while (slot < end) : (slot += 1) most = @max(most, row[slot]);
            b.reg("qsa_bmax", token)[item] = most;
        }

        fn qsaScoreMax(b: anytype, token: u32, head: u32) void {
            const n_sel = b.regInts("qsa_sel_count", token)[0];
            const blocks = (n_sel + qsa_bmax_width - 1) / qsa_bmax_width;
            const maxima = b.reg("qsa_bmax", token) + head * qsa_bmax_blocks;
            var most: f32 = -std.math.inf(f32);
            var blk: u32 = 0;
            while (blk < blocks) : (blk += 1) most = @max(most, maxima[blk]);
            b.reg("qsa_stat", token)[2 * head] = most;
        }

        fn qsaScoreExp(b: anytype, token: u32, item: u32) void {
            const n_sel = b.regInts("qsa_sel_count", token)[0];
            const slot = item % qsa_max_sel;
            if (slot >= n_sel) return;
            const head = item / qsa_max_sel;
            b.reg("qsa_weights", token)[item] = mathx.exp(b.reg("qsa_scores", token)[item] - b.reg("qsa_stat", token)[2 * head]);
        }

        fn qsaWeightSumPart(b: anytype, token: u32, head: u32, member: u32) f32 {
            const n_sel = b.regInts("qsa_sel_count", token)[0];
            const row = b.reg("qsa_weights", token) + head * qsa_max_sel;
            var acc: f32 = 0;
            var slot = member;
            while (slot < n_sel) : (slot += quant.float.row_lanes) acc += row[slot];
            return acc;
        }

        fn qsaWeightSumStore(b: anytype, token: u32, head: u32, total: f32) void {
            b.reg("qsa_stat", token)[2 * head + 1] = 1.0 / total;
        }

        /// Coalesced split-V accumulation: adjacent threads read adjacent `dim`
        /// elements of `V[cell, kv_head, dim]` and share the same softmax weight.
        fn qsaValuePart(b: anytype, token: u32, item: u32) void {
            const n_sel = b.regInts("qsa_sel_count", token)[0];
            const split = item / qsa_q_width;
            const rem = item % qsa_q_width;
            const head = rem / qsa_head_dim;
            const dim = rem % qsa_head_dim;
            const kv_head = head / qsa_gqa;

            const first = split * n_sel / qsa_v_splits;
            const end = (split + 1) * n_sel / qsa_v_splits;
            const sel_cells = b.regInts("qsa_sel_cells", token);
            const weights = b.reg("qsa_weights", token) + head * qsa_max_sel;
            var acc: f32 = 0;
            var slot = first;
            while (slot < end) : (slot += 1) {
                const cell = sel_cells[slot];
                const v_val: f32 = qsaValues(b, cell)[kv_head * qsa_head_dim + dim];
                acc = @mulAdd(f32, weights[slot], v_val, acc);
            }
            b.reg("qsa_v_part", token)[item] = acc;
        }

        fn qsaValueReduce(b: anytype, token: u32, idx: u32) void {
            const head = idx / qsa_head_dim;
            const parts = b.reg("qsa_v_part", token);
            var acc: f32 = 0;
            inline for (0..qsa_v_splits) |split| acc += parts[split * qsa_q_width + idx];
            b.reg("qsa_pregate", token)[idx] = acc * b.reg("qsa_stat", token)[2 * head + 1];
        }

        fn qsaGateApply(b: anytype, token: u32, idx: u32) void {
            b.reg("qsa_gated", token)[idx] = b.reg("qsa_pregate", token)[idx] * mathx.sigmoid(b.reg("qsa_gate", token)[idx]);
        }

        fn sumBlockOutPart(b: anytype, token: u32, col: u32) void {
            const parts = b.reg("block_out_part", token);
            b.reg("block_out", token)[col] = parts[col] + parts[width + col];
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

        fn deltaNoStore(_: anytype, _: u32, _: u32, _: f32) void {
            // Reduction total is consumed directly by the `after` callback in registers.
        }

        fn deltaConvSiluAndBa(b: anytype, token: u32, idx: u32) void {
            if (idx < conv_ch) {
                const pos = b.step().pos + token;
                const ring = b.state("ssm_conv") + @as(u64, idx) * conv_cells;
                const weights = b.tensor("ssm_conv1d") + @as(u64, idx) * dims.ssm_conv_kernel;
                const cur_val = b.reg("gdn_qkvz", token)[idx];
                var acc: f32 = 0;
                inline for (0..conv_lags) |tap_idx| {
                    const lag: u32 = conv_lags - @as(u32, @intCast(tap_idx));
                    const past: f32 = if (pos >= lag) ring[(pos - lag) % conv_cells] else 0;
                    acc = @mulAdd(f32, past, weights[tap_idx], acc);
                }
                acc = @mulAdd(f32, cur_val, weights[conv_lags], acc);
                ring[pos % conv_cells] = cur_val;
                b.reg("gdn_conv_silu", token)[idx] = acc * mathx.sigmoid(acc);
            } else {
                deltaBetaGate(b, token, idx - conv_ch);
            }
        }

        fn deltaQkAfter(b: anytype, token: u32, head: u32, member: u32, total: f32) void {
            const scale = 1.0 / @sqrt(total + dims.norm_eps);
            const src = b.reg("gdn_conv_silu", token) + head * head_dim;
            const dst = if (head < n_k_heads)
                b.reg("gdn_q", token) + head * head_dim
            else
                b.reg("gdn_k", token) + (head - n_k_heads) * head_dim;
            const base = member * 4;
            inline for (0..4) |off| dst[base + off] = src[base + off] * scale;
        }

        fn deltaOutAfter(b: anytype, token: u32, head: u32, member: u32, total: f32) void {
            const scale = rmsScale(total, head_dim, dims.norm_eps);
            const base = member * 4;
            const head_off = head * head_dim + base;
            const src = b.reg("gdn_attn_out", token) + head_off;
            const norm_w = b.tensor("ssm_norm") + base;
            const z_ptr = b.reg("gdn_qkvz", token) + conv_ch + head_off;
            const dst = b.reg("gdn_final", token) + head_off;
            inline for (0..4) |off| {
                dst[off] = (src[off] * scale * norm_w[off]) * mathx.sigmoid(z_ptr[off]);
            }
        }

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

        /// Warp-coalesced Gated DeltaNet state update (`1` warp = `32` lanes × `4`
        /// contiguous floats = `128` state columns per `(v_head, row_j)`).
        fn deltaSkPart(b: anytype, token: u32, item: u32, member: u32) f32 {
            const head = item / head_dim;
            const row = item % head_dim;
            const qk_head = head % n_k_heads;
            const decay = mathx.exp(b.reg("gdn_gate", token)[head]);
            const k_ptr = b.reg("gdn_k", token) + qk_head * head_dim + member * 4;
            const s_ptr = b.state("ssm_state") + (@as(u64, head) * head_dim + row) * head_dim + member * 4;
            const k_space = comptime @typeInfo(@TypeOf(k_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const s_space = comptime @typeInfo(@TypeOf(s_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const k_vec = @as(*align(16) addrspace(k_space) const @Vector(4, f32), @ptrCast(@alignCast(k_ptr))).*;
            const s_vec = @as(*align(16) addrspace(s_space) const @Vector(4, f32), @ptrCast(@alignCast(s_ptr))).*;
            const decayed = s_vec * @as(@Vector(4, f32), @splat(decay));
            var acc: f32 = 0;
            inline for (0..4) |lane| acc = @mulAdd(f32, decayed[lane], k_vec[lane], acc);
            return acc;
        }

        fn deltaSkStore(_: anytype, _: u32, _: u32, _: f32) void {
            // `sk_total` is passed directly to `deltaUpdateAfter` via warp broadcast.
        }

        fn deltaUpdateAfter(b: anytype, token: u32, item: u32, member: u32, sk_total: f32) void {
            const head = item / head_dim;
            const row = item % head_dim;
            const qk_head = head % n_k_heads;
            const v_val = b.reg("gdn_conv_silu", token)[2 * qk_width + item];
            const decay = mathx.exp(b.reg("gdn_gate", token)[head]);
            const beta = b.reg("gdn_beta", token)[head];
            const delta_j = (v_val - sk_total) * beta;

            const k_ptr = b.reg("gdn_k", token) + qk_head * head_dim + member * 4;
            const s_ptr = b.state("ssm_state") + (@as(u64, head) * head_dim + row) * head_dim + member * 4;
            const k_space = comptime @typeInfo(@TypeOf(k_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const s_space = comptime @typeInfo(@TypeOf(s_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const k_vec = @as(*align(16) addrspace(k_space) const @Vector(4, f32), @ptrCast(@alignCast(k_ptr))).*;
            const s_wide: *align(16) addrspace(s_space) @Vector(4, f32) = @ptrCast(@alignCast(s_ptr));
            const decayed = s_wide.* * @as(@Vector(4, f32), @splat(decay));
            s_wide.* = @mulAdd(@Vector(4, f32), k_vec, @as(@Vector(4, f32), @splat(delta_j)), decayed);
        }

        fn deltaSqPart(b: anytype, token: u32, item: u32, member: u32) f32 {
            const head = item / head_dim;
            const row = item % head_dim;
            const qk_head = head % n_k_heads;
            const q_ptr = b.reg("gdn_q", token) + qk_head * head_dim + member * 4;
            const s_ptr = b.state("ssm_state") + (@as(u64, head) * head_dim + row) * head_dim + member * 4;
            const q_space = comptime @typeInfo(@TypeOf(q_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const s_space = comptime @typeInfo(@TypeOf(s_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const q_vec = @as(*align(16) addrspace(q_space) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
            const s_vec = @as(*align(16) addrspace(s_space) const @Vector(4, f32), @ptrCast(@alignCast(s_ptr))).*;
            var acc: f32 = 0;
            inline for (0..4) |lane| acc = @mulAdd(f32, s_vec[lane], q_vec[lane], acc);
            return acc;
        }

        fn deltaSqStore(b: anytype, token: u32, item: u32, sq_total: f32) void {
            b.reg("gdn_attn_out", token)[item] = sq_total * gdn_scale;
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

        fn routerAndShexpPart(b: anytype, token: u32, idx: u32, member: u32) f32 {
            const cur_vec = b.regEntry("cur", token, 1);
            if (idx < dims.n_expert) {
                return floatRowPart(b.tensor("ffn_gate_inp") + idx * width, cur_vec, width, member);
            }
            return floatRowPart(b.tensor("ffn_gate_inp_shexp"), cur_vec, width, member);
        }

        fn routerAndShexpStore(b: anytype, token: u32, idx: u32, total: f32) void {
            if (idx < dims.n_expert) {
                b.reg("moe_logits", token)[idx] = total;
            } else {
                b.reg("shexp_g_logit", token)[0] = total;
            }
        }

        fn moePrepTopKAndQuant(b: anytype, token: u32, idx: u32) void {
            if (idx < dims.n_expert) {
                routeTopK(b, token, idx);
            } else {
                const sub = idx - dims.n_expert;
                quant.act.quantizeSub(
                    quant.rows.act_order,
                    b.regEntry("cur", token, 1) + sub * quant.act.sub_elems,
                    b.regInts("cur_q", token) + sub * quant.act.words,
                    &b.reg("cur_s", token)[sub],
                    &b.regAs(i32, "cur_n", token)[sub],
                );
            }
        }

        fn moeQuantAndWeights(b: anytype, token: u32, idx: u32) void {
            const moe_subs = dims.top_k * dims.d_ff / quant.act.sub_elems;
            const shexp_subs = dims.d_ff_shared / quant.act.sub_elems;
            if (idx < moe_subs) {
                quantiseMoeHidden(b, token, idx);
            } else if (idx < moe_subs + shexp_subs) {
                const sub = idx - moe_subs;
                quant.act.quantizeSub(
                    quant.rows.act_order,
                    b.reg("shexp_hidden", token) + sub * quant.act.sub_elems,
                    b.regInts("shexp_hq", token) + sub * quant.act.words,
                    &b.reg("shexp_hs", token)[sub],
                    &b.regAs(i32, "shexp_hn", token)[sub],
                );
            } else {
                routeWeights(b, token, 0);
            }
        }

        /// Parallel rank-based top-K over raw router logits (softmax is strictly
        /// monotonic, so ranking logits gives the exact top-8 experts without 256
        /// sequential `exp` calls).
        fn routeTopK(b: anytype, token: u32, expert: u32) void {
            const logits = b.reg("moe_logits", token);
            const mine = logits[expert];
            var rank: u32 = 0;
            for (0..dims.n_expert) |other| {
                const val = logits[other];
                rank += @intFromBool(val > mine or (val == mine and other < expert));
            }
            if (rank < dims.top_k) b.regInts("moe_topk", token)[rank] = expert;
        }

        /// Softmax weights of the `top_k` picked experts, renormalised to sum to 1
        /// (the global softmax denominator cancels out identically).
        fn routeWeights(b: anytype, token: u32, _: u32) void {
            const logits = b.reg("moe_logits", token);
            const topk = b.regInts("moe_topk", token);
            const weights = b.reg("moe_weights", token);
            var max_logit: f32 = logits[topk[0]];
            inline for (1..dims.top_k) |pick| max_logit = @max(max_logit, logits[topk[pick]]);
            var sum_exp: f32 = 0;
            var picked_w: [dims.top_k]f32 = undefined;
            inline for (0..dims.top_k) |pick| {
                const exp_val = mathx.exp(logits[topk[pick]] - max_logit);
                picked_w[pick] = exp_val;
                sum_exp += exp_val;
            }
            const inv_sum = 1.0 / sum_exp;
            inline for (0..dims.top_k) |pick| weights[pick] = picked_w[pick] * inv_sum;
        }

        /// Fused routed (`0..top_k-1`) + shared (`top_k`) expert `gate` + `up` +
        /// SwiGLU in one staged kernel (`(top_k + 1) * 512 = 4608` warps = 288
        /// CTAs), eliminating 40 launches and shared-expert tail quantization.
        fn moeAndShexpGateUpSwiglu() desc.Phase {
            const subs = width / quant.act.sub_elems;
            const total_picks = dims.top_k + 1;
            const total_per_tok = total_picks * dims.d_ff;
            const per_cta = 16;
            comptime std.debug.assert(dims.d_ff == dims.d_ff_shared and dims.d_ff % per_cta == 0);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * total_per_tok;
                }
                fn prepare(x: anytype, b: anytype, first: u32) void {
                    const token = first / total_per_tok;
                    prim.stageOperand(x, b.regInts("cur_q", token), b.reg("cur_s", token), b.regAs(i32, "cur_n", token), subs);
                }
                fn parts(x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
                    const token = item / total_per_tok;
                    const idx = item % total_per_tok;
                    const pick = idx / dims.d_ff;
                    const row = idx % dims.d_ff;
                    const sq = x.staged(u32, 0);
                    const ss = x.staged(f32, subs * quant.act.words * 4);
                    const sn = x.staged(i32, subs * (quant.act.words + 1) * 4);
                    if (pick < dims.top_k) {
                        const expert = b.regInts("moe_topk", token)[pick];
                        const gate_fmt = comptime @TypeOf(b).format("ffn_gate_exps");
                        const up_fmt = comptime @TypeOf(b).format("ffn_up_exps");
                        const gate_row = b.tensor("ffn_gate_exps") + (@as(u64, expert) * dims.d_ff + row) * comptime gate_fmt.deviceBytes(width, 1);
                        const up_row = b.tensor("ffn_up_exps") + (@as(u64, expert) * dims.d_ff + row) * comptime up_fmt.deviceBytes(width, 1);
                        return .{
                            quant.rows.formatRowPart(gate_fmt, gate_row, width, sq, ss, sn, member),
                            quant.rows.formatRowPart(up_fmt, up_row, width, sq, ss, sn, member),
                            0,
                            0,
                        };
                    }
                    const gate_fmt = comptime @TypeOf(b).format("ffn_gate_shexp");
                    const up_fmt = comptime @TypeOf(b).format("ffn_up_shexp");
                    const gate_row = b.tensor("ffn_gate_shexp") + @as(u64, row) * comptime gate_fmt.deviceBytes(width, 1);
                    const up_row = b.tensor("ffn_up_shexp") + @as(u64, row) * comptime up_fmt.deviceBytes(width, 1);
                    return .{
                        quant.rows.formatRowPart(gate_fmt, gate_row, width, sq, ss, sn, member),
                        quant.rows.formatRowPart(up_fmt, up_row, width, sq, ss, sn, member),
                        0,
                        0,
                    };
                }
                fn stores(_: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
                    const token = item / total_per_tok;
                    const idx = item % total_per_tok;
                    const pick = idx / dims.d_ff;
                    const row = idx % dims.d_ff;
                    const gate_val = totals[0];
                    const up_val = totals[1];
                    const hidden = (gate_val * mathx.sigmoid(gate_val)) * up_val;
                    if (pick < dims.top_k) {
                        b.reg("moe_hidden", token)[idx] = hidden;
                    } else {
                        b.reg("shexp_hidden", token)[row] = hidden;
                    }
                }
            };
            return .{
                .name = "ffn_moe_shexp_gate_up",
                .lanes = quant.float.row_lanes * per_cta,
                .width = quant.float.row_lanes,
                .items = impl.items,
                .sums = 2,
                .parts = impl.parts,
                .stores = impl.stores,
                .scratch_bytes = prim.stagedBytes(subs),
                .prepare = impl.prepare,
                .own_grid = true,
            };
        }

        /// Fused routed (`0..top_k-1`) + shared (`top_k`) expert `down`
        /// projection in one staged kernel (`9 * 2048 = 18432` warps), saving
        /// 40 launches per token.
        fn moeAndShexpDown() desc.Phase {
            const subs = dims.d_ff / quant.act.sub_elems;
            const total_picks = dims.top_k + 1;
            const total_per_tok = total_picks * width;
            const per_cta = 16;
            comptime std.debug.assert(dims.d_ff == dims.d_ff_shared and width % per_cta == 0);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * total_per_tok;
                }
                fn prepare(x: anytype, b: anytype, first: u32) void {
                    const token = first / total_per_tok;
                    const idx = first % total_per_tok;
                    const pick = idx / width;
                    if (pick < dims.top_k) {
                        const base = pick * subs;
                        prim.stageOperand(
                            x,
                            b.regInts("moe_hq", token) + base * quant.act.words,
                            b.reg("moe_hs", token) + base,
                            b.regAs(i32, "moe_hn", token) + base,
                            subs,
                        );
                    } else {
                        prim.stageOperand(
                            x,
                            b.regInts("shexp_hq", token),
                            b.reg("shexp_hs", token),
                            b.regAs(i32, "shexp_hn", token),
                            subs,
                        );
                    }
                }
                fn part(x: anytype, b: anytype, item: u32, member: u32) f32 {
                    const token = item / total_per_tok;
                    const idx = item % total_per_tok;
                    const pick = idx / width;
                    const row = idx % width;
                    const sq = x.staged(u32, 0);
                    const ss = x.staged(f32, subs * quant.act.words * 4);
                    const sn = x.staged(i32, subs * (quant.act.words + 1) * 4);
                    if (pick < dims.top_k) {
                        const expert = b.regInts("moe_topk", token)[pick];
                        const fmt = comptime @TypeOf(b).format("ffn_down_exps");
                        const weights = b.tensor("ffn_down_exps") + (@as(u64, expert) * width + row) * comptime fmt.deviceBytes(dims.d_ff, 1);
                        return quant.rows.formatRowPart(fmt, weights, dims.d_ff, sq, ss, sn, member);
                    }
                    const fmt = comptime @TypeOf(b).format("ffn_down_shexp");
                    const weights = b.tensor("ffn_down_shexp") + @as(u64, row) * comptime fmt.deviceBytes(dims.d_ff, 1);
                    return quant.rows.formatRowPart(fmt, weights, dims.d_ff, sq, ss, sn, member);
                }
                fn store(_: anytype, b: anytype, item: u32, total: f32) void {
                    const token = item / total_per_tok;
                    const idx = item % total_per_tok;
                    const pick = idx / width;
                    const row = idx % width;
                    if (pick < dims.top_k) {
                        b.reg("moe_down", token)[idx] = total;
                    } else {
                        b.reg("shexp_out", token)[row] = total;
                    }
                }
            };
            return .{
                .name = "ffn_moe_shexp_down",
                .lanes = quant.float.row_lanes * per_cta,
                .width = quant.float.row_lanes,
                .items = impl.items,
                .part = impl.part,
                .store = impl.store,
                .scratch_bytes = prim.stagedBytes(subs),
                .prepare = impl.prepare,
                .own_grid = true,
            };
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
            const per_cta = 16;
            // Every CTA holds rows of one `(token, pick)` so one staged operand serves all 16 warps.
            comptime std.debug.assert(out_rows % per_cta == 0);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * total_per_tok;
                }
                fn prepare(x: anytype, b: anytype, first: u32) void {
                    const token = first / total_per_tok;
                    const idx = first % total_per_tok;
                    const pick = idx / out_rows;
                    const base = if (per_pick_operand) pick * subs else 0;
                    prim.stageOperand(
                        x,
                        b.regInts(q_reg, token) + base * quant.act.words,
                        b.reg(s_reg, token) + base,
                        b.regAs(i32, n_reg, token) + base,
                        subs,
                    );
                }
                fn part(x: anytype, b: anytype, item: u32, member: u32) f32 {
                    const token = item / total_per_tok;
                    const idx = item % total_per_tok;
                    const pick = idx / out_rows;
                    const row = idx % out_rows;
                    const expert = b.regInts("moe_topk", token)[pick];
                    const fmt = comptime @TypeOf(b).format(field);
                    const row_bytes = comptime fmt.deviceBytes(in_elems, 1);
                    const weights = b.tensor(field) + (@as(u64, expert) * out_rows + row) * row_bytes;
                    return quant.rows.formatRowPart(
                        fmt,
                        weights,
                        in_elems,
                        x.staged(u32, 0),
                        x.staged(f32, subs * quant.act.words * 4),
                        x.staged(i32, subs * (quant.act.words + 1) * 4),
                        member,
                    );
                }
                fn store(_: anytype, b: anytype, item: u32, total: f32) void {
                    b.reg(out_reg, item / total_per_tok)[item % total_per_tok] = total;
                }
            };
            return .{
                .name = name,
                .lanes = quant.float.row_lanes * per_cta,
                .width = quant.float.row_lanes,
                .items = impl.items,
                .part = impl.part,
                .store = impl.store,
                .output = tap(out_reg),
                .scratch_bytes = prim.stagedBytes(subs),
                .prepare = impl.prepare,
                .own_grid = true,
            };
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

        /// Fused MoE weighted sum + shared expert gate add + HC post-combine
        /// across all 4 streams for column `col`, bit-identical to the 3 phases.
        fn moeFfnTail(b: anytype, token: u32, col: u32) void {
            const down = b.reg("moe_down", token);
            const weights = b.reg("moe_weights", token);
            var moe_sum: f32 = 0;
            for (0..dims.top_k) |pick| {
                moe_sum = @mulAdd(f32, down[pick * width + col], weights[pick], moe_sum);
            }
            const shexp_gate = mathx.sigmoid(b.reg("shexp_g_logit", token)[0]);
            const ffn_val = moe_sum + b.reg("shexp_out", token)[col] * shexp_gate;
            const inject = b.regEntry("hc_inject", token, 1);
            const res = b.reg("res_hc", token);
            inline for (0..dims.hc_mult) |stream| {
                const idx = stream * width + col;
                res[idx] = res[idx] + ffn_val * (2.0 * mathx.sigmoid(inject[stream]));
            }
        }
    };
}

/// Level-0 operations of the output head (`output_hc_*` + `output.weight`).
pub fn HeadOps(comptime dims: family.Dims, comptime max_rows: u32) type {
    const cur_op: Operand = .{ .words = "cur_q", .scales = "cur_s", .sums = "cur_n" };
    return struct {
        /// Level-0 phases of `Head`.
        pub const list: []const desc.Phase =
            hcMix(dims, 0, "output_hc_norm", "output_hc_down", "output_hc_up", false, "result_norm", 0, "result_norm", max_rows, false) ++
            &[_]desc.Phase{
                quantise("head_quant", "result_norm", 0, dims.d_model, cur_op, 0),
                gemv("result_output", "output", dims.vocab, dims.d_model, cur_op, 0, "logits", max_rows),
            };
        /// Level-1 fused phases of `Head`.
        pub const fused: []const desc.Phase = desc.pack(
            hcMixFused(dims, 0, "output_hc_norm", "output_hc_down", "output_hc_up", false, "result_norm", 0, "result_norm", max_rows) ++
                &[_]desc.Phase{
                    quantise("head_quant", "result_norm", 0, dims.d_model, cur_op, 0),
                    gemv("result_output", "output", dims.vocab, dims.d_model, cur_op, 0, "logits", max_rows),
                },
        );
    };
}
