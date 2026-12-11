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
const ops = @import("../ops/root.zig");
const prim = @import("../prim.zig");
const family = @import("root.zig");
const sealkv = @import("sealkv.zig");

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
            // External embeddings (`flag_ext_embd`, #67): leave host-written `embd[token]` intact.
            if ((b.step().flags & 4) != 0 and token_id == 0xffff_ffff) return;
            if (comptime builtin.cpu.arch != .nvptx64) std.debug.assert(token_id < dims.vocab);
            const row_idx: u64 = @min(token_id, dims.vocab - 1);
            const fmt = comptime @TypeOf(b).format("table");
            switch (comptime fmt) {
                .q5_k => {
                    const row_bytes = comptime fmt.deviceBytes(width, 1);
                    const row = b.tensor("table") + row_idx * row_bytes;
                    b.reg("embd", token)[idx] = quant.k_quants.elemQ5(row, width, idx);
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
                const row_ptr = b.tensor(down_field) + @as(u64, row) * comptime fmt.deviceBytes(hc_dim, 1);
                const sq = x.staged(u32, 0);
                const ss = x.staged(f32, slice_subs * quant.act.words * 4);
                if (comptime fmt == .q5_k) {
                    const sn = x.staged(i32, slice_subs * (quant.act.words + 1) * 4);
                    const slice_ptr = row_ptr + @as(u64, split) * comptime fmt.deviceBytes(hc_down_slice, 1);
                    return quant.k_quants.rowPartQ5(slice_ptr, hc_down_slice, sq, ss, sn, member);
                }
                comptime std.debug.assert(fmt == .q8_0);
                // `q8_0_rows`: `hc_dim` i8 weights followed by `hc_dim / 32` f16 scales.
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
    comptime with_combine_split: bool,
    comptime out_reg: []const u8,
    comptime out_entry: u32,
    comptime out_tap: []const u8,
    comptime max_rows: u32,
    comptime last_row_only: bool,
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

    // Single 4-CTA x 128-thread kernel replacing `hc_combine` + `hc_norm_sq` +
    // `hc_norm` + `hc_xn_quant` (zero grid barriers, zero HBM re-reads of
    // `res_hc` or `hc_xn`, 100% bit-exact with `squaresPart` 32-lane butterfly).
    const norm_quant_phase: desc.Phase = blk: {
        const subs_per_stream = width / sub_elems;
        const total_subs = hc_mult * subs_per_stream;
        const sq_off = width * 4;
        const scale_off = sq_off + 32 * 4;
        comptime std.debug.assert(subs_per_stream == 128 and sub_elems == 16);
        const nq_impl = struct {
            fn items(rows: u32) u32 {
                return (if (last_row_only) @as(u32, 1) else rows) * total_subs;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const stream_global = first / subs_per_stream;
                const token = if (comptime last_row_only) b.step().rows - 1 else stream_global / hc_mult;
                const stream = stream_global % hc_mult;
                const sub = x.lane;
                const base_col = sub * sub_elems;
                const res_ptr = b.reg("res_hc", token) + stream * width + base_col;
                const res_space = comptime @typeInfo(@TypeOf(res_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const ResWide = *align(16) addrspace(res_space) @Vector(4, f32);
                const smem_dst = x.staged(@Vector(4, f32), 0) + sub * 4;
                if (comptime with_combine_split) {
                    const p0_ptr = b.reg("block_out_part", token) + base_col;
                    const p1_ptr = b.reg("block_out_part", token) + width + base_col;
                    const p_space = comptime @typeInfo(@TypeOf(p0_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                    const PWide = *align(16) addrspace(p_space) const @Vector(4, f32);
                    const inject_w: @Vector(4, f32) = @splat(2.0 * mathx.fastSigmoid(b.regEntry("hc_inject", token, 0)[stream]));
                    inline for (0..4) |four| {
                        const off = four * 4;
                        const r_slot: ResWide = @ptrCast(@alignCast(res_ptr + off));
                        const b0 = @as(PWide, @ptrCast(@alignCast(p0_ptr + off))).*;
                        const b1 = @as(PWide, @ptrCast(@alignCast(p1_ptr + off))).*;
                        const updated = r_slot.* + (b0 + b1) * inject_w;
                        r_slot.* = updated;
                        smem_dst[four] = updated;
                    }
                } else {
                    const RConst = *align(16) addrspace(res_space) const @Vector(4, f32);
                    inline for (0..4) |four| {
                        smem_dst[four] = @as(RConst, @ptrCast(@alignCast(res_ptr + four * 4))).*;
                    }
                }
            }
            fn prepareAfter(x: anytype, _: anytype, _: u32) void {
                if (x.lane < 32) {
                    const smem_v = x.staged(@Vector(4, f32), 0) + x.lane * 16;
                    var acc: f32 = 0;
                    inline for (0..16) |four| {
                        const vec = smem_v[four];
                        inline for (0..4) |k| acc = @mulAdd(f32, vec[k], vec[k], acc);
                    }
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const total = quant.group.warpSum(32, acc);
                        if (x.lane == 0) x.staged(f32, scale_off)[0] = rmsScale(total, width, dims.norm_eps);
                    } else {
                        const sq_buf = x.staged(f32, sq_off);
                        sq_buf[x.lane] = acc;
                        if (x.lane == 31) {
                            const total = quant.group.sum(32, @ptrCast(sq_buf));
                            x.staged(f32, scale_off)[0] = rmsScale(total, width, dims.norm_eps);
                        }
                    }
                }
            }
            fn run(x: anytype, b: anytype, item: u32) void {
                const token = item / total_subs;
                const sub_global = item % total_subs;
                const stream = sub_global / subs_per_stream;
                const sub = sub_global % subs_per_stream;
                const scale: @Vector(4, f32) = @splat(x.staged(f32, scale_off)[0]);
                const smem_v = x.staged(@Vector(4, f32), 0) + sub * 4;
                const base_idx = stream * width + sub * sub_elems;
                const w_ptr = b.tensor(norm_field) + base_idx;
                const dst_ptr = b.regEntry("hc_xn", token, slot_entry) + base_idx;
                const w_space = comptime @typeInfo(@TypeOf(w_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const dst_space = comptime @typeInfo(@TypeOf(dst_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const WWide = *align(16) addrspace(w_space) const @Vector(4, f32);
                const DWide = *align(16) addrspace(dst_space) @Vector(4, f32);
                var buf: [sub_elems]f32 = undefined;
                inline for (0..4) |four| {
                    const off = four * 4;
                    const w_val = @as(WWide, @ptrCast(@alignCast(w_ptr + off))).*;
                    const val = (smem_v[four] * scale) * w_val;
                    @as(DWide, @ptrCast(@alignCast(dst_ptr + off))).* = val;
                    inline for (0..4) |k| buf[off + k] = val[k];
                }
                quant.act.quantizeSub(
                    quant.rows.act_order,
                    &buf,
                    b.regInts(xn_op.words, token) + sub_global * quant.act.words,
                    &b.reg(xn_op.scales, token)[sub_global],
                    &b.regAs(i32, xn_op.sums, token)[sub_global],
                );
            }
        };
        break :blk .{
            .name = if (with_combine_split) "hc_combine_norm_quant" else "hc_norm_quant",
            .lanes = subs_per_stream,
            .items = nq_impl.items,
            .run = nq_impl.run,
            .scratch_bytes = scale_off + 16,
            .prepare = nq_impl.prepare,
            .prepareAfter = nq_impl.prepareAfter,
            .own_grid = true,
        };
    };

    const hc_down_phase: desc.Phase = blk: {
        // Balance `down_rows = 260` (20 * 13) across 4 splits -> 80 CTAs x 416 threads
        // (<= 82 SMs: 1 single wave, zero 4th-wave tail, 3.25x less SMEM staging).
        const per_cta: u32 = if (max_rows > 1 and down_rows % 13 == 0) 13 else if (max_rows > 1 and down_rows % 16 == 0) 16 else 4;
        comptime std.debug.assert(down_rows % per_cta == 0 and max_rows <= 8);
        const total_per_tok = hc_down_splits * down_rows;
        const staged_bytes = prim.stagedBytes(slice_subs);
        const down_impl = struct {
            fn items(rows: u32) u32 {
                return (if (last_row_only) @as(u32, 1) else rows) * total_per_tok;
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
                const row_ptr = b.tensor(down_field) + @as(u64, row) * comptime fmt.deviceBytes(hc_dim, 1);
                const sq = x.staged(u32, 0);
                const ss = x.staged(f32, slice_subs * quant.act.words * 4);
                if (comptime fmt == .q5_k) {
                    const sn = x.staged(i32, slice_subs * (quant.act.words + 1) * 4);
                    const slice_ptr = row_ptr + @as(u64, split) * comptime fmt.deviceBytes(hc_down_slice, 1);
                    return quant.k_quants.rowPartQ5(slice_ptr, hc_down_slice, sq, ss, sn, member);
                }
                comptime std.debug.assert(fmt == .q8_0);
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
        const down_shared = struct {
            fn items(_: u32) u32 {
                return total_per_tok;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const split = first / down_rows;
                const sub_off = split * slice_subs;
                var words: [max_rows]@TypeOf(b.regInts(xn_op.words, 0)) = undefined;
                var scales: [max_rows]@TypeOf(b.reg(xn_op.scales, 0)) = undefined;
                var sums: [max_rows]@TypeOf(b.regAs(i32, xn_op.sums, 0)) = undefined;
                inline for (0..max_rows) |token| {
                    words[token] = b.regInts(xn_op.words, token) + sub_off * quant.act.words;
                    scales[token] = b.reg(xn_op.scales, token) + sub_off;
                    sums[token] = b.regAs(i32, xn_op.sums, token) + sub_off;
                }
                prim.stageOperands(x, max_rows, staged_bytes, words, scales, sums, slice_subs);
            }
            fn parts(x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
                const split = item / down_rows;
                const row = item % down_rows;
                const fmt = comptime @TypeOf(b).format(down_field);
                const row_ptr = b.tensor(down_field) + @as(u64, row) * comptime fmt.deviceBytes(hc_dim, 1);
                const live = b.step().rows;
                var out: @Vector(4, f32) = @splat(0);
                if (comptime fmt == .q5_k) {
                    const slice_ptr = row_ptr + @as(u64, split) * comptime fmt.deviceBytes(hc_down_slice, 1);
                    const share = quant.k_quants.rowLoadQ5(slice_ptr, hc_down_slice, member);
                    inline for (0..max_rows) |token| {
                        if (token < live) {
                            const sq = x.staged(u32, token * staged_bytes);
                            const ss = x.staged(f32, token * staged_bytes + slice_subs * quant.act.words * 4);
                            const sn = x.staged(i32, token * staged_bytes + slice_subs * (quant.act.words + 1) * 4);
                            out[token] = quant.k_quants.rowUseQ5(hc_down_slice, share, sq, ss, sn, member);
                        }
                    }
                    return out;
                }
                comptime std.debug.assert(fmt == .q8_0);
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
                inline for (0..max_rows) |token| {
                    if (token < live) {
                        const sq = x.staged(u32, token * staged_bytes);
                        const ss = x.staged(f32, token * staged_bytes + slice_subs * quant.act.words * 4);
                        var acc: f32 = 0;
                        inline for (0..most) |turn| {
                            const sub = first_sub + turn;
                            acc = @mulAdd(f32, @floatFromInt(quant.act.subSum(weights[turn], sq + sub * quant.act.words)), weight_scales[turn] * ss[sub], acc);
                        }
                        out[token] = acc;
                    }
                }
                return out;
            }
            fn stores(_: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
                const live = b.step().rows;
                inline for (0..max_rows) |token| {
                    if (token < live) b.reg("hc_lo_inject_part", token)[item] = totals[token];
                }
            }
            fn batchParts(x: anytype, b: anytype, item: u32, member: u32, out_vals: [*]f32) void {
                const split = item / down_rows;
                const row = item % down_rows;
                const fmt = comptime @TypeOf(b).format(down_field);
                const row_ptr = b.tensor(down_field) + @as(u64, row) * comptime fmt.deviceBytes(hc_dim, 1);
                const live = b.step().rows;
                inline for (0..max_rows) |token| out_vals[token] = 0;
                if (comptime fmt == .q5_k) {
                    const slice_ptr = row_ptr + @as(u64, split) * comptime fmt.deviceBytes(hc_down_slice, 1);
                    const share = quant.k_quants.rowLoadQ5(slice_ptr, hc_down_slice, member);
                    inline for (0..max_rows) |token| {
                        if (token < live) {
                            const sq = x.staged(u32, token * staged_bytes);
                            const ss = x.staged(f32, token * staged_bytes + slice_subs * quant.act.words * 4);
                            const sn = x.staged(i32, token * staged_bytes + slice_subs * (quant.act.words + 1) * 4);
                            out_vals[token] = quant.k_quants.rowUseQ5(hc_down_slice, share, sq, ss, sn, member);
                        }
                    }
                    return;
                }
                comptime std.debug.assert(fmt == .q8_0);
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
                inline for (0..max_rows) |token| {
                    if (token < live) {
                        const sq = x.staged(u32, token * staged_bytes);
                        const ss = x.staged(f32, token * staged_bytes + slice_subs * quant.act.words * 4);
                        var acc: f32 = 0;
                        inline for (0..most) |turn| {
                            const sub = first_sub + turn;
                            acc = @mulAdd(f32, @floatFromInt(quant.act.subSum(weights[turn], sq + sub * quant.act.words)), weight_scales[turn] * ss[sub], acc);
                        }
                        out_vals[token] = acc;
                    }
                }
            }
            fn batchStores(_: anytype, b: anytype, item: u32, totals: [*]const f32) void {
                const live = b.step().rows;
                inline for (0..max_rows) |token| {
                    if (token < live) b.reg("hc_lo_inject_part", token)[item] = totals[token];
                }
            }
        };
        if (max_rows > 4) break :blk .{
            .name = "hc_down",
            .lanes = quant.float.row_lanes * per_cta,
            .width = quant.float.row_lanes,
            .items = down_shared.items,
            .sums = max_rows,
            .batchParts = down_shared.batchParts,
            .batchStores = down_shared.batchStores,
            .scratch_bytes = max_rows * staged_bytes,
            .prepare = down_shared.prepare,
            .own_grid = true,
        };
        if (max_rows > 1) break :blk .{
            .name = "hc_down",
            .lanes = quant.float.row_lanes * per_cta,
            .width = quant.float.row_lanes,
            .items = down_shared.items,
            .sums = max_rows,
            .parts = down_shared.parts,
            .stores = down_shared.stores,
            .scratch_bytes = max_rows * staged_bytes,
            .prepare = down_shared.prepare,
            .own_grid = true,
        };
        break :blk .{
            .name = "hc_down",
            .lanes = quant.float.row_lanes * per_cta,
            .width = quant.float.row_lanes,
            .items = down_impl.items,
            .part = down_impl.part,
            .store = down_impl.store,
            .scratch_bytes = staged_bytes,
            .prepare = down_impl.prepare,
            .own_grid = true,
        };
    };

    const hc_gate_mix_phase: desc.Phase = blk: {
        comptime std.debug.assert(hc_mult == 4 and lo_subs == 16 and max_rows <= 8);
        // 16 lanes per column (1 sub-block per lane, zero idle lanes), 16 columns
        // per CTA (= 1 quantisation sub-block of `cur`!) -> 256 threads/CTA x 128
        // CTAs. `stores` stashes the 16 outputs in SMEM and `cta_after` quantises
        // `cur` into `cur_q/s/n`, eliminating `gdn_cur_quant`, `qsa_cur_quant`,
        // `head_quant`, and `cur` quantisation in `moe_topk` (41 launches gone!).
        // When `max_rows > 1`, loads `up_field` (1.72 MB Q6_K) ONCE across all
        // live token rows (`3x` less HBM traffic across 80 calls/pass = -275 MB!).
        const col_width = 16;
        const per_cta = 16;
        const staged_lo = prim.stagedBytes(lo_subs);
        const hc_lo_off = staged_lo;
        comptime std.debug.assert(width % per_cta == 0 and per_cta == sub_elems);
        const mix_impl = struct {
            fn items(rows: u32) u32 {
                return (if (last_row_only) @as(u32, 1) else rows) * width;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const token = first / width;
                const col_start = first % width;
                const down_parts = b.reg("hc_lo_inject_part", token);
                const hc_lo_smem = x.staged(f32, hc_lo_off);
                // All 256 lanes reduce 1 coalesced element each (1 sigmoid/lane!) into SMEM.
                if (x.lane < low_rank) {
                    const idx = x.lane;
                    const sum = (down_parts[idx] + down_parts[down_rows + idx]) + (down_parts[2 * down_rows + idx] + down_parts[3 * down_rows + idx]);
                    const scaled = sum * inv_hc;
                    hc_lo_smem[idx] = scaled * mathx.fastSigmoid(scaled);
                }
                if (comptime with_inject) {
                    if (col_start == 0 and x.lane < hc_mult) {
                        const idx_inj = low_rank + x.lane;
                        const sum = (down_parts[idx_inj] + down_parts[down_rows + idx_inj]) + (down_parts[2 * down_rows + idx_inj] + down_parts[3 * down_rows + idx_inj]);
                        b.regEntry("hc_inject", token, slot_entry)[x.lane] = sum * inv_hc;
                    }
                }
            }
            fn prepareAfter(x: anytype, _: anytype, _: u32) void {
                if (x.lane < lo_subs) {
                    const sub = x.lane;
                    quant.act.quantizeSub(
                        quant.rows.act_order,
                        x.staged(f32, hc_lo_off) + sub * sub_elems,
                        x.staged(u32, 0) + sub * quant.act.words,
                        &x.staged(f32, lo_subs * quant.act.words * 4)[sub],
                        &x.staged(i32, lo_subs * (quant.act.words + 1) * 4)[sub],
                    );
                }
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
                        raws[stream] = quant.q6_k.loadSubQ6(base + @as(u64, row) * row_bytes, low_rank, member);
                    }
                    var out: @Vector(4, f32) = undefined;
                    inline for (0..hc_mult) |stream| {
                        const decoded = quant.q6_k.unpackSubQ6(raws[stream], member);
                        out[stream] = @as(f32, @floatFromInt(quant.act.subSum(decoded.weights, sq + member * quant.act.words))) * (decoded.scale * ss[member]);
                    }
                    return out;
                }
                if (comptime fmt == .q5_k) {
                    const sn = x.staged(i32, lo_subs * (quant.act.words + 1) * 4);
                    var raws: [hc_mult]quant.k_quants.SubQ5 = undefined;
                    inline for (0..hc_mult) |stream| {
                        const row = stream * width + col;
                        raws[stream] = quant.k_quants.loadSubQ5(base + @as(u64, row) * row_bytes, member);
                    }
                    var out: @Vector(4, f32) = undefined;
                    const act_s = ss[member];
                    const act_sum: f32 = @floatFromInt(sn[member]);
                    inline for (0..hc_mult) |stream| {
                        const decoded = quant.k_quants.unpackSubQ5(raws[stream], member);
                        const dot = @as(f32, @floatFromInt(quant.act.subSum(decoded.weights, sq + member * quant.act.words))) * (decoded.scale * act_s);
                        out[stream] = @mulAdd(f32, act_sum, -(decoded.min * act_s), dot);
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
                @compileError("hcMixFused expects Q5_K, Q6_K or Q8_0 up_field, got " ++ @tagName(fmt));
            }
            fn stores(x: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
                const token = item / width;
                const col = item % width;
                const normed = b.regEntry("hc_xn", token, slot_entry);
                var sum: f32 = 0;
                inline for (0..hc_mult) |stream| {
                    sum += normed[stream * width + col] * mathx.fastSigmoid(totals[stream]);
                }
                const out_val = sum * inv_hc;
                b.regEntry(out_reg, token, out_entry)[col] = out_val;
                // Reuse dead `hc_lo_off` SMEM slot for this CTA's 16-element sub-block.
                x.staged(f32, hc_lo_off)[col % sub_elems] = out_val;
            }
            fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                if (x.lane == 0) {
                    const token = first / width;
                    const sub = (first % width) / sub_elems;
                    quant.act.quantizeSub(
                        quant.rows.act_order,
                        x.staged(f32, hc_lo_off),
                        b.regInts("cur_q", token) + sub * quant.act.words,
                        &b.reg("cur_s", token)[sub],
                        &b.regAs(i32, "cur_n", token)[sub],
                    );
                }
            }
        };
        const shared_lo_off = max_rows * staged_lo;
        const mix_shared = struct {
            fn items(_: u32) u32 {
                return width;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const live = b.step().rows;
                inline for (0..max_rows) |token| {
                    if (token < live) {
                        const down_parts = b.reg("hc_lo_inject_part", token);
                        const hc_lo_smem = x.staged(f32, shared_lo_off + token * low_rank * 4);
                        if (x.lane < low_rank) {
                            const idx = x.lane;
                            const sum = (down_parts[idx] + down_parts[down_rows + idx]) + (down_parts[2 * down_rows + idx] + down_parts[3 * down_rows + idx]);
                            const scaled = sum * inv_hc;
                            hc_lo_smem[idx] = scaled * mathx.fastSigmoid(scaled);
                        }
                        if (comptime with_inject) {
                            if (first == 0 and x.lane < hc_mult) {
                                const idx_inj = low_rank + x.lane;
                                const sum = (down_parts[idx_inj] + down_parts[down_rows + idx_inj]) + (down_parts[2 * down_rows + idx_inj] + down_parts[3 * down_rows + idx_inj]);
                                b.regEntry("hc_inject", token, slot_entry)[x.lane] = sum * inv_hc;
                            }
                        }
                    }
                }
            }
            fn prepareAfter(x: anytype, b: anytype, _: u32) void {
                const live = b.step().rows;
                if (x.lane < max_rows * lo_subs) {
                    const token = x.lane / lo_subs;
                    const sub = x.lane % lo_subs;
                    if (token < live) {
                        const tok_words = token * (staged_lo / 4);
                        quant.act.quantizeSub(
                            quant.rows.act_order,
                            x.staged(f32, shared_lo_off) + token * low_rank + sub * sub_elems,
                            x.staged(u32, 0) + tok_words + sub * quant.act.words,
                            &(x.staged(f32, lo_subs * quant.act.words * 4) + tok_words)[sub],
                            &(x.staged(i32, lo_subs * (quant.act.words + 1) * 4) + tok_words)[sub],
                        );
                    }
                }
            }
            fn batchParts(x: anytype, b: anytype, col: u32, member: u32, out: [*]f32) void {
                const live = b.step().rows;
                const fmt = comptime @TypeOf(b).format(up_field);
                const row_bytes = comptime fmt.deviceBytes(low_rank, 1);
                const base = b.tensor(up_field);
                if (comptime fmt == .q6_k) {
                    var raws: [hc_mult]quant.q6_k.SubQ6 = undefined;
                    inline for (0..hc_mult) |stream| {
                        const row = stream * width + col;
                        raws[stream] = quant.q6_k.loadSubQ6(base + @as(u64, row) * row_bytes, low_rank, member);
                    }
                    inline for (0..hc_mult) |stream| {
                        const decoded = quant.q6_k.unpackSubQ6(raws[stream], member);
                        inline for (0..max_rows) |token| {
                            if (token < live) {
                                const sq = x.staged(u32, token * staged_lo);
                                const ss = x.staged(f32, token * staged_lo + lo_subs * quant.act.words * 4);
                                out[token * hc_mult + stream] = @as(f32, @floatFromInt(quant.act.subSum(decoded.weights, sq + member * quant.act.words))) * (decoded.scale * ss[member]);
                            }
                        }
                    }
                    return;
                }
                if (comptime fmt == .q5_k) {
                    var raws: [hc_mult]quant.k_quants.SubQ5 = undefined;
                    inline for (0..hc_mult) |stream| {
                        const row = stream * width + col;
                        raws[stream] = quant.k_quants.loadSubQ5(base + @as(u64, row) * row_bytes, member);
                    }
                    inline for (0..hc_mult) |stream| {
                        const decoded = quant.k_quants.unpackSubQ5(raws[stream], member);
                        inline for (0..max_rows) |token| {
                            if (token < live) {
                                const sq = x.staged(u32, token * staged_lo);
                                const ss = x.staged(f32, token * staged_lo + lo_subs * quant.act.words * 4);
                                const sn = x.staged(i32, token * staged_lo + lo_subs * (quant.act.words + 1) * 4);
                                const act_s = ss[member];
                                const act_sum: f32 = @floatFromInt(sn[member]);
                                const dot = @as(f32, @floatFromInt(quant.act.subSum(decoded.weights, sq + member * quant.act.words))) * (decoded.scale * act_s);
                                out[token * hc_mult + stream] = @mulAdd(f32, act_sum, -(decoded.min * act_s), dot);
                            }
                        }
                    }
                    return;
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
                    inline for (0..hc_mult) |stream| {
                        inline for (0..max_rows) |token| {
                            if (token < live) {
                                const sq = x.staged(u32, token * staged_lo);
                                const ss = x.staged(f32, token * staged_lo + lo_subs * quant.act.words * 4);
                                out[token * hc_mult + stream] = @as(f32, @floatFromInt(quant.act.subSum(weights[stream], sq + member * quant.act.words))) * (scales[stream] * ss[member]);
                            }
                        }
                    }
                    return;
                }
                @compileError("hcMixFused expects Q5_K, Q6_K or Q8_0 up_field, got " ++ @tagName(fmt));
            }
            fn batchStores(x: anytype, b: anytype, col: u32, totals: [*]const f32) void {
                const live = b.step().rows;
                inline for (0..max_rows) |token| {
                    if (token < live) {
                        const normed = b.regEntry("hc_xn", token, slot_entry);
                        var sum: f32 = 0;
                        inline for (0..hc_mult) |stream| {
                            sum += normed[stream * width + col] * mathx.fastSigmoid(totals[token * hc_mult + stream]);
                        }
                        const out_val = sum * inv_hc;
                        b.regEntry(out_reg, token, out_entry)[col] = out_val;
                        // Reuse dead `shared_lo_off` SMEM slot for each token's 16-element sub-block.
                        x.staged(f32, shared_lo_off + token * sub_elems * 4)[col % sub_elems] = out_val;
                    }
                }
            }
            fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                const live = b.step().rows;
                const sub = first / sub_elems;
                inline for (0..max_rows) |token| {
                    if (x.lane == token and token < live) {
                        quant.act.quantizeSub(
                            quant.rows.act_order,
                            x.staged(f32, shared_lo_off + token * sub_elems * 4),
                            b.regInts("cur_q", token) + sub * quant.act.words,
                            &b.reg("cur_s", token)[sub],
                            &b.regAs(i32, "cur_n", token)[sub],
                        );
                    }
                }
            }
        };
        if (max_rows > 1) break :blk .{
            .name = out_tap,
            .lanes = col_width * per_cta,
            .width = col_width,
            .items = mix_shared.items,
            .sums = hc_mult * max_rows,
            .batchParts = mix_shared.batchParts,
            .batchStores = mix_shared.batchStores,
            .scratch_bytes = shared_lo_off + max_rows * low_rank * 4,
            .prepare = mix_shared.prepare,
            .prepareAfter = mix_shared.prepareAfter,
            .ctaAfter = mix_shared.ctaAfter,
            .own_grid = true,
        };
        break :blk .{
            .name = out_tap,
            .lanes = col_width * per_cta,
            .width = col_width,
            .items = mix_impl.items,
            .sums = hc_mult,
            .parts = mix_impl.parts,
            .stores = mix_impl.stores,
            .scratch_bytes = hc_lo_off + low_rank * 4,
            .prepare = mix_impl.prepare,
            .prepareAfter = mix_impl.prepareAfter,
            .ctaAfter = mix_impl.ctaAfter,
            .own_grid = true,
        };
    };

    return &[_]desc.Phase{
        norm_quant_phase,
        hc_down_phase,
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

/// Split-K = 2 staged Q8_0 GEMV for 4096-wide attention output projections
/// (`ssm_out` and `attn_output`): 4096 warps (1024 CTAs x 4 warps, 5 KiB SMEM,
/// 4 sub-blocks/lane) writing two partial halves into `block_out_part`.
/// When `max_rows > 1`, loads weights once across all live token rows.
fn splitK2Q8Gemv(comptime name: []const u8, comptime field: []const u8, comptime out_rows: u32, comptime in_elems: u32, comptime op: Operand, comptime max_rows: u32) desc.Phase {
    const slice = in_elems / 2;
    const slice_subs = slice / quant.act.sub_elems;
    const per_cta = 4;
    const total_per_tok = 2 * out_rows;
    const staged_bytes = prim.stagedBytes(slice_subs);
    comptime std.debug.assert(in_elems % 2 == 0 and out_rows % per_cta == 0 and max_rows <= 8);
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
            const row_ptr = b.tensor(field) + @as(u64, row) * comptime fmt.deviceBytes(in_elems, 1);
            const sq = x.staged(u32, 0);
            const ss = x.staged(f32, slice_subs * quant.act.words * 4);
            if (comptime fmt == .q5_k) {
                const sn = x.staged(i32, slice_subs * (quant.act.words + 1) * 4);
                const slice_ptr = row_ptr + @as(u64, split) * comptime fmt.deviceBytes(slice, 1);
                return quant.k_quants.rowPartQ5(slice_ptr, slice, sq, ss, sn, member);
            }
            comptime std.debug.assert(fmt == .q8_0);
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
    const shared = struct {
        fn items(_: u32) u32 {
            return total_per_tok;
        }
        fn prepare(x: anytype, b: anytype, first: u32) void {
            const split = first / out_rows;
            const sub_off = split * slice_subs;
            var words: [max_rows]@TypeOf(b.regInts(op.words, 0)) = undefined;
            var scales: [max_rows]@TypeOf(b.reg(op.scales, 0)) = undefined;
            var sums: [max_rows]@TypeOf(b.regAs(i32, op.sums, 0)) = undefined;
            inline for (0..max_rows) |token| {
                words[token] = b.regInts(op.words, token) + sub_off * quant.act.words;
                scales[token] = b.reg(op.scales, token) + sub_off;
                sums[token] = b.regAs(i32, op.sums, token) + sub_off;
            }
            prim.stageOperands(x, max_rows, staged_bytes, words, scales, sums, slice_subs);
        }
        fn parts(x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
            const split = item / out_rows;
            const row = item % out_rows;
            const fmt = comptime @TypeOf(b).format(field);
            const row_ptr = b.tensor(field) + @as(u64, row) * comptime fmt.deviceBytes(in_elems, 1);
            const live = b.step().rows;
            var out: @Vector(4, f32) = @splat(0);
            if (comptime fmt == .q5_k) {
                const slice_ptr = row_ptr + @as(u64, split) * comptime fmt.deviceBytes(slice, 1);
                const share = quant.k_quants.rowLoadQ5(slice_ptr, slice, member);
                inline for (0..max_rows) |token| {
                    if (token < live) {
                        const sq = x.staged(u32, token * staged_bytes);
                        const ss = x.staged(f32, token * staged_bytes + slice_subs * quant.act.words * 4);
                        const sn = x.staged(i32, token * staged_bytes + slice_subs * (quant.act.words + 1) * 4);
                        out[token] = quant.k_quants.rowUseQ5(slice, share, sq, ss, sn, member);
                    }
                }
                return out;
            }
            comptime std.debug.assert(fmt == .q8_0);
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
            inline for (0..max_rows) |token| {
                if (token < live) {
                    const sq = x.staged(u32, token * staged_bytes);
                    const ss = x.staged(f32, token * staged_bytes + slice_subs * quant.act.words * 4);
                    var acc: f32 = 0;
                    inline for (0..most) |turn| {
                        const sub = first_sub + turn;
                        acc = @mulAdd(f32, @floatFromInt(quant.act.subSum(weights[turn], sq + sub * quant.act.words)), weight_scales[turn] * ss[sub], acc);
                    }
                    out[token] = acc;
                }
            }
            return out;
        }
        fn stores(_: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
            const live = b.step().rows;
            inline for (0..max_rows) |token| {
                if (token < live) b.reg("block_out_part", token)[item] = totals[token];
            }
        }
        fn batchParts(x: anytype, b: anytype, item: u32, member: u32, out_vals: [*]f32) void {
            const split = item / out_rows;
            const row = item % out_rows;
            const fmt = comptime @TypeOf(b).format(field);
            const row_ptr = b.tensor(field) + @as(u64, row) * comptime fmt.deviceBytes(in_elems, 1);
            const live = b.step().rows;
            inline for (0..max_rows) |token| out_vals[token] = 0;
            if (comptime fmt == .q5_k) {
                const slice_ptr = row_ptr + @as(u64, split) * comptime fmt.deviceBytes(slice, 1);
                const share = quant.k_quants.rowLoadQ5(slice_ptr, slice, member);
                inline for (0..max_rows) |token| {
                    if (token < live) {
                        const sq = x.staged(u32, token * staged_bytes);
                        const ss = x.staged(f32, token * staged_bytes + slice_subs * quant.act.words * 4);
                        const sn = x.staged(i32, token * staged_bytes + slice_subs * (quant.act.words + 1) * 4);
                        out_vals[token] = quant.k_quants.rowUseQ5(slice, share, sq, ss, sn, member);
                    }
                }
                return;
            }
            comptime std.debug.assert(fmt == .q8_0);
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
            inline for (0..max_rows) |token| {
                if (token < live) {
                    const sq = x.staged(u32, token * staged_bytes);
                    const ss = x.staged(f32, token * staged_bytes + slice_subs * quant.act.words * 4);
                    var acc: f32 = 0;
                    inline for (0..most) |turn| {
                        const sub = first_sub + turn;
                        acc = @mulAdd(f32, @floatFromInt(quant.act.subSum(weights[turn], sq + sub * quant.act.words)), weight_scales[turn] * ss[sub], acc);
                    }
                    out_vals[token] = acc;
                }
            }
        }
        fn batchStores(_: anytype, b: anytype, item: u32, totals: [*]const f32) void {
            const live = b.step().rows;
            inline for (0..max_rows) |token| {
                if (token < live) b.reg("block_out_part", token)[item] = totals[token];
            }
        }
    };
    if (max_rows > 4) return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .width = quant.float.row_lanes,
        .items = shared.items,
        .sums = max_rows,
        .batchParts = shared.batchParts,
        .batchStores = shared.batchStores,
        .scratch_bytes = max_rows * staged_bytes,
        .prepare = shared.prepare,
        .own_grid = true,
    };
    if (max_rows > 1) return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .width = quant.float.row_lanes,
        .items = shared.items,
        .sums = max_rows,
        .parts = shared.parts,
        .stores = shared.stores,
        .scratch_bytes = max_rows * staged_bytes,
        .prepare = shared.prepare,
        .own_grid = true,
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .width = quant.float.row_lanes,
        .items = impl.items,
        .part = impl.part,
        .store = impl.store,
        .scratch_bytes = staged_bytes,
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
    const ssm_slots: u32 = cfg.max_rows;
    const ssm_elems: u64 = @as(u64, dims.ssm_dt_rank) * dims.ssm_state_size * dims.ssm_state_size;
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
    const qsa_flash_splits = 32;
    const KvElem = f16;
    const kv_q8: bool = (cfg.kv_format == .q8_0);
    const kv_q4: bool = (cfg.kv_format == .q4_1);
    const idx_i8: bool = kv_q8 or kv_q4;
    const kv_hot_enabled: bool = (!cfg.is_prefill) and (cfg.kv_hot_blocks > 0);
    const kv_hot_sets: u32 = if (kv_hot_enabled) cfg.kv_hot_blocks / 4 else 1;
    const paged: bool = (cfg.max_slots > 1);
    const page_size: u32 = cfg.page_size;
    const page_shift: u5 = comptime std.math.log2_int(u32, page_size);
    const pools_per_page: u32 = page_size / kpool;
    const pool_page_shift: u5 = comptime std.math.log2_int(u32, pools_per_page);
    const max_pages: u32 = (cfg.max_ctx + page_size - 1) / page_size;
    const ple_slot_stride: u64 = @as(u64, hc_dim) * ple_cells;
    const conv_slot_stride: u64 = @as(u64, conv_ch) * conv_cells;
    const idx_raw_ring: u32 = family.idxRawRing(kpool, cfg.max_rows);
    const idx_raw_mask: u32 = idx_raw_ring - 1;
    const idx_raw_slot_stride: u64 = @as(u64, idx_raw_ring) * idx_dim;
    const idx_pool_offset_f32: u64 = @as(u64, cfg.max_slots) * idx_raw_slot_stride;
    const idx_pool_q_offset_bytes: u64 = idx_pool_offset_f32 * @sizeOf(f32);
    const idx_pool_s_offset_f32: u64 = idx_pool_offset_f32 + @as(u64, max_pools) * (idx_dim / 4);
    const q8_sub_elems: u32 = 32;
    const q8_subs_per_head: u32 = qsa_head_dim / q8_sub_elems;
    const q8_head_bytes: usize = qsa_head_dim + q8_subs_per_head * @sizeOf(f16);
    const q8_pos_bytes: u64 = 2 * @as(u64, qsa_n_kv) * q8_head_bytes;
    const q4_head_bytes: usize = sealkv.head_bytes;
    const q4_pos_bytes: u64 = 2 * @as(u64, qsa_n_kv) * q4_head_bytes;
    const kv_hot_pos_bytes: u64 = if (kv_q4) q4_pos_bytes else q8_pos_bytes;
    const kv_hot_block_bytes: u64 = @as(u64, kpool) * kv_hot_pos_bytes;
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
                hcMixFused(dims, 0, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", true, false, "cur", 0, "hc_gate_mix", cfg.max_rows, false) ++
                (switch (cfg.kind) {
                    .delta_net => deltanet_fused_phases,
                    .qsa => qsa_fused_phases,
                }) ++
                hcMixFused(dims, 1, "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up", true, true, "cur", 1, "hc_gate_mix", cfg.max_rows, false) ++
                moe_fused_phases,
        );

        const ple_phases: []const desc.Phase = &.{
            prim.alone(prim.floatGemvShared("ple_key", "ple_key", hc_dim, dims.ple_dim, "ple_embd", 0, "ple_k", null, cfg.max_rows)),
            prim.alone(prim.floatGemvShared("ple_value", "ple_value", width, dims.ple_dim, "ple_embd", 0, "ple_v", null, cfg.max_rows)),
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
            splitK2Q8Gemv("linear_attn_out_part", "ssm_out", width, dims.ssm_d_inner, gdn_op, 1),
            each("linear_attn_out", width, tap("block_out"), sumBlockOutPart),
        };

        const qsa_phases: []const desc.Phase = &.{
            // k-pool indexer: raw key projection + pool update + query projection/norm/RoPE + block selection.
            floatGemv("indexer_k_raw", "indexer_k_proj", idx_dim, width, "cur", 0, "qsa_idx_k_raw", tap("qsa_idx_k_raw")),
            qsaIdxKStoreWarp(),
            floatGemv("qsa_idx_q_raw", "indexer_q_proj", idx_heads * idx_dim, width, "cur", 0, "qsa_idx_q_raw", null),
            byWarp("qsa_idx_q_sq", idx_heads, null, qsaIdxQSqPart, qsaIdxQSqStore),
            each("indexer_q", idx_heads * (idx_dim - rope_half), tap("qsa_idx_q"), qsaIdxQNormRopeItem),
            prim.alone(prim.byWarpSums("qsa_idx_score", max_pools, 4, qsaIdxScoreParts, qsaIdxScoreStore)),
            qsaIdxSelectRadix(dims),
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
            splitK2Q8Gemv("attn_output_part", "attn_output", width, qsa_q_width, qsa_op, 1),
            each("attn_output", width, tap("block_out"), sumBlockOutPart),
        };

        const deltanet_fused_phases: []const desc.Phase = &.{
            prim.gemvSet("gdn_proj", &.{
                .{ .field = "attn_qkv_gate", .rows = qkvz_rows, .entry = 0, .out = "gdn_qkvz" },
                .{ .field = "ssm_beta_alpha", .rows = 2 * n_v_heads, .entry = 0, .out = "gdn_ba" },
            }, width, cur_op, cfg.max_rows),
            gdnConvQkBa(),
            gdnDeltaUpdateSq(),
            splitK2Q8Gemv("linear_attn_out", "ssm_out", width, dims.ssm_d_inner, gdn_op, cfg.max_rows),
        };

        const use_multi_cta_select: bool = (cfg.max_ctx > 32768);
        const qsa_select_phases: []const desc.Phase = if (use_multi_cta_select) &.{
            qsaIdxHistMultiCta(dims),
            qsaIdxFilterMultiCta(dims),
            qsaIdxSelectFinalize(dims),
        } else &.{
            qsaIdxSelectRadix(dims),
        };
        const qsa_fused_pre_select: []const desc.Phase = &[_]desc.Phase{
            prim.alone(floatGemv("indexer_k_raw", "indexer_k_proj", idx_dim, width, "cur", 0, "qsa_idx_k_raw", null)),
            qsaIdxKStoreWarp(),
            prim.alone(prim.floatGemvShared("qsa_idx_q_raw", "indexer_q_proj", idx_heads * idx_dim, width, "cur", 0, "qsa_idx_q_raw", null, cfg.max_rows)),
            qsaIdxQNormRope(),
            qsaIdxScoreGridStride(),
        } ++ qsa_select_phases;
        const qsa_kv_fill_phases: []const desc.Phase = if (kv_hot_enabled) &.{qsaKvFill()} else &.{};
        const qsa_fused_post_select: []const desc.Phase = &.{
            prim.gemvSet("qsa_qkv", &.{
                .{ .field = "attn_q", .rows = qsa_q_full_rows, .entry = 0, .out = "qsa_q_full" },
                .{ .field = "attn_k", .rows = qsa_kv_width, .entry = 0, .out = "qsa_k_raw" },
                .{ .field = "attn_v", .rows = qsa_kv_width, .entry = 0, .out = "qsa_v" },
            }, width, cur_op, cfg.max_rows),
            qsaQkNormRopeKv(),
            qsaFlashSplit(),
            qsaFlashReduce(),
            splitK2Q8Gemv("attn_output", "attn_output", width, qsa_q_width, qsa_op, cfg.max_rows),
        };
        const qsa_fused_phases: []const desc.Phase = qsa_fused_pre_select ++ qsa_kv_fill_phases ++ qsa_fused_post_select;

        const moe_fused_phases: []const desc.Phase = &.{
            routerAndShexpPhase(),
            moeAndShexpGateUpSwiglu(),
            moeAndShexpDown(),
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

        // ---- Multi-client / Paged KV helpers (zero overhead when max_slots == 1) ----

        inline fn isMultiClient(b: anytype) bool {
            if (comptime !paged) return false;
            return (b.step().flags & 1) != 0;
        }

        inline fn rowPos(b: anytype, token: u32) u32 {
            if (comptime paged) {
                if ((b.step().flags & 1) != 0) return b.regInts("row_pos", token)[0];
            }
            return b.step().pos + token;
        }

        inline fn rowRopeDelta(b: anytype, token: u32) u32 {
            if (comptime paged) {
                if ((b.step().flags & 1) != 0) return b.regInts("row_rope_delta", token)[0];
            }
            return b.step().rope_delta;
        }

        inline fn rowRopePos(b: anytype, token: u32) u32 {
            return rowPos(b, token) - rowRopeDelta(b, token);
        }

        inline fn rowSlot(b: anytype, token: u32) u32 {
            if (comptime !paged) return 0;
            if ((b.step().flags & 1) != 0) return b.regInts("row_slot", token)[0];
            return b.regInts("row_slot", 0)[0];
        }

        inline fn rowPrevSlot(b: anytype, token: u32) u32 {
            if (comptime !paged) return 0;
            return b.regInts("row_prev_slot", token)[0];
        }

        const kv_ops = ops.attn.PagedKv(.{
            .n_kv_head = qsa_n_kv,
            .head_dim = qsa_head_dim,
            .paged = paged,
            .max_pages = max_pages,
            .page_shift = page_shift,
            .pool_page_shift = pool_page_shift,
            .sink_tokens = sealkv.sink_tokens,
            .q8_sub_elems = q8_sub_elems,
        });

        inline fn physPos(b: anytype, slot: u32, pos: u32) u32 {
            return kv_ops.physPos(b, slot, pos);
        }

        inline fn physPool(b: anytype, slot: u32, pool_idx: u32) u32 {
            return kv_ops.physPool(b, slot, pool_idx);
        }

        const elastic_vram: bool = cfg.elastic_vram;

        inline fn expertRow(
            b: anytype,
            comptime field: []const u8,
            expert: u32,
            row: u32,
            comptime exp_rows: u32,
            comptime row_bytes: u64,
        ) @TypeOf(b.tensor(field)) {
            return ops.moe.expertRow(b, field, expert, row, exp_rows, row_bytes, elastic_vram);
        }

        inline fn logMoePick(b: anytype, token: u32, pick: u32, expert: u32) void {
            ops.moe.logMoePick(b, token, pick, expert, 40, cfg.max_rows, dims.top_k, elastic_vram);
        }

        inline fn encodeSelCell(b: anytype, slot: u32, logical_pos: u32) u32 {
            if (comptime paged and kv_q4) {
                if (logical_pos < sealkv.sink_tokens) return 0x8000_0000 | logical_pos;
            }
            return physPos(b, slot, logical_pos);
        }

        // ---- QSA (Qwen Sparse Attention + k-pool indexer + IMRoPE) ---------

        inline fn qsaKeys(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return kv_ops.keys(KvElem, b, pos);
        }

        inline fn qsaValues(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return kv_ops.values(KvElem, b, pos);
        }

        /// Byte pointer to one Q8_0 K head (`256 x i8` followed by `8 x f16` scales = 272 B, 16-byte aligned).
        inline fn qsaKeyHeadQ8(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return kv_ops.keyHeadQ8(b, pos, kv_head);
        }

        /// Byte pointer to one Q8_0 V head (`256 x i8` followed by `8 x f16` scales = 272 B, 16-byte aligned).
        inline fn qsaValHeadQ8(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return kv_ops.valHeadQ8(b, pos, kv_head);
        }

        /// Byte pointer to one SealKV `q4_1` K head (`128 B` nibbles + `32 B` f16x2 params = 160 B).
        inline fn qsaKeyHeadQ4(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return kv_ops.keyHeadQ4(b, pos, kv_head);
        }

        /// Byte pointer to one SealKV `q4_1` V head (`128 B` nibbles + `32 B` f16x2 params = 160 B).
        inline fn qsaValHeadQ4(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return kv_ops.valHeadQ4(b, pos, kv_head);
        }

        /// Rotated F16 sink buffer pointer for K (`pos < sealkv.sink_tokens`, VRAM-resident).
        inline fn qsaSinkKeys(b: anytype, slot: u32, pos: u32) @TypeOf(b.stateAs(KvElem, "kv_sink")) {
            return kv_ops.sinkKeys(KvElem, b, slot, pos);
        }

        /// Rotated F16 sink buffer pointer for V (`pos < sealkv.sink_tokens`, VRAM-resident).
        inline fn qsaSinkValues(b: anytype, slot: u32, pos: u32) @TypeOf(b.stateAs(KvElem, "kv_sink")) {
            return kv_ops.sinkValues(KvElem, b, slot, pos);
        }

        inline fn q8HeadScalesPtr(head_ptr: anytype) [*]align(16) addrspace(@typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic) f16 {
            return kv_ops.q8HeadScalesPtr(head_ptr);
        }

        inline fn q8HeadScalesConst(head_ptr: anytype) [*]align(16) addrspace(@typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic) const f16 {
            return kv_ops.q8HeadScalesConst(head_ptr);
        }

        inline fn quantI8(val: f32, inv_scale: f32) i8 {
            return kv_ops.quantI8(val, inv_scale);
        }

        inline fn pack4I8(v0: i8, v1: i8, v2: i8, v3: i8) u32 {
            return @bitCast([4]i8{ v0, v1, v2, v3 });
        }

        inline fn shflIdx(val: u32, src_lane: u32) u32 {
            return asm volatile ("shfl.sync.idx.b32 %[out], %[in], %[src], 0x1f, 0xffffffff;"
                : [out] "=r" (-> u32),
                : [in] "r" (val),
                  [src] "r" (src_lane),
            );
        }

        inline fn shflBflyF32(val: f32, mask: u32) f32 {
            const bits: u32 = @bitCast(val);
            const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                : [out] "=r" (-> u32),
                : [in] "r" (bits),
                  [mask] "r" (mask),
            );
            return @bitCast(other);
        }

        inline fn shflBflyU32(val: u32, mask: u32) u32 {
            return asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                : [out] "=r" (-> u32),
                : [in] "r" (val),
                  [mask] "r" (mask),
            );
        }

        inline fn imma16832Acc(
            c0: *i32,
            c1: *i32,
            c2: *i32,
            c3: *i32,
            a0: u32,
            a1: u32,
            a2: u32,
            a3: u32,
            b0: u32,
            b1: u32,
        ) void {
            var d0: i32 = undefined;
            var d1: i32 = undefined;
            var d2: i32 = undefined;
            var d3: i32 = undefined;
            asm volatile ("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
                : [d0] "=r" (d0),
                  [d1] "=r" (d1),
                  [d2] "=r" (d2),
                  [d3] "=r" (d3),
                : [a0] "r" (a0),
                  [a1] "r" (a1),
                  [a2] "r" (a2),
                  [a3] "r" (a3),
                  [b0] "r" (b0),
                  [b1] "r" (b1),
                  [c0] "r" (c0.*),
                  [c1] "r" (c1.*),
                  [c2] "r" (c2.*),
                  [c3] "r" (c3.*),
            );
            c0.* = d0;
            c1.* = d1;
            c2.* = d2;
            c3.* = d3;
        }

        inline fn storeQ8SubBlock(src: anytype, head_ptr: anytype, sub: u32) void {
            kv_ops.storeQ8SubBlock(src, head_ptr, sub);
        }

        inline fn loadQ8Elem(head_ptr: anytype, dim: u32) f32 {
            return kv_ops.loadQ8Elem(head_ptr, dim);
        }

        /// Warp-parallel k-pool indexer key store: 1 CTA x 32 lanes (4 strided
        /// dims per lane, zero cross-lane dependencies, parallel RMSNorm + RoPE).
        /// Raw keys live in a tiny rollback-safe ring (`idx_raw_ring` slots);
        /// pooled keys are stored in FP32 (default) or `int8 + f32 scale` (`kv_q8`).
        fn qsaIdxKStoreWarp() desc.Phase {
            comptime std.debug.assert(idx_dim == 128 and rope_half == quant.float.row_lanes);
            const impl = struct {
                fn items(_: u32) u32 {
                    return quant.float.row_lanes;
                }
                fn run(_: anytype, b: anytype, item: u32) void {
                    const live = b.step().rows;
                    const buf = b.state("idx_k");
                    const norm_w = b.tensor("indexer_k_norm");
                    const inv_pool: f32 = 1.0 / @as(f32, @floatFromInt(kpool));
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const member = item;
                        var token: u32 = 0;
                        while (token < live) : (token += 1) {
                            const pos = rowPos(b, token);
                            const slot = rowSlot(b, token);
                            const raw_base = buf + (if (comptime paged) @as(u64, slot) * idx_raw_slot_stride else 0);
                            const raw_dst = raw_base + @as(u64, pos & idx_raw_mask) * idx_dim;
                            const src = b.reg("qsa_idx_k_raw", token);
                            var cur: [4]f32 = undefined;
                            inline for (0..4) |grp| {
                                const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                                const val = src[dim];
                                cur[grp] = val;
                                raw_dst[dim] = val;
                            }
                            if ((pos + 1) % kpool != 0) continue;

                            const blk_idx = pos / kpool;
                            const blk_start = blk_idx * kpool;
                            const phys_blk = physPool(b, slot, blk_idx);
                            var avgs: [4]f32 = undefined;
                            var sum_sq: f32 = 0;
                            inline for (0..4) |grp| {
                                const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                                var avg: f32 = 0;
                                inline for (0..kpool - 1) |off| {
                                    avg += raw_base[@as(u64, (blk_start + @as(u32, @intCast(off))) & idx_raw_mask) * idx_dim + dim];
                                }
                                avg = (avg + cur[grp]) * inv_pool;
                                avgs[grp] = avg;
                                sum_sq = @mulAdd(f32, avg, avg, sum_sq);
                            }
                            const total = quant.group.warpSum(quant.float.row_lanes, sum_sq);
                            const scale = rmsScale(total, idx_dim, dims.norm_eps);
                            const pos_f: f32 = @floatFromInt(blk_start - rowRopeDelta(b, token));
                            const trig = mathx.sinCos(pos_f * inv_freqs[member]);
                            const val0 = avgs[0] * scale * norm_w[member];
                            const val1 = avgs[1] * scale * norm_w[member + rope_half];
                            const out0 = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                            const out1 = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
                            const out2 = avgs[2] * scale * norm_w[2 * quant.float.row_lanes + member];
                            const out3 = avgs[3] * scale * norm_w[3 * quant.float.row_lanes + member];

                            if (comptime idx_i8) {
                                const local_max = @max(@max(@abs(out0), @abs(out1)), @max(@abs(out2), @abs(out3)));
                                const blk_max = quant.group.warpMax(quant.float.row_lanes, local_max);
                                const p_scale: f32 = blk_max * (1.0 / 127.0);
                                const inv_p: f32 = if (blk_max > 0.0) 127.0 / blk_max else 0.0;
                                const pool_q = b.stateAs(i8, "idx_k") + idx_pool_q_offset_bytes + @as(u64, phys_blk) * idx_dim;
                                pool_q[member] = quantI8(out0, inv_p);
                                pool_q[member + rope_half] = quantI8(out1, inv_p);
                                pool_q[2 * quant.float.row_lanes + member] = quantI8(out2, inv_p);
                                pool_q[3 * quant.float.row_lanes + member] = quantI8(out3, inv_p);
                                if (member == 0) buf[idx_pool_s_offset_f32 + phys_blk] = p_scale;
                            } else {
                                const pool_dst = buf + idx_pool_offset_f32 + @as(u64, phys_blk) * idx_dim;
                                pool_dst[member] = out0;
                                pool_dst[member + rope_half] = out1;
                                pool_dst[2 * quant.float.row_lanes + member] = out2;
                                pool_dst[3 * quant.float.row_lanes + member] = out3;
                            }
                        }
                    } else if (item == 0) {
                        var token: u32 = 0;
                        while (token < live) : (token += 1) {
                            const pos = rowPos(b, token);
                            const slot = rowSlot(b, token);
                            const raw_base = buf + (if (comptime paged) @as(u64, slot) * idx_raw_slot_stride else 0);
                            const raw_dst = raw_base + @as(u64, pos & idx_raw_mask) * idx_dim;
                            const src = b.reg("qsa_idx_k_raw", token);
                            for (0..idx_dim) |dim| raw_dst[dim] = src[dim];
                            if ((pos + 1) % kpool != 0) continue;

                            const blk_idx = pos / kpool;
                            const blk_start = blk_idx * kpool;
                            const phys_blk = physPool(b, slot, blk_idx);
                            var tmp: [idx_dim]f32 = undefined;
                            var parts: [quant.float.row_lanes]f32 = undefined;
                            for (0..quant.float.row_lanes) |member| {
                                var sum_sq: f32 = 0;
                                inline for (0..4) |grp| {
                                    const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + @as(u32, @intCast(member));
                                    var avg: f32 = 0;
                                    inline for (0..kpool) |off| {
                                        avg += raw_base[@as(u64, (blk_start + @as(u32, @intCast(off))) & idx_raw_mask) * idx_dim + dim];
                                    }
                                    avg *= inv_pool;
                                    tmp[dim] = avg;
                                    sum_sq = @mulAdd(f32, avg, avg, sum_sq);
                                }
                                parts[member] = sum_sq;
                            }
                            const total = quant.group.sum(quant.float.row_lanes, &parts);
                            const scale = rmsScale(total, idx_dim, dims.norm_eps);
                            const pos_f: f32 = @floatFromInt(blk_start - rowRopeDelta(b, token));
                            var max_abs: f32 = 0.0;
                            for (0..quant.float.row_lanes) |member| {
                                const trig = mathx.sinCos(pos_f * inv_freqs[member]);
                                const val0 = tmp[member] * scale * norm_w[member];
                                const val1 = tmp[member + rope_half] * scale * norm_w[member + rope_half];
                                const out0 = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                                const out1 = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
                                tmp[member] = out0;
                                tmp[member + rope_half] = out1;
                                max_abs = @max(max_abs, @max(@abs(out0), @abs(out1)));
                                inline for (2..4) |grp| {
                                    const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + @as(u32, @intCast(member));
                                    const out_g = tmp[dim] * scale * norm_w[dim];
                                    tmp[dim] = out_g;
                                    max_abs = @max(max_abs, @abs(out_g));
                                }
                            }
                            if (comptime idx_i8) {
                                const p_scale: f32 = max_abs * (1.0 / 127.0);
                                const inv_p: f32 = if (max_abs > 0.0) 127.0 / max_abs else 0.0;
                                const pool_q = b.stateAs(i8, "idx_k") + idx_pool_q_offset_bytes + @as(u64, phys_blk) * idx_dim;
                                for (0..idx_dim) |dim| pool_q[dim] = quantI8(tmp[dim], inv_p);
                                buf[idx_pool_s_offset_f32 + phys_blk] = p_scale;
                            } else {
                                const pool_dst = buf + idx_pool_offset_f32 + @as(u64, phys_blk) * idx_dim;
                                for (0..idx_dim) |dim| pool_dst[dim] = tmp[dim];
                            }
                        }
                    }
                }
            };
            return .{
                .name = "qsa_idx_k_store",
                .lanes = quant.float.row_lanes,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        /// Single 4-CTA x 32-thread fused indexer Q RMSNorm + RoPE (zero global
        /// barriers, bit-identical to `qsa_idx_q_sq + indexer_q`).
        fn qsaIdxQNormRope() desc.Phase {
            comptime std.debug.assert(idx_dim == 128 and rope_half == quant.float.row_lanes);
            const impl = struct {
                fn after(b: anytype, token: u32, head: u32, member: u32, total: f32) void {
                    const src = b.reg("qsa_idx_q_raw", token) + head * idx_dim;
                    const dst = b.reg("qsa_idx_q", token) + head * idx_dim;
                    const scale = rmsScale(total, idx_dim, dims.norm_eps);
                    const norm_w = b.tensor("indexer_q_norm");
                    const pos_f: f32 = @floatFromInt(rowRopePos(b, token));
                    const trig = mathx.sinCos(pos_f * inv_freqs[member]);
                    const val0 = src[member] * scale * norm_w[member];
                    const val1 = src[member + rope_half] * scale * norm_w[member + rope_half];
                    dst[member] = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                    dst[member + rope_half] = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
                    inline for (2..4) |grp| {
                        const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                        dst[dim] = src[dim] * scale * norm_w[dim];
                    }
                }
            };
            var phase = prim.alone(prim.byWarpThen("qsa_idx_q_norm_rope", idx_heads, null, qsaIdxQSqPart, deltaNoStore, impl.after));
            phase.lanes = quant.float.row_lanes;
            return phase;
        }

        /// Single 18-CTA x 32-thread fused QSA Q/K/V prep (16 Q heads + 2 KV
        /// heads, zero global barriers): splits gate, applies head RMSNorm +
        /// IMRoPE, and writes F16 KV cache, bit-identical to `gate_reshaped..6`.
        fn qsaQkNormRopeKv() desc.Phase {
            comptime std.debug.assert(qsa_head_dim == 256 and rope_half == quant.float.row_lanes);
            if (comptime kv_q4) return qsaQkNormRopeKvSeal4();
            const impl = struct {
                fn part(b: anytype, token: u32, item: u32, member: u32) f32 {
                    if (item < qsa_n_head) {
                        const head = item;
                        const full = b.reg("qsa_q_full", token) + head * (2 * qsa_head_dim);
                        const gate_src = full + qsa_head_dim + member * 8;
                        const gate_dst = b.reg("qsa_gate", token) + head * qsa_head_dim + member * 8;
                        const src_space = comptime @typeInfo(@TypeOf(gate_src)).pointer.attrs.@"addrspace" orelse .generic;
                        const dst_space = comptime @typeInfo(@TypeOf(gate_dst)).pointer.attrs.@"addrspace" orelse .generic;
                        const R4 = *align(16) addrspace(src_space) const @Vector(4, f32);
                        const W4 = *align(16) addrspace(dst_space) @Vector(4, f32);
                        @as(W4, @ptrCast(@alignCast(gate_dst))).* = @as(R4, @ptrCast(@alignCast(gate_src))).*;
                        @as(W4, @ptrCast(@alignCast(gate_dst + 4))).* = @as(R4, @ptrCast(@alignCast(gate_src + 4))).*;
                        return squaresPart(full, qsa_head_dim, member);
                    }
                    const kv_head = item - qsa_n_head;
                    const pos = rowPos(b, token);
                    const p_pos = physPos(b, rowSlot(b, token), pos);
                    const v_src = b.reg("qsa_v", token) + kv_head * qsa_head_dim + member * 8;
                    const v_src_space = comptime @typeInfo(@TypeOf(v_src)).pointer.attrs.@"addrspace" orelse .generic;
                    const R4 = *align(16) addrspace(v_src_space) const @Vector(4, f32);
                    if (comptime kv_q8) {
                        const v_head = qsaValHeadQ8(b, p_pos, kv_head);
                        if (comptime builtin.cpu.arch == .nvptx64) {
                            const v_lo = @as(R4, @ptrCast(@alignCast(v_src))).*;
                            const v_hi = @as(R4, @ptrCast(@alignCast(v_src + 4))).*;
                            var local_max: f32 = 0.0;
                            inline for (0..4) |lane| {
                                local_max = @max(local_max, @max(@abs(v_lo[lane]), @abs(v_hi[lane])));
                            }
                            const blk_max = quant.group.warpMax(4, local_max);
                            const v_scale: f32 = blk_max * (1.0 / 127.0);
                            const inv_s: f32 = if (blk_max > 0.0) 127.0 / blk_max else 0.0;
                            var qv: @Vector(8, i8) = undefined;
                            inline for (0..4) |lane| qv[lane] = quantI8(v_lo[lane], inv_s);
                            inline for (0..4) |lane| qv[lane + 4] = quantI8(v_hi[lane], inv_s);
                            const dst_space = comptime @typeInfo(@TypeOf(v_head)).pointer.attrs.@"addrspace" orelse .generic;
                            const W8 = *align(8) addrspace(dst_space) @Vector(8, i8);
                            @as(W8, @ptrCast(@alignCast(v_head + member * 8))).* = qv;
                            if ((member & 3) == 0) q8HeadScalesPtr(v_head)[member >> 2] = @floatCast(v_scale);
                        } else if (member == 0) {
                            const full_v = b.reg("qsa_v", token) + kv_head * qsa_head_dim;
                            for (0..q8_subs_per_head) |sub| storeQ8SubBlock(full_v, v_head, @intCast(sub));
                        }
                    } else {
                        const v_dst = qsaValues(b, p_pos) + kv_head * qsa_head_dim + member * 8;
                        const v_dst_space = comptime @typeInfo(@TypeOf(v_dst)).pointer.attrs.@"addrspace" orelse .generic;
                        const W4 = *align(8) addrspace(v_dst_space) @Vector(4, KvElem);
                        const lo: @Vector(4, KvElem) = @floatCast(@as(R4, @ptrCast(@alignCast(v_src))).*);
                        const hi: @Vector(4, KvElem) = @floatCast(@as(R4, @ptrCast(@alignCast(v_src + 4))).*);
                        @as(W4, @ptrCast(@alignCast(v_dst))).* = lo;
                        @as(W4, @ptrCast(@alignCast(v_dst + 4))).* = hi;
                    }
                    return squaresPart(b.reg("qsa_k_raw", token) + kv_head * qsa_head_dim, qsa_head_dim, member);
                }
                fn after(b: anytype, token: u32, item: u32, member: u32, total: f32) void {
                    const pos = rowPos(b, token);
                    const p_pos = physPos(b, rowSlot(b, token), pos);
                    const pos_f: f32 = @floatFromInt(rowRopePos(b, token));
                    const trig = mathx.sinCos(pos_f * inv_freqs[member]);
                    const scale = rmsScale(total, qsa_head_dim, dims.norm_eps);
                    if (item < qsa_n_head) {
                        const head = item;
                        const src = b.reg("qsa_q_full", token) + head * (2 * qsa_head_dim);
                        const dst = b.reg("qsa_q", token) + head * qsa_head_dim;
                        const norm_w = b.tensor("attn_q_norm");
                        const val0 = src[member] * scale * norm_w[member];
                        const val1 = src[member + rope_half] * scale * norm_w[member + rope_half];
                        dst[member] = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                        dst[member + rope_half] = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
                        inline for (2..8) |grp| {
                            const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                            dst[dim] = src[dim] * scale * norm_w[dim];
                        }
                    } else {
                        const kv_head = item - qsa_n_head;
                        const src = b.reg("qsa_k_raw", token) + kv_head * qsa_head_dim;
                        const dst_k = b.reg("qsa_k", token) + kv_head * qsa_head_dim;
                        const norm_w = b.tensor("attn_k_norm");
                        const val0 = src[member] * scale * norm_w[member];
                        const val1 = src[member + rope_half] * scale * norm_w[member + rope_half];
                        const rot0 = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                        const rot1 = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
                        dst_k[member] = rot0;
                        dst_k[member + rope_half] = rot1;
                        if (comptime kv_q8) {
                            const k_head = qsaKeyHeadQ8(b, p_pos, kv_head);
                            if (comptime builtin.cpu.arch == .nvptx64) {
                                const k_qs: [*]addrspace(@typeInfo(@TypeOf(k_head)).pointer.attrs.@"addrspace" orelse .generic) i8 = @ptrCast(k_head);
                                const k_scales = q8HeadScalesPtr(k_head);
                                const max0 = quant.group.warpMax(quant.float.row_lanes, @abs(rot0));
                                const inv0: f32 = if (max0 > 0.0) 127.0 / max0 else 0.0;
                                k_qs[member] = quantI8(rot0, inv0);
                                if (member == 0) k_scales[0] = @floatCast(max0 * (1.0 / 127.0));

                                const max1 = quant.group.warpMax(quant.float.row_lanes, @abs(rot1));
                                const inv1: f32 = if (max1 > 0.0) 127.0 / max1 else 0.0;
                                k_qs[rope_half + member] = quantI8(rot1, inv1);
                                if (member == 0) k_scales[1] = @floatCast(max1 * (1.0 / 127.0));

                                inline for (2..8) |grp| {
                                    const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                                    const normed = src[dim] * scale * norm_w[dim];
                                    dst_k[dim] = normed;
                                    const max_g = quant.group.warpMax(quant.float.row_lanes, @abs(normed));
                                    const inv_g: f32 = if (max_g > 0.0) 127.0 / max_g else 0.0;
                                    k_qs[dim] = quantI8(normed, inv_g);
                                    if (member == 0) k_scales[grp] = @floatCast(max_g * (1.0 / 127.0));
                                }
                            } else {
                                inline for (2..8) |grp| {
                                    const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                                    dst_k[dim] = src[dim] * scale * norm_w[dim];
                                }
                                if (member == quant.float.row_lanes - 1) {
                                    for (0..q8_subs_per_head) |sub| storeQ8SubBlock(dst_k, k_head, @intCast(sub));
                                }
                            }
                        } else {
                            const kv_dst = qsaKeys(b, p_pos) + kv_head * qsa_head_dim;
                            kv_dst[member] = @floatCast(rot0);
                            kv_dst[member + rope_half] = @floatCast(rot1);
                            inline for (2..8) |grp| {
                                const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                                const normed = src[dim] * scale * norm_w[dim];
                                dst_k[dim] = normed;
                                kv_dst[dim] = @floatCast(normed);
                            }
                        }
                    }
                }
            };
            var phase = prim.alone(prim.byWarpThen("qsa_qk_norm_rope_kv", qsa_n_head + qsa_n_kv, null, impl.part, deltaNoStore, impl.after));
            phase.lanes = quant.float.row_lanes;
            return phase;
        }

        /// SealKV 4-bit QSA Q/K/V prep (`kv_format == .q4_1`, 18 CTAs x 32 threads):
        /// splits gate, applies head RMSNorm + IMRoPE, runs register-level `RHT256`
        /// via warp butterflies, writes exact rotated F16 into VRAM `kv_sink` for
        /// `pos < 16`, and quantizes rotated K/V into 160-byte `q4_1` heads.
        fn qsaQkNormRopeKvSeal4() desc.Phase {
            comptime std.debug.assert(qsa_head_dim == 256 and rope_half == quant.float.row_lanes);
            const total_heads = qsa_n_head + qsa_n_kv;
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * total_heads * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    const warp = item_lane / quant.float.row_lanes;
                    const member = item_lane % quant.float.row_lanes;
                    const token = warp / total_heads;
                    const item = warp % total_heads;
                    const pos = rowPos(b, token);
                    const slot = rowSlot(b, token);
                    const p_pos = physPos(b, slot, pos);
                    const pos_f: f32 = @floatFromInt(rowRopePos(b, token));
                    const smem = x.staged(f32, 0);

                    if (comptime builtin.cpu.arch == .nvptx64) {
                        if (item < qsa_n_head) {
                            const head = item;
                            const full = b.reg("qsa_q_full", token) + head * (2 * qsa_head_dim);
                            const gate_src = full + qsa_head_dim + member * 8;
                            const gate_dst = b.reg("qsa_gate", token) + head * qsa_head_dim + member * 8;
                            const src_space = comptime @typeInfo(@TypeOf(gate_src)).pointer.attrs.@"addrspace" orelse .generic;
                            const dst_space = comptime @typeInfo(@TypeOf(gate_dst)).pointer.attrs.@"addrspace" orelse .generic;
                            const R4 = *align(16) addrspace(src_space) const @Vector(4, f32);
                            const W4 = *align(16) addrspace(dst_space) @Vector(4, f32);
                            @as(W4, @ptrCast(@alignCast(gate_dst))).* = @as(R4, @ptrCast(@alignCast(gate_src))).*;
                            @as(W4, @ptrCast(@alignCast(gate_dst + 4))).* = @as(R4, @ptrCast(@alignCast(gate_src + 4))).*;

                            const sq = squaresPart(full, qsa_head_dim, member);
                            const total = quant.group.warpSum(quant.float.row_lanes, sq);
                            const scale = rmsScale(total, qsa_head_dim, dims.norm_eps);
                            const norm_w = b.tensor("attn_q_norm");
                            const trig = mathx.sinCos(pos_f * inv_freqs[member]);
                            const val0 = full[member] * scale * norm_w[member];
                            const val1 = full[member + rope_half] * scale * norm_w[member + rope_half];
                            smem[member] = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                            smem[member + rope_half] = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
                            inline for (2..8) |grp| {
                                const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                                smem[dim] = full[dim] * scale * norm_w[dim];
                            }
                            asm volatile ("bar.warp.sync 0xffffffff;");

                            var q_vec: [8]f32 = undefined;
                            inline for (0..8) |off| q_vec[off] = smem[member * 8 + off];
                            sealkv.rht256Warp(&q_vec, member);
                            const q_dst = b.reg("qsa_q", token) + head * qsa_head_dim + member * 8;
                            const q_dst_space = comptime @typeInfo(@TypeOf(q_dst)).pointer.attrs.@"addrspace" orelse .generic;
                            const QW4 = *align(16) addrspace(q_dst_space) @Vector(4, f32);
                            @as(QW4, @ptrCast(@alignCast(q_dst))).* = .{ q_vec[0], q_vec[1], q_vec[2], q_vec[3] };
                            @as(QW4, @ptrCast(@alignCast(q_dst + 4))).* = .{ q_vec[4], q_vec[5], q_vec[6], q_vec[7] };
                        } else {
                            const kv_head = item - qsa_n_head;
                            // 1. V head: load contiguous, RHT256, store sink F16 (if pos < 16) + q4_1.
                            const v_src = b.reg("qsa_v", token) + kv_head * qsa_head_dim + member * 8;
                            const v_src_space = comptime @typeInfo(@TypeOf(v_src)).pointer.attrs.@"addrspace" orelse .generic;
                            const R4 = *align(16) addrspace(v_src_space) const @Vector(4, f32);
                            const v_lo = @as(R4, @ptrCast(@alignCast(v_src))).*;
                            const v_hi = @as(R4, @ptrCast(@alignCast(v_src + 4))).*;
                            var v_vec: [8]f32 = .{ v_lo[0], v_lo[1], v_lo[2], v_lo[3], v_hi[0], v_hi[1], v_hi[2], v_hi[3] };
                            sealkv.rht256Warp(&v_vec, member);
                            if (pos < sealkv.sink_tokens) {
                                const sink_v = qsaSinkValues(b, slot, pos) + kv_head * qsa_head_dim + member * 8;
                                const sink_space = comptime @typeInfo(@TypeOf(sink_v)).pointer.attrs.@"addrspace" orelse .generic;
                                const SW8 = *align(16) addrspace(sink_space) @Vector(8, KvElem);
                                var f16_v: @Vector(8, KvElem) = undefined;
                                inline for (0..8) |off| f16_v[off] = @floatCast(v_vec[off]);
                                @as(SW8, @ptrCast(@alignCast(sink_v))).* = f16_v;
                            }
                            sealkv.storeQ4HeadWarp(&v_vec, qsaValHeadQ4(b, p_pos, kv_head), member);

                            // 2. K head: RMSNorm + IMRoPE -> SMEM -> RHT256 -> sink F16 + q4_1.
                            const k_src = b.reg("qsa_k_raw", token) + kv_head * qsa_head_dim;
                            const sq = squaresPart(k_src, qsa_head_dim, member);
                            const total = quant.group.warpSum(quant.float.row_lanes, sq);
                            const scale = rmsScale(total, qsa_head_dim, dims.norm_eps);
                            const norm_w = b.tensor("attn_k_norm");
                            const trig = mathx.sinCos(pos_f * inv_freqs[member]);
                            const val0 = k_src[member] * scale * norm_w[member];
                            const val1 = k_src[member + rope_half] * scale * norm_w[member + rope_half];
                            smem[member] = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                            smem[member + rope_half] = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
                            inline for (2..8) |grp| {
                                const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                                smem[dim] = k_src[dim] * scale * norm_w[dim];
                            }
                            asm volatile ("bar.warp.sync 0xffffffff;");

                            var k_vec: [8]f32 = undefined;
                            inline for (0..8) |off| k_vec[off] = smem[member * 8 + off];
                            sealkv.rht256Warp(&k_vec, member);
                            if (pos < sealkv.sink_tokens) {
                                const sink_k = qsaSinkKeys(b, slot, pos) + kv_head * qsa_head_dim + member * 8;
                                const sink_space = comptime @typeInfo(@TypeOf(sink_k)).pointer.attrs.@"addrspace" orelse .generic;
                                const SW8 = *align(16) addrspace(sink_space) @Vector(8, KvElem);
                                var f16_k: @Vector(8, KvElem) = undefined;
                                inline for (0..8) |off| f16_k[off] = @floatCast(k_vec[off]);
                                @as(SW8, @ptrCast(@alignCast(sink_k))).* = f16_k;
                            }
                            sealkv.storeQ4HeadWarp(&k_vec, qsaKeyHeadQ4(b, p_pos, kv_head), member);
                        }
                    } else if (member == 0) {
                        if (item < qsa_n_head) {
                            const head = item;
                            const full = b.reg("qsa_q_full", token) + head * (2 * qsa_head_dim);
                            const gate_dst = b.reg("qsa_gate", token) + head * qsa_head_dim;
                            for (0..qsa_head_dim) |dim| gate_dst[dim] = full[qsa_head_dim + dim];
                            var sq_parts: [quant.float.row_lanes]f32 = undefined;
                            for (0..quant.float.row_lanes) |m| sq_parts[m] = squaresPart(full, qsa_head_dim, @intCast(m));
                            const scale = rmsScale(quant.group.sum(quant.float.row_lanes, &sq_parts), qsa_head_dim, dims.norm_eps);
                            const norm_w = b.tensor("attn_q_norm");
                            var q_tmp: [qsa_head_dim]f32 = undefined;
                            for (0..rope_half) |m| {
                                const trig = mathx.sinCos(pos_f * inv_freqs[m]);
                                const v0 = full[m] * scale * norm_w[m];
                                const v1 = full[m + rope_half] * scale * norm_w[m + rope_half];
                                q_tmp[m] = @mulAdd(f32, v0, trig.cos, -v1 * trig.sin);
                                q_tmp[m + rope_half] = @mulAdd(f32, v0, trig.sin, v1 * trig.cos);
                            }
                            for (rope_dims..qsa_head_dim) |dim| q_tmp[dim] = full[dim] * scale * norm_w[dim];
                            sealkv.rht256Cpu(&q_tmp);
                            const q_dst = b.reg("qsa_q", token) + head * qsa_head_dim;
                            for (0..qsa_head_dim) |dim| q_dst[dim] = q_tmp[dim];
                        } else {
                            const kv_head = item - qsa_n_head;
                            var v_tmp: [qsa_head_dim]f32 = undefined;
                            const v_src = b.reg("qsa_v", token) + kv_head * qsa_head_dim;
                            for (0..qsa_head_dim) |dim| v_tmp[dim] = v_src[dim];
                            sealkv.rht256Cpu(&v_tmp);
                            if (pos < sealkv.sink_tokens) {
                                const sink_v = qsaSinkValues(b, slot, pos) + kv_head * qsa_head_dim;
                                for (0..qsa_head_dim) |dim| sink_v[dim] = @floatCast(v_tmp[dim]);
                            }
                            sealkv.storeQ4HeadCpu(&v_tmp, qsaValHeadQ4(b, p_pos, kv_head));

                            const k_src = b.reg("qsa_k_raw", token) + kv_head * qsa_head_dim;
                            var sq_parts: [quant.float.row_lanes]f32 = undefined;
                            for (0..quant.float.row_lanes) |m| sq_parts[m] = squaresPart(k_src, qsa_head_dim, @intCast(m));
                            const scale = rmsScale(quant.group.sum(quant.float.row_lanes, &sq_parts), qsa_head_dim, dims.norm_eps);
                            const norm_w = b.tensor("attn_k_norm");
                            var k_tmp: [qsa_head_dim]f32 = undefined;
                            for (0..rope_half) |m| {
                                const trig = mathx.sinCos(pos_f * inv_freqs[m]);
                                const v0 = k_src[m] * scale * norm_w[m];
                                const v1 = k_src[m + rope_half] * scale * norm_w[m + rope_half];
                                k_tmp[m] = @mulAdd(f32, v0, trig.cos, -v1 * trig.sin);
                                k_tmp[m + rope_half] = @mulAdd(f32, v0, trig.sin, v1 * trig.cos);
                            }
                            for (rope_dims..qsa_head_dim) |dim| k_tmp[dim] = k_src[dim] * scale * norm_w[dim];
                            sealkv.rht256Cpu(&k_tmp);
                            if (pos < sealkv.sink_tokens) {
                                const sink_k = qsaSinkKeys(b, slot, pos) + kv_head * qsa_head_dim;
                                for (0..qsa_head_dim) |dim| sink_k[dim] = @floatCast(k_tmp[dim]);
                            }
                            sealkv.storeQ4HeadCpu(&k_tmp, qsaKeyHeadQ4(b, p_pos, kv_head));
                        }
                    }
                }
            };
            return .{
                .name = "qsa_qk_norm_rope_kv",
                .lanes = quant.float.row_lanes,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = qsa_head_dim * @sizeOf(f32),
                .own_grid = true,
            };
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
                const pos_f: f32 = @floatFromInt(rowRopePos(b, token));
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

        /// Warp-parallel k-pool indexer scoring: 1 warp per pool reads 128 elements
        /// (FP32 128-bit or INT8 32-bit + shared scale) and dots against all 4 indexer Q heads.
        fn qsaIdxScoreParts(b: anytype, token: u32, pool_idx: u32, member: u32) @Vector(4, f32) {
            const pos = rowPos(b, token);
            const n_pools = (pos + 1) / kpool;
            var out: @Vector(4, f32) = @splat(0);
            if (n_pools <= max_top_pools or pool_idx >= n_pools) return out;

            const p_pool = physPool(b, rowSlot(b, token), pool_idx);
            const buf = b.state("idx_k");
            const q_base = b.reg("qsa_idx_q", token);
            const q_space = comptime @typeInfo(@TypeOf(q_base)).pointer.attrs.@"addrspace" orelse .generic;

            if (comptime idx_i8) {
                const key_ptr = b.stateAs(i8, "idx_k") + idx_pool_q_offset_bytes + @as(u64, p_pool) * idx_dim + member * 4;
                const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const key_i8 = @as(*align(4) addrspace(key_space) const @Vector(4, i8), @ptrCast(@alignCast(key_ptr))).*;
                const p_scale = buf[idx_pool_s_offset_f32 + p_pool];
                inline for (0..idx_heads) |head| {
                    const q_ptr = q_base + head * idx_dim + member * 4;
                    const q_vec = @as(*align(16) addrspace(q_space) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                    var acc: f32 = 0;
                    inline for (0..4) |lane| acc = @mulAdd(f32, q_vec[lane], @as(f32, @floatFromInt(key_i8[lane])), acc);
                    out[head] = acc * p_scale;
                }
            } else {
                const key_ptr = buf + idx_pool_offset_f32 + @as(u64, p_pool) * idx_dim + member * 4;
                const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const key_vec = @as(*align(16) addrspace(key_space) const @Vector(4, f32), @ptrCast(@alignCast(key_ptr))).*;
                inline for (0..idx_heads) |head| {
                    const q_ptr = q_base + head * idx_dim + member * 4;
                    const q_vec = @as(*align(16) addrspace(q_space) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                    var acc: f32 = 0;
                    inline for (0..4) |lane| acc = @mulAdd(f32, q_vec[lane], key_vec[lane], acc);
                    out[head] = acc;
                }
            }
            return out;
        }

        fn qsaIdxScoreStore(b: anytype, token: u32, pool_idx: u32, totals: @Vector(4, f32)) void {
            const pos = rowPos(b, token);
            const n_pools = (pos + 1) / kpool;
            if (n_pools <= max_top_pools or pool_idx >= n_pools) return;
            var total: f32 = 0;
            inline for (0..idx_heads) |head| {
                if (totals[head] > 0.0) total += totals[head];
            }
            b.reg("qsa_idx_scores", token)[pool_idx] = total * idx_scale;
        }

        /// Parallel exact top-512 pool selection by rank count (strict total
        /// order on `(score, -pool_idx)`): each winning pool writes its 4 KV
        /// cell indices directly to `qsa_sel_cells[rank * 4 ..]` with zero
        /// contention or serial scan.
        /// Grid-stride k-pool indexer scoring on 164 CTAs x 256 threads (1,312 warps
        /// across all 82 SMs of sm_86). Loads the 4 indexer Q heads ONCE into
        /// registers per warp and loops over `pool_idx`, eliminating 32,768 empty
        /// CTAs at short contexts while saturating HBM bandwidth at 256k-1M ctx.
        fn qsaIdxScoreGridStride() desc.Phase {
            const ctas: u32 = 164;
            const warps_per_cta: u32 = 8;
            const lanes: u32 = warps_per_cta * quant.float.row_lanes; // 256
            const total_warps: u32 = ctas * warps_per_cta; // 1312
            const q_row_floats: u32 = idx_heads * idx_dim; // 512
            const q_row_quads: u32 = q_row_floats / 4; // 128
            const q_row_bytes: usize = q_row_floats * @sizeOf(f32); // 2048 B
            const padded_rows: u32 = ((cfg.max_rows + 3) / 4) * 4;
            const q_i8_bytes: usize = padded_rows * idx_heads * idx_dim;
            comptime std.debug.assert(q_row_quads <= lanes and cfg.max_rows <= 8);

            // Multi-row shared `idx_k` scan:
            // - Solo (`!isMultiClient`) + `idx_i8`: quantizes `qsa_idx_q[0..live]` into
            //   XOR-swizzled `i8` SMEM and scans `idx_k` in 8-pool warp blocks via
            //   `IMMA.16832` INT8 Tensor Cores (60x fewer shuffles, coalesced 8-float
            //   writes to `qsa_idx_scores`, zero `I2F` conversions).
            // - Multi-client (`isMultiClient`) or F16 KV: stages `qsa_idx_q[0..live]` in
            //   F32 SMEM with CoW physical-pool dedup.
            const shared_impl = struct {
                fn items(_: u32) u32 {
                    return ctas * lanes;
                }
                inline fn maxPoolsLive(b: anytype, live: u32) u32 {
                    if (comptime !paged) return (b.step().pos + live) / kpool;
                    if (!isMultiClient(b)) return (b.step().pos + live) / kpool;
                    var m: u32 = 0;
                    inline for (0..cfg.max_rows) |token| {
                        if (token < live) {
                            const np = (rowPos(b, @intCast(token)) + 1) / kpool;
                            if (np > m) m = np;
                        }
                    }
                    return m;
                }
                fn prepare(x: anytype, b: anytype, _: u32) void {
                    const live = b.step().rows;
                    if (maxPoolsLive(b, live) <= max_top_pools) return;
                    if (comptime builtin.cpu.arch == .nvptx64 and idx_i8) {
                        if (!isMultiClient(b)) {
                            comptime std.debug.assert(idx_heads == 4 and idx_dim == 128);
                            const warp_in_cta: u32 = x.lane / quant.float.row_lanes;
                            const member: u32 = x.lane % quant.float.row_lanes;
                            const total_q_rows: u32 = live * idx_heads;
                            const padded_q_rows: u32 = ((live + 3) / 4) * 16;
                            const smem_q = x.staged(u32, 0);
                            const smem_s = x.staged(f32, q_i8_bytes);
                            var q_row: u32 = warp_in_cta;
                            while (q_row < total_q_rows) : (q_row += warps_per_cta) {
                                const tok = q_row >> 2;
                                const head = q_row & 3;
                                const src = b.reg("qsa_idx_q", tok) + head * idx_dim + member * 4;
                                const s_space = comptime @typeInfo(@TypeOf(src)).pointer.attrs.@"addrspace" orelse .generic;
                                const v = @as(*align(16) addrspace(s_space) const @Vector(4, f32), @ptrCast(@alignCast(src))).*;
                                const lmax = @max(@max(@abs(v[0]), @abs(v[1])), @max(@abs(v[2]), @abs(v[3])));
                                const max_abs = quant.group.warpMax(quant.float.row_lanes, lmax);
                                const inv_s: f32 = if (max_abs > 0.0) 127.0 / max_abs else 0.0;
                                const packed_w = pack4I8(
                                    quantI8(v[0], inv_s),
                                    quantI8(v[1], inv_s),
                                    quantI8(v[2], inv_s),
                                    quantI8(v[3], inv_s),
                                );
                                const swiz = (q_row & 7) * 4;
                                smem_q[q_row * 32 + (member ^ swiz)] = packed_w;
                                if (member == 0) smem_s[q_row] = max_abs * (1.0 / 127.0);
                            }
                            if (padded_q_rows > total_q_rows) {
                                var p_row: u32 = total_q_rows + x.lane;
                                while (p_row < padded_q_rows) : (p_row += x.lanes) {
                                    smem_s[p_row] = 0.0;
                                }
                            }
                            return;
                        }
                    }
                    if (x.lane < q_row_quads) {
                        const q_smem = x.staged(@Vector(4, f32), 0);
                        inline for (0..cfg.max_rows) |token| {
                            if (token < live) {
                                const q_ptr = b.reg("qsa_idx_q", token) + x.lane * 4;
                                const q_space = comptime @typeInfo(@TypeOf(q_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                q_smem[token * q_row_quads + x.lane] = @as(*align(16) addrspace(q_space) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                            }
                        }
                    }
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    const live = b.step().rows;
                    const max_pools_live = maxPoolsLive(b, live);
                    if (max_pools_live <= max_top_pools) return;
                    const cta = item / lanes;

                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const warp = x.lane / quant.float.row_lanes;
                        const lane = x.lane % quant.float.row_lanes;
                        const warp_id = cta * warps_per_cta + warp;
                        const buf = b.state("idx_k");

                        if (comptime idx_i8) {
                            if (!isMultiClient(b)) {
                                const slot = rowSlot(b, 0);
                                const pos0 = b.step().pos;
                                const n_tg: u32 = (live + 3) / 4;
                                const group_id: u32 = lane >> 2;
                                const tid: u32 = lane & 3;
                                const swiz_gid: u32 = group_id * 4;
                                const smem_q = x.staged(u32, 0);
                                const smem_s = x.staged(f32, q_i8_bytes);
                                const k_base_ptr = b.stateAs(i8, "idx_k") + idx_pool_q_offset_bytes;
                                const k_space = comptime @typeInfo(@TypeOf(k_base_ptr)).pointer.attrs.@"addrspace" orelse .generic;

                                var pool_base: u32 = warp_id * 8;
                                while (pool_base < max_pools_live) : (pool_base += total_warps * 8) {
                                    const my_pool = pool_base + group_id;
                                    var b0: [4]u32 = @splat(0);
                                    var b1: [4]u32 = @splat(0);
                                    var my_ps: f32 = 0.0;
                                    if (my_pool < max_pools_live) {
                                        const p_pool = if (comptime paged) physPool(b, slot, my_pool) else my_pool;
                                        const kp = k_base_ptr + @as(u64, p_pool) * idx_dim;
                                        const ku32 = @as([*]align(4) addrspace(k_space) const u32, @ptrCast(@alignCast(kp)));
                                        inline for (0..4) |ks| {
                                            b0[ks] = ku32[ks * 8 + tid];
                                            b1[ks] = ku32[ks * 8 + 4 + tid];
                                        }
                                        my_ps = buf[idx_pool_s_offset_f32 + p_pool];
                                    }
                                    const ps0: f32 = @bitCast(shflIdx(@bitCast(my_ps), (2 * tid) * 4));
                                    const ps1: f32 = @bitCast(shflIdx(@bitCast(my_ps), (2 * tid + 1) * 4));

                                    var tg: u32 = 0;
                                    while (tg < n_tg) : (tg += 1) {
                                        const row_base = tg * 16;
                                        const r_lo = row_base + group_id;
                                        const r_hi = r_lo + 8;
                                        var acc0: i32 = 0;
                                        var acc1: i32 = 0;
                                        var acc2: i32 = 0;
                                        var acc3: i32 = 0;
                                        inline for (0..4) |ks| {
                                            const w_lo = (ks * 8 + tid) ^ swiz_gid;
                                            const w_hi = (ks * 8 + 4 + tid) ^ swiz_gid;
                                            const a0 = smem_q[r_lo * 32 + w_lo];
                                            const a1 = smem_q[r_hi * 32 + w_lo];
                                            const a2 = smem_q[r_lo * 32 + w_hi];
                                            const a3 = smem_q[r_hi * 32 + w_hi];
                                            imma16832Acc(&acc0, &acc1, &acc2, &acc3, a0, a1, a2, a3, b0[ks], b1[ks]);
                                        }

                                        const qs_lo = smem_s[r_lo];
                                        const qs_hi = smem_s[r_hi];
                                        var s0: f32 = @max(@as(f32, 0.0), @as(f32, @floatFromInt(acc0)) * (qs_lo * ps0));
                                        var s1: f32 = @max(@as(f32, 0.0), @as(f32, @floatFromInt(acc1)) * (qs_lo * ps1));
                                        var s2: f32 = @max(@as(f32, 0.0), @as(f32, @floatFromInt(acc2)) * (qs_hi * ps0));
                                        var s3: f32 = @max(@as(f32, 0.0), @as(f32, @floatFromInt(acc3)) * (qs_hi * ps1));

                                        s0 += shflBflyF32(s0, 4);
                                        s0 += shflBflyF32(s0, 8);
                                        s1 += shflBflyF32(s1, 4);
                                        s1 += shflBflyF32(s1, 8);
                                        s2 += shflBflyF32(s2, 4);
                                        s2 += shflBflyF32(s2, 8);
                                        s3 += shflBflyF32(s3, 4);
                                        s3 += shflBflyF32(s3, 8);

                                        if ((group_id & 3) == 0) {
                                            const t_lo = tg * 4 + (group_id >> 2);
                                            const t_hi = t_lo + 2;
                                            const col0 = pool_base + 2 * tid;
                                            const col1 = col0 + 1;
                                            if (t_lo < live) {
                                                const np = (pos0 + t_lo + 1) / kpool;
                                                if (np > max_top_pools) {
                                                    const dst = b.reg("qsa_idx_scores", t_lo);
                                                    if (col0 < np) dst[col0] = s0 * idx_scale;
                                                    if (col1 < np) dst[col1] = s1 * idx_scale;
                                                }
                                            }
                                            if (t_hi < live) {
                                                const np = (pos0 + t_hi + 1) / kpool;
                                                if (np > max_top_pools) {
                                                    const dst = b.reg("qsa_idx_scores", t_hi);
                                                    if (col0 < np) dst[col0] = s2 * idx_scale;
                                                    if (col1 < np) dst[col1] = s3 * idx_scale;
                                                }
                                            }
                                        }
                                    }
                                }
                                return;
                            }
                        }

                        if (warp_id >= max_pools_live) return;
                        const q_smem = x.staged(@Vector(4, f32), 0);
                        var n_pools_tok: [cfg.max_rows]u32 = @splat(0);
                        var slots_tok: [cfg.max_rows]u32 = @splat(0);
                        inline for (0..cfg.max_rows) |token| {
                            if (token < live) {
                                n_pools_tok[token] = (rowPos(b, @intCast(token)) + 1) / kpool;
                                slots_tok[token] = rowSlot(b, @intCast(token));
                            }
                        }

                        var pool_idx: u32 = warp_id;
                        while (pool_idx < max_pools_live) : (pool_idx += total_warps) {
                            if (comptime !paged) {
                                if (comptime idx_i8) {
                                    const key_ptr = b.stateAs(i8, "idx_k") + idx_pool_q_offset_bytes + @as(u64, pool_idx) * idx_dim + lane * 4;
                                    const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                    const key_i8 = @as(*align(4) addrspace(key_space) const @Vector(4, i8), @ptrCast(@alignCast(key_ptr))).*;
                                    const k_f: @Vector(4, f32) = .{
                                        @floatFromInt(key_i8[0]),
                                        @floatFromInt(key_i8[1]),
                                        @floatFromInt(key_i8[2]),
                                        @floatFromInt(key_i8[3]),
                                    };
                                    const p_scale = buf[idx_pool_s_offset_f32 + pool_idx];
                                    inline for (0..cfg.max_rows) |token| {
                                        if (token < live) {
                                            const n_pools_t = n_pools_tok[token];
                                            if (n_pools_t > max_top_pools and pool_idx < n_pools_t) {
                                                var total: f32 = 0;
                                                inline for (0..idx_heads) |head| {
                                                    const qv = q_smem[token * q_row_quads + head * (idx_dim / 4) + lane];
                                                    var acc: f32 = 0;
                                                    inline for (0..4) |li| acc = @mulAdd(f32, qv[li], k_f[li], acc);
                                                    const h_sum = quant.group.warpSum(quant.float.row_lanes, acc * p_scale);
                                                    if (h_sum > 0.0) total += h_sum;
                                                }
                                                if (lane == 0) b.reg("qsa_idx_scores", token)[pool_idx] = total * idx_scale;
                                            }
                                        }
                                    }
                                } else {
                                    const key_ptr = buf + idx_pool_offset_f32 + @as(u64, pool_idx) * idx_dim + lane * 4;
                                    const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                    const key_vec = @as(*align(16) addrspace(key_space) const @Vector(4, f32), @ptrCast(@alignCast(key_ptr))).*;
                                    inline for (0..cfg.max_rows) |token| {
                                        if (token < live) {
                                            const n_pools_t = n_pools_tok[token];
                                            if (n_pools_t > max_top_pools and pool_idx < n_pools_t) {
                                                var total: f32 = 0;
                                                inline for (0..idx_heads) |head| {
                                                    const qv = q_smem[token * q_row_quads + head * (idx_dim / 4) + lane];
                                                    var acc: f32 = 0;
                                                    inline for (0..4) |li| acc = @mulAdd(f32, qv[li], key_vec[li], acc);
                                                    const h_sum = quant.group.warpSum(quant.float.row_lanes, acc);
                                                    if (h_sum > 0.0) total += h_sum;
                                                }
                                                if (lane == 0) b.reg("qsa_idx_scores", token)[pool_idx] = total * idx_scale;
                                            }
                                        }
                                    }
                                }
                            } else {
                                // Paged multi-client / solo CoW-dedup scan: group active rows
                                // sharing the same physical pool and load `idx_k[target_pool]` ONCE.
                                var p_pools: [cfg.max_rows]u32 = @splat(0);
                                var rem_mask: u32 = 0;
                                inline for (0..cfg.max_rows) |token| {
                                    if (token < live and n_pools_tok[token] > max_top_pools and pool_idx < n_pools_tok[token]) {
                                        p_pools[token] = physPool(b, slots_tok[token], pool_idx);
                                        rem_mask |= (@as(u32, 1) << @intCast(token));
                                    }
                                }
                                while (rem_mask != 0) {
                                    const first_tok: u32 = @ctz(rem_mask);
                                    var target_pool: u32 = 0;
                                    inline for (0..cfg.max_rows) |ti| {
                                        if (ti == first_tok) target_pool = p_pools[ti];
                                    }
                                    if (comptime idx_i8) {
                                        const key_ptr = b.stateAs(i8, "idx_k") + idx_pool_q_offset_bytes + @as(u64, target_pool) * idx_dim + lane * 4;
                                        const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                        const key_i8 = @as(*align(4) addrspace(key_space) const @Vector(4, i8), @ptrCast(@alignCast(key_ptr))).*;
                                        const k_f: @Vector(4, f32) = .{
                                            @floatFromInt(key_i8[0]),
                                            @floatFromInt(key_i8[1]),
                                            @floatFromInt(key_i8[2]),
                                            @floatFromInt(key_i8[3]),
                                        };
                                        const p_scale = buf[idx_pool_s_offset_f32 + target_pool];
                                        inline for (0..cfg.max_rows) |token| {
                                            const bit: u32 = @as(u32, 1) << @intCast(token);
                                            if ((rem_mask & bit) != 0 and p_pools[token] == target_pool) {
                                                rem_mask &= ~bit;
                                                var total: f32 = 0;
                                                inline for (0..idx_heads) |head| {
                                                    const qv = q_smem[token * q_row_quads + head * (idx_dim / 4) + lane];
                                                    var acc: f32 = 0;
                                                    inline for (0..4) |li| acc = @mulAdd(f32, qv[li], k_f[li], acc);
                                                    const h_sum = quant.group.warpSum(quant.float.row_lanes, acc * p_scale);
                                                    if (h_sum > 0.0) total += h_sum;
                                                }
                                                if (lane == 0) b.reg("qsa_idx_scores", token)[pool_idx] = total * idx_scale;
                                            }
                                        }
                                    } else {
                                        const key_ptr = buf + idx_pool_offset_f32 + @as(u64, target_pool) * idx_dim + lane * 4;
                                        const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                        const key_vec = @as(*align(16) addrspace(key_space) const @Vector(4, f32), @ptrCast(@alignCast(key_ptr))).*;
                                        inline for (0..cfg.max_rows) |token| {
                                            const bit: u32 = @as(u32, 1) << @intCast(token);
                                            if ((rem_mask & bit) != 0 and p_pools[token] == target_pool) {
                                                rem_mask &= ~bit;
                                                var total: f32 = 0;
                                                inline for (0..idx_heads) |head| {
                                                    const qv = q_smem[token * q_row_quads + head * (idx_dim / 4) + lane];
                                                    var acc: f32 = 0;
                                                    inline for (0..4) |li| acc = @mulAdd(f32, qv[li], key_vec[li], acc);
                                                    const h_sum = quant.group.warpSum(quant.float.row_lanes, acc);
                                                    if (h_sum > 0.0) total += h_sum;
                                                }
                                                if (lane == 0) b.reg("qsa_idx_scores", token)[pool_idx] = total * idx_scale;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        if (cta != 0 or item % lanes != 0) return;
                        inline for (0..cfg.max_rows) |token| {
                            if (token < live) {
                                const n_pools_t = (rowPos(b, @intCast(token)) + 1) / kpool;
                                if (n_pools_t > max_top_pools) {
                                    for (0..n_pools_t) |pi| {
                                        const pool_idx: u32 = @intCast(pi);
                                        var totals: @Vector(4, f32) = @splat(0);
                                        for (0..quant.float.row_lanes) |m| {
                                            totals += qsaIdxScoreParts(b, @intCast(token), pool_idx, @intCast(m));
                                        }
                                        qsaIdxScoreStore(b, @intCast(token), pool_idx, totals);
                                    }
                                }
                            }
                        }
                    }
                }
            };
            if (cfg.max_rows > 1) return .{
                .name = "qsa_idx_score",
                .lanes = lanes,
                .items = shared_impl.items,
                .prepare = shared_impl.prepare,
                .run = shared_impl.run,
                .scratch_bytes = cfg.max_rows * q_row_bytes,
                .own_grid = true,
            };
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * ctas * lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    const cta_global = item / lanes;
                    const token = cta_global / ctas;
                    const cta = cta_global % ctas;
                    const pos = rowPos(b, token);
                    const slot = rowSlot(b, token);
                    const n_pools = (pos + 1) / kpool;
                    if (n_pools <= max_top_pools) return;

                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const warp = x.lane / quant.float.row_lanes;
                        const lane = x.lane % quant.float.row_lanes;
                        const warp_id = cta * warps_per_cta + warp;
                        if (warp_id >= n_pools) return;

                        const q_base = b.reg("qsa_idx_q", token);
                        const q_space = comptime @typeInfo(@TypeOf(q_base)).pointer.attrs.@"addrspace" orelse .generic;
                        var q_reg: [idx_heads]@Vector(4, f32) = undefined;
                        inline for (0..idx_heads) |head| {
                            const q_ptr = q_base + head * idx_dim + lane * 4;
                            q_reg[head] = @as(*align(16) addrspace(q_space) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                        }

                        const buf = b.state("idx_k");
                        const scores = b.reg("qsa_idx_scores", token);
                        var pool_idx: u32 = warp_id;
                        while (pool_idx < n_pools) : (pool_idx += total_warps) {
                            const p_pool = physPool(b, slot, pool_idx);
                            var total: f32 = 0;
                            if (comptime idx_i8) {
                                const key_ptr = b.stateAs(i8, "idx_k") + idx_pool_q_offset_bytes + @as(u64, p_pool) * idx_dim + lane * 4;
                                const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                const key_i8 = @as(*align(4) addrspace(key_space) const @Vector(4, i8), @ptrCast(@alignCast(key_ptr))).*;
                                const k_f: @Vector(4, f32) = .{
                                    @floatFromInt(key_i8[0]),
                                    @floatFromInt(key_i8[1]),
                                    @floatFromInt(key_i8[2]),
                                    @floatFromInt(key_i8[3]),
                                };
                                const p_scale = buf[idx_pool_s_offset_f32 + p_pool];
                                inline for (0..idx_heads) |head| {
                                    const qv = q_reg[head];
                                    var acc: f32 = 0;
                                    inline for (0..4) |li| acc = @mulAdd(f32, qv[li], k_f[li], acc);
                                    const h_sum = quant.group.warpSum(quant.float.row_lanes, acc * p_scale);
                                    if (h_sum > 0.0) total += h_sum;
                                }
                            } else {
                                const key_ptr = buf + idx_pool_offset_f32 + @as(u64, p_pool) * idx_dim + lane * 4;
                                const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                const key_vec = @as(*align(16) addrspace(key_space) const @Vector(4, f32), @ptrCast(@alignCast(key_ptr))).*;
                                inline for (0..idx_heads) |head| {
                                    const qv = q_reg[head];
                                    var acc: f32 = 0;
                                    inline for (0..4) |li| acc = @mulAdd(f32, qv[li], key_vec[li], acc);
                                    const h_sum = quant.group.warpSum(quant.float.row_lanes, acc);
                                    if (h_sum > 0.0) total += h_sum;
                                }
                            }
                            if (lane == 0) scores[pool_idx] = total * idx_scale;
                        }
                    } else {
                        if (cta != 0 or item % lanes != 0) return;
                        for (0..n_pools) |pi| {
                            const pool_idx: u32 = @intCast(pi);
                            var totals: @Vector(4, f32) = @splat(0);
                            for (0..quant.float.row_lanes) |m| {
                                totals += qsaIdxScoreParts(b, token, pool_idx, @intCast(m));
                            }
                            qsaIdxScoreStore(b, token, pool_idx, totals);
                        }
                    }
                }
            };
            return .{
                .name = "qsa_idx_score",
                .lanes = lanes,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        inline fn qsaFloatKey(raw: f32) u32 {
            const v: f32 = if (raw == 0.0) 0.0 else raw;
            const u: u32 = @bitCast(v);
            return if ((u & 0x8000_0000) != 0) ~u else (u ^ 0x8000_0000);
        }

        /// Stage 1 of multi-CTA bit-exact radix top-512 (64 CTAs x 256 threads):
        /// builds the 11-bit MSB histogram in parallel across 64 SMs, merges into
        /// `qsa_idx_hist`, and the last CTA finds `(thresh_b0, gt0)` and resets
        /// `qsa_idx_hist` for the next layer.
        fn qsaIdxHistMultiCta(comptime d: family.Dims) desc.Phase {
            const kpool_c: u32 = d.compress_ratio;
            const max_top_c: u32 = d.indexer_top_k / kpool_c; // 512
            const ctas: u32 = 64;
            const lanes: u32 = 256;
            const hist_bins: u32 = 2048;
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * ctas * lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    const cta_global = item / lanes;
                    const token = cta_global / ctas;
                    const cta = cta_global % ctas;
                    const pos = rowPos(b, token);
                    const slot = rowSlot(b, token);
                    const n_vis = pos + 1;
                    const n_pools = n_vis / kpool_c;
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const tid = x.lane;
                    if (n_pools <= max_top_c) {
                        if (cta == 0) {
                            const sel_cells = b.regInts("qsa_sel_cells", token);
                            var cell = tid;
                            while (cell < n_vis) : (cell += lanes) sel_cells[cell] = encodeSelCell(b, slot, cell);
                            if (tid == 0) b.regInts("qsa_sel_count", token)[0] = n_vis;
                        }
                        return;
                    }

                    const scores = b.reg("qsa_idx_scores", token);
                    const g_hist = b.regInts("qsa_idx_hist", token);
                    const g_meta = b.regInts("qsa_idx_meta", token);
                    const l_hist: [*]align(16) addrspace(.shared) u32 = @ptrCast(@alignCast(x.scratch));

                    var bi = tid;
                    while (bi < hist_bins) : (bi += lanes) l_hist[bi] = 0;
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                    // Vectorized `LDG.E.128` histogram scan + register `zero_cnt`
                    // (eliminates ~70-85% of SMEM atomic contention on bin 1024; 100% bit-exact).
                    const sc_space = comptime @typeInfo(@TypeOf(scores)).pointer.attrs.@"addrspace" orelse .generic;
                    const n_quads = n_pools >> 2;
                    const stride = ctas * lanes;
                    var zero_cnt: u32 = 0;
                    var q = cta * lanes + tid;
                    while (q < n_quads) : (q += stride) {
                        const v4 = @as(*align(16) addrspace(sc_space) const @Vector(4, f32), @ptrCast(@alignCast(scores + q * 4))).*;
                        inline for (0..4) |j| {
                            if (v4[j] == 0.0) {
                                zero_cnt += 1;
                            } else {
                                const k = qsaFloatKey(v4[j]);
                                _ = @atomicRmw(u32, &l_hist[k >> 21], .Add, 1, .monotonic);
                            }
                        }
                    }
                    if (cta == 0 and tid < (n_pools & 3)) {
                        const v = scores[(n_quads << 2) + tid];
                        if (v == 0.0) {
                            zero_cnt += 1;
                        } else {
                            const k = qsaFloatKey(v);
                            _ = @atomicRmw(u32, &l_hist[k >> 21], .Add, 1, .monotonic);
                        }
                    }
                    // Warp-reduce `zero_cnt` before 1 single SMEM atomic per warp on bin 1024.
                    zero_cnt += shflBflyU32(zero_cnt, 16);
                    zero_cnt += shflBflyU32(zero_cnt, 8);
                    zero_cnt += shflBflyU32(zero_cnt, 4);
                    zero_cnt += shflBflyU32(zero_cnt, 2);
                    zero_cnt += shflBflyU32(zero_cnt, 1);
                    if ((tid & 31) == 0 and zero_cnt > 0) {
                        _ = @atomicRmw(u32, &l_hist[1024], .Add, zero_cnt, .monotonic);
                    }
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                    bi = tid;
                    while (bi < hist_bins) : (bi += lanes) {
                        const c = l_hist[bi];
                        if (c > 0) _ = @atomicRmw(u32, &g_hist[bi], .Add, c, .monotonic);
                    }
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                    // Last CTA arrival across the 64 CTAs (same proven pattern as #14/#16).
                    if (tid == 0) {
                        const done_ptr = &g_meta[2];
                        const old = asm volatile ("atom.global.acq_rel.gpu.add.u32 %[old], [%[ptr]], 1;"
                            : [old] "=r" (-> u32),
                            : [ptr] "l" (done_ptr),
                            : .{ .memory = true });
                        l_hist[0] = if (old == ctas - 1) 1 else 0;
                    }
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    if (l_hist[0] == 0) return;

                    if (tid == 0) {
                        var acc: u32 = 0;
                        var b0: u32 = hist_bins - 1;
                        while (true) {
                            // Bypass L1 via `.cg` so the last CTA reads every other CTA's L2 atomics (#57).
                            const cnt = asm volatile ("ld.global.cg.u32 %[v], [%[ptr]];"
                                : [v] "=r" (-> u32),
                                : [ptr] "l" (&g_hist[b0]),
                            );
                            if (acc + cnt >= max_top_c) {
                                g_meta[0] = b0; // thresh_b0
                                g_meta[1] = acc; // gt0
                                g_meta[2] = 0; // reset done_cnt
                                g_meta[3] = 0; // reset gt_cnt
                                g_meta[4] = 0; // reset eq_cnt
                                break;
                            }
                            acc += cnt;
                            if (b0 == 0) break;
                            b0 -= 1;
                        }
                    }
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                    // Reset global histogram for the next QSA layer.
                    bi = tid;
                    while (bi < hist_bins) : (bi += lanes) g_hist[bi] = 0;
                }
            };
            return .{
                .name = "qsa_idx_hist",
                .lanes = lanes,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = hist_bins * @sizeOf(u32),
                .own_grid = true,
            };
        }

        /// Stage 2 of multi-CTA bit-exact radix top-512 (64 CTAs x 256 threads):
        /// filters `scores[0..n_pools]` in parallel across 64 SMs, collecting
        /// pools with `(key >> 21) > thresh_b0` into `cands[0..512]` and pools
        /// with `(key >> 21) == thresh_b0` into `cands[512..512+4096]`.
        fn qsaIdxFilterMultiCta(comptime d: family.Dims) desc.Phase {
            const kpool_c: u32 = d.compress_ratio;
            const max_top_c: u32 = d.indexer_top_k / kpool_c; // 512
            const max_eq_cands: u32 = 4096;
            const ctas: u32 = 64;
            const lanes: u32 = 256;
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * ctas * lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const cta_global = item / lanes;
                    const token = cta_global / ctas;
                    const cta = cta_global % ctas;
                    const pos = rowPos(b, token);
                    const n_pools = (pos + 1) / kpool_c;
                    if (n_pools <= max_top_c) return;

                    const tid = x.lane;
                    const g_meta = b.regInts("qsa_idx_meta", token);
                    const thresh_b0 = g_meta[0];
                    const scores = b.reg("qsa_idx_scores", token);
                    const cands = b.regInts("qsa_idx_cands", token);
                    // Vectorized `LDG.E.128` filter scan + zero fast-skip when `thresh_b0 > 1024`.
                    const sc_space = comptime @typeInfo(@TypeOf(scores)).pointer.attrs.@"addrspace" orelse .generic;
                    const n_quads = n_pools >> 2;
                    const stride = ctas * lanes;
                    var q = cta * lanes + tid;
                    while (q < n_quads) : (q += stride) {
                        const v4 = @as(*align(16) addrspace(sc_space) const @Vector(4, f32), @ptrCast(@alignCast(scores + q * 4))).*;
                        const p_base = q << 2;
                        inline for (0..4) |j| {
                            const v = v4[j];
                            if (!(thresh_b0 > 1024 and v == 0.0)) {
                                const k = qsaFloatKey(v);
                                const b0 = k >> 21;
                                if (b0 > thresh_b0) {
                                    const slot = @atomicRmw(u32, &g_meta[3], .Add, 1, .monotonic);
                                    if (slot < max_top_c) {
                                        cands[slot * 2] = p_base + @as(u32, @intCast(j));
                                        cands[slot * 2 + 1] = k;
                                    }
                                } else if (b0 == thresh_b0) {
                                    const slot = @atomicRmw(u32, &g_meta[4], .Add, 1, .monotonic);
                                    if (slot < max_eq_cands) {
                                        cands[(max_top_c + slot) * 2] = p_base + @as(u32, @intCast(j));
                                        cands[(max_top_c + slot) * 2 + 1] = k;
                                    }
                                }
                            }
                        }
                    }
                    if (cta == 0 and tid < (n_pools & 3)) {
                        const p = (n_quads << 2) + tid;
                        const k = qsaFloatKey(scores[p]);
                        const b0 = k >> 21;
                        if (b0 > thresh_b0) {
                            const slot = @atomicRmw(u32, &g_meta[3], .Add, 1, .monotonic);
                            if (slot < max_top_c) {
                                cands[slot * 2] = p;
                                cands[slot * 2 + 1] = k;
                            }
                        } else if (b0 == thresh_b0) {
                            const slot = @atomicRmw(u32, &g_meta[4], .Add, 1, .monotonic);
                            if (slot < max_eq_cands) {
                                cands[(max_top_c + slot) * 2] = p;
                                cands[(max_top_c + slot) * 2 + 1] = k;
                            }
                        }
                    }
                }
            };
            return .{
                .name = "qsa_idx_filter",
                .lanes = lanes,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        /// Stage 3 of multi-CTA bit-exact radix top-512 (1 CTA x 256 threads):
        /// finishes Pass 2/3/4/5 ONLY over the pre-filtered `<= 4096` bucket
        /// candidates in `qsa_idx_cands` (~3 us regardless of 2k..1M ctx!), with
        /// automatic exact fallback to full `scores` if `eq_cnt > 4096`.
        fn qsaIdxSelectFinalize(comptime d: family.Dims) desc.Phase {
            const kpool_c: u32 = d.compress_ratio;
            const max_top_c: u32 = d.indexer_top_k / kpool_c; // 512
            const max_eq_cands: u32 = 4096;
            const lanes: u32 = 256;
            const hist_bins: u32 = 2048;
            const hist_off: usize = 0;
            const ids_off: usize = hist_bins * @sizeOf(u32);
            const keys_off: usize = ids_off + max_top_c * @sizeOf(u32);
            const meta_off: usize = keys_off + max_top_c * @sizeOf(u32);
            const total_smem: usize = meta_off + 16 * @sizeOf(u32);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    const token = item / lanes;
                    const pos = rowPos(b, token);
                    const seq_slot = rowSlot(b, token);
                    const n_vis = pos + 1;
                    const n_pools = n_vis / kpool_c;
                    const sel_cells = b.regInts("qsa_sel_cells", token);

                    if (comptime builtin.cpu.arch != .nvptx64) {
                        // CPU twin: run exact selection once per token.
                        if (item % lanes != 0) return;
                        if (n_pools <= max_top_c) {
                            for (0..n_vis) |cell| sel_cells[cell] = encodeSelCell(b, seq_slot, @intCast(cell));
                            b.regInts("qsa_sel_count", token)[0] = n_vis;
                            return;
                        }
                        const scores = b.reg("qsa_idx_scores", token);
                        for (0..n_pools) |pi| {
                            const pool_idx: u32 = @intCast(pi);
                            const my_score = scores[pool_idx];
                            var rank: u32 = 0;
                            for (0..n_pools) |oi| {
                                const other: u32 = @intCast(oi);
                                const os = scores[other];
                                if (os > my_score or (os == my_score and other < pool_idx)) rank += 1;
                            }
                            if (rank < max_top_c) {
                                const base_cell = pool_idx * kpool_c;
                                const out_base = rank * kpool_c;
                                inline for (0..kpool_c) |off| sel_cells[out_base + @as(u32, @intCast(off))] = encodeSelCell(b, seq_slot, base_cell + @as(u32, @intCast(off)));
                            }
                        }
                        var out_idx: u32 = max_top_c * kpool_c;
                        var tail_cell = n_pools * kpool_c;
                        while (tail_cell < n_vis) : (tail_cell += 1) {
                            sel_cells[out_idx] = encodeSelCell(b, seq_slot, tail_cell);
                            out_idx += 1;
                        }
                        b.regInts("qsa_sel_count", token)[0] = out_idx;
                        return;
                    }

                    if (n_pools <= max_top_c) return; // already populated by qsa_idx_hist

                    const tid = x.lane;
                    const g_meta = b.regInts("qsa_idx_meta", token);
                    const thresh_b0 = g_meta[0];
                    const gt0 = g_meta[1];
                    const gt_cnt = g_meta[3];
                    const eq_cnt = g_meta[4];
                    const cands = b.regInts("qsa_idx_cands", token);
                    const scores = b.reg("qsa_idx_scores", token);

                    const hist: [*]align(16) addrspace(.shared) u32 = @ptrCast(@alignCast(x.scratch + hist_off));
                    const top_ids: [*]align(16) addrspace(.shared) u32 = @ptrCast(@alignCast(x.scratch + ids_off));
                    const top_keys: [*]align(16) addrspace(.shared) u32 = @ptrCast(@alignCast(x.scratch + keys_off));
                    const meta: [*]align(16) addrspace(.shared) u32 = @ptrCast(@alignCast(x.scratch + meta_off));

                    // Copy strictly-greater winners (`gt_cnt == gt0 < 512`) into SMEM.
                    var ci = tid;
                    while (ci < gt_cnt) : (ci += lanes) {
                        top_ids[ci] = cands[ci * 2];
                        top_keys[ci] = cands[ci * 2 + 1];
                    }

                    const use_cands = (eq_cnt <= max_eq_cands);

                    // Pass 2: middle 11-bit histogram [20:10] within thresh_b0.
                    var bi = tid;
                    while (bi < hist_bins) : (bi += lanes) hist[bi] = 0;
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                    if (use_cands) {
                        var ei = tid;
                        while (ei < eq_cnt) : (ei += lanes) {
                            const k = cands[(max_top_c + ei) * 2 + 1];
                            _ = @atomicRmw(u32, &hist[(k >> 10) & 0x7FF], .Add, 1, .monotonic);
                        }
                    } else {
                        var p = tid;
                        while (p < n_pools) : (p += lanes) {
                            const k = qsaFloatKey(scores[p]);
                            if ((k >> 21) == thresh_b0) {
                                _ = @atomicRmw(u32, &hist[(k >> 10) & 0x7FF], .Add, 1, .monotonic);
                            }
                        }
                    }
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                    if (tid == 0) {
                        var acc: u32 = gt0;
                        var b1: u32 = hist_bins - 1;
                        while (true) {
                            const cnt = hist[b1];
                            if (acc + cnt >= max_top_c) {
                                meta[2] = b1;
                                meta[3] = acc;
                                break;
                            }
                            acc += cnt;
                            if (b1 == 0) break;
                            b1 -= 1;
                        }
                    }
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    const thresh_b1 = meta[2];
                    const gt1 = meta[3];
                    const hi22 = (thresh_b0 << 11) | thresh_b1;

                    // Pass 3: low 10-bit histogram [9:0] within hi22.
                    bi = tid;
                    while (bi < 1024) : (bi += lanes) hist[bi] = 0;
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                    if (use_cands) {
                        var ei = tid;
                        while (ei < eq_cnt) : (ei += lanes) {
                            const k = cands[(max_top_c + ei) * 2 + 1];
                            if ((k >> 10) == hi22) {
                                _ = @atomicRmw(u32, &hist[k & 0x3FF], .Add, 1, .monotonic);
                            }
                        }
                    } else {
                        var p = tid;
                        while (p < n_pools) : (p += lanes) {
                            const k = qsaFloatKey(scores[p]);
                            if ((k >> 10) == hi22) {
                                _ = @atomicRmw(u32, &hist[k & 0x3FF], .Add, 1, .monotonic);
                            }
                        }
                    }
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                    if (tid == 0) {
                        var acc: u32 = gt1;
                        var b2: u32 = 1023;
                        while (true) {
                            const cnt = hist[b2];
                            if (acc + cnt >= max_top_c) {
                                meta[4] = (hi22 << 10) | b2; // thresh_key
                                meta[5] = max_top_c - acc; // need_eq
                                meta[6] = cnt; // eq_total
                                meta[7] = gt_cnt; // write_idx starts after gt_cnt
                                break;
                            }
                            acc += cnt;
                            if (b2 == 0) break;
                            b2 -= 1;
                        }
                    }
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    const thresh_key = meta[4];
                    const need_eq = meta[5];
                    const eq_total = meta[6];
                    const take_all_eq = (eq_total == need_eq);

                    // Pass 4: append remaining winners from `thresh_b0`.
                    if (use_cands) {
                        var ei = tid;
                        while (ei < eq_cnt) : (ei += lanes) {
                            const pid = cands[(max_top_c + ei) * 2];
                            const k = cands[(max_top_c + ei) * 2 + 1];
                            if (k > thresh_key or (take_all_eq and k == thresh_key)) {
                                const slot = @atomicRmw(u32, &meta[7], .Add, 1, .monotonic);
                                top_ids[slot] = pid;
                                top_keys[slot] = k;
                            }
                        }
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                        if (!take_all_eq and tid == 0) {
                            // Select `need_eq` smallest `pool_idx` ties among `cands`.
                            var w_idx = meta[7];
                            var rem = need_eq;
                            var min_bound: u32 = 0;
                            while (rem > 0) : (rem -= 1) {
                                var best_p: u32 = 0xFFFF_FFFF;
                                var ei2: u32 = 0;
                                while (ei2 < eq_cnt) : (ei2 += 1) {
                                    const k = cands[(max_top_c + ei2) * 2 + 1];
                                    if (k == thresh_key) {
                                        const pid = cands[(max_top_c + ei2) * 2];
                                        if (pid >= min_bound and pid < best_p) best_p = pid;
                                    }
                                }
                                top_ids[w_idx] = best_p;
                                top_keys[w_idx] = thresh_key;
                                w_idx += 1;
                                min_bound = best_p + 1;
                            }
                        }
                    } else {
                        var p = tid;
                        while (p < n_pools) : (p += lanes) {
                            const k = qsaFloatKey(scores[p]);
                            if ((k >> 21) == thresh_b0 and (k > thresh_key or (take_all_eq and k == thresh_key))) {
                                const slot = @atomicRmw(u32, &meta[7], .Add, 1, .monotonic);
                                top_ids[slot] = p;
                                top_keys[slot] = k;
                            }
                        }
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                        if (!take_all_eq and tid == 0) {
                            var rem_eq = need_eq;
                            var w_idx = meta[7];
                            var q: u32 = 0;
                            while (q < n_pools and rem_eq > 0) : (q += 1) {
                                const k = qsaFloatKey(scores[q]);
                                if (k == thresh_key) {
                                    top_ids[w_idx] = q;
                                    top_keys[w_idx] = k;
                                    w_idx += 1;
                                    rem_eq -= 1;
                                }
                            }
                        }
                    }
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                    // Pass 5: exact rank-sort of the 512 winners in SMEM -> write sel_cells.
                    inline for (0..2) |half| {
                        const i = tid + @as(u32, half) * lanes;
                        const my_k = top_keys[i];
                        const my_id = top_ids[i];
                        var rank: u32 = 0;
                        var j: u32 = 0;
                        while (j < max_top_c) : (j += 1) {
                            const ok = top_keys[j];
                            if (ok > my_k or (ok == my_k and top_ids[j] < my_id)) rank += 1;
                        }
                        const base_cell = my_id * kpool_c;
                        const out_base = rank * kpool_c;
                        if (comptime paged) {
                            if ((comptime kv_q4) and base_cell < sealkv.sink_tokens) {
                                inline for (0..kpool_c) |off| sel_cells[out_base + @as(u32, @intCast(off))] = 0x8000_0000 | (base_cell + @as(u32, @intCast(off)));
                            } else {
                                const phys_base = physPool(b, seq_slot, my_id) * kpool_c;
                                inline for (0..kpool_c) |off| sel_cells[out_base + @as(u32, @intCast(off))] = phys_base + @as(u32, @intCast(off));
                            }
                        } else {
                            inline for (0..kpool_c) |off| {
                                sel_cells[out_base + @as(u32, @intCast(off))] = base_cell + @as(u32, @intCast(off));
                            }
                        }
                    }
                    if (tid == 0) {
                        var out_idx: u32 = max_top_c * kpool_c;
                        var tail_cell = n_pools * kpool_c;
                        while (tail_cell < n_vis) : (tail_cell += 1) {
                            sel_cells[out_idx] = encodeSelCell(b, seq_slot, tail_cell);
                            out_idx += 1;
                        }
                        b.regInts("qsa_sel_count", token)[0] = out_idx;
                    }
                }
            };
            return .{
                .name = "qsa_idx_select",
                .lanes = lanes,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = total_smem,
                .own_grid = true,
            };
        }

        /// O(n_pools) bit-exact IEEE-754 radix top-512 pool selector (1 CTA x 256
        /// threads per token row, 12.4 KiB SMEM). Handles arbitrary context lengths
        /// up to 1M+ tokens (`n_pools <= 262,144`) in linear time with exact
        /// `(score desc, pool_idx asc)` rank order matching the O(n^2) reference.
        pub fn qsaIdxSelectRadix(comptime d: family.Dims) desc.Phase {
            return qsaIdxSelectRadixSlice(d, 0, cfg.max_rows);
        }

        /// Tiled variant of `qsaIdxSelectRadix` operating on token rows
        /// `[base_tok, base_tok + slice_rows)` while reading `qsa_idx_scores`
        /// indexed at `0 .. slice_rows - 1` (`#65`, frees ~960 MiB VRAM at 1M ctx).
        pub fn qsaIdxSelectRadixSlice(comptime d: family.Dims, comptime base_tok: u32, comptime slice_rows: u32) desc.Phase {
            const kpool_c: u32 = d.compress_ratio;
            const top_k_c: u32 = d.indexer_top_k;
            const max_top_c: u32 = top_k_c / kpool_c; // 512
            const lanes: u32 = 256;
            const hist_bins: u32 = 2048;
            const hist_off: usize = 0;
            const ids_off: usize = hist_bins * @sizeOf(u32);
            const keys_off: usize = ids_off + max_top_c * @sizeOf(u32);
            const meta_off: usize = keys_off + max_top_c * @sizeOf(u32);
            const total_smem: usize = meta_off + 16 * @sizeOf(u32);
            comptime std.debug.assert(max_top_c == 512 and lanes == 256);

            const impl = struct {
                fn items(rows: u32) u32 {
                    const end = @min(rows, base_tok + slice_rows);
                    return if (end > base_tok) (end - base_tok) * lanes else 0;
                }

                inline fn floatKey(raw: f32) u32 {
                    const v: f32 = if (raw == 0.0) 0.0 else raw;
                    const u: u32 = @bitCast(v);
                    return if ((u & 0x8000_0000) != 0) ~u else (u ^ 0x8000_0000);
                }

                fn run(x: anytype, b: anytype, item: u32) void {
                    const local_tok = item / lanes;
                    const token = base_tok + local_tok;
                    if (token >= b.step().rows) return;
                    const pos = rowPos(b, token);
                    const seq_slot = rowSlot(b, token);
                    const n_vis = pos + 1;
                    const n_pools = n_vis / kpool_c;
                    const sel_cells = b.regInts("qsa_sel_cells", token);

                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const tid = x.lane;
                        if (n_pools <= max_top_c) {
                            var cell = tid;
                            while (cell < n_vis) : (cell += lanes) {
                                sel_cells[cell] = encodeSelCell(b, seq_slot, cell);
                            }
                            if (tid == 0) b.regInts("qsa_sel_count", token)[0] = n_vis;
                            return;
                        }

                        const scores = b.reg("qsa_idx_scores", local_tok);
                        const hist: [*]align(16) addrspace(.shared) u32 = @ptrCast(@alignCast(x.scratch + hist_off));
                        const top_ids: [*]align(16) addrspace(.shared) u32 = @ptrCast(@alignCast(x.scratch + ids_off));
                        const top_keys: [*]align(16) addrspace(.shared) u32 = @ptrCast(@alignCast(x.scratch + keys_off));
                        const meta: [*]align(16) addrspace(.shared) u32 = @ptrCast(@alignCast(x.scratch + meta_off));

                        // Pass 1: 11-bit MSB histogram [31:21].
                        var bi = tid;
                        while (bi < hist_bins) : (bi += lanes) hist[bi] = 0;
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                        var p = tid;
                        while (p < n_pools) : (p += lanes) {
                            const k = floatKey(scores[p]);
                            _ = @atomicRmw(u32, &hist[k >> 21], .Add, 1, .monotonic);
                        }
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                        if (tid == 0) {
                            var acc: u32 = 0;
                            var b0: u32 = hist_bins - 1;
                            while (true) {
                                const cnt = hist[b0];
                                if (acc + cnt >= max_top_c) {
                                    meta[0] = b0; // thresh_b0
                                    meta[1] = acc; // gt0
                                    break;
                                }
                                acc += cnt;
                                if (b0 == 0) break;
                                b0 -= 1;
                            }
                        }
                        asm volatile ("bar.sync 0;");
                        const thresh_b0 = meta[0];
                        const gt0 = meta[1];

                        // Pass 2: middle 11-bit histogram [20:10] within thresh_b0.
                        bi = tid;
                        while (bi < hist_bins) : (bi += lanes) hist[bi] = 0;
                        asm volatile ("bar.sync 0;");

                        p = tid;
                        while (p < n_pools) : (p += lanes) {
                            const k = floatKey(scores[p]);
                            if ((k >> 21) == thresh_b0) {
                                _ = @atomicRmw(u32, &hist[(k >> 10) & 0x7FF], .Add, 1, .monotonic);
                            }
                        }
                        asm volatile ("bar.sync 0;");

                        if (tid == 0) {
                            var acc: u32 = gt0;
                            var b1: u32 = hist_bins - 1;
                            while (true) {
                                const cnt = hist[b1];
                                if (acc + cnt >= max_top_c) {
                                    meta[2] = b1; // thresh_b1
                                    meta[3] = acc; // gt1
                                    break;
                                }
                                acc += cnt;
                                if (b1 == 0) break;
                                b1 -= 1;
                            }
                        }
                        asm volatile ("bar.sync 0;");
                        const thresh_b1 = meta[2];
                        const gt1 = meta[3];
                        const hi22 = (thresh_b0 << 11) | thresh_b1;

                        // Pass 3: low 10-bit histogram [9:0] within hi22.
                        bi = tid;
                        while (bi < 1024) : (bi += lanes) hist[bi] = 0;
                        asm volatile ("bar.sync 0;");

                        p = tid;
                        while (p < n_pools) : (p += lanes) {
                            const k = floatKey(scores[p]);
                            if ((k >> 10) == hi22) {
                                _ = @atomicRmw(u32, &hist[k & 0x3FF], .Add, 1, .monotonic);
                            }
                        }
                        asm volatile ("bar.sync 0;");

                        if (tid == 0) {
                            var acc: u32 = gt1;
                            var b2: u32 = 1023;
                            while (true) {
                                const cnt = hist[b2];
                                if (acc + cnt >= max_top_c) {
                                    meta[4] = (hi22 << 10) | b2; // thresh_key
                                    meta[5] = max_top_c - acc; // need_eq
                                    meta[6] = cnt; // eq_total
                                    meta[7] = 0; // write_idx
                                    break;
                                }
                                acc += cnt;
                                if (b2 == 0) break;
                                b2 -= 1;
                            }
                        }
                        asm volatile ("bar.sync 0;");
                        const thresh_key = meta[4];
                        const need_eq = meta[5];
                        const eq_total = meta[6];
                        const take_all_eq = (eq_total == need_eq);

                        // Pass 4: collect the exact 512 winning pools into SMEM.
                        p = tid;
                        while (p < n_pools) : (p += lanes) {
                            const k = floatKey(scores[p]);
                            if (k > thresh_key or (take_all_eq and k == thresh_key)) {
                                const slot = @atomicRmw(u32, &meta[7], .Add, 1, .monotonic);
                                top_ids[slot] = p;
                                top_keys[slot] = k;
                            }
                        }
                        asm volatile ("bar.sync 0;");

                        if (!take_all_eq and tid == 0) {
                            var rem_eq = need_eq;
                            var w_idx = meta[7];
                            var q: u32 = 0;
                            while (q < n_pools and rem_eq > 0) : (q += 1) {
                                const k = floatKey(scores[q]);
                                if (k == thresh_key) {
                                    top_ids[w_idx] = q;
                                    top_keys[w_idx] = k;
                                    w_idx += 1;
                                    rem_eq -= 1;
                                }
                            }
                        }
                        asm volatile ("bar.sync 0;");

                        // Pass 5: exact rank-sort of the 512 winners in SMEM -> write sel_cells.
                        inline for (0..2) |half| {
                            const i = tid + @as(u32, half) * lanes;
                            const my_k = top_keys[i];
                            const my_id = top_ids[i];
                            var rank: u32 = 0;
                            var j: u32 = 0;
                            while (j < max_top_c) : (j += 1) {
                                const ok = top_keys[j];
                                if (ok > my_k or (ok == my_k and top_ids[j] < my_id)) {
                                    rank += 1;
                                }
                            }
                            const base_cell = my_id * kpool_c;
                            const out_base = rank * kpool_c;
                            inline for (0..kpool_c) |off| {
                                sel_cells[out_base + @as(u32, @intCast(off))] = encodeSelCell(b, seq_slot, base_cell + @as(u32, @intCast(off)));
                            }
                        }
                        if (tid == 0) {
                            var out_idx: u32 = max_top_c * kpool_c;
                            var tail_cell = n_pools * kpool_c;
                            while (tail_cell < n_vis) : (tail_cell += 1) {
                                sel_cells[out_idx] = encodeSelCell(b, seq_slot, tail_cell);
                                out_idx += 1;
                            }
                            b.regInts("qsa_sel_count", token)[0] = out_idx;
                        }
                    } else {
                        // CPU twin: execute once per token row.
                        if (item % lanes != 0) return;
                        if (n_pools <= max_top_c) {
                            for (0..n_vis) |cell| sel_cells[cell] = encodeSelCell(b, seq_slot, @intCast(cell));
                            b.regInts("qsa_sel_count", token)[0] = n_vis;
                            return;
                        }
                        const scores = b.reg("qsa_idx_scores", local_tok);
                        for (0..n_pools) |pi| {
                            const pool_idx: u32 = @intCast(pi);
                            const my_score = scores[pool_idx];
                            var rank: u32 = 0;
                            for (0..n_pools) |oi| {
                                const other: u32 = @intCast(oi);
                                const os = scores[other];
                                if (os > my_score or (os == my_score and other < pool_idx)) rank += 1;
                            }
                            if (rank < max_top_c) {
                                const base_cell = pool_idx * kpool_c;
                                const out_base = rank * kpool_c;
                                inline for (0..kpool_c) |off| {
                                    sel_cells[out_base + @as(u32, @intCast(off))] = encodeSelCell(b, seq_slot, base_cell + @as(u32, @intCast(off)));
                                }
                            }
                        }
                        var out_idx: u32 = max_top_c * kpool_c;
                        var tail_cell = n_pools * kpool_c;
                        while (tail_cell < n_vis) : (tail_cell += 1) {
                            sel_cells[out_idx] = encodeSelCell(b, seq_slot, tail_cell);
                            out_idx += 1;
                        }
                        b.regInts("qsa_sel_count", token)[0] = out_idx;
                    }
                }
            };
            const phase_name = if (base_tok == 0 and slice_rows >= cfg.max_rows)
                "qsa_idx_select"
            else
                std.fmt.comptimePrint("qsa_idx_select_{d}", .{base_tok});
            return .{
                .name = phase_name,
                .lanes = lanes,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = total_smem,
                .own_grid = true,
            };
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
                const pos_f: f32 = @floatFromInt(rowRopePos(b, token));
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
                const pos_f: f32 = @floatFromInt(rowRopePos(b, token));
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
            const pos = physPos(b, rowSlot(b, token), rowPos(b, token));
            if (comptime kv_q8) {
                if (idx % q8_sub_elems != 0) return;
                const kv_head = idx / qsa_head_dim;
                const sub = (idx % qsa_head_dim) / q8_sub_elems;
                storeQ8SubBlock(b.reg("qsa_k", token) + kv_head * qsa_head_dim, qsaKeyHeadQ8(b, pos, kv_head), sub);
                storeQ8SubBlock(b.reg("qsa_v", token) + kv_head * qsa_head_dim, qsaValHeadQ8(b, pos, kv_head), sub);
            } else {
                qsaKeys(b, pos)[idx] = @floatCast(b.reg("qsa_k", token)[idx]);
                qsaValues(b, pos)[idx] = @floatCast(b.reg("qsa_v", token)[idx]);
            }
        }

        /// One warp computes 4 query-head dots against one cached key (`8`
        /// contiguous elements per lane across 32 lanes).
        fn qsaScoreParts(b: anytype, token: u32, item: u32, member: u32) @Vector(4, f32) {
            const n_sel = b.regInts("qsa_sel_count", token)[0];
            const slot = item % qsa_max_sel;
            var out: @Vector(4, f32) = @splat(0);
            if (slot >= n_sel) return out;

            const grp = item / qsa_max_sel;
            const kv_head = grp / (qsa_gqa / 4);
            const cell = b.regInts("qsa_sel_cells", token)[slot];
            const key_f32: @Vector(8, f32) = if (comptime kv_q8) blk: {
                const k_head = qsaKeyHeadQ8(b, cell, kv_head);
                const k_ptr = k_head + member * 8;
                const key_space = comptime @typeInfo(@TypeOf(k_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const k_i8 = @as(*align(8) addrspace(key_space) const @Vector(8, i8), @ptrCast(@alignCast(k_ptr))).*;
                const k_s: f32 = q8HeadScalesConst(k_head)[member >> 2];
                var res: @Vector(8, f32) = undefined;
                inline for (0..8) |lane| res[lane] = @as(f32, @floatFromInt(k_i8[lane])) * k_s;
                break :blk res;
            } else blk: {
                const key_ptr = qsaKeys(b, cell) + kv_head * qsa_head_dim + member * 8;
                const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const key_vec = @as(*align(16) addrspace(key_space) const @Vector(8, KvElem), @ptrCast(@alignCast(key_ptr))).*;
                break :blk key_vec;
            };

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

        /// Fast base-2 exponential: single SFU instruction (`ex2.approx.ftz.f32`)
        /// on sm_86, `@exp2` on host. Used for FlashDecoding online softmax where
        /// Q is pre-scaled by `qsa_kq_scale * log2(e)`.
        inline fn fastExp2(val: f32) f32 {
            if (comptime builtin.cpu.arch == .nvptx64) {
                return asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
                    : [out] "=f" (-> f32),
                    : [in] "f" (val),
                );
            }
            return @exp2(val);
        }

        /// GPU-resident 4-way set-associative LRU hot-block fill kernel for
        /// two-tier VRAM + pinned host RAM KV (`kv_hot_blocks > 0`, `q8_0`).
        ///
        /// 1 warp per selected pool (`512` warps/row):
        /// - Checks `kv_hot_meta` in VRAM via non-blocking per-set `cmpxchg`
        ///   (zero spinlocks, zero deadlock risk).
        /// - On hit: bumps LRU stamp, records VRAM slot in `qsa_sel_slots[rank]`.
        /// - On miss: cooperatively copies the 4-token `q8_0` block (4,352 B =
        ///   272 x 16B `LDG.128`/`STG.128`) from zero-copy pinned host RAM `kv`
        ///   into the LRU victim slot in VRAM `kv_hot`, never evicting any slot
        ///   touched in the current step (safe for multi-row `rows = 1..3`).
        /// - Only caches immutable completed pools strictly before the MTP
        ///   rollback window (`pool_idx + 2 <= n_pools`); uncached blocks set
        ///   `qsa_sel_slots[rank] = 0xFFFF_FFFF` so `qsa_flash_split` falls
        ///   back to zero-copy `kv` (100% bit-exact in all cases).
        fn qsaKvFill() desc.Phase {
            const lanes: u32 = quant.float.row_lanes; // 32
            const vec_chunks: u32 = @intCast(kv_hot_block_bytes / 16); // 272
            comptime std.debug.assert(kv_hot_block_bytes % 16 == 0);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * max_top_pools * lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    const warp_id = item / lanes;
                    const token = warp_id / max_top_pools;
                    const rank = warp_id % max_top_pools;
                    const sel_slots = b.regInts("qsa_sel_slots", token);
                    const n_sel = b.regInts("qsa_sel_count", token)[0];
                    const pos = rowPos(b, token);
                    const seq_slot = rowSlot(b, token);
                    const n_pools = (pos + 1) / kpool;
                    const step_stamp: u32 = if (comptime paged) b.step().epoch + 1 else b.step().pos + 1;

                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const lane = x.lane;
                        if (rank * kpool >= n_sel or rank >= n_pools) {
                            if (lane == 0) sel_slots[rank] = 0xFFFF_FFFF;
                            return;
                        }
                        const cell = b.regInts("qsa_sel_cells", token)[rank * kpool];
                        if (comptime paged and kv_q4) {
                            if ((cell & 0x8000_0000) != 0) {
                                if (lane == 0) sel_slots[rank] = 0xFFFF_FFFF;
                                return;
                            }
                        }
                        const pool_idx = cell / kpool;
                        if (comptime paged) {
                            // `qsa_kv_fill` runs before `qsa_qk_norm_rope_kv`: the newest pool
                            // (`n_pools - 1`) may include the current token not yet written to `kv`.
                            // Solo MTP mode also keeps `n_pools - 2` uncached for rollback safety.
                            if (pool_idx == physPool(b, seq_slot, n_pools - 1) or
                                (!isMultiClient(b) and n_pools >= 2 and pool_idx == physPool(b, seq_slot, n_pools - 2)))
                            {
                                if (lane == 0) sel_slots[rank] = 0xFFFF_FFFF;
                                return;
                            }
                        } else {
                            if (pool_idx + 2 > n_pools or ((comptime kv_q4) and cell < sealkv.sink_tokens)) {
                                if (lane == 0) sel_slots[rank] = 0xFFFF_FFFF;
                                return;
                            }
                        }
                        const tag: u32 = pool_idx + 1;
                        const set: u32 = (pool_idx ^ (pool_idx >> 9)) & (kv_hot_sets - 1);
                        const set_meta = b.stateAs(u32, "kv_hot_meta") + @as(u64, set) * 14;

                        var action: u32 = 0;
                        if (lane == 0) {
                            // Lock-free fast path (#10): any way already pinned with
                            // `last_pos == step_stamp` cannot be evicted during this
                            // step, so MTP rows sharing the same `pool_idx` resolve
                            // with zero atomic contention or PCIe traffic.
                            var fast_hit: u32 = 4;
                            inline for (0..4) |w| {
                                if (@atomicLoad(u32, &set_meta[8 + w], .acquire) == step_stamp and
                                    @atomicLoad(u32, &set_meta[w], .monotonic) == tag)
                                {
                                    fast_hit = @intCast(w);
                                }
                            }
                            if (fast_hit < 4) {
                                sel_slots[rank] = set * 4 + fast_hit;
                            } else {
                                // Bounded retry with Ampere `nanosleep` eliminates
                                // set-collision false PCIe fallbacks (`35%` at r=1,
                                // `72-84%` at r=3..4) and coalesces duplicate MTP fills
                                // into a single PCIe transfer per unique block.
                                var acquired = false;
                                var tries: u32 = 0;
                                while (tries < 256) : (tries += 1) {
                                    if (@cmpxchgStrong(u32, &set_meta[13], 0, 1, .acquire, .monotonic) == null) {
                                        acquired = true;
                                        break;
                                    }
                                    asm volatile ("nanosleep.u32 64;");
                                }
                                if (!acquired) {
                                    sel_slots[rank] = 0xFFFF_FFFF;
                                } else {
                                    var hit_way: u32 = 4;
                                    inline for (0..4) |w| {
                                        if (@atomicLoad(u32, &set_meta[w], .monotonic) == tag) hit_way = @intCast(w);
                                    }
                                    if (hit_way < 4) {
                                        const clk = @atomicLoad(u32, &set_meta[12], .monotonic) + 1;
                                        @atomicStore(u32, &set_meta[12], clk, .monotonic);
                                        @atomicStore(u32, &set_meta[4 + hit_way], clk, .monotonic);
                                        @atomicStore(u32, &set_meta[8 + hit_way], step_stamp, .release);
                                        @atomicStore(u32, &set_meta[13], 0, .release);
                                        sel_slots[rank] = set * 4 + hit_way;
                                    } else {
                                        var victim_way: u32 = 4;
                                        var best_stamp: u32 = 0xFFFF_FFFF;
                                        inline for (0..4) |w| {
                                            if (@atomicLoad(u32, &set_meta[8 + w], .monotonic) != step_stamp) {
                                                const cur_tag = @atomicLoad(u32, &set_meta[w], .monotonic);
                                                if (cur_tag == 0) {
                                                    victim_way = @intCast(w);
                                                    best_stamp = 0;
                                                } else {
                                                    const st = @atomicLoad(u32, &set_meta[4 + w], .monotonic);
                                                    if (best_stamp > 0 and st < best_stamp) {
                                                        victim_way = @intCast(w);
                                                        best_stamp = st;
                                                    }
                                                }
                                            }
                                        }
                                        if (victim_way == 4) {
                                            @atomicStore(u32, &set_meta[13], 0, .release);
                                            sel_slots[rank] = 0xFFFF_FFFF;
                                        } else {
                                            action = 0x8000_0000 | (set * 4 + victim_way);
                                        }
                                    }
                                }
                            }
                        }
                        action = asm volatile ("shfl.sync.idx.b32 %[out], %[in], 0, 31, 0xffffffff;"
                            : [out] "=r" (-> u32),
                            : [in] "r" (action),
                        );
                        if ((action & 0x8000_0000) != 0) {
                            const slot = action & 0x7FFF_FFFF;
                            const src = b.stateAs(u8, "kv") + @as(u64, pool_idx) * kv_hot_block_bytes;
                            const dst = b.stateAs(u8, "kv_hot") + @as(u64, slot) * kv_hot_block_bytes;
                            const kv_space = comptime @typeInfo(@TypeOf(src)).pointer.attrs.@"addrspace" orelse .generic;
                            const SrcV = [*]align(16) addrspace(kv_space) const @Vector(4, u32);
                            const DstV = [*]align(16) addrspace(kv_space) @Vector(4, u32);
                            const src_v: SrcV = @ptrCast(@alignCast(src));
                            const dst_v: DstV = @ptrCast(@alignCast(dst));
                            var ci = lane;
                            while (ci < vec_chunks) : (ci += lanes) {
                                dst_v[ci] = src_v[ci];
                            }
                            asm volatile ("bar.warp.sync 0xffffffff;");
                            if (lane == 0) {
                                const victim_way = slot & 3;
                                const clk = @atomicLoad(u32, &set_meta[12], .monotonic) + 1;
                                @atomicStore(u32, &set_meta[12], clk, .monotonic);
                                @atomicStore(u32, &set_meta[victim_way], tag, .monotonic);
                                @atomicStore(u32, &set_meta[4 + victim_way], clk, .monotonic);
                                @atomicStore(u32, &set_meta[8 + victim_way], step_stamp, .release);
                                @atomicStore(u32, &set_meta[13], 0, .release);
                                sel_slots[rank] = slot;
                            }
                        }
                    } else {
                        if (item % lanes != 0) return;
                        sel_slots[rank] = 0xFFFF_FFFF;
                    }
                }
            };
            return .{
                .name = "qsa_kv_fill",
                .lanes = lanes,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        inline fn qsaKvHeadQ8(b: anytype, token: u32, sel_idx: u32, cell: u32, kv_head: u32, is_v: u32) @TypeOf(b.stateAs(u8, "kv")) {
            if (comptime kv_hot_enabled) {
                const rank = sel_idx / kpool;
                if (rank < max_top_pools) {
                    const slot = b.regInts("qsa_sel_slots", token)[rank];
                    if (slot != 0xFFFF_FFFF) {
                        const hot_cell = slot * kpool + (cell & (kpool - 1));
                        const base = b.stateAs(u8, "kv_hot") + @as(u64, hot_cell) * q8_pos_bytes;
                        return base + @as(u64, if (is_v == 0) kv_head else qsa_n_kv + kv_head) * q8_head_bytes;
                    }
                }
            }
            return if (is_v == 0) qsaKeyHeadQ8(b, cell, kv_head) else qsaValHeadQ8(b, cell, kv_head);
        }

        inline fn qsaKvHeadQ4(b: anytype, token: u32, sel_idx: u32, cell: u32, kv_head: u32, is_v: u32) @TypeOf(b.stateAs(u8, "kv")) {
            if (comptime kv_hot_enabled) {
                const rank = sel_idx / kpool;
                if (rank < max_top_pools) {
                    const slot = b.regInts("qsa_sel_slots", token)[rank];
                    if (slot != 0xFFFF_FFFF) {
                        const hot_cell = slot * kpool + (cell & (kpool - 1));
                        const base = b.stateAs(u8, "kv_hot") + @as(u64, hot_cell) * q4_pos_bytes;
                        return base + @as(u64, if (is_v == 0) kv_head else qsa_n_kv + kv_head) * q4_head_bytes;
                    }
                }
            }
            return if (is_v == 0) qsaKeyHeadQ4(b, cell, kv_head) else qsaValHeadQ4(b, cell, kv_head);
        }

        inline fn loadKvF16OrSeal4(b: anytype, token: u32, sel_idx: u32, cell: u32, kv_head: u32, is_v: u32, t_lane: u32) @Vector(8, KvElem) {
            if (comptime kv_q4) {
                const is_sink = if (comptime paged) (cell & 0x8000_0000) != 0 else cell < sealkv.sink_tokens;
                if (is_sink) {
                    const sink_pos = if (comptime paged) (cell & 0x7FFF_FFFF) else cell;
                    const base = if (is_v == 0) qsaSinkKeys(b, rowSlot(b, token), sink_pos) else qsaSinkValues(b, rowSlot(b, token), sink_pos);
                    const ptr = base + kv_head * qsa_head_dim + t_lane * 8;
                    const kv_space = comptime @typeInfo(@TypeOf(ptr)).pointer.attrs.@"addrspace" orelse .generic;
                    return @as(*align(16) addrspace(kv_space) const @Vector(8, KvElem), @ptrCast(@alignCast(ptr))).*;
                }
                const head = qsaKvHeadQ4(b, token, sel_idx, cell, kv_head, is_v);
                const kv_space = comptime @typeInfo(@TypeOf(head)).pointer.attrs.@"addrspace" orelse .generic;
                const words: [*]align(4) addrspace(kv_space) const u32 = @ptrCast(@alignCast(head));
                const params: [*]align(4) addrspace(kv_space) const u32 = @ptrCast(@alignCast(head + sealkv.params_offset));
                const word = words[t_lane];
                const p = sealkv.unpackParams(params[t_lane >> 2]);
                return sealkv.unpack8ToF16(word, p.scale, p.min);
            } else {
                const base = if (is_v == 0) qsaKeys(b, cell) else qsaValues(b, cell);
                const ptr = base + kv_head * qsa_head_dim + t_lane * 8;
                const kv_space = comptime @typeInfo(@TypeOf(ptr)).pointer.attrs.@"addrspace" orelse .generic;
                return @as(*align(16) addrspace(kv_space) const @Vector(8, KvElem), @ptrCast(@alignCast(ptr))).*;
            }
        }

        /// GQA 8:1 shared-KV FlashDecoding split kernel: `2 kv_heads x 32 splits`
        /// = 64 CTAs x 256 threads (8 warps = 1 warp per Q head). Cooperatively
        /// tiles 8 K/V cells into SMEM (`8 KiB` for F16, `4.35 KiB` for Q8_0),
        /// reads each KV cell ONCE across all 8 Q heads (8x less KV bandwidth),
        /// and uses tile-wise online softmax with `ex2.approx.ftz.f32`.
        fn qsaFlashSplit() desc.Phase {
            const tile_cells: u32 = 8;
            const lanes: u32 = qsa_gqa * quant.float.row_lanes;
            const q8_qs_tile_bytes: usize = tile_cells * qsa_head_dim;
            const q8_s_tile_bytes: usize = tile_cells * q8_subs_per_head * @sizeOf(f16);
            const k_tile_bytes: usize = if (kv_q8) q8_qs_tile_bytes + q8_s_tile_bytes else tile_cells * qsa_head_dim * @sizeOf(KvElem);
            const log2_e: f32 = std.math.log2e;
            comptime std.debug.assert(qsa_gqa == 8 and qsa_head_dim == 256 and lanes == 256);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * qsa_n_kv * qsa_flash_splits * lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    const cta = item / lanes;
                    const token = cta / (qsa_n_kv * qsa_flash_splits);
                    const rem = cta % (qsa_n_kv * qsa_flash_splits);
                    const kv_head = rem / qsa_flash_splits;
                    const split = rem % qsa_flash_splits;
                    const n_sel = b.regInts("qsa_sel_count", token)[0];
                    const first = split * n_sel / qsa_flash_splits;
                    const end = (split + 1) * n_sel / qsa_flash_splits;
                    const sel_cells = b.regInts("qsa_sel_cells", token);

                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const warp = x.lane / quant.float.row_lanes;
                        const lane = x.lane % quant.float.row_lanes;
                        const q_head = kv_head * qsa_gqa + warp;
                        const ml_base = (q_head * qsa_flash_splits + split) * 2;
                        if (first >= end) {
                            if (lane == 0) {
                                b.reg("qsa_flash_ml", token)[ml_base] = -std.math.floatMax(f32);
                                b.reg("qsa_flash_ml", token)[ml_base + 1] = 0.0;
                            }
                            return;
                        }
                        const q_ptr = b.reg("qsa_q", token) + q_head * qsa_head_dim + lane * 8;
                        const q_space = comptime @typeInfo(@TypeOf(q_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                        const R4 = *align(16) addrspace(q_space) const @Vector(4, f32);
                        const scale_v: @Vector(4, f32) = @splat(qsa_kq_scale * log2_e);
                        const q_lo = @as(R4, @ptrCast(@alignCast(q_ptr))).* * scale_v;
                        const q_hi = @as(R4, @ptrCast(@alignCast(q_ptr + 4))).* * scale_v;

                        var m_cur: f32 = -std.math.floatMax(f32);
                        var l_cur: f32 = 0.0;
                        var acc_lo: @Vector(4, f32) = @splat(0);
                        var acc_hi: @Vector(4, f32) = @splat(0);

                        const t_cell0 = x.lane / 64;
                        const is_v = (x.lane >> 5) & 1;
                        const t_lane = x.lane & 31;

                        if (comptime kv_q8) {
                            const k_smem_qs = x.staged(@Vector(8, i8), 0);
                            const k_smem_s = x.staged(f16, q8_qs_tile_bytes);
                            const v_smem_qs = x.staged(@Vector(8, i8), k_tile_bytes);
                            const v_smem_s = x.staged(f16, k_tile_bytes + q8_qs_tile_bytes);
                            const lane_sub = lane >> 2;

                            var step = first;
                            while (step < end) : (step += tile_cells) {
                                const tile_len: u32 = @min(tile_cells, end - step);
                                if (tile_len == tile_cells) {
                                    const cell0 = sel_cells[step + t_cell0];
                                    const cell1 = sel_cells[step + t_cell0 + 4];
                                    const head0 = qsaKvHeadQ8(b, token, step + t_cell0, cell0, kv_head, is_v);
                                    const head1 = qsaKvHeadQ8(b, token, step + t_cell0 + 4, cell1, kv_head, is_v);
                                    const kv_space = comptime @typeInfo(@TypeOf(head0)).pointer.attrs.@"addrspace" orelse .generic;
                                    const R8 = *align(8) addrspace(kv_space) const @Vector(8, i8);
                                    const vec0 = @as(R8, @ptrCast(@alignCast(head0 + t_lane * 8))).*;
                                    const vec1 = @as(R8, @ptrCast(@alignCast(head1 + t_lane * 8))).*;
                                    if (is_v == 0) {
                                        k_smem_qs[t_cell0 * 32 + t_lane] = vec0;
                                        k_smem_qs[(t_cell0 + 4) * 32 + t_lane] = vec1;
                                        if (t_lane < q8_subs_per_head) {
                                            k_smem_s[t_cell0 * q8_subs_per_head + t_lane] = q8HeadScalesConst(head0)[t_lane];
                                            k_smem_s[(t_cell0 + 4) * q8_subs_per_head + t_lane] = q8HeadScalesConst(head1)[t_lane];
                                        }
                                    } else {
                                        v_smem_qs[t_cell0 * 32 + t_lane] = vec0;
                                        v_smem_qs[(t_cell0 + 4) * 32 + t_lane] = vec1;
                                        if (t_lane < q8_subs_per_head) {
                                            v_smem_s[t_cell0 * q8_subs_per_head + t_lane] = q8HeadScalesConst(head0)[t_lane];
                                            v_smem_s[(t_cell0 + 4) * q8_subs_per_head + t_lane] = q8HeadScalesConst(head1)[t_lane];
                                        }
                                    }
                                    asm volatile ("bar.sync 0;");

                                    var scores: [tile_cells]f32 = undefined;
                                    inline for (0..tile_cells) |t_idx| {
                                        const k_q = k_smem_qs[t_idx * 32 + lane];
                                        const k_s: f32 = k_smem_s[t_idx * q8_subs_per_head + lane_sub];
                                        var dot: f32 = 0;
                                        inline for (0..4) |off| dot = @mulAdd(f32, @as(f32, @floatFromInt(k_q[off])), q_lo[off], dot);
                                        inline for (0..4) |off| dot = @mulAdd(f32, @as(f32, @floatFromInt(k_q[off + 4])), q_hi[off], dot);
                                        scores[t_idx] = quant.group.warpSum(quant.float.row_lanes, dot * k_s);
                                    }
                                    var m_tile = scores[0];
                                    inline for (1..tile_cells) |t_idx| m_tile = @max(m_tile, scores[t_idx]);
                                    const m_new = @max(m_cur, m_tile);
                                    const rescale: f32 = if (l_cur == 0.0) 0.0 else fastExp2(m_cur - m_new);
                                    const res_v: @Vector(4, f32) = @splat(rescale);
                                    acc_lo *= res_v;
                                    acc_hi *= res_v;
                                    l_cur *= rescale;
                                    m_cur = m_new;

                                    inline for (0..tile_cells) |t_idx| {
                                        const weight = fastExp2(scores[t_idx] - m_cur);
                                        l_cur += weight;
                                        const v_q = v_smem_qs[t_idx * 32 + lane];
                                        const v_s: f32 = v_smem_s[t_idx * q8_subs_per_head + lane_sub];
                                        const v_lo: @Vector(4, f32) = .{ @floatFromInt(v_q[0]), @floatFromInt(v_q[1]), @floatFromInt(v_q[2]), @floatFromInt(v_q[3]) };
                                        const v_hi: @Vector(4, f32) = .{ @floatFromInt(v_q[4]), @floatFromInt(v_q[5]), @floatFromInt(v_q[6]), @floatFromInt(v_q[7]) };
                                        const w_v: @Vector(4, f32) = @splat(weight * v_s);
                                        acc_lo = @mulAdd(@Vector(4, f32), w_v, v_lo, acc_lo);
                                        acc_hi = @mulAdd(@Vector(4, f32), w_v, v_hi, acc_hi);
                                    }
                                } else {
                                    if (t_cell0 < tile_len) {
                                        const cell0 = sel_cells[step + t_cell0];
                                        const head0 = qsaKvHeadQ8(b, token, step + t_cell0, cell0, kv_head, is_v);
                                        const kv_space = comptime @typeInfo(@TypeOf(head0)).pointer.attrs.@"addrspace" orelse .generic;
                                        const vec0 = @as(*align(8) addrspace(kv_space) const @Vector(8, i8), @ptrCast(@alignCast(head0 + t_lane * 8))).*;
                                        if (is_v == 0) {
                                            k_smem_qs[t_cell0 * 32 + t_lane] = vec0;
                                            if (t_lane < q8_subs_per_head) k_smem_s[t_cell0 * q8_subs_per_head + t_lane] = q8HeadScalesConst(head0)[t_lane];
                                        } else {
                                            v_smem_qs[t_cell0 * 32 + t_lane] = vec0;
                                            if (t_lane < q8_subs_per_head) v_smem_s[t_cell0 * q8_subs_per_head + t_lane] = q8HeadScalesConst(head0)[t_lane];
                                        }
                                    }
                                    if (t_cell0 + 4 < tile_len) {
                                        const cell1 = sel_cells[step + t_cell0 + 4];
                                        const head1 = qsaKvHeadQ8(b, token, step + t_cell0 + 4, cell1, kv_head, is_v);
                                        const kv_space = comptime @typeInfo(@TypeOf(head1)).pointer.attrs.@"addrspace" orelse .generic;
                                        const vec1 = @as(*align(8) addrspace(kv_space) const @Vector(8, i8), @ptrCast(@alignCast(head1 + t_lane * 8))).*;
                                        if (is_v == 0) {
                                            k_smem_qs[(t_cell0 + 4) * 32 + t_lane] = vec1;
                                            if (t_lane < q8_subs_per_head) k_smem_s[(t_cell0 + 4) * q8_subs_per_head + t_lane] = q8HeadScalesConst(head1)[t_lane];
                                        } else {
                                            v_smem_qs[(t_cell0 + 4) * 32 + t_lane] = vec1;
                                            if (t_lane < q8_subs_per_head) v_smem_s[(t_cell0 + 4) * q8_subs_per_head + t_lane] = q8HeadScalesConst(head1)[t_lane];
                                        }
                                    }
                                    asm volatile ("bar.sync 0;");

                                    var t_idx: u32 = 0;
                                    while (t_idx < tile_len) : (t_idx += 1) {
                                        const k_q = k_smem_qs[t_idx * 32 + lane];
                                        const k_s: f32 = k_smem_s[t_idx * q8_subs_per_head + lane_sub];
                                        var dot: f32 = 0;
                                        inline for (0..4) |off| dot = @mulAdd(f32, @as(f32, @floatFromInt(k_q[off])), q_lo[off], dot);
                                        inline for (0..4) |off| dot = @mulAdd(f32, @as(f32, @floatFromInt(k_q[off + 4])), q_hi[off], dot);
                                        const score = quant.group.warpSum(quant.float.row_lanes, dot * k_s);

                                        const m_new = @max(m_cur, score);
                                        const rescale: f32 = if (l_cur == 0.0) 0.0 else fastExp2(m_cur - m_new);
                                        const weight = fastExp2(score - m_new);
                                        l_cur = @mulAdd(f32, l_cur, rescale, weight);
                                        m_cur = m_new;

                                        const v_q = v_smem_qs[t_idx * 32 + lane];
                                        const v_s: f32 = v_smem_s[t_idx * q8_subs_per_head + lane_sub];
                                        const v_lo: @Vector(4, f32) = .{ @floatFromInt(v_q[0]), @floatFromInt(v_q[1]), @floatFromInt(v_q[2]), @floatFromInt(v_q[3]) };
                                        const v_hi: @Vector(4, f32) = .{ @floatFromInt(v_q[4]), @floatFromInt(v_q[5]), @floatFromInt(v_q[6]), @floatFromInt(v_q[7]) };
                                        const res_v: @Vector(4, f32) = @splat(rescale);
                                        const w_v: @Vector(4, f32) = @splat(weight * v_s);
                                        acc_lo = @mulAdd(@Vector(4, f32), w_v, v_lo, acc_lo * res_v);
                                        acc_hi = @mulAdd(@Vector(4, f32), w_v, v_hi, acc_hi * res_v);
                                    }
                                }
                                if (step + tile_cells < end) asm volatile ("bar.sync 0;");
                            }
                        } else {
                            const k_smem = x.staged(@Vector(8, KvElem), 0);
                            const v_smem = x.staged(@Vector(8, KvElem), k_tile_bytes);

                            var step = first;
                            while (step < end) : (step += tile_cells) {
                                const tile_len: u32 = @min(tile_cells, end - step);
                                if (tile_len == tile_cells) {
                                    // Issue both KV loads together before writing SMEM.
                                    const cell0 = sel_cells[step + t_cell0];
                                    const cell1 = sel_cells[step + t_cell0 + 4];
                                    const vec0 = loadKvF16OrSeal4(b, token, step + t_cell0, cell0, kv_head, is_v, t_lane);
                                    const vec1 = loadKvF16OrSeal4(b, token, step + t_cell0 + 4, cell1, kv_head, is_v, t_lane);
                                    if (is_v == 0) {
                                        k_smem[t_cell0 * 32 + t_lane] = vec0;
                                        k_smem[(t_cell0 + 4) * 32 + t_lane] = vec1;
                                    } else {
                                        v_smem[t_cell0 * 32 + t_lane] = vec0;
                                        v_smem[(t_cell0 + 4) * 32 + t_lane] = vec1;
                                    }
                                    asm volatile ("bar.sync 0;");

                                    // Compute all 8 scores in the tile first -> 1 rescale per 8 cells!
                                    var scores: [tile_cells]f32 = undefined;
                                    inline for (0..tile_cells) |t_idx| {
                                        const k_vec: @Vector(8, f32) = k_smem[t_idx * 32 + lane];
                                        var dot: f32 = 0;
                                        inline for (0..4) |off| dot = @mulAdd(f32, k_vec[off], q_lo[off], dot);
                                        inline for (0..4) |off| dot = @mulAdd(f32, k_vec[off + 4], q_hi[off], dot);
                                        scores[t_idx] = quant.group.warpSum(quant.float.row_lanes, dot);
                                    }
                                    var m_tile = scores[0];
                                    inline for (1..tile_cells) |t_idx| m_tile = @max(m_tile, scores[t_idx]);
                                    const m_new = @max(m_cur, m_tile);
                                    const rescale: f32 = if (l_cur == 0.0) 0.0 else fastExp2(m_cur - m_new);
                                    const res_v: @Vector(4, f32) = @splat(rescale);
                                    acc_lo *= res_v;
                                    acc_hi *= res_v;
                                    l_cur *= rescale;
                                    m_cur = m_new;

                                    inline for (0..tile_cells) |t_idx| {
                                        const weight = fastExp2(scores[t_idx] - m_cur);
                                        l_cur += weight;
                                        const v_vec: @Vector(8, f32) = v_smem[t_idx * 32 + lane];
                                        const v_lo: @Vector(4, f32) = .{ v_vec[0], v_vec[1], v_vec[2], v_vec[3] };
                                        const v_hi: @Vector(4, f32) = .{ v_vec[4], v_vec[5], v_vec[6], v_vec[7] };
                                        const w_v: @Vector(4, f32) = @splat(weight);
                                        acc_lo = @mulAdd(@Vector(4, f32), w_v, v_lo, acc_lo);
                                        acc_hi = @mulAdd(@Vector(4, f32), w_v, v_hi, acc_hi);
                                    }
                                } else {
                                    if (t_cell0 < tile_len) {
                                        const cell0 = sel_cells[step + t_cell0];
                                        const vec0 = loadKvF16OrSeal4(b, token, step + t_cell0, cell0, kv_head, is_v, t_lane);
                                        if (is_v == 0) {
                                            k_smem[t_cell0 * 32 + t_lane] = vec0;
                                        } else {
                                            v_smem[t_cell0 * 32 + t_lane] = vec0;
                                        }
                                    }
                                    if (t_cell0 + 4 < tile_len) {
                                        const cell1 = sel_cells[step + t_cell0 + 4];
                                        const vec1 = loadKvF16OrSeal4(b, token, step + t_cell0 + 4, cell1, kv_head, is_v, t_lane);
                                        if (is_v == 0) {
                                            k_smem[(t_cell0 + 4) * 32 + t_lane] = vec1;
                                        } else {
                                            v_smem[(t_cell0 + 4) * 32 + t_lane] = vec1;
                                        }
                                    }
                                    asm volatile ("bar.sync 0;");

                                    var t_idx: u32 = 0;
                                    while (t_idx < tile_len) : (t_idx += 1) {
                                        const k_vec: @Vector(8, f32) = k_smem[t_idx * 32 + lane];
                                        var dot: f32 = 0;
                                        inline for (0..4) |off| dot = @mulAdd(f32, k_vec[off], q_lo[off], dot);
                                        inline for (0..4) |off| dot = @mulAdd(f32, k_vec[off + 4], q_hi[off], dot);
                                        const score = quant.group.warpSum(quant.float.row_lanes, dot);

                                        const m_new = @max(m_cur, score);
                                        const rescale: f32 = if (l_cur == 0.0) 0.0 else fastExp2(m_cur - m_new);
                                        const weight = fastExp2(score - m_new);
                                        l_cur = @mulAdd(f32, l_cur, rescale, weight);
                                        m_cur = m_new;

                                        const v_vec: @Vector(8, f32) = v_smem[t_idx * 32 + lane];
                                        const v_lo: @Vector(4, f32) = .{ v_vec[0], v_vec[1], v_vec[2], v_vec[3] };
                                        const v_hi: @Vector(4, f32) = .{ v_vec[4], v_vec[5], v_vec[6], v_vec[7] };
                                        const res_v: @Vector(4, f32) = @splat(rescale);
                                        const w_v: @Vector(4, f32) = @splat(weight);
                                        acc_lo = @mulAdd(@Vector(4, f32), w_v, v_lo, acc_lo * res_v);
                                        acc_hi = @mulAdd(@Vector(4, f32), w_v, v_hi, acc_hi * res_v);
                                    }
                                }
                                if (step + tile_cells < end) asm volatile ("bar.sync 0;");
                            }
                        }

                        const out_ptr = b.reg("qsa_flash_out", token) + (q_head * qsa_flash_splits + split) * qsa_head_dim + lane * 8;
                        const out_space = comptime @typeInfo(@TypeOf(out_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                        const W4 = *align(16) addrspace(out_space) @Vector(4, f32);
                        @as(W4, @ptrCast(@alignCast(out_ptr))).* = acc_lo;
                        @as(W4, @ptrCast(@alignCast(out_ptr + 4))).* = acc_hi;
                        if (lane == 0) {
                            b.reg("qsa_flash_ml", token)[ml_base] = m_cur;
                            b.reg("qsa_flash_ml", token)[ml_base + 1] = l_cur;
                        }
                    } else if (x.lane == 0) {
                        for (0..qsa_gqa) |grp_head| {
                            const q_head = kv_head * qsa_gqa + @as(u32, @intCast(grp_head));
                            const ml_base = (q_head * qsa_flash_splits + split) * 2;
                            if (first >= end) {
                                b.reg("qsa_flash_ml", token)[ml_base] = -std.math.floatMax(f32);
                                b.reg("qsa_flash_ml", token)[ml_base + 1] = 0.0;
                                continue;
                            }
                            const q_row = b.reg("qsa_q", token) + q_head * qsa_head_dim;
                            var m_cur: f32 = -std.math.floatMax(f32);
                            var l_cur: f32 = 0.0;
                            var acc: [qsa_head_dim]f32 = @splat(0);
                            var slot = first;
                            while (slot < end) : (slot += 1) {
                                const cell = sel_cells[slot];
                                var parts: [quant.float.row_lanes]f32 = undefined;
                                if (comptime kv_q8) {
                                    const k_head = qsaKeyHeadQ8(b, cell, kv_head);
                                    for (0..quant.float.row_lanes) |lane| {
                                        var dot: f32 = 0;
                                        for (0..8) |off| {
                                            const dim: u32 = @intCast(lane * 8 + off);
                                            dot = @mulAdd(f32, loadQ8Elem(k_head, dim), q_row[dim] * (qsa_kq_scale * log2_e), dot);
                                        }
                                        parts[lane] = dot;
                                    }
                                } else if (comptime kv_q4) {
                                    const is_sink = if (comptime paged) (cell & 0x8000_0000) != 0 else cell < sealkv.sink_tokens;
                                    if (is_sink) {
                                        const sink_pos = if (comptime paged) (cell & 0x7FFF_FFFF) else cell;
                                        const key_row = qsaSinkKeys(b, rowSlot(b, token), sink_pos) + kv_head * qsa_head_dim;
                                        for (0..quant.float.row_lanes) |lane| {
                                            var dot: f32 = 0;
                                            for (0..8) |off| {
                                                const dim = lane * 8 + off;
                                                dot = @mulAdd(f32, @as(f32, key_row[dim]), q_row[dim] * (qsa_kq_scale * log2_e), dot);
                                            }
                                            parts[lane] = dot;
                                        }
                                    } else {
                                        const k_head = qsaKeyHeadQ4(b, cell, kv_head);
                                        for (0..quant.float.row_lanes) |lane| {
                                            var dot: f32 = 0;
                                            for (0..8) |off| {
                                                const dim: u32 = @intCast(lane * 8 + off);
                                                dot = @mulAdd(f32, sealkv.loadQ4Elem(k_head, dim), q_row[dim] * (qsa_kq_scale * log2_e), dot);
                                            }
                                            parts[lane] = dot;
                                        }
                                    }
                                } else {
                                    const key_row = qsaKeys(b, cell) + kv_head * qsa_head_dim;
                                    for (0..quant.float.row_lanes) |lane| {
                                        var dot: f32 = 0;
                                        for (0..8) |off| {
                                            const dim = lane * 8 + off;
                                            dot = @mulAdd(f32, @as(f32, key_row[dim]), q_row[dim] * (qsa_kq_scale * log2_e), dot);
                                        }
                                        parts[lane] = dot;
                                    }
                                }
                                const score = quant.group.sum(quant.float.row_lanes, &parts);
                                const m_new = @max(m_cur, score);
                                const rescale: f32 = if (l_cur == 0.0) 0.0 else fastExp2(m_cur - m_new);
                                const weight = fastExp2(score - m_new);
                                l_cur = @mulAdd(f32, l_cur, rescale, weight);
                                m_cur = m_new;
                                if (comptime kv_q8) {
                                    const v_head = qsaValHeadQ8(b, cell, kv_head);
                                    for (0..qsa_head_dim) |dim| {
                                        acc[dim] = @mulAdd(f32, weight, loadQ8Elem(v_head, @intCast(dim)), acc[dim] * rescale);
                                    }
                                } else if (comptime kv_q4) {
                                    const is_sink = if (comptime paged) (cell & 0x8000_0000) != 0 else cell < sealkv.sink_tokens;
                                    if (is_sink) {
                                        const sink_pos = if (comptime paged) (cell & 0x7FFF_FFFF) else cell;
                                        const val_row = qsaSinkValues(b, rowSlot(b, token), sink_pos) + kv_head * qsa_head_dim;
                                        for (0..qsa_head_dim) |dim| {
                                            acc[dim] = @mulAdd(f32, weight, @as(f32, val_row[dim]), acc[dim] * rescale);
                                        }
                                    } else {
                                        const v_head = qsaValHeadQ4(b, cell, kv_head);
                                        for (0..qsa_head_dim) |dim| {
                                            acc[dim] = @mulAdd(f32, weight, sealkv.loadQ4Elem(v_head, @intCast(dim)), acc[dim] * rescale);
                                        }
                                    }
                                } else {
                                    const val_row = qsaValues(b, cell) + kv_head * qsa_head_dim;
                                    for (0..qsa_head_dim) |dim| {
                                        acc[dim] = @mulAdd(f32, weight, @as(f32, val_row[dim]), acc[dim] * rescale);
                                    }
                                }
                            }
                            const out_ptr = b.reg("qsa_flash_out", token) + (q_head * qsa_flash_splits + split) * qsa_head_dim;
                            for (0..qsa_head_dim) |dim| out_ptr[dim] = acc[dim];
                            b.reg("qsa_flash_ml", token)[ml_base] = m_cur;
                            b.reg("qsa_flash_ml", token)[ml_base + 1] = l_cur;
                        }
                    }
                }
            };
            return .{
                .name = "qsa_flash_split",
                .lanes = lanes,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = k_tile_bytes * 2,
                .own_grid = true,
            };
        }

        /// Single 16-CTA x 256-thread FlashDecoding merge + output sigmoid gate +
        /// SMEM sub-block quantisation directly into `qsa_gated_q/s/n` (zero HBM
        /// round-trips for `qsa_pregate` / `qsa_gated`).
        fn qsaFlashReduce() desc.Phase {
            const w_bytes: usize = qsa_flash_splits * 4;
            const out_bytes: usize = qsa_head_dim * 4;
            const subs_per_head = qsa_head_dim / quant.act.sub_elems;
            comptime std.debug.assert(qsa_flash_splits == quant.float.row_lanes and qsa_head_dim == 256);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * qsa_n_head * qsa_head_dim;
                }
                fn prepare(x: anytype, b: anytype, first: u32) void {
                    const head_global = first / qsa_head_dim;
                    const token = head_global / qsa_n_head;
                    const head = head_global % qsa_n_head;
                    const ml_base = b.reg("qsa_flash_ml", token) + head * qsa_flash_splits * 2;
                    const w_smem = x.staged(f32, 0);
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        if (x.lane < qsa_flash_splits) {
                            const m_s = ml_base[x.lane * 2];
                            const l_s = ml_base[x.lane * 2 + 1];
                            const m_global = quant.group.warpMax(qsa_flash_splits, m_s);
                            const scale_s: f32 = if (l_s == 0.0) 0.0 else fastExp2(m_s - m_global);
                            const l_global = quant.group.warpSum(qsa_flash_splits, l_s * scale_s);
                            w_smem[x.lane] = scale_s * (1.0 / l_global);
                        }
                    } else if (x.lane == 0) {
                        var m_global: f32 = ml_base[0];
                        for (1..qsa_flash_splits) |split| m_global = @max(m_global, ml_base[split * 2]);
                        var scales: [qsa_flash_splits]f32 = undefined;
                        var l_parts: [qsa_flash_splits]f32 = undefined;
                        for (0..qsa_flash_splits) |split| {
                            const m_s = ml_base[split * 2];
                            const l_s = ml_base[split * 2 + 1];
                            scales[split] = if (l_s == 0.0) 0.0 else fastExp2(m_s - m_global);
                            l_parts[split] = l_s * scales[split];
                        }
                        const inv_l = 1.0 / quant.group.sum(qsa_flash_splits, &l_parts);
                        for (0..qsa_flash_splits) |split| w_smem[split] = scales[split] * inv_l;
                    }
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    const head_global = item / qsa_head_dim;
                    const token = head_global / qsa_n_head;
                    const head = head_global % qsa_n_head;
                    const dim = item % qsa_head_dim;
                    const w_smem = x.staged(f32, 0);
                    const flash_out = b.reg("qsa_flash_out", token) + head * qsa_flash_splits * qsa_head_dim + dim;
                    var acc: f32 = 0;
                    for (0..qsa_flash_splits) |split| {
                        const weight = w_smem[split];
                        if (weight != 0.0) acc = @mulAdd(f32, flash_out[split * qsa_head_dim], weight, acc);
                    }
                    if (comptime kv_q4) {
                        x.staged(f32, w_bytes)[dim] = acc;
                    } else {
                        const gated = acc * mathx.fastSigmoid(b.reg("qsa_gate", token)[head * qsa_head_dim + dim]);
                        x.staged(f32, w_bytes)[dim] = gated;
                    }
                }
                fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                    if (comptime kv_q4) {
                        const head_global = first / qsa_head_dim;
                        const token = head_global / qsa_n_head;
                        const head = head_global % qsa_n_head;
                        const out_smem = x.staged(f32, w_bytes);
                        if (comptime builtin.cpu.arch == .nvptx64) {
                            if (x.lane < quant.float.row_lanes) {
                                var o_vec: [8]f32 = undefined;
                                inline for (0..8) |off| o_vec[off] = out_smem[x.lane * 8 + off];
                                sealkv.invRht256Warp(&o_vec, x.lane);
                                const gate = b.reg("qsa_gate", token) + head * qsa_head_dim + x.lane * 8;
                                inline for (0..8) |off| {
                                    out_smem[x.lane * 8 + off] = o_vec[off] * mathx.fastSigmoid(gate[off]);
                                }
                            }
                            asm volatile ("bar.sync 0;");
                        } else if (x.lane == 0) {
                            var tmp: [qsa_head_dim]f32 = undefined;
                            for (0..qsa_head_dim) |d| tmp[d] = out_smem[d];
                            sealkv.invRht256Cpu(&tmp);
                            const gate = b.reg("qsa_gate", token) + head * qsa_head_dim;
                            for (0..qsa_head_dim) |d| out_smem[d] = tmp[d] * mathx.fastSigmoid(gate[d]);
                        }
                    }
                    if (x.lane < subs_per_head) {
                        const head_global = first / qsa_head_dim;
                        const token = head_global / qsa_n_head;
                        const head = head_global % qsa_n_head;
                        const sub = head * subs_per_head + x.lane;
                        quant.act.quantizeSub(
                            quant.rows.act_order,
                            x.staged(f32, w_bytes) + x.lane * quant.act.sub_elems,
                            b.regInts(qsa_op.words, token) + sub * quant.act.words,
                            &b.reg(qsa_op.scales, token)[sub],
                            &b.regAs(i32, qsa_op.sums, token)[sub],
                        );
                    }
                }
            };
            return .{
                .name = "qsa_flash_reduce",
                .lanes = qsa_head_dim,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = w_bytes + out_bytes,
                .prepare = impl.prepare,
                .ctaAfter = impl.ctaAfter,
                .own_grid = true,
            };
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
            var most: f32 = row[start];
            var slot = start + 1;
            while (slot < end) : (slot += 1) most = @max(most, row[slot]);
            b.reg("qsa_bmax", token)[item] = most;
        }

        fn qsaScoreMax(b: anytype, token: u32, head: u32) void {
            const n_sel = b.regInts("qsa_sel_count", token)[0];
            const blocks = (n_sel + qsa_bmax_width - 1) / qsa_bmax_width;
            const maxima = b.reg("qsa_bmax", token) + head * qsa_bmax_blocks;
            var most: f32 = maxima[0];
            var blk: u32 = 1;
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
                const v_val: f32 = if (comptime kv_q8)
                    loadQ8Elem(qsaValHeadQ8(b, cell, kv_head), dim)
                else
                    qsaValues(b, cell)[kv_head * qsa_head_dim + dim];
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
            const pos = rowPos(b, token);
            const slot = rowSlot(b, token);
            const multi = isMultiClient(b);
            const ring = b.state("ple_conv") + (if (comptime paged) @as(u64, slot) * ple_slot_stride else 0) + @as(u64, ch) * ple_cells;
            const weights = view(f16, b.tensor("ple_conv1d")) + @as(u64, ch) * dims.ple_conv_kernel;
            const cur_val = b.reg("ple_cn", token)[ch];
            var acc: f32 = 0;
            inline for (0..dims.ple_conv_kernel - 1) |tap_idx| {
                const lag: u32 = @intCast((dims.ple_conv_kernel - 1 - tap_idx) * dims.ple_ngram_size);
                const past: f32 = if (!multi and lag <= token)
                    b.reg("ple_cn", token - lag)[ch]
                else if (pos >= lag)
                    ring[(pos - lag) % ple_cells]
                else
                    0;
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

        /// Single 64-CTA x 32-thread fused DeltaNet conv1d + SiLU + Q/K L2 norm +
        /// beta/gate (zero global barriers, zero `gdn_conv_silu[0..4095]` traffic,
        /// bit-identical to `gdn_conv_silu_ba + gdn_qk_l2`).
        fn gdnConvQkBa() desc.Phase {
            const chunks = conv_ch / head_dim;
            comptime std.debug.assert(chunks == 64 and head_dim == 128 and conv_ch == 8192);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * chunks * quant.float.row_lanes;
                }
                inline fn convSilu4(b: anytype, token: u32, ch_base: u32) @Vector(4, f32) {
                    const pos = rowPos(b, token);
                    const slot = rowSlot(b, token);
                    const multi = isMultiClient(b);
                    const slot_off: u64 = if (comptime paged) @as(u64, slot) * conv_slot_stride else 0;
                    const qkvz = b.reg("gdn_qkvz", token) + ch_base;
                    const qkvz_space = comptime @typeInfo(@TypeOf(qkvz)).pointer.attrs.@"addrspace" orelse .generic;
                    const cur_vec = @as(*align(16) addrspace(qkvz_space) const @Vector(4, f32), @ptrCast(@alignCast(qkvz))).*;
                    var silu: @Vector(4, f32) = undefined;
                    inline for (0..4) |lane| {
                        const ch = ch_base + @as(u32, @intCast(lane));
                        const ring = b.state("ssm_conv") + slot_off + @as(u64, ch) * conv_cells;
                        const weights = b.tensor("ssm_conv1d") + @as(u64, ch) * dims.ssm_conv_kernel;
                        const cur_val = cur_vec[lane];
                        var acc: f32 = 0;
                        inline for (0..conv_lags) |tap_idx| {
                            const lag: u32 = conv_lags - @as(u32, @intCast(tap_idx));
                            const past: f32 = if (!multi and lag <= token)
                                b.reg("gdn_qkvz", token - lag)[ch]
                            else if (pos >= lag)
                                ring[(pos - lag) % conv_cells]
                            else
                                0;
                            acc = @mulAdd(f32, past, weights[tap_idx], acc);
                        }
                        acc = @mulAdd(f32, cur_val, weights[conv_lags], acc);
                        ring[pos % conv_cells] = cur_val;
                        silu[lane] = acc * mathx.fastSigmoid(acc);
                    }
                    return silu;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    const warp = item / quant.float.row_lanes;
                    const token = warp / chunks;
                    const chunk = warp % chunks;
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const member = x.lane;
                        const ch_base = chunk * head_dim + member * 4;
                        const silu = convSilu4(b, token, ch_base);
                        if (chunk < 2 * n_k_heads) {
                            var sq: f32 = 0;
                            inline for (0..4) |lane| sq = @mulAdd(f32, silu[lane], silu[lane], sq);
                            const total = quant.group.warpSum(quant.float.row_lanes, sq);
                            const scale: @Vector(4, f32) = @splat(1.0 / @sqrt(total + dims.norm_eps));
                            const dst = if (chunk < n_k_heads)
                                b.reg("gdn_q", token) + chunk * head_dim + member * 4
                            else
                                b.reg("gdn_k", token) + (chunk - n_k_heads) * head_dim + member * 4;
                            const dst_space = comptime @typeInfo(@TypeOf(dst)).pointer.attrs.@"addrspace" orelse .generic;
                            @as(*align(16) addrspace(dst_space) @Vector(4, f32), @ptrCast(@alignCast(dst))).* = silu * scale;
                        } else {
                            const dst = b.reg("gdn_conv_silu", token) + ch_base;
                            const dst_space = comptime @typeInfo(@TypeOf(dst)).pointer.attrs.@"addrspace" orelse .generic;
                            @as(*align(16) addrspace(dst_space) @Vector(4, f32), @ptrCast(@alignCast(dst))).* = silu;
                            if (member == 0) deltaBetaGate(b, token, chunk - 2 * n_k_heads);
                        }
                    } else if (x.lane == 0) {
                        if (chunk < 2 * n_k_heads) {
                            var vals: [head_dim]f32 = undefined;
                            var parts: [quant.float.row_lanes]f32 = undefined;
                            for (0..quant.float.row_lanes) |member| {
                                const ch_base = chunk * head_dim + @as(u32, @intCast(member)) * 4;
                                const silu = convSilu4(b, token, ch_base);
                                var sq: f32 = 0;
                                inline for (0..4) |lane| {
                                    vals[member * 4 + lane] = silu[lane];
                                    sq = @mulAdd(f32, silu[lane], silu[lane], sq);
                                }
                                parts[member] = sq;
                            }
                            const total = quant.group.sum(quant.float.row_lanes, &parts);
                            const scale = 1.0 / @sqrt(total + dims.norm_eps);
                            const dst = if (chunk < n_k_heads)
                                b.reg("gdn_q", token) + chunk * head_dim
                            else
                                b.reg("gdn_k", token) + (chunk - n_k_heads) * head_dim;
                            for (0..head_dim) |dim| dst[dim] = vals[dim] * scale;
                        } else {
                            for (0..quant.float.row_lanes) |member| {
                                const ch_base = chunk * head_dim + @as(u32, @intCast(member)) * 4;
                                const silu = convSilu4(b, token, ch_base);
                                inline for (0..4) |lane| b.reg("gdn_conv_silu", token)[ch_base + @as(u32, @intCast(lane))] = silu[lane];
                            }
                            deltaBetaGate(b, token, chunk - 2 * n_k_heads);
                        }
                    }
                }
            };
            return .{
                .name = "gdn_conv_qk_ba",
                .lanes = quant.float.row_lanes,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        fn deltaOutAfter(b: anytype, token: u32, head: u32, member: u32, total: f32) void {
            const subs_per_head = head_dim / quant.act.sub_elems;
            if (member >= subs_per_head) return;
            const scale = rmsScale(total, head_dim, dims.norm_eps);
            const base = member * quant.act.sub_elems;
            const head_off = head * head_dim + base;
            const src = b.reg("gdn_attn_out", token) + head_off;
            const norm_w = b.tensor("ssm_norm") + base;
            const z_ptr = b.reg("gdn_qkvz", token) + conv_ch + head_off;
            var buf: [quant.act.sub_elems]f32 = undefined;
            inline for (0..quant.act.sub_elems) |off| {
                buf[off] = (src[off] * scale * norm_w[off]) * mathx.fastSigmoid(z_ptr[off]);
            }
            const sub = head * subs_per_head + member;
            quant.act.quantizeSub(
                quant.rows.act_order,
                &buf,
                b.regInts(gdn_op.words, token) + sub * quant.act.words,
                &b.reg(gdn_op.scales, token)[sub],
                &b.regAs(i32, gdn_op.sums, token)[sub],
            );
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
            const pos = rowPos(b, token);
            const slot = rowSlot(b, token);
            const multi = isMultiClient(b);
            const ring = b.state("ssm_conv") + (if (comptime paged) @as(u64, slot) * conv_slot_stride else 0) + @as(u64, ch) * conv_cells;
            const weights = b.tensor("ssm_conv1d") + @as(u64, ch) * dims.ssm_conv_kernel;
            const cur_val = b.reg("gdn_qkvz", token)[ch];
            var acc: f32 = 0;
            // Taps 0..conv_lags-1 read oldest to most recent past position.
            inline for (0..conv_lags) |tap_idx| {
                const lag: u32 = conv_lags - @as(u32, @intCast(tap_idx));
                const past: f32 = if (!multi and lag <= token)
                    b.reg("gdn_qkvz", token - lag)[ch]
                else if (pos >= lag)
                    ring[(pos - lag) % conv_cells]
                else
                    0;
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

        inline fn ssmPrevSlot(pos: u32) u64 {
            if (comptime ssm_slots == 1) return 0;
            return @as(u64, (pos + ssm_slots - 1) % ssm_slots) * ssm_elems;
        }

        inline fn ssmCurSlot(pos: u32) u64 {
            if (comptime ssm_slots == 1) return 0;
            return @as(u64, pos % ssm_slots) * ssm_elems;
        }

        /// Multi-row warp-coalesced Gated DeltaNet recurrence + query readout +
        /// fused last-CTA-per-head gated RMSNorm and Q8_0 quantisation:
        /// loads `ssm_state` ONCE into 4 registers per lane from the previous
        /// ring slot, steps sequentially over `0..rows` in registers, writes
        /// each step's snapshot into `(pos + tok) % ssm_slots` (zero-copy
        /// speculative rollback on `setPosition`), writes `gdn_attn_out`, and
        /// the 32nd (last) CTA of each V-head immediately runs `gdn_out_norm_gated`
        /// across warps `0..rows` in parallel without launching a second kernel
        /// (-30 launches, zero reduction of the 1024-CTA HBM-bound grid).
        fn gdnDeltaUpdateSq() desc.Phase {
            const per_cta = 4;
            const ctas_per_head = head_dim / per_cta;
            const subs_per_head = head_dim / quant.act.sub_elems;
            const flag_off = per_cta * head_dim * 4;
            comptime std.debug.assert(head_dim % per_cta == 0 and cfg.max_rows <= 8);
            const impl = struct {
                fn items(_: u32) u32 {
                    return dims.ssm_d_inner * quant.float.row_lanes;
                }
                fn run(_: anytype, b: anytype, item_lane: u32) void {
                    const item = item_lane / quant.float.row_lanes;
                    const member = item_lane % quant.float.row_lanes;
                    const head = item / head_dim;
                    const row = item % head_dim;
                    const qk_head = head % n_k_heads;
                    const pos0 = b.step().pos;
                    const live = b.step().rows;
                    const state_base = b.state("ssm_state");
                    const state_space = comptime @typeInfo(@TypeOf(state_base)).pointer.attrs.@"addrspace" orelse .generic;
                    const cell_off = (@as(u64, head) * head_dim + row) * head_dim;

                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const S4 = *align(16) addrspace(state_space) @Vector(4, f32);
                        const S4Const = *align(16) addrspace(state_space) const @Vector(4, f32);
                        if (isMultiClient(b)) {
                            // Software-pipelined multi-slot GDN update: prefetch `s_next`
                            // for `tok + 1` before storing `s_vec` for `tok` to overlap
                            // HBM read latency across independent client slots.
                            var cur_slot = rowSlot(b, 0);
                            var s_vec = @as(S4Const, @ptrCast(@alignCast(state_base + @as(u64, rowPrevSlot(b, 0)) * ssm_elems + cell_off + member * 4))).*;
                            var tok: u32 = 0;
                            while (tok < live) : (tok += 1) {
                                const next_slot = if (tok + 1 < live) rowSlot(b, tok + 1) else 0;
                                const s_next = if (tok + 1 < live)
                                    @as(S4Const, @ptrCast(@alignCast(state_base + @as(u64, rowPrevSlot(b, tok + 1)) * ssm_elems + cell_off + member * 4))).*
                                else
                                    s_vec;
                                const decay = mathx.exp(b.reg("gdn_gate", tok)[head]);
                                const beta = b.reg("gdn_beta", tok)[head];
                                const v_val = b.reg("gdn_conv_silu", tok)[2 * qk_width + item];
                                const k_ptr = b.reg("gdn_k", tok) + qk_head * head_dim + member * 4;
                                const q_ptr = b.reg("gdn_q", tok) + qk_head * head_dim + member * 4;
                                const k_space = comptime @typeInfo(@TypeOf(k_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                const q_space = comptime @typeInfo(@TypeOf(q_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                const k_vec = @as(*align(16) addrspace(k_space) const @Vector(4, f32), @ptrCast(@alignCast(k_ptr))).*;
                                const q_vec = @as(*align(16) addrspace(q_space) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                                const decayed = s_vec * @as(@Vector(4, f32), @splat(decay));
                                var sk_part: f32 = 0;
                                inline for (0..4) |lane| sk_part = @mulAdd(f32, decayed[lane], k_vec[lane], sk_part);
                                const sk_total = quant.group.warpSum(quant.float.row_lanes, sk_part);
                                const delta_j = (v_val - sk_total) * beta;
                                s_vec = @mulAdd(@Vector(4, f32), k_vec, @as(@Vector(4, f32), @splat(delta_j)), decayed);
                                @as(S4, @ptrCast(@alignCast(state_base + @as(u64, cur_slot) * ssm_elems + cell_off + member * 4))).* = s_vec;
                                var sq_part: f32 = 0;
                                inline for (0..4) |lane| sq_part = @mulAdd(f32, s_vec[lane], q_vec[lane], sq_part);
                                const sq_total = quant.group.warpSum(quant.float.row_lanes, sq_part);
                                if (member == 0) b.reg("gdn_attn_out", tok)[item] = sq_total * gdn_scale;
                                s_vec = s_next;
                                cur_slot = next_slot;
                            }
                        } else {
                            var s_vec = @as(S4Const, @ptrCast(@alignCast(state_base + ssmPrevSlot(pos0) + cell_off + member * 4))).*;
                            var tok: u32 = 0;
                            while (tok < live) : (tok += 1) {
                                const decay = mathx.exp(b.reg("gdn_gate", tok)[head]);
                                const beta = b.reg("gdn_beta", tok)[head];
                                const v_val = b.reg("gdn_conv_silu", tok)[2 * qk_width + item];
                                const k_ptr = b.reg("gdn_k", tok) + qk_head * head_dim + member * 4;
                                const q_ptr = b.reg("gdn_q", tok) + qk_head * head_dim + member * 4;
                                const k_space = comptime @typeInfo(@TypeOf(k_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                const q_space = comptime @typeInfo(@TypeOf(q_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                const k_vec = @as(*align(16) addrspace(k_space) const @Vector(4, f32), @ptrCast(@alignCast(k_ptr))).*;
                                const q_vec = @as(*align(16) addrspace(q_space) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                                const decayed = s_vec * @as(@Vector(4, f32), @splat(decay));
                                var sk_part: f32 = 0;
                                inline for (0..4) |lane| sk_part = @mulAdd(f32, decayed[lane], k_vec[lane], sk_part);
                                const sk_total = quant.group.warpSum(quant.float.row_lanes, sk_part);
                                const delta_j = (v_val - sk_total) * beta;
                                s_vec = @mulAdd(@Vector(4, f32), k_vec, @as(@Vector(4, f32), @splat(delta_j)), decayed);
                                @as(S4, @ptrCast(@alignCast(state_base + ssmCurSlot(pos0 + tok) + cell_off + member * 4))).* = s_vec;
                                var sq_part: f32 = 0;
                                inline for (0..4) |lane| sq_part = @mulAdd(f32, s_vec[lane], q_vec[lane], sq_part);
                                const sq_total = quant.group.warpSum(quant.float.row_lanes, sq_part);
                                if (member == 0) b.reg("gdn_attn_out", tok)[item] = sq_total * gdn_scale;
                            }
                        }
                    } else if (member == 0) {
                        var s_row: [head_dim]f32 = undefined;
                        if (!isMultiClient(b)) {
                            const prev_ptr = state_base + ssmPrevSlot(pos0) + cell_off;
                            for (0..head_dim) |col| s_row[col] = prev_ptr[col];
                        }
                        var tok: u32 = 0;
                        while (tok < live) : (tok += 1) {
                            if (isMultiClient(b)) {
                                const prev_ptr = state_base + @as(u64, rowPrevSlot(b, tok)) * ssm_elems + cell_off;
                                for (0..head_dim) |col| s_row[col] = prev_ptr[col];
                            }
                            const decay = mathx.exp(b.reg("gdn_gate", tok)[head]);
                            const beta = b.reg("gdn_beta", tok)[head];
                            const v_val = b.reg("gdn_conv_silu", tok)[2 * qk_width + item];
                            const k_row = b.reg("gdn_k", tok) + qk_head * head_dim;
                            const q_row = b.reg("gdn_q", tok) + qk_head * head_dim;
                            var sk_parts: [quant.float.row_lanes]f32 = undefined;
                            for (0..quant.float.row_lanes) |lane| {
                                var acc: f32 = 0;
                                inline for (0..4) |off| {
                                    const col = lane * 4 + off;
                                    acc = @mulAdd(f32, s_row[col] * decay, k_row[col], acc);
                                }
                                sk_parts[lane] = acc;
                            }
                            const sk_total = quant.group.sum(quant.float.row_lanes, &sk_parts);
                            const delta_j = (v_val - sk_total) * beta;
                            const cur_off = if (isMultiClient(b)) @as(u64, rowSlot(b, tok)) * ssm_elems else ssmCurSlot(pos0 + tok);
                            const cur_ptr = state_base + cur_off + cell_off;
                            var sq_parts: [quant.float.row_lanes]f32 = undefined;
                            for (0..quant.float.row_lanes) |lane| {
                                var acc: f32 = 0;
                                inline for (0..4) |off| {
                                    const col = lane * 4 + off;
                                    const updated = @mulAdd(f32, k_row[col], delta_j, s_row[col] * decay);
                                    s_row[col] = updated;
                                    cur_ptr[col] = updated;
                                    acc = @mulAdd(f32, updated, q_row[col], acc);
                                }
                                sq_parts[lane] = acc;
                            }
                            b.reg("gdn_attn_out", tok)[item] = quant.group.sum(quant.float.row_lanes, &sq_parts) * gdn_scale;
                        }
                    }
                }
                fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                    const head = first / (head_dim * quant.float.row_lanes);
                    const live = b.step().rows;
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const warp = x.lane / quant.float.row_lanes;
                        const member = x.lane % quant.float.row_lanes;
                        // `exec.round` already ran `bar.sync 0` before `ctaAfter`, so
                        // all 4 warps' `gdn_attn_out` writes happen-before lane 0's
                        // cumulative `atom.global.acq_rel.gpu` (single `MEMBAR.ALL.GPU`).
                        if (x.lane == 0) {
                            const done_ptr = b.regInts("gdn_head_done", 0) + head;
                            const old = asm volatile ("atom.global.acq_rel.gpu.add.u32 %[old], [%[ptr]], 1;"
                                : [old] "=r" (-> u32),
                                : [ptr] "l" (done_ptr),
                            );
                            const is_last: u32 = @intFromBool(old == ctas_per_head - 1);
                            if (is_last != 0) {
                                asm volatile ("st.global.relaxed.gpu.u32 [%[ptr]], 0;"
                                    :
                                    : [ptr] "l" (done_ptr),
                                );
                            }
                            x.staged(u32, flag_off)[0] = is_last;
                        }
                        asm volatile ("bar.sync 0;");
                        if (x.staged(u32, flag_off)[0] == 0) return;

                        // Read `gdn_attn_out` via `.cg` (L2 cache-global) so
                        // stale SM-local L1 lines from earlier layers can never
                        // mask another SM's newly written rows.
                        const head_base = head * head_dim;
                        const warp_smem = x.staged(f32, 0) + warp * head_dim;
                        var tok: u32 = warp;
                        while (tok < live) : (tok += per_cta) {
                            const attn_ptr = b.reg("gdn_attn_out", tok) + head_base + member * 4;
                            var v0: f32 = undefined;
                            var v1: f32 = undefined;
                            var v2: f32 = undefined;
                            var v3: f32 = undefined;
                            asm volatile ("ld.global.cg.v4.f32 {%[v0], %[v1], %[v2], %[v3]}, [%[ptr]];"
                                : [v0] "=f" (v0),
                                  [v1] "=f" (v1),
                                  [v2] "=f" (v2),
                                  [v3] "=f" (v3),
                                : [ptr] "l" (attn_ptr),
                            );
                            const vals: @Vector(4, f32) = .{ v0, v1, v2, v3 };
                            const sq_part = quant.float.dotQuad(f32, vals, vals);
                            const total = quant.group.warpSum(quant.float.row_lanes, sq_part);
                            const scale = rmsScale(total, head_dim, dims.norm_eps);

                            const norm_w = quant.float.quad(b.tensor("ssm_norm"), member * 4);
                            const z_vec = quant.float.quad(b.reg("gdn_qkvz", tok), conv_ch + head_base + member * 4);
                            var gated: @Vector(4, f32) = undefined;
                            inline for (0..4) |k| {
                                gated[k] = (vals[k] * scale * norm_w[k]) * mathx.fastSigmoid(z_vec[k]);
                            }
                            @as(*align(16) addrspace(.shared) @Vector(4, f32), @ptrCast(@alignCast(warp_smem + member * 4))).* = gated;
                            asm volatile ("bar.warp.sync 0xffffffff;");

                            if (member < subs_per_head) {
                                const sub = head * subs_per_head + member;
                                quant.act.quantizeSub(
                                    quant.rows.act_order,
                                    warp_smem + member * quant.act.sub_elems,
                                    b.regInts(gdn_op.words, tok) + sub * quant.act.words,
                                    &b.reg(gdn_op.scales, tok)[sub],
                                    &b.regAs(i32, gdn_op.sums, tok)[sub],
                                );
                            }
                            asm volatile ("bar.warp.sync 0xffffffff;");
                        }
                    } else {
                        const cta_in_head = (first / (per_cta * quant.float.row_lanes)) % ctas_per_head;
                        if (cta_in_head == ctas_per_head - 1 and x.lane == 0) {
                            var tok: u32 = 0;
                            while (tok < live) : (tok += 1) {
                                var sq_parts: [quant.float.row_lanes]f32 = undefined;
                                for (0..quant.float.row_lanes) |lane| {
                                    sq_parts[lane] = deltaOutSq(b, tok, head, @intCast(lane));
                                }
                                const total = quant.group.sum(quant.float.row_lanes, &sq_parts);
                                for (0..subs_per_head) |sub_in_head| {
                                    deltaOutAfter(b, tok, head, @intCast(sub_in_head), total);
                                }
                            }
                        }
                    }
                }
            };
            return .{
                .name = "gdn_delta_update_sq",
                .lanes = quant.float.row_lanes * per_cta,
                .items = impl.items,
                .run = impl.run,
                .ctaAfter = impl.ctaAfter,
                .scratch_bytes = flag_off + 16,
                .own_grid = true,
            };
        }

        /// Warp-coalesced Gated DeltaNet state update (`1` warp = `32` lanes × `4`
        /// contiguous floats = `128` state columns per `(v_head, row_j)`).
        fn deltaSkPart(b: anytype, token: u32, item: u32, member: u32) f32 {
            const head = item / head_dim;
            const row = item % head_dim;
            const qk_head = head % n_k_heads;
            const pos = rowPos(b, token);
            const prev_off = if (isMultiClient(b)) @as(u64, rowPrevSlot(b, token)) * ssm_elems else ssmPrevSlot(pos);
            const decay = mathx.exp(b.reg("gdn_gate", token)[head]);
            const k_ptr = b.reg("gdn_k", token) + qk_head * head_dim + member * 4;
            const s_ptr = b.state("ssm_state") + prev_off + (@as(u64, head) * head_dim + row) * head_dim + member * 4;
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
            const pos = rowPos(b, token);
            const prev_off = if (isMultiClient(b)) @as(u64, rowPrevSlot(b, token)) * ssm_elems else ssmPrevSlot(pos);
            const cur_off = if (isMultiClient(b)) @as(u64, rowSlot(b, token)) * ssm_elems else ssmCurSlot(pos);
            const v_val = b.reg("gdn_conv_silu", token)[2 * qk_width + item];
            const decay = mathx.exp(b.reg("gdn_gate", token)[head]);
            const beta = b.reg("gdn_beta", token)[head];
            const delta_j = (v_val - sk_total) * beta;

            const k_ptr = b.reg("gdn_k", token) + qk_head * head_dim + member * 4;
            const s_prev_ptr = b.state("ssm_state") + prev_off + (@as(u64, head) * head_dim + row) * head_dim + member * 4;
            const s_cur_ptr = b.state("ssm_state") + cur_off + (@as(u64, head) * head_dim + row) * head_dim + member * 4;
            const k_space = comptime @typeInfo(@TypeOf(k_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const s_space = comptime @typeInfo(@TypeOf(s_prev_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const k_vec = @as(*align(16) addrspace(k_space) const @Vector(4, f32), @ptrCast(@alignCast(k_ptr))).*;
            const s_prev = @as(*align(16) addrspace(s_space) const @Vector(4, f32), @ptrCast(@alignCast(s_prev_ptr))).*;
            const s_cur: *align(16) addrspace(s_space) @Vector(4, f32) = @ptrCast(@alignCast(s_cur_ptr));
            const decayed = s_prev * @as(@Vector(4, f32), @splat(decay));
            s_cur.* = @mulAdd(@Vector(4, f32), k_vec, @as(@Vector(4, f32), @splat(delta_j)), decayed);
        }

        fn deltaSqPart(b: anytype, token: u32, item: u32, member: u32) f32 {
            const head = item / head_dim;
            const row = item % head_dim;
            const qk_head = head % n_k_heads;
            const pos = rowPos(b, token);
            const cur_off = if (isMultiClient(b)) @as(u64, rowSlot(b, token)) * ssm_elems else ssmCurSlot(pos);
            const q_ptr = b.reg("gdn_q", token) + qk_head * head_dim + member * 4;
            const s_ptr = b.state("ssm_state") + cur_off + (@as(u64, head) * head_dim + row) * head_dim + member * 4;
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

        fn routerAndShexpPhase() desc.Phase {
            // 4 warps/CTA (128 threads) per output row across 257 CTAs (= 1028 warps,
            // 12.5 warps/SM on RTX 3090 vs 3.1 warps/SM at 1 warp/CTA): every warp
            // issues 4 coalesced 128-bit weight loads once across all live token rows.
            // The 257th (last) CTA immediately runs multi-row top-8 softmax + sorted
            // expert deduplication in `ctaAfter` via `moe_router_done` (-40 launches).
            const warps_per_row: u32 = 4;
            const cta_lanes: u32 = quant.float.row_lanes * warps_per_row;
            const n_rows: u32 = dims.n_expert + 1;
            const quads_per_lane: u32 = width / (cta_lanes * 4);
            comptime std.debug.assert(width == cta_lanes * 4 * quads_per_lane and dims.n_expert == 256 and dims.top_k == 8 and cfg.max_rows <= 8);
            const smem_stride: u32 = if (builtin.cpu.arch == .nvptx64) warps_per_row else cta_lanes;
            const flag_off: u32 = cfg.max_rows * dims.top_k * 4; // up to 256 B (after `smem_topk[max_rows * 8]`)
            const masks_off: u32 = flag_off + 16;
            const shared = struct {
                fn items(_: u32) u32 {
                    return n_rows * cta_lanes;
                }
                fn prepare(x: anytype, b: anytype, first: u32) void {
                    const row_idx = first / cta_lanes;
                    const warp = x.lane / quant.float.row_lanes;
                    const lane = x.lane % quant.float.row_lanes;
                    const row_ptr = if (row_idx < dims.n_expert)
                        b.tensor("ffn_gate_inp") + @as(u64, row_idx) * width
                    else
                        b.tensor("ffn_gate_inp_shexp");
                    const live = b.step().rows;
                    var weights: [quads_per_lane]@Vector(4, f32) = undefined;
                    inline for (0..quads_per_lane) |q| {
                        const pos = (warp * quads_per_lane + @as(u32, @intCast(q))) * (quant.float.row_lanes * 4) + lane * 4;
                        weights[q] = quant.float.quad(row_ptr, pos);
                    }
                    const smem = x.staged(f32, 0);
                    inline for (0..cfg.max_rows) |token| {
                        if (token < live) {
                            const cur_vec = b.regEntry("cur", token, 1);
                            var vals: [quads_per_lane]@Vector(4, f32) = undefined;
                            inline for (0..quads_per_lane) |q| {
                                const pos = (warp * quads_per_lane + @as(u32, @intCast(q))) * (quant.float.row_lanes * 4) + lane * 4;
                                vals[q] = quant.float.quad(cur_vec, pos);
                            }
                            var acc: f32 = 0;
                            inline for (0..quads_per_lane) |q| {
                                inline for (0..4) |k| acc = @mulAdd(f32, weights[q][k], vals[q][k], acc);
                            }
                            if (comptime builtin.cpu.arch == .nvptx64) {
                                const wsum = quant.group.warpSum(quant.float.row_lanes, acc);
                                if (lane == 0) smem[token * warps_per_row + warp] = wsum;
                            } else {
                                smem[token * cta_lanes + x.lane] = acc;
                            }
                        }
                    }
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    if (x.lane != 0) return;
                    const row_idx = item / cta_lanes;
                    const live = b.step().rows;
                    const smem = x.staged(f32, 0);
                    inline for (0..cfg.max_rows) |token| {
                        if (token < live) {
                            const total = if (comptime builtin.cpu.arch == .nvptx64) blk: {
                                const p = smem + token * warps_per_row;
                                break :blk (p[0] + p[1]) + (p[2] + p[3]);
                            } else blk: {
                                const p = smem + token * cta_lanes;
                                var ws: [warps_per_row]f32 = undefined;
                                inline for (0..warps_per_row) |w| {
                                    ws[w] = quant.group.sum(quant.float.row_lanes, @ptrCast(p + w * quant.float.row_lanes));
                                }
                                break :blk (ws[0] + ws[1]) + (ws[2] + ws[3]);
                            };
                            if (row_idx < dims.n_expert) {
                                b.reg("moe_logits", token)[row_idx] = total;
                            } else {
                                b.reg("shexp_g_logit", token)[0] = total;
                            }
                        }
                    }
                }
                fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                    const live = b.step().rows;
                    const smem_topk = x.staged(u32, 0);
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        if (x.lane == 0) {
                            const done_ptr = b.regInts("moe_router_done", 0);
                            const old = asm volatile ("atom.global.acq_rel.gpu.add.u32 %[old], [%[ptr]], 1;"
                                : [old] "=r" (-> u32),
                                : [ptr] "l" (done_ptr),
                            );
                            const is_last: u32 = @intFromBool(old == n_rows - 1);
                            if (is_last != 0) {
                                asm volatile ("st.global.relaxed.gpu.u32 [%[ptr]], 0;"
                                    :
                                    : [ptr] "l" (done_ptr),
                                );
                            }
                            x.staged(u32, flag_off)[0] = is_last;
                        }
                        asm volatile ("bar.sync 0;");
                        if (x.staged(u32, flag_off)[0] == 0) return;

                        const warp_id = x.lane / quant.float.row_lanes;
                        const lane = x.lane % quant.float.row_lanes;
                        var token: u32 = warp_id;
                        while (token < live) : (token += warps_per_row) {
                            const base = lane * 8;
                            const logits_ptr = b.reg("moe_logits", token) + base;
                            var v0: f32 = undefined;
                            var v1: f32 = undefined;
                            var v2: f32 = undefined;
                            var v3: f32 = undefined;
                            var v4: f32 = undefined;
                            var v5: f32 = undefined;
                            var v6: f32 = undefined;
                            var v7: f32 = undefined;
                            asm volatile ("ld.global.cg.v4.f32 {%[v0], %[v1], %[v2], %[v3]}, [%[ptr]];"
                                : [v0] "=f" (v0),
                                  [v1] "=f" (v1),
                                  [v2] "=f" (v2),
                                  [v3] "=f" (v3),
                                : [ptr] "l" (logits_ptr),
                            );
                            asm volatile ("ld.global.cg.v4.f32 {%[v4], %[v5], %[v6], %[v7]}, [%[ptr]];"
                                : [v4] "=f" (v4),
                                  [v5] "=f" (v5),
                                  [v6] "=f" (v6),
                                  [v7] "=f" (v7),
                                : [ptr] "l" (logits_ptr + 4),
                            );
                            var vals = [8]f32{ v0, v1, v2, v3, v4, v5, v6, v7 };
                            var picked_logit: f32 = 0;
                            var top0_logit: f32 = 0;

                            inline for (0..dims.top_k) |pick| {
                                var best_val = vals[0];
                                var best_idx = base;
                                inline for (1..8) |slot| {
                                    const val = vals[slot];
                                    if (val > best_val) {
                                        best_val = val;
                                        best_idx = base + @as(u32, @intCast(slot));
                                    }
                                }
                                comptime var step: u32 = 1;
                                inline while (step < quant.float.row_lanes) : (step *= 2) {
                                    const val_bits: u32 = @bitCast(best_val);
                                    const other_val_bits = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                                        : [out] "=r" (-> u32),
                                        : [in] "r" (val_bits),
                                          [mask] "r" (step),
                                    );
                                    const other_idx = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                                        : [out] "=r" (-> u32),
                                        : [in] "r" (best_idx),
                                          [mask] "r" (step),
                                    );
                                    const other_val: f32 = @bitCast(other_val_bits);
                                    if (other_val > best_val or (other_val == best_val and other_idx < best_idx)) {
                                        best_val = other_val;
                                        best_idx = other_idx;
                                    }
                                }
                                if (comptime pick == 0) top0_logit = best_val;
                                if (lane == pick) {
                                    picked_logit = best_val;
                                    b.regInts("moe_topk", token)[pick] = best_idx;
                                    logMoePick(b, token, pick, best_idx);
                                    if (comptime cfg.max_rows > 1) smem_topk[token * dims.top_k + pick] = best_idx;
                                }
                                inline for (0..8) |slot| {
                                    if (base + @as(u32, @intCast(slot)) == best_idx) vals[slot] = -std.math.floatMax(f32);
                                }
                            }

                            const exp_val = mathx.exp(picked_logit - top0_logit);
                            const exp_bits: u32 = @bitCast(exp_val);
                            var sum_exp: f32 = 0;
                            inline for (0..dims.top_k) |lane_i| {
                                const src_lane: u32 = @intCast(lane_i);
                                const v_bits = asm volatile ("shfl.sync.idx.b32 %[out], %[in], %[lane], 0x1f, 0xffffffff;"
                                    : [out] "=r" (-> u32),
                                    : [in] "r" (exp_bits),
                                      [lane] "r" (src_lane),
                                );
                                sum_exp += @as(f32, @bitCast(v_bits));
                            }
                            if (lane < dims.top_k) {
                                b.reg("moe_weights", token)[lane] = exp_val * (1.0 / sum_exp);
                            }
                        }

                        if (comptime cfg.max_rows > 1) {
                            asm volatile ("bar.sync 0;");
                            const dedup_lanes: u32 = if (cfg.max_rows <= 4) quant.float.row_lanes else 2 * quant.float.row_lanes;
                            if (x.lane < dedup_lanes) {
                                const total_slots = live * dims.top_k;
                                const valid = x.lane < total_slots;
                                const smem_v = x.staged(@Vector(4, u32), 0);
                                var all_exp: [cfg.max_rows][dims.top_k]u32 = undefined;
                                inline for (0..cfg.max_rows) |tok| {
                                    if (tok < live) {
                                        const vec_a = smem_v[tok * 2];
                                        const vec_b = smem_v[tok * 2 + 1];
                                        all_exp[tok] = .{ vec_a[0], vec_a[1], vec_a[2], vec_a[3], vec_b[0], vec_b[1], vec_b[2], vec_b[3] };
                                    } else {
                                        all_exp[tok] = @splat(0xffffffff);
                                    }
                                }
                                const my_exp: u32 = if (valid) smem_topk[x.lane] else 0xffffffff;
                                var is_first = valid;
                                var meta: u32 = 0;
                                if (valid) {
                                    inline for (0..cfg.max_rows) |tok| {
                                        if (tok < live) {
                                            inline for (0..dims.top_k) |pick| {
                                                const slot_idx: u32 = @intCast(tok * dims.top_k + pick);
                                                const val = all_exp[tok][pick];
                                                if (slot_idx < x.lane and val == my_exp) is_first = false;
                                                if (val == my_exp) {
                                                    // Unified 8-row meta: bits [0..7] = row_mask, bits [8 + tok*3 .. 10 + tok*3] = pick (0..7).
                                                    meta |= (@as(u32, 1) << @intCast(tok)) | (@as(u32, @intCast(pick)) << @intCast(8 + tok * 3));
                                                }
                                            }
                                        }
                                    }
                                }
                                const warp_first_mask = asm volatile (
                                    \\{
                                    \\  .reg .pred %p;
                                    \\  setp.ne.u32 %p, %[pred], 0;
                                    \\  vote.sync.ballot.b32 %[out], %p, 0xffffffff;
                                    \\}
                                    : [out] "=r" (-> u32),
                                    : [pred] "r" (@as(u32, @intFromBool(is_first))),
                                );
                                if (comptime cfg.max_rows <= 4) {
                                    if (is_first) {
                                        var rank: u32 = 0;
                                        inline for (0..cfg.max_rows) |tok| {
                                            if (tok < live) {
                                                inline for (0..dims.top_k) |pick| {
                                                    const slot_bit: u32 = @as(u32, 1) << @intCast(tok * dims.top_k + pick);
                                                    if ((warp_first_mask & slot_bit) != 0 and all_exp[tok][pick] < my_exp) rank += 1;
                                                }
                                            }
                                        }
                                        b.regInts("moe_uniq_exp", 0)[rank] = my_exp;
                                        b.regInts("moe_uniq_meta", 0)[rank] = meta;
                                    }
                                    if (x.lane == 0) {
                                        b.regInts("moe_uniq_count", 0)[0] = @popCount(warp_first_mask);
                                    }
                                } else {
                                    const smem_masks = x.staged(u32, masks_off);
                                    if (lane == 0) smem_masks[warp_id] = warp_first_mask;
                                    asm volatile ("bar.sync 1, 64;");
                                    const mask_lo = smem_masks[0];
                                    const mask_hi = smem_masks[1];
                                    if (is_first) {
                                        var rank: u32 = 0;
                                        inline for (0..cfg.max_rows) |tok| {
                                            if (tok < live) {
                                                const m_word = if (tok < 4) mask_lo else mask_hi;
                                                const base_bit: u5 = @intCast((tok % 4) * dims.top_k);
                                                inline for (0..dims.top_k) |pick| {
                                                    const slot_bit: u32 = @as(u32, 1) << (base_bit + @as(u5, @intCast(pick)));
                                                    if ((m_word & slot_bit) != 0 and all_exp[tok][pick] < my_exp) rank += 1;
                                                }
                                            }
                                        }
                                        b.regInts("moe_uniq_exp", 0)[rank] = my_exp;
                                        b.regInts("moe_uniq_meta", 0)[rank] = meta;
                                    }
                                    if (x.lane == 0) {
                                        b.regInts("moe_uniq_count", 0)[0] = @popCount(mask_lo) + @popCount(mask_hi);
                                    }
                                }
                            }
                        }
                    } else if (first / cta_lanes == n_rows - 1 and x.lane == 0) {
                        var tok: u32 = 0;
                        while (tok < live) : (tok += 1) {
                            for (0..dims.n_expert) |expert| routeTopK(b, tok, @intCast(expert));
                            routeWeights(b, tok, 0);
                            if (comptime cfg.max_rows > 1) {
                                const topk = b.regInts("moe_topk", tok);
                                for (0..dims.top_k) |pick| smem_topk[tok * dims.top_k + pick] = topk[pick];
                            }
                        }
                        if (comptime cfg.max_rows > 1) {
                            const total_slots = live * dims.top_k;
                            var uniq_count: u32 = 0;
                            var first_slots: [cfg.max_rows * dims.top_k]u32 = undefined;
                            var slot: u32 = 0;
                            while (slot < total_slots) : (slot += 1) {
                                const exp = smem_topk[slot];
                                var seen = false;
                                var prev: u32 = 0;
                                while (prev < slot) : (prev += 1) {
                                    if (smem_topk[prev] == exp) {
                                        seen = true;
                                        break;
                                    }
                                }
                                if (!seen) {
                                    first_slots[uniq_count] = exp;
                                    uniq_count += 1;
                                }
                            }
                            for (0..uniq_count) |idx| {
                                const exp = first_slots[idx];
                                var rank: u32 = 0;
                                for (0..uniq_count) |other| {
                                    if (first_slots[other] < exp) rank += 1;
                                }
                                var meta: u32 = 0;
                                inline for (0..cfg.max_rows) |token| {
                                    if (token < live) {
                                        inline for (0..dims.top_k) |pick| {
                                            if (smem_topk[token * dims.top_k + pick] == exp) {
                                                meta |= (@as(u32, 1) << @intCast(token)) | (@as(u32, @intCast(pick)) << @intCast(8 + token * 3));
                                            }
                                        }
                                    }
                                }
                                b.regInts("moe_uniq_exp", 0)[rank] = exp;
                                b.regInts("moe_uniq_meta", 0)[rank] = meta;
                            }
                            b.regInts("moe_uniq_count", 0)[0] = uniq_count;
                        }
                    }
                }
            };
            return .{
                .name = "ffn_moe_router",
                .lanes = cta_lanes,
                .items = shared.items,
                .run = shared.run,
                .ctaAfter = shared.ctaAfter,
                .scratch_bytes = @max(cfg.max_rows * smem_stride * 4, masks_off + 16),
                .prepare = shared.prepare,
                .own_grid = true,
            };
        }

        fn routerAndShexpPart(b: anytype, token: u32, idx: u32, member: u32) f32 {
            const cur_vec = b.regEntry("cur", token, 1);
            if (idx < dims.n_expert) {
                return quant.float.rowPartWideWave(16, b.tensor("ffn_gate_inp") + idx * width, cur_vec, width, member);
            }
            return quant.float.rowPartWideWave(16, b.tensor("ffn_gate_inp_shexp"), cur_vec, width, member);
        }

        fn routerAndShexpStore(b: anytype, token: u32, idx: u32, total: f32) void {
            if (idx < dims.n_expert) {
                b.reg("moe_logits", token)[idx] = total;
            } else {
                b.reg("shexp_g_logit", token)[0] = total;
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

        /// Single-warp (1 CTA x 32 threads, zero SMEM, zero `bar.sync`) register
        /// top-8 selection over 256 router logits + parallel `exp` and exact
        /// sequential-order softmax weights, bit-identical to `routeTopK + routeWeights`.
        /// When `cfg.max_rows > 1`, runs all live rows in one multi-warp CTA and
        /// fuses sorted multi-row expert deduplication into `moe_uniq_*` with
        /// zero extra kernel launches.
        fn moeTopKWarp() desc.Phase {
            comptime std.debug.assert(dims.n_expert == 256 and dims.top_k == 8 and cfg.max_rows <= 4);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    const token = item / quant.float.row_lanes;
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const lane = x.lane;
                        const base = lane * 8;
                        const logits_ptr = b.reg("moe_logits", token) + base;
                        const l_space = comptime @typeInfo(@TypeOf(logits_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                        const R4 = *align(16) addrspace(l_space) const @Vector(4, f32);
                        const vec0 = @as(R4, @ptrCast(@alignCast(logits_ptr))).*;
                        const vec1 = @as(R4, @ptrCast(@alignCast(logits_ptr + 4))).*;
                        var vals = [8]f32{ vec0[0], vec0[1], vec0[2], vec0[3], vec1[0], vec1[1], vec1[2], vec1[3] };
                        var picked_logit: f32 = 0;
                        var top0_logit: f32 = 0;

                        inline for (0..dims.top_k) |pick| {
                            var best_val = vals[0];
                            var best_idx = base;
                            inline for (1..8) |slot| {
                                const val = vals[slot];
                                if (val > best_val) {
                                    best_val = val;
                                    best_idx = base + @as(u32, @intCast(slot));
                                }
                            }
                            comptime var step: u32 = 1;
                            inline while (step < quant.float.row_lanes) : (step *= 2) {
                                const val_bits: u32 = @bitCast(best_val);
                                const other_val_bits = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                                    : [out] "=r" (-> u32),
                                    : [in] "r" (val_bits),
                                      [mask] "r" (step),
                                );
                                const other_idx = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                                    : [out] "=r" (-> u32),
                                    : [in] "r" (best_idx),
                                      [mask] "r" (step),
                                );
                                const other_val: f32 = @bitCast(other_val_bits);
                                if (other_val > best_val or (other_val == best_val and other_idx < best_idx)) {
                                    best_val = other_val;
                                    best_idx = other_idx;
                                }
                            }
                            if (comptime pick == 0) top0_logit = best_val;
                            if (lane == pick) {
                                picked_logit = best_val;
                                b.regInts("moe_topk", token)[pick] = best_idx;
                                logMoePick(b, token, pick, best_idx);
                            }
                            inline for (0..8) |slot| {
                                if (base + @as(u32, @intCast(slot)) == best_idx) vals[slot] = -std.math.floatMax(f32);
                            }
                        }

                        const exp_val = mathx.exp(picked_logit - top0_logit);
                        const exp_bits: u32 = @bitCast(exp_val);
                        var sum_exp: f32 = 0;
                        inline for (0..dims.top_k) |lane_i| {
                            const src_lane: u32 = @intCast(lane_i);
                            const v_bits = asm volatile ("shfl.sync.idx.b32 %[out], %[in], %[lane], 0x1f, 0xffffffff;"
                                : [out] "=r" (-> u32),
                                : [in] "r" (exp_bits),
                                  [lane] "r" (src_lane),
                            );
                            sum_exp += @as(f32, @bitCast(v_bits));
                        }
                        if (lane < dims.top_k) {
                            b.reg("moe_weights", token)[lane] = exp_val * (1.0 / sum_exp);
                        }
                    } else if (x.lane == 0) {
                        for (0..dims.n_expert) |expert| routeTopK(b, token, @intCast(expert));
                        routeWeights(b, token, 0);
                    }
                }
            };
            if (cfg.max_rows <= 1) return .{
                .name = "moe_topk",
                .lanes = quant.float.row_lanes,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
            const cta_lanes = cfg.max_rows * quant.float.row_lanes;
            const dedup = struct {
                fn items(_: u32) u32 {
                    return cta_lanes;
                }
                fn prepare(x: anytype, b: anytype, _: u32) void {
                    const live = b.step().rows;
                    const smem_topk = x.staged(u32, 0);
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const token = x.lane / quant.float.row_lanes;
                        const lane = x.lane % quant.float.row_lanes;
                        if (token < live) {
                            const base = lane * 8;
                            const logits_ptr = b.reg("moe_logits", token) + base;
                            const l_space = comptime @typeInfo(@TypeOf(logits_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                            const R4 = *align(16) addrspace(l_space) const @Vector(4, f32);
                            const vec0 = @as(R4, @ptrCast(@alignCast(logits_ptr))).*;
                            const vec1 = @as(R4, @ptrCast(@alignCast(logits_ptr + 4))).*;
                            var vals = [8]f32{ vec0[0], vec0[1], vec0[2], vec0[3], vec1[0], vec1[1], vec1[2], vec1[3] };
                            var picked_logit: f32 = 0;
                            var top0_logit: f32 = 0;

                            inline for (0..dims.top_k) |pick| {
                                var best_val = vals[0];
                                var best_idx = base;
                                inline for (1..8) |slot| {
                                    const val = vals[slot];
                                    if (val > best_val) {
                                        best_val = val;
                                        best_idx = base + @as(u32, @intCast(slot));
                                    }
                                }
                                comptime var step: u32 = 1;
                                inline while (step < quant.float.row_lanes) : (step *= 2) {
                                    const val_bits: u32 = @bitCast(best_val);
                                    const other_val_bits = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                                        : [out] "=r" (-> u32),
                                        : [in] "r" (val_bits),
                                          [mask] "r" (step),
                                    );
                                    const other_idx = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                                        : [out] "=r" (-> u32),
                                        : [in] "r" (best_idx),
                                          [mask] "r" (step),
                                    );
                                    const other_val: f32 = @bitCast(other_val_bits);
                                    if (other_val > best_val or (other_val == best_val and other_idx < best_idx)) {
                                        best_val = other_val;
                                        best_idx = other_idx;
                                    }
                                }
                                if (comptime pick == 0) top0_logit = best_val;
                                if (lane == pick) {
                                    picked_logit = best_val;
                                    b.regInts("moe_topk", token)[pick] = best_idx;
                                    smem_topk[token * dims.top_k + pick] = best_idx;
                                }
                                inline for (0..8) |slot| {
                                    if (base + @as(u32, @intCast(slot)) == best_idx) vals[slot] = -std.math.floatMax(f32);
                                }
                            }

                            const exp_val = mathx.exp(picked_logit - top0_logit);
                            const exp_bits: u32 = @bitCast(exp_val);
                            var sum_exp: f32 = 0;
                            inline for (0..dims.top_k) |lane_i| {
                                const src_lane: u32 = @intCast(lane_i);
                                const v_bits = asm volatile ("shfl.sync.idx.b32 %[out], %[in], %[lane], 0x1f, 0xffffffff;"
                                    : [out] "=r" (-> u32),
                                    : [in] "r" (exp_bits),
                                      [lane] "r" (src_lane),
                                );
                                sum_exp += @as(f32, @bitCast(v_bits));
                            }
                            if (lane < dims.top_k) {
                                b.reg("moe_weights", token)[lane] = exp_val * (1.0 / sum_exp);
                            }
                        }
                    } else if (x.lane == 0) {
                        var tok: u32 = 0;
                        while (tok < live) : (tok += 1) {
                            for (0..dims.n_expert) |expert| routeTopK(b, tok, @intCast(expert));
                            routeWeights(b, tok, 0);
                            const topk = b.regInts("moe_topk", tok);
                            for (0..dims.top_k) |pick| smem_topk[tok * dims.top_k + pick] = topk[pick];
                        }
                    }
                }
                fn run(x: anytype, b: anytype, _: u32) void {
                    const live = b.step().rows;
                    const total_slots = live * dims.top_k;
                    const smem_topk = x.staged(u32, 0);
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        if (x.lane >= quant.float.row_lanes) return;
                        const lane = x.lane;
                        const valid = lane < total_slots;
                        // Broadcast all live rows' top-8 expert IDs via coalesced 128-bit SMEM
                        // loads into registers so dedup + ascending rank + meta packing run
                        // without any SMEM loops or bank conflicts.
                        const smem_v = x.staged(@Vector(4, u32), 0);
                        var all_exp: [cfg.max_rows][dims.top_k]u32 = undefined;
                        inline for (0..cfg.max_rows) |tok| {
                            if (tok < live) {
                                const v0 = smem_v[tok * 2];
                                const v1 = smem_v[tok * 2 + 1];
                                all_exp[tok] = .{ v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3] };
                            } else {
                                all_exp[tok] = @splat(0xffffffff);
                            }
                        }
                        const my_exp: u32 = if (valid) smem_topk[lane] else 0xffffffff;
                        var is_first = valid;
                        var meta: u32 = 0;
                        if (valid) {
                            inline for (0..cfg.max_rows) |tok| {
                                if (tok < live) {
                                    inline for (0..dims.top_k) |pick| {
                                        const slot_idx: u32 = @intCast(tok * dims.top_k + pick);
                                        const val = all_exp[tok][pick];
                                        if (slot_idx < lane and val == my_exp) is_first = false;
                                        if (val == my_exp) {
                                            meta |= (@as(u32, 1) << @intCast(tok)) | (@as(u32, @intCast(pick)) << @intCast(4 + tok * 4));
                                        }
                                    }
                                }
                            }
                        }
                        const first_mask = asm volatile (
                            \\{
                            \\  .reg .pred %p;
                            \\  setp.ne.u32 %p, %[pred], 0;
                            \\  vote.sync.ballot.b32 %[out], %p, 0xffffffff;
                            \\}
                            : [out] "=r" (-> u32),
                            : [pred] "r" (@as(u32, @intFromBool(is_first))),
                        );
                        if (is_first) {
                            // Rank in strictly ascending expert_id order so every token's
                            // 8 experts are accumulated in the exact same order regardless
                            // of batch size (bit-exact rows=1 == rows=2 == rows=3).
                            var rank: u32 = 0;
                            inline for (0..cfg.max_rows) |tok| {
                                if (tok < live) {
                                    inline for (0..dims.top_k) |pick| {
                                        const slot_bit: u32 = @as(u32, 1) << @intCast(tok * dims.top_k + pick);
                                        if ((first_mask & slot_bit) != 0 and all_exp[tok][pick] < my_exp) rank += 1;
                                    }
                                }
                            }
                            b.regInts("moe_uniq_exp", 0)[rank] = my_exp;
                            b.regInts("moe_uniq_meta", 0)[rank] = meta;
                        }
                        if (lane == 0) {
                            b.regInts("moe_uniq_count", 0)[0] = @popCount(first_mask);
                        }
                    } else if (x.lane == 0) {
                        var uniq_count: u32 = 0;
                        var first_slots: [4 * dims.top_k]u32 = undefined;
                        var slot: u32 = 0;
                        while (slot < total_slots) : (slot += 1) {
                            const exp = smem_topk[slot];
                            var seen = false;
                            var prev: u32 = 0;
                            while (prev < slot) : (prev += 1) {
                                if (smem_topk[prev] == exp) {
                                    seen = true;
                                    break;
                                }
                            }
                            if (!seen) {
                                first_slots[uniq_count] = exp;
                                uniq_count += 1;
                            }
                        }
                        for (0..uniq_count) |idx| {
                            const exp = first_slots[idx];
                            var rank: u32 = 0;
                            for (0..uniq_count) |other| {
                                if (first_slots[other] < exp) rank += 1;
                            }
                            var meta: u32 = 0;
                            inline for (0..cfg.max_rows) |token| {
                                if (token < live) {
                                    inline for (0..dims.top_k) |pick| {
                                        if (smem_topk[token * dims.top_k + pick] == exp) {
                                            meta |= (@as(u32, 1) << @intCast(token)) | (@as(u32, @intCast(pick)) << @intCast(4 + token * 4));
                                        }
                                    }
                                }
                            }
                            b.regInts("moe_uniq_exp", 0)[rank] = exp;
                            b.regInts("moe_uniq_meta", 0)[rank] = meta;
                        }
                        b.regInts("moe_uniq_count", 0)[0] = uniq_count;
                    }
                }
            };
            return .{
                .name = "moe_topk",
                .lanes = cta_lanes,
                .items = dedup.items,
                .run = dedup.run,
                .scratch_bytes = cfg.max_rows * dims.top_k * 4,
                .prepare = dedup.prepare,
                .own_grid = true,
            };
        }

        fn moeAndShexpGateUpSwiglu() desc.Phase {
            const subs = width / quant.act.sub_elems;
            const total_picks = dims.top_k + 1;
            const total_per_tok = total_picks * dims.d_ff;
            // 16 warps/CTA = 16 consecutive rows of one expert = 1 quantisation
            // sub-block -> `cta_after` quantises directly from SMEM into
            // `moe_hq`/`shexp_hq`, eliminating `moe_quant_weights` (40 launches!).
            const per_cta = 16;
            const hidden_off = prim.stagedBytes(subs);
            comptime std.debug.assert(dims.d_ff == dims.d_ff_shared and dims.d_ff % per_cta == 0 and per_cta == quant.act.sub_elems);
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
                        const gate_row = expertRow(b, "ffn_gate_exps", expert, row, dims.d_ff, comptime gate_fmt.deviceBytes(width, 1));
                        const up_row = expertRow(b, "ffn_up_exps", expert, row, dims.d_ff, comptime up_fmt.deviceBytes(width, 1));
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
                fn stores(x: anytype, _: anytype, item: u32, totals: @Vector(4, f32)) void {
                    const row = (item % total_per_tok) % dims.d_ff;
                    const gate_val = totals[0];
                    const up_val = totals[1];
                    x.staged(f32, hidden_off)[row % per_cta] = (gate_val * mathx.fastSigmoid(gate_val)) * up_val;
                }
                fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                    if (x.lane == 0) {
                        const token = first / total_per_tok;
                        const idx = first % total_per_tok;
                        const pick = idx / dims.d_ff;
                        const sub_in_pick = (idx % dims.d_ff) / quant.act.sub_elems;
                        if (pick < dims.top_k) {
                            const sub = pick * (dims.d_ff / quant.act.sub_elems) + sub_in_pick;
                            quant.act.quantizeSub(
                                quant.rows.act_order,
                                x.staged(f32, hidden_off),
                                b.regInts("moe_hq", token) + sub * quant.act.words,
                                &b.reg("moe_hs", token)[sub],
                                &b.regAs(i32, "moe_hn", token)[sub],
                            );
                        } else {
                            quant.act.quantizeSub(
                                quant.rows.act_order,
                                x.staged(f32, hidden_off),
                                b.regInts("shexp_hq", token) + sub_in_pick * quant.act.words,
                                &b.reg("shexp_hs", token)[sub_in_pick],
                                &b.regAs(i32, "shexp_hn", token)[sub_in_pick],
                            );
                        }
                    }
                }
            };
            if (cfg.max_rows <= 1) return .{
                .name = "ffn_moe_shexp_gate_up",
                .lanes = quant.float.row_lanes * per_cta,
                .width = quant.float.row_lanes,
                .items = impl.items,
                .sums = 2,
                .parts = impl.parts,
                .stores = impl.stores,
                .scratch_bytes = hidden_off + per_cta * 4,
                .prepare = impl.prepare,
                .ctaAfter = impl.ctaAfter,
                .own_grid = true,
            };
            // Multi-row deduplicated MoE gate+up: slot 0 is the shared expert
            // (read once for all live rows), slots 1..rows*top_k map to unique
            // routed experts `moe_uniq_exp[0..n_uniq-1]`; surplus CTAs exit early
            // before staging SMEM or touching HBM weights.
            const staged_cur = prim.stagedBytes(subs);
            const shared_hidden_off = cfg.max_rows * staged_cur;
            const subs_ff = dims.d_ff / quant.act.sub_elems;
            const shared = struct {
                fn items(rows: u32) u32 {
                    return (rows * dims.top_k + 1) * dims.d_ff;
                }
                fn prepare(x: anytype, b: anytype, first: u32) void {
                    const slot = first / dims.d_ff;
                    const live = b.step().rows;
                    const row_mask: u32 = if (slot == 0)
                        (@as(u32, 1) << @as(u5, @intCast(live))) - 1
                    else blk: {
                        const uniq_idx = slot - 1;
                        if (uniq_idx >= b.regInts("moe_uniq_count", 0)[0]) return;
                        break :blk b.regInts("moe_uniq_meta", 0)[uniq_idx] & 0xff;
                    };
                    inline for (0..cfg.max_rows) |token| {
                        if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                            prim.stageOperandAt(
                                x,
                                token * staged_cur,
                                b.regInts("cur_q", token),
                                b.reg("cur_s", token),
                                b.regAs(i32, "cur_n", token),
                                subs,
                            );
                        }
                    }
                }
                fn batchParts(x: anytype, b: anytype, item: u32, member: u32, out: [*]f32) void {
                    const slot = item / dims.d_ff;
                    const row = item % dims.d_ff;
                    const live = b.step().rows;
                    var sqs: [cfg.max_rows]@TypeOf(x.staged(u32, 0)) = undefined;
                    var sss: [cfg.max_rows]@TypeOf(x.staged(f32, 0)) = undefined;
                    var sns: [cfg.max_rows]@TypeOf(x.staged(i32, 0)) = undefined;
                    inline for (0..cfg.max_rows) |token| {
                        sqs[token] = x.staged(u32, token * staged_cur);
                        sss[token] = x.staged(f32, token * staged_cur + subs * quant.act.words * 4);
                        sns[token] = x.staged(i32, token * staged_cur + subs * (quant.act.words + 1) * 4);
                    }
                    if (slot == 0) {
                        const gate_fmt = comptime @TypeOf(b).format("ffn_gate_shexp");
                        const up_fmt = comptime @TypeOf(b).format("ffn_up_shexp");
                        const gate_row = b.tensor("ffn_gate_shexp") + @as(u64, row) * comptime gate_fmt.deviceBytes(width, 1);
                        const up_row = b.tensor("ffn_up_shexp") + @as(u64, row) * comptime up_fmt.deviceBytes(width, 1);
                        const gate_share = quant.rows.formatRowLoad(gate_fmt, gate_row, width, member);
                        inline for (0..cfg.max_rows) |token| {
                            if (token < live) {
                                out[token * 2] = quant.rows.formatRowUse(gate_fmt, gate_row, width, gate_share, sqs[token], sss[token], sns[token], member);
                            }
                        }
                        const up_share = quant.rows.formatRowLoad(up_fmt, up_row, width, member);
                        inline for (0..cfg.max_rows) |token| {
                            if (token < live) {
                                out[token * 2 + 1] = quant.rows.formatRowUse(up_fmt, up_row, width, up_share, sqs[token], sss[token], sns[token], member);
                            }
                        }
                        return;
                    }
                    const uniq_idx = slot - 1;
                    if (uniq_idx >= b.regInts("moe_uniq_count", 0)[0]) return;
                    const expert = b.regInts("moe_uniq_exp", 0)[uniq_idx];
                    const row_mask = b.regInts("moe_uniq_meta", 0)[uniq_idx] & 0xff;
                    const gate_fmt = comptime @TypeOf(b).format("ffn_gate_exps");
                    const up_fmt = comptime @TypeOf(b).format("ffn_up_exps");
                    const gate_row = expertRow(b, "ffn_gate_exps", expert, row, dims.d_ff, comptime gate_fmt.deviceBytes(width, 1));
                    const up_row = expertRow(b, "ffn_up_exps", expert, row, dims.d_ff, comptime up_fmt.deviceBytes(width, 1));
                    if (comptime gate_fmt == .iq4_xs and up_fmt == .iq4_xs) {
                        const pair = quant.iq4.rowPartsXsPair(cfg.max_rows, gate_row, up_row, width, row_mask, sqs, sss, member);
                        inline for (0..cfg.max_rows) |token| {
                            if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                                out[token * 2] = pair.gate[token];
                                out[token * 2 + 1] = pair.up[token];
                            }
                        }
                        return;
                    }
                    const gate_share = quant.rows.formatRowLoad(gate_fmt, gate_row, width, member);
                    inline for (0..cfg.max_rows) |token| {
                        if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                            out[token * 2] = quant.rows.formatRowUse(gate_fmt, gate_row, width, gate_share, sqs[token], sss[token], sns[token], member);
                        }
                    }
                    const up_share = quant.rows.formatRowLoad(up_fmt, up_row, width, member);
                    inline for (0..cfg.max_rows) |token| {
                        if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                            out[token * 2 + 1] = quant.rows.formatRowUse(up_fmt, up_row, width, up_share, sqs[token], sss[token], sns[token], member);
                        }
                    }
                }
                fn batchStores(x: anytype, b: anytype, item: u32, totals: [*]const f32) void {
                    const slot = item / dims.d_ff;
                    const row = item % dims.d_ff;
                    const live = b.step().rows;
                    const row_mask: u32 = if (slot == 0)
                        (@as(u32, 1) << @as(u5, @intCast(live))) - 1
                    else blk: {
                        const uniq_idx = slot - 1;
                        if (uniq_idx >= b.regInts("moe_uniq_count", 0)[0]) return;
                        break :blk b.regInts("moe_uniq_meta", 0)[uniq_idx] & 0xff;
                    };
                    const hidden = x.staged(f32, shared_hidden_off);
                    const sub_col = row % per_cta;
                    inline for (0..cfg.max_rows) |token| {
                        if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                            const gate_val = totals[token * 2];
                            const up_val = totals[token * 2 + 1];
                            hidden[token * per_cta + sub_col] = (gate_val * mathx.fastSigmoid(gate_val)) * up_val;
                        }
                    }
                }
                fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                    if (x.lane >= cfg.max_rows) return;
                    const token = x.lane;
                    const slot = first / dims.d_ff;
                    const sub_in_pick = (first % dims.d_ff) / quant.act.sub_elems;
                    const hidden = x.staged(f32, shared_hidden_off) + token * per_cta;
                    if (slot == 0) {
                        if (token < b.step().rows) {
                            quant.act.quantizeSub(
                                quant.rows.act_order,
                                hidden,
                                b.regInts("shexp_hq", token) + sub_in_pick * quant.act.words,
                                &b.reg("shexp_hs", token)[sub_in_pick],
                                &b.regAs(i32, "shexp_hn", token)[sub_in_pick],
                            );
                        }
                        return;
                    }
                    const uniq_idx = slot - 1;
                    if (uniq_idx >= b.regInts("moe_uniq_count", 0)[0]) return;
                    const meta = b.regInts("moe_uniq_meta", 0)[uniq_idx];
                    if ((meta & (@as(u32, 1) << @as(u5, @intCast(token)))) != 0) {
                        const pick = (meta >> @as(u5, @intCast(8 + token * 3))) & 0x7;
                        const sub = pick * subs_ff + sub_in_pick;
                        quant.act.quantizeSub(
                            quant.rows.act_order,
                            hidden,
                            b.regInts("moe_hq", token) + sub * quant.act.words,
                            &b.reg("moe_hs", token)[sub],
                            &b.regAs(i32, "moe_hn", token)[sub],
                        );
                    }
                }
            };
            // For `max_rows > 4` (B = 5..8): direct `.run` kernel eliminates `out[16]`
            // stack spills (`STACK: 64 -> 0`) and only executes `warpSum` on the ~1.3
            // active rows in `row_mask` instead of all 16 sums unconditionally.
            const shared_direct = struct {
                fn items(rows: u32) u32 {
                    return (rows * dims.top_k + 1) * dims.d_ff * quant.float.row_lanes;
                }
                fn prepare(x: anytype, b: anytype, first: u32) void {
                    shared.prepare(x, b, first / quant.float.row_lanes);
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    const item = item_lane / quant.float.row_lanes;
                    const member = item_lane % quant.float.row_lanes;
                    const slot = item / dims.d_ff;
                    const row = item % dims.d_ff;
                    const sub_col = row % per_cta;
                    const live = b.step().rows;
                    const hidden = x.staged(f32, shared_hidden_off);

                    if (comptime builtin.cpu.arch != .nvptx64) {
                        if (member != 0) return;
                        var totals: [2 * cfg.max_rows]f32 = @splat(0);
                        var parts_arr: [quant.float.row_lanes][2 * cfg.max_rows]f32 = undefined;
                        for (0..quant.float.row_lanes) |m| {
                            shared.batchParts(x, b, item, @intCast(m), &parts_arr[m]);
                        }
                        inline for (0..2 * cfg.max_rows) |s_i| {
                            var lane_vals: [quant.float.row_lanes]f32 = undefined;
                            for (0..quant.float.row_lanes) |m| lane_vals[m] = parts_arr[m][s_i];
                            totals[s_i] = quant.group.sum(quant.float.row_lanes, &lane_vals);
                        }
                        shared.batchStores(x, b, item, &totals);
                        return;
                    }

                    if (slot == 0) {
                        const gate_fmt = comptime @TypeOf(b).format("ffn_gate_shexp");
                        const up_fmt = comptime @TypeOf(b).format("ffn_up_shexp");
                        const gate_row = b.tensor("ffn_gate_shexp") + @as(u64, row) * comptime gate_fmt.deviceBytes(width, 1);
                        const up_row = b.tensor("ffn_up_shexp") + @as(u64, row) * comptime up_fmt.deviceBytes(width, 1);
                        const gate_share = quant.rows.formatRowLoad(gate_fmt, gate_row, width, member);
                        const up_share = quant.rows.formatRowLoad(up_fmt, up_row, width, member);
                        inline for (0..cfg.max_rows) |token| {
                            if (token < live) {
                                const sq = x.staged(u32, token * staged_cur);
                                const ss = x.staged(f32, token * staged_cur + subs * quant.act.words * 4);
                                const sn = x.staged(i32, token * staged_cur + subs * (quant.act.words + 1) * 4);
                                const gp = quant.rows.formatRowUse(gate_fmt, gate_row, width, gate_share, sq, ss, sn, member);
                                const up = quant.rows.formatRowUse(up_fmt, up_row, width, up_share, sq, ss, sn, member);
                                const gate_val = quant.group.warpSum(quant.float.row_lanes, gp);
                                const up_val = quant.group.warpSum(quant.float.row_lanes, up);
                                if (member == 0) hidden[token * per_cta + sub_col] = (gate_val * mathx.fastSigmoid(gate_val)) * up_val;
                            }
                        }
                        return;
                    }

                    const uniq_idx = slot - 1;
                    if (uniq_idx >= b.regInts("moe_uniq_count", 0)[0]) return;
                    const expert = b.regInts("moe_uniq_exp", 0)[uniq_idx];
                    const row_mask = b.regInts("moe_uniq_meta", 0)[uniq_idx] & 0xff;
                    const gate_fmt = comptime @TypeOf(b).format("ffn_gate_exps");
                    const up_fmt = comptime @TypeOf(b).format("ffn_up_exps");
                    const gate_row = expertRow(b, "ffn_gate_exps", expert, row, dims.d_ff, comptime gate_fmt.deviceBytes(width, 1));
                    const up_row = expertRow(b, "ffn_up_exps", expert, row, dims.d_ff, comptime up_fmt.deviceBytes(width, 1));
                    if (comptime gate_fmt == .iq4_xs and up_fmt == .iq4_xs) {
                        var sqs: [cfg.max_rows]@TypeOf(x.staged(u32, 0)) = undefined;
                        var sss: [cfg.max_rows]@TypeOf(x.staged(f32, 0)) = undefined;
                        inline for (0..cfg.max_rows) |token| {
                            sqs[token] = x.staged(u32, token * staged_cur);
                            sss[token] = x.staged(f32, token * staged_cur + subs * quant.act.words * 4);
                        }
                        const pair = quant.iq4.rowPartsXsPair(cfg.max_rows, gate_row, up_row, width, row_mask, sqs, sss, member);
                        inline for (0..cfg.max_rows) |token| {
                            if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                                const gate_val = quant.group.warpSum(quant.float.row_lanes, pair.gate[token]);
                                const up_val = quant.group.warpSum(quant.float.row_lanes, pair.up[token]);
                                if (member == 0) hidden[token * per_cta + sub_col] = (gate_val * mathx.fastSigmoid(gate_val)) * up_val;
                            }
                        }
                        return;
                    }
                    const gate_share = quant.rows.formatRowLoad(gate_fmt, gate_row, width, member);
                    const up_share = quant.rows.formatRowLoad(up_fmt, up_row, width, member);
                    inline for (0..cfg.max_rows) |token| {
                        if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                            const sq = x.staged(u32, token * staged_cur);
                            const ss = x.staged(f32, token * staged_cur + subs * quant.act.words * 4);
                            const sn = x.staged(i32, token * staged_cur + subs * (quant.act.words + 1) * 4);
                            const gp = quant.rows.formatRowUse(gate_fmt, gate_row, width, gate_share, sq, ss, sn, member);
                            const up = quant.rows.formatRowUse(up_fmt, up_row, width, up_share, sq, ss, sn, member);
                            const gate_val = quant.group.warpSum(quant.float.row_lanes, gp);
                            const up_val = quant.group.warpSum(quant.float.row_lanes, up);
                            if (member == 0) hidden[token * per_cta + sub_col] = (gate_val * mathx.fastSigmoid(gate_val)) * up_val;
                        }
                    }
                }
                fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                    shared.ctaAfter(x, b, first / quant.float.row_lanes);
                }
            };
            if (cfg.max_rows > 4) return .{
                .name = "ffn_moe_shexp_gate_up",
                .lanes = quant.float.row_lanes * per_cta,
                .items = shared_direct.items,
                .run = shared_direct.run,
                .scratch_bytes = shared_hidden_off + cfg.max_rows * per_cta * 4,
                .prepare = shared_direct.prepare,
                .ctaAfter = shared_direct.ctaAfter,
                .own_grid = true,
            };
            return .{
                .name = "ffn_moe_shexp_gate_up",
                .lanes = quant.float.row_lanes * per_cta,
                .width = quant.float.row_lanes,
                .items = shared.items,
                .sums = 2 * cfg.max_rows,
                .batchParts = shared.batchParts,
                .batchStores = shared.batchStores,
                .scratch_bytes = shared_hidden_off + cfg.max_rows * per_cta * 4,
                .prepare = shared.prepare,
                .ctaAfter = shared.ctaAfter,
                .own_grid = true,
            };
        }

        /// Fused routed (`0..top_k-1`) + shared (`top_k`) expert `down`
        /// projection + weighted reduction + HC post-combine in one staged kernel
        /// (`2048` warps = `256` CTAs × 8 warps, `11.5 KiB` SMEM): eliminates
        /// `moe_ffn_tail`, `moe_down`/`shexp_out` HBM traffic, and 9× excess warps.
        fn moeAndShexpDown() desc.Phase {
            const subs = dims.d_ff / quant.act.sub_elems;
            const routed_subs = dims.top_k * subs;
            const shexp_off = prim.stagedBytes(routed_subs);
            const total_picks = dims.top_k + 1;
            const per_cta = 4;
            comptime std.debug.assert(dims.d_ff == dims.d_ff_shared and width % per_cta == 0);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * width;
                }
                fn prepare(x: anytype, b: anytype, first: u32) void {
                    const token = first / width;
                    prim.stageOperandAt(
                        x,
                        0,
                        b.regInts("moe_hq", token),
                        b.reg("moe_hs", token),
                        b.regAs(i32, "moe_hn", token),
                        routed_subs,
                    );
                    prim.stageOperandAt(
                        x,
                        shexp_off,
                        b.regInts("shexp_hq", token),
                        b.reg("shexp_hs", token),
                        b.regAs(i32, "shexp_hn", token),
                        subs,
                    );
                }
                fn batchParts(x: anytype, b: anytype, item: u32, member: u32, out: [*]f32) void {
                    const token = item / width;
                    const row = item % width;
                    const down_fmt = comptime @TypeOf(b).format("ffn_down_exps");
                    const down_row_bytes = comptime down_fmt.deviceBytes(dims.d_ff, 1);
                    const down_base = b.tensor("ffn_down_exps");
                    const topk = b.regInts("moe_topk", token);
                    const routed_q = x.staged(u32, 0);
                    const routed_s = x.staged(f32, routed_subs * quant.act.words * 4);
                    const routed_n = x.staged(i32, routed_subs * (quant.act.words + 1) * 4);
                    if (comptime down_fmt == .q4_k and dims.d_ff == 512 and dims.top_k == 8) {
                        // Issue 4 experts' repacked Q4_K loads together per wave (2 waves vs 8 serial HBM trips).
                        const space = comptime @typeInfo(@TypeOf(down_base)).pointer.attrs.@"addrspace" orelse .generic;
                        const Wide16 = *align(16) addrspace(space) const @Vector(4, u32);
                        const Wide8 = *align(8) addrspace(space) const @Vector(2, u32);
                        const blocks: usize = 2;
                        const block: usize = member / 16;
                        const sub32: u32 = (member % 16) / 2;
                        inline for (0..2) |wave| {
                            var qls: [4]@Vector(2, u32) = undefined;
                            var hdrs: [4]@Vector(4, u32) = undefined;
                            inline for (0..4) |step| {
                                const pick = wave * 4 + step;
                                const expert = topk[pick];
                                const w = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
                                qls[step] = @as(Wide8, @ptrCast(@alignCast(w + @as(usize, member) * 8))).*;
                                hdrs[step] = @as(Wide16, @ptrCast(@alignCast(w + 128 * blocks + block * 16))).*;
                            }
                            inline for (0..4) |step| {
                                const pick = wave * 4 + step;
                                const sub_off = pick * subs + member;
                                out[pick] = quant.k_quants.dotSubQ4(
                                    qls[step],
                                    hdrs[step],
                                    sub32,
                                    routed_q + sub_off * quant.act.words,
                                    routed_s[sub_off],
                                    routed_n[sub_off],
                                );
                            }
                        }
                    } else {
                        inline for (0..dims.top_k) |pick| {
                            const expert = topk[pick];
                            const weights = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
                            const sub_off = pick * subs;
                            out[pick] = quant.rows.formatRowPart(
                                down_fmt,
                                weights,
                                dims.d_ff,
                                routed_q + sub_off * quant.act.words,
                                routed_s + sub_off,
                                routed_n + sub_off,
                                member,
                            );
                        }
                    }
                    const shexp_fmt = comptime @TypeOf(b).format("ffn_down_shexp");
                    const shexp_weights = b.tensor("ffn_down_shexp") + @as(u64, row) * comptime shexp_fmt.deviceBytes(dims.d_ff, 1);
                    out[dims.top_k] = quant.rows.formatRowPart(
                        shexp_fmt,
                        shexp_weights,
                        dims.d_ff,
                        x.staged(u32, shexp_off),
                        x.staged(f32, shexp_off + subs * quant.act.words * 4),
                        x.staged(i32, shexp_off + subs * (quant.act.words + 1) * 4),
                        member,
                    );
                }
                fn batchStores(_: anytype, b: anytype, item: u32, totals: [*]const f32) void {
                    const token = item / width;
                    const col = item % width;
                    const weights = b.reg("moe_weights", token);
                    var moe_sum: f32 = 0;
                    inline for (0..dims.top_k) |pick| {
                        moe_sum = @mulAdd(f32, totals[pick], weights[pick], moe_sum);
                    }
                    const shexp_gate = mathx.fastSigmoid(b.reg("shexp_g_logit", token)[0]);
                    const ffn_val = moe_sum + totals[dims.top_k] * shexp_gate;
                    const inject = b.regEntry("hc_inject", token, 1);
                    const res = b.reg("res_hc", token);
                    inline for (0..dims.hc_mult) |stream| {
                        const idx = @as(u32, @intCast(stream)) * width + col;
                        res[idx] = res[idx] + ffn_val * (2.0 * mathx.fastSigmoid(inject[stream]));
                    }
                }
            };
            if (cfg.max_rows <= 1) return .{
                .name = "ffn_moe_shexp_down",
                .lanes = quant.float.row_lanes * per_cta,
                .width = quant.float.row_lanes,
                .items = impl.items,
                .sums = total_picks,
                .batchParts = impl.batchParts,
                .batchStores = impl.batchStores,
                .scratch_bytes = prim.stagedBytes(routed_subs + subs),
                .prepare = impl.prepare,
                .own_grid = true,
            };
            // Multi-row deduplicated MoE down: 164 CTAs (2 CTAs/SM exact on RTX 3090)
            // x 13 warps (416 threads/CTA, 21 KiB SMEM -> 42 KiB/SM). 80 CTAs cover
            // 13 rows and 84 CTAs cover 12 rows (80*13 + 84*12 = 2048), eliminating
            // the 256-CTA 4th-wave tail (32 vs 24 rows/SM -> 25 vs 24) and cutting
            // SMEM staging L2 traffic by 36 %. Bit-exact with 256-CTA layout.
            const shared_ctas: u32 = 164;
            const shared_per_cta: u32 = (width + shared_ctas - 1) / shared_ctas;
            const full_ctas: u32 = width - shared_ctas * (shared_per_cta - 1);
            const per_tok_staged = prim.stagedBytes(routed_subs + subs);
            const stage_acts: bool = (cfg.max_rows <= 4);
            const max_uniq = cfg.max_rows * dims.top_k;
            const meta_base = if (stage_acts) cfg.max_rows * per_tok_staged else 0;
            const weights_off = meta_base;
            const uniq_exp_off = weights_off + max_uniq * 4;
            const uniq_meta_off = uniq_exp_off + max_uniq * 4;
            const shexp_gate_off = uniq_meta_off + max_uniq * 4;
            comptime std.debug.assert(full_ctas <= shared_ctas and cfg.max_rows <= 8);
            const shared = struct {
                inline fn itemToRow(item: u32) ?u32 {
                    const cta = item / shared_per_cta;
                    const warp = item % shared_per_cta;
                    if (cta < full_ctas) return cta * shared_per_cta + warp;
                    if (warp >= shared_per_cta - 1) return null;
                    return full_ctas * shared_per_cta + (cta - full_ctas) * (shared_per_cta - 1) + warp;
                }
                fn items(_: u32) u32 {
                    return shared_ctas * shared_per_cta;
                }
                fn prepare(x: anytype, b: anytype, _: u32) void {
                    const live = b.step().rows;
                    if (comptime stage_acts) {
                        inline for (0..cfg.max_rows) |token| {
                            if (token < live) {
                                const base_off = token * per_tok_staged;
                                prim.stageOperandAt(
                                    x,
                                    base_off,
                                    b.regInts("moe_hq", token),
                                    b.reg("moe_hs", token),
                                    b.regAs(i32, "moe_hn", token),
                                    routed_subs,
                                );
                                prim.stageOperandAt(
                                    x,
                                    base_off + shexp_off,
                                    b.regInts("shexp_hq", token),
                                    b.reg("shexp_hs", token),
                                    b.regAs(i32, "shexp_hn", token),
                                    subs,
                                );
                            }
                        }
                    }
                    // Stage routing metadata (`moe_weights`, `moe_uniq_exp`,
                    // `moe_uniq_meta`, `shexp_gate`) into SMEM so the hot
                    // Q4_K loop never stalls on scalar global metadata loads.
                    if (x.lane < max_uniq) {
                        const tok = x.lane / dims.top_k;
                        const pick = x.lane % dims.top_k;
                        if (tok < live) {
                            x.staged(f32, weights_off)[x.lane] = b.reg("moe_weights", tok)[pick];
                        }
                        if (x.lane < b.regInts("moe_uniq_count", 0)[0]) {
                            x.staged(u32, uniq_exp_off)[x.lane] = b.regInts("moe_uniq_exp", 0)[x.lane];
                            x.staged(u32, uniq_meta_off)[x.lane] = b.regInts("moe_uniq_meta", 0)[x.lane];
                        }
                    }
                    if (x.lane < live) {
                        x.staged(f32, shexp_gate_off)[x.lane] = mathx.fastSigmoid(b.reg("shexp_g_logit", x.lane)[0]);
                    }
                }
                inline fn computeDown(x: anytype, b: anytype, row: u32, member: u32, out_acc: *[cfg.max_rows]f32) void {
                    const live = b.step().rows;
                    const n_uniq = b.regInts("moe_uniq_count", 0)[0];
                    const uniq_exp = x.staged(u32, uniq_exp_off);
                    const uniq_meta = x.staged(u32, uniq_meta_off);
                    const smem_weights = x.staged(f32, weights_off);
                    const smem_shexp_g = x.staged(f32, shexp_gate_off);
                    const down_fmt = comptime @TypeOf(b).format("ffn_down_exps");
                    const down_row_bytes = comptime down_fmt.deviceBytes(dims.d_ff, 1);
                    const down_base = b.tensor("ffn_down_exps");

                    if (comptime down_fmt == .q4_k and dims.d_ff == 512) {
                        const space = comptime @typeInfo(@TypeOf(down_base)).pointer.attrs.@"addrspace" orelse .generic;
                        const Wide16 = *align(16) addrspace(space) const @Vector(4, u32);
                        const Wide8 = *align(8) addrspace(space) const @Vector(2, u32);
                        const blocks: usize = 2;
                        const block: usize = member / 16;
                        const sub32: u32 = (member % 16) / 2;
                        var u_idx: u32 = 0;
                        while (u_idx + 4 <= n_uniq) : (u_idx += 4) {
                            var qls: [4]@Vector(2, u32) = undefined;
                            var hdrs: [4]@Vector(4, u32) = undefined;
                            var metas: [4]u32 = undefined;
                            inline for (0..4) |step| {
                                const idx = u_idx + @as(u32, @intCast(step));
                                const expert = uniq_exp[idx];
                                metas[step] = uniq_meta[idx];
                                const w = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
                                qls[step] = @as(Wide8, @ptrCast(@alignCast(w + @as(usize, member) * 8))).*;
                                hdrs[step] = @as(Wide16, @ptrCast(@alignCast(w + 128 * blocks + block * 16))).*;
                            }
                            quant.float.loadsIssued();
                            inline for (0..4) |step| {
                                const decoded = quant.k_quants.decodeSubQ4(qls[step], hdrs[step], sub32);
                                const meta = metas[step];
                                inline for (0..cfg.max_rows) |token| {
                                    if ((meta & (@as(u32, 1) << @intCast(token))) != 0) {
                                        const pick = (meta >> @intCast(8 + token * 3)) & 0x7;
                                        const sub_off = pick * subs + member;
                                        const dot = if (comptime stage_acts) blk: {
                                            const base_off = token * per_tok_staged;
                                            break :blk quant.k_quants.dotDecodedSubQ4(
                                                decoded,
                                                x.staged(u32, base_off) + sub_off * quant.act.words,
                                                x.staged(f32, base_off + routed_subs * quant.act.words * 4)[sub_off],
                                                x.staged(i32, base_off + routed_subs * (quant.act.words + 1) * 4)[sub_off],
                                            );
                                        } else quant.k_quants.dotDecodedSubQ4(
                                            decoded,
                                            b.regInts("moe_hq", token) + sub_off * quant.act.words,
                                            b.reg("moe_hs", token)[sub_off],
                                            b.regAs(i32, "moe_hn", token)[sub_off],
                                        );
                                        out_acc[token] = @mulAdd(f32, dot, smem_weights[token * dims.top_k + pick], out_acc[token]);
                                    }
                                }
                            }
                        }
                        while (u_idx < n_uniq) : (u_idx += 1) {
                            const expert = uniq_exp[u_idx];
                            const meta = uniq_meta[u_idx];
                            const w = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
                            const ql = @as(Wide8, @ptrCast(@alignCast(w + @as(usize, member) * 8))).*;
                            const hdr = @as(Wide16, @ptrCast(@alignCast(w + 128 * blocks + block * 16))).*;
                            const decoded = quant.k_quants.decodeSubQ4(ql, hdr, sub32);
                            inline for (0..cfg.max_rows) |token| {
                                if ((meta & (@as(u32, 1) << @intCast(token))) != 0) {
                                    const pick = (meta >> @intCast(8 + token * 3)) & 0x7;
                                    const sub_off = pick * subs + member;
                                    const dot = if (comptime stage_acts) blk: {
                                        const base_off = token * per_tok_staged;
                                        break :blk quant.k_quants.dotDecodedSubQ4(
                                            decoded,
                                            x.staged(u32, base_off) + sub_off * quant.act.words,
                                            x.staged(f32, base_off + routed_subs * quant.act.words * 4)[sub_off],
                                            x.staged(i32, base_off + routed_subs * (quant.act.words + 1) * 4)[sub_off],
                                        );
                                    } else quant.k_quants.dotDecodedSubQ4(
                                        decoded,
                                        b.regInts("moe_hq", token) + sub_off * quant.act.words,
                                        b.reg("moe_hs", token)[sub_off],
                                        b.regAs(i32, "moe_hn", token)[sub_off],
                                    );
                                    out_acc[token] = @mulAdd(f32, dot, smem_weights[token * dims.top_k + pick], out_acc[token]);
                                }
                            }
                        }
                    } else {
                        var u_idx: u32 = 0;
                        while (u_idx < n_uniq) : (u_idx += 1) {
                            const expert = uniq_exp[u_idx];
                            const meta = uniq_meta[u_idx];
                            const weights = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
                            const share = quant.rows.formatRowLoad(down_fmt, weights, dims.d_ff, member);
                            inline for (0..cfg.max_rows) |token| {
                                if ((meta & (@as(u32, 1) << @intCast(token))) != 0) {
                                    const pick = (meta >> @intCast(8 + token * 3)) & 0x7;
                                    const sub_off = pick * subs;
                                    const dot = if (comptime stage_acts) blk: {
                                        const base_off = token * per_tok_staged;
                                        break :blk quant.rows.formatRowUse(
                                            down_fmt,
                                            weights,
                                            dims.d_ff,
                                            share,
                                            x.staged(u32, base_off) + sub_off * quant.act.words,
                                            x.staged(f32, base_off + routed_subs * quant.act.words * 4) + sub_off,
                                            x.staged(i32, base_off + routed_subs * (quant.act.words + 1) * 4) + sub_off,
                                            member,
                                        );
                                    } else quant.rows.formatRowUse(
                                        down_fmt,
                                        weights,
                                        dims.d_ff,
                                        share,
                                        b.regInts("moe_hq", token) + sub_off * quant.act.words,
                                        b.reg("moe_hs", token) + sub_off,
                                        b.regAs(i32, "moe_hn", token) + sub_off,
                                        member,
                                    );
                                    out_acc[token] = @mulAdd(f32, dot, smem_weights[token * dims.top_k + pick], out_acc[token]);
                                }
                            }
                        }
                    }

                    const shexp_fmt = comptime @TypeOf(b).format("ffn_down_shexp");
                    const shexp_weights = b.tensor("ffn_down_shexp") + @as(u64, row) * comptime shexp_fmt.deviceBytes(dims.d_ff, 1);
                    const shexp_share = quant.rows.formatRowLoad(shexp_fmt, shexp_weights, dims.d_ff, member);
                    inline for (0..cfg.max_rows) |token| {
                        if (token < live) {
                            const dot = if (comptime stage_acts) blk: {
                                const base_off = token * per_tok_staged + shexp_off;
                                break :blk quant.rows.formatRowUse(
                                    shexp_fmt,
                                    shexp_weights,
                                    dims.d_ff,
                                    shexp_share,
                                    x.staged(u32, base_off),
                                    x.staged(f32, base_off + subs * quant.act.words * 4),
                                    x.staged(i32, base_off + subs * (quant.act.words + 1) * 4),
                                    member,
                                );
                            } else quant.rows.formatRowUse(
                                shexp_fmt,
                                shexp_weights,
                                dims.d_ff,
                                shexp_share,
                                b.regInts("shexp_hq", token),
                                b.reg("shexp_hs", token),
                                b.regAs(i32, "shexp_hn", token),
                                member,
                            );
                            out_acc[token] = @mulAdd(f32, dot, smem_shexp_g[token], out_acc[token]);
                        }
                    }
                }
                fn parts(x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
                    const row = itemToRow(item) orelse return @splat(0);
                    var acc_arr: [cfg.max_rows]f32 = @splat(0);
                    computeDown(x, b, row, member, &acc_arr);
                    var acc: @Vector(4, f32) = @splat(0);
                    inline for (0..cfg.max_rows) |token| acc[token] = acc_arr[token];
                    return acc;
                }
                fn stores(_: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
                    const col = itemToRow(item) orelse return;
                    const live = b.step().rows;
                    inline for (0..cfg.max_rows) |token| {
                        if (token < live) {
                            const ffn_val = totals[token];
                            const inject = b.regEntry("hc_inject", token, 1);
                            const res = b.reg("res_hc", token);
                            inline for (0..dims.hc_mult) |stream| {
                                const idx = @as(u32, @intCast(stream)) * width + col;
                                res[idx] = res[idx] + ffn_val * (2.0 * mathx.fastSigmoid(inject[stream]));
                            }
                        }
                    }
                }
                fn batchParts(x: anytype, b: anytype, item: u32, member: u32, out_vals: [*]f32) void {
                    inline for (0..cfg.max_rows) |token| out_vals[token] = 0;
                    const row = itemToRow(item) orelse return;
                    var acc_arr: [cfg.max_rows]f32 = @splat(0);
                    computeDown(x, b, row, member, &acc_arr);
                    inline for (0..cfg.max_rows) |token| out_vals[token] = acc_arr[token];
                }
                fn batchStores(_: anytype, b: anytype, item: u32, totals: [*]const f32) void {
                    const col = itemToRow(item) orelse return;
                    const live = b.step().rows;
                    inline for (0..cfg.max_rows) |token| {
                        if (token < live) {
                            const ffn_val = totals[token];
                            const inject = b.regEntry("hc_inject", token, 1);
                            const res = b.reg("res_hc", token);
                            inline for (0..dims.hc_mult) |stream| {
                                const idx = @as(u32, @intCast(stream)) * width + col;
                                res[idx] = res[idx] + ffn_val * (2.0 * mathx.fastSigmoid(inject[stream]));
                            }
                        }
                    }
                }
            };
            if (cfg.max_rows > 4) return .{
                .name = "ffn_moe_shexp_down",
                .lanes = quant.float.row_lanes * shared_per_cta,
                .width = quant.float.row_lanes,
                .items = shared.items,
                .sums = cfg.max_rows,
                .batchParts = shared.batchParts,
                .batchStores = shared.batchStores,
                .scratch_bytes = shexp_gate_off + cfg.max_rows * 4,
                .prepare = shared.prepare,
                .own_grid = true,
            };
            return .{
                .name = "ffn_moe_shexp_down",
                .lanes = quant.float.row_lanes * shared_per_cta,
                .width = quant.float.row_lanes,
                .items = shared.items,
                .sums = cfg.max_rows,
                .parts = shared.parts,
                .stores = shared.stores,
                .scratch_bytes = shexp_gate_off + cfg.max_rows * 4,
                .prepare = shared.prepare,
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
                    const weights = expertRow(b, field, expert, row, out_rows, row_bytes);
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
    };
}

/// Deterministic 2-stage on-device argmax over `logits[0..vocab]` writing
/// `[top1_id, @bitCast(top1_val - top2_val)]` into `top1` (lowest index breaks
/// ties; the top1-top2 logit margin gates adaptive MTP draft depth at zero
/// extra kernel cost).
fn argmaxPhases(comptime vocab: u32, comptime last_row_only: bool) []const desc.Phase {
    const chunks = 256;
    const chunk_quads = (vocab / 4 + chunks - 1) / chunks;
    comptime std.debug.assert(vocab % 4 == 0);
    const part_impl = struct {
        fn items(rows: u32) u32 {
            return (if (last_row_only) @as(u32, 1) else rows) * chunks * 32;
        }
        fn prepare(x: anytype, b: anytype, first: u32) void {
            const chunk_global = first / 32;
            const token = chunk_global / chunks;
            const chunk = chunk_global % chunks;
            const start_q = chunk * chunk_quads;
            const end_q = @min(start_q + chunk_quads, vocab / 4);
            const logits = b.reg("logits", token);
            const space = comptime @typeInfo(@TypeOf(logits)).pointer.attrs.@"addrspace" orelse .generic;
            const Wide = *align(16) addrspace(space) const @Vector(4, f32);
            var best_v: f32 = -std.math.inf(f32);
            var second_v: f32 = -std.math.inf(f32);
            var best_i: u32 = vocab;
            var q = start_q + x.lane;
            while (q < end_q) : (q += 32) {
                const vec = @as(Wide, @ptrCast(@alignCast(logits + q * 4))).*;
                inline for (0..4) |k| {
                    const idx = q * 4 + @as(u32, @intCast(k));
                    const v = vec[k];
                    if (v > best_v or (v == best_v and idx < best_i)) {
                        second_v = best_v;
                        best_v = v;
                        best_i = idx;
                    } else if (v > second_v) {
                        second_v = v;
                    }
                }
            }
            x.staged(f32, 0)[x.lane] = best_v;
            x.staged(u32, 128)[x.lane] = best_i;
            x.staged(f32, 256)[x.lane] = second_v;
        }
        fn run(x: anytype, b: anytype, item: u32) void {
            if (x.lane != 0) return;
            const chunk_global = item / 32;
            const token = chunk_global / chunks;
            const chunk = chunk_global % chunks;
            const vals = x.staged(f32, 0);
            const idxs = x.staged(u32, 128);
            const secs = x.staged(f32, 256);
            var best_v = vals[0];
            var best_i = idxs[0];
            var second_v = secs[0];
            for (1..32) |lane| {
                const v = vals[lane];
                const i = idxs[lane];
                const s = secs[lane];
                if (v > best_v or (v == best_v and i < best_i)) {
                    second_v = @max(best_v, s);
                    best_v = v;
                    best_i = i;
                } else {
                    second_v = @max(second_v, v);
                }
            }
            b.reg("argmax_part", token)[chunk] = best_v;
            b.regInts("argmax_part", token)[chunks + chunk] = best_i;
            b.reg("argmax_part", token)[2 * chunks + chunk] = second_v;
        }
    };
    const final_impl = struct {
        fn items(rows: u32) u32 {
            return (if (last_row_only) @as(u32, 1) else rows) * 32;
        }
        fn prepare(x: anytype, b: anytype, first: u32) void {
            const token = first / 32;
            const part_v = b.reg("argmax_part", token);
            const part_i = b.regInts("argmax_part", token) + chunks;
            const part_s = b.reg("argmax_part", token) + 2 * chunks;
            var best_v: f32 = -std.math.inf(f32);
            var second_v: f32 = -std.math.inf(f32);
            var best_i: u32 = vocab;
            var chunk = x.lane;
            while (chunk < chunks) : (chunk += 32) {
                const v = part_v[chunk];
                const i = part_i[chunk];
                const s = part_s[chunk];
                if (v > best_v or (v == best_v and i < best_i)) {
                    second_v = @max(best_v, s);
                    best_v = v;
                    best_i = i;
                } else {
                    second_v = @max(second_v, v);
                }
            }
            x.staged(f32, 0)[x.lane] = best_v;
            x.staged(u32, 128)[x.lane] = best_i;
            x.staged(f32, 256)[x.lane] = second_v;
        }
        fn run(x: anytype, b: anytype, item: u32) void {
            if (x.lane != 0) return;
            const token = item / 32;
            const vals = x.staged(f32, 0);
            const idxs = x.staged(u32, 128);
            const secs = x.staged(f32, 256);
            var best_v = vals[0];
            var best_i = idxs[0];
            var second_v = secs[0];
            for (1..32) |lane| {
                const v = vals[lane];
                const i = idxs[lane];
                const s = secs[lane];
                if (v > best_v or (v == best_v and i < best_i)) {
                    second_v = @max(best_v, s);
                    best_v = v;
                    best_i = i;
                } else {
                    second_v = @max(second_v, v);
                }
            }
            b.regInts("top1", token)[0] = best_i;
            b.reg("top1", token)[1] = best_v - second_v;
        }
    };
    return &[_]desc.Phase{
        .{
            .name = "logits_argmax_part",
            .lanes = 32,
            .items = part_impl.items,
            .prepare = part_impl.prepare,
            .run = part_impl.run,
            .scratch_bytes = 384,
            .own_grid = true,
        },
        .{
            .name = "logits_argmax_final",
            .lanes = 32,
            .items = final_impl.items,
            .prepare = final_impl.prepare,
            .run = final_impl.run,
            .scratch_bytes = 384,
            .own_grid = true,
        },
    };
}

/// MTP (`blk.40`) input preparation: `token_embd` -> `enorm`, global 8192-wide
/// `hnorm` on `mtp_h`, and 4-stream `eh_proj` (`[4096, 2048]` Q5_K read once
/// across all 4 streams) into `res_hc`.
pub fn MtpPrepOps(comptime dims: family.Dims) type {
    const width = dims.d_model;
    const hc_mult = dims.hc_mult;
    const hc_dim = dims.hcDim();
    const sub_elems = quant.act.sub_elems;
    const subs_e = width / sub_elems;
    const subs_h = hc_dim / sub_elems;
    comptime std.debug.assert(hc_mult == 4 and subs_e == 128 and subs_h == 512 and sub_elems == 16);

    const enorm_phase: desc.Phase = blk: {
        const sq_off = width * 4;
        const scale_off = sq_off + subs_e * 4;
        const impl = struct {
            fn items(rows: u32) u32 {
                return rows * subs_e;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const token = first / subs_e;
                const sub = x.lane;
                const tok = b.regInts("tokens", token)[0];
                const row_idx: u64 = @min(tok, dims.vocab - 1);
                const fmt = comptime @TypeOf(b).format("table");
                const smem_v = x.staged(f32, 0) + sub * sub_elems;
                var sq: f32 = 0;
                inline for (0..sub_elems) |k| {
                    const elem_idx: u32 = sub * sub_elems + @as(u32, @intCast(k));
                    const v: f32 = switch (comptime fmt) {
                        .q5_k => quant.k_quants.elemQ5(b.tensor("table") + row_idx * comptime fmt.deviceBytes(width, 1), width, elem_idx),
                        .q8_0 => blk_v: {
                            const row_ptr = b.tensor("table") + row_idx * comptime quant.DeviceLayout.q8_0_rows.rowBytes(width);
                            const w: f32 = @floatFromInt(view(i8, row_ptr)[elem_idx]);
                            break :blk_v w * @as(f32, view(f16, row_ptr + width)[elem_idx / 32]);
                        },
                        else => @compileError("no Qwen4 MTP embedding lookup for format " ++ @tagName(fmt)),
                    };
                    smem_v[k] = v;
                    sq = @mulAdd(f32, v, v, sq);
                }
                x.staged(f32, sq_off)[sub] = sq;
            }
            fn prepareAfter(x: anytype, _: anytype, _: u32) void {
                if (x.lane == 0) {
                    const buf = x.staged(f32, sq_off);
                    var total: f32 = 0;
                    for (0..subs_e) |i| total += buf[i];
                    x.staged(f32, scale_off)[0] = rmsScale(total, width, dims.norm_eps);
                }
            }
            fn run(x: anytype, b: anytype, item: u32) void {
                const token = item / subs_e;
                const sub = item % subs_e;
                const scale = x.staged(f32, scale_off)[0];
                const smem_v = x.staged(f32, 0) + sub * sub_elems;
                const w = b.tensor("enorm") + sub * sub_elems;
                var buf: [sub_elems]f32 = undefined;
                inline for (0..sub_elems) |k| buf[k] = (smem_v[k] * scale) * w[k];
                quant.act.quantizeSub(
                    quant.rows.act_order,
                    &buf,
                    b.regInts("mtp_eq", token) + sub * quant.act.words,
                    &b.reg("mtp_es", token)[sub],
                    &b.regAs(i32, "mtp_en", token)[sub],
                );
            }
        };
        break :blk .{
            .name = "mtp_enorm_quant",
            .lanes = subs_e,
            .items = impl.items,
            .prepare = impl.prepare,
            .prepareAfter = impl.prepareAfter,
            .run = impl.run,
            .scratch_bytes = scale_off + 16,
            .own_grid = true,
        };
    };

    const hnorm_phase: desc.Phase = blk: {
        const lanes = 256;
        const elems_per_lane = hc_dim / lanes; // 32 = 2 sub-blocks
        const scale_off = lanes * 4;
        comptime std.debug.assert(elems_per_lane == 2 * sub_elems);
        const impl = struct {
            fn items(rows: u32) u32 {
                return rows * lanes;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const token = first / lanes;
                const h_ptr = b.reg("mtp_h", token) + x.lane * elems_per_lane;
                const h_space = comptime @typeInfo(@TypeOf(h_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const HWide = *align(16) addrspace(h_space) const @Vector(4, f32);
                var sq: f32 = 0;
                inline for (0..8) |four| {
                    const v = @as(HWide, @ptrCast(@alignCast(h_ptr + four * 4))).*;
                    inline for (0..4) |k| sq = @mulAdd(f32, v[k], v[k], sq);
                }
                x.staged(f32, 0)[x.lane] = sq;
            }
            fn prepareAfter(x: anytype, _: anytype, _: u32) void {
                if (x.lane == 0) {
                    const buf = x.staged(f32, 0);
                    var total: f32 = 0;
                    for (0..lanes) |i| total += buf[i];
                    x.staged(f32, scale_off)[0] = rmsScale(total, hc_dim, dims.norm_eps);
                }
            }
            fn run(x: anytype, b: anytype, item: u32) void {
                const token = item / lanes;
                const lane = item % lanes;
                const scale: @Vector(4, f32) = @splat(x.staged(f32, scale_off)[0]);
                const base = lane * elems_per_lane;
                const h_ptr = b.reg("mtp_h", token) + base;
                const w_ptr = b.tensor("hnorm") + base;
                const h_space = comptime @typeInfo(@TypeOf(h_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const w_space = comptime @typeInfo(@TypeOf(w_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const HWide = *align(16) addrspace(h_space) const @Vector(4, f32);
                const WWide = *align(16) addrspace(w_space) const @Vector(4, f32);
                inline for (0..2) |half| {
                    const sub = lane * 2 + half;
                    var buf: [sub_elems]f32 = undefined;
                    inline for (0..4) |four| {
                        const off = half * sub_elems + four * 4;
                        const val = (@as(HWide, @ptrCast(@alignCast(h_ptr + off))).* * scale) * @as(WWide, @ptrCast(@alignCast(w_ptr + off))).*;
                        inline for (0..4) |k| buf[four * 4 + k] = val[k];
                    }
                    quant.act.quantizeSub(
                        quant.rows.act_order,
                        &buf,
                        b.regInts("mtp_hq", token) + sub * quant.act.words,
                        &b.reg("mtp_hs", token)[sub],
                        &b.regAs(i32, "mtp_hn", token)[sub],
                    );
                }
            }
        };
        break :blk .{
            .name = "mtp_hnorm_quant",
            .lanes = lanes,
            .items = impl.items,
            .prepare = impl.prepare,
            .prepareAfter = impl.prepareAfter,
            .run = impl.run,
            .scratch_bytes = scale_off + 16,
            .own_grid = true,
        };
    };

    const eh_proj_phase: desc.Phase = blk: {
        const per_cta = 4;
        const e_bytes = prim.stagedBytes(subs_e);
        const h_bytes = prim.stagedBytes(subs_h);
        const impl = struct {
            fn items(rows: u32) u32 {
                return rows * width;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const token = first / width;
                prim.stageOperandAt(x, 0, b.regInts("mtp_eq", token), b.reg("mtp_es", token), b.regAs(i32, "mtp_en", token), subs_e);
                prim.stageOperandAt(x, e_bytes, b.regInts("mtp_hq", token), b.reg("mtp_hs", token), b.regAs(i32, "mtp_hn", token), subs_h);
            }
            fn parts(x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
                const row = item % width;
                const fmt = comptime @TypeOf(b).format("eh_proj");
                comptime std.debug.assert(fmt == .q5_k);
                const row_ptr = b.tensor("eh_proj") + @as(u64, row) * comptime fmt.deviceBytes(2 * width, 1);
                const half_bytes = comptime fmt.deviceBytes(width, 1);
                const eq = x.staged(u32, 0);
                const es = x.staged(f32, subs_e * quant.act.words * 4);
                const en = x.staged(i32, subs_e * (quant.act.words + 1) * 4);
                const e_dot = quant.k_quants.rowPartQ5(row_ptr, width, eq, es, en, member);

                const share = quant.k_quants.rowLoadQ5(row_ptr + half_bytes, width, member);
                const hq = x.staged(u32, e_bytes);
                const hs = x.staged(f32, e_bytes + subs_h * quant.act.words * 4);
                const hn = x.staged(i32, e_bytes + subs_h * (quant.act.words + 1) * 4);
                var out: @Vector(4, f32) = undefined;
                inline for (0..hc_mult) |stream| {
                    const sub_off = stream * subs_e;
                    out[stream] = e_dot + quant.k_quants.rowUseQ5(
                        width,
                        share,
                        hq + sub_off * quant.act.words,
                        hs + sub_off,
                        hn + sub_off,
                        member,
                    );
                }
                return out;
            }
            fn stores(_: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
                const token = item / width;
                const row = item % width;
                const dst = b.reg("res_hc", token);
                inline for (0..hc_mult) |stream| dst[stream * width + row] = totals[stream];
            }
        };
        break :blk .{
            .name = "mtp_eh_proj",
            .lanes = quant.float.row_lanes * per_cta,
            .width = quant.float.row_lanes,
            .items = impl.items,
            .sums = hc_mult,
            .parts = impl.parts,
            .stores = impl.stores,
            .scratch_bytes = e_bytes + h_bytes,
            .prepare = impl.prepare,
            .own_grid = true,
        };
    };

    return struct {
        /// Phases of `MtpPrep`.
        pub const list: []const desc.Phase = &.{ enorm_phase, hnorm_phase, eh_proj_phase };
    };
}

/// Level-0 and Level-1 operations of the output head over the first `vocab`
/// rows of `output.weight` (`vocab <= dims.vocab`, `vocab % 4 == 0`).
/// When `last_row_only` is true (MTP `blk.40` draft head), the fused head runs
/// only on `res_hc[b.step().rows - 1]` into slot 0 (`top1[0]`), so multi-row
/// KV catch-up and `draft_0` fuse into one single `blk.40` pass.
pub fn HeadOpsVocab(comptime dims: family.Dims, comptime max_rows: u32, comptime vocab: u32, comptime last_row_only: bool) type {
    comptime std.debug.assert(vocab > 0 and vocab <= dims.vocab and vocab % 4 == 0);
    comptime std.debug.assert(!last_row_only or max_rows == 1);
    const cur_op: Operand = .{ .words = "cur_q", .scales = "cur_s", .sums = "cur_n" };
    const head_gemv: desc.Phase = blk: {
        var p = gemv("result_output", "output", vocab, dims.d_model, cur_op, 0, "logits", max_rows);
        if (last_row_only) {
            const base_items = p.items;
            p.items = struct {
                fn items(_: u32) u32 {
                    return base_items(1);
                }
            }.items;
        }
        break :blk p;
    };
    return struct {
        /// Level-0 phases of `Head`.
        pub const list: []const desc.Phase =
            hcMix(dims, 0, "output_hc_norm", "output_hc_down", "output_hc_up", false, "result_norm", 0, "result_norm", max_rows, false) ++
            &[_]desc.Phase{
                quantise("head_quant", "result_norm", 0, dims.d_model, cur_op, 0),
                gemv("result_output", "output", vocab, dims.d_model, cur_op, 0, "logits", max_rows),
            } ++ argmaxPhases(vocab, false);
        /// Level-1 fused phases of `Head`.
        pub const fused: []const desc.Phase = desc.pack(
            hcMixFused(dims, 0, "output_hc_norm", "output_hc_down", "output_hc_up", false, false, "result_norm", 0, "result_norm", max_rows, last_row_only) ++
                &[_]desc.Phase{
                    head_gemv,
                } ++ argmaxPhases(vocab, last_row_only),
        );
    };
}

/// Level-0 operations of the output head (`output_hc_*` + `output.weight` + `argmax`).
pub fn HeadOps(comptime dims: family.Dims, comptime max_rows: u32) type {
    return HeadOpsVocab(dims, max_rows, dims.vocab, false);
}
