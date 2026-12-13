//! Batched prefill kernels (`rows = 1..64`) for Qwen4 (`qwen4exp`).
//!
//! Designed for a companion `qwen4_prefill` engine sharing both `weights` and
//! persistent `state` (`kv`, `idx_k`, `ssm_state`, `ssm_conv`, `ple_conv`) with
//! the decode engine via `Engine.initSharedAll`:
//! - Dense weight projections (`hc_*`, `gdn_proj`, `gdn_out`, `qsa_qkv`,
//!   `attn_output`, `shexp_*`, `ple_*`, `indexer_*`, `router`) load each weight
//!   row **once** from HBM per batch (`formatRowLoad`) and reuse it across all
//!   live tokens via SMEM operand tiles (`tile_t = 8`, <= 24 KiB SMEM).
//! - Routed MoE (`256` experts, `top-8`) groups `(token, pick)` pairs by active
//!   expert ID (`moe_exp_active`) so each active `IQ4_XS` (`gate`/`up`) and
//!   `Q4_K` (`down`) expert is loaded **once** from HBM for all tokens routed
//!   to it.
//! - Gated DeltaNet loads `ssm_state` **once** from the decode ring slot
//!   `(pos0 - 1) % state_rows`, steps all `live` tokens in registers, and
//!   writes back **once** to `(pos0 + live - 1) % state_rows`.
//! - QSA uses `8` FlashDecoding splits (4x less register VRAM than decode's 32)
//!   and supports both `.f16` and `.q8_0` KV + `int8` pooled indexer keys.

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const prim = @import("../prim.zig");
const ops = @import("../ops/root.zig");
const family = @import("root.zig");
const sealkv = @import("sealkv.zig");

const each = prim.each;

inline fn prefillExpertRow(
    comptime elastic: bool,
    b: anytype,
    comptime field: []const u8,
    expert: u32,
    row: u32,
    comptime exp_rows: u32,
    comptime row_bytes: u64,
) @TypeOf(b.tensor(field)) {
    return ops.moe.expertRow(b, field, expert, row, exp_rows, row_bytes, elastic);
}
const byWarp = prim.byWarp;
const squaresPart = prim.squaresPart;
const floatRowPart = prim.floatRowPart;
const Operand = prim.Operand;

/// Number of FlashDecoding splits used during batched prefill (`4` splits for
/// `r < 512`, `2` splits for `r >= 512` where `512 * 4 * 2 = 4096` CTAs already
/// saturate all 82 SMs while halving `qsa_flash_out` VRAM).
pub const qsa_prefill_splits: u32 = if (desc.prefill_rows >= 512) 2 else 4;

/// Token-row tile size for `qsa_idx_scores` in `qwen4_prefill` (`#65`): caps
/// `qsa_idx_scores` at `64 * (max_ctx / 4) * 4 B = 64 MiB` at 1M ctx instead of
/// `1,024 MiB`, freeing `~960 MiB` VRAM while keeping scores L2-resident for radix select.
pub const idx_score_tile_rows: u32 = 64;

/// Max deduplicated 4-token SealKV pools staged per QSA layer in VRAM during
/// sparse `kv_host=true` prefill (`16,384` pools = `65,536` tokens = `40 MiB`, `#65`).
pub const kv_stage_max_pools_cap: u32 = 16384;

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

inline fn view(comptime T: type, ptr: anytype) [*]addrspace(@typeInfo(@TypeOf(ptr)).pointer.attrs.@"addrspace" orelse .generic) const T {
    return @ptrCast(@alignCast(ptr));
}

inline fn rmsScale(sum_sq: f32, comptime len: u32, comptime eps: f32) f32 {
    return 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(len)) + eps);
}

inline fn fastExp2(val: f32) f32 {
    if (comptime builtin.cpu.arch == .nvptx64) {
        return asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
            : [out] "=f" (-> f32),
            : [in] "f" (val),
        );
    }
    return @exp2(val);
}

inline fn quantI8(val: f32, inv_scale: f32) i8 {
    const clamped = std.math.clamp(@round(val * inv_scale), -127.0, 127.0);
    return @intFromFloat(clamped);
}

/// Single-instruction sm_86 Tensor Core INT8 matrix multiply-accumulate:
/// computes `8 x 8` signed 32-bit dot products over `K = 16` (`sub_elems = 16`)
/// (`IMMA.8816.S8.S8`). Lane `(group_id * 4 + tid)` provides `A[group_id, tid*4..+3]`
/// and `B[tid*4..+3, group_id]`, and receives `D[group_id, tid*2]` and
/// `D[group_id, tid*2 + 1]`.
inline fn imma8816(a: u32, b: u32) struct { d0: i32, d1: i32 } {
    var d0: i32 = undefined;
    var d1: i32 = undefined;
    const zero: i32 = 0;
    asm volatile ("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%[d0], %[d1]}, {%[a]}, {%[b]}, {%[c0], %[c1]};"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
        : [a] "r" (a),
          [b] "r" (b),
          [c0] "r" (zero),
          [c1] "r" (zero),
    );
    return .{ .d0 = d0, .d1 = d1 };
}

/// Single-instruction sm_86 Tensor Core INT8 matrix multiply-accumulate:
/// computes `16 x 8` signed 32-bit dot products over `K = 16` (`IMMA.16816.S8.S8`,
/// 2x M-density vs `m8n8k16`, sharing `B` across rows `group_id` and `group_id + 8`
/// to halve SMEM `LDS` traffic).
inline fn imma16816(a0: u32, a1: u32, b: u32) struct { d0: i32, d1: i32, d2: i32, d3: i32 } {
    var d0: i32 = undefined;
    var d1: i32 = undefined;
    var d2: i32 = undefined;
    var d3: i32 = undefined;
    const zero: i32 = 0;
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1]}, {%[b]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
          [d2] "=r" (d2),
          [d3] "=r" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [b] "r" (b),
          [c0] "r" (zero),
          [c1] "r" (zero),
          [c2] "r" (zero),
          [c3] "r" (zero),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Single-instruction `sm_86` Tensor Core INT8 matrix multiply-accumulate:
/// computes `16 x 8` signed 32-bit dot products over `K = 32` (`4096` MACs/op,
/// **4x Tensor Core throughput** vs `m8n8k16`, matching `Q8_0`/`Q5_K`/`Q4_K`/`IQ4_XS`
/// 32-element weight quantization blocks!).
inline fn imma16832(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) struct { d0: i32, d1: i32, d2: i32, d3: i32 } {
    var d0: i32 = undefined;
    var d1: i32 = undefined;
    var d2: i32 = undefined;
    var d3: i32 = undefined;
    const zero: i32 = 0;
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
          [c0] "r" (zero),
          [c1] "r" (zero),
          [c2] "r" (zero),
          [c3] "r" (zero),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Running-accumulator variant of `imma16832` (`d += a * b` in `s32` over `K = 32`).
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

inline fn shflBflyF32(val: f32, mask: u32) f32 {
    const bits: u32 = @bitCast(val);
    const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (bits),
          [mask] "r" (mask),
    );
    return @bitCast(other);
}

/// Quantises 32 contiguous `f32` activations into 8 `u32` (`32 x i8`) with a single
/// shared `Q8_1`-style scale and sum, storing `(scale, scale)` and `(sum, 0)` into
/// the existing 16-elem register slots so `m16n8k32` and `m8n8k16` kernels coexist.
inline fn quantizeSub32(
    src: anytype,
    dst_q: anytype,
    dst_s: anytype,
    dst_n: anytype,
) void {
    var max_abs: f32 = 0.0;
    inline for (0..32) |i| max_abs = @max(max_abs, @abs(src[i]));
    const scale: f32 = max_abs * (1.0 / 127.0);
    const inv_scale: f32 = if (max_abs > 0.0) 127.0 / max_abs else 0.0;
    var sum: i32 = 0;
    inline for (0..8) |w| {
        const q0 = quantI8(src[w * 4 + 0], inv_scale);
        const q1 = quantI8(src[w * 4 + 1], inv_scale);
        const q2 = quantI8(src[w * 4 + 2], inv_scale);
        const q3 = quantI8(src[w * 4 + 3], inv_scale);
        dst_q[w] = pack4I8(q0, q1, q2, q3);
        sum += @as(i32, q0) + @as(i32, q1) + @as(i32, q2) + @as(i32, q3);
    }
    dst_s[0] = scale;
    dst_s[1] = scale;
    dst_n[0] = sum;
    dst_n[1] = 0;
}

/// Converts an IEEE `f32` to `tf32` (round-to-nearest-away) in a `u32` register for `mma.sync.m16n8k8.tf32`.
inline fn cvtTf32(val: f32) u32 {
    return asm volatile ("cvt.rna.tf32.f32 %[out], %[in];"
        : [out] "=r" (-> u32),
        : [in] "f" (val),
    );
}

/// Packs two `f32` values into an `f16x2` (`u32`, `lo` in bits `0..15`, `hi` in bits `16..31`)
/// using hardware `cvt.rn.f16x2.f32` on `sm_86`.
inline fn packF16x2(lo: f32, hi: f32) u32 {
    return asm volatile ("cvt.rn.f16x2.f32 %[out], %[hi], %[lo];"
        : [out] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}

/// Single-instruction `sm_86` Tensor Core FP16 matrix multiply-accumulate (`16 x 8 x 16` -> `f32`).
inline fn mmaF16M16N8K16(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32, c0: f32, c1: f32, c2: f32, c3: f32) struct { d0: f32, d1: f32, d2: f32, d3: f32 } {
    var d0: f32 = undefined;
    var d1: f32 = undefined;
    var d2: f32 = undefined;
    var d3: f32 = undefined;
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (c0),
          [c1] "f" (c1),
          [c2] "f" (c2),
          [c3] "f" (c3),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Packs two `f32` values into a `bf16x2` (`u32`, `lo` in bits `0..15`, `hi` in bits `16..31`)
/// using hardware `cvt.rn.bf16x2.f32` on `sm_86`.
inline fn packBf16x2(lo: f32, hi: f32) u32 {
    return asm volatile ("cvt.rn.bf16x2.f32 %[out], %[hi], %[lo];"
        : [out] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}

/// Single-instruction `sm_86` Tensor Core TF32 matrix multiply-accumulate (`16 x 8 x 8` -> `f32`).
inline fn mmaTf32M16N8K8(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32, c0: f32, c1: f32, c2: f32, c3: f32) struct { d0: f32, d1: f32, d2: f32, d3: f32 } {
    var d0: f32 = undefined;
    var d1: f32 = undefined;
    var d2: f32 = undefined;
    var d3: f32 = undefined;
    asm volatile ("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (c0),
          [c1] "f" (c1),
          [c2] "f" (c2),
          [c3] "f" (c3),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Single-instruction `sm_86` Tensor Core BF16 matrix multiply-accumulate (`16 x 8 x 16` -> `f32`).
inline fn mmaBf16M16N8K16(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32, c0: f32, c1: f32, c2: f32, c3: f32) struct { d0: f32, d1: f32, d2: f32, d3: f32 } {
    var d0: f32 = undefined;
    var d1: f32 = undefined;
    var d2: f32 = undefined;
    var d3: f32 = undefined;
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (c0),
          [c1] "f" (c1),
          [c2] "f" (c2),
          [c3] "f" (c3),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

inline fn shflIdx(val: u32, src_lane: u32) u32 {
    return asm volatile ("shfl.sync.idx.b32 %[out], %[in], %[src], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (val),
          [src] "r" (src_lane),
    );
}

inline fn dp4a(a: u32, b: u32, c: i32) i32 {
    return asm volatile ("dp4a.s32.s32 %[out], %[a], %[b], %[c];"
        : [out] "=r" (-> i32),
        : [a] "r" (a),
          [b] "r" (b),
          [c] "r" (c),
    );
}

inline fn pack4I8(v0: i8, v1: i8, v2: i8, v3: i8) u32 {
    return @bitCast([4]i8{ v0, v1, v2, v3 });
}

inline fn loadU32Align2(ptr: anytype) u32 {
    const space = comptime @typeInfo(@TypeOf(ptr)).pointer.attrs.@"addrspace" orelse .generic;
    const addr = @intFromPtr(ptr);
    const words: [*]align(4) addrspace(space) const u32 = @ptrFromInt(addr & ~@as(usize, 3));
    const shift: u32 = @intCast((addr & 2) * 8);
    return asm volatile ("shf.r.wrap.b32 %[out], %[lo], %[hi], %[s];"
        : [out] "=r" (-> u32),
        : [lo] "r" (words[0]),
          [hi] "r" (words[1]),
          [s] "r" (shift),
    );
}

/// Cooperatively stages one 256-element super-block (`16` sub-blocks starting
/// at `k_sub0`) for `tile_len` (`1..tile_t`) tokens into bank-conflict-free
/// IMMA SMEM layout:
/// - `smem_q`: `[sub: 0..15][tok: 0..tile_t-1][word: 0..3]` (`u32`, `16 * tile_t * 16` B)
/// - `smem_s`: `[sub: 0..15][tok: 0..tile_t-1]` (`f32`, `16 * tile_t * 4` B)
/// - `smem_n` (if `need_sums`): `[sub: 0..15][tok: 0..tile_t-1]` (`i32`, `16 * tile_t * 4` B)
inline fn stageImmaSuperblock(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    comptime tile_t: u32,
    comptime need_sums: bool,
    tile_start: u32,
    tile_len: u32,
    k_sub0: u32,
) void {
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 16 * tile_t * 4;
    const smem_q_v4 = x.staged(@Vector(4, u32), 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const total = tile_len * 16;
    var idx = x.lane;
    while (idx < total) : (idx += x.lanes) {
        const t = idx >> 4;
        const sub = idx & 15;
        const tok = tile_start + t;
        const src_q = b.regInts(op.words, tok) + (k_sub0 + sub) * 4;
        const q_space = comptime @typeInfo(@TypeOf(src_q)).pointer.attrs.@"addrspace" orelse .generic;
        const dst_slot = sub * tile_t + t;
        smem_q_v4[dst_slot] = @as(*align(16) addrspace(q_space) const @Vector(4, u32), @ptrCast(@alignCast(src_q))).*;
        smem_s[dst_slot] = b.reg(op.scales, tok)[k_sub0 + sub];
        if (comptime need_sums) smem_n[dst_slot] = b.regAs(i32, op.sums, tok)[k_sub0 + sub];
    }
}

/// Cooperatively stages one indirect 256-element super-block (`16` sub-blocks
/// starting at `k_sub0`) for `tile_len` (`1..tile_t`) `(tok, pick)` items from
/// `items_ptr[base_idx ..]` into bank-conflict-free IMMA SMEM layout.
inline fn stageIndirectImmaSuperblock(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    comptime tile_t: u32,
    comptime need_sums: bool,
    items_ptr: anytype,
    base_idx: u32,
    tile_len: u32,
    comptime per_pick_subs: u32,
    k_sub0: u32,
) void {
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 16 * tile_t * 4;
    const smem_q_v4 = x.staged(@Vector(4, u32), 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const total = tile_len * 16;
    var idx = x.lane;
    while (idx < total) : (idx += x.lanes) {
        const t = idx >> 4;
        const sub = idx & 15;
        const pk = items_ptr[base_idx + t];
        const tok = pk >> 3;
        const pick_off: u32 = if (comptime per_pick_subs == 0) 0 else (pk & 7) * per_pick_subs;
        const sub_idx = pick_off + k_sub0 + sub;
        const src_q = b.regInts(op.words, tok) + sub_idx * 4;
        const q_space = comptime @typeInfo(@TypeOf(src_q)).pointer.attrs.@"addrspace" orelse .generic;
        const dst_slot = sub * tile_t + t;
        smem_q_v4[dst_slot] = @as(*align(16) addrspace(q_space) const @Vector(4, u32), @ptrCast(@alignCast(src_q))).*;
        smem_s[dst_slot] = b.reg(op.scales, tok)[sub_idx];
        if (comptime need_sums) smem_n[dst_slot] = b.regAs(i32, op.sums, tok)[sub_idx];
    }
}

/// Runs `n_tiles` (`tile_t / 8`) `IMMA.8816.S8.S8` ops for one 16-element
/// sub-block `sub` (`0..15`) of the currently staged super-block, accumulating
/// into `accs[0 .. 2 * n_tiles]`.
inline fn immaAccumSub(
    x: anytype,
    comptime tile_t: u32,
    comptime need_sums: bool,
    sub: u32,
    group_id: u32,
    tid: u32,
    w_a: u32,
    w_scale: f32,
    w_min: f32,
    accs: *[tile_t / 4]f32,
) void {
    const n_tiles = comptime tile_t / 8;
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 16 * tile_t * 4;
    const smem_q = x.staged(u32, 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const q_sub_base = sub * tile_t * 4;
    const s_sub_base = sub * tile_t;
    inline for (0..n_tiles) |nt| {
        const b0 = smem_q[q_sub_base + (nt * 8 + group_id) * 4 + tid];
        const res = imma8816(w_a, b0);
        const s0 = smem_s[s_sub_base + nt * 8 + tid * 2];
        const s1 = smem_s[s_sub_base + nt * 8 + tid * 2 + 1];
        accs[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d0), w_scale * s0, accs[2 * nt + 0]);
        accs[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d1), w_scale * s1, accs[2 * nt + 1]);
        if (comptime need_sums) {
            const n0 = smem_n[s_sub_base + nt * 8 + tid * 2];
            const n1 = smem_n[s_sub_base + nt * 8 + tid * 2 + 1];
            accs[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min * s0), accs[2 * nt + 0]);
            accs[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min * s1), accs[2 * nt + 1]);
        }
    }
}

/// Runs `n_tiles` (`tile_t / 8`) `IMMA.16816.S8.S8` ops for one 16-element
/// sub-block `sub` (`0..15`), computing rows `group_id` (`accs_lo`) and
/// `group_id + 8` (`accs_hi`) with a single shared `B` / scale / sum SMEM load.
inline fn imma16AccumSub(
    x: anytype,
    comptime tile_t: u32,
    comptime need_sums: bool,
    sub: u32,
    group_id: u32,
    tid: u32,
    w_a0: u32,
    w_a1: u32,
    w_scale0: f32,
    w_scale1: f32,
    w_min0: f32,
    w_min1: f32,
    accs_lo: *[tile_t / 4]f32,
    accs_hi: *[tile_t / 4]f32,
) void {
    const n_tiles = comptime tile_t / 8;
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 16 * tile_t * 4;
    const smem_q = x.staged(u32, 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const q_sub_base = sub * tile_t * 4;
    const s_sub_base = sub * tile_t;
    inline for (0..n_tiles) |nt| {
        const b0 = smem_q[q_sub_base + (nt * 8 + group_id) * 4 + tid];
        const res = imma16816(w_a0, w_a1, b0);
        const s0 = smem_s[s_sub_base + nt * 8 + tid * 2];
        const s1 = smem_s[s_sub_base + nt * 8 + tid * 2 + 1];
        accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d0), w_scale0 * s0, accs_lo[2 * nt + 0]);
        accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d1), w_scale0 * s1, accs_lo[2 * nt + 1]);
        accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d2), w_scale1 * s0, accs_hi[2 * nt + 0]);
        accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d3), w_scale1 * s1, accs_hi[2 * nt + 1]);
        if (comptime need_sums) {
            const n0 = smem_n[s_sub_base + nt * 8 + tid * 2];
            const n1 = smem_n[s_sub_base + nt * 8 + tid * 2 + 1];
            accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min0 * s0), accs_lo[2 * nt + 0]);
            accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min0 * s1), accs_lo[2 * nt + 1]);
            accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min1 * s0), accs_hi[2 * nt + 0]);
            accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min1 * s1), accs_hi[2 * nt + 1]);
        }
    }
}

/// Runs `n_tiles` (`tile_t / 8`) `IMMA.16832.S8.S8` ops for one 32-element
/// block `sub32` (`0..7`, covering `sub_lo = 2*sub32` and `sub_hi = 2*sub32+1`),
/// computing 16 output rows x `tile_t` tokens with **4x Tensor Core throughput**
/// and **2x fewer FP32 scale/sum instructions** vs `imma8816`.
inline fn imma1632AccumSub32(
    x: anytype,
    comptime tile_t: u32,
    comptime need_sums: bool,
    tile_len: u32,
    sub32: u32,
    group_id: u32,
    tid: u32,
    w_a0: u32,
    w_a1: u32,
    w_a2: u32,
    w_a3: u32,
    w_scale0: f32,
    w_scale1: f32,
    w_min0: f32,
    w_min1: f32,
    accs_lo: *[tile_t / 4]f32,
    accs_hi: *[tile_t / 4]f32,
) void {
    const n_tiles = comptime tile_t / 8;
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 16 * tile_t * 4;
    const smem_q = x.staged(u32, 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const sub_lo = sub32 * 2;
    const q_lo_base = sub_lo * tile_t * 4;
    const q_hi_base = (sub_lo + 1) * tile_t * 4;
    const s_lo_base = sub_lo * tile_t;
    inline for (0..n_tiles) |nt| {
        if (nt == 0 or tile_len > nt * 8) {
            const tok_off = (nt * 8 + group_id) * 4 + tid;
            const b0 = smem_q[q_lo_base + tok_off];
            const b1 = smem_q[q_hi_base + tok_off];
            const res = imma16832(w_a0, w_a1, w_a2, w_a3, b0, b1);
            const s0 = smem_s[s_lo_base + nt * 8 + tid * 2];
            const s1 = smem_s[s_lo_base + nt * 8 + tid * 2 + 1];
            accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d0), w_scale0 * s0, accs_lo[2 * nt + 0]);
            accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d1), w_scale0 * s1, accs_lo[2 * nt + 1]);
            accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d2), w_scale1 * s0, accs_hi[2 * nt + 0]);
            accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d3), w_scale1 * s1, accs_hi[2 * nt + 1]);
            if (comptime need_sums) {
                const n0 = smem_n[s_lo_base + nt * 8 + tid * 2];
                const n1 = smem_n[s_lo_base + nt * 8 + tid * 2 + 1];
                accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min0 * s0), accs_lo[2 * nt + 0]);
                accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min0 * s1), accs_lo[2 * nt + 1]);
                accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min1 * s0), accs_hi[2 * nt + 0]);
                accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min1 * s1), accs_hi[2 * nt + 1]);
            }
        }
    }
}

/// Compact `Q8_32` super-block staging: stages all 16 `q8` sub-blocks (`16 * tile_t * 16` B)
/// plus only the 8 `Q8_32` scales (`8 * tile_t * 4` B) and optional 8 sums (`8 * tile_t * 4` B),
/// saving 4 KiB at `tile_t = 64` so `Q5_K` `prefillGemm` fits in `24 KiB` SMEM (2 CTAs/SM).
inline fn stageImmaSuperblock32(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    comptime tile_t: u32,
    comptime need_sums: bool,
    tile_start: u32,
    tile_len: u32,
    k_sub0: u32,
) void {
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 8 * tile_t * 4;
    const smem_q_v4 = x.staged(@Vector(4, u32), 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const total = tile_len * 16;
    var idx = x.lane;
    while (idx < total) : (idx += x.lanes) {
        const t = idx >> 4;
        const sub = idx & 15;
        const tok = tile_start + t;
        const src_q = b.regInts(op.words, tok) + (k_sub0 + sub) * 4;
        const q_space = comptime @typeInfo(@TypeOf(src_q)).pointer.attrs.@"addrspace" orelse .generic;
        smem_q_v4[sub * tile_t + t] = @as(*align(16) addrspace(q_space) const @Vector(4, u32), @ptrCast(@alignCast(src_q))).*;
        if ((sub & 1) == 0) {
            const dst32 = (sub >> 1) * tile_t + t;
            smem_s[dst32] = b.reg(op.scales, tok)[k_sub0 + sub];
            if (comptime need_sums) smem_n[dst32] = b.regAs(i32, op.sums, tok)[k_sub0 + sub];
        }
    }
}

/// Companion to `stageImmaSuperblock32`: accumulates one `Q8_32` sub-block (`sub32 = 0..7`)
/// using `IMMA.16832` with compact 8-entry `smem_s` / `smem_n`.
inline fn imma1632AccumSub32Compact(
    x: anytype,
    comptime tile_t: u32,
    comptime need_sums: bool,
    tile_len: u32,
    sub32: u32,
    group_id: u32,
    tid: u32,
    w_a0: u32,
    w_a1: u32,
    w_a2: u32,
    w_a3: u32,
    w_scale0: f32,
    w_scale1: f32,
    w_min0: f32,
    w_min1: f32,
    accs_lo: *[tile_t / 4]f32,
    accs_hi: *[tile_t / 4]f32,
) void {
    const n_tiles = comptime tile_t / 8;
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 8 * tile_t * 4;
    const smem_q = x.staged(u32, 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const sub_lo = sub32 * 2;
    const q_lo_base = sub_lo * tile_t * 4;
    const q_hi_base = (sub_lo + 1) * tile_t * 4;
    const s32_base = sub32 * tile_t;
    inline for (0..n_tiles) |nt| {
        if (nt == 0 or tile_len > nt * 8) {
            const tok_off = (nt * 8 + group_id) * 4 + tid;
            const b0 = smem_q[q_lo_base + tok_off];
            const b1 = smem_q[q_hi_base + tok_off];
            const res = imma16832(w_a0, w_a1, w_a2, w_a3, b0, b1);
            const s0 = smem_s[s32_base + nt * 8 + tid * 2];
            const s1 = smem_s[s32_base + nt * 8 + tid * 2 + 1];
            accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d0), w_scale0 * s0, accs_lo[2 * nt + 0]);
            accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d1), w_scale0 * s1, accs_lo[2 * nt + 1]);
            accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d2), w_scale1 * s0, accs_hi[2 * nt + 0]);
            accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d3), w_scale1 * s1, accs_hi[2 * nt + 1]);
            if (comptime need_sums) {
                const n0 = smem_n[s32_base + nt * 8 + tid * 2];
                const n1 = smem_n[s32_base + nt * 8 + tid * 2 + 1];
                accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min0 * s0), accs_lo[2 * nt + 0]);
                accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min0 * s1), accs_lo[2 * nt + 1]);
                accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min1 * s0), accs_hi[2 * nt + 0]);
                accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min1 * s1), accs_hi[2 * nt + 1]);
            }
        }
    }
}

/// Compact indirect `Q8_32` super-block staging: `16*tile_t*16 + 8*tile_t*8`
/// (`320 * tile_t` B, identical to non-compact `need_sums = false`), enabling
/// `Q5_K` (`need_sums = true`) MoE prefill (`blk.40` MTP) with 0 extra SMEM.
inline fn stageIndirectImmaSuperblock32(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    comptime tile_t: u32,
    comptime need_sums: bool,
    items_ptr: anytype,
    base_idx: u32,
    tile_len: u32,
    comptime per_pick_subs: u32,
    k_sub0: u32,
) void {
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 8 * tile_t * 4;
    const smem_q_v4 = x.staged(@Vector(4, u32), 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const total = tile_len * 16;
    var idx = x.lane;
    while (idx < total) : (idx += x.lanes) {
        const t = idx >> 4;
        const sub = idx & 15;
        const pk = items_ptr[base_idx + t];
        const tok = pk >> 3;
        const pick_off: u32 = if (comptime per_pick_subs == 0) 0 else (pk & 7) * per_pick_subs;
        const sub_idx = pick_off + k_sub0 + sub;
        const src_q = b.regInts(op.words, tok) + sub_idx * 4;
        const q_space = comptime @typeInfo(@TypeOf(src_q)).pointer.attrs.@"addrspace" orelse .generic;
        smem_q_v4[sub * tile_t + t] = @as(*align(16) addrspace(q_space) const @Vector(4, u32), @ptrCast(@alignCast(src_q))).*;
        if ((sub & 1) == 0) {
            const dst32 = (sub >> 1) * tile_t + t;
            smem_s[dst32] = b.reg(op.scales, tok)[sub_idx];
            if (comptime need_sums) smem_n[dst32] = b.regAs(i32, op.sums, tok)[sub_idx];
        }
    }
}

/// Accumulates one 256-element `Q5_K` weight super-block (`176` B/row) against
/// activations staged via `stageImmaSuperblock32` / `stageIndirectImmaSuperblock32`.
inline fn imma1632AccumQ5KBlockCompact(
    x: anytype,
    comptime tile_t: u32,
    tile_len: u32,
    base0: anytype,
    base1: anytype,
    group_id: u32,
    tid: u32,
    accs_lo: *[tile_t / 4]f32,
    accs_hi: *[tile_t / 4]f32,
) void {
    const w_space = comptime @typeInfo(@TypeOf(base0)).pointer.attrs.@"addrspace" orelse .generic;
    const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
    const U32Const = *align(4) addrspace(w_space) const u32;
    const header0 = @as(Wide16, @ptrCast(@alignCast(base0))).*;
    const qh0_lo = @as(U32Const, @ptrCast(@alignCast(base0 + 16 + tid * 4))).*;
    const qh0_hi = @as(U32Const, @ptrCast(@alignCast(base0 + 32 + tid * 4))).*;
    const header1 = @as(Wide16, @ptrCast(@alignCast(base1))).*;
    const qh1_lo = @as(U32Const, @ptrCast(@alignCast(base1 + 16 + tid * 4))).*;
    const qh1_hi = @as(U32Const, @ptrCast(@alignCast(base1 + 32 + tid * 4))).*;
    var pair: u32 = 0;
    while (pair < 4) : (pair += 1) {
        const off_lo = 48 + @as(usize, pair) * 32 + tid * 4;
        const nibs0_lo = @as(U32Const, @ptrCast(@alignCast(base0 + off_lo))).*;
        const nibs1_lo = @as(U32Const, @ptrCast(@alignCast(base1 + off_lo))).*;
        const nibs0_hi = @as(U32Const, @ptrCast(@alignCast(base0 + off_lo + 16))).*;
        const nibs1_hi = @as(U32Const, @ptrCast(@alignCast(base1 + off_lo + 16))).*;
        inline for (0..2) |hi| {
            const is_hi = (hi != 0);
            const sub32: u32 = pair * 2 + @as(u32, @intCast(hi));
            const f0 = quant.k_quants.decodeHeaderK4(header0, @intCast(sub32));
            const f1 = quant.k_quants.decodeHeaderK4(header1, @intCast(sub32));
            const qh_shift: u5 = @intCast(sub32);
            const low0_lo = if (is_hi) (nibs0_lo >> 4) & 0x0f0f0f0f else nibs0_lo & 0x0f0f0f0f;
            const low1_lo = if (is_hi) (nibs1_lo >> 4) & 0x0f0f0f0f else nibs1_lo & 0x0f0f0f0f;
            const low0_hi = if (is_hi) (nibs0_hi >> 4) & 0x0f0f0f0f else nibs0_hi & 0x0f0f0f0f;
            const low1_hi = if (is_hi) (nibs1_hi >> 4) & 0x0f0f0f0f else nibs1_hi & 0x0f0f0f0f;
            const high0_lo = ((qh0_lo >> qh_shift) & 0x01010101) << 4;
            const high1_lo = ((qh1_lo >> qh_shift) & 0x01010101) << 4;
            const high0_hi = ((qh0_hi >> qh_shift) & 0x01010101) << 4;
            const high1_hi = ((qh1_hi >> qh_shift) & 0x01010101) << 4;
            imma1632AccumSub32Compact(x, tile_t, true, tile_len, sub32, group_id, tid, low0_lo | high0_lo, low1_lo | high1_lo, low0_hi | high0_hi, low1_hi | high1_hi, f0.scale, f1.scale, f0.min, f1.min, accs_lo, accs_hi);
        }
    }
}

/// Cooperatively copies `tile_len` (`1..tile_t`) quantised operands (each
/// `subs` sub-blocks) from `op` starting at `(tile_start, sub_off)` into SMEM
/// using 128-bit `LDG.E.128` / `STS.128` transfers (`byte_stride =
/// prim.stagedBytes(subs)` per token).
inline fn stageOperandTile(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    comptime tile_t: u32,
    tile_start: u32,
    tile_len: u32,
    sub_off: u32,
    comptime subs: u32,
) void {
    _ = tile_t;
    const act_words = quant.act.words;
    comptime std.debug.assert(subs % 4 == 0 and act_words % 4 == 0);
    const Piece = @Vector(4, u32);
    const word_pieces = subs * act_words / 4;
    const scale_pieces = subs / 4;
    const total_pieces = word_pieces + 2 * scale_pieces;
    const w_space = comptime @typeInfo(@TypeOf(b.regInts(op.words, 0))).pointer.attrs.@"addrspace" orelse .generic;
    const PConst = *align(16) addrspace(w_space) const Piece;

    var t: u32 = 0;
    while (t < tile_len) : (t += 1) {
        const tok = tile_start + t;
        const staged = x.staged(Piece, 0) + t * total_pieces;
        var idx = x.lane;
        while (idx < total_pieces) : (idx += x.lanes) {
            const addr = if (idx < word_pieces)
                @intFromPtr(b.regInts(op.words, tok) + sub_off * act_words) + @as(usize, idx) * @sizeOf(Piece)
            else if (idx < word_pieces + scale_pieces)
                @intFromPtr(b.reg(op.scales, tok) + sub_off) + @as(usize, idx - word_pieces) * @sizeOf(Piece)
            else
                @intFromPtr(b.regAs(i32, op.sums, tok) + sub_off) + @as(usize, idx - word_pieces - scale_pieces) * @sizeOf(Piece);
            staged[idx] = @as(PConst, @ptrFromInt(addr)).*;
        }
    }
}

/// Low-register indirect 128-bit operand staging for expert-grouped MoE
/// (`packed = (tok << 3) | pick`). Avoids holding `[tile_t]Piece` in registers
/// so MoE CTAs stay below 48–64 regs for maximum SM occupancy.
inline fn stageIndirectOperandTile(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    items_ptr: anytype,
    base_idx: u32,
    tile_len: u32,
    comptime per_pick_subs: u32,
    comptime subs: u32,
) void {
    const act_words = quant.act.words;
    comptime std.debug.assert(subs % 4 == 0 and act_words % 4 == 0);
    const Piece = @Vector(4, u32);
    const word_pieces = subs * act_words / 4;
    const scale_pieces = subs / 4;
    const total_pieces = word_pieces + 2 * scale_pieces;
    const w_space = comptime @typeInfo(@TypeOf(b.regInts(op.words, 0))).pointer.attrs.@"addrspace" orelse .generic;
    const PConst = *align(16) addrspace(w_space) const Piece;

    var t: u32 = 0;
    while (t < tile_len) : (t += 1) {
        const pk = items_ptr[base_idx + t];
        const tok = pk >> 3;
        const sub_off: u32 = if (comptime per_pick_subs == 0) 0 else (pk & 7) * per_pick_subs;
        const staged = x.staged(Piece, 0) + t * total_pieces;
        var idx = x.lane;
        while (idx < total_pieces) : (idx += x.lanes) {
            const addr = if (idx < word_pieces)
                @intFromPtr(b.regInts(op.words, tok) + sub_off * act_words) + @as(usize, idx) * @sizeOf(Piece)
            else if (idx < word_pieces + scale_pieces)
                @intFromPtr(b.reg(op.scales, tok) + sub_off) + @as(usize, idx - word_pieces) * @sizeOf(Piece)
            else
                @intFromPtr(b.regAs(i32, op.sums, tok) + sub_off) + @as(usize, idx - word_pieces - scale_pieces) * @sizeOf(Piece);
            staged[idx] = @as(PConst, @ptrFromInt(addr)).*;
        }
    }
}

/// Tensor-Core `IMMA` dense quantised GEMM (`quant.act.bits == 8`, `Q8_0` & `Q5_K`):
/// - Uses `IMMA.8816` (`tile_t = 64`, 1 single weight pass per 64 tokens, `REG <= 56`)
///   for wide matrices (`out_rows >= 4096`) and `IMMA.16816` (`tile_t = 16`, 2x M-density)
///   for narrower matrices, with 100%-coalesced `LDG.E.128` SMEM streaming and hoisted
///   `header`/`qh` for `Q5_K`.
/// Falls back to scalar `formatRowLoad`/`formatRowUse` when `act.bits == 16`.
fn prefillGemm(
    comptime name: []const u8,
    comptime field: []const u8,
    comptime out_rows: u32,
    comptime elems: u32,
    comptime op: Operand,
    comptime out_reg: []const u8,
) desc.Phase {
    if (comptime quant.act.bits == 8 and elems % 256 == 0 and out_rows >= 64 and out_rows % 16 == 0) {
        const grid_tokens = true;
        const tile_t: u32 = comptime if (out_rows <= 64) 8 else if (out_rows <= 2048) 16 else if (desc.prefill_rows >= 256) 64 else 32;
        const n_tiles: u32 = tile_t / 8;
        const rows_per_warp: u32 = 16;
        const n_warps: u32 = out_rows / rows_per_warp;
        const per_cta: u32 = comptime if (n_warps >= 256 and n_warps % 4 == 0)
            4
        else if (n_warps >= 64 and n_warps % 2 == 0)
            2
        else
            1;
        const n_blocks: u32 = elems / 256;
        // Compact Q8_32 staging: 16*tile_t*16 (q8) + 8*tile_t*4 (scales) + 8*tile_t*4 (sums)
        // = 20 KiB at tile_t=64 + 4 KiB half-superblock Q5_K qs SMEM = 24 KiB EXACT (2 CTAs/SM!).
        const act_smem_bytes: u32 = 16 * tile_t * 16 + 8 * tile_t * 8;
        const weight_smem_bytes: u32 = per_cta * rows_per_warp * 64;
        const scratch_bytes: u32 = act_smem_bytes + weight_smem_bytes;
        const impl = struct {
            fn items(rows: u32) u32 {
                if (comptime grid_tokens) {
                    const tok_tiles = (rows + tile_t - 1) / tile_t;
                    return tok_tiles * n_warps * quant.float.row_lanes;
                }
                return n_warps * quant.float.row_lanes;
            }
            fn run(x: anytype, b: anytype, item_lane: u32) void {
                if (comptime builtin.cpu.arch != .nvptx64) return;
                const live = b.step().rows;
                const tok_tiles = (live + tile_t - 1) / tile_t;
                const cta_id = item_lane / (per_cta * quant.float.row_lanes);
                const warp_local = x.lane / quant.float.row_lanes;
                const member = item_lane % quant.float.row_lanes;
                // L2-friendly CTA ordering: consecutive CTAs share the SAME weight rows
                // across different token tiles -> 1x HBM read + (tok_tiles-1)x L2 cache hits!
                const row_cta: u32 = if (comptime grid_tokens) cta_id / tok_tiles else cta_id;
                const tok_tile: u32 = if (comptime grid_tokens) cta_id % tok_tiles else 0;
                const row_warp: u32 = row_cta * per_cta + warp_local;
                const group_id = member >> 2;
                const tid = member & 3;
                const r_sub4 = member >> 2; // 0..7 (8 rows loaded in parallel)
                const r_run4 = member & 3; // 0..3 (4 x 16 B = 64 B coalesced per row)
                const warp_row0 = row_warp * rows_per_warp;
                const row0 = warp_row0 + group_id;
                const row1 = row0 + 8;
                const fmt = comptime @TypeOf(b).format(field);
                const need_sums = comptime (fmt == .q5_k);
                const row_stride = comptime fmt.deviceBytes(elems, 1);
                const tensor_base = b.tensor(field);
                const warp_base = tensor_base + @as(u64, warp_row0) * row_stride;
                const row0_ptr = tensor_base + @as(u64, row0) * row_stride;
                const row1_ptr = tensor_base + @as(u64, row1) * row_stride;
                const w_space = comptime @typeInfo(@TypeOf(row0_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
                const U32Const = *align(4) addrspace(w_space) const u32;

                const qs_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * (rows_per_warp * 4);
                const qs_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * (rows_per_warp * 16);

                var tile_start: u32 = if (comptime grid_tokens) tok_tile * tile_t else 0;
                const tile_end: u32 = if (comptime grid_tokens) @min(live, tile_start + tile_t) else live;
                while (tile_start < tile_end) : (tile_start += tile_t) {
                    const tile_len: u32 = @min(tile_t, tile_end - tile_start);
                    var accs_lo: [2 * n_tiles]f32 = @splat(0);
                    var accs_hi: [2 * n_tiles]f32 = @splat(0);

                    var blk: u32 = 0;
                    while (blk < n_blocks) : (blk += 1) {
                        stageImmaSuperblock32(x, b, op, tile_t, need_sums, tile_start, tile_len, blk * 16);
                        asm volatile ("bar.sync 0;");

                        if (comptime fmt == .q8_0) {
                            const w_blk0 = row0_ptr + @as(u64, blk) * 256;
                            const w_blk1 = row1_ptr + @as(u64, blk) * 256;
                            const scales0_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row0_ptr + elems));
                            const scales1_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row1_ptr + elems));
                            var sub32: u32 = 0;
                            while (sub32 < 8) : (sub32 += 1) {
                                const ws0: f32 = scales0_f16[blk * 8 + sub32];
                                const ws1: f32 = scales1_f16[blk * 8 + sub32];
                                const off_lo = @as(usize, sub32) * 32 + tid * 4;
                                const w_a0 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + off_lo))).*;
                                const w_a1 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + off_lo))).*;
                                const w_a2 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + off_lo + 16))).*;
                                const w_a3 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + off_lo + 16))).*;
                                imma1632AccumSub32Compact(x, tile_t, false, tile_len, sub32, group_id, tid, w_a0, w_a1, w_a2, w_a3, ws0, ws1, 0, 0, &accs_lo, &accs_hi);
                            }
                        } else if (comptime fmt == .q5_k) {
                            const base0 = row0_ptr + @as(u64, blk) * 176;
                            const header0 = @as(Wide16, @ptrCast(@alignCast(base0))).*;
                            const qh0_lo = @as(U32Const, @ptrCast(@alignCast(base0 + 16 + tid * 4))).*;
                            const qh0_hi = @as(U32Const, @ptrCast(@alignCast(base0 + 32 + tid * 4))).*;
                            const base1 = row1_ptr + @as(u64, blk) * 176;
                            const header1 = @as(Wide16, @ptrCast(@alignCast(base1))).*;
                            const qh1_lo = @as(U32Const, @ptrCast(@alignCast(base1 + 16 + tid * 4))).*;
                            const qh1_hi = @as(U32Const, @ptrCast(@alignCast(base1 + 32 + tid * 4))).*;
                            var half64: u32 = 0;
                            while (half64 < 2) : (half64 += 1) {
                                const qs_off = @as(u64, blk) * 176 + 48 + @as(u64, half64) * 64 + @as(u64, r_run4) * 16;
                                inline for (0..2) |g| {
                                    const lr: u32 = r_sub4 + @as(u32, @intCast(g)) * 8;
                                    const qw = @as(Wide16, @ptrCast(@alignCast(warp_base + @as(u64, lr) * row_stride + qs_off))).*;
                                    qs_smem_v4[lr * 4 + (r_run4 ^ (lr & 3))] = qw;
                                }
                                asm volatile ("bar.warp.sync 0xffffffff;");
                                var loc_pair: u32 = 0;
                                while (loc_pair < 2) : (loc_pair += 1) {
                                    const swiz_lo: u32 = (loc_pair * 2) ^ (group_id & 3);
                                    const swiz_hi: u32 = (loc_pair * 2 + 1) ^ (group_id & 3);
                                    const nibs0_lo = qs_smem_u32[(group_id * 4 + swiz_lo) * 4 + tid];
                                    const nibs1_lo = qs_smem_u32[((group_id + 8) * 4 + swiz_lo) * 4 + tid];
                                    const nibs0_hi = qs_smem_u32[(group_id * 4 + swiz_hi) * 4 + tid];
                                    const nibs1_hi = qs_smem_u32[((group_id + 8) * 4 + swiz_hi) * 4 + tid];
                                    inline for (0..2) |hi| {
                                        const is_hi = (hi != 0);
                                        const sub32: u32 = half64 * 4 + loc_pair * 2 + @as(u32, @intCast(hi));
                                        const f0 = quant.k_quants.decodeHeaderK4(header0, @intCast(sub32));
                                        const f1 = quant.k_quants.decodeHeaderK4(header1, @intCast(sub32));
                                        const qh_shift: u5 = @intCast(sub32);
                                        const low0_lo = if (is_hi) (nibs0_lo >> 4) & 0x0f0f0f0f else nibs0_lo & 0x0f0f0f0f;
                                        const low1_lo = if (is_hi) (nibs1_lo >> 4) & 0x0f0f0f0f else nibs1_lo & 0x0f0f0f0f;
                                        const low0_hi = if (is_hi) (nibs0_hi >> 4) & 0x0f0f0f0f else nibs0_hi & 0x0f0f0f0f;
                                        const low1_hi = if (is_hi) (nibs1_hi >> 4) & 0x0f0f0f0f else nibs1_hi & 0x0f0f0f0f;
                                        const high0_lo = ((qh0_lo >> qh_shift) & 0x01010101) << 4;
                                        const high1_lo = ((qh1_lo >> qh_shift) & 0x01010101) << 4;
                                        const high0_hi = ((qh0_hi >> qh_shift) & 0x01010101) << 4;
                                        const high1_hi = ((qh1_hi >> qh_shift) & 0x01010101) << 4;
                                        imma1632AccumSub32Compact(x, tile_t, true, tile_len, sub32, group_id, tid, low0_lo | high0_lo, low1_lo | high1_lo, low0_hi | high0_hi, low1_hi | high1_hi, f0.scale, f1.scale, f0.min, f1.min, &accs_lo, &accs_hi);
                                    }
                                }
                                if (half64 == 0) asm volatile ("bar.warp.sync 0xffffffff;");
                            }
                        } else @compileError("prefillGemm IMMA unsupported format " ++ @tagName(fmt));

                        if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;");
                    }

                    inline for (0..n_tiles) |nt| {
                        const t0: u32 = @intCast(nt * 8 + tid * 2);
                        const t1: u32 = t0 + 1;
                        if (t0 < tile_len) {
                            b.reg(out_reg, tile_start + t0)[row0] = accs_lo[2 * nt + 0];
                            b.reg(out_reg, tile_start + t0)[row1] = accs_hi[2 * nt + 0];
                        }
                        if (t1 < tile_len) {
                            b.reg(out_reg, tile_start + t1)[row0] = accs_lo[2 * nt + 1];
                            b.reg(out_reg, tile_start + t1)[row1] = accs_hi[2 * nt + 1];
                        }
                    }
                    if (comptime !grid_tokens) {
                        if (tile_start + tile_t < tile_end) asm volatile ("bar.sync 0;");
                    }
                }
            }
        };
        return .{
            .name = name,
            .lanes = quant.float.row_lanes * per_cta,
            .items = impl.items,
            .run = impl.run,
            .scratch_bytes = scratch_bytes,
            .own_grid = true,
        };
    }

    // Fallback for `act.bits == 16`.
    const tile_t: u32 = 4;
    const per_cta: u32 = comptime if (out_rows >= 4096 and out_rows % 16 == 0) 16 else if (out_rows >= 1024 and out_rows % 8 == 0) 8 else if (out_rows >= 256 and out_rows % 4 == 0) 4 else 1;
    const subs = elems / quant.act.sub_elems;
    const one_bytes = prim.stagedBytes(subs);
    const one_words = one_bytes / 4;
    const word_count = subs * quant.act.words;
    comptime std.debug.assert(out_rows % per_cta == 0 and elems <= 2048);
    const impl = struct {
        fn items(_: u32) u32 {
            return out_rows * quant.float.row_lanes;
        }
        fn run(x: anytype, b: anytype, item_lane: u32) void {
            if (comptime builtin.cpu.arch != .nvptx64) return;
            const row = item_lane / quant.float.row_lanes;
            const member = item_lane % quant.float.row_lanes;
            const live = b.step().rows;
            const fmt = comptime @TypeOf(b).format(field);
            const row_ptr = b.tensor(field) + @as(u64, row) * comptime fmt.deviceBytes(elems, 1);
            const share = quant.rows.formatRowLoad(fmt, row_ptr, elems, member);
            const smem_u32 = x.staged(u32, 0);
            const smem_f32 = x.staged(f32, 0);
            const smem_i32 = x.staged(i32, 0);
            var tile_start: u32 = 0;
            while (tile_start < live) : (tile_start += tile_t) {
                const tile_len: u32 = @min(tile_t, live - tile_start);
                stageOperandTile(x, b, op, tile_t, tile_start, tile_len, 0, subs);
                asm volatile ("bar.sync 0;");
                var t: u32 = 0;
                while (t < tile_len) : (t += 1) {
                    const base_w = t * one_words;
                    const dot = quant.rows.formatRowUse(fmt, row_ptr, elems, share, smem_u32 + base_w, smem_f32 + base_w + word_count, smem_i32 + base_w + word_count + subs, member);
                    const total = quant.group.warpSum(quant.float.row_lanes, dot);
                    if (member == 0) b.reg(out_reg, tile_start + t)[row] = total;
                }
                if (tile_start + tile_t < live) asm volatile ("bar.sync 0;");
            }
        }
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .items = impl.items,
        .run = impl.run,
        .scratch_bytes = tile_t * one_bytes,
        .own_grid = true,
    };
}

/// Tensor-Core `IMMA.8816.S8.S8` Split-K Q8_0 GEMM (`elems = 4096` with
/// `splits = 2`, or `elems = 8192` with `splits = 4`) for `q8_0_rows` matrices
/// (`hc_*_down_inject`, `ssm_out`, `attn_output`): streams 256-elem blocks
/// across `tile_t = 32` tokens in `10 KiB` bank-conflict-free SMEM (~34 regs,
/// zero spills, zero `warpSum` shuffles).
fn prefillSplitKQ8Gemm(
    comptime name: []const u8,
    comptime field: []const u8,
    comptime out_rows: u32,
    comptime total_elems: u32,
    comptime splits: u32,
    comptime op: Operand,
    comptime out_reg: []const u8,
) desc.Phase {
    const slice_elems = total_elems / splits;
    const slice_subs = slice_elems / quant.act.sub_elems;
    comptime std.debug.assert(total_elems % splits == 0 and slice_elems == 2048);

    if (comptime quant.act.bits == 8) {
        const use_m16k32 = true;
        const grid_tokens = true;
        const tile_t: u32 = comptime if (desc.prefill_rows >= 512) 64 else if (desc.prefill_rows >= 256) 32 else 16;
        const n_tiles: u32 = tile_t / 8;
        const rows_per_warp: u32 = if (use_m16k32) 16 else 8;
        const raw_warps: u32 = (out_rows + rows_per_warp - 1) / rows_per_warp;
        const per_cta: u32 = 4;
        const warps_per_split: u32 = ((raw_warps + per_cta - 1) / per_cta) * per_cta;
        const split_warps: u32 = splits * warps_per_split;
        const n_blocks: u32 = slice_elems / 256; // 8
        const act_smem_bytes: u32 = 16 * tile_t * (16 + 4);
        const coalesced_q8 = comptime (out_rows >= 1024 and out_rows % (per_cta * rows_per_warp) == 0);
        const weight_smem_bytes: u32 = if (coalesced_q8) per_cta * rows_per_warp * 64 else 0;
        const scratch_bytes: u32 = act_smem_bytes + weight_smem_bytes;
        const impl = struct {
            fn items(rows: u32) u32 {
                if (comptime grid_tokens) {
                    const tok_tiles = (rows + tile_t - 1) / tile_t;
                    return tok_tiles * split_warps * quant.float.row_lanes;
                }
                return split_warps * quant.float.row_lanes;
            }
            fn run(x: anytype, b: anytype, item_lane: u32) void {
                if (comptime builtin.cpu.arch != .nvptx64) return;
                const live = b.step().rows;
                const tok_tiles = (live + tile_t - 1) / tile_t;
                const cta_id = item_lane / (per_cta * quant.float.row_lanes);
                const member = item_lane % quant.float.row_lanes;
                const warp_local = x.lane / quant.float.row_lanes;
                // L2-friendly CTA ordering: consecutive CTAs share the SAME (split, weight rows).
                const split_row_cta: u32 = cta_id / tok_tiles;
                const tok_tile: u32 = cta_id % tok_tiles;
                const rem_warp: u32 = split_row_cta * per_cta + warp_local;
                const split = rem_warp / warps_per_split;
                const row_warp = rem_warp % warps_per_split;
                const group_id = member >> 2;
                const tid = member & 3;
                const warp_row0 = row_warp * rows_per_warp;
                const raw_row = warp_row0 + group_id;
                const row = @min(raw_row, out_rows - 1);
                const row1 = if (comptime use_m16k32) @min(raw_row + 8, out_rows - 1) else row;

                const fmt = comptime @TypeOf(b).format(field);
                comptime std.debug.assert(fmt == .q8_0 or fmt == .q5_k);
                const row_stride = comptime fmt.deviceBytes(total_elems, 1);
                const row_ptr = b.tensor(field) + @as(u64, row) * row_stride;
                const row1_ptr = if (comptime use_m16k32) b.tensor(field) + @as(u64, row1) * row_stride else row_ptr;
                const slice_bytes = comptime fmt.deviceBytes(slice_elems, 1);
                const w_exp = b.tensor(field) + @as(u64, warp_row0) * row_stride + @as(u64, split) * slice_elems;
                const w_ptr = row_ptr + @as(u64, split) * (if (comptime fmt == .q8_0) slice_elems else slice_bytes);
                const s_ptr = row_ptr + total_elems + @as(u64, split) * (slice_elems / 32) * 2;
                const s1_ptr = row1_ptr + total_elems + @as(u64, split) * (slice_elems / 32) * 2;
                const w_space = comptime @typeInfo(@TypeOf(w_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
                const U32Const = *align(4) addrspace(w_space) const u32;
                const scales_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(s_ptr));
                const scales1_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(s1_ptr));

                var tile_start: u32 = if (comptime grid_tokens) tok_tile * tile_t else 0;
                const tile_end: u32 = if (comptime grid_tokens) @min(live, tile_start + tile_t) else live;
                while (tile_start < tile_end) : (tile_start += tile_t) {
                    const tile_len: u32 = @min(tile_t, tile_end - tile_start);
                    var accs: [2 * n_tiles]f32 = @splat(0);
                    var accs_hi: if (use_m16k32) [2 * n_tiles]f32 else void = if (comptime use_m16k32) @splat(0) else @as(void, {});

                    var blk: u32 = 0;
                    while (blk < n_blocks) : (blk += 1) {
                        if (comptime fmt == .q5_k) {
                            stageImmaSuperblock32(x, b, op, tile_t, true, tile_start, tile_len, split * slice_subs + blk * 16);
                            asm volatile ("bar.sync 0;");
                            const b0 = w_ptr + @as(u64, blk) * 176;
                            const b1 = row1_ptr + @as(u64, split) * slice_bytes + @as(u64, blk) * 176;
                            imma1632AccumQ5KBlockCompact(x, tile_t, tile_len, b0, b1, group_id, tid, &accs, &accs_hi);
                        } else {
                            stageImmaSuperblock(x, b, op, tile_t, false, tile_start, tile_len, split * slice_subs + blk * 16);
                            asm volatile ("bar.sync 0;");
                            if (comptime coalesced_q8 and (row_stride % 16 == 0)) {
                                const w_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * (rows_per_warp * 4);
                                const w_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * (rows_per_warp * 16);
                                const r_sub4 = member >> 2; // 0..7 (8 rows loaded in parallel)
                                const r_run4 = member & 3; // 0..3 (4 x 16 B = 64 B coalesced per row)
                                var chunk64: u32 = 0;
                                while (chunk64 < 4) : (chunk64 += 1) {
                                    const blk_off = @as(u64, blk) * 256 + @as(u64, chunk64) * 64 + @as(u64, r_run4) * 16;
                                    const n_groups: usize = if (comptime use_m16k32) 2 else 1;
                                    inline for (0..n_groups) |g| {
                                        const lr: u32 = r_sub4 + @as(u32, @intCast(g)) * 8;
                                        const qw = @as(Wide16, @ptrCast(@alignCast(w_exp + @as(u64, lr) * row_stride + blk_off))).*;
                                        w_smem_v4[lr * 4 + (r_run4 ^ (lr & 3))] = qw;
                                    }
                                    asm volatile ("bar.warp.sync 0xffffffff;");
                                    var s32: u32 = 0;
                                    while (s32 < 2) : (s32 += 1) {
                                        const sub32: u32 = chunk64 * 2 + s32;
                                        const w_scale: f32 = scales_f16[blk * 8 + sub32];
                                        if (comptime use_m16k32) {
                                            const w_scale1: f32 = scales1_f16[blk * 8 + sub32];
                                            const sub_lo_h: u32 = s32 * 2;
                                            const sub_hi_h: u32 = sub_lo_h + 1;
                                            const swiz_lo = sub_lo_h ^ (group_id & 3);
                                            const swiz_hi = sub_hi_h ^ (group_id & 3);
                                            const w_a0 = w_smem_u32[(group_id * 4 + swiz_lo) * 4 + tid];
                                            const w_a1 = w_smem_u32[((group_id + 8) * 4 + swiz_lo) * 4 + tid];
                                            const w_a2 = w_smem_u32[(group_id * 4 + swiz_hi) * 4 + tid];
                                            const w_a3 = w_smem_u32[((group_id + 8) * 4 + swiz_hi) * 4 + tid];
                                            imma1632AccumSub32(x, tile_t, false, tile_len, sub32, group_id, tid, w_a0, w_a1, w_a2, w_a3, w_scale, w_scale1, 0, 0, &accs, &accs_hi);
                                        } else {
                                            inline for (0..2) |half| {
                                                const sub_in_h: u32 = s32 * 2 + @as(u32, @intCast(half));
                                                const sub: u32 = chunk64 * 4 + sub_in_h;
                                                const swiz = sub_in_h ^ (group_id & 3);
                                                const w_a = w_smem_u32[(group_id * 4 + swiz) * 4 + tid];
                                                immaAccumSub(x, tile_t, false, sub, group_id, tid, w_a, w_scale, 0, &accs);
                                            }
                                        }
                                    }
                                    if (chunk64 < 3) asm volatile ("bar.warp.sync 0xffffffff;");
                                }
                            } else {
                                const w_blk0 = w_ptr + @as(u64, blk) * 256;
                                const w_blk1 = row1_ptr + @as(u64, split) * slice_elems + @as(u64, blk) * 256;
                                var sub32: u32 = 0;
                                while (sub32 < 8) : (sub32 += 1) {
                                    const w_scale0: f32 = scales_f16[blk * 8 + sub32];
                                    const w_scale1: f32 = scales1_f16[blk * 8 + sub32];
                                    const off_lo = @as(usize, sub32) * 32 + tid * 4;
                                    const w_a0 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + off_lo))).*;
                                    const w_a1 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + off_lo))).*;
                                    const w_a2 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + off_lo + 16))).*;
                                    const w_a3 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + off_lo + 16))).*;
                                    imma1632AccumSub32(x, tile_t, false, tile_len, sub32, group_id, tid, w_a0, w_a1, w_a2, w_a3, w_scale0, w_scale1, 0, 0, &accs, &accs_hi);
                                }
                            }
                        }
                        if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;");
                    }

                    if (raw_row < out_rows) {
                        inline for (0..n_tiles) |nt| {
                            const t0: u32 = @intCast(nt * 8 + tid * 2);
                            const t1: u32 = t0 + 1;
                            if (t0 < tile_len) {
                                b.reg(out_reg, tile_start + t0)[split * out_rows + raw_row] = accs[2 * nt + 0];
                                if (comptime use_m16k32) {
                                    if (raw_row + 8 < out_rows) b.reg(out_reg, tile_start + t0)[split * out_rows + raw_row + 8] = accs_hi[2 * nt + 0];
                                }
                            }
                            if (t1 < tile_len) {
                                b.reg(out_reg, tile_start + t1)[split * out_rows + raw_row] = accs[2 * nt + 1];
                                if (comptime use_m16k32) {
                                    if (raw_row + 8 < out_rows) b.reg(out_reg, tile_start + t1)[split * out_rows + raw_row + 8] = accs_hi[2 * nt + 1];
                                }
                            }
                        }
                    }
                    if (comptime !grid_tokens) {
                        if (tile_start + tile_t < tile_end) asm volatile ("bar.sync 0;");
                    }
                }
            }
        };
        return .{
            .name = name,
            .lanes = quant.float.row_lanes * per_cta,
            .items = impl.items,
            .run = impl.run,
            .scratch_bytes = scratch_bytes,
            .own_grid = true,
        };
    }

    // Fallback for `act.bits == 16`.
    const tile_t: u32 = 4;
    const per_cta: u32 = comptime if (out_rows >= 2048 and out_rows % 16 == 0) 16 else if (out_rows % 4 == 0) 4 else 1;
    const one_bytes = prim.stagedBytes(slice_subs);
    const one_words = one_bytes / 4;
    const word_count = slice_subs * quant.act.words;
    const most = slice_subs / quant.rows.row_lanes;
    const impl = struct {
        fn items(_: u32) u32 {
            return splits * out_rows * quant.float.row_lanes;
        }
        fn run(x: anytype, b: anytype, item_lane: u32) void {
            if (comptime builtin.cpu.arch != .nvptx64) return;
            const warp_global = item_lane / quant.float.row_lanes;
            const member = item_lane % quant.float.row_lanes;
            const split = warp_global / out_rows;
            const row = warp_global % out_rows;
            const live = b.step().rows;
            const fmt = comptime @TypeOf(b).format(field);
            comptime std.debug.assert(fmt == .q8_0);
            const row_ptr = b.tensor(field) + @as(u64, row) * comptime fmt.deviceBytes(total_elems, 1);
            const w_ptr = row_ptr + @as(u64, split) * slice_elems;
            const s_ptr = row_ptr + total_elems + @as(u64, split) * (slice_elems / 32) * 2;
            const w_space = comptime @typeInfo(@TypeOf(w_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const Wide = *align(16) addrspace(w_space) const @Vector(4, u32);
            const scales_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(s_ptr));
            const first_sub = member * slice_subs / quant.rows.row_lanes;
            var weights: [most][4]u32 = undefined;
            var weight_scales: [most]f32 = undefined;
            inline for (0..most) |turn| {
                const sub = first_sub + turn;
                weights[turn] = @as(Wide, @ptrCast(@alignCast(w_ptr + @as(usize, sub) * quant.act.sub_elems))).*;
                weight_scales[turn] = scales_f16[sub / 2];
            }
            const smem_u32 = x.staged(u32, 0);
            const smem_f32 = x.staged(f32, 0);
            var tile_start: u32 = 0;
            while (tile_start < live) : (tile_start += tile_t) {
                const tile_len: u32 = @min(tile_t, live - tile_start);
                stageOperandTile(x, b, op, tile_t, tile_start, tile_len, split * slice_subs, slice_subs);
                asm volatile ("bar.sync 0;");
                var t: u32 = 0;
                while (t < tile_len) : (t += 1) {
                    const base_w = t * one_words;
                    const sq = smem_u32 + base_w;
                    const ss = smem_f32 + base_w + word_count;
                    var acc: f32 = 0;
                    inline for (0..most) |turn| {
                        const sub = first_sub + turn;
                        acc = @mulAdd(f32, @floatFromInt(quant.act.subSum(weights[turn], sq + sub * quant.act.words)), weight_scales[turn] * ss[sub], acc);
                    }
                    const total = quant.group.warpSum(quant.float.row_lanes, acc);
                    if (member == 0) b.reg(out_reg, tile_start + t)[split * out_rows + row] = total;
                }
                if (tile_start + tile_t < live) asm volatile ("bar.sync 0;");
            }
        }
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .items = impl.items,
        .run = impl.run,
        .scratch_bytes = tile_t * one_bytes,
        .own_grid = true,
    };
}

/// Zero-spill, bank-conflict-free F32/BF16 GEMM (`elems` multiple of 128):
/// parallelises token tiles (`tile_t = 16`) across the grid so small-row
/// matrices (`indexer_k_raw`, `ffn_moe_logits`, `indexer_q_raw`) saturate all
/// 82 SMs while hitting L2; stages `16 x 128` floats in `8 KiB` SMEM via
/// `LDG.E.128` and reads strided-by-32 for zero SMEM bank conflicts (`STACK: 0`).
/// Tensor-Core `BF16` (`m16n8k16`) & `TF32` (`m16n8k8`) dense float GEMM for
/// `ple_key`, `ple_value`, `ffn_moe_logits`, `indexer_k_proj`, and `indexer_q_proj` (`#34`).
/// Each warp computes `16` output rows x `tile_t = 32` tokens directly into `f32`
/// accumulators with zero `warpSum` shuffles.
fn prefillFloatGemm(
    comptime name: []const u8,
    comptime field: []const u8,
    comptime out_rows: u32,
    comptime elems: u32,
    comptime src_reg: []const u8,
    comptime src_entry: u32,
    comptime out_reg: []const u8,
) desc.Phase {
    const tile_t: u32 = comptime if (desc.prefill_rows >= 256 and out_rows >= 256) 32 else if (out_rows <= 512) 16 else 32;
    const n_tiles: u32 = tile_t / 8;
    const n_warps: u32 = out_rows / 16;
    const grid_tokens = true;
    const per_cta: u32 = comptime if (n_warps >= 32 and n_warps % 4 == 0)
        4
    else if (n_warps >= 8 and n_warps % 2 == 0)
        2
    else
        1;
    // Stage `k_chunk` activations (`32 * 64 * 4 B = 8 KiB`) + coalesced `LDG.E.128`
    // weights (`per_cta * 16 rows * 256 B = per_cta * 4 KiB`) in SMEM.
    const k_words: u32 = 64; // u32 words per token in SMEM
    const act_smem_bytes: u32 = tile_t * k_words * @sizeOf(u32); // 8192 B
    const weight_smem_bytes: u32 = per_cta * 16 * k_words * @sizeOf(u32); // per_cta * 4096 B
    const scratch_bytes: u32 = act_smem_bytes + weight_smem_bytes;
    comptime std.debug.assert(out_rows % 16 == 0 and elems % 128 == 0);

    const impl = struct {
        fn items(rows: u32) u32 {
            if (comptime grid_tokens) {
                const tok_tiles = (rows + tile_t - 1) / tile_t;
                return tok_tiles * n_warps * quant.float.row_lanes;
            }
            return n_warps * quant.float.row_lanes;
        }
        fn run(x: anytype, b: anytype, item_lane: u32) void {
            if (comptime builtin.cpu.arch != .nvptx64) return;
            const live = b.step().rows;
            const tok_tiles = (live + tile_t - 1) / tile_t;
            const cta_id = item_lane / (per_cta * quant.float.row_lanes);
            const warp_local = x.lane / quant.float.row_lanes;
            const member = item_lane % quant.float.row_lanes;
            const row_cta: u32 = if (comptime grid_tokens) cta_id / tok_tiles else cta_id;
            const tok_tile: u32 = if (comptime grid_tokens) cta_id % tok_tiles else 0;
            const row_warp: u32 = row_cta * per_cta + warp_local;
            const group_id = member >> 2; // 0..7
            const tid = member & 3; // 0..3
            const r_sub = member >> 4; // 0..1 (2 rows at a time, 16 lanes = 256 B coalesced)
            const r_col = member & 15; // 0..15 vec4s
            const warp_row0 = row_warp * 16;
            const row0 = warp_row0 + group_id;
            const row1 = row0 + 8;
            const fmt = comptime @TypeOf(b).format(field);
            const smem_u32 = x.staged(u32, 0);
            const smem_v4 = x.staged(@Vector(4, u32), 0);
            const w_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * (16 * 16);
            const w_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * (16 * 64);

            var tile_start: u32 = if (comptime grid_tokens) tok_tile * tile_t else 0;
            const tile_end: u32 = if (comptime grid_tokens) @min(live, tile_start + tile_t) else live;
            while (tile_start < tile_end) : (tile_start += tile_t) {
                const tile_len: u32 = @min(tile_t, tile_end - tile_start);
                var accs_lo: [2 * n_tiles]f32 = @splat(0);
                var accs_hi: [2 * n_tiles]f32 = @splat(0);

                if (comptime fmt == .bf16) {
                    // K-chunk = 128 bf16 = 64 u32 (`bf16x2`) per token -> 8 `m16n8k16` steps per chunk.
                    const k_chunk: u32 = 128;
                    const w_u32 = view(u32, b.tensor(field));
                    const w_sp = comptime @typeInfo(@TypeOf(w_u32)).pointer.attrs.@"addrspace" orelse .generic;
                    const Wide16 = *align(16) addrspace(w_sp) const @Vector(4, u32);
                    const warp_w = w_u32 + @as(u64, warp_row0) * (elems / 2);
                    var k_base: u32 = 0;
                    while (k_base < elems) : (k_base += k_chunk) {
                        // Cooperatively stage `tile_len x 128` f32 activations -> packed `bf16x2` (`64` u32/tok) in SMEM.
                        const total_v4 = tile_len * 32; // 32 vec4 f32 = 128 floats per token
                        var idx = x.lane;
                        while (idx < total_v4) : (idx += x.lanes) {
                            const t = idx >> 5;
                            const q = idx & 31; // 0..31 -> 4 floats -> 2 u32 bf16x2
                            const src_ptr = b.regEntry(src_reg, tile_start + t, src_entry) + k_base + q * 4;
                            const s_sp = comptime @typeInfo(@TypeOf(src_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                            const v4 = @as(*align(16) addrspace(s_sp) const @Vector(4, f32), @ptrCast(@alignCast(src_ptr))).*;
                            smem_u32[t * 64 + q * 2 + 0] = packBf16x2(v4[0], v4[1]);
                            smem_u32[t * 64 + q * 2 + 1] = packBf16x2(v4[2], v4[3]);
                        }
                        // Coalesced `LDG.E.128` weight staging: 16 rows x 256 B into SMEM.
                        const kw_base = k_base / 2;
                        inline for (0..8) |g| {
                            const lr: u32 = r_sub + @as(u32, @intCast(g)) * 2;
                            const w_ptr = warp_w + @as(u64, lr) * (elems / 2) + kw_base + r_col * 4;
                            w_smem_v4[lr * 16 + r_col] = @as(Wide16, @ptrCast(@alignCast(w_ptr))).*;
                        }
                        asm volatile ("bar.sync 0;");

                        inline for (0..8) |ks| {
                            const s_off = @as(u32, @intCast(ks)) * 8 + tid;
                            const a0 = w_smem_u32[group_id * 64 + s_off];
                            const a1 = w_smem_u32[(group_id + 8) * 64 + s_off];
                            const a2 = w_smem_u32[group_id * 64 + s_off + 4];
                            const a3 = w_smem_u32[(group_id + 8) * 64 + s_off + 4];
                            inline for (0..n_tiles) |nt| {
                                const tok_g = @as(u32, @intCast(nt)) * 8 + group_id;
                                const b0 = smem_u32[tok_g * 64 + s_off];
                                const b1 = smem_u32[tok_g * 64 + s_off + 4];
                                const res = mmaBf16M16N8K16(a0, a1, a2, a3, b0, b1, accs_lo[2 * nt + 0], accs_lo[2 * nt + 1], accs_hi[2 * nt + 0], accs_hi[2 * nt + 1]);
                                accs_lo[2 * nt + 0] = res.d0;
                                accs_lo[2 * nt + 1] = res.d1;
                                accs_hi[2 * nt + 0] = res.d2;
                                accs_hi[2 * nt + 1] = res.d3;
                            }
                        }
                        if (k_base + k_chunk < elems) asm volatile ("bar.sync 0;");
                    }
                } else if (comptime fmt == .f32) {
                    // K-chunk = 64 f32 -> 8 `m16n8k8` TF32 steps per chunk, 100%-coalesced `LDG.E.128` weights.
                    const k_chunk: u32 = 64;
                    const warp_w = b.tensor(field) + @as(u64, warp_row0) * elems;
                    const w_sp = comptime @typeInfo(@TypeOf(warp_w)).pointer.attrs.@"addrspace" orelse .generic;
                    const Wide16F = *align(16) addrspace(w_sp) const @Vector(4, f32);
                    var k_base: u32 = 0;
                    while (k_base < elems) : (k_base += k_chunk) {
                        const total_v4 = tile_len * 16; // 16 vec4 f32 = 64 floats per token
                        var idx = x.lane;
                        while (idx < total_v4) : (idx += x.lanes) {
                            const t = idx >> 4;
                            const q = idx & 15;
                            const src_ptr = b.regEntry(src_reg, tile_start + t, src_entry) + k_base + q * 4;
                            const s_sp = comptime @typeInfo(@TypeOf(src_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                            const v4 = @as(*align(16) addrspace(s_sp) const @Vector(4, f32), @ptrCast(@alignCast(src_ptr))).*;
                            smem_v4[idx] = .{ cvtTf32(v4[0]), cvtTf32(v4[1]), cvtTf32(v4[2]), cvtTf32(v4[3]) };
                        }
                        inline for (0..8) |g| {
                            const lr: u32 = r_sub + @as(u32, @intCast(g)) * 2;
                            const w_ptr = warp_w + @as(u64, lr) * elems + k_base + r_col * 4;
                            const wf = @as(Wide16F, @ptrCast(@alignCast(w_ptr))).*;
                            w_smem_v4[lr * 16 + r_col] = .{ cvtTf32(wf[0]), cvtTf32(wf[1]), cvtTf32(wf[2]), cvtTf32(wf[3]) };
                        }
                        asm volatile ("bar.sync 0;");

                        inline for (0..8) |ks| {
                            const s_off = @as(u32, @intCast(ks)) * 8 + tid;
                            const a0 = w_smem_u32[group_id * 64 + s_off];
                            const a1 = w_smem_u32[(group_id + 8) * 64 + s_off];
                            const a2 = w_smem_u32[group_id * 64 + s_off + 4];
                            const a3 = w_smem_u32[(group_id + 8) * 64 + s_off + 4];
                            inline for (0..n_tiles) |nt| {
                                const tok_g = @as(u32, @intCast(nt)) * 8 + group_id;
                                const b0 = smem_u32[tok_g * 64 + s_off];
                                const b1 = smem_u32[tok_g * 64 + s_off + 4];
                                const res = mmaTf32M16N8K8(a0, a1, a2, a3, b0, b1, accs_lo[2 * nt + 0], accs_lo[2 * nt + 1], accs_hi[2 * nt + 0], accs_hi[2 * nt + 1]);
                                accs_lo[2 * nt + 0] = res.d0;
                                accs_lo[2 * nt + 1] = res.d1;
                                accs_hi[2 * nt + 0] = res.d2;
                                accs_hi[2 * nt + 1] = res.d3;
                            }
                        }
                        if (k_base + k_chunk < elems) asm volatile ("bar.sync 0;");
                    }
                } else @compileError("prefillFloatGemm unsupported format " ++ @tagName(fmt));

                inline for (0..n_tiles) |nt| {
                    const t0: u32 = @intCast(nt * 8 + tid * 2);
                    const t1: u32 = t0 + 1;
                    if (t0 < tile_len) {
                        b.reg(out_reg, tile_start + t0)[row0] = accs_lo[2 * nt + 0];
                        b.reg(out_reg, tile_start + t0)[row1] = accs_hi[2 * nt + 0];
                    }
                    if (t1 < tile_len) {
                        b.reg(out_reg, tile_start + t1)[row0] = accs_lo[2 * nt + 1];
                        b.reg(out_reg, tile_start + t1)[row1] = accs_hi[2 * nt + 1];
                    }
                }
                if (comptime !grid_tokens) {
                    if (tile_start + tile_t < tile_end) asm volatile ("bar.sync 0;");
                }
            }
        }
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .items = impl.items,
        .run = impl.run,
        .scratch_bytes = scratch_bytes,
        .own_grid = true,
    };
}

/// Hyper-Connection pre-mix for batched prefill (`live = 1..64`).
fn hcMixPrefill(
    comptime dims: family.Dims,
    comptime slot_entry: u32,
    comptime norm_field: []const u8,
    comptime down_field: []const u8,
    comptime up_field: []const u8,
    comptime with_combine_split: bool,
    comptime out_entry: u32,
) []const desc.Phase {
    const width = dims.d_model;
    const hc_mult = dims.hc_mult;
    const hc_dim = dims.hcDim();
    const low_rank = dims.hc_low_rank;
    const down_rows = low_rank + hc_mult;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc_mult));
    const sub_elems = quant.act.sub_elems;
    const lo_subs = low_rank / sub_elems;
    const xn_op: Operand = .{ .words = "hc_xnq", .scales = "hc_xns", .sums = "hc_xnn" };
    const lo_op: Operand = .{ .words = "hc_loq", .scales = "hc_los", .sums = "hc_lon" };

    // Phase 1: optional `hcCombine` + per-stream RMSNorm + `hc_xn` quantize.
    const norm_quant_phase: desc.Phase = blk: {
        const subs_per_stream = width / sub_elems;
        const total_subs = hc_mult * subs_per_stream;
        const sq_off = width * 4;
        const scale_off = sq_off + 32 * 4;
        const nq_impl = struct {
            fn items(rows: u32) u32 {
                return rows * total_subs;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const stream_global = first / subs_per_stream;
                const token = stream_global / hc_mult;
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
                    // Match `squaresPart` strided 32-lane reduction order bit-for-bit.
                    const smem_v = x.staged(@Vector(4, f32), 0);
                    var acc: f32 = 0;
                    inline for (0..16) |turn| {
                        const vec = smem_v[@as(u32, @intCast(turn)) * 32 + x.lane];
                        inline for (0..4) |k| acc = @mulAdd(f32, vec[k], vec[k], acc);
                    }
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const total = quant.group.warpSum(32, acc);
                        if (x.lane == 0) x.staged(f32, scale_off)[0] = rmsScale(total, width, dims.norm_eps);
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
                if (comptime quant.act.bits == 8) {
                    inline for (0..4) |four| {
                        const off = four * 4;
                        const w_val = @as(WWide, @ptrCast(@alignCast(w_ptr + off))).*;
                        const val = (smem_v[four] * scale) * w_val;
                        @as(DWide, @ptrCast(@alignCast(dst_ptr + off))).* = val;
                        smem_v[four] = val;
                    }
                    if (comptime builtin.cpu.arch == .nvptx64) asm volatile ("bar.sync 0;");
                    if (sub < subs_per_stream / 2) {
                        const sub_out = stream * subs_per_stream + sub * 2;
                        quantizeSub32(
                            x.staged(f32, 0) + sub * 32,
                            b.regInts(xn_op.words, token) + sub_out * quant.act.words,
                            b.reg(xn_op.scales, token) + sub_out,
                            b.regAs(i32, xn_op.sums, token) + sub_out,
                        );
                    }
                } else {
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
            }
        };
        break :blk .{
            .name = "hc_norm_quant",
            .lanes = subs_per_stream,
            .items = nq_impl.items,
            .run = nq_impl.run,
            .scratch_bytes = scale_off + 16,
            .prepare = nq_impl.prepare,
            .prepareAfter = nq_impl.prepareAfter,
            .own_grid = true,
        };
    };

    // Phase 2: split-K4 `hc_down_inject` (`8192 -> 260`), weights loaded ONCE.
    const hc_down_phase = prefillSplitKQ8Gemm("hc_down_inject", down_field, down_rows, hc_dim, 4, xn_op, "hc_lo_inject_part");

    // Phase 3: sum 4 splits -> `hc_inject` + SiLU + quantize `hc_lo`.
    const hc_down_sum_phase: desc.Phase = blk: {
        const sum_impl = struct {
            fn items(rows: u32) u32 {
                return rows * low_rank;
            }
            fn run(x: anytype, b: anytype, item: u32) void {
                const token = item / low_rank;
                const idx = item % low_rank;
                const parts = b.reg("hc_lo_inject_part", token);
                const sum = (parts[idx] + parts[down_rows + idx]) + (parts[2 * down_rows + idx] + parts[3 * down_rows + idx]);
                const scaled = sum * inv_hc;
                x.staged(f32, 0)[idx] = scaled * mathx.fastSigmoid(scaled);
                if (idx < hc_mult) {
                    const inj_idx = low_rank + idx;
                    const inj_sum = (parts[inj_idx] + parts[down_rows + inj_idx]) + (parts[2 * down_rows + inj_idx] + parts[3 * down_rows + inj_idx]);
                    b.regEntry("hc_inject", token, slot_entry)[idx] = inj_sum * inv_hc;
                }
            }
            fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                if (comptime quant.act.bits == 8) {
                    if (x.lane < lo_subs / 2) {
                        const token = first / low_rank;
                        const sub = x.lane * 2;
                        quantizeSub32(
                            x.staged(f32, 0) + x.lane * 32,
                            b.regInts(lo_op.words, token) + sub * quant.act.words,
                            b.reg(lo_op.scales, token) + sub,
                            b.regAs(i32, lo_op.sums, token) + sub,
                        );
                    }
                } else if (x.lane < lo_subs) {
                    const token = first / low_rank;
                    quant.act.quantizeSub(
                        quant.rows.act_order,
                        x.staged(f32, 0) + x.lane * sub_elems,
                        b.regInts(lo_op.words, token) + x.lane * quant.act.words,
                        &b.reg(lo_op.scales, token)[x.lane],
                        &b.regAs(i32, lo_op.sums, token)[x.lane],
                    );
                }
            }
        };
        break :blk .{
            .name = "hc_lo_sum_quant",
            .lanes = low_rank,
            .items = sum_impl.items,
            .run = sum_impl.run,
            .ctaAfter = sum_impl.ctaAfter,
            .scratch_bytes = low_rank * 4,
            .own_grid = true,
        };
    };

    // Phase 4: Tensor-Core `IMMA.16832` (`Q5_K`/`Q8_0`) / `IMMA.16816` (`Q6_K`)
    // `hc_gate_mix` + fused `quantizeSub32` of `cur` (`quant.act.bits == 8`):
    // L2-persistent CTA swizzle, `4` warps x `16` cols = `64` cols = 2 `Q8_32` blocks.
    if (comptime quant.act.bits == 8 and low_rank == 256 and width % 64 == 0) {
        const per_cta: u32 = 4; // 4 warps x 16 cols = 64 cols = 2 quantizeSub32 blocks
        const tile_t: u32 = comptime if (desc.prefill_rows >= 512) 32 else 16;
        const n_tiles: u32 = tile_t / 8;
        const col_warps: u32 = width / 16; // 128
        const scratch_bytes: u32 = 16 * tile_t * (16 + 4 + 4); // 12 KiB at tile_t=32 (4 CTAs/SM, REG:95, reused for 8 KiB `cur`)
        comptime std.debug.assert(scratch_bytes >= tile_t * 64 * 4);
        const gm_impl = struct {
            fn items(rows: u32) u32 {
                const tok_tiles = (rows + tile_t - 1) / tile_t;
                return tok_tiles * col_warps * quant.float.row_lanes;
            }
            fn run(x: anytype, b: anytype, item_lane: u32) void {
                if (comptime builtin.cpu.arch != .nvptx64) return;
                const live = b.step().rows;
                const tok_tiles = (live + tile_t - 1) / tile_t;
                const cta_id = item_lane / (per_cta * quant.float.row_lanes);
                const warp_local = x.lane / quant.float.row_lanes;
                const member = item_lane % quant.float.row_lanes;
                const col_cta = cta_id / tok_tiles;
                const tok_tile = cta_id % tok_tiles;
                const tile_start = tok_tile * tile_t;
                if (tile_start >= live) return;
                const tile_len: u32 = @min(tile_t, live - tile_start);

                const group_id = member >> 2;
                const tid = member & 3;
                const local_col0 = warp_local * 16 + group_id;
                const local_col1 = local_col0 + 8;
                const col0 = col_cta * 64 + local_col0;
                const col1 = col0 + 8;
                const sub_col_base = col_cta * 4;

                const fmt = comptime @TypeOf(b).format(up_field);
                const need_sums = comptime (fmt == .q5_k);
                const row_stride = comptime fmt.deviceBytes(low_rank, 1);
                const up_base = b.tensor(up_field);
                const w_space = comptime @typeInfo(@TypeOf(up_base)).pointer.attrs.@"addrspace" orelse .generic;
                const U32Const = *align(4) addrspace(w_space) const u32;
                const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);

                stageImmaSuperblock(x, b, lo_op, tile_t, need_sums, tile_start, tile_len, 0);
                asm volatile ("bar.sync 0;");

                var mixed_lo: [2 * n_tiles]f32 = @splat(0);
                var mixed_hi: [2 * n_tiles]f32 = @splat(0);
                var s: u32 = 0;
                while (s < hc_mult) : (s += 1) {
                    const row0_ptr = up_base + @as(u64, s * width + col0) * row_stride;
                    const row1_ptr = up_base + @as(u64, s * width + col1) * row_stride;
                    var accs_lo: [2 * n_tiles]f32 = @splat(0);
                    var accs_hi: [2 * n_tiles]f32 = @splat(0);
                    if (comptime fmt == .q6_k) {
                        const delta0: f32 = @as(*align(2) addrspace(w_space) const f16, @ptrCast(@alignCast(row0_ptr + 208))).*;
                        const delta1: f32 = @as(*align(2) addrspace(w_space) const f16, @ptrCast(@alignCast(row1_ptr + 208))).*;
                        var sub: u32 = 0;
                        while (sub < 16) : (sub += 1) {
                            const ql0 = loadU32Align2(row0_ptr + @as(usize, sub) * 8 + (tid & 1) * 4);
                            const qh0 = loadU32Align2(row0_ptr + 128 + @as(usize, sub) * 4);
                            const ql1 = loadU32Align2(row1_ptr + @as(usize, sub) * 8 + (tid & 1) * 4);
                            const qh1 = loadU32Align2(row1_ptr + 128 + @as(usize, sub) * 4);
                            const c0: u32 = switch (tid) {
                                0 => (ql0 & 0x0f0f0f0f) | ((qh0 & 0x03030303) << 4),
                                1 => (ql0 & 0x0f0f0f0f) | ((qh0 & 0x0c0c0c0c) << 2),
                                2 => ((ql0 >> 4) & 0x0f0f0f0f) | (qh0 & 0x30303030),
                                3 => ((ql0 >> 4) & 0x0f0f0f0f) | ((qh0 >> 2) & 0x30303030),
                                else => unreachable,
                            };
                            const c1: u32 = switch (tid) {
                                0 => (ql1 & 0x0f0f0f0f) | ((qh1 & 0x03030303) << 4),
                                1 => (ql1 & 0x0f0f0f0f) | ((qh1 & 0x0c0c0c0c) << 2),
                                2 => ((ql1 >> 4) & 0x0f0f0f0f) | (qh1 & 0x30303030),
                                3 => ((ql1 >> 4) & 0x0f0f0f0f) | ((qh1 >> 2) & 0x30303030),
                                else => unreachable,
                            };
                            const w_a0 = ((c0 | 0x80808080) - 0x20202020) ^ 0x80808080;
                            const w_a1 = ((c1 | 0x80808080) - 0x20202020) ^ 0x80808080;
                            const sc0: i8 = @bitCast(row0_ptr[192 + sub]);
                            const sc1: i8 = @bitCast(row1_ptr[192 + sub]);
                            const w_s0 = delta0 * @as(f32, @floatFromInt(sc0));
                            const w_s1 = delta1 * @as(f32, @floatFromInt(sc1));
                            imma16AccumSub(x, tile_t, false, sub, group_id, tid, w_a0, w_a1, w_s0, w_s1, 0, 0, &accs_lo, &accs_hi);
                        }
                    } else if (comptime fmt == .q5_k) {
                        const header0 = @as(Wide16, @ptrCast(@alignCast(row0_ptr))).*;
                        const qh0_lo = @as(U32Const, @ptrCast(@alignCast(row0_ptr + 16 + tid * 4))).*;
                        const qh0_hi = @as(U32Const, @ptrCast(@alignCast(row0_ptr + 32 + tid * 4))).*;
                        const header1 = @as(Wide16, @ptrCast(@alignCast(row1_ptr))).*;
                        const qh1_lo = @as(U32Const, @ptrCast(@alignCast(row1_ptr + 16 + tid * 4))).*;
                        const qh1_hi = @as(U32Const, @ptrCast(@alignCast(row1_ptr + 32 + tid * 4))).*;
                        inline for (0..8) |sub32| {
                            const f0 = quant.k_quants.decodeHeaderK4(header0, @intCast(sub32));
                            const f1 = quant.k_quants.decodeHeaderK4(header1, @intCast(sub32));
                            const pair: usize = sub32 >> 1;
                            const is_hi = (sub32 & 1) != 0;
                            const qh_shift: u5 = @intCast(sub32);
                            const off_lo = 48 + pair * 32 + tid * 4;
                            const nibs0_lo = @as(U32Const, @ptrCast(@alignCast(row0_ptr + off_lo))).*;
                            const nibs1_lo = @as(U32Const, @ptrCast(@alignCast(row1_ptr + off_lo))).*;
                            const nibs0_hi = @as(U32Const, @ptrCast(@alignCast(row0_ptr + off_lo + 16))).*;
                            const nibs1_hi = @as(U32Const, @ptrCast(@alignCast(row1_ptr + off_lo + 16))).*;
                            const low0_lo = if (is_hi) (nibs0_lo >> 4) & 0x0f0f0f0f else nibs0_lo & 0x0f0f0f0f;
                            const low1_lo = if (is_hi) (nibs1_lo >> 4) & 0x0f0f0f0f else nibs1_lo & 0x0f0f0f0f;
                            const low0_hi = if (is_hi) (nibs0_hi >> 4) & 0x0f0f0f0f else nibs0_hi & 0x0f0f0f0f;
                            const low1_hi = if (is_hi) (nibs1_hi >> 4) & 0x0f0f0f0f else nibs1_hi & 0x0f0f0f0f;
                            const high0_lo = ((qh0_lo >> qh_shift) & 0x01010101) << 4;
                            const high1_lo = ((qh1_lo >> qh_shift) & 0x01010101) << 4;
                            const high0_hi = ((qh0_hi >> qh_shift) & 0x01010101) << 4;
                            const high1_hi = ((qh1_hi >> qh_shift) & 0x01010101) << 4;
                            imma1632AccumSub32(x, tile_t, true, tile_len, @intCast(sub32), group_id, tid, low0_lo | high0_lo, low1_lo | high1_lo, low0_hi | high0_hi, low1_hi | high1_hi, f0.scale, f1.scale, f0.min, f1.min, &accs_lo, &accs_hi);
                        }
                    } else if (comptime fmt == .q8_0) {
                        const scales0_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row0_ptr + low_rank));
                        const scales1_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row1_ptr + low_rank));
                        inline for (0..8) |sub32| {
                            const ws0: f32 = scales0_f16[sub32];
                            const ws1: f32 = scales1_f16[sub32];
                            const off_lo = @as(usize, sub32) * 32 + tid * 4;
                            const w_a0 = @as(U32Const, @ptrCast(@alignCast(row0_ptr + off_lo))).*;
                            const w_a1 = @as(U32Const, @ptrCast(@alignCast(row1_ptr + off_lo))).*;
                            const w_a2 = @as(U32Const, @ptrCast(@alignCast(row0_ptr + off_lo + 16))).*;
                            const w_a3 = @as(U32Const, @ptrCast(@alignCast(row1_ptr + off_lo + 16))).*;
                            imma1632AccumSub32(x, tile_t, false, tile_len, @intCast(sub32), group_id, tid, w_a0, w_a1, w_a2, w_a3, ws0, ws1, 0, 0, &accs_lo, &accs_hi);
                        }
                    } else @compileError("hcMixPrefill expects Q5_K, Q6_K or Q8_0 up_field");

                    inline for (0..n_tiles) |nt| {
                        const t0: u32 = @intCast(nt * 8 + tid * 2);
                        const t1: u32 = t0 + 1;
                        if (t0 < tile_len) {
                            const xn0 = b.regEntry("hc_xn", tile_start + t0, slot_entry);
                            mixed_lo[2 * nt + 0] = @mulAdd(f32, xn0[s * width + col0], mathx.fastSigmoid(accs_lo[2 * nt + 0]), mixed_lo[2 * nt + 0]);
                            mixed_hi[2 * nt + 0] = @mulAdd(f32, xn0[s * width + col1], mathx.fastSigmoid(accs_hi[2 * nt + 0]), mixed_hi[2 * nt + 0]);
                        }
                        if (t1 < tile_len) {
                            const xn1 = b.regEntry("hc_xn", tile_start + t1, slot_entry);
                            mixed_lo[2 * nt + 1] = @mulAdd(f32, xn1[s * width + col0], mathx.fastSigmoid(accs_lo[2 * nt + 1]), mixed_lo[2 * nt + 1]);
                            mixed_hi[2 * nt + 1] = @mulAdd(f32, xn1[s * width + col1], mathx.fastSigmoid(accs_hi[2 * nt + 1]), mixed_hi[2 * nt + 1]);
                        }
                    }
                }
                asm volatile ("bar.sync 0;");

                // Stage `cur_smem[tile_t][64]` for coalesced `STG.E.128` to `cur` + fused parallel `quantizeSub32`.
                const cur_smem = x.staged(f32, 0);
                inline for (0..n_tiles) |nt| {
                    const t0: u32 = @intCast(nt * 8 + tid * 2);
                    const t1: u32 = t0 + 1;
                    if (t0 < tile_len) {
                        cur_smem[t0 * 64 + local_col0] = mixed_lo[2 * nt + 0] * inv_hc;
                        cur_smem[t0 * 64 + local_col1] = mixed_hi[2 * nt + 0] * inv_hc;
                    }
                    if (t1 < tile_len) {
                        cur_smem[t1 * 64 + local_col0] = mixed_lo[2 * nt + 1] * inv_hc;
                        cur_smem[t1 * 64 + local_col1] = mixed_hi[2 * nt + 1] * inv_hc;
                    }
                }
                asm volatile ("bar.sync 0;");
                const cur_smem_v4 = x.staged(@Vector(4, f32), 0);
                const total_v4 = tile_len * 16;
                var v_idx = x.lane;
                while (v_idx < total_v4) : (v_idx += per_cta * quant.float.row_lanes) {
                    const tok_off = v_idx >> 4;
                    const col_off = (v_idx & 15) * 4;
                    const dst = b.regEntry("cur", tile_start + tok_off, out_entry) + col_cta * 64 + col_off;
                    const d_space = comptime @typeInfo(@TypeOf(dst)).pointer.attrs.@"addrspace" orelse .generic;
                    @as(*align(16) addrspace(d_space) @Vector(4, f32), @ptrCast(@alignCast(dst))).* = cur_smem_v4[v_idx];
                }
                if (x.lane < tile_len * 2) {
                    const tok_off = x.lane >> 1;
                    const blk32 = x.lane & 1;
                    const tok = tile_start + tok_off;
                    const sub_col = sub_col_base + blk32 * 2;
                    quantizeSub32(
                        cur_smem + tok_off * 64 + blk32 * 32,
                        b.regInts("cur_q", tok) + sub_col * quant.act.words,
                        b.reg("cur_s", tok) + sub_col,
                        b.regAs(i32, "cur_n", tok) + sub_col,
                    );
                }
            }
        };
        const gate_mix_phase: desc.Phase = .{
            .name = "hc_gate_mix",
            .lanes = quant.float.row_lanes * per_cta,
            .items = gm_impl.items,
            .run = gm_impl.run,
            .scratch_bytes = scratch_bytes,
            .own_grid = true,
        };
        return &.{ norm_quant_phase, hc_down_phase, hc_down_sum_phase, gate_mix_phase };
    }

    // Fallback for `act.bits == 16`.
    const gate_mix_phase: desc.Phase = blk: {
        const col_width: u32 = 16;
        const per_cta: u32 = 16;
        const tile_t: u32 = 8;
        const one_bytes = prim.stagedBytes(lo_subs);
        const one_words = one_bytes / 4;
        const word_count = lo_subs * quant.act.words;
        comptime std.debug.assert(lo_subs == col_width and width % per_cta == 0);
        const gm_impl = struct {
            fn items(_: u32) u32 {
                return width * col_width;
            }
            fn run(x: anytype, b: anytype, item_lane: u32) void {
                if (comptime builtin.cpu.arch != .nvptx64) return;
                const col = item_lane / col_width;
                const member = item_lane % col_width;
                const live = b.step().rows;
                const fmt = comptime @TypeOf(b).format(up_field);
                const row_stride = comptime fmt.deviceBytes(low_rank, 1);
                const up_base = b.tensor(up_field);

                var w_weights: [hc_mult][4]u32 = undefined;
                var w_scales: [hc_mult]f32 = undefined;
                var w_mins: [hc_mult]f32 = @splat(0);
                if (comptime fmt == .q6_k) {
                    var raws: [hc_mult]quant.q6_k.SubQ6 = undefined;
                    inline for (0..hc_mult) |s| {
                        raws[s] = quant.q6_k.loadSubQ6(up_base + @as(u64, s * width + col) * row_stride, low_rank, member);
                    }
                    inline for (0..hc_mult) |s| {
                        const dec = quant.q6_k.unpackSubQ6(raws[s], member);
                        w_weights[s] = dec.weights;
                        w_scales[s] = dec.scale;
                    }
                } else if (comptime fmt == .q5_k) {
                    var raws: [hc_mult]quant.k_quants.SubQ5 = undefined;
                    inline for (0..hc_mult) |s| {
                        raws[s] = quant.k_quants.loadSubQ5(up_base + @as(u64, s * width + col) * row_stride, member);
                    }
                    inline for (0..hc_mult) |s| {
                        const dec = quant.k_quants.unpackSubQ5(raws[s], member);
                        w_weights[s] = dec.weights;
                        w_scales[s] = dec.scale;
                        w_mins[s] = dec.min;
                    }
                } else if (comptime fmt == .q8_0) {
                    const space = comptime @typeInfo(@TypeOf(up_base)).pointer.attrs.@"addrspace" orelse .generic;
                    const Wide = *align(16) addrspace(space) const @Vector(4, u32);
                    inline for (0..hc_mult) |s| {
                        const row_ptr = up_base + @as(u64, s * width + col) * row_stride;
                        w_weights[s] = @as(Wide, @ptrCast(@alignCast(row_ptr + @as(usize, member) * sub_elems))).*;
                        w_scales[s] = @as([*]align(2) addrspace(space) const f16, @ptrCast(@alignCast(row_ptr + low_rank)))[member / 2];
                    }
                } else @compileError("hcMixPrefill expects Q5_K, Q6_K or Q8_0 up_field");

                const smem_u32 = x.staged(u32, 0);
                const smem_f32 = x.staged(f32, 0);
                const smem_i32 = x.staged(i32, 0);

                var tile_start: u32 = 0;
                while (tile_start < live) : (tile_start += tile_t) {
                    const tile_len: u32 = @min(tile_t, live - tile_start);
                    stageOperandTile(x, b, lo_op, tile_t, tile_start, tile_len, 0, lo_subs);
                    asm volatile ("bar.sync 0;");

                    var t: u32 = 0;
                    while (t < tile_len) : (t += 1) {
                        const tok = tile_start + t;
                        const base_w = t * one_words;
                        const sq = smem_u32 + base_w + member * quant.act.words;
                        const act_s = smem_f32[base_w + word_count + member];
                        const act_n: f32 = if (comptime fmt == .q5_k) @floatFromInt(smem_i32[base_w + word_count + lo_subs + member]) else 0;
                        const normed = b.regEntry("hc_xn", tok, slot_entry);
                        var mixed: f32 = 0;
                        inline for (0..hc_mult) |s| {
                            var dot = @as(f32, @floatFromInt(quant.act.subSum(w_weights[s], sq))) * (w_scales[s] * act_s);
                            if (comptime fmt == .q5_k) dot = @mulAdd(f32, act_n, -(w_mins[s] * act_s), dot);
                            const g_val = quant.group.warpSum(col_width, dot);
                            if (member == 0) mixed += normed[s * width + col] * mathx.fastSigmoid(g_val);
                        }
                        if (member == 0) b.regEntry("cur", tok, out_entry)[col] = mixed * inv_hc;
                    }
                    if (tile_start + tile_t < live) asm volatile ("bar.sync 0;");
                }
            }
        };
        break :blk .{
            .name = "hc_gate_mix",
            .lanes = col_width * per_cta,
            .items = gm_impl.items,
            .run = gm_impl.run,
            .scratch_bytes = tile_t * one_bytes,
            .own_grid = true,
        };
    };

    // Phase 5: quantize `cur[tok][out_entry]` -> `cur_q/s/n[tok]`.
    const cur_quant_phase = prim.quantise("hc_cur_quant", "cur", out_entry, width, .{ .words = "cur_q", .scales = "cur_s", .sums = "cur_n" }, 0);

    return &.{ norm_quant_phase, hc_down_phase, hc_down_sum_phase, gate_mix_phase, cur_quant_phase };
}

/// Batched prefill operations for one Qwen4 decoder layer (`cfg.is_prefill == true`).
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const dims = cfg.dims;
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    const state_rows = cfg.stateRows();
    const ple_lags = (dims.ple_conv_kernel - 1) * dims.ple_ngram_size;
    const ple_cells = desc.shiftCells(ple_lags, state_rows);
    const inv_sqrt_width: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
    const conv_ch = dims.ssmConvChannels();
    const conv_lags = dims.ssm_conv_kernel - 1;
    const conv_cells = desc.shiftCells(conv_lags, state_rows);
    const ssm_slots: u32 = state_rows;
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
    const qsa_flash_splits = qsa_prefill_splits;
    const KvElem = f16;
    const kv_q8: bool = (cfg.kv_format == .q8_0);
    const kv_q4: bool = (cfg.kv_format == .q4_1);
    const kv_host_stage: bool = cfg.kv_host and kv_q4;
    const kv_stage_max_pools: u32 = @min(kv_stage_max_pools_cap, max_pools);
    const kv_stage_pos_bytes: u32 = qsa_n_kv * 2 * sealkv.head_bytes;
    const kv_stage_pool_bytes: u32 = kpool * kv_stage_pos_bytes;
    const idx_i8: bool = kv_q8 or kv_q4;
    const paged: bool = (cfg.max_slots > 1);
    const page_size: u32 = cfg.page_size;
    const page_shift: u5 = comptime std.math.log2_int(u32, page_size);
    const pools_per_page: u32 = page_size / kpool;
    const pool_page_shift: u5 = comptime std.math.log2_int(u32, pools_per_page);
    const max_pages: u32 = (cfg.max_ctx + page_size - 1) / page_size;
    const ple_slot_stride: u64 = @as(u64, hc_dim) * ple_cells;
    const conv_slot_stride: u64 = @as(u64, conv_ch) * conv_cells;
    const idx_raw_ring: u32 = family.idxRawRing(kpool, state_rows);
    const idx_raw_mask: u32 = idx_raw_ring - 1;
    const idx_raw_slot_stride: u64 = @as(u64, idx_raw_ring) * idx_dim;
    const idx_pool_offset_f32: u64 = @as(u64, cfg.max_slots) * idx_raw_slot_stride;
    const idx_pool_q_offset_bytes: u64 = idx_pool_offset_f32 * @sizeOf(f32);
    const idx_pool_s_offset_f32: u64 = idx_pool_offset_f32 + @as(u64, max_pools) * (idx_dim / 4);
    const q8_sub_elems: u32 = 32;
    const q8_subs_per_head: u32 = qsa_head_dim / q8_sub_elems;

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

    return struct {
        const no_phases: []const desc.Phase = &.{};

        /// Batched prefill kernel plan (used for both Level 0 and Level 1 on `qwen4_prefill`).
        /// Every phase group is tagged with its `alias_group` so `runtime.Binding`
        /// rejects any cross-group register access at comptime (`#49`).
        pub const phases: []const desc.Phase =
            (if (cfg.has_ple) desc.inAliasGroup(grp_ple, ple_phases) else no_phases) ++
            desc.inAliasGroup(grp_hc, hcMixPrefill(dims, 0, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", false, 0)) ++
            (switch (cfg.kind) {
                .delta_net => desc.inAliasGroup(grp_gdn, deltanet_phases),
                .qsa => desc.inAliasGroup(grp_qsa, qsa_phases),
            }) ++
            desc.inAliasGroup(grp_hc, hcMixPrefill(dims, 1, "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up", true, 1)) ++
            desc.inAliasGroup(grp_moe, moe_phases);

        inline fn targetSlot(b: anytype) u32 {
            if (comptime !paged) return 0;
            return b.regInts("row_slot", 0)[0];
        }

        const kv_ops = ops.attn.PagedKv(.{
            .n_kv_head = qsa_n_kv,
            .head_dim = qsa_head_dim,
            .paged = paged,
            .max_pages = max_pages,
            .page_shift = page_shift,
            .pool_page_shift = pool_page_shift,
            .sink_tokens = sealkv.sink_tokens,
        });

        inline fn physPos(b: anytype, slot: u32, pos: u32) u32 {
            return kv_ops.physPos(b, slot, pos);
        }

        inline fn physPool(b: anytype, slot: u32, pool_idx: u32) u32 {
            return kv_ops.physPool(b, slot, pool_idx);
        }

        // ---- PLE (`blk.1`) -------------------------------------------------

        const ple_phases: []const desc.Phase = &.{
            prefillFloatGemm("ple_key", "ple_key", hc_dim, dims.ple_dim, "ple_embd", 0, "ple_k"),
            prefillFloatGemm("ple_value", "ple_value", width, dims.ple_dim, "ple_embd", 0, "ple_v"),
            prim.alone(byWarp("ple_k_sq", dims.hc_mult, null, pleKSq, pleKScale)),
            prim.alone(byWarp("ple_q_sq", dims.hc_mult, null, pleQSq, pleQScale)),
            prim.alone(each("ple_norm_kq", hc_dim, null, pleNormKq)),
            prim.alone(byWarp("ple_gate", dims.hc_mult, null, pleDotPart, pleGateStore)),
            prim.alone(each("ple_gated_value", hc_dim, null, pleGatedValue)),
            prim.alone(byWarp("ple_c_sq", dims.hc_mult, null, pleCSq, pleCScale)),
            prim.alone(each("ple_norm_conv", hc_dim, null, pleNormConv)),
            pleConvSiluPrefill(),
            prim.alone(each("ple_add", hc_dim, null, pleAdd)),
        };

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
        fn pleAdd(b: anytype, token: u32, idx: u32) void {
            b.reg("res_hc", token)[idx] = b.reg("res_hc", token)[idx] + b.reg("ple_gated", token)[idx] + b.reg("ple_conv_out", token)[idx];
        }

        /// Race-free sequential-over-tokens PLE causal dilated conv1d (`8192`
        /// parallel channel threads), writing only the final `min(live, ple_lags)`
        /// entries back to the shared `ple_conv` ring.
        fn pleConvSiluPrefill() desc.Phase {
            const impl = struct {
                fn items(_: u32) u32 {
                    return hc_dim;
                }
                fn run(_: anytype, b: anytype, ch: u32) void {
                    const pos0 = b.step().pos;
                    const live = b.step().rows;
                    const slot = targetSlot(b);
                    const ring = b.state("ple_conv") + (if (comptime paged) @as(u64, slot) * ple_slot_stride else 0) + @as(u64, ch) * ple_cells;
                    const weights = view(f16, b.tensor("ple_conv1d")) + @as(u64, ch) * dims.ple_conv_kernel;
                    var hist: [ple_lags]f32 = undefined;
                    inline for (0..ple_lags) |k| {
                        const lag: u32 = ple_lags - @as(u32, @intCast(k));
                        hist[k] = if (pos0 >= lag) ring[(pos0 - lag) % ple_cells] else 0.0;
                    }
                    var tok: u32 = 0;
                    while (tok < live) : (tok += 1) {
                        const cur_val = b.reg("ple_cn", tok)[ch];
                        var acc: f32 = 0;
                        inline for (0..dims.ple_conv_kernel - 1) |tap_idx| {
                            const lag: u32 = @intCast((dims.ple_conv_kernel - 1 - tap_idx) * dims.ple_ngram_size);
                            const past: f32 = if (lag <= tok) b.reg("ple_cn", tok - lag)[ch] else hist[ple_lags - (lag - tok)];
                            acc = @mulAdd(f32, past, @as(f32, weights[tap_idx]), acc);
                        }
                        acc = @mulAdd(f32, cur_val, @as(f32, weights[dims.ple_conv_kernel - 1]), acc);
                        b.reg("ple_conv_out", tok)[ch] = acc * mathx.sigmoid(acc);
                        if (tok + ple_lags >= live) {
                            ring[(pos0 + tok) % ple_cells] = cur_val;
                        }
                    }
                }
            };
            return .{
                .name = "ple_conv_prefill",
                .lanes = 128,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        // ---- Gated DeltaNet (`30` layers) ----------------------------------

        const deltanet_phases: []const desc.Phase = &.{
            prefillGemm("gdn_qkvz", "attn_qkv_gate", qkvz_rows, width, cur_op, "gdn_qkvz"),
            prefillGemm("gdn_ba", "ssm_beta_alpha", 2 * n_v_heads, width, cur_op, "gdn_ba"),
            gdnConvQkBaPrefill(),
            gdnConvRingSave(),
            gdnWyPrepPrefill(),
            gdnDeltaUpdateSqPrefill(),
            gdnOutNormQuantPrefill(),
            prefillSplitKQ8Gemm("linear_attn_out", "ssm_out", width, dims.ssm_d_inner, 2, gdn_op, "block_out_part"),
        };

        inline fn ssmPrevSlot(pos: u32) u64 {
            if (comptime ssm_slots == 1) return 0;
            return @as(u64, (pos + ssm_slots - 1) % ssm_slots) * ssm_elems;
        }

        inline fn ssmCurSlot(pos: u32) u64 {
            if (comptime ssm_slots == 1) return 0;
            return @as(u64, pos % ssm_slots) * ssm_elems;
        }

        fn deltaBetaGate(b: anytype, token: u32, head: u32) void {
            const beta_alpha = b.reg("gdn_ba", token);
            b.reg("gdn_beta", token)[head] = mathx.sigmoid(beta_alpha[head]);
            const alpha_biased = beta_alpha[n_v_heads + head] + b.tensor("ssm_dt_bias")[head];
            const softplus = if (alpha_biased > 20.0) alpha_biased else mathx.log(1.0 + mathx.exp(alpha_biased));
            b.reg("gdn_gate", token)[head] = softplus * b.tensor("ssm_a")[head];
        }

        /// Fully token-parallel DeltaNet causal conv1d + SiLU + Q/K L2 norm +
        /// beta/gate (`live * 64` warps, 4 warps/CTA): `conv1d` (`kernel = 4`)
        /// is non-recurrent and read-only on `ssm_conv`/`gdn_qkvz`, turning the
        /// sequential 256-step loop into one parallel `LDG.E.128`/`STG.E.128` wave.
        fn gdnConvQkBaPrefill() desc.Phase {
            const chunks = conv_ch / head_dim; // 64
            const per_cta: u32 = 4;
            comptime std.debug.assert(chunks == 64 and head_dim == 128 and conv_ch == 8192);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * chunks * quant.float.row_lanes;
                }
                fn run(_: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const warp_global = item_lane / quant.float.row_lanes;
                    const member = item_lane % quant.float.row_lanes;
                    const tok = warp_global / chunks;
                    const chunk = warp_global % chunks;
                    const ch_base = chunk * head_dim + member * 4;
                    const pos0 = b.step().pos;

                    const qkvz_cur = b.reg("gdn_qkvz", tok) + ch_base;
                    const q_space = comptime @typeInfo(@TypeOf(qkvz_cur)).pointer.attrs.@"addrspace" orelse .generic;
                    const R4 = *align(16) addrspace(q_space) const @Vector(4, f32);
                    const cur_vec = @as(R4, @ptrCast(@alignCast(qkvz_cur))).*;

                    var past: [conv_lags]@Vector(4, f32) = undefined;
                    inline for (0..conv_lags) |tap_idx| {
                        const lag: u32 = conv_lags - @as(u32, @intCast(tap_idx));
                        if (tok >= lag) {
                            const p_ptr = b.reg("gdn_qkvz", tok - lag) + ch_base;
                            past[tap_idx] = @as(R4, @ptrCast(@alignCast(p_ptr))).*;
                        } else if (pos0 + tok >= lag) {
                            const conv_slot = (pos0 + tok - lag) % conv_cells;
                            const slot_off: u64 = if (comptime paged) @as(u64, targetSlot(b)) * conv_slot_stride else 0;
                            var v: @Vector(4, f32) = undefined;
                            inline for (0..4) |lane| {
                                const ch = ch_base + @as(u32, @intCast(lane));
                                v[lane] = b.state("ssm_conv")[slot_off + @as(u64, ch) * conv_cells + conv_slot];
                            }
                            past[tap_idx] = v;
                        } else {
                            past[tap_idx] = @splat(0.0);
                        }
                    }

                    var silu: @Vector(4, f32) = undefined;
                    inline for (0..4) |lane| {
                        const ch = ch_base + @as(u32, @intCast(lane));
                        const w_ptr = b.tensor("ssm_conv1d") + @as(u64, ch) * dims.ssm_conv_kernel;
                        var acc: f32 = 0;
                        inline for (0..conv_lags) |tap_idx| {
                            acc = @mulAdd(f32, past[tap_idx][lane], w_ptr[tap_idx], acc);
                        }
                        acc = @mulAdd(f32, cur_vec[lane], w_ptr[conv_lags], acc);
                        silu[lane] = acc * mathx.fastSigmoid(acc);
                    }

                    if (chunk < 2 * n_k_heads) {
                        var sq: f32 = 0;
                        inline for (0..4) |lane| sq = @mulAdd(f32, silu[lane], silu[lane], sq);
                        const total = quant.group.warpSum(quant.float.row_lanes, sq);
                        const scale: @Vector(4, f32) = @splat(1.0 / @sqrt(total + dims.norm_eps));
                        const dst = if (chunk < n_k_heads)
                            b.reg("gdn_q", tok) + chunk * head_dim + member * 4
                        else
                            b.reg("gdn_k", tok) + (chunk - n_k_heads) * head_dim + member * 4;
                        const dst_space = comptime @typeInfo(@TypeOf(dst)).pointer.attrs.@"addrspace" orelse .generic;
                        @as(*align(16) addrspace(dst_space) @Vector(4, f32), @ptrCast(@alignCast(dst))).* = silu * scale;
                    } else {
                        const dst = b.reg("gdn_conv_silu", tok) + ch_base;
                        const dst_space = comptime @typeInfo(@TypeOf(dst)).pointer.attrs.@"addrspace" orelse .generic;
                        @as(*align(16) addrspace(dst_space) @Vector(4, f32), @ptrCast(@alignCast(dst))).* = silu;
                        if (member == 0) deltaBetaGate(b, tok, chunk - 2 * n_k_heads);
                    }
                }
            };
            return .{
                .name = "gdn_conv_prefill",
                .lanes = quant.float.row_lanes * per_cta,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        /// Writes only the final `min(live, conv_lags)` tokens back into the
        /// shared `ssm_conv` ring after `gdnConvQkBaPrefill` (race-free, ~2 us).
        fn gdnConvRingSave() desc.Phase {
            const impl = struct {
                fn items(_: u32) u32 {
                    return conv_ch;
                }
                fn run(_: anytype, b: anytype, ch: u32) void {
                    const pos0 = b.step().pos;
                    const live = b.step().rows;
                    const keep: u32 = @min(live, conv_lags);
                    const slot_off: u64 = if (comptime paged) @as(u64, targetSlot(b)) * conv_slot_stride else 0;
                    const ring = b.state("ssm_conv") + slot_off + @as(u64, ch) * conv_cells;
                    var k: u32 = 0;
                    while (k < keep) : (k += 1) {
                        const tok = live - keep + k;
                        ring[(pos0 + tok) % conv_cells] = b.reg("gdn_qkvz", tok)[ch];
                    }
                }
            };
            return .{
                .name = "gdn_conv_ring_save",
                .lanes = 128,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        /// Phase A of Chunk-Parallel WY Gated DeltaNet (`C = 32`, `32 * ceil(live/32)`
        /// CTAs = 100% chunk-parallel, zero `v_tile` duplication, `22.5 KiB` SMEM):
        /// computes `A = strict_tril(beta * exp(G_r - G_c) * K K^T)`, inverts
        /// `T = (I + A)^{-1}`, and computes `P = tril(exp(G_r - G_c) * Q K^T)` on
        /// `BF16` Tensor Cores, storing packed `bf16x2` `(T, P)` into `gdn_wy_tp`.
        fn gdnWyPrepPrefill() desc.Phase {
            const chunk_size: u32 = 32;
            const per_cta: u32 = 4; // 4 warps = 128 threads/CTA
            const k_off: usize = 0; // 32 x 64 u32 (bf16x2) = 8192 B
            const q_off: usize = 8192; // 32 x 64 u32 (bf16x2) = 8192 B
            const a_off: usize = 16384; // 32 x 32 f32 = 4096 B
            const t_off: usize = 20480; // 32 x 32 bf16 = 2048 B
            const meta_off: usize = 22528; // 2 x 32 f32 = 256 B
            const scratch_bytes: u32 = 22784; // 22.25 KiB (<= 24 KiB -> 2 CTAs/SM!)
            const log2_e: f32 = std.math.log2e;
            const impl = struct {
                fn items(rows: u32) u32 {
                    const n_chunks = (rows + chunk_size - 1) / chunk_size;
                    return n_v_heads * n_chunks * per_cta * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const live = b.step().rows;
                    const n_chunks = (live + chunk_size - 1) / chunk_size;
                    const cta = item_lane / (per_cta * quant.float.row_lanes);
                    const head = cta / n_chunks;
                    const chunk = cta % n_chunks;
                    const chunk_start = chunk * chunk_size;
                    const chunk_len: u32 = @min(chunk_size, live - chunk_start);
                    const qk_head = head % n_k_heads;

                    const warp = x.lane / quant.float.row_lanes;
                    const member = x.lane % quant.float.row_lanes;
                    const group_id = member >> 2;
                    const tid = member & 3;
                    const warp_r = warp >> 1;
                    const warp_c = warp & 1;
                    const r0 = warp_r * 16 + group_id;
                    const r1 = r0 + 8;

                    const smem_k_u32 = x.staged(u32, k_off);
                    const smem_q_u32 = x.staged(u32, q_off);
                    const smem_a = x.staged(f32, a_off);
                    const smem_t_bf16 = x.staged(u16, t_off);
                    const smem_t_u32 = x.staged(u32, t_off);
                    const smem_g = x.staged(f32, meta_off);
                    const smem_beta = smem_g + 32;

                    // Stage K and Q (`bf16x2`, 8 KiB each) + prefix sum G[0..31].
                    var idx: u32 = x.lane;
                    while (idx < 32 * 32) : (idx += 128) {
                        const t = idx >> 5;
                        const m = idx & 31;
                        if (t < chunk_len) {
                            const k_ptr = b.reg("gdn_k", chunk_start + t) + qk_head * head_dim + m * 4;
                            const q_ptr = b.reg("gdn_q", chunk_start + t) + qk_head * head_dim + m * 4;
                            const k_sp = comptime @typeInfo(@TypeOf(k_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                            const q_sp = comptime @typeInfo(@TypeOf(q_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                            const kv4 = @as(*align(16) addrspace(k_sp) const @Vector(4, f32), @ptrCast(@alignCast(k_ptr))).*;
                            const qv4 = @as(*align(16) addrspace(q_sp) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                            smem_k_u32[t * 64 + m * 2 + 0] = packBf16x2(kv4[0], kv4[1]);
                            smem_k_u32[t * 64 + m * 2 + 1] = packBf16x2(kv4[2], kv4[3]);
                            smem_q_u32[t * 64 + m * 2 + 0] = packBf16x2(qv4[0], qv4[1]);
                            smem_q_u32[t * 64 + m * 2 + 1] = packBf16x2(qv4[2], qv4[3]);
                        } else {
                            smem_k_u32[t * 64 + m * 2 + 0] = 0;
                            smem_k_u32[t * 64 + m * 2 + 1] = 0;
                            smem_q_u32[t * 64 + m * 2 + 0] = 0;
                            smem_q_u32[t * 64 + m * 2 + 1] = 0;
                        }
                    }
                    if (warp == 0) {
                        const g_val: f32 = if (member < chunk_len) b.reg("gdn_gate", chunk_start + member)[head] else 0.0;
                        const b_val: f32 = if (member < chunk_len) b.reg("gdn_beta", chunk_start + member)[head] else 0.0;
                        var g_cum = g_val;
                        inline for (.{ 1, 2, 4, 8, 16 }) |delta| {
                            const up_bits = asm volatile ("shfl.sync.up.b32 %[out], %[in], %[d], 0x0, 0xffffffff;"
                                : [out] "=r" (-> u32),
                                : [in] "r" (@as(u32, @bitCast(g_cum))),
                                  [d] "r" (@as(u32, delta)),
                            );
                            if (member >= delta) g_cum += @as(f32, @bitCast(up_bits));
                        }
                        smem_g[member] = g_cum;
                        smem_beta[member] = b_val;
                    }
                    asm volatile ("bar.sync 0;");

                    // Compute BOTH K K^T and Q K^T (`32 x 32` each) in one pass over `smem_k_u32`.
                    var kk_acc: [2][4]f32 = .{ @splat(0), @splat(0) };
                    var qk_acc: [2][4]f32 = .{ @splat(0), @splat(0) };
                    inline for (0..8) |ks| {
                        const kw: u32 = @intCast(ks * 8);
                        const ka0 = smem_k_u32[r0 * 64 + kw + tid];
                        const ka1 = smem_k_u32[r1 * 64 + kw + tid];
                        const ka2 = smem_k_u32[r0 * 64 + kw + tid + 4];
                        const ka3 = smem_k_u32[r1 * 64 + kw + tid + 4];
                        const qa0 = smem_q_u32[r0 * 64 + kw + tid];
                        const qa1 = smem_q_u32[r1 * 64 + kw + tid];
                        const qa2 = smem_q_u32[r0 * 64 + kw + tid + 4];
                        const qa3 = smem_q_u32[r1 * 64 + kw + tid + 4];
                        inline for (0..2) |nt| {
                            const cg = warp_c * 16 + @as(u32, @intCast(nt)) * 8 + group_id;
                            const b0 = smem_k_u32[cg * 64 + kw + tid];
                            const b1 = smem_k_u32[cg * 64 + kw + tid + 4];
                            const rkk = mmaBf16M16N8K16(ka0, ka1, ka2, ka3, b0, b1, kk_acc[nt][0], kk_acc[nt][1], kk_acc[nt][2], kk_acc[nt][3]);
                            kk_acc[nt] = .{ rkk.d0, rkk.d1, rkk.d2, rkk.d3 };
                            const rqk = mmaBf16M16N8K16(qa0, qa1, qa2, qa3, b0, b1, qk_acc[nt][0], qk_acc[nt][1], qk_acc[nt][2], qk_acc[nt][3]);
                            qk_acc[nt] = .{ rqk.d0, rqk.d1, rqk.d2, rqk.d3 };
                        }
                    }

                    // Write A into `smem_a` and P (`bf16x2`) directly to `gdn_wy_tp[tok][head*32 + 16..31]`.
                    const g_r0 = smem_g[r0];
                    const g_r1 = smem_g[r1];
                    const b_r0 = smem_beta[r0];
                    const b_r1 = smem_beta[r1];
                    const tp_head_off = head * 32;
                    inline for (0..2) |nt| {
                        const c0 = warp_c * 16 + @as(u32, @intCast(nt)) * 8 + tid * 2;
                        const c1 = c0 + 1;
                        const g_c0 = smem_g[c0];
                        const g_c1 = smem_g[c1];
                        const d00 = if (r0 >= c0) fastExp2((g_r0 - g_c0) * log2_e) else 0.0;
                        const d01 = if (r0 >= c1) fastExp2((g_r0 - g_c1) * log2_e) else 0.0;
                        const d10 = if (r1 >= c0) fastExp2((g_r1 - g_c0) * log2_e) else 0.0;
                        const d11 = if (r1 >= c1) fastExp2((g_r1 - g_c1) * log2_e) else 0.0;
                        smem_a[r0 * 32 + c0] = if (r0 > c0) b_r0 * d00 * kk_acc[nt][0] else 0.0;
                        smem_a[r0 * 32 + c1] = if (r0 > c1) b_r0 * d01 * kk_acc[nt][1] else 0.0;
                        smem_a[r1 * 32 + c0] = if (r1 > c0) b_r1 * d10 * kk_acc[nt][2] else 0.0;
                        smem_a[r1 * 32 + c1] = if (r1 > c1) b_r1 * d11 * kk_acc[nt][3] else 0.0;
                        if (r0 < chunk_len) {
                            b.regInts("gdn_wy_tp", chunk_start + r0)[tp_head_off + 16 + (c0 >> 1)] = packBf16x2(d00 * qk_acc[nt][0], d01 * qk_acc[nt][1]);
                        }
                        if (r1 < chunk_len) {
                            b.regInts("gdn_wy_tp", chunk_start + r1)[tp_head_off + 16 + (c0 >> 1)] = packBf16x2(d10 * qk_acc[nt][2], d11 * qk_acc[nt][3]);
                        }
                    }
                    asm volatile ("bar.sync 0;");

                    // Invert M = I + A -> T (`bf16`) in `smem_t_bf16`, then store `T` coalesced to `gdn_wy_tp`.
                    if (warp == 0) {
                        const j = member;
                        var i: u32 = 0;
                        while (i < 32) : (i += 1) {
                            if (i < j) {
                                smem_t_bf16[i * 32 + j] = 0;
                            } else if (i == j) {
                                smem_t_bf16[i * 32 + j] = 0x3f80;
                            } else {
                                var sum: f32 = 0.0;
                                var k_i: u32 = j;
                                while (k_i < i) : (k_i += 1) {
                                    const t_val: f32 = @bitCast(@as(u32, smem_t_bf16[k_i * 32 + j]) << 16);
                                    sum = @mulAdd(f32, smem_a[i * 32 + k_i], t_val, sum);
                                }
                                smem_t_bf16[i * 32 + j] = @truncate(packBf16x2(-sum, 0.0));
                            }
                        }
                    }
                    asm volatile ("bar.sync 0;");

                    idx = x.lane;
                    while (idx < chunk_len * 16) : (idx += 128) {
                        const t = idx >> 4;
                        const w = idx & 15;
                        b.regInts("gdn_wy_tp", chunk_start + t)[tp_head_off + w] = smem_t_u32[idx];
                    }
                }
            };
            return .{
                .name = "gdn_wy_prep",
                .lanes = quant.float.row_lanes * per_cta,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = scratch_bytes,
                .own_grid = true,
            };
        }

        /// Phase B of Chunk-Parallel WY Gated DeltaNet (`C = 32`, `8` CTAs/head =
        /// `256` CTAs, `16` v-rows/CTA, `22.5 KiB` SMEM = 2 CTAs/SM): consumes
        /// precomputed `(T, P)` from `gdn_wy_tp` (zero `K K^T`, zero `(I+A)^{-1}`,
        /// zero `Q K^T`) and runs ONLY the 28-MMA inter-chunk recurrence per chunk.
        fn gdnDeltaUpdateSqPrefill() desc.Phase {
            const chunk_size: u32 = 32;
            const v_tiles: u32 = head_dim / 16; // 8 CTAs per head (16 v-rows/CTA -> 256 CTAs)
            const per_cta: u32 = 4; // 4 warps = 128 threads/CTA
            const s_off: usize = 0; // 16 x 128 f32 = 8192 B (FP32 persistent state)
            const k_off: usize = 8192; // 32 x 64 u32 (bf16x2) = 8192 B
            const t_off: usize = 16384; // 32 x 16 u32 (`T`, 2 KiB) + `P` (2 KiB) = 4096 B
            const rhs_off: usize = 20480; // `RHS`/`Q_tile` (2 KiB) + `U_eff` (2 KiB) = 4096 B
            const meta_off: usize = 24576; // 3 x 32 f32 = 384 B (total 24,960 B? Keep <= 24,576 B!)
            _ = meta_off;
            // Pack `P` into `t_off + 2048` only when needed? No, `T` (2 KiB) is dead after Step 2 -> reuse `t_off` for `P`!
            const scratch_bytes: u32 = 23040; // 22.5 KiB (<= 24 KiB -> 2 CTAs/SM!)
            const ueff_off: usize = 18432; // 2048 B (`32 x 16` f32)
            const rhs_q_off: usize = 20480; // 2048 B (`RHS` 32x16 f32, then `Q_tile` 32x16 bf16x2)
            const meta_off2: usize = 22528; // 512 B
            const log2_e: f32 = std.math.log2e;
            comptime std.debug.assert(head_dim == 128 and v_tiles == 8);
            _ = rhs_off;
            const impl = struct {
                fn items(_: u32) u32 {
                    return n_v_heads * v_tiles * per_cta * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const cta = item_lane / (per_cta * quant.float.row_lanes);
                    const head = cta / v_tiles;
                    const v_tile = cta % v_tiles;
                    const v_base = v_tile * 16;
                    const qk_head = head % n_k_heads;
                    const warp = x.lane / quant.float.row_lanes;
                    const member = x.lane % quant.float.row_lanes;
                    const group_id = member >> 2;
                    const tid = member & 3;
                    const warp_r = warp >> 1;
                    const warp_c = warp & 1;
                    const r0 = warp_r * 16 + group_id;
                    const r1 = r0 + 8;
                    const cg_v = warp_c * 8 + group_id;
                    const cv0 = warp_c * 8 + tid * 2;
                    const cv1 = cv0 + 1;

                    const pos0 = b.step().pos;
                    const live = b.step().rows;
                    const state_base = b.state("ssm_state");
                    const state_space = comptime @typeInfo(@TypeOf(state_base)).pointer.attrs.@"addrspace" orelse .generic;
                    const S4 = *align(16) addrspace(state_space) @Vector(4, f32);
                    const S4Const = *align(16) addrspace(state_space) const @Vector(4, f32);

                    const smem_s = x.staged(f32, s_off);
                    const smem_s_v4 = x.staged(@Vector(4, f32), s_off);
                    const smem_k_u32 = x.staged(u32, k_off);
                    const smem_tp_u32 = x.staged(u32, t_off); // 2 KiB (`T`, then `P`, then `U_eff_tilde^T`)
                    const smem_ueff = x.staged(f32, ueff_off); // 2 KiB (`U_eff`)
                    const smem_rhs = x.staged(f32, rhs_q_off); // 2 KiB (`RHS`, then `Q_tile`)
                    const smem_qt_u32 = x.staged(u32, rhs_q_off); // 2 KiB (`Q_tile`)
                    const smem_beta = x.staged(f32, meta_off2);
                    const smem_exp_g = smem_beta + 32;
                    const smem_exp_g_end = smem_beta + 64;

                    // Step 0: load initial state S[v_base..v_base+15][0..127] ONCE into SMEM.
                    const direct_slot = (comptime paged) and ((b.step().flags & 2) != 0);
                    const prev_off = if (direct_slot) @as(u64, targetSlot(b)) * ssm_elems else ssmPrevSlot(pos0);
                    const s_tile_off = (@as(u64, head) * head_dim + v_base) * head_dim;
                    const s_src = state_base + prev_off + s_tile_off;
                    var idx: u32 = x.lane;
                    while (idx < 16 * 32) : (idx += 128) {
                        smem_s_v4[idx] = @as(S4Const, @ptrCast(@alignCast(s_src + @as(u64, idx) * 4))).*;
                    }
                    asm volatile ("bar.sync 0;");

                    const tp_head_off = head * 32;
                    const v_head_off = 2 * qk_width + head * head_dim + v_base;
                    const out_head_off = head * head_dim + v_base;

                    var chunk_start: u32 = 0;
                    while (chunk_start < live) : (chunk_start += chunk_size) {
                        const chunk_len: u32 = @min(chunk_size, live - chunk_start);

                        // Stage K (`bf16x2`, 8 KiB) + T (`bf16x2`, 2 KiB) + beta/exp_g/exp_g_end.
                        idx = x.lane;
                        while (idx < 32 * 32) : (idx += 128) {
                            const t = idx >> 5;
                            const m = idx & 31;
                            if (t < chunk_len) {
                                const k_ptr = b.reg("gdn_k", chunk_start + t) + qk_head * head_dim + m * 4;
                                const k_sp = comptime @typeInfo(@TypeOf(k_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                const v4 = @as(*align(16) addrspace(k_sp) const @Vector(4, f32), @ptrCast(@alignCast(k_ptr))).*;
                                smem_k_u32[t * 64 + m * 2 + 0] = packBf16x2(v4[0], v4[1]);
                                smem_k_u32[t * 64 + m * 2 + 1] = packBf16x2(v4[2], v4[3]);
                            } else {
                                smem_k_u32[t * 64 + m * 2 + 0] = 0;
                                smem_k_u32[t * 64 + m * 2 + 1] = 0;
                            }
                        }
                        idx = x.lane;
                        while (idx < 32 * 16) : (idx += 128) {
                            const t = idx >> 4;
                            const w = idx & 15;
                            smem_tp_u32[idx] = if (t < chunk_len) b.regInts("gdn_wy_tp", chunk_start + t)[tp_head_off + w] else 0;
                        }
                        if (warp == 0) {
                            const g_val: f32 = if (member < chunk_len) b.reg("gdn_gate", chunk_start + member)[head] else 0.0;
                            const b_val: f32 = if (member < chunk_len) b.reg("gdn_beta", chunk_start + member)[head] else 0.0;
                            var g_cum = g_val;
                            inline for (.{ 1, 2, 4, 8, 16 }) |delta| {
                                const up_bits = asm volatile ("shfl.sync.up.b32 %[out], %[in], %[d], 0x0, 0xffffffff;"
                                    : [out] "=r" (-> u32),
                                    : [in] "r" (@as(u32, @bitCast(g_cum))),
                                      [d] "r" (@as(u32, delta)),
                                );
                                if (member >= delta) g_cum += @as(f32, @bitCast(up_bits));
                            }
                            const g_end: f32 = @bitCast(shflIdx(@bitCast(g_cum), 31));
                            smem_beta[member] = b_val;
                            smem_exp_g[member] = fastExp2(g_cum * log2_e);
                            smem_exp_g_end[member] = fastExp2((g_end - g_cum) * log2_e);
                        }
                        asm volatile ("bar.sync 0;");

                        // Step 1: KS = K @ S^T (`32 x 16`, 8 BF16 MMAs/warp) -> RHS into `smem_rhs`.
                        var ks_d0: f32 = 0;
                        var ks_d1: f32 = 0;
                        var ks_d2: f32 = 0;
                        var ks_d3: f32 = 0;
                        inline for (0..8) |ks| {
                            const kw: u32 = @intCast(ks * 8);
                            const a0 = smem_k_u32[r0 * 64 + kw + tid];
                            const a1 = smem_k_u32[r1 * 64 + kw + tid];
                            const a2 = smem_k_u32[r0 * 64 + kw + tid + 4];
                            const a3 = smem_k_u32[r1 * 64 + kw + tid + 4];
                            const s_off0 = cg_v * 128 + kw * 2 + tid * 2;
                            const b0 = packBf16x2(smem_s[s_off0], smem_s[s_off0 + 1]);
                            const b1 = packBf16x2(smem_s[s_off0 + 8], smem_s[s_off0 + 9]);
                            const res = mmaBf16M16N8K16(a0, a1, a2, a3, b0, b1, ks_d0, ks_d1, ks_d2, ks_d3);
                            ks_d0 = res.d0;
                            ks_d1 = res.d1;
                            ks_d2 = res.d2;
                            ks_d3 = res.d3;
                        }
                        const b_r0 = smem_beta[r0];
                        const b_r1 = smem_beta[r1];
                        const eg_r0 = smem_exp_g[r0];
                        const eg_r1 = smem_exp_g[r1];
                        const v00: f32 = if (r0 < chunk_len) b.reg("gdn_conv_silu", chunk_start + r0)[v_head_off + cv0] else 0.0;
                        const v01: f32 = if (r0 < chunk_len) b.reg("gdn_conv_silu", chunk_start + r0)[v_head_off + cv1] else 0.0;
                        const v10: f32 = if (r1 < chunk_len) b.reg("gdn_conv_silu", chunk_start + r1)[v_head_off + cv0] else 0.0;
                        const v11: f32 = if (r1 < chunk_len) b.reg("gdn_conv_silu", chunk_start + r1)[v_head_off + cv1] else 0.0;
                        smem_rhs[r0 * 16 + cv0] = b_r0 * (v00 - eg_r0 * ks_d0);
                        smem_rhs[r0 * 16 + cv1] = b_r0 * (v01 - eg_r0 * ks_d1);
                        smem_rhs[r1 * 16 + cv0] = b_r1 * (v10 - eg_r1 * ks_d2);
                        smem_rhs[r1 * 16 + cv1] = b_r1 * (v11 - eg_r1 * ks_d3);
                        asm volatile ("bar.sync 0;");

                        // Step 2: U_eff = T @ RHS (`32 x 16`, 2 BF16 MMAs/warp) -> `smem_ueff`.
                        var u_d0: f32 = 0;
                        var u_d1: f32 = 0;
                        var u_d2: f32 = 0;
                        var u_d3: f32 = 0;
                        inline for (0..2) |k_s| {
                            const kw: u32 = @intCast(k_s * 8);
                            const a0 = smem_tp_u32[r0 * 16 + kw + tid];
                            const a1 = smem_tp_u32[r1 * 16 + kw + tid];
                            const a2 = smem_tp_u32[r0 * 16 + kw + tid + 4];
                            const a3 = smem_tp_u32[r1 * 16 + kw + tid + 4];
                            const kr0 = kw * 2 + tid * 2;
                            const kr1 = kr0 + 8;
                            const b0 = packBf16x2(smem_rhs[kr0 * 16 + cg_v], smem_rhs[(kr0 + 1) * 16 + cg_v]);
                            const b1 = packBf16x2(smem_rhs[kr1 * 16 + cg_v], smem_rhs[(kr1 + 1) * 16 + cg_v]);
                            const res = mmaBf16M16N8K16(a0, a1, a2, a3, b0, b1, u_d0, u_d1, u_d2, u_d3);
                            u_d0 = res.d0;
                            u_d1 = res.d1;
                            u_d2 = res.d2;
                            u_d3 = res.d3;
                        }
                        smem_ueff[r0 * 16 + cv0] = u_d0;
                        smem_ueff[r0 * 16 + cv1] = u_d1;
                        smem_ueff[r1 * 16 + cv0] = u_d2;
                        smem_ueff[r1 * 16 + cv1] = u_d3;
                        asm volatile ("bar.sync 0;");

                        // Step 3: Stage P into `smem_tp_u32` (T is dead!) and stream Q into `smem_qt_u32` for QS = Q @ S^T.
                        idx = x.lane;
                        while (idx < 32 * 16) : (idx += 128) {
                            const t = idx >> 4;
                            const w = idx & 15;
                            smem_tp_u32[idx] = if (t < chunk_len) b.regInts("gdn_wy_tp", chunk_start + t)[tp_head_off + 16 + w] else 0;
                        }
                        var qs_d0: f32 = 0;
                        var qs_d1: f32 = 0;
                        var qs_d2: f32 = 0;
                        var qs_d3: f32 = 0;
                        var kd_step: u32 = 0;
                        while (kd_step < 4) : (kd_step += 1) {
                            const kd = kd_step * 32;
                            idx = x.lane;
                            while (idx < 32 * 8) : (idx += 128) {
                                const t = idx >> 3;
                                const m = idx & 7;
                                if (t < chunk_len) {
                                    const q_ptr = b.reg("gdn_q", chunk_start + t) + qk_head * head_dim + kd + m * 4;
                                    const q_sp = comptime @typeInfo(@TypeOf(q_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                    const v4 = @as(*align(16) addrspace(q_sp) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                                    smem_qt_u32[t * 16 + m * 2 + 0] = packBf16x2(v4[0], v4[1]);
                                    smem_qt_u32[t * 16 + m * 2 + 1] = packBf16x2(v4[2], v4[3]);
                                } else {
                                    smem_qt_u32[t * 16 + m * 2 + 0] = 0;
                                    smem_qt_u32[t * 16 + m * 2 + 1] = 0;
                                }
                            }
                            asm volatile ("bar.sync 0;");
                            inline for (0..2) |k_s| {
                                const kw: u32 = @intCast(k_s * 8);
                                const a0 = smem_qt_u32[r0 * 16 + kw + tid];
                                const a1 = smem_qt_u32[r1 * 16 + kw + tid];
                                const a2 = smem_qt_u32[r0 * 16 + kw + tid + 4];
                                const a3 = smem_qt_u32[r1 * 16 + kw + tid + 4];
                                const s_off0 = cg_v * 128 + kd + kw * 2 + tid * 2;
                                const bs0 = packBf16x2(smem_s[s_off0], smem_s[s_off0 + 1]);
                                const bs1 = packBf16x2(smem_s[s_off0 + 8], smem_s[s_off0 + 9]);
                                const rs = mmaBf16M16N8K16(a0, a1, a2, a3, bs0, bs1, qs_d0, qs_d1, qs_d2, qs_d3);
                                qs_d0 = rs.d0;
                                qs_d1 = rs.d1;
                                qs_d2 = rs.d2;
                                qs_d3 = rs.d3;
                            }
                            asm volatile ("bar.sync 0;");
                        }

                        // Step 4: O = gdn_scale * (exp_g * QS + P @ U_eff) (`2` BF16 MMAs/warp) -> `gdn_attn_out`.
                        qs_d0 *= eg_r0;
                        qs_d1 *= eg_r0;
                        qs_d2 *= eg_r1;
                        qs_d3 *= eg_r1;
                        inline for (0..2) |k_s| {
                            const kw: u32 = @intCast(k_s * 8);
                            const a0 = smem_tp_u32[r0 * 16 + kw + tid];
                            const a1 = smem_tp_u32[r1 * 16 + kw + tid];
                            const a2 = smem_tp_u32[r0 * 16 + kw + tid + 4];
                            const a3 = smem_tp_u32[r1 * 16 + kw + tid + 4];
                            const kr0 = kw * 2 + tid * 2;
                            const kr1 = kr0 + 8;
                            const b0 = packBf16x2(smem_ueff[kr0 * 16 + cg_v], smem_ueff[(kr0 + 1) * 16 + cg_v]);
                            const b1 = packBf16x2(smem_ueff[kr1 * 16 + cg_v], smem_ueff[(kr1 + 1) * 16 + cg_v]);
                            const res = mmaBf16M16N8K16(a0, a1, a2, a3, b0, b1, qs_d0, qs_d1, qs_d2, qs_d3);
                            qs_d0 = res.d0;
                            qs_d1 = res.d1;
                            qs_d2 = res.d2;
                            qs_d3 = res.d3;
                        }
                        if (r0 < chunk_len) {
                            b.reg("gdn_attn_out", chunk_start + r0)[out_head_off + cv0] = qs_d0 * gdn_scale;
                            b.reg("gdn_attn_out", chunk_start + r0)[out_head_off + cv1] = qs_d1 * gdn_scale;
                        }
                        if (r1 < chunk_len) {
                            b.reg("gdn_attn_out", chunk_start + r1)[out_head_off + cv0] = qs_d2 * gdn_scale;
                            b.reg("gdn_attn_out", chunk_start + r1)[out_head_off + cv1] = qs_d3 * gdn_scale;
                        }

                        // Step 5: S <- exp(G[31]) * S + U_eff_tilde^T @ K (`8` BF16 MMAs/warp).
                        asm volatile ("bar.sync 0;");
                        idx = x.lane;
                        while (idx < 16 * 16) : (idx += 128) {
                            const v_r = idx >> 4;
                            const t_p = (idx & 15) * 2;
                            const ue0 = smem_ueff[t_p * 16 + v_r] * smem_exp_g_end[t_p];
                            const ue1 = smem_ueff[(t_p + 1) * 16 + v_r] * smem_exp_g_end[t_p + 1];
                            smem_tp_u32[v_r * 16 + (idx & 15)] = packBf16x2(ue0, ue1);
                        }
                        asm volatile ("bar.sync 0;");

                        const exp_g_total = smem_exp_g[31];
                        const vr0 = group_id;
                        const vr1 = group_id + 8;
                        const k_bf16 = x.staged(u16, k_off);
                        inline for (0..4) |nt_s| {
                            const c_base = warp * 32 + @as(u32, @intCast(nt_s)) * 8;
                            const c0 = c_base + tid * 2;
                            const c1 = c0 + 1;
                            var d0 = smem_s[vr0 * 128 + c0] * exp_g_total;
                            var d1 = smem_s[vr0 * 128 + c1] * exp_g_total;
                            var d2 = smem_s[vr1 * 128 + c0] * exp_g_total;
                            var d3 = smem_s[vr1 * 128 + c1] * exp_g_total;
                            const cg = c_base + group_id;
                            inline for (0..2) |k_s| {
                                const kw: u32 = @intCast(k_s * 8);
                                const a0 = smem_tp_u32[vr0 * 16 + kw + tid];
                                const a1 = smem_tp_u32[vr1 * 16 + kw + tid];
                                const a2 = smem_tp_u32[vr0 * 16 + kw + tid + 4];
                                const a3 = smem_tp_u32[vr1 * 16 + kw + tid + 4];
                                const kt0 = kw * 2 + tid * 2;
                                const kt1 = kt0 + 8;
                                const b0: u32 = @as(u32, k_bf16[kt0 * 128 + cg]) | (@as(u32, k_bf16[(kt0 + 1) * 128 + cg]) << 16);
                                const b1: u32 = @as(u32, k_bf16[kt1 * 128 + cg]) | (@as(u32, k_bf16[(kt1 + 1) * 128 + cg]) << 16);
                                const res = mmaBf16M16N8K16(a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                                d0 = res.d0;
                                d1 = res.d1;
                                d2 = res.d2;
                                d3 = res.d3;
                            }
                            smem_s[vr0 * 128 + c0] = d0;
                            smem_s[vr0 * 128 + c1] = d1;
                            smem_s[vr1 * 128 + c0] = d2;
                            smem_s[vr1 * 128 + c1] = d3;
                        }
                        if (chunk_start + chunk_size < live) asm volatile ("bar.sync 0;");
                    }

                    // Write final state snapshot S ONCE back to `ssm_state`.
                    asm volatile ("bar.sync 0;");
                    const cur_off = if (direct_slot) @as(u64, targetSlot(b)) * ssm_elems else ssmCurSlot(pos0 + live - 1);
                    const s_dst = state_base + cur_off + s_tile_off;
                    idx = x.lane;
                    while (idx < 16 * 32) : (idx += 128) {
                        @as(S4, @ptrCast(@alignCast(s_dst + @as(u64, idx) * 4))).* = smem_s_v4[idx];
                    }
                }
            };
            return .{
                .name = "gdn_delta_prefill",
                .lanes = quant.float.row_lanes * per_cta,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = scratch_bytes,
                .own_grid = true,
            };
        }

        /// Batched gated RMSNorm + Q8_0 quantize of `gdn_attn_out` (`live * 32` warps).
        fn gdnOutNormQuantPrefill() desc.Phase {
            const per_cta: u32 = 4;
            const subs_per_head = head_dim / quant.act.sub_elems;
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * n_v_heads * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const warp_global = item_lane / quant.float.row_lanes;
                    const token = warp_global / n_v_heads;
                    const head = warp_global % n_v_heads;
                    const warp_local = x.lane / quant.float.row_lanes;
                    const member = x.lane % quant.float.row_lanes;

                    const head_base = head * head_dim;
                    const vals = quant.float.quad(b.reg("gdn_attn_out", token), head_base + member * 4);
                    const sq_part = quant.float.dotQuad(f32, vals, vals);
                    const total = quant.group.warpSum(quant.float.row_lanes, sq_part);
                    const scale = rmsScale(total, head_dim, dims.norm_eps);

                    const norm_w = quant.float.quad(b.tensor("ssm_norm"), member * 4);
                    const z_vec = quant.float.quad(b.reg("gdn_qkvz", token), conv_ch + head_base + member * 4);
                    var gated: @Vector(4, f32) = undefined;
                    inline for (0..4) |k| {
                        gated[k] = (vals[k] * scale * norm_w[k]) * mathx.fastSigmoid(z_vec[k]);
                    }
                    const warp_smem = x.staged(f32, 0) + warp_local * head_dim;
                    @as(*align(16) addrspace(.shared) @Vector(4, f32), @ptrCast(@alignCast(warp_smem + member * 4))).* = gated;
                    asm volatile ("bar.warp.sync 0xffffffff;");

                    if (comptime quant.act.bits == 8) {
                        if (member < subs_per_head / 2) {
                            const sub = head * subs_per_head + member * 2;
                            quantizeSub32(
                                warp_smem + member * 32,
                                b.regInts(gdn_op.words, token) + sub * quant.act.words,
                                b.reg(gdn_op.scales, token) + sub,
                                b.regAs(i32, gdn_op.sums, token) + sub,
                            );
                        }
                    } else if (member < subs_per_head) {
                        const sub = head * subs_per_head + member;
                        quant.act.quantizeSub(
                            quant.rows.act_order,
                            warp_smem + member * quant.act.sub_elems,
                            b.regInts(gdn_op.words, token) + sub * quant.act.words,
                            &b.reg(gdn_op.scales, token)[sub],
                            &b.regAs(i32, gdn_op.sums, token)[sub],
                        );
                    }
                }
            };
            return .{
                .name = "gdn_out_norm_quant",
                .lanes = quant.float.row_lanes * per_cta,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = per_cta * head_dim * 4,
                .own_grid = true,
            };
        }

        // ---- QSA (`10` layers) ---------------------------------------------

        const qsa_idx_wave_phases: []const desc.Phase = blk: {
            const n_waves: usize = (cfg.max_rows + idx_score_tile_rows - 1) / idx_score_tile_rows;
            var arr: [n_waves * 2]desc.Phase = undefined;
            for (0..n_waves) |w| {
                const base_tok: u32 = @intCast(w * idx_score_tile_rows);
                const slice_rows: u32 = @min(idx_score_tile_rows, cfg.max_rows - base_tok);
                arr[w * 2 + 0] = qsaIdxScorePrefillSlice(base_tok, slice_rows);
                arr[w * 2 + 1] = family.layer.Ops(cfg).qsaIdxSelectRadixSlice(dims, base_tok, slice_rows);
            }
            const final = arr;
            break :blk &final;
        };

        const qsa_stage_phases: []const desc.Phase = if (kv_host_stage) &.{
            qsaStageReset(),
            qsaStageCollect(),
            qsaStageCopy(),
        } else &.{};

        const qsa_phases: []const desc.Phase = &[_]desc.Phase{
            prefillFloatGemm("indexer_k_raw", "indexer_k_proj", idx_dim, width, "cur", 0, "qsa_idx_k_raw"),
            qsaIdxKStoreParallel(),
            qsaIdxKRawSave(),
            prefillFloatGemm("qsa_idx_q_raw", "indexer_q_proj", idx_heads * idx_dim, width, "cur", 0, "qsa_idx_q_raw"),
            qsaIdxQNormRope(),
        } ++ qsa_idx_wave_phases ++ &[_]desc.Phase{
            prefillGemm("qsa_q", "attn_q", qsa_q_full_rows, width, cur_op, "qsa_q_full"),
            prefillGemm("qsa_k", "attn_k", qsa_kv_width, width, cur_op, "qsa_k_raw"),
            prefillGemm("qsa_v", "attn_v", qsa_kv_width, width, cur_op, "qsa_v"),
            qsaQkNormRopeKv(),
            qsaFlashDenseTc(),
        } ++ qsa_stage_phases ++ &[_]desc.Phase{
            qsaFlashSplit(),
            qsaFlashReduce(),
            prefillSplitKQ8Gemm("attn_output", "attn_output", width, qsa_q_width, 2, qsa_op, "block_out_part"),
        };

        inline fn qsaKeys(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return kv_ops.keys(KvElem, b, pos);
        }
        inline fn qsaValues(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return kv_ops.values(KvElem, b, pos);
        }
        inline fn qsaKeyHeadQ8(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return kv_ops.keyHeadQ8(b, pos, kv_head);
        }
        inline fn qsaValHeadQ8(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return kv_ops.valHeadQ8(b, pos, kv_head);
        }
        inline fn qsaKeyHeadQ4(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return kv_ops.keyHeadQ4(b, pos, kv_head);
        }
        inline fn qsaValHeadQ4(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return kv_ops.valHeadQ4(b, pos, kv_head);
        }
        inline fn qsaSinkKeys(b: anytype, slot: u32, pos: u32) @TypeOf(b.stateAs(KvElem, "kv_sink")) {
            return kv_ops.sinkKeys(KvElem, b, slot, pos);
        }
        inline fn qsaSinkValues(b: anytype, slot: u32, pos: u32) @TypeOf(b.stateAs(KvElem, "kv_sink")) {
            return kv_ops.sinkValues(KvElem, b, slot, pos);
        }
        inline fn loadKvF16OrSeal4(b: anytype, cell: u32, kv_head: u32, is_v: u32, t_lane: u32, comptime use_stage: bool) @Vector(8, KvElem) {
            if (comptime kv_q4) {
                const is_sink = if (comptime paged) (cell & 0x8000_0000) != 0 else cell < sealkv.sink_tokens;
                if (is_sink) {
                    const sink_pos = if (comptime paged) (cell & 0x7FFF_FFFF) else cell;
                    const base = if (is_v == 0) qsaSinkKeys(b, targetSlot(b), sink_pos) else qsaSinkValues(b, targetSlot(b), sink_pos);
                    const ptr = base + kv_head * qsa_head_dim + t_lane * 8;
                    const kv_space = comptime @typeInfo(@TypeOf(ptr)).pointer.attrs.@"addrspace" orelse .generic;
                    return @as(*align(16) addrspace(kv_space) const @Vector(8, KvElem), @ptrCast(@alignCast(ptr))).*;
                }
                if (comptime use_stage) {
                    const s = b.regInts("qsa_stage_map", 0)[cell >> 2];
                    if (s < kv_stage_max_pools) {
                        const st_base = b.reg("qsa_kv_stage", 0);
                        const st_space = comptime @typeInfo(@TypeOf(st_base)).pointer.attrs.@"addrspace" orelse .generic;
                        const st_bytes: [*]addrspace(st_space) const u8 = @ptrCast(@alignCast(st_base));
                        const pos_off = (@as(u64, s) * kpool + (cell & (kpool - 1))) * kv_stage_pos_bytes;
                        const head_off = @as(u64, if (is_v == 0) kv_head else (qsa_n_kv + kv_head)) * sealkv.head_bytes;
                        const head = st_bytes + pos_off + head_off;
                        const words: [*]align(4) addrspace(st_space) const u32 = @ptrCast(@alignCast(head));
                        const params: [*]align(4) addrspace(st_space) const u32 = @ptrCast(@alignCast(head + sealkv.params_offset));
                        const word = words[t_lane];
                        const p = sealkv.unpackParams(params[t_lane >> 2]);
                        return sealkv.unpack8ToF16(word, p.scale, p.min);
                    }
                }
                const head = if (is_v == 0) qsaKeyHeadQ4(b, cell, kv_head) else qsaValHeadQ4(b, cell, kv_head);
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
        inline fn q8HeadScalesPtr(head_ptr: anytype) [*]align(16) addrspace(@typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic) f16 {
            return @ptrCast(@alignCast(head_ptr + qsa_head_dim));
        }
        inline fn q8HeadScalesConst(head_ptr: anytype) [*]align(16) addrspace(@typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic) const f16 {
            return @ptrCast(@alignCast(head_ptr + qsa_head_dim));
        }

        /// Token-parallel indexer pool formation (`live` warps): every completed
        /// `kpool`-token boundary computes its pooled key RMSNorm + RoPE + int8
        /// quantisation in parallel without mutating `idx_raw_ring`.
        fn qsaIdxKStoreParallel() desc.Phase {
            const per_cta: u32 = 4;
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * quant.float.row_lanes;
                }
                fn run(_: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const token = item_lane / quant.float.row_lanes;
                    const member = item_lane % quant.float.row_lanes;
                    const pos0 = b.step().pos;
                    const pos = pos0 + token;
                    if ((pos + 1) % kpool != 0) return;

                    const buf = b.state("idx_k");
                    const slot = targetSlot(b);
                    const raw_base = buf + (if (comptime paged) @as(u64, slot) * idx_raw_slot_stride else 0);
                    const norm_w = b.tensor("indexer_k_norm");
                    const inv_pool: f32 = 1.0 / @as(f32, @floatFromInt(kpool));
                    const blk_idx = pos / kpool;
                    const blk_start = blk_idx * kpool;
                    const phys_blk = physPool(b, slot, blk_idx);

                    var avgs: [4]f32 = undefined;
                    var sum_sq: f32 = 0;
                    inline for (0..4) |grp| {
                        const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                        var avg: f32 = 0;
                        inline for (0..kpool - 1) |off| {
                            const lag: u32 = (kpool - 1) - @as(u32, @intCast(off));
                            if (token >= lag) {
                                avg += b.reg("qsa_idx_k_raw", token - lag)[dim];
                            } else {
                                avg += raw_base[@as(u64, (blk_start + @as(u32, @intCast(off))) & idx_raw_mask) * idx_dim + dim];
                            }
                        }
                        avg = (avg + b.reg("qsa_idx_k_raw", token)[dim]) * inv_pool;
                        avgs[grp] = avg;
                        sum_sq = @mulAdd(f32, avg, avg, sum_sq);
                    }
                    const total = quant.group.warpSum(quant.float.row_lanes, sum_sq);
                    const scale = rmsScale(total, idx_dim, dims.norm_eps);
                    const sec: u32 = if (member % 3 == 1 and member < 33) 1 else if (member % 3 == 2 and member < 30) 2 else 0;
                    const rope_pos: u32 = if ((b.step().flags & 8) != 0) blk_rp: {
                        if (token >= kpool - 1) {
                            break :blk_rp b.regInts("mrope_pos", token - (kpool - 1))[sec];
                        }
                        break :blk_rp b.regInts("mrope_prev_pos", 0)[(blk_start & (kpool - 1)) * 3 + sec];
                    } else blk_start;
                    const pos_f: f32 = @floatFromInt(rope_pos);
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
            };
            return .{
                .name = "qsa_idx_k_store",
                .lanes = quant.float.row_lanes * per_cta,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        /// Writes only the final `min(live, idx_raw_ring)` raw indexer keys into
        /// `idx_raw_ring` after `qsaIdxKStoreParallel` (~1 us, race-free).
        fn qsaIdxKRawSave() desc.Phase {
            const impl = struct {
                fn items(_: u32) u32 {
                    return idx_dim;
                }
                fn run(_: anytype, b: anytype, dim: u32) void {
                    const pos0 = b.step().pos;
                    const live = b.step().rows;
                    const keep: u32 = @min(live, kpool);
                    const slot = targetSlot(b);
                    const buf = b.state("idx_k") + (if (comptime paged) @as(u64, slot) * idx_raw_slot_stride else 0);
                    var k: u32 = 0;
                    while (k < keep) : (k += 1) {
                        const tok = live - keep + k;
                        const pos = pos0 + tok;
                        buf[@as(u64, pos & idx_raw_mask) * idx_dim + dim] = b.reg("qsa_idx_k_raw", tok)[dim];
                    }
                }
            };
            return .{
                .name = "qsa_idx_k_raw_save",
                .lanes = idx_dim,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        fn noStore(_: anytype, _: u32, _: u32, _: f32) void {
            // Reduction total is consumed directly by the `after` callback in registers.
        }

        fn qsaIdxQNormRope() desc.Phase {
            const impl = struct {
                fn part(b: anytype, token: u32, head: u32, member: u32) f32 {
                    return squaresPart(b.reg("qsa_idx_q_raw", token) + head * idx_dim, idx_dim, member);
                }
                fn after(b: anytype, token: u32, head: u32, member: u32, total: f32) void {
                    const src = b.reg("qsa_idx_q_raw", token) + head * idx_dim;
                    const dst = b.reg("qsa_idx_q", token) + head * idx_dim;
                    const scale = rmsScale(total, idx_dim, dims.norm_eps);
                    const norm_w = b.tensor("indexer_q_norm");
                    const sec: u32 = if (member % 3 == 1 and member < 33) 1 else if (member % 3 == 2 and member < 30) 2 else 0;
                    const rope_pos: u32 = if ((b.step().flags & 8) != 0) b.regInts("mrope_pos", token)[sec] else b.step().pos + token;
                    const pos_f: f32 = @floatFromInt(rope_pos);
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
            var phase = prim.alone(prim.byWarpThen("qsa_idx_q_norm_rope", idx_heads, null, impl.part, noStore, impl.after));
            phase.lanes = quant.float.row_lanes;
            return phase;
        }

        /// Fixed 164-CTA shared-`idx_k` indexer scorer for token slice
        /// `[base_tok, base_tok + slice_rows)`:
        /// - When `idx_i8` (`kv_q8_0` / `kv_q4_1`), quantizes all `<= 64` tokens × `4` heads
        ///   of `qsa_idx_q` into bank-conflict-free XOR-swizzled `i8` SMEM (`33 KiB`), scans
        ///   `idx_k` **once** per slice (4x less HBM traffic) in 8-pool warp blocks using
        ///   `sm_86` INT8 Tensor Cores (`IMMA.16832`), reduces the 4 heads with 2 `shfl.bfly`,
        ///   and writes coalesced scores into `qsa_idx_scores`.
        /// - When `!idx_i8` (F16 KV), keeps the exact FP32 warp-dot path untouched.
        fn qsaIdxScorePrefillSlice(comptime base_tok: u32, comptime slice_rows: u32) desc.Phase {
            const tile_t: u32 = 16;
            const n_ctas: u32 = 164;
            const warps_per_cta: u32 = 8;
            const total_warps: u32 = n_ctas * warps_per_cta;
            const q_quads_per_tok: u32 = idx_heads * (idx_dim / 4); // 128 vec4s
            const padded_rows: u32 = ((slice_rows + 3) / 4) * 4;
            const q_smem_bytes: u32 = padded_rows * idx_heads * idx_dim; // 32 KiB for 64 rows
            const s_smem_bytes: u32 = padded_rows * idx_heads * @sizeOf(f32); // 1 KiB for 64 rows
            const scratch_bytes: u32 = if (comptime idx_i8)
                (q_smem_bytes + s_smem_bytes)
            else
                (tile_t * idx_heads * idx_dim * @sizeOf(f32));
            const impl = struct {
                fn items(rows: u32) u32 {
                    return if (rows > base_tok) total_warps * quant.float.row_lanes else 0;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const pos0 = b.step().pos;
                    const live = b.step().rows;
                    if (base_tok >= live) return;
                    const end_tok: u32 = @as(u32, @min(live, base_tok + slice_rows));
                    const max_n_pools = (pos0 + end_tok) / kpool;
                    if (max_n_pools <= max_top_pools) return;

                    const warp_global = item_lane / quant.float.row_lanes;
                    const member = item_lane % quant.float.row_lanes;
                    const buf = b.state("idx_k");

                    if (comptime idx_i8) {
                        comptime std.debug.assert(idx_heads == 4 and idx_dim == 128);
                        const slice_len: u32 = end_tok - base_tok;
                        const n_tg: u32 = (slice_len + 3) / 4;
                        const total_q_rows: u32 = slice_len * idx_heads;
                        const padded_q_rows: u32 = n_tg * 16;
                        const warp_in_cta: u32 = x.lane / quant.float.row_lanes;
                        const smem_q = x.staged(u32, 0);
                        const smem_s = x.staged(f32, q_smem_bytes);

                        // Stage 1: quantize `slice_len * 4` rows of `qsa_idx_q` into XOR-swizzled
                        // bank-conflict-free `i8` SMEM (`32 KiB`) + per-(tok,head) scale (`1 KiB`).
                        var q_row: u32 = warp_in_cta;
                        while (q_row < total_q_rows) : (q_row += warps_per_cta) {
                            const tok = base_tok + (q_row >> 2);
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
                        asm volatile ("bar.sync 0;");

                        // Stage 2: scan `idx_k` ONCE per slice in 8-pool warp tiles via `IMMA.16832`.
                        const slot = targetSlot(b);
                        const group_id: u32 = member >> 2; // 0..7
                        const tid: u32 = member & 3; // 0..3
                        const swiz_gid: u32 = group_id * 4;
                        const k_base_ptr = b.stateAs(i8, "idx_k") + idx_pool_q_offset_bytes;
                        const k_space = comptime @typeInfo(@TypeOf(k_base_ptr)).pointer.attrs.@"addrspace" orelse .generic;

                        var pool_base: u32 = warp_global * 8;
                        while (pool_base < max_n_pools) : (pool_base += total_warps * 8) {
                            const my_pool = pool_base + group_id;
                            var b0: [4]u32 = @splat(0);
                            var b1: [4]u32 = @splat(0);
                            var my_ps: f32 = 0.0;
                            if (my_pool < max_n_pools) {
                                const p_pool = physPool(b, slot, my_pool);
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
                                const t_last: u32 = @as(u32, @min(slice_len - 1, tg * 4 + 3));
                                const max_np_tg: u32 = (pos0 + base_tok + t_last + 1) / kpool;
                                if (max_np_tg <= max_top_pools or pool_base >= max_np_tg) continue;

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

                                // Sum 4 heads (`group_id & 3 in 0..3`) with 2 butterfly shuffles.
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
                                    if (t_lo < slice_len) {
                                        const np = (pos0 + base_tok + t_lo + 1) / kpool;
                                        if (np > max_top_pools) {
                                            const dst = b.reg("qsa_idx_scores", t_lo);
                                            if (col0 < np) dst[col0] = s0 * idx_scale;
                                            if (col1 < np) dst[col1] = s1 * idx_scale;
                                        }
                                    }
                                    if (t_hi < slice_len) {
                                        const np = (pos0 + base_tok + t_hi + 1) / kpool;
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

                    const smem_v4 = x.staged(@Vector(4, f32), 0);

                    var tile_start: u32 = base_tok;
                    while (tile_start < end_tok) : (tile_start += tile_t) {
                        const tile_len: u32 = @min(tile_t, end_tok - tile_start);
                        const total_q = tile_len * q_quads_per_tok;
                        var q_idx = x.lane;
                        while (q_idx < total_q) : (q_idx += x.lanes) {
                            const t_load = q_idx / q_quads_per_tok;
                            const q_col = q_idx % q_quads_per_tok;
                            const src = b.reg("qsa_idx_q", tile_start + t_load) + q_col * 4;
                            const s_space = comptime @typeInfo(@TypeOf(src)).pointer.attrs.@"addrspace" orelse .generic;
                            smem_v4[q_idx] = @as(*align(16) addrspace(s_space) const @Vector(4, f32), @ptrCast(@alignCast(src))).*;
                        }
                        asm volatile ("bar.sync 0;");

                        const slot = targetSlot(b);
                        var pool_idx = warp_global;
                        while (pool_idx < max_n_pools) : (pool_idx += total_warps) {
                            const p_pool = physPool(b, slot, pool_idx);
                            const key_ptr = buf + idx_pool_offset_f32 + @as(u64, p_pool) * idx_dim + member * 4;
                            const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                            const key_vec = @as(*align(16) addrspace(key_space) const @Vector(4, f32), @ptrCast(@alignCast(key_ptr))).*;

                            var t: u32 = 0;
                            while (t < tile_len) : (t += 1) {
                                const tok = tile_start + t;
                                const n_pools = (pos0 + tok + 1) / kpool;
                                if (n_pools <= max_top_pools or pool_idx >= n_pools) continue;
                                var total: f32 = 0;
                                inline for (0..idx_heads) |head| {
                                    const q_vec = smem_v4[t * q_quads_per_tok + head * (idx_dim / 4) + member];
                                    var acc: f32 = 0;
                                    inline for (0..4) |lane| acc = @mulAdd(f32, q_vec[lane], key_vec[lane], acc);
                                    const h_total = quant.group.warpSum(quant.float.row_lanes, acc);
                                    if (h_total > 0.0) total += h_total;
                                }
                                if (member == 0) b.reg("qsa_idx_scores", tok - base_tok)[pool_idx] = total * idx_scale;
                            }
                        }
                        if (tile_start + tile_t < end_tok) asm volatile ("bar.sync 0;");
                    }
                }
            };
            const phase_name = if (base_tok == 0 and slice_rows >= cfg.max_rows)
                "qsa_idx_score"
            else
                std.fmt.comptimePrint("qsa_idx_score_{d}", .{base_tok});
            return .{
                .name = phase_name,
                .lanes = warps_per_cta * quant.float.row_lanes,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = scratch_bytes,
                .own_grid = true,
            };
        }

        /// Resets `qsa_stage_map[0..max_pools]` and `qsa_stage_list[0]` (~1.1 us in HBM)
        /// before deduplicated host->VRAM KV staging (`kv_host=true`, `#65`).
        fn qsaStageReset() desc.Phase {
            const n_ctas: u32 = 164;
            const lanes: u32 = 256;
            const total_threads: u32 = n_ctas * lanes;
            const impl = struct {
                fn items(_: u32) u32 {
                    return total_threads;
                }
                fn run(_: anytype, b: anytype, tid: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    if (useQsaDenseTc(b.step().pos, b.step().rows)) return;
                    if (tid == 0) b.regInts("qsa_stage_list", 0)[0] = 0;
                    const map = b.regInts("qsa_stage_map", 0);
                    var i = tid;
                    while (i < max_pools) : (i += total_threads) {
                        map[i] = 0xFFFF_FFFF;
                    }
                }
            };
            return .{
                .name = "qsa_stage_reset",
                .lanes = lanes,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        /// Deduplicates the union of physical 4-token pools referenced across
        /// `qsa_sel_cells[0..live]` into `qsa_stage_map` and `qsa_stage_list` (`#65`).
        fn qsaStageCollect() desc.Phase {
            const n_ctas: u32 = 164;
            const lanes: u32 = 256;
            const total_threads: u32 = n_ctas * lanes;
            const max_sel: u32 = dims.indexer_top_k + kpool - 1;
            const impl = struct {
                fn items(_: u32) u32 {
                    return total_threads;
                }
                fn run(_: anytype, b: anytype, tid: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const live = b.step().rows;
                    if (useQsaDenseTc(b.step().pos, live)) return;
                    const stage_map = b.regInts("qsa_stage_map", 0);
                    const stage_list = b.regInts("qsa_stage_list", 0);
                    const total_entries = live * max_sel;
                    var idx = tid;
                    while (idx < total_entries) : (idx += total_threads) {
                        const tok = idx / max_sel;
                        const e = idx % max_sel;
                        if (e < dims.indexer_top_k and (e & (kpool - 1)) != 0) continue;
                        const n_sel = b.regInts("qsa_sel_count", tok)[0];
                        if (e >= n_sel) continue;
                        const cell = b.regInts("qsa_sel_cells", tok)[e];
                        const is_sink = if (comptime paged) (cell & 0x8000_0000) != 0 else cell < sealkv.sink_tokens;
                        if (is_sink) continue;
                        const phys_pool = cell >> 2;
                        if (stage_map[phys_pool] != 0xFFFF_FFFF) continue;
                        if (@cmpxchgStrong(u32, &stage_map[phys_pool], 0xFFFF_FFFF, 0xFFFF_FFFE, .monotonic, .monotonic) == null) {
                            const s = @atomicRmw(u32, &stage_list[0], .Add, 1, .monotonic);
                            if (s < kv_stage_max_pools) {
                                stage_map[phys_pool] = s;
                                stage_list[1 + s] = phys_pool;
                            }
                        }
                    }
                }
            };
            return .{
                .name = "qsa_stage_collect",
                .lanes = lanes,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        /// Copies each unique selected 4-token SealKV pool ONCE from pinned host RAM
        /// into VRAM `qsa_kv_stage` via coalesced `LDG.E.128` / `STG.E.128` (`#65`).
        fn qsaStageCopy() desc.Phase {
            const n_ctas: u32 = 164;
            const warps_per_cta: u32 = 8;
            const lanes: u32 = warps_per_cta * quant.float.row_lanes;
            const total_warps: u32 = n_ctas * warps_per_cta;
            const vec4s_per_pool: u32 = kv_stage_pool_bytes / 16; // 160 = 5 * 32
            comptime std.debug.assert(kv_stage_pool_bytes % (32 * 16) == 0);
            const impl = struct {
                fn items(_: u32) u32 {
                    return n_ctas * lanes;
                }
                fn run(_: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    if (useQsaDenseTc(b.step().pos, b.step().rows)) return;
                    const stage_list = b.regInts("qsa_stage_list", 0);
                    const n_staged: u32 = @min(kv_stage_max_pools, stage_list[0]);
                    if (n_staged == 0) return;

                    const warp_global = item_lane / quant.float.row_lanes;
                    const lane = item_lane % quant.float.row_lanes;
                    const kv_base = b.stateAs(u8, "kv");
                    const kv_space = comptime @typeInfo(@TypeOf(kv_base)).pointer.attrs.@"addrspace" orelse .generic;
                    const st_base = b.reg("qsa_kv_stage", 0);
                    const st_space = comptime @typeInfo(@TypeOf(st_base)).pointer.attrs.@"addrspace" orelse .generic;
                    const st_v4: [*]align(16) addrspace(st_space) @Vector(4, u32) = @ptrCast(@alignCast(st_base));

                    var s = warp_global;
                    while (s < n_staged) : (s += total_warps) {
                        const phys_pool = stage_list[1 + s];
                        const src_v4: [*]align(16) addrspace(kv_space) const @Vector(4, u32) = @ptrCast(@alignCast(kv_base + @as(u64, phys_pool) * kv_stage_pool_bytes));
                        const dst_v4 = st_v4 + @as(u64, s) * vec4s_per_pool;
                        inline for (0..(vec4s_per_pool / 32)) |step| {
                            const off: u32 = @intCast(step * 32);
                            dst_v4[off + lane] = src_v4[off + lane];
                        }
                    }
                }
            };
            return .{
                .name = "qsa_stage_copy",
                .lanes = lanes,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        fn qsaQkNormRopeKv() desc.Phase {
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
                    const pos = b.step().pos + token;
                    const p_pos = physPos(b, targetSlot(b), pos);
                    const v_src = b.reg("qsa_v", token) + kv_head * qsa_head_dim + member * 8;
                    const v_src_space = comptime @typeInfo(@TypeOf(v_src)).pointer.attrs.@"addrspace" orelse .generic;
                    const R4 = *align(16) addrspace(v_src_space) const @Vector(4, f32);
                    if (comptime kv_q8) {
                        if (comptime builtin.cpu.arch == .nvptx64) {
                            const v_head = qsaValHeadQ8(b, p_pos, kv_head);
                            const v_lo = @as(R4, @ptrCast(@alignCast(v_src))).*;
                            const v_hi = @as(R4, @ptrCast(@alignCast(v_src + 4))).*;
                            var local_max: f32 = 0.0;
                            inline for (0..4) |lane| local_max = @max(local_max, @max(@abs(v_lo[lane]), @abs(v_hi[lane])));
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
                    const pos = b.step().pos + token;
                    const p_pos = physPos(b, targetSlot(b), pos);
                    const sec: u32 = if (member % 3 == 1 and member < 33) 1 else if (member % 3 == 2 and member < 30) 2 else 0;
                    const rope_pos: u32 = if ((b.step().flags & 8) != 0) b.regInts("mrope_pos", token)[sec] else pos;
                    const pos_f: f32 = @floatFromInt(rope_pos);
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
                        const norm_w = b.tensor("attn_k_norm");
                        const val0 = src[member] * scale * norm_w[member];
                        const val1 = src[member + rope_half] * scale * norm_w[member + rope_half];
                        const rot0 = @mulAdd(f32, val0, trig.cos, -val1 * trig.sin);
                        const rot1 = @mulAdd(f32, val0, trig.sin, val1 * trig.cos);
                        if (comptime kv_q8) {
                            if (comptime builtin.cpu.arch == .nvptx64) {
                                const k_head = qsaKeyHeadQ8(b, p_pos, kv_head);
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
                                    const max_g = quant.group.warpMax(quant.float.row_lanes, @abs(normed));
                                    const inv_g: f32 = if (max_g > 0.0) 127.0 / max_g else 0.0;
                                    k_qs[dim] = quantI8(normed, inv_g);
                                    if (member == 0) k_scales[grp] = @floatCast(max_g * (1.0 / 127.0));
                                }
                            }
                        } else {
                            const kv_dst = qsaKeys(b, p_pos) + kv_head * qsa_head_dim;
                            kv_dst[member] = @floatCast(rot0);
                            kv_dst[member + rope_half] = @floatCast(rot1);
                            inline for (2..8) |grp| {
                                const dim = @as(u32, @intCast(grp)) * quant.float.row_lanes + member;
                                kv_dst[dim] = @floatCast(src[dim] * scale * norm_w[dim]);
                            }
                        }
                    }
                }
            };
            var phase = prim.alone(prim.byWarpThen("qsa_qk_norm_rope_kv", qsa_n_head + qsa_n_kv, null, impl.part, noStore, impl.after));
            phase.lanes = quant.float.row_lanes;
            return phase;
        }

        fn qsaQkNormRopeKvSeal4() desc.Phase {
            const total_heads = qsa_n_head + qsa_n_kv;
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * total_heads * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const warp = item_lane / quant.float.row_lanes;
                    const member = item_lane % quant.float.row_lanes;
                    const token = warp / total_heads;
                    const item = warp % total_heads;
                    const pos = b.step().pos + token;
                    const slot = targetSlot(b);
                    const p_pos = physPos(b, slot, pos);
                    const sec: u32 = if (member % 3 == 1 and member < 33) 1 else if (member % 3 == 2 and member < 30) 2 else 0;
                    const rope_pos: u32 = if ((b.step().flags & 8) != 0) b.regInts("mrope_pos", token)[sec] else pos;
                    const pos_f: f32 = @floatFromInt(rope_pos);
                    const smem = x.staged(f32, 0);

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

        inline fn useQsaDenseTc(pos0: u32, live: u32) bool {
            return (comptime quant.act.bits == 8) and
                (live >= 16) and
                (((pos0 + live) / kpool) <= max_top_pools);
        }

        /// Tensor-Core `HMMA.16816.F16` FlashAttention-2 + fused `qsa_gate` +
        /// `quantizeSub32` for dense causal QSA prefill (`(pos0 + live) / kpool
        /// <= max_top_pools`, `kv_f16`, `live >= 16`): `32 * ceil(live/16)` CTAs,
        /// `4` warps/CTA (`64` dims/warp), `20 KiB` SMEM (`2` CTAs/SM), L2-swizzled
        /// across GQA heads, 16x fewer KV reads and 71 TFLOPS FP16 Tensor Cores.
        fn qsaFlashDenseTc() desc.Phase {
            const tile_q: u32 = 16;
            const tile_kv: u32 = 16;
            const per_cta: u32 = 4; // 4 warps = 128 threads, 64 head_dims/warp
            const k_off: usize = 0; // 16 x 256 f16 = 8192 B
            const v_off: usize = 8192; // 16 x 256 f16 = 8192 B
            const s_off: usize = 16384; // 4 x 16 x 16 f32 = 4096 B
            const scratch_bytes: u32 = 20480; // 20 KiB (<= 24 KiB -> 2 CTAs/SM, reused for 16 KiB `O` epilogue)
            const log2_e: f32 = std.math.log2e;
            comptime std.debug.assert(qsa_head_dim == 256);
            const impl = struct {
                fn items(rows: u32) u32 {
                    const n_q_tiles = (rows + tile_q - 1) / tile_q;
                    return qsa_n_head * n_q_tiles * per_cta * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const pos0 = b.step().pos;
                    const live = b.step().rows;
                    if (!useQsaDenseTc(pos0, live)) return;

                    const n_q_tiles = (live + tile_q - 1) / tile_q;
                    const cta = item_lane / (per_cta * quant.float.row_lanes);
                    // L2-friendly CTA swizzle: all 8 GQA heads of the same `(kv_head, q_tile)` run concurrently!
                    const gqa_head = cta % qsa_gqa;
                    const rem = cta / qsa_gqa;
                    const kv_head = rem / n_q_tiles;
                    const q_tile = rem % n_q_tiles;
                    const q_head = kv_head * qsa_gqa + gqa_head;
                    const q_start = q_tile * tile_q;
                    const q_len: u32 = @min(tile_q, live - q_start);
                    const slot = targetSlot(b);

                    const warp = x.lane / quant.float.row_lanes; // 0..3
                    const member = x.lane % quant.float.row_lanes; // 0..31
                    const group_id = member >> 2; // 0..7
                    const tid = member & 3; // 0..3
                    const r0 = group_id;
                    const r1 = group_id + 8;
                    const d_base = warp * 64;
                    const scale = qsa_kq_scale * log2_e;

                    // Preload `Q[16][d_base..d_base+63]` scaled into `f16x2` registers (`16` u32 regs).
                    var q_frag: [4][4]u32 = undefined;
                    inline for (0..4) |ks| {
                        const d0 = d_base + @as(u32, @intCast(ks)) * 16 + tid * 2;
                        if (r0 < q_len) {
                            const qp0 = b.reg("qsa_q", q_start + r0) + q_head * qsa_head_dim + d0;
                            q_frag[ks][0] = packF16x2(qp0[0] * scale, qp0[1] * scale);
                            q_frag[ks][2] = packF16x2(qp0[8] * scale, qp0[9] * scale);
                        } else {
                            q_frag[ks][0] = 0;
                            q_frag[ks][2] = 0;
                        }
                        if (r1 < q_len) {
                            const qp1 = b.reg("qsa_q", q_start + r1) + q_head * qsa_head_dim + d0;
                            q_frag[ks][1] = packF16x2(qp1[0] * scale, qp1[1] * scale);
                            q_frag[ks][3] = packF16x2(qp1[8] * scale, qp1[9] * scale);
                        } else {
                            q_frag[ks][1] = 0;
                            q_frag[ks][3] = 0;
                        }
                    }

                    const k_smem_v8 = x.staged(@Vector(8, KvElem), k_off);
                    const v_smem_v8 = x.staged(@Vector(8, KvElem), v_off);
                    const k_smem_u32 = x.staged(u32, k_off); // [16][128] f16x2
                    const v_smem_u16 = x.staged(u16, v_off); // [16][256] f16
                    const s_smem = x.staged(f32, s_off); // [4][16][16] f32

                    var m_r0: f32 = -std.math.floatMax(f32);
                    var l_r0: f32 = 0.0;
                    var m_r1: f32 = -std.math.floatMax(f32);
                    var l_r1: f32 = 0.0;
                    var o_acc: [8][4]f32 = @splat(@splat(0));

                    const q_pos0 = pos0 + q_start + r0;
                    const q_pos1 = pos0 + q_start + r1;
                    const kv_end = pos0 + q_start + q_len;
                    var kv_step: u32 = 0;
                    while (kv_step < kv_end) : (kv_step += tile_kv) {
                        const kv_len: u32 = @min(tile_kv, kv_end - kv_step);
                        // Cooperatively stage `16 x 256` f16 K and V (direct `LDG.E.128` for `f16`,
                        // on-the-fly dequant for `kv_q8_0` and `SealKV kv_q4_1` + sink tokens).
                        var idx: u32 = x.lane;
                        while (idx < tile_kv * 32) : (idx += 128) {
                            const c = idx >> 5;
                            const m = idx & 31;
                            if (c < kv_len) {
                                const kv_pos = kv_step + c;
                                if (comptime kv_q8) {
                                    const cell = physPos(b, slot, kv_pos);
                                    const kh = qsaKeyHeadQ8(b, cell, kv_head);
                                    const vh = qsaValHeadQ8(b, cell, kv_head);
                                    const kv_sp = comptime @typeInfo(@TypeOf(kh)).pointer.attrs.@"addrspace" orelse .generic;
                                    const Q8V = *align(8) addrspace(kv_sp) const @Vector(8, i8);
                                    const kq = @as(Q8V, @ptrCast(@alignCast(kh + m * 8))).*;
                                    const vq = @as(Q8V, @ptrCast(@alignCast(vh + m * 8))).*;
                                    const ks: f32 = q8HeadScalesConst(kh)[m >> 2];
                                    const vs: f32 = q8HeadScalesConst(vh)[m >> 2];
                                    var kv_out: @Vector(8, KvElem) = undefined;
                                    var vv_out: @Vector(8, KvElem) = undefined;
                                    inline for (0..8) |j| {
                                        kv_out[j] = @floatCast(@as(f32, @floatFromInt(kq[j])) * ks);
                                        vv_out[j] = @floatCast(@as(f32, @floatFromInt(vq[j])) * vs);
                                    }
                                    k_smem_v8[idx] = kv_out;
                                    v_smem_v8[idx] = vv_out;
                                } else {
                                    const cell = if (comptime kv_q4 and paged)
                                        (if (kv_pos < sealkv.sink_tokens) (kv_pos | 0x8000_0000) else physPos(b, slot, kv_pos))
                                    else
                                        physPos(b, slot, kv_pos);
                                    k_smem_v8[idx] = loadKvF16OrSeal4(b, cell, kv_head, 0, m, false);
                                    v_smem_v8[idx] = loadKvF16OrSeal4(b, cell, kv_head, 1, m, false);
                                }
                            } else {
                                k_smem_v8[idx] = @splat(0);
                                v_smem_v8[idx] = @splat(0);
                            }
                        }
                        asm volatile ("bar.sync 0;");

                        // 1. Each warp computes its 64-dim partial `S_w = Q_w @ K_w^T` (`8` HMMA ops).
                        var s_part: [2][4]f32 = .{ @splat(0), @splat(0) };
                        inline for (0..4) |ks| {
                            const kw: u32 = (d_base / 2) + @as(u32, @intCast(ks)) * 8;
                            inline for (0..2) |nt| {
                                const cg = @as(u32, @intCast(nt)) * 8 + group_id;
                                const b0 = k_smem_u32[cg * 128 + kw + tid];
                                const b1 = k_smem_u32[cg * 128 + kw + tid + 4];
                                const res = mmaF16M16N8K16(
                                    q_frag[ks][0],
                                    q_frag[ks][1],
                                    q_frag[ks][2],
                                    q_frag[ks][3],
                                    b0,
                                    b1,
                                    s_part[nt][0],
                                    s_part[nt][1],
                                    s_part[nt][2],
                                    s_part[nt][3],
                                );
                                s_part[nt] = .{ res.d0, res.d1, res.d2, res.d3 };
                            }
                        }
                        const w_sbase = warp * 256;
                        inline for (0..2) |nt| {
                            const c0 = @as(u32, @intCast(nt)) * 8 + tid * 2;
                            s_smem[w_sbase + r0 * 16 + c0] = s_part[nt][0];
                            s_smem[w_sbase + r0 * 16 + c0 + 1] = s_part[nt][1];
                            s_smem[w_sbase + r1 * 16 + c0] = s_part[nt][2];
                            s_smem[w_sbase + r1 * 16 + c0 + 1] = s_part[nt][3];
                        }
                        asm volatile ("bar.sync 0;");

                        // 2. Sum across 4 warps, apply causal mask, online softmax, and pack `P` into `p_a0..3`.
                        const c_lo0 = tid * 2;
                        const c_lo1 = c_lo0 + 1;
                        const c_hi0 = 8 + c_lo0;
                        const c_hi1 = 8 + c_lo1;
                        const neg_inf = -std.math.floatMax(f32);
                        var s00: f32 = 0;
                        var s01: f32 = 0;
                        var s02: f32 = 0;
                        var s03: f32 = 0;
                        var s10: f32 = 0;
                        var s11: f32 = 0;
                        var s12: f32 = 0;
                        var s13: f32 = 0;
                        inline for (0..4) |w| {
                            const wb: u32 = @intCast(w * 256);
                            s00 += s_smem[wb + r0 * 16 + c_lo0];
                            s01 += s_smem[wb + r0 * 16 + c_lo1];
                            s02 += s_smem[wb + r0 * 16 + c_hi0];
                            s03 += s_smem[wb + r0 * 16 + c_hi1];
                            s10 += s_smem[wb + r1 * 16 + c_lo0];
                            s11 += s_smem[wb + r1 * 16 + c_lo1];
                            s12 += s_smem[wb + r1 * 16 + c_hi0];
                            s13 += s_smem[wb + r1 * 16 + c_hi1];
                        }
                        if (kv_step + c_lo0 > q_pos0) s00 = neg_inf;
                        if (kv_step + c_lo1 > q_pos0) s01 = neg_inf;
                        if (kv_step + c_hi0 > q_pos0) s02 = neg_inf;
                        if (kv_step + c_hi1 > q_pos0) s03 = neg_inf;
                        if (kv_step + c_lo0 > q_pos1) s10 = neg_inf;
                        if (kv_step + c_lo1 > q_pos1) s11 = neg_inf;
                        if (kv_step + c_hi0 > q_pos1) s12 = neg_inf;
                        if (kv_step + c_hi1 > q_pos1) s13 = neg_inf;

                        const m_tile0 = quant.group.warpMax(4, @max(@max(s00, s01), @max(s02, s03)));
                        const m_tile1 = quant.group.warpMax(4, @max(@max(s10, s11), @max(s12, s13)));
                        const m_new0 = @max(m_r0, m_tile0);
                        const m_new1 = @max(m_r1, m_tile1);
                        const resc0: f32 = if (l_r0 == 0.0) 0.0 else fastExp2(m_r0 - m_new0);
                        const resc1: f32 = if (l_r1 == 0.0) 0.0 else fastExp2(m_r1 - m_new1);
                        const p00: f32 = if (s00 == neg_inf) 0.0 else fastExp2(s00 - m_new0);
                        const p01: f32 = if (s01 == neg_inf) 0.0 else fastExp2(s01 - m_new0);
                        const p02: f32 = if (s02 == neg_inf) 0.0 else fastExp2(s02 - m_new0);
                        const p03: f32 = if (s03 == neg_inf) 0.0 else fastExp2(s03 - m_new0);
                        const p10: f32 = if (s10 == neg_inf) 0.0 else fastExp2(s10 - m_new1);
                        const p11: f32 = if (s11 == neg_inf) 0.0 else fastExp2(s11 - m_new1);
                        const p12: f32 = if (s12 == neg_inf) 0.0 else fastExp2(s12 - m_new1);
                        const p13: f32 = if (s13 == neg_inf) 0.0 else fastExp2(s13 - m_new1);
                        l_r0 = @mulAdd(f32, l_r0, resc0, quant.group.warpSum(4, (p00 + p01) + (p02 + p03)));
                        l_r1 = @mulAdd(f32, l_r1, resc1, quant.group.warpSum(4, (p10 + p11) + (p12 + p13)));
                        m_r0 = m_new0;
                        m_r1 = m_new1;

                        const p_a0 = packF16x2(p00, p01);
                        const p_a1 = packF16x2(p10, p11);
                        const p_a2 = packF16x2(p02, p03);
                        const p_a3 = packF16x2(p12, p13);

                        // 3. Rescale `O_acc` and accumulate `P @ V_w` (`8` HMMA ops).
                        inline for (0..8) |nt| {
                            o_acc[nt][0] *= resc0;
                            o_acc[nt][1] *= resc0;
                            o_acc[nt][2] *= resc1;
                            o_acc[nt][3] *= resc1;
                            const d_col = d_base + @as(u32, @intCast(nt)) * 8 + group_id;
                            const v_b0: u32 = @as(u32, v_smem_u16[c_lo0 * 256 + d_col]) | (@as(u32, v_smem_u16[c_lo1 * 256 + d_col]) << 16);
                            const v_b1: u32 = @as(u32, v_smem_u16[c_hi0 * 256 + d_col]) | (@as(u32, v_smem_u16[c_hi1 * 256 + d_col]) << 16);
                            const res = mmaF16M16N8K16(
                                p_a0,
                                p_a1,
                                p_a2,
                                p_a3,
                                v_b0,
                                v_b1,
                                o_acc[nt][0],
                                o_acc[nt][1],
                                o_acc[nt][2],
                                o_acc[nt][3],
                            );
                            o_acc[nt] = .{ res.d0, res.d1, res.d2, res.d3 };
                        }
                        if (kv_step + tile_kv < kv_end) asm volatile ("bar.sync 0;");
                    }

                    // 4. Fused epilogue: normalize + optional SealKV `invRht256` + `qsa_gate` -> `o_smem[16][256]` (16 KiB) -> parallel `quantizeSub32`.
                    asm volatile ("bar.sync 0;");
                    const o_smem = x.staged(f32, 0);
                    const inv_l0: f32 = if (l_r0 > 0.0) 1.0 / l_r0 else 0.0;
                    const inv_l1: f32 = if (l_r1 > 0.0) 1.0 / l_r1 else 0.0;
                    if (comptime kv_q4) {
                        inline for (0..8) |nt| {
                            const d0 = d_base + @as(u32, @intCast(nt)) * 8 + tid * 2;
                            if (r0 < q_len) {
                                o_smem[r0 * 256 + d0] = o_acc[nt][0] * inv_l0;
                                o_smem[r0 * 256 + d0 + 1] = o_acc[nt][1] * inv_l0;
                            }
                            if (r1 < q_len) {
                                o_smem[r1 * 256 + d0] = o_acc[nt][2] * inv_l1;
                                o_smem[r1 * 256 + d0 + 1] = o_acc[nt][3] * inv_l1;
                            }
                        }
                        asm volatile ("bar.sync 0;");
                        var ti: u32 = 0;
                        while (ti < 4) : (ti += 1) {
                            const t_loc = warp * 4 + ti;
                            if (t_loc < q_len) {
                                var o_vec: [8]f32 = undefined;
                                inline for (0..8) |off| o_vec[off] = o_smem[t_loc * 256 + member * 8 + off];
                                sealkv.invRht256Warp(&o_vec, member);
                                const gate = b.reg("qsa_gate", q_start + t_loc) + q_head * qsa_head_dim + member * 8;
                                inline for (0..8) |off| {
                                    o_smem[t_loc * 256 + member * 8 + off] = o_vec[off] * mathx.fastSigmoid(gate[off]);
                                }
                            }
                        }
                        asm volatile ("bar.sync 0;");
                    } else {
                        inline for (0..8) |nt| {
                            const d0 = d_base + @as(u32, @intCast(nt)) * 8 + tid * 2;
                            if (r0 < q_len) {
                                const g0 = b.reg("qsa_gate", q_start + r0) + q_head * qsa_head_dim + d0;
                                o_smem[r0 * 256 + d0] = (o_acc[nt][0] * inv_l0) * mathx.fastSigmoid(g0[0]);
                                o_smem[r0 * 256 + d0 + 1] = (o_acc[nt][1] * inv_l0) * mathx.fastSigmoid(g0[1]);
                            }
                            if (r1 < q_len) {
                                const g1 = b.reg("qsa_gate", q_start + r1) + q_head * qsa_head_dim + d0;
                                o_smem[r1 * 256 + d0] = (o_acc[nt][2] * inv_l1) * mathx.fastSigmoid(g1[0]);
                                o_smem[r1 * 256 + d0 + 1] = (o_acc[nt][3] * inv_l1) * mathx.fastSigmoid(g1[1]);
                            }
                        }
                        asm volatile ("bar.sync 0;");
                    }

                    // 128 threads = 16 tokens x 8 sub32 blocks -> 1 wave!
                    const t_out = x.lane >> 3;
                    const s32 = x.lane & 7;
                    if (t_out < q_len) {
                        const tok = q_start + t_out;
                        const subs_per_head = qsa_head_dim / quant.act.sub_elems;
                        const sub = q_head * subs_per_head + s32 * 2;
                        quantizeSub32(
                            o_smem + t_out * 256 + s32 * 32,
                            b.regInts(qsa_op.words, tok) + sub * quant.act.words,
                            b.reg(qsa_op.scales, tok) + sub,
                            b.regAs(i32, qsa_op.sums, tok) + sub,
                        );
                    }
                }
            };
            return .{
                .name = "qsa_flash_dense_tc",
                .lanes = quant.float.row_lanes * per_cta,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = scratch_bytes,
                .own_grid = true,
            };
        }

        /// 4-split FlashDecoding QSA (`live * qsa_n_kv * 4` CTAs x `256` threads):
        /// `dp4a.s32.s32` K·Q scoring + single tile rescale per 8 cells + warp-uniform
        /// V accumulation (balanced waves across 82 SMs, 8x less VRAM than decode).
        fn qsaFlashSplit() desc.Phase {
            const tile_cells: u32 = 8;
            const lanes: u32 = qsa_gqa * quant.float.row_lanes;
            const q8_qs_tile_bytes: usize = tile_cells * qsa_head_dim;
            const q8_s_tile_bytes: usize = tile_cells * q8_subs_per_head * @sizeOf(f16);
            const k_tile_bytes: usize = if (kv_q8) q8_qs_tile_bytes + q8_s_tile_bytes else tile_cells * qsa_head_dim * @sizeOf(KvElem);
            const log2_e: f32 = std.math.log2e;
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * qsa_n_kv * qsa_flash_splits * lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const live = b.step().rows;
                    if (useQsaDenseTc(b.step().pos, live)) return;
                    const cta = item / lanes;
                    // L2-persistent CTA ordering: consecutive CTAs share `(kv_head, split)`
                    // across all `live` tokens -> 1x KV read + (live-1)x L2 cache hits!
                    const hs = cta / live;
                    const token = cta % live;
                    const kv_head = hs / qsa_flash_splits;
                    const split = hs % qsa_flash_splits;
                    const n_sel = b.regInts("qsa_sel_count", token)[0];
                    const first = split * n_sel / qsa_flash_splits;
                    const end = (split + 1) * n_sel / qsa_flash_splits;
                    const sel_cells = b.regInts("qsa_sel_cells", token);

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
                        const k_smem_u32 = x.staged(@Vector(2, u32), 0);
                        const k_smem_s = x.staged(f16, q8_qs_tile_bytes);
                        const v_smem_qs = x.staged(@Vector(8, i8), k_tile_bytes);
                        const v_smem_s = x.staged(f16, k_tile_bytes + q8_qs_tile_bytes);
                        const lane_sub = lane >> 2;

                        // Quantise Q once per 32-elem sub-block so K·Q uses 2 `dp4a.s32.s32` ops (0 `I2F`).
                        var q_lmax: f32 = 0.0;
                        inline for (0..4) |off| q_lmax = @max(q_lmax, @max(@abs(q_lo[off]), @abs(q_hi[off])));
                        const q_bmax = quant.group.warpMax(4, q_lmax);
                        const q_s: f32 = q_bmax * (1.0 / 127.0);
                        const q_inv: f32 = if (q_bmax > 0.0) 127.0 / q_bmax else 0.0;
                        const q_i8_lo = pack4I8(
                            quantI8(q_lo[0], q_inv),
                            quantI8(q_lo[1], q_inv),
                            quantI8(q_lo[2], q_inv),
                            quantI8(q_lo[3], q_inv),
                        );
                        const q_i8_hi = pack4I8(
                            quantI8(q_hi[0], q_inv),
                            quantI8(q_hi[1], q_inv),
                            quantI8(q_hi[2], q_inv),
                            quantI8(q_hi[3], q_inv),
                        );

                        var step = first;
                        while (step < end) : (step += tile_cells) {
                            const tile_len: u32 = @min(tile_cells, end - step);
                            if (t_cell0 < tile_len) {
                                const cell0 = sel_cells[step + t_cell0];
                                const head0 = if (is_v == 0) qsaKeyHeadQ8(b, cell0, kv_head) else qsaValHeadQ8(b, cell0, kv_head);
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
                                const head1 = if (is_v == 0) qsaKeyHeadQ8(b, cell1, kv_head) else qsaValHeadQ8(b, cell1, kv_head);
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

                            var scores: [tile_cells]f32 = undefined;
                            var m_tile: f32 = -std.math.floatMax(f32);
                            inline for (0..tile_cells) |t_idx| {
                                if (t_idx < tile_len) {
                                    const k_pair = k_smem_u32[t_idx * 32 + lane];
                                    const idot = dp4a(k_pair[1], q_i8_hi, dp4a(k_pair[0], q_i8_lo, 0));
                                    const k_s: f32 = k_smem_s[t_idx * q8_subs_per_head + lane_sub];
                                    const score = quant.group.warpSum(quant.float.row_lanes, @as(f32, @floatFromInt(idot)) * (k_s * q_s));
                                    scores[t_idx] = score;
                                    if (score > m_tile) m_tile = score;
                                }
                            }

                            const m_new = @max(m_cur, m_tile);
                            const rescale: f32 = if (l_cur == 0.0) 0.0 else fastExp2(m_cur - m_new);
                            l_cur *= rescale;
                            const res_v: @Vector(4, f32) = @splat(rescale);
                            acc_lo *= res_v;
                            acc_hi *= res_v;
                            m_cur = m_new;

                            inline for (0..tile_cells) |t_idx| {
                                if (t_idx < tile_len) {
                                    const diff = scores[t_idx] - m_new;
                                    if (diff >= -24.0) {
                                        const weight = fastExp2(diff);
                                        l_cur += weight;
                                        const v_q = v_smem_qs[t_idx * 32 + lane];
                                        const v_s: f32 = v_smem_s[t_idx * q8_subs_per_head + lane_sub];
                                        const v_lo: @Vector(4, f32) = .{ @floatFromInt(v_q[0]), @floatFromInt(v_q[1]), @floatFromInt(v_q[2]), @floatFromInt(v_q[3]) };
                                        const v_hi: @Vector(4, f32) = .{ @floatFromInt(v_q[4]), @floatFromInt(v_q[5]), @floatFromInt(v_q[6]), @floatFromInt(v_q[7]) };
                                        const w_v: @Vector(4, f32) = @splat(weight * v_s);
                                        acc_lo = @mulAdd(@Vector(4, f32), w_v, v_lo, acc_lo);
                                        acc_hi = @mulAdd(@Vector(4, f32), w_v, v_hi, acc_hi);
                                    }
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
                            if (t_cell0 < tile_len) {
                                const cell0 = sel_cells[step + t_cell0];
                                const vec0 = loadKvF16OrSeal4(b, cell0, kv_head, is_v, t_lane, kv_host_stage);
                                if (is_v == 0) k_smem[t_cell0 * 32 + t_lane] = vec0 else v_smem[t_cell0 * 32 + t_lane] = vec0;
                            }
                            if (t_cell0 + 4 < tile_len) {
                                const cell1 = sel_cells[step + t_cell0 + 4];
                                const vec1 = loadKvF16OrSeal4(b, cell1, kv_head, is_v, t_lane, kv_host_stage);
                                if (is_v == 0) k_smem[(t_cell0 + 4) * 32 + t_lane] = vec1 else v_smem[(t_cell0 + 4) * 32 + t_lane] = vec1;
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

        fn qsaFlashReduce() desc.Phase {
            const w_bytes: usize = qsa_flash_splits * 4;
            const out_bytes: usize = qsa_head_dim * 4;
            const subs_per_head = qsa_head_dim / quant.act.sub_elems;
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * qsa_n_head * qsa_head_dim;
                }
                fn prepare(x: anytype, b: anytype, first: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    if (useQsaDenseTc(b.step().pos, b.step().rows)) return;
                    if (x.lane < quant.float.row_lanes) {
                        const head_global = first / qsa_head_dim;
                        const token = head_global / qsa_n_head;
                        const head = head_global % qsa_n_head;
                        const ml_base = b.reg("qsa_flash_ml", token) + head * qsa_flash_splits * 2;
                        const valid = x.lane < qsa_flash_splits;
                        const m_s: f32 = if (valid) ml_base[x.lane * 2] else -std.math.floatMax(f32);
                        const l_s: f32 = if (valid) ml_base[x.lane * 2 + 1] else 0.0;
                        const m_global = quant.group.warpMax(qsa_flash_splits, m_s);
                        const scale_s: f32 = if (l_s == 0.0) 0.0 else fastExp2(m_s - m_global);
                        const l_global = quant.group.warpSum(qsa_flash_splits, l_s * scale_s);
                        if (valid) x.staged(f32, 0)[x.lane] = scale_s * (1.0 / l_global);
                    }
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    if (useQsaDenseTc(b.step().pos, b.step().rows)) return;
                    const head_global = item / qsa_head_dim;
                    const token = head_global / qsa_n_head;
                    const head = head_global % qsa_n_head;
                    const dim = item % qsa_head_dim;
                    const w_smem = x.staged(f32, 0);
                    const flash_out = b.reg("qsa_flash_out", token) + head * qsa_flash_splits * qsa_head_dim + dim;
                    var acc: f32 = 0;
                    inline for (0..qsa_flash_splits) |split| {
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
                    if (useQsaDenseTc(b.step().pos, b.step().rows)) return;
                    if (comptime kv_q4) {
                        if (comptime builtin.cpu.arch == .nvptx64) {
                            const head_global = first / qsa_head_dim;
                            const token = head_global / qsa_n_head;
                            const head = head_global % qsa_n_head;
                            const out_smem = x.staged(f32, w_bytes);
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
                        }
                    }
                    if (comptime quant.act.bits == 8) {
                        if (x.lane < subs_per_head / 2) {
                            const head_global = first / qsa_head_dim;
                            const token = head_global / qsa_n_head;
                            const head = head_global % qsa_n_head;
                            const sub = head * subs_per_head + x.lane * 2;
                            quantizeSub32(
                                x.staged(f32, w_bytes) + x.lane * 32,
                                b.regInts(qsa_op.words, token) + sub * quant.act.words,
                                b.reg(qsa_op.scales, token) + sub,
                                b.regAs(i32, qsa_op.sums, token) + sub,
                            );
                        }
                    } else if (x.lane < subs_per_head) {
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

        // ---- Sparse MoE (`256` routed + `1` shared, expert-grouped!) -------

        const moe_phases: []const desc.Phase = &.{
            prefillFloatGemm("ffn_moe_logits", "ffn_gate_inp", dims.n_expert, width, "cur", 1, "moe_logits"),
            prim.alone(byWarp("shexp_g_logit", 1, null, shexpGatePart, shexpGateStore)),
            moeTopkPrefill(),
            moeGroupByExpert(),
            shexpPrefillGateUp(),
            shexpPrefillDown(),
            moePrefillGateUp(),
            moePrefillDown(),
            moeCombinePrefill(),
        };

        fn shexpGatePart(b: anytype, token: u32, _: u32, member: u32) f32 {
            return quant.float.rowPartWideWave(16, b.tensor("ffn_gate_inp_shexp"), b.regEntry("cur", token, 1), width, member);
        }
        fn shexpGateStore(b: anytype, token: u32, _: u32, total: f32) void {
            b.reg("shexp_g_logit", token)[0] = total;
        }

        /// Per-token warp-register top-8 selection + softmax weights (`live` warps).
        fn moeTopkPrefill() desc.Phase {
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const token = item / quant.float.row_lanes;
                    const lane = x.lane;
                    const base = lane * 8;
                    const logits_ptr = b.reg("moe_logits", token) + base;
                    const l_space = comptime @typeInfo(@TypeOf(logits_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                    const R4 = *align(16) addrspace(l_space) const @Vector(4, f32);
                    const vec0 = @as(R4, @ptrCast(@alignCast(logits_ptr))).*;
                    const vec1 = @as(R4, @ptrCast(@alignCast(logits_ptr + 4))).*;
                    var vals: [8]f32 = .{ vec0[0], vec0[1], vec0[2], vec0[3], vec1[0], vec1[1], vec1[2], vec1[3] };
                    var picked_id: [dims.top_k]u32 = undefined;
                    var picked_val: [dims.top_k]f32 = undefined;
                    const neg_inf = -std.math.inf(f32);

                    inline for (0..dims.top_k) |pick| {
                        var best_v: f32 = vals[0];
                        var best_id: u32 = base;
                        inline for (1..8) |j| {
                            if (vals[j] > best_v) {
                                best_v = vals[j];
                                best_id = base + @as(u32, @intCast(j));
                            }
                        }
                        comptime var step: u32 = 16;
                        inline while (step >= 1) : (step /= 2) {
                            const ov_bits = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                                : [out] "=r" (-> u32),
                                : [in] "r" (@as(u32, @bitCast(best_v))),
                                  [mask] "r" (step),
                            );
                            const oid = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                                : [out] "=r" (-> u32),
                                : [in] "r" (best_id),
                                  [mask] "r" (step),
                            );
                            const ov: f32 = @bitCast(ov_bits);
                            if (ov > best_v or (ov == best_v and oid < best_id)) {
                                best_v = ov;
                                best_id = oid;
                            }
                        }
                        picked_id[pick] = best_id;
                        picked_val[pick] = best_v;
                        if (best_id >= base and best_id < base + 8) {
                            vals[best_id - base] = neg_inf;
                        }
                    }

                    if (lane == 0) {
                        const max_l = picked_val[0];
                        var sum_exp: f32 = 0;
                        var exps: [dims.top_k]f32 = undefined;
                        inline for (0..dims.top_k) |pick| {
                            const ev = mathx.exp(picked_val[pick] - max_l);
                            exps[pick] = ev;
                            sum_exp += ev;
                        }
                        const inv_sum = 1.0 / sum_exp;
                        const topk_dst = b.regInts("moe_topk", token);
                        const w_dst = b.reg("moe_weights", token);
                        inline for (0..dims.top_k) |pick| {
                            topk_dst[pick] = picked_id[pick];
                            w_dst[pick] = exps[pick] * inv_sum;
                        }
                    }
                }
            };
            return .{
                .name = "moe_topk_prefill",
                .lanes = quant.float.row_lanes,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }

        /// Single 256-thread CTA grouping all `live * top_k` routed selections
        /// by expert ID (`0..255`) in `O(live * top_k / 256)` via SMEM atomic
        /// histogram + prefix sum + SMEM atomic scatter (256x less work than
        /// per-expert full scans, 2 KiB SMEM).
        fn moeGroupByExpert() desc.Phase {
            const impl = struct {
                fn items(_: u32) u32 {
                    return dims.n_expert;
                }
                fn run(x: anytype, b: anytype, tid: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const live = b.step().rows;
                    const smem_cnt = x.staged(u32, 0);
                    const smem_off = x.staged(u32, dims.n_expert * 4);
                    smem_cnt[tid] = 0;
                    asm volatile ("bar.sync 0;");

                    const total_v4 = live * (dims.top_k / 4);
                    var load_i = tid;
                    while (load_i < total_v4) : (load_i += dims.n_expert) {
                        const tok = load_i >> 1;
                        const half = load_i & 1;
                        const src = b.regInts("moe_topk", tok) + half * 4;
                        const s_space = comptime @typeInfo(@TypeOf(src)).pointer.attrs.@"addrspace" orelse .generic;
                        const vec = @as(*align(16) addrspace(s_space) const @Vector(4, u32), @ptrCast(@alignCast(src))).*;
                        inline for (0..4) |j| {
                            _ = @atomicRmw(u32, &smem_cnt[vec[j]], .Add, 1, .monotonic);
                        }
                    }
                    asm volatile ("bar.sync 0;");

                    b.regInts("moe_exp_count", 0)[tid] = smem_cnt[tid];

                    if (tid == 0) {
                        var running: u32 = 0;
                        const active_dst = b.regInts("moe_exp_active", 0);
                        const off_dst = b.regInts("moe_exp_offset", 0);
                        if (comptime quant.act.bits == 8) {
                            const moe_tile_t: u32 = comptime if (cfg.max_rows >= 256) 32 else if (cfg.max_rows >= 128) 16 else 8;
                            var n_tiles_total: u32 = 0;
                            var e: u32 = 0;
                            while (e < dims.n_expert) : (e += 1) {
                                const c = smem_cnt[e];
                                smem_off[e] = running;
                                off_dst[e] = running;
                                if (c > 0) {
                                    var kb: u32 = 0;
                                    while (kb < c) : (kb += moe_tile_t) {
                                        active_dst[1 + n_tiles_total] = (e << 16) | kb;
                                        n_tiles_total += 1;
                                    }
                                    running += c;
                                }
                            }
                            active_dst[0] = n_tiles_total;
                        } else {
                            var n_active: u32 = 0;
                            var e: u32 = 0;
                            while (e < dims.n_expert) : (e += 1) {
                                const c = smem_cnt[e];
                                smem_off[e] = running;
                                off_dst[e] = running;
                                if (c > 0) {
                                    active_dst[n_active] = e;
                                    n_active += 1;
                                    running += c;
                                }
                            }
                            active_dst[dims.n_expert] = n_active;
                        }
                    }
                    asm volatile ("bar.sync 0;");

                    const items_dst = b.regInts("moe_exp_items", 0);
                    load_i = tid;
                    while (load_i < total_v4) : (load_i += dims.n_expert) {
                        const tok = load_i >> 1;
                        const half = load_i & 1;
                        const half_pick = half * 4;
                        const src = b.regInts("moe_topk", tok) + half_pick;
                        const s_space = comptime @typeInfo(@TypeOf(src)).pointer.attrs.@"addrspace" orelse .generic;
                        const vec = @as(*align(16) addrspace(s_space) const @Vector(4, u32), @ptrCast(@alignCast(src))).*;
                        inline for (0..4) |j| {
                            const slot = @atomicRmw(u32, &smem_off[vec[j]], .Add, 1, .monotonic);
                            items_dst[slot] = (tok << 3) | (half_pick + @as(u32, @intCast(j)));
                        }
                    }
                }
            };
            return .{
                .name = "moe_group_experts",
                .lanes = dims.n_expert,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = 2 * dims.n_expert * 4,
                .own_grid = true,
            };
        }

        /// Tensor-Core `IMMA.8816.S8.S8` shared expert gate + up + SwiGLU +
        /// quantize: parallelises `tile_t = 16` token tiles across the grid
        /// (`128` CTAs at `r=64`, saturating all 82 SMs while hitting the 6 MiB
        /// L2 on the 2.2 MiB weights, `5 KiB` SMEM, ~36 regs).
        fn shexpPrefillGateUp() desc.Phase {
            if (comptime quant.act.bits == 8) {
                const per_cta: u32 = 4; // warps 0..1 = gate (32 rows), warps 2..3 = up (32 rows) -> half regs!
                const tile_t: u32 = comptime if (cfg.max_rows >= 512) 64 else if (cfg.max_rows >= 256) 32 else 16;
                const n_tiles: u32 = tile_t / 8;
                const n_blocks: u32 = width / 256;
                const row_ctas: u32 = dims.d_ff_shared / 32; // 16
                const scratch_bytes: u32 = 16 * tile_t * (16 + 4); // 5 KiB (reused for 2 KiB `hid`)
                comptime std.debug.assert(dims.d_ff_shared % 32 == 0 and scratch_bytes >= tile_t * 32 * 4);
                const impl = struct {
                    fn items(rows: u32) u32 {
                        const tok_tiles = (rows + tile_t - 1) / tile_t;
                        return tok_tiles * row_ctas * per_cta * quant.float.row_lanes;
                    }
                    fn run(x: anytype, b: anytype, item_lane: u32) void {
                        if (comptime builtin.cpu.arch != .nvptx64) return;
                        const live = b.step().rows;
                        const tok_tiles = (live + tile_t - 1) / tile_t;
                        const cta_id = item_lane / (per_cta * quant.float.row_lanes);
                        const warp_local = x.lane / quant.float.row_lanes;
                        const member = item_lane % quant.float.row_lanes;
                        const row_cta = cta_id / tok_tiles;
                        const tok_tile = cta_id % tok_tiles;
                        const tile_start = tok_tile * tile_t;
                        if (tile_start >= live) return;
                        const tile_len: u32 = @min(tile_t, live - tile_start);

                        const is_up = warp_local >> 1;
                        const row_half = warp_local & 1;
                        const group_id = member >> 2;
                        const tid = member & 3;
                        const local_row0 = row_half * 16 + group_id;
                        const local_row1 = local_row0 + 8;
                        const sub_in_pick_base = row_cta * 2;
                        const row0 = row_cta * 32 + local_row0;
                        const row1 = row0 + 8;

                        const gate_fmt = comptime @TypeOf(b).format("ffn_gate_shexp");
                        const up_fmt = comptime @TypeOf(b).format("ffn_up_shexp");
                        comptime std.debug.assert((gate_fmt == .q8_0 and up_fmt == .q8_0) or (gate_fmt == .q5_k and up_fmt == .q5_k));
                        const row_stride = comptime gate_fmt.deviceBytes(width, 1);
                        const base_t = if (is_up == 0) b.tensor("ffn_gate_shexp") else b.tensor("ffn_up_shexp");
                        const w_row0 = base_t + @as(u64, row0) * row_stride;
                        const w_row1 = base_t + @as(u64, row1) * row_stride;
                        const w_space = comptime @typeInfo(@TypeOf(w_row0)).pointer.attrs.@"addrspace" orelse .generic;
                        const U32Const = *align(4) addrspace(w_space) const u32;
                        const w_scales0: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(w_row0 + width));
                        const w_scales1: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(w_row1 + width));

                        var accs_lo: [2 * n_tiles]f32 = @splat(0);
                        var accs_hi: [2 * n_tiles]f32 = @splat(0);

                        var blk: u32 = 0;
                        while (blk < n_blocks) : (blk += 1) {
                            if (comptime gate_fmt == .q5_k) {
                                stageImmaSuperblock32(x, b, cur_op, tile_t, true, tile_start, tile_len, blk * 16);
                                asm volatile ("bar.sync 0;");
                                imma1632AccumQ5KBlockCompact(x, tile_t, tile_len, w_row0 + @as(u64, blk) * 176, w_row1 + @as(u64, blk) * 176, group_id, tid, &accs_lo, &accs_hi);
                            } else {
                                stageImmaSuperblock(x, b, cur_op, tile_t, false, tile_start, tile_len, blk * 16);
                                asm volatile ("bar.sync 0;");
                                const w_blk0 = w_row0 + @as(u64, blk) * 256;
                                const w_blk1 = w_row1 + @as(u64, blk) * 256;
                                var sub32: u32 = 0;
                                while (sub32 < 8) : (sub32 += 1) {
                                    const ws0: f32 = w_scales0[blk * 8 + sub32];
                                    const ws1: f32 = w_scales1[blk * 8 + sub32];
                                    const off_lo = @as(usize, sub32) * 32 + tid * 4;
                                    const w0 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + off_lo))).*;
                                    const w1 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + off_lo))).*;
                                    const w2 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + off_lo + 16))).*;
                                    const w3 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + off_lo + 16))).*;
                                    imma1632AccumSub32(x, tile_t, false, tile_len, sub32, group_id, tid, w0, w1, w2, w3, ws0, ws1, 0, 0, &accs_lo, &accs_hi);
                                }
                            }
                            asm volatile ("bar.sync 0;");
                        }

                        // Reuse SMEM for `hid[tile_t][32]` (`2 KiB`): gate warps write `silu(g)`, up warps multiply `u`.
                        const hid = x.staged(f32, 0);
                        if (is_up == 0) {
                            inline for (0..n_tiles) |nt| {
                                const t0: u32 = @intCast(nt * 8 + tid * 2);
                                const t1: u32 = t0 + 1;
                                if (t0 < tile_len) {
                                    const g0_lo = accs_lo[2 * nt + 0];
                                    const g0_hi = accs_hi[2 * nt + 0];
                                    hid[t0 * 32 + local_row0] = g0_lo * mathx.fastSigmoid(g0_lo);
                                    hid[t0 * 32 + local_row1] = g0_hi * mathx.fastSigmoid(g0_hi);
                                }
                                if (t1 < tile_len) {
                                    const g1_lo = accs_lo[2 * nt + 1];
                                    const g1_hi = accs_hi[2 * nt + 1];
                                    hid[t1 * 32 + local_row0] = g1_lo * mathx.fastSigmoid(g1_lo);
                                    hid[t1 * 32 + local_row1] = g1_hi * mathx.fastSigmoid(g1_hi);
                                }
                            }
                        }
                        asm volatile ("bar.sync 0;");
                        if (is_up != 0) {
                            inline for (0..n_tiles) |nt| {
                                const t0: u32 = @intCast(nt * 8 + tid * 2);
                                const t1: u32 = t0 + 1;
                                if (t0 < tile_len) {
                                    hid[t0 * 32 + local_row0] *= accs_lo[2 * nt + 0];
                                    hid[t0 * 32 + local_row1] *= accs_hi[2 * nt + 0];
                                }
                                if (t1 < tile_len) {
                                    hid[t1 * 32 + local_row0] *= accs_lo[2 * nt + 1];
                                    hid[t1 * 32 + local_row1] *= accs_hi[2 * nt + 1];
                                }
                            }
                        }
                        asm volatile ("bar.sync 0;");
                        if (x.lane < tile_len) {
                            const tok = tile_start + x.lane;
                            quantizeSub32(
                                hid + x.lane * 32,
                                b.regInts("shexp_hq", tok) + sub_in_pick_base * quant.act.words,
                                b.reg("shexp_hs", tok) + sub_in_pick_base,
                                b.regAs(i32, "shexp_hn", tok) + sub_in_pick_base,
                            );
                        }
                    }
                };
                return .{
                    .name = "shexp_gate_up_prefill",
                    .lanes = quant.float.row_lanes * per_cta,
                    .items = impl.items,
                    .run = impl.run,
                    .scratch_bytes = scratch_bytes,
                    .own_grid = true,
                };
            }

            // Fallback for `act.bits == 16`.
            const per_cta: u32 = 16;
            const tile_t: u32 = 4;
            const subs = width / quant.act.sub_elems;
            const one_bytes = prim.stagedBytes(subs);
            const one_words = one_bytes / 4;
            const word_count = subs * quant.act.words;
            const hidden_off = tile_t * one_bytes;
            const impl = struct {
                fn items(_: u32) u32 {
                    return dims.d_ff_shared * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const row = item_lane / quant.float.row_lanes;
                    const member = item_lane % quant.float.row_lanes;
                    const warp = x.lane / quant.float.row_lanes;
                    const sub_in_pick = row / quant.act.sub_elems;
                    const live = b.step().rows;
                    const gate_fmt = comptime @TypeOf(b).format("ffn_gate_shexp");
                    const up_fmt = comptime @TypeOf(b).format("ffn_up_shexp");
                    const gate_row = b.tensor("ffn_gate_shexp") + @as(u64, row) * comptime gate_fmt.deviceBytes(width, 1);
                    const up_row = b.tensor("ffn_up_shexp") + @as(u64, row) * comptime up_fmt.deviceBytes(width, 1);
                    const smem_u32 = x.staged(u32, 0);
                    const smem_f32 = x.staged(f32, 0);
                    const smem_i32 = x.staged(i32, 0);
                    const hid = x.staged(f32, hidden_off);
                    var tile_start: u32 = 0;
                    while (tile_start < live) : (tile_start += tile_t) {
                        const tile_len: u32 = @min(tile_t, live - tile_start);
                        stageOperandTile(x, b, cur_op, tile_t, tile_start, tile_len, 0, subs);
                        asm volatile ("bar.sync 0;");
                        var g_vals: [tile_t]f32 = undefined;
                        {
                            const gate_share = quant.rows.formatRowLoad(gate_fmt, gate_row, width, member);
                            inline for (0..tile_t) |t| {
                                if (t < tile_len) {
                                    const base_w = t * one_words;
                                    const g_dot = quant.rows.formatRowUse(gate_fmt, gate_row, width, gate_share, smem_u32 + base_w, smem_f32 + base_w + word_count, smem_i32 + base_w + word_count + subs, member);
                                    g_vals[t] = quant.group.warpSum(quant.float.row_lanes, g_dot);
                                }
                            }
                        }
                        {
                            const up_share = quant.rows.formatRowLoad(up_fmt, up_row, width, member);
                            inline for (0..tile_t) |t| {
                                if (t < tile_len) {
                                    const base_w = t * one_words;
                                    const u_dot = quant.rows.formatRowUse(up_fmt, up_row, width, up_share, smem_u32 + base_w, smem_f32 + base_w + word_count, smem_i32 + base_w + word_count + subs, member);
                                    const u_val = quant.group.warpSum(quant.float.row_lanes, u_dot);
                                    if (member == 0) hid[t * per_cta + warp] = (g_vals[t] * mathx.fastSigmoid(g_vals[t])) * u_val;
                                }
                            }
                        }
                        asm volatile ("bar.sync 0;");
                        if (x.lane < tile_len) {
                            const tok = tile_start + x.lane;
                            quant.act.quantizeSub(quant.rows.act_order, hid + x.lane * per_cta, b.regInts("shexp_hq", tok) + sub_in_pick * quant.act.words, &b.reg("shexp_hs", tok)[sub_in_pick], &b.regAs(i32, "shexp_hn", tok)[sub_in_pick]);
                        }
                        if (tile_start + tile_t < live) asm volatile ("bar.sync 0;");
                    }
                }
            };
            return .{
                .name = "shexp_gate_up_prefill",
                .lanes = quant.float.row_lanes * per_cta,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = hidden_off + tile_t * per_cta * 4,
                .own_grid = true,
            };
        }

        fn shexpPrefillDown() desc.Phase {
            const shexp_op: Operand = .{ .words = "shexp_hq", .scales = "shexp_hs", .sums = "shexp_hn" };
            return prefillGemm("shexp_down_prefill", "ffn_down_shexp", width, dims.d_ff_shared, shexp_op, "shexp_out");
        }

        /// Tensor-Core `IMMA.8816.S8.S8` expert-grouped routed MoE gate + up +
        /// SwiGLU + quantize (`IQ4_XS`, `256` expert slots x `16` CTAs x `4` warps
        /// = `32` output rows/CTA = 2 sub-blocks, `100 %` SM occupancy):
        /// - Preloads all 8 block headers per row ONCE via coalesced `LDG.E.128`
        ///   + warp `shfl.sync.idx` (zero header global loads inside the loop).
        /// - Streams `8 rows x 128 B` of both `gate` and `up` per warp via 4
        ///   in-flight 100%-coalesced `LDG.E.128` into XOR-swizzled bank-conflict-free
        ///   SMEM (`10.5 KiB` total), overlapping weight and activation loads.
        fn moePrefillGateUp() desc.Phase {
            if (comptime quant.act.bits == 8) {
                const per_cta: u32 = 4; // warps 0..1 = gate (32 rows), warps 2..3 = up (32 rows) -> IMMA.16832 + 0 spill!
                const tile_t: u32 = comptime if (cfg.max_rows >= 256) 32 else if (cfg.max_rows >= 128) 16 else 8;
                const n_tiles: u32 = tile_t / 8;
                const subs_ff = dims.d_ff / quant.act.sub_elems;
                const n_blocks: u32 = width / 256; // 8
                const ctas_per_exp = dims.d_ff / 32; // 16
                const act_smem_bytes: usize = 16 * tile_t * (16 + 4);
                const weight_smem_bytes: usize = per_cta * 2048; // 8192 B (2 KiB per warp: 16 rows x 128 B)
                const scratch_bytes: u32 = act_smem_bytes + weight_smem_bytes;
                comptime std.debug.assert(dims.d_ff % 32 == 0 and n_blocks == 8 and act_smem_bytes >= tile_t * 32 * 4);
                const impl = struct {
                    fn items(rows: u32) u32 {
                        const max_tiles = dims.n_expert + (rows * dims.top_k) / tile_t;
                        return max_tiles * ctas_per_exp * per_cta * quant.float.row_lanes;
                    }
                    fn run(x: anytype, b: anytype, item_lane: u32) void {
                        if (comptime builtin.cpu.arch != .nvptx64) return;
                        const cta = item_lane / (per_cta * quant.float.row_lanes);
                        const tile_slot = cta / ctas_per_exp;
                        const active_ptr = b.regInts("moe_exp_active", 0);
                        const n_active_tiles = active_ptr[0];
                        if (tile_slot >= n_active_tiles) return;

                        const meta = active_ptr[1 + tile_slot];
                        const expert = meta >> 16;
                        const k_base = meta & 0xffff;
                        const count = b.regInts("moe_exp_count", 0)[expert];
                        const offset = b.regInts("moe_exp_offset", 0)[expert];
                        const tile_len: u32 = @min(tile_t, count - k_base);

                        const cta_chunk = cta % ctas_per_exp;
                        const sub_in_pick_base = cta_chunk * 2;
                        const warp_local = x.lane / quant.float.row_lanes;
                        const member = x.lane % quant.float.row_lanes;
                        const is_up = warp_local >> 1;
                        const row_half = warp_local & 1;
                        const group_id = member >> 2;
                        const tid = member & 3;
                        const r_sub = member >> 3; // 0..3
                        const r_run = member & 7; // 0..7
                        const local_row0 = row_half * 16 + group_id;
                        const local_row1 = local_row0 + 8;
                        const warp_row0 = cta_chunk * 32 + row_half * 16;
                        const row0 = cta_chunk * 32 + local_row0;
                        const row1 = row0 + 8;

                        const gate_fmt = comptime @TypeOf(b).format("ffn_gate_exps");
                        const up_fmt = comptime @TypeOf(b).format("ffn_up_exps");
                        comptime std.debug.assert((gate_fmt == .iq4_xs and up_fmt == .iq4_xs) or (gate_fmt == .q5_k and up_fmt == .q5_k));
                        const row_stride = comptime gate_fmt.deviceBytes(width, 1);
                        const w_exp = if (is_up == 0)
                            prefillExpertRow(cfg.elastic_vram, b, "ffn_gate_exps", expert, warp_row0, dims.d_ff, row_stride)
                        else
                            prefillExpertRow(cfg.elastic_vram, b, "ffn_up_exps", expert, warp_row0, dims.d_ff, row_stride);
                        const w_row0 = if (is_up == 0)
                            prefillExpertRow(cfg.elastic_vram, b, "ffn_gate_exps", expert, row0, dims.d_ff, row_stride)
                        else
                            prefillExpertRow(cfg.elastic_vram, b, "ffn_up_exps", expert, row0, dims.d_ff, row_stride);
                        const w_row1 = if (is_up == 0)
                            prefillExpertRow(cfg.elastic_vram, b, "ffn_gate_exps", expert, row1, dims.d_ff, row_stride)
                        else
                            prefillExpertRow(cfg.elastic_vram, b, "ffn_up_exps", expert, row1, dims.d_ff, row_stride);
                        const w_space = comptime @typeInfo(@TypeOf(w_row0)).pointer.attrs.@"addrspace" orelse .generic;
                        const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
                        const items_ptr = b.regInts("moe_exp_items", 0);

                        var accs_lo: [2 * n_tiles]f32 = @splat(0);
                        var accs_hi: [2 * n_tiles]f32 = @splat(0);

                        if (comptime gate_fmt == .q5_k) {
                            var blk: u32 = 0;
                            while (blk < n_blocks) : (blk += 1) {
                                stageIndirectImmaSuperblock32(x, b, cur_op, tile_t, true, items_ptr, offset + k_base, tile_len, 0, blk * 16);
                                asm volatile ("bar.sync 0;");
                                imma1632AccumQ5KBlockCompact(x, tile_t, tile_len, w_row0 + @as(u64, blk) * 176, w_row1 + @as(u64, blk) * 176, group_id, tid, &accs_lo, &accs_hi);
                                asm volatile ("bar.sync 0;");
                            }
                        } else {
                            // Preload all 8 block headers (64 contiguous bytes/row) via coalesced `LDG.E.128`.
                            const hdr_off = @as(u64, n_blocks) * 128 + @as(u64, tid) * 16;
                            const hdrs0 = @as(Wide16, @ptrCast(@alignCast(w_row0 + hdr_off))).*;
                            const hdrs1 = @as(Wide16, @ptrCast(@alignCast(w_row1 + hdr_off))).*;

                            const w_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * 128;
                            const w_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * 512;

                            var blk: u32 = 0;
                            while (blk < n_blocks) : (blk += 1) {
                                stageIndirectImmaSuperblock(x, b, cur_op, tile_t, false, items_ptr, offset + k_base, tile_len, 0, blk * 16);
                                // Coalesced 128-byte cache-line `LDG.E.128` weight loads for 16 rows into XOR-swizzled SMEM.
                                const blk_off = @as(u64, blk) * 128 + @as(u64, r_run) * 16;
                                inline for (0..4) |g| {
                                    const lr: u32 = r_sub + @as(u32, @intCast(g)) * 4;
                                    w_smem_v4[lr * 8 + (r_run ^ (lr & 7))] = @as(Wide16, @ptrCast(@alignCast(w_exp + @as(u64, lr) * row_stride + blk_off))).*;
                                }
                                asm volatile ("bar.sync 0;");

                                const src_lane = group_id * 4 + (blk >> 1);
                                const odd = (blk & 1) != 0;
                                const h0_0 = shflIdx(if (!odd) hdrs0[0] else hdrs0[2], src_lane);
                                const h0_1 = shflIdx(if (!odd) hdrs0[1] else hdrs0[3], src_lane);
                                const h1_0 = shflIdx(if (!odd) hdrs1[0] else hdrs1[2], src_lane);
                                const h1_1 = shflIdx(if (!odd) hdrs1[1] else hdrs1[3], src_lane);
                                const delta0: f32 = @as(f16, @bitCast(@as(u16, @truncate(h0_0))));
                                const sh0: u16 = @truncate(h0_0 >> 16);
                                const delta1: f32 = @as(f16, @bitCast(@as(u16, @truncate(h1_0))));
                                const sh1: u16 = @truncate(h1_0 >> 16);

                                inline for (0..8) |run_idx| {
                                    const ls0 = ((h0_1 >> @intCast(4 * run_idx)) & 0x0f) | (((sh0 >> @intCast(2 * run_idx)) & 3) << 4);
                                    const ls1 = ((h1_1 >> @intCast(4 * run_idx)) & 0x0f) | (((sh1 >> @intCast(2 * run_idx)) & 3) << 4);
                                    const s0 = delta0 * @as(f32, @floatFromInt(@as(i32, @intCast(ls0)) - 32));
                                    const s1 = delta1 * @as(f32, @floatFromInt(@as(i32, @intCast(ls1)) - 32));
                                    const swiz_run = @as(u32, @intCast(run_idx)) ^ group_id;
                                    const qs0 = w_smem_u32[(group_id * 8 + swiz_run) * 4 + tid];
                                    const qs1 = w_smem_u32[((group_id + 8) * 8 + swiz_run) * 4 + tid];
                                    imma1632AccumSub32(
                                        x,
                                        tile_t,
                                        false,
                                        tile_len,
                                        @intCast(run_idx),
                                        group_id,
                                        tid,
                                        quant.iq4.decode4(qs0 & 0x0f0f0f0f),
                                        quant.iq4.decode4(qs1 & 0x0f0f0f0f),
                                        quant.iq4.decode4((qs0 >> 4) & 0x0f0f0f0f),
                                        quant.iq4.decode4((qs1 >> 4) & 0x0f0f0f0f),
                                        s0,
                                        s1,
                                        0,
                                        0,
                                        &accs_lo,
                                        &accs_hi,
                                    );
                                }
                                asm volatile ("bar.sync 0;");
                            }
                        }

                        const hid = x.staged(f32, 0);
                        if (is_up == 0) {
                            inline for (0..n_tiles) |nt| {
                                const t0: u32 = @intCast(nt * 8 + tid * 2);
                                const t1: u32 = t0 + 1;
                                if (t0 < tile_len) {
                                    const g0_lo = accs_lo[2 * nt + 0];
                                    const g0_hi = accs_hi[2 * nt + 0];
                                    hid[t0 * 32 + local_row0] = g0_lo * mathx.fastSigmoid(g0_lo);
                                    hid[t0 * 32 + local_row1] = g0_hi * mathx.fastSigmoid(g0_hi);
                                }
                                if (t1 < tile_len) {
                                    const g1_lo = accs_lo[2 * nt + 1];
                                    const g1_hi = accs_hi[2 * nt + 1];
                                    hid[t1 * 32 + local_row0] = g1_lo * mathx.fastSigmoid(g1_lo);
                                    hid[t1 * 32 + local_row1] = g1_hi * mathx.fastSigmoid(g1_hi);
                                }
                            }
                        }
                        asm volatile ("bar.sync 0;");
                        if (is_up != 0) {
                            inline for (0..n_tiles) |nt| {
                                const t0: u32 = @intCast(nt * 8 + tid * 2);
                                const t1: u32 = t0 + 1;
                                if (t0 < tile_len) {
                                    hid[t0 * 32 + local_row0] *= accs_lo[2 * nt + 0];
                                    hid[t0 * 32 + local_row1] *= accs_hi[2 * nt + 0];
                                }
                                if (t1 < tile_len) {
                                    hid[t1 * 32 + local_row0] *= accs_lo[2 * nt + 1];
                                    hid[t1 * 32 + local_row1] *= accs_hi[2 * nt + 1];
                                }
                            }
                        }
                        asm volatile ("bar.sync 0;");
                        if (x.lane < tile_len) {
                            const t_idx = x.lane;
                            const pk = items_ptr[offset + k_base + t_idx];
                            const tok = pk >> 3;
                            const pick = pk & 7;
                            const sub = pick * subs_ff + sub_in_pick_base;
                            quantizeSub32(
                                hid + t_idx * 32,
                                b.regInts("moe_hq", tok) + sub * quant.act.words,
                                b.reg("moe_hs", tok) + sub,
                                b.regAs(i32, "moe_hn", tok) + sub,
                            );
                        }
                    }
                };
                return .{
                    .name = "moe_gate_up_prefill",
                    .lanes = quant.float.row_lanes * per_cta,
                    .items = impl.items,
                    .run = impl.run,
                    .scratch_bytes = scratch_bytes,
                    .own_grid = true,
                };
            }

            // Fallback for `act.bits == 16`.
            const per_cta: u32 = 16;
            const tile_t: u32 = 4;
            const subs = width / quant.act.sub_elems;
            const subs_ff = dims.d_ff / quant.act.sub_elems;
            const one_bytes = prim.stagedBytes(subs);
            const one_words = one_bytes / 4;
            const word_count = subs * quant.act.words;
            const hidden_off = tile_t * one_bytes;
            const ctas_per_exp = dims.d_ff / per_cta;
            const impl = struct {
                fn items(_: u32) u32 {
                    return dims.n_expert * dims.d_ff * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const cta = item_lane / (per_cta * quant.float.row_lanes);
                    const exp_slot = cta / ctas_per_exp;
                    const n_active = b.regInts("moe_exp_active", 0)[dims.n_expert];
                    if (exp_slot >= n_active) return;
                    const expert = b.regInts("moe_exp_active", 0)[exp_slot];
                    const count = b.regInts("moe_exp_count", 0)[expert];
                    const offset = b.regInts("moe_exp_offset", 0)[expert];
                    const sub_in_pick = cta % ctas_per_exp;
                    const warp = x.lane / quant.float.row_lanes;
                    const member = x.lane % quant.float.row_lanes;
                    const row = sub_in_pick * per_cta + warp;
                    const gate_fmt = comptime @TypeOf(b).format("ffn_gate_exps");
                    const up_fmt = comptime @TypeOf(b).format("ffn_up_exps");
                    const gate_row = prefillExpertRow(cfg.elastic_vram, b, "ffn_gate_exps", expert, row, dims.d_ff, comptime gate_fmt.deviceBytes(width, 1));
                    const up_row = prefillExpertRow(cfg.elastic_vram, b, "ffn_up_exps", expert, row, dims.d_ff, comptime up_fmt.deviceBytes(width, 1));
                    const smem_u32 = x.staged(u32, 0);
                    const smem_f32 = x.staged(f32, 0);
                    const smem_i32 = x.staged(i32, 0);
                    const hid = x.staged(f32, hidden_off);
                    const items_ptr = b.regInts("moe_exp_items", 0);
                    var k_base: u32 = 0;
                    while (k_base < count) : (k_base += tile_t) {
                        const tile_len: u32 = @min(tile_t, count - k_base);
                        stageIndirectOperandTile(x, b, cur_op, items_ptr, offset + k_base, tile_len, 0, subs);
                        asm volatile ("bar.sync 0;");
                        var g_vals: [tile_t]f32 = @splat(0);
                        {
                            const gate_share = quant.rows.formatRowLoad(gate_fmt, gate_row, width, member);
                            inline for (0..tile_t) |t| {
                                if (t < tile_len) {
                                    const base_w = t * one_words;
                                    const g_dot = quant.rows.formatRowUse(gate_fmt, gate_row, width, gate_share, smem_u32 + base_w, smem_f32 + base_w + word_count, smem_i32 + base_w + word_count + subs, member);
                                    g_vals[t] = quant.group.warpSum(quant.float.row_lanes, g_dot);
                                }
                            }
                        }
                        {
                            const up_share = quant.rows.formatRowLoad(up_fmt, up_row, width, member);
                            inline for (0..tile_t) |t| {
                                if (t < tile_len) {
                                    const base_w = t * one_words;
                                    const u_dot = quant.rows.formatRowUse(up_fmt, up_row, width, up_share, smem_u32 + base_w, smem_f32 + base_w + word_count, smem_i32 + base_w + word_count + subs, member);
                                    const u_val = quant.group.warpSum(quant.float.row_lanes, u_dot);
                                    if (member == 0) hid[t * per_cta + warp] = (g_vals[t] * mathx.fastSigmoid(g_vals[t])) * u_val;
                                }
                            }
                        }
                        asm volatile ("bar.sync 0;");
                        if (x.lane < tile_len) {
                            const pk = items_ptr[offset + k_base + x.lane];
                            const tok = pk >> 3;
                            const pick = pk & 7;
                            const sub = pick * subs_ff + sub_in_pick;
                            quant.act.quantizeSub(quant.rows.act_order, hid + x.lane * per_cta, b.regInts("moe_hq", tok) + sub * quant.act.words, &b.reg("moe_hs", tok)[sub], &b.regAs(i32, "moe_hn", tok)[sub]);
                        }
                        if (k_base + tile_t < count) asm volatile ("bar.sync 0;");
                    }
                }
            };
            return .{
                .name = "moe_gate_up_prefill",
                .lanes = quant.float.row_lanes * per_cta,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = hidden_off + tile_t * per_cta * 4,
                .own_grid = true,
            };
        }

        /// Tensor-Core `IMMA.8816.S8.S8` expert-grouped routed MoE down
        /// projection (`Q4_K`, `K = 512` = 2 super-blocks, `per_cta = 4` warps
        /// = `32` rows/CTA -> only `64` CTAs/expert = 8x fewer CTAs, `tile_t = 8`
        /// in `3 KiB` SMEM, ~34 regs, `STACK: 0`, zero `warpSum` shuffles).
        fn moePrefillDown() desc.Phase {
            const subs_ff = dims.d_ff / quant.act.sub_elems;
            const moe_op: Operand = .{ .words = "moe_hq", .scales = "moe_hs", .sums = "moe_hn" };

            if (comptime quant.act.bits == 8) {
                const per_cta: u32 = 4; // 4 warps x 16 rows = 64 rows/CTA -> 32 CTAs/expert (IMMA.16832!)
                const tile_t: u32 = comptime if (cfg.max_rows >= 256) 32 else if (cfg.max_rows >= 128) 16 else 8;
                const n_tiles: u32 = tile_t / 8;
                const n_blocks: u32 = dims.d_ff / 256; // 2
                const ctas_per_exp = width / (per_cta * 16);
                const act_smem_bytes: usize = 16 * tile_t * (16 + 4 + 4);
                const weight_smem_bytes: usize = per_cta * 2048; // 8192 B (2 KiB ql per warp: 16 rows x 128 B)
                const scratch_bytes: u32 = act_smem_bytes + weight_smem_bytes;
                comptime std.debug.assert(width % (per_cta * 16) == 0 and dims.d_ff % 256 == 0);
                const impl = struct {
                    fn items(rows: u32) u32 {
                        const max_tiles = dims.n_expert + (rows * dims.top_k) / tile_t;
                        return max_tiles * ctas_per_exp * per_cta * quant.float.row_lanes;
                    }
                    fn run(x: anytype, b: anytype, item_lane: u32) void {
                        if (comptime builtin.cpu.arch != .nvptx64) return;
                        const cta = item_lane / (per_cta * quant.float.row_lanes);
                        const tile_slot = cta / ctas_per_exp;
                        const active_ptr = b.regInts("moe_exp_active", 0);
                        const n_active_tiles = active_ptr[0];
                        if (tile_slot >= n_active_tiles) return;

                        const meta = active_ptr[1 + tile_slot];
                        const expert = meta >> 16;
                        const k_base = meta & 0xffff;
                        const count = b.regInts("moe_exp_count", 0)[expert];
                        const offset = b.regInts("moe_exp_offset", 0)[expert];
                        const tile_len: u32 = @min(tile_t, count - k_base);

                        const warp_local = x.lane / quant.float.row_lanes;
                        const member = x.lane % quant.float.row_lanes;
                        const group_id = member >> 2;
                        const tid = member & 3;
                        const r_sub = member >> 3; // 0..3
                        const r_run = member & 7; // 0..7
                        const warp_row0 = (cta % ctas_per_exp) * (per_cta * 16) + warp_local * 16;
                        const row0 = warp_row0 + group_id;
                        const row1 = row0 + 8;

                        const down_fmt = comptime @TypeOf(b).format("ffn_down_exps");
                        comptime std.debug.assert(down_fmt == .q4_k or down_fmt == .q5_k);
                        const row_stride = comptime down_fmt.deviceBytes(dims.d_ff, 1);
                        const down_exp = prefillExpertRow(cfg.elastic_vram, b, "ffn_down_exps", expert, warp_row0, width, row_stride);
                        const down_row0 = prefillExpertRow(cfg.elastic_vram, b, "ffn_down_exps", expert, row0, width, row_stride);
                        const down_row1 = prefillExpertRow(cfg.elastic_vram, b, "ffn_down_exps", expert, row1, width, row_stride);
                        const w_space = comptime @typeInfo(@TypeOf(down_row0)).pointer.attrs.@"addrspace" orelse .generic;
                        const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
                        const items_ptr = b.regInts("moe_exp_items", 0);

                        var accs_lo: [2 * n_tiles]f32 = @splat(0);
                        var accs_hi: [2 * n_tiles]f32 = @splat(0);

                        if (comptime down_fmt == .q5_k) {
                            var blk: u32 = 0;
                            while (blk < n_blocks) : (blk += 1) {
                                stageIndirectImmaSuperblock32(x, b, moe_op, tile_t, true, items_ptr, offset + k_base, tile_len, subs_ff, blk * 16);
                                asm volatile ("bar.sync 0;");
                                imma1632AccumQ5KBlockCompact(x, tile_t, tile_len, down_row0 + @as(u64, blk) * 176, down_row1 + @as(u64, blk) * 176, group_id, tid, &accs_lo, &accs_hi);
                                if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;");
                            }
                        } else {
                            const q_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * 128;
                            const q_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * 512;

                            var blk: u32 = 0;
                            while (blk < n_blocks) : (blk += 1) {
                                stageIndirectImmaSuperblock(x, b, moe_op, tile_t, true, items_ptr, offset + k_base, tile_len, subs_ff, blk * 16);
                                const blk_off = @as(u64, blk) * 128 + @as(u64, r_run) * 16;
                                inline for (0..4) |g| {
                                    const lr: u32 = r_sub + @as(u32, @intCast(g)) * 4;
                                    const qw = @as(Wide16, @ptrCast(@alignCast(down_exp + @as(u64, lr) * row_stride + blk_off))).*;
                                    q_smem_v4[lr * 8 + (r_run ^ (lr & 7))] = qw;
                                }
                                asm volatile ("bar.sync 0;");

                                const hdr0 = @as(Wide16, @ptrCast(@alignCast(down_row0 + 128 * n_blocks + @as(u64, blk) * 16))).*;
                                const hdr1 = @as(Wide16, @ptrCast(@alignCast(down_row1 + 128 * n_blocks + @as(u64, blk) * 16))).*;
                                inline for (0..8) |sub32| {
                                    const f0 = quant.k_quants.decodeHeaderK4(hdr0, @intCast(sub32));
                                    const f1 = quant.k_quants.decodeHeaderK4(hdr1, @intCast(sub32));
                                    const swiz_c = @as(u32, @intCast(sub32)) ^ group_id;
                                    const base_w0 = (group_id * 8 + swiz_c) * 4 + (tid & 1);
                                    const base_w1 = ((group_id + 8) * 8 + swiz_c) * 4 + (tid & 1);
                                    const ql0_lo = q_smem_u32[base_w0];
                                    const ql0_hi = q_smem_u32[base_w0 + 2];
                                    const ql1_lo = q_smem_u32[base_w1];
                                    const ql1_hi = q_smem_u32[base_w1 + 2];
                                    const w_a0 = if ((tid & 2) != 0) (ql0_lo >> 4) & 0x0f0f0f0f else ql0_lo & 0x0f0f0f0f;
                                    const w_a1 = if ((tid & 2) != 0) (ql1_lo >> 4) & 0x0f0f0f0f else ql1_lo & 0x0f0f0f0f;
                                    const w_a2 = if ((tid & 2) != 0) (ql0_hi >> 4) & 0x0f0f0f0f else ql0_hi & 0x0f0f0f0f;
                                    const w_a3 = if ((tid & 2) != 0) (ql1_hi >> 4) & 0x0f0f0f0f else ql1_hi & 0x0f0f0f0f;
                                    imma1632AccumSub32(x, tile_t, true, tile_len, @intCast(sub32), group_id, tid, w_a0, w_a1, w_a2, w_a3, f0.scale, f1.scale, f0.min, f1.min, &accs_lo, &accs_hi);
                                }
                                if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;");
                            }
                        }

                        inline for (0..n_tiles) |nt| {
                            const t0: u32 = @intCast(nt * 8 + tid * 2);
                            const t1: u32 = t0 + 1;
                            if (t0 < tile_len) {
                                const pk = items_ptr[offset + k_base + t0];
                                b.reg("moe_down", pk >> 3)[(pk & 7) * width + row0] = accs_lo[2 * nt + 0];
                                b.reg("moe_down", pk >> 3)[(pk & 7) * width + row1] = accs_hi[2 * nt + 0];
                            }
                            if (t1 < tile_len) {
                                const pk = items_ptr[offset + k_base + t1];
                                b.reg("moe_down", pk >> 3)[(pk & 7) * width + row0] = accs_lo[2 * nt + 1];
                                b.reg("moe_down", pk >> 3)[(pk & 7) * width + row1] = accs_hi[2 * nt + 1];
                            }
                        }
                    }
                };
                return .{
                    .name = "moe_down_prefill",
                    .lanes = quant.float.row_lanes * per_cta,
                    .items = impl.items,
                    .run = impl.run,
                    .scratch_bytes = scratch_bytes,
                    .own_grid = true,
                };
            }

            // Fallback for `act.bits == 16`.
            const per_cta: u32 = 8;
            const tile_t: u32 = 4;
            const one_bytes = prim.stagedBytes(subs_ff);
            const one_words = one_bytes / 4;
            const word_count = subs_ff * quant.act.words;
            const ctas_per_exp = width / per_cta;
            const impl = struct {
                fn items(_: u32) u32 {
                    return dims.n_expert * width * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const cta = item_lane / (per_cta * quant.float.row_lanes);
                    const exp_slot = cta / ctas_per_exp;
                    const n_active = b.regInts("moe_exp_active", 0)[dims.n_expert];
                    if (exp_slot >= n_active) return;
                    const expert = b.regInts("moe_exp_active", 0)[exp_slot];
                    const count = b.regInts("moe_exp_count", 0)[expert];
                    const offset = b.regInts("moe_exp_offset", 0)[expert];
                    const warp = x.lane / quant.float.row_lanes;
                    const member = x.lane % quant.float.row_lanes;
                    const row = (cta % ctas_per_exp) * per_cta + warp;
                    const down_fmt = comptime @TypeOf(b).format("ffn_down_exps");
                    const down_row = prefillExpertRow(cfg.elastic_vram, b, "ffn_down_exps", expert, row, width, comptime down_fmt.deviceBytes(dims.d_ff, 1));
                    const down_share = quant.rows.formatRowLoad(down_fmt, down_row, dims.d_ff, member);
                    const smem_u32 = x.staged(u32, 0);
                    const smem_f32 = x.staged(f32, 0);
                    const smem_i32 = x.staged(i32, 0);
                    const items_ptr = b.regInts("moe_exp_items", 0);
                    var k_base: u32 = 0;
                    while (k_base < count) : (k_base += tile_t) {
                        const tile_len: u32 = @min(tile_t, count - k_base);
                        stageIndirectOperandTile(x, b, moe_op, items_ptr, offset + k_base, tile_len, subs_ff, subs_ff);
                        asm volatile ("bar.sync 0;");
                        var t: u32 = 0;
                        while (t < tile_len) : (t += 1) {
                            const base_w = t * one_words;
                            const dot = quant.rows.formatRowUse(down_fmt, down_row, dims.d_ff, down_share, smem_u32 + base_w, smem_f32 + base_w + word_count, smem_i32 + base_w + word_count + subs_ff, member);
                            const total = quant.group.warpSum(quant.float.row_lanes, dot);
                            if (member == 0) {
                                const pk = items_ptr[offset + k_base + t];
                                b.reg("moe_down", pk >> 3)[(pk & 7) * width + row] = total;
                            }
                        }
                        if (k_base + tile_t < count) asm volatile ("bar.sync 0;");
                    }
                }
            };
            return .{
                .name = "moe_down_prefill",
                .lanes = quant.float.row_lanes * per_cta,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = tile_t * one_bytes,
                .own_grid = true,
            };
        }

        /// Fused routed MoE weighted sum + gated shared expert + HC post-combine
        /// into `res_hc` (`live * (width / 4)` threads, `LDG.E.128` / `STG.E.128`).
        fn moeCombinePrefill() desc.Phase {
            const V4 = @Vector(4, f32);
            const width_v4: u32 = width / 4;
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * width_v4;
                }
                fn run(_: anytype, b: anytype, item: u32) void {
                    const token = item / width_v4;
                    const col = (item % width_v4) * 4;
                    const weights = b.reg("moe_weights", token);
                    const down = b.reg("moe_down", token);
                    const d_space = comptime @typeInfo(@TypeOf(down)).pointer.attrs.@"addrspace" orelse .generic;
                    var acc: V4 = @splat(0);
                    inline for (0..dims.top_k) |pick| {
                        const dv = @as(*align(16) addrspace(d_space) const V4, @ptrCast(@alignCast(down + pick * width + col))).*;
                        acc = @mulAdd(V4, dv, @splat(weights[pick]), acc);
                    }
                    const shexp_g: V4 = @splat(mathx.fastSigmoid(b.reg("shexp_g_logit", token)[0]));
                    const shexp_ptr = b.reg("shexp_out", token) + col;
                    const s_space = comptime @typeInfo(@TypeOf(shexp_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                    const sv = @as(*align(16) addrspace(s_space) const V4, @ptrCast(@alignCast(shexp_ptr))).*;
                    const ffn_val = @mulAdd(V4, sv, shexp_g, acc);
                    const inject = b.regEntry("hc_inject", token, 1);
                    const res = b.reg("res_hc", token);
                    const r_space = comptime @typeInfo(@TypeOf(res)).pointer.attrs.@"addrspace" orelse .generic;
                    inline for (0..dims.hc_mult) |stream| {
                        const rp = @as(*align(16) addrspace(r_space) V4, @ptrCast(@alignCast(res + stream * width + col)));
                        const scale: V4 = @splat(2.0 * mathx.fastSigmoid(inject[stream]));
                        rp.* = @mulAdd(V4, ffn_val, scale, rp.*);
                    }
                }
            };
            return .{
                .name = "moe_combine_prefill",
                .lanes = 128,
                .items = impl.items,
                .run = impl.run,
                .own_grid = true,
            };
        }
    };
}
