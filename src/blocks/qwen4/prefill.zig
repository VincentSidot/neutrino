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

/// Number of FlashDecoding splits used during batched prefill (`4` splits
/// gives 2048 balanced CTAs at r=256 while cutting `qsa_flash_out` VRAM by 8x vs decode).
pub const qsa_prefill_splits: u32 = 4;

/// Registers allocated by `qwen4_prefill` (~700 KiB/row -> ~22 MiB at 32 rows,
/// ~45 MiB at 64 rows; omits `logits` and Level-0-only QSA score buffers).
pub fn registers(comptime dims: family.Dims, comptime max_ctx: u32, comptime max_slots: u32) []const desc.Register {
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
    return multi_regs ++ &[_]desc.Register{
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
        .{ .name = "hc_xn", .width = hc_dim, .depth = 2 },
        .{ .name = "hc_xnq", .width = hc_dim / sub * words },
        .{ .name = "hc_xns", .width = hc_dim / sub },
        .{ .name = "hc_xnn", .width = hc_dim / sub },
        .{ .name = "hc_lo_inject_part", .width = 4 * (dims.hc_low_rank + dims.hc_mult) },
        .{ .name = "hc_loq", .width = dims.hc_low_rank / sub * words },
        .{ .name = "hc_los", .width = dims.hc_low_rank / sub },
        .{ .name = "hc_lon", .width = dims.hc_low_rank / sub },
        .{ .name = "hc_inject", .width = dims.hc_mult, .depth = 2 },
        .{ .name = "cur", .width = width, .depth = 2 },
        .{ .name = "cur_q", .width = width / sub * words },
        .{ .name = "cur_s", .width = width / sub },
        .{ .name = "cur_n", .width = width / sub },
        // DeltaNet scratch.
        .{ .name = "gdn_qkvz", .width = qkvz_rows },
        .{ .name = "gdn_conv_silu", .width = conv_ch },
        .{ .name = "gdn_q", .width = dims.ssm_n_group * dims.ssm_state_size },
        .{ .name = "gdn_k", .width = dims.ssm_n_group * dims.ssm_state_size },
        .{ .name = "gdn_ba", .width = 2 * dims.ssm_dt_rank },
        .{ .name = "gdn_beta", .width = dims.ssm_dt_rank },
        .{ .name = "gdn_gate", .width = dims.ssm_dt_rank },
        .{ .name = "gdn_attn_out", .width = dims.ssm_d_inner },
        .{ .name = "gdn_final_q", .width = dims.ssm_d_inner / sub * words },
        .{ .name = "gdn_final_s", .width = dims.ssm_d_inner / sub },
        .{ .name = "gdn_final_n", .width = dims.ssm_d_inner / sub },
        // QSA scratch (4 splits -> 8x smaller `qsa_flash_out` than decode, balanced waves).
        .{ .name = "qsa_q_full", .width = q_full_rows },
        .{ .name = "qsa_q", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_gate", .width = dims.n_head * dims.head_dim },
        .{ .name = "qsa_k_raw", .width = dims.n_kv_head * dims.head_dim },
        .{ .name = "qsa_k", .width = dims.n_kv_head * dims.head_dim },
        .{ .name = "qsa_v", .width = dims.n_kv_head * dims.head_dim },
        .{ .name = "qsa_idx_k_raw", .width = dims.indexer_dim },
        .{ .name = "qsa_idx_q_raw", .width = dims.indexer_heads * dims.indexer_dim },
        .{ .name = "qsa_idx_q", .width = dims.indexer_heads * dims.indexer_dim },
        .{ .name = "qsa_sel_count", .width = 1 },
        .{ .name = "qsa_idx_scores", .width = max_ctx / dims.compress_ratio },
        .{ .name = "qsa_sel_cells", .width = dims.indexer_top_k + dims.compress_ratio - 1 },
        .{ .name = "qsa_flash_out", .width = qsa_prefill_splits * dims.n_head * dims.head_dim },
        .{ .name = "qsa_flash_ml", .width = qsa_prefill_splits * dims.n_head * 2 },
        .{ .name = "qsa_gated_q", .width = dims.n_head * dims.head_dim / sub * words },
        .{ .name = "qsa_gated_s", .width = dims.n_head * dims.head_dim / sub },
        .{ .name = "qsa_gated_n", .width = dims.n_head * dims.head_dim / sub },
        .{ .name = "block_out_part", .width = 2 * width },
        // MoE scratch (expert-grouped batched routing).
        .{ .name = "moe_logits", .width = dims.n_expert },
        .{ .name = "moe_topk", .width = dims.top_k },
        .{ .name = "moe_weights", .width = dims.top_k },
        .{ .name = "moe_exp_count", .width = dims.n_expert },
        .{ .name = "moe_exp_offset", .width = dims.n_expert },
        .{ .name = "moe_exp_active", .width = dims.n_expert + 1 },
        .{ .name = "moe_exp_items", .width = dims.top_k },
        .{ .name = "moe_hq", .width = dims.top_k * dims.d_ff / sub * words },
        .{ .name = "moe_hs", .width = dims.top_k * dims.d_ff / sub },
        .{ .name = "moe_hn", .width = dims.top_k * dims.d_ff / sub },
        .{ .name = "moe_down", .width = dims.top_k * width },
        // Shared expert scratch.
        .{ .name = "shexp_hq", .width = dims.d_ff_shared / sub * words },
        .{ .name = "shexp_hs", .width = dims.d_ff_shared / sub },
        .{ .name = "shexp_hn", .width = dims.d_ff_shared / sub },
        .{ .name = "shexp_out", .width = width },
        .{ .name = "shexp_g_logit", .width = 1 },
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
        // `Q5_K` wide matrices (`gdn_qkvz`, `12288x2048`) win big from `IMMA.16816` (`tile_t = 32`)
        // + coalesced `LDG.E.128` SMEM streaming; `Q8_0` wide matrices (`qsa_q`, `8192x2048`)
        // prefer `tile_t = 64` (`M = 8`) to halve HBM weight reads!
        const is_wide_q5 = comptime (out_rows >= 12288);
        const grid_tokens = comptime (out_rows <= 2048);
        const use_m16 = comptime (is_wide_q5 or grid_tokens);
        const tile_t: u32 = comptime if (out_rows <= 64) 8 else if (grid_tokens) 16 else if (use_m16) 32 else 64;
        const n_tiles: u32 = tile_t / 8;
        const rows_per_warp: u32 = if (use_m16) 16 else 8;
        const n_warps: u32 = out_rows / rows_per_warp;
        const per_cta: u32 = comptime if (n_warps >= 256 and n_warps % 4 == 0)
            4
        else if (n_warps >= 64 and n_warps % 2 == 0)
            2
        else
            1;
        const n_blocks: u32 = elems / 256;
        const act_smem_bytes: u32 = 16 * tile_t * (16 + 4 + 4);
        // Reserve `rows_per_warp * 128 B` per warp for coalesced Q5_K `qs` SMEM staging.
        const weight_smem_bytes: u32 = per_cta * rows_per_warp * 128;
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
                const warp_global = item_lane / quant.float.row_lanes;
                const warp_local = x.lane / quant.float.row_lanes;
                const member = item_lane % quant.float.row_lanes;
                const tok_tile: u32 = if (comptime grid_tokens) warp_global / n_warps else 0;
                const row_warp: u32 = if (comptime grid_tokens) warp_global % n_warps else warp_global;
                const group_id = member >> 2;
                const tid = member & 3;
                const r_sub = member >> 3; // 0..3
                const r_run = member & 7; // 0..7
                const warp_row0 = row_warp * rows_per_warp;
                const row0 = warp_row0 + group_id;
                const row1 = row0 + 8;
                const live = b.step().rows;
                const fmt = comptime @TypeOf(b).format(field);
                const need_sums = comptime (fmt == .q5_k);
                const row_stride = comptime fmt.deviceBytes(elems, 1);
                const tensor_base = b.tensor(field);
                const warp_base = tensor_base + @as(u64, warp_row0) * row_stride;
                const row0_ptr = tensor_base + @as(u64, row0) * row_stride;
                const row1_ptr = if (comptime use_m16) tensor_base + @as(u64, row1) * row_stride else row0_ptr;
                const w_space = comptime @typeInfo(@TypeOf(row0_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
                const U32Const = *align(4) addrspace(w_space) const u32;

                const qs_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * (rows_per_warp * 8);
                const qs_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * (rows_per_warp * 32);

                var tile_start: u32 = if (comptime grid_tokens) tok_tile * tile_t else 0;
                const tile_end: u32 = if (comptime grid_tokens) @min(live, tile_start + tile_t) else live;
                while (tile_start < tile_end) : (tile_start += tile_t) {
                    const tile_len: u32 = @min(tile_t, tile_end - tile_start);
                    var accs_lo: [2 * n_tiles]f32 = @splat(0);
                    var accs_hi: if (use_m16) [2 * n_tiles]f32 else void = if (comptime use_m16) @splat(0) else @as(void, {});

                    var blk: u32 = 0;
                    while (blk < n_blocks) : (blk += 1) {
                        stageImmaSuperblock(x, b, op, tile_t, need_sums, tile_start, tile_len, blk * 16);

                        if (comptime fmt == .q5_k) {
                            const qs_off = @as(u64, blk) * 176 + 48 + @as(u64, r_run) * 16;
                            const n_groups: usize = if (comptime use_m16) 4 else 2;
                            inline for (0..n_groups) |g| {
                                const lr: u32 = r_sub + @as(u32, @intCast(g)) * 4;
                                const qw = @as(Wide16, @ptrCast(@alignCast(warp_base + @as(u64, lr) * row_stride + qs_off))).*;
                                qs_smem_v4[lr * 8 + (r_run ^ (lr & 7))] = qw;
                            }
                        }
                        asm volatile ("bar.sync 0;");

                        if (comptime fmt == .q8_0) {
                            const w_blk0 = row0_ptr + @as(u64, blk) * 256;
                            const scales0_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row0_ptr + elems));
                            if (comptime use_m16) {
                                const w_blk1 = row1_ptr + @as(u64, blk) * 256;
                                const scales1_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row1_ptr + elems));
                                inline for (0..8) |sub32| {
                                    const ws0: f32 = scales0_f16[blk * 8 + sub32];
                                    const ws1: f32 = scales1_f16[blk * 8 + sub32];
                                    inline for (0..2) |half| {
                                        const sub: u32 = @intCast(sub32 * 2 + half);
                                        const w_a0 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + @as(usize, sub) * 16 + tid * 4))).*;
                                        const w_a1 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + @as(usize, sub) * 16 + tid * 4))).*;
                                        imma16AccumSub(x, tile_t, false, sub, group_id, tid, w_a0, w_a1, ws0, ws1, 0, 0, &accs_lo, &accs_hi);
                                    }
                                }
                            } else {
                                inline for (0..8) |sub32| {
                                    const ws0: f32 = scales0_f16[blk * 8 + sub32];
                                    inline for (0..2) |half| {
                                        const sub: u32 = @intCast(sub32 * 2 + half);
                                        const w_a0 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + @as(usize, sub) * 16 + tid * 4))).*;
                                        immaAccumSub(x, tile_t, false, sub, group_id, tid, w_a0, ws0, 0, &accs_lo);
                                    }
                                }
                            }
                        } else if (comptime fmt == .q5_k) {
                            const base0 = row0_ptr + @as(u64, blk) * 176;
                            const header0 = @as(Wide16, @ptrCast(@alignCast(base0))).*;
                            const qh0_lo = @as(U32Const, @ptrCast(@alignCast(base0 + 16 + tid * 4))).*;
                            const qh0_hi = @as(U32Const, @ptrCast(@alignCast(base0 + 32 + tid * 4))).*;

                            if (comptime use_m16) {
                                const base1 = row1_ptr + @as(u64, blk) * 176;
                                const header1 = @as(Wide16, @ptrCast(@alignCast(base1))).*;
                                const qh1_lo = @as(U32Const, @ptrCast(@alignCast(base1 + 16 + tid * 4))).*;
                                const qh1_hi = @as(U32Const, @ptrCast(@alignCast(base1 + 32 + tid * 4))).*;
                                inline for (0..8) |sub32| {
                                    const f0 = quant.k_quants.decodeHeaderK4(header0, @intCast(sub32));
                                    const f1 = quant.k_quants.decodeHeaderK4(header1, @intCast(sub32));
                                    const pair: u32 = @intCast(sub32 >> 1);
                                    const is_hi = (sub32 & 1) != 0;
                                    const qh_shift: u5 = @intCast(sub32);
                                    inline for (0..2) |lane_half| {
                                        const sub: u32 = @intCast(sub32 * 2 + lane_half);
                                        const run_idx: u32 = pair * 2 + @as(u32, @intCast(lane_half));
                                        const swiz: u32 = run_idx ^ group_id;
                                        const nibs0 = qs_smem_u32[(group_id * 8 + swiz) * 4 + tid];
                                        const nibs1 = qs_smem_u32[((group_id + 8) * 8 + swiz) * 4 + tid];
                                        const qh0 = if (lane_half == 0) qh0_lo else qh0_hi;
                                        const qh1 = if (lane_half == 0) qh1_lo else qh1_hi;
                                        const low0 = if (is_hi) (nibs0 >> 4) & 0x0f0f0f0f else nibs0 & 0x0f0f0f0f;
                                        const low1 = if (is_hi) (nibs1 >> 4) & 0x0f0f0f0f else nibs1 & 0x0f0f0f0f;
                                        const high0 = ((qh0 >> qh_shift) & 0x01010101) << 4;
                                        const high1 = ((qh1 >> qh_shift) & 0x01010101) << 4;
                                        imma16AccumSub(x, tile_t, true, sub, group_id, tid, low0 | high0, low1 | high1, f0.scale, f1.scale, f0.min, f1.min, &accs_lo, &accs_hi);
                                    }
                                }
                            } else {
                                inline for (0..8) |sub32| {
                                    const f0 = quant.k_quants.decodeHeaderK4(header0, @intCast(sub32));
                                    const pair: u32 = @intCast(sub32 >> 1);
                                    const is_hi = (sub32 & 1) != 0;
                                    const qh_shift: u5 = @intCast(sub32);
                                    inline for (0..2) |lane_half| {
                                        const sub: u32 = @intCast(sub32 * 2 + lane_half);
                                        const run_idx: u32 = pair * 2 + @as(u32, @intCast(lane_half));
                                        const swiz: u32 = run_idx ^ group_id;
                                        const nibs0 = qs_smem_u32[(group_id * 8 + swiz) * 4 + tid];
                                        const qh0 = if (lane_half == 0) qh0_lo else qh0_hi;
                                        const low0 = if (is_hi) (nibs0 >> 4) & 0x0f0f0f0f else nibs0 & 0x0f0f0f0f;
                                        const high0 = ((qh0 >> qh_shift) & 0x01010101) << 4;
                                        immaAccumSub(x, tile_t, true, sub, group_id, tid, low0 | high0, f0.scale, f0.min, &accs_lo);
                                    }
                                }
                            }
                        } else @compileError("prefillGemm IMMA unsupported format " ++ @tagName(fmt));

                        if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;");
                    }

                    inline for (0..n_tiles) |nt| {
                        const t0: u32 = @intCast(nt * 8 + tid * 2);
                        const t1: u32 = t0 + 1;
                        if (t0 < tile_len) {
                            b.reg(out_reg, tile_start + t0)[row0] = accs_lo[2 * nt + 0];
                            if (comptime use_m16) b.reg(out_reg, tile_start + t0)[row1] = accs_hi[2 * nt + 0];
                        }
                        if (t1 < tile_len) {
                            b.reg(out_reg, tile_start + t1)[row0] = accs_lo[2 * nt + 1];
                            if (comptime use_m16) b.reg(out_reg, tile_start + t1)[row1] = accs_hi[2 * nt + 1];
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
        const use_m16 = false;
        const grid_tokens = comptime (out_rows < 1024);
        const tile_t: u32 = comptime if (grid_tokens) 16 else 64;
        const n_tiles: u32 = tile_t / 8;
        const rows_per_warp: u32 = if (use_m16) 16 else 8;
        const raw_warps: u32 = (out_rows + rows_per_warp - 1) / rows_per_warp;
        const per_cta: u32 = 2;
        const warps_per_split: u32 = ((raw_warps + per_cta - 1) / per_cta) * per_cta;
        const split_warps: u32 = splits * warps_per_split;
        const n_blocks: u32 = slice_elems / 256; // 8
        const act_smem_bytes: u32 = 16 * tile_t * (16 + 4);
        const coalesced_q8 = comptime (!grid_tokens and out_rows % (per_cta * rows_per_warp) == 0);
        const weight_smem_bytes: u32 = if (coalesced_q8) per_cta * rows_per_warp * 128 else 0;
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
                const warp_global = item_lane / quant.float.row_lanes;
                const member = item_lane % quant.float.row_lanes;
                const warp_local = x.lane / quant.float.row_lanes;
                const tok_tile: u32 = if (comptime grid_tokens) warp_global / split_warps else 0;
                const rem_warp: u32 = if (comptime grid_tokens) warp_global % split_warps else warp_global;
                const split = rem_warp / warps_per_split;
                const row_warp = rem_warp % warps_per_split;
                const group_id = member >> 2;
                const tid = member & 3;
                const r_sub = member >> 3;
                const r_run = member & 7;
                const warp_row0 = row_warp * rows_per_warp;
                const raw_row = warp_row0 + group_id;
                const row = @min(raw_row, out_rows - 1);
                const row1 = if (comptime use_m16) @min(raw_row + 8, out_rows - 1) else row;
                const live = b.step().rows;

                const fmt = comptime @TypeOf(b).format(field);
                comptime std.debug.assert(fmt == .q8_0);
                const row_stride = comptime fmt.deviceBytes(total_elems, 1);
                const row_ptr = b.tensor(field) + @as(u64, row) * row_stride;
                const row1_ptr = if (comptime use_m16) b.tensor(field) + @as(u64, row1) * row_stride else row_ptr;
                const w_exp = b.tensor(field) + @as(u64, warp_row0) * row_stride + @as(u64, split) * slice_elems;
                const w_ptr = row_ptr + @as(u64, split) * slice_elems;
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
                    var accs_hi: if (use_m16) [2 * n_tiles]f32 else void = if (comptime use_m16) @splat(0) else @as(void, {});

                    var blk: u32 = 0;
                    while (blk < n_blocks) : (blk += 1) {
                        stageImmaSuperblock(x, b, op, tile_t, false, tile_start, tile_len, split * slice_subs + blk * 16);
                        asm volatile ("bar.sync 0;");
                        if (comptime coalesced_q8 and (row_stride % 16 == 0)) {
                            const w_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * (rows_per_warp * 8);
                            const w_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * (rows_per_warp * 32);
                            var half128: u32 = 0;
                            while (half128 < 2) : (half128 += 1) {
                                const blk_off = @as(u64, blk) * 256 + @as(u64, half128) * 128 + @as(u64, r_run) * 16;
                                const n_groups: usize = if (comptime use_m16) 4 else 2;
                                inline for (0..n_groups) |g| {
                                    const lr: u32 = r_sub + @as(u32, @intCast(g)) * 4;
                                    const qw = @as(Wide16, @ptrCast(@alignCast(w_exp + @as(u64, lr) * row_stride + blk_off))).*;
                                    w_smem_v4[lr * 8 + (r_run ^ (lr & 7))] = qw;
                                }
                                asm volatile ("bar.warp.sync 0xffffffff;");
                                var s32: u32 = 0;
                                while (s32 < 4) : (s32 += 1) {
                                    const sub32: u32 = half128 * 4 + s32;
                                    const w_scale: f32 = scales_f16[blk * 8 + sub32];
                                    const w_scale1: f32 = if (comptime use_m16) scales1_f16[blk * 8 + sub32] else 0;
                                    inline for (0..2) |half| {
                                        const sub_in_h: u32 = s32 * 2 + @as(u32, @intCast(half));
                                        const sub: u32 = half128 * 8 + sub_in_h;
                                        const swiz = sub_in_h ^ group_id;
                                        const w_a = w_smem_u32[(group_id * 8 + swiz) * 4 + tid];
                                        if (comptime use_m16) {
                                            const w_a1 = w_smem_u32[((group_id + 8) * 8 + swiz) * 4 + tid];
                                            imma16AccumSub(x, tile_t, false, sub, group_id, tid, w_a, w_a1, w_scale, w_scale1, 0, 0, &accs, &accs_hi);
                                        } else {
                                            immaAccumSub(x, tile_t, false, sub, group_id, tid, w_a, w_scale, 0, &accs);
                                        }
                                    }
                                }
                                if (half128 == 0) asm volatile ("bar.warp.sync 0xffffffff;");
                            }
                        } else {
                            const w_blk = w_ptr + @as(u64, blk) * 256;
                            inline for (0..8) |sub32| {
                                const w_scale: f32 = scales_f16[blk * 8 + sub32];
                                inline for (0..2) |half| {
                                    const sub: u32 = @intCast(sub32 * 2 + half);
                                    const w_a = @as(U32Const, @ptrCast(@alignCast(w_blk + @as(usize, sub) * 16 + tid * 4))).*;
                                    immaAccumSub(x, tile_t, false, sub, group_id, tid, w_a, w_scale, 0, &accs);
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
                                if (comptime use_m16) b.reg(out_reg, tile_start + t0)[split * out_rows + raw_row + 8] = accs_hi[2 * nt + 0];
                            }
                            if (t1 < tile_len) {
                                b.reg(out_reg, tile_start + t1)[split * out_rows + raw_row] = accs[2 * nt + 1];
                                if (comptime use_m16) b.reg(out_reg, tile_start + t1)[split * out_rows + raw_row + 8] = accs_hi[2 * nt + 1];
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
fn prefillFloatGemm(
    comptime name: []const u8,
    comptime field: []const u8,
    comptime out_rows: u32,
    comptime elems: u32,
    comptime src_reg: []const u8,
    comptime src_entry: u32,
    comptime out_reg: []const u8,
) desc.Phase {
    const tile_t: u32 = 16;
    const grid_tokens = comptime (out_rows < 2048);
    const per_cta: u32 = comptime if (out_rows >= 2048 and out_rows % 8 == 0)
        8
    else if (out_rows % 4 == 0)
        4
    else
        1;
    const k_chunk: u32 = 128;
    const k_quads: u32 = k_chunk / 4; // 32 vec4 floats per token
    comptime std.debug.assert(elems % k_chunk == 0 and out_rows % per_cta == 0);
    const impl = struct {
        fn items(rows: u32) u32 {
            if (comptime grid_tokens) {
                const tok_tiles = (rows + tile_t - 1) / tile_t;
                return tok_tiles * out_rows * quant.float.row_lanes;
            }
            return out_rows * quant.float.row_lanes;
        }
        fn run(x: anytype, b: anytype, item_lane: u32) void {
            if (comptime builtin.cpu.arch != .nvptx64) return;
            const warp_global = item_lane / quant.float.row_lanes;
            const member = item_lane % quant.float.row_lanes;
            const tok_tile: u32 = if (comptime grid_tokens) warp_global / out_rows else 0;
            const row = if (comptime grid_tokens) warp_global % out_rows else warp_global;
            const live = b.step().rows;
            const fmt = comptime @TypeOf(b).format(field);
            const smem_v4 = x.staged(@Vector(4, f32), 0);
            const smem_f32 = x.staged(f32, 0);

            // When `elems <= 256` and `!grid_tokens` (e.g. `ple_key` 8192x256 BF16),
            // preload the entire weight row ONCE into registers across all `live` tokens!
            const preload_all = comptime (!grid_tokens and elems == 256);
            var w_all: if (preload_all) [8]f32 else void = undefined;
            if (comptime preload_all) {
                inline for (0..2) |kb| {
                    switch (comptime fmt) {
                        .f32 => {
                            const w_row = b.tensor(field) + @as(u64, row) * elems + kb * k_chunk + member;
                            inline for (0..4) |grp| w_all[kb * 4 + grp] = w_row[grp * quant.float.row_lanes];
                        },
                        .bf16 => {
                            const w_row = view(u16, b.tensor(field)) + @as(u64, row) * elems + kb * k_chunk + member;
                            inline for (0..4) |grp| w_all[kb * 4 + grp] = @bitCast(@as(u32, w_row[grp * quant.float.row_lanes]) << 16);
                        },
                        else => @compileError("prefillFloatGemm unsupported format " ++ @tagName(fmt)),
                    }
                }
            }

            var tile_start: u32 = if (comptime grid_tokens) tok_tile * tile_t else 0;
            const tile_end: u32 = if (comptime grid_tokens) @min(live, tile_start + tile_t) else live;
            while (tile_start < tile_end) : (tile_start += tile_t) {
                const tile_len: u32 = @min(tile_t, tile_end - tile_start);
                var accs: [tile_t]f32 = @splat(0);
                var k_base: u32 = 0;
                while (k_base < elems) : (k_base += k_chunk) {
                    const total_q = tile_len * k_quads;
                    var q_idx = x.lane;
                    while (q_idx < total_q) : (q_idx += x.lanes) {
                        const t_load = q_idx / k_quads;
                        const q_col = q_idx % k_quads;
                        const src_ptr = b.regEntry(src_reg, tile_start + t_load, src_entry) + k_base + q_col * 4;
                        const s_space = comptime @typeInfo(@TypeOf(src_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                        smem_v4[q_idx] = @as(*align(16) addrspace(s_space) const @Vector(4, f32), @ptrCast(@alignCast(src_ptr))).*;
                    }
                    asm volatile ("bar.sync 0;");

                    var w: [4]f32 = undefined;
                    if (comptime preload_all) {
                        if (k_base == 0) {
                            inline for (0..4) |grp| w[grp] = w_all[grp];
                        } else {
                            inline for (0..4) |grp| w[grp] = w_all[4 + grp];
                        }
                    } else {
                        switch (comptime fmt) {
                            .f32 => {
                                const w_row = b.tensor(field) + @as(u64, row) * elems + k_base + member;
                                inline for (0..4) |grp| w[grp] = w_row[grp * quant.float.row_lanes];
                            },
                            .bf16 => {
                                const w_row = view(u16, b.tensor(field)) + @as(u64, row) * elems + k_base + member;
                                inline for (0..4) |grp| w[grp] = @bitCast(@as(u32, w_row[grp * quant.float.row_lanes]) << 16);
                            },
                            else => @compileError("prefillFloatGemm unsupported format " ++ @tagName(fmt)),
                        }
                    }

                    // Stride-32 access: lane `member` reads bank `member` (0 bank conflicts).
                    inline for (0..tile_t) |t| {
                        if (t < tile_len) {
                            var dot = accs[t];
                            const row_s = smem_f32 + t * k_chunk + member;
                            inline for (0..4) |grp| {
                                dot = @mulAdd(f32, w[grp], row_s[grp * quant.float.row_lanes], dot);
                            }
                            accs[t] = dot;
                        }
                    }
                    if (k_base + k_chunk < elems) asm volatile ("bar.sync 0;");
                }

                inline for (0..tile_t) |t| {
                    if (t < tile_len) {
                        const total = quant.group.warpSum(quant.float.row_lanes, accs[t]);
                        if (member == 0) b.reg(out_reg, tile_start + @as(u32, @intCast(t)))[row] = total;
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
        .scratch_bytes = tile_t * k_chunk * @sizeOf(f32),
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
                if (x.lane < lo_subs) {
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

    // Phase 4: Tensor-Core `IMMA.8816.S8.S8` `hc_gate_mix` + fused `cur`
    // quantisation (`quant.act.bits == 8`): grid-parallel `tile_t = 16`, `2`
    // warps/CTA (`16` columns = 1 quant sub-block), zero `warpSum` shuffles,
    // eliminates the separate `hc_cur_quant` launch (-80 launches/step).
    if (comptime quant.act.bits == 8 and low_rank == 256 and width % 16 == 0) {
        const per_cta: u32 = 2; // 2 warps x 8 cols = 16 cols = 1 quant sub-block
        const tile_t: u32 = 16;
        const n_tiles: u32 = tile_t / 8;
        const col_warps: u32 = width / 8; // 256
        const scratch_bytes: u32 = 16 * tile_t * (16 + 4 + 4); // 6 KiB (reused for 1 KiB `cur`)
        comptime std.debug.assert(scratch_bytes >= tile_t * 16 * 4);
        const gm_impl = struct {
            fn items(rows: u32) u32 {
                const tok_tiles = (rows + tile_t - 1) / tile_t;
                return tok_tiles * col_warps * quant.float.row_lanes;
            }
            fn run(x: anytype, b: anytype, item_lane: u32) void {
                if (comptime builtin.cpu.arch != .nvptx64) return;
                const warp_global = item_lane / quant.float.row_lanes;
                const member = item_lane % quant.float.row_lanes;
                const tok_tile = warp_global / col_warps;
                const col_warp = warp_global % col_warps;
                const live = b.step().rows;
                const tile_start = tok_tile * tile_t;
                if (tile_start >= live) return;
                const tile_len: u32 = @min(tile_t, live - tile_start);

                const warp_local = x.lane / quant.float.row_lanes;
                const group_id = member >> 2;
                const tid = member & 3;
                const local_col = warp_local * 8 + group_id;
                const sub_col = col_warp / 2;
                const col = sub_col * 16 + local_col;

                const fmt = comptime @TypeOf(b).format(up_field);
                const need_sums = comptime (fmt == .q5_k);
                const row_stride = comptime fmt.deviceBytes(low_rank, 1);
                const up_base = b.tensor(up_field);
                const w_space = comptime @typeInfo(@TypeOf(up_base)).pointer.attrs.@"addrspace" orelse .generic;
                const U32Const = *align(4) addrspace(w_space) const u32;
                const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);

                stageImmaSuperblock(x, b, lo_op, tile_t, need_sums, tile_start, tile_len, 0);
                asm volatile ("bar.sync 0;");

                var mixed: [2 * n_tiles]f32 = @splat(0);
                var s: u32 = 0;
                while (s < hc_mult) : (s += 1) {
                    const row_ptr = up_base + @as(u64, s * width + col) * row_stride;
                    var accs: [2 * n_tiles]f32 = @splat(0);
                    if (comptime fmt == .q6_k) {
                        const delta: f32 = @as(*align(2) addrspace(w_space) const f16, @ptrCast(@alignCast(row_ptr + 208))).*;
                        var sub: u32 = 0;
                        while (sub < 16) : (sub += 1) {
                            const ql_w = loadU32Align2(row_ptr + @as(usize, sub) * 8 + (tid & 1) * 4);
                            const qh = loadU32Align2(row_ptr + 128 + @as(usize, sub) * 4);
                            const c: u32 = switch (tid) {
                                0 => (ql_w & 0x0f0f0f0f) | ((qh & 0x03030303) << 4),
                                1 => (ql_w & 0x0f0f0f0f) | ((qh & 0x0c0c0c0c) << 2),
                                2 => ((ql_w >> 4) & 0x0f0f0f0f) | (qh & 0x30303030),
                                3 => ((ql_w >> 4) & 0x0f0f0f0f) | ((qh >> 2) & 0x30303030),
                                else => unreachable,
                            };
                            const w_a = ((c | 0x80808080) - 0x20202020) ^ 0x80808080;
                            const sc: i8 = @bitCast(row_ptr[192 + sub]);
                            const w_scale = delta * @as(f32, @floatFromInt(sc));
                            immaAccumSub(x, tile_t, false, sub, group_id, tid, w_a, w_scale, 0, &accs);
                        }
                    } else if (comptime fmt == .q5_k) {
                        const header = @as(Wide16, @ptrCast(@alignCast(row_ptr))).*;
                        const qh_lo = @as(U32Const, @ptrCast(@alignCast(row_ptr + 16 + tid * 4))).*;
                        const qh_hi = @as(U32Const, @ptrCast(@alignCast(row_ptr + 32 + tid * 4))).*;
                        inline for (0..4) |pair| {
                            inline for (0..2) |half| {
                                const factors = quant.k_quants.decodeHeaderK4(header, @intCast(pair * 2 + half));
                                const qh_shift: u5 = @intCast(pair * 2 + half);
                                inline for (0..2) |lane_half| {
                                    const sub: u32 = @intCast(pair * 4 + half * 2 + lane_half);
                                    const nibs = @as(U32Const, @ptrCast(@alignCast(row_ptr + 48 + pair * 32 + lane_half * 16 + tid * 4))).*;
                                    const qh = if (comptime lane_half == 0) qh_lo else qh_hi;
                                    const low = if (comptime half == 1) (nibs >> 4) & 0x0f0f0f0f else nibs & 0x0f0f0f0f;
                                    const high = ((qh >> qh_shift) & 0x01010101) << 4;
                                    immaAccumSub(x, tile_t, true, sub, group_id, tid, low | high, factors.scale, factors.min, &accs);
                                }
                            }
                        }
                    } else if (comptime fmt == .q8_0) {
                        const scales_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row_ptr + low_rank));
                        var sub32: u32 = 0;
                        while (sub32 < 8) : (sub32 += 1) {
                            const w_scale: f32 = scales_f16[sub32];
                            inline for (0..2) |half| {
                                const sub: u32 = sub32 * 2 + @as(u32, @intCast(half));
                                const w_a = @as(U32Const, @ptrCast(@alignCast(row_ptr + @as(usize, sub) * 16 + tid * 4))).*;
                                immaAccumSub(x, tile_t, false, sub, group_id, tid, w_a, w_scale, 0, &accs);
                            }
                        }
                    } else @compileError("hcMixPrefill expects Q5_K, Q6_K or Q8_0 up_field");

                    inline for (0..n_tiles) |nt| {
                        const t0: u32 = @intCast(nt * 8 + tid * 2);
                        const t1: u32 = t0 + 1;
                        if (t0 < tile_len) {
                            const x0 = b.regEntry("hc_xn", tile_start + t0, slot_entry)[s * width + col];
                            mixed[2 * nt + 0] = @mulAdd(f32, x0, mathx.fastSigmoid(accs[2 * nt + 0]), mixed[2 * nt + 0]);
                        }
                        if (t1 < tile_len) {
                            const x1 = b.regEntry("hc_xn", tile_start + t1, slot_entry)[s * width + col];
                            mixed[2 * nt + 1] = @mulAdd(f32, x1, mathx.fastSigmoid(accs[2 * nt + 1]), mixed[2 * nt + 1]);
                        }
                    }
                }
                asm volatile ("bar.sync 0;");

                // Write `cur` and stage `cur_smem[tile_t][16]` for fused parallel quantisation.
                const cur_smem = x.staged(f32, 0);
                inline for (0..n_tiles) |nt| {
                    const t0: u32 = @intCast(nt * 8 + tid * 2);
                    const t1: u32 = t0 + 1;
                    if (t0 < tile_len) {
                        const v0 = mixed[2 * nt + 0] * inv_hc;
                        b.regEntry("cur", tile_start + t0, out_entry)[col] = v0;
                        cur_smem[t0 * 16 + local_col] = v0;
                    }
                    if (t1 < tile_len) {
                        const v1 = mixed[2 * nt + 1] * inv_hc;
                        b.regEntry("cur", tile_start + t1, out_entry)[col] = v1;
                        cur_smem[t1 * 16 + local_col] = v1;
                    }
                }
                asm volatile ("bar.sync 0;");
                if (x.lane < tile_len) {
                    const tok = tile_start + x.lane;
                    quant.act.quantizeSub(
                        quant.rows.act_order,
                        cur_smem + x.lane * 16,
                        b.regInts("cur_q", tok) + sub_col * quant.act.words,
                        &b.reg("cur_s", tok)[sub_col],
                        &b.regAs(i32, "cur_n", tok)[sub_col],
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
    const idx_i8: bool = kv_q8 or kv_q4;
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
        pub const phases: []const desc.Phase =
            (if (cfg.has_ple) ple_phases else no_phases) ++
            hcMixPrefill(dims, 0, "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", false, 0) ++
            (switch (cfg.kind) {
                .delta_net => deltanet_phases,
                .qsa => qsa_phases,
            }) ++
            hcMixPrefill(dims, 1, "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up", true, 1) ++
            moe_phases;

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

        /// In-register batched Gated DeltaNet recurrence: reads `ssm_state`
        /// **once** from `(pos0 - 1) % ssm_slots`, steps `0..live-1` strictly
        /// in 4 registers per lane using `fastExp2`, and writes back **once** to
        /// `(pos0 + live - 1) % ssm_slots`.
        fn gdnDeltaUpdateSqPrefill() desc.Phase {
            const per_cta: u32 = 8; // 8 rows of the SAME head per CTA -> 8x reuse of SMEM-staged k, q, decay, beta!
            const tile_t: u32 = 16;
            const k_bytes: usize = tile_t * head_dim * @sizeOf(f32); // 8192 B
            const q_bytes: usize = tile_t * head_dim * @sizeOf(f32); // 8192 B
            const db_bytes: usize = tile_t * 2 * @sizeOf(f32); // 128 B
            const scratch_bytes: u32 = k_bytes + q_bytes + db_bytes;
            const log2_e: f32 = std.math.log2e;
            comptime std.debug.assert(head_dim % per_cta == 0);
            const impl = struct {
                fn items(_: u32) u32 {
                    return dims.ssm_d_inner * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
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
                    const S4 = *align(16) addrspace(state_space) @Vector(4, f32);
                    const S4Const = *align(16) addrspace(state_space) const @Vector(4, f32);

                    const smem_k = x.staged(@Vector(4, f32), 0);
                    const smem_q = x.staged(@Vector(4, f32), k_bytes);
                    const smem_db = x.staged(f32, k_bytes + q_bytes);

                    const direct_slot = (comptime paged) and ((b.step().flags & 2) != 0);
                    const prev_off = if (direct_slot) @as(u64, targetSlot(b)) * ssm_elems else ssmPrevSlot(pos0);
                    var s_vec = @as(S4Const, @ptrCast(@alignCast(state_base + prev_off + cell_off + member * 4))).*;

                    var tile_start: u32 = 0;
                    while (tile_start < live) : (tile_start += tile_t) {
                        const tile_len: u32 = @min(tile_t, live - tile_start);
                        // Cooperatively stage `tile_len` tokens of `k`, `q` (32 vec4/tok) and `decay`/`beta` into SMEM.
                        const total_v4 = tile_len * 32;
                        var idx = x.lane;
                        while (idx < total_v4) : (idx += x.lanes) {
                            const t = idx >> 5;
                            const m = idx & 31;
                            const tok = tile_start + t;
                            const k_ptr = b.reg("gdn_k", tok) + qk_head * head_dim + m * 4;
                            const q_ptr = b.reg("gdn_q", tok) + qk_head * head_dim + m * 4;
                            const k_sp = comptime @typeInfo(@TypeOf(k_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                            const q_sp = comptime @typeInfo(@TypeOf(q_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                            smem_k[idx] = @as(*align(16) addrspace(k_sp) const @Vector(4, f32), @ptrCast(@alignCast(k_ptr))).*;
                            smem_q[idx] = @as(*align(16) addrspace(q_sp) const @Vector(4, f32), @ptrCast(@alignCast(q_ptr))).*;
                        }
                        if (x.lane < tile_len) {
                            const tok = tile_start + x.lane;
                            smem_db[x.lane * 2 + 0] = fastExp2(b.reg("gdn_gate", tok)[head] * log2_e);
                            smem_db[x.lane * 2 + 1] = b.reg("gdn_beta", tok)[head];
                        }
                        asm volatile ("bar.sync 0;");

                        var t: u32 = 0;
                        while (t < tile_len) : (t += 1) {
                            const tok = tile_start + t;
                            const decay = smem_db[t * 2 + 0];
                            const beta = smem_db[t * 2 + 1];
                            const v_val = b.reg("gdn_conv_silu", tok)[2 * qk_width + item];
                            const k_vec = smem_k[t * 32 + member];
                            const q_vec = smem_q[t * 32 + member];
                            const decayed = s_vec * @as(@Vector(4, f32), @splat(decay));
                            var sk_part: f32 = 0;
                            inline for (0..4) |lane| sk_part = @mulAdd(f32, decayed[lane], k_vec[lane], sk_part);
                            const sk_total = quant.group.warpSum(quant.float.row_lanes, sk_part);
                            const delta_j = (v_val - sk_total) * beta;
                            s_vec = @mulAdd(@Vector(4, f32), k_vec, @as(@Vector(4, f32), @splat(delta_j)), decayed);
                            var sq_part: f32 = 0;
                            inline for (0..4) |lane| sq_part = @mulAdd(f32, s_vec[lane], q_vec[lane], sq_part);
                            const sq_total = quant.group.warpSum(quant.float.row_lanes, sq_part);
                            if (member == 0) b.reg("gdn_attn_out", tok)[item] = sq_total * gdn_scale;
                        }
                        if (tile_start + tile_t < live) asm volatile ("bar.sync 0;");
                    }
                    // Write final state snapshot once into the decode ring slot (or target slot).
                    const cur_off = if (direct_slot) @as(u64, targetSlot(b)) * ssm_elems else ssmCurSlot(pos0 + live - 1);
                    @as(S4, @ptrCast(@alignCast(state_base + cur_off + cell_off + member * 4))).* = s_vec;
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

                    if (member < subs_per_head) {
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

        const qsa_phases: []const desc.Phase = &.{
            prefillFloatGemm("indexer_k_raw", "indexer_k_proj", idx_dim, width, "cur", 0, "qsa_idx_k_raw"),
            qsaIdxKStoreParallel(),
            qsaIdxKRawSave(),
            prefillFloatGemm("qsa_idx_q_raw", "indexer_q_proj", idx_heads * idx_dim, width, "cur", 0, "qsa_idx_q_raw"),
            qsaIdxQNormRope(),
            qsaIdxScorePrefill(),
            family.layer.Ops(cfg).qsaIdxSelectRadix(dims),
            prefillGemm("qsa_q", "attn_q", qsa_q_full_rows, width, cur_op, "qsa_q_full"),
            prefillGemm("qsa_k", "attn_k", qsa_kv_width, width, cur_op, "qsa_k_raw"),
            prefillGemm("qsa_v", "attn_v", qsa_kv_width, width, cur_op, "qsa_v"),
            qsaQkNormRopeKv(),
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
        inline fn loadKvF16OrSeal4(b: anytype, cell: u32, kv_head: u32, is_v: u32, t_lane: u32) @Vector(8, KvElem) {
            if (comptime kv_q4) {
                const is_sink = if (comptime paged) (cell & 0x8000_0000) != 0 else cell < sealkv.sink_tokens;
                if (is_sink) {
                    const sink_pos = if (comptime paged) (cell & 0x7FFF_FFFF) else cell;
                    const base = if (is_v == 0) qsaSinkKeys(b, targetSlot(b), sink_pos) else qsaSinkValues(b, targetSlot(b), sink_pos);
                    const ptr = base + kv_head * qsa_head_dim + t_lane * 8;
                    const kv_space = comptime @typeInfo(@TypeOf(ptr)).pointer.attrs.@"addrspace" orelse .generic;
                    return @as(*align(16) addrspace(kv_space) const @Vector(8, KvElem), @ptrCast(@alignCast(ptr))).*;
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
                    const pos_f: f32 = @floatFromInt(blk_start);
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
                    const keep: u32 = @min(live, idx_raw_ring);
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
                    const pos_f: f32 = @floatFromInt(b.step().pos + token);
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

        /// Fixed 164-CTA shared-`idx_k` indexer scorer: stages `tile_t = 16`
        /// tokens of `qsa_idx_q` in `32 KiB` SMEM and scans `idx_k` ONCE per
        /// tile across all active pools (16x less `idx_k` HBM traffic and 200x
        /// fewer CTAs than `byWarpSums(max_pools)`).
        fn qsaIdxScorePrefill() desc.Phase {
            const tile_t: u32 = 16;
            const n_ctas: u32 = 164;
            const warps_per_cta: u32 = 8;
            const total_warps: u32 = n_ctas * warps_per_cta;
            const q_quads_per_tok: u32 = idx_heads * (idx_dim / 4); // 128 vec4s
            const scratch_bytes: u32 = tile_t * idx_heads * idx_dim * @sizeOf(f32); // 32 KiB
            const impl = struct {
                fn items(_: u32) u32 {
                    return total_warps * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item_lane: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const pos0 = b.step().pos;
                    const live = b.step().rows;
                    const max_n_pools = (pos0 + live) / kpool;
                    if (max_n_pools <= max_top_pools) return;

                    const warp_global = item_lane / quant.float.row_lanes;
                    const member = item_lane % quant.float.row_lanes;
                    const buf = b.state("idx_k");
                    const smem_v4 = x.staged(@Vector(4, f32), 0);

                    var tile_start: u32 = 0;
                    while (tile_start < live) : (tile_start += tile_t) {
                        const tile_len: u32 = @min(tile_t, live - tile_start);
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
                            var key_vec: @Vector(4, f32) = undefined;
                            var p_scale: f32 = 1.0;
                            if (comptime idx_i8) {
                                const key_ptr = b.stateAs(i8, "idx_k") + idx_pool_q_offset_bytes + @as(u64, p_pool) * idx_dim + member * 4;
                                const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                const key_i8 = @as(*align(4) addrspace(key_space) const @Vector(4, i8), @ptrCast(@alignCast(key_ptr))).*;
                                inline for (0..4) |lane| key_vec[lane] = @floatFromInt(key_i8[lane]);
                                p_scale = buf[idx_pool_s_offset_f32 + p_pool];
                            } else {
                                const key_ptr = buf + idx_pool_offset_f32 + @as(u64, p_pool) * idx_dim + member * 4;
                                const key_space = comptime @typeInfo(@TypeOf(key_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                                key_vec = @as(*align(16) addrspace(key_space) const @Vector(4, f32), @ptrCast(@alignCast(key_ptr))).*;
                            }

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
                                    const h_total = quant.group.warpSum(quant.float.row_lanes, if (comptime idx_i8) acc * p_scale else acc);
                                    if (h_total > 0.0) total += h_total;
                                }
                                if (member == 0) b.reg("qsa_idx_scores", tok)[pool_idx] = total * idx_scale;
                            }
                        }
                        if (tile_start + tile_t < live) asm volatile ("bar.sync 0;");
                    }
                }
            };
            return .{
                .name = "qsa_idx_score",
                .lanes = warps_per_cta * quant.float.row_lanes,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = scratch_bytes,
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
                    const pos_f: f32 = @floatFromInt(pos);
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
                    const pos_f: f32 = @floatFromInt(pos);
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
                    const cta = item / lanes;
                    const token = cta / (qsa_n_kv * qsa_flash_splits);
                    const rem = cta % (qsa_n_kv * qsa_flash_splits);
                    const kv_head = rem / qsa_flash_splits;
                    const split = rem % qsa_flash_splits;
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
                                const vec0 = loadKvF16OrSeal4(b, cell0, kv_head, is_v, t_lane);
                                if (is_v == 0) k_smem[t_cell0 * 32 + t_lane] = vec0 else v_smem[t_cell0 * 32 + t_lane] = vec0;
                            }
                            if (t_cell0 + 4 < tile_len) {
                                const cell1 = sel_cells[step + t_cell0 + 4];
                                const vec1 = loadKvF16OrSeal4(b, cell1, kv_head, is_v, t_lane);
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
        /// by expert ID (`0..255`), staging `moe_topk` ONCE into SMEM (`LDG.E.128`)
        /// so counting and CSR emission run purely from broadcast SMEM.
        fn moeGroupByExpert() desc.Phase {
            const topk_off: usize = 2 * dims.n_expert * 4;
            const topk_bytes: usize = @as(usize, cfg.max_rows) * dims.top_k * 4;
            const impl = struct {
                fn items(_: u32) u32 {
                    return dims.n_expert;
                }
                fn run(x: anytype, b: anytype, expert: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64) return;
                    const live = b.step().rows;
                    const smem_cnt = x.staged(u32, 0);
                    const smem_off = x.staged(u32, dims.n_expert * 4);
                    const smem_topk_v4 = x.staged(@Vector(4, u32), topk_off);
                    const total_v4 = live * (dims.top_k / 4);
                    var load_i = expert;
                    while (load_i < total_v4) : (load_i += dims.n_expert) {
                        const tok = load_i >> 1;
                        const half = load_i & 1;
                        const src = b.regInts("moe_topk", tok) + half * 4;
                        const s_space = comptime @typeInfo(@TypeOf(src)).pointer.attrs.@"addrspace" orelse .generic;
                        smem_topk_v4[load_i] = @as(*align(16) addrspace(s_space) const @Vector(4, u32), @ptrCast(@alignCast(src))).*;
                    }
                    asm volatile ("bar.sync 0;");

                    var cnt: u32 = 0;
                    var tok: u32 = 0;
                    while (tok < live) : (tok += 1) {
                        const v0 = smem_topk_v4[tok * 2];
                        const v1 = smem_topk_v4[tok * 2 + 1];
                        inline for (0..4) |j| {
                            if (v0[j] == expert) cnt += 1;
                            if (v1[j] == expert) cnt += 1;
                        }
                    }
                    smem_cnt[expert] = cnt;
                    b.regInts("moe_exp_count", 0)[expert] = cnt;
                    asm volatile ("bar.sync 0;");

                    if (expert == 0) {
                        var running: u32 = 0;
                        var n_active: u32 = 0;
                        const active_dst = b.regInts("moe_exp_active", 0);
                        const off_dst = b.regInts("moe_exp_offset", 0);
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
                    asm volatile ("bar.sync 0;");

                    if (cnt == 0) return;
                    var write_pos = smem_off[expert];
                    const items_dst = b.regInts("moe_exp_items", 0);
                    tok = 0;
                    while (tok < live) : (tok += 1) {
                        const v0 = smem_topk_v4[tok * 2];
                        const v1 = smem_topk_v4[tok * 2 + 1];
                        inline for (0..4) |j| {
                            if (v0[j] == expert) {
                                items_dst[write_pos] = (tok << 3) | @as(u32, @intCast(j));
                                write_pos += 1;
                            }
                        }
                        inline for (0..4) |j| {
                            if (v1[j] == expert) {
                                items_dst[write_pos] = (tok << 3) | @as(u32, @intCast(j + 4));
                                write_pos += 1;
                            }
                        }
                    }
                }
            };
            return .{
                .name = "moe_group_experts",
                .lanes = dims.n_expert,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = topk_off + topk_bytes,
                .own_grid = true,
            };
        }

        /// Tensor-Core `IMMA.8816.S8.S8` shared expert gate + up + SwiGLU +
        /// quantize: parallelises `tile_t = 16` token tiles across the grid
        /// (`128` CTAs at `r=64`, saturating all 82 SMs while hitting the 6 MiB
        /// L2 on the 2.2 MiB weights, `5 KiB` SMEM, ~36 regs).
        fn shexpPrefillGateUp() desc.Phase {
            if (comptime quant.act.bits == 8) {
                const per_cta: u32 = 2; // 2 warps x 8 rows = 16 rows = 1 quant sub-block
                const tile_t: u32 = 16;
                const n_tiles: u32 = tile_t / 8;
                const n_blocks: u32 = width / 256;
                const row_warps: u32 = dims.d_ff_shared / 8; // 64
                const scratch_bytes: u32 = 16 * tile_t * (16 + 4); // 5 KiB (reused for 1 KiB `hid`)
                comptime std.debug.assert(dims.d_ff_shared % 16 == 0 and scratch_bytes >= tile_t * 16 * 4);
                const impl = struct {
                    fn items(rows: u32) u32 {
                        const tok_tiles = (rows + tile_t - 1) / tile_t;
                        return tok_tiles * row_warps * quant.float.row_lanes;
                    }
                    fn run(x: anytype, b: anytype, item_lane: u32) void {
                        if (comptime builtin.cpu.arch != .nvptx64) return;
                        const warp_global = item_lane / quant.float.row_lanes;
                        const member = item_lane % quant.float.row_lanes;
                        const tok_tile = warp_global / row_warps;
                        const row_warp = warp_global % row_warps;
                        const live = b.step().rows;
                        const tile_start = tok_tile * tile_t;
                        if (tile_start >= live) return;
                        const tile_len: u32 = @min(tile_t, live - tile_start);

                        const warp_local = x.lane / quant.float.row_lanes;
                        const group_id = member >> 2;
                        const tid = member & 3;
                        const local_row = warp_local * 8 + group_id;
                        const sub_in_pick = row_warp / 2;
                        const row = sub_in_pick * 16 + local_row;

                        const gate_fmt = comptime @TypeOf(b).format("ffn_gate_shexp");
                        const up_fmt = comptime @TypeOf(b).format("ffn_up_shexp");
                        comptime std.debug.assert(gate_fmt == .q8_0 and up_fmt == .q8_0);
                        const row_stride = comptime gate_fmt.deviceBytes(width, 1);
                        const g_row = b.tensor("ffn_gate_shexp") + @as(u64, row) * row_stride;
                        const u_row = b.tensor("ffn_up_shexp") + @as(u64, row) * row_stride;
                        const w_space = comptime @typeInfo(@TypeOf(g_row)).pointer.attrs.@"addrspace" orelse .generic;
                        const U32Const = *align(4) addrspace(w_space) const u32;
                        const g_scales: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(g_row + width));
                        const u_scales: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(u_row + width));

                        var g_accs: [2 * n_tiles]f32 = @splat(0);
                        var u_accs: [2 * n_tiles]f32 = @splat(0);

                        var blk: u32 = 0;
                        while (blk < n_blocks) : (blk += 1) {
                            stageImmaSuperblock(x, b, cur_op, tile_t, false, tile_start, tile_len, blk * 16);
                            asm volatile ("bar.sync 0;");
                            const g_blk = g_row + @as(u64, blk) * 256;
                            const u_blk = u_row + @as(u64, blk) * 256;
                            inline for (0..8) |sub32| {
                                const gs: f32 = g_scales[blk * 8 + sub32];
                                const us: f32 = u_scales[blk * 8 + sub32];
                                inline for (0..2) |half| {
                                    const sub: u32 = @intCast(sub32 * 2 + half);
                                    const wg = @as(U32Const, @ptrCast(@alignCast(g_blk + @as(usize, sub) * 16 + tid * 4))).*;
                                    const wu = @as(U32Const, @ptrCast(@alignCast(u_blk + @as(usize, sub) * 16 + tid * 4))).*;
                                    immaAccumSub(x, tile_t, false, sub, group_id, tid, wg, gs, 0, &g_accs);
                                    immaAccumSub(x, tile_t, false, sub, group_id, tid, wu, us, 0, &u_accs);
                                }
                            }
                            asm volatile ("bar.sync 0;");
                        }

                        // Reuse SMEM for `hid[tile_t][16]` (`1 KiB`), then quantize `tile_len` tokens in parallel.
                        const hid = x.staged(f32, 0);
                        inline for (0..n_tiles) |nt| {
                            const t0: u32 = @intCast(nt * 8 + tid * 2);
                            const t1: u32 = t0 + 1;
                            const g0 = g_accs[2 * nt + 0];
                            const g1 = g_accs[2 * nt + 1];
                            if (t0 < tile_len) hid[t0 * 16 + local_row] = (g0 * mathx.fastSigmoid(g0)) * u_accs[2 * nt + 0];
                            if (t1 < tile_len) hid[t1 * 16 + local_row] = (g1 * mathx.fastSigmoid(g1)) * u_accs[2 * nt + 1];
                        }
                        asm volatile ("bar.sync 0;");
                        if (x.lane < tile_len) {
                            const tok = tile_start + x.lane;
                            quant.act.quantizeSub(
                                quant.rows.act_order,
                                hid + x.lane * 16,
                                b.regInts("shexp_hq", tok) + sub_in_pick * quant.act.words,
                                &b.reg("shexp_hs", tok)[sub_in_pick],
                                &b.regAs(i32, "shexp_hn", tok)[sub_in_pick],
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
                const per_cta: u32 = 4; // 4 warps x 8 rows = 32 rows/CTA = 2 quant sub-blocks
                const tile_t: u32 = comptime if (cfg.max_rows >= 128) 16 else 8;
                const n_tiles: u32 = tile_t / 8;
                const subs_ff = dims.d_ff / quant.act.sub_elems;
                const n_blocks: u32 = width / 256; // 8
                const ctas_per_exp = dims.d_ff / (per_cta * 8); // 16
                const act_smem_bytes: usize = 16 * tile_t * (16 + 4);
                const weight_smem_bytes: usize = per_cta * 2 * 1024; // 8192 B (1 KiB g + 1 KiB u per warp)
                const scratch_bytes: u32 = act_smem_bytes + weight_smem_bytes;
                comptime std.debug.assert(dims.d_ff % 32 == 0 and n_blocks == 8 and act_smem_bytes >= tile_t * 32 * 4);
                const impl = struct {
                    fn items(_: u32) u32 {
                        return dims.n_expert * ctas_per_exp * per_cta * quant.float.row_lanes;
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

                        const cta_chunk = cta % ctas_per_exp;
                        const sub_in_pick_base = cta_chunk * 2;
                        const warp_local = x.lane / quant.float.row_lanes;
                        const member = x.lane % quant.float.row_lanes;
                        const group_id = member >> 2;
                        const tid = member & 3;
                        const r_sub = member >> 3; // 0..3
                        const r_run = member & 7; // 0..7
                        const local_row = warp_local * 8 + group_id;
                        const warp_row0 = cta_chunk * 32 + warp_local * 8;
                        const row = cta_chunk * 32 + local_row;

                        const gate_fmt = comptime @TypeOf(b).format("ffn_gate_exps");
                        const up_fmt = comptime @TypeOf(b).format("ffn_up_exps");
                        comptime std.debug.assert(gate_fmt == .iq4_xs and up_fmt == .iq4_xs);
                        const row_stride = comptime gate_fmt.deviceBytes(width, 1); // 1088 B (16-B aligned)
                        const g_exp = prefillExpertRow(cfg.elastic_vram, b, "ffn_gate_exps", expert, warp_row0, dims.d_ff, row_stride);
                        const u_exp = prefillExpertRow(cfg.elastic_vram, b, "ffn_up_exps", expert, warp_row0, dims.d_ff, row_stride);
                        const g_row = prefillExpertRow(cfg.elastic_vram, b, "ffn_gate_exps", expert, row, dims.d_ff, row_stride);
                        const u_row = prefillExpertRow(cfg.elastic_vram, b, "ffn_up_exps", expert, row, dims.d_ff, row_stride);
                        const w_space = comptime @typeInfo(@TypeOf(g_row)).pointer.attrs.@"addrspace" orelse .generic;
                        const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
                        const items_ptr = b.regInts("moe_exp_items", 0);

                        // Preload all 8 block headers (64 contiguous bytes/row) via one coalesced `LDG.E.128`.
                        const g_hdrs_v4 = @as(Wide16, @ptrCast(@alignCast(g_row + @as(u64, n_blocks) * 128 + @as(u64, tid) * 16))).*;
                        const u_hdrs_v4 = @as(Wide16, @ptrCast(@alignCast(u_row + @as(u64, n_blocks) * 128 + @as(u64, tid) * 16))).*;

                        const g_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * 128;
                        const u_smem_v4 = g_smem_v4 + 64;
                        const g_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * 512;
                        const u_smem_u32 = g_smem_u32 + 256;

                        var k_base: u32 = 0;
                        while (k_base < count) : (k_base += tile_t) {
                            const tile_len: u32 = @min(tile_t, count - k_base);
                            var g_accs: [2 * n_tiles]f32 = @splat(0);
                            var u_accs: [2 * n_tiles]f32 = @splat(0);

                            var blk: u32 = 0;
                            while (blk < n_blocks) : (blk += 1) {
                                stageIndirectImmaSuperblock(x, b, cur_op, tile_t, false, items_ptr, offset + k_base, tile_len, 0, blk * 16);
                                // Overlap 4 coalesced 128-byte cache-line `LDG.E.128` weight loads with activation staging.
                                const blk_off = @as(u64, blk) * 128 + @as(u64, r_run) * 16;
                                const g_w0 = @as(Wide16, @ptrCast(@alignCast(g_exp + @as(u64, r_sub) * row_stride + blk_off))).*;
                                const g_w1 = @as(Wide16, @ptrCast(@alignCast(g_exp + @as(u64, r_sub + 4) * row_stride + blk_off))).*;
                                const u_w0 = @as(Wide16, @ptrCast(@alignCast(u_exp + @as(u64, r_sub) * row_stride + blk_off))).*;
                                const u_w1 = @as(Wide16, @ptrCast(@alignCast(u_exp + @as(u64, r_sub + 4) * row_stride + blk_off))).*;
                                g_smem_v4[r_sub * 8 + (r_run ^ r_sub)] = g_w0;
                                g_smem_v4[(r_sub + 4) * 8 + (r_run ^ (r_sub + 4))] = g_w1;
                                u_smem_v4[r_sub * 8 + (r_run ^ r_sub)] = u_w0;
                                u_smem_v4[(r_sub + 4) * 8 + (r_run ^ (r_sub + 4))] = u_w1;
                                asm volatile ("bar.sync 0;");

                                const src_lane = group_id * 4 + (blk >> 1);
                                const g_h0 = shflIdx(if ((blk & 1) == 0) g_hdrs_v4[0] else g_hdrs_v4[2], src_lane);
                                const g_h1 = shflIdx(if ((blk & 1) == 0) g_hdrs_v4[1] else g_hdrs_v4[3], src_lane);
                                const u_h0 = shflIdx(if ((blk & 1) == 0) u_hdrs_v4[0] else u_hdrs_v4[2], src_lane);
                                const u_h1 = shflIdx(if ((blk & 1) == 0) u_hdrs_v4[1] else u_hdrs_v4[3], src_lane);
                                const g_delta: f32 = @as(f16, @bitCast(@as(u16, @truncate(g_h0))));
                                const g_sh: u16 = @truncate(g_h0 >> 16);
                                const u_delta: f32 = @as(f16, @bitCast(@as(u16, @truncate(u_h0))));
                                const u_sh: u16 = @truncate(u_h0 >> 16);

                                inline for (0..8) |run_idx| {
                                    const g_ls = ((g_h1 >> @intCast(4 * run_idx)) & 0x0f) | (((g_sh >> @intCast(2 * run_idx)) & 3) << 4);
                                    const u_ls = ((u_h1 >> @intCast(4 * run_idx)) & 0x0f) | (((u_sh >> @intCast(2 * run_idx)) & 3) << 4);
                                    const g_s = g_delta * @as(f32, @floatFromInt(@as(i32, @intCast(g_ls)) - 32));
                                    const u_s = u_delta * @as(f32, @floatFromInt(@as(i32, @intCast(u_ls)) - 32));
                                    const swiz_run = @as(u32, @intCast(run_idx)) ^ group_id;
                                    const g_qs = g_smem_u32[(group_id * 8 + swiz_run) * 4 + tid];
                                    const u_qs = u_smem_u32[(group_id * 8 + swiz_run) * 4 + tid];
                                    const sub_lo: u32 = @intCast(run_idx * 2);
                                    const sub_hi: u32 = sub_lo + 1;
                                    immaAccumSub(x, tile_t, false, sub_lo, group_id, tid, quant.iq4.decode4(g_qs & 0x0f0f0f0f), g_s, 0, &g_accs);
                                    immaAccumSub(x, tile_t, false, sub_lo, group_id, tid, quant.iq4.decode4(u_qs & 0x0f0f0f0f), u_s, 0, &u_accs);
                                    immaAccumSub(x, tile_t, false, sub_hi, group_id, tid, quant.iq4.decode4((g_qs >> 4) & 0x0f0f0f0f), g_s, 0, &g_accs);
                                    immaAccumSub(x, tile_t, false, sub_hi, group_id, tid, quant.iq4.decode4((u_qs >> 4) & 0x0f0f0f0f), u_s, 0, &u_accs);
                                }
                                asm volatile ("bar.sync 0;");
                            }

                            const hid = x.staged(f32, 0);
                            inline for (0..n_tiles) |nt| {
                                const t0: u32 = @intCast(nt * 8 + tid * 2);
                                const t1: u32 = t0 + 1;
                                const g0 = g_accs[2 * nt + 0];
                                const g1 = g_accs[2 * nt + 1];
                                if (t0 < tile_len) hid[t0 * 32 + local_row] = (g0 * mathx.fastSigmoid(g0)) * u_accs[2 * nt + 0];
                                if (t1 < tile_len) hid[t1 * 32 + local_row] = (g1 * mathx.fastSigmoid(g1)) * u_accs[2 * nt + 1];
                            }
                            asm volatile ("bar.sync 0;");
                            if (x.lane < 2 * tile_len) {
                                const t_idx = x.lane >> 1;
                                const half = x.lane & 1;
                                const pk = items_ptr[offset + k_base + t_idx];
                                const tok = pk >> 3;
                                const pick = pk & 7;
                                const sub = pick * subs_ff + sub_in_pick_base + half;
                                quant.act.quantizeSub(
                                    quant.rows.act_order,
                                    hid + t_idx * 32 + half * 16,
                                    b.regInts("moe_hq", tok) + sub * quant.act.words,
                                    &b.reg("moe_hs", tok)[sub],
                                    &b.regAs(i32, "moe_hn", tok)[sub],
                                );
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
                const per_cta: u32 = 4; // 4 warps x 8 rows = 32 rows/CTA -> 64 CTAs/expert
                const tile_t: u32 = comptime if (cfg.max_rows >= 128) 16 else 8;
                const n_tiles: u32 = tile_t / 8;
                const n_blocks: u32 = dims.d_ff / 256; // 2
                const ctas_per_exp = width / (per_cta * 8);
                const act_smem_bytes: usize = 16 * tile_t * (16 + 4 + 4);
                const weight_smem_bytes: usize = per_cta * 1024; // 4096 B (1 KiB ql per warp)
                const scratch_bytes: u32 = act_smem_bytes + weight_smem_bytes;
                comptime std.debug.assert(width % (per_cta * 8) == 0 and dims.d_ff % 256 == 0);
                const impl = struct {
                    fn items(_: u32) u32 {
                        return dims.n_expert * ctas_per_exp * per_cta * quant.float.row_lanes;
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

                        const warp_local = x.lane / quant.float.row_lanes;
                        const member = x.lane % quant.float.row_lanes;
                        const group_id = member >> 2;
                        const tid = member & 3;
                        const r_sub = member >> 3; // 0..3
                        const r_run = member & 7; // 0..7
                        const warp_row0 = (cta % ctas_per_exp) * (per_cta * 8) + warp_local * 8;
                        const row = warp_row0 + group_id;

                        const down_fmt = comptime @TypeOf(b).format("ffn_down_exps");
                        comptime std.debug.assert(down_fmt == .q4_k);
                        const row_stride = comptime down_fmt.deviceBytes(dims.d_ff, 1); // 288 B (16-B aligned)
                        const down_exp = prefillExpertRow(cfg.elastic_vram, b, "ffn_down_exps", expert, warp_row0, width, row_stride);
                        const down_row = prefillExpertRow(cfg.elastic_vram, b, "ffn_down_exps", expert, row, width, row_stride);
                        const w_space = comptime @typeInfo(@TypeOf(down_row)).pointer.attrs.@"addrspace" orelse .generic;
                        const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
                        const items_ptr = b.regInts("moe_exp_items", 0);

                        const q_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * 64;
                        const q_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * 256;

                        var k_base: u32 = 0;
                        while (k_base < count) : (k_base += tile_t) {
                            const tile_len: u32 = @min(tile_t, count - k_base);
                            var accs: [2 * n_tiles]f32 = @splat(0);

                            var blk: u32 = 0;
                            while (blk < n_blocks) : (blk += 1) {
                                stageIndirectImmaSuperblock(x, b, moe_op, tile_t, true, items_ptr, offset + k_base, tile_len, subs_ff, blk * 16);
                                const blk_off = @as(u64, blk) * 128 + @as(u64, r_run) * 16;
                                const q_w0 = @as(Wide16, @ptrCast(@alignCast(down_exp + @as(u64, r_sub) * row_stride + blk_off))).*;
                                const q_w1 = @as(Wide16, @ptrCast(@alignCast(down_exp + @as(u64, r_sub + 4) * row_stride + blk_off))).*;
                                q_smem_v4[r_sub * 8 + (r_run ^ r_sub)] = q_w0;
                                q_smem_v4[(r_sub + 4) * 8 + (r_run ^ (r_sub + 4))] = q_w1;
                                asm volatile ("bar.sync 0;");

                                const header = @as(Wide16, @ptrCast(@alignCast(down_row + 128 * n_blocks + @as(u64, blk) * 16))).*;
                                inline for (0..8) |sub32| {
                                    const factors = quant.k_quants.decodeHeaderK4(header, @intCast(sub32));
                                    const swiz_c = @as(u32, @intCast(sub32)) ^ group_id;
                                    const base_w = (group_id * 8 + swiz_c) * 4 + (tid & 1);
                                    inline for (0..2) |half| {
                                        const sub: u32 = @intCast(sub32 * 2 + half);
                                        const ql_w = q_smem_u32[base_w + @as(u32, @intCast(half)) * 2];
                                        const w_a = if ((tid & 2) != 0) (ql_w >> 4) & 0x0f0f0f0f else ql_w & 0x0f0f0f0f;
                                        immaAccumSub(x, tile_t, true, sub, group_id, tid, w_a, factors.scale, factors.min, &accs);
                                    }
                                }
                                if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;");
                            }

                            inline for (0..n_tiles) |nt| {
                                const t0: u32 = @intCast(nt * 8 + tid * 2);
                                const t1: u32 = t0 + 1;
                                if (t0 < tile_len) {
                                    const pk = items_ptr[offset + k_base + t0];
                                    b.reg("moe_down", pk >> 3)[(pk & 7) * width + row] = accs[2 * nt + 0];
                                }
                                if (t1 < tile_len) {
                                    const pk = items_ptr[offset + k_base + t1];
                                    b.reg("moe_down", pk >> 3)[(pk & 7) * width + row] = accs[2 * nt + 1];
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
        /// into `res_hc` (`live * width` threads, updating all 4 streams).
        fn moeCombinePrefill() desc.Phase {
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * width;
                }
                fn run(_: anytype, b: anytype, item: u32) void {
                    const token = item / width;
                    const col = item % width;
                    const weights = b.reg("moe_weights", token);
                    const down = b.reg("moe_down", token);
                    var acc: f32 = 0;
                    inline for (0..dims.top_k) |pick| {
                        acc = @mulAdd(f32, down[pick * width + col], weights[pick], acc);
                    }
                    const shexp_g = mathx.fastSigmoid(b.reg("shexp_g_logit", token)[0]);
                    const ffn_val = acc + b.reg("shexp_out", token)[col] * shexp_g;
                    const inject = b.regEntry("hc_inject", token, 1);
                    const res = b.reg("res_hc", token);
                    inline for (0..dims.hc_mult) |stream| {
                        const idx = stream * width + col;
                        res[idx] = res[idx] + ffn_val * (2.0 * mathx.fastSigmoid(inject[stream]));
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
