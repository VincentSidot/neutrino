//! Qwen4 Embedding, Hyper-Connections (`mHC`) mixing/combining, and split-K
//! attention-output GEMV phases.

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
const tap = prim.tap;
const view = prim.view;
const rmsScale = prim.rmsScale;
const Operand = prim.Operand;
const quantise = prim.quantise;
const gemv = prim.gemv;

/// Attaches a named tap output to a `desc.Phase`.
pub fn withTap(comptime phase: desc.Phase, comptime output: desc.Output) desc.Phase {
    var out = phase;
    out.output = output;
    return out;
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
/// Unfused Hyper-Connections pre-layer stream mixing.
pub fn hcMix(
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
/// Fused Hyper-Connections pre-layer stream mixing.
pub fn hcMixFused(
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
/// Hyper-Connections post-block residual combine.
pub fn hcCombine(comptime dims: family.Dims, comptime slot_entry: u32, comptime tap_name: []const u8, comptime src_reg: []const u8, comptime save_reg: ?[]const u8) desc.Phase {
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
pub fn splitK2Q8Gemv(comptime name: []const u8, comptime field: []const u8, comptime out_rows: u32, comptime in_elems: u32, comptime op: Operand, comptime max_rows: u32) desc.Phase {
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
