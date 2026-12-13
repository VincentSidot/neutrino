//! Qwen4 LM Head, on-device 2-stage argmax, and native MTP (`blk.40`) prep ops.

const std = @import("std");
const quant = @import("quant");
const model = @import("model");
const desc = model.desc;
const prim = @import("../prim.zig");
const family = @import("root.zig");
const hc = @import("hc.zig");

const view = prim.view;
const rmsScale = prim.rmsScale;
const Operand = prim.Operand;
const quantise = prim.quantise;
const gemv = prim.gemv;
const hcMix = hc.hcMix;
const hcMixFused = hc.hcMixFused;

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
