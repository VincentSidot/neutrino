//! Qwen4 batched prefill Sparse MoE (`256` routed expert-grouped + `1` shared expert).

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const prim = @import("../prim.zig");
const family = @import("root.zig");
const sealkv = @import("sealkv.zig");
const tc = @import("prefill_tc.zig");

const byWarp = prim.byWarp;
const Operand = prim.Operand;
const prefillExpertRow = tc.prefillExpertRow;
const quantizeSub32 = tc.quantizeSub32;
const shflIdx = tc.shflIdx;
const stageImmaSuperblock = tc.stageImmaSuperblock;
const stageIndirectImmaSuperblock = tc.stageIndirectImmaSuperblock;
const imma1632AccumSub32 = tc.imma1632AccumSub32;
const stageImmaSuperblock32 = tc.stageImmaSuperblock32;
const stageIndirectImmaSuperblock32 = tc.stageIndirectImmaSuperblock32;
const imma1632AccumQ5KBlockCompact = tc.imma1632AccumQ5KBlockCompact;
const stageOperandTile = tc.stageOperandTile;
const stageIndirectOperandTile = tc.stageIndirectOperandTile;
const prefillGemm = tc.prefillGemm;
const prefillFloatGemm = tc.prefillFloatGemm;

/// Batched prefill operations for this Qwen4 subsystem.
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const ctx = tc.PrefillCtx(cfg);
    const dims = ctx.dims;
    const width = ctx.width;
    const cur_op = ctx.cur_op;

    return struct {
        // ---- Sparse MoE (`256` routed + `1` shared, expert-grouped!) -------

        /// Batched expert-grouped Sparse MoE + shared expert prefill phases.
        pub const moe_phases: []const desc.Phase = &[_]desc.Phase{
            prefillFloatGemm("ffn_moe_logits", "ffn_gate_inp", dims.n_expert, width, "cur", 1, "moe_logits"),
            prim.alone(byWarp("shexp_g_logit", 1, null, shexpGatePart, shexpGateStore)),
            moeTopkPrefill(),
            moeGroupByExpert(),
            shexpPrefillGateUp(),
            shexpPrefillDown(),
        } ++ (if (model.desc.moe_g8i8)
            &[_]desc.Phase{
                rht256QuantPrefillPhase("moe_cur_rht_prefill", "ffn_gate_exps", "cur", 1, width / 256, "moe_cur_q", "moe_cur_s", "moe_cur_n"),
                moePrefillGateUp(),
                rht256QuantPrefillPhase("moe_h_rht_prefill", "ffn_down_exps", "moe_hidden", 0, dims.top_k * (dims.d_ff / 256), "moe_hq", "moe_hs", "moe_hn"),
                moePrefillDown(),
                moeCombinePrefill(),
            }
        else
            &[_]desc.Phase{
                moePrefillGateUp(),
                moePrefillDown(),
                moeCombinePrefill(),
            });

        /// Block-256 `sealkv.rht256Warp` + `quantizeSub32` (`Q8_32` for `IMMA.16832`)
        /// on batched prefill MoE activations when `guard_field` is `.g8i8`.
        fn rht256QuantPrefillPhase(
            comptime name: []const u8,
            comptime guard_field: []const u8,
            comptime src_reg: []const u8,
            comptime src_entry: u32,
            comptime blocks_per_tok: u32,
            comptime dst_q: []const u8,
            comptime dst_s: []const u8,
            comptime dst_n: []const u8,
        ) desc.Phase {
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * blocks_per_tok * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    if (comptime builtin.cpu.arch != .nvptx64 or @TypeOf(b).format(guard_field) != .g8i8) return;
                    const block_global = item / quant.float.row_lanes;
                    const token = block_global / blocks_per_tok;
                    const blk = block_global % blocks_per_tok;
                    const lane = x.lane;
                    const src_base = (if (src_entry == 0) b.reg(src_reg, token) else b.regEntry(src_reg, token, src_entry)) + blk * 256;
                    const smem = x.staged(f32, 0);
                    var v: [8]f32 = undefined;
                    inline for (0..8) |i| v[i] = src_base[lane * 8 + @as(u32, @intCast(i))];
                    sealkv.rht256Warp(&v, lane);
                    inline for (0..8) |i| smem[lane * 8 + @as(u32, @intCast(i))] = v[i];
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    if (comptime quant.act.bits == 8) {
                        if (lane < 8) {
                            const sub = blk * 16 + lane * 2;
                            quantizeSub32(
                                smem + lane * 32,
                                b.regInts(dst_q, token) + sub * quant.act.words,
                                b.reg(dst_s, token) + sub,
                                b.regAs(i32, dst_n, token) + sub,
                            );
                        }
                    } else {
                        if (lane < 16) {
                            const sub = blk * 16 + lane;
                            quant.act.quantizeSub(
                                quant.rows.act_order,
                                smem + lane * 16,
                                b.regInts(dst_q, token) + sub * quant.act.words,
                                &b.reg(dst_s, token)[sub],
                                &b.regAs(i32, dst_n, token)[sub],
                            );
                        }
                    }
                }
            };
            return .{
                .name = name,
                .lanes = quant.float.row_lanes,
                .items = impl.items,
                .run = impl.run,
                .scratch_bytes = 256 * 4,
                .own_grid = true,
            };
        }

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
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                                imma1632AccumQ5KBlockCompact(x, tile_t, tile_len, w_row0 + @as(u64, blk) * 176, w_row1 + @as(u64, blk) * 176, group_id, tid, &accs_lo, &accs_hi);
                            } else {
                                stageImmaSuperblock(x, b, cur_op, tile_t, false, tile_start, tile_len, blk * 16);
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                            asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                        if (x.lane < tile_len) {
                            const tok = tile_start + x.lane;
                            quant.act.quantizeSub(quant.rows.act_order, hid + x.lane * per_cta, b.regInts("shexp_hq", tok) + sub_in_pick * quant.act.words, &b.reg("shexp_hs", tok)[sub_in_pick], &b.regAs(i32, "shexp_hn", tok)[sub_in_pick]);
                        }
                        if (tile_start + tile_t < live) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        comptime std.debug.assert((gate_fmt == .iq4_xs and up_fmt == .iq4_xs) or (gate_fmt == .q5_k and up_fmt == .q5_k) or (gate_fmt == .g8i8 and up_fmt == .g8i8));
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

                        if (comptime gate_fmt == .g8i8) {
                            const moe_cur_op: Operand = .{ .words = "moe_cur_q", .scales = "moe_cur_s", .sums = "moe_cur_n" };
                            const Half = *align(2) addrspace(w_space) const f16;
                            const lut_smem = x.staged(@Vector(2, u32), act_smem_bytes + 4096);
                            quant.g8i8.stageLut(lut_smem, x.lane, per_cta * quant.float.row_lanes);
                            const w_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * 64;
                            const w_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * 256;
                            const ld_row = member >> 1; // 0..15
                            const ld_half = member & 1; // 0..1 (each loads 32 B = 2 x LDG.E.128)

                            var blk: u32 = 0;
                            while (blk < n_blocks) : (blk += 1) {
                                stageIndirectImmaSuperblock(x, b, moe_cur_op, tile_t, false, items_ptr, offset + k_base, tile_len, 0, blk * 16);
                                const blk_off = @as(u64, blk) * 64 + @as(u64, ld_half) * 32;
                                w_smem_v4[ld_row * 4 + ld_half * 2 + 0] = @as(Wide16, @ptrCast(@alignCast(w_exp + @as(u64, ld_row) * row_stride + blk_off))).*;
                                w_smem_v4[ld_row * 4 + ld_half * 2 + 1] = @as(Wide16, @ptrCast(@alignCast(w_exp + @as(u64, ld_row) * row_stride + blk_off + 16))).*;
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                                const s0: f32 = @as(Half, @ptrCast(@alignCast(w_row0 + 64 * n_blocks + @as(u64, blk) * 2))).*;
                                const s1: f32 = @as(Half, @ptrCast(@alignCast(w_row1 + 64 * n_blocks + @as(u64, blk) * 2))).*;
                                inline for (0..8) |sub32| {
                                    const w0_lo = w_smem_u32[group_id * 16 + sub32 * 2];
                                    const w0_hi = w_smem_u32[group_id * 16 + sub32 * 2 + 1];
                                    const w1_lo = w_smem_u32[(group_id + 8) * 16 + sub32 * 2];
                                    const w1_hi = w_smem_u32[(group_id + 8) * 16 + sub32 * 2 + 1];
                                    imma1632AccumSub32(
                                        x,
                                        tile_t,
                                        false,
                                        tile_len,
                                        @intCast(sub32),
                                        group_id,
                                        tid,
                                        quant.g8i8.decodeQuad4(lut_smem, w0_lo, tid),
                                        quant.g8i8.decodeQuad4(lut_smem, w1_lo, tid),
                                        quant.g8i8.decodeQuad4(lut_smem, w0_hi, tid),
                                        quant.g8i8.decodeQuad4(lut_smem, w1_hi, tid),
                                        s0,
                                        s1,
                                        0,
                                        0,
                                        &accs_lo,
                                        &accs_hi,
                                    );
                                }
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                            }
                        } else if (comptime gate_fmt == .q5_k) {
                            var blk: u32 = 0;
                            while (blk < n_blocks) : (blk += 1) {
                                stageIndirectImmaSuperblock32(x, b, cur_op, tile_t, true, items_ptr, offset + k_base, tile_len, 0, blk * 16);
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                                imma1632AccumQ5KBlockCompact(x, tile_t, tile_len, w_row0 + @as(u64, blk) * 176, w_row1 + @as(u64, blk) * 176, group_id, tid, &accs_lo, &accs_hi);
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                        if (comptime @TypeOf(b).format("ffn_down_exps") == .g8i8) {
                            var idx_w: u32 = x.lane;
                            const total_f32 = tile_len * 32;
                            while (idx_w < total_f32) : (idx_w += per_cta * quant.float.row_lanes) {
                                const t_idx = idx_w >> 5;
                                const col = idx_w & 31;
                                const pk = items_ptr[offset + k_base + t_idx];
                                const tok = pk >> 3;
                                const pick = pk & 7;
                                b.reg("moe_hidden", tok)[pick * dims.d_ff + cta_chunk * 32 + col] = hid[idx_w];
                            }
                        } else if (x.lane < tile_len) {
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                        if (x.lane < tile_len) {
                            const pk = items_ptr[offset + k_base + x.lane];
                            const tok = pk >> 3;
                            const pick = pk & 7;
                            const sub = pick * subs_ff + sub_in_pick;
                            quant.act.quantizeSub(quant.rows.act_order, hid + x.lane * per_cta, b.regInts("moe_hq", tok) + sub * quant.act.words, &b.reg("moe_hs", tok)[sub], &b.regAs(i32, "moe_hn", tok)[sub]);
                        }
                        if (k_base + tile_t < count) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        comptime std.debug.assert(down_fmt == .q4_k or down_fmt == .q5_k or down_fmt == .g8i8);
                        const row_stride = comptime down_fmt.deviceBytes(dims.d_ff, 1);
                        const down_exp = prefillExpertRow(cfg.elastic_vram, b, "ffn_down_exps", expert, warp_row0, width, row_stride);
                        const down_row0 = prefillExpertRow(cfg.elastic_vram, b, "ffn_down_exps", expert, row0, width, row_stride);
                        const down_row1 = prefillExpertRow(cfg.elastic_vram, b, "ffn_down_exps", expert, row1, width, row_stride);
                        const w_space = comptime @typeInfo(@TypeOf(down_row0)).pointer.attrs.@"addrspace" orelse .generic;
                        const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
                        const items_ptr = b.regInts("moe_exp_items", 0);

                        var accs_lo: [2 * n_tiles]f32 = @splat(0);
                        var accs_hi: [2 * n_tiles]f32 = @splat(0);

                        if (comptime down_fmt == .g8i8) {
                            const Word = *align(4) addrspace(w_space) const u32;
                            const Half = *align(2) addrspace(w_space) const f16;
                            const lut_smem = x.staged(@Vector(2, u32), act_smem_bytes + 4096);
                            quant.g8i8.stageLut(lut_smem, x.lane, per_cta * quant.float.row_lanes);
                            const w_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * 256;
                            const ld_row = member >> 1; // 0..15
                            const ld_half = member & 1; // 0..1 -> 8 u32 (32 B)

                            var blk: u32 = 0;
                            while (blk < n_blocks) : (blk += 1) {
                                stageIndirectImmaSuperblock(x, b, moe_op, tile_t, false, items_ptr, offset + k_base, tile_len, subs_ff, blk * 16);
                                const row_ptr = down_exp + @as(u64, ld_row) * row_stride + @as(u64, blk) * 64 + @as(u64, ld_half) * 32;
                                inline for (0..8) |w_i| {
                                    w_smem_u32[ld_row * 16 + ld_half * 8 + @as(u32, @intCast(w_i))] = @as(Word, @ptrCast(@alignCast(row_ptr + @as(u64, w_i) * 4))).*;
                                }
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                                const s0: f32 = @as(Half, @ptrCast(@alignCast(down_row0 + 64 * n_blocks + @as(u64, blk) * 2))).*;
                                const s1: f32 = @as(Half, @ptrCast(@alignCast(down_row1 + 64 * n_blocks + @as(u64, blk) * 2))).*;
                                inline for (0..8) |sub32| {
                                    const w0_lo = w_smem_u32[group_id * 16 + sub32 * 2];
                                    const w0_hi = w_smem_u32[group_id * 16 + sub32 * 2 + 1];
                                    const w1_lo = w_smem_u32[(group_id + 8) * 16 + sub32 * 2];
                                    const w1_hi = w_smem_u32[(group_id + 8) * 16 + sub32 * 2 + 1];
                                    imma1632AccumSub32(
                                        x,
                                        tile_t,
                                        false,
                                        tile_len,
                                        @intCast(sub32),
                                        group_id,
                                        tid,
                                        quant.g8i8.decodeQuad4(lut_smem, w0_lo, tid),
                                        quant.g8i8.decodeQuad4(lut_smem, w1_lo, tid),
                                        quant.g8i8.decodeQuad4(lut_smem, w0_hi, tid),
                                        quant.g8i8.decodeQuad4(lut_smem, w1_hi, tid),
                                        s0,
                                        s1,
                                        0,
                                        0,
                                        &accs_lo,
                                        &accs_hi,
                                    );
                                }
                                if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                            }
                        } else if (comptime down_fmt == .q5_k) {
                            var blk: u32 = 0;
                            while (blk < n_blocks) : (blk += 1) {
                                stageIndirectImmaSuperblock32(x, b, moe_op, tile_t, true, items_ptr, offset + k_base, tile_len, subs_ff, blk * 16);
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                                imma1632AccumQ5KBlockCompact(x, tile_t, tile_len, down_row0 + @as(u64, blk) * 176, down_row1 + @as(u64, blk) * 176, group_id, tid, &accs_lo, &accs_hi);
                                if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                                asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                                if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        if (k_base + tile_t < count) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
