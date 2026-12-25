//! Qwen4 Sparse MoE (256 routed top-8 + gated shared expert) decode operations.

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const prim = @import("../prim.zig");
const ops = @import("../ops/root.zig");
const family = @import("root.zig");
const hc = @import("hc.zig");
const ctx_mod = @import("ctx.zig");
const sealkv = @import("sealkv.zig");

const each = prim.each;
const byWarp = prim.byWarp;
const floatRowPart = prim.floatRowPart;
const tap = prim.tap;
const quantise = prim.quantise;
const gemv = prim.gemv;
const floatGemv = prim.floatGemv;
const withTap = hc.withTap;

/// Decode operations for Qwen4 Sparse MoE + shared expert blocks.
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const ctx = ctx_mod.Ctx(cfg);
    const dims = ctx.dims;
    const width = ctx.width;
    const cur_op = ctx.cur_op;
    const shexp_op = ctx.shexp_op;
    const expertRow = ctx.expertRow;
    const logMoePick = ctx.logMoePick;

    return struct {
        /// Level-0 unfused Sparse MoE + shared expert phases.
        pub const moe_phases: []const desc.Phase = (if (model.desc.moe_g8i8)
            &[_]desc.Phase{
                quantise("moe_cur_quant", "cur", 1, width, cur_op, 0),
                rht256QuantPhase("moe_cur_rht_quant", "ffn_gate_exps", "cur", 1, width / 256, "moe_cur_q", "moe_cur_s", "moe_cur_n", false),
            }
        else
            &[_]desc.Phase{
                quantise("moe_cur_quant", "cur", 1, width, cur_op, 0),
            }) ++ &[_]desc.Phase{
            floatGemv("ffn_moe_logits", "ffn_gate_inp", dims.n_expert, width, "cur", 1, "moe_logits", tap("moe_logits")),
            each("ffn_moe_topk", dims.n_expert, tap("moe_topk"), routeTopK),
            each("ffn_moe_weights", 1, null, routeWeights),
            moeExpertGemv("ffn_moe_gate", "ffn_gate_exps", dims.d_ff, width, "cur_q", "cur_s", "cur_n", false, "moe_gate"),
            moeExpertGemv("ffn_moe_up", "ffn_up_exps", dims.d_ff, width, "cur_q", "cur_s", "cur_n", false, "moe_up"),
            each("ffn_moe_swiglu", dims.top_k * dims.d_ff, tap("moe_hidden"), moeSwiglu),
        } ++ (if (model.desc.moe_g8i8)
            &[_]desc.Phase{
                rht256QuantPhase("moe_h_rht_quant", "ffn_down_exps", "moe_hidden", 0, dims.top_k * (dims.d_ff / 256), "moe_hq", "moe_hs", "moe_hn", true),
            }
        else
            &[_]desc.Phase{
                each("moe_h_quant", dims.top_k * dims.d_ff / quant.act.sub_elems, null, quantiseMoeHidden),
            }) ++ &[_]desc.Phase{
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

        /// Level-1 fused Sparse MoE + shared expert phases.
        pub const moe_fused_phases: []const desc.Phase = if (model.desc.moe_g8i8)
            &.{
                rht256QuantPhase("moe_cur_rht_quant", "ffn_gate_exps", "cur", 1, width / 256, "moe_cur_q", "moe_cur_s", "moe_cur_n", false),
                routerAndShexpPhase(),
                moeAndShexpGateUpSwiglu(),
                rht256QuantPhase("moe_h_rht_quant", "ffn_down_exps", "moe_hidden", 0, dims.top_k * (dims.d_ff / 256), "moe_hq", "moe_hs", "moe_hn", false),
                moeAndShexpDown(),
            }
        else
            &.{
                routerAndShexpPhase(),
                moeAndShexpGateUpSwiglu(),
                moeAndShexpDown(),
            };

        /// Block-256 Randomized Hadamard Transform (`sealkv.rht256Warp`) + 16-elem
        /// `act.quantizeSub` for `g8i8` MoE inputs (`cur` and `moe_hidden`).
        /// Becomes a zero-work no-op on layers whose `guard_field` is not `.g8i8`
        /// (e.g. `blk.40` MTP), unless `fallback_unrotated` is set (Level-0 `ops`).
        fn rht256QuantPhase(
            comptime name: []const u8,
            comptime guard_field: []const u8,
            comptime src_reg: []const u8,
            comptime src_entry: u32,
            comptime blocks_per_tok: u32,
            comptime dst_q: []const u8,
            comptime dst_s: []const u8,
            comptime dst_n: []const u8,
            comptime fallback_unrotated: bool,
        ) desc.Phase {
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * blocks_per_tok * quant.float.row_lanes;
                }
                fn run(x: anytype, b: anytype, item: u32) void {
                    const is_g8 = comptime (@TypeOf(b).format(guard_field) == .g8i8);
                    if (comptime !is_g8 and !fallback_unrotated) return;
                    const block_global = item / quant.float.row_lanes;
                    const token = block_global / blocks_per_tok;
                    const blk = block_global % blocks_per_tok;
                    const src_base = (if (src_entry == 0) b.reg(src_reg, token) else b.regEntry(src_reg, token, src_entry)) + blk * 256;
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const lane = x.lane;
                        const smem = x.staged(f32, 0);
                        var v: [8]f32 = undefined;
                        inline for (0..8) |i| v[i] = src_base[lane * 8 + @as(u32, @intCast(i))];
                        if (comptime is_g8) sealkv.rht256Warp(&v, lane);
                        inline for (0..8) |i| smem[lane * 8 + @as(u32, @intCast(i))] = v[i];
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                    } else if (x.lane == 0) {
                        var tmp: [256]f32 = undefined;
                        for (0..256) |i| tmp[i] = src_base[i];
                        if (comptime is_g8) sealkv.rht256Cpu(&tmp);
                        for (0..16) |sub_i| {
                            const sub = blk * 16 + @as(u32, @intCast(sub_i));
                            quant.act.quantizeSub(
                                quant.rows.act_order,
                                tmp[sub_i * 16 ..].ptr,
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
            const cold_ids_off: u32 = masks_off + 16;
            const cold_w_off: u32 = cold_ids_off + cfg.max_rows * dims.top_k * 4;
            const cold_tok_off: u32 = cold_w_off + cfg.max_rows * dims.top_k * 4;
            const hybrid_smem_end: u32 = cold_tok_off + cfg.max_rows * 4;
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
                                : .{ .memory = true });
                            const is_last: u32 = @intFromBool(old == n_rows - 1);
                            if (is_last != 0) {
                                asm volatile ("st.global.relaxed.gpu.u32 [%[ptr]], 0;"
                                    :
                                    : [ptr] "l" (done_ptr),
                                    : .{ .memory = true });
                            }
                            x.staged(u32, flag_off)[0] = is_last;
                        }
                        if (comptime cfg.elastic_vram) {
                            if (x.lane < cfg.max_rows) x.staged(u32, cold_tok_off)[x.lane] = 0;
                        }
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                        if (x.staged(u32, flag_off)[0] == 0) return;

                        const hm = ops.moe.hybrid_mailbox;
                        const moe_ctrl_all = if (comptime cfg.elastic_vram) b.regInts("moe_probs", 0) else @as(void, {});
                        const hybrid_on: bool = if (comptime cfg.elastic_vram)
                            (moe_ctrl_all[hm.ctrl_word_offset] == hm.ctrl_magic)
                        else
                            false;
                        const hyb_host_base: u64 = if (comptime cfg.elastic_vram)
                            (if (hybrid_on)
                                (@as(u64, moe_ctrl_all[hm.ctrl_word_offset + 4]) | (@as(u64, moe_ctrl_all[hm.ctrl_word_offset + 5]) << 32))
                            else
                                0)
                        else
                            0;
                        const hyb_host_end: u64 = if (comptime cfg.elastic_vram)
                            (if (hybrid_on)
                                (@as(u64, moe_ctrl_all[hm.ctrl_word_offset + 6]) | (@as(u64, moe_ctrl_all[hm.ctrl_word_offset + 7]) << 32))
                            else
                                0)
                        else
                            0;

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
                            var picked_exp: if (cfg.elastic_vram) u32 else void = if (cfg.elastic_vram) 0 else @as(void, {});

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
                                    if (comptime cfg.elastic_vram) {
                                        picked_exp = best_idx;
                                    } else {
                                        b.regInts("moe_topk", token)[pick] = best_idx;
                                        logMoePick(b, token, pick, best_idx);
                                        if (comptime cfg.max_rows > 1) smem_topk[token * dims.top_k + pick] = best_idx;
                                    }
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
                            if (comptime !cfg.elastic_vram) {
                                if (lane < dims.top_k) {
                                    b.reg("moe_weights", token)[lane] = exp_val * (1.0 / sum_exp);
                                }
                            } else {
                                const raw_w = exp_val * (1.0 / sum_exp);
                                const case_ctrl = b.regInts("moe_probs", 0);
                                const case_hdr = case_ctrl[0];
                                // Opt-in CASE (#94): active only when `moe_probs[0]` carries magic `0xCA5E_xxxx`
                                // and non-zero mode (1 = cold_pcie_only, 2 = always). Default zero = exact baseline.
                                if ((case_hdr & 0xffff_0000) == 0xca5e_0000 and (case_hdr & 0x3) != 0) {
                                    const case_mode = case_hdr & 0x3;
                                    const renorm = (case_hdr & 4) != 0;
                                    const min_kept_raw = (case_hdr >> 4) & 0xf;
                                    const min_kept: u32 = @max(@as(u32, 1), @as(u32, @min(min_kept_raw, dims.top_k)));
                                    const use_scales = (case_hdr & 0x100) != 0;
                                    const tau: f32 = @bitCast(case_ctrl[1]);

                                    var is_cold = false;
                                    if (case_mode == 2) {
                                        is_cold = (lane < dims.top_k);
                                    } else if (lane < dims.top_k) {
                                        const host_base = @as(u64, case_ctrl[2]) | (@as(u64, case_ctrl[3]) << 32);
                                        const host_end = @as(u64, case_ctrl[4]) | (@as(u64, case_ctrl[5]) << 32);
                                        const gate_base = b.tensor("ffn_gate_exps");
                                        const g_space = comptime @typeInfo(@TypeOf(gate_base)).pointer.attrs.@"addrspace" orelse .generic;
                                        const gate_tbl: [*]addrspace(g_space) const u64 = @ptrCast(@alignCast(gate_base));
                                        const exp_ptr = gate_tbl[picked_exp];
                                        is_cold = (exp_ptr >= host_base) and (exp_ptr < host_end);
                                    }

                                    var scale_i: f32 = 1.0;
                                    if (use_scales and lane < dims.top_k) {
                                        const scales_addr = @as(u64, case_ctrl[6]) | (@as(u64, case_ctrl[7]) << 32);
                                        const lyr = b.layer();
                                        if (scales_addr != 0 and lyr < 40) {
                                            const s_ptr: [*]addrspace(.global) const f32 = @ptrFromInt(scales_addr);
                                            scale_i = s_ptr[@as(u64, lyr) * dims.n_expert + picked_exp];
                                        }
                                    }

                                    const contrib: f32 = if (lane < dims.top_k) raw_w * scale_i else 0.0;
                                    const contrib_bits: u32 = @bitCast(contrib);
                                    var total_contrib: f32 = 0.0;
                                    inline for (0..dims.top_k) |lane_i| {
                                        const src_lane: u32 = @intCast(lane_i);
                                        const c_bits = asm volatile ("shfl.sync.idx.b32 %[out], %[in], %[lane], 0x1f, 0xffffffff;"
                                            : [out] "=r" (-> u32),
                                            : [in] "r" (contrib_bits),
                                              [lane] "r" (src_lane),
                                        );
                                        total_contrib += @as(f32, @bitCast(c_bits));
                                    }
                                    const ratio: f32 = if (total_contrib > 0.0) contrib / total_contrib else 0.0;
                                    const is_cand: bool = (lane < dims.top_k) and is_cold and (ratio < tau);
                                    const is_mand: bool = (lane < dims.top_k) and !is_cand;

                                    const cand_mask = asm volatile (
                                        \\{
                                        \\  .reg .pred %p;
                                        \\  setp.ne.u32 %p, %[pred], 0;
                                        \\  vote.sync.ballot.b32 %[out], %p, 0xffffffff;
                                        \\}
                                        : [out] "=r" (-> u32),
                                        : [pred] "r" (@as(u32, @intFromBool(is_cand))),
                                    ) & 0xff;
                                    const mand_mask = asm volatile (
                                        \\{
                                        \\  .reg .pred %p;
                                        \\  setp.ne.u32 %p, %[pred], 0;
                                        \\  vote.sync.ballot.b32 %[out], %p, 0xffffffff;
                                        \\}
                                        : [out] "=r" (-> u32),
                                        : [pred] "r" (@as(u32, @intFromBool(is_mand))),
                                    ) & 0xff;
                                    const n_mand: u32 = @popCount(mand_mask);
                                    const need_extra: u32 = if (n_mand < min_kept) min_kept - n_mand else 0;

                                    var cand_rank: u32 = 0;
                                    inline for (0..dims.top_k) |lane_i| {
                                        const src_lane: u32 = @intCast(lane_i);
                                        const other_bits = asm volatile ("shfl.sync.idx.b32 %[out], %[in], %[lane], 0x1f, 0xffffffff;"
                                            : [out] "=r" (-> u32),
                                            : [in] "r" (contrib_bits),
                                              [lane] "r" (src_lane),
                                        );
                                        const other_c: f32 = @bitCast(other_bits);
                                        const other_is_cand = (cand_mask & (@as(u32, 1) << @intCast(lane_i))) != 0;
                                        if (is_cand and other_is_cand and (other_c > contrib or (other_c == contrib and src_lane < lane))) {
                                            cand_rank += 1;
                                        }
                                    }

                                    const do_skip: bool = is_cand and (cand_rank >= need_extra);
                                    const kept_w: f32 = if (lane < dims.top_k and !do_skip) raw_w else 0.0;
                                    var final_w: f32 = kept_w;
                                    if (renorm) {
                                        const kw_bits: u32 = @bitCast(kept_w);
                                        var sum_kept: f32 = 0.0;
                                        inline for (0..dims.top_k) |lane_i| {
                                            const src_lane: u32 = @intCast(lane_i);
                                            const w_bits = asm volatile ("shfl.sync.idx.b32 %[out], %[in], %[lane], 0x1f, 0xffffffff;"
                                                : [out] "=r" (-> u32),
                                                : [in] "r" (kw_bits),
                                                  [lane] "r" (src_lane),
                                            );
                                            sum_kept += @as(f32, @bitCast(w_bits));
                                        }
                                        if (sum_kept > 0.0) final_w = kept_w * (1.0 / sum_kept);
                                    }

                                    var out_exp: u32 = if (lane < dims.top_k and !do_skip) picked_exp else 0xffff_ffff;
                                    const log_exp: u32 = if (do_skip) (0x8000_0000 | picked_exp) else picked_exp;
                                    var offload_cpu = false;
                                    if (hybrid_on) {
                                        if (lane < dims.top_k and out_exp < dims.n_expert) {
                                            const gate_base = b.tensor("ffn_gate_exps");
                                            const g_space = comptime @typeInfo(@TypeOf(gate_base)).pointer.attrs.@"addrspace" orelse .generic;
                                            const gate_tbl: [*]addrspace(g_space) const u64 = @ptrCast(@alignCast(gate_base));
                                            const exp_ptr = gate_tbl[out_exp];
                                            offload_cpu = (exp_ptr >= hyb_host_base) and (exp_ptr < hyb_host_end);
                                        }
                                        const cold_ballot = asm volatile (
                                            \\{
                                            \\  .reg .pred %p;
                                            \\  setp.ne.u32 %p, %[pred], 0;
                                            \\  vote.sync.ballot.b32 %[out], %p, 0xffffffff;
                                            \\}
                                            : [out] "=r" (-> u32),
                                            : [pred] "r" (@as(u32, @intFromBool(offload_cpu))),
                                        ) & 0xff;
                                        if (lane == 0 and cold_ballot != 0) x.staged(u32, cold_tok_off)[token] = 1;
                                        if (lane < dims.top_k) {
                                            x.staged(u32, cold_ids_off)[token * dims.top_k + lane] = if (offload_cpu) out_exp else hm.invalid_expert;
                                            x.staged(f32, cold_w_off)[token * dims.top_k + lane] = if (offload_cpu) final_w else 0.0;
                                            if (offload_cpu) out_exp = hm.invalid_expert;
                                        }
                                    }
                                    if (lane < dims.top_k) {
                                        b.reg("moe_weights", token)[lane] = final_w;
                                        b.regInts("moe_topk", token)[lane] = out_exp;
                                        logMoePick(b, token, lane, log_exp);
                                        if (comptime cfg.max_rows > 1) smem_topk[token * dims.top_k + lane] = out_exp;
                                    }
                                } else {
                                    var out_exp: u32 = picked_exp;
                                    var offload_cpu = false;
                                    if (hybrid_on) {
                                        if (lane < dims.top_k) {
                                            const gate_base = b.tensor("ffn_gate_exps");
                                            const g_space = comptime @typeInfo(@TypeOf(gate_base)).pointer.attrs.@"addrspace" orelse .generic;
                                            const gate_tbl: [*]addrspace(g_space) const u64 = @ptrCast(@alignCast(gate_base));
                                            const exp_ptr = gate_tbl[picked_exp];
                                            offload_cpu = (exp_ptr >= hyb_host_base) and (exp_ptr < hyb_host_end);
                                        }
                                        const cold_ballot = asm volatile (
                                            \\{
                                            \\  .reg .pred %p;
                                            \\  setp.ne.u32 %p, %[pred], 0;
                                            \\  vote.sync.ballot.b32 %[out], %p, 0xffffffff;
                                            \\}
                                            : [out] "=r" (-> u32),
                                            : [pred] "r" (@as(u32, @intFromBool(offload_cpu))),
                                        ) & 0xff;
                                        if (lane == 0 and cold_ballot != 0) x.staged(u32, cold_tok_off)[token] = 1;
                                        if (lane < dims.top_k) {
                                            x.staged(u32, cold_ids_off)[token * dims.top_k + lane] = if (offload_cpu) picked_exp else hm.invalid_expert;
                                            x.staged(f32, cold_w_off)[token * dims.top_k + lane] = if (offload_cpu) raw_w else 0.0;
                                            if (offload_cpu) out_exp = hm.invalid_expert;
                                        }
                                    }
                                    if (lane < dims.top_k) {
                                        b.reg("moe_weights", token)[lane] = raw_w;
                                        b.regInts("moe_topk", token)[lane] = out_exp;
                                        logMoePick(b, token, lane, picked_exp);
                                        if (comptime cfg.max_rows > 1) smem_topk[token * dims.top_k + lane] = out_exp;
                                    }
                                }
                            }
                        }

                        if (comptime cfg.max_rows > 1 or cfg.elastic_vram) {
                            asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                        }
                        if (comptime cfg.max_rows > 1) {
                            const dedup_lanes: u32 = if (cfg.max_rows <= 4) quant.float.row_lanes else 2 * quant.float.row_lanes;
                            if (x.lane < dedup_lanes) {
                                const total_slots = live * dims.top_k;
                                const in_range = x.lane < total_slots;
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
                                const my_exp: u32 = if (in_range) smem_topk[x.lane] else 0xffffffff;
                                const valid = if (comptime cfg.elastic_vram) (in_range and my_exp < dims.n_expert) else in_range;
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
                                    asm volatile ("bar.sync 1, 64;" ::: .{ .memory = true });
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
                        if (comptime cfg.elastic_vram) {
                            if (hybrid_on) {
                                var cold_mask: u32 = 0;
                                inline for (0..cfg.max_rows) |tok_i| {
                                    if (tok_i < live and x.staged(u32, cold_tok_off)[tok_i] != 0) {
                                        cold_mask |= (@as(u32, 1) << @intCast(tok_i));
                                    }
                                }
                                if (cold_mask == 0) {
                                    if (x.lane == 0) moe_ctrl_all[hm.sync_wait_seq_word] = 0;
                                } else {
                                    const mb_addr = @as(u64, moe_ctrl_all[hm.ctrl_word_offset + 2]) | (@as(u64, moe_ctrl_all[hm.ctrl_word_offset + 3]) << 32);
                                    const mb_u32: [*]addrspace(.global) u32 = @ptrFromInt(mb_addr);
                                    const mb_f32: [*]addrspace(.global) f32 = @ptrFromInt(mb_addr);
                                    const total_slots = live * dims.top_k;
                                    if (x.lane < total_slots) {
                                        const tok = x.lane / dims.top_k;
                                        const pick = x.lane % dims.top_k;
                                        const mb_slot = tok * hm.max_top_k + pick;
                                        mb_u32[hm.cold_ids_u32 + mb_slot] = x.staged(u32, cold_ids_off)[x.lane];
                                        mb_f32[hm.cold_weights_u32 + mb_slot] = x.staged(f32, cold_w_off)[x.lane];
                                    }
                                    const q_words_per_row: u32 = (width / quant.act.sub_elems) * quant.act.words;
                                    const s_words_per_row: u32 = width / quant.act.sub_elems;
                                    inline for (0..cfg.max_rows) |tok_i| {
                                        if ((cold_mask & (@as(u32, 1) << @intCast(tok_i))) != 0) {
                                            const src_q = b.regInts("cur_q", tok_i);
                                            const src_s = b.reg("cur_s", tok_i);
                                            const dst_q = mb_u32 + hm.cur_q_u32 + tok_i * hm.cur_q_stride_u32;
                                            const dst_s = mb_f32 + hm.cur_s_u32 + tok_i * hm.cur_sub_stride_u32;
                                            var wi: u32 = x.lane;
                                            while (wi < q_words_per_row) : (wi += cta_lanes) {
                                                dst_q[wi] = src_q[wi];
                                            }
                                            if (x.lane < s_words_per_row) {
                                                dst_s[x.lane] = src_s[x.lane];
                                            }
                                        }
                                    }
                                    // Single convergent barrier before thread 0 publishes `req_seq` to CPU.
                                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                                    if (x.lane == 0) {
                                        const next_seq = moe_ctrl_all[hm.sync_seq_counter_word] + 1;
                                        mb_u32[hm.layer_u32] = b.layer();
                                        mb_u32[hm.live_rows_u32] = live;
                                        mb_u32[hm.cold_mask_u32] = cold_mask;
                                        moe_ctrl_all[hm.sync_wait_seq_word] = next_seq;
                                        moe_ctrl_all[hm.sync_vram_done_word] = 0;
                                        moe_ctrl_all[hm.sync_vram_poller_word] = 0;
                                        moe_ctrl_all[hm.sync_seq_counter_word] = next_seq;
                                        moe_ctrl_all[hm.sync_cold_mask_word] = cold_mask;
                                        asm volatile ("st.release.sys.global.u32 [%[ptr]], %[val];"
                                            :
                                            : [ptr] "l" (&mb_u32[hm.req_seq_u32]),
                                              [val] "r" (next_seq),
                                            : .{ .memory = true });
                                    }
                                }
                            }
                        }
                    } else if (first / cta_lanes == n_rows - 1 and x.lane == 0) {
                        var tok: u32 = 0;
                        while (tok < live) : (tok += 1) {
                            for (0..dims.n_expert) |expert| routeTopK(b, tok, @intCast(expert));
                            routeWeights(b, tok, 0);
                            if (comptime cfg.elastic_vram) {
                                applyCpuCaseSkip(b, tok);
                            }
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
                                if (comptime cfg.elastic_vram) {
                                    if (exp >= dims.n_expert) continue;
                                }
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
                .scratch_bytes = @max(cfg.max_rows * smem_stride * 4, if (cfg.elastic_vram) hybrid_smem_end else masks_off + 16),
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

        /// CPU-twin mirror of the GPU warp CASE filter in `routerAndShexpPhase` (`#94`).
        fn applyCpuCaseSkip(b: anytype, token: u32) void {
            const topk = b.regInts("moe_topk", token);
            const weights = b.reg("moe_weights", token);
            const case_ctrl = b.regInts("moe_probs", 0);
            const case_hdr = case_ctrl[0];
            if ((case_hdr & 0xffff_0000) != 0xca5e_0000 or (case_hdr & 0x3) == 0) {
                for (0..dims.top_k) |p| logMoePick(b, token, @intCast(p), topk[p]);
                return;
            }
            const case_mode = case_hdr & 0x3;
            const renorm = (case_hdr & 4) != 0;
            const min_kept_raw = (case_hdr >> 4) & 0xf;
            const min_kept: u32 = @max(@as(u32, 1), @as(u32, @min(min_kept_raw, dims.top_k)));
            const use_scales = (case_hdr & 0x100) != 0;
            const tau: f32 = @bitCast(case_ctrl[1]);
            const host_base = @as(u64, case_ctrl[2]) | (@as(u64, case_ctrl[3]) << 32);
            const host_end = @as(u64, case_ctrl[4]) | (@as(u64, case_ctrl[5]) << 32);
            const scales_addr = @as(u64, case_ctrl[6]) | (@as(u64, case_ctrl[7]) << 32);
            const gate_tbl: [*]const u64 = @ptrCast(@alignCast(b.tensor("ffn_gate_exps")));
            const lyr = b.layer();

            var contrib: [dims.top_k]f32 = undefined;
            var total_contrib: f32 = 0.0;
            var is_cold: [dims.top_k]bool = @splat(false);
            for (0..dims.top_k) |p| {
                const exp = topk[p];
                is_cold[p] = if (case_mode == 2) true else blk: {
                    const ptr = gate_tbl[exp];
                    break :blk (ptr >= host_base) and (ptr < host_end);
                };
                const sc: f32 = if (use_scales and scales_addr != 0 and lyr < 40)
                    @as([*]const f32, @ptrFromInt(scales_addr))[@as(u64, lyr) * dims.n_expert + exp]
                else
                    1.0;
                contrib[p] = weights[p] * sc;
                total_contrib += contrib[p];
            }
            var is_cand: [dims.top_k]bool = @splat(false);
            var n_mand: u32 = 0;
            for (0..dims.top_k) |p| {
                const ratio: f32 = if (total_contrib > 0.0) contrib[p] / total_contrib else 0.0;
                if (is_cold[p] and ratio < tau) {
                    is_cand[p] = true;
                } else {
                    n_mand += 1;
                }
            }
            const need_extra: u32 = if (n_mand < min_kept) min_kept - n_mand else 0;
            var do_skip: [dims.top_k]bool = @splat(false);
            var sum_kept: f32 = 0.0;
            for (0..dims.top_k) |p| {
                if (is_cand[p]) {
                    var rank: u32 = 0;
                    for (0..dims.top_k) |q| {
                        if (is_cand[q] and (contrib[q] > contrib[p] or (contrib[q] == contrib[p] and q < p))) {
                            rank += 1;
                        }
                    }
                    do_skip[p] = rank >= need_extra;
                }
                if (!do_skip[p]) sum_kept += weights[p];
            }
            const inv_kept: f32 = if (renorm and sum_kept > 0.0) 1.0 / sum_kept else 1.0;
            for (0..dims.top_k) |p| {
                const exp = topk[p];
                if (do_skip[p]) {
                    weights[p] = 0.0;
                    topk[p] = 0xffff_ffff;
                    logMoePick(b, token, @intCast(p), 0x8000_0000 | exp);
                } else {
                    if (renorm) weights[p] *= inv_kept;
                    logMoePick(b, token, @intCast(p), exp);
                }
            }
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
            const single_lut_off = std.mem.alignForward(usize, hidden_off + per_cta * 4, 8);
            comptime std.debug.assert(dims.d_ff == dims.d_ff_shared and dims.d_ff % per_cta == 0 and per_cta == quant.act.sub_elems);
            const impl = struct {
                fn items(rows: u32) u32 {
                    return rows * total_per_tok;
                }
                fn prepare(x: anytype, b: anytype, first: u32) void {
                    const token = first / total_per_tok;
                    const pick = (first % total_per_tok) / dims.d_ff;
                    if (comptime cfg.elastic_vram) {
                        if (pick < dims.top_k and b.regInts("moe_topk", token)[pick] >= dims.n_expert) return;
                    }
                    const is_g8_in = comptime (@TypeOf(b).format("ffn_gate_exps") == .g8i8);
                    if (comptime is_g8_in) {
                        if (pick < dims.top_k) {
                            prim.stageOperand(x, b.regInts("moe_cur_q", token), b.reg("moe_cur_s", token), b.regAs(i32, "moe_cur_n", token), subs);
                            quant.g8i8.stageLut(x.staged(@Vector(2, u32), single_lut_off), x.lane, quant.float.row_lanes * per_cta);
                            return;
                        }
                    }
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
                        if (comptime cfg.elastic_vram) {
                            if (expert >= dims.n_expert) return .{ 0, 0, 0, 0 };
                        }
                        const gate_fmt = comptime @TypeOf(b).format("ffn_gate_exps");
                        const up_fmt = comptime @TypeOf(b).format("ffn_up_exps");
                        const gate_row = expertRow(b, "ffn_gate_exps", expert, row, dims.d_ff, comptime gate_fmt.deviceBytes(width, 1));
                        const up_row = expertRow(b, "ffn_up_exps", expert, row, dims.d_ff, comptime up_fmt.deviceBytes(width, 1));
                        if (comptime gate_fmt == .g8i8 and up_fmt == .g8i8) {
                            const lut = x.staged(@Vector(2, u32), single_lut_off);
                            return .{
                                quant.g8i8.rowPartG8Lut(gate_row, width, lut, sq, ss, member),
                                quant.g8i8.rowPartG8Lut(up_row, width, lut, sq, ss, member),
                                0,
                                0,
                            };
                        }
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
                fn stores(x: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
                    const token = item / total_per_tok;
                    const idx = item % total_per_tok;
                    const pick = idx / dims.d_ff;
                    const row = idx % dims.d_ff;
                    const gate_val = totals[0];
                    const up_val = totals[1];
                    const act_val = (gate_val * mathx.fastSigmoid(gate_val)) * up_val;
                    if (comptime @TypeOf(b).format("ffn_down_exps") == .g8i8) {
                        if (pick < dims.top_k) {
                            b.reg("moe_hidden", token)[pick * dims.d_ff + row] = act_val;
                            return;
                        }
                    }
                    x.staged(f32, hidden_off)[row % per_cta] = act_val;
                }
                fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                    if (x.lane == 0) {
                        const token = first / total_per_tok;
                        const idx = first % total_per_tok;
                        const pick = idx / dims.d_ff;
                        const sub_in_pick = (idx % dims.d_ff) / quant.act.sub_elems;
                        if (pick < dims.top_k) {
                            if (comptime @TypeOf(b).format("ffn_down_exps") == .g8i8) return;
                            if (comptime cfg.elastic_vram) {
                                if (b.regInts("moe_topk", token)[pick] >= dims.n_expert) return;
                            }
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
                .scratch_bytes = if (model.desc.moe_g8i8) single_lut_off + quant.g8i8.lut_bytes else hidden_off + per_cta * 4,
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
            const shared_lut_off = std.mem.alignForward(usize, shared_hidden_off + cfg.max_rows * per_cta * 4, 8);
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
                    const use_g8 = comptime (@TypeOf(b).format("ffn_gate_exps") == .g8i8);
                    if (comptime use_g8) {
                        if (slot > 0) {
                            quant.g8i8.stageLut(x.staged(@Vector(2, u32), shared_lut_off), x.lane, quant.float.row_lanes * per_cta);
                            inline for (0..cfg.max_rows) |token| {
                                if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                                    prim.stageOperandAt(
                                        x,
                                        token * staged_cur,
                                        b.regInts("moe_cur_q", token),
                                        b.reg("moe_cur_s", token),
                                        b.regAs(i32, "moe_cur_n", token),
                                        subs,
                                    );
                                }
                            }
                            return;
                        }
                    }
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
                    if (comptime gate_fmt == .g8i8 and up_fmt == .g8i8) {
                        const lut = x.staged(@Vector(2, u32), shared_lut_off);
                        const pair = quant.g8i8.rowPartsG8PairLut(cfg.max_rows, gate_row, up_row, width, row_mask, lut, sqs, sss, member);
                        inline for (0..cfg.max_rows) |token| {
                            if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                                out[token * 2] = pair.gate[token];
                                out[token * 2 + 1] = pair.up[token];
                            }
                        }
                        return;
                    }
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
                    const meta: u32 = if (slot == 0)
                        (@as(u32, 1) << @as(u5, @intCast(live))) - 1
                    else blk: {
                        const uniq_idx = slot - 1;
                        if (uniq_idx >= b.regInts("moe_uniq_count", 0)[0]) return;
                        break :blk b.regInts("moe_uniq_meta", 0)[uniq_idx];
                    };
                    const row_mask = meta & 0xff;
                    if (comptime @TypeOf(b).format("ffn_down_exps") == .g8i8) {
                        if (slot > 0) {
                            inline for (0..cfg.max_rows) |token| {
                                if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                                    const pick = (meta >> @intCast(8 + token * 3)) & 0x7;
                                    const gate_val = totals[token * 2];
                                    const up_val = totals[token * 2 + 1];
                                    b.reg("moe_hidden", token)[pick * dims.d_ff + row] = (gate_val * mathx.fastSigmoid(gate_val)) * up_val;
                                }
                            }
                            return;
                        }
                    }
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
                    if (comptime @TypeOf(b).format("ffn_down_exps") == .g8i8) return;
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
                    const meta = b.regInts("moe_uniq_meta", 0)[uniq_idx];
                    const row_mask = meta & 0xff;
                    const gate_fmt = comptime @TypeOf(b).format("ffn_gate_exps");
                    const up_fmt = comptime @TypeOf(b).format("ffn_up_exps");
                    const gate_row = expertRow(b, "ffn_gate_exps", expert, row, dims.d_ff, comptime gate_fmt.deviceBytes(width, 1));
                    const up_row = expertRow(b, "ffn_up_exps", expert, row, dims.d_ff, comptime up_fmt.deviceBytes(width, 1));
                    if (comptime gate_fmt == .g8i8 and up_fmt == .g8i8) {
                        var sqs: [cfg.max_rows]@TypeOf(x.staged(u32, 0)) = undefined;
                        var sss: [cfg.max_rows]@TypeOf(x.staged(f32, 0)) = undefined;
                        inline for (0..cfg.max_rows) |token| {
                            sqs[token] = x.staged(u32, token * staged_cur);
                            sss[token] = x.staged(f32, token * staged_cur + subs * quant.act.words * 4);
                        }
                        const lut = x.staged(@Vector(2, u32), shared_lut_off);
                        const pair = quant.g8i8.rowPartsG8PairLut(cfg.max_rows, gate_row, up_row, width, row_mask, lut, sqs, sss, member);
                        inline for (0..cfg.max_rows) |token| {
                            if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                                const gate_val = quant.group.warpSum(quant.float.row_lanes, pair.gate[token]);
                                const up_val = quant.group.warpSum(quant.float.row_lanes, pair.up[token]);
                                if (member == 0) {
                                    const act_val = (gate_val * mathx.fastSigmoid(gate_val)) * up_val;
                                    if (comptime @TypeOf(b).format("ffn_down_exps") == .g8i8) {
                                        const pick = (meta >> @intCast(8 + token * 3)) & 0x7;
                                        b.reg("moe_hidden", token)[pick * dims.d_ff + row] = act_val;
                                    } else {
                                        hidden[token * per_cta + sub_col] = act_val;
                                    }
                                }
                            }
                        }
                        return;
                    }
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
                .scratch_bytes = if (model.desc.moe_g8i8) shared_lut_off + quant.g8i8.lut_bytes else shared_hidden_off + cfg.max_rows * per_cta * 4,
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
                .scratch_bytes = if (model.desc.moe_g8i8) shared_lut_off + quant.g8i8.lut_bytes else shared_hidden_off + cfg.max_rows * per_cta * 4,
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
            const single_down_base = prim.stagedBytes(routed_subs + subs);
            const single_down_lut_off = std.mem.alignForward(usize, single_down_base, 8);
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
                    if (comptime @TypeOf(b).format("ffn_down_exps") == .g8i8) {
                        quant.g8i8.stageLut(x.staged(@Vector(2, u32), single_down_lut_off), x.lane, quant.float.row_lanes * per_cta);
                    }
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
                            var active: [4]bool = undefined;
                            inline for (0..4) |step| {
                                const pick = wave * 4 + step;
                                const expert = topk[pick];
                                if (comptime cfg.elastic_vram) {
                                    active[step] = expert < dims.n_expert;
                                    if (active[step]) {
                                        const w = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
                                        qls[step] = @as(Wide8, @ptrCast(@alignCast(w + @as(usize, member) * 8))).*;
                                        hdrs[step] = @as(Wide16, @ptrCast(@alignCast(w + 128 * blocks + block * 16))).*;
                                    }
                                } else {
                                    active[step] = true;
                                    const w = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
                                    qls[step] = @as(Wide8, @ptrCast(@alignCast(w + @as(usize, member) * 8))).*;
                                    hdrs[step] = @as(Wide16, @ptrCast(@alignCast(w + 128 * blocks + block * 16))).*;
                                }
                            }
                            inline for (0..4) |step| {
                                const pick = wave * 4 + step;
                                const sub_off = pick * subs + member;
                                if (comptime cfg.elastic_vram) {
                                    out[pick] = if (active[step])
                                        quant.k_quants.dotSubQ4(
                                            qls[step],
                                            hdrs[step],
                                            sub32,
                                            routed_q + sub_off * quant.act.words,
                                            routed_s[sub_off],
                                            routed_n[sub_off],
                                        )
                                    else
                                        0.0;
                                } else {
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
                        }
                    } else if (comptime down_fmt == .g8i8 and dims.d_ff == 512 and dims.top_k == 8) {
                        const lut = x.staged(@Vector(2, u32), single_down_lut_off);
                        const space = comptime @typeInfo(@TypeOf(down_base)).pointer.attrs.@"addrspace" orelse .generic;
                        const Word = *align(4) addrspace(space) const u32;
                        const Half = *align(2) addrspace(space) const f16;
                        const block: usize = member / 16;
                        inline for (0..2) |wave| {
                            var words: [4]u32 = undefined;
                            var scales: [4]f32 = undefined;
                            var active: [4]bool = undefined;
                            inline for (0..4) |step| {
                                const pick = wave * 4 + step;
                                const expert = topk[pick];
                                active[step] = if (comptime cfg.elastic_vram) expert < dims.n_expert else true;
                                if (active[step]) {
                                    const w = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
                                    words[step] = @as(Word, @ptrCast(@alignCast(w + @as(usize, member) * 4))).*;
                                    scales[step] = @as(Half, @ptrCast(@alignCast(w + 128 + block * 2))).*;
                                }
                            }
                            quant.float.loadsIssued();
                            inline for (0..4) |step| {
                                const pick = wave * 4 + step;
                                const sub_off = pick * subs + member;
                                if (active[step]) {
                                    const w4 = quant.g8i8.decodeSub16(lut, words[step]);
                                    out[pick] = @as(f32, @floatFromInt(quant.act.subSum(w4, routed_q + sub_off * quant.act.words))) * (scales[step] * routed_s[sub_off]);
                                } else {
                                    out[pick] = 0.0;
                                }
                            }
                        }
                    } else {
                        inline for (0..dims.top_k) |pick| {
                            const expert = topk[pick];
                            const sub_off = pick * subs;
                            if (comptime cfg.elastic_vram) {
                                if (expert >= dims.n_expert) {
                                    out[pick] = 0.0;
                                } else {
                                    const weights = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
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
                            } else {
                                const weights = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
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
                fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                    const warp = x.lane / quant.float.row_lanes;
                    const item = first + warp;
                    hybridColdJoin(x, b, item % width, true, item / width);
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
                .scratch_bytes = if (model.desc.moe_g8i8) single_down_lut_off + quant.g8i8.lut_bytes else single_down_base,
                .prepare = impl.prepare,
                .ctaAfter = if (cfg.elastic_vram) impl.ctaAfter else null,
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
            const shared_down_lut_off = std.mem.alignForward(usize, shexp_gate_off + cfg.max_rows * 4, 8);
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
                    if (comptime @TypeOf(b).format("ffn_down_exps") == .g8i8) {
                        quant.g8i8.stageLut(x.staged(@Vector(2, u32), shared_down_lut_off), x.lane, quant.float.row_lanes * shared_per_cta);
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
                    } else if (comptime down_fmt == .g8i8 and dims.d_ff == 512) {
                        const lut = x.staged(@Vector(2, u32), shared_down_lut_off);
                        const space = comptime @typeInfo(@TypeOf(down_base)).pointer.attrs.@"addrspace" orelse .generic;
                        const Word = *align(4) addrspace(space) const u32;
                        const Half = *align(2) addrspace(space) const f16;
                        const block: usize = member / 16;
                        var u_idx: u32 = 0;
                        while (u_idx + 4 <= n_uniq) : (u_idx += 4) {
                            var words: [4]u32 = undefined;
                            var scales: [4]f32 = undefined;
                            var metas: [4]u32 = undefined;
                            inline for (0..4) |step| {
                                const idx = u_idx + @as(u32, @intCast(step));
                                const expert = uniq_exp[idx];
                                metas[step] = uniq_meta[idx];
                                const w = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
                                words[step] = @as(Word, @ptrCast(@alignCast(w + @as(usize, member) * 4))).*;
                                scales[step] = @as(Half, @ptrCast(@alignCast(w + 128 + block * 2))).*;
                            }
                            quant.float.loadsIssued();
                            inline for (0..4) |step| {
                                const w4 = quant.g8i8.decodeSub16(lut, words[step]);
                                const sc = scales[step];
                                const meta = metas[step];
                                inline for (0..cfg.max_rows) |token| {
                                    if ((meta & (@as(u32, 1) << @intCast(token))) != 0) {
                                        const pick = (meta >> @intCast(8 + token * 3)) & 0x7;
                                        const sub_off = pick * subs + member;
                                        const dot = if (comptime stage_acts) blk: {
                                            const base_off = token * per_tok_staged;
                                            break :blk @as(f32, @floatFromInt(quant.act.subSum(w4, x.staged(u32, base_off) + sub_off * quant.act.words))) *
                                                (sc * x.staged(f32, base_off + routed_subs * quant.act.words * 4)[sub_off]);
                                        } else @as(f32, @floatFromInt(quant.act.subSum(w4, b.regInts("moe_hq", token) + sub_off * quant.act.words))) *
                                            (sc * b.reg("moe_hs", token)[sub_off]);
                                        out_acc[token] = @mulAdd(f32, dot, smem_weights[token * dims.top_k + pick], out_acc[token]);
                                    }
                                }
                            }
                        }
                        while (u_idx < n_uniq) : (u_idx += 1) {
                            const expert = uniq_exp[u_idx];
                            const meta = uniq_meta[u_idx];
                            const w = expertRow(b, "ffn_down_exps", expert, row, width, down_row_bytes);
                            const word = @as(Word, @ptrCast(@alignCast(w + @as(usize, member) * 4))).*;
                            const sc = @as(Half, @ptrCast(@alignCast(w + 128 + block * 2))).*;
                            const w4 = quant.g8i8.decodeSub16(lut, word);
                            inline for (0..cfg.max_rows) |token| {
                                if ((meta & (@as(u32, 1) << @intCast(token))) != 0) {
                                    const pick = (meta >> @intCast(8 + token * 3)) & 0x7;
                                    const sub_off = pick * subs + member;
                                    const dot = if (comptime stage_acts) blk: {
                                        const base_off = token * per_tok_staged;
                                        break :blk @as(f32, @floatFromInt(quant.act.subSum(w4, x.staged(u32, base_off) + sub_off * quant.act.words))) *
                                            (sc * x.staged(f32, base_off + routed_subs * quant.act.words * 4)[sub_off]);
                                    } else @as(f32, @floatFromInt(quant.act.subSum(w4, b.regInts("moe_hq", token) + sub_off * quant.act.words))) *
                                        (sc * b.reg("moe_hs", token)[sub_off]);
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
                fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                    const warp = x.lane / quant.float.row_lanes;
                    const item = first + warp;
                    hybridColdJoin(x, b, itemToRow(item), false, 0);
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
                .scratch_bytes = if (model.desc.moe_g8i8) shared_down_lut_off + quant.g8i8.lut_bytes else shexp_gate_off + cfg.max_rows * 4,
                .prepare = shared.prepare,
                .ctaAfter = if (cfg.elastic_vram) shared.ctaAfter else null,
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
                .scratch_bytes = if (model.desc.moe_g8i8) shared_down_lut_off + quant.g8i8.lut_bytes else shexp_gate_off + cfg.max_rows * 4,
                .prepare = shared.prepare,
                .ctaAfter = if (cfg.elastic_vram) shared.ctaAfter else null,
                .own_grid = true,
            };
        }

        /// Overlapped GPU+CPU cold-expert join epilogue for `moeAndShexpDown` (`#117`).
        /// Short-circuits in 1 VRAM L2 read (`wait_seq == 0`) on 100 %-hit layers or when
        /// hybrid mode is disabled. Otherwise, 1 winning CTA polls `done_seq` over PCIe
        /// while remaining CTAs spin on VRAM L2, then every warp folds `mailbox.out`
        /// (`ld.global.cv.f32`) into `res_hc`.
        fn hybridColdJoin(
            x: anytype,
            b: anytype,
            col_opt: ?u32,
            comptime single_tok: bool,
            single_token: u32,
        ) void {
            if (comptime builtin.cpu.arch != .nvptx64 or !cfg.elastic_vram) return;
            const hm = ops.moe.hybrid_mailbox;
            const moe_ctrl = b.regInts("moe_probs", 0);
            const wait_seq = moe_ctrl[hm.sync_wait_seq_word];
            if (wait_seq == 0) return;

            const mb_addr = @as(u64, moe_ctrl[hm.ctrl_word_offset + 2]) | (@as(u64, moe_ctrl[hm.ctrl_word_offset + 3]) << 32);
            const mb_u32: [*]addrspace(.global) u32 = @ptrFromInt(mb_addr);

            if (x.lane == 0) {
                const done_ptr = &moe_ctrl[hm.sync_vram_done_word];
                const poll_ptr = &moe_ctrl[hm.sync_vram_poller_word];
                const already_done = asm volatile ("ld.acquire.gpu.global.u32 %[out], [%[ptr]];"
                    : [out] "=r" (-> u32),
                    : [ptr] "l" (done_ptr),
                    : .{ .memory = true });
                if (already_done == 0) {
                    const prev = asm volatile ("atom.global.acq_rel.gpu.exch.b32 %[old], [%[ptr]], 1;"
                        : [old] "=r" (-> u32),
                        : [ptr] "l" (poll_ptr),
                        : .{ .memory = true });
                    if (prev == 0) {
                        const t0 = asm volatile ("mov.u64 %[out], %globaltimer;"
                            : [out] "=l" (-> u64),
                        );
                        while (true) {
                            const cur_done = asm volatile ("ld.acquire.sys.global.u32 %[out], [%[ptr]];"
                                : [out] "=r" (-> u32),
                                : [ptr] "l" (&mb_u32[hm.done_seq_u32]),
                                : .{ .memory = true });
                            if (cur_done == wait_seq) break;
                            const now = asm volatile ("mov.u64 %[out], %globaltimer;"
                                : [out] "=l" (-> u64),
                            );
                            if (now - t0 > 2_000_000_000) break;
                            asm volatile ("nanosleep.u32 128;");
                        }
                        asm volatile ("st.release.gpu.global.u32 [%[ptr]], 1;"
                            :
                            : [ptr] "l" (done_ptr),
                            : .{ .memory = true });
                    } else {
                        const t0 = asm volatile ("mov.u64 %[out], %globaltimer;"
                            : [out] "=l" (-> u64),
                        );
                        while (true) {
                            const d = asm volatile ("ld.acquire.gpu.global.u32 %[out], [%[ptr]];"
                                : [out] "=r" (-> u32),
                                : [ptr] "l" (done_ptr),
                                : .{ .memory = true });
                            if (d != 0) break;
                            const now = asm volatile ("mov.u64 %[out], %globaltimer;"
                                : [out] "=l" (-> u64),
                            );
                            if (now - t0 > 2_000_000_000) break;
                            asm volatile ("nanosleep.u32 64;");
                        }
                    }
                }
            }
            asm volatile ("bar.sync 0;" ::: .{ .memory = true });

            if ((x.lane % quant.float.row_lanes) != 0) return;
            const col = col_opt orelse return;
            const cold_mask = moe_ctrl[hm.sync_cold_mask_word];
            const mb_out: [*]addrspace(.global) const f32 = @ptrCast(mb_u32 + hm.out_u32);

            if (comptime single_tok) {
                if ((cold_mask & (@as(u32, 1) << @intCast(single_token))) == 0) return;
                const y_cold = asm volatile ("ld.global.cv.f32 %[out], [%[ptr]];"
                    : [out] "=f" (-> f32),
                    : [ptr] "l" (&mb_out[@as(usize, single_token) * hm.max_d_model + col]),
                );
                const inject = b.regEntry("hc_inject", single_token, 1);
                const res = b.reg("res_hc", single_token);
                inline for (0..dims.hc_mult) |stream| {
                    const idx = @as(u32, @intCast(stream)) * width + col;
                    res[idx] = res[idx] + y_cold * (2.0 * mathx.fastSigmoid(inject[stream]));
                }
            } else {
                const live = b.step().rows;
                inline for (0..cfg.max_rows) |token| {
                    if (token < live and (cold_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                        const y_cold = asm volatile ("ld.global.cv.f32 %[out], [%[ptr]];"
                            : [out] "=f" (-> f32),
                            : [ptr] "l" (&mb_out[token * hm.max_d_model + col]),
                        );
                        const inject = b.regEntry("hc_inject", token, 1);
                        const res = b.reg("res_hc", token);
                        inline for (0..dims.hc_mult) |stream| {
                            const idx = @as(u32, @intCast(stream)) * width + col;
                            res[idx] = res[idx] + y_cold * (2.0 * mathx.fastSigmoid(inject[stream]));
                        }
                    }
                }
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
                    const use_rot_cur = comptime (!per_pick_operand and @TypeOf(b).format(field) == .g8i8);
                    const qn = if (use_rot_cur) "moe_cur_q" else q_reg;
                    const sn = if (use_rot_cur) "moe_cur_s" else s_reg;
                    const nn = if (use_rot_cur) "moe_cur_n" else n_reg;
                    prim.stageOperand(
                        x,
                        b.regInts(qn, token) + base * quant.act.words,
                        b.reg(sn, token) + base,
                        b.regAs(i32, nn, token) + base,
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
