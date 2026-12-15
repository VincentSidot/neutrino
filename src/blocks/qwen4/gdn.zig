//! Qwen4 Per-Layer Embedding (PLE / Engram) and Gated DeltaNet decode operations.

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const prim = @import("../prim.zig");
const family = @import("root.zig");
const hc = @import("hc.zig");
const ctx_mod = @import("ctx.zig");
const twig = @import("twig.zig");

const each = prim.each;
const byWarp = prim.byWarp;
const squaresPart = prim.squaresPart;
const floatRowPart = prim.floatRowPart;
const tap = prim.tap;
const view = prim.view;
const rmsScale = prim.rmsScale;
const quantise = prim.quantise;
const gemv = prim.gemv;
const withTap = hc.withTap;
const splitK2Q8Gemv = hc.splitK2Q8Gemv;

/// Decode operations for Qwen4 PLE (`blk.1`) and Gated DeltaNet layers.
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const ctx = ctx_mod.Ctx(cfg);
    const dims = ctx.dims;
    const width = ctx.width;
    const hc_dim = ctx.hc_dim;
    const ple_cells = ctx.ple_cells;
    const inv_sqrt_width = ctx.inv_sqrt_width;
    const conv_ch = ctx.conv_ch;
    const conv_lags = ctx.conv_lags;
    const conv_cells = ctx.conv_cells;
    const ssm_slots = ctx.ssm_slots;
    const ssm_elems = ctx.ssm_elems;
    const qkvz_rows = ctx.qkvz_rows;
    const head_dim = ctx.head_dim;
    const n_k_heads = ctx.n_k_heads;
    const n_v_heads = ctx.n_v_heads;
    const qk_width = ctx.qk_width;
    const gdn_scale = ctx.gdn_scale;
    const paged = ctx.paged;
    const ple_slot_stride = ctx.ple_slot_stride;
    const conv_slot_stride = ctx.conv_slot_stride;
    const cur_op = ctx.cur_op;
    const gdn_op = ctx.gdn_op;
    const isMultiClient = ctx.isMultiClient;
    const rowPos = ctx.rowPos;
    const rowSlot = ctx.rowSlot;
    const rowPrevSlot = ctx.rowPrevSlot;
    const sumBlockOutPart = ctx.sumBlockOutPart;

    return struct {
        /// Per-Layer Embedding (PLE / Engram) phases (`blk.1`).
        pub const ple_phases: []const desc.Phase = &.{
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

        /// Level-0 unfused Gated DeltaNet phases.
        pub const deltanet_phases: []const desc.Phase = &.{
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

        /// Level-1 fused Gated DeltaNet phases.
        pub const deltanet_fused_phases: []const desc.Phase = &.{
            prim.gemvSet("gdn_proj", &.{
                .{ .field = "attn_qkv_gate", .rows = qkvz_rows, .entry = 0, .out = "gdn_qkvz" },
                .{ .field = "ssm_beta_alpha", .rows = 2 * n_v_heads, .entry = 0, .out = "gdn_ba" },
            }, width, cur_op, cfg.max_rows),
            gdnConvQkBa(),
            gdnDeltaUpdateSq(),
            splitK2Q8Gemv("linear_attn_out", "ssm_out", width, dims.ssm_d_inner, gdn_op, cfg.max_rows),
        };

        /// Opt-in Twig tree-structured Gated DeltaNet geometry matching this layer (`#97`).
        pub const twig_gdn_dims: twig.GdnDims = .{
            .n_v_heads = n_v_heads,
            .n_k_heads = n_k_heads,
            .head_dim = head_dim,
            .scale = gdn_scale,
        };

        /// Opt-in Twig parallel tree GDN verification hook (CPU twin; GPU uses `twig.twigGdnTreeVerifyKernel`).
        pub fn twigTreeVerifyCpu(
            topo: twig.TreeTopology,
            s_init: []const f32,
            q: []const f32,
            k: []const f32,
            v: []const f32,
            gate: []const f32,
            beta: []const f32,
            y_out: []f32,
            u_out: []f32,
        ) void {
            twig.gdnTreeVerifyCpu(twig_gdn_dims, topo, s_init, q, k, v, gate, beta, y_out, u_out);
        }

        /// Opt-in Twig parallel tree GDN state commit hook (CPU twin; GPU uses `twig.twigGdnTreeCommitKernel`).
        pub fn twigTreeCommitCpu(
            topo: twig.TreeTopology,
            s_init: []const f32,
            k: []const f32,
            u: []const f32,
            gate: []const f32,
            accepted_node: u32,
            s_dst: []f32,
        ) void {
            twig.gdnTreeCommitCpu(twig_gdn_dims, topo, s_init, k, u, gate, accepted_node, s_dst);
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
                                : .{ .memory = true });
                            const is_last: u32 = @intFromBool(old == ctas_per_head - 1);
                            if (is_last != 0) {
                                asm volatile ("st.global.relaxed.gpu.u32 [%[ptr]], 0;"
                                    :
                                    : [ptr] "l" (done_ptr),
                                    : .{ .memory = true });
                            }
                            x.staged(u32, flag_off)[0] = is_last;
                        }
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                            asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });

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
                            asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });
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
    };
}
