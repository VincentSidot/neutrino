//! Qwen4 batched prefill PLE (`blk.1`) and chunk-parallel Gated DeltaNet operations.

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const prim = @import("../prim.zig");
const family = @import("root.zig");
const tc = @import("prefill_tc.zig");

const each = prim.each;
const byWarp = prim.byWarp;
const squaresPart = prim.squaresPart;
const floatRowPart = prim.floatRowPart;
const view = tc.view;
const rmsScale = tc.rmsScale;
const fastExp2 = tc.fastExp2;
const quantizeSub32 = tc.quantizeSub32;
const packBf16x2 = tc.packBf16x2;
const mmaBf16M16N8K16 = tc.mmaBf16M16N8K16;
const shflIdx = tc.shflIdx;
const prefillGemm = tc.prefillGemm;
const prefillSplitKQ8Gemm = tc.prefillSplitKQ8Gemm;
const prefillFloatGemm = tc.prefillFloatGemm;

/// Batched prefill operations for this Qwen4 subsystem.
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const ctx = tc.PrefillCtx(cfg);
    const dims = ctx.dims;
    const width = ctx.width;
    const hc_dim = ctx.hc_dim;
    const ple_lags = ctx.ple_lags;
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
    const targetSlot = ctx.targetSlot;

    return struct {
        // ---- PLE (`blk.1`) -------------------------------------------------

        /// Batched PLE (`blk.1`) prefill phases.
        pub const ple_phases: []const desc.Phase = &.{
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

        /// Batched chunk-parallel Gated DeltaNet prefill phases.
        pub const deltanet_phases: []const desc.Phase = &.{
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
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                            asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                            asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                        idx = x.lane;
                        while (idx < 16 * 16) : (idx += 128) {
                            const v_r = idx >> 4;
                            const t_p = (idx & 15) * 2;
                            const ue0 = smem_ueff[t_p * 16 + v_r] * smem_exp_g_end[t_p];
                            const ue1 = smem_ueff[(t_p + 1) * 16 + v_r] * smem_exp_g_end[t_p + 1];
                            smem_tp_u32[v_r * 16 + (idx & 15)] = packBf16x2(ue0, ue1);
                        }
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                        if (chunk_start + chunk_size < live) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    }

                    // Write final state snapshot S ONCE back to `ssm_state`.
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                    asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });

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

        /// GateSight prefill hook contract (`#98`): `gdn_conv_prefill` writes
        /// `gdn_beta` (`sigmoid(b_t)`) and `gdn_gate` (`g_t = log(alpha_t)`) for
        /// `rows` tokens x `n_v_heads` value heads. When disabled, zero extra GPU
        /// kernels are launched and PTX is bit-identical.
        pub const gatesight_phase_name = "gdn_conv_prefill";
        /// Register name holding per-token DeltaNet write gates `beta_t`.
        pub const gatesight_beta_reg = "gdn_beta";
        /// Register name holding per-token DeltaNet log-retention gates `g_t`.
        pub const gatesight_gate_reg = "gdn_gate";
        /// Number of value heads per token in `gdn_beta` / `gdn_gate`.
        pub const gatesight_heads: u32 = n_v_heads;

        /// Host-side per-token GateSight summary struct produced by `summarizeTokenGates`.
        pub const GateSightTokenSummary = struct {
            mean_beta: f32,
            mean_alpha: f32,
            max_beta: f32,
        };

        /// Reduces one DeltaNet layer's per-token `(gdn_beta, gdn_gate)` slice on the
        /// host into `(mean_beta, mean_alpha, max_beta)` with zero allocations.
        pub fn summarizeTokenGates(beta: []const f32, gate: []const f32) GateSightTokenSummary {
            const count = @min(beta.len, gate.len);
            if (count == 0) return .{ .mean_beta = 0, .mean_alpha = 0, .max_beta = 0 };
            var sum_b: f32 = 0;
            var sum_a: f32 = 0;
            var peak_b: f32 = 0;
            for (beta[0..count], gate[0..count]) |b_raw, g_raw| {
                const b = if (std.math.isFinite(b_raw)) std.math.clamp(b_raw, 0.0, 1.0) else 0.0;
                const a_raw = if (std.math.isFinite(g_raw)) @exp(@min(g_raw, 0.0)) else 0.0;
                const a = if (std.math.isFinite(a_raw)) std.math.clamp(a_raw, 0.0, 1.0) else 0.0;
                sum_b += b;
                sum_a += a;
                if (b > peak_b) peak_b = b;
            }
            const inv = 1.0 / @as(f32, @floatFromInt(count));
            return .{ .mean_beta = sum_b * inv, .mean_alpha = sum_a * inv, .max_beta = peak_b };
        }
    };
}
