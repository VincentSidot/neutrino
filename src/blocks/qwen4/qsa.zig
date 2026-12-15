//! Qwen4 Sparse Attention (QSA) + k-pool indexer + SealKV decode operations.

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const prim = @import("../prim.zig");
const family = @import("root.zig");
const sealkv = @import("sealkv.zig");
const hc = @import("hc.zig");
const ctx_mod = @import("ctx.zig");
const twig = @import("twig.zig");

const each = prim.each;
const byWarp = prim.byWarp;
const squaresPart = prim.squaresPart;
const tap = prim.tap;
const rmsScale = prim.rmsScale;
const quantise = prim.quantise;
const gemv = prim.gemv;
const floatGemv = prim.floatGemv;
const withTap = hc.withTap;
const splitK2Q8Gemv = hc.splitK2Q8Gemv;

/// Decode operations for Qwen4 QSA layers (`blk.3, 7, ..., 39`).
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const ctx = ctx_mod.Ctx(cfg);
    const dims = ctx.dims;
    const width = ctx.width;
    const qsa_head_dim = ctx.qsa_head_dim;
    const qsa_n_head = ctx.qsa_n_head;
    const qsa_n_kv = ctx.qsa_n_kv;
    const qsa_gqa = ctx.qsa_gqa;
    const qsa_q_width = ctx.qsa_q_width;
    const qsa_q_full_rows = ctx.qsa_q_full_rows;
    const qsa_kv_width = ctx.qsa_kv_width;
    const qsa_kq_scale = ctx.qsa_kq_scale;
    const rope_dims = ctx.rope_dims;
    const rope_half = ctx.rope_half;
    const idx_heads = ctx.idx_heads;
    const idx_dim = ctx.idx_dim;
    const idx_scale = ctx.idx_scale;
    const kpool = ctx.kpool;
    const max_pools = ctx.max_pools;
    const max_top_pools = ctx.max_top_pools;
    const qsa_max_sel = ctx.qsa_max_sel;
    const qsa_score_groups = ctx.qsa_score_groups;
    const qsa_bmax_width = ctx.qsa_bmax_width;
    const qsa_bmax_blocks = ctx.qsa_bmax_blocks;
    const qsa_v_splits = ctx.qsa_v_splits;
    const qsa_flash_splits = ctx.qsa_flash_splits;
    const KvElem = ctx.KvElem;
    const kv_q8 = ctx.kv_q8;
    const kv_q4 = ctx.kv_q4;
    const idx_i8 = ctx.idx_i8;
    const kv_hot_enabled = ctx.kv_hot_enabled;
    const kv_hot_sets = ctx.kv_hot_sets;
    const paged = ctx.paged;
    const idx_raw_mask = ctx.idx_raw_mask;
    const idx_raw_slot_stride = ctx.idx_raw_slot_stride;
    const idx_pool_offset_f32 = ctx.idx_pool_offset_f32;
    const idx_pool_q_offset_bytes = ctx.idx_pool_q_offset_bytes;
    const idx_pool_s_offset_f32 = ctx.idx_pool_s_offset_f32;
    const q8_sub_elems = ctx.q8_sub_elems;
    const q8_subs_per_head = ctx.q8_subs_per_head;
    const q8_head_bytes = ctx.q8_head_bytes;
    const q8_pos_bytes = ctx.q8_pos_bytes;
    const q4_head_bytes = ctx.q4_head_bytes;
    const q4_pos_bytes = ctx.q4_pos_bytes;
    const kv_hot_block_bytes = ctx.kv_hot_block_bytes;
    const inv_freqs = ctx.inv_freqs;
    const cur_op = ctx.cur_op;
    const qsa_op = ctx.qsa_op;
    const isMultiClient = ctx.isMultiClient;
    const rowPos = ctx.rowPos;
    const rowRopeDelta = ctx.rowRopeDelta;
    const rowRopePos = ctx.rowRopePos;
    const rowSlot = ctx.rowSlot;
    const kv_ops = ctx.kv_ops;
    const physPos = ctx.physPos;
    const physPool = ctx.physPool;
    const encodeSelCell = ctx.encodeSelCell;
    const sumBlockOutPart = ctx.sumBlockOutPart;
    const deltaNoStore = ctx.deltaNoStore;

    return struct {
        /// Level-0 unfused QSA phases.
        pub const qsa_phases: []const desc.Phase = &.{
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
        /// Level-1 fused QSA phases.
        pub const qsa_fused_phases: []const desc.Phase = qsa_fused_pre_select ++ qsa_kv_fill_phases ++ qsa_fused_post_select;

        /// Opt-in Twig causal QSA tree attention visibility predicate (`#97`):
        /// returns true iff tree node `query_node` may attend to KV position `kv_pos`
        /// given committed prefix length `ctx_len`. Zero cost on linear decode PTX.
        pub inline fn twigCanAttend(
            packed_ancestors: u64,
            n_nodes: u32,
            ctx_len: u32,
            query_node: u32,
            kv_pos: u32,
        ) bool {
            return twig.TreeTopology.canAttendPacked(packed_ancestors, n_nodes, ctx_len, query_node, kv_pos);
        }

        /// Opt-in Twig causal QSA tree score masking helper (`#97`).
        pub inline fn twigMaskScore(
            packed_ancestors: u64,
            n_nodes: u32,
            ctx_len: u32,
            query_node: u32,
            kv_pos: u32,
            score: f32,
        ) f32 {
            return if (twigCanAttend(packed_ancestors, n_nodes, ctx_len, query_node, kv_pos)) score else -std.math.inf(f32);
        }

        /// Opt-in Twig tree-aware RoPE position (`ctx_len + depth[query_node] - rope_delta`).
        pub inline fn twigRopePos(topo: twig.TreeTopology, ctx_len: u32, rope_delta: u32, query_node: u32) u32 {
            return topo.ropePos(ctx_len, query_node) - rope_delta;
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
                            asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });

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
                            asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });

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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                        const thresh_b0 = meta[0];
                        const gt0 = meta[1];

                        // Pass 2: middle 11-bit histogram [20:10] within thresh_b0.
                        bi = tid;
                        while (bi < hist_bins) : (bi += lanes) hist[bi] = 0;
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                        p = tid;
                        while (p < n_pools) : (p += lanes) {
                            const k = floatKey(scores[p]);
                            if ((k >> 21) == thresh_b0) {
                                _ = @atomicRmw(u32, &hist[(k >> 10) & 0x7FF], .Add, 1, .monotonic);
                            }
                        }
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                        const thresh_b1 = meta[2];
                        const gt1 = meta[3];
                        const hi22 = (thresh_b0 << 11) | thresh_b1;

                        // Pass 3: low 10-bit histogram [9:0] within hi22.
                        bi = tid;
                        while (bi < 1024) : (bi += lanes) hist[bi] = 0;
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                        p = tid;
                        while (p < n_pools) : (p += lanes) {
                            const k = floatKey(scores[p]);
                            if ((k >> 10) == hi22) {
                                _ = @atomicRmw(u32, &hist[k & 0x3FF], .Add, 1, .monotonic);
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
                                    meta[7] = 0; // write_idx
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                            // Never cache any pool overlapping the uncommitted/rollback window `[step.pos ..]` (#57).
                            if (pool_idx >= b.step().pos / kpool or ((comptime kv_q4) and cell < sealkv.sink_tokens)) {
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
                            asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });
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
                                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                                if (step + tile_cells < end) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                                if (step + tile_cells < end) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                            asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
    };
}
