//! Qwen4 batched prefill QSA (`IMMA.16832` indexer, HMMA FlashAttention, SealKV staging).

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

const squaresPart = prim.squaresPart;
const rmsScale = tc.rmsScale;
const fastExp2 = tc.fastExp2;
const quantI8 = tc.quantI8;
const imma16832Acc = tc.imma16832Acc;
const shflBflyF32 = tc.shflBflyF32;
const quantizeSub32 = tc.quantizeSub32;
const packF16x2 = tc.packF16x2;
const mmaF16M16N8K16 = tc.mmaF16M16N8K16;
const shflIdx = tc.shflIdx;
const dp4a = tc.dp4a;
const pack4I8 = tc.pack4I8;
const prefillGemm = tc.prefillGemm;
const prefillSplitKQ8Gemm = tc.prefillSplitKQ8Gemm;
const prefillFloatGemm = tc.prefillFloatGemm;
const idx_score_tile_rows = tc.idx_score_tile_rows;

/// Batched prefill operations for this Qwen4 subsystem.
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const ctx = tc.PrefillCtx(cfg);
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
    const rope_half = ctx.rope_half;
    const idx_heads = ctx.idx_heads;
    const idx_dim = ctx.idx_dim;
    const idx_scale = ctx.idx_scale;
    const kpool = ctx.kpool;
    const max_pools = ctx.max_pools;
    const max_top_pools = ctx.max_top_pools;
    const qsa_flash_splits = ctx.qsa_flash_splits;
    const KvElem = ctx.KvElem;
    const kv_q8 = ctx.kv_q8;
    const kv_q4 = ctx.kv_q4;
    const kv_host_stage = ctx.kv_host_stage;
    const kv_stage_max_pools = ctx.kv_stage_max_pools;
    const kv_stage_pos_bytes = ctx.kv_stage_pos_bytes;
    const kv_stage_pool_bytes = ctx.kv_stage_pool_bytes;
    const idx_i8 = ctx.idx_i8;
    const paged = ctx.paged;
    const idx_raw_mask = ctx.idx_raw_mask;
    const idx_raw_slot_stride = ctx.idx_raw_slot_stride;
    const idx_pool_offset_f32 = ctx.idx_pool_offset_f32;
    const idx_pool_q_offset_bytes = ctx.idx_pool_q_offset_bytes;
    const idx_pool_s_offset_f32 = ctx.idx_pool_s_offset_f32;
    const q8_subs_per_head = ctx.q8_subs_per_head;
    const inv_freqs = ctx.inv_freqs;
    const cur_op = ctx.cur_op;
    const qsa_op = ctx.qsa_op;
    const targetSlot = ctx.targetSlot;
    const kv_ops = ctx.kv_ops;
    const physPos = ctx.physPos;
    const physPool = ctx.physPool;

    return struct {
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

        /// Batched QSA sparse attention + IMMA.16832 indexer prefill phases.
        pub const qsa_phases: []const desc.Phase = &[_]desc.Phase{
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                        if (tile_start + tile_t < end_tok) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                        if (kv_step + tile_kv < kv_end) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    }

                    // 4. Fused epilogue: normalize + optional SealKV `invRht256` + `qsa_gate` -> `o_smem[16][256]` (16 KiB) -> parallel `quantizeSub32`.
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                            asm volatile ("bar.sync 0;" ::: .{ .memory = true });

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
                            if (step + tile_cells < end) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
                            asm volatile ("bar.sync 0;" ::: .{ .memory = true });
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
    };
}
