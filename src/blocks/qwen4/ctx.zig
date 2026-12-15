//! Shared comptime constants and multi-client/paged/elastic inline helpers
//! used across Qwen4 decode sub-modules (`qsa.zig`, `gdn.zig`, `moe.zig`).

const std = @import("std");
const model = @import("model");
const desc = model.desc;
const ops = @import("../ops/root.zig");
const prim = @import("../prim.zig");
const family = @import("root.zig");
const sealkv = @import("sealkv.zig");

const Operand = prim.Operand;

/// Comptime-parameterized shared constants and helpers for one Qwen4 layer.
pub fn Ctx(comptime cfg: family.LayerConfig) type {
    return struct {
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const dims = cfg.dims;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const width = dims.d_model;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const hc_dim = dims.hcDim();
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const ple_lags = (dims.ple_conv_kernel - 1) * dims.ple_ngram_size;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const ple_cells = desc.shiftCells(ple_lags, cfg.stateRows());
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const inv_sqrt_width: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const conv_ch = dims.ssmConvChannels();
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const conv_lags = dims.ssm_conv_kernel - 1;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const conv_cells = desc.shiftCells(conv_lags, cfg.stateRows());
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const ssm_slots: u32 = cfg.stateRows();
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const ssm_elems: u64 = @as(u64, dims.ssm_dt_rank) * dims.ssm_state_size * dims.ssm_state_size;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qkvz_rows = conv_ch + dims.ssm_d_inner;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const head_dim = dims.ssm_state_size;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const n_k_heads = dims.ssm_n_group;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const n_v_heads = dims.ssm_dt_rank;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qk_width = n_k_heads * head_dim;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const gdn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_head_dim = dims.head_dim;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_n_head = dims.n_head;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_n_kv = dims.n_kv_head;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_gqa = qsa_n_head / qsa_n_kv;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_q_width = qsa_n_head * qsa_head_dim;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_q_full_rows = qsa_q_width * 2;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_kv_width = qsa_n_kv * qsa_head_dim;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(qsa_head_dim)));
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const rope_dims = dims.rope_dims;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const rope_half = rope_dims / 2;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const idx_heads = dims.indexer_heads;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const idx_dim = dims.indexer_dim;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const idx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_dim)));
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const kpool = dims.compress_ratio;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const max_pools = cfg.max_ctx / kpool;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const max_top_pools = dims.indexer_top_k / kpool;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_max_sel = dims.indexer_top_k + kpool - 1;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_score_groups = qsa_n_head / 4;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_bmax_width = 64;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_bmax_blocks = (qsa_max_sel + qsa_bmax_width - 1) / qsa_bmax_width;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_v_splits = 8;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_flash_splits = 32;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const KvElem = f16;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const kv_q8: bool = (cfg.kv_format == .q8_0);
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const kv_q4: bool = (cfg.kv_format == .q4_1);
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const idx_i8: bool = kv_q8 or kv_q4;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const kv_hot_enabled: bool = (!cfg.is_prefill) and (cfg.kv_hot_blocks > 0);
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const kv_hot_sets: u32 = if (kv_hot_enabled) cfg.kv_hot_blocks / 4 else 1;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const paged: bool = (cfg.max_slots > 1);
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const page_size: u32 = cfg.page_size;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const page_shift: u5 = std.math.log2_int(u32, page_size);
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const pools_per_page: u32 = page_size / kpool;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const pool_page_shift: u5 = std.math.log2_int(u32, pools_per_page);
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const max_pages: u32 = (cfg.max_ctx + page_size - 1) / page_size;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const ple_slot_stride: u64 = @as(u64, hc_dim) * ple_cells;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const conv_slot_stride: u64 = @as(u64, conv_ch) * conv_cells;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const idx_raw_ring: u32 = family.idxRawRing(kpool, cfg.stateRows());
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const idx_raw_mask: u32 = idx_raw_ring - 1;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const idx_raw_slot_stride: u64 = @as(u64, idx_raw_ring) * idx_dim;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const idx_pool_offset_f32: u64 = @as(u64, cfg.max_slots) * idx_raw_slot_stride;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const idx_pool_q_offset_bytes: u64 = idx_pool_offset_f32 * @sizeOf(f32);
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const idx_pool_s_offset_f32: u64 = idx_pool_offset_f32 + @as(u64, max_pools) * (idx_dim / 4);
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const q8_sub_elems: u32 = 32;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const q8_subs_per_head: u32 = qsa_head_dim / q8_sub_elems;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const q8_head_bytes: usize = qsa_head_dim + q8_subs_per_head * @sizeOf(f16);
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const q8_pos_bytes: u64 = 2 * @as(u64, qsa_n_kv) * q8_head_bytes;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const q4_head_bytes: usize = sealkv.head_bytes;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const q4_pos_bytes: u64 = 2 * @as(u64, qsa_n_kv) * q4_head_bytes;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const kv_hot_pos_bytes: u64 = if (kv_q4) q4_pos_bytes else q8_pos_bytes;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const kv_hot_block_bytes: u64 = @as(u64, kpool) * kv_hot_pos_bytes;
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const inv_freqs: [rope_half]f32 = blk: {
            @setEvalBranchQuota(100_000);
            var table: [rope_half]f32 = undefined;
            for (0..rope_half) |i| {
                const exp_val = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rope_dims));
                table[i] = @floatCast(std.math.pow(f64, @as(f64, dims.rope_freq_base), exp_val));
            }
            break :blk table;
        };
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const cur_op: Operand = .{ .words = "cur_q", .scales = "cur_s", .sums = "cur_n" };
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const gdn_op: Operand = .{ .words = "gdn_final_q", .scales = "gdn_final_s", .sums = "gdn_final_n" };
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const qsa_op: Operand = .{ .words = "qsa_gated_q", .scales = "qsa_gated_s", .sums = "qsa_gated_n" };
        /// Comptime Qwen4 layer geometry/layout constant.
        pub const shexp_op: Operand = .{ .words = "shexp_hq", .scales = "shexp_hs", .sums = "shexp_hn" };

        // ---- Multi-client / Paged KV helpers (zero overhead when max_slots == 1) ----

        /// Shared decode helper.
        pub inline fn isMultiClient(b: anytype) bool {
            if (comptime !paged) return false;
            return (b.step().flags & 1) != 0;
        }

        /// Shared decode helper.
        pub inline fn rowPos(b: anytype, token: u32) u32 {
            if (comptime paged) {
                if ((b.step().flags & 1) != 0) return b.regInts("row_pos", token)[0];
            }
            return b.step().pos + token;
        }

        /// Shared decode helper.
        pub inline fn rowRopeDelta(b: anytype, token: u32) u32 {
            if (comptime paged) {
                if ((b.step().flags & 1) != 0) return b.regInts("row_rope_delta", token)[0];
            }
            return b.step().rope_delta;
        }

        /// Shared decode helper.
        pub inline fn rowRopePos(b: anytype, token: u32) u32 {
            return rowPos(b, token) - rowRopeDelta(b, token);
        }

        /// Shared decode helper.
        pub inline fn rowSlot(b: anytype, token: u32) u32 {
            if (comptime !paged) return 0;
            if ((b.step().flags & 1) != 0) return b.regInts("row_slot", token)[0];
            return b.regInts("row_slot", 0)[0];
        }

        /// Shared decode helper.
        pub inline fn rowPrevSlot(b: anytype, token: u32) u32 {
            if (comptime !paged) return 0;
            return b.regInts("row_prev_slot", token)[0];
        }

        /// Paged KV helper instantiation.
        pub const kv_ops = ops.attn.PagedKv(.{
            .n_kv_head = qsa_n_kv,
            .head_dim = qsa_head_dim,
            .paged = paged,
            .max_pages = max_pages,
            .page_shift = page_shift,
            .pool_page_shift = pool_page_shift,
            .sink_tokens = sealkv.sink_tokens,
            .q8_sub_elems = q8_sub_elems,
        });

        /// Shared decode helper.
        pub inline fn physPos(b: anytype, slot: u32, pos: u32) u32 {
            return kv_ops.physPos(b, slot, pos);
        }

        /// Shared decode helper.
        pub inline fn physPool(b: anytype, slot: u32, pool_idx: u32) u32 {
            return kv_ops.physPool(b, slot, pool_idx);
        }

        /// True when Elastic MoE VRAM slab indirection is active.
        pub const elastic_vram: bool = cfg.elastic_vram;

        /// Shared decode helper.
        pub inline fn expertRow(
            b: anytype,
            comptime field: []const u8,
            expert: u32,
            row: u32,
            comptime exp_rows: u32,
            comptime row_bytes: u64,
        ) @TypeOf(b.tensor(field)) {
            return ops.moe.expertRow(b, field, expert, row, exp_rows, row_bytes, elastic_vram);
        }

        /// Shared decode helper.
        pub inline fn logMoePick(b: anytype, token: u32, pick: u32, expert: u32) void {
            ops.moe.logMoePick(b, token, pick, expert, 40, cfg.max_rows, dims.top_k, elastic_vram);
        }

        /// Shared decode helper.
        pub inline fn encodeSelCell(b: anytype, slot: u32, logical_pos: u32) u32 {
            if (comptime paged and kv_q4) {
                if (logical_pos < sealkv.sink_tokens) return 0x8000_0000 | logical_pos;
            }
            return physPos(b, slot, logical_pos);
        }

        /// Sums the two split-K halves of `block_out_part` into `block_out`.
        pub fn sumBlockOutPart(b: anytype, token: u32, col: u32) void {
            const p = b.reg("block_out_part", token);
            b.reg("block_out", token)[col] = p[col] + p[width + col];
        }

        /// No-op warp store callback when `byWarpThen` handles output in `after`.
        pub fn deltaNoStore(_: anytype, _: u32, _: u32, _: f32) void {
            // Deliberately empty: `byWarpThen` consumes the reduction in `after`.
        }
    };
}
