//! Mixture of experts of the Inkling 2 family: the expert products.
//!
//! For each of the `top_k` experts the router selected:
//!
//!   gate_up[k] = scale_gu[e_k] * W_gate_up[e_k] . x          2 x d_ff rows of d_model
//!   hidden[k]  = SITU(gate_up[k][0 .. d_ff], gate_up[k][d_ff ..])
//!   down[k]    = scale_dn[e_k] * W_down[e_k] . hidden[k]     d_model rows of d_ff
//!
//! and the block output is the sum of the `down[k]` weighted by the router.
//! This file holds the two products, which read nearly all the bytes of a
//! layer visit (35.8 MB of NVFP4 for 8 experts: 38 us at 936 GB/s). The router,
//! SITU and the weighted sum arrive with roadmap step 4.
//!
//! The per-expert scale is a companion tensor of NVFP4 expert weights, applied
//! to the result of the product, as in llama.cpp (`llama-graph.cpp`, around
//! line 1905). Requantised expert tensors have none.

const std = @import("std");
const quant = @import("quant");
const model = @import("model");
const desc = model.desc;
const family = @import("root.zig");

/// Formats the expert kernels are planned for: NVFP4 as shipped, and what the
/// GGUF requantises the last layers to.
pub const formats: []const quant.Format = &.{ .nvfp4, .q5_k, .q4_k, .iq4_xs, .q5_0, .iq4_nl };

/// Tensor slot of an expert weight tensor, with its per-expert scale.
pub fn slot(comptime dims: family.Dims, comptime field: []const u8, comptime shape: []const u64) desc.TensorSlot {
    return .{
        .field = field,
        .name = "blk.{l}." ++ field ++ ".weight",
        .shape = shape,
        .accept = formats,
        .traffic = .{ .outer = dims.top_k },
        .companions = &.{.{
            .field = field ++ "_scale",
            .name = "blk.{l}." ++ field ++ ".scale",
            .shape = &.{dims.n_expert},
            .format = .f32,
            .required_for = &.{.nvfp4},
        }},
    };
}

/// Dot product of row `row` of a quantised matrix with `x`, in the canonical
/// order of the format. `inputs` is the row length in elements.
inline fn rowDot(comptime format: quant.Format, weights: anytype, row: u64, comptime inputs: u32, x: anytype) f32 {
    switch (format) {
        .nvfp4 => {
            const row_bytes = comptime quant.Format.nvfp4.bytesFor(inputs);
            // Same address space as the tensor: on the device it decides
            // whether the loads are LDG or generic LD.
            const space = comptime @typeInfo(@TypeOf(weights)).pointer.attrs.@"addrspace" orelse .generic;
            const words: [*]align(4) addrspace(space) const u32 = @ptrCast(@alignCast(weights + row * row_bytes));
            return quant.nvfp4.dotRow(words, x, inputs / quant.nvfp4.block_elems);
        },
        else => @compileError("no expert kernel for " ++ @tagName(format) ++ " yet"),
    }
}

/// The expert products for given dimensions. Registers used, per token row:
/// `moe_x` [d_model], `moe_topk` [top_k] expert indices, `moe_gate_up`
/// [top_k][2 d_ff], `moe_hidden` [top_k][d_ff], `moe_down` [top_k][d_model].
pub fn Experts(comptime dims: family.Dims) type {
    return struct {
        const gate_up_rows = 2 * dims.d_ff;
        const down_rows = dims.d_model;

        /// Level 0: one phase per product, named after the reference tensors.
        pub const ops: []const desc.Phase = &.{
            .{ .name = "ffn_moe_gate_up_scaled", .lanes = 128, .items = gateUpItems, .run = gateUp },
            .{ .name = "ffn_moe_down_scaled", .lanes = 128, .items = downItems, .run = down },
        };

        /// Level 1: the same products, each row shared by the 32 lanes of a
        /// warp, each CTA first staging its input vector and the decode table
        /// in scratch memory. Bit-identical to the ops: the partial sums and
        /// their order are those of `quant.nvfp4.dotRow`.
        pub const staged: []const desc.Phase = &.{
            .{
                .name = "ffn_moe_gate_up_scaled",
                .lanes = staged_lanes,
                .width = row_lanes,
                .items = gateUpItems,
                .part = gateUpPart,
                .store = gateUpStore,
                .scratch_bytes = lut_bytes + dims.d_model * @sizeOf(f32),
                .prepare = stageGateUp,
            },
            .{
                .name = "ffn_moe_down_scaled",
                .lanes = staged_lanes,
                .width = row_lanes,
                .items = downItems,
                .part = downPart,
                .store = downStore,
                .scratch_bytes = lut_bytes + dims.d_ff * @sizeOf(f32),
                .prepare = stageDown,
            },
        };

        const row_lanes = quant.nvfp4.row_lanes;
        /// Threads per CTA. A CTA stages one input vector, so it must hold
        /// rows of one expert only; and the staging is paid once per CTA, so
        /// CTAs are large.
        const staged_lanes = 512;
        const lut_bytes = 256 * @sizeOf([2]f32);

        comptime {
            const rows_per_cta = staged_lanes / row_lanes;
            std.debug.assert(gate_up_rows % rows_per_cta == 0 and down_rows % rows_per_cta == 0);
        }

        /// Each lane fills its share of the decode table and of the staged
        /// copy of `source`.
        inline fn stage(x: anytype, source: anytype, comptime len: u32) void {
            const lut = x.staged([2]f32, 0);
            var byte = x.lane;
            while (byte < 256) : (byte += x.lanes) lut[byte] = quant.nvfp4.pairOf(@intCast(byte));
            const pairs = x.staged(f32, lut_bytes);
            var index = x.lane;
            while (index < len) : (index += x.lanes) pairs[quant.nvfp4.stagedIndex(index)] = source[index];
        }

        fn stageGateUp(x: anytype, b: anytype, first: u32) void {
            stage(x, b.reg("moe_x", first / (dims.top_k * gate_up_rows)), dims.d_model);
        }

        fn stageDown(x: anytype, b: anytype, first: u32) void {
            const token = first / (dims.top_k * down_rows);
            const pick = (first / down_rows) % dims.top_k;
            stage(x, b.reg("moe_hidden", token) + pick * dims.d_ff, dims.d_ff);
        }

        inline fn stagedRowPart(comptime format: quant.Format, x: anytype, weights: anytype, row: u64, comptime inputs: u32, member: u32) f32 {
            switch (format) {
                .nvfp4 => {
                    const row_bytes = comptime quant.Format.nvfp4.bytesFor(inputs);
                    const space = comptime @typeInfo(@TypeOf(weights)).pointer.attrs.@"addrspace" orelse .generic;
                    const words: [*]align(4) addrspace(space) const u32 = @ptrCast(@alignCast(weights + row * row_bytes));
                    return quant.nvfp4.rowPartStaged(words, x.staged(f32, lut_bytes), x.staged([2]f32, 0), inputs / quant.nvfp4.sub_elems, member);
                },
                else => @compileError("no staged expert kernel for " ++ @tagName(format) ++ " yet"),
            }
        }

        fn gateUpPart(x: anytype, b: anytype, item: u32, member: u32) f32 {
            const token = item / (dims.top_k * gate_up_rows);
            const expert = b.regInts("moe_topk", token)[(item / gate_up_rows) % dims.top_k];
            const row = @as(u64, expert) * gate_up_rows + item % gate_up_rows;
            return stagedRowPart(comptime @TypeOf(b).format("ffn_gate_up_exps"), x, b.tensor("ffn_gate_up_exps"), row, dims.d_model, member);
        }

        fn gateUpStore(_: anytype, b: anytype, item: u32, total: f32) void {
            const token = item / (dims.top_k * gate_up_rows);
            const pick = (item / gate_up_rows) % dims.top_k;
            var value = total;
            if (comptime @TypeOf(b).format("ffn_gate_up_exps") == .nvfp4) value *= b.tensor("ffn_gate_up_exps_scale")[b.regInts("moe_topk", token)[pick]];
            b.reg("moe_gate_up", token)[pick * gate_up_rows + item % gate_up_rows] = value;
        }

        fn downPart(x: anytype, b: anytype, item: u32, member: u32) f32 {
            const token = item / (dims.top_k * down_rows);
            const expert = b.regInts("moe_topk", token)[(item / down_rows) % dims.top_k];
            const row = @as(u64, expert) * down_rows + item % down_rows;
            return stagedRowPart(comptime @TypeOf(b).format("ffn_down_exps"), x, b.tensor("ffn_down_exps"), row, dims.d_ff, member);
        }

        fn downStore(_: anytype, b: anytype, item: u32, total: f32) void {
            const token = item / (dims.top_k * down_rows);
            const pick = (item / down_rows) % dims.top_k;
            var value = total;
            if (comptime @TypeOf(b).format("ffn_down_exps") == .nvfp4) value *= b.tensor("ffn_down_exps_scale")[b.regInts("moe_topk", token)[pick]];
            b.reg("moe_down", token)[pick * down_rows + item % down_rows] = value;
        }

        fn gateUpItems(rows: u32) u32 {
            return rows * dims.top_k * gate_up_rows;
        }

        fn downItems(rows: u32) u32 {
            return rows * dims.top_k * down_rows;
        }

        /// One item per (token row, selected expert, output row): a whole
        /// row dot product by one thread.
        fn gateUp(_: anytype, b: anytype, item: u32) void {
            const format = comptime @TypeOf(b).format("ffn_gate_up_exps");
            const token = item / (dims.top_k * gate_up_rows);
            const pick = (item / gate_up_rows) % dims.top_k;
            const row = item % gate_up_rows;
            const expert = b.regInts("moe_topk", token)[pick];
            var value = rowDot(format, b.tensor("ffn_gate_up_exps"), @as(u64, expert) * gate_up_rows + row, dims.d_model, b.reg("moe_x", token));
            if (format == .nvfp4) value *= b.tensor("ffn_gate_up_exps_scale")[expert];
            b.reg("moe_gate_up", token)[pick * gate_up_rows + row] = value;
        }

        fn down(_: anytype, b: anytype, item: u32) void {
            const format = comptime @TypeOf(b).format("ffn_down_exps");
            const token = item / (dims.top_k * down_rows);
            const pick = (item / down_rows) % dims.top_k;
            const row = item % down_rows;
            const expert = b.regInts("moe_topk", token)[pick];
            const hidden = b.reg("moe_hidden", token) + pick * dims.d_ff;
            var value = rowDot(format, b.tensor("ffn_down_exps"), @as(u64, expert) * down_rows + row, dims.d_ff, hidden);
            if (format == .nvfp4) value *= b.tensor("ffn_down_exps_scale")[expert];
            b.reg("moe_down", token)[pick * down_rows + row] = value;
        }
    };
}

/// A block that runs only the expert products of one layer, on inputs the host
/// provides. Not part of the model: it lets the hot kernel be validated and
/// timed on real weights before the rest of the layer exists.
pub fn ExpertProbe(comptime dims: family.Dims) type {
    return struct {
        /// Block kind, for messages.
        pub const kind = "inkling.ExpertProbe";
        /// Weights of the physical layer.
        pub const tensors: []const desc.TensorSlot = &.{
            // Not read by the products: the harness needs it to rebuild their
            // input from the reference's unweighted norm.
            .{ .field = "ffn_norm", .name = "blk.{l}.ffn_norm.weight", .shape = &.{dims.d_model}, .accept = &.{.f32}, .traffic = .none },
            slot(dims, "ffn_gate_up_exps", &.{ dims.d_model, 2 * dims.d_ff, dims.n_expert }),
            slot(dims, "ffn_down_exps", &.{ dims.d_ff, dims.d_model, dims.n_expert }),
        };
        /// Registers read before being written.
        pub const reads: []const []const u8 = &.{ "moe_x", "moe_topk", "moe_hidden" };
        /// Registers written.
        pub const writes: []const []const u8 = &.{ "moe_gate_up", "moe_down" };
        /// Level 0.
        pub const ops: []const desc.Phase = Experts(dims).ops;
        /// Level 1.
        pub const phases: []const desc.Phase = Experts(dims).staged;
    };
}
