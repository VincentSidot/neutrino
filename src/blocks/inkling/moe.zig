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

/// Bytes of scratch memory a staged operand of `subs` sub-blocks takes: its
/// words, then its scales, then its sums.
pub fn stagedBytes(comptime subs: u32) u32 {
    return subs * (quant.act.words + 2) * 4;
}

/// Each lane of a CTA copies its share of a quantised operand to the CTA's
/// scratch memory: `subs` sub-blocks of words, then their scales, then their
/// sums. The rows of the CTA then read it there. Read from global memory,
/// the operand is the same few kilobytes for every row, each lane at its own
/// place: 32 cache lines for one load of a warp, and 9 of the 14 loads a
/// thread makes per 16 weights of a dense row (SASS, architecture.md
/// section 21).
///
/// The three parts are contiguous in the scratch memory and are copied as
/// one list of 16-byte pieces, one load and one store each. A CTA of the
/// staged products has more lanes than the operand has pieces, so a lane
/// makes one trip to global memory at most; word by word, a lane stored each
/// word before it loaded the next, up to five trips one after the other.
pub inline fn stageOperand(x: anytype, words: anytype, scales: anytype, sums: anytype, comptime subs: u32) void {
    stageOperandAt(x, 0, words, scales, sums, subs);
}

/// `stageOperand` from byte `at` of the scratch memory: a CTA that works for
/// several token rows stages their operands one behind the other.
pub inline fn stageOperandAt(x: anytype, comptime at: usize, words: anytype, scales: anytype, sums: anytype, comptime subs: u32) void {
    const act_words = quant.act.words;
    // Registers start on a multiple of 256 bytes and their entries are whole
    // pieces when the sub-blocks come by four.
    comptime std.debug.assert(subs % 4 == 0 and act_words % 4 == 0);
    const space = comptime @typeInfo(@TypeOf(words)).pointer.attrs.@"addrspace" orelse .generic;
    const Piece = @Vector(4, u32);
    const word_pieces = subs * act_words / 4;
    const scale_pieces = subs / 4;
    const staged = x.staged(Piece, at);
    var index = x.lane;
    while (index < word_pieces + 2 * scale_pieces) : (index += x.lanes) {
        const address = if (index < word_pieces)
            @intFromPtr(words) + @as(usize, index) * @sizeOf(Piece)
        else if (index < word_pieces + scale_pieces)
            @intFromPtr(scales) + @as(usize, index - word_pieces) * @sizeOf(Piece)
        else
            @intFromPtr(sums) + @as(usize, index - word_pieces - scale_pieces) * @sizeOf(Piece);
        const piece: *align(16) addrspace(space) const Piece = @ptrFromInt(address);
        staged[index] = piece.*;
    }
}

/// `stageOperand` for the `count` operands of a step of several token rows,
/// one behind the other in the scratch memory (`bytes` apart): a lane loads
/// its piece of every operand before it stores any. One after the other,
/// each operand was a trip to memory of its own for the lane, the load of
/// the next one issued when the store of the one before had its value (SASS
/// of the four-sum `attn_dense`, architecture.md section 43). The operands
/// of rows the step does not have are copied too: they are in the
/// registers, the rows' products do not read them, and a test in front of
/// each load would put the trips back one behind the other.
pub inline fn stageOperands(x: anytype, comptime count: u32, comptime bytes: usize, words: anytype, scales: anytype, sums: anytype, comptime subs: u32) void {
    const act_words = quant.act.words;
    comptime std.debug.assert(subs % 4 == 0 and act_words % 4 == 0);
    const space = comptime @typeInfo(@TypeOf(words[0])).pointer.attrs.@"addrspace" orelse .generic;
    const Piece = @Vector(4, u32);
    const word_pieces = subs * act_words / 4;
    const scale_pieces = subs / 4;
    var index = x.lane;
    while (index < word_pieces + 2 * scale_pieces) : (index += x.lanes) {
        var pieces: [count]Piece = undefined;
        inline for (0..count) |which| {
            const address = if (index < word_pieces)
                @intFromPtr(words[which]) + @as(usize, index) * @sizeOf(Piece)
            else if (index < word_pieces + scale_pieces)
                @intFromPtr(scales[which]) + @as(usize, index - word_pieces) * @sizeOf(Piece)
            else
                @intFromPtr(sums[which]) + @as(usize, index - word_pieces - scale_pieces) * @sizeOf(Piece);
            const piece: *align(16) addrspace(space) const Piece = @ptrFromInt(address);
            pieces[which] = piece.*;
        }
        quant.float.loadsIssued();
        inline for (0..count) |which| x.staged(Piece, which * bytes)[index] = pieces[which];
    }
}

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

/// The expert products for given dimensions.
///
/// Both products take their vector operand quantised to 16 bits per 16-element
/// sub-block (`quant.nvfp4.quantizeSub`), so each has a small phase before it
/// that does the quantisation once for all rows. Registers, per token row:
///
///   moe_x [d_model]            input of gate_up
///   moe_xq, moe_xs, moe_xn     its quantised form: words, scales, sums
///   moe_topk [top_k]           expert indices
///   moe_gate_up [top_k][2 d_ff]
///   moe_hidden [top_k][d_ff]   input of down
///   moe_hq, moe_hs, moe_hn     its quantised form
///   moe_down [top_k][d_model]
pub fn Experts(comptime dims: family.Dims) type {
    return struct {
        const gate_up_rows = 2 * dims.d_ff;
        const down_rows = dims.d_model;
        const sub = quant.nvfp4.sub_elems;
        const act_words = quant.act.words;
        const x_subs = dims.d_model / sub;
        const hidden_subs = dims.d_ff / sub;
        const row_lanes = quant.nvfp4.row_lanes;

        comptime {
            std.debug.assert(dims.d_model % quant.nvfp4.block_elems == 0 and dims.d_ff % quant.nvfp4.block_elems == 0);
        }

        /// Quantises `moe_x` to 16 bits for gate_up.
        pub const quantise_x: desc.Phase = .{ .name = "ffn_moe_x_quantised", .lanes = 32, .items = xItems, .run = quantiseX };
        /// Quantises `moe_hidden` to 16 bits for down.
        pub const quantise_hidden: desc.Phase = .{ .name = "ffn_moe_hidden_quantised", .lanes = 32, .items = hiddenItems, .run = quantiseHidden };
        /// gate_up, level 0: one thread per row walks it once per lane of the
        /// canonical dot product.
        pub const gate_up_op: desc.Phase = .{ .name = "ffn_moe_gate_up_scaled", .lanes = 128, .items = gateUpItems, .run = gateUp, .output = .{ .register = "moe_gate_up" } };
        /// down, level 0.
        pub const down_op: desc.Phase = .{ .name = "ffn_moe_down_scaled", .lanes = 128, .items = downItems, .run = down, .output = .{ .register = "moe_down" } };

        /// Level 0: the definition.
        pub const ops: []const desc.Phase = &.{ quantise_x, gate_up_op, quantise_hidden, down_op };

        /// gate_up with each row shared by the 32 lanes of a warp, each CTA
        /// first copying the quantised operand to scratch memory.
        /// Bit-identical to `gate_up_op`: same partial sums, same order.
        pub const gate_up_warp: desc.Phase = .{
            .name = "ffn_moe_gate_up_scaled",
            .lanes = staged_lanes,
            .width = row_lanes,
            .items = gateUpItems,
            .part = gateUpPart,
            .store = gateUpStore,
            .output = .{ .register = "moe_gate_up" },
            .scratch_bytes = x_subs * scratch_per_sub,
            .prepare = stageGateUp,
        };
        /// down, in the same way.
        pub const down_warp: desc.Phase = .{
            .name = "ffn_moe_down_scaled",
            .lanes = staged_lanes,
            .width = row_lanes,
            .items = downItems,
            .part = downPart,
            .store = downStore,
            .output = .{ .register = "moe_down" },
            .scratch_bytes = hidden_subs * scratch_per_sub,
            .prepare = stageDown,
        };

        /// Level 1 of the probe: the products a layer uses.
        pub const staged: []const desc.Phase = &.{ quantise_x, gate_up_warp, quantise_hidden, down_warp };

        /// Threads per CTA of the staged products. A CTA stages one operand,
        /// so it must hold rows of one expert only; and staging is paid once
        /// per CTA, so CTAs are large.
        const staged_lanes = 512;
        /// Scratch layout: the words of every sub-block, then the scales,
        /// then the sums.
        const scratch_per_sub = (act_words + 2) * 4;

        comptime {
            const rows_per_cta = staged_lanes / row_lanes;
            std.debug.assert(gate_up_rows % rows_per_cta == 0 and down_rows % rows_per_cta == 0);
        }

        fn xItems(rows: u32) u32 {
            return rows * x_subs;
        }

        fn hiddenItems(rows: u32) u32 {
            return rows * dims.top_k * hidden_subs;
        }

        fn gateUpItems(rows: u32) u32 {
            return rows * dims.top_k * gate_up_rows;
        }

        fn downItems(rows: u32) u32 {
            return rows * dims.top_k * down_rows;
        }

        /// Order in which the operand of a product on `field` is quantised:
        /// it follows the order the weight format yields its weights in.
        fn orderOf(comptime B: type, comptime field: []const u8) quant.act.Order {
            return if (B.format(field) == .nvfp4) quant.nvfp4.act_order else quant.rows.act_order;
        }

        /// One item per sub-block of the input vector.
        fn quantiseX(_: anytype, b: anytype, item: u32) void {
            const token = item / x_subs;
            const idx = item % x_subs;
            quant.act.quantizeSub(
                comptime orderOf(@TypeOf(b), "ffn_gate_up_exps"),
                b.reg("moe_x", token) + idx * sub,
                b.regInts("moe_xq", token) + idx * act_words,
                &b.reg("moe_xs", token)[idx],
                &b.regAs(i32, "moe_xn", token)[idx],
            );
        }

        /// One item per sub-block of the hidden vector of each selected expert.
        fn quantiseHidden(_: anytype, b: anytype, item: u32) void {
            const token = item / (dims.top_k * hidden_subs);
            const idx = item % (dims.top_k * hidden_subs);
            quant.act.quantizeSub(
                comptime orderOf(@TypeOf(b), "ffn_down_exps"),
                b.reg("moe_hidden", token) + idx * sub,
                b.regInts("moe_hq", token) + idx * act_words,
                &b.reg("moe_hs", token)[idx],
                &b.regAs(i32, "moe_hn", token)[idx],
            );
        }

        /// Row `row` of an expert tensor times a quantised operand: the whole
        /// row (`member` null, the definition) or one lane's share of it.
        inline fn rowProduct(comptime format: quant.Format, weights: anytype, row: u64, comptime inputs: u32, acts: anytype, act_scales: anytype, act_sums: anytype, member: ?u32) f32 {
            // Pointers keep the tensor's address space: on the device it
            // decides whether the loads are LDG or generic LD.
            const space = comptime @typeInfo(@TypeOf(weights)).pointer.attrs.@"addrspace" orelse .generic;
            if (format == .nvfp4) {
                const words: [*]align(4) addrspace(space) const u32 = @ptrCast(@alignCast(weights + row * comptime format.bytesFor(inputs)));
                return if (member) |lane| quant.nvfp4.rowPart(words, acts, act_scales, inputs / sub, lane) else quant.nvfp4.dotRow(words, acts, act_scales, inputs / sub);
            }
            const layout = comptime format.deviceLayout();
            if (layout == .verbatim) @compileError("no expert kernel for " ++ @tagName(format));
            const bytes = weights + row * comptime layout.rowBytes(inputs);
            return if (member) |lane| quant.rows.rowPart(layout, bytes, inputs, acts, act_scales, act_sums, lane) else quant.rows.dotRow(layout, bytes, inputs, acts, act_scales, act_sums);
        }

        const Row = struct { token: u32, pick: u32, row: u32 };

        inline fn gateUpRow(item: u32) Row {
            return .{ .token = item / (dims.top_k * gate_up_rows), .pick = (item / gate_up_rows) % dims.top_k, .row = item % gate_up_rows };
        }

        inline fn downRow(item: u32) Row {
            return .{ .token = item / (dims.top_k * down_rows), .pick = (item / down_rows) % dims.top_k, .row = item % down_rows };
        }

        // ---- level 0 -------------------------------------------------------

        fn gateUp(_: anytype, b: anytype, item: u32) void {
            const pos = gateUpRow(item);
            const expert = b.regInts("moe_topk", pos.token)[pos.pick];
            const value = rowProduct(comptime @TypeOf(b).format("ffn_gate_up_exps"), b.tensor("ffn_gate_up_exps"), @as(u64, expert) * gate_up_rows + pos.row, dims.d_model, b.regInts("moe_xq", pos.token), b.reg("moe_xs", pos.token), b.regAs(i32, "moe_xn", pos.token), null);
            gateUpStore(null, b, item, value);
        }

        fn down(_: anytype, b: anytype, item: u32) void {
            const pos = downRow(item);
            const expert = b.regInts("moe_topk", pos.token)[pos.pick];
            const first = pos.pick * hidden_subs;
            const value = rowProduct(comptime @TypeOf(b).format("ffn_down_exps"), b.tensor("ffn_down_exps"), @as(u64, expert) * down_rows + pos.row, dims.d_ff, b.regInts("moe_hq", pos.token) + first * act_words, b.reg("moe_hs", pos.token) + first, b.regAs(i32, "moe_hn", pos.token) + first, null);
            downStore(null, b, item, value);
        }

        /// Applies the per-expert scale and stores a gate_up value.
        fn gateUpStore(_: anytype, b: anytype, item: u32, total: f32) void {
            const pos = gateUpRow(item);
            var value = total;
            if (comptime @TypeOf(b).format("ffn_gate_up_exps") == .nvfp4) value *= b.tensor("ffn_gate_up_exps_scale")[b.regInts("moe_topk", pos.token)[pos.pick]];
            b.reg("moe_gate_up", pos.token)[pos.pick * gate_up_rows + pos.row] = value;
        }

        /// Applies the per-expert scale and stores a down value.
        fn downStore(_: anytype, b: anytype, item: u32, total: f32) void {
            const pos = downRow(item);
            var value = total;
            if (comptime @TypeOf(b).format("ffn_down_exps") == .nvfp4) value *= b.tensor("ffn_down_exps_scale")[b.regInts("moe_topk", pos.token)[pos.pick]];
            b.reg("moe_down", pos.token)[pos.pick * down_rows + pos.row] = value;
        }

        // ---- level 1 -------------------------------------------------------

        /// Each lane copies its share of a quantised operand (`stageOperand`).
        inline fn stage(x: anytype, words: anytype, scales: anytype, sums: anytype, comptime subs: u32) void {
            stageOperand(x, words, scales, sums, subs);
        }

        fn stageGateUp(x: anytype, b: anytype, first: u32) void {
            const token = gateUpRow(first).token;
            stage(x, b.regInts("moe_xq", token), b.reg("moe_xs", token), b.regAs(i32, "moe_xn", token), x_subs);
        }

        fn stageDown(x: anytype, b: anytype, first: u32) void {
            const pos = downRow(first);
            const base = pos.pick * hidden_subs;
            stage(x, b.regInts("moe_hq", pos.token) + base * act_words, b.reg("moe_hs", pos.token) + base, b.regAs(i32, "moe_hn", pos.token) + base, hidden_subs);
        }

        fn gateUpPart(x: anytype, b: anytype, item: u32, member: u32) f32 {
            const pos = gateUpRow(item);
            const expert = b.regInts("moe_topk", pos.token)[pos.pick];
            return rowProduct(comptime @TypeOf(b).format("ffn_gate_up_exps"), b.tensor("ffn_gate_up_exps"), @as(u64, expert) * gate_up_rows + pos.row, dims.d_model, x.staged(u32, 0), x.staged(f32, x_subs * act_words * 4), x.staged(i32, x_subs * (act_words + 1) * 4), member);
        }

        fn downPart(x: anytype, b: anytype, item: u32, member: u32) f32 {
            const pos = downRow(item);
            const expert = b.regInts("moe_topk", pos.token)[pos.pick];
            return rowProduct(comptime @TypeOf(b).format("ffn_down_exps"), b.tensor("ffn_down_exps"), @as(u64, expert) * down_rows + pos.row, dims.d_ff, x.staged(u32, 0), x.staged(f32, hidden_subs * act_words * 4), x.staged(i32, hidden_subs * (act_words + 1) * 4), member);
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
        pub const writes: []const []const u8 = &.{ "moe_xq", "moe_xs", "moe_xn", "moe_gate_up", "moe_hq", "moe_hs", "moe_hn", "moe_down" };
        /// Level 0.
        pub const ops: []const desc.Phase = Experts(dims).ops;
        /// Level 1.
        pub const phases: []const desc.Phase = Experts(dims).staged;
    };
}
