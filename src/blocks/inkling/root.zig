//! Blocks of the Inkling 2 family. Structure read from llama.cpp 690b87d88
//! (`src/models/inkling2.cpp`, `inkling2-loop.cpp`) on 2026-11-22; the numbers
//! themselves (dimensions, window) come from the model description.
//!
//! Only declarations for now: weights, state, registers. Ops come with roadmap
//! step 4, and each will be checked against the reference tensor by tensor.

const std = @import("std");
const quant = @import("quant");
const model = @import("model");
const desc = model.desc;

/// Dimensions of an Inkling 2 model.
pub const Dims = struct {
    /// Width of the residual stream.
    d_model: u32,
    n_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    /// Width of the relative-position query, per head.
    rel_dim: u32,
    n_expert: u32,
    /// Experts evaluated per token.
    top_k: u32,
    /// Hidden width of one expert.
    d_ff: u32,
    /// Taps of the short convolutions, current input included.
    conv_taps: u32,
    /// Rank of the loop controllers.
    ctrl_rank: u32,
    /// Rows of the token embedding and output tables in the file.
    vocab_padded: u32,
    /// Rows that are real tokens.
    vocab: u32,
    /// Epsilon of the weighted RMS norms (`layer_norm_rms_epsilon`).
    norm_eps: f32,
    /// L2 clip of the Q and K heads (`attention.qk_clip`).
    qk_clip: f32,
    /// L2 clip of the relative-position query (`attention.relative_clip`).
    relative_clip: f32,
    /// SITU activation constants (`activation.situ_beta`, `situ_linear_beta`).
    situ_beta: f32,
    situ_linear_beta: f32,
    /// Factor applied to the normalised routing weights (`expert_weights_scale`).
    expert_weights_scale: f32,
    /// Position scaling of global layers: 1 + alpha log(max(1, (pos + 1) / floor))
    /// (`attention.log_scale_floor`, `log_scale_alpha`).
    log_scale_floor: f32,
    log_scale_alpha: f32,
    /// Soft cap of the logits (`final_logit_softcapping`).
    logit_softcap: f32,
};

/// Attention span of a layer.
pub const Attn = union(enum) {
    /// Sliding window over this many past positions.
    window: u32,
    /// Whole context, up to `max_ctx` positions; relative bias defined for
    /// `rel_extent` distances.
    global: struct { rel_extent: u32, max_ctx: u32 },
};

/// What distinguishes one layer visit from another.
pub const LayerConfig = struct {
    dims: Dims,
    attn: Attn,
    /// Token rows a step can process: the model's limit, which sizes the
    /// rings of the state (`desc.ringCells`, `desc.shiftCells`).
    max_rows: u32 = 1,
    /// The layer pushes its input on the depth stack and its attention output
    /// starts a new residual stream.
    starts_stream: bool,
    /// The attention input is a learned mix of the depth stack. False only for
    /// the very first layer, whose stack is empty.
    res_mix: bool,
    /// Loop controllers blend messages from the previous pass into the Q, K, V
    /// and FFN inputs. True on passes after the first.
    control: bool,
    /// Entries on the depth stack when the layer starts.
    depth_before: u32,
};

/// The operations of a layer visit and of the embedding, unfused.
pub const layer = @import("layer.zig");
/// The expert products of the mixture of experts.
pub const moe = @import("moe.zig");
/// Runs only the expert products of one layer.
pub const ExpertProbe = moe.ExpertProbe;

/// Formats the dense GEMV kernels are planned for.
const dense: []const quant.Format = &.{ .q8_0, .q6_k, .q5_k };
const float32: []const quant.Format = &.{.f32};
const brain16: []const quant.Format = &.{.bf16};

fn vec(comptime field: []const u8, comptime name: []const u8, comptime shape: []const u64) desc.TensorSlot {
    return .{ .field = field, .name = name, .shape = shape, .accept = float32 };
}

fn mat(comptime field: []const u8, comptime name: []const u8, comptime shape: []const u64) desc.TensorSlot {
    return .{ .field = field, .name = name, .shape = shape, .accept = dense };
}

/// Token embedding followed by a weighted RMS norm.
pub fn Embed(comptime dims: Dims) type {
    return struct {
        /// Block kind, for messages.
        pub const kind = "inkling.Embed";
        /// Weights.
        pub const tensors: []const desc.TensorSlot = &.{
            .{ .field = "table", .name = "token_embd.weight", .shape = &.{ dims.d_model, dims.vocab_padded }, .accept = dense, .traffic = .{ .outer = 1 } },
            vec("norm", "token_embd_norm.weight", &.{dims.d_model}),
        };
        /// Registers read before being written.
        pub const reads: []const []const u8 = &.{"tokens"};
        /// Registers written.
        pub const writes: []const []const u8 = &.{"cur"};
        /// Level 0.
        pub const ops: []const desc.Phase = layer.EmbedOps(dims).list;
        /// Level 1: the small operations packed in sequences.
        pub const phases: []const desc.Phase = desc.pack(ops);
    };
}

/// One layer visit: attention with relative bias and short convolutions, then
/// a mixture of experts, each fed by a mix of earlier depth states.
pub fn Layer(comptime cfg: LayerConfig) type {
    const dims = cfg.dims;
    const width = dims.d_model;
    const q_width = dims.n_head * dims.head_dim;
    const kv_width = dims.n_kv_head * dims.head_dim;
    const global = cfg.attn == .global;
    const rel_extent = switch (cfg.attn) {
        .window => |window| window,
        .global => |span| span.rel_extent,
    };
    if (global and !cfg.res_mix) @compileError("a global layer without res-mix has no reference behaviour");

    return struct {
        /// Block kind, for messages.
        pub const kind = "inkling.Layer";

        /// Weights of the physical layer.
        pub const tensors: []const desc.TensorSlot = common ++
            (if (global) global_only else window_only) ++
            (if (cfg.res_mix) res_mix else none) ++
            (if (cfg.control) control else none);

        /// Per-visit state.
        pub const state: []const desc.StateSlot = &.{
            .{ .field = "kv", .kind = if (global)
                .{ .kv_full = .{ .heads = dims.n_kv_head, .head_dim = dims.head_dim } }
            else
                .{ .kv_ring = .{ .heads = dims.n_kv_head, .head_dim = dims.head_dim, .window = cfg.attn.window } } },
            // Past inputs of the four short convolutions, in the reference's
            // channel order: K, V, attention output, FFN output.
            .{ .field = "conv", .kind = .{ .shift = .{ .lags = dims.conv_taps - 1, .channels = 2 * kv_width + 2 * width } } },
        };

        /// Level 0.
        pub const ops: []const desc.Phase = layer.Ops(cfg).list;
        /// Level 1: sequences of small operations, and on a controlled
        /// layer the inputs of attention fused by hand.
        pub const phases: []const desc.Phase = layer.Ops(cfg).fused;

        /// Registers read before being written.
        pub const reads: []const []const u8 = base_reads ++ (if (cfg.control) bank_read else no_names);
        /// Registers written.
        pub const writes: []const []const u8 = if (cfg.starts_stream) &.{ "cur", "depth" } else &.{"cur"};

        const none: []const desc.TensorSlot = &.{};
        const no_names: []const []const u8 = &.{};
        const bank_read: []const []const u8 = &.{"bank"};
        // The first layer pushes on the depth stack before its FFN mix reads it.
        const base_reads: []const []const u8 = if (cfg.res_mix) &.{ "cur", "depth" } else &.{"cur"};

        const common: []const desc.TensorSlot = &.{
            mat("attn_q", "blk.{l}.attn_q.weight", &.{ width, q_width }),
            mat("attn_k", "blk.{l}.attn_k.weight", &.{ width, kv_width }),
            mat("attn_v", "blk.{l}.attn_v.weight", &.{ width, kv_width }),
            mat("attn_gate", "blk.{l}.attn_gate.weight", &.{ width, q_width }),
            mat("attn_rel", "blk.{l}.attn_rel.weight", &.{ width, dims.n_head * dims.rel_dim }),
            mat("attn_output", "blk.{l}.attn_output.weight", &.{ q_width, width }),
            .{ .field = "attn_sink_proj", .name = "blk.{l}.attn_sink_proj.weight", .shape = &.{ width, dims.n_head }, .accept = brain16 },
            vec("attn_rel_bias", "blk.{l}.attn_rel_bias.weight", &.{ dims.rel_dim, rel_extent }),
            vec("attn_q_clip", "blk.{l}.attn_q_clip.weight", &.{ dims.head_dim, dims.n_head }),
            vec("attn_rel_clip", "blk.{l}.attn_rel_clip.weight", &.{ dims.rel_dim, dims.n_head }),
            vec("attn_k_conv", "blk.{l}.attn_k_conv.weight", &.{ dims.conv_taps, kv_width }),
            vec("attn_v_conv", "blk.{l}.attn_v_conv.weight", &.{ dims.conv_taps, kv_width }),
            vec("attn_post_conv", "blk.{l}.attn_post_conv.weight", &.{ dims.conv_taps, width }),
            vec("ffn_res_query", "blk.{l}.ffn_res_query.weight", &.{width}),
            vec("ffn_norm", "blk.{l}.ffn_norm.weight", &.{width}),
            vec("ffn_gate_inp", "blk.{l}.ffn_gate_inp.weight", &.{ width, dims.n_expert }),
            vec("exp_probs_b", "blk.{l}.exp_probs_b.bias", &.{dims.n_expert}),
            // Gate and up projections share one tensor: 2 x d_ff rows per expert.
            moe.slot(dims, "ffn_gate_up_exps", &.{ width, 2 * dims.d_ff, dims.n_expert }),
            moe.slot(dims, "ffn_down_exps", &.{ dims.d_ff, width, dims.n_expert }),
            vec("ffn_post_conv", "blk.{l}.ffn_post_conv.weight", &.{ dims.conv_taps, width }),
        };

        const window_only: []const desc.TensorSlot = &.{
            vec("attn_norm", "blk.{l}.attn_norm.weight", &.{width}),
        };

        // Global layers normalise the Q, K and V inputs separately and add
        // input-dependent taps to the K and V convolutions.
        const global_only: []const desc.TensorSlot = &.{
            vec("attn_q_inp_norm", "blk.{l}.attn_q_inp_norm.weight", &.{width}),
            vec("attn_k_inp_norm", "blk.{l}.attn_k_inp_norm.weight", &.{width}),
            vec("attn_v_inp_norm", "blk.{l}.attn_v_inp_norm.weight", &.{width}),
            .{ .field = "attn_k_conv_proj", .name = "blk.{l}.attn_k_conv_proj.weight", .shape = &.{ width, dims.conv_taps * dims.n_kv_head }, .accept = brain16 },
            .{ .field = "attn_v_conv_proj", .name = "blk.{l}.attn_v_conv_proj.weight", .shape = &.{ width, dims.conv_taps * dims.n_kv_head }, .accept = brain16 },
        };

        // One query on window layers (shared by Q, K, V), three on global ones.
        const res_mix: []const desc.TensorSlot = &.{
            vec("attn_res_query", "blk.{l}.attn_res_query.weight", if (global) &.{ width, 3 } else &.{width}),
        };

        // One message query per controlled input: Q, K, V, FFN.
        const msg_query: []const desc.TensorSlot = &.{
            vec("loop_msg_query", "blk.{l}.loop_msg_query.weight", &.{ width, 4 }),
        };
        const control: []const desc.TensorSlot = msg_query ++ controller("q") ++ controller("k") ++ controller("v") ++ controller("ffn");

        fn controller(comptime target: []const u8) []const desc.TensorSlot {
            const prefix = "blk.{l}.loop_" ++ target ++ "_ctrl_";
            return &.{
                vec("loop_" ++ target ++ "_ctrl_down", prefix ++ "down.weight", &.{ 2 * width, dims.ctrl_rank }),
                vec("loop_" ++ target ++ "_ctrl_gain", prefix ++ "gain.weight", &.{ dims.ctrl_rank, width }),
                vec("loop_" ++ target ++ "_ctrl_forget", prefix ++ "forget.weight", &.{ dims.ctrl_rank, width }),
            };
        }
    };
}

/// Start of a loop pass. The first pass saves the stream entering the loop;
/// later passes bank what the previous pass left (entry `bank_entry` of the
/// depth stack, and its output) and restart from the saved stream.
pub fn PassBoundary(comptime dims: Dims, comptime bank_entry: u32, comptime pass: u32) type {
    return struct {
        /// Block kind, for messages.
        pub const kind = "inkling.PassBoundary";
        /// Registers read before being written.
        pub const reads: []const []const u8 = if (pass == 0) &.{"cur"} else &.{ "cur", "depth", "prelude" };
        /// Registers written.
        pub const writes: []const []const u8 = if (pass == 0) &.{"prelude"} else &.{ "bank", "cur" };
        /// Level 0.
        pub const ops: []const desc.Phase = layer.BoundaryOps(dims, bank_entry, pass).list;
    };
}

/// Final mix over the `depth` entries of the stack, RMS norm, output
/// projection, soft cap.
pub fn Head(comptime dims: Dims, comptime depth: u32, comptime max_rows: u32) type {
    return struct {
        /// Block kind, for messages.
        pub const kind = "inkling.Head";
        /// Weights.
        pub const tensors: []const desc.TensorSlot = &.{
            vec("res_query", "output_res_query.weight", &.{dims.d_model}),
            vec("norm", "output_norm.weight", &.{dims.d_model}),
            // Rows past `vocab` are padding and are never scored.
            .{ .field = "table", .name = "output.weight", .shape = &.{ dims.d_model, dims.vocab_padded }, .accept = dense, .traffic = .{ .outer = dims.vocab } },
        };
        /// Registers read before being written.
        pub const reads: []const []const u8 = &.{ "cur", "depth" };
        /// Registers written.
        pub const writes: []const []const u8 = &.{"logits"};
        /// Level 0.
        pub const ops: []const desc.Phase = layer.HeadOps(dims, depth, max_rows).list;
        /// Level 1: the small operations packed in sequences.
        pub const phases: []const desc.Phase = desc.pack(ops);
    };
}

test "layer variants declare what the reference file holds" {
    const dims: Dims = .{
        .d_model = 64,
        .n_head = 6,
        .n_kv_head = 2,
        .head_dim = 8,
        .rel_dim = 4,
        .n_expert = 16,
        .top_k = 2,
        .d_ff = 32,
        .conv_taps = 4,
        .ctrl_rank = 8,
        .vocab_padded = 128,
        .vocab = 100,
        .norm_eps = 1e-6,
        .qk_clip = 22.6,
        .relative_clip = 8,
        .situ_beta = 4,
        .situ_linear_beta = 25,
        .expert_weights_scale = 8,
        .log_scale_floor = 8192,
        .log_scale_alpha = 0.1,
        .logit_softcap = 30,
    };
    const plain = Layer(.{ .dims = dims, .attn = .{ .window = 32 }, .starts_stream = false, .res_mix = true, .control = false, .depth_before = 1 });
    const first = Layer(.{ .dims = dims, .attn = .{ .window = 32 }, .starts_stream = true, .res_mix = false, .control = false, .depth_before = 0 });
    const wide = Layer(.{ .dims = dims, .attn = .{ .global = .{ .rel_extent = 32, .max_ctx = 64 } }, .starts_stream = false, .res_mix = true, .control = false, .depth_before = 1 });
    const looped = Layer(.{ .dims = dims, .attn = .{ .window = 32 }, .starts_stream = false, .res_mix = true, .control = true, .depth_before = 2 });

    // 20 tensors on every layer; counts per variant follow the GGUF census.
    try std.testing.expectEqual(@as(usize, 20 + 1 + 1), plain.tensors.len);
    try std.testing.expectEqual(@as(usize, 20 + 1), first.tensors.len);
    try std.testing.expectEqual(@as(usize, 20 + 5 + 1), wide.tensors.len);
    try std.testing.expectEqual(@as(usize, 20 + 1 + 1 + 13), looped.tensors.len);

    try std.testing.expect(plain.state[0].kind == .kv_ring);
    try std.testing.expect(wide.state[0].kind == .kv_full);
    try std.testing.expectEqual(@as(u32, 2 * 16 + 2 * 64), plain.state[1].kind.shift.channels);
    try std.testing.expectEqual(@as(usize, 3), looped.reads.len);

    // Same configuration, same type: this is what deduplicates variants.
    try std.testing.expect(plain == Layer(.{ .dims = dims, .attn = .{ .window = 32 }, .starts_stream = false, .res_mix = true, .control = false, .depth_before = 1 }));
}
