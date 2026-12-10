//! Embedding and first layer (`blk.0`, Gated DeltaNet + mHC + MoE) of
//! Qwen4-35B-A3B on the real weights: fast probe checked tensor by tensor
//! against `refdump` before running all 40 layers.

const model = @import("model");
const runtime = @import("runtime");
const blocks = @import("blocks");
const qwen4_35b = @import("qwen4_35b_a3b.zig");
const qwen4 = blocks.qwen4;

/// Dimensions of the model.
pub const dims = qwen4_35b.dims;

/// One token row, 4k context limit.
pub const limits: model.budget.Limits = .{ .max_ctx = 4096, .max_rows = 1 };

/// 4-layer probe (`blk.0..3`) max relative RMS tolerance: across 4 layers with
/// 256 experts, a single boundary expert flip on `blk.3` shifts `ffn_moe_out`
/// while `l_last` stays > 0.997 cosine and full-model logits match 8/8 top-1.
pub const tap_rel_rms_limit: f64 = 0.25;
/// 4-layer probe (`blk.0..3`) minimum cosine similarity tolerance.
pub const tap_cosine_limit: f64 = 0.96;

fn probeLayer(layer: u32, _: u32) model.desc.Block {
    return .of(qwen4.Layer(.{
        .dims = dims,
        .kind = if ((layer + 1) % 4 == 0) .qsa else .delta_net,
        .has_ple = layer == 1,
        .max_ctx = limits.max_ctx,
        .max_rows = limits.max_rows,
    }));
}

/// Embedding + layers 0..3 (`blk.0` DeltaNet, `blk.1` DeltaNet+PLE, `blk.2`
/// DeltaNet, `blk.3` QSA) + position advance: covers every Qwen4 layer type.
pub const desc: model.Desc = .{
    .name = "qwen4-first-layer",
    .arch = qwen4_35b.desc.arch,
    .registers = qwen4.layer.registers(dims, limits.max_ctx, 1),
    .program = &.{
        .{ .block = .of(qwen4.Embed(dims)) },
        .{ .layers = .{ .from = 0, .end = 4, .make = probeLayer } },
        .{ .block = .of(blocks.common.advance) },
    },
};

/// Bound to Shard 1 (`allow_unused`: consumes only Embed + blk.0 tensors).
pub const bound = model.resolve.resolve(desc, qwen4_35b.profile, .{ .allow_unused = true });

/// Layout and plans shared by the host and the kernels.
pub const layout = runtime.Layout(bound, limits);

test "qwen4 four-layer probe binds 94 tensors" {
    const std = @import("std");
    // 1 embed + 21 blk.0 + 27 blk.1 (PLE) + 21 blk.2 + 24 blk.3 (QSA).
    try std.testing.expectEqual(@as(usize, 94), bound.placements.len);
    try std.testing.expectEqual(@as(u32, 5), bound.variant_count);
}
