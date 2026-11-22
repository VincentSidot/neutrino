//! The embedding and the first layer of Inkling 2 Mini on the real weights: a
//! probe, not a model. Roadmap step 4: one full block, unfused, checked
//! against the reference tensor by tensor.

const model = @import("model");
const runtime = @import("runtime");
const blocks = @import("blocks");
const inkling2_mini = @import("inkling2_mini.zig");
const inkling = blocks.inkling;

/// Dimensions of the model the layer belongs to.
pub const dims = inkling2_mini.dims;
/// The physical layer probed: a sliding-window layer that starts a stream.
pub const probed_layer = 0;

fn first(idx: u32, _: u32) model.desc.Block {
    return .of(inkling.Layer(.{
        .dims = dims,
        .attn = .{ .window = inkling2_mini.window },
        .starts_stream = true,
        .res_mix = false,
        .control = false,
        .depth_before = idx,
    }));
}

/// Embedding, layer 0, and the position advance.
pub const desc: model.Desc = .{
    .name = "inkling-first-layer",
    .arch = inkling2_mini.desc.arch,
    .registers = inkling.layer.registers(dims, inkling2_mini.window, inkling2_mini.n_layer / inkling2_mini.group),
    .program = &.{
        .{ .block = .of(inkling.Embed(dims)) },
        .{ .layers = .{ .from = probed_layer, .end = probed_layer + 1, .make = first } },
        .{ .block = .of(blocks.common.advance) },
    },
};

/// The probe bound to the default weights file.
pub const bound = model.resolve.resolve(desc, inkling2_mini.profile, .{ .allow_unused = true });

/// One token row; the sliding window bounds the KV ring, not the context.
pub const limits: model.budget.Limits = .{ .max_ctx = 1, .max_rows = 1 };

/// Layout and plans shared by the host and the kernels.
pub const layout = runtime.Layout(bound, limits);

test "the first layer is fully described" {
    const std = @import("std");
    // Embedding 3 ops, advance 1, and the layer.
    try std.testing.expect(layout.launches(.ops).len > 50);
    // Token embedding (492 MB), layer 0's dense weights and its experts.
    try std.testing.expect(layout.weights_bytes > 1_000_000_000 and layout.weights_bytes < 1_200_000_000);
}
