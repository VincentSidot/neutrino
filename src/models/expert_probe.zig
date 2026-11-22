//! The expert products of one Inkling 2 Mini layer, alone, on the real
//! weights. A probe, not a model: it consumes three tensors of the file.
//!
//! Used to validate and time the first hot kernel (roadmap step 3).

const model = @import("model");
const runtime = @import("runtime");
const blocks = @import("blocks");
const inkling2_mini = @import("inkling2_mini.zig");

/// Dimensions of the model the layer belongs to.
pub const dims = inkling2_mini.dims;
/// The physical layer whose experts are probed. Layers 0-19 are NVFP4.
pub const probed_layer = 0;

fn probe(_: u32, _: u32) model.desc.Block {
    return .of(blocks.inkling.ExpertProbe(dims));
}

/// The probe.
pub const desc: model.Desc = .{
    .name = "expert-probe",
    .arch = inkling2_mini.desc.arch,
    .registers = &.{
        .{ .name = "moe_x", .width = dims.d_model, .input = true },
        .{ .name = "moe_topk", .width = dims.top_k, .input = true },
        .{ .name = "moe_hidden", .width = dims.top_k * dims.d_ff, .input = true },
        // Operands quantised to 16 bits: 8 words and one scale per 16 elements.
        .{ .name = "moe_xq", .width = dims.d_model / 2 },
        .{ .name = "moe_xs", .width = dims.d_model / 16 },
        .{ .name = "moe_xn", .width = dims.d_model / 16 },
        .{ .name = "moe_hq", .width = dims.top_k * dims.d_ff / 2 },
        .{ .name = "moe_hs", .width = dims.top_k * dims.d_ff / 16 },
        .{ .name = "moe_hn", .width = dims.top_k * dims.d_ff / 16 },
        .{ .name = "moe_gate_up", .width = dims.top_k * 2 * dims.d_ff },
        .{ .name = "moe_down", .width = dims.top_k * dims.d_model },
    },
    .program = &.{
        .{ .layers = .{ .from = probed_layer, .end = probed_layer + 1, .make = probe } },
    },
};

/// The probe bound to the default weights file.
pub const bound = model.resolve.resolve(desc, inkling2_mini.profile, .{ .allow_unused = true });

/// One token row, no context-sized buffer.
pub const limits: model.budget.Limits = .{ .max_ctx = 1, .max_rows = 1 };

/// Layout and plans shared by the host and the kernels.
pub const layout = runtime.Layout(bound, limits);

test "the probe loads three tensors and their two scales" {
    const std = @import("std");
    try std.testing.expectEqual(@as(usize, 5), layout.placements.len);
    // 128 experts x (2304 x 2304 + 2304 x 1152) weights at 4.5 bits, plus small tensors.
    try std.testing.expect(layout.weights_bytes > 573_000_000 and layout.weights_bytes < 574_000_000);
    try std.testing.expectEqual(@as(usize, 4), layout.launches(.ops).len);
    try std.testing.expectEqual(@import("quant").Format.nvfp4, layout.formatOf(0, "ffn_gate_up_exps"));
}
