//! A tiny model used by the unit tests of this module: a layer range, a loop
//! with shared weights, per-visit state, a pass-dependent variant, a tensor
//! with a companion and a tensor read partially.

const desc = @import("desc.zig");

const width = 64;

const embed = struct {
    /// Block kind, for messages.
    pub const kind = "toy.Embed";
    /// Weights.
    pub const tensors: []const desc.TensorSlot = &.{
        .{ .field = "table", .name = "embd.weight", .shape = &.{ width, 16 }, .accept = &.{.q8_0}, .traffic = .{ .outer = 1 } },
    };
    /// Registers written.
    pub const writes: []const []const u8 = &.{"cur"};
};

fn Layer(comptime control: bool) type {
    return struct {
        /// Block kind, for messages.
        pub const kind = "toy.Layer";
        /// Weights.
        pub const tensors: []const desc.TensorSlot = base ++ (if (control) ctrl else none);
        /// Per-visit state.
        pub const state: []const desc.StateSlot = &.{
            .{ .field = "kv", .kind = .{ .kv_ring = .{ .heads = 2, .head_dim = 8, .window = 4 } } },
        };
        /// Registers read before being written.
        pub const reads: []const []const u8 = if (control) &.{ "cur", "bank" } else &.{"cur"};
        /// Registers written.
        pub const writes: []const []const u8 = &.{"cur"};

        const none: []const desc.TensorSlot = &.{};
        const base: []const desc.TensorSlot = &.{
            .{ .field = "mat", .name = "blk.{l}.w.weight", .shape = &.{ width, width }, .accept = &.{ .q8_0, .f32 } },
            .{
                .field = "experts",
                .name = "blk.{l}.exps.weight",
                .shape = &.{ width, width, 4 },
                .accept = &.{ .nvfp4, .q8_0 },
                .traffic = .{ .outer = 2 },
                .companions = &.{.{
                    .field = "experts_scale",
                    .name = "blk.{l}.exps.scale",
                    .shape = &.{4},
                    .format = .f32,
                    .required_for = &.{.nvfp4},
                }},
            },
        };
        const ctrl: []const desc.TensorSlot = &.{
            .{ .field = "ctrl", .name = "blk.{l}.ctrl.weight", .shape = &.{width}, .accept = &.{.f32} },
        };
    };
}

fn Boundary(comptime pass: u32) type {
    return struct {
        /// Block kind, for messages.
        pub const kind = "toy.Boundary";
        /// Registers read before being written.
        pub const reads: []const []const u8 = &.{"cur"};
        /// Registers written.
        pub const writes: []const []const u8 = if (pass == 0) &.{"bank"} else &.{ "bank", "cur" };
    };
}

const head = struct {
    /// Block kind, for messages.
    pub const kind = "toy.Head";
    /// Weights.
    pub const tensors: []const desc.TensorSlot = &.{
        .{ .field = "out", .name = "output.weight", .shape = &.{ width, 16 }, .accept = &.{.q8_0} },
    };
    /// Registers read before being written.
    pub const reads: []const []const u8 = &.{"cur"};
    /// Registers written.
    pub const writes: []const []const u8 = &.{"logits"};
};

fn layer(_: u32, pass: u32) desc.Block {
    return .of(Layer(pass > 0));
}

fn boundary(pass: u32) desc.Block {
    return .of(Boundary(pass));
}

fn refSlot(idx: u32, pass: u32) u32 {
    return if (pass == 0) idx else 5 + (idx - 2);
}

/// embed, layers [0,2), 2 x (boundary, layers [2,4)), layer 4, head.
pub const model: desc.Desc = .{
    .name = "toy",
    .arch = "toy",
    .registers = &.{
        .{ .name = "cur", .width = width },
        .{ .name = "bank", .width = width },
        .{ .name = "logits", .width = 16 },
    },
    .program = &.{
        .{ .block = .of(embed) },
        .{ .layers = .{ .from = 0, .end = 2, .make = layer } },
        .{ .loop = .{ .times = 2, .each = &.{
            .{ .per_pass = boundary },
            .{ .layers = .{ .from = 2, .end = 4, .make = layer } },
        } } },
        .{ .layers = .{ .from = 4, .end = 5, .make = layer } },
        .{ .block = .of(head) },
    },
    .refSlot = refSlot,
};
