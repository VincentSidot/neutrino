//! The toy model: five layers, the middle two run twice with shared weights.
//! It has no weights file; `fillWeights` generates them.
//!
//! Used by the engine tests (all fusion levels must give the same bits) and by
//! the launch and barrier measurements. See `blocks/toy.zig`.

const std = @import("std");
const model = @import("model");
const runtime = @import("runtime");
const blocks = @import("blocks");
const toy = blocks.toy;

/// Dimensions.
pub const dims: toy.Dims = .{ .width = 256, .vocab = 16, .lags = 4 };

fn layer(_: u32, pass: u32) model.desc.Block {
    return .of(toy.Layer(dims, pass > 0));
}

fn boundary(pass: u32) model.desc.Block {
    return .of(toy.Boundary(dims, pass));
}

/// embed, layers [0, 2), 2 x (boundary, layers [2, 4)), layer 4, head, advance.
pub const desc: model.Desc = .{
    .name = "toy",
    .arch = "toy",
    .registers = &.{
        .{ .name = "cur", .width = dims.width },
        .{ .name = "bank", .width = dims.width },
        // Scratch of a layer: the product, the norm's partial sums, its scale.
        .{ .name = "proj", .width = dims.width },
        .{ .name = "partials", .width = dims.width / toy.chunk },
        .{ .name = "scale", .width = 1 },
        .{ .name = "logits", .width = dims.vocab },
    },
    .program = &.{
        .{ .block = .of(toy.Embed(dims)) },
        .{ .layers = .{ .from = 0, .end = 2, .make = layer } },
        .{ .loop = .{ .times = 2, .each = &.{
            .{ .per_pass = boundary },
            .{ .layers = .{ .from = 2, .end = 4, .make = layer } },
        } } },
        .{ .layers = .{ .from = 4, .end = 5, .make = layer } },
        .{ .block = .of(toy.Head(dims)) },
        .{ .block = .of(blocks.common.advance) },
    },
};

/// Tensor table of the generated weights.
pub const profile: model.Profile = @import("profiles/toy.zon");

/// The model bound to its tensor table.
pub const bound = model.resolve.resolve(desc, profile, .{});

/// One token row, no context-sized buffer.
pub const limits: model.budget.Limits = .{ .max_ctx = 1, .max_rows = 1 };

/// Layout and plans shared by the host and the kernels.
pub const layout = runtime.Layout(bound, limits);

/// Fills `weights` (the weights arena) with reproducible values in [-0.5, 0.5).
pub fn fillWeights(weights: []align(4) u8) void {
    var prng: std.Random.DefaultPrng = .init(0x6e65_7574_7269_6e6f);
    const random = prng.random();
    for (std.mem.bytesAsSlice(f32, weights)) |*value| value.* = random.float(f32) - 0.5;
}

const testing = std.testing;

test "plan sizes" {
    // embed 1, seven layer visits, two boundaries, head, advance.
    try testing.expectEqual(@as(usize, 12), layout.visit_count);
    // embed, layer, boundary x2, layer with control, head, advance.
    try testing.expectEqual(@as(u32, 7), layout.variant_count);
    // Unfused: 6 ops per layer visit. Fused: 2 phases.
    try testing.expectEqual(@as(usize, 1 + 7 * 6 + 2 + 1 + 1), layout.launches(.ops).len);
    try testing.expectEqual(@as(usize, 1 + 7 * 2 + 2 + 1 + 1), layout.launches(.phases).len);
    try testing.expectEqual(@as(u32, 19), layout.barriers_per_step);
}

fn expectSameBits(expected: []const f32, actual: []const f32) !void {
    try testing.expectEqualSlices(u32, @ptrCast(expected), @ptrCast(actual));
}

test "cpu twin: every level and every thread count give the same bits" {
    const gpa = testing.allocator;
    const weights = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), layout.weights_bytes);
    defer gpa.free(weights);
    fillWeights(weights);

    const reference = try runtime.cpu.Engine(layout).create(gpa, weights);
    defer reference.destroy();
    const other = try runtime.cpu.Engine(layout).create(gpa, weights);
    defer other.destroy();

    const tokens = 12; // more than the ring length and the vocabulary cycle start
    var expected: [tokens][dims.vocab]f32 = undefined;
    for (&expected) |*logits| {
        reference.run(.ops, 1);
        @memcpy(logits, reference.register("logits"));
    }
    try testing.expectEqual(@as(u32, tokens), reference.step.pos);

    // The output is not degenerate: it changes from token to token.
    try testing.expect(!std.mem.eql(u8, std.mem.asBytes(&expected[0]), std.mem.asBytes(&expected[1])));
    for (expected[tokens - 1]) |value| try testing.expect(std.math.isFinite(value) and value != 0);

    inline for (.{ runtime.Level.ops, runtime.Level.phases }) |level| {
        for ([_]u32{ 1, 7, 64, 256, 5000 }) |thread_count| {
            other.reset();
            for (expected) |logits| {
                other.run(level, thread_count);
                try expectSameBits(&logits, other.register("logits"));
            }
            try testing.expectEqualSlices(u8, reference.state, other.state);
        }
    }
}

test "cpu twin: state carries across tokens" {
    const gpa = testing.allocator;
    const weights = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), layout.weights_bytes);
    defer gpa.free(weights);
    fillWeights(weights);

    const engine = try runtime.cpu.Engine(layout).create(gpa, weights);
    defer engine.destroy();

    // Positions 0 and 16 look up the same embedding row; only the rings differ.
    var first: [dims.vocab]f32 = undefined;
    engine.run(.phases, 8);
    @memcpy(&first, engine.register("logits"));
    for (1..dims.vocab) |_| engine.run(.phases, 8);
    engine.run(.phases, 8);
    try testing.expect(!std.mem.eql(u8, std.mem.asBytes(&first), std.mem.sliceAsBytes(engine.register("logits"))));
}
