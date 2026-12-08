//! Inkling 2 Mini (Thinking Machines, arch `inkling2_loop`): 24 physical
//! layers, the core [6, 18) run three times with shared weights.
//!
//! Numbers come from the GGUF header and llama.cpp 690b87d88; see
//! `docs/models/inkling-2-mini.md`.

const std = @import("std");
const model = @import("model");
const runtime = @import("runtime");
const blocks = @import("blocks");
const inkling = blocks.inkling;

/// Dimensions, from the `inkling2_loop.*` metadata of the GGUF.
pub const dims: inkling.Dims = .{
    .d_model = 2304,
    .n_head = 24,
    .n_kv_head = 8,
    .head_dim = 128,
    .rel_dim = 16,
    .n_expert = 128,
    .top_k = 8,
    .d_ff = 1152,
    .conv_taps = 4,
    .ctrl_rank = 64,
    .vocab_padded = 201024,
    .vocab = 200058,
    .norm_eps = 1e-6,
    // 16 * sqrt(2), as stored in the file.
    .qk_clip = 22.627416610717773,
    .relative_clip = 8.0,
    .situ_beta = 4.0,
    .situ_linear_beta = 25.0,
    .expert_weights_scale = 8.0,
    .log_scale_floor = 8192.0,
    .log_scale_alpha = 0.10000000149011612,
    .logit_softcap = 30.0,
};

/// Worst case the buffers are sized for. The context is that of the reference
/// dumps for now; the targets are 1k, 21k and 84k (architecture.md section 8).
pub const limits: model.budget.Limits = .{ .max_ctx = 4096, .max_rows = model.desc.max_rows };

/// Physical layers.
pub const n_layer = 24;
/// First layer of the looped core.
pub const loop_start = 6;
/// One past the last layer of the looped core.
pub const loop_end = 18;
/// Passes over the core.
pub const loop_count = 3;
/// A new residual stream starts every this many layers, and the last layer of
/// each group attends globally.
pub const group = 6;
/// Sliding window of the other layers, and extent of the relative bias.
pub const window = 1024;

fn layer(idx: u32, pass: u32) model.desc.Block {
    return .of(inkling.Layer(.{
        .dims = dims,
        .attn = if (idx % group == group - 1) .{ .global = .{ .rel_extent = window, .max_ctx = limits.max_ctx } } else .{ .window = window },
        .max_rows = limits.max_rows,
        .starts_stream = idx % group == 0,
        .res_mix = idx != 0,
        .control = pass > 0,
        // One entry per stream started so far; every pass restarts from the
        // stack as the prelude left it.
        .depth_before = (idx + group - 1) / group,
    }));
}

fn passBoundary(pass: u32) model.desc.Block {
    // The core's second stream start (layer 12) pushes the mid-core state
    // right above the two entries of the prelude and of layer 6.
    return .of(inkling.PassBoundary(dims, loop_start / group + 1, pass));
}

/// Entries of the depth stack: one per stream started.
pub const depth = n_layer / group;

/// Cache slot llama.cpp gives a visit: the layer index on the first pass, then
/// slots appended after the 24 physical ones (`inkling2-loop.cpp`).
pub fn refSlot(idx: u32, pass: u32) u32 {
    return if (pass == 0) idx else n_layer + (pass - 1) * (loop_end - loop_start) + (idx - loop_start);
}

/// The model.
pub const desc: model.Desc = .{
    .name = "inkling-2-mini",
    .arch = "inkling2_loop",
    .registers = inkling.layer.registers(dims, window, limits.max_ctx, depth),
    .program = &.{
        .{ .block = .of(inkling.Embed(dims)) },
        .{ .layers = .{ .from = 0, .end = loop_start, .make = layer } },
        .{ .loop = .{ .times = loop_count, .each = &.{
            .{ .per_pass = passBoundary },
            .{ .layers = .{ .from = loop_start, .end = loop_end, .make = layer } },
        } } },
        .{ .layers = .{ .from = loop_end, .end = n_layer, .make = layer } },
        .{ .block = .of(inkling.Head(dims, depth, limits.max_rows)) },
        .{ .block = .of(blocks.common.advance) },
    },
    .refSlot = refSlot,
};

/// Contents of the default weights file, `inkling-2-mini-UD-IQ4_XS.gguf`.
pub const profile: model.Profile = @import("profiles/inkling2_mini_ud_iq4_xs.zon");

/// The model bound to that file. Building this is the check that the
/// description and the file agree, tensor by tensor.
pub const bound = model.resolve.resolve(desc, profile, .{});

const visits = model.schedule.flatten(desc);

test "schedule: 48 layer visits, 48 state slots, 8 global" {
    try std.testing.expectEqual(@as(usize, 1 + 48 + loop_count + 1 + 1), visits.len);
    try std.testing.expectEqual(@as(u32, 48), comptime model.schedule.layerVisitCount(visits));
    try std.testing.expectEqual(@as(u32, 48), comptime model.schedule.stateSlotCount(visits));

    comptime var global_slots: []const u32 = &.{};
    comptime var window_count: u32 = 0;
    comptime for (visits) |visit| {
        if (visit.layer == null) continue;
        switch (visit.block.state[0].kind) {
            .kv_full => global_slots = global_slots ++ [_]u32{visit.ref_slot.?},
            .kv_ring => window_count += 1,
            else => unreachable,
        }
    };
    try std.testing.expectEqual(@as(u32, 40), window_count);
    // Layers 5, 11, 17, 23, with 11 and 17 visited on each of the three passes.
    try std.testing.expectEqualSlices(u32, &.{ 5, 11, 17, 29, 35, 41, 47, 23 }, global_slots);
}

test "schedule: visit order and reference slots" {
    comptime var order: []const [2]u32 = &.{};
    comptime var seen: [48]bool = @splat(false);
    comptime for (visits) |visit| {
        const idx = visit.layer orelse continue;
        order = order ++ [_][2]u32{.{ idx, visit.pass }};
        // The reference slot numbering is a bijection onto [0, 48).
        std.debug.assert(!seen[visit.ref_slot.?]);
        seen[visit.ref_slot.?] = true;
    };
    try std.testing.expectEqual([2]u32{ 5, 0 }, order[5]);
    try std.testing.expectEqual([2]u32{ 6, 0 }, order[6]);
    try std.testing.expectEqual([2]u32{ 17, 0 }, order[17]);
    try std.testing.expectEqual([2]u32{ 6, 1 }, order[18]);
    try std.testing.expectEqual([2]u32{ 17, 2 }, order[41]);
    try std.testing.expectEqual([2]u32{ 18, 0 }, order[42]);
    try std.testing.expectEqual([2]u32{ 23, 0 }, order[47]);

    try std.testing.expectEqual(@as(u32, 24), refSlot(6, 1));
    try std.testing.expectEqual(@as(u32, 35), refSlot(17, 1));
    try std.testing.expectEqual(@as(u32, 36), refSlot(6, 2));
    try std.testing.expectEqual(@as(u32, 47), refSlot(17, 2));
}

test "schedule: eighteen structural layer variants" {
    comptime var Kinds: []const type = &.{};
    comptime for (visits) |visit| {
        if (visit.layer == null) continue;
        if (std.mem.findScalar(type, Kinds, visit.block.Impl) == null) Kinds = Kinds ++ [_]type{visit.block.Impl};
    };
    // Four shapes (first layer, window, global, stream start), with and
    // without loop controllers, times the depth of the stack they mix (0 to
    // 4 entries): the depth is a comptime property of a visit.
    try std.testing.expectEqual(@as(usize, 18), Kinds.len);
}

test "the description consumes the whole file" {
    try std.testing.expectEqual(@as(usize, 744), profile.tensors.len);
    try std.testing.expectEqual(@as(usize, visits.len), bound.visits.len);
    var total: u64 = 0;
    for (profile.tensors) |tensor| total += tensor.bytes;
    try std.testing.expectEqual(total, bound.weight_bytes);
}

test "budget: variants and ceiling of the default file" {
    const budget = model.budget;
    // Formats change almost per physical layer in this file, so the 18
    // structural layer variants become 28; plus embed, head, 2 boundaries
    // and the position advance.
    try std.testing.expectEqual(@as(u32, 33), bound.variant_count);

    const read = comptime budget.traffic(bound, 1024, .f16);
    // 40 window visits x 1024 positions x 8 heads x 128 dims x (K, V) x f16,
    // and 8 global visits reading the same 1024 positions.
    try std.testing.expectEqual(@as(u64, 48 * 1024 * 8 * 128 * 2 * 2), read.kv_cache);
    // Experts as shipped: 44 NVFP4 layer visits, top-8 of 128.
    try std.testing.expectEqual(@as(u64, 44 * 8 * (2304 * 2304 + 1152 * 2304) / 64 * 36), read.weights.get(.nvfp4));
    // ~4.30 GB per token: 218 tok/s on 936 GB/s (up from 216 once Q4_K and
    // IQ4_XS stay verbatim on device; 3.97 GB / 236 tok/s with native Q5_K,
    // Q6_K, Q5_0 and IQ4_NL too).
    try std.testing.expectEqual(@as(f64, 218), @round(read.ceiling(936e9)));

    // Worst case fits the card: 84k context, 8 rows, under 22 GiB with the
    // desktop's ~1.7 GiB (AGENTS.md, Machine safety). The interim layouts
    // take 2.3 GiB of it.
    const need = comptime budget.vram(bound, .{ .max_ctx = 84_000, .max_rows = 1 });
    try std.testing.expect(need.total() < 20 * (1 << 30));
}

/// Layout and plans shared by the host and the kernels.
pub const layout = runtime.Layout(bound, limits);

/// Runs of consecutive positions where position arithmetic changes regime:
/// window fill, ring wrap, and end of context.
pub const edge_runs = [_]@import("root.zig").EdgeRun{
    .{ .first = window - 3, .count = 6 },
    .{ .first = 2 * window, .count = 4 },
    .{ .first = limits.max_ctx - 3, .count = 3 },
};
