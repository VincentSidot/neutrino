//! Reusable Mixture-of-Experts (MoE) GPU primitives (`#31`):
//! - Elastic VRAM expert pointer indirection (`expertRow`) + routing telemetry (`logMoePick`).
//! - Generic Top-K softmax routing helper for CPU twins and new MoE families.

const std = @import("std");
const mathx = @import("mathx");

/// Resolves the device pointer to row `row` of expert `expert` in MoE tensor `field`.
/// When `elastic_vram == true`, dereferences the `[n_experts]u64` device pointer table
/// stored in `b.tensor(field)` (allowing per-expert VRAM / Zero-Copy PCIe residency);
/// otherwise computes the flat contiguous offset `(expert * exp_rows + row) * row_bytes`.
pub inline fn expertRow(
    b: anytype,
    comptime field: []const u8,
    expert: u32,
    row: u32,
    comptime exp_rows: u32,
    comptime row_bytes: u64,
    comptime elastic_vram: bool,
) @TypeOf(b.tensor(field)) {
    const base = b.tensor(field);
    if (comptime elastic_vram) {
        const space = comptime @typeInfo(@TypeOf(base)).pointer.attrs.@"addrspace" orelse .generic;
        const table: [*]addrspace(space) const u64 = @ptrCast(@alignCast(base));
        const exp_base: @TypeOf(base) = @ptrFromInt(table[expert]);
        return exp_base + @as(u64, row) * row_bytes;
    }
    return base + (@as(u64, expert) * exp_rows + row) * row_bytes;
}

/// Records the selected expert index `expert` into `b.moeLog()` when `elastic_vram == true`
/// so the host `ElasticExpertPool` can drive adaptive `W-TinyLFU` / `Decay-LFU` caching.
pub inline fn logMoePick(
    b: anytype,
    token: u32,
    pick: u32,
    expert: u32,
    comptime n_layers: u32,
    comptime max_rows: u32,
    comptime top_k: u32,
    comptime elastic_vram: bool,
) void {
    if (comptime elastic_vram) {
        const lyr = b.layer();
        if (lyr < n_layers) {
            b.moeLog()[(@as(u64, lyr) * max_rows + token) * top_k + pick] = expert;
        }
    }
}

/// Selects the `top_k` highest-scoring experts from `logits` and writes their
/// normalized softmax weights into `out_ids` / `out_weights`.
pub fn selectTopKSoftmax(
    logits: []const f32,
    comptime top_k: usize,
    out_ids: *[top_k]u32,
    out_weights: *[top_k]f32,
    comptime renormalize: bool,
) void {
    var max_v: f32 = -std.math.inf(f32);
    for (logits) |v| max_v = @max(max_v, v);
    var sum_all: f32 = 0.0;
    for (logits) |v| sum_all += mathx.exp(v - max_v);

    var best_vals: [top_k]f32 = @splat(-std.math.inf(f32));
    out_ids.* = @splat(0);
    for (logits, 0..) |v, idx| {
        if (v <= best_vals[top_k - 1]) continue;
        var pos: usize = top_k - 1;
        while (pos > 0 and v > best_vals[pos - 1]) : (pos -= 1) {
            best_vals[pos] = best_vals[pos - 1];
            out_ids[pos] = out_ids[pos - 1];
        }
        best_vals[pos] = v;
        out_ids[pos] = @intCast(idx);
    }

    var sum_top: f32 = 0.0;
    for (0..top_k) |i| {
        out_weights[i] = mathx.exp(best_vals[i] - max_v) / sum_all;
        sum_top += out_weights[i];
    }
    if (comptime renormalize) {
        const inv = if (sum_top > 0.0) 1.0 / sum_top else 0.0;
        for (0..top_k) |i| out_weights[i] *= inv;
    }
}

test "selectTopKSoftmax picks top-k in descending order and renormalizes" {
    const logits = [_]f32{ 0.1, 2.5, -1.0, 4.0, 1.2, 3.0 };
    var ids: [2]u32 = undefined;
    var w: [2]f32 = undefined;
    selectTopKSoftmax(&logits, 2, &ids, &w, true);
    try std.testing.expectEqual(@as(u32, 3), ids[0]);
    try std.testing.expectEqual(@as(u32, 5), ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), w[0] + w[1], 1e-6);
    try std.testing.expect(w[0] > w[1]);
}
