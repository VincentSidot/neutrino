//! Reusable two-stage GPU vocabulary argmax returning `(top1_id, top1_val)` or
//! exact `(top1_id, top1_val, margin = top1 - top2)` for adaptive MTP (`#124`).
//!
//! Deterministic tie-breaking always prefers the smallest token ID.

const std = @import("std");
const builtin = @import("builtin");

/// Single-winner `(val, idx)` reduction state.
pub const Top1 = struct {
    /// Maximum logit value observed.
    val: f32 = -1e30,
    /// Smallest index achieving `val`.
    idx: u32 = 0,
};

/// Top-2 `(val, idx, second)` reduction state for exact `margin = val - second`.
pub const Top2 = struct {
    /// Maximum logit value observed.
    val: f32 = -1e30,
    /// Smallest index achieving `val`.
    idx: u32 = 0,
    /// Largest logit value among all distinct indices other than `idx`.
    second: f32 = -1e30,
};

inline fn barSync() void {
    if (comptime builtin.cpu.arch == .nvptx64) {
        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
    }
}

inline fn shflBflyF32(val: f32, mask: u32) f32 {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    const bits: u32 = @bitCast(val);
    const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (bits),
          [mask] "r" (mask),
    );
    return @bitCast(other);
}

inline fn shflBflyU32(val: u32, mask: u32) u32 {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    return asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (val),
          [mask] "r" (mask),
    );
}

/// Combines two `Top1` states with deterministic smallest-index tie-breaking.
pub inline fn mergeTop1(a: Top1, b: Top1) Top1 {
    if (b.val > a.val or (b.val == a.val and b.idx < a.idx)) {
        return b;
    }
    return a;
}

/// Combines two `Top2` states with deterministic smallest-index tie-breaking
/// and exact runner-up tracking across distinct indices.
pub inline fn mergeTop2(a: Top2, b: Top2) Top2 {
    if (b.val > a.val or (b.val == a.val and b.idx < a.idx)) {
        return .{
            .val = b.val,
            .idx = b.idx,
            .second = @max(a.val, b.second),
        };
    }
    if (b.idx != a.idx) {
        return .{
            .val = a.val,
            .idx = a.idx,
            .second = @max(a.second, b.val),
        };
    }
    return a;
}

/// Updates a thread-local `Top2` state with one new `(val, idx)` sample.
pub inline fn observeTop2(cur: *Top2, val: f32, idx: u32) void {
    if (val > cur.val) {
        cur.second = cur.val;
        cur.val = val;
        cur.idx = idx;
    } else if (val > cur.second) {
        cur.second = val;
    }
}

/// Warp-wide butterfly `Top1` argmax reduction over 32 lanes.
pub inline fn warpReduceTop1(v: Top1) Top1 {
    var best = v;
    comptime var step: u32 = 16;
    inline while (step >= 1) : (step /= 2) {
        const other: Top1 = .{
            .val = shflBflyF32(best.val, step),
            .idx = shflBflyU32(best.idx, step),
        };
        best = mergeTop1(best, other);
    }
    return best;
}

/// Warp-wide butterfly `Top2` reduction over 32 lanes.
pub inline fn warpReduceTop2(v: Top2) Top2 {
    var best = v;
    comptime var step: u32 = 16;
    inline while (step >= 1) : (step /= 2) {
        const other: Top2 = .{
            .val = shflBflyF32(best.val, step),
            .idx = shflBflyU32(best.idx, step),
            .second = shflBflyF32(best.second, step),
        };
        best = mergeTop2(best, other);
    }
    return best;
}

/// CTA-wide `Top1` reduction across `n_warps` warps; returns the block winner on `tid == 0`.
pub inline fn blockReduceTop1(
    comptime n_warps: u32,
    v: Top1,
    smem_val: [*]addrspace(.shared) f32,
    smem_idx: [*]addrspace(.shared) u32,
    tid: u32,
) Top1 {
    const lane = tid & 31;
    const warp = tid >> 5;
    const w_best = warpReduceTop1(v);
    if (lane == 0) {
        smem_val[warp] = w_best.val;
        smem_idx[warp] = w_best.idx;
    }
    barSync();
    var g: Top1 = .{ .val = smem_val[0], .idx = smem_idx[0] };
    if (tid == 0) {
        var w: u32 = 1;
        while (w < n_warps) : (w += 1) {
            g = mergeTop1(g, .{ .val = smem_val[w], .idx = smem_idx[w] });
        }
    }
    return g;
}

/// CTA-wide `Top2` reduction across `n_warps` warps; returns the block top-2 on `tid == 0`.
pub inline fn blockReduceTop2(
    comptime n_warps: u32,
    v: Top2,
    smem_val: [*]addrspace(.shared) f32,
    smem_idx: [*]addrspace(.shared) u32,
    smem_val2: [*]addrspace(.shared) f32,
    tid: u32,
) Top2 {
    const lane = tid & 31;
    const warp = tid >> 5;
    const w_best = warpReduceTop2(v);
    if (lane == 0) {
        smem_val[warp] = w_best.val;
        smem_idx[warp] = w_best.idx;
        smem_val2[warp] = w_best.second;
    }
    barSync();
    var g: Top2 = .{ .val = smem_val[0], .idx = smem_idx[0], .second = smem_val2[0] };
    if (tid == 0) {
        var w: u32 = 1;
        while (w < n_warps) : (w += 1) {
            const wv = smem_val[w];
            const wi = smem_idx[w];
            const ws = smem_val2[w];
            if (wv > g.val or (wv == g.val and wi < g.idx)) {
                g.second = @max(g.val, ws);
                g.val = wv;
                g.idx = wi;
            } else {
                g.second = @max(g.second, wv);
            }
        }
    }
    return g;
}

/// Stage 1 single-winner vocab argmax: reduces `logits[0..n_vocab]` into `grid_x` partials.
pub inline fn argmaxStage1Top1(
    comptime grid_x: u32,
    comptime block_x: u32,
    logits: [*]const f32,
    part_val: [*]f32,
    part_idx: [*]u32,
    n_vocab: u32,
    gid: u32,
    tid: u32,
    smem_val: [*]addrspace(.shared) f32,
    smem_idx: [*]addrspace(.shared) u32,
) void {
    comptime std.debug.assert(block_x % 32 == 0);
    var best: Top1 = .{};
    var i = gid * block_x + tid;
    while (i < n_vocab) : (i += grid_x * block_x) {
        const v = logits[i];
        if (v > best.val) {
            best.val = v;
            best.idx = i;
        }
    }
    const g = blockReduceTop1(block_x >> 5, best, smem_val, smem_idx, tid);
    if (tid == 0) {
        part_val[gid] = g.val;
        part_idx[gid] = g.idx;
    }
}

/// Stage 2 single-winner vocab argmax: reduces `block_x` partials into `(out_id[0], out_val[0])`.
pub inline fn argmaxStage2Top1(
    comptime block_x: u32,
    part_val: [*]const f32,
    part_idx: [*]const u32,
    out_id: *u32,
    out_val: *f32,
    tid: u32,
    smem_val: [*]addrspace(.shared) f32,
    smem_idx: [*]addrspace(.shared) u32,
) void {
    comptime std.debug.assert(block_x % 32 == 0);
    const best: Top1 = .{ .val = part_val[tid], .idx = part_idx[tid] };
    const g = blockReduceTop1(block_x >> 5, best, smem_val, smem_idx, tid);
    if (tid == 0) {
        out_id.* = g.idx;
        out_val.* = g.val;
    }
}

/// Stage 1 exact top-2 vocab argmax: reduces `logits[0..n_vocab]` into `grid_x` `(val, idx, val2)` partials.
pub inline fn argmaxStage1Top2(
    comptime grid_x: u32,
    comptime block_x: u32,
    logits: [*]const f32,
    part_val: [*]f32,
    part_idx: [*]u32,
    part_val2: [*]f32,
    n_vocab: u32,
    gid: u32,
    tid: u32,
    smem_val: [*]addrspace(.shared) f32,
    smem_idx: [*]addrspace(.shared) u32,
    smem_val2: [*]addrspace(.shared) f32,
) void {
    comptime std.debug.assert(block_x % 32 == 0);
    var best: Top2 = .{};
    var i = gid * block_x + tid;
    while (i < n_vocab) : (i += grid_x * block_x) {
        observeTop2(&best, logits[i], i);
    }
    const g = blockReduceTop2(block_x >> 5, best, smem_val, smem_idx, smem_val2, tid);
    if (tid == 0) {
        part_val[gid] = g.val;
        part_idx[gid] = g.idx;
        part_val2[gid] = g.second;
    }
}

/// Stage 2 exact top-2 vocab argmax: reduces `block_x` partials into `(top1_id, top1_val, margin = top1 - top2)`.
pub inline fn argmaxStage2Margin(
    comptime block_x: u32,
    part_val: [*]const f32,
    part_idx: [*]const u32,
    part_val2: [*]const f32,
    out_id: *u32,
    out_val: *f32,
    out_margin: *f32,
    tid: u32,
    smem_val: [*]addrspace(.shared) f32,
    smem_idx: [*]addrspace(.shared) u32,
    smem_val2: [*]addrspace(.shared) f32,
) void {
    comptime std.debug.assert(block_x % 32 == 0);
    const best: Top2 = .{ .val = part_val[tid], .idx = part_idx[tid], .second = part_val2[tid] };
    const g = blockReduceTop2(block_x >> 5, best, smem_val, smem_idx, smem_val2, tid);
    if (tid == 0) {
        out_id.* = g.idx;
        out_val.* = g.val;
        out_margin.* = g.val - g.second;
    }
}

test "mergeTop1 and mergeTop2 handle ties and compute exact margin" {
    // Exact tie: smallest index wins and second equals top1.
    const t_a: Top2 = .{ .val = 5.0, .idx = 10, .second = 2.0 };
    const t_b: Top2 = .{ .val = 5.0, .idx = 3, .second = 4.0 };
    const t_m = mergeTop2(t_a, t_b);
    try std.testing.expectEqual(@as(u32, 3), t_m.idx);
    try std.testing.expectEqual(@as(f32, 5.0), t_m.val);
    try std.testing.expectEqual(@as(f32, 5.0), t_m.second);
    try std.testing.expectEqual(@as(f32, 0.0), t_m.val - t_m.second);

    // Self-merge (duplicate index from shuffle) must not corrupt second.
    const self_m = mergeTop2(.{ .val = 9.0, .idx = 7, .second = 4.5 }, .{ .val = 9.0, .idx = 7, .second = 4.5 });
    try std.testing.expectEqual(@as(u32, 7), self_m.idx);
    try std.testing.expectEqual(@as(f32, 4.5), self_m.second);

    // Simulated two-stage reduction over a synthetic vocabulary.
    var logits: [512]f32 = undefined;
    for (&logits, 0..) |*slot, i| {
        slot.* = -@as(f32, @floatFromInt(i % 37)) * 0.25;
    }
    logits[137] = 12.75;
    logits[401] = 10.25;
    logits[19] = 10.25;

    var partials: [8]Top2 = @splat(.{});
    for (0..8) |g| {
        var cur: Top2 = .{};
        var idx: usize = g;
        while (idx < logits.len) : (idx += 8) {
            observeTop2(&cur, logits[idx], @intCast(idx));
        }
        partials[g] = cur;
    }
    var final = partials[0];
    for (partials[1..]) |p| final = mergeTop2(final, p);
    try std.testing.expectEqual(@as(u32, 137), final.idx);
    try std.testing.expectApproxEqAbs(@as(f32, 12.75), final.val, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.50), final.val - final.second, 1e-6);

    const t1 = mergeTop1(.{ .val = 3.0, .idx = 9 }, .{ .val = 3.0, .idx = 4 });
    try std.testing.expectEqual(@as(u32, 4), t1.idx);
}
