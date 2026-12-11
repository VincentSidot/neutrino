//! Memory and bandwidth budgets of a bound model, computed at comptime.
//!
//! Two numbers come out of here. VRAM for a worst case, so that nothing is
//! allocated after start (AGENTS.md, Machine safety). And bytes read per token,
//! the denominator of every performance result: decode ceiling = memory
//! bandwidth / bytes per token.

const std = @import("std");
const quant = @import("quant");
const desc = @import("desc.zig");
const resolve = @import("resolve.zig");

/// Worst case the buffers are sized for.
pub const Limits = struct {
    /// Longest context, in tokens.
    max_ctx: u32,
    /// Token rows processed in one step (1 for plain decode).
    max_rows: u32 = 1,
    /// Element type of the KV caches.
    kv_format: quant.Format = .f16,
    /// Place `.kv_full` state slots in zero-copy pinned host RAM instead of VRAM.
    kv_host: bool = false,
    /// Per-QSA-layer VRAM hot LRU cache size in 4-token blocks (0 = disabled).
    kv_hot_blocks: u32 = 0,
    /// Concurrent active sequence slots (`1` = contiguous single-sequence, `> 1` = paged multi-client).
    max_slots: u32 = 1,
    /// Tokens per KV / indexer page when `max_slots > 1` (power of 2, multiple of 4).
    page_size: u32 = 64,
};

/// Device memory of a bound model under `Limits`.
pub const Vram = struct {
    weights: u64,
    state: u64,
    registers: u64,

    /// Sum of the parts.
    pub fn total(self: Vram) u64 {
        return self.weights + self.state + self.registers;
    }
};

/// Bytes one decode step reads, by source.
pub const Traffic = struct {
    /// Weight bytes read, per storage format.
    weights: std.EnumArray(quant.Format, u64),
    /// K and V read by attention.
    kv_cache: u64,
    /// Other persistent state read (conv history, recurrent state).
    state: u64,

    /// Weight bytes over all formats.
    pub fn weightTotal(self: Traffic) u64 {
        var sum: u64 = 0;
        for (self.weights.values) |bytes| sum += bytes;
        return sum;
    }

    /// Everything read by one step.
    pub fn total(self: Traffic) u64 {
        return self.weightTotal() + self.kv_cache + self.state;
    }

    /// Decode ceiling in tokens per second for a memory bandwidth in bytes/s.
    pub fn ceiling(self: Traffic, bandwidth: f64) f64 {
        return bandwidth / @as(f64, @floatFromInt(self.total()));
    }
};

/// Bytes of K and V for one position of one slot. Each head is quantised on
/// its own, so `head_dim` must be a whole number of blocks of `format`.
fn kvPositionBytes(heads: u32, head_dim: u32, format: quant.Format) u64 {
    return 2 * @as(u64, heads) * format.bytesFor(head_dim);
}

/// Bytes allocated for one state slot.
pub fn stateBytes(kind: desc.StateKind, limits: Limits) u64 {
    return switch (kind) {
        .kv_ring => |ring| @as(u64, desc.ringCells(ring.window, limits.max_rows)) * kvPositionBytes(ring.heads, ring.head_dim, limits.kv_format),
        .kv_full => |full| @as(u64, limits.max_ctx) * kvPositionBytes(full.heads, full.head_dim, limits.kv_format),
        .shift => |shift| @as(u64, limits.max_slots) * desc.shiftCells(shift.lags, limits.max_rows) * shift.channels * @sizeOf(f32),
        .recurrent => |rec| rec.elems * @sizeOf(f32),
    };
}

/// Bytes of one state slot read by a step at context length `ctx`.
fn stateTraffic(kind: desc.StateKind, ctx: u32, kv_format: quant.Format) struct { kv_cache: u64, other: u64 } {
    return switch (kind) {
        .kv_ring => |ring| .{ .kv_cache = @as(u64, @min(ctx, ring.window)) * kvPositionBytes(ring.heads, ring.head_dim, kv_format), .other = 0 },
        .kv_full => |full| .{ .kv_cache = @as(u64, ctx) * kvPositionBytes(full.heads, full.head_dim, kv_format), .other = 0 },
        .shift => |shift| .{ .kv_cache = 0, .other = @as(u64, shift.lags) * shift.channels * @sizeOf(f32) },
        .recurrent => |rec| .{ .kv_cache = 0, .other = rec.elems * @sizeOf(f32) },
    };
}

/// Device memory needed by `bound` under `limits`. Activations are F32.
pub fn vram(comptime bound: resolve.Bound, comptime limits: Limits) Vram {
    comptime {
        @setEvalBranchQuota(1_000_000);
        var state: u64 = 0;
        for (bound.visits) |entry| {
            for (entry.visit.block.state) |slot| {
                if (limits.kv_host and slot.kind == .kv_full) continue;
                state += stateBytes(slot.kind, limits);
            }
        }
        var persistent_regs: u64 = 0;
        var group_regs: [256]u64 = @splat(0);
        for (bound.model.registers) |reg| {
            const reg_rows: u64 = if (reg.max_rows_cap > 0) @min(limits.max_rows, reg.max_rows_cap) else limits.max_rows;
            const bytes = @as(u64, reg.width) * reg.depth * reg_rows * @sizeOf(f32);
            if (reg.alias_group == 0) {
                persistent_regs += bytes;
            } else {
                group_regs[reg.alias_group] += bytes;
            }
        }
        var max_group: u64 = 0;
        for (group_regs[1..]) |g| max_group = @max(max_group, g);
        const registers: u64 = persistent_regs + max_group;
        return .{ .weights = bound.arena_bytes, .state = state, .registers = registers };
    }
}

/// Bytes read by one single-row decode step at context length `ctx`.
/// Shared weights are counted once per visit: each visit reads them again.
pub fn traffic(comptime bound: resolve.Bound, comptime ctx: u32, comptime kv_format: quant.Format) Traffic {
    comptime {
        @setEvalBranchQuota(1_000_000);
        var result: Traffic = .{ .weights = .initFill(0), .kv_cache = 0, .state = 0 };
        for (bound.visits) |entry| {
            for (entry.tensors) |item| {
                const tensor = item.tensor;
                // What is read is the device layout, which is larger than the
                // file's for the formats converted to 8-bit rows.
                const read: u64 = switch (item.slot.traffic) {
                    .all => item.device_bytes,
                    .none => 0,
                    .outer => |count| blk: {
                        const outer = tensor.shape[tensor.shape.len - 1];
                        std.debug.assert(count <= outer);
                        break :blk item.device_bytes / outer * count;
                    },
                };
                result.weights.getPtr(tensor.format).* += read;
                for (item.companions) |maybe| {
                    if (maybe) |comp| result.weights.getPtr(comp.tensor.format).* += comp.device_bytes;
                }
            }
            for (entry.visit.block.state) |slot| {
                const read = stateTraffic(slot.kind, ctx, kv_format);
                result.kv_cache += read.kv_cache;
                result.state += read.other;
            }
        }
        return result;
    }
}

const toy = @import("toy.zig");
const toy_bound = resolve.resolve(toy.model, @import("testdata/toy.zon"), .{ .ignore = &.{"extra.weight"} });

test "vram: weights once, state per visit, registers per row" {
    const need = comptime vram(toy_bound, .{ .max_ctx = 100, .max_rows = 2 });
    try std.testing.expectEqual(toy_bound.arena_bytes, need.weights);
    // 7 layer visits, each a ring of (4 + 2) positions x 2 heads x 8 dims x K,V x f16.
    try std.testing.expectEqual(@as(u64, 7 * 6 * 2 * 8 * 2 * 2), need.state);
    // cur 64 + bank 64 + logits 16 floats, two rows.
    try std.testing.expectEqual(@as(u64, (64 + 64 + 16) * 2 * 4), need.registers);
    try std.testing.expectEqual(need.weights + need.state + need.registers, need.total());
}

test "traffic: partial reads, shared weights read on every visit" {
    const read = comptime traffic(toy_bound, 3, .f16);
    const mat_q8 = 4096 / 32 * 34;
    const exps_nvfp4_half = 16384 / 64 * 36 / 2; // top-2 of 4 experts
    const exps_q8_half = 16384 / 32 * 34 / 2;
    // Q8_0: one embedding row, the head, mat on 6 of 7 layer visits, experts of layer 4.
    try std.testing.expectEqual(@as(u64, 64 / 32 * 34 + 1024 / 32 * 34 + 6 * mat_q8 + exps_q8_half), read.weights.get(.q8_0));
    // NVFP4: experts on 6 layer visits (layers 2 and 3 are visited twice).
    try std.testing.expectEqual(@as(u64, 6 * exps_nvfp4_half), read.weights.get(.nvfp4));
    // F32: mat of layer 1, a 16-byte scale per NVFP4 visit, ctrl on the 2 second-pass visits.
    try std.testing.expectEqual(@as(u64, 16384 + 6 * 16 + 2 * 256), read.weights.get(.f32));
    // KV: context 3 is shorter than the window of 4.
    try std.testing.expectEqual(@as(u64, 7 * 3 * 2 * 8 * 2 * 2), read.kv_cache);
    try std.testing.expectEqual(@as(u64, 0), read.state);
    try std.testing.expectEqual(read.weightTotal() + read.kv_cache, read.total());
    try std.testing.expectEqual(@as(f64, 2.0), (Traffic{ .weights = .initFill(0), .kv_cache = 50, .state = 0 }).ceiling(100.0));
}

test "kv cache in a block format" {
    // Q8_0 stores 32 values in 34 bytes: 8 heads x 128 dims x (K, V) = 2176 bytes.
    try std.testing.expectEqual(@as(u64, 2176), kvPositionBytes(8, 128, .q8_0));
    try std.testing.expectEqual(@as(u64, 4096), kvPositionBytes(8, 128, .f16));
    const full: desc.StateKind = .{ .kv_full = .{ .heads = 8, .head_dim = 128 } };
    try std.testing.expectEqual(@as(u64, 1000 * 2176), stateBytes(full, .{ .max_ctx = 1000, .kv_format = .q8_0 }));
}
