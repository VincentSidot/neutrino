//! Reusable elementwise activation, residual-add, and block-32 dynamic `Q8_0`
//! quantization primitives for `sm_86` NVPTX kernels (`#146`).
//!
//! Shared across auxiliary NVPTX engines (`rag`, `vision/pixtral`, `nemochonk`)
//! while keeping hand-tuned Qwen4 / Inkling LLM PTX untouched. All scalar and
//! host-twin helpers compile cleanly on both `nvptx64` and host for unit tests.

const std = @import("std");
const builtin = @import("builtin");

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

inline fn shflBflyI32(val: i32, mask: u32) i32 {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    const bits: u32 = @bitCast(val);
    const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (bits),
          [mask] "r" (mask),
    );
    return @bitCast(other);
}

inline fn warpMax(val: f32) f32 {
    var acc = val;
    comptime var step: u32 = 1;
    inline while (step < 32) : (step *= 2) {
        acc = @max(acc, shflBflyF32(acc, step));
    }
    return acc;
}

inline fn fastExp(x: f32) f32 {
    if (comptime builtin.cpu.arch == .nvptx64) {
        const log2e: f32 = 1.4426950408889634;
        return asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
            : [out] "=f" (-> f32),
            : [in] "f" (x * log2e),
        );
    }
    return @exp(x);
}

/// Quantizes one scaled float to symmetric signed `i8` (`clamp(@round(val * inv_scale), -127, 127)`).
pub inline fn quantI8(val: f32, inv_scale: f32) i8 {
    const clamped = std.math.clamp(@round(val * inv_scale), -127.0, 127.0);
    return @intFromFloat(clamped);
}

/// Packs four signed `i8` values in little-endian lane order into one `u32`.
pub inline fn pack4i8(v0: i8, v1: i8, v2: i8, v3: i8) u32 {
    const b0: u32 = @as(u8, @bitCast(v0));
    const b1: u32 = @as(u8, @bitCast(v1));
    const b2: u32 = @as(u8, @bitCast(v2));
    const b3: u32 = @as(u8, @bitCast(v3));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
pub inline fn sigmoid(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + fastExp(-x));
    const e = fastExp(x);
    return e / (1.0 + e);
}

/// Numerically stable SiLU `x * sigmoid(x)`.
pub inline fn silu(x: f32) f32 {
    if (x >= 0.0) return x / (1.0 + fastExp(-x));
    const e = fastExp(x);
    return (x * e) / (1.0 + e);
}

/// Quantizes one 32-element warp block (`1` element per lane) into byte-addressed
/// `out_q8[blk * 32 + lane]` and `out_sc[blk]` (`scale = amax / 127`, `1.0` when `amax == 0`).
pub inline fn warpQuantQ8Bytes(
    val: f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    blk: usize,
    lane: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    const amax = warpMax(@abs(val));
    const scale: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
    if (lane == 0) out_sc[blk] = scale;
    out_q8[blk * 32 + lane] = @bitCast(quantI8(val, inv));
}

/// Quantizes one 32-element warp block (`1` element per lane) into 4-lane shuffle-packed
/// `u32` words `out_q8[blk * 8 + (lane >> 2)]` and `out_sc[blk]` (`scale = amax / 127`).
pub inline fn warpQuantQ8Packed(
    val: f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    blk: usize,
    lane: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    const amax = warpMax(@abs(val));
    const sc = amax * (1.0 / 127.0);
    const inv = if (sc > 0.0) 1.0 / sc else 0.0;
    if (lane == 0) out_sc[blk] = sc;
    const q = quantI8(val, inv);
    const q1: i8 = @truncate(shflBflyI32(@as(i32, q), 1));
    const q2: i8 = @truncate(shflBflyI32(@as(i32, q), 2));
    const q3: i8 = @truncate(shflBflyI32(@as(i32, q2), 1));
    if ((lane & 3) == 0) {
        out_q8[blk * 8 + (lane >> 2)] = pack4i8(q, q1, q2, q3);
    }
}

/// 256-thread (8-warp) block-32 dynamic `Q8_0` activation quantization (`f32 -> u8 i8 + f32 scale`).
/// Grid: `(ceil(n_blocks / 8), 1, 1)`, Block: `(256, 1, 1)`.
pub inline fn quantQ8Batch(
    x: [*]const f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    n_blocks: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const blk: u32 = @workGroupId(0) * 8 + warp;
    if (blk >= n_blocks) return;

    const idx: usize = @as(usize, blk) * 32 + lane;
    warpQuantQ8Bytes(x[idx], out_q8, out_sc, blk, lane);
}

/// 256-thread (8-warp) block-32 dynamic `Q8_0` activation quantization into packed `u32` words
/// (`n_elems` multiple of `32`). Grid: `(ceil(n_elems / 256), 1, 1)`, Block: `(256, 1, 1)`.
pub inline fn quantQ8PackedBatch(
    x: [*]const f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    n_elems: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const blk: u32 = @workGroupId(0) * 8 + warp;
    if (blk * 32 >= n_elems) return;

    const val = x[@as(usize, blk) * 32 + lane];
    warpQuantQ8Packed(val, out_q8, out_sc, blk, lane);
}

/// Elementwise SwiGLU (`out[i] = silu(gate[i]) * up[i]`).
/// Grid: `(ceil(n_elems / 256), 1, 1)`, Block: `(256, 1, 1)`.
pub inline fn swigluBatch(
    gate: [*]const f32,
    up: [*]const f32,
    out: [*]f32,
    n_elems: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    @setFloatMode(.optimized);
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= n_elems) return;
    out[idx] = silu(gate[idx]) * up[idx];
}

/// Fused per-token SwiGLU (`silu(gate) * up`) + block-32 dynamic `Q8_0` quantization.
/// Grid: `(n_tok, 1, 1)`, Block: `(256, 1, 1)` (8 warps).
pub inline fn swigluQuantQ8Batch(
    gate: [*]const f32,
    up: [*]const f32,
    out_q8: [*]u8,
    out_sc: [*]f32,
    inter_dim: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const n_blocks: u32 = inter_dim >> 5;
    const g_row = gate + @as(usize, row) * inter_dim;
    const u_row = up + @as(usize, row) * inter_dim;
    const dst_q = out_q8 + @as(usize, row) * inter_dim;
    const dst_s = out_sc + @as(usize, row) * n_blocks;

    var b: u32 = warp;
    while (b < n_blocks) : (b += 8) {
        const idx: u32 = b * 32 + lane;
        const y = silu(g_row[idx]) * u_row[idx];
        warpQuantQ8Bytes(y, dst_q, dst_s, b, lane);
    }
}

/// In-place elementwise residual addition (`dst[i] += src[i]`).
/// Grid: `(ceil(n_elems / 256), 1, 1)`, Block: `(256, 1, 1)`.
pub inline fn addResidualBatch(
    dst: [*]f32,
    src: [*]const f32,
    n_elems: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    @setFloatMode(.optimized);
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= n_elems) return;
    dst[idx] += src[idx];
}

/// Host reference twin for block-32 dynamic `Q8_0` quantization returning the block scale.
pub fn quantQ8BlockCpu(src: *const [32]f32, out_q8: *[32]i8) f32 {
    var amax: f32 = 0.0;
    for (src) |v| amax = @max(amax, @abs(v));
    const scale: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
    for (src, 0..) |v, i| out_q8[i] = quantI8(v, inv);
    return scale;
}

/// Host reference twin for elementwise SwiGLU (`out[i] = silu(gate[i]) * up[i]`).
pub fn swigluCpu(gate: []const f32, up: []const f32, out: []f32) void {
    std.debug.assert(gate.len == up.len and gate.len == out.len);
    for (gate, up, out) |g, u, *o| o.* = silu(g) * u;
}

/// Host reference twin for in-place residual addition (`dst[i] += src[i]`).
pub fn addResidualCpu(dst: []f32, src: []const f32) void {
    std.debug.assert(dst.len == src.len);
    for (dst, src) |*d, s| d.* += s;
}

test "quantI8 and pack4i8 match exact symmetric rounding and little-endian layout" {
    try std.testing.expectEqual(@as(i8, 0), quantI8(0.0, 10.0));
    try std.testing.expectEqual(@as(i8, 127), quantI8(500.0, 1.0));
    try std.testing.expectEqual(@as(i8, -127), quantI8(-500.0, 1.0));
    try std.testing.expectEqual(@as(i8, 4), quantI8(3.6, 1.0));
    try std.testing.expectEqual(@as(i8, -4), quantI8(-3.6, 1.0));

    const packed_word = pack4i8(-127, 1, -1, 127);
    try std.testing.expectEqual(@as(i8, -127), @as(i8, @bitCast(@as(u8, @truncate(packed_word)))));
    try std.testing.expectEqual(@as(i8, 1), @as(i8, @bitCast(@as(u8, @truncate(packed_word >> 8)))));
    try std.testing.expectEqual(@as(i8, -1), @as(i8, @bitCast(@as(u8, @truncate(packed_word >> 16)))));
    try std.testing.expectEqual(@as(i8, 127), @as(i8, @bitCast(@as(u8, @truncate(packed_word >> 24)))));
}

test "sigmoid, silu, quantQ8BlockCpu, swigluCpu, and addResidualCpu match exact math" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), sigmoid(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), silu(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), silu(50.0), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), silu(-50.0), 1e-6);

    var zeros: [32]f32 = @splat(0.0);
    var q_zero: [32]i8 = undefined;
    const sc_zero = quantQ8BlockCpu(&zeros, &q_zero);
    try std.testing.expectEqual(@as(f32, 1.0), sc_zero);
    for (q_zero) |q| try std.testing.expectEqual(@as(i8, 0), q);

    var blk: [32]f32 = undefined;
    for (&blk, 0..) |*slot, i| {
        slot.* = (@as(f32, @floatFromInt(i)) - 15.5) * 0.25;
    }
    var q_blk: [32]i8 = undefined;
    const sc = quantQ8BlockCpu(&blk, &q_blk);
    try std.testing.expectApproxEqAbs(@as(f32, 15.5 * 0.25 / 127.0), sc, 1e-6);
    for (blk, q_blk) |v, q| {
        try std.testing.expectApproxEqAbs(v, @as(f32, @floatFromInt(q)) * sc, sc);
    }

    const gate = [_]f32{ -2.0, 0.0, 1.5, 4.0 };
    const up = [_]f32{ 3.0, 5.0, -2.0, 0.5 };
    var sw_out: [4]f32 = undefined;
    swigluCpu(&gate, &up, &sw_out);
    for (gate, up, sw_out) |g, u, y| {
        const expected = (g / (1.0 + @exp(-g))) * u;
        try std.testing.expectApproxEqAbs(expected, y, 1e-5);
    }

    var dst = [_]f32{ 1.0, -2.5, 3.25, 0.0 };
    addResidualCpu(&dst, &up);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), dst[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), dst[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), dst[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), dst[3], 1e-6);
}
