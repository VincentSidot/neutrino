//! Reusable RMSNorm, QK-RMSNorm + split-half 1D RoPE, and CTA sum-reduction
//! primitives for `sm_86` NVPTX kernels (`#146`).
//!
//! Shared across auxiliary NVPTX engines (`rag`, `vision/pixtral`, `nemochonk`)
//! while keeping hand-tuned Qwen4 / Inkling LLM PTX untouched. All CPU twin
//! helpers compile cleanly on host for unit testing.

const std = @import("std");
const builtin = @import("builtin");
const elem_ops = @import("elem.zig");

/// Compile-time output selection for `rmsNormBatch`.
pub const RmsNormConfig = struct {
    /// Write normalized FP32 values to `out_f32`.
    write_f32: bool = true,
    /// Quantize normalized values to block-32 `Q8_0` (`out_q8`, `out_sc`).
    write_q8: bool = true,
    /// When `true`, `also_q8` toggles between FP32-only (`0`) and FP32+Q8 (`!= 0`) at runtime.
    runtime_q8_toggle: bool = false,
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

inline fn warpSum(val: f32) f32 {
    var acc = val;
    comptime var step: u32 = 1;
    inline while (step < 32) : (step *= 2) {
        acc += shflBflyF32(acc, step);
    }
    return acc;
}

inline fn fastRsqrt(x: f32) f32 {
    if (comptime builtin.cpu.arch == .nvptx64) {
        return asm volatile ("rsqrt.approx.f32 %[out], %[in];"
            : [out] "=f" (-> f32),
            : [in] "f" (x),
        );
    }
    return 1.0 / @sqrt(x);
}

inline fn fastCos(x: f32) f32 {
    if (comptime builtin.cpu.arch == .nvptx64) {
        return asm volatile ("cos.approx.f32 %[out], %[in];"
            : [out] "=f" (-> f32),
            : [in] "f" (x),
        );
    }
    return @cos(x);
}

inline fn fastSin(x: f32) f32 {
    if (comptime builtin.cpu.arch == .nvptx64) {
        return asm volatile ("sin.approx.f32 %[out], %[in];"
            : [out] "=f" (-> f32),
            : [in] "f" (x),
        );
    }
    return @sin(x);
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f32ToBf16(x: f32) u16 {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    var out: u16 = undefined;
    asm volatile ("cvt.rn.bf16.f32 %[out], %[in];"
        : [out] "=h" (out),
        : [in] "f" (x),
    );
    return out;
}

/// 256-thread (8-warp) CTA sum reduction broadcasting the total to all threads via `smem_red[0]`.
pub inline fn blockSum256(
    val: f32,
    smem_red: [*]addrspace(.shared) f32,
    tid: u32,
) f32 {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const ws = warpSum(val);
    if (lane == 0) smem_red[warp] = ws;
    barSync();
    if (warp == 0) {
        const v: f32 = if (lane < 8) smem_red[lane] else 0.0;
        const tot = warpSum(v);
        if (lane == 0) smem_red[0] = tot;
    }
    barSync();
    return smem_red[0];
}

/// 256-thread (8-warp) CTA RMSNorm per token row (`x -> optional out_f32` and/or fused
/// block-32 `Q8_0` `out_q8` + `out_sc`). Grid: `(n_rows, 1, 1)`, Block: `(256, 1, 1)`.
pub inline fn rmsNormBatch(
    comptime cfg: RmsNormConfig,
    smem_red: [*]addrspace(.shared) f32,
    x: [*]const f32,
    weight: [*]const f32,
    out_f32: ?[*]f32,
    out_q8: ?[*]u8,
    out_sc: ?[*]f32,
    d: u32,
    eps: f32,
    also_q8: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    comptime std.debug.assert(cfg.write_f32 or cfg.write_q8);
    if (comptime cfg.runtime_q8_toggle) {
        comptime std.debug.assert(cfg.write_f32 and cfg.write_q8);
    }

    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src = x + @as(usize, row) * d;

    var sq_sum: f32 = 0.0;
    var i: u32 = tid;
    while (i < d) : (i += 256) {
        const v = src[i];
        sq_sum = @mulAdd(f32, v, v, sq_sum);
    }
    sq_sum = warpSum(sq_sum);
    if (lane == 0) smem_red[warp] = sq_sum;
    barSync();
    var tot: f32 = if (tid < 8) smem_red[tid] else 0.0;
    if (warp == 0) {
        tot = warpSum(tot);
        if (lane == 0) smem_red[0] = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(d)) + eps);
    }
    barSync();
    const rstd: f32 = smem_red[0];

    if (comptime cfg.runtime_q8_toggle) {
        const dst = out_f32.? + @as(usize, row) * d;
        if (also_q8 == 0) {
            i = tid;
            while (i < d) : (i += 256) {
                dst[i] = src[i] * rstd * weight[i];
            }
        } else {
            const n_blocks: u32 = d >> 5;
            const dst_q = out_q8.? + @as(usize, row) * d;
            const dst_s = out_sc.? + @as(usize, row) * n_blocks;
            var b: u32 = warp;
            while (b < n_blocks) : (b += 8) {
                const idx: u32 = b * 32 + lane;
                const y = src[idx] * rstd * weight[idx];
                dst[idx] = y;
                elem_ops.warpQuantQ8Bytes(y, dst_q, dst_s, b, lane);
            }
        }
    } else if (comptime cfg.write_q8) {
        const n_blocks: u32 = d >> 5;
        const dst_q = out_q8.? + @as(usize, row) * d;
        const dst_s = out_sc.? + @as(usize, row) * n_blocks;
        var b: u32 = warp;
        while (b < n_blocks) : (b += 8) {
            const idx: u32 = b * 32 + lane;
            const y = src[idx] * rstd * weight[idx];
            if (comptime cfg.write_f32) {
                const dst = out_f32.? + @as(usize, row) * d;
                dst[idx] = y;
            }
            elem_ops.warpQuantQ8Bytes(y, dst_q, dst_s, b, lane);
        }
    } else {
        const dst = out_f32.? + @as(usize, row) * d;
        i = tid;
        while (i < d) : (i += 256) {
            dst[i] = src[i] * rstd * weight[i];
        }
    }
}

/// 256-thread (8-warp) BF16-rounded RMSNorm epilogue over pre-staged `smem_buf[0..dim]`,
/// emitting optional `out_f32` and 4-lane shuffle-packed `u32` `Q8_0` (`out_q8`, `out_sc`).
pub inline fn rmsNormSmemBf16Q8Packed(
    comptime dim: u32,
    comptime write_f32: bool,
    sq_sum: f32,
    smem_buf: [*]addrspace(.shared) const f32,
    smem_red: [*]addrspace(.shared) f32,
    norm_w: [*]const f32,
    out_f32: ?[*]f32,
    out_q8: [*]u32,
    out_sc: [*]f32,
    eps: f32,
    tid: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    comptime std.debug.assert(dim % 32 == 0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;

    const w_sq = warpSum(sq_sum);
    if (lane == 0) smem_red[warp] = w_sq;
    barSync();

    if (warp == 0) {
        const v: f32 = if (lane < 8) smem_red[lane] else 0.0;
        const tot = warpSum(v);
        if (lane == 0) smem_red[0] = fastRsqrt(tot * (1.0 / @as(f32, @floatFromInt(dim))) + eps);
    }
    barSync();

    const rstd = smem_red[0];
    const n_blocks: u32 = dim >> 5;
    var blk: u32 = warp;
    while (blk < n_blocks) : (blk += 8) {
        const elem = blk * 32 + lane;
        const val = bf16ToF32(f32ToBf16(smem_buf[elem] * rstd)) * norm_w[elem];
        if (comptime write_f32) {
            out_f32.?[elem] = val;
        }
        elem_ops.warpQuantQ8Packed(val, out_q8, out_sc, blk, lane);
    }
}

/// 128-thread per-head QK-RMSNorm + packed split-half 1D RoPE (`head_dim = 128`).
/// Grid: `(n_tok, num_heads_q + num_heads_kv, 1)`, Block: `(128, 1, 1)`.
pub inline fn qkNormRopeSplitHalf128(
    smem_head: [*]addrspace(.shared) f32,
    smem_red: [*]addrspace(.shared) f32,
    q: [*]f32,
    k: [*]f32,
    q_norm: [*]const f32,
    k_norm: [*]const f32,
    pos_ids: [*]const u32,
    inv_freq: [*]const f32,
    num_heads_q: u32,
    num_heads_kv: u32,
    eps: f32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    @setFloatMode(.optimized);
    const tok: u32 = @workGroupId(0);
    const h_all: u32 = @workGroupId(1);
    const d: u32 = @workItemId(0); // 0..127
    const warp: u32 = d >> 5;
    const lane: u32 = d & 31;

    const is_q = h_all < num_heads_q;
    const h: u32 = if (is_q) h_all else (h_all - num_heads_q);
    const n_heads: u32 = if (is_q) num_heads_q else num_heads_kv;
    const base = (if (is_q) q else k) + (@as(usize, tok) * n_heads + h) * 128;
    const nw = if (is_q) q_norm else k_norm;

    const v = base[d];
    const sq = warpSum(v * v);
    if (lane == 0) smem_red[warp] = sq;
    barSync();
    var tot: f32 = if (d < 4) smem_red[d] else 0.0;
    if (warp == 0) {
        tot = warpSum(tot);
        if (lane == 0) smem_red[0] = 1.0 / @sqrt(tot * (1.0 / 128.0) + eps);
    }
    barSync();
    const rstd = smem_red[0];

    smem_head[d] = v * rstd * nw[d];
    barSync();

    if (d < 64) {
        const pos_f: f32 = @floatFromInt(pos_ids[tok]);
        const angle: f32 = pos_f * inv_freq[d];
        const c = fastCos(angle);
        const s = fastSin(angle);
        const x0 = smem_head[d];
        const x1 = smem_head[d + 64];
        base[d] = x0 * c - x1 * s;
        base[d + 64] = x1 * c + x0 * s;
    }
}

/// Host reference twin computing RMSNorm reciprocal standard deviation `1 / sqrt(mean(x^2) + eps)`.
pub fn rmsNormRstd(x: []const f32, eps: f32) f32 {
    var sq_sum: f32 = 0.0;
    for (x) |v| sq_sum += v * v;
    return 1.0 / @sqrt(sq_sum / @as(f32, @floatFromInt(x.len)) + eps);
}

/// Host reference twin for weighted RMSNorm (`out[i] = x[i] * rstd * weight[i]`).
pub fn rmsNormCpu(x: []const f32, weight: []const f32, out: []f32, eps: f32) void {
    std.debug.assert(x.len == weight.len and x.len == out.len);
    const rstd = rmsNormRstd(x, eps);
    for (x, weight, out) |v, w, *o| o.* = v * rstd * w;
}

/// Host reference twin for 128-dim per-head RMSNorm + split-half 1D RoPE.
pub fn qkNormRopeSplitHalf128Cpu(
    head: *[128]f32,
    norm_w: *const [128]f32,
    pos: u32,
    inv_freq: *const [64]f32,
    eps: f32,
) void {
    var normed: [128]f32 = undefined;
    rmsNormCpu(head, norm_w, &normed, eps);
    const pos_f: f32 = @floatFromInt(pos);
    for (0..64) |d| {
        const angle = pos_f * inv_freq[d];
        const c = fastCos(angle);
        const s = fastSin(angle);
        const x0 = normed[d];
        const x1 = normed[d + 64];
        head[d] = x0 * c - x1 * s;
        head[d + 64] = x1 * c + x0 * s;
    }
}

test "rmsNormCpu matches exact normalization and epsilon stability" {
    const x = [_]f32{ 3.0, -3.0, 3.0, -3.0 };
    const w = [_]f32{ 1.0, 2.0, 0.5, -1.0 };
    var out: [4]f32 = undefined;
    rmsNormCpu(&x, &w, &out, 1e-6);
    const expected_rstd = 1.0 / @sqrt(@as(f32, 9.0) + 1e-6);
    try std.testing.expectApproxEqAbs(3.0 * expected_rstd * 1.0, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(-3.0 * expected_rstd * 2.0, out[1], 1e-6);
    try std.testing.expectApproxEqAbs(3.0 * expected_rstd * 0.5, out[2], 1e-6);
    try std.testing.expectApproxEqAbs(-3.0 * expected_rstd * -1.0, out[3], 1e-6);

    const zeros = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    rmsNormCpu(&zeros, &w, &out, 1e-5);
    for (out) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "qkNormRopeSplitHalf128Cpu preserves head norm and rotates split halves" {
    var head0: [128]f32 = undefined;
    var norm_w: [128]f32 = undefined;
    var inv_freq: [64]f32 = undefined;
    for (0..128) |i| {
        head0[i] = @as(f32, @floatFromInt(i % 17)) - 8.0;
        norm_w[i] = 1.0;
    }
    for (0..64) |d| {
        inv_freq[d] = std.math.pi * 0.5; // pos = 1 rotates every pair by +90 deg
    }

    var h_pos0 = head0;
    qkNormRopeSplitHalf128Cpu(&h_pos0, &norm_w, 0, &inv_freq, 1e-6);

    var h_pos1 = head0;
    qkNormRopeSplitHalf128Cpu(&h_pos1, &norm_w, 1, &inv_freq, 1e-6);

    // At pos=0, cos=1, sin=0 -> pure RMSNorm; at pos=1, (x0, x1) -> (-x1, x0).
    var norm0_sq: f32 = 0.0;
    var norm1_sq: f32 = 0.0;
    for (0..64) |d| {
        try std.testing.expectApproxEqAbs(-h_pos0[d + 64], h_pos1[d], 1e-5);
        try std.testing.expectApproxEqAbs(h_pos0[d], h_pos1[d + 64], 1e-5);
        norm0_sq += h_pos0[d] * h_pos0[d] + h_pos0[d + 64] * h_pos0[d + 64];
        norm1_sq += h_pos1[d] * h_pos1[d] + h_pos1[d + 64] * h_pos1[d + 64];
    }
    try std.testing.expectApproxEqAbs(norm0_sq, norm1_sq, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 128.0), norm0_sq, 1e-2);
}
