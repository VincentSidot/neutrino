//! Persistent multi-threaded AVX2 CPU worker pool for NemoChonk cold MXFP4 experts (`#116`).
//!
//! Runs the cold subset of a Shortcut Latent MoE layer (`768 -> 4096 clamped_relu2 -> 768`)
//! directly on raw `mmap`'d safetensors pointers (`w1.weight`, `w1.weight_scale`,
//! `w2.weight`, `w2.weight_scale`) — zero pinned RAM, zero repacking, zero heap
//! allocations in the hot loop.
//!
//! Because Mistral Large 5 uses `shortcut_moe_pos1 = true`, the caller dispatches
//! this pool BEFORE GPU attention runs, overlapping CPU cold MXFP4 execution with
//! GPU GDP/Sparse-MQA + Shared Expert + GPU Hot MXFP4 experts!

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const cpu_g8i8 = @import("cpu_g8i8.zig");

const Allocator = std.mem.Allocator;

const has_avx2 = builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

/// Latent MoE bottleneck dimension (`expert_latent_dim`).
pub const latent_dim: usize = 768;
/// Routed expert intermediate dimension (`expert_hidden_dim`).
pub const hidden_dim: usize = 4096;
/// Padded row stride (`+64 B`) for prefill `h1_q` to eliminate 4 KiB L1d cache-set
/// aliasing on Intel Coffee Lake (`32 KiB` 8-way L1d = `4096 B` per way).
const hidden_stride: usize = hidden_dim + 64;
/// Number of 32-element MXFP4 blocks per latent vector.
pub const latent_blocks: usize = latent_dim / 32; // 24
/// Number of 32-element MXFP4 blocks per intermediate vector.
pub const hidden_blocks: usize = hidden_dim / 32; // 128
/// Maximum active routed experts per token (`top_k`).
pub const max_cold_experts: usize = 10;
/// Maximum verify window width (`1` base + up to `7` speculative drafts, `W=1..8`).
pub const max_batch_tokens: usize = 8;
/// Maximum unique cold experts across a `W <= 8` batch (`8 * 10`).
pub const max_batch_cold: usize = max_batch_tokens * max_cold_experts;
/// Maximum CPU worker threads supported by the pool.
pub const max_workers: usize = 16;

/// Exact signed E2M1 table (`2 * E2M1`, range `-12..+12`) used directly by `w2`
/// (`h1 >= 0` is unsigned `u8` in `0..127`, so `vpmaddubsw w_i8, h1_u8` is 2-op exact!).
const mxfp4_i8_lut_32: @Vector(32, i8) = .{
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};
/// Shifted unsigned E2M1 table (`2 * E2M1 + 12`, range `0..24`) for `w1` (`x` signed `i8`),
/// paired with exact per-lane `i32` bias subtraction (`vpmaddubsw + vpmaddwd + vpsubd`).
const mxfp4_u8_lut_32: @Vector(32, u8) = .{
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};
const ones_i16_16: @Vector(16, i16) = @splat(1);

/// One cold MXFP4 expert job pointing directly into `mmap`'d safetensors bytes.
pub const ColdJob = struct {
    w1_q: [*]const u8, // [4096, 384]
    w1_s: [*]const u8, // [4096, 24]
    w2_q: [*]const u8, // [768, 2048]
    w2_s: [*]const u8, // [768, 128]
    weight: f32,
};

/// Deduplicated cold MXFP4 expert job shared by `n_tok` (`1..4`) tokens in a
/// speculative verify batch so each expert's weights are read ONCE from DDR4.
pub const ColdBatchJob = struct {
    w1_q: [*]const u8,
    w1_s: [*]const u8,
    w2_q: [*]const u8,
    w2_s: [*]const u8,
    n_tok: u8 = 0,
    tokens: [max_batch_tokens]u8 = @splat(0),
    weights: [max_batch_tokens]f32 = @splat(0.0),
    /// Base slot index into `h1_q_batch` (`n_tok` contiguous slots starting here).
    h1_base: u8 = 0,
};

/// Deduplicated cold MXFP4 expert job for arbitrary-batch prefill (`CSR` indexed).
pub const ColdPrefillJob = struct {
    w1_q: [*]const u8,
    w1_s: [*]const u8,
    w2_q: [*]const u8,
    w2_s: [*]const u8,
    /// Start index into `flat_toks` / `flat_weights`.
    offset: u32,
    /// Number of tokens in the chunk routed to this expert (`>= 1`).
    count: u32,
};

inline fn lookup32I8(lut: @Vector(32, i8), idx: @Vector(32, u8)) @Vector(32, i8) {
    if (comptime has_avx2) {
        return asm ("vpshufb %[idx], %[lut], %[out]"
            : [out] "=x" (-> @Vector(32, i8)),
            : [lut] "x" (lut),
              [idx] "x" (idx),
        );
    }
    const la: [32]i8 = lut;
    const ia: [32]u8 = idx;
    var out: [32]i8 = undefined;
    inline for (0..32) |i| out[i] = la[ia[i] & 0x0f];
    return out;
}

inline fn lookup32U8(lut: @Vector(32, u8), idx: @Vector(32, u8)) @Vector(32, u8) {
    if (comptime has_avx2) {
        return asm ("vpshufb %[idx], %[lut], %[out]"
            : [out] "=x" (-> @Vector(32, u8)),
            : [lut] "x" (lut),
              [idx] "x" (idx),
        );
    }
    const la: [32]u8 = lut;
    const ia: [32]u8 = idx;
    var out: [32]u8 = undefined;
    inline for (0..32) |i| out[i] = la[ia[i] & 0x0f];
    return out;
}

inline fn unpackNibs(qs_ptr: [*]const u8) @Vector(32, u8) {
    const raw: @Vector(16, u8) = qs_ptr[0..16].*;
    const mask: @Vector(16, u8) = @splat(0x0f);
    const lo = raw & mask;
    // Use 16-bit shift (`vpsrlw $4`) + mask since AVX2 has no 8-bit byte shift.
    const raw16: @Vector(8, u16) = @bitCast(raw);
    const shifted: @Vector(16, u8) = @bitCast(raw16 >> @as(@Vector(8, u4), @splat(4)));
    const hi = shifted & mask;
    return std.simd.join(lo, hi);
}

/// 2-instruction exact AVX2 dot (`vpmaddubsw + vpmaddwd`) between unsigned `u8`
/// (`src1`, e.g. non-negative `h1` in `0..127` or shifted `w` in `0..24`) and
/// signed `i8` (`src2`, e.g. signed `w` in `-12..+12` or signed `x` in `-127..127`).
inline fn dotU8I8Vec32(u_vec: @Vector(32, u8), s_vec: @Vector(32, i8)) @Vector(8, i32) {
    if (comptime has_avx2) {
        var t0: @Vector(16, i16) = undefined;
        var p32: @Vector(8, i32) = undefined;
        asm (
            \\vpmaddubsw %[s], %[u], %[t0]
            \\vpmaddwd %[ones], %[t0], %[out]
            : [out] "=&x" (p32),
              [t0] "=&x" (t0),
            : [u] "x" (u_vec),
              [s] "x" (s_vec),
              [ones] "x" (ones_i16_16),
        );
        return p32;
    }
    const ua: [32]u8 = u_vec;
    const sa: [32]i8 = s_vec;
    var out: [8]i32 = undefined;
    inline for (0..8) |g| {
        var acc: i32 = 0;
        inline for (0..4) |k| acc += @as(i32, ua[g * 4 + k]) * @as(i32, sa[g * 4 + k]);
        out[g] = acc;
    }
    return out;
}

/// Quantizes signed `x` into per-32 `i8` blocks pre-reordered `[even_0..15, odd_0..15]`,
/// plus exact per-lane `i32` bias `out_bias[b][g] = 12 * sum(x_eo[4g..4g+4])` for 0-loss `w1`.
pub fn quantizeEvenOdd(x: []const f32, out_q: []i8, out_sc: []f32, out_bias: [][8]i32) void {
    const n_blocks = out_sc.len;
    for (0..n_blocks) |b| {
        const src = x[b * 32 ..][0..32];
        var amax: f32 = 0.0;
        inline for (0..32) |j| {
            const av = @abs(src[j]);
            if (av > amax) amax = av;
        }
        const sc: f32 = amax * (1.0 / 127.0);
        const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
        out_sc[b] = sc;
        const dst = out_q[b * 32 ..][0..32];
        inline for (0..16) |j| {
            const qe: i32 = @intFromFloat(std.math.clamp(@round(src[2 * j] * inv), -127.0, 127.0));
            const qo: i32 = @intFromFloat(std.math.clamp(@round(src[2 * j + 1] * inv), -127.0, 127.0));
            dst[j] = @intCast(qe);
            dst[16 + j] = @intCast(qo);
        }
        inline for (0..8) |g| {
            const s4: i32 = @as(i32, dst[g * 4]) + @as(i32, dst[g * 4 + 1]) +
                @as(i32, dst[g * 4 + 2]) + @as(i32, dst[g * 4 + 3]);
            out_bias[b][g] = 12 * s4;
        }
    }
}

/// Quantizes non-negative `h1 >= 0` (`clamped_relu2` output) into per-32 `u8` (`0..127`)
/// pre-reordered `[even_0..15, odd_0..15]` for 2-instruction zero-bias AVX2 `w2`!
fn quantizeEvenOddNonNeg(x: []const f32, out_q: []u8, out_sc: []f32) void {
    const n_blocks = out_sc.len;
    for (0..n_blocks) |b| {
        const src = x[b * 32 ..][0..32];
        var amax: f32 = 0.0;
        inline for (0..32) |j| {
            if (src[j] > amax) amax = src[j];
        }
        const sc: f32 = amax * (1.0 / 127.0);
        const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
        out_sc[b] = sc;
        const dst = out_q[b * 32 ..][0..32];
        inline for (0..16) |j| {
            const qe: u32 = @intFromFloat(std.math.clamp(@round(src[2 * j] * inv), 0.0, 127.0));
            const qo: u32 = @intFromFloat(std.math.clamp(@round(src[2 * j + 1] * inv), 0.0, 127.0));
            dst[j] = @intCast(qe);
            dst[16 + j] = @intCast(qo);
        }
    }
}

/// Vectorized prefill quantizer for non-negative `h1 >= 0` into per-32 `u8` (`0..127`).
fn quantizeEvenOddNonNegPrefill(x: []const f32, out_q: []u8, out_sc: []f32) void {
    @setFloatMode(.optimized);
    const n_blocks = out_sc.len;
    const v_zero: @Vector(8, f32) = @splat(0.0);
    const v_127: @Vector(8, f32) = @splat(127.0);
    const v_half: @Vector(8, f32) = @splat(0.5);
    for (0..n_blocks) |b| {
        const src = x[b * 32 ..][0..32];
        const v0: @Vector(8, f32) = src[0..8].*;
        const v1: @Vector(8, f32) = src[8..16].*;
        const v2: @Vector(8, f32) = src[16..24].*;
        const v3: @Vector(8, f32) = src[24..32].*;
        const vmax = @max(@max(v0, v1), @max(v2, v3));
        const amax = @max(@reduce(.Max, vmax), 0.0);
        const sc: f32 = amax * (1.0 / 127.0);
        const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
        out_sc[b] = sc;
        const v_inv: @Vector(8, f32) = @splat(inv);
        const q0: [8]u8 = @as(@Vector(8, u8), @intCast(@as(@Vector(8, u32), @intFromFloat(@min(@max(v0 * v_inv, v_zero), v_127) + v_half))));
        const q1: [8]u8 = @as(@Vector(8, u8), @intCast(@as(@Vector(8, u32), @intFromFloat(@min(@max(v1 * v_inv, v_zero), v_127) + v_half))));
        const q2: [8]u8 = @as(@Vector(8, u8), @intCast(@as(@Vector(8, u32), @intFromFloat(@min(@max(v2 * v_inv, v_zero), v_127) + v_half))));
        const q3: [8]u8 = @as(@Vector(8, u8), @intCast(@as(@Vector(8, u32), @intFromFloat(@min(@max(v3 * v_inv, v_zero), v_127) + v_half))));
        const dst = out_q[b * 32 ..][0..32];
        inline for (0..4) |j| {
            dst[j] = q0[2 * j];
            dst[16 + j] = q0[2 * j + 1];
            dst[4 + j] = q1[2 * j];
            dst[20 + j] = q1[2 * j + 1];
            dst[8 + j] = q2[2 * j];
            dst[24 + j] = q2[2 * j + 1];
            dst[12 + j] = q3[2 * j];
            dst[28 + j] = q3[2 * j + 1];
        }
    }
}

inline fn sumI8Vec32(w: @Vector(32, i8)) i32 {
    const ones_u8: @Vector(32, u8) = @splat(1);
    return @reduce(.Add, dotU8I8Vec32(ones_u8, w));
}

/// Exact 4-row-unrolled 3-op AVX2 dot for `w1` (signed `x` in `-127..127`, bit-exact `i32` bias).
fn dotRowsW1Quad(
    comptime n_blocks: usize,
    qs_base: [*]const u8,
    qs_stride: usize,
    sc_base: [*]const u8,
    sc_stride: usize,
    x_eo: [*]const i8,
    x_sc: [*]const f32,
    x_bias: [*]const [8]i32,
) [4]f32 {
    const q0 = qs_base;
    const q1 = qs_base + qs_stride;
    const q2 = qs_base + 2 * qs_stride;
    const q3 = qs_base + 3 * qs_stride;
    const s0 = sc_base;
    const s1 = sc_base + sc_stride;
    const s2 = sc_base + 2 * sc_stride;
    const s3 = sc_base + 3 * sc_stride;

    var acc0: @Vector(8, f32) = @splat(0.0);
    var acc1: @Vector(8, f32) = @splat(0.0);
    var acc2: @Vector(8, f32) = @splat(0.0);
    var acc3: @Vector(8, f32) = @splat(0.0);

    for (0..n_blocks) |b| {
        const xv: @Vector(32, i8) = (x_eo + b * 32)[0..32].*;
        const xsc = x_sc[b];
        const bv: @Vector(8, i32) = x_bias[b];
        const w0 = lookup32U8(mxfp4_u8_lut_32, unpackNibs(q0 + b * 16));
        const w1 = lookup32U8(mxfp4_u8_lut_32, unpackNibs(q1 + b * 16));
        const w2 = lookup32U8(mxfp4_u8_lut_32, unpackNibs(q2 + b * 16));
        const w3 = lookup32U8(mxfp4_u8_lut_32, unpackNibs(q3 + b * 16));
        const p0 = dotU8I8Vec32(w0, xv) - bv;
        const p1 = dotU8I8Vec32(w1, xv) - bv;
        const p2 = dotU8I8Vec32(w2, xv) - bv;
        const p3 = dotU8I8Vec32(w3, xv) - bv;
        acc0 = @mulAdd(@Vector(8, f32), @floatFromInt(p0), @splat(quant.mxfp4.scale_half_table[s0[b]] * xsc), acc0);
        acc1 = @mulAdd(@Vector(8, f32), @floatFromInt(p1), @splat(quant.mxfp4.scale_half_table[s1[b]] * xsc), acc1);
        acc2 = @mulAdd(@Vector(8, f32), @floatFromInt(p2), @splat(quant.mxfp4.scale_half_table[s2[b]] * xsc), acc2);
        acc3 = @mulAdd(@Vector(8, f32), @floatFromInt(p3), @splat(quant.mxfp4.scale_half_table[s3[b]] * xsc), acc3);
    }
    return .{ @reduce(.Add, acc0), @reduce(.Add, acc1), @reduce(.Add, acc2), @reduce(.Add, acc3) };
}

fn dotRowsW1MultiComptime(
    comptime n_blocks: usize,
    comptime nt: usize,
    qs_base: [*]const u8,
    qs_stride: usize,
    sc_base: [*]const u8,
    sc_stride: usize,
    x_eo_ptrs: [max_batch_tokens][*]const i8,
    x_sc_ptrs: [max_batch_tokens][*]const f32,
    x_bias_ptrs: [max_batch_tokens][*]const [8]i32,
    out: *[max_batch_tokens][4]f32,
) void {
    @setFloatMode(.optimized);
    inline for (0..2) |half| {
        const q0 = qs_base + (half * 2) * qs_stride;
        const q1 = qs_base + (half * 2 + 1) * qs_stride;
        const s0 = sc_base + (half * 2) * sc_stride;
        const s1 = sc_base + (half * 2 + 1) * sc_stride;
        var a0: [nt]@Vector(8, f32) = @splat(@splat(0.0));
        var a1: [nt]@Vector(8, f32) = @splat(@splat(0.0));

        for (0..n_blocks) |b| {
            const w0 = lookup32U8(mxfp4_u8_lut_32, unpackNibs(q0 + b * 16));
            const w1 = lookup32U8(mxfp4_u8_lut_32, unpackNibs(q1 + b * 16));
            const ws0 = quant.mxfp4.scale_half_table[s0[b]];
            const ws1 = quant.mxfp4.scale_half_table[s1[b]];
            inline for (0..nt) |t| {
                const xv: @Vector(32, i8) = (x_eo_ptrs[t] + b * 32)[0..32].*;
                const xsc = x_sc_ptrs[t][b];
                const bv: @Vector(8, i32) = x_bias_ptrs[t][b];
                a0[t] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(w0, xv) - bv), @splat(ws0 * xsc), a0[t]);
                a1[t] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(w1, xv) - bv), @splat(ws1 * xsc), a1[t]);
            }
        }
        inline for (0..nt) |t| {
            out[t][half * 2] = @reduce(.Add, a0[t]);
            out[t][half * 2 + 1] = @reduce(.Add, a1[t]);
        }
    }
}

/// Multi-token (`1..8`) exact `w1` dot sharing 1 DDR4 read per <=4-token chunk (<= 8 YMM accs, 0 spill!).
fn dotRowsW1Multi(
    comptime n_blocks: usize,
    qs_base: [*]const u8,
    qs_stride: usize,
    sc_base: [*]const u8,
    sc_stride: usize,
    n_tok: usize,
    x_eo_ptrs: [max_batch_tokens][*]const i8,
    x_sc_ptrs: [max_batch_tokens][*]const f32,
    x_bias_ptrs: [max_batch_tokens][*]const [8]i32,
    out: *[max_batch_tokens][4]f32,
) void {
    if (n_tok == 1) {
        out[0] = dotRowsW1Quad(n_blocks, qs_base, qs_stride, sc_base, sc_stride, x_eo_ptrs[0], x_sc_ptrs[0], x_bias_ptrs[0]);
        return;
    }
    var t0: usize = 0;
    while (t0 < n_tok) : (t0 += 4) {
        const nt = @min(@as(usize, 4), n_tok - t0);
        inline for (0..2) |half| {
            const q0 = qs_base + (half * 2) * qs_stride;
            const q1 = qs_base + (half * 2 + 1) * qs_stride;
            const s0 = sc_base + (half * 2) * sc_stride;
            const s1 = sc_base + (half * 2 + 1) * sc_stride;
            var a0: [4]@Vector(8, f32) = @splat(@splat(0.0));
            var a1: [4]@Vector(8, f32) = @splat(@splat(0.0));

            for (0..n_blocks) |b| {
                const w0 = lookup32U8(mxfp4_u8_lut_32, unpackNibs(q0 + b * 16));
                const w1 = lookup32U8(mxfp4_u8_lut_32, unpackNibs(q1 + b * 16));
                const ws0 = quant.mxfp4.scale_half_table[s0[b]];
                const ws1 = quant.mxfp4.scale_half_table[s1[b]];
                for (0..nt) |ti| {
                    const t = t0 + ti;
                    const xv: @Vector(32, i8) = (x_eo_ptrs[t] + b * 32)[0..32].*;
                    const xsc = x_sc_ptrs[t][b];
                    const bv: @Vector(8, i32) = x_bias_ptrs[t][b];
                    a0[ti] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(w0, xv) - bv), @splat(ws0 * xsc), a0[ti]);
                    a1[ti] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(w1, xv) - bv), @splat(ws1 * xsc), a1[ti]);
                }
            }
            for (0..nt) |ti| {
                const t = t0 + ti;
                out[t][half * 2] = @reduce(.Add, a0[ti]);
                out[t][half * 2 + 1] = @reduce(.Add, a1[ti]);
            }
        }
    }
}

fn dotRowsW1MultiPrefill(
    comptime n_blocks: usize,
    qs_base: [*]const u8,
    qs_stride: usize,
    sc_base: [*]const u8,
    sc_stride: usize,
    n_tok: usize,
    x_eo_ptrs: [max_batch_tokens][*]const i8,
    x_sc_ptrs: [max_batch_tokens][*]const f32,
    x_bias_ptrs: [max_batch_tokens][*]const [8]i32,
    out: *[max_batch_tokens][4]f32,
) void {
    switch (n_tok) {
        1 => out[0] = dotRowsW1Quad(n_blocks, qs_base, qs_stride, sc_base, sc_stride, x_eo_ptrs[0], x_sc_ptrs[0], x_bias_ptrs[0]),
        2 => dotRowsW1MultiComptime(n_blocks, 2, qs_base, qs_stride, sc_base, sc_stride, x_eo_ptrs, x_sc_ptrs, x_bias_ptrs, out),
        3 => dotRowsW1MultiComptime(n_blocks, 3, qs_base, qs_stride, sc_base, sc_stride, x_eo_ptrs, x_sc_ptrs, x_bias_ptrs, out),
        4 => dotRowsW1MultiComptime(n_blocks, 4, qs_base, qs_stride, sc_base, sc_stride, x_eo_ptrs, x_sc_ptrs, x_bias_ptrs, out),
        else => unreachable,
    }
}

/// Exact 4-row-unrolled 2-instruction AVX2 dot for `w2` (`h1 >= 0` unsigned `u8` × signed `w` `i8`, ZERO bias!).
fn dotRowsW2Quad(
    comptime n_blocks: usize,
    qs_base: [*]const u8,
    qs_stride: usize,
    sc_base: [*]const u8,
    sc_stride: usize,
    h_eo: [*]const u8,
    h_sc: [*]const f32,
) [4]f32 {
    const q0 = qs_base;
    const q1 = qs_base + qs_stride;
    const q2 = qs_base + 2 * qs_stride;
    const q3 = qs_base + 3 * qs_stride;
    const s0 = sc_base;
    const s1 = sc_base + sc_stride;
    const s2 = sc_base + 2 * sc_stride;
    const s3 = sc_base + 3 * sc_stride;

    var acc0: @Vector(8, f32) = @splat(0.0);
    var acc1: @Vector(8, f32) = @splat(0.0);
    var acc2: @Vector(8, f32) = @splat(0.0);
    var acc3: @Vector(8, f32) = @splat(0.0);

    for (0..n_blocks) |b| {
        const hv: @Vector(32, u8) = (h_eo + b * 32)[0..32].*;
        const hsc = h_sc[b];
        const w0 = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q0 + b * 16));
        const w1 = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q1 + b * 16));
        const w2 = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q2 + b * 16));
        const w3 = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q3 + b * 16));
        acc0 = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(hv, w0)), @splat(quant.mxfp4.scale_half_table[s0[b]] * hsc), acc0);
        acc1 = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(hv, w1)), @splat(quant.mxfp4.scale_half_table[s1[b]] * hsc), acc1);
        acc2 = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(hv, w2)), @splat(quant.mxfp4.scale_half_table[s2[b]] * hsc), acc2);
        acc3 = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(hv, w3)), @splat(quant.mxfp4.scale_half_table[s3[b]] * hsc), acc3);
    }
    return .{ @reduce(.Add, acc0), @reduce(.Add, acc1), @reduce(.Add, acc2), @reduce(.Add, acc3) };
}

fn dotRowsW2MultiComptime(
    comptime n_blocks: usize,
    comptime nt: usize,
    qs_base: [*]const u8,
    qs_stride: usize,
    sc_base: [*]const u8,
    sc_stride: usize,
    h_eo_ptrs: [max_batch_tokens][*]const u8,
    h_sc_ptrs: [max_batch_tokens][*]const f32,
    out: *[max_batch_tokens][4]f32,
) void {
    @setFloatMode(.optimized);
    inline for (0..2) |half| {
        const q0 = qs_base + (half * 2) * qs_stride;
        const q1 = qs_base + (half * 2 + 1) * qs_stride;
        const s0 = sc_base + (half * 2) * sc_stride;
        const s1 = sc_base + (half * 2 + 1) * sc_stride;
        var a0: [nt]@Vector(8, f32) = @splat(@splat(0.0));
        var a1: [nt]@Vector(8, f32) = @splat(@splat(0.0));

        for (0..n_blocks) |b| {
            const w0 = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q0 + b * 16));
            const w1 = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q1 + b * 16));
            const ws0 = quant.mxfp4.scale_half_table[s0[b]];
            const ws1 = quant.mxfp4.scale_half_table[s1[b]];
            inline for (0..nt) |t| {
                const hv: @Vector(32, u8) = (h_eo_ptrs[t] + b * 32)[0..32].*;
                const hsc = h_sc_ptrs[t][b];
                a0[t] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(hv, w0)), @splat(ws0 * hsc), a0[t]);
                a1[t] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(hv, w1)), @splat(ws1 * hsc), a1[t]);
            }
        }
        inline for (0..nt) |t| {
            out[t][half * 2] = @reduce(.Add, a0[t]);
            out[t][half * 2 + 1] = @reduce(.Add, a1[t]);
        }
    }
}

/// Multi-token (`1..8`) exact 2-op `w2` dot sharing 1 DDR4 read per <=4-token chunk (<= 8 YMM accs, 0 spill!).
fn dotRowsW2Multi(
    comptime n_blocks: usize,
    qs_base: [*]const u8,
    qs_stride: usize,
    sc_base: [*]const u8,
    sc_stride: usize,
    n_tok: usize,
    h_eo_ptrs: [max_batch_tokens][*]const u8,
    h_sc_ptrs: [max_batch_tokens][*]const f32,
    out: *[max_batch_tokens][4]f32,
) void {
    if (n_tok == 1) {
        out[0] = dotRowsW2Quad(n_blocks, qs_base, qs_stride, sc_base, sc_stride, h_eo_ptrs[0], h_sc_ptrs[0]);
        return;
    }
    var t0: usize = 0;
    while (t0 < n_tok) : (t0 += 4) {
        const nt = @min(@as(usize, 4), n_tok - t0);
        inline for (0..2) |half| {
            const q0 = qs_base + (half * 2) * qs_stride;
            const q1 = qs_base + (half * 2 + 1) * qs_stride;
            const s0 = sc_base + (half * 2) * sc_stride;
            const s1 = sc_base + (half * 2 + 1) * sc_stride;
            var a0: [4]@Vector(8, f32) = @splat(@splat(0.0));
            var a1: [4]@Vector(8, f32) = @splat(@splat(0.0));

            for (0..n_blocks) |b| {
                const w0 = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q0 + b * 16));
                const w1 = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q1 + b * 16));
                const ws0 = quant.mxfp4.scale_half_table[s0[b]];
                const ws1 = quant.mxfp4.scale_half_table[s1[b]];
                for (0..nt) |ti| {
                    const t = t0 + ti;
                    const hv: @Vector(32, u8) = (h_eo_ptrs[t] + b * 32)[0..32].*;
                    const hsc = h_sc_ptrs[t][b];
                    a0[ti] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(hv, w0)), @splat(ws0 * hsc), a0[ti]);
                    a1[ti] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(hv, w1)), @splat(ws1 * hsc), a1[ti]);
                }
            }
            for (0..nt) |ti| {
                const t = t0 + ti;
                out[t][half * 2] = @reduce(.Add, a0[ti]);
                out[t][half * 2 + 1] = @reduce(.Add, a1[ti]);
            }
        }
    }
}

fn dotRowsW2MultiPrefill(
    comptime n_blocks: usize,
    qs_base: [*]const u8,
    qs_stride: usize,
    sc_base: [*]const u8,
    sc_stride: usize,
    n_tok: usize,
    h_eo_ptrs: [max_batch_tokens][*]const u8,
    h_sc_ptrs: [max_batch_tokens][*]const f32,
    out: *[max_batch_tokens][4]f32,
) void {
    switch (n_tok) {
        1 => out[0] = dotRowsW2Quad(n_blocks, qs_base, qs_stride, sc_base, sc_stride, h_eo_ptrs[0], h_sc_ptrs[0]),
        2 => dotRowsW2MultiComptime(n_blocks, 2, qs_base, qs_stride, sc_base, sc_stride, h_eo_ptrs, h_sc_ptrs, out),
        3 => dotRowsW2MultiComptime(n_blocks, 3, qs_base, qs_stride, sc_base, sc_stride, h_eo_ptrs, h_sc_ptrs, out),
        4 => dotRowsW2MultiComptime(n_blocks, 4, qs_base, qs_stride, sc_base, sc_stride, h_eo_ptrs, h_sc_ptrs, out),
        else => unreachable,
    }
}

/// Comptime-`nt` (`1..4`) zero-spill, zero-bias AVX2 prefill `w1` kernel over `2` unpacked
/// signed `i8` weight rows and shifted unsigned `x_u8 = x_q + 128` (`<= 8` YMM accs, 0 spills!).
fn w1PairTile(
    comptime nt: usize,
    w0_dec: *const [latent_blocks]@Vector(32, i8),
    w1_dec: *const [latent_blocks]@Vector(32, i8),
    ws0: *const [latent_blocks]f32,
    ws1: *const [latent_blocks]f32,
    wb0: *const [latent_blocks]f32,
    wb1: *const [latent_blocks]f32,
    toks: []const u16,
    x_q: [*]const [latent_dim]u8,
    x_sc: [*]const [latent_blocks]f32,
    pair: usize,
    h_blk_f32: [][32]f32,
) void {
    @setFloatMode(.optimized);
    var a0: [nt]@Vector(8, f32) = @splat(@splat(0.0));
    var a1: [nt]@Vector(8, f32) = @splat(@splat(0.0));
    var xq_p: [nt][*]const u8 = undefined;
    var xs_p: [nt][*]const f32 = undefined;
    inline for (0..nt) |i| {
        const tidx: usize = toks[i];
        xq_p[i] = &x_q[tidx];
        xs_p[i] = &x_sc[tidx];
    }

    for (0..latent_blocks) |b| {
        const w0v = w0_dec[b];
        const w1v = w1_dec[b];
        const sw0 = ws0[b];
        const sw1 = ws1[b];
        inline for (0..nt) |i| {
            const xu: @Vector(32, u8) = (xq_p[i] + b * 32)[0..32].*;
            const xsc = xs_p[i][b];
            a0[i] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(xu, w0v)), @splat(sw0 * xsc), a0[i]);
            a1[i] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(xu, w1v)), @splat(sw1 * xsc), a1[i]);
        }
    }

    // Subtract exact scalar bias `128 * sum(w_b) * ws_b * x_sc_b` in 3 AVX2 FMAs (0 inner-loop bias cost!)
    const cb0_0: @Vector(8, f32) = wb0[0..8].*;
    const cb0_1: @Vector(8, f32) = wb0[8..16].*;
    const cb0_2: @Vector(8, f32) = wb0[16..24].*;
    const cb1_0: @Vector(8, f32) = wb1[0..8].*;
    const cb1_1: @Vector(8, f32) = wb1[8..16].*;
    const cb1_2: @Vector(8, f32) = wb1[16..24].*;
    inline for (0..nt) |i| {
        const s0: @Vector(8, f32) = xs_p[i][0..8].*;
        const s1: @Vector(8, f32) = xs_p[i][8..16].*;
        const s2: @Vector(8, f32) = xs_p[i][16..24].*;
        const b0 = @reduce(.Add, @mulAdd(@Vector(8, f32), cb0_2, s2, @mulAdd(@Vector(8, f32), cb0_1, s1, cb0_0 * s0)));
        const b1 = @reduce(.Add, @mulAdd(@Vector(8, f32), cb1_2, s2, @mulAdd(@Vector(8, f32), cb1_1, s1, cb1_0 * s0)));
        h_blk_f32[i][pair * 2] = clampedRelu2Prefill(@reduce(.Add, a0[i]) - b0);
        h_blk_f32[i][pair * 2 + 1] = clampedRelu2Prefill(@reduce(.Add, a1[i]) - b1);
    }
}

/// Unpacks 2 rows of `w1` MXFP4 weights ONCE into stack L1d (`1.5 KiB`) and
/// multiplies against `cnt` tokens in zero-spill, zero-bias comptime-unrolled 4-token tiles!
fn runW1BlkMany(
    qs_base: [*]const u8,
    sc_base: [*]const u8,
    blk: usize,
    toks: []const u16,
    x_q: [*]const [latent_dim]u8,
    x_sc: [*]const [latent_blocks]f32,
    h_blk_f32: [][32]f32,
    h1_q_dst: [][hidden_stride]u8,
    h1_sc_dst: [][hidden_blocks]f32,
) void {
    @setFloatMode(.optimized);
    const cnt = toks.len;
    const row0 = blk * 32;
    var w0_dec: [latent_blocks]@Vector(32, i8) = undefined;
    var w1_dec: [latent_blocks]@Vector(32, i8) = undefined;
    var ws0: [latent_blocks]f32 = undefined;
    var ws1: [latent_blocks]f32 = undefined;
    var wb0: [latent_blocks]f32 = undefined;
    var wb1: [latent_blocks]f32 = undefined;

    for (0..16) |pair| {
        const r = row0 + pair * 2;
        const q0 = qs_base + r * 384;
        const q1 = q0 + 384;
        const s0 = sc_base + r * 24;
        const s1 = s0 + 24;
        for (0..latent_blocks) |b| {
            const w0v = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q0 + b * 16));
            const w1v = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q1 + b * 16));
            const sw0 = quant.mxfp4.scale_half_table[s0[b]];
            const sw1 = quant.mxfp4.scale_half_table[s1[b]];
            w0_dec[b] = w0v;
            w1_dec[b] = w1v;
            ws0[b] = sw0;
            ws1[b] = sw1;
            wb0[b] = @as(f32, @floatFromInt(sumI8Vec32(w0v))) * (128.0 * sw0);
            wb1[b] = @as(f32, @floatFromInt(sumI8Vec32(w1v))) * (128.0 * sw1);
        }

        var t0: usize = 0;
        while (t0 + 3 <= cnt) : (t0 += 3) {
            w1PairTile(3, &w0_dec, &w1_dec, &ws0, &ws1, &wb0, &wb1, toks[t0 .. t0 + 3], x_q, x_sc, pair, h_blk_f32[t0 .. t0 + 3]);
        }
        const rem = cnt - t0;
        switch (rem) {
            0 => {},
            1 => w1PairTile(1, &w0_dec, &w1_dec, &ws0, &ws1, &wb0, &wb1, toks[t0 .. t0 + 1], x_q, x_sc, pair, h_blk_f32[t0 .. t0 + 1]),
            2 => w1PairTile(2, &w0_dec, &w1_dec, &ws0, &ws1, &wb0, &wb1, toks[t0 .. t0 + 2], x_q, x_sc, pair, h_blk_f32[t0 .. t0 + 2]),
            else => unreachable,
        }
    }

    for (0..cnt) |ti| {
        quantizeEvenOddNonNegPrefill(&h_blk_f32[ti], h1_q_dst[ti][row0..][0..32], h1_sc_dst[ti][blk..][0..1]);
    }
}

/// Runs `w1` for one 32-row block `blk` over `toks` (`1..4` fast path or `> 4` unpacked path).
fn runW1Blk(
    job: ColdPrefillJob,
    blk: usize,
    toks: []const u16,
    x_q: [*]const [latent_dim]i8,
    x_u8: [*]const [latent_dim]u8,
    x_sc: [*]const [latent_blocks]f32,
    x_bias: [*]const [latent_blocks][8]i32,
    h_blk_f32: [][32]f32,
    h1_q_dst: [][hidden_stride]u8,
    h1_sc_dst: [][hidden_blocks]f32,
) void {
    const cnt = toks.len;
    if (cnt > 4) {
        runW1BlkMany(job.w1_q, job.w1_s, blk, toks, x_u8, x_sc, h_blk_f32, h1_q_dst, h1_sc_dst);
        return;
    }
    const row0 = blk * 32;
    var x_eo_ptrs: [max_batch_tokens][*]const i8 = @splat(&x_q[0]);
    var x_sc_ptrs: [max_batch_tokens][*]const f32 = @splat(&x_sc[0]);
    var x_bias_ptrs: [max_batch_tokens][*]const [8]i32 = @splat(&x_bias[0]);
    for (0..cnt) |ti| {
        const tok = toks[ti];
        x_eo_ptrs[ti] = &x_q[tok];
        x_sc_ptrs[ti] = &x_sc[tok];
        x_bias_ptrs[ti] = &x_bias[tok];
    }
    var h_buf: [max_batch_tokens][32]f32 = undefined;
    inline for (0..8) |g| {
        const r = row0 + g * 4;
        var d4: [max_batch_tokens][4]f32 = undefined;
        dotRowsW1MultiPrefill(latent_blocks, job.w1_q + r * 384, 384, job.w1_s + r * 24, 24, cnt, x_eo_ptrs, x_sc_ptrs, x_bias_ptrs, &d4);
        for (0..cnt) |ti| {
            inline for (0..4) |k| h_buf[ti][g * 4 + k] = clampedRelu2Prefill(d4[ti][k]);
        }
    }
    for (0..cnt) |ti| {
        quantizeEvenOddNonNegPrefill(&h_buf[ti], h1_q_dst[ti][row0..][0..32], h1_sc_dst[ti][blk..][0..1]);
    }
}

/// Comptime-`nt` (`1..4`) zero-spill, branchless AVX2 `w2` kernel over `2` unpacked weight rows.
/// Keeps all `2 * nt <= 8` YMM accumulators + `w0, w1, ones_16` strictly in registers (`0` stack spills!).
fn w2PairTile(
    comptime nt: usize,
    w0_dec: *const [hidden_blocks]@Vector(32, i8),
    w1_dec: *const [hidden_blocks]@Vector(32, i8),
    ws0: *const [hidden_blocks]f32,
    ws1: *const [hidden_blocks]f32,
    h1_q_src: []const [hidden_stride]u8,
    h1_sc_src: []const [hidden_blocks]f32,
    toks: []const u16,
    wts: []const f32,
    row: usize,
    out_acc: [][latent_dim]f32,
) void {
    @setFloatMode(.optimized);
    var a0: [nt]@Vector(8, f32) = @splat(@splat(0.0));
    var a1: [nt]@Vector(8, f32) = @splat(@splat(0.0));
    var hq_p: [nt][*]const u8 = undefined;
    var hs_p: [nt][*]const f32 = undefined;
    inline for (0..nt) |i| {
        hq_p[i] = &h1_q_src[i];
        hs_p[i] = &h1_sc_src[i];
    }

    for (0..hidden_blocks) |b| {
        const w0v = w0_dec[b];
        const w1v = w1_dec[b];
        const sw0 = ws0[b];
        const sw1 = ws1[b];
        inline for (0..nt) |i| {
            const hv: @Vector(32, u8) = (hq_p[i] + b * 32)[0..32].*;
            const hsc = hs_p[i][b];
            a0[i] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(hv, w0v)), @splat(sw0 * hsc), a0[i]);
            a1[i] = @mulAdd(@Vector(8, f32), @floatFromInt(dotU8I8Vec32(hv, w1v)), @splat(sw1 * hsc), a1[i]);
        }
    }
    inline for (0..nt) |i| {
        const tok = toks[i];
        const wt = wts[i];
        out_acc[tok][row] = @mulAdd(f32, @reduce(.Add, a0[i]), wt, out_acc[tok][row]);
        out_acc[tok][row + 1] = @mulAdd(f32, @reduce(.Add, a1[i]), wt, out_acc[tok][row + 1]);
    }
}

/// Runs `w2` rows `[r_start .. r_end)` (`4`-aligned) for one cold expert over `toks`/`wts`,
/// unpacking each 2-row pair ONCE into L1d (`8 KiB`) when `cnt > 4` with zero-spill AVX2 tiles!
fn runW2Rows(
    job: ColdPrefillJob,
    r_start: usize,
    r_end: usize,
    toks: []const u16,
    wts: []const f32,
    h1_q_src: []const [hidden_stride]u8,
    h1_sc_src: []const [hidden_blocks]f32,
    out_acc: [][latent_dim]f32,
) void {
    const cnt = toks.len;
    if (cnt <= 4) {
        var h_eo_ptrs: [max_batch_tokens][*]const u8 = @splat(&h1_q_src[0]);
        var h_sc_ptrs: [max_batch_tokens][*]const f32 = @splat(&h1_sc_src[0]);
        for (0..cnt) |ti| {
            h_eo_ptrs[ti] = &h1_q_src[ti];
            h_sc_ptrs[ti] = &h1_sc_src[ti];
        }
        var row = r_start;
        while (row + 4 <= r_end) : (row += 4) {
            var d4: [max_batch_tokens][4]f32 = undefined;
            dotRowsW2MultiPrefill(hidden_blocks, job.w2_q + row * 2048, 2048, job.w2_s + row * 128, 128, cnt, h_eo_ptrs, h_sc_ptrs, &d4);
            for (0..cnt) |ti| {
                const tok = toks[ti];
                const wt = wts[ti];
                inline for (0..4) |k| {
                    out_acc[tok][row + k] = @mulAdd(f32, d4[ti][k], wt, out_acc[tok][row + k]);
                }
            }
        }
        return;
    }

    // `cnt > 4`: unpack each 2-row pair of `w2` ONCE into stack L1d (`8 KiB`) and stream all tokens!
    var w0_dec: [hidden_blocks]@Vector(32, i8) = undefined;
    var w1_dec: [hidden_blocks]@Vector(32, i8) = undefined;
    var ws0: [hidden_blocks]f32 = undefined;
    var ws1: [hidden_blocks]f32 = undefined;

    var row = r_start;
    while (row + 2 <= r_end) : (row += 2) {
        const q0 = job.w2_q + row * 2048;
        const q1 = q0 + 2048;
        const s0 = job.w2_s + row * 128;
        const s1 = s0 + 128;
        for (0..hidden_blocks) |b| {
            w0_dec[b] = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q0 + b * 16));
            w1_dec[b] = lookup32I8(mxfp4_i8_lut_32, unpackNibs(q1 + b * 16));
            ws0[b] = quant.mxfp4.scale_half_table[s0[b]];
            ws1[b] = quant.mxfp4.scale_half_table[s1[b]];
        }

        var t0: usize = 0;
        while (t0 + 3 <= cnt) : (t0 += 3) {
            w2PairTile(3, &w0_dec, &w1_dec, &ws0, &ws1, h1_q_src[t0 .. t0 + 3], h1_sc_src[t0 .. t0 + 3], toks[t0 .. t0 + 3], wts[t0 .. t0 + 3], row, out_acc);
        }
        const rem = cnt - t0;
        switch (rem) {
            0 => {},
            1 => w2PairTile(1, &w0_dec, &w1_dec, &ws0, &ws1, h1_q_src[t0 .. t0 + 1], h1_sc_src[t0 .. t0 + 1], toks[t0 .. t0 + 1], wts[t0 .. t0 + 1], row, out_acc),
            2 => w2PairTile(2, &w0_dec, &w1_dec, &ws0, &ws1, h1_q_src[t0 .. t0 + 2], h1_sc_src[t0 .. t0 + 2], toks[t0 .. t0 + 2], wts[t0 .. t0 + 2], row, out_acc),
            else => unreachable,
        }
    }
}

const PrefillScratch = struct {
    max_toks: usize,
    n_workers: usize,
    x_q: [][latent_dim]i8,
    x_u8: [][latent_dim]u8,
    x_sc: [][latent_blocks]f32,
    x_bias: [][latent_blocks][8]i32,
    out_acc: [][latent_dim]f32,
    /// Per-worker flat buffers (`[n_workers * max_toks]`).
    w_out_acc: [][latent_dim]f32,
    w_h1_q: [][hidden_stride]u8,
    w_h1_sc: [][hidden_blocks]f32,
    w_h_blk: [][32]f32,

    fn init(gpa: Allocator, max_toks: usize, n_workers: usize) Allocator.Error!*PrefillScratch {
        const self = try gpa.create(PrefillScratch);
        errdefer gpa.destroy(self);

        const x_q = try gpa.alloc([latent_dim]i8, max_toks);
        errdefer gpa.free(x_q);
        const x_u8 = try gpa.alloc([latent_dim]u8, max_toks);
        errdefer gpa.free(x_u8);
        const x_sc = try gpa.alloc([latent_blocks]f32, max_toks);
        errdefer gpa.free(x_sc);
        const x_bias = try gpa.alloc([latent_blocks][8]i32, max_toks);
        errdefer gpa.free(x_bias);
        const out_acc = try gpa.alloc([latent_dim]f32, max_toks);
        errdefer gpa.free(out_acc);
        const total_w = n_workers * max_toks;
        const w_out_acc = try gpa.alloc([latent_dim]f32, total_w);
        errdefer gpa.free(w_out_acc);
        const w_h1_q = try gpa.alloc([hidden_stride]u8, total_w);
        errdefer gpa.free(w_h1_q);
        const w_h1_sc = try gpa.alloc([hidden_blocks]f32, total_w);
        errdefer gpa.free(w_h1_sc);
        const w_h_blk = try gpa.alloc([32]f32, total_w);
        errdefer gpa.free(w_h_blk);

        self.* = .{
            .max_toks = max_toks,
            .n_workers = n_workers,
            .x_q = x_q,
            .x_u8 = x_u8,
            .x_sc = x_sc,
            .x_bias = x_bias,
            .out_acc = out_acc,
            .w_out_acc = w_out_acc,
            .w_h1_q = w_h1_q,
            .w_h1_sc = w_h1_sc,
            .w_h_blk = w_h_blk,
        };
        return self;
    }

    fn deinit(self: *PrefillScratch, gpa: Allocator) void {
        gpa.free(self.w_h_blk);
        gpa.free(self.w_h1_sc);
        gpa.free(self.w_h1_q);
        gpa.free(self.w_out_acc);
        gpa.free(self.out_acc);
        gpa.free(self.x_bias);
        gpa.free(self.x_sc);
        gpa.free(self.x_u8);
        gpa.free(self.x_q);
        gpa.destroy(self);
    }
};

const JobMode = enum(u8) { batch4, prefill };

inline fn clampedRelu2Host(x: f32) f32 {
    if (x <= 0.0) return 0.0;
    const z = @min(x * (1.0 / 16.0), 10.0);
    const em2z = @exp(-2.0 * z);
    const c_f32 = 16.0 * ((1.0 - em2z) / (1.0 + em2z));
    // Match BF16 round-to-nearest-even before squaring
    const bits: u32 = @bitCast(c_f32);
    const rounded_bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    const c: f32 = @bitCast(rounded_bits);
    return c * c;
}

/// Fast, libc-free `[7/6]` Padé `clamped_relu2(x, 16.0) = relu(bf16(16 * tanh(x / 16)))^2`
/// for batched prefill (`< 4e-6` error before BF16 round = 1000x finer than BF16 ULP!).
inline fn clampedRelu2Prefill(x: f32) f32 {
    if (x <= 0.0) return 0.0;
    const z = x * (1.0 / 16.0);
    if (z >= 3.5) return 256.0; // `bf16(16 * tanh(>=3.5)) == 16.0` exactly!
    const z2 = z * z;
    const num = z * @mulAdd(f32, z2, @mulAdd(f32, z2, @mulAdd(f32, z2, 1.0, 378.0), 17325.0), 135135.0);
    const den = @mulAdd(f32, z2, @mulAdd(f32, z2, @mulAdd(f32, z2, 28.0, 3150.0), 62370.0), 135135.0);
    const c_f32 = 16.0 * (num / den);
    // Match BF16 round-to-nearest-even before squaring
    const bits: u32 = @bitCast(c_f32);
    const rounded_bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    const c: f32 = @bitCast(rounded_bits);
    return c * c;
}

/// Persistent multi-threaded AVX2 worker pool for NemoChonk cold MXFP4 experts.
pub const CpuMxfp4Pool = struct {
    gpa: Allocator,
    io: std.Io,
    n_workers: usize,
    spin_wait: bool = true,
    threads: [max_workers]?std.Thread = @splat(null),

    stop_flag: std.atomic.Value(bool) = .init(false),
    job_gen: std.atomic.Value(u64) = .init(0),
    parked_workers: std.atomic.Value(u32) = .init(0),
    stage_a_done: std.atomic.Value(u32) = .init(0),
    stage_b_done: std.atomic.Value(u32) = .init(0),
    bar_count: std.atomic.Value(u32) = .init(0),
    prefill_next_job: std.atomic.Value(usize) = .init(0),
    wake_mu: std.Io.Mutex = .init,
    wake_cv: std.Io.Condition = .init,
    done_mu: std.Io.Mutex = .init,
    done_cv: std.Io.Condition = .init,
    in_flight: bool = false,
    job_mode: JobMode = .batch4,

    // Active job payload (written before `job_gen` release, read by workers).
    is_g8i8: bool = false,
    n_jobs: usize = 0,
    n_batch_toks: usize = 1,
    jobs: [max_batch_cold]ColdBatchJob = undefined,
    x_q: [max_batch_tokens][latent_dim]i8 align(32) = undefined,
    x_sc: [max_batch_tokens][latent_blocks]f32 = undefined,
    x_bias: [max_batch_tokens][latent_blocks][8]i32 align(32) = undefined,
    x_rot_g8: [max_batch_tokens][latent_dim]f32 = undefined,
    h1_q: [max_batch_cold][hidden_dim]u8 align(32) = undefined,
    h1_sc: [max_batch_cold][hidden_blocks]f32 = undefined,
    h1_g8: ?*[max_batch_cold][hidden_dim]f32 = null,
    out_acc: [max_batch_tokens][latent_dim]f32 = @splat(@splat(0.0)),

    // Lazily allocated arbitrary-batch prefill state (0 bytes until `ensurePrefillCapacity`).
    prefill_scratch: ?*PrefillScratch = null,
    prefill_x_ins: []const [latent_dim]f32 = &.{},
    prefill_jobs: []const ColdPrefillJob = &.{},
    prefill_toks: []const u16 = &.{},
    prefill_weights: []const f32 = &.{},

    /// Spawns `num_threads` persistent workers (`0` auto-selects `min(cpus - 1, 8)`).
    pub fn init(gpa: Allocator, io: std.Io, num_threads: usize) (Allocator.Error || std.Thread.SpawnError)!*CpuMxfp4Pool {
        const hw = std.Thread.getCpuCount() catch 4;
        const nw: usize = if (num_threads == 0)
            @max(@as(usize, 1), @min(hw -| 1, 8))
        else
            @min(num_threads, max_workers);
        return initWithOptions(gpa, io, nw, true);
    }

    /// Spawns `exact_workers` persistent workers (`0` spawns none for silent GPU-only mode) with configurable spin-wait.
    pub fn initWithOptions(gpa: Allocator, io: std.Io, exact_workers: usize, spin_wait: bool) (Allocator.Error || std.Thread.SpawnError)!*CpuMxfp4Pool {
        const self = try gpa.create(CpuMxfp4Pool);
        errdefer gpa.destroy(self);
        const nw: usize = @min(exact_workers, max_workers);
        self.* = .{ .gpa = gpa, .io = io, .n_workers = nw, .spin_wait = spin_wait };
        errdefer self.deinit();
        for (0..nw) |tid| {
            self.threads[tid] = try std.Thread.spawn(.{}, workerMain, .{ self, tid });
        }
        return self;
    }

    /// Stops all worker threads cleanly and frees the pool.
    pub fn deinit(self: *CpuMxfp4Pool) void {
        if (self.in_flight) _ = self.waitBatch();
        self.stop_flag.store(true, .release);
        self.wake_mu.lockUncancelable(self.io);
        self.wake_cv.broadcast(self.io);
        self.wake_mu.unlock(self.io);
        for (&self.threads) |*slot| {
            if (slot.*) |th| {
                th.join();
                slot.* = null;
            }
        }
        if (self.prefill_scratch) |ps| {
            ps.deinit(self.gpa);
            self.prefill_scratch = null;
        }
        if (self.h1_g8) |h1| {
            self.gpa.destroy(h1);
            self.h1_g8 = null;
        }
        self.gpa.destroy(self);
    }

    /// Enables or disables `g8i8` (`2.0625 bpw`) cold-expert mode, lazily allocating
    /// the `1.25 MiB` intermediate FP32 scratch buffer when enabled.
    pub fn setG8i8Mode(self: *CpuMxfp4Pool, enabled: bool) Allocator.Error!void {
        std.debug.assert(!self.in_flight);
        if (enabled and self.h1_g8 == null and self.n_workers > 0) {
            self.h1_g8 = try self.gpa.create([max_batch_cold][hidden_dim]f32);
        }
        self.is_g8i8 = enabled;
    }

    /// Ensures reusable prefill scratch buffers are sized for at least `max_toks` tokens.
    pub fn ensurePrefillCapacity(self: *CpuMxfp4Pool, max_toks: usize) Allocator.Error!void {
        std.debug.assert(!self.in_flight);
        if (self.n_workers == 0) return;
        if (self.prefill_scratch) |ps| {
            if (ps.max_toks >= max_toks) return;
            const next = try PrefillScratch.init(self.gpa, max_toks, self.n_workers);
            ps.deinit(self.gpa);
            self.prefill_scratch = next;
            return;
        }
        self.prefill_scratch = try PrefillScratch.init(self.gpa, max_toks, self.n_workers);
    }

    /// Launches cold-expert MXFP4 computation asynchronously for 1 token.
    pub fn dispatch(self: *CpuMxfp4Pool, x_in: *const [latent_dim]f32, cold_jobs: []const ColdJob) void {
        var bjobs: [max_cold_experts]ColdBatchJob = undefined;
        for (cold_jobs, 0..) |j, i| {
            var wts: [max_batch_tokens]f32 = @splat(0.0);
            wts[0] = j.weight;
            bjobs[i] = .{
                .w1_q = j.w1_q,
                .w1_s = j.w1_s,
                .w2_q = j.w2_q,
                .w2_s = j.w2_s,
                .n_tok = 1,
                .tokens = @splat(0),
                .weights = wts,
                .h1_base = @intCast(i),
            };
        }
        const x_slice: [1][latent_dim]f32 = .{x_in.*};
        self.dispatchBatch(&x_slice, bjobs[0..cold_jobs.len]);
    }

    /// Launches deduplicated multi-token (`1..4`) cold-expert MXFP4 computation asynchronously.
    pub fn dispatchBatch(self: *CpuMxfp4Pool, x_ins: []const [latent_dim]f32, cold_jobs: []const ColdBatchJob) void {
        std.debug.assert(!self.in_flight);
        std.debug.assert(x_ins.len >= 1 and x_ins.len <= max_batch_tokens);
        std.debug.assert(cold_jobs.len <= max_batch_cold);
        self.job_mode = .batch4;
        self.n_batch_toks = x_ins.len;
        self.n_jobs = cold_jobs.len;
        if (cold_jobs.len == 0) {
            for (0..x_ins.len) |t| @memset(&self.out_acc[t], 0.0);
            return;
        }
        for (cold_jobs, 0..) |job, i| self.jobs[i] = job;
        if (self.is_g8i8) {
            for (x_ins, 0..) |*xin, t| cpu_g8i8.rht256Blocks(xin, &self.x_rot_g8[t]);
        } else {
            for (x_ins, 0..) |*xin, t| quantizeEvenOdd(xin, &self.x_q[t], &self.x_sc[t], &self.x_bias[t]);
        }
        self.stage_a_done.store(0, .monotonic);
        self.stage_b_done.store(0, .monotonic);
        self.in_flight = true;

        _ = self.job_gen.fetchAdd(1, .seq_cst);
        if (self.parked_workers.load(.seq_cst) > 0) {
            self.wake_mu.lockUncancelable(self.io);
            self.wake_cv.broadcast(self.io);
            self.wake_mu.unlock(self.io);
        }
    }

    /// Launches deduplicated arbitrary-batch (`1..max_toks`) cold-expert prefill
    /// computation asynchronously. Caller keeps `x_ins`, `cold_jobs`, `flat_toks`,
    /// and `flat_weights` alive until `waitPrefill()` returns!
    pub fn dispatchPrefill(
        self: *CpuMxfp4Pool,
        x_ins: []const [latent_dim]f32,
        cold_jobs: []const ColdPrefillJob,
        flat_toks: []const u16,
        flat_weights: []const f32,
    ) void {
        std.debug.assert(!self.in_flight);
        const ps = self.prefill_scratch.?;
        std.debug.assert(x_ins.len >= 1 and x_ins.len <= ps.max_toks);
        self.job_mode = .prefill;
        self.n_batch_toks = x_ins.len;
        self.n_jobs = cold_jobs.len;
        if (cold_jobs.len == 0) {
            for (0..x_ins.len) |t| @memset(&ps.out_acc[t], 0.0);
            return;
        }
        self.prefill_x_ins = x_ins;
        self.prefill_jobs = cold_jobs;
        self.prefill_toks = flat_toks;
        self.prefill_weights = flat_weights;
        self.bar_count.store(0, .monotonic);
        self.prefill_next_job.store(0, .monotonic);
        self.stage_b_done.store(0, .monotonic);
        self.in_flight = true;

        _ = self.job_gen.fetchAdd(1, .seq_cst);
        if (self.parked_workers.load(.seq_cst) > 0) {
            self.wake_mu.lockUncancelable(self.io);
            self.wake_cv.broadcast(self.io);
            self.wake_mu.unlock(self.io);
        }
    }

    /// Blocks until the dispatched 1-token job finishes and returns `&out_acc[0]`.
    pub fn wait(self: *CpuMxfp4Pool) *const [latent_dim]f32 {
        return &self.waitBatch()[0];
    }

    /// Blocks until the dispatched multi-token batch job finishes and returns `&out_acc`.
    pub fn waitBatch(self: *CpuMxfp4Pool) *const [max_batch_tokens][latent_dim]f32 {
        self.waitDone();
        return &self.out_acc;
    }

    /// Blocks until the dispatched prefill job finishes and returns `out_acc[0..n_tok]`.
    pub fn waitPrefill(self: *CpuMxfp4Pool) []const [latent_dim]f32 {
        self.waitDone();
        return self.prefill_scratch.?.out_acc[0..self.n_batch_toks];
    }

    fn waitDone(self: *CpuMxfp4Pool) void {
        if (!self.in_flight) return;
        const nw: u32 = @intCast(self.n_workers);
        const spin_limit: u32 = if (self.spin_wait) 4096 else 64;
        var spins: u32 = 0;
        while (self.stage_b_done.load(.acquire) < nw) {
            spins += 1;
            if (spins < spin_limit) {
                std.atomic.spinLoopHint();
            } else {
                self.done_mu.lockUncancelable(self.io);
                while (self.stage_b_done.load(.acquire) < nw) {
                    self.done_cv.waitUncancelable(self.io, &self.done_mu);
                }
                self.done_mu.unlock(self.io);
                break;
            }
        }
        self.in_flight = false;
    }

    inline fn workerBarrier(self: *CpuMxfp4Pool, nw: u32, bar_target: *u32) void {
        bar_target.* += nw;
        _ = self.bar_count.fetchAdd(1, .acq_rel);
        while (self.bar_count.load(.acquire) < bar_target.*) {
            std.atomic.spinLoopHint();
        }
    }

    fn workerPrefill(self: *CpuMxfp4Pool, tid: usize, nw: u32) void {
        const ps = self.prefill_scratch.?;
        const n_tok = self.n_batch_toks;
        const n_jobs = self.n_jobs;
        var bar_target: u32 = 0;

        // 1. Parallel quantization of `prefill_x_ins[0..n_tok]` across all workers!
        const qt_start = (tid * n_tok) / self.n_workers;
        const qt_end = ((tid + 1) * n_tok) / self.n_workers;
        for (qt_start..qt_end) |t| {
            quantizeEvenOdd(&self.prefill_x_ins[t], &ps.x_q[t], &ps.x_sc[t], &ps.x_bias[t]);
            // Derive shifted unsigned `u8 = i8 + 128` directly from `x_q` (bit-exact `x_q ^ 0x80`!)
            const src_u: [*]const u8 = @ptrCast(&ps.x_q[t]);
            const dst_u: [*]u8 = &ps.x_u8[t];
            var k: usize = 0;
            const sign_flip: @Vector(32, u8) = @splat(0x80);
            while (k < latent_dim) : (k += 32) {
                const v: @Vector(32, u8) = src_u[k..][0..32].*;
                dst_u[k..][0..32].* = v ^ sign_flip;
            }
        }
        self.workerBarrier(nw, &bar_target);

        if (n_jobs >= self.n_workers) {
            // 2a. Fused per-expert dynamic work-stealing (zero intermediate barriers, L2-resident h1!)
            const base = tid * ps.max_toks;
            const my_out = ps.w_out_acc[base .. base + n_tok];
            const my_h1_q = ps.w_h1_q[base .. base + ps.max_toks];
            const my_h1_sc = ps.w_h1_sc[base .. base + ps.max_toks];
            const my_h_blk = ps.w_h_blk[base .. base + ps.max_toks];
            for (my_out) |*row| @memset(row, 0.0);

            while (true) {
                const j = self.prefill_next_job.fetchAdd(1, .monotonic);
                if (j >= n_jobs) break;
                const job = self.prefill_jobs[j];
                const cnt: usize = job.count;
                const toks = self.prefill_toks[job.offset .. job.offset + cnt];
                const wts = self.prefill_weights[job.offset .. job.offset + cnt];

                for (0..hidden_blocks) |blk| {
                    runW1Blk(job, blk, toks, ps.x_q.ptr, ps.x_u8.ptr, ps.x_sc.ptr, ps.x_bias.ptr, my_h_blk[0..cnt], my_h1_q[0..cnt], my_h1_sc[0..cnt]);
                }
                runW2Rows(job, 0, latent_dim, toks, wts, my_h1_q[0..cnt], my_h1_sc[0..cnt], my_out);
            }

            self.workerBarrier(nw, &bar_target);

            // 3a. Parallel reduction of `w_out_acc[0..nw]` into `ps.out_acc[0..n_tok]`
            for (qt_start..qt_end) |t| {
                const dst = &ps.out_acc[t];
                const src0 = &ps.w_out_acc[t];
                @memcpy(dst, src0);
                for (1..self.n_workers) |w| {
                    const src = &ps.w_out_acc[w * ps.max_toks + t];
                    var k: usize = 0;
                    while (k < latent_dim) : (k += 8) {
                        const a: @Vector(8, f32) = dst[k..][0..8].*;
                        const b: @Vector(8, f32) = src[k..][0..8].*;
                        dst[k..][0..8].* = a + b;
                    }
                }
            }
        } else {
            // 2b. Small cold-expert count (`1..n_workers-1`): parallelize EACH expert across ALL workers!
            const r_start = ((tid * latent_dim) / self.n_workers) & ~@as(usize, 3);
            const r_end = if (tid + 1 == self.n_workers) latent_dim else (((tid + 1) * latent_dim) / self.n_workers) & ~@as(usize, 3);
            if (r_start < r_end) {
                for (0..n_tok) |t| @memset(ps.out_acc[t][r_start..r_end], 0.0);
            }
            const shared_h1_q = ps.w_h1_q[0..ps.max_toks];
            const shared_h1_sc = ps.w_h1_sc[0..ps.max_toks];
            const my_h_blk = ps.w_h_blk[tid * ps.max_toks .. (tid + 1) * ps.max_toks];

            for (0..n_jobs) |j| {
                const job = self.prefill_jobs[j];
                const cnt: usize = job.count;
                const toks = self.prefill_toks[job.offset .. job.offset + cnt];
                const wts = self.prefill_weights[job.offset .. job.offset + cnt];

                const b_start = (tid * hidden_blocks) / self.n_workers;
                const b_end = ((tid + 1) * hidden_blocks) / self.n_workers;
                for (b_start..b_end) |blk| {
                    runW1Blk(job, blk, toks, ps.x_q.ptr, ps.x_u8.ptr, ps.x_sc.ptr, ps.x_bias.ptr, my_h_blk[0..cnt], shared_h1_q[0..cnt], shared_h1_sc[0..cnt]);
                }
                self.workerBarrier(nw, &bar_target);

                if (r_start < r_end) {
                    runW2Rows(job, r_start, r_end, toks, wts, shared_h1_q[0..cnt], shared_h1_sc[0..cnt], ps.out_acc[0..n_tok]);
                }
                if (j + 1 < n_jobs) self.workerBarrier(nw, &bar_target);
            }
        }
    }

    fn workerPrefillG8i8(self: *CpuMxfp4Pool, tid: usize, nw: u32) void {
        const ps = self.prefill_scratch.?;
        const n_tok = self.n_batch_toks;
        const n_jobs = self.n_jobs;
        var bar_target: u32 = 0;

        const base = tid * ps.max_toks;
        const my_out = ps.w_out_acc[base .. base + n_tok];
        for (my_out) |*row| @memset(row, 0.0);

        var x_rot_buf: [latent_dim]f32 = undefined;
        var h1_buf: [hidden_dim]f32 = undefined;
        while (true) {
            const j = self.prefill_next_job.fetchAdd(1, .monotonic);
            if (j >= n_jobs) break;
            const job = self.prefill_jobs[j];
            const cnt: usize = job.count;
            const toks = self.prefill_toks[job.offset .. job.offset + cnt];
            const wts = self.prefill_weights[job.offset .. job.offset + cnt];
            for (toks, wts) |tok_u16, wt| {
                const tok: usize = tok_u16;
                cpu_g8i8.rht256Blocks(&self.prefill_x_ins[tok], &x_rot_buf);
                cpu_g8i8.evalExpertSingle(job.w1_q, job.w2_q, &x_rot_buf, wt, &h1_buf, &my_out[tok]);
            }
        }
        self.workerBarrier(nw, &bar_target);

        const qt_start = (tid * n_tok) / self.n_workers;
        const qt_end = ((tid + 1) * n_tok) / self.n_workers;
        for (qt_start..qt_end) |t| {
            const dst = &ps.out_acc[t];
            @memcpy(dst, &ps.w_out_acc[t]);
            for (1..self.n_workers) |w| {
                const src = &ps.w_out_acc[w * ps.max_toks + t];
                var k: usize = 0;
                while (k < latent_dim) : (k += 8) {
                    const a: @Vector(8, f32) = dst[k..][0..8].*;
                    const b: @Vector(8, f32) = src[k..][0..8].*;
                    dst[k..][0..8].* = a + b;
                }
            }
        }
    }

    fn workerBatchG8i8(self: *CpuMxfp4Pool, tid: usize, nw: u32) void {
        const h1_g8 = self.h1_g8.?;
        // Stage A: w1 (768 -> 4096) + clamped_relu2 + in-place RHT-256 in 256-row blocks (16 per expert).
        const total_chunks = self.n_jobs * 16;
        const c_start = (tid * total_chunks) / self.n_workers;
        const c_end = ((tid + 1) * total_chunks) / self.n_workers;
        var chunk = c_start;
        while (chunk < c_end) : (chunk += 1) {
            const j = chunk / 16;
            const blk = chunk % 16;
            const job = &self.jobs[j];
            const nt: usize = job.n_tok;
            const row0 = blk * 256;
            var xp: [max_batch_tokens][*]const f32 = undefined;
            var hp: [max_batch_tokens][*]f32 = undefined;
            for (0..nt) |ti| {
                xp[ti] = &self.x_rot_g8[job.tokens[ti]];
                hp[ti] = &h1_g8[@as(usize, job.h1_base) + ti];
            }
            cpu_g8i8.evalW1Rows(job.w1_q, row0, row0 + 256, xp[0..nt], hp[0..nt]);
            for (0..nt) |ti| {
                const slot = @as(usize, job.h1_base) + ti;
                cpu_g8i8.rht256InPlace(h1_g8[slot][row0..][0..256]);
            }
        }

        _ = self.stage_a_done.fetchAdd(1, .acq_rel);
        while (self.stage_a_done.load(.acquire) < nw) {
            std.atomic.spinLoopHint();
        }

        // Stage B: w2 (4096 -> 768) weighted accumulation across this worker's row stripe.
        const r_start = ((tid * latent_dim) / self.n_workers) & ~@as(usize, 3);
        const r_end = if (tid + 1 == self.n_workers) latent_dim else (((tid + 1) * latent_dim) / self.n_workers) & ~@as(usize, 3);
        if (r_start < r_end) {
            for (0..self.n_batch_toks) |t| @memset(self.out_acc[t][r_start..r_end], 0.0);
            for (0..self.n_jobs) |j| {
                const job = &self.jobs[j];
                const nt: usize = job.n_tok;
                var hp: [max_batch_tokens][*]const f32 = undefined;
                var op: [max_batch_tokens][*]f32 = undefined;
                for (0..nt) |ti| {
                    hp[ti] = &h1_g8[@as(usize, job.h1_base) + ti];
                    op[ti] = &self.out_acc[job.tokens[ti]];
                }
                cpu_g8i8.evalW2RowsAccum(job.w2_q, r_start, r_end, hp[0..nt], job.weights[0..nt], op[0..nt]);
            }
        }
    }

    fn workerMain(self: *CpuMxfp4Pool, tid: usize) void {
        var seen_gen: u64 = 0;
        const nw: u32 = @intCast(self.n_workers);

        while (!self.stop_flag.load(.acquire)) {
            // Brief spin (2 ms) between layers of an active decode, then park at 0% CPU.
            var gen = self.job_gen.load(.acquire);
            if (gen == seen_gen and self.spin_wait) {
                var spins: u32 = 0;
                while (spins < 65_536) : (spins += 1) {
                    if (self.stop_flag.load(.acquire)) return;
                    gen = self.job_gen.load(.acquire);
                    if (gen != seen_gen) break;
                    std.atomic.spinLoopHint();
                }
            }
            if (gen == seen_gen) {
                self.wake_mu.lockUncancelable(self.io);
                _ = self.parked_workers.fetchAdd(1, .seq_cst);
                while (self.job_gen.load(.seq_cst) == seen_gen and !self.stop_flag.load(.acquire)) {
                    self.wake_cv.waitUncancelable(self.io, &self.wake_mu);
                }
                _ = self.parked_workers.fetchSub(1, .monotonic);
                self.wake_mu.unlock(self.io);
                if (self.stop_flag.load(.acquire)) return;
                gen = self.job_gen.load(.acquire);
            }
            seen_gen = gen;

            if (self.job_mode == .prefill) {
                if (self.is_g8i8) {
                    self.workerPrefillG8i8(tid, nw);
                } else {
                    self.workerPrefill(tid, nw);
                }
            } else if (self.is_g8i8) {
                self.workerBatchG8i8(tid, nw);
            } else {
                // Stage A: w1 (768 -> 4096) + clamped_relu2 + quantizeEvenOddNonNeg in 32-row chunks.
                const total_chunks = self.n_jobs * hidden_blocks;
                const c_start = (tid * total_chunks) / self.n_workers;
                const c_end = ((tid + 1) * total_chunks) / self.n_workers;
                var chunk = c_start;
                while (chunk < c_end) : (chunk += 1) {
                    const j = chunk / hidden_blocks;
                    const blk = chunk % hidden_blocks;
                    const job = &self.jobs[j];
                    const nt: usize = job.n_tok;
                    const row0 = blk * 32;
                    var x_eo_ptrs: [max_batch_tokens][*]const i8 = @splat(&self.x_q[0]);
                    var x_sc_ptrs: [max_batch_tokens][*]const f32 = @splat(&self.x_sc[0]);
                    var x_bias_ptrs: [max_batch_tokens][*]const [8]i32 = @splat(&self.x_bias[0]);
                    for (0..nt) |ti| {
                        const tok = job.tokens[ti];
                        x_eo_ptrs[ti] = &self.x_q[tok];
                        x_sc_ptrs[ti] = &self.x_sc[tok];
                        x_bias_ptrs[ti] = &self.x_bias[tok];
                    }
                    var h_buf: [max_batch_tokens][32]f32 = undefined;
                    inline for (0..8) |g| {
                        const r = row0 + g * 4;
                        var d4: [max_batch_tokens][4]f32 = undefined;
                        dotRowsW1Multi(latent_blocks, job.w1_q + r * 384, 384, job.w1_s + r * 24, 24, nt, x_eo_ptrs, x_sc_ptrs, x_bias_ptrs, &d4);
                        for (0..nt) |ti| {
                            inline for (0..4) |k| h_buf[ti][g * 4 + k] = clampedRelu2Host(d4[ti][k]);
                        }
                    }
                    for (0..nt) |ti| {
                        const slot = @as(usize, job.h1_base) + ti;
                        quantizeEvenOddNonNeg(&h_buf[ti], self.h1_q[slot][row0..][0..32], self.h1_sc[slot][blk..][0..1]);
                    }
                }

                // Barrier between Stage A and Stage B
                _ = self.stage_a_done.fetchAdd(1, .acq_rel);
                while (self.stage_a_done.load(.acquire) < nw) {
                    std.atomic.spinLoopHint();
                }

                // Stage B: w2 (4096 -> 768) weighted sum across all unique cold experts for this worker's row stripe.
                const r_start = ((tid * latent_dim) / self.n_workers) & ~@as(usize, 3);
                const r_end = if (tid + 1 == self.n_workers) latent_dim else (((tid + 1) * latent_dim) / self.n_workers) & ~@as(usize, 3);
                if (r_start < r_end) {
                    for (0..self.n_batch_toks) |t| @memset(self.out_acc[t][r_start..r_end], 0.0);
                    for (0..self.n_jobs) |j| {
                        const job = &self.jobs[j];
                        const nt: usize = job.n_tok;
                        var h_eo_ptrs: [max_batch_tokens][*]const u8 = @splat(&self.h1_q[0]);
                        var h_sc_ptrs: [max_batch_tokens][*]const f32 = @splat(&self.h1_sc[0]);
                        for (0..nt) |ti| {
                            const slot = @as(usize, job.h1_base) + ti;
                            h_eo_ptrs[ti] = &self.h1_q[slot];
                            h_sc_ptrs[ti] = &self.h1_sc[slot];
                        }
                        var row = r_start;
                        while (row + 4 <= r_end) : (row += 4) {
                            var d4: [max_batch_tokens][4]f32 = undefined;
                            dotRowsW2Multi(hidden_blocks, job.w2_q + row * 2048, 2048, job.w2_s + row * 128, 128, nt, h_eo_ptrs, h_sc_ptrs, &d4);
                            for (0..nt) |ti| {
                                const tok = job.tokens[ti];
                                const wt = job.weights[ti];
                                inline for (0..4) |k| {
                                    self.out_acc[tok][row + k] = @mulAdd(f32, d4[ti][k], wt, self.out_acc[tok][row + k]);
                                }
                            }
                        }
                    }
                }
            }

            const prev = self.stage_b_done.fetchAdd(1, .acq_rel);
            if (prev + 1 == nw) {
                self.done_mu.lockUncancelable(self.io);
                self.done_cv.signal(self.io);
                self.done_mu.unlock(self.io);
            }
        }
    }
};

test "CpuMxfp4Pool matches exact scalar E2M1 x E8M0 + clamped_relu2 reference" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var prng: std.Random.DefaultPrng = .init(0x116_cafe);
    const rng = prng.random();

    const w1_q = try gpa.alloc(u8, hidden_dim * 384);
    defer gpa.free(w1_q);
    const w1_s = try gpa.alloc(u8, hidden_dim * 24);
    defer gpa.free(w1_s);
    const w2_q = try gpa.alloc(u8, latent_dim * 2048);
    defer gpa.free(w2_q);
    const w2_s = try gpa.alloc(u8, latent_dim * 128);
    defer gpa.free(w2_s);
    rng.bytes(w1_q);
    rng.bytes(w2_q);
    for (w1_s) |*s| s.* = 122 + rng.uintLessThan(u8, 4);
    for (w2_s) |*s| s.* = 122 + rng.uintLessThan(u8, 4);

    var x_in: [latent_dim]f32 = undefined;
    for (&x_in) |*v| v.* = rng.floatNorm(f32) * 0.25;

    var pool = try CpuMxfp4Pool.init(gpa, io, 2);
    defer pool.deinit();

    const job = ColdJob{
        .w1_q = w1_q.ptr,
        .w1_s = w1_s.ptr,
        .w2_q = w2_q.ptr,
        .w2_s = w2_s.ptr,
        .weight = 0.73,
    };
    pool.dispatch(&x_in, &.{job});
    const got = pool.wait();

    // Scalar check on first 8 output rows
    const h1_ref = try gpa.alloc(f32, hidden_dim);
    defer gpa.free(h1_ref);
    var w_row: [latent_dim]f32 = undefined;
    for (0..hidden_dim) |r| {
        quant.mxfp4.dequantizeRow(w1_q[r * 384 ..][0..384], w1_s[r * 24 ..][0..24], &w_row);
        var sum: f32 = 0.0;
        for (0..latent_dim) |k| sum += w_row[k] * x_in[k];
        h1_ref[r] = clampedRelu2Host(sum);
    }
    const w2_row = try gpa.alloc(f32, hidden_dim);
    defer gpa.free(w2_row);
    for (0..8) |r| {
        quant.mxfp4.dequantizeRow(w2_q[r * 2048 ..][0..2048], w2_s[r * 128 ..][0..128], w2_row);
        var sum: f32 = 0.0;
        for (0..hidden_dim) |k| sum += w2_row[k] * h1_ref[k];
        const want = sum * 0.73;
        try std.testing.expectApproxEqRel(want, got[r], 0.03);
    }
}

test "CpuMxfp4Pool dispatchPrefill matches single-token dispatch for cnt > 4 and work-stealing" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var prng: std.Random.DefaultPrng = .init(0x121_beef);
    const rng = prng.random();

    const n_exp: usize = 4; // >= 2 workers -> exercises work-stealing AND cnt > 4!
    const n_tok: usize = 12;

    var w1_qs: [n_exp][]u8 = undefined;
    var w1_ss: [n_exp][]u8 = undefined;
    var w2_qs: [n_exp][]u8 = undefined;
    var w2_ss: [n_exp][]u8 = undefined;
    var inited: usize = 0;
    errdefer for (0..inited) |i| {
        gpa.free(w1_qs[i]);
        gpa.free(w1_ss[i]);
        gpa.free(w2_qs[i]);
        gpa.free(w2_ss[i]);
    };
    for (0..n_exp) |i| {
        w1_qs[i] = try gpa.alloc(u8, hidden_dim * 384);
        w1_ss[i] = try gpa.alloc(u8, hidden_dim * 24);
        w2_qs[i] = try gpa.alloc(u8, latent_dim * 2048);
        w2_ss[i] = try gpa.alloc(u8, latent_dim * 128);
        inited = i + 1;
        rng.bytes(w1_qs[i]);
        rng.bytes(w2_qs[i]);
        for (w1_ss[i]) |*s| s.* = 122 + rng.uintLessThan(u8, 4);
        for (w2_ss[i]) |*s| s.* = 122 + rng.uintLessThan(u8, 4);
    }
    defer for (0..n_exp) |i| {
        gpa.free(w1_qs[i]);
        gpa.free(w1_ss[i]);
        gpa.free(w2_qs[i]);
        gpa.free(w2_ss[i]);
    };

    const x_ins = try gpa.alloc([latent_dim]f32, n_tok);
    defer gpa.free(x_ins);
    for (x_ins) |*row| {
        for (row) |*v| v.* = rng.floatNorm(f32) * 0.25;
    }

    const flat_toks = [_]u16{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 5, 9, 0, 2, 4, 6, 8, 10, 11 };
    var flat_wts: [flat_toks.len]f32 = undefined;
    for (&flat_wts, 0..) |*w, i| w.* = 0.2 + 0.05 * @as(f32, @floatFromInt(i % 7));

    const pjobs = [_]ColdPrefillJob{
        .{ .w1_q = w1_qs[0].ptr, .w1_s = w1_ss[0].ptr, .w2_q = w2_qs[0].ptr, .w2_s = w2_ss[0].ptr, .offset = 0, .count = 9 },
        .{ .w1_q = w1_qs[1].ptr, .w1_s = w1_ss[1].ptr, .w2_q = w2_qs[1].ptr, .w2_s = w2_ss[1].ptr, .offset = 9, .count = 3 },
        .{ .w1_q = w1_qs[2].ptr, .w1_s = w1_ss[2].ptr, .w2_q = w2_qs[2].ptr, .w2_s = w2_ss[2].ptr, .offset = 12, .count = 6 },
        .{ .w1_q = w1_qs[3].ptr, .w1_s = w1_ss[3].ptr, .w2_q = w2_qs[3].ptr, .w2_s = w2_ss[3].ptr, .offset = 18, .count = 1 },
    };

    // Test both work-stealing (`4 >= 2`) and small-jobs (`4 < 6`) paths.
    for ([_]usize{ 2, 6 }) |nw| {
        var pool = try CpuMxfp4Pool.init(gpa, io, nw);
        defer pool.deinit();
        try pool.ensurePrefillCapacity(n_tok);
        pool.dispatchPrefill(x_ins, &pjobs, &flat_toks, &flat_wts);
        const got_all = try gpa.dupe([latent_dim]f32, pool.waitPrefill());
        defer gpa.free(got_all);
        for (0..n_tok) |t| {
            var cjobs: [n_exp]ColdJob = undefined;
            var cj_len: usize = 0;
            for (pjobs) |pj| {
                for (0..pj.count) |k| if (flat_toks[pj.offset + k] == t) {
                    cjobs[cj_len] = .{ .w1_q = pj.w1_q, .w1_s = pj.w1_s, .w2_q = pj.w2_q, .w2_s = pj.w2_s, .weight = flat_wts[pj.offset + k] };
                    cj_len += 1;
                };
            }
            pool.dispatch(&x_ins[t], cjobs[0..cj_len]);
            const ref = pool.wait();
            for (0..latent_dim) |d| try std.testing.expectApproxEqAbs(ref[d], got_all[t][d], 1e-4);
        }
    }
}
