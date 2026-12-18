//! Hybrid GPU Hot-Cache + CPU AVX2 Cold-Expert MoE Execution Engine (`#117`).
//!
//! Runs cold MoE expert misses directly out of `ElasticExpertPool.host_mirror`
//! on persistent host AVX2 worker threads in parallel with GPU hot-expert and
//! shared-expert HBM execution, synchronized through a 128 KiB mapped pinned
//! host mailbox (`HybridMailbox`, `cuMemHostAlloc(PORTABLE | DEVICEMAP)`) with
//! zero CUDA Graph breaks and zero per-step heap allocations.
//!
//! Hardware baseline (Intel i9-9900KF 8c/16t AVX2+FMA, DDR4 ~43.9 GB/s vs
//! PCIe Gen3 x16 12.7 GB/s; RTX 3090 sm_86):
//! - Pinned mailbox round-trip inside 40-layer CUDA Graph: `~34.7 us/layer`
//!   (`0.00 us` on 100 %-hit layers), overlapped behind GPU hot-expert work.
//! - AVX2 256-bit `ymm` SIMD dot kernels match GPU `quant.iq4` / `quant.k_quants`
//!   sub-block integer sums exactly (`act_bits = 8` and `act_bits = 16`), plus
//!   256-bit `MXFP4` (`E2M1 x E8M0`) for `#116` NemoChonk-Nano-95B-A7B.

const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const quant = @import("quant");
const blocks = @import("blocks");
const spec_mod = @import("spec.zig");

const log = std.log.scoped(.cpu_moe);
const Allocator = std.mem.Allocator;

/// Shared GPU/CPU pinned-mailbox byte offsets and `moe_probs` control constants.
pub const mailbox = blocks.ops.moe.hybrid_mailbox;

const has_avx2: bool = builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

/// Maximum worker threads supported by `CpuMoePool`.
pub const max_workers: usize = 16;

/// Default worker thread count (`7` physical cores on 8c/16t i9-9900KF, leaving
/// 1 core dedicated to the CUDA driver spin-sync and OS/compositor so no worker
/// stalls at the inter-stage spin barrier).
pub const default_workers: usize = 7;

/// Spin grace period (nanoseconds) before idle workers park on `std.Io.Condition`
/// so back-to-back decode steps have `0 us` wakeup while idle CPU stays at `0 %`.
const idle_park_ns: i64 = 50 * std.time.ns_per_ms;

/// Errors returned by `CpuMoePool`.
pub const Error = error{
    OutOfMemory,
    ThreadSpawnFailed,
} || cuda.Error;

/// Cumulative telemetry counters for `CpuMoePool`.
pub const Stats = struct {
    /// Total layers with `>= 1` cold expert offloaded to CPU.
    layers_handled: u64 = 0,
    /// Total unique `(layer, expert)` cold evaluations computed on CPU.
    cold_experts_computed: u64 = 0,
    /// Total `(token, expert)` cold slots served on CPU (includes batch reuse).
    cold_slots_served: u64 = 0,
    /// Cumulative wall time spent inside CPU cold-expert compute (nanoseconds).
    total_compute_ns: u64 = 0,
    /// Total weight bytes streamed from DDR4 by CPU workers.
    total_weight_bytes: u64 = 0,
    /// Configured worker thread count.
    n_workers: u32 = 0,
    /// True while workers are armed/active for partial-VRAM execution.
    enabled: bool = false,

    /// Effective DDR4 weight streaming throughput in GB/s (`0` if none yet).
    pub fn effectiveGbps(self: Stats) f64 {
        if (self.total_compute_ns == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_weight_bytes)) / @as(f64, @floatFromInt(self.total_compute_ns));
    }
};

// ---- AVX2 / Portable 256-bit SIMD Primitives --------------------------------

/// 16-entry signed `i8` codebook for `IQ4_XS` (`kvalues_iq4nl`, `-127..113`)
/// replicated into both 128-bit lanes of a 256-bit `ymm` register.
const iq4_lut_32: @Vector(32, i8) = blk: {
    var v: [32]i8 = undefined;
    for (0..16) |i| {
        v[i] = quant.iq4.codebook[i];
        v[16 + i] = quant.iq4.codebook[i];
    }
    break :blk v;
};

/// 16-entry `2 * E2M1` exact signed `i8` LUT (`-12..12`) for OCP `MXFP4`
/// (`#116` NemoChonk-Nano-95B-A7B), replicated across both 128-bit lanes.
/// Value represented is `lut[nibble] * 0.5 * 2^(e8m0 - 127)`.
pub const mxfp4_x2_lut_16 = [16]i8{
    0, 1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

const mxfp4_lut_32: @Vector(32, i8) = blk: {
    var v: [32]i8 = undefined;
    for (0..16) |i| {
        v[i] = mxfp4_x2_lut_16[i];
        v[16 + i] = mxfp4_x2_lut_16[i];
    }
    break :blk v;
};

const ones_i16_16: @Vector(16, i16) = @splat(1);

/// 32-way in-lane byte table lookup (`vpshufb ymm, lut, idx`) mapping 4-bit
/// nibbles (`0..15`) to signed `i8` codebook weights in 1 cycle on AVX2.
inline fn lookup32(lut: @Vector(32, i8), nibs: @Vector(32, u8)) @Vector(32, i8) {
    if (comptime has_avx2) {
        return asm ("vpshufb %[idx], %[lut], %[out]"
            : [out] "=x" (-> @Vector(32, i8)),
            : [lut] "x" (lut),
              [idx] "x" (nibs),
        );
    }
    var out: [32]i8 = undefined;
    const l_arr: [32]i8 = lut;
    const n_arr: [32]u8 = nibs;
    inline for (0..32) |i| out[i] = l_arr[n_arr[i] & 0x0f];
    return out;
}

/// Returns the raw 8-lane `i32` partial sums (`lanes 0..3` = sub0, `lanes 4..7` = sub1)
/// between signed `i8` weights (`|w| <= 127`) and signed `i8` activations (`|x| <= 127`),
/// avoiding per-subblock horizontal extracts so callers can accumulate in `@Vector(8, f32)`.
inline fn dotSigned32Vec(w: @Vector(32, i8), x: @Vector(32, i8)) @Vector(8, i32) {
    if (comptime has_avx2) {
        var t0: @Vector(32, u8) = undefined;
        var t1: @Vector(32, i8) = undefined;
        var p32: @Vector(8, i32) = undefined;
        asm (
            \\vpabsb %[w], %[t0]
            \\vpsignb %[w], %[x], %[t1]
            \\vpmaddubsw %[t1], %[t0], %[t0]
            \\vpmaddwd %[ones], %[t0], %[out]
            : [out] "=&x" (p32),
              [t0] "=&x" (t0),
              [t1] "=&x" (t1),
            : [w] "x" (w),
              [x] "x" (x),
              [ones] "x" (ones_i16_16),
        );
        return p32;
    }
    const d = dotSigned32Exact(w, x);
    return .{ d[0], 0, 0, 0, d[1], 0, 0, 0 };
}

/// Computes two exact 16-element `i32` dot products (`[lane0_sum, lane1_sum]`)
/// between signed `i8` weights (`|w| <= 127`, NEVER `-128`) and signed `i8`
/// activations (`|x| <= 127`, NEVER `-128`): `vpabsb + vpsignb + vpmaddubsw + vpmaddwd`.
inline fn dotSigned32(w: @Vector(32, i8), x: @Vector(32, i8)) [2]i32 {
    if (comptime has_avx2) {
        const p32 = dotSigned32Vec(w, x);
        return .{
            (p32[0] + p32[1]) + (p32[2] + p32[3]),
            (p32[4] + p32[5]) + (p32[6] + p32[7]),
        };
    }
    return dotSigned32Exact(w, x);
}

/// Exact full-range `[-128, 127] x [-128, 127]` two-lane 16-element dot product
/// (needed for `act_bits == 16` low limbs which can equal `-128`, where `vpsignb`
/// would wrap `-(-128)` to `-128`). LLVM lowers to `vpmovsxbw + vpmaddwd`.
inline fn dotSigned32Exact(w: @Vector(32, i8), x: @Vector(32, i8)) [2]i32 {
    const w_lo: @Vector(16, i8) = @shuffle(i8, w, undefined, [16]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 });
    const w_hi: @Vector(16, i8) = @shuffle(i8, w, undefined, [16]i32{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 });
    const x_lo: @Vector(16, i8) = @shuffle(i8, x, undefined, [16]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 });
    const x_hi: @Vector(16, i8) = @shuffle(i8, x, undefined, [16]i32{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 });
    const p0: @Vector(16, i32) = @as(@Vector(16, i32), w_lo) * @as(@Vector(16, i32), x_lo);
    const p1: @Vector(16, i32) = @as(@Vector(16, i32), w_hi) * @as(@Vector(16, i32), x_hi);
    return .{ @reduce(.Add, p0), @reduce(.Add, p1) };
}

/// Returns the raw 8-lane `i32` partial sums (`lanes 0..3` = sub0, `lanes 4..7` = sub1)
/// between unsigned 4-bit weights (`0..15`) and signed `i8` activations (`-128..127`).
inline fn dotUnsigned32Vec(w_u8: @Vector(32, u8), x: @Vector(32, i8)) @Vector(8, i32) {
    if (comptime has_avx2) {
        var t0: @Vector(16, i16) = undefined;
        var p32: @Vector(8, i32) = undefined;
        asm (
            \\vpmaddubsw %[x], %[w], %[t0]
            \\vpmaddwd %[ones], %[t0], %[out]
            : [out] "=&x" (p32),
              [t0] "=&x" (t0),
            : [w] "x" (w_u8),
              [x] "x" (x),
              [ones] "x" (ones_i16_16),
        );
        return p32;
    }
    const wa: [32]u8 = w_u8;
    const xa: [32]i8 = x;
    var s0: i32 = 0;
    var s1: i32 = 0;
    inline for (0..16) |i| {
        s0 += @as(i32, wa[i]) * @as(i32, xa[i]);
        s1 += @as(i32, wa[16 + i]) * @as(i32, xa[16 + i]);
    }
    return .{ s0, 0, 0, 0, s1, 0, 0, 0 };
}

/// Computes two exact 16-element `i32` dot products (`[lane0_sum, lane1_sum]`)
/// between unsigned 4-bit weights (`0..15`, e.g. `Q4_K`) and signed `i8`
/// activations (`-128..127`): `vpmaddubsw + vpmaddwd` (zero overflow, 2 ops).
inline fn dotUnsigned32(w_u8: @Vector(32, u8), x: @Vector(32, i8)) [2]i32 {
    const p32 = dotUnsigned32Vec(w_u8, x);
    return .{
        (p32[0] + p32[1]) + (p32[2] + p32[3]),
        (p32[4] + p32[5]) + (p32[6] + p32[7]),
    };
}

/// Unpacks 16 bytes of `IQ4_XS` run nibbles (`qs[0..16]`) into 32 nibbles
/// `[lo(0..15), hi(0..15)]` matching `quant.iq4.decodeRun` element order.
inline fn unpackIq4RunNibs(qs_ptr: [*]const u8) @Vector(32, u8) {
    const raw: @Vector(16, u8) = qs_ptr[0..16].*;
    const mask: @Vector(16, u8) = @splat(0x0f);
    const lo = raw & mask;
    const hi = (raw >> @as(@Vector(16, u3), @splat(4))) & mask;
    return std.simd.join(lo, hi);
}

/// Unpacks 16 bytes of repacked SoA `Q4_K` (`ql0[0..8]` + `ql1[0..8]`, one
/// 32-element `sub32`) into 32 unsigned `0..15` weights in element order `0..31`.
inline fn unpackQ4KSub32(ql_ptr: [*]const u8) @Vector(32, u8) {
    const q0: @Vector(8, u8) = ql_ptr[0..8].*;
    const q1: @Vector(8, u8) = ql_ptr[8..16].*;
    const mask: @Vector(8, u8) = @splat(0x0f);
    const sh: @Vector(8, u3) = @splat(4);
    const s0 = std.simd.join(q0 & mask, (q0 >> sh) & mask);
    const s1 = std.simd.join(q1 & mask, (q1 >> sh) & mask);
    return std.simd.join(s0, s1);
}

/// Loads 32 signed `i8` activations for two consecutive 16-element sub-blocks
/// (`sub0`, `sub0 + 1`) when `act_bits == 8`.
inline fn loadAct32Bits8(act_words: [*]const u32, sub0: usize) @Vector(32, i8) {
    const bytes: [*]const i8 = @ptrCast(act_words + sub0 * 4);
    return bytes[0..32].*;
}

/// Loads `(high_32, low_32)` signed `i8` limbs for two consecutive 16-element
/// sub-blocks (`sub0`, `sub0 + 1`) when `act_bits == 16`.
inline fn loadAct32Bits16(act_words: [*]const u32, sub0: usize) struct { hi: @Vector(32, i8), lo: @Vector(32, i8) } {
    const p = act_words + sub0 * 8;
    var hi: [32]i8 = undefined;
    var lo: [32]i8 = undefined;
    inline for (0..8) |grp| {
        const hw: [4]i8 = @bitCast(p[2 * grp]);
        const lw: [4]i8 = @bitCast(p[2 * grp + 1]);
        inline for (0..4) |k| {
            hi[grp * 4 + k] = hw[k];
            lo[grp * 4 + k] = lw[k];
        }
    }
    return .{ .hi = hi, .lo = lo };
}

// ---- Format-Specific AVX2 Dot Kernels (Repacked SoA + MXFP4) ----------------

/// Fast 4-row-unrolled `IQ4_XS` SoA dot product (`n_tok == 1`, `act_bits == 8`):
/// accumulates in `@Vector(8, f32)` (zero per-subblock `vpextrd` horizontal extracts;
/// 1 reduction at row end) and loads `x[0..elems]` once across 4 consecutive rows.
fn dotRowIq4XsSoa1x4(
    comptime elems: usize,
    base_row: [*]const u8,
    row_stride: usize,
    acts: [*]const u32,
    scales: [*]const f32,
) [4]f32 {
    const blocks_n = elems / quant.iq4.xs_block_elems;
    const hdr_off = 128 * blocks_n;
    const rows = [4][*]const u8{
        base_row,
        base_row + row_stride,
        base_row + row_stride * 2,
        base_row + row_stride * 3,
    };

    var acc: [4]@Vector(8, f32) = @splat(@splat(0.0));
    for (0..blocks_n) |blk_idx| {
        var deltas: [4]f32 = undefined;
        var shs: [4]u16 = undefined;
        var sls: [4]u32 = undefined;
        inline for (0..4) |k| {
            const hdr = rows[k] + hdr_off + blk_idx * 8;
            deltas[k] = @as(f16, @bitCast(std.mem.readInt(u16, hdr[0..2], .little)));
            shs[k] = std.mem.readInt(u16, hdr[2..4], .little);
            sls[k] = std.mem.readInt(u32, hdr[4..8], .little);
        }

        inline for (0..8) |run_in_blk| {
            const sub0 = (blk_idx * 8 + run_in_blk) * 2;
            const x = loadAct32Bits8(acts, sub0);
            const sc0 = scales[sub0];
            const sc1 = scales[sub0 + 1];
            const s_vec: @Vector(8, f32) = .{ sc0, sc0, sc0, sc0, sc1, sc1, sc1, sc1 };
            const qs_off = blk_idx * 128 + run_in_blk * 16;

            inline for (0..4) |k| {
                const low_s: u32 = (sls[k] >> @intCast(4 * run_in_blk)) & 0x0f;
                const high_s: u32 = (shs[k] >> @intCast(2 * run_in_blk)) & 3;
                const dl_v: @Vector(8, f32) = @splat(deltas[k] * @as(f32, @floatFromInt(@as(i32, @intCast(low_s | (high_s << 4))) - 32)));
                const w = lookup32(iq4_lut_32, unpackIq4RunNibs(rows[k] + qs_off));
                const p32 = dotSigned32Vec(w, x);
                acc[k] = @mulAdd(@Vector(8, f32), @floatFromInt(p32), s_vec * dl_v, acc[k]);
            }
        }
    }
    var out: [4]f32 = undefined;
    inline for (0..4) |k| out[k] = @reduce(.Add, acc[k]);
    return out;
}

/// Precomputed per-32-element `Q4_K` activation state for fast `down` projection.
fn Q4KPreparedAct(comptime elems: usize) type {
    const sub32s = elems / 32;
    return struct {
        x: [sub32s]@Vector(32, i8),
        s_vec: [sub32s]@Vector(8, f32),
        min_coeff: [sub32s]f32,
    };
}

fn prepareQ4KAct8(comptime elems: usize, acts: [*]const u32, scales: [*]const f32, sums: [*]const i32) Q4KPreparedAct(elems) {
    const sub32s = elems / 32;
    var prep: Q4KPreparedAct(elems) = undefined;
    for (0..sub32s) |k| {
        const sub0 = k * 2;
        prep.x[k] = loadAct32Bits8(acts, sub0);
        const as0 = scales[sub0];
        const as1 = scales[sub0 + 1];
        prep.s_vec[k] = .{ as0, as0, as0, as0, as1, as1, as1, as1 };
        prep.min_coeff[k] = -(@as(f32, @floatFromInt(sums[sub0])) * as0 + @as(f32, @floatFromInt(sums[sub0 + 1])) * as1);
    }
    return prep;
}

/// Fast 4-row-unrolled `Q4_K` SoA dot product (`n_tok == 1`, `act_bits == 8`)
/// accumulating in `@Vector(8, f32)` (zero per-subblock extracts) and fusing
/// `min_coeff` across 4 output columns.
fn dotRowQ4KSoa1x4(
    comptime elems: usize,
    base_row: [*]const u8,
    row_stride: usize,
    prep: *const Q4KPreparedAct(elems),
) [4]f32 {
    const blocks_n = elems / quant.k_quants.block_elems;
    const hdr_off = 128 * blocks_n;
    const rows = [4][*]const u8{
        base_row,
        base_row + row_stride,
        base_row + row_stride * 2,
        base_row + row_stride * 3,
    };

    var acc_v: [4]@Vector(8, f32) = @splat(@splat(0.0));
    var acc_m: [4]f32 = @splat(0.0);
    for (0..blocks_n) |blk_idx| {
        var hdrs: [4]@Vector(4, u32) = undefined;
        inline for (0..4) |k| {
            const hb = rows[k] + hdr_off + blk_idx * 16;
            hdrs[k] = .{
                std.mem.readInt(u32, hb[0..4], .little),
                std.mem.readInt(u32, hb[4..8], .little),
                std.mem.readInt(u32, hb[8..12], .little),
                std.mem.readInt(u32, hb[12..16], .little),
            };
        }

        inline for (0..8) |sub32| {
            const g = blk_idx * 8 + sub32;
            const x = prep.x[g];
            const sv = prep.s_vec[g];
            const mc = prep.min_coeff[g];
            const ql_off = blk_idx * 128 + sub32 * 16;

            inline for (0..4) |k| {
                const f = quant.k_quants.decodeHeaderK4(hdrs[k], @intCast(sub32));
                const p32 = dotUnsigned32Vec(unpackQ4KSub32(rows[k] + ql_off), x);
                const fsc: @Vector(8, f32) = @splat(f.scale);
                acc_v[k] = @mulAdd(@Vector(8, f32), @floatFromInt(p32), sv * fsc, acc_v[k]);
                acc_m[k] = @mulAdd(f32, mc, f.min, acc_m[k]);
            }
        }
    }
    var out: [4]f32 = undefined;
    inline for (0..4) |k| out[k] = @reduce(.Add, acc_v[k]) + acc_m[k];
    return out;
}

/// Computes the dot product of one repacked SoA `IQ4_XS` row (`elems` must be a
/// multiple of 256) against `n_tok` active quantized token activations (`act_bits`
/// 8 or 16), reading weight bytes from DDR4 only **once** per row.
/// Matches `quant.iq4.dotRowXs` sub-block integer sums bit-for-bit.
pub fn dotRowIq4XsSoaMulti(
    comptime elems: usize,
    comptime max_toks: usize,
    row: [*]const u8,
    n_tok: usize,
    acts_ptrs: [max_toks][*]const u32,
    scales_ptrs: [max_toks][*]const f32,
    act_bits_16: bool,
    out_dots: *[max_toks]f32,
) void {
    const blocks_n = elems / quant.iq4.xs_block_elems;
    const hdr_base = row + 128 * blocks_n;

    var accs: [max_toks]f32 = @splat(0.0);
    for (0..blocks_n) |blk_idx| {
        const hdr = hdr_base + blk_idx * 8;
        const delta: f32 = @as(f16, @bitCast(std.mem.readInt(u16, hdr[0..2], .little)));
        const scales_h = std.mem.readInt(u16, hdr[2..4], .little);
        const scales_l = std.mem.readInt(u32, hdr[4..8], .little);
        const qs_blk = row + blk_idx * 128;

        inline for (0..8) |run_in_blk| {
            const low_s: u32 = (scales_l >> @intCast(4 * run_in_blk)) & 0x0f;
            const high_s: u32 = (scales_h >> @intCast(2 * run_in_blk)) & 3;
            const dl = delta * @as(f32, @floatFromInt(@as(i32, @intCast(low_s | (high_s << 4))) - 32));
            const sub0 = (blk_idx * 8 + run_in_blk) * 2;
            const w = lookup32(iq4_lut_32, unpackIq4RunNibs(qs_blk + run_in_blk * 16));

            if (!act_bits_16) {
                for (0..n_tok) |t| {
                    const d = dotSigned32(w, loadAct32Bits8(acts_ptrs[t], sub0));
                    const sc = scales_ptrs[t];
                    accs[t] = @mulAdd(f32, @floatFromInt(d[0]), dl * sc[sub0], accs[t]);
                    accs[t] = @mulAdd(f32, @floatFromInt(d[1]), dl * sc[sub0 + 1], accs[t]);
                }
            } else {
                for (0..n_tok) |t| {
                    const limbs = loadAct32Bits16(acts_ptrs[t], sub0);
                    const dh = dotSigned32(w, limbs.hi);
                    const dl_dot = dotSigned32Exact(w, limbs.lo);
                    const s0 = (dh[0] << 8) + dl_dot[0];
                    const s1 = (dh[1] << 8) + dl_dot[1];
                    const sc = scales_ptrs[t];
                    accs[t] = @mulAdd(f32, @floatFromInt(s0), dl * sc[sub0], accs[t]);
                    accs[t] = @mulAdd(f32, @floatFromInt(s1), dl * sc[sub0 + 1], accs[t]);
                }
            }
        }
    }
    for (0..n_tok) |t| out_dots[t] = accs[t];
}

/// Computes the dot product of one repacked SoA `Q4_K` row (`elems` must be a
/// multiple of 256) against `n_tok` active quantized token activations (`act_bits`
/// 8 or 16), reading weight bytes from DDR4 only **once** per row.
/// Matches `quant.k_quants.dotRowQ4` sub-block integer sums bit-for-bit.
pub fn dotRowQ4KSoaMulti(
    comptime elems: usize,
    comptime max_toks: usize,
    row: [*]const u8,
    n_tok: usize,
    acts_ptrs: [max_toks][*]const u32,
    scales_ptrs: [max_toks][*]const f32,
    sums_ptrs: [max_toks][*]const i32,
    act_bits_16: bool,
    out_dots: *[max_toks]f32,
) void {
    const blocks_n = elems / quant.k_quants.block_elems;
    const hdr_base = row + 128 * blocks_n;

    var accs: [max_toks]f32 = @splat(0.0);
    for (0..blocks_n) |blk_idx| {
        const hdr_bytes = hdr_base + blk_idx * 16;
        const hdr: @Vector(4, u32) = .{
            std.mem.readInt(u32, hdr_bytes[0..4], .little),
            std.mem.readInt(u32, hdr_bytes[4..8], .little),
            std.mem.readInt(u32, hdr_bytes[8..12], .little),
            std.mem.readInt(u32, hdr_bytes[12..16], .little),
        };
        const ql_blk = row + blk_idx * 128;

        inline for (0..8) |sub32| {
            const f = quant.k_quants.decodeHeaderK4(hdr, @intCast(sub32));
            const sub0 = (blk_idx * 8 + sub32) * 2;
            const w_u8 = unpackQ4KSub32(ql_blk + sub32 * 16);

            if (!act_bits_16) {
                for (0..n_tok) |t| {
                    const d = dotUnsigned32(w_u8, loadAct32Bits8(acts_ptrs[t], sub0));
                    const sc = scales_ptrs[t];
                    const sm = sums_ptrs[t];
                    const as0 = sc[sub0];
                    const as1 = sc[sub0 + 1];
                    accs[t] = @mulAdd(f32, @floatFromInt(d[0]), f.scale * as0, accs[t]);
                    accs[t] = @mulAdd(f32, @floatFromInt(sm[sub0]), -(f.min * as0), accs[t]);
                    accs[t] = @mulAdd(f32, @floatFromInt(d[1]), f.scale * as1, accs[t]);
                    accs[t] = @mulAdd(f32, @floatFromInt(sm[sub0 + 1]), -(f.min * as1), accs[t]);
                }
            } else {
                for (0..n_tok) |t| {
                    const limbs = loadAct32Bits16(acts_ptrs[t], sub0);
                    const dh = dotUnsigned32(w_u8, limbs.hi);
                    const dl = dotUnsigned32(w_u8, limbs.lo);
                    const s0 = (dh[0] << 8) + dl[0];
                    const s1 = (dh[1] << 8) + dl[1];
                    const sc = scales_ptrs[t];
                    const sm = sums_ptrs[t];
                    const as0 = sc[sub0];
                    const as1 = sc[sub0 + 1];
                    accs[t] = @mulAdd(f32, @floatFromInt(s0), f.scale * as0, accs[t]);
                    accs[t] = @mulAdd(f32, @floatFromInt(sm[sub0]), -(f.min * as0), accs[t]);
                    accs[t] = @mulAdd(f32, @floatFromInt(s1), f.scale * as1, accs[t]);
                    accs[t] = @mulAdd(f32, @floatFromInt(sm[sub0 + 1]), -(f.min * as1), accs[t]);
                }
            }
        }
    }
    for (0..n_tok) |t| out_dots[t] = accs[t];
}

/// Quantizes a float activation vector (`elems` multiple of 32) into per-32
/// signed `i8` blocks pre-reordered as `[even_0..15, odd_0..15]` per block so
/// OCP MXFP4 (`even=lo, odd=hi`) dot products need ZERO inner-loop deinterleave.
pub fn quantizeMxfp4ActEvenOdd(x: []const f32, out_q: []i8, out_scales: []f32) void {
    const n_blocks = out_scales.len;
    std.debug.assert(x.len == n_blocks * 32 and out_q.len == n_blocks * 32);
    for (0..n_blocks) |b| {
        const src = x[b * 32 ..][0..32];
        var amax: f32 = 0.0;
        inline for (0..32) |j| {
            const av = @abs(src[j]);
            if (av > amax) amax = av;
        }
        const scale: f32 = amax / 127.0;
        const inv: f32 = if (scale > 0.0) 1.0 / scale else 0.0;
        out_scales[b] = scale;
        const dst = out_q[b * 32 ..][0..32];
        inline for (0..16) |j| {
            const qe: i32 = @intFromFloat(std.math.clamp(@round(src[2 * j] * inv), -127.0, 127.0));
            const qo: i32 = @intFromFloat(std.math.clamp(@round(src[2 * j + 1] * inv), -127.0, 127.0));
            dst[j] = @intCast(qe);
            dst[16 + j] = @intCast(qo);
        }
    }
}

/// Computes 4 consecutive OCP `MXFP4` row dot products simultaneously using
/// 256-bit AVX2 (`vpshufb + vpabsb + vpsignb + vpmaddubsw + vpmaddwd`) on
/// raw `mmap`'d safetensors split `(qs, e8m0)` pointers against pre-reordered
/// `[even_0..15, odd_0..15]` Q8 activations (`quantizeMxfp4ActEvenOdd`).
pub fn dotRowMxfp4Split1x4(
    comptime n_blocks: usize,
    qs_base: [*]const u8,
    qs_stride: usize,
    sc_base: [*]const u8,
    sc_stride: usize,
    x_even_odd: [*]const i8,
    x_scales: [*]const f32,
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
        const xv: @Vector(32, i8) = (x_even_odd + b * 32)[0..32].*;
        const xsc = x_scales[b];

        const w0 = lookup32(mxfp4_lut_32, unpackIq4RunNibs(q0 + b * 16));
        const w1 = lookup32(mxfp4_lut_32, unpackIq4RunNibs(q1 + b * 16));
        const w2 = lookup32(mxfp4_lut_32, unpackIq4RunNibs(q2 + b * 16));
        const w3 = lookup32(mxfp4_lut_32, unpackIq4RunNibs(q3 + b * 16));

        const p0 = dotSigned32Vec(w0, xv);
        const p1 = dotSigned32Vec(w1, xv);
        const p2 = dotSigned32Vec(w2, xv);
        const p3 = dotSigned32Vec(w3, xv);

        const f0: @Vector(8, f32) = @splat(quant.mxfp4.scale_half_table[s0[b]] * xsc);
        const f1: @Vector(8, f32) = @splat(quant.mxfp4.scale_half_table[s1[b]] * xsc);
        const f2: @Vector(8, f32) = @splat(quant.mxfp4.scale_half_table[s2[b]] * xsc);
        const f3: @Vector(8, f32) = @splat(quant.mxfp4.scale_half_table[s3[b]] * xsc);

        acc0 = @mulAdd(@Vector(8, f32), @floatFromInt(p0), f0, acc0);
        acc1 = @mulAdd(@Vector(8, f32), @floatFromInt(p1), f1, acc1);
        acc2 = @mulAdd(@Vector(8, f32), @floatFromInt(p2), f2, acc2);
        acc3 = @mulAdd(@Vector(8, f32), @floatFromInt(p3), f3, acc3);
    }
    return .{
        @reduce(.Add, acc0),
        @reduce(.Add, acc1),
        @reduce(.Add, acc2),
        @reduce(.Add, acc3),
    };
}

/// Computes the exact 256-bit AVX2 dot product of one OCP `MXFP4` row (`elems`
/// multiple of 32: `qs[elems/2]` packed nibbles `[even=lo, odd=hi]` per byte +
/// `e8m0_scales[elems/32]`) against an `act_bits=8` Q8 input in natural order
/// (`x_i8[elems]` + per-32-elem `x_scales[elems/32]`).
pub fn dotRowMxfp4(
    qs: []const u8,
    e8m0_scales: []const u8,
    x_i8: []const i8,
    x_scales_32: []const f32,
) f32 {
    const n_blocks = e8m0_scales.len;
    std.debug.assert(qs.len == n_blocks * 16 and x_i8.len == n_blocks * 32 and x_scales_32.len == n_blocks);
    const even_odd_idx = [32]i32{
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
        1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
    };
    var acc: f32 = 0.0;
    for (0..n_blocks) |b| {
        const w = lookup32(mxfp4_lut_32, unpackIq4RunNibs(qs.ptr + b * 16));
        const x_nat: @Vector(32, i8) = x_i8[b * 32 ..][0..32].*;
        const x_eo = @shuffle(i8, x_nat, undefined, even_odd_idx);
        const d = dotSigned32(w, x_eo);
        const w_scale_half = quant.mxfp4.scale_half_table[e8m0_scales[b]];
        acc = @mulAdd(f32, @floatFromInt(d[0] + d[1]), w_scale_half * x_scales_32[b], acc);
    }
    return acc;
}

inline fn fastSigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

// ---- Persistent Multi-Thread Cold-Expert MoE Worker Pool --------------------

const max_uniq_cold: usize = mailbox.max_rows * mailbox.max_top_k;

/// Deduplicated cold-expert work item decoded from `hybrid_mailbox`.
const ColdExpertWork = struct {
    expert_id: u32 = 0,
    row_mask: u8 = 0,
    n_tok: u8 = 0,
    tokens: [mailbox.max_rows]u8 = @splat(0),
    weights: [mailbox.max_rows]f32 = @splat(0.0),
};

/// Persistent zero-alloc AVX2 cold-expert MoE worker pool parameterized over `ServeSpec`.
pub fn Pool(comptime Spec: type) type {
    const main_model = Spec.main_model;
    const d_model: usize = Spec.d_model;
    const d_ff: usize = Spec.d_ff;
    const ne: usize = Spec.n_experts;
    const nl: usize = Spec.n_layers;
    const tk: usize = Spec.top_k;
    const sub_elems: usize = quant.act.sub_elems;
    const subs_ff: usize = d_ff / sub_elems;
    const max_act_words: usize = 8; // Supports both act_bits=8 (4) and act_bits=16 (8) at runtime.

    const find_helper = struct {
        fn expertBytes(comptime name: []const u8, comptime k: u64, comptime n: u64) usize {
            comptime {
                @setEvalBranchQuota(100_000);
                return @intCast(main_model.profile.find(name).?.format.deviceBytes(k, n));
            }
        }
        fn rowBytes(comptime name: []const u8, comptime k: u64) usize {
            comptime {
                @setEvalBranchQuota(100_000);
                return @intCast(main_model.profile.find(name).?.format.deviceBytes(k, 1));
            }
        }
    };
    const gate_b: usize = find_helper.expertBytes("blk.0.ffn_gate_exps.weight", d_model, d_ff);
    const up_b: usize = find_helper.expertBytes("blk.0.ffn_up_exps.weight", d_model, d_ff);
    const down_b: usize = find_helper.expertBytes("blk.0.ffn_down_exps.weight", d_ff, d_model);
    const slot_b: usize = gate_b + up_b + down_b;
    const gate_row_b: usize = find_helper.rowBytes("blk.0.ffn_gate_exps.weight", d_model);
    const up_row_b: usize = find_helper.rowBytes("blk.0.ffn_up_exps.weight", d_model);
    const down_row_b: usize = find_helper.rowBytes("blk.0.ffn_down_exps.weight", d_ff);

    return struct {
        const Self = @This();

        /// Scratch quantized hidden activations for all `(unique_cold, active_row)` pairs
        /// in one layer (`64 * 8 * (32 * 8 * 4 + 32 * 4 + 32 * 4) = ~640 KiB`, allocated once).
        const HiddenScratch = struct {
            hq: [max_uniq_cold][mailbox.max_rows][subs_ff * max_act_words]u32,
            hs: [max_uniq_cold][mailbox.max_rows][subs_ff]f32,
            hn: [max_uniq_cold][mailbox.max_rows][subs_ff]i32,
        };

        const WorkerArg = struct {
            pool: *Self,
            tid: usize,
        };

        gpa: Allocator,
        io: std.Io,
        /// Base pointer to `ElasticExpertPool.host_mirror` (`[nl * ne][slot_b]`).
        host_mirror_ptr: [*]const u8,
        /// Pinned `PORTABLE | DEVICEMAP` host mailbox (`128 KiB`).
        mailbox_buf: cuda.memory.HostBuffer,
        mailbox_u32: [*]u32,
        mailbox_dev: cuda.DevicePtr,
        /// Pre-allocated hidden scratch (`0` heap allocations after `init`).
        scratch: *HiddenScratch,

        n_workers: usize,
        threads: [max_workers]?std.Thread = @splat(null),
        worker_args: [max_workers]WorkerArg = undefined,

        /// Sleep/wake coordination (0 % CPU when idle or at 100 % VRAM).
        park_mu: std.Io.Mutex = .init,
        park_cond: std.Io.Condition = .init,
        armed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        stopping: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        enabled: bool = false,

        /// Per-layer inter-worker barrier & decoded job descriptor (written by worker 0).
        job_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        job_layer: u32 = 0,
        job_live_rows: u32 = 0,
        job_cold_mask: u32 = 0,
        job_n_uniq: usize = 0,
        job_act_bits_16: bool = (quant.act.bits == 16),
        job_work: [max_uniq_cold]ColdExpertWork = @splat(.{}),
        job_t0_ns: i96 = 0,

        /// Stage A -> Stage B barrier and Stage B completion counters.
        stage_a_done: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        stage_a_gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        stage_b_rem: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

        /// Cumulative telemetry (updated by last finishing worker / worker 0).
        stat_layers: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_experts: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_slots: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_compute_ns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        stat_weight_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

        /// Allocates the 128 KiB mapped pinned mailbox and spawns `n_workers`
        /// persistent AVX2 worker threads (initially parked at 0 % CPU).
        /// Returned pointer is heap-allocated so worker thread back-pointers remain stable.
        pub fn init(
            gpa: Allocator,
            io: std.Io,
            host_mirror_ptr: [*]const u8,
            requested_workers: usize,
        ) Error!*Self {
            const nw = @max(@as(usize, 1), @min(requested_workers, max_workers));
            const self = try gpa.create(Self);
            errdefer gpa.destroy(self);

            const mailbox_buf = try cuda.memory.hostAlloc(mailbox.total_bytes, .{ .portable = true, .devicemap = true });
            errdefer cuda.memory.freeHost(mailbox_buf) catch |err| log.err("freeHost mailbox failed: {t}", .{err});
            @memset(mailbox_buf, 0);
            const mailbox_dev = try cuda.memory.hostDevicePointer(mailbox_buf);

            const scratch = try gpa.create(HiddenScratch);
            errdefer gpa.destroy(scratch);

            self.* = .{
                .gpa = gpa,
                .io = io,
                .host_mirror_ptr = host_mirror_ptr,
                .mailbox_buf = mailbox_buf,
                .mailbox_u32 = @ptrCast(@alignCast(mailbox_buf.ptr)),
                .mailbox_dev = mailbox_dev,
                .scratch = scratch,
                .n_workers = nw,
                .job_act_bits_16 = (quant.act.bits == 16),
            };

            var spawned: usize = 0;
            errdefer {
                self.stopping.store(true, .release);
                self.park_mu.lockUncancelable(self.io);
                self.park_cond.broadcast(self.io);
                self.park_mu.unlock(self.io);
                for (0..spawned) |i| {
                    if (self.threads[i]) |th| th.join();
                    self.threads[i] = null;
                }
            }
            for (0..nw) |tid| {
                self.worker_args[tid] = .{ .pool = self, .tid = tid };
                self.threads[tid] = std.Thread.spawn(.{}, workerMain, .{&self.worker_args[tid]}) catch
                    return error.ThreadSpawnFailed;
                spawned += 1;
            }
            log.info("cpu_moe_pool initialized: workers={d} avx2={} mailbox_dev=0x{x}", .{
                nw,
                has_avx2,
                mailbox_dev,
            });
            return self;
        }

        /// Stops and joins all worker threads and releases the pinned mailbox and scratch.
        pub fn deinit(self: *Self) void {
            self.stopping.store(true, .release);
            self.armed.store(false, .release);
            self.park_mu.lockUncancelable(self.io);
            self.park_cond.broadcast(self.io);
            self.park_mu.unlock(self.io);
            for (0..self.n_workers) |i| {
                if (self.threads[i]) |th| th.join();
                self.threads[i] = null;
            }
            self.gpa.destroy(self.scratch);
            cuda.memory.freeHost(self.mailbox_buf) catch |err| log.err("freeHost mailbox failed: {t}", .{err});
            const gpa = self.gpa;
            gpa.destroy(self);
        }

        /// Wakes parked workers into low-latency spin-wait mode before a GPU decode step.
        pub fn arm(self: *Self) void {
            if (self.armed.load(.acquire)) return;
            self.park_mu.lockUncancelable(self.io);
            self.armed.store(true, .release);
            self.park_cond.broadcast(self.io);
            self.park_mu.unlock(self.io);
        }

        /// Parks workers cleanly when 100 % VRAM residency is restored or hybrid is disabled.
        pub fn disarm(self: *Self) void {
            self.armed.store(false, .release);
        }

        /// Encodes the 8-word device control block written to `moe_probs[8..15]`.
        pub fn encodeControl(self: *const Self, active: bool, host_base: u64, host_end: u64) [mailbox.ctrl_words]u32 {
            return mailbox.encodeControl(active, quant.act.bits == 16, self.mailbox_dev, host_base, host_end);
        }

        /// Resets cumulative telemetry counters (useful for paired A/B benchmarks).
        pub fn resetStats(self: *Self) void {
            self.stat_layers.store(0, .monotonic);
            self.stat_experts.store(0, .monotonic);
            self.stat_slots.store(0, .monotonic);
            self.stat_compute_ns.store(0, .monotonic);
            self.stat_weight_bytes.store(0, .monotonic);
        }

        /// Returns cumulative CPU cold-expert execution telemetry.
        pub fn stats(self: *const Self) Stats {
            return .{
                .layers_handled = self.stat_layers.load(.monotonic),
                .cold_experts_computed = self.stat_experts.load(.monotonic),
                .cold_slots_served = self.stat_slots.load(.monotonic),
                .total_compute_ns = self.stat_compute_ns.load(.monotonic),
                .total_weight_bytes = self.stat_weight_bytes.load(.monotonic),
                .n_workers = @intCast(self.n_workers),
                .enabled = self.enabled,
            };
        }

        /// Directly executes one mailbox request synchronously on the calling thread
        /// (for deterministic single-thread / unit-test verification without GPU).
        pub fn processCurrentMailboxSingleThread(self: *Self, seq: u32) void {
            self.decodeMailboxJob(seq);
            self.runStageA(0, 1);
            self.runStageB(0, 1);
            @atomicStore(u32, &self.mailbox_u32[mailbox.done_seq_u32], seq, .release);
        }

        // ---- Worker Main Loop ---------------------------------------------------

        fn workerMain(arg: *const WorkerArg) void {
            const self = arg.pool;
            const tid = arg.tid;
            var last_seq: u32 = 0;
            var last_gen: u32 = 0;

            while (!self.stopping.load(.acquire)) {
                // Park at 0 % CPU whenever disarmed.
                if (!self.armed.load(.acquire)) {
                    self.park_mu.lockUncancelable(self.io);
                    while (!self.armed.load(.acquire) and !self.stopping.load(.acquire)) {
                        self.park_cond.waitUncancelable(self.io, &self.park_mu);
                    }
                    self.park_mu.unlock(self.io);
                    if (self.stopping.load(.acquire)) break;
                }

                // Spin-wait for next GPU layer request (with idle grace auto-park).
                if (tid == 0) {
                    var spin_count: u32 = 0;
                    var idle_start_ns: i96 = 0;
                    var req: u32 = last_seq;
                    while (!self.stopping.load(.acquire)) {
                        req = @atomicLoad(u32, &self.mailbox_u32[mailbox.req_seq_u32], .acquire);
                        if (req != last_seq) break;
                        if (!self.armed.load(.acquire)) break;
                        spin_count +%= 1;
                        if ((spin_count & 0x3fff) == 0) {
                            const now = std.Io.Clock.awake.now(self.io).nanoseconds;
                            if (idle_start_ns == 0) {
                                idle_start_ns = now;
                            } else if (now - idle_start_ns >= idle_park_ns) {
                                self.armed.store(false, .release);
                                break;
                            }
                        }
                        std.atomic.spinLoopHint();
                    }
                    if (self.stopping.load(.acquire) or req == last_seq) continue;

                    self.job_t0_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
                    self.decodeMailboxJob(req);
                    self.stage_a_done.store(0, .monotonic);
                    self.stage_b_rem.store(@intCast(self.n_workers), .release);
                    self.job_seq.store(req, .release);
                    last_seq = req;
                } else {
                    var req: u32 = last_seq;
                    while (!self.stopping.load(.acquire)) {
                        req = self.job_seq.load(.acquire);
                        if (req != last_seq) break;
                        if (!self.armed.load(.acquire)) break;
                        std.atomic.spinLoopHint();
                    }
                    if (self.stopping.load(.acquire) or req == last_seq) continue;
                    last_seq = req;
                }

                // Stage A: parallel Gate + Up + SwiGLU + Quantize over disjoint 16-row chunks.
                self.runStageA(tid, self.n_workers);

                // Lightweight spin barrier between Stage A and Stage B.
                const next_gen = last_gen +% 1;
                if (self.stage_a_done.fetchAdd(1, .acq_rel) + 1 == self.n_workers) {
                    self.stage_a_gen.store(next_gen, .release);
                } else {
                    while (self.stage_a_gen.load(.acquire) != next_gen) {
                        std.atomic.spinLoopHint();
                    }
                }
                last_gen = next_gen;

                // Stage B: parallel Down + weighted sum into disjoint stripes of `mailbox.out`.
                self.runStageB(tid, self.n_workers);

                // Last worker publishes `done_seq` with release semantics for GPU `ld.acquire.sys`.
                if (self.stage_b_rem.fetchSub(1, .acq_rel) == 1) {
                    @atomicStore(u32, &self.mailbox_u32[mailbox.done_seq_u32], last_seq, .release);
                    const dt = std.Io.Clock.awake.now(self.io).nanoseconds - self.job_t0_ns;
                    if (dt > 0) _ = self.stat_compute_ns.fetchAdd(@intCast(dt), .monotonic);
                    _ = self.stat_layers.fetchAdd(1, .monotonic);
                    _ = self.stat_experts.fetchAdd(@intCast(self.job_n_uniq), .monotonic);
                    _ = self.stat_weight_bytes.fetchAdd(@intCast(self.job_n_uniq * slot_b), .monotonic);
                }
            }
        }

        fn decodeMailboxJob(self: *Self, _: u32) void {
            const mb = self.mailbox_u32;
            const layer = mb[mailbox.layer_u32];
            const live = @min(mb[mailbox.live_rows_u32], @as(u32, mailbox.max_rows));
            const cold_mask = mb[mailbox.cold_mask_u32];
            const ids = mb + mailbox.cold_ids_u32;
            const w_f32: [*]const f32 = @ptrCast(mb + mailbox.cold_weights_u32);

            var n_uniq: usize = 0;
            var total_slots: u64 = 0;
            for (0..live) |tok| {
                if ((cold_mask & (@as(u32, 1) << @intCast(tok))) == 0) continue;
                for (0..tk) |pick| {
                    const slot = tok * mailbox.max_top_k + pick;
                    const exp = ids[slot];
                    if (exp >= ne) continue;
                    const wt = w_f32[slot];
                    total_slots += 1;

                    var found: ?usize = null;
                    for (0..n_uniq) |u| {
                        if (self.job_work[u].expert_id == exp) {
                            found = u;
                            break;
                        }
                    }
                    if (found) |u| {
                        const idx = self.job_work[u].n_tok;
                        self.job_work[u].row_mask |= (@as(u8, 1) << @intCast(tok));
                        self.job_work[u].tokens[idx] = @intCast(tok);
                        self.job_work[u].weights[idx] = wt;
                        self.job_work[u].n_tok = idx + 1;
                    } else if (n_uniq < max_uniq_cold) {
                        var item: ColdExpertWork = .{
                            .expert_id = exp,
                            .row_mask = @as(u8, 1) << @intCast(tok),
                            .n_tok = 1,
                        };
                        item.tokens[0] = @intCast(tok);
                        item.weights[0] = wt;
                        self.job_work[n_uniq] = item;
                        n_uniq += 1;
                    }
                }
            }

            self.job_layer = layer;
            self.job_live_rows = live;
            self.job_cold_mask = cold_mask;
            self.job_n_uniq = n_uniq;
            _ = self.stat_slots.fetchAdd(total_slots, .monotonic);
        }

        fn runStageA(self: *Self, tid: usize, nw: usize) void {
            const n_uniq = self.job_n_uniq;
            if (n_uniq == 0 or self.job_layer >= nl) return;
            const total_chunks = n_uniq * subs_ff;
            const chunk_start = (tid * total_chunks) / nw;
            const chunk_end = ((tid + 1) * total_chunks) / nw;
            if (chunk_start >= chunk_end) return;

            const mb = self.mailbox_u32;
            const cur_q_base = mb + mailbox.cur_q_u32;
            const cur_s_base: [*]const f32 = @ptrCast(mb + mailbox.cur_s_u32);
            const act_16 = self.job_act_bits_16;
            const act_words: usize = if (act_16) 8 else 4;

            var chunk = chunk_start;
            while (chunk < chunk_end) : (chunk += 1) {
                const u = chunk / subs_ff;
                const sub = chunk % subs_ff;
                const work = &self.job_work[u];
                const n_tok: usize = work.n_tok;
                const key = @as(usize, self.job_layer) * ne + work.expert_id;
                const exp_base = self.host_mirror_ptr + key * slot_b;
                const gate_base = exp_base;
                const up_base = exp_base + gate_b;

                var acts_ptrs: [mailbox.max_rows][*]const u32 = undefined;
                var scales_ptrs: [mailbox.max_rows][*]const f32 = undefined;
                for (0..n_tok) |ti| {
                    const tok = work.tokens[ti];
                    acts_ptrs[ti] = cur_q_base + @as(usize, tok) * mailbox.cur_q_stride_u32;
                    scales_ptrs[ti] = cur_s_base + @as(usize, tok) * mailbox.cur_sub_stride_u32;
                }

                var hidden: [mailbox.max_rows][sub_elems]f32 = undefined;
                const row0 = sub * sub_elems;
                if (!act_16 and n_tok == 1) {
                    // Fast 4-row-unrolled sequential pass: 16 gate rows then 16 up rows
                    // (keeps hardware stream prefetcher locked, zero 557 KiB thrashing).
                    var g_buf: [sub_elems]f32 = undefined;
                    var u_buf: [sub_elems]f32 = undefined;
                    comptime std.debug.assert(sub_elems == 16);
                    inline for (0..4) |grp| {
                        const g4 = dotRowIq4XsSoa1x4(d_model, gate_base + (row0 + grp * 4) * gate_row_b, gate_row_b, acts_ptrs[0], scales_ptrs[0]);
                        inline for (0..4) |k| g_buf[grp * 4 + k] = g4[k];
                    }
                    inline for (0..4) |grp| {
                        const up4 = dotRowIq4XsSoa1x4(d_model, up_base + (row0 + grp * 4) * up_row_b, up_row_b, acts_ptrs[0], scales_ptrs[0]);
                        inline for (0..4) |k| u_buf[grp * 4 + k] = up4[k];
                    }
                    for (0..sub_elems) |r_off| {
                        const gv = g_buf[r_off];
                        hidden[0][r_off] = (gv * fastSigmoid(gv)) * u_buf[r_off];
                    }
                } else {
                    var g_buf: [sub_elems][mailbox.max_rows]f32 = undefined;
                    var u_buf: [sub_elems][mailbox.max_rows]f32 = undefined;
                    for (0..sub_elems) |r_off| {
                        dotRowIq4XsSoaMulti(d_model, mailbox.max_rows, gate_base + (row0 + r_off) * gate_row_b, n_tok, acts_ptrs, scales_ptrs, act_16, &g_buf[r_off]);
                    }
                    for (0..sub_elems) |r_off| {
                        dotRowIq4XsSoaMulti(d_model, mailbox.max_rows, up_base + (row0 + r_off) * up_row_b, n_tok, acts_ptrs, scales_ptrs, act_16, &u_buf[r_off]);
                    }
                    for (0..sub_elems) |r_off| {
                        for (0..n_tok) |ti| {
                            const gv = g_buf[r_off][ti];
                            hidden[ti][r_off] = (gv * fastSigmoid(gv)) * u_buf[r_off][ti];
                        }
                    }
                }

                for (0..n_tok) |ti| {
                    quant.act.quantizeSub(
                        quant.rows.act_order,
                        &hidden[ti],
                        self.scratch.hq[u][ti][sub * act_words ..],
                        &self.scratch.hs[u][ti][sub],
                        &self.scratch.hn[u][ti][sub],
                    );
                }
            }
        }

        fn runStageB(self: *Self, tid: usize, nw: usize) void {
            const col_start = (tid * d_model) / nw;
            const col_end = ((tid + 1) * d_model) / nw;
            if (col_start >= col_end) return;

            const mb = self.mailbox_u32;
            const out_base: [*]f32 = @ptrCast(mb + mailbox.out_u32);
            const live = self.job_live_rows;
            const cold_mask = self.job_cold_mask;

            // Zero this worker's output stripe for active cold tokens.
            for (0..live) |tok| {
                if ((cold_mask & (@as(u32, 1) << @intCast(tok))) != 0) {
                    @memset(out_base[tok * mailbox.max_d_model + col_start ..][0 .. col_end - col_start], 0.0);
                }
            }

            const n_uniq = self.job_n_uniq;
            if (n_uniq == 0 or self.job_layer >= nl) return;
            const act_16 = self.job_act_bits_16;

            for (0..n_uniq) |u| {
                const work = &self.job_work[u];
                const n_tok: usize = work.n_tok;
                const key = @as(usize, self.job_layer) * ne + work.expert_id;
                const down_base = self.host_mirror_ptr + key * slot_b + gate_b + up_b;

                var acts_ptrs: [mailbox.max_rows][*]const u32 = undefined;
                var scales_ptrs: [mailbox.max_rows][*]const f32 = undefined;
                var sums_ptrs: [mailbox.max_rows][*]const i32 = undefined;
                for (0..n_tok) |ti| {
                    acts_ptrs[ti] = &self.scratch.hq[u][ti];
                    scales_ptrs[ti] = &self.scratch.hs[u][ti];
                    sums_ptrs[ti] = &self.scratch.hn[u][ti];
                }

                var col = col_start;
                if (!act_16 and n_tok == 1) {
                    const prep = prepareQ4KAct8(d_ff, acts_ptrs[0], scales_ptrs[0], sums_ptrs[0]);
                    const tok: usize = work.tokens[0];
                    const wt = work.weights[0];
                    const out_row = out_base + tok * mailbox.max_d_model;
                    while (col + 4 <= col_end) : (col += 4) {
                        const d4 = dotRowQ4KSoa1x4(d_ff, down_base + col * down_row_b, down_row_b, &prep);
                        inline for (0..4) |k| {
                            out_row[col + k] = @mulAdd(f32, d4[k], wt, out_row[col + k]);
                        }
                    }
                    while (col < col_end) : (col += 1) {
                        var dots: [mailbox.max_rows]f32 = undefined;
                        dotRowQ4KSoaMulti(d_ff, mailbox.max_rows, down_base + col * down_row_b, 1, acts_ptrs, scales_ptrs, sums_ptrs, false, &dots);
                        out_row[col] = @mulAdd(f32, dots[0], wt, out_row[col]);
                    }
                } else {
                    while (col < col_end) : (col += 1) {
                        var dots: [mailbox.max_rows]f32 = undefined;
                        dotRowQ4KSoaMulti(d_ff, mailbox.max_rows, down_base + col * down_row_b, n_tok, acts_ptrs, scales_ptrs, sums_ptrs, act_16, &dots);
                        for (0..n_tok) |ti| {
                            const tok: usize = work.tokens[ti];
                            const dst = &out_base[tok * mailbox.max_d_model + col];
                            dst.* = @mulAdd(f32, dots[ti], work.weights[ti], dst.*);
                        }
                    }
                }
            }
        }
    };
}

/// Default `CpuMoePool` specialization (`spec.default`, Qwen4-35B-A3B).
pub const CpuMoePool = Pool(spec_mod.default);

// ---- Unit Tests -------------------------------------------------------------

test "AVX2 IQ4_XS SoA dot matches quant.iq4.dotRowXs across multi-row activations" {
    const elems = 2048;
    const n_blocks = elems / quant.iq4.xs_block_elems;
    const row_bytes = n_blocks * quant.iq4.xs_block_bytes;

    var prng: std.Random.DefaultPrng = .init(0x117_0001);
    const rng = prng.random();

    var raw_row: [row_bytes]u8 = undefined;
    rng.bytes(&raw_row);
    // Keep F16 scales finite and moderate in every 136-byte block.
    for (0..n_blocks) |b| {
        const d_f16: f16 = @floatCast((rng.float(f32) - 0.5) * 0.05);
        std.mem.writeInt(u16, raw_row[b * 136 ..][0..2], @bitCast(d_f16), .little);
    }
    var repacked: [row_bytes]u8 align(16) = undefined;
    quant.iq4.repackRowXs(&raw_row, &repacked);

    const subs = elems / quant.act.sub_elems;
    var acts: [3][subs * quant.act.words]u32 = undefined;
    var scales: [3][subs]f32 = undefined;
    var sums: [3][subs]i32 = undefined;
    for (0..3) |t| {
        var x: [elems]f32 = undefined;
        for (&x) |*v| v.* = rng.floatNorm(f32) * 0.75;
        for (0..subs) |s| {
            quant.act.quantizeSub(.natural, x[s * quant.act.sub_elems ..], acts[t][s * quant.act.words ..], &scales[t][s], &sums[t][s]);
        }
    }

    const acts_ptrs: [3][*]const u32 = .{ &acts[0], &acts[1], &acts[2] };
    const scales_ptrs: [3][*]const f32 = .{ &scales[0], &scales[1], &scales[2] };
    var got: [3]f32 = undefined;
    dotRowIq4XsSoaMulti(elems, 3, &repacked, 3, acts_ptrs, scales_ptrs, quant.act.bits == 16, &got);

    const rep_ptr: [*]const u8 = &repacked;
    for (0..3) |t| {
        const want = quant.iq4.dotRowXs(rep_ptr, elems, acts_ptrs[t], scales_ptrs[t]);
        try std.testing.expectApproxEqRel(want, got[t], 1e-5);
    }

    if (comptime quant.act.bits == 8) {
        var rep4: [4 * row_bytes]u8 align(16) = undefined;
        for (0..4) |k| @memcpy(rep4[k * row_bytes ..][0..row_bytes], &repacked);
        const got4 = dotRowIq4XsSoa1x4(elems, &rep4, row_bytes, acts_ptrs[0], scales_ptrs[0]);
        const want0 = quant.iq4.dotRowXs(rep_ptr, elems, acts_ptrs[0], scales_ptrs[0]);
        for (0..4) |k| try std.testing.expectApproxEqRel(want0, got4[k], 1e-5);
    }
}

test "AVX2 Q4_K SoA dot matches quant.k_quants.dotRowQ4 across multi-row activations" {
    const elems = 512;
    const n_blocks = elems / quant.k_quants.block_elems;
    const row_bytes = n_blocks * quant.k_quants.q4_block_bytes;

    var prng: std.Random.DefaultPrng = .init(0x117_0002);
    const rng = prng.random();

    var w_f32: [elems]f32 = undefined;
    for (&w_f32) |*v| v.* = rng.floatNorm(f32) * 0.08;
    var repacked: [row_bytes]u8 align(16) = undefined;
    quant.k_quants.quantizeRowToSoaQ4(&w_f32, &repacked);

    const subs = elems / quant.act.sub_elems;
    var acts: [3][subs * quant.act.words]u32 = undefined;
    var scales: [3][subs]f32 = undefined;
    var sums: [3][subs]i32 = undefined;
    for (0..3) |t| {
        var x: [elems]f32 = undefined;
        for (&x) |*v| v.* = rng.floatNorm(f32) * 0.6;
        for (0..subs) |s| {
            quant.act.quantizeSub(.natural, x[s * quant.act.sub_elems ..], acts[t][s * quant.act.words ..], &scales[t][s], &sums[t][s]);
        }
    }

    const acts_ptrs: [3][*]const u32 = .{ &acts[0], &acts[1], &acts[2] };
    const scales_ptrs: [3][*]const f32 = .{ &scales[0], &scales[1], &scales[2] };
    const sums_ptrs: [3][*]const i32 = .{ &sums[0], &sums[1], &sums[2] };
    var got: [3]f32 = undefined;
    dotRowQ4KSoaMulti(elems, 3, &repacked, 3, acts_ptrs, scales_ptrs, sums_ptrs, quant.act.bits == 16, &got);

    const rep_ptr: [*]const u8 = &repacked;
    for (0..3) |t| {
        const want = quant.k_quants.dotRowQ4(rep_ptr, elems, acts_ptrs[t], scales_ptrs[t], sums_ptrs[t]);
        try std.testing.expectApproxEqRel(want, got[t], 1e-5);
    }

    if (comptime quant.act.bits == 8) {
        var rep4: [4 * row_bytes]u8 align(16) = undefined;
        for (0..4) |k| @memcpy(rep4[k * row_bytes ..][0..row_bytes], &repacked);
        const prep = prepareQ4KAct8(elems, acts_ptrs[0], scales_ptrs[0], sums_ptrs[0]);
        const got4 = dotRowQ4KSoa1x4(elems, &rep4, row_bytes, &prep);
        const want0 = quant.k_quants.dotRowQ4(rep_ptr, elems, acts_ptrs[0], scales_ptrs[0], sums_ptrs[0]);
        for (0..4) |k| try std.testing.expectApproxEqRel(want0, got4[k], 1e-5);
    }
}

test "AVX2 MXFP4 256-bit dot matches exact E2M1 x E8M0 scalar reference" {
    const n_blocks = 24; // 768 elems (NemoChonk expert_latent_dim)
    var prng: std.Random.DefaultPrng = .init(0x117_0003);
    const rng = prng.random();

    var qs: [n_blocks * 16]u8 = undefined;
    var e8m0: [n_blocks]u8 = undefined;
    var x_i8: [n_blocks * 32]i8 = undefined;
    var x_sc: [n_blocks]f32 = undefined;
    rng.bytes(&qs);
    for (&e8m0) |*e| e.* = 120 + rng.uintLessThan(u8, 12);
    for (&x_i8) |*x| x.* = @intCast(rng.intRangeAtMost(i16, -127, 127));
    for (&x_sc) |*s| s.* = rng.float(f32) * 0.05;

    var want: f32 = 0.0;
    for (0..n_blocks) |b| {
        const w_sc: f32 = @bitCast(@as(u32, e8m0[b]) << 23);
        var bsum: f32 = 0.0;
        for (0..16) |j| {
            const byte = qs[b * 16 + j];
            const w_lo = @as(f32, @floatFromInt(mxfp4_x2_lut_16[byte & 0x0f])) * 0.5;
            const w_hi = @as(f32, @floatFromInt(mxfp4_x2_lut_16[byte >> 4])) * 0.5;
            bsum += w_lo * @as(f32, @floatFromInt(x_i8[b * 32 + 2 * j]));
            bsum += w_hi * @as(f32, @floatFromInt(x_i8[b * 32 + 2 * j + 1]));
        }
        want += bsum * w_sc * x_sc[b];
    }

    const got = dotRowMxfp4(&qs, &e8m0, &x_i8, &x_sc);
    try std.testing.expectApproxEqAbs(want, got, 1e-3);
}
