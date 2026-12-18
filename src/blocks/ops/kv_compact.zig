//! Reusable `RHT256` / `RHT128` Walsh-Hadamard transforms, `SealKV` (`Q4_1 + Sink16`)
//! and `Q8_0` KV-cache writers, and Split-K FlashDecoding attention & reduction
//! primitives (`#124`).

const std = @import("std");
const builtin = @import("builtin");

/// Default `SealKV` `RHT256` LCG seed (`"SEALKV"`, matches `src/blocks/qwen4/sealkv.zig`).
pub const sealkv_seed: u32 = 0x5E41_4B56;
/// Default Vision `RHT128` LCG seed (`"VISN"`, matches `src/vision/kernels.zig`).
pub const vision_rht128_seed: u32 = 0x5649_534E;
/// Bytes per `SealKV` `Q4_1` 256-dim head (`128 B` nibbles + `8 x (f16 scale, f16 min)`).
pub const q4_row_bytes: usize = 160;
/// Byte offset of the 8 packed `(f16 scale, f16 min)` pairs inside a 160-byte `Q4_1` head.
pub const q4_params_off: usize = 128;
/// Bytes per `Q8_0` 256-dim head (`256 x i8` + `8 x f16` block-32 scales, 16-byte aligned).
pub const q8_row_bytes: usize = 272;

const inv_sqrt_256: f32 = 1.0 / 16.0;
const inv_sqrt_128: f32 = 1.0 / @sqrt(128.0);

/// Inclusive-exclusive `[start, end)` token range assigned to one Split-K CTA.
pub const SplitRange = struct {
    /// First step index processed by this split.
    start: u32,
    /// One-past-the-last step index processed by this split.
    end: u32,
};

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

inline fn f16ToF32(bits: u16) f32 {
    return @as(f32, @as(f16, @bitCast(bits)));
}

inline fn quantF32ToI8(v: f32, inv_scale: f32) i8 {
    const c = @max(-127.0, @min(127.0, @round(v * inv_scale)));
    return @intFromFloat(c);
}

/// Generates packed 1-bit-per-element deterministic RHT diagonal sign masks (`1` iff `-1.0`).
pub fn rhtSignMasks(comptime dim: u32, comptime seed: u32) [dim / 8]u8 {
    comptime std.debug.assert(dim % 8 == 0);
    var out: [dim / 8]u8 = @splat(0);
    var state: u32 = seed;
    for (0..dim) |d| {
        state = state *% 1664525 +% 1013904223;
        if ((state >> 31) != 0) {
            out[d >> 3] |= @as(u8, 1) << @as(u3, @intCast(d & 7));
        }
    }
    return out;
}

/// In-register 4-point unnormalized Walsh-Hadamard transform (2 stages).
pub inline fn fwht4(v: *[4]f32) void {
    const a0 = v[0] + v[1];
    const a1 = v[0] - v[1];
    const a2 = v[2] + v[3];
    const a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
}

/// In-register 8-point unnormalized Walsh-Hadamard transform (3 stages).
pub inline fn fwht8(v: *[8]f32) void {
    inline for (0..4) |i| {
        const a = v[2 * i];
        const b = v[2 * i + 1];
        v[2 * i] = a + b;
        v[2 * i + 1] = a - b;
    }
    inline for (0..2) |grp| {
        const base = grp * 4;
        inline for (0..2) |j| {
            const a = v[base + j];
            const b = v[base + j + 2];
            v[base + j] = a + b;
            v[base + j + 2] = a - b;
        }
    }
    inline for (0..4) |j| {
        const a = v[j];
        const b = v[j + 4];
        v[j] = a + b;
        v[j + 4] = a - b;
    }
}

/// Warp-level 128-point unnormalized FWHT (`32` lanes × `4` contiguous elems/lane, zero SMEM).
pub inline fn fwht128Warp(v: *[4]f32, lane: u32) void {
    fwht4(v);
    comptime var mask: u32 = 1;
    inline while (mask < 32) : (mask *= 2) {
        const s: f32 = if ((lane & mask) != 0) -1.0 else 1.0;
        inline for (0..4) |i| {
            const peer = shflBflyF32(v[i], mask);
            v[i] = @mulAdd(f32, s, v[i], peer);
        }
    }
}

/// Warp-level 256-point unnormalized FWHT (`32` lanes × `8` contiguous elems/lane, zero SMEM).
pub inline fn fwht256Warp(v: *[8]f32, lane: u32) void {
    fwht8(v);
    comptime var mask: u32 = 1;
    inline while (mask < 32) : (mask *= 2) {
        const s: f32 = if ((lane & mask) != 0) -1.0 else 1.0;
        inline for (0..8) |i| {
            const peer = shflBflyF32(v[i], mask);
            v[i] = @mulAdd(f32, s, v[i], peer);
        }
    }
}

/// Forward `RHT128` (`H_128 D / sqrt(128)`) across a 32-lane warp (4 contiguous dims/lane).
pub inline fn rht128Warp(comptime seed: u32, v: *[4]f32, lane: u32) void {
    const masks = comptime rhtSignMasks(128, seed);
    const sm: u32 = @as(u32, masks[lane >> 1]) >> @as(u5, @intCast((lane & 1) * 4));
    inline for (0..4) |i| {
        const flip: u32 = ((sm >> @as(u5, @intCast(i))) & 1) << 31;
        v[i] = @bitCast(@as(u32, @bitCast(v[i])) ^ flip);
    }
    fwht128Warp(v, lane);
    inline for (0..4) |i| v[i] *= inv_sqrt_128;
}

/// Inverse `RHT128` (`D H_128 / sqrt(128)`) across a 32-lane warp (4 contiguous dims/lane).
pub inline fn invRht128Warp(comptime seed: u32, v: *[4]f32, lane: u32) void {
    const masks = comptime rhtSignMasks(128, seed);
    fwht128Warp(v, lane);
    const sm: u32 = @as(u32, masks[lane >> 1]) >> @as(u5, @intCast((lane & 1) * 4));
    inline for (0..4) |i| {
        const scaled = v[i] * inv_sqrt_128;
        const flip: u32 = ((sm >> @as(u5, @intCast(i))) & 1) << 31;
        v[i] = @bitCast(@as(u32, @bitCast(scaled)) ^ flip);
    }
}

/// Forward `RHT256` (`H_256 D / 16`) across a 32-lane warp (8 contiguous dims/lane).
pub inline fn rht256Warp(comptime seed: u32, v: *[8]f32, lane: u32) void {
    const masks = comptime rhtSignMasks(256, seed);
    const sm: u32 = masks[lane];
    inline for (0..8) |i| {
        const flip: u32 = ((sm >> @as(u5, @intCast(i))) & 1) << 31;
        v[i] = @bitCast(@as(u32, @bitCast(v[i])) ^ flip);
    }
    fwht256Warp(v, lane);
    inline for (0..8) |i| v[i] *= inv_sqrt_256;
}

/// Inverse `RHT256` (`D H_256 / 16`) across a 32-lane warp (8 contiguous dims/lane).
pub inline fn invRht256Warp(comptime seed: u32, v: *[8]f32, lane: u32) void {
    const masks = comptime rhtSignMasks(256, seed);
    fwht256Warp(v, lane);
    const sm: u32 = masks[lane];
    inline for (0..8) |i| {
        const scaled = v[i] * inv_sqrt_256;
        const flip: u32 = ((sm >> @as(u5, @intCast(i))) & 1) << 31;
        v[i] = @bitCast(@as(u32, @bitCast(scaled)) ^ flip);
    }
}

/// CPU/reference in-place unnormalized FWHT for any power-of-2 dimension `dim`.
pub fn fwhtCpuInPlace(comptime dim: u32, v: *[dim]f32) void {
    comptime std.debug.assert(dim >= 2 and (dim & (dim - 1)) == 0);
    var step: usize = 1;
    while (step < dim) : (step *= 2) {
        var base: usize = 0;
        while (base < dim) : (base += step * 2) {
            for (0..step) |j| {
                const a = v[base + j];
                const b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
        }
    }
}

/// CPU/reference forward `RHT_dim` (`H_dim D / sqrt(dim)`) in place.
pub fn rhtCpu(comptime dim: u32, comptime seed: u32, v: *[dim]f32) void {
    const masks = comptime rhtSignMasks(dim, seed);
    const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    for (0..dim) |d| {
        if (((masks[d >> 3] >> @as(u3, @intCast(d & 7))) & 1) != 0) v[d] = -v[d];
    }
    fwhtCpuInPlace(dim, v);
    for (0..dim) |d| v[d] *= inv_sqrt;
}

/// CPU/reference inverse `RHT_dim` (`D H_dim / sqrt(dim)`) in place.
pub fn invRhtCpu(comptime dim: u32, comptime seed: u32, v: *[dim]f32) void {
    const masks = comptime rhtSignMasks(dim, seed);
    const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    fwhtCpuInPlace(dim, v);
    for (0..dim) |d| {
        const neg = ((masks[d >> 3] >> @as(u3, @intCast(d & 7))) & 1) != 0;
        v[d] = if (neg) -(v[d] * inv_sqrt) else (v[d] * inv_sqrt);
    }
}

/// Packs two `f16` scalars `(lo, hi)` into one `u32`.
pub inline fn packF16Pair(lo: f16, hi: f16) u32 {
    const lo_b: u32 = @as(u16, @bitCast(lo));
    const hi_b: u32 = @as(u16, @bitCast(hi));
    return lo_b | (hi_b << 16);
}

/// Quantizes `val` into an unsigned 4-bit nibble `[0..15]` for asymmetric `Q4_1`.
pub inline fn quantU4(val: f32, xmin: f32, inv_scale: f32) u32 {
    const clamped = @max(0.0, @min(15.0, @round((val - xmin) * inv_scale)));
    return @intFromFloat(clamped);
}

/// Rotates one 256-dim vector via `RHT256` in a 32-lane warp, optionally writes
/// rotated F32 into `sink_dst` (`Sink16`), and quantizes/stores `160 B` `Q4_1` into `dst_q4`.
pub inline fn writeSealKvHeadWarp(
    comptime seed: u32,
    src: [*]const f32,
    dst_q4: [*]u8,
    sink_dst: ?[*]f32,
    lane: u32,
) void {
    @setFloatMode(.optimized);
    const sp = src + @as(usize, lane) * 8;
    const v0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sp))).*;
    const v1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sp + 4))).*;
    var v: [8]f32 = .{ v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3] };

    rht256Warp(seed, &v, lane);

    if (sink_dst) |sd| {
        const dst_s = sd + @as(usize, lane) * 8;
        @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(dst_s))).* = .{ v[0], v[1], v[2], v[3] };
        @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(dst_s + 4))).* = .{ v[4], v[5], v[6], v[7] };
    }

    var lmin: f32 = v[0];
    var lmax: f32 = v[0];
    inline for (1..8) |i| {
        lmin = @min(lmin, v[i]);
        lmax = @max(lmax, v[i]);
    }
    var bmin = @min(lmin, shflBflyF32(lmin, 1));
    bmin = @min(bmin, shflBflyF32(bmin, 2));
    var bmax = @max(lmax, shflBflyF32(lmax, 1));
    bmax = @max(bmax, shflBflyF32(bmax, 2));

    const bmin_f16: f16 = @floatCast(bmin);
    const bmin_q: f32 = @floatCast(bmin_f16);
    const span = @max(bmax - bmin_q, 0.0);
    const scale_f16: f16 = @floatCast(span * (1.0 / 15.0));
    const scale_q: f32 = @floatCast(scale_f16);
    const inv_s: f32 = if (scale_q > 0.0) 1.0 / scale_q else 0.0;

    var word: u32 = 0;
    inline for (0..8) |i| {
        word |= quantU4(v[i], bmin_q, inv_s) << @as(u5, @intCast(i * 4));
    }

    const words_ptr: [*]align(4) u32 = @ptrCast(@alignCast(dst_q4));
    words_ptr[lane] = word;
    if ((lane & 3) == 0) {
        const params_ptr: [*]align(4) u32 = @ptrCast(@alignCast(dst_q4 + q4_params_off));
        params_ptr[lane >> 2] = packF16Pair(scale_f16, bmin_f16);
    }
}

/// One warp-per-head online-softmax step over token `t` in `SealKV` (`RHT256 + Q4_1 + Sink16`).
pub inline fn sealkvAttnStepWarp(
    qv: *const [8]f32,
    q_sum: f32,
    t: u32,
    lane: u32,
    k_cache: [*]const u8,
    v_cache: [*]const u8,
    sink_k: [*]const f32,
    sink_v: [*]const f32,
    sink_tokens: u32,
    m_max: *f32,
    l_sum: *f32,
    acc: *[8]f32,
) void {
    if (t < sink_tokens) {
        const sk_ptr = sink_k + @as(usize, t) * 256 + @as(usize, lane) * 8;
        const sv_ptr = sink_v + @as(usize, t) * 256 + @as(usize, lane) * 8;
        const sk0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sk_ptr))).*;
        const sk1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sk_ptr + 4))).*;
        const sv0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sv_ptr))).*;
        const sv1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(sv_ptr + 4))).*;
        var dot: f32 = 0.0;
        inline for (0..4) |i| {
            dot = @mulAdd(f32, qv[i], sk0[i], dot);
            dot = @mulAdd(f32, qv[4 + i], sk1[i], dot);
        }
        const score = warpSum(dot);
        const new_max = @max(m_max.*, score);
        const alpha = fastExp(m_max.* - new_max);
        const p = fastExp(score - new_max);
        inline for (0..4) |i| {
            acc[i] = @mulAdd(f32, acc[i], alpha, p * sv0[i]);
            acc[4 + i] = @mulAdd(f32, acc[4 + i], alpha, p * sv1[i]);
        }
        l_sum.* = @mulAdd(f32, l_sum.*, alpha, p);
        m_max.* = new_max;
    } else {
        const row_off = @as(usize, t) * q4_row_bytes;
        const kr = k_cache + row_off;
        const vr = v_cache + row_off;
        const k_words: [*]align(4) const u32 = @ptrCast(@alignCast(kr));
        const k_params: [*]align(4) const u32 = @ptrCast(@alignCast(kr + q4_params_off));
        const v_words: [*]align(4) const u32 = @ptrCast(@alignCast(vr));
        const v_params: [*]align(4) const u32 = @ptrCast(@alignCast(vr + q4_params_off));

        const kw = k_words[lane];
        const kp = k_params[lane >> 2];
        const k_scale = f16ToF32(@truncate(kp));
        const k_min = f16ToF32(@truncate(kp >> 16));

        var q_dot: f32 = 0.0;
        inline for (0..8) |i| {
            const nib: f32 = @floatFromInt((kw >> @as(u5, @intCast(i * 4))) & 0xF);
            q_dot = @mulAdd(f32, qv[i], nib, q_dot);
        }
        const score = warpSum(@mulAdd(f32, q_dot, k_scale, q_sum * k_min));

        const vw = v_words[lane];
        const vp = v_params[lane >> 2];
        const v_scale = f16ToF32(@truncate(vp));
        const v_min = f16ToF32(@truncate(vp >> 16));

        const new_max = @max(m_max.*, score);
        const alpha = fastExp(m_max.* - new_max);
        const p = fastExp(score - new_max);
        const ps = p * v_scale;
        const pm = p * v_min;
        inline for (0..8) |i| {
            const nib: f32 = @floatFromInt((vw >> @as(u5, @intCast(i * 4))) & 0xF);
            acc[i] = @mulAdd(f32, ps, nib, @mulAdd(f32, acc[i], alpha, pm));
        }
        l_sum.* = @mulAdd(f32, l_sum.*, alpha, p);
        m_max.* = new_max;
    }
}

/// Split-K FlashDecoding Stage 2 reduction in the rotated `SealKV` domain followed
/// by a single in-register `invRht256Warp` unrotation across the 32-lane warp.
pub inline fn sealkvReduceWarp(
    comptime n_splits: u32,
    comptime seed: u32,
    part_o: [*]const f32,
    part_m: [*]const f32,
    part_l: [*]const f32,
    base_slot: usize,
    lane: u32,
) [8]f32 {
    @setFloatMode(.optimized);
    var g_max: f32 = -1e30;
    inline for (0..n_splits) |s| {
        const l = part_l[base_slot + s];
        if (l > 0.0) {
            const m = part_m[base_slot + s];
            if (m > g_max) g_max = m;
        }
    }

    var total_l: f32 = 0.0;
    var total_o: [8]f32 = @splat(0.0);
    inline for (0..n_splits) |s| {
        const l = part_l[base_slot + s];
        if (l > 0.0) {
            const w = fastExp(part_m[base_slot + s] - g_max);
            total_l = @mulAdd(f32, w, l, total_l);
            const src = part_o + (base_slot + s) * 256 + @as(usize, lane) * 8;
            const p0: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(src))).*;
            const p1: [4]f32 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(src + 4))).*;
            inline for (0..4) |i| {
                total_o[i] = @mulAdd(f32, w, p0[i], total_o[i]);
                total_o[4 + i] = @mulAdd(f32, w, p1[i], total_o[4 + i]);
            }
        }
    }

    const inv_l = if (total_l > 0.0) 1.0 / total_l else 0.0;
    inline for (0..8) |i| total_o[i] *= inv_l;
    invRht256Warp(seed, &total_o, lane);
    return total_o;
}

/// Quantizes and writes one 256-dim FP32 vector into a compact `272 B` `Q8_0` KV row
/// (`256 x i8` + `8 x f16` scales) using `256` threads (`8` warps × `32` elems).
pub inline fn writeQ8KvHead256(src: [*]const f32, dst_q8: [*]u8, tid: u32) void {
    const lane = tid & 31;
    const warp = tid >> 5;
    const val = src[tid];
    const amax = warpMax(@abs(val));
    const sc = amax * (1.0 / 127.0);
    const inv = if (sc > 0.0) 1.0 / sc else 0.0;
    const q = quantF32ToI8(val, inv);

    dst_q8[tid] = @bitCast(q);
    if (lane == 0) {
        const scales: [*]u16 = @ptrCast(@alignCast(dst_q8 + 256));
        const sc_f16: f16 = @floatCast(sc);
        scales[warp] = @bitCast(sc_f16);
    }
}

/// Dequantizes element `tid` (`0..255`) from a `272 B` `Q8_0` KV row.
pub inline fn loadQ8KvElem(row_ptr: [*]const u8, tid: u32) f32 {
    const scales: [*]const u16 = @ptrCast(@alignCast(row_ptr + 256));
    return @as(f32, @floatFromInt(@as(i8, @bitCast(row_ptr[tid])))) * f16ToF32(scales[tid >> 5]);
}

/// Computes the half-open `[start, end)` step interval for Split-K FlashDecoding.
pub inline fn splitRange(total_steps: u32, split: u32, comptime n_splits: u32) SplitRange {
    const chunk: u32 = (total_steps + n_splits - 1) / n_splits;
    const start: u32 = split * chunk;
    const end: u32 = @as(u32, @min(start + chunk, total_steps));
    return .{ .start = start, .end = end };
}

/// Single-scalar online-softmax update for 1-thread-per-dim FlashDecoding loops.
pub inline fn flashOnlineUpdate(score: f32, vt: f32, m_max: *f32, l_sum: *f32, acc: *f32) void {
    const new_max = @max(m_max.*, score);
    const alpha = fastExp(m_max.* - new_max);
    const p = fastExp(score - new_max);
    acc.* = @mulAdd(f32, acc.*, alpha, p * vt);
    l_sum.* = @mulAdd(f32, l_sum.*, alpha, p);
    m_max.* = new_max;
}

/// Exact log-sum-exp Split-K Stage 2 combine for 1-thread-per-dim FlashDecoding.
pub inline fn flashReduceScalar(
    comptime n_splits: u32,
    part_o: [*]const f32,
    part_m: [*]const f32,
    part_l: [*]const f32,
    base_slot: usize,
    comptime head_dim: u32,
    tid: u32,
) f32 {
    @setFloatMode(.optimized);
    var g_max: f32 = -1e30;
    inline for (0..n_splits) |s| {
        const l = part_l[base_slot + s];
        if (l > 0.0) {
            const m = part_m[base_slot + s];
            if (m > g_max) g_max = m;
        }
    }

    var total_l: f32 = 0.0;
    var total_o: f32 = 0.0;
    inline for (0..n_splits) |s| {
        const l = part_l[base_slot + s];
        if (l > 0.0) {
            const w = fastExp(part_m[base_slot + s] - g_max);
            total_l = @mulAdd(f32, w, l, total_l);
            total_o = @mulAdd(f32, w, part_o[(base_slot + s) * head_dim + tid], total_o);
        }
    }

    const inv_l = if (total_l > 0.0) 1.0 / total_l else 0.0;
    return total_o * inv_l;
}

test "RHT256 and RHT128 are orthogonal and exact self-inverses" {
    var prng: std.Random.DefaultPrng = .init(0x20261218);
    const rng = prng.random();

    // 1. RHT256 (SealKV seed)
    var q256: [256]f32 = undefined;
    var k256: [256]f32 = undefined;
    for (&q256, &k256) |*qv, *kv| {
        qv.* = rng.floatNorm(f32);
        kv.* = rng.floatNorm(f32);
    }
    var dot256: f64 = 0.0;
    for (q256, k256) |a, b| dot256 += @as(f64, a) * @as(f64, b);
    var qr256 = q256;
    var kr256 = k256;
    rhtCpu(256, sealkv_seed, &qr256);
    rhtCpu(256, sealkv_seed, &kr256);
    var dot256_r: f64 = 0.0;
    for (qr256, kr256) |a, b| dot256_r += @as(f64, a) * @as(f64, b);
    try std.testing.expectApproxEqAbs(dot256, dot256_r, 1e-4);
    invRhtCpu(256, sealkv_seed, &qr256);
    for (q256, qr256) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);

    // 2. RHT128 (Vision seed)
    var q128: [128]f32 = undefined;
    for (&q128) |*qv| qv.* = rng.floatNorm(f32);
    var qr128 = q128;
    rhtCpu(128, vision_rht128_seed, &qr128);
    invRhtCpu(128, vision_rht128_seed, &qr128);
    for (q128, qr128) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
}

test "splitRange and flashReduceScalar match exact global softmax" {
    for ([_]u32{ 1, 5, 8, 17, 2048 }) |tot| {
        var covered: u32 = 0;
        for (0..8) |s| {
            const r = splitRange(tot, @intCast(s), 8);
            if (r.start < r.end) {
                try std.testing.expectEqual(covered, r.start);
                covered = r.end;
            }
        }
        try std.testing.expectEqual(tot, covered);
    }

    const scores = [_]f32{ -1.2, 3.4, 0.5, -0.7, 2.9, 1.1, 4.2, -2.0 };
    const vals = [_]f32{ 1.0, -2.0, 3.5, 0.25, -1.5, 4.0, 2.2, -0.8 };
    var part_o: [4]f32 = @splat(0.0);
    var part_m: [4]f32 = @splat(-1e30);
    var part_l: [4]f32 = @splat(0.0);
    for (0..4) |s| {
        const r = splitRange(scores.len, @intCast(s), 4);
        var step = r.start;
        while (step < r.end) : (step += 1) {
            flashOnlineUpdate(scores[step], vals[step], &part_m[s], &part_l[s], &part_o[s]);
        }
    }
    const got = flashReduceScalar(4, &part_o, &part_m, &part_l, 0, 1, 0);

    var gmax: f32 = -1e30;
    for (scores) |sc| gmax = @max(gmax, sc);
    var denom: f32 = 0.0;
    var num: f32 = 0.0;
    for (scores, vals) |sc, v| {
        const w = @exp(sc - gmax);
        denom += w;
        num += w * v;
    }
    try std.testing.expectApproxEqAbs(num / denom, got, 1e-5);
}
