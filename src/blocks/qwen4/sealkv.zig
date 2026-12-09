//! SealKV-style 4-bit QSA KV compression (`RHT256 + asymmetric q4_1 blk32 +
//! 16-token F16 sink`, 160 B/head = 3.20x smaller than F16, 1.70x smaller than
//! `q8_0`).
//!
//! Orthogonal invariance of the Randomized Hadamard Transform `R = H_256 D`:
//! - `(R q) · (R k) = q · k` -> rotate `Q` and `K` once on entry, ZERO inverse
//!   transform inside FlashDecoding's inner KV loop.
//! - `Σ w_i (R v_i) = R (Σ w_i v_i)` -> accumulate `O_rot` in the rotated
//!   domain inside FlashDecoding, apply `R^-1 = D H_256` ONCE per head in
//!   `qsa_flash_reduce`.
//! - First `sink_tokens = 16` positions are also stored in rotated F16 inside
//!   a tiny VRAM `kv_sink` buffer (32 KiB/layer = 320 KiB total), unifying sink
//!   and quantized cells in the exact same rotated domain with zero PCIe cost.
//!
//! Per-head `q4_1` SoA layout (`160 B`, 16-byte aligned, `head_dim = 256`):
//! - `[0..128)`: 32 x `u32` packed 4-bit unsigned nibbles (`lane l` holds dims
//!   `l*8 .. l*8+7`, nibble `k` at bits `4*k .. 4*k+3`).
//! - `[128..160)`: 8 x `[2]f16` `(scale, min)` pairs, one per 32-element
//!   sub-block (`sub = lane >> 2`).

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");

/// Head dimension handled by `rht256*` and `q4_1` helpers.
pub const head_dim: u32 = 256;
/// Number of initial attention-sink tokens kept in exact rotated F16 in VRAM.
pub const sink_tokens: u32 = 16;
/// Elements per asymmetric `q4_1` sub-block (4 warp lanes x 8 elems/lane).
pub const sub_elems: u32 = 32;
/// Sub-blocks per 256-dim head.
pub const subs_per_head: u32 = head_dim / sub_elems; // 8
/// Byte offset of the 8 `(f16 scale, f16 min)` pairs inside a 160-byte head.
pub const params_offset: usize = head_dim / 2; // 128
/// Total bytes per compressed head (`128 B` nibbles + `32 B` f16x2 params).
pub const head_bytes: usize = params_offset + subs_per_head * 2 * @sizeOf(f16); // 160

/// Deterministic `±1.0` RHT diagonal signs (`D`), identical to `tools/sealkv_sim.py`.
pub const signs: [head_dim]f32 = blk: {
    var out: [head_dim]f32 = undefined;
    var state: u32 = 0x5E41_4B56;
    for (&out) |*dst| {
        state = state *% 1664525 +% 1013904223;
        dst.* = if ((state >> 31) == 0) 1.0 else -1.0;
    }
    break :blk out;
};

const inv_sqrt_256: f32 = 1.0 / 16.0;

/// In-register local 8-point unnormalized Walsh-Hadamard transform (3 stages).
inline fn fwht8(v: *[8]f32) void {
    // Stage 1: stride 1
    inline for (0..4) |i| {
        const a = v[2 * i];
        const b = v[2 * i + 1];
        v[2 * i] = a + b;
        v[2 * i + 1] = a - b;
    }
    // Stage 2: stride 2
    inline for (0..2) |grp| {
        const base = grp * 4;
        inline for (0..2) |j| {
            const a = v[base + j];
            const b = v[base + j + 2];
            v[base + j] = a + b;
            v[base + j + 2] = a - b;
        }
    }
    // Stage 3: stride 4
    inline for (0..4) |j| {
        const a = v[j];
        const b = v[j + 4];
        v[j] = a + b;
        v[j + 4] = a - b;
    }
}

/// Device-only warp 256-point normalized FWHT (`32` lanes x `8` contiguous
/// elements per lane = `lane*8 .. lane*8+7`).
inline fn fwht256WarpBody(v: *[8]f32, lane: u32) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    fwht8(v);
    comptime var mask: u32 = 1;
    inline while (mask < 32) : (mask *= 2) {
        const neg = (lane & mask) != 0;
        const s: f32 = if (neg) -1.0 else 1.0;
        inline for (0..8) |i| {
            const bits: u32 = @bitCast(v[i]);
            const peer_bits = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
                : [out] "=r" (-> u32),
                : [in] "r" (bits),
                  [mask] "r" (mask),
            );
            const peer: f32 = @bitCast(peer_bits);
            v[i] = @mulAdd(f32, s, v[i], peer);
        }
    }
}

/// Forward `RHT256` (`H_256 D`) across a 32-lane warp (8 contiguous dims/lane).
pub inline fn rht256Warp(v: *[8]f32, lane: u32) void {
    const base = lane * 8;
    inline for (0..8) |i| v[i] *= signs[base + i];
    fwht256WarpBody(v, lane);
    inline for (0..8) |i| v[i] *= inv_sqrt_256;
}

/// Inverse `RHT256` (`D H_256`) across a 32-lane warp (8 contiguous dims/lane).
pub inline fn invRht256Warp(v: *[8]f32, lane: u32) void {
    fwht256WarpBody(v, lane);
    const base = lane * 8;
    inline for (0..8) |i| v[i] *= inv_sqrt_256 * signs[base + i];
}

/// CPU/reference 256-point unnormalized FWHT in place.
fn fwht256CpuInPlace(v: *[head_dim]f32) void {
    var step: usize = 1;
    while (step < head_dim) : (step *= 2) {
        var base: usize = 0;
        while (base < head_dim) : (base += step * 2) {
            for (0..step) |j| {
                const a = v[base + j];
                const b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
        }
    }
}

/// CPU/reference forward `RHT256` (`H_256 D`) in place.
pub fn rht256Cpu(v: *[head_dim]f32) void {
    for (0..head_dim) |i| v[i] *= signs[i];
    fwht256CpuInPlace(v);
    for (0..head_dim) |i| v[i] *= inv_sqrt_256;
}

/// CPU/reference inverse `RHT256` (`D H_256`) in place.
pub fn invRht256Cpu(v: *[head_dim]f32) void {
    fwht256CpuInPlace(v);
    for (0..head_dim) |i| v[i] *= inv_sqrt_256 * signs[i];
}

/// Quantizes a float into an unsigned 4-bit nibble `[0..15]`.
pub inline fn quantU4(val: f32, xmin: f32, inv_scale: f32) u32 {
    const clamped = @max(0.0, @min(15.0, @round((val - xmin) * inv_scale)));
    return @intFromFloat(clamped);
}

/// Packs 8 unsigned 4-bit nibbles from `vals` into a single `u32`.
pub inline fn pack8U4(vals: *const [8]f32, xmin: f32, inv_scale: f32) u32 {
    var word: u32 = 0;
    inline for (0..8) |i| {
        word |= quantU4(vals[i], xmin, inv_scale) << @as(u5, @intCast(i * 4));
    }
    return word;
}

/// Packs a pair of `f16` values `(scale, min)` into a `u32`.
pub inline fn packParams(scale: f16, xmin: f16) u32 {
    const s_bits: u32 = @as(u16, @bitCast(scale));
    const m_bits: u32 = @as(u16, @bitCast(xmin));
    return s_bits | (m_bits << 16);
}

/// Unpacks `(scale, min)` as `f32` from a `u32` containing two `f16` values.
pub inline fn unpackParams(raw: u32) struct { scale: f32, min: f32 } {
    const s_f16: f16 = @bitCast(@as(u16, @truncate(raw)));
    const m_f16: f16 = @bitCast(@as(u16, @truncate(raw >> 16)));
    return .{ .scale = @floatCast(s_f16), .min = @floatCast(m_f16) };
}

/// Unpacks 8 unsigned 4-bit nibbles in `word` into `@Vector(8, f16)` using
/// `val = nib * scale + min`.
pub inline fn unpack8ToF16(word: u32, scale: f32, xmin: f32) @Vector(8, f16) {
    var out: @Vector(8, f16) = undefined;
    inline for (0..8) |i| {
        const nib: f32 = @floatFromInt((word >> @as(u5, @intCast(i * 4))) & 0xF);
        out[i] = @floatCast(@mulAdd(f32, nib, scale, xmin));
    }
    return out;
}

/// Quantizes and stores one warp's 256-dim rotated head (`8` elems/lane in `v`)
/// into a 160-byte `q4_1` head buffer (device-only).
pub inline fn storeQ4HeadWarp(v: *const [8]f32, head_ptr: anytype, lane: u32) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    var lmin: f32 = v[0];
    var lmax: f32 = v[0];
    inline for (1..8) |i| {
        lmin = @min(lmin, v[i]);
        lmax = @max(lmax, v[i]);
    }
    const bmin_f16: f16 = @floatCast(quant.group.warpMin(4, lmin));
    const bmin: f32 = @floatCast(bmin_f16);
    const bmax = quant.group.warpMax(4, lmax);
    const span = @max(bmax - bmin, 0.0);
    const scale_f16: f16 = @floatCast(span * (1.0 / 15.0));
    const scale: f32 = @floatCast(scale_f16);
    const inv_s: f32 = if (scale > 0.0) 1.0 / scale else 0.0;
    const word = pack8U4(v, bmin, inv_s);

    const space = comptime @typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic;
    const words_ptr: [*]align(4) addrspace(space) u32 = @ptrCast(@alignCast(head_ptr));
    words_ptr[lane] = word;
    if ((lane & 3) == 0) {
        const params_ptr: [*]align(4) addrspace(space) u32 = @ptrCast(@alignCast(head_ptr + params_offset));
        params_ptr[lane >> 2] = packParams(scale_f16, bmin_f16);
    }
}

/// Quantizes and stores a full 256-dim rotated head into a 160-byte `q4_1` head
/// buffer on CPU (matches `storeQ4HeadWarp` bit-for-bit).
pub fn storeQ4HeadCpu(v: *const [head_dim]f32, head_ptr: anytype) void {
    const space = comptime @typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic;
    const words_ptr: [*]align(4) addrspace(space) u32 = @ptrCast(@alignCast(head_ptr));
    const params_ptr: [*]align(4) addrspace(space) u32 = @ptrCast(@alignCast(head_ptr + params_offset));
    for (0..subs_per_head) |sub| {
        const base = sub * sub_elems;
        var bmin_raw: f32 = v[base];
        var bmax: f32 = v[base];
        for (1..sub_elems) |k| {
            bmin_raw = @min(bmin_raw, v[base + k]);
            bmax = @max(bmax, v[base + k]);
        }
        const bmin_f16: f16 = @floatCast(bmin_raw);
        const bmin: f32 = @floatCast(bmin_f16);
        const span = @max(bmax - bmin, 0.0);
        const scale_f16: f16 = @floatCast(span * (1.0 / 15.0));
        const scale: f32 = @floatCast(scale_f16);
        const inv_s: f32 = if (scale > 0.0) 1.0 / scale else 0.0;
        params_ptr[sub] = packParams(scale_f16, bmin_f16);
        for (0..4) |lane_in_sub| {
            const lane = sub * 4 + lane_in_sub;
            const slice: *const [8]f32 = @ptrCast(v[lane * 8 ..][0..8]);
            words_ptr[lane] = pack8U4(slice, bmin, inv_s);
        }
    }
}

/// Decodes a single element `dim` (`0..255`) from a 160-byte `q4_1` head buffer.
pub inline fn loadQ4Elem(head_ptr: anytype, dim: u32) f32 {
    const space = comptime @typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic;
    const words_ptr: [*]align(4) addrspace(space) const u32 = @ptrCast(@alignCast(head_ptr));
    const params_ptr: [*]align(4) addrspace(space) const u32 = @ptrCast(@alignCast(head_ptr + params_offset));
    const word = words_ptr[dim >> 3];
    const nib: f32 = @floatFromInt((word >> @as(u5, @intCast((dim & 7) * 4))) & 0xF);
    const params = unpackParams(params_ptr[dim >> 5]);
    return @mulAdd(f32, nib, params.scale, params.min);
}

test "sealkv rht256 is orthogonal and exact self-inverse" {
    var prng: std.Random.DefaultPrng = .init(0x12345678);
    const rng = prng.random();
    var q: [head_dim]f32 = undefined;
    var k: [head_dim]f32 = undefined;
    for (&q, &k) |*qv, *kv| {
        qv.* = rng.floatNorm(f32);
        kv.* = rng.floatNorm(f32);
    }
    var dot_orig: f64 = 0;
    for (q, k) |qv, kv| dot_orig += @as(f64, qv) * @as(f64, kv);

    var q_rot = q;
    var k_rot = k;
    rht256Cpu(&q_rot);
    rht256Cpu(&k_rot);

    var dot_rot: f64 = 0;
    for (q_rot, k_rot) |qv, kv| dot_rot += @as(f64, qv) * @as(f64, kv);
    try std.testing.expectApproxEqAbs(dot_orig, dot_rot, 1e-4);

    var q_back = q_rot;
    invRht256Cpu(&q_back);
    for (q, q_back) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
}

test "sealkv q4_1 pack/unpack round-trip accuracy" {
    var prng: std.Random.DefaultPrng = .init(0xCAFEBABE);
    const rng = prng.random();
    var v: [head_dim]f32 = undefined;
    for (&v) |*slot| slot.* = rng.floatNorm(f32) * 3.0 + 1.5;
    rht256Cpu(&v);

    var buf: [head_bytes]u8 align(16) = undefined;
    storeQ4HeadCpu(&v, @as([*]align(16) u8, &buf));

    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (0..head_dim) |i| {
        const got = loadQ4Elem(@as([*]align(16) const u8, &buf), @intCast(i));
        const d = @as(f64, got) - @as(f64, v[i]);
        err_sq += d * d;
        ref_sq += @as(f64, v[i]) * @as(f64, v[i]);
        // Every element must be within 0.51 quantization steps of the input.
        const params_ptr: [*]align(4) const u32 = @ptrCast(@alignCast(&buf[params_offset]));
        const p = unpackParams(params_ptr[i >> 5]);
        try std.testing.expect(@abs(got - v[i]) <= p.scale * 0.51 + 1e-3);
    }
    const rel_l2 = @sqrt(err_sq / ref_sq);
    try std.testing.expect(rel_l2 < 0.10);
}
