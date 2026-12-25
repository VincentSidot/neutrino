//! Arbitrary-batch CSR prefill AVX2 kernels and scratch buffers for NemoChonk
//! cold MXFP4 experts (extracted from `cpu_mxfp4_pool.zig`, `#167`).

const std = @import("std");
const quant = @import("quant");
const pool_mod = @import("cpu_mxfp4_pool.zig");

const Allocator = std.mem.Allocator;
const avx2 = quant.avx2;

/// Latent MoE bottleneck dimension (`768`).
pub const latent_dim = pool_mod.latent_dim;
/// Routed expert intermediate dimension (`4096`).
pub const hidden_dim = pool_mod.hidden_dim;
/// Padded row stride (`+64 B`) for prefill `h1_q` to eliminate 4 KiB L1d aliasing.
pub const hidden_stride: usize = hidden_dim + 64;
/// Number of 32-element MXFP4 blocks per latent vector (`24`).
pub const latent_blocks = pool_mod.latent_blocks;
/// Number of 32-element MXFP4 blocks per intermediate vector (`128`).
pub const hidden_blocks = pool_mod.hidden_blocks;
/// Maximum verify window width (`8`).
pub const max_batch_tokens = pool_mod.max_batch_tokens;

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

/// Reusable per-worker host scratch arena for CSR batched prefill (`#121`).
pub const PrefillScratch = struct {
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

    /// Allocates reusable prefill scratch sized for `max_toks` across `n_workers`.
    pub fn init(gpa: Allocator, max_toks: usize, n_workers: usize) Allocator.Error!*PrefillScratch {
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

    /// Releases all prefill scratch buffers.
    pub fn deinit(self: *PrefillScratch, gpa: Allocator) void {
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

/// Fast, libc-free `[7/6]` Padé `clamped_relu2(x, 16.0) = relu(bf16(16 * tanh(x / 16)))^2`
/// for batched prefill (`< 4e-6` error before BF16 round = 1000x finer than BF16 ULP!).
pub inline fn clampedRelu2Prefill(x: f32) f32 {
    if (x <= 0.0) return 0.0;
    const z = x * (1.0 / 16.0);
    if (z >= 3.5) return 256.0;
    const z2 = z * z;
    const num = z * @mulAdd(f32, z2, @mulAdd(f32, z2, @mulAdd(f32, z2, 1.0, 378.0), 17325.0), 135135.0);
    const den = @mulAdd(f32, z2, @mulAdd(f32, z2, @mulAdd(f32, z2, 28.0, 3150.0), 62370.0), 135135.0);
    const c_f32 = 16.0 * (num / den);
    const bits: u32 = @bitCast(c_f32);
    const rounded_bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    const c: f32 = @bitCast(rounded_bits);
    return c * c;
}

/// Vectorized prefill quantizer for non-negative `h1 >= 0` into per-32 `u8` (`0..127`).
pub fn quantizeEvenOddNonNegPrefill(x: []const f32, out_q: []u8, out_sc: []f32) void {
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
            const w0 = avx2.lookup32U8(avx2.mxfp4_u8_lut_32, avx2.unpackNibs32(q0 + b * 16));
            const w1 = avx2.lookup32U8(avx2.mxfp4_u8_lut_32, avx2.unpackNibs32(q1 + b * 16));
            const ws0 = quant.mxfp4.scale_half_table[s0[b]];
            const ws1 = quant.mxfp4.scale_half_table[s1[b]];
            inline for (0..nt) |t| {
                const xv: @Vector(32, i8) = (x_eo_ptrs[t] + b * 32)[0..32].*;
                const xsc = x_sc_ptrs[t][b];
                const bv: @Vector(8, i32) = x_bias_ptrs[t][b];
                a0[t] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(w0, xv) - bv), @splat(ws0 * xsc), a0[t]);
                a1[t] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(w1, xv) - bv), @splat(ws1 * xsc), a1[t]);
            }
        }
        inline for (0..nt) |t| {
            out[t][half * 2] = @reduce(.Add, a0[t]);
            out[t][half * 2 + 1] = @reduce(.Add, a1[t]);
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
        1 => out[0] = pool_mod.dotRowsW1Quad(n_blocks, qs_base, qs_stride, sc_base, sc_stride, x_eo_ptrs[0], x_sc_ptrs[0], x_bias_ptrs[0]),
        2 => dotRowsW1MultiComptime(n_blocks, 2, qs_base, qs_stride, sc_base, sc_stride, x_eo_ptrs, x_sc_ptrs, x_bias_ptrs, out),
        3 => dotRowsW1MultiComptime(n_blocks, 3, qs_base, qs_stride, sc_base, sc_stride, x_eo_ptrs, x_sc_ptrs, x_bias_ptrs, out),
        4 => dotRowsW1MultiComptime(n_blocks, 4, qs_base, qs_stride, sc_base, sc_stride, x_eo_ptrs, x_sc_ptrs, x_bias_ptrs, out),
        else => unreachable,
    }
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
            const w0 = avx2.lookup32I8(avx2.mxfp4_i8_lut_32, avx2.unpackNibs32(q0 + b * 16));
            const w1 = avx2.lookup32I8(avx2.mxfp4_i8_lut_32, avx2.unpackNibs32(q1 + b * 16));
            const ws0 = quant.mxfp4.scale_half_table[s0[b]];
            const ws1 = quant.mxfp4.scale_half_table[s1[b]];
            inline for (0..nt) |t| {
                const hv: @Vector(32, u8) = (h_eo_ptrs[t] + b * 32)[0..32].*;
                const hsc = h_sc_ptrs[t][b];
                a0[t] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(hv, w0)), @splat(ws0 * hsc), a0[t]);
                a1[t] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(hv, w1)), @splat(ws1 * hsc), a1[t]);
            }
        }
        inline for (0..nt) |t| {
            out[t][half * 2] = @reduce(.Add, a0[t]);
            out[t][half * 2 + 1] = @reduce(.Add, a1[t]);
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
        1 => out[0] = pool_mod.dotRowsW2Quad(n_blocks, qs_base, qs_stride, sc_base, sc_stride, h_eo_ptrs[0], h_sc_ptrs[0]),
        2 => dotRowsW2MultiComptime(n_blocks, 2, qs_base, qs_stride, sc_base, sc_stride, h_eo_ptrs, h_sc_ptrs, out),
        3 => dotRowsW2MultiComptime(n_blocks, 3, qs_base, qs_stride, sc_base, sc_stride, h_eo_ptrs, h_sc_ptrs, out),
        4 => dotRowsW2MultiComptime(n_blocks, 4, qs_base, qs_stride, sc_base, sc_stride, h_eo_ptrs, h_sc_ptrs, out),
        else => unreachable,
    }
}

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
            a0[i] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(xu, w0v)), @splat(sw0 * xsc), a0[i]);
            a1[i] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(xu, w1v)), @splat(sw1 * xsc), a1[i]);
        }
    }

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
            const w0v = avx2.lookup32I8(avx2.mxfp4_i8_lut_32, avx2.unpackNibs32(q0 + b * 16));
            const w1v = avx2.lookup32I8(avx2.mxfp4_i8_lut_32, avx2.unpackNibs32(q1 + b * 16));
            const sw0 = quant.mxfp4.scale_half_table[s0[b]];
            const sw1 = quant.mxfp4.scale_half_table[s1[b]];
            w0_dec[b] = w0v;
            w1_dec[b] = w1v;
            ws0[b] = sw0;
            ws1[b] = sw1;
            wb0[b] = @as(f32, @floatFromInt(avx2.sumI8Vec32(w0v))) * (128.0 * sw0);
            wb1[b] = @as(f32, @floatFromInt(avx2.sumI8Vec32(w1v))) * (128.0 * sw1);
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
pub fn runW1Blk(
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
            a0[i] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(hv, w0v)), @splat(sw0 * hsc), a0[i]);
            a1[i] = @mulAdd(@Vector(8, f32), @floatFromInt(avx2.dotU8I8Vec32(hv, w1v)), @splat(sw1 * hsc), a1[i]);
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
pub fn runW2Rows(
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
            w0_dec[b] = avx2.lookup32I8(avx2.mxfp4_i8_lut_32, avx2.unpackNibs32(q0 + b * 16));
            w1_dec[b] = avx2.lookup32I8(avx2.mxfp4_i8_lut_32, avx2.unpackNibs32(q1 + b * 16));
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
