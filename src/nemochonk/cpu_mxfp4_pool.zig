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
const quant = @import("quant");
const cpu_g8i8 = @import("cpu_g8i8.zig");
const prefill = @import("cpu_mxfp4_prefill.zig");

const Allocator = std.mem.Allocator;
const avx2 = quant.avx2;

/// Latent MoE bottleneck dimension (`expert_latent_dim`).
pub const latent_dim: usize = 768;
/// Routed expert intermediate dimension (`expert_hidden_dim`).
pub const hidden_dim: usize = 4096;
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

const mxfp4_i8_lut_32 = avx2.mxfp4_i8_lut_32;
const mxfp4_u8_lut_32 = avx2.mxfp4_u8_lut_32;
const lookup32I8 = avx2.lookup32I8;
const lookup32U8 = avx2.lookup32U8;
const dotU8I8Vec32 = avx2.dotU8I8Vec32;

inline fn unpackNibs(qs_ptr: [*]const u8) @Vector(32, u8) {
    return avx2.unpackNibs32(qs_ptr);
}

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

/// Deduplicated cold MXFP4 expert job for arbitrary-batch prefill (`CSR` indexed, `#167`).
pub const ColdPrefillJob = prefill.ColdPrefillJob;
const PrefillScratch = prefill.PrefillScratch;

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

/// Exact 4-row-unrolled 3-op AVX2 dot for `w1` (signed `x` in `-127..127`, bit-exact `i32` bias).
pub fn dotRowsW1Quad(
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

/// Exact 4-row-unrolled 2-instruction AVX2 dot for `w2` (`h1 >= 0` unsigned `u8` × signed `w` `i8`, ZERO bias!).
pub fn dotRowsW2Quad(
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
    prefill_cancel_flag: ?*const std.atomic.Value(bool) = null,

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
        self.dispatchPrefillWithCancel(x_ins, cold_jobs, flat_toks, flat_weights, null);
    }

    /// Launches deduplicated arbitrary-batch (`1..max_toks`) cold-expert prefill
    /// computation asynchronously with an optional cooperative `cancel_flag` (`#204`).
    /// Caller keeps `x_ins`, `cold_jobs`, `flat_toks`, `flat_weights`, and
    /// `cancel_flag` alive until `waitPrefill()` returns!
    pub fn dispatchPrefillWithCancel(
        self: *CpuMxfp4Pool,
        x_ins: []const [latent_dim]f32,
        cold_jobs: []const ColdPrefillJob,
        flat_toks: []const u16,
        flat_weights: []const f32,
        cancel_flag: ?*const std.atomic.Value(bool),
    ) void {
        std.debug.assert(!self.in_flight);
        const ps = self.prefill_scratch.?;
        std.debug.assert(x_ins.len >= 1 and x_ins.len <= ps.max_toks);
        self.job_mode = .prefill;
        self.n_batch_toks = x_ins.len;
        self.n_jobs = cold_jobs.len;
        self.prefill_cancel_flag = cancel_flag;
        if (cold_jobs.len == 0) {
            for (0..x_ins.len) |t| @memset(&ps.out_acc[t], 0.0);
            self.prefill_cancel_flag = null;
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

    inline fn isPrefillCancelled(self: *const CpuMxfp4Pool) bool {
        const cf = self.prefill_cancel_flag orelse return false;
        return cf.load(.acquire);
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
        self.prefill_cancel_flag = null;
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
                if (self.isPrefillCancelled()) break;
                const j = self.prefill_next_job.fetchAdd(1, .monotonic);
                if (j >= n_jobs) break;
                const job = self.prefill_jobs[j];
                const cnt: usize = job.count;
                const toks = self.prefill_toks[job.offset .. job.offset + cnt];
                const wts = self.prefill_weights[job.offset .. job.offset + cnt];

                for (0..hidden_blocks) |blk| {
                    prefill.runW1Blk(job, blk, toks, ps.x_q.ptr, ps.x_u8.ptr, ps.x_sc.ptr, ps.x_bias.ptr, my_h_blk[0..cnt], my_h1_q[0..cnt], my_h1_sc[0..cnt]);
                }
                prefill.runW2Rows(job, 0, latent_dim, toks, wts, my_h1_q[0..cnt], my_h1_sc[0..cnt], my_out);
            }

            self.workerBarrier(nw, &bar_target);

            // 3a. Parallel reduction of `w_out_acc[0..nw]` into `ps.out_acc[0..n_tok]`
            if (!self.isPrefillCancelled()) {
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
                    prefill.runW1Blk(job, blk, toks, ps.x_q.ptr, ps.x_u8.ptr, ps.x_sc.ptr, ps.x_bias.ptr, my_h_blk[0..cnt], shared_h1_q[0..cnt], shared_h1_sc[0..cnt]);
                }
                self.workerBarrier(nw, &bar_target);

                if (r_start < r_end) {
                    prefill.runW2Rows(job, r_start, r_end, toks, wts, shared_h1_q[0..cnt], shared_h1_sc[0..cnt], ps.out_acc[0..n_tok]);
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

        // 1. Parallel `RHT-256` + shifted `u8` quantization ONCE over all `n_tok` input tokens!
        const qt_start = (tid * n_tok) / self.n_workers;
        const qt_end = ((tid + 1) * n_tok) / self.n_workers;
        for (qt_start..qt_end) |t| {
            cpu_g8i8.quantizeRhtRow(&self.prefill_x_ins[t], &ps.x_u8[t], &ps.x_sc[t], null);
        }
        self.workerBarrier(nw, &bar_target);

        if (n_jobs >= self.n_workers) {
            // 2a. Fused per-expert dynamic work-stealing using batched AVX2 INT8 `g8i8` kernels!
            const base = tid * ps.max_toks;
            const my_out = ps.w_out_acc[base .. base + n_tok];
            const my_h1_q = ps.w_h1_q[base .. base + ps.max_toks];
            const my_h1_sc = ps.w_h1_sc[base .. base + ps.max_toks];
            for (my_out) |*row| @memset(row, 0.0);

            while (true) {
                if (self.isPrefillCancelled()) break;
                const j = self.prefill_next_job.fetchAdd(1, .monotonic);
                if (j >= n_jobs) break;
                const job = self.prefill_jobs[j];
                const cnt: usize = job.count;
                const toks = self.prefill_toks[job.offset .. job.offset + cnt];
                const wts = self.prefill_weights[job.offset .. job.offset + cnt];

                for (0..16) |blk| {
                    cpu_g8i8.runW1BlkG8i8(job.w1_q, blk, toks, ps.x_u8.ptr, ps.x_sc.ptr, my_h1_q[0..cnt], my_h1_sc[0..cnt]);
                }
                cpu_g8i8.runW2RowsG8i8(job.w2_q, 0, latent_dim, toks, wts, my_h1_q[0..cnt], my_h1_sc[0..cnt], my_out);
            }

            self.workerBarrier(nw, &bar_target);

            // 3a. Parallel reduction of `w_out_acc[0..nw]` into `ps.out_acc[0..n_tok]`
            if (!self.isPrefillCancelled()) {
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
        } else {
            // 2b. Small cold-expert count (`1..n_workers-1`): row-parallelize EACH expert across ALL workers!
            const r_start = ((tid * latent_dim) / self.n_workers) & ~@as(usize, 3);
            const r_end = if (tid + 1 == self.n_workers) latent_dim else (((tid + 1) * latent_dim) / self.n_workers) & ~@as(usize, 3);
            if (r_start < r_end) {
                for (0..n_tok) |t| @memset(ps.out_acc[t][r_start..r_end], 0.0);
            }
            const shared_h1_q = ps.w_h1_q[0..ps.max_toks];
            const shared_h1_sc = ps.w_h1_sc[0..ps.max_toks];

            for (0..n_jobs) |j| {
                const job = self.prefill_jobs[j];
                const cnt: usize = job.count;
                const toks = self.prefill_toks[job.offset .. job.offset + cnt];
                const wts = self.prefill_weights[job.offset .. job.offset + cnt];

                const b_start = (tid * 16) / self.n_workers;
                const b_end = ((tid + 1) * 16) / self.n_workers;
                for (b_start..b_end) |blk| {
                    cpu_g8i8.runW1BlkG8i8(job.w1_q, blk, toks, ps.x_u8.ptr, ps.x_sc.ptr, shared_h1_q[0..cnt], shared_h1_sc[0..cnt]);
                }
                self.workerBarrier(nw, &bar_target);

                if (r_start < r_end) {
                    cpu_g8i8.runW2RowsG8i8(job.w2_q, r_start, r_end, toks, wts, shared_h1_q[0..cnt], shared_h1_sc[0..cnt], ps.out_acc[0..n_tok]);
                }
                if (j + 1 < n_jobs) self.workerBarrier(nw, &bar_target);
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

test "CpuMxfp4Pool dispatchPrefillWithCancel aborts cleanly without deadlock and remains reusable (#204)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var prng: std.Random.DefaultPrng = .init(0x204_cafe);
    const rng = prng.random();

    const n_exp: usize = 4; // >= 2 workers -> exercises work-stealing cancel path
    const n_tok: usize = 8;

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

    const flat_toks = [_]u16{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const flat_wts = [_]f32{ 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 };
    const pjobs = [_]ColdPrefillJob{
        .{ .w1_q = w1_qs[0].ptr, .w1_s = w1_ss[0].ptr, .w2_q = w2_qs[0].ptr, .w2_s = w2_ss[0].ptr, .offset = 0, .count = 2 },
        .{ .w1_q = w1_qs[1].ptr, .w1_s = w1_ss[1].ptr, .w2_q = w2_qs[1].ptr, .w2_s = w2_ss[1].ptr, .offset = 2, .count = 2 },
        .{ .w1_q = w1_qs[2].ptr, .w1_s = w1_ss[2].ptr, .w2_q = w2_qs[2].ptr, .w2_s = w2_ss[2].ptr, .offset = 4, .count = 2 },
        .{ .w1_q = w1_qs[3].ptr, .w1_s = w1_ss[3].ptr, .w2_q = w2_qs[3].ptr, .w2_s = w2_ss[3].ptr, .offset = 6, .count = 2 },
    };

    var pool = try CpuMxfp4Pool.init(gpa, io, 2);
    defer pool.deinit();
    try pool.ensurePrefillCapacity(n_tok);

    // 1. Pre-cancelled dispatch must abort before stealing any job and finish waitPrefill cleanly.
    var cancel_flag = std.atomic.Value(bool).init(true);
    pool.dispatchPrefillWithCancel(x_ins, &pjobs, &flat_toks, &flat_wts, &cancel_flag);
    _ = pool.waitPrefill();
    try std.testing.expectEqual(@as(usize, 0), pool.prefill_next_job.load(.acquire));

    // 2. Subsequent non-cancelled dispatch must execute normally and match single-token reference.
    pool.dispatchPrefill(x_ins, &pjobs, &flat_toks, &flat_wts);
    const got_all = try gpa.dupe([latent_dim]f32, pool.waitPrefill());
    defer gpa.free(got_all);

    const c0 = ColdJob{ .w1_q = w1_qs[0].ptr, .w1_s = w1_ss[0].ptr, .w2_q = w2_qs[0].ptr, .w2_s = w2_ss[0].ptr, .weight = 0.5 };
    pool.dispatch(&x_ins[0], &.{c0});
    const ref0 = pool.wait();
    for (0..latent_dim) |d| try std.testing.expectApproxEqAbs(ref0[d], got_all[0][d], 1e-4);
}
