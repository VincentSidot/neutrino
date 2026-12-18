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

const Allocator = std.mem.Allocator;

const has_avx2 = builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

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
/// Maximum CPU worker threads supported by the pool.
pub const max_workers: usize = 16;

const mxfp4_lut_32: @Vector(32, i8) = .{
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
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

inline fn lookup32(lut: @Vector(32, i8), idx: @Vector(32, u8)) @Vector(32, i8) {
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

inline fn unpackNibs(qs_ptr: [*]const u8) @Vector(32, u8) {
    const raw: @Vector(16, u8) = qs_ptr[0..16].*;
    const mask: @Vector(16, u8) = @splat(0x0f);
    const lo = raw & mask;
    const hi = (raw >> @as(@Vector(16, u3), @splat(4))) & mask;
    return std.simd.join(lo, hi);
}

inline fn dotSigned32Vec(w: @Vector(32, i8), x: @Vector(32, i8)) @Vector(8, i32) {
    if (comptime has_avx2) {
        var t0: @Vector(32, u8) = undefined;
        var t1: @Vector(32, i8) = undefined;
        var t2: @Vector(16, i16) = undefined;
        var p32: @Vector(8, i32) = undefined;
        asm (
            \\vpabsb %[w], %[t0]
            \\vpsignb %[w], %[x], %[t1]
            \\vpmaddubsw %[t1], %[t0], %[t2]
            \\vpmaddwd %[ones], %[t2], %[out]
            : [out] "=&x" (p32),
              [t0] "=&x" (t0),
              [t1] "=&x" (t1),
              [t2] "=&x" (t2),
            : [w] "x" (w),
              [x] "x" (x),
              [ones] "x" (ones_i16_16),
        );
        return p32;
    }
    const wa: [32]i8 = w;
    const xa: [32]i8 = x;
    var s0: i32 = 0;
    var s1: i32 = 0;
    inline for (0..16) |i| {
        s0 += @as(i32, wa[i]) * @as(i32, xa[i]);
        s1 += @as(i32, wa[16 + i]) * @as(i32, xa[16 + i]);
    }
    return .{ s0, 0, 0, 0, s1, 0, 0, 0 };
}

/// Quantizes `x` into per-32 signed `i8` blocks pre-reordered `[even_0..15, odd_0..15]`.
pub fn quantizeEvenOdd(x: []const f32, out_q: []i8, out_sc: []f32) void {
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
    }
}

/// 4-row-unrolled AVX2 OCP MXFP4 dot product over raw `mmap` split pointers.
fn dotRows1x4(
    comptime n_blocks: usize,
    qs_base: [*]const u8,
    qs_stride: usize,
    sc_base: [*]const u8,
    sc_stride: usize,
    x_eo: [*]const i8,
    x_sc: [*]const f32,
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
        const w0 = lookup32(mxfp4_lut_32, unpackNibs(q0 + b * 16));
        const w1 = lookup32(mxfp4_lut_32, unpackNibs(q1 + b * 16));
        const w2 = lookup32(mxfp4_lut_32, unpackNibs(q2 + b * 16));
        const w3 = lookup32(mxfp4_lut_32, unpackNibs(q3 + b * 16));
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
    threads: [max_workers]?std.Thread = @splat(null),

    stop_flag: std.atomic.Value(bool) = .init(false),
    job_gen: std.atomic.Value(u64) = .init(0),
    stage_a_done: std.atomic.Value(u32) = .init(0),
    stage_b_done: std.atomic.Value(u32) = .init(0),
    wake_mu: std.Io.Mutex = .init,
    wake_cv: std.Io.Condition = .init,
    done_mu: std.Io.Mutex = .init,
    done_cv: std.Io.Condition = .init,
    in_flight: bool = false,

    // Active job payload (written before `job_gen` release, read by workers).
    n_jobs: usize = 0,
    jobs: [max_cold_experts]ColdJob = undefined,
    x_q: [latent_dim]i8 align(32) = undefined,
    x_sc: [latent_blocks]f32 = undefined,
    h1_q: [max_cold_experts][hidden_dim]i8 align(32) = undefined,
    h1_sc: [max_cold_experts][hidden_blocks]f32 = undefined,
    out_acc: [latent_dim]f32 = @splat(0.0),

    /// Spawns `num_threads` persistent workers (`0` auto-selects `min(cpus - 1, 7)`).
    pub fn init(gpa: Allocator, io: std.Io, num_threads: usize) (Allocator.Error || std.Thread.SpawnError)!*CpuMxfp4Pool {
        const self = try gpa.create(CpuMxfp4Pool);
        errdefer gpa.destroy(self);

        const hw = std.Thread.getCpuCount() catch 4;
        const nw: usize = if (num_threads == 0)
            @max(@as(usize, 1), @min(hw -| 1, 7))
        else
            @min(num_threads, max_workers);

        self.* = .{
            .gpa = gpa,
            .io = io,
            .n_workers = nw,
        };
        errdefer self.deinit();

        for (0..nw) |tid| {
            self.threads[tid] = try std.Thread.spawn(.{}, workerMain, .{ self, tid });
        }
        return self;
    }

    /// Stops all worker threads cleanly and frees the pool.
    pub fn deinit(self: *CpuMxfp4Pool) void {
        if (self.in_flight) _ = self.wait();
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
        self.gpa.destroy(self);
    }

    /// Launches cold-expert MXFP4 computation asynchronously on the worker pool.
    /// Returns immediately so GPU attention + shared + hot experts overlap!
    pub fn dispatch(self: *CpuMxfp4Pool, x_in: *const [latent_dim]f32, cold_jobs: []const ColdJob) void {
        std.debug.assert(!self.in_flight);
        std.debug.assert(cold_jobs.len <= max_cold_experts);
        self.n_jobs = cold_jobs.len;
        if (cold_jobs.len == 0) {
            @memset(&self.out_acc, 0.0);
            return;
        }
        for (cold_jobs, 0..) |job, i| self.jobs[i] = job;
        quantizeEvenOdd(x_in, &self.x_q, &self.x_sc);
        self.stage_a_done.store(0, .monotonic);
        self.stage_b_done.store(0, .monotonic);
        self.in_flight = true;

        self.wake_mu.lockUncancelable(self.io);
        _ = self.job_gen.fetchAdd(1, .release);
        self.wake_cv.broadcast(self.io);
        self.wake_mu.unlock(self.io);
    }

    /// Blocks until the dispatched cold-expert job finishes and returns `&out_acc`.
    pub fn wait(self: *CpuMxfp4Pool) *const [latent_dim]f32 {
        if (!self.in_flight) return &self.out_acc;
        const nw: u32 = @intCast(self.n_workers);
        // Short spin before sleeping on condvar for ultra-low join latency.
        var spins: u32 = 0;
        while (self.stage_b_done.load(.acquire) < nw) {
            spins += 1;
            if (spins < 4096) {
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
        return &self.out_acc;
    }

    fn workerMain(self: *CpuMxfp4Pool, tid: usize) void {
        var seen_gen: u64 = 0;
        const nw: u32 = @intCast(self.n_workers);

        while (!self.stop_flag.load(.acquire)) {
            // Brief spin (2 ms) between layers of an active decode, then park at 0% CPU.
            var gen = self.job_gen.load(.acquire);
            if (gen == seen_gen) {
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
                while (self.job_gen.load(.acquire) == seen_gen and !self.stop_flag.load(.acquire)) {
                    self.wake_cv.waitUncancelable(self.io, &self.wake_mu);
                }
                self.wake_mu.unlock(self.io);
                if (self.stop_flag.load(.acquire)) return;
                gen = self.job_gen.load(.acquire);
            }
            seen_gen = gen;

            // Stage A: w1 (768 -> 4096) + clamped_relu2 + quantizeEvenOdd in 32-row chunks.
            const total_chunks = self.n_jobs * hidden_blocks;
            const c_start = (tid * total_chunks) / self.n_workers;
            const c_end = ((tid + 1) * total_chunks) / self.n_workers;
            var chunk = c_start;
            while (chunk < c_end) : (chunk += 1) {
                const j = chunk / hidden_blocks;
                const blk = chunk % hidden_blocks;
                const job = &self.jobs[j];
                const row0 = blk * 32;
                var h_buf: [32]f32 = undefined;
                inline for (0..8) |g| {
                    const r = row0 + g * 4;
                    const d4 = dotRows1x4(latent_blocks, job.w1_q + r * 384, 384, job.w1_s + r * 24, 24, &self.x_q, &self.x_sc);
                    inline for (0..4) |k| h_buf[g * 4 + k] = clampedRelu2Host(d4[k]);
                }
                quantizeEvenOdd(&h_buf, self.h1_q[j][row0..][0..32], self.h1_sc[j][blk..][0..1]);
            }

            // Barrier between Stage A and Stage B
            _ = self.stage_a_done.fetchAdd(1, .acq_rel);
            while (self.stage_a_done.load(.acquire) < nw) {
                std.atomic.spinLoopHint();
            }

            // Stage B: w2 (4096 -> 768) weighted sum across all cold experts for this worker's row stripe.
            const r_start = ((tid * latent_dim) / self.n_workers) & ~@as(usize, 3);
            const r_end = if (tid + 1 == self.n_workers) latent_dim else (((tid + 1) * latent_dim) / self.n_workers) & ~@as(usize, 3);
            if (r_start < r_end) {
                @memset(self.out_acc[r_start..r_end], 0.0);
                for (0..self.n_jobs) |j| {
                    const job = &self.jobs[j];
                    const wt = job.weight;
                    var row = r_start;
                    while (row + 4 <= r_end) : (row += 4) {
                        const d4 = dotRows1x4(hidden_blocks, job.w2_q + row * 2048, 2048, job.w2_s + row * 128, 128, &self.h1_q[j], &self.h1_sc[j]);
                        inline for (0..4) |k| {
                            self.out_acc[row + k] = @mulAdd(f32, d4[k], wt, self.out_acc[row + k]);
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
