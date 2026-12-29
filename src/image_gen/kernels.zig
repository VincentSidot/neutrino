//! Pure-Zig NVPTX (`sm_86`) GPU kernels for ephemeral DiT image generation &
//! editing (`Qwen-Image-2.1`, `Ideogram 4.6`, shared `Qwen3-VL 8B`, `#83`).
//!
//! Kernels exported (Lot 1):
//! - `convrot256QuantI8`: warp-level radix-4 `H_256 = (1/16) * H_4^{otimes 4}`
//!   orthogonal rotation (matching ComfyUI `int8_convrot`, `groupsize=256`)
//!   fused with dynamic per-row symmetric INT8 quantization (`f32 -> i8 + f32 scale`).
//! - `convrotGemmInt8Imma`: `int8_tensorwise` per-row INT8 Tensor Core GEMM
//!   (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, 142 TOPS on sm_86,
//!   `LDG.E.128`, 0 spills) with fused gated-residual epilogue.
//! - `flashAttnQuantQkvInt8`: smooth-K + per-row Q/K & per-tile-64 per-dim V
//!   symmetric INT8 quantization for pure-INT8 FlashAttention (`d_head = 128`).
//! - `flashAttnInt8Imma128`: pure INT8 Tensor Core FlashAttention (`d_head = 128`)
//!   running BOTH `Q @ K^T` and `P @ V` on `IMMA.16832` (142 TOPS on sm_86),
//!   supporting full bidirectional and causal/block-causal attention masks.

const std = @import("std");
const builtin = @import("builtin");
const prim = @import("prim");
const ops = @import("ops");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/image_gen/kernels.zig is compiled for nvptx64 only");
    }
}

const barSync = prim.barSync;
const shflBflyF32 = prim.shflBflyF32;
const warpMax = prim.warpMax;
const fastExp = prim.fastExp;
const f32ToBf16 = prim.f32ToBf16;
const bf16ToF32 = prim.bf16ToF32;
const f32x2ToBf16x2 = prim.f32x2ToBf16x2;
const hmma16816Bf16Acc = prim.hmma16816Bf16Acc;

inline fn quantI8Byte(val: f32, inv_scale: f32) u32 {
    const clamped = std.math.clamp(@round(val * inv_scale), -127.0, 127.0);
    const q: i8 = @intFromFloat(clamped);
    return @as(u32, @as(u8, @bitCast(q)));
}

inline fn quantU8Byte(val: f32, inv_scale: f32) u32 {
    const clamped = std.math.clamp(@round(val * inv_scale), 0.0, 255.0);
    return @as(u32, @intFromFloat(clamped));
}

inline fn imma16832U8S8Acc(
    acc: *[4]i32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
) void {
    var d0 = acc[0];
    var d1 = acc[1];
    var d2 = acc[2];
    var d3 = acc[3];
    asm volatile ("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 " ++
            "{%[d0], %[d1], %[d2], %[d3]}, " ++
            "{%[a0], %[a1], %[a2], %[a3]}, " ++
            "{%[b0], %[b1]}, " ++
            "{%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
          [d2] "=r" (d2),
          [d3] "=r" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "r" (d0),
          [c1] "r" (d1),
          [c2] "r" (d2),
          [c3] "r" (d3),
    );
    acc[0] = d0;
    acc[1] = d1;
    acc[2] = d2;
    acc[3] = d3;
}

inline fn imma16832Acc(
    acc: *[4]i32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
) void {
    var out: ops.imma_gemm.ImmaOut = .{ .d0 = acc[0], .d1 = acc[1], .d2 = acc[2], .d3 = acc[3] };
    ops.imma_gemm.imma16832Acc(&out, a0, a1, a2, a3, b0, b1);
    acc.* = .{ out.d0, out.d1, out.d2, out.d3 };
}

// ============================================================================
// 1. ConvRot-256 (`H_256 = (1/16) * H_4^{otimes 4}`) + Rowwise INT8 Quant
// ============================================================================
//
// Matches ComfyUI `int8_convrot` (`groupsize = 256`, `int8_tensorwise`):
// `H_4[i, j] = -1` on anti-diagonal `(i + j == 3)` and `+1` elsewhere.
// Applied in 1 warp (32 lanes x 8 contiguous floats = 256) in 4 radix-4 stages:
//   - Stage 0 (d0, stride 1): local 4-pt H4 on v[0..3] and v[4..7]
//   - Stage 1 (d1, stride 4): local lo/hi + shfl_bfly(mask=1)
//   - Stage 2 (d2, stride 16): shfl_bfly(mask=2, 4, 6)
//   - Stage 3 (d3, stride 64): shfl_bfly(mask=8, 16, 24)
//   - Scale by 1/16 (`0.0625`).
//
// Grid: (n_rows, 1, 1), Block: (256, 1, 1) (8 warps per row).
// Supports `k_dim` multiple of 256, up to `16384` (`64` groups).

inline fn h4Local(a: *f32, b: *f32, c: *f32, d: *f32) void {
    const s = (a.* + b.*) + (c.* + d.*);
    const oa = @mulAdd(f32, -2.0, d.*, s);
    const ob = @mulAdd(f32, -2.0, c.*, s);
    const oc = @mulAdd(f32, -2.0, b.*, s);
    const od = @mulAdd(f32, -2.0, a.*, s);
    a.* = oa;
    b.* = ob;
    c.* = oc;
    d.* = od;
}

inline fn h4WarpStage(v: *[8]f32, comptime m1: u32, comptime m2: u32, comptime m3: u32) void {
    inline for (0..8) |i| {
        const cur = v[i];
        const anti = shflBflyF32(cur, m3);
        var s = cur + shflBflyF32(cur, m1);
        s += shflBflyF32(s, m2);
        v[i] = @mulAdd(f32, -2.0, anti, s);
    }
}

inline fn convrot256Warp(v: *[8]f32) void {
    // Stage 0 (d0, stride 1): two local 4-point H4 transforms.
    h4Local(&v[0], &v[1], &v[2], &v[3]);
    h4Local(&v[4], &v[5], &v[6], &v[7]);

    // Stage 1 (d1, stride 4): bit0 is lo/hi (v[0..3] vs v[4..7]), bit1 is lane^1.
    inline for (0..4) |i| {
        const lo = v[i];
        const hi = v[i + 4];
        const peer_lo = shflBflyF32(lo, 1);
        const peer_hi = shflBflyF32(hi, 1);
        const s = (lo + hi) + (peer_lo + peer_hi);
        v[i] = @mulAdd(f32, -2.0, peer_hi, s);
        v[i + 4] = @mulAdd(f32, -2.0, peer_lo, s);
    }

    // Stage 2 (d2, stride 16): lanes separated by bits 1..2 (masks 2, 4, 6).
    h4WarpStage(v, 2, 4, 6);

    // Stage 3 (d3, stride 64): lanes separated by bits 3..4 (masks 8, 16, 24).
    h4WarpStage(v, 8, 16, 24);

    // Normalize by 1 / sqrt(256) = 1 / 16.
    inline for (0..8) |i| v[i] *= 0.0625;
}

const convrot_max_k: u32 = 16384;
var convrot_smem_max: [8]f32 addrspace(.shared) = undefined;

/// Rotates `x[n_rows, k_dim]` by `H_256` per 256-wide group and quantizes each
/// row symmetrically into `out_q[n_rows, k_dim / 4]` (`u32` packed 4x i8) and
/// `out_scale[n_rows]` (`f32`). Uses a 2-pass register-only strategy when
/// `k_dim > 6144` or SMEM staging up to `k_dim <= 6144`; here we stage in
/// `[12288]f32` (48 KiB max -> fits K=4096, 4608, 12288 in ONE pass!).
/// To keep high occupancy across all K (4096, 4608, 12288), we use 16 KiB SMEM
/// for `K <= 4096`? Better: run a tiny 2-pass register loop when `k_dim > 4096`
/// or write rotated f32 to scratch? No: `convrot256Warp` takes ~30 cycles!
/// Even for K = 12288 (48 groups / 8 warps = 6 groups/warp), 6 groups x 8 f32 =
/// 48 registers — wait: 48 groups fits in 12 KiB of BF16/FP16 or 24 KiB?
/// Actually 12288 * 2 B (BF16) = 24 KiB SMEM! Matches ComfyUI's exact BF16
/// rounding of rotated activations (`rotquant.py` line 53: `y = (y * 0.0625).to(bf16)`)!
var convrot_smem_rot: [convrot_max_k]u16 align(16) addrspace(.shared) = undefined; // 32 KiB (fits K <= 16384!)

inline fn pack8Bf16ToSmem(base: u32, v: [8]f32) f32 {
    const V4u32 = @Vector(4, u32);
    const dst_v4: [*]align(16) addrspace(.shared) V4u32 = @ptrCast(@alignCast(&convrot_smem_rot[0]));
    var lmax: f32 = 0.0;
    var b: [8]u16 = undefined;
    inline for (0..8) |i| {
        const bi = f32ToBf16(v[i]);
        b[i] = bi;
        lmax = @max(lmax, @abs(bf16ToF32(bi)));
    }
    dst_v4[base >> 3] = .{
        @as(u32, b[0]) | (@as(u32, b[1]) << 16),
        @as(u32, b[2]) | (@as(u32, b[3]) << 16),
        @as(u32, b[4]) | (@as(u32, b[5]) << 16),
        @as(u32, b[6]) | (@as(u32, b[7]) << 16),
    };
    return lmax;
}

export fn convrot256QuantI8(
    x: [*]const f32,
    out_q: [*]align(16) u32,
    out_scale: [*]f32,
    k_dim: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0); // 0..255
    const warp: u32 = tid >> 5; // 0..7
    const lane: u32 = tid & 31;

    const V4f = @Vector(4, f32);
    const src_v4: [*]align(16) const V4f = @ptrCast(@alignCast(x + @as(usize, row) * k_dim));
    const n_groups: u32 = k_dim >> 8; // k_dim / 256
    var local_max: f32 = 0.0;

    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        const b4: u32 = base >> 2;
        const a = src_v4[b4];
        const b = src_v4[b4 + 1];
        var v: [8]f32 = .{ a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3] };
        convrot256Warp(&v);
        local_max = @max(local_max, pack8Bf16ToSmem(base, v));
    }

    quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
}

// ============================================================================
// 2. INT8 Tensor Core GEMM (`int8_tensorwise`, `IMMA.16832`, 142 TOPS)
// ============================================================================
//
// Computes:
//   epilogue == 0: out[n, m] = (X_q[n] . W_q[m]) * x_scale[n] * w_scale[m]
//   epilogue == 1: out[n, m] = residual[n, m] + gate[n, m] * dequant
//     where `gate` uses `gate_prefix[m]` for `n < prefix_len` and `gate_target[m]` for `n >= prefix_len`.
//
// Tile: BM = 128, BN = 128, BK = 64 bytes (= 16 u32 = 2x k32 IMMA waves).
// Pipeline: 3-stage `cp.async.cg.shared.global` (48 KiB static SMEM, 1 barrier/tile)
// + XOR SMEM swizzling (0 bank conflicts) + `ldmatrix.sync.aligned.m8n8.x4`
// + L2 CTA swizzling (8-row super-blocks, `#85`).
// Block: 256 threads = 8 warps (2x4 warp grid; each warp computes 64x32 = 4x4 m16n8 tiles).
// Grid: (ceil(M / 128), ceil(N / 128), 1).
// Requirement: `k_dim` multiple of 256 (`k_tiles >= 4`, 16-byte aligned rows).

const gemm_bm: u32 = 128;
const gemm_bn: u32 = 128;
const gemm_bk_u32: u32 = 16; // 64 bytes = 4 x 16B chunks
const gemm_stages: u32 = 3;

var gemm_sa: [gemm_stages][gemm_bm * gemm_bk_u32]u32 align(16) addrspace(.shared) = undefined;
var gemm_sb: [gemm_stages][gemm_bn * gemm_bk_u32]u32 align(16) addrspace(.shared) = undefined;

inline fn cpAsyncCg16(smem_addr: u32, gmem_addr: u64, src_size: u32) void {
    asm volatile ("cp.async.cg.shared.global [%[dst]], [%[src]], 16, %[sz];"
        :
        : [dst] "r" (smem_addr),
          [src] "l" (gmem_addr),
          [sz] "r" (src_size),
        : .{ .memory = true });
}

inline fn cpAsyncCa4(smem_addr: u32, gmem_addr: u64, src_size: u32) void {
    asm volatile ("cp.async.ca.shared.global [%[dst]], [%[src]], 4, %[sz];"
        :
        : [dst] "r" (smem_addr),
          [src] "l" (gmem_addr),
          [sz] "r" (src_size),
        : .{ .memory = true });
}

inline fn cpAsyncCommit() void {
    asm volatile ("cp.async.commit_group;" ::: .{ .memory = true });
}

inline fn cpAsyncWait(comptime n: u32) void {
    asm volatile (std.fmt.comptimePrint("cp.async.wait_group {d};", .{n}) ::: .{ .memory = true });
}

inline fn ldmatrixX4(smem_addr: u32) [4]u32 {
    var d0: u32 = undefined;
    var d1: u32 = undefined;
    var d2: u32 = undefined;
    var d3: u32 = undefined;
    asm volatile ("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%[d0], %[d1], %[d2], %[d3]}, [%[addr]];"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
          [d2] "=r" (d2),
          [d3] "=r" (d3),
        : [addr] "r" (smem_addr),
    );
    return .{ d0, d1, d2, d3 };
}

inline fn ldmatrixX4Trans(smem_addr: u32) [4]u32 {
    var d0: u32 = undefined;
    var d1: u32 = undefined;
    var d2: u32 = undefined;
    var d3: u32 = undefined;
    asm volatile ("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%[d0], %[d1], %[d2], %[d3]}, [%[addr]];"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
          [d2] "=r" (d2),
          [d3] "=r" (d3),
        : [addr] "r" (smem_addr),
    );
    return .{ d0, d1, d2, d3 };
}

inline fn atomicAddF32(ptr: *f32, val: f32) void {
    var dummy: f32 = undefined;
    asm volatile ("atom.global.add.f32 %[dummy], [%[addr]], %[val];"
        : [dummy] "=f" (dummy),
        : [addr] "l" (@intFromPtr(ptr)),
          [val] "f" (val),
        : .{ .memory = true });
}

inline fn gemmIssueStage(
    stage: u32,
    k_tile: u32,
    x_base: u64,
    w_base: u64,
    k_dim: u32,
    cta_m: u32,
    cta_n: u32,
    n_rows: u32,
    m_cols: u32,
    ar: u32,
    ac4: u32,
    sa_base: u32,
    sb_base: u32,
) void {
    const stage_bytes: u32 = stage * (gemm_bm * gemm_bk_u32 * 4);
    const k_byte_off: u64 = @as(u64, k_tile) << 6;
    const k_stride: u64 = k_dim;
    const max_r: u32 = if (n_rows > 0) n_rows - 1 else 0;
    const max_c: u32 = if (m_cols > 0) m_cols - 1 else 0;

    inline for (0..2) |p| {
        const r_loc: u32 = @as(u32, @intCast(p)) * 64 + ar;
        const swiz_c: u32 = ac4 ^ ((r_loc >> 1) & 3);
        const smem_off: u32 = stage_bytes + ((r_loc << 2) | swiz_c) * 16;

        const gr: u32 = cta_m + r_loc;
        const gr_safe: u32 = @min(gr, max_r);
        const x_addr: u64 = x_base + @as(u64, gr_safe) * k_stride + k_byte_off + @as(u64, ac4) * 16;
        cpAsyncCg16(sa_base + smem_off, x_addr, if (gr < n_rows) 16 else 0);

        const gn: u32 = cta_n + r_loc;
        const gn_safe: u32 = @min(gn, max_c);
        const w_addr: u64 = w_base + @as(u64, gn_safe) * k_stride + k_byte_off + @as(u64, ac4) * 16;
        cpAsyncCg16(sb_base + smem_off, w_addr, if (gn < m_cols) 16 else 0);
    }
}

export fn convrotGemmInt8Imma(
    x_q: [*]align(16) const u32,
    x_scale: [*]const f32,
    w_q: [*]align(16) const u32,
    w_scale: [*]const f32,
    residual: [*]const f32,
    gate_prefix: [*]const f32,
    gate_target: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    m_cols: u32,
    k_dim: u32,
    prefix_len: u32,
    epilogue: u32,
) callconv(.kernel) void {
    // L2 CTA swizzling: 8-tile M super-blocks sweep N together so W stays L2-resident.
    const grid_n: u32 = (m_cols + gemm_bn - 1) >> 7;
    const grid_m: u32 = (n_rows + gemm_bm - 1) >> 7;
    const linear_id: u32 = @workGroupId(1) * grid_n + @workGroupId(0);
    const group_m: u32 = 8;
    const group_size: u32 = group_m * grid_n;
    const group_id: u32 = linear_id / group_size;
    const first_m: u32 = group_id * group_m;
    const actual_gm: u32 = @min(group_m, grid_m - first_m);
    const in_group: u32 = linear_id - group_id * group_size;
    const cta_m: u32 = (first_m + (in_group % actual_gm)) * gemm_bm;
    const cta_n: u32 = (in_group / actual_gm) * gemm_bn;

    const tid: u32 = @workItemId(0); // 0..255
    const warp_id: u32 = tid >> 5; // 0..7
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 2) * 64; // 0 or 64
    const warp_n: u32 = (warp_id & 3) * 32; // 0, 32, 64, 96

    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;
    const ar: u32 = tid >> 2; // 0..63
    const ac4: u32 = tid & 3; // 0..3

    const x_base: u64 = @intFromPtr(x_q);
    const w_base: u64 = @intFromPtr(w_q);
    const sa_base: u32 = @truncate(@intFromPtr(&gemm_sa[0][0]));
    const sb_base: u32 = @truncate(@intFromPtr(&gemm_sb[0][0]));

    // Precompute warp ldmatrix lane offsets (invariant across all K tiles).
    const lane_a_row: u32 = lane & 15;
    const lane_a_c: u32 = lane >> 4; // 0 or 1
    const lane_b_hi: u32 = lane >> 4; // 0 or 1 (selects ni vs ni+1)
    const lane_b_c: u32 = (lane >> 3) & 1; // 0 or 1 (chunk 0 vs 1 inside k32)
    const lane_b_r: u32 = lane & 7;

    var a_ld_off: [2][4]u32 = undefined;
    var b_ld_off: [2][2]u32 = undefined;
    inline for (0..2) |ks| {
        const c_base: u32 = @as(u32, @intCast(ks)) * 2;
        inline for (0..4) |mi| {
            const r = warp_m + @as(u32, @intCast(mi)) * 16 + lane_a_row;
            const swiz_c = (c_base + lane_a_c) ^ ((r >> 1) & 3);
            a_ld_off[ks][mi] = sa_base + ((r << 2) | swiz_c) * 16;
        }
        inline for (0..2) |nb| {
            const r = warp_n + (@as(u32, @intCast(nb)) * 2 + lane_b_hi) * 8 + lane_b_r;
            const swiz_c = (c_base + lane_b_c) ^ ((r >> 1) & 3);
            b_ld_off[ks][nb] = sb_base + ((r << 2) | swiz_c) * 16;
        }
    }

    const k_tiles: u32 = k_dim >> 6; // k_dim / 64 (k_dim multiple of 256 -> >= 4)
    var acc: [4][4][4]i32 = @splat(@splat(@splat(0)));

    // Prologue: prime stages 0 and 1 into SMEM.
    gemmIssueStage(0, 0, x_base, w_base, k_dim, cta_m, cta_n, n_rows, m_cols, ar, ac4, sa_base, sb_base);
    cpAsyncCommit();
    if (k_tiles > 1) {
        gemmIssueStage(1, 1, x_base, w_base, k_dim, cta_m, cta_n, n_rows, m_cols, ar, ac4, sa_base, sb_base);
    }
    cpAsyncCommit();

    var read_stage: u32 = 0;
    var write_stage: u32 = 2;
    var kt: u32 = 0;
    while (kt < k_tiles) : (kt += 1) {
        cpAsyncWait(1);
        barSync();

        // Issue prefetch for `kt + 2` into `write_stage` (disjoint from `read_stage` & in-flight stage).
        const next_kt = kt + 2;
        if (next_kt < k_tiles) {
            gemmIssueStage(write_stage, next_kt, x_base, w_base, k_dim, cta_m, cta_n, n_rows, m_cols, ar, ac4, sa_base, sb_base);
        }
        cpAsyncCommit();

        const stage_bytes: u32 = read_stage * (gemm_bm * gemm_bk_u32 * 4);

        // Double-buffer k32 fragments across `ks = 0` and `ks = 1`.
        var a_frag: [4][4]u32 = undefined;
        var b_frag: [4][2]u32 = undefined;

        inline for (0..2) |ks| {
            inline for (0..4) |mi| {
                a_frag[mi] = ldmatrixX4(a_ld_off[ks][mi] + stage_bytes);
            }
            inline for (0..2) |nb| {
                const bv = ldmatrixX4(b_ld_off[ks][nb] + stage_bytes);
                b_frag[nb * 2 + 0] = .{ bv[0], bv[1] };
                b_frag[nb * 2 + 1] = .{ bv[2], bv[3] };
            }
            inline for (0..4) |ni| {
                const b0 = b_frag[ni][0];
                const b1 = b_frag[ni][1];
                inline for (0..4) |mi| {
                    imma16832Acc(&acc[mi][ni], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                }
            }
        }

        read_stage = if (read_stage == 2) 0 else read_stage + 1;
        write_stage = if (write_stage == 2) 0 else write_stage + 1;
    }
    cpAsyncWait(0);

    inline for (0..4) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        const xs0: f32 = if (r0 < n_rows) x_scale[r0] else 0.0;
        const xs1: f32 = if (r1 < n_rows) x_scale[r1] else 0.0;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            const ws0: f32 = if (c0 < m_cols) w_scale[c0] else 0.0;
            const ws1: f32 = if (c1 < m_cols) w_scale[c1] else 0.0;

            if (r0 < n_rows) {
                const row_off = @as(usize, r0) * m_cols;
                const g_ptr = if (r0 < prefix_len) gate_prefix else gate_target;
                if (c0 < m_cols) {
                    const dq = @as(f32, @floatFromInt(acc[mi][ni][0])) * (xs0 * ws0);
                    out[row_off + c0] = if (epilogue == 1) @mulAdd(f32, dq, g_ptr[c0], residual[row_off + c0]) else if (epilogue == 2) dq + residual[row_off + c0] else dq;
                }
                if (c1 < m_cols) {
                    const dq = @as(f32, @floatFromInt(acc[mi][ni][1])) * (xs0 * ws1);
                    out[row_off + c1] = if (epilogue == 1) @mulAdd(f32, dq, g_ptr[c1], residual[row_off + c1]) else if (epilogue == 2) dq + residual[row_off + c1] else dq;
                }
            }
            if (r1 < n_rows) {
                const row_off = @as(usize, r1) * m_cols;
                const g_ptr = if (r1 < prefix_len) gate_prefix else gate_target;
                if (c0 < m_cols) {
                    const dq = @as(f32, @floatFromInt(acc[mi][ni][2])) * (xs1 * ws0);
                    out[row_off + c0] = if (epilogue == 1) @mulAdd(f32, dq, g_ptr[c0], residual[row_off + c0]) else if (epilogue == 2) dq + residual[row_off + c0] else dq;
                }
                if (c1 < m_cols) {
                    const dq = @as(f32, @floatFromInt(acc[mi][ni][3])) * (xs1 * ws1);
                    out[row_off + c1] = if (epilogue == 1) @mulAdd(f32, dq, g_ptr[c1], residual[row_off + c1]) else if (epilogue == 2) dq + residual[row_off + c1] else dq;
                }
            }
        }
    }
}

// ============================================================================
// 3. Pure INT8 FlashAttention (`d_head = 128`, BOTH Q@K^T & P@V on IMMA.16832)
// ============================================================================
//
// Inspired by `comfy_kitchen.int8_attention` (SageAttention2-style):
//   - Q[S_q, H, 128] -> Q_q[H, S_q, 128] i8 + Q_s[H, S_q] f32 (with attn_scale folded in)
//   - K[S_kv, H, 128] -> smooth-K (subtract per-head mean K) -> K_q[H, S_kv, 128] i8 + K_s[H, S_kv] f32
//   - V[S_kv, H, 128] -> per-tile-64 per-dim transposed V_qt[H, n_kv_tiles, 128, 64] i8
//                        + V_s[H, n_kv_tiles, 128] f32
//   - Both Q@K^T (4x k32 IMMA waves) and P@V (2x k32 IMMA waves) run at 142 TOPS on sm_86!

const fa_d: u32 = 128;
const fa_d_u32: u32 = 32; // 128 i8 = 32 u32
const fa_bq: u32 = 64; // 4 warps x 16 Q rows
const fa_bkv: u32 = 64; // 8x n8 tiles = 2x k32 IMMA waves for P@V

// Shared staging buffer for 1-pass coalesced SMEM transpose in `flashAttnQuantV128`/`256` (`33,024 B <= 48 KiB`, 0 bank conflicts on read).
var qv_smem: [fa_bkv][129]f32 align(16) addrspace(.shared) = undefined;

/// Parallel split-S per-head mean of K `[s_kv, n_head, 128]` -> `k_mean[n_head, 128]` (for SmoothK, `#107`).
/// Caller zeroes `k_mean` before launch. Grid: (n_splits, n_head, 1), Block: (128, 1, 1).
export fn flashAttnKMean128(
    k: [*]const f32,
    k_mean: [*]f32,
    s_kv: u32,
    n_head: u32,
) callconv(.kernel) void {
    const split: u32 = @workGroupId(0);
    const n_splits: u32 = asm ("mov.u32 %[r], %nctaid.x;"
        : [r] "=r" (-> u32),
    );
    const h: u32 = @workGroupId(1);
    const d_i: u32 = @workItemId(0); // 0..127
    if (s_kv == 0) return;

    const rows_per_split: u32 = (s_kv + n_splits - 1) / n_splits;
    const t_start: u32 = split * rows_per_split;
    const t_end: u32 = @min(s_kv, t_start + rows_per_split);
    if (t_start >= t_end) return;

    const stride: usize = @as(usize, n_head) * fa_d;
    const h_off: usize = @as(usize, h) * fa_d + d_i;
    var acc: f32 = 0.0;
    var t: u32 = t_start;
    while (t < t_end) : (t += 1) {
        acc += k[@as(usize, t) * stride + h_off];
    }
    atomicAddF32(&k_mean[h_off], acc / @as(f32, @floatFromInt(s_kv)));
}

/// Quantize Q `[s_q, n_head, 128]` -> `q_q[n_head, s_q, 32]` (`u32`) + `q_s[n_head, s_q]` (`f32`, pre-scaled by `attn_scale`).
/// Grid: (ceil(s_q / 8), n_head, 1), Block: (256, 1, 1) (8 warps = 8 rows per CTA).
export fn flashAttnQuantQ128(
    q: [*]const f32,
    q_q: [*]align(16) u32,
    q_s: [*]f32,
    s_q: u32,
    n_head: u32,
    attn_scale: f32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0) * 8 + (@workItemId(0) >> 5);
    const h: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0) & 31;
    if (row >= s_q) return;

    const V4f = @Vector(4, f32);
    const q_v4: [*]align(16) const V4f = @ptrCast(@alignCast(q + (@as(usize, row) * n_head + h) * fa_d));
    const v = q_v4[lane];
    const lmax = @max(@max(@abs(v[0]), @abs(v[1])), @max(@abs(v[2]), @abs(v[3])));
    const rmax = warpMax(lmax);
    const scale: f32 = if (rmax > 0.0) rmax / 127.0 else 1.0;
    const inv_scale: f32 = if (rmax > 0.0) 127.0 / rmax else 0.0;
    if (lane == 0) q_s[@as(usize, h) * s_q + row] = scale * attn_scale;

    const dst = q_q + (@as(usize, h) * s_q + row) * fa_d_u32;
    dst[lane] = quantI8Byte(v[0], inv_scale) |
        (quantI8Byte(v[1], inv_scale) << 8) |
        (quantI8Byte(v[2], inv_scale) << 16) |
        (quantI8Byte(v[3], inv_scale) << 24);
}

/// Quantize K `[s_kv, n_head, 128]` with SmoothK (`k - k_mean`) -> `k_q[n_head, s_kv, 32]` (`u32`) + `k_s[n_head, s_kv]` (`f32`).
/// Grid: (ceil(s_kv / 8), n_head, 1), Block: (256, 1, 1).
export fn flashAttnQuantK128(
    k: [*]const f32,
    k_mean: [*]const f32,
    k_q: [*]align(16) u32,
    k_s: [*]f32,
    s_kv: u32,
    n_head: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0) * 8 + (@workItemId(0) >> 5);
    const h: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0) & 31;
    if (row >= s_kv) return;

    const V4f = @Vector(4, f32);
    const k_v4: [*]align(16) const V4f = @ptrCast(@alignCast(k + (@as(usize, row) * n_head + h) * fa_d));
    const km_v4: [*]align(16) const V4f = @ptrCast(@alignCast(k_mean + @as(usize, h) * fa_d));
    const v = k_v4[lane] - km_v4[lane];
    const lmax = @max(@max(@abs(v[0]), @abs(v[1])), @max(@abs(v[2]), @abs(v[3])));
    const rmax = warpMax(lmax);
    const scale: f32 = if (rmax > 0.0) rmax / 127.0 else 1.0;
    const inv_scale: f32 = if (rmax > 0.0) 127.0 / rmax else 0.0;
    if (lane == 0) k_s[@as(usize, h) * s_kv + row] = scale;

    const dst = k_q + (@as(usize, h) * s_kv + row) * fa_d_u32;
    dst[lane] = quantI8Byte(v[0], inv_scale) |
        (quantI8Byte(v[1], inv_scale) << 8) |
        (quantI8Byte(v[2], inv_scale) << 16) |
        (quantI8Byte(v[3], inv_scale) << 24);
}

/// 1-pass coalesced SMEM quantize & transpose V `[s_kv, n_head, 128]` into per-tile-64 per-dim INT8 (`#107`):
/// `v_qt[n_head, n_tiles, 128, 16]` (`u32`, 16 u32 = 64 i8 along KV!) + `v_s[n_head, n_tiles, 128]` (`f32`).
/// Grid: (n_tiles, n_head, 1), Block: (128, 1, 1).
export fn flashAttnQuantV128(
    v: [*]const f32,
    v_qt: [*]align(16) u32,
    v_s: [*]f32,
    s_kv: u32,
    n_head: u32,
    n_tiles: u32,
) callconv(.kernel) void {
    const tile: u32 = @workGroupId(0);
    const h: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0); // 0..127

    const V4f = @Vector(4, f32);
    const V4u32 = @Vector(4, u32);
    const kv_base: u32 = tile * fa_bkv;
    const v_v4: [*]align(16) const V4f = @ptrCast(@alignCast(v));
    const stride_v4: usize = (@as(usize, n_head) * fa_d) >> 2;
    const h_off_v4: usize = (@as(usize, h) * fa_d) >> 2;

    // 1. Single 100%-coalesced `LDG.E.128` load of 64x128 tile into padded SMEM.
    const lr_base: u32 = tid >> 5; // 0..3
    const c4: u32 = tid & 31; // 0..31 (dims c4*4..c4*4+3)
    inline for (0..16) |it| {
        const r: u32 = @as(u32, @intCast(it)) * 4 + lr_base;
        const kv: u32 = kv_base + r;
        const val: V4f = if (kv < s_kv) v_v4[@as(usize, kv) * stride_v4 + h_off_v4 + c4] else @splat(0.0);
        qv_smem[r][c4 * 4 + 0] = val[0];
        qv_smem[r][c4 * 4 + 1] = val[1];
        qv_smem[r][c4 * 4 + 2] = val[2];
        qv_smem[r][c4 * 4 + 3] = val[3];
    }
    barSync();

    // 2. Scan column `d_i = tid` from SMEM (0 bank conflicts!) -> scale + `STG.E.128` packed output.
    const d_i: u32 = tid;
    var vmax: f32 = 0.0;
    var j: u32 = 0;
    while (j < fa_bkv) : (j += 1) {
        vmax = @max(vmax, @abs(qv_smem[j][d_i]));
    }
    const scale: f32 = if (vmax > 0.0) vmax / 127.0 else 1.0;
    const inv_scale: f32 = if (vmax > 0.0) 127.0 / vmax else 0.0;

    const tile_idx: usize = @as(usize, h) * n_tiles + tile;
    v_s[tile_idx * fa_d + d_i] = scale;

    const dst_v4: [*]align(16) V4u32 = @ptrCast(@alignCast(v_qt + (tile_idx * fa_d + d_i) * 16));
    inline for (0..4) |g4| {
        var pack: V4u32 = undefined;
        inline for (0..4) |w| {
            const r0: u32 = (@as(u32, @intCast(g4)) * 4 + @as(u32, @intCast(w))) * 4;
            pack[w] = quantI8Byte(qv_smem[r0 + 0][d_i], inv_scale) |
                (quantI8Byte(qv_smem[r0 + 1][d_i], inv_scale) << 8) |
                (quantI8Byte(qv_smem[r0 + 2][d_i], inv_scale) << 16) |
                (quantI8Byte(qv_smem[r0 + 3][d_i], inv_scale) << 24);
        }
        dst_v4[g4] = pack;
    }
}

// Pure INT8 FlashAttention SMEM tiles (0 bank conflicts):
// - sQ: [64][36] u32 = 9,216 B (32 u32 + 4 pad -> 0 bank conflicts)
// - sK: [64][36] u32 = 9,216 B
// Double-buffered XOR-swizzled SMEM for `flashAttnInt8Imma128` (`45.5 KiB <= 48 KiB`, 0 bank conflicts, `#85`):
// - `fa_sq`:  64 x 128 B =  8 KiB (`swiz = c ^ (r & 7)`)
// - `fa_sk`:  2 x 64 x 128 B = 16 KiB (`cp.async.cg` double-buffered)
// - `fa_svt`: 2 x 128 x 64 B = 16 KiB (`cp.async.cg` double-buffered, `swiz = c ^ ((r >> 1) & 3)`)
// - `fa_sp`:  64 x 64 B = 4 KiB (`swiz = c ^ ((r >> 1) & 3)`)
// - `fa_sks`/`fa_svs`: 2 x (256 + 512) B = 1.5 KiB (`cp.async.ca` 4B)
var fa_sq: [fa_bq * 32]u32 align(16) addrspace(.shared) = undefined;
var fa_sk: [2][fa_bkv * 32]u32 align(16) addrspace(.shared) = undefined;
var fa_svt: [2][fa_d * 16]u32 align(16) addrspace(.shared) = undefined;
var fa_sp: [fa_bq * 16]u32 align(16) addrspace(.shared) = undefined;
var fa_sks: [2][fa_bkv]f32 align(16) addrspace(.shared) = undefined;
var fa_svs: [2][fa_d]f32 align(16) addrspace(.shared) = undefined;

inline fn fa128IssueKvStage(
    stage: u32,
    tile: u32,
    h: u32,
    s_kv: u32,
    n_tiles: u32,
    tid: u32,
    k_base: u64,
    ks_base: u64,
    v_base: u64,
    vs_base: u64,
    sk_base: u32,
    sks_base: u32,
    svt_base: u32,
    svs_base: u32,
) void {
    const kv_base: u32 = tile * fa_bkv;
    const k_head_base: u64 = @as(u64, h) * s_kv;
    const max_kv: u32 = if (s_kv > 0) s_kv - 1 else 0;
    const sk_stage: u32 = sk_base + stage * (fa_bkv * 32 * 4);
    const svt_stage: u32 = svt_base + stage * (fa_d * 16 * 4);
    const sks_stage: u32 = sks_base + stage * (fa_bkv * 4);
    const svs_stage: u32 = svs_base + stage * (fa_d * 4);

    // K[64][128B] = 512 chunks / 128 threads = 4 chunks/thread (`cp.async.cg`).
    inline for (0..4) |it| {
        const ki: u32 = tid + @as(u32, @intCast(it)) * 128;
        const r: u32 = ki >> 3; // 0..63
        const c4: u32 = ki & 7; // 0..7
        const swiz_c: u32 = c4 ^ (r & 7);
        const gk: u32 = kv_base + r;
        const gk_safe: u32 = @min(gk, max_kv);
        const g_addr: u64 = k_base + ((k_head_base + gk_safe) * 8 + c4) * 16;
        cpAsyncCg16(sk_stage + ((r << 3) | swiz_c) * 16, g_addr, if (gk < s_kv) 16 else 0);
    }
    if (tid < fa_bkv) {
        const gk: u32 = kv_base + tid;
        const gk_safe: u32 = @min(gk, max_kv);
        cpAsyncCa4(sks_stage + tid * 4, ks_base + (k_head_base + gk_safe) * 4, if (gk < s_kv) 4 else 0);
    }

    // V_qt[128][64B] = 512 chunks / 128 threads = 4 chunks/thread (`cp.async.cg`).
    const v_tile_base: u64 = (@as(u64, h) * n_tiles + tile) * fa_d;
    inline for (0..4) |it| {
        const vi: u32 = tid + @as(u32, @intCast(it)) * 128;
        const d_i: u32 = vi >> 2; // 0..127
        const c4: u32 = vi & 3; // 0..3
        const swiz_c: u32 = c4 ^ ((d_i >> 1) & 3);
        const g_addr: u64 = v_base + ((v_tile_base + d_i) * 4 + c4) * 16;
        cpAsyncCg16(svt_stage + ((d_i << 2) | swiz_c) * 16, g_addr, 16);
    }
    cpAsyncCa4(svs_stage + tid * 4, vs_base + (v_tile_base + tid) * 4, 4);
}

/// Pure INT8 FlashAttention (`d_head = 128`, BOTH `Q@K^T` and `P@V` on `IMMA.16832`!).
/// Upgraded with 2-stage `cp.async.cg` K/V pipelining + `ldmatrix.x4` + XOR SMEM swizzle (`#85`).
/// Grid: (ceil(s_q / 64), n_head, 1), Block: (128, 1, 1) (4 warps x 16 Q rows = 64 Q rows).
/// Output `out`: `[s_q, n_head, 128]` f32.
/// `causal_offset`: if `is_causal != 0`, query `q_row` attends only to `kv <= causal_offset + q_row`.
export fn flashAttnInt8Imma128(
    q_q: [*]align(16) const u32,
    q_s: [*]const f32,
    k_q: [*]align(16) const u32,
    k_s: [*]const f32,
    v_qt: [*]align(16) const u32,
    v_s: [*]const f32,
    out: [*]f32,
    s_q: u32,
    s_kv: u32,
    n_head: u32,
    is_causal: u32,
    causal_offset: u32,
) callconv(.kernel) void {
    const q_tile: u32 = @workGroupId(0) * fa_bq;
    const h: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5; // 0..3
    const lane: u32 = tid & 31;
    const group: u32 = lane >> 2; // 0..7
    const tid4: u32 = lane & 3; // 0..3

    const n_tiles: u32 = (s_kv + fa_bkv - 1) / fa_bkv;
    const max_tile: u32 = if (is_causal != 0) blk: {
        const max_q_end = @min(s_q - 1, q_tile + fa_bq - 1);
        const max_kv = @min(s_kv - 1, causal_offset + max_q_end);
        break :blk (max_kv / fa_bkv) + 1;
    } else n_tiles;

    const q_base: u64 = @intFromPtr(q_q);
    const k_base: u64 = @intFromPtr(k_q);
    const ks_base: u64 = @intFromPtr(k_s);
    const v_base: u64 = @intFromPtr(v_qt);
    const vs_base: u64 = @intFromPtr(v_s);
    const sq_base: u32 = @truncate(@intFromPtr(&fa_sq[0]));
    const sk_base: u32 = @truncate(@intFromPtr(&fa_sk[0][0]));
    const svt_base: u32 = @truncate(@intFromPtr(&fa_svt[0][0]));
    const sp_base: u32 = @truncate(@intFromPtr(&fa_sp[0]));
    const sks_base: u32 = @truncate(@intFromPtr(&fa_sks[0][0]));
    const svs_base: u32 = @truncate(@intFromPtr(&fa_svs[0][0]));

    // 1. Load Q[64][128B] via `cp.async.cg` + prime KV tile 0 in the same group!
    const q_head_base: u64 = @as(u64, h) * s_q;
    const max_q: u32 = if (s_q > 0) s_q - 1 else 0;
    inline for (0..4) |it| {
        const qi: u32 = tid + @as(u32, @intCast(it)) * 128;
        const r: u32 = qi >> 3;
        const c4: u32 = qi & 7;
        const swiz_c: u32 = c4 ^ (r & 7);
        const gr: u32 = q_tile + r;
        const gr_safe: u32 = @min(gr, max_q);
        const g_addr: u64 = q_base + ((q_head_base + gr_safe) * 8 + c4) * 16;
        cpAsyncCg16(sq_base + ((r << 3) | swiz_c) * 16, g_addr, if (gr < s_q) 16 else 0);
    }
    if (max_tile > 0) {
        fa128IssueKvStage(0, 0, h, s_kv, n_tiles, tid, k_base, ks_base, v_base, vs_base, sk_base, sks_base, svt_base, svs_base);
    }
    cpAsyncCommit();

    const wr0: u32 = warp * 16 + group;
    const wr1: u32 = wr0 + 8;
    const gr0: u32 = q_tile + wr0;
    const gr1: u32 = q_tile + wr1;
    const qs0: f32 = if (gr0 < s_q) q_s[q_head_base + gr0] else 0.0;
    const qs1: f32 = if (gr1 < s_q) q_s[q_head_base + gr1] else 0.0;

    // Precompute `ldmatrix.x4` SMEM addresses for Q (4 waves), K (4 waves x 4 pairs), P (2 waves).
    const lane_a_row: u32 = warp * 16 + (lane & 15);
    const lane_a_c: u32 = lane >> 4;
    const lane_b_hi: u32 = lane >> 4;
    const lane_b_c: u32 = (lane >> 3) & 1;
    const lane_b_r: u32 = lane & 7;

    var q_ld_addr: [4]u32 = undefined;
    inline for (0..4) |ks| {
        const swiz_c = (@as(u32, @intCast(ks)) * 2 + lane_a_c) ^ (lane_a_row & 7);
        q_ld_addr[ks] = sq_base + ((lane_a_row << 3) | swiz_c) * 16;
    }
    var p_ld_addr: [2]u32 = undefined;
    inline for (0..2) |kw| {
        const swiz_c = (@as(u32, @intCast(kw)) * 2 + lane_a_c) ^ ((lane_a_row >> 1) & 3);
        p_ld_addr[kw] = sp_base + ((lane_a_row << 2) | swiz_c) * 16;
    }

    var row_max0: f32 = -1e30;
    var row_max1: f32 = -1e30;
    var row_sum0: f32 = 0.0;
    var row_sum1: f32 = 0.0;
    var out_acc: [16][4]f32 = @splat(@splat(0.0));

    var stage: u32 = 0;
    var tile: u32 = 0;
    while (tile < max_tile) : (tile += 1) {
        cpAsyncWait(0);
        barSync();

        // Overlap next KV tile DMA completely with current tile's Q@K^T + Softmax + P@V!
        const next_stage: u32 = stage ^ 1;
        if (tile + 1 < max_tile) {
            fa128IssueKvStage(next_stage, tile + 1, h, s_kv, n_tiles, tid, k_base, ks_base, v_base, vs_base, sk_base, sks_base, svt_base, svs_base);
        }
        cpAsyncCommit();

        const kv_base: u32 = tile * fa_bkv;
        const sk_stage: u32 = sk_base + stage * (fa_bkv * 32 * 4);
        const svt_stage: u32 = svt_base + stage * (fa_d * 16 * 4);

        // 2c. Scores S[16, 64] = Q_q[16, 128] @ K_q[64, 128]^T via `ldmatrix.x4` + 32 IMMA.16832!
        var s_i32: [8][4]i32 = @splat(@splat(0));
        inline for (0..4) |ks| {
            const qf = ldmatrixX4(q_ld_addr[ks]);
            const c_base: u32 = @as(u32, @intCast(ks)) * 2;
            inline for (0..4) |nb| {
                const kr = (@as(u32, @intCast(nb)) * 2 + lane_b_hi) * 8 + lane_b_r;
                const swiz_c = (c_base + lane_b_c) ^ (kr & 7);
                const kf = ldmatrixX4(sk_stage + ((kr << 3) | swiz_c) * 16);
                imma16832Acc(&s_i32[nb * 2 + 0], qf[0], qf[1], qf[2], qf[3], kf[0], kf[1]);
                imma16832Acc(&s_i32[nb * 2 + 1], qf[0], qf[1], qf[2], qf[3], kf[2], kf[3]);
            }
        }

        // 2d. Dequantize S -> f32, mask OOB/causal, online softmax across 64 KV cols.
        var s_f32: [8][4]f32 = undefined;
        var lmax0: f32 = -1e30;
        var lmax1: f32 = -1e30;
        const lim0: u32 = if (is_causal != 0) causal_offset + gr0 else s_kv;
        const lim1: u32 = if (is_causal != 0) causal_offset + gr1 else s_kv;
        inline for (0..8) |ni| {
            const lc0 = @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const lc1 = lc0 + 1;
            const gk0 = kv_base + lc0;
            const gk1 = kv_base + lc1;
            const ks0 = fa_sks[stage][lc0];
            const ks1 = fa_sks[stage][lc1];

            const ok00 = gk0 < s_kv and (is_causal == 0 or gk0 <= lim0);
            const ok01 = gk1 < s_kv and (is_causal == 0 or gk1 <= lim0);
            const ok10 = gk0 < s_kv and (is_causal == 0 or gk0 <= lim1);
            const ok11 = gk1 < s_kv and (is_causal == 0 or gk1 <= lim1);

            const v0 = if (ok00) @as(f32, @floatFromInt(s_i32[ni][0])) * (qs0 * ks0) else -1e30;
            const v1 = if (ok01) @as(f32, @floatFromInt(s_i32[ni][1])) * (qs0 * ks1) else -1e30;
            const v2 = if (ok10) @as(f32, @floatFromInt(s_i32[ni][2])) * (qs1 * ks0) else -1e30;
            const v3 = if (ok11) @as(f32, @floatFromInt(s_i32[ni][3])) * (qs1 * ks1) else -1e30;
            s_f32[ni][0] = v0;
            s_f32[ni][1] = v1;
            s_f32[ni][2] = v2;
            s_f32[ni][3] = v3;
            lmax0 = @max(lmax0, @max(v0, v1));
            lmax1 = @max(lmax1, @max(v2, v3));
        }
        lmax0 = @max(lmax0, shflBflyF32(lmax0, 1));
        lmax0 = @max(lmax0, shflBflyF32(lmax0, 2));
        lmax1 = @max(lmax1, shflBflyF32(lmax1, 1));
        lmax1 = @max(lmax1, shflBflyF32(lmax1, 2));

        const new_max0 = @max(row_max0, lmax0);
        const new_max1 = @max(row_max1, lmax1);
        const rescale0 = if (row_max0 > -1e29) fastExp(row_max0 - new_max0) else 0.0;
        const rescale1 = if (row_max1 > -1e29) fastExp(row_max1 - new_max1) else 0.0;

        inline for (0..16) |di| {
            out_acc[di][0] *= rescale0;
            out_acc[di][1] *= rescale0;
            out_acc[di][2] *= rescale1;
            out_acc[di][3] *= rescale1;
        }

        const tile_scale0: f32 = if (lmax0 > -1e29) fastExp(lmax0 - new_max0) else 0.0;
        const tile_scale1: f32 = if (lmax1 > -1e29) fastExp(lmax1 - new_max1) else 0.0;
        var lsum0: f32 = 0.0;
        var lsum1: f32 = 0.0;
        const p_inv_scale: f32 = 255.0;
        const wr0_swiz_mask: u32 = (wr0 >> 1) & 3;
        const wr1_swiz_mask: u32 = (wr1 >> 1) & 3;
        inline for (0..8) |ni| {
            const p0: f32 = if (s_f32[ni][0] > -1e29) fastExp(s_f32[ni][0] - lmax0) else 0.0;
            const p1: f32 = if (s_f32[ni][1] > -1e29) fastExp(s_f32[ni][1] - lmax0) else 0.0;
            const p2: f32 = if (s_f32[ni][2] > -1e29) fastExp(s_f32[ni][2] - lmax1) else 0.0;
            const p3: f32 = if (s_f32[ni][3] > -1e29) fastExp(s_f32[ni][3] - lmax1) else 0.0;
            lsum0 += p0 + p1;
            lsum1 += p2 + p3;

            const q01: u32 = quantU8Byte(p0, p_inv_scale) | (quantU8Byte(p1, p_inv_scale) << 8);
            const q23: u32 = quantU8Byte(p2, p_inv_scale) | (quantU8Byte(p3, p_inv_scale) << 8);
            const peer01: u32 = @bitCast(prim.shflBflyI32(@bitCast(q01), 1));
            const peer23: u32 = @bitCast(prim.shflBflyI32(@bitCast(q23), 1));
            if ((tid4 & 1) == 0) {
                const w_col: u32 = @as(u32, @intCast(ni)) * 2 + (tid4 >> 1);
                const c4: u32 = w_col >> 2;
                const sub: u32 = w_col & 3;
                fa_sp[(((wr0 << 2) | (c4 ^ wr0_swiz_mask)) << 2) | sub] = q01 | (peer01 << 16);
                fa_sp[(((wr1 << 2) | (c4 ^ wr1_swiz_mask)) << 2) | sub] = q23 | (peer23 << 16);
            }
        }
        lsum0 += shflBflyF32(lsum0, 1);
        lsum0 += shflBflyF32(lsum0, 2);
        lsum1 += shflBflyF32(lsum1, 1);
        lsum1 += shflBflyF32(lsum1, 2);

        row_sum0 = @mulAdd(f32, lsum0, tile_scale0, row_sum0 * rescale0);
        row_sum1 = @mulAdd(f32, lsum1, tile_scale1, row_sum1 * rescale1);
        row_max0 = new_max0;
        row_max1 = new_max1;

        prim.barWarpSync();

        // 2e. Output O[16, 128] += (P_u8[16, 64] @ V_qt_s8[128, 64]^T) via `ldmatrix.x4` + 32 IMMA u8.s8!
        const s_p0: f32 = tile_scale0 * (1.0 / 255.0);
        const s_p1: f32 = tile_scale1 * (1.0 / 255.0);
        const pv_a0 = ldmatrixX4(p_ld_addr[0]);
        const pv_a1 = ldmatrixX4(p_ld_addr[1]);

        inline for (0..8) |db| {
            var pv0: [4]i32 = .{ 0, 0, 0, 0 };
            var pv1: [4]i32 = .{ 0, 0, 0, 0 };
            const dr = (@as(u32, @intCast(db)) * 2 + lane_b_hi) * 8 + lane_b_r;
            const swiz0 = lane_b_c ^ ((dr >> 1) & 3);
            const vf0 = ldmatrixX4(svt_stage + ((dr << 2) | swiz0) * 16);
            imma16832U8S8Acc(&pv0, pv_a0[0], pv_a0[1], pv_a0[2], pv_a0[3], vf0[0], vf0[1]);
            imma16832U8S8Acc(&pv1, pv_a0[0], pv_a0[1], pv_a0[2], pv_a0[3], vf0[2], vf0[3]);

            const swiz1 = (2 + lane_b_c) ^ ((dr >> 1) & 3);
            const vf1 = ldmatrixX4(svt_stage + ((dr << 2) | swiz1) * 16);
            imma16832U8S8Acc(&pv0, pv_a1[0], pv_a1[1], pv_a1[2], pv_a1[3], vf1[0], vf1[1]);
            imma16832U8S8Acc(&pv1, pv_a1[0], pv_a1[1], pv_a1[2], pv_a1[3], vf1[2], vf1[3]);

            const di0 = db * 2 + 0;
            const c00: u32 = @as(u32, @intCast(di0)) * 8 + tid4 * 2;
            const vs00 = fa_svs[stage][c00];
            const vs01 = fa_svs[stage][c00 + 1];
            out_acc[di0][0] = @mulAdd(f32, @floatFromInt(pv0[0]), vs00 * s_p0, out_acc[di0][0]);
            out_acc[di0][1] = @mulAdd(f32, @floatFromInt(pv0[1]), vs01 * s_p0, out_acc[di0][1]);
            out_acc[di0][2] = @mulAdd(f32, @floatFromInt(pv0[2]), vs00 * s_p1, out_acc[di0][2]);
            out_acc[di0][3] = @mulAdd(f32, @floatFromInt(pv0[3]), vs01 * s_p1, out_acc[di0][3]);

            const di1 = db * 2 + 1;
            const c10: u32 = @as(u32, @intCast(di1)) * 8 + tid4 * 2;
            const vs10 = fa_svs[stage][c10];
            const vs11 = fa_svs[stage][c10 + 1];
            out_acc[di1][0] = @mulAdd(f32, @floatFromInt(pv1[0]), vs10 * s_p0, out_acc[di1][0]);
            out_acc[di1][1] = @mulAdd(f32, @floatFromInt(pv1[1]), vs11 * s_p0, out_acc[di1][1]);
            out_acc[di1][2] = @mulAdd(f32, @floatFromInt(pv1[2]), vs10 * s_p1, out_acc[di1][2]);
            out_acc[di1][3] = @mulAdd(f32, @floatFromInt(pv1[3]), vs11 * s_p1, out_acc[di1][3]);
            // Prevent ptxas from hoisting all 32 `ldmatrix.x4` across `db = 0..15` (0 spills!).
            asm volatile ("" ::: .{ .memory = true });
        }

        stage = next_stage;
    }
    cpAsyncWait(0);

    // 3. Normalize and write O[s_q, n_head, 128].
    const inv_sum0: f32 = if (row_sum0 > 0.0) 1.0 / row_sum0 else 0.0;
    const inv_sum1: f32 = if (row_sum1 > 0.0) 1.0 / row_sum1 else 0.0;
    inline for (0..16) |di| {
        const c0: u32 = @as(u32, @intCast(di)) * 8 + tid4 * 2;
        const c1: u32 = c0 + 1;
        if (gr0 < s_q) {
            const dst0 = out + (@as(usize, gr0) * n_head + h) * fa_d;
            dst0[c0] = out_acc[di][0] * inv_sum0;
            dst0[c1] = out_acc[di][1] * inv_sum0;
        }
        if (gr1 < s_q) {
            const dst1 = out + (@as(usize, gr1) * n_head + h) * fa_d;
            dst1[c0] = out_acc[di][2] * inv_sum1;
            dst1[c1] = out_acc[di][3] * inv_sum1;
        }
    }
}

// ============================================================================
// 4. Generic 2D VAE Kernels (`Qwen-Image-2.1` RGBA WanVAE & `flux2-vae`)
// ============================================================================

var vae_norm_smem: [4]f32 addrspace(.shared) = undefined;

/// Channel-wise `RMS_norm` (`F.normalize(x, dim=-1) * sqrt(C) * gamma`) + optional SiLU.
/// `x`, `out`: `[n_pix, c_dim]` f32 (`NHWC`); `gamma`: `[c_dim]` f32.
/// Grid: (n_pix, 1, 1), Block: (128, 1, 1).
export fn vaeRmsNormSilu(
    x: [*]const f32,
    gamma: [*]const f32,
    out: [*]f32,
    c_dim: u32,
    do_silu: u32,
) callconv(.kernel) void {
    const pix: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src = x + @as(usize, pix) * c_dim;
    const dst = out + @as(usize, pix) * c_dim;
    const aligned4: bool = (c_dim & 3) == 0 and (@intFromPtr(src) & 15) == 0 and (@intFromPtr(dst) & 15) == 0 and (@intFromPtr(gamma) & 15) == 0;

    var ss: f32 = 0.0;
    if (aligned4) {
        const V4f = @Vector(4, f32);
        const src_v4: [*]align(16) const V4f = @ptrCast(@alignCast(src));
        const c_v4: u32 = c_dim >> 2;
        var c4: u32 = tid;
        while (c4 < c_v4) : (c4 += 128) {
            const v = src_v4[c4];
            ss = @mulAdd(f32, v[0], v[0], ss);
            ss = @mulAdd(f32, v[1], v[1], ss);
            ss = @mulAdd(f32, v[2], v[2], ss);
            ss = @mulAdd(f32, v[3], v[3], ss);
        }
    } else {
        var c: u32 = tid;
        while (c < c_dim) : (c += 128) {
            const v = src[c];
            ss = @mulAdd(f32, v, v, ss);
        }
    }
    const wsum = prim.warpSum(ss);
    if (lane == 0) vae_norm_smem[warp] = wsum;
    barSync();

    const total_ss = (vae_norm_smem[0] + vae_norm_smem[1]) + (vae_norm_smem[2] + vae_norm_smem[3]);
    const scale: f32 = @sqrt(@as(f32, @floatFromInt(c_dim))) / @max(@sqrt(total_ss), 1e-12);

    if (aligned4) {
        const V4f = @Vector(4, f32);
        const src_v4: [*]align(16) const V4f = @ptrCast(@alignCast(src));
        const gam_v4: [*]align(16) const V4f = @ptrCast(@alignCast(gamma));
        const dst_v4: [*]align(16) V4f = @ptrCast(@alignCast(dst));
        const c_v4: u32 = c_dim >> 2;
        var c4: u32 = tid;
        while (c4 < c_v4) : (c4 += 128) {
            const xv = src_v4[c4];
            const gv = gam_v4[c4];
            var yv: V4f = undefined;
            inline for (0..4) |k| {
                var y = xv[k] * scale * gv[k];
                if (do_silu != 0) y = y / (1.0 + fastExp(-y));
                yv[k] = y;
            }
            dst_v4[c4] = yv;
        }
    } else {
        var c: u32 = tid;
        while (c < c_dim) : (c += 128) {
            var y = src[c] * scale * gamma[c];
            if (do_silu != 0) {
                y = y / (1.0 + fastExp(-y));
            }
            dst[c] = y;
        }
    }
}

/// Implicit-GEMM BF16 Tensor Core `Conv2d` (`HMMA.16816`, `k = 1` or `3`, `stride = 1` or `2`).
/// 128x64x32 (BF16) 2-stage double-buffered pipeline with XOR-swizzled SMEM (0 bank conflicts),
/// `cp.async.cg` weight streaming, vectorized 128-bit f32->bf16x2 input packing, precomputed
/// `(oy, ox)` pixel table (0 divisions in inner loop), and `ldmatrix.x4` fragment loads.
/// - `x`: `[h_in, w_in, c_in]` f32 (`NHWC`)
/// - `w`: `[c_out, k_size * k_size, c_in_pad / 2]` u32 (packed `bf16x2`, `c_in_pad = alignUp(c_in, 16)`)
/// - `bias`: `[c_out]` f32
/// - `residual`: `[h_out * w_out, c_out]` f32 (used when `add_res != 0`)
/// - `out`: `[h_out * w_out, c_out]` f32 (`NHWC`)
/// Grid: (ceil(c_out / 128), ceil((h_out * w_out) / 128), 1), Block: (256, 1, 1).
const vae_bm: u32 = 128;
const vae_bn: u32 = 128;
const vae_bk_u32: u32 = 16; // 32 bf16 = 64 B = 4 x 16 B chunks per row

// Total static SMEM: 16 KiB (sA) + 16 KiB (sB) + 1 KiB (oy/ox) = 33 KiB <= 48 KiB (2 CTAs/SM!).
var vae_sa: [2][vae_bm * vae_bk_u32]u32 align(16) addrspace(.shared) = undefined;
var vae_sb: [2][vae_bn * vae_bk_u32]u32 align(16) addrspace(.shared) = undefined;
var vae_oy: [vae_bm]i32 addrspace(.shared) = undefined;
var vae_ox: [vae_bm]i32 addrspace(.shared) = undefined;

inline fn vaeIssueWeightStage(
    stage: u32,
    tap: u32,
    ku: u32,
    cta_n: u32,
    c_out: u32,
    n_taps: u32,
    c_in_u32: u32,
    tid: u32,
    w_base: usize,
    sb_base: u32,
) void {
    const sb_stage: u32 = sb_base + stage * (vae_bn * vae_bk_u32 * 4);
    const max_n: u32 = c_out - 1;
    const max_ku: u32 = c_in_u32 - 4;
    // 128 rows x 4 chunks of 16B = 512 chunks / 256 threads = 2 cp.async.cg per thread.
    inline for (0..2) |it| {
        const idx: u32 = @as(u32, @intCast(it)) * 256 + tid;
        const r: u32 = idx >> 2;
        const c4: u32 = idx & 3;
        const swiz_c: u32 = c4 ^ ((r >> 1) & 3);
        const wn: u32 = cta_n + r;
        const ku_off: u32 = ku + c4 * 4;
        const g_n: u32 = @min(wn, max_n);
        const g_ku: u32 = @min(ku_off, max_ku);
        const dst: u32 = sb_stage + ((r << 2) | swiz_c) * 16;
        const src: usize = w_base + ((@as(usize, g_n) * n_taps + tap) * c_in_u32 + g_ku) * 4;
        const nbytes: u32 = if (wn < c_out and ku_off < c_in_u32) 16 else 0;
        cpAsyncCg16(dst, src, nbytes);
    }
}

inline fn vaeLoadInputStage(
    stage: u32,
    ky: i32,
    kx: i32,
    ku: u32,
    x: [*]const f32,
    x_v4: [*]align(16) const @Vector(4, f32),
    c_in: u32,
    c_in_aligned4: bool,
    hi_i: i32,
    wi_i: i32,
    w_in: u32,
    tid: u32,
) void {
    // 128 rows x 8 groups of 4 f32 (2 u32) = 1024 groups / 256 threads = 4 groups/thread.
    // 8 consecutive threads read 32 contiguous f32 (128 B cache line) from the same input pixel!
    const c2: u32 = tid & 7; // 0..7 (4 f32 -> 2 u32)
    const c4: u32 = c2 >> 1; // 0..3 (16B chunk)
    const h2: u32 = (c2 & 1) << 1; // 0 or 2 (u32 offset within 16B chunk)
    const kc: u32 = ku * 2 + c2 * 4;
    const t_row: u32 = tid >> 3; // 0..31

    inline for (0..4) |it| {
        const r: u32 = @as(u32, @intCast(it)) * 32 + t_row;
        const iy: i32 = vae_oy[r] + ky;
        const ix: i32 = vae_ox[r] + kx;
        var p0: u32 = 0;
        var p1: u32 = 0;
        if (iy >= 0 and iy < hi_i and ix >= 0 and ix < wi_i and kc < c_in) {
            const base: usize = (@as(usize, @intCast(iy)) * w_in + @as(usize, @intCast(ix))) * c_in;
            if (c_in_aligned4 and kc + 3 < c_in) {
                const v = x_v4[(base + kc) >> 2];
                p0 = f32x2ToBf16x2(v[0], v[1]);
                p1 = f32x2ToBf16x2(v[2], v[3]);
            } else {
                const v0: f32 = x[base + kc];
                const v1: f32 = if (kc + 1 < c_in) x[base + kc + 1] else 0.0;
                const v2: f32 = if (kc + 2 < c_in) x[base + kc + 2] else 0.0;
                const v3: f32 = if (kc + 3 < c_in) x[base + kc + 3] else 0.0;
                p0 = f32x2ToBf16x2(v0, v1);
                p1 = f32x2ToBf16x2(v2, v3);
            }
        }
        const swiz_c: u32 = c4 ^ ((r >> 1) & 3);
        const dst_off: u32 = (((r << 2) | swiz_c) << 2) | h2;
        vae_sa[stage][dst_off + 0] = p0;
        vae_sa[stage][dst_off + 1] = p1;
    }
}

export fn vaeConv2dHmma(
    x: [*]const f32,
    w: [*]const u32,
    bias: [*]const f32,
    residual: [*]const f32,
    out: [*]f32,
    h_in: u32,
    w_in: u32,
    c_in: u32,
    h_out: u32,
    w_out: u32,
    c_out: u32,
    k_size: u32,
    stride: u32,
    add_res: u32,
) callconv(.kernel) void {
    const cta_n: u32 = @workGroupId(0) * vae_bn;
    const cta_m: u32 = @workGroupId(1) * vae_bm;
    const tid: u32 = @workItemId(0); // 0..255
    const warp: u32 = tid >> 5; // 0..7
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp >> 2) * 64; // 0 or 64 (2x4 warp grid)
    const warp_n: u32 = (warp & 3) * 32; // 0, 32, 64, 96
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const n_out_pix: u32 = h_out * w_out;
    const n_taps: u32 = k_size * k_size;
    const c_in_pad: u32 = (c_in + 15) & ~@as(u32, 15);
    const c_in_u32: u32 = c_in_pad >> 1;
    const n_k_tiles: u32 = (c_in_u32 + vae_bk_u32 - 1) / vae_bk_u32;
    const total_steps: u32 = n_taps * n_k_tiles;
    const pad: i32 = if (k_size == 3 and stride == 1) 1 else 0;
    const hi_i: i32 = @intCast(h_in);
    const wi_i: i32 = @intCast(w_in);
    const stride_i: i32 = @intCast(stride);

    // Precompute base `(oy * stride - pad, ox * stride - pad)` once per CTA (0 divisions in inner loop!).
    if (tid < vae_bm) {
        const opix: u32 = cta_m + tid;
        if (opix < n_out_pix) {
            const oy: i32 = @intCast(opix / w_out);
            const ox: i32 = @intCast(opix % w_out);
            vae_oy[tid] = oy * stride_i - pad;
            vae_ox[tid] = ox * stride_i - pad;
        } else {
            vae_oy[tid] = -1000000;
            vae_ox[tid] = -1000000;
        }
    }
    barSync();

    const sa_base: u32 = @truncate(@intFromPtr(&vae_sa[0][0]));
    const sb_base: u32 = @truncate(@intFromPtr(&vae_sb[0][0]));
    const w_base: usize = @intFromPtr(w);
    const x_v4: [*]align(16) const @Vector(4, f32) = @ptrCast(@alignCast(x));
    const c_in_aligned4: bool = (c_in & 3) == 0 and (@intFromPtr(x) & 15) == 0;

    // Precompute `ldmatrix.x4` SMEM offsets for stage 0 (stage 1 adds constant stride).
    const lane_a_r: u32 = lane & 15;
    const lane_a_c: u32 = lane >> 4;
    const lane_b_hi: u32 = lane >> 4;
    const lane_b_c: u32 = (lane >> 3) & 1;
    const lane_b_r: u32 = lane & 7;

    var acc: [4][4][4]f32 = @splat(@splat(@splat(0.0)));

    // Prologue: load step 0 (`tap = 0, ku = 0`) into stage 0.
    vaeIssueWeightStage(0, 0, 0, cta_n, c_out, n_taps, c_in_u32, tid, w_base, sb_base);
    cpAsyncCommit();
    vaeLoadInputStage(0, 0, 0, 0, x, x_v4, c_in, c_in_aligned4, hi_i, wi_i, w_in, tid);

    var stage: u32 = 0;
    var step: u32 = 0;
    var cur_tap: u32 = 0;
    var cur_kt: u32 = 0;
    while (step < total_steps) : (step += 1) {
        cpAsyncWait(0);
        barSync();

        const next_stage: u32 = stage ^ 1;
        // Advance `(cur_tap, cur_kt)` to `step + 1` and overlap weight DMA + input packing!
        var next_kt: u32 = cur_kt + 1;
        var next_tap: u32 = cur_tap;
        if (next_kt >= n_k_tiles) {
            next_kt = 0;
            next_tap += 1;
        }
        if (step + 1 < total_steps) {
            const next_ku: u32 = next_kt * vae_bk_u32;
            vaeIssueWeightStage(next_stage, next_tap, next_ku, cta_n, c_out, n_taps, c_in_u32, tid, w_base, sb_base);
            cpAsyncCommit();
            const n_ky: i32 = @intCast(next_tap / k_size);
            const n_kx: i32 = @intCast(next_tap % k_size);
            vaeLoadInputStage(next_stage, n_ky, n_kx, next_ku, x, x_v4, c_in, c_in_aligned4, hi_i, wi_i, w_in, tid);
        }

        const sa_stage: u32 = sa_base + stage * (vae_bm * vae_bk_u32 * 4);
        const sb_stage: u32 = sb_base + stage * (vae_bn * vae_bk_u32 * 4);

        // Compute 2 waves of `HMMA.16816` (32 BF16 total) via `ldmatrix.x4` (0 bank conflicts!).
        inline for (0..2) |kw| {
            const c_base: u32 = @as(u32, @intCast(kw)) * 2;
            var a_frag: [4][4]u32 = undefined;
            inline for (0..4) |mi| {
                const ar: u32 = warp_m + @as(u32, @intCast(mi)) * 16 + lane_a_r;
                const swiz_a: u32 = (c_base + lane_a_c) ^ ((ar >> 1) & 3);
                a_frag[mi] = ldmatrixX4(sa_stage + ((ar << 2) | swiz_a) * 16);
            }
            inline for (0..2) |nb| {
                const br: u32 = warp_n + (@as(u32, @intCast(nb)) * 2 + lane_b_hi) * 8 + lane_b_r;
                const swiz_b: u32 = (c_base + lane_b_c) ^ ((br >> 1) & 3);
                const bf = ldmatrixX4(sb_stage + ((br << 2) | swiz_b) * 16);
                inline for (0..4) |mi| {
                    hmma16816Bf16Acc(&acc[mi][nb * 2 + 0], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], bf[0], bf[1]);
                    hmma16816Bf16Acc(&acc[mi][nb * 2 + 1], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], bf[2], bf[3]);
                }
            }
        }

        cur_tap = next_tap;
        cur_kt = next_kt;
        stage = next_stage;
    }

    // Load bias once per N tile and write `64 x 32` warp tile.
    var b_val: [4][2]f32 = undefined;
    inline for (0..4) |ni| {
        const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
        const c1 = c0 + 1;
        b_val[ni][0] = if (c0 < c_out) bias[c0] else 0.0;
        b_val[ni][1] = if (c1 < c_out) bias[c1] else 0.0;
    }

    inline for (0..4) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        if (r0 < n_out_pix) {
            const off = @as(usize, r0) * c_out;
            inline for (0..4) |ni| {
                const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
                const c1 = c0 + 1;
                if (c0 < c_out) {
                    var v = acc[mi][ni][0] + b_val[ni][0];
                    if (add_res != 0) v += residual[off + c0];
                    out[off + c0] = v;
                }
                if (c1 < c_out) {
                    var v = acc[mi][ni][1] + b_val[ni][1];
                    if (add_res != 0) v += residual[off + c1];
                    out[off + c1] = v;
                }
            }
        }
        if (r1 < n_out_pix) {
            const off = @as(usize, r1) * c_out;
            inline for (0..4) |ni| {
                const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
                const c1 = c0 + 1;
                if (c0 < c_out) {
                    var v = acc[mi][ni][2] + b_val[ni][0];
                    if (add_res != 0) v += residual[off + c0];
                    out[off + c0] = v;
                }
                if (c1 < c_out) {
                    var v = acc[mi][ni][3] + b_val[ni][1];
                    if (add_res != 0) v += residual[off + c1];
                    out[off + c1] = v;
                }
            }
        }
    }
}

/// 2x nearest-neighbor spatial upsample (`NHWC`: `[h_in, w_in, c] -> [2*h_in, 2*w_in, c]`).
/// Grid: (ceil(total / 256), 1, 1), Block: (256, 1, 1).
export fn vaeUpsample2xNearest(
    x: [*]const f32,
    out: [*]f32,
    h_in: u32,
    w_in: u32,
    c_dim: u32,
) callconv(.kernel) void {
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const w_out: u32 = w_in * 2;
    const total: u32 = (h_in * 2) * w_out * c_dim;
    if (idx >= total) return;

    const c: u32 = idx % c_dim;
    const pix: u32 = idx / c_dim;
    const oy: u32 = pix / w_out;
    const ox: u32 = pix % w_out;
    const src_idx: usize = (@as(usize, oy >> 1) * w_in + (ox >> 1)) * c_dim + c;
    out[idx] = x[src_idx];
}

/// `WanVAE` `DupUp3D(first_chunk=True)` shortcut added in-place to `out` (`NHWC`).
/// `x`: `[h_in, w_in, c_in]`, `out`: `[2*h_in, 2*w_in, c_out]`.
/// Grid: (ceil(total / 256), 1, 1), Block: (256, 1, 1).
export fn vaeDupUpShortcutAdd(
    x: [*]const f32,
    out: [*]f32,
    h_in: u32,
    w_in: u32,
    c_in: u32,
    c_out: u32,
    factor_t: u32,
) callconv(.kernel) void {
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const w_out: u32 = w_in * 2;
    const total: u32 = (h_in * 2) * w_out * c_out;
    if (idx >= total) return;

    const oc: u32 = idx % c_out;
    const pix: u32 = idx / c_out;
    const oy: u32 = pix / w_out;
    const ox: u32 = pix % w_out;
    const sy: u32 = oy & 1;
    const sx: u32 = ox & 1;
    const factor: u32 = factor_t * 4;
    const repeats: u32 = (c_out * factor) / c_in;
    const ft: u32 = factor_t - 1;
    const flat_u: u32 = oc * factor + ft * 4 + sy * 2 + sx;
    const src_c: u32 = flat_u / repeats;
    const src_idx: usize = (@as(usize, oy >> 1) * w_in + (ox >> 1)) * c_in + src_c;
    out[idx] += x[src_idx];
}

/// `WanVAE` `AvgDown3D` shortcut added in-place to `out` (`NHWC`, single frame `T = 1`).
/// `x`: `[h_in, w_in, c_in]`, `out`: `[h_out, w_out, c_out]`.
/// Grid: (ceil(total / 256), 1, 1), Block: (256, 1, 1).
export fn vaeAvgDownShortcutAdd(
    x: [*]const f32,
    out: [*]f32,
    h_in: u32,
    w_in: u32,
    c_in: u32,
    c_out: u32,
    factor_t: u32,
    factor_s: u32,
) callconv(.kernel) void {
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const h_out: u32 = h_in / factor_s;
    const w_out: u32 = w_in / factor_s;
    const total: u32 = h_out * w_out * c_out;
    if (idx >= total) return;

    const oc: u32 = idx % c_out;
    const pix: u32 = idx / c_out;
    const oy: u32 = pix / w_out;
    const ox: u32 = pix % w_out;

    const fs2: u32 = factor_s * factor_s;
    const factor: u32 = factor_t * fs2;
    const group_size: u32 = (c_in * factor) / c_out;
    const pad_t: u32 = factor_t - 1;

    var sum: f32 = 0.0;
    var g: u32 = 0;
    while (g < group_size) : (g += 1) {
        const u: u32 = oc * group_size + g;
        const ic: u32 = u / factor;
        const rem: u32 = u % factor;
        const ft: u32 = rem / fs2;
        if (ft >= pad_t) {
            const srem: u32 = rem % fs2;
            const sy: u32 = srem / factor_s;
            const sx: u32 = srem % factor_s;
            const iy: u32 = oy * factor_s + sy;
            const ix: u32 = ox * factor_s + sx;
            sum += x[(@as(usize, iy) * w_in + ix) * c_in + ic];
        }
    }
    out[idx] += sum / @as(f32, @floatFromInt(group_size));
}

// BF16 Tensor Core `HMMA.16816` single-head FlashAttention SMEM (`40.4 KiB <= 48 KiB`, 0 bank conflicts, `#107`):
// - `vma_sq`:  32 Q x 64 BF16 = 4 KiB (`swiz = c ^ (r & 7)`)
// - `vma_sk`:  64 K x 64 BF16 = 8 KiB (`swiz = c ^ (r & 7)`)
// - `vma_s`:   32 Q x 64 f32  = 8 KiB (tile scores)
// - `vma_sp`:  32 Q x 64 BF16 = 4 KiB (`swiz = c ^ (r & 7)`)
// - `vma_sv`:  16 KV x 512 BF16 = 16 KiB (`swiz = c ^ (r & 7)`, read via `ldmatrix.x4.trans`)
var vma_sq: [32 * 32]u32 align(16) addrspace(.shared) = undefined;
var vma_sk: [64 * 32]u32 align(16) addrspace(.shared) = undefined;
var vma_s_f32: [32 * 64]f32 align(16) addrspace(.shared) = undefined;
var vma_sp: [32 * 32]u32 align(16) addrspace(.shared) = undefined;
var vma_sv: [16 * 256]u32 align(16) addrspace(.shared) = undefined;
var vma_row_max: [32]f32 addrspace(.shared) = undefined;
var vma_row_sum: [32]f32 addrspace(.shared) = undefined;
var vma_rescale: [32]f32 addrspace(.shared) = undefined;

/// Single-head BF16 Tensor Core (`HMMA.16816` + `ldmatrix.x4[.trans]`) FlashAttention
/// for `Flux.2 VAE` (`D = 512`, `16384` pix) & `WanVAE` (`D = 768, 1152`, `4096` pix).
/// `qkv`: `[n_pix, 3 * d_dim]` f32 (`d_dim` multiple of 64); `out`: `[n_pix, d_dim]` f32.
/// Grid: (ceil(n_pix / 32), ceil(d_dim / 512), 1), Block: (256, 1, 1) (8 warps, 0 spills).
export fn vaeMidAttn1Head(
    qkv: [*]const f32,
    out: [*]f32,
    n_pix: u32,
    d_dim: u32,
) callconv(.kernel) void {
    const q_tile: u32 = @workGroupId(0) * 32;
    const d_tile: u32 = @workGroupId(1) * 512;
    const tid: u32 = @workItemId(0); // 0..255
    const warp: u32 = tid >> 5; // 0..7
    const lane: u32 = tid & 31;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;
    const warp_m: u32 = (warp >> 2) * 16; // 0 or 16
    const warp_qn: u32 = (warp & 3) * 16; // 0, 16, 32, 48 (for Q@K^T)
    const warp_d: u32 = (warp & 3) * 128; // 0, 128, 256, 384 (for P@V)

    const stride: usize = @as(usize, 3) * d_dim;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_dim)));
    const V4f = @Vector(4, f32);
    const qkv_v4: [*]align(16) const V4f = @ptrCast(@alignCast(qkv));
    const stride_v4: usize = stride >> 2;
    const d_v4: usize = @as(usize, d_dim) >> 2;

    const sq_base: u32 = @truncate(@intFromPtr(&vma_sq[0]));
    const sk_base: u32 = @truncate(@intFromPtr(&vma_sk[0]));
    const sp_base: u32 = @truncate(@intFromPtr(&vma_sp[0]));
    const sv_base: u32 = @truncate(@intFromPtr(&vma_sv[0]));

    if (tid < 32) {
        vma_row_max[tid] = -1e30;
        vma_row_sum[tid] = 0.0;
    }
    var out_acc: [16][4]f32 = @splat(@splat(0.0));
    barSync();

    const n_kv_tiles: u32 = (n_pix + 63) / 64;
    const qk_c2: u32 = tid & 15; // 0..15 (4 f32 -> 2 u32)
    const qk_c4: u32 = qk_c2 >> 1; // 0..7 (16B chunk)
    const qk_h2: u32 = (qk_c2 & 1) << 1; // 0 or 2
    const qk_row: u32 = tid >> 4; // 0..15

    const v_c2: u32 = tid & 127; // 0..127 (512 f32 across 128 threads!)
    const v_c4: u32 = v_c2 >> 1; // 0..63
    const v_h2: u32 = (v_c2 & 1) << 1;
    const v_row: u32 = tid >> 7; // 0..1

    const s_row: u32 = tid >> 3; // 0..31
    const s_t: u32 = tid & 7; // 0..7 (8 cols per thread)

    const lane_a_r: u32 = lane & 15;
    const lane_a_c: u32 = lane >> 4;
    const lane_b_hi: u32 = lane >> 4;
    const lane_b_c: u32 = (lane >> 3) & 1;
    const lane_b_r: u32 = lane & 7;

    var kv_tile: u32 = 0;
    while (kv_tile < n_kv_tiles) : (kv_tile += 1) {
        const kv_base: u32 = kv_tile * 64;

        // 1. Scores S[32, 64] = Q[32, d_dim] @ K[64, d_dim]^T via BF16 HMMA.16816.
        var s_acc: [2][4]f32 = @splat(@splat(0.0));
        var d_off_v4: usize = 0;
        while (d_off_v4 < d_v4) : (d_off_v4 += 16) {
            // Load Q[32][64 f32] -> vma_sq (2 V4f/thread, 100% coalesced).
            inline for (0..2) |it| {
                const r: u32 = @as(u32, @intCast(it)) * 16 + qk_row;
                const gr: u32 = q_tile + r;
                var p0: u32 = 0;
                var p1: u32 = 0;
                if (gr < n_pix) {
                    const v = qkv_v4[@as(usize, gr) * stride_v4 + d_off_v4 + qk_c2];
                    p0 = f32x2ToBf16x2(v[0], v[1]);
                    p1 = f32x2ToBf16x2(v[2], v[3]);
                }
                const swiz = qk_c4 ^ (r & 7);
                const off = (((r << 3) | swiz) << 2) | qk_h2;
                vma_sq[off + 0] = p0;
                vma_sq[off + 1] = p1;
            }
            // Load K[64][64 f32] -> vma_sk (4 V4f/thread, 100% coalesced).
            inline for (0..4) |it| {
                const r: u32 = @as(u32, @intCast(it)) * 16 + qk_row;
                const gk: u32 = kv_base + r;
                var p0: u32 = 0;
                var p1: u32 = 0;
                if (gk < n_pix) {
                    const v = qkv_v4[@as(usize, gk) * stride_v4 + d_v4 + d_off_v4 + qk_c2];
                    p0 = f32x2ToBf16x2(v[0], v[1]);
                    p1 = f32x2ToBf16x2(v[2], v[3]);
                }
                const swiz = qk_c4 ^ (r & 7);
                const off = (((r << 3) | swiz) << 2) | qk_h2;
                vma_sk[off + 0] = p0;
                vma_sk[off + 1] = p1;
            }
            barSync();

            inline for (0..4) |kw| {
                const c_base: u32 = @as(u32, @intCast(kw)) * 2;
                const ar: u32 = warp_m + lane_a_r;
                const ac: u32 = (c_base + lane_a_c) ^ (ar & 7);
                const qf = ldmatrixX4(sq_base + ((ar << 3) | ac) * 16);

                const kr: u32 = warp_qn + lane_b_hi * 8 + lane_b_r;
                const kc: u32 = (c_base + lane_b_c) ^ (kr & 7);
                const kf = ldmatrixX4(sk_base + ((kr << 3) | kc) * 16);

                hmma16816Bf16Acc(&s_acc[0], qf[0], qf[1], qf[2], qf[3], kf[0], kf[1]);
                hmma16816Bf16Acc(&s_acc[1], qf[0], qf[1], qf[2], qf[3], kf[2], kf[3]);
            }
            barSync();
        }

        // Write scaled scores S[32, 64] -> vma_s_f32 (masking gk >= n_pix).
        const sr0: u32 = warp_m + group;
        const sr1: u32 = sr0 + 8;
        inline for (0..2) |ni| {
            const lc0: u32 = warp_qn + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const lc1: u32 = lc0 + 1;
            const ok0: bool = kv_base + lc0 < n_pix;
            const ok1: bool = kv_base + lc1 < n_pix;
            vma_s_f32[sr0 * 64 + lc0] = if (ok0) s_acc[ni][0] * scale else -1e30;
            vma_s_f32[sr0 * 64 + lc1] = if (ok1) s_acc[ni][1] * scale else -1e30;
            vma_s_f32[sr1 * 64 + lc0] = if (ok0) s_acc[ni][2] * scale else -1e30;
            vma_s_f32[sr1 * 64 + lc1] = if (ok1) s_acc[ni][3] * scale else -1e30;
        }
        barSync();

        // 2. Online Softmax across 64 KV cols (32 rows x 8 threads/row) -> BF16 `vma_sp[32][32 u32]`.
        var sv: [8]f32 = undefined;
        var lmax: f32 = -1e30;
        const s_off: u32 = s_row * 64 + s_t * 8;
        inline for (0..8) |k| {
            const v = vma_s_f32[s_off + @as(u32, @intCast(k))];
            sv[k] = v;
            lmax = @max(lmax, v);
        }
        lmax = @max(lmax, shflBflyF32(lmax, 1));
        lmax = @max(lmax, shflBflyF32(lmax, 2));
        lmax = @max(lmax, shflBflyF32(lmax, 4));

        const old_max: f32 = vma_row_max[s_row];
        const new_max: f32 = @max(old_max, lmax);
        const rescale: f32 = if (old_max > -1e29) fastExp(old_max - new_max) else 0.0;

        var pv: [8]f32 = undefined;
        var lsum: f32 = 0.0;
        inline for (0..8) |k| {
            const p: f32 = if (sv[k] > -1e29) fastExp(sv[k] - new_max) else 0.0;
            pv[k] = p;
            lsum += p;
        }
        lsum += shflBflyF32(lsum, 1);
        lsum += shflBflyF32(lsum, 2);
        lsum += shflBflyF32(lsum, 4);

        if (s_t == 0) {
            vma_row_max[s_row] = new_max;
            vma_row_sum[s_row] = vma_row_sum[s_row] * rescale + lsum;
            vma_rescale[s_row] = rescale;
        }
        const sp_swiz: u32 = s_t ^ (s_row & 7);
        const sp_off: u32 = ((s_row << 3) | sp_swiz) << 2;
        vma_sp[sp_off + 0] = f32x2ToBf16x2(pv[0], pv[1]);
        vma_sp[sp_off + 1] = f32x2ToBf16x2(pv[2], pv[3]);
        vma_sp[sp_off + 2] = f32x2ToBf16x2(pv[4], pv[5]);
        vma_sp[sp_off + 3] = f32x2ToBf16x2(pv[6], pv[7]);
        barSync();

        // Rescale warp's `out_acc[16][4]` once per KV tile.
        const rs0: f32 = vma_rescale[sr0];
        const rs1: f32 = vma_rescale[sr1];
        inline for (0..16) |di| {
            out_acc[di][0] *= rs0;
            out_acc[di][1] *= rs0;
            out_acc[di][2] *= rs1;
            out_acc[di][3] *= rs1;
        }

        // 3. Output O[32, 512] += P[32, 64] @ V[64, 512] in 4 sub-tiles of 16 KV rows via `ldmatrix.x4.trans`!
        const d_tile_v4: usize = @as(usize, d_tile) >> 2;
        const v_col_v4: usize = d_tile_v4 + v_c2;
        const warp_d_c8: u32 = warp_d >> 3; // 0, 16, 32, 48
        inline for (0..4) |kv_sub| {
            const sub_base: u32 = kv_base + @as(u32, @intCast(kv_sub)) * 16;
            inline for (0..8) |it| {
                const r_kv: u32 = @as(u32, @intCast(it)) * 2 + v_row;
                const gk: u32 = sub_base + r_kv;
                var p0: u32 = 0;
                var p1: u32 = 0;
                if (gk < n_pix and v_col_v4 < d_v4) {
                    const v = qkv_v4[@as(usize, gk) * stride_v4 + 2 * d_v4 + v_col_v4];
                    p0 = f32x2ToBf16x2(v[0], v[1]);
                    p1 = f32x2ToBf16x2(v[2], v[3]);
                }
                const swiz = v_c4 ^ (r_kv & 7);
                const off = (((r_kv << 6) | swiz) << 2) | v_h2;
                vma_sv[off + 0] = p0;
                vma_sv[off + 1] = p1;
            }
            barSync();

            const ar: u32 = warp_m + lane_a_r;
            const ac: u32 = (@as(u32, @intCast(kv_sub)) * 2 + lane_a_c) ^ (ar & 7);
            const pf = ldmatrixX4(sp_base + ((ar << 3) | ac) * 16);

            inline for (0..8) |nb| {
                const c_chunk: u32 = warp_d_c8 + @as(u32, @intCast(nb)) * 2 + lane_a_c;
                const swiz_v: u32 = c_chunk ^ (lane_a_r & 7);
                const vf = ldmatrixX4Trans(sv_base + ((lane_a_r << 6) | swiz_v) * 16);
                hmma16816Bf16Acc(&out_acc[nb * 2 + 0], pf[0], pf[1], pf[2], pf[3], vf[0], vf[1]);
                hmma16816Bf16Acc(&out_acc[nb * 2 + 1], pf[0], pf[1], pf[2], pf[3], vf[2], vf[3]);
            }
            barSync();
        }
    }

    // 4. Normalize and write O[n_pix, d_dim].
    const wr0: u32 = warp_m + group;
    const wr1: u32 = wr0 + 8;
    const gr0: u32 = q_tile + wr0;
    const gr1: u32 = q_tile + wr1;
    const inv_s0: f32 = if (vma_row_sum[wr0] > 0.0) 1.0 / vma_row_sum[wr0] else 0.0;
    const inv_s1: f32 = if (vma_row_sum[wr1] > 0.0) 1.0 / vma_row_sum[wr1] else 0.0;

    inline for (0..16) |di| {
        const c0: u32 = d_tile + warp_d + @as(u32, @intCast(di)) * 8 + tid4 * 2;
        const c1: u32 = c0 + 1;
        if (gr0 < n_pix and c1 < d_dim) {
            const dst0 = out + @as(usize, gr0) * d_dim;
            dst0[c0] = out_acc[di][0] * inv_s0;
            dst0[c1] = out_acc[di][1] * inv_s0;
        }
        if (gr1 < n_pix and c1 < d_dim) {
            const dst1 = out + @as(usize, gr1) * d_dim;
            dst1[c0] = out_acc[di][2] * inv_s1;
            dst1[c1] = out_acc[di][3] * inv_s1;
        }
    }
}

// ============================================================================
// 5. Generic DiT Kernels (`Qwen-Image-2.1`, `Ideogram 4.6`, `Qwen3-VL 8B`)
// ============================================================================

inline fn applyAct(v: f32, act: u32) f32 {
    return switch (act) {
        1 => prim.silu(v),
        2 => prim.geluTanh(v),
        else => v,
    };
}

inline fn quantSmemRotToI8(
    local_max: f32,
    out_q: [*]align(16) u32,
    out_scale: [*]f32,
    row: u32,
    tid: u32,
    warp: u32,
    lane: u32,
    k_dim: u32,
) void {
    const wmax = warpMax(local_max);
    if (lane == 0) convrot_smem_max[warp] = wmax;
    barSync();

    var row_max: f32 = 0.0;
    inline for (0..8) |w| {
        row_max = @max(row_max, convrot_smem_max[w]);
    }
    const scale: f32 = @max(row_max / 127.0, 1e-30);
    const inv_scale: f32 = 1.0 / scale;
    if (tid == 0) out_scale[row] = scale;

    const V4u32 = @Vector(4, u32);
    const k_v4: u32 = k_dim >> 4; // 16 i8 = 4 u32 = 16 B
    const rot_v4: [*]align(16) addrspace(.shared) const V4u32 = @ptrCast(@alignCast(&convrot_smem_rot[0]));
    const dst_v4: [*]align(16) V4u32 = @ptrCast(@alignCast(out_q + @as(usize, row) * (k_dim >> 2)));
    var v_idx: u32 = tid;
    while (v_idx < k_v4) : (v_idx += 256) {
        const lo = rot_v4[v_idx * 2 + 0];
        const hi = rot_v4[v_idx * 2 + 1];
        var packed_v4: V4u32 = undefined;
        inline for (0..2) |w| {
            const p0 = quantI8Byte(bf16ToF32(@truncate(lo[w * 2 + 0])), inv_scale);
            const p1 = quantI8Byte(bf16ToF32(@truncate(lo[w * 2 + 0] >> 16)), inv_scale);
            const p2 = quantI8Byte(bf16ToF32(@truncate(lo[w * 2 + 1])), inv_scale);
            const p3 = quantI8Byte(bf16ToF32(@truncate(lo[w * 2 + 1] >> 16)), inv_scale);
            packed_v4[w] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        }
        inline for (0..2) |w| {
            const p0 = quantI8Byte(bf16ToF32(@truncate(hi[w * 2 + 0])), inv_scale);
            const p1 = quantI8Byte(bf16ToF32(@truncate(hi[w * 2 + 0] >> 16)), inv_scale);
            const p2 = quantI8Byte(bf16ToF32(@truncate(hi[w * 2 + 1])), inv_scale);
            const p3 = quantI8Byte(bf16ToF32(@truncate(hi[w * 2 + 1] >> 16)), inv_scale);
            packed_v4[2 + w] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        }
        dst_v4[v_idx] = packed_v4;
    }
}

/// Fused `LayerNorm(x, 1e-6) * (1 + scale[prefix/target])` -> `ConvRot-256` -> dynamic INT8.
/// Single-pass `LDG.E.128` register-cached for `k_dim <= 8192` (`#107`).
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1). Requires `k_dim` multiple of 256, `<= 16384`.
export fn ditModLnConvrot256QuantI8(
    x: [*]const f32,
    scale_prefix: [*]const f32,
    scale_target: [*]const f32,
    out_q: [*]align(16) u32,
    out_scale: [*]f32,
    k_dim: u32,
    prefix_len: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const V4f = @Vector(4, f32);
    const src_v4: [*]align(16) const V4f = @ptrCast(@alignCast(x + @as(usize, row) * k_dim));
    const sc_v4: [*]align(16) const V4f = @ptrCast(@alignCast(if (row < prefix_len) scale_prefix else scale_target));
    const inv_k: f32 = 1.0 / @as(f32, @floatFromInt(k_dim));
    const n_groups: u32 = k_dim >> 8;

    if (n_groups <= 32) {
        // Fast path (`k_dim <= 8192`): read `x` ONCE from HBM into registers (3x less HBM traffic!).
        var x_cache: [4][8]f32 = undefined;
        var s: f32 = 0.0;
        inline for (0..4) |it| {
            const g: u32 = @as(u32, @intCast(it)) * 8 + warp;
            if (g < n_groups) {
                const b4: u32 = (g * 256 + lane * 8) >> 2;
                const a = src_v4[b4];
                const b = src_v4[b4 + 1];
                x_cache[it] = .{ a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3] };
                s += ((a[0] + a[1]) + (a[2] + a[3])) + ((b[0] + b[1]) + (b[2] + b[3]));
            }
        }
        const ws = prim.warpSum(s);
        if (lane == 0) convrot_smem_max[warp] = ws;
        barSync();
        const mean: f32 = (((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
            ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]))) * inv_k;
        barSync();

        var vs: f32 = 0.0;
        inline for (0..4) |it| {
            const g: u32 = @as(u32, @intCast(it)) * 8 + warp;
            if (g < n_groups) {
                inline for (0..8) |i| {
                    const d = x_cache[it][i] - mean;
                    vs = @mulAdd(f32, d, d, vs);
                }
            }
        }
        const wvs = prim.warpSum(vs);
        if (lane == 0) convrot_smem_max[warp] = wvs;
        barSync();
        const var_val: f32 = (((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
            ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]))) * inv_k;
        const inv_std: f32 = 1.0 / @sqrt(var_val + 1e-6);
        barSync();

        var local_max: f32 = 0.0;
        inline for (0..4) |it| {
            const g: u32 = @as(u32, @intCast(it)) * 8 + warp;
            if (g < n_groups) {
                const base: u32 = g * 256 + lane * 8;
                const b4: u32 = base >> 2;
                const sca = sc_v4[b4];
                const scb = sc_v4[b4 + 1];
                var v: [8]f32 = undefined;
                inline for (0..4) |i| {
                    v[i] = bf16ToF32(f32ToBf16((x_cache[it][i] - mean) * inv_std * (1.0 + sca[i])));
                    v[4 + i] = bf16ToF32(f32ToBf16((x_cache[it][4 + i] - mean) * inv_std * (1.0 + scb[i])));
                }
                convrot256Warp(&v);
                local_max = @max(local_max, pack8Bf16ToSmem(base, v));
            }
        }
        quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
        return;
    }

    const k_v4: u32 = k_dim >> 2;
    var s: f32 = 0.0;
    var c4: u32 = tid;
    while (c4 < k_v4) : (c4 += 256) {
        const v = src_v4[c4];
        s += (v[0] + v[1]) + (v[2] + v[3]);
    }
    const ws = prim.warpSum(s);
    if (lane == 0) convrot_smem_max[warp] = ws;
    barSync();
    const mean: f32 = (((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]))) * inv_k;
    barSync();

    var vs: f32 = 0.0;
    c4 = tid;
    while (c4 < k_v4) : (c4 += 256) {
        const v = src_v4[c4];
        inline for (0..4) |i| {
            const d = v[i] - mean;
            vs = @mulAdd(f32, d, d, vs);
        }
    }
    const wvs = prim.warpSum(vs);
    if (lane == 0) convrot_smem_max[warp] = wvs;
    barSync();
    const var_val: f32 = (((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]))) * inv_k;
    const inv_std: f32 = 1.0 / @sqrt(var_val + 1e-6);
    barSync();

    var local_max: f32 = 0.0;
    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        const b4: u32 = base >> 2;
        const xa = src_v4[b4];
        const xb = src_v4[b4 + 1];
        const sca = sc_v4[b4];
        const scb = sc_v4[b4 + 1];
        var v: [8]f32 = undefined;
        inline for (0..4) |i| {
            v[i] = bf16ToF32(f32ToBf16((xa[i] - mean) * inv_std * (1.0 + sca[i])));
            v[4 + i] = bf16ToF32(f32ToBf16((xb[i] - mean) * inv_std * (1.0 + scb[i])));
        }
        convrot256Warp(&v);
        local_max = @max(local_max, pack8Bf16ToSmem(base, v));
    }

    quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
}

/// Fused `SwiGLU(gate_up[row, 0..2*k_dim])` -> `ConvRot-256` -> dynamic INT8 (`LDG.E.128` + `STG.E.128`, `#107`).
/// `gate = gate_up[row, 0..k_dim]`, `up = gate_up[row, k_dim..2*k_dim]`.
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1). Requires `k_dim` multiple of 256, `<= 16384`.
export fn ditSwigluConvrot256QuantI8(
    gate_up: [*]const f32,
    out_q: [*]align(16) u32,
    out_scale: [*]f32,
    k_dim: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const V4f = @Vector(4, f32);
    const gate_ptr = gate_up + @as(usize, row) * (@as(usize, k_dim) * 2);
    const g_v4: [*]align(16) const V4f = @ptrCast(@alignCast(gate_ptr));
    const u_v4: [*]align(16) const V4f = @ptrCast(@alignCast(gate_ptr + k_dim));
    const n_groups: u32 = k_dim >> 8;
    var local_max: f32 = 0.0;

    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        const b4: u32 = base >> 2;
        const ga = g_v4[b4];
        const gb = g_v4[b4 + 1];
        const ua = u_v4[b4];
        const ub = u_v4[b4 + 1];
        var v: [8]f32 = .{
            prim.silu(ga[0]) * ua[0],
            prim.silu(ga[1]) * ua[1],
            prim.silu(ga[2]) * ua[2],
            prim.silu(ga[3]) * ua[3],
            prim.silu(gb[0]) * ub[0],
            prim.silu(gb[1]) * ub[1],
            prim.silu(gb[2]) * ub[2],
            prim.silu(gb[3]) * ub[3],
        };
        convrot256Warp(&v);
        local_max = @max(local_max, pack8Bf16ToSmem(base, v));
    }

    quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
}

/// Fused in-place `RMSNorm(128, 1e-6)` + interleaved 3D RoPE on BOTH Q and K (`[n_seq, n_head, 128]`).
/// `norm_q_w`, `norm_k_w`: `[128]` bf16; `rope_cs`: `[n_seq, 64, 2]` f32 (`cos, sin` per pair).
/// Grid: (n_seq, n_head, 1), Block: (64, 1, 1) (warp 0 -> Q, warp 1 -> K; 0 SMEM, 0 spills).
export fn ditRmsNormRope3d(
    q: [*]f32,
    k: [*]f32,
    norm_q_w: [*]const u16,
    norm_k_w: [*]const u16,
    rope_cs: [*]const f32,
    n_head: u32,
) callconv(.kernel) void {
    const tok: u32 = @workGroupId(0);
    const head: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0); // 0..63
    const is_k: bool = (tid >= 32);
    const lane: u32 = tid & 31;

    const base_off: usize = (@as(usize, tok) * n_head + head) * 128;
    const vec = (if (is_k) k else q) + base_off;
    const nw = if (is_k) norm_k_w else norm_q_w;

    const p0: u32 = lane; // pair 0..31 -> dims (2*lane, 2*lane+1)
    const p1: u32 = lane + 32; // pair 32..63 -> dims (64 + 2*lane, 64 + 2*lane + 1)

    const a0 = vec[p0 * 2 + 0];
    const a1 = vec[p0 * 2 + 1];
    const b0 = vec[p1 * 2 + 0];
    const b1 = vec[p1 * 2 + 1];

    const ss_local = (a0 * a0 + a1 * a1) + (b0 * b0 + b1 * b1);
    const inv_rms: f32 = 1.0 / @sqrt(prim.warpSum(ss_local) * (1.0 / 128.0) + 1e-6);

    const qa0 = a0 * inv_rms * bf16ToF32(nw[p0 * 2 + 0]);
    const qa1 = a1 * inv_rms * bf16ToF32(nw[p0 * 2 + 1]);
    const qb0 = b0 * inv_rms * bf16ToF32(nw[p1 * 2 + 0]);
    const qb1 = b1 * inv_rms * bf16ToF32(nw[p1 * 2 + 1]);

    const cs = rope_cs + @as(usize, tok) * 128;
    const c0 = cs[p0 * 2 + 0];
    const s0 = cs[p0 * 2 + 1];
    const c1 = cs[p1 * 2 + 0];
    const s1 = cs[p1 * 2 + 1];

    vec[p0 * 2 + 0] = @mulAdd(f32, c0, qa0, -s0 * qa1);
    vec[p0 * 2 + 1] = @mulAdd(f32, s0, qa0, c0 * qa1);
    vec[p1 * 2 + 0] = @mulAdd(f32, c1, qb0, -s1 * qb1);
    vec[p1 * 2 + 1] = @mulAdd(f32, s1, qb0, c1 * qb1);
}

const dit_bf16_bm: u32 = 64;
const dit_bf16_bn: u32 = 64;
const dit_bf16_stride: u32 = 12;
var dit_bf16_sa: [dit_bf16_bm * dit_bf16_stride]u32 addrspace(.shared) = undefined;
var dit_bf16_sb: [dit_bf16_bn * dit_bf16_stride]u32 addrspace(.shared) = undefined;

/// BF16 Tensor Core GEMM (`HMMA.16816`): `out[n_rows, m_cols] = act(x[n_rows, k_dim] @ w[m_cols, k_dim]^T)`.
/// `x`: f32 `[n_rows, k_dim]`; `w`: raw Safetensors BF16 `[m_cols, k_dim]` (as `u32` pairs, `k_dim` multiple of 16);
/// `act`: `0 = none`, `1 = SiLU`, `2 = GELU(tanh)`.
/// Grid: (ceil(m_cols / 64), ceil(n_rows / 64), 1), Block: (128, 1, 1).
export fn ditBf16Gemm(
    x: [*]const f32,
    w: [*]const u32,
    out: [*]f32,
    n_rows: u32,
    m_cols: u32,
    k_dim: u32,
    act: u32,
) callconv(.kernel) void {
    const cta_n: u32 = @workGroupId(0) * dit_bf16_bn;
    const cta_m: u32 = @workGroupId(1) * dit_bf16_bm;
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp >> 1) * 32;
    const warp_n: u32 = (warp & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const k_u32: u32 = k_dim >> 1;
    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var ku: u32 = 0;
    while (ku < k_u32) : (ku += 8) {
        var idx: u32 = tid;
        while (idx < dit_bf16_bm * 8) : (idx += 128) {
            const r = idx >> 3;
            const cu = idx & 7;
            const gr = cta_m + r;
            var pa: u32 = 0;
            if (gr < n_rows) {
                const kc0 = (ku + cu) * 2;
                const base = @as(usize, gr) * k_dim;
                pa = f32x2ToBf16x2(x[base + kc0], x[base + kc0 + 1]);
            }
            dit_bf16_sa[r * dit_bf16_stride + cu] = pa;

            const wn = cta_n + r;
            dit_bf16_sb[r * dit_bf16_stride + cu] = if (wn < m_cols) w[@as(usize, wn) * k_u32 + ku + cu] else 0;
        }
        barSync();

        const col0: u32 = tid4;
        const col1: u32 = tid4 + 4;
        var a_frag: [2][4]u32 = undefined;
        inline for (0..2) |mi| {
            const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
            const r1 = r0 + 8;
            a_frag[mi][0] = dit_bf16_sa[r0 * dit_bf16_stride + col0];
            a_frag[mi][1] = dit_bf16_sa[r1 * dit_bf16_stride + col0];
            a_frag[mi][2] = dit_bf16_sa[r0 * dit_bf16_stride + col1];
            a_frag[mi][3] = dit_bf16_sa[r1 * dit_bf16_stride + col1];
        }

        inline for (0..4) |ni| {
            const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
            const b0 = dit_bf16_sb[n0 * dit_bf16_stride + col0];
            const b1 = dit_bf16_sb[n0 * dit_bf16_stride + col1];
            inline for (0..2) |mi| {
                hmma16816Bf16Acc(&acc[mi][ni], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
            }
        }
        barSync();
    }

    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            if (r0 < n_rows) {
                const row_off = @as(usize, r0) * m_cols;
                if (c0 < m_cols) out[row_off + c0] = applyAct(acc[mi][ni][0], act);
                if (c1 < m_cols) out[row_off + c1] = applyAct(acc[mi][ni][1], act);
            }
            if (r1 < n_rows) {
                const row_off = @as(usize, r1) * m_cols;
                if (c0 < m_cols) out[row_off + c0] = applyAct(acc[mi][ni][2], act);
                if (c1 < m_cols) out[row_off + c1] = applyAct(acc[mi][ni][3], act);
            }
        }
    }
}

/// BF16 Tensor Core (`HMMA.16816`) ConvRot-space LoRA down-projection:
/// `h_out[n_rows, rank_pad] = (x_q[n_rows, k_dim] @ a_rot[rank, k_dim]^T) * x_scale[n_rows]`
/// with tail columns `rank..rank_pad` zeroed. Every `i8` value in `[-127, 127]` converts
/// to BF16 losslessly (7 mantissa bits), so the dot product is exact before `x_scale`.
/// Grid: (ceil(rank_pad / 64), ceil(n_rows / 64), 1), Block: (128, 1, 1).
export fn ditLoraDownI8Bf16(
    x_q: [*]align(16) const u32,
    x_scale: [*]const f32,
    a_rot: [*]const u32,
    h_out: [*]f32,
    n_rows: u32,
    rank: u32,
    rank_pad: u32,
    k_dim: u32,
) callconv(.kernel) void {
    const cta_n: u32 = @workGroupId(0) * dit_bf16_bn;
    const cta_m: u32 = @workGroupId(1) * dit_bf16_bm;
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp >> 1) * 32;
    const warp_n: u32 = (warp & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const k_u32: u32 = k_dim >> 1;
    const k_q_u32: u32 = k_dim >> 2;
    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var ku: u32 = 0;
    while (ku < k_u32) : (ku += 8) {
        // Load 64 x 16 i8 tile from `x_q` (64 x 4 u32) -> 64 x 8 BF16 pairs in `dit_bf16_sa`.
        var idx_a: u32 = tid;
        while (idx_a < dit_bf16_bm * 4) : (idx_a += 128) {
            const r = idx_a >> 2;
            const c4 = idx_a & 3;
            const gr = cta_m + r;
            var p0: u32 = 0;
            var p1: u32 = 0;
            if (gr < n_rows) {
                const word = x_q[@as(usize, gr) * k_q_u32 + (ku >> 1) + c4];
                const q0: i8 = @bitCast(@as(u8, @truncate(word)));
                const q1: i8 = @bitCast(@as(u8, @truncate(word >> 8)));
                const q2: i8 = @bitCast(@as(u8, @truncate(word >> 16)));
                const q3: i8 = @bitCast(@as(u8, @truncate(word >> 24)));
                p0 = f32x2ToBf16x2(@floatFromInt(q0), @floatFromInt(q1));
                p1 = f32x2ToBf16x2(@floatFromInt(q2), @floatFromInt(q3));
            }
            dit_bf16_sa[r * dit_bf16_stride + c4 * 2 + 0] = p0;
            dit_bf16_sa[r * dit_bf16_stride + c4 * 2 + 1] = p1;
        }
        // Load 64 x 16 BF16 tile from `a_rot` into `dit_bf16_sb`.
        var idx_b: u32 = tid;
        while (idx_b < dit_bf16_bn * 8) : (idx_b += 128) {
            const r = idx_b >> 3;
            const cu = idx_b & 7;
            const wn = cta_n + r;
            dit_bf16_sb[r * dit_bf16_stride + cu] = if (wn < rank) a_rot[@as(usize, wn) * k_u32 + ku + cu] else 0;
        }
        barSync();

        const col0: u32 = tid4;
        const col1: u32 = tid4 + 4;
        var a_frag: [2][4]u32 = undefined;
        inline for (0..2) |mi| {
            const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
            const r1 = r0 + 8;
            a_frag[mi][0] = dit_bf16_sa[r0 * dit_bf16_stride + col0];
            a_frag[mi][1] = dit_bf16_sa[r1 * dit_bf16_stride + col0];
            a_frag[mi][2] = dit_bf16_sa[r0 * dit_bf16_stride + col1];
            a_frag[mi][3] = dit_bf16_sa[r1 * dit_bf16_stride + col1];
        }

        inline for (0..4) |ni| {
            const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
            const b0 = dit_bf16_sb[n0 * dit_bf16_stride + col0];
            const b1 = dit_bf16_sb[n0 * dit_bf16_stride + col1];
            inline for (0..2) |mi| {
                hmma16816Bf16Acc(&acc[mi][ni], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
            }
        }
        barSync();
    }

    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        const xs0: f32 = if (r0 < n_rows) x_scale[r0] else 0.0;
        const xs1: f32 = if (r1 < n_rows) x_scale[r1] else 0.0;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            if (r0 < n_rows) {
                const row_off = @as(usize, r0) * rank_pad;
                if (c0 < rank_pad) h_out[row_off + c0] = if (c0 < rank) acc[mi][ni][0] * xs0 else 0.0;
                if (c1 < rank_pad) h_out[row_off + c1] = if (c1 < rank) acc[mi][ni][1] * xs0 else 0.0;
            }
            if (r1 < n_rows) {
                const row_off = @as(usize, r1) * rank_pad;
                if (c0 < rank_pad) h_out[row_off + c0] = if (c0 < rank) acc[mi][ni][2] * xs1 else 0.0;
                if (c1 < rank_pad) h_out[row_off + c1] = if (c1 < rank) acc[mi][ni][3] * xs1 else 0.0;
            }
        }
    }
}

/// BF16 Tensor Core (`HMMA.16816`) LoRA up-projection + in-place accumulation:
/// - `epilogue == 0`: `out[r, c] += scale * (h[r, :] @ b_bf16[c, :]^T)`
/// - `epilogue == 1`: `out[r, c] += scale * gate[r, c] * (h[r, :] @ b_bf16[c, :]^T)`
///   where `gate` uses `gate_prefix[c]` for `r < prefix_len` and `gate_target[c]` for `r >= prefix_len`.
/// Requires `rank_pad` multiple of 16 (zero-padded columns `rank..rank_pad`).
/// Grid: (ceil(m_cols / 64), ceil(n_rows / 64), 1), Block: (128, 1, 1).
export fn ditLoraUpAddBf16(
    h: [*]const f32,
    b_bf16: [*]const u32,
    gate_prefix: [*]const f32,
    gate_target: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    m_cols: u32,
    rank_pad: u32,
    prefix_len: u32,
    epilogue: u32,
    scale: f32,
) callconv(.kernel) void {
    const cta_n: u32 = @workGroupId(0) * dit_bf16_bn;
    const cta_m: u32 = @workGroupId(1) * dit_bf16_bm;
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp >> 1) * 32;
    const warp_n: u32 = (warp & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const k_u32: u32 = rank_pad >> 1;
    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var ku: u32 = 0;
    while (ku < k_u32) : (ku += 8) {
        var idx: u32 = tid;
        while (idx < dit_bf16_bm * 8) : (idx += 128) {
            const r = idx >> 3;
            const cu = idx & 7;
            const gr = cta_m + r;
            var pa: u32 = 0;
            if (gr < n_rows) {
                const kc0 = (ku + cu) * 2;
                const base = @as(usize, gr) * rank_pad;
                pa = f32x2ToBf16x2(h[base + kc0], h[base + kc0 + 1]);
            }
            dit_bf16_sa[r * dit_bf16_stride + cu] = pa;

            const wn = cta_n + r;
            dit_bf16_sb[r * dit_bf16_stride + cu] = if (wn < m_cols) b_bf16[@as(usize, wn) * k_u32 + ku + cu] else 0;
        }
        barSync();

        const col0: u32 = tid4;
        const col1: u32 = tid4 + 4;
        var a_frag: [2][4]u32 = undefined;
        inline for (0..2) |mi| {
            const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
            const r1 = r0 + 8;
            a_frag[mi][0] = dit_bf16_sa[r0 * dit_bf16_stride + col0];
            a_frag[mi][1] = dit_bf16_sa[r1 * dit_bf16_stride + col0];
            a_frag[mi][2] = dit_bf16_sa[r0 * dit_bf16_stride + col1];
            a_frag[mi][3] = dit_bf16_sa[r1 * dit_bf16_stride + col1];
        }

        inline for (0..4) |ni| {
            const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
            const b0 = dit_bf16_sb[n0 * dit_bf16_stride + col0];
            const b1 = dit_bf16_sb[n0 * dit_bf16_stride + col1];
            inline for (0..2) |mi| {
                hmma16816Bf16Acc(&acc[mi][ni], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
            }
        }
        barSync();
    }

    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            if (r0 < n_rows) {
                const row_off = @as(usize, r0) * m_cols;
                if (epilogue == 1) {
                    const g_ptr = if (r0 < prefix_len) gate_prefix else gate_target;
                    if (c0 < m_cols) out[row_off + c0] = @mulAdd(f32, acc[mi][ni][0] * scale, g_ptr[c0], out[row_off + c0]);
                    if (c1 < m_cols) out[row_off + c1] = @mulAdd(f32, acc[mi][ni][1] * scale, g_ptr[c1], out[row_off + c1]);
                } else {
                    if (c0 < m_cols) out[row_off + c0] = @mulAdd(f32, acc[mi][ni][0], scale, out[row_off + c0]);
                    if (c1 < m_cols) out[row_off + c1] = @mulAdd(f32, acc[mi][ni][1], scale, out[row_off + c1]);
                }
            }
            if (r1 < n_rows) {
                const row_off = @as(usize, r1) * m_cols;
                if (epilogue == 1) {
                    const g_ptr = if (r1 < prefix_len) gate_prefix else gate_target;
                    if (c0 < m_cols) out[row_off + c0] = @mulAdd(f32, acc[mi][ni][2] * scale, g_ptr[c0], out[row_off + c0]);
                    if (c1 < m_cols) out[row_off + c1] = @mulAdd(f32, acc[mi][ni][3] * scale, g_ptr[c1], out[row_off + c1]);
                } else {
                    if (c0 < m_cols) out[row_off + c0] = @mulAdd(f32, acc[mi][ni][2], scale, out[row_off + c0]);
                    if (c1 < m_cols) out[row_off + c1] = @mulAdd(f32, acc[mi][ni][3], scale, out[row_off + c1]);
                }
            }
        }
    }
}

/// Zero-centered `RMSNorm(x, w_bf16 + 1.0, 1e-6)` (`txt_in.text_norm`).
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
export fn ditZeroCenteredRmsNorm(
    x: [*]const f32,
    w_bf16: [*]const u16,
    out: [*]f32,
    dim: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const src = x + @as(usize, row) * dim;
    const dst = out + @as(usize, row) * dim;

    var ss: f32 = 0.0;
    var c: u32 = tid;
    while (c < dim) : (c += 256) {
        const v = src[c];
        ss = @mulAdd(f32, v, v, ss);
    }
    const ws = prim.warpSum(ss);
    if (lane == 0) convrot_smem_max[warp] = ws;
    barSync();
    const total = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
    const inv_rms: f32 = 1.0 / @sqrt(total / @as(f32, @floatFromInt(dim)) + 1e-6);

    c = tid;
    while (c < dim) : (c += 256) {
        dst[c] = src[c] * inv_rms * (bf16ToF32(w_bf16[c]) + 1.0);
    }
}

/// Final `LastLayer`: `LayerNorm(x, 1e-6) * (1.0 + scale[c])`.
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
export fn ditLastLayerNorm(
    x: [*]const f32,
    scale: [*]const f32,
    out: [*]f32,
    dim: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const src = x + @as(usize, row) * dim;
    const dst = out + @as(usize, row) * dim;
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(dim));

    var s: f32 = 0.0;
    var c: u32 = tid;
    while (c < dim) : (c += 256) s += src[c];
    const ws = prim.warpSum(s);
    if (lane == 0) convrot_smem_max[warp] = ws;
    barSync();
    const mean = (((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]))) * inv_d;
    barSync();

    var vs: f32 = 0.0;
    c = tid;
    while (c < dim) : (c += 256) {
        const d = src[c] - mean;
        vs = @mulAdd(f32, d, d, vs);
    }
    const wvs = prim.warpSum(vs);
    if (lane == 0) convrot_smem_max[warp] = wvs;
    barSync();
    const var_val = (((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]))) * inv_d;
    const inv_std: f32 = 1.0 / @sqrt(var_val + 1e-6);

    c = tid;
    while (c < dim) : (c += 256) {
        dst[c] = (src[c] - mean) * inv_std * (1.0 + scale[c]);
    }
}

/// Convert `n_elems` between F32 and BF16 (`to_bf16 == 1`: `f32 -> bf16`, `0`: `bf16 -> f32`) for Prefix KV Cache.
/// Grid: (ceil(n_elems / 256), 1, 1), Block: (256, 1, 1).
export fn ditCastBf16(
    f32_ptr: [*]f32,
    bf16_ptr: [*]u16,
    n_elems: u32,
    to_bf16: u32,
) callconv(.kernel) void {
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    if (idx >= n_elems) return;
    if (to_bf16 != 0) {
        bf16_ptr[idx] = f32ToBf16(f32_ptr[idx]);
    } else {
        f32_ptr[idx] = bf16ToF32(bf16_ptr[idx]);
    }
}

// ============================================================================
// 6. Generic `int8_convrot` VLM/LLM Text Encoder Kernels (`Qwen3-VL 8B`)
// ============================================================================

/// Fused `RMSNorm(x, w_bf16, 1e-6)` -> `ConvRot-256` -> dynamic INT8 (`LDG.E.128` + 1-pass cache, `#107`).
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1). Requires `k_dim` multiple of 256, `<= 16384`.
export fn llmRmsNormConvrot256QuantI8(
    x: [*]const f32,
    w_bf16: [*]const u16,
    out_q: [*]align(16) u32,
    out_scale: [*]f32,
    k_dim: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const V4f = @Vector(4, f32);
    const V4u32 = @Vector(4, u32);
    const src_v4: [*]align(16) const V4f = @ptrCast(@alignCast(x + @as(usize, row) * k_dim));
    const w_v4: [*]align(16) const V4u32 = @ptrCast(@alignCast(w_bf16));
    const n_groups: u32 = k_dim >> 8;

    if (n_groups <= 32) {
        var x_cache: [4][8]f32 = undefined;
        var ss: f32 = 0.0;
        inline for (0..4) |it| {
            const g: u32 = @as(u32, @intCast(it)) * 8 + warp;
            if (g < n_groups) {
                const b4: u32 = (g * 256 + lane * 8) >> 2;
                const a = src_v4[b4];
                const b = src_v4[b4 + 1];
                x_cache[it] = .{ a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3] };
                inline for (0..4) |i| {
                    ss = @mulAdd(f32, a[i], a[i], ss);
                    ss = @mulAdd(f32, b[i], b[i], ss);
                }
            }
        }
        const ws = prim.warpSum(ss);
        if (lane == 0) convrot_smem_max[warp] = ws;
        barSync();
        const total = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
            ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
        const inv_rms: f32 = 1.0 / @sqrt(total / @as(f32, @floatFromInt(k_dim)) + 1e-6);
        barSync();

        var local_max: f32 = 0.0;
        inline for (0..4) |it| {
            const g: u32 = @as(u32, @intCast(it)) * 8 + warp;
            if (g < n_groups) {
                const base: u32 = g * 256 + lane * 8;
                const wp = w_v4[base >> 3];
                var v: [8]f32 = undefined;
                inline for (0..4) |i| {
                    const w0 = bf16ToF32(@truncate(wp[i]));
                    const w1 = bf16ToF32(@truncate(wp[i] >> 16));
                    v[i * 2 + 0] = bf16ToF32(f32ToBf16(x_cache[it][i * 2 + 0] * inv_rms * w0));
                    v[i * 2 + 1] = bf16ToF32(f32ToBf16(x_cache[it][i * 2 + 1] * inv_rms * w1));
                }
                convrot256Warp(&v);
                local_max = @max(local_max, pack8Bf16ToSmem(base, v));
            }
        }
        quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
        return;
    }

    const k_v4: u32 = k_dim >> 2;
    var ss: f32 = 0.0;
    var c4: u32 = tid;
    while (c4 < k_v4) : (c4 += 256) {
        const v = src_v4[c4];
        inline for (0..4) |i| ss = @mulAdd(f32, v[i], v[i], ss);
    }
    const ws = prim.warpSum(ss);
    if (lane == 0) convrot_smem_max[warp] = ws;
    barSync();
    const total = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
    const inv_rms: f32 = 1.0 / @sqrt(total / @as(f32, @floatFromInt(k_dim)) + 1e-6);
    barSync();

    var local_max: f32 = 0.0;
    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        const b4: u32 = base >> 2;
        const xa = src_v4[b4];
        const xb = src_v4[b4 + 1];
        const wp = w_v4[base >> 3];
        var v: [8]f32 = .{
            bf16ToF32(f32ToBf16(xa[0] * inv_rms * bf16ToF32(@truncate(wp[0])))),
            bf16ToF32(f32ToBf16(xa[1] * inv_rms * bf16ToF32(@truncate(wp[0] >> 16)))),
            bf16ToF32(f32ToBf16(xa[2] * inv_rms * bf16ToF32(@truncate(wp[1])))),
            bf16ToF32(f32ToBf16(xa[3] * inv_rms * bf16ToF32(@truncate(wp[1] >> 16)))),
            bf16ToF32(f32ToBf16(xb[0] * inv_rms * bf16ToF32(@truncate(wp[2])))),
            bf16ToF32(f32ToBf16(xb[1] * inv_rms * bf16ToF32(@truncate(wp[2] >> 16)))),
            bf16ToF32(f32ToBf16(xb[2] * inv_rms * bf16ToF32(@truncate(wp[3])))),
            bf16ToF32(f32ToBf16(xb[3] * inv_rms * bf16ToF32(@truncate(wp[3] >> 16)))),
        };
        convrot256Warp(&v);
        local_max = @max(local_max, pack8Bf16ToSmem(base, v));
    }
    quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
}

/// Fused `SiLU(gate) * up` (separate buffers) -> `ConvRot-256` -> dynamic INT8 (`LDG.E.128` + `STG.E.128`, `#107`).
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1). Requires `k_dim` multiple of 256, `<= 16384`.
export fn llmSwigluSepConvrot256QuantI8(
    gate: [*]const f32,
    up: [*]const f32,
    out_q: [*]align(16) u32,
    out_scale: [*]f32,
    k_dim: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const V4f = @Vector(4, f32);
    const g_v4: [*]align(16) const V4f = @ptrCast(@alignCast(gate + @as(usize, row) * k_dim));
    const u_v4: [*]align(16) const V4f = @ptrCast(@alignCast(up + @as(usize, row) * k_dim));
    const n_groups: u32 = k_dim >> 8;
    var local_max: f32 = 0.0;

    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        const b4: u32 = base >> 2;
        const ga = g_v4[b4];
        const gb = g_v4[b4 + 1];
        const ua = u_v4[b4];
        const ub = u_v4[b4 + 1];
        var v: [8]f32 = .{
            prim.silu(ga[0]) * ua[0],
            prim.silu(ga[1]) * ua[1],
            prim.silu(ga[2]) * ua[2],
            prim.silu(ga[3]) * ua[3],
            prim.silu(gb[0]) * ub[0],
            prim.silu(gb[1]) * ub[1],
            prim.silu(gb[2]) * ub[2],
            prim.silu(gb[3]) * ub[3],
        };
        convrot256Warp(&v);
        local_max = @max(local_max, pack8Bf16ToSmem(base, v));
    }
    quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
}

/// In-place `RMSNorm(128, w_bf16, 1e-6)` + split-half RoPE `(j, j + 64)` on `[n_seq, n_head, 128]`.
/// `rope_cs`: `[n_seq, 64, 2]` f32 (`cos, sin` for pair `(j, j+64)`).
/// Grid: (n_seq, n_head, 1), Block: (32, 1, 1) (1 warp per (token, head), 0 SMEM, 0 spills).
export fn llmRmsNormRopeSplitHalf(
    qk: [*]f32,
    norm_w: [*]const u16,
    rope_cs: [*]const f32,
    n_head: u32,
) callconv(.kernel) void {
    const tok: u32 = @workGroupId(0);
    const head: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0); // 0..31

    const vec = qk + (@as(usize, tok) * n_head + head) * 128;
    const j0: u32 = lane; // 0..31 -> pair (j0, j0 + 64)
    const j1: u32 = lane + 32; // 32..63 -> pair (j1, j1 + 64)

    const a0 = vec[j0];
    const b0 = vec[j0 + 64];
    const a1 = vec[j1];
    const b1 = vec[j1 + 64];

    const ss = (a0 * a0 + b0 * b0) + (a1 * a1 + b1 * b1);
    const inv_rms: f32 = 1.0 / @sqrt(prim.warpSum(ss) * (1.0 / 128.0) + 1e-6);

    const qa0 = a0 * inv_rms * bf16ToF32(norm_w[j0]);
    const qb0 = b0 * inv_rms * bf16ToF32(norm_w[j0 + 64]);
    const qa1 = a1 * inv_rms * bf16ToF32(norm_w[j1]);
    const qb1 = b1 * inv_rms * bf16ToF32(norm_w[j1 + 64]);

    const cs = rope_cs + @as(usize, tok) * 128;
    const c0 = cs[j0 * 2 + 0];
    const s0 = cs[j0 * 2 + 1];
    const c1 = cs[j1 * 2 + 0];
    const s1 = cs[j1 * 2 + 1];

    vec[j0] = @mulAdd(f32, c0, qa0, -s0 * qb0);
    vec[j0 + 64] = @mulAdd(f32, s0, qa0, c0 * qb0);
    vec[j1] = @mulAdd(f32, c1, qa1, -s1 * qb1);
    vec[j1 + 64] = @mulAdd(f32, s1, qa1, c1 * qb1);
}

/// Exact FP32 causal GQA online-softmax attention (`d_head = 128`).
/// `q`, `out`: `[n_seq, n_head_q, 128]` f32; `k`, `v`: `[n_seq, n_head_kv, 128]` f32.
/// Grid: (n_seq, n_head_q, 1), Block: (32, 1, 1) (1 warp per (q_row, q_head), 4 dims/lane -> 0 SMEM, 0 spills).
export fn llmCausalAttnF32Gqa(
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    out: [*]f32,
    n_head_q: u32,
    n_head_kv: u32,
) callconv(.kernel) void {
    const q_row: u32 = @workGroupId(0);
    const hq: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0); // 0..31

    const gqa_ratio: u32 = n_head_q / n_head_kv;
    const hkv: u32 = hq / gqa_ratio;
    const scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));

    const q_ptr = q + (@as(usize, q_row) * n_head_q + hq) * 128;
    const q0 = q_ptr[lane * 4 + 0] * scale;
    const q1 = q_ptr[lane * 4 + 1] * scale;
    const q2 = q_ptr[lane * 4 + 2] * scale;
    const q3 = q_ptr[lane * 4 + 3] * scale;

    var o0: f32 = 0.0;
    var o1: f32 = 0.0;
    var o2: f32 = 0.0;
    var o3: f32 = 0.0;
    var row_max: f32 = -1e30;
    var row_sum: f32 = 0.0;

    const kv_stride: usize = @as(usize, n_head_kv) * 128;
    const kv_hoff: usize = @as(usize, hkv) * 128 + lane * 4;

    var kv: u32 = 0;
    while (kv <= q_row) : (kv += 1) {
        const k_ptr = k + @as(usize, kv) * kv_stride + kv_hoff;
        const dot_local = @mulAdd(f32, q0, k_ptr[0], @mulAdd(f32, q1, k_ptr[1], @mulAdd(f32, q2, k_ptr[2], q3 * k_ptr[3])));
        const score = prim.warpSum(dot_local);

        const new_max = @max(row_max, score);
        const rescale = if (row_max > -1e29) fastExp(row_max - new_max) else 0.0;
        const p = fastExp(score - new_max);
        row_sum = row_sum * rescale + p;
        row_max = new_max;

        const v_ptr = v + @as(usize, kv) * kv_stride + kv_hoff;
        o0 = @mulAdd(f32, p, v_ptr[0], o0 * rescale);
        o1 = @mulAdd(f32, p, v_ptr[1], o1 * rescale);
        o2 = @mulAdd(f32, p, v_ptr[2], o2 * rescale);
        o3 = @mulAdd(f32, p, v_ptr[3], o3 * rescale);
    }

    const inv_sum: f32 = if (row_sum > 0.0) 1.0 / row_sum else 0.0;
    const dst = out + (@as(usize, q_row) * n_head_q + hq) * 128;
    dst[lane * 4 + 0] = o0 * inv_sum;
    dst[lane * 4 + 1] = o1 * inv_sum;
    dst[lane * 4 + 2] = o2 * inv_sum;
    dst[lane * 4 + 3] = o3 * inv_sum;
}

// ============================================================================
// 6. Flux2 VAE GroupNorm + Ideogram 4.6 (`d_head = 256`) Kernels (`#83` Lot 5b)
// ============================================================================

var gn32_smem_sum: [8]f32 addrspace(.shared) = undefined;
var gn32_smem_sq: [8]f32 addrspace(.shared) = undefined;

/// Pass 1 of parallel 32-group GroupNorm (`#107`): vectorized `V4f` reduction into `stats[32][2]` (`sum, sq`).
/// Requires `c_total` multiple of 128 (`g_size = c_total / 32` multiple of 4).
/// Grid: (n_splits, 32, 1), Block: (256, 1, 1). Caller zeroes `stats` (256 B) before launch.
export fn vaeGroupNorm32Stats(
    x: [*]const f32,
    stats: [*]f32,
    n_pix: u32,
    c_total: u32,
) callconv(.kernel) void {
    const split: u32 = @workGroupId(0);
    const n_splits: u32 = @workGroupSize(0) * 0 + @as(u32, @intCast(asm ("mov.u32 %[r], %nctaid.x;"
        : [r] "=r" (-> u32),
    )));
    const g: u32 = @workGroupId(1); // 0..31
    const tid: u32 = @workItemId(0); // 0..255
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const V4f = @Vector(4, f32);
    const x_v4: [*]align(16) const V4f = @ptrCast(@alignCast(x));
    const c_v4: usize = @as(usize, c_total) >> 2;
    const g_v4: usize = c_v4 >> 5; // 1, 2, or 4
    const g_base_v4: usize = @as(usize, g) * g_v4;

    const pix_per_split: u32 = (n_pix + n_splits - 1) / n_splits;
    const p_start: u32 = split * pix_per_split;
    const p_end: u32 = @min(n_pix, p_start + pix_per_split);

    var sum_v: f32 = 0.0;
    var sq_v: f32 = 0.0;
    var p: u32 = p_start + tid;
    while (p < p_end) : (p += 256) {
        const row_v4 = x_v4 + @as(usize, p) * c_v4 + g_base_v4;
        var lc: usize = 0;
        while (lc < g_v4) : (lc += 1) {
            const v = row_v4[lc];
            sum_v += (v[0] + v[1]) + (v[2] + v[3]);
            sq_v = @mulAdd(f32, v[0], v[0], sq_v);
            sq_v = @mulAdd(f32, v[1], v[1], sq_v);
            sq_v = @mulAdd(f32, v[2], v[2], sq_v);
            sq_v = @mulAdd(f32, v[3], v[3], sq_v);
        }
    }

    const wsum = prim.warpSum(sum_v);
    const wsq = prim.warpSum(sq_v);
    if (lane == 0) {
        gn32_smem_sum[warp] = wsum;
        gn32_smem_sq[warp] = wsq;
    }
    barSync();

    if (tid == 0) {
        const bsum: f32 = ((gn32_smem_sum[0] + gn32_smem_sum[1]) + (gn32_smem_sum[2] + gn32_smem_sum[3])) +
            ((gn32_smem_sum[4] + gn32_smem_sum[5]) + (gn32_smem_sum[6] + gn32_smem_sum[7]));
        const bsq: f32 = ((gn32_smem_sq[0] + gn32_smem_sq[1]) + (gn32_smem_sq[2] + gn32_smem_sq[3])) +
            ((gn32_smem_sq[4] + gn32_smem_sq[5]) + (gn32_smem_sq[6] + gn32_smem_sq[7]));
        atomicAddF32(&stats[g * 2 + 0], bsum);
        atomicAddF32(&stats[g * 2 + 1], bsq);
    }
}

/// Pass 2 of parallel 32-group GroupNorm (`#107`): 100% coalesced `V4f` normalize + affine + optional SiLU.
/// Grid: (ceil((n_pix * c_total / 4) / 256), 1, 1), Block: (256, 1, 1).
export fn vaeGroupNorm32Silu(
    x: [*]const f32,
    stats: [*]const f32,
    weight: [*]const f32,
    bias: [*]const f32,
    out: [*]f32,
    n_pix: u32,
    c_total: u32,
    apply_silu: u32,
) callconv(.kernel) void {
    const idx4: usize = @as(usize, @workGroupId(0)) * 256 + @workItemId(0);
    const c_v4: u32 = c_total >> 2;
    const total_v4: usize = @as(usize, n_pix) * c_v4;
    if (idx4 >= total_v4) return;

    const V4f = @Vector(4, f32);
    const x_v4: [*]align(16) const V4f = @ptrCast(@alignCast(x));
    const w_v4: [*]align(16) const V4f = @ptrCast(@alignCast(weight));
    const b_v4: [*]align(16) const V4f = @ptrCast(@alignCast(bias));
    const out_v4: [*]align(16) V4f = @ptrCast(@alignCast(out));

    // Power-of-two channel count (`128, 256, 512` -> `c_v4 = 32, 64, 128`): fast bitmask!
    const ch4: u32 = @intCast(idx4 & (@as(usize, c_v4) - 1));
    const g_v4: u32 = c_v4 >> 5;
    const g: u32 = ch4 / g_v4;
    const g_elems: f32 = @floatFromInt(@as(usize, n_pix) * (c_total >> 5));
    const inv_n: f32 = 1.0 / g_elems;
    const mean: f32 = stats[g * 2 + 0] * inv_n;
    const var_v: f32 = @max(stats[g * 2 + 1] * inv_n - mean * mean, 0.0);
    const inv_std: f32 = 1.0 / @sqrt(var_v + 1e-6);

    const xv = x_v4[idx4];
    const wv = w_v4[ch4];
    const bv = b_v4[ch4];
    var yv: V4f = undefined;
    inline for (0..4) |k| {
        var y: f32 = (xv[k] - mean) * inv_std * wv[k] + bv[k];
        if (apply_silu != 0) y = prim.silu(y);
        yv[k] = y;
    }
    out_v4[idx4] = yv;
}

/// Fused `RMSNorm(x, eps) * rms_w * scale_mod` -> `ConvRot-256` -> dynamic INT8.
/// Single-pass `LDG.E.128` register-cached for `k_dim <= 8192` (`#107`).
/// `x`: `[n_rows, k_dim]` f32; `rms_w`: `[k_dim]` bf16; `scale_mod`: `[k_dim]` f32 (`1 + scale`).
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
export fn ditRmsScaleConvrot256QuantI8(
    x: [*]const f32,
    rms_w: [*]const u16,
    scale_mod: [*]const f32,
    out_q: [*]align(16) u32,
    out_scale: [*]f32,
    k_dim: u32,
    eps: f32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const V4f = @Vector(4, f32);
    const V4u32 = @Vector(4, u32);
    const src_v4: [*]align(16) const V4f = @ptrCast(@alignCast(x + @as(usize, row) * k_dim));
    const w_v4: [*]align(16) const V4u32 = @ptrCast(@alignCast(rms_w));
    const sc_v4: [*]align(16) const V4f = @ptrCast(@alignCast(scale_mod));
    const n_groups: u32 = k_dim >> 8;

    if (n_groups <= 32) {
        var x_cache: [4][8]f32 = undefined;
        var ss: f32 = 0.0;
        inline for (0..4) |it| {
            const g: u32 = @as(u32, @intCast(it)) * 8 + warp;
            if (g < n_groups) {
                const b4: u32 = (g * 256 + lane * 8) >> 2;
                const a = src_v4[b4];
                const b = src_v4[b4 + 1];
                x_cache[it] = .{ a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3] };
                inline for (0..4) |i| {
                    ss = @mulAdd(f32, a[i], a[i], ss);
                    ss = @mulAdd(f32, b[i], b[i], ss);
                }
            }
        }
        const wsum = prim.warpSum(ss);
        if (lane == 0) convrot_smem_max[warp] = wsum;
        barSync();

        const total_ss = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
            ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
        const inv_rms: f32 = 1.0 / @sqrt(total_ss / @as(f32, @floatFromInt(k_dim)) + eps);
        barSync();

        var local_max: f32 = 0.0;
        inline for (0..4) |it| {
            const g: u32 = @as(u32, @intCast(it)) * 8 + warp;
            if (g < n_groups) {
                const base: u32 = g * 256 + lane * 8;
                const b4: u32 = base >> 2;
                const wp = w_v4[base >> 3];
                const sa = sc_v4[b4];
                const sb = sc_v4[b4 + 1];
                var v: [8]f32 = .{
                    bf16ToF32(f32ToBf16(x_cache[it][0] * inv_rms * bf16ToF32(@truncate(wp[0])) * sa[0])),
                    bf16ToF32(f32ToBf16(x_cache[it][1] * inv_rms * bf16ToF32(@truncate(wp[0] >> 16)) * sa[1])),
                    bf16ToF32(f32ToBf16(x_cache[it][2] * inv_rms * bf16ToF32(@truncate(wp[1])) * sa[2])),
                    bf16ToF32(f32ToBf16(x_cache[it][3] * inv_rms * bf16ToF32(@truncate(wp[1] >> 16)) * sa[3])),
                    bf16ToF32(f32ToBf16(x_cache[it][4] * inv_rms * bf16ToF32(@truncate(wp[2])) * sb[0])),
                    bf16ToF32(f32ToBf16(x_cache[it][5] * inv_rms * bf16ToF32(@truncate(wp[2] >> 16)) * sb[1])),
                    bf16ToF32(f32ToBf16(x_cache[it][6] * inv_rms * bf16ToF32(@truncate(wp[3])) * sb[2])),
                    bf16ToF32(f32ToBf16(x_cache[it][7] * inv_rms * bf16ToF32(@truncate(wp[3] >> 16)) * sb[3])),
                };
                convrot256Warp(&v);
                local_max = @max(local_max, pack8Bf16ToSmem(base, v));
            }
        }
        quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
        return;
    }

    const k_v4: u32 = k_dim >> 2;
    var ss: f32 = 0.0;
    var c4: u32 = tid;
    while (c4 < k_v4) : (c4 += 256) {
        const v = src_v4[c4];
        inline for (0..4) |i| ss = @mulAdd(f32, v[i], v[i], ss);
    }
    const wsum = prim.warpSum(ss);
    if (lane == 0) convrot_smem_max[warp] = wsum;
    barSync();

    const total_ss = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
    const inv_rms: f32 = 1.0 / @sqrt(total_ss / @as(f32, @floatFromInt(k_dim)) + eps);
    barSync();

    var local_max: f32 = 0.0;
    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        const b4: u32 = base >> 2;
        const xa = src_v4[b4];
        const xb = src_v4[b4 + 1];
        const wp = w_v4[base >> 3];
        const sa = sc_v4[b4];
        const sb = sc_v4[b4 + 1];
        var v: [8]f32 = .{
            bf16ToF32(f32ToBf16(xa[0] * inv_rms * bf16ToF32(@truncate(wp[0])) * sa[0])),
            bf16ToF32(f32ToBf16(xa[1] * inv_rms * bf16ToF32(@truncate(wp[0] >> 16)) * sa[1])),
            bf16ToF32(f32ToBf16(xa[2] * inv_rms * bf16ToF32(@truncate(wp[1])) * sa[2])),
            bf16ToF32(f32ToBf16(xa[3] * inv_rms * bf16ToF32(@truncate(wp[1] >> 16)) * sa[3])),
            bf16ToF32(f32ToBf16(xb[0] * inv_rms * bf16ToF32(@truncate(wp[2])) * sb[0])),
            bf16ToF32(f32ToBf16(xb[1] * inv_rms * bf16ToF32(@truncate(wp[2] >> 16)) * sb[1])),
            bf16ToF32(f32ToBf16(xb[2] * inv_rms * bf16ToF32(@truncate(wp[3])) * sb[2])),
            bf16ToF32(f32ToBf16(xb[3] * inv_rms * bf16ToF32(@truncate(wp[3] >> 16)) * sb[3])),
        };
        convrot256Warp(&v);
        local_max = @max(local_max, pack8Bf16ToSmem(base, v));
    }

    quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
}

/// In-place gated post-norm residual: `x[row, c] += gate[c] * RMSNorm(y[row], eps) * rms_w[c]`.
/// Single-pass `LDG.E.128`/`STG.E.128` register-cached for `k_dim <= 8192` (`#107`).
/// `x`, `y`: `[n_rows, k_dim]` f32; `rms_w`: `[k_dim]` bf16; `gate`: `[k_dim]` f32 (`tanh(g)`).
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
export fn ditRmsGateResidualAdd(
    x: [*]f32,
    y: [*]const f32,
    rms_w: [*]const u16,
    gate: [*]const f32,
    k_dim: u32,
    eps: f32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const V4f = @Vector(4, f32);
    const V2u32 = @Vector(2, u32);
    const y_v4: [*]align(16) const V4f = @ptrCast(@alignCast(y + @as(usize, row) * k_dim));
    const x_v4: [*]align(16) V4f = @ptrCast(@alignCast(x + @as(usize, row) * k_dim));
    const w_v2: [*]align(8) const V2u32 = @ptrCast(@alignCast(rms_w));
    const g_v4: [*]align(16) const V4f = @ptrCast(@alignCast(gate));
    const k_v4: u32 = k_dim >> 2;

    if (k_v4 <= 2048) {
        var y_cache: [8]V4f = undefined;
        var ss: f32 = 0.0;
        inline for (0..8) |it| {
            const c4: u32 = @as(u32, @intCast(it)) * 256 + tid;
            if (c4 < k_v4) {
                const v = y_v4[c4];
                y_cache[it] = v;
                inline for (0..4) |i| ss = @mulAdd(f32, v[i], v[i], ss);
            }
        }
        const wsum = prim.warpSum(ss);
        if (lane == 0) convrot_smem_max[warp] = wsum;
        barSync();

        const total_ss = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
            ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
        const inv_rms: f32 = 1.0 / @sqrt(total_ss / @as(f32, @floatFromInt(k_dim)) + eps);

        inline for (0..8) |it| {
            const c4: u32 = @as(u32, @intCast(it)) * 256 + tid;
            if (c4 < k_v4) {
                const yv = y_cache[it];
                const xv = x_v4[c4];
                const gv = g_v4[c4];
                const wp = w_v2[c4];
                const w0 = bf16ToF32(@truncate(wp[0]));
                const w1 = bf16ToF32(@truncate(wp[0] >> 16));
                const w2 = bf16ToF32(@truncate(wp[1]));
                const w3 = bf16ToF32(@truncate(wp[1] >> 16));
                x_v4[c4] = .{
                    @mulAdd(f32, gv[0], yv[0] * inv_rms * w0, xv[0]),
                    @mulAdd(f32, gv[1], yv[1] * inv_rms * w1, xv[1]),
                    @mulAdd(f32, gv[2], yv[2] * inv_rms * w2, xv[2]),
                    @mulAdd(f32, gv[3], yv[3] * inv_rms * w3, xv[3]),
                };
            }
        }
        return;
    }

    var ss: f32 = 0.0;
    var c4: u32 = tid;
    while (c4 < k_v4) : (c4 += 256) {
        const v = y_v4[c4];
        inline for (0..4) |i| ss = @mulAdd(f32, v[i], v[i], ss);
    }
    const wsum = prim.warpSum(ss);
    if (lane == 0) convrot_smem_max[warp] = wsum;
    barSync();

    const total_ss = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
    const inv_rms: f32 = 1.0 / @sqrt(total_ss / @as(f32, @floatFromInt(k_dim)) + eps);

    c4 = tid;
    while (c4 < k_v4) : (c4 += 256) {
        const yv = y_v4[c4];
        const xv = x_v4[c4];
        const gv = g_v4[c4];
        const wp = w_v2[c4];
        x_v4[c4] = .{
            @mulAdd(f32, gv[0], yv[0] * inv_rms * bf16ToF32(@truncate(wp[0])), xv[0]),
            @mulAdd(f32, gv[1], yv[1] * inv_rms * bf16ToF32(@truncate(wp[0] >> 16)), xv[1]),
            @mulAdd(f32, gv[2], yv[2] * inv_rms * bf16ToF32(@truncate(wp[1])), xv[2]),
            @mulAdd(f32, gv[3], yv[3] * inv_rms * bf16ToF32(@truncate(wp[1] >> 16)), xv[3]),
        };
    }
}

/// Standalone `RMSNorm(x, eps) * rms_w` on arbitrary `k_dim` (e.g. `llm_cond_norm`, `k_dim = 53248`).
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
export fn ditRmsNormF32(
    x: [*]const f32,
    rms_w: [*]const u16,
    out: [*]f32,
    k_dim: u32,
    eps: f32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const src = x + @as(usize, row) * k_dim;
    var ss: f32 = 0.0;
    var c: u32 = tid;
    while (c < k_dim) : (c += 256) {
        const v = src[c];
        ss = @mulAdd(f32, v, v, ss);
    }
    const wsum = prim.warpSum(ss);
    if (lane == 0) convrot_smem_max[warp] = wsum;
    barSync();

    const total_ss = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
    const inv_rms: f32 = 1.0 / @sqrt(total_ss / @as(f32, @floatFromInt(k_dim)) + eps);

    const dst = out + @as(usize, row) * k_dim;
    c = tid;
    while (c < k_dim) : (c += 256) {
        dst[c] = src[c] * inv_rms * bf16ToF32(rms_w[c]);
    }
}

var rope_q_smem: [256]f32 align(16) addrspace(.shared) = undefined;
var rope_q_max: [4]f32 addrspace(.shared) = undefined;

/// Fused Q/K per-head `RMSNorm(256, eps)` + split-half MRoPE + direct INT8 Q quantization (`#107`).
/// Reads Q & K straight from `qkv [n_tokens, 3, n_heads, 256]`, writes quantized `q_q[n_heads, n_tokens, 64]`,
/// `q_s[n_heads, n_tokens]` (with `attn_scale` folded in), and `k_out[n_tokens, n_heads, 256]`.
/// V is read directly from `qkv` by `flashAttnQuantV256` (zero Q/V HBM copies!).
/// `rope_cs`: `[n_tokens, 128, 2]` (`cos, sin` pairs for indices `0..127`).
/// Grid: (n_tokens, n_heads, 1), Block: (128, 1, 1).
export fn ditQkvRmsRope256(
    qkv: [*]const f32,
    norm_q_w: [*]const u16,
    norm_k_w: [*]const u16,
    rope_cs: [*]const f32,
    q_q: [*]align(16) u32,
    q_s: [*]f32,
    k_out: [*]f32,
    s_q: u32,
    n_heads: u32,
    eps: f32,
    attn_scale: f32,
) callconv(.kernel) void {
    const tok: u32 = @workGroupId(0);
    const h: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5; // 0..3
    const lane: u32 = tid & 31;

    const dim: usize = @as(usize, n_heads) * 256;
    const tok_qkv = qkv + @as(usize, tok) * (dim * 3);
    const q_src = tok_qkv + @as(usize, h) * 256;
    const k_src = tok_qkv + dim + @as(usize, h) * 256;

    const q0 = q_src[tid];
    const q1 = q_src[tid + 128];
    const k0 = k_src[tid];
    const k1 = k_src[tid + 128];

    const wq_ss = prim.warpSum(q0 * q0 + q1 * q1);
    const wk_ss = prim.warpSum(k0 * k0 + k1 * k1);
    if (lane == 0) {
        gn32_smem_sum[warp] = wq_ss;
        gn32_smem_sq[warp] = wk_ss;
    }
    barSync();

    const q_ss = (gn32_smem_sum[0] + gn32_smem_sum[1]) + (gn32_smem_sum[2] + gn32_smem_sum[3]);
    const k_ss = (gn32_smem_sq[0] + gn32_smem_sq[1]) + (gn32_smem_sq[2] + gn32_smem_sq[3]);
    const q_inv: f32 = 1.0 / @sqrt(q_ss * (1.0 / 256.0) + eps);
    const k_inv: f32 = 1.0 / @sqrt(k_ss * (1.0 / 256.0) + eps);

    const nq0 = q0 * q_inv * bf16ToF32(norm_q_w[tid]);
    const nq1 = q1 * q_inv * bf16ToF32(norm_q_w[tid + 128]);
    const nk0 = k0 * k_inv * bf16ToF32(norm_k_w[tid]);
    const nk1 = k1 * k_inv * bf16ToF32(norm_k_w[tid + 128]);

    const cs = rope_cs + @as(usize, tok) * 256 + @as(usize, tid) * 2;
    const cv = cs[0];
    const sv = cs[1];

    const rq0 = @mulAdd(f32, cv, nq0, -sv * nq1);
    const rq1 = @mulAdd(f32, sv, nq0, cv * nq1);
    rope_q_smem[tid] = rq0;
    rope_q_smem[tid + 128] = rq1;

    const wq_max = warpMax(@max(@abs(rq0), @abs(rq1)));
    if (lane == 0) rope_q_max[warp] = wq_max;

    const out_off: usize = (@as(usize, tok) * n_heads + h) * 256;
    k_out[out_off + tid] = @mulAdd(f32, cv, nk0, -sv * nk1);
    k_out[out_off + tid + 128] = @mulAdd(f32, sv, nk0, cv * nk1);
    barSync();

    const rmax = @max(@max(rope_q_max[0], rope_q_max[1]), @max(rope_q_max[2], rope_q_max[3]));
    const scale: f32 = if (rmax > 0.0) rmax / 127.0 else 1.0;
    const inv_scale: f32 = if (rmax > 0.0) 127.0 / rmax else 0.0;
    if (tid == 0) q_s[@as(usize, h) * s_q + tok] = scale * attn_scale;
    if (tid < 64) {
        const base = tid * 4;
        const dst = q_q + (@as(usize, h) * s_q + tok) * fa256_d_u32;
        dst[tid] = quantI8Byte(rope_q_smem[base + 0], inv_scale) |
            (quantI8Byte(rope_q_smem[base + 1], inv_scale) << 8) |
            (quantI8Byte(rope_q_smem[base + 2], inv_scale) << 16) |
            (quantI8Byte(rope_q_smem[base + 3], inv_scale) << 24);
    }
}

// ============================================================================
// 7. Pure INT8 Tensor Core FlashAttention (`d_head = 256`, Ideogram 4.6)
// ============================================================================

const fa256_d: u32 = 256;
const fa256_d_u32: u32 = 64;

// Static XOR-swizzled SMEM (`38,144 B <= 48 KiB`, **2 CTAs/SM** on sm_86, 0 bank conflicts!):
//   fa256_sq:     16 KiB (sQ[64][64 u32])
//   fa256_sk_svt: 16 KiB (shared between sK[64][64 u32] and sVt[256][16 u32]; V overlapped with softmax!)
//   fa256_sp:      4 KiB (sP[64][16 u32])
//   fa256_sks:   256 B   (K scales)
//   fa256_svs:  1024 B   (V scales)
// Note: an 80 KiB dynamic-SMEM 2-stage K+V double-buffer was measured at 1 CTA/SM and regressed +267 ms (`#107`).
var fa256_sq: [fa_bq * fa256_d_u32]u32 align(16) addrspace(.shared) = undefined;
var fa256_sk_svt: [fa_bkv * fa256_d_u32]u32 align(16) addrspace(.shared) = undefined;
var fa256_sp: [fa_bq * 16]u32 align(16) addrspace(.shared) = undefined;
var fa256_sks: [fa_bkv]f32 align(16) addrspace(.shared) = undefined;
var fa256_svs: [fa256_d]f32 align(16) addrspace(.shared) = undefined;

/// Parallel split-S per-head mean of K `[s_kv, n_head, 256]` -> `k_mean[n_head, 256]` (for SmoothK, `#107`).
/// Caller zeroes `k_mean` before launch. Grid: (n_splits, n_head, 1), Block: (256, 1, 1).
export fn flashAttnKMean256(
    k: [*]const f32,
    k_mean: [*]f32,
    s_kv: u32,
    n_head: u32,
) callconv(.kernel) void {
    const split: u32 = @workGroupId(0);
    const n_splits: u32 = asm ("mov.u32 %[r], %nctaid.x;"
        : [r] "=r" (-> u32),
    );
    const h: u32 = @workGroupId(1);
    const d_i: u32 = @workItemId(0); // 0..255
    if (s_kv == 0) return;

    const rows_per_split: u32 = (s_kv + n_splits - 1) / n_splits;
    const t_start: u32 = split * rows_per_split;
    const t_end: u32 = @min(s_kv, t_start + rows_per_split);
    if (t_start >= t_end) return;

    const stride: usize = @as(usize, n_head) * fa256_d;
    const h_off: usize = @as(usize, h) * fa256_d + d_i;
    var acc: f32 = 0.0;
    var t: u32 = t_start;
    while (t < t_end) : (t += 1) {
        acc += k[@as(usize, t) * stride + h_off];
    }
    atomicAddF32(&k_mean[h_off], acc / @as(f32, @floatFromInt(s_kv)));
}

/// Quantize Q `[s_q, n_head, 256]` -> `q_q[n_head, s_q, 64]` (`u32`) + `q_s[n_head, s_q]` (`f32`).
/// Grid: (ceil(s_q / 8), n_head, 1), Block: (256, 1, 1) (8 warps = 8 rows, 8 elems/lane).
export fn flashAttnQuantQ256(
    q: [*]const f32,
    q_q: [*]align(16) u32,
    q_s: [*]f32,
    s_q: u32,
    n_head: u32,
    attn_scale: f32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0) * 8 + (@workItemId(0) >> 5);
    const h: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0) & 31;
    if (row >= s_q) return;

    const V4f = @Vector(4, f32);
    const q_v4: [*]align(16) const V4f = @ptrCast(@alignCast(q + (@as(usize, row) * n_head + h) * fa256_d));
    const a = q_v4[lane];
    const b = q_v4[lane + 32];
    const lmax0 = @max(@max(@abs(a[0]), @abs(a[1])), @max(@abs(a[2]), @abs(a[3])));
    const lmax1 = @max(@max(@abs(b[0]), @abs(b[1])), @max(@abs(b[2]), @abs(b[3])));
    const rmax = warpMax(@max(lmax0, lmax1));
    const scale: f32 = if (rmax > 0.0) rmax / 127.0 else 1.0;
    const inv_scale: f32 = if (rmax > 0.0) 127.0 / rmax else 0.0;
    if (lane == 0) q_s[@as(usize, h) * s_q + row] = scale * attn_scale;

    const dst = q_q + (@as(usize, h) * s_q + row) * fa256_d_u32;
    dst[lane] = quantI8Byte(a[0], inv_scale) | (quantI8Byte(a[1], inv_scale) << 8) |
        (quantI8Byte(a[2], inv_scale) << 16) | (quantI8Byte(a[3], inv_scale) << 24);
    dst[lane + 32] = quantI8Byte(b[0], inv_scale) | (quantI8Byte(b[1], inv_scale) << 8) |
        (quantI8Byte(b[2], inv_scale) << 16) | (quantI8Byte(b[3], inv_scale) << 24);
}

/// Quantize K `[s_kv, n_head, 256]` with SmoothK (`k - k_mean`) -> `k_q[n_head, s_kv, 64]` + `k_s`.
/// Grid: (ceil(s_kv / 8), n_head, 1), Block: (256, 1, 1).
export fn flashAttnQuantK256(
    k: [*]const f32,
    k_mean: [*]const f32,
    k_q: [*]align(16) u32,
    k_s: [*]f32,
    s_kv: u32,
    n_head: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0) * 8 + (@workItemId(0) >> 5);
    const h: u32 = @workGroupId(1);
    const lane: u32 = @workItemId(0) & 31;
    if (row >= s_kv) return;

    const V4f = @Vector(4, f32);
    const k_v4: [*]align(16) const V4f = @ptrCast(@alignCast(k + (@as(usize, row) * n_head + h) * fa256_d));
    const km_v4: [*]align(16) const V4f = @ptrCast(@alignCast(k_mean + @as(usize, h) * fa256_d));
    const a = k_v4[lane] - km_v4[lane];
    const b = k_v4[lane + 32] - km_v4[lane + 32];
    const lmax0 = @max(@max(@abs(a[0]), @abs(a[1])), @max(@abs(a[2]), @abs(a[3])));
    const lmax1 = @max(@max(@abs(b[0]), @abs(b[1])), @max(@abs(b[2]), @abs(b[3])));
    const rmax = warpMax(@max(lmax0, lmax1));
    const scale: f32 = if (rmax > 0.0) rmax / 127.0 else 1.0;
    const inv_scale: f32 = if (rmax > 0.0) 127.0 / rmax else 0.0;
    if (lane == 0) k_s[@as(usize, h) * s_kv + row] = scale;

    const dst = k_q + (@as(usize, h) * s_kv + row) * fa256_d_u32;
    dst[lane] = quantI8Byte(a[0], inv_scale) | (quantI8Byte(a[1], inv_scale) << 8) |
        (quantI8Byte(a[2], inv_scale) << 16) | (quantI8Byte(a[3], inv_scale) << 24);
    dst[lane + 32] = quantI8Byte(b[0], inv_scale) | (quantI8Byte(b[1], inv_scale) << 8) |
        (quantI8Byte(b[2], inv_scale) << 16) | (quantI8Byte(b[3], inv_scale) << 24);
}

/// 1-pass coalesced SMEM quantize & transpose V (`[s_kv, v_stride_elems]`, head stride 256)
/// into per-tile-64 per-dim INT8 (`#107`):
/// `v_qt[n_head, n_tiles, 256, 16]` (`u32`) + `v_s[n_head, n_tiles, 256]` (`f32`).
/// `v_stride_elems` lets callers read V directly from packed QKV (`3 * n_head * 256`) with zero copy!
/// Grid: (n_tiles, n_head, 2), Block: (128, 1, 1) (`z = 0` -> dims `0..127`, `z = 1` -> dims `128..255`).
export fn flashAttnQuantV256(
    v: [*]const f32,
    v_qt: [*]align(16) u32,
    v_s: [*]f32,
    s_kv: u32,
    v_stride_elems: u32,
    n_tiles: u32,
) callconv(.kernel) void {
    const tile: u32 = @workGroupId(0);
    const h: u32 = @workGroupId(1);
    const half: u32 = @workGroupId(2); // 0 or 1
    const tid: u32 = @workItemId(0); // 0..127

    const V4f = @Vector(4, f32);
    const V4u32 = @Vector(4, u32);
    const kv_base: u32 = tile * fa_bkv;
    const v_v4: [*]align(16) const V4f = @ptrCast(@alignCast(v));
    const stride_v4: usize = @as(usize, v_stride_elems) >> 2;
    const h_off_v4: usize = (@as(usize, h) * fa256_d + @as(usize, half) * 128) >> 2;

    // 1. Single 100%-coalesced `LDG.E.128` load of 64x128 half-head tile into padded SMEM.
    const lr_base: u32 = tid >> 5; // 0..3
    const c4: u32 = tid & 31; // 0..31
    inline for (0..16) |it| {
        const r: u32 = @as(u32, @intCast(it)) * 4 + lr_base;
        const kv: u32 = kv_base + r;
        const val: V4f = if (kv < s_kv) v_v4[@as(usize, kv) * stride_v4 + h_off_v4 + c4] else @splat(0.0);
        qv_smem[r][c4 * 4 + 0] = val[0];
        qv_smem[r][c4 * 4 + 1] = val[1];
        qv_smem[r][c4 * 4 + 2] = val[2];
        qv_smem[r][c4 * 4 + 3] = val[3];
    }
    barSync();

    // 2. Scan column `tid` from SMEM (0 bank conflicts!) -> scale + `STG.E.128` packed output.
    const d_i: u32 = half * 128 + tid;
    var vmax: f32 = 0.0;
    var j: u32 = 0;
    while (j < fa_bkv) : (j += 1) {
        vmax = @max(vmax, @abs(qv_smem[j][tid]));
    }
    const scale: f32 = if (vmax > 0.0) vmax / 127.0 else 1.0;
    const inv_scale: f32 = if (vmax > 0.0) 127.0 / vmax else 0.0;

    const tile_idx: usize = @as(usize, h) * n_tiles + tile;
    v_s[tile_idx * fa256_d + d_i] = scale;

    const dst_v4: [*]align(16) V4u32 = @ptrCast(@alignCast(v_qt + (tile_idx * fa256_d + d_i) * 16));
    inline for (0..4) |g4| {
        var pack: V4u32 = undefined;
        inline for (0..4) |w| {
            const r0: u32 = (@as(u32, @intCast(g4)) * 4 + @as(u32, @intCast(w))) * 4;
            pack[w] = quantI8Byte(qv_smem[r0 + 0][tid], inv_scale) |
                (quantI8Byte(qv_smem[r0 + 1][tid], inv_scale) << 8) |
                (quantI8Byte(qv_smem[r0 + 2][tid], inv_scale) << 16) |
                (quantI8Byte(qv_smem[r0 + 3][tid], inv_scale) << 24);
        }
        dst_v4[g4] = pack;
    }
}

inline fn fa256IssueK(
    tile: u32,
    h: u32,
    s_kv: u32,
    tid: u32,
    k_base: usize,
    ks_base: usize,
    sk_base: u32,
    sks_base: u32,
) void {
    const kv_base: u32 = tile * fa_bkv;
    const k_head_base: usize = @as(usize, h) * s_kv;
    const max_kv: u32 = s_kv - 1;
    var ki: u32 = tid;
    while (ki < fa_bkv * 16) : (ki += 128) {
        const r: u32 = ki >> 4;
        const c4: u32 = ki & 15;
        const swiz_c: u32 = c4 ^ (r & 7);
        const gk: u32 = kv_base + r;
        const g_row: u32 = @min(gk, max_kv);
        const dst: u32 = sk_base + ((r << 4) | swiz_c) * 16;
        const src: usize = k_base + ((k_head_base + g_row) * 16 + c4) * 16;
        cpAsyncCg16(dst, src, if (gk < s_kv) 16 else 0);
    }
    if (tid < fa_bkv) {
        const gk: u32 = kv_base + tid;
        const g_row: u32 = @min(gk, max_kv);
        cpAsyncCa4(sks_base + tid * 4, ks_base + (k_head_base + g_row) * 4, if (gk < s_kv) 4 else 0);
    }
}

inline fn fa256IssueV(
    tile: u32,
    h: u32,
    n_tiles: u32,
    tid: u32,
    v_base: usize,
    vs_base: usize,
    svt_base: u32,
    svs_base: u32,
) void {
    const v_tile_base: usize = (@as(usize, h) * n_tiles + tile) * fa256_d;
    var vi: u32 = tid;
    while (vi < fa256_d * 4) : (vi += 128) {
        const d_i: u32 = vi >> 2;
        const c4: u32 = vi & 3;
        const swiz_c: u32 = c4 ^ ((d_i >> 1) & 3);
        const dst: u32 = svt_base + ((d_i << 2) | swiz_c) * 16;
        const src: usize = v_base + ((v_tile_base + d_i) * 4 + c4) * 16;
        cpAsyncCg16(dst, src, 16);
    }
    cpAsyncCa4(svs_base + tid * 4, vs_base + (v_tile_base + tid) * 4, 4);
    cpAsyncCa4(svs_base + (tid + 128) * 4, vs_base + (v_tile_base + tid + 128) * 4, 4);
}

/// Pure INT8 FlashAttention (`d_head = 256`, BOTH `Q@K^T` and `P@V` on `IMMA.16832`!).
/// `38.1 KiB` static SMEM (**2 CTAs/SM**), `cp.async.cg` V overlapped with softmax, `ldmatrix.x4`, 0 spills.
/// Grid: (ceil(s_q / 64), n_head, 1), Block: (128, 1, 1).
/// Output `out`: `[s_q, n_head, 256]` f32.
export fn flashAttnInt8Imma256(
    q_q: [*]align(16) const u32,
    q_s: [*]const f32,
    k_q: [*]align(16) const u32,
    k_s: [*]const f32,
    v_qt: [*]align(16) const u32,
    v_s: [*]const f32,
    out: [*]f32,
    s_q: u32,
    s_kv: u32,
    n_head: u32,
    is_causal: u32,
    causal_offset: u32,
) callconv(.kernel) void {
    const q_tile: u32 = @workGroupId(0) * fa_bq;
    const h: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5; // 0..3
    const lane: u32 = tid & 31;
    const group: u32 = lane >> 2; // 0..7
    const tid4: u32 = lane & 3; // 0..3

    const n_tiles: u32 = (s_kv + fa_bkv - 1) / fa_bkv;
    const max_tile: u32 = if (is_causal != 0) blk: {
        const max_q_end = @min(s_q - 1, q_tile + fa_bq - 1);
        const max_kv = @min(s_kv - 1, causal_offset + max_q_end);
        break :blk (max_kv / fa_bkv) + 1;
    } else n_tiles;

    const sq_base: u32 = @truncate(@intFromPtr(&fa256_sq[0]));
    const sk_svt_base: u32 = @truncate(@intFromPtr(&fa256_sk_svt[0]));
    const sp_base: u32 = @truncate(@intFromPtr(&fa256_sp[0]));
    const sks_base: u32 = @truncate(@intFromPtr(&fa256_sks[0]));
    const svs_base: u32 = @truncate(@intFromPtr(&fa256_svs[0]));

    // 1. Async-load Q[64][64 u32] into `fa256_sq`.
    const q_head_base: usize = @as(usize, h) * s_q;
    const max_q: u32 = s_q - 1;
    var qi: u32 = tid;
    while (qi < fa_bq * 16) : (qi += 128) {
        const r: u32 = qi >> 4;
        const c4: u32 = qi & 15;
        const swiz_c: u32 = c4 ^ (r & 7);
        const gr: u32 = q_tile + r;
        const g_row: u32 = @min(gr, max_q);
        const dst: u32 = sq_base + ((r << 4) | swiz_c) * 16;
        const src: usize = @intFromPtr(q_q) + ((q_head_base + g_row) * 16 + c4) * 16;
        cpAsyncCg16(dst, src, if (gr < s_q) 16 else 0);
    }
    cpAsyncCommit();
    cpAsyncWait(0);
    barSync();

    const wr0: u32 = warp * 16 + group;
    const wr1: u32 = wr0 + 8;
    const gr0: u32 = q_tile + wr0;
    const gr1: u32 = q_tile + wr1;
    const qs0: f32 = if (gr0 < s_q) q_s[q_head_base + gr0] else 0.0;
    const qs1: f32 = if (gr1 < s_q) q_s[q_head_base + gr1] else 0.0;

    var row_max0: f32 = -1e30;
    var row_max1: f32 = -1e30;
    var row_sum0: f32 = 0.0;
    var row_sum1: f32 = 0.0;
    var out_acc: [32][4]f32 = @splat(@splat(0.0));

    var tile: u32 = 0;
    while (tile < max_tile) : (tile += 1) {
        // 2a. Async-load K[tile] into `fa256_sk_svt` + `fa256_sks`.
        fa256IssueK(tile, h, s_kv, tid, @intFromPtr(k_q), @intFromPtr(k_s), sk_svt_base, sks_base);
        cpAsyncCommit();
        cpAsyncWait(0);
        barSync();

        const kv_base: u32 = tile * fa_bkv;
        const lane_a_row: u32 = warp * 16 + (lane & 15);
        const lane_a_c: u32 = lane >> 4;
        const lane_b_hi: u32 = lane >> 4;
        const lane_b_c: u32 = (lane >> 3) & 1;
        const lane_b_r: u32 = lane & 7;

        // 2b. Scores S[16, 64] = Q_q[16, 256] @ K_q[64, 256]^T via `ldmatrix.x4` + 64 IMMA.16832!
        var s_i32: [8][4]i32 = @splat(@splat(0));
        var ks: u32 = 0;
        while (ks < 8) : (ks += 1) {
            const ks_r: u32 = asm volatile (""
                : [out] "=r" (-> u32),
                : [in] "0" (ks),
            );
            const c_base: u32 = ks_r * 2;
            const swiz_q: u32 = (c_base + lane_a_c) ^ (lane_a_row & 7);
            const qf = ldmatrixX4(sq_base + ((lane_a_row << 4) | swiz_q) * 16);
            inline for (0..4) |nb| {
                const kr: u32 = (@as(u32, @intCast(nb)) * 2 + lane_b_hi) * 8 + lane_b_r;
                const swiz_k: u32 = (c_base + lane_b_c) ^ (kr & 7);
                const kf = ldmatrixX4(sk_svt_base + ((kr << 4) | swiz_k) * 16);
                imma16832Acc(&s_i32[nb * 2 + 0], qf[0], qf[1], qf[2], qf[3], kf[0], kf[1]);
                imma16832Acc(&s_i32[nb * 2 + 1], qf[0], qf[1], qf[2], qf[3], kf[2], kf[3]);
            }
        }

        // Wait for all warps to finish reading K, then immediately issue V DMA overlapped with Softmax!
        barSync();
        fa256IssueV(tile, h, n_tiles, tid, @intFromPtr(v_qt), @intFromPtr(v_s), sk_svt_base, svs_base);
        cpAsyncCommit();

        // 2c. Dequantize S -> f32, mask OOB/causal, online softmax & quantize tile-local u8 P -> fa256_sp.
        var s_f32: [8][4]f32 = undefined;
        var lmax0: f32 = -1e30;
        var lmax1: f32 = -1e30;
        const lim0: u32 = if (is_causal != 0) causal_offset + gr0 else s_kv;
        const lim1: u32 = if (is_causal != 0) causal_offset + gr1 else s_kv;
        const tid4_x2: u32 = asm volatile (""
            : [out] "=r" (-> u32),
            : [in] "0" (tid4 * 2),
        );
        inline for (0..8) |ni| {
            const lc0 = @as(u32, @intCast(ni)) * 8 + tid4_x2;
            const lc1 = lc0 + 1;
            const gk0 = kv_base + lc0;
            const gk1 = kv_base + lc1;
            const ks0 = fa256_sks[lc0];
            const ks1 = fa256_sks[lc1];

            const ok00 = gk0 < s_kv and (is_causal == 0 or gk0 <= lim0);
            const ok01 = gk1 < s_kv and (is_causal == 0 or gk1 <= lim0);
            const ok10 = gk0 < s_kv and (is_causal == 0 or gk0 <= lim1);
            const ok11 = gk1 < s_kv and (is_causal == 0 or gk1 <= lim1);

            const v0 = if (ok00) @as(f32, @floatFromInt(s_i32[ni][0])) * (qs0 * ks0) else -1e30;
            const v1 = if (ok01) @as(f32, @floatFromInt(s_i32[ni][1])) * (qs0 * ks1) else -1e30;
            const v2 = if (ok10) @as(f32, @floatFromInt(s_i32[ni][2])) * (qs1 * ks0) else -1e30;
            const v3 = if (ok11) @as(f32, @floatFromInt(s_i32[ni][3])) * (qs1 * ks1) else -1e30;
            s_f32[ni][0] = v0;
            s_f32[ni][1] = v1;
            s_f32[ni][2] = v2;
            s_f32[ni][3] = v3;
            lmax0 = @max(lmax0, @max(v0, v1));
            lmax1 = @max(lmax1, @max(v2, v3));
        }
        lmax0 = @max(lmax0, shflBflyF32(lmax0, 1));
        lmax0 = @max(lmax0, shflBflyF32(lmax0, 2));
        lmax1 = @max(lmax1, shflBflyF32(lmax1, 1));
        lmax1 = @max(lmax1, shflBflyF32(lmax1, 2));

        const new_max0 = @max(row_max0, lmax0);
        const new_max1 = @max(row_max1, lmax1);
        const rescale0 = if (row_max0 > -1e29) fastExp(row_max0 - new_max0) else 0.0;
        const rescale1 = if (row_max1 > -1e29) fastExp(row_max1 - new_max1) else 0.0;

        inline for (0..32) |di| {
            out_acc[di][0] *= rescale0;
            out_acc[di][1] *= rescale0;
            out_acc[di][2] *= rescale1;
            out_acc[di][3] *= rescale1;
        }

        const tile_scale0: f32 = if (lmax0 > -1e29) fastExp(lmax0 - new_max0) else 0.0;
        const tile_scale1: f32 = if (lmax1 > -1e29) fastExp(lmax1 - new_max1) else 0.0;
        var lsum0: f32 = 0.0;
        var lsum1: f32 = 0.0;
        const p_inv_scale: f32 = 255.0;
        const wr0_swiz_mask: u32 = (wr0 >> 1) & 3;
        const wr1_swiz_mask: u32 = (wr1 >> 1) & 3;
        inline for (0..8) |ni| {
            const p0: f32 = if (s_f32[ni][0] > -1e29) fastExp(s_f32[ni][0] - lmax0) else 0.0;
            const p1: f32 = if (s_f32[ni][1] > -1e29) fastExp(s_f32[ni][1] - lmax0) else 0.0;
            const p2: f32 = if (s_f32[ni][2] > -1e29) fastExp(s_f32[ni][2] - lmax1) else 0.0;
            const p3: f32 = if (s_f32[ni][3] > -1e29) fastExp(s_f32[ni][3] - lmax1) else 0.0;
            lsum0 += p0 + p1;
            lsum1 += p2 + p3;

            const q01: u32 = quantU8Byte(p0, p_inv_scale) | (quantU8Byte(p1, p_inv_scale) << 8);
            const q23: u32 = quantU8Byte(p2, p_inv_scale) | (quantU8Byte(p3, p_inv_scale) << 8);
            const peer01: u32 = @bitCast(prim.shflBflyI32(@bitCast(q01), 1));
            const peer23: u32 = @bitCast(prim.shflBflyI32(@bitCast(q23), 1));
            if ((tid4 & 1) == 0) {
                const w_col: u32 = @as(u32, @intCast(ni)) * 2 + (tid4 >> 1);
                const c4: u32 = w_col >> 2;
                const sub: u32 = w_col & 3;
                fa256_sp[(((wr0 << 2) | (c4 ^ wr0_swiz_mask)) << 2) | sub] = q01 | (peer01 << 16);
                fa256_sp[(((wr1 << 2) | (c4 ^ wr1_swiz_mask)) << 2) | sub] = q23 | (peer23 << 16);
            }
        }
        lsum0 += shflBflyF32(lsum0, 1);
        lsum0 += shflBflyF32(lsum0, 2);
        lsum1 += shflBflyF32(lsum1, 1);
        lsum1 += shflBflyF32(lsum1, 2);

        row_sum0 = @mulAdd(f32, lsum0, tile_scale0, row_sum0 * rescale0);
        row_sum1 = @mulAdd(f32, lsum1, tile_scale1, row_sum1 * rescale1);
        row_max0 = new_max0;
        row_max1 = new_max1;

        // V DMA and `fa256_sp` writes complete before `P@V`.
        cpAsyncWait(0);
        barSync();

        // 2d. Output O[16, 256] += (P_u8[16, 64] @ V_qt_s8[256, 64]^T) via `ldmatrix.x4` + 64 IMMA u8.s8!
        const s_p0: f32 = tile_scale0 * (1.0 / 255.0);
        const s_p1: f32 = tile_scale1 * (1.0 / 255.0);
        const pv_a0 = ldmatrixX4(sp_base + ((lane_a_row << 2) | (lane_a_c ^ ((lane_a_row >> 1) & 3))) * 16);
        const pv_a1 = ldmatrixX4(sp_base + ((lane_a_row << 2) | ((2 + lane_a_c) ^ ((lane_a_row >> 1) & 3))) * 16);
        const pv_tid4_x2: u32 = asm volatile (""
            : [out] "=r" (-> u32),
            : [in] "0" (tid4 * 2),
        );

        inline for (0..16) |db| {
            var pv0: [4]i32 = .{ 0, 0, 0, 0 };
            var pv1: [4]i32 = .{ 0, 0, 0, 0 };
            const dr: u32 = (@as(u32, @intCast(db)) * 2 + lane_b_hi) * 8 + lane_b_r;
            const swiz0: u32 = lane_b_c ^ ((dr >> 1) & 3);
            var vf = ldmatrixX4(sk_svt_base + ((dr << 2) | swiz0) * 16);
            imma16832U8S8Acc(&pv0, pv_a0[0], pv_a0[1], pv_a0[2], pv_a0[3], vf[0], vf[1]);
            imma16832U8S8Acc(&pv1, pv_a0[0], pv_a0[1], pv_a0[2], pv_a0[3], vf[2], vf[3]);

            const swiz1: u32 = (2 + lane_b_c) ^ ((dr >> 1) & 3);
            vf = ldmatrixX4(sk_svt_base + ((dr << 2) | swiz1) * 16);
            imma16832U8S8Acc(&pv0, pv_a1[0], pv_a1[1], pv_a1[2], pv_a1[3], vf[0], vf[1]);
            imma16832U8S8Acc(&pv1, pv_a1[0], pv_a1[1], pv_a1[2], pv_a1[3], vf[2], vf[3]);

            const di0 = db * 2 + 0;
            const c00: u32 = @as(u32, @intCast(di0)) * 8 + pv_tid4_x2;
            const vs00 = fa256_svs[c00];
            const vs01 = fa256_svs[c00 + 1];
            out_acc[di0][0] = @mulAdd(f32, @floatFromInt(pv0[0]), vs00 * s_p0, out_acc[di0][0]);
            out_acc[di0][1] = @mulAdd(f32, @floatFromInt(pv0[1]), vs01 * s_p0, out_acc[di0][1]);
            out_acc[di0][2] = @mulAdd(f32, @floatFromInt(pv0[2]), vs00 * s_p1, out_acc[di0][2]);
            out_acc[di0][3] = @mulAdd(f32, @floatFromInt(pv0[3]), vs01 * s_p1, out_acc[di0][3]);

            const di1 = db * 2 + 1;
            const c10: u32 = @as(u32, @intCast(di1)) * 8 + pv_tid4_x2;
            const vs10 = fa256_svs[c10];
            const vs11 = fa256_svs[c10 + 1];
            out_acc[di1][0] = @mulAdd(f32, @floatFromInt(pv1[0]), vs10 * s_p0, out_acc[di1][0]);
            out_acc[di1][1] = @mulAdd(f32, @floatFromInt(pv1[1]), vs11 * s_p0, out_acc[di1][1]);
            out_acc[di1][2] = @mulAdd(f32, @floatFromInt(pv1[2]), vs10 * s_p1, out_acc[di1][2]);
            out_acc[di1][3] = @mulAdd(f32, @floatFromInt(pv1[3]), vs11 * s_p1, out_acc[di1][3]);
            asm volatile ("" ::: .{ .memory = true });
        }
        barSync();
    }

    // 3. Normalize and write O[s_q, n_head, 256].
    const inv_sum0: f32 = if (row_sum0 > 0.0) 1.0 / row_sum0 else 0.0;
    const inv_sum1: f32 = if (row_sum1 > 0.0) 1.0 / row_sum1 else 0.0;
    inline for (0..32) |di| {
        const c0: u32 = @as(u32, @intCast(di)) * 8 + tid4 * 2;
        const c1: u32 = c0 + 1;
        if (gr0 < s_q) {
            const dst0 = out + (@as(usize, gr0) * n_head + h) * fa256_d;
            dst0[c0] = out_acc[di][0] * inv_sum0;
            dst0[c1] = out_acc[di][1] * inv_sum0;
        }
        if (gr1 < s_q) {
            const dst1 = out + (@as(usize, gr1) * n_head + h) * fa256_d;
            dst1[c0] = out_acc[di][2] * inv_sum1;
            dst1[c1] = out_acc[di][3] * inv_sum1;
        }
    }
}

/// Add a `[dim]` f32 bias vector in-place to every row of `x[n_rows, dim]` f32.
/// Grid: (ceil(n_rows * dim / 256), 1, 1), Block: (256, 1, 1).
export fn ditAddBiasF32(
    x: [*]f32,
    bias: [*]const f32,
    n_rows: u32,
    dim: u32,
) callconv(.kernel) void {
    const idx: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const total: u32 = n_rows * dim;
    if (idx >= total) return;
    x[idx] += bias[idx % dim];
}

/// In-place Ideogram 4 AdaLN-4 post-processing on `[4 * dim]`:
/// adds BF16 `bias`, then transforms chunks `[0..dim)` -> `1 + v`, `[dim..2*dim)` -> `tanh(v)`,
/// `[2*dim..3*dim)` -> `1 + v`, `[3*dim..4*dim)` -> `tanh(v)`.
/// Grid: (ceil(dim / 256), 1, 1), Block: (256, 1, 1).
export fn ditAdalnSplit4(
    mod: [*]f32,
    bias_bf16: [*]const u16,
    dim: u32,
) callconv(.kernel) void {
    const c: u32 = @workGroupId(0) * 256 + @workItemId(0);
    if (c >= dim) return;
    const c0 = c;
    const c1 = c + dim;
    const c2 = c + 2 * dim;
    const c3 = c + 3 * dim;
    mod[c0] = 1.0 + (mod[c0] + bf16ToF32(bias_bf16[c0]));
    mod[c1] = fastTanh(mod[c1] + bf16ToF32(bias_bf16[c1]));
    mod[c2] = 1.0 + (mod[c2] + bf16ToF32(bias_bf16[c2]));
    mod[c3] = fastTanh(mod[c3] + bf16ToF32(bias_bf16[c3]));
}

inline fn fastTanh(x: f32) f32 {
    const ax = @abs(x);
    const e = if (ax > 10.0) 0.0 else fastExp(-2.0 * ax);
    const t = (1.0 - e) / (1.0 + e);
    return if (x >= 0.0) t else -t;
}

/// Dequantize rowwise INT8 ConvRot-256 activations `(x_q, x_scale)` and apply the involutive
/// inverse transform (`H_256^-1 == H_256`) back to unrotated `f32` (`#186`, used only when a
/// LoKr adapter is active; zero overhead on non-LoKr paths).
/// Grid: (n_rows, 1, 1), Block: (256, 1, 1). Requires `k_dim` multiple of 256.
export fn ditDequantInvConvrot256(
    x_q: [*]align(16) const u32,
    x_scale: [*]const f32,
    out_f32: [*]align(16) f32,
    k_dim: u32,
) callconv(.kernel) void {
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const V4f = @Vector(4, f32);
    const xs: f32 = x_scale[row];
    const src_u32 = x_q + @as(usize, row) * (k_dim >> 2);
    const dst_v4: [*]align(16) V4f = @ptrCast(@alignCast(out_f32 + @as(usize, row) * k_dim));
    const n_groups: u32 = k_dim >> 8;

    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        const w0: u32 = src_u32[base >> 2];
        const w1: u32 = src_u32[(base >> 2) + 1];
        var v: [8]f32 = .{
            @as(f32, @floatFromInt(@as(i8, @bitCast(@as(u8, @truncate(w0)))))) * xs,
            @as(f32, @floatFromInt(@as(i8, @bitCast(@as(u8, @truncate(w0 >> 8)))))) * xs,
            @as(f32, @floatFromInt(@as(i8, @bitCast(@as(u8, @truncate(w0 >> 16)))))) * xs,
            @as(f32, @floatFromInt(@as(i8, @bitCast(@as(u8, @truncate(w0 >> 24)))))) * xs,
            @as(f32, @floatFromInt(@as(i8, @bitCast(@as(u8, @truncate(w1)))))) * xs,
            @as(f32, @floatFromInt(@as(i8, @bitCast(@as(u8, @truncate(w1 >> 8)))))) * xs,
            @as(f32, @floatFromInt(@as(i8, @bitCast(@as(u8, @truncate(w1 >> 16)))))) * xs,
            @as(f32, @floatFromInt(@as(i8, @bitCast(@as(u8, @truncate(w1 >> 24)))))) * xs,
        };
        convrot256Warp(&v);
        const b4: u32 = base >> 2;
        dst_v4[b4] = .{ v[0], v[1], v[2], v[3] };
        dst_v4[b4 + 1] = .{ v[4], v[5], v[6], v[7] };
    }
}

/// Kronecker `w1` contraction + scaled accumulation for LoKr adapters (`#186`):
/// Given `t_in[n_rows * q1, p2] = reshape(x, [n_rows * q1, q2]) @ w2[p2, q2]^T` and `w1_f32[p1, q1]`:
///   `out[row, i * p2 + j] += scale * [gate[row, col] *] sum_{k=0..q1-1} w1_f32[i, k] * t_in[(row * q1 + k) * p2 + j]`
/// where `epilogue == 0` is ungated add and `epilogue == 1` multiplies by `gate_prefix[col]`
/// for `row < prefix_len` or `gate_target[col]` for `row >= prefix_len`.
/// Grid: (ceil(p1 * p2 / 256), n_rows, 1), Block: (256, 1, 1).
export fn ditLokrContractAdd(
    t_in: [*]const f32,
    w1_f32: [*]const f32,
    gate_prefix: [*]const f32,
    gate_target: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    p1: u32,
    q1: u32,
    p2: u32,
    prefix_len: u32,
    epilogue: u32,
    scale: f32,
) callconv(.kernel) void {
    const col: u32 = @workGroupId(0) * 256 + @workItemId(0);
    const row: u32 = @workGroupId(1);
    const m_cols: u32 = p1 * p2;
    if (row >= n_rows or col >= m_cols) return;

    const i: u32 = col / p2;
    const j: u32 = col % p2;
    const w1_row = w1_f32 + @as(usize, i) * q1;
    const t_base: usize = @as(usize, row) * q1;

    var acc: f32 = 0.0;
    var k: u32 = 0;
    while (k < q1) : (k += 1) {
        acc = @mulAdd(f32, w1_row[k], t_in[(t_base + k) * p2 + j], acc);
    }

    const dst_idx: usize = @as(usize, row) * m_cols + col;
    if (epilogue == 1) {
        const g_ptr = if (row < prefix_len) gate_prefix else gate_target;
        out[dst_idx] = @mulAdd(f32, acc * scale, g_ptr[col], out[dst_idx]);
    } else {
        out[dst_idx] = @mulAdd(f32, acc, scale, out[dst_idx]);
    }
}
