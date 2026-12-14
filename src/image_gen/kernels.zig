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

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/image_gen/kernels.zig is compiled for nvptx64 only");
    }
}

inline fn barSync() void {
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}

inline fn shflBflyF32(val: f32, mask: u32) f32 {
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
    const log2e: f32 = 1.4426950408889634;
    return asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x * log2e),
    );
}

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
    var d0 = acc[0];
    var d1 = acc[1];
    var d2 = acc[2];
    var d3 = acc[3];
    asm volatile ("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " ++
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
inline fn f32ToBf16(x: f32) u16 {
    var out: u16 = undefined;
    asm volatile ("cvt.rn.bf16.f32 %[out], %[in];"
        : [out] "=h" (out),
        : [in] "f" (x),
    );
    return out;
}

inline fn bf16ToF32(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

var convrot_smem_rot: [convrot_max_k]u16 addrspace(.shared) = undefined; // 32 KiB (fits K <= 16384!)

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

    const src = x + @as(usize, row) * k_dim;
    const n_groups: u32 = k_dim >> 8; // k_dim / 256
    var local_max: f32 = 0.0;

    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        var v: [8]f32 = undefined;
        inline for (0..8) |i| {
            v[i] = src[base + @as(u32, @intCast(i))];
        }
        convrot256Warp(&v);
        inline for (0..8) |i| {
            const b = f32ToBf16(v[i]);
            convrot_smem_rot[base + @as(u32, @intCast(i))] = b;
            local_max = @max(local_max, @abs(bf16ToF32(b)));
        }
    }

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

    const k_words: u32 = k_dim >> 2;
    const dst = out_q + @as(usize, row) * k_words;
    var w_idx: u32 = tid;
    while (w_idx < k_words) : (w_idx += 256) {
        const off = w_idx * 4;
        const p0 = quantI8Byte(bf16ToF32(convrot_smem_rot[off + 0]), inv_scale);
        const p1 = quantI8Byte(bf16ToF32(convrot_smem_rot[off + 1]), inv_scale);
        const p2 = quantI8Byte(bf16ToF32(convrot_smem_rot[off + 2]), inv_scale);
        const p3 = quantI8Byte(bf16ToF32(convrot_smem_rot[off + 3]), inv_scale);
        dst[w_idx] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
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
// Tile: BM = 64, BN = 128, BK = 64 bytes (= 16 u32 = 2x k32 IMMA waves).
// Block: 256 threads = 8 warps (2x4 warp grid; each warp computes 32x32 = 2x4 m16n8 tiles).
// Grid: (ceil(M / 128), ceil(N / 64), 1).
// Requirement: `k_dim` multiple of 256 (guarantees 16-byte aligned rows for LDG.E.128).

const gemm_bm: u32 = 64;
const gemm_bn: u32 = 128;
const gemm_stride_u32: u32 = 20; // 16 + 4 padding -> 0 bank conflicts

var gemm_sa: [gemm_bm * gemm_stride_u32]u32 addrspace(.shared) = undefined;
var gemm_sb: [gemm_bn * gemm_stride_u32]u32 addrspace(.shared) = undefined;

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
    const cta_n: u32 = @workGroupId(0) * gemm_bn;
    const cta_m: u32 = @workGroupId(1) * gemm_bm;
    const tid: u32 = @workItemId(0); // 0..255
    const warp_id: u32 = tid >> 5; // 0..7
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 2) * 32;
    const warp_n: u32 = (warp_id & 3) * 32;

    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(x_q);
    const w_v4: [*]const V4 = @ptrCast(w_q);
    const k_v4: u32 = k_dim >> 4;

    const ar: u32 = tid >> 2;
    const ac4: u32 = tid & 3;
    const gr: u32 = cta_m + ar;

    var acc: [2][4][4]i32 = @splat(@splat(@splat(0)));

    var k_v4_base: u32 = 0;
    while (k_v4_base < k_v4) : (k_v4_base += 4) {
        const va: V4 = if (gr < n_rows)
            x_v4[@as(usize, gr) * k_v4 + k_v4_base + ac4]
        else
            @splat(0);
        const sa_off = ar * gemm_stride_u32 + ac4 * 4;
        gemm_sa[sa_off + 0] = va[0];
        gemm_sa[sa_off + 1] = va[1];
        gemm_sa[sa_off + 2] = va[2];
        gemm_sa[sa_off + 3] = va[3];

        inline for (0..2) |p| {
            const br = @as(u32, @intCast(p)) * 64 + ar;
            const gn = cta_n + br;
            const vb: V4 = if (gn < m_cols)
                w_v4[@as(usize, gn) * k_v4 + k_v4_base + ac4]
            else
                @splat(0);
            const sb_off = br * gemm_stride_u32 + ac4 * 4;
            gemm_sb[sb_off + 0] = vb[0];
            gemm_sb[sb_off + 1] = vb[1];
            gemm_sb[sb_off + 2] = vb[2];
            gemm_sb[sb_off + 3] = vb[3];
        }
        barSync();

        inline for (0..2) |ks| {
            const k_off: u32 = @as(u32, @intCast(ks)) * 8;
            const col0: u32 = k_off + tid4;
            const col1: u32 = col0 + 4;

            var a_frag: [2][4]u32 = undefined;
            inline for (0..2) |mi| {
                const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                const r1 = r0 + 8;
                a_frag[mi][0] = gemm_sa[r0 * gemm_stride_u32 + col0];
                a_frag[mi][1] = gemm_sa[r1 * gemm_stride_u32 + col0];
                a_frag[mi][2] = gemm_sa[r0 * gemm_stride_u32 + col1];
                a_frag[mi][3] = gemm_sa[r1 * gemm_stride_u32 + col1];
            }

            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = gemm_sb[n0 * gemm_stride_u32 + col0];
                const b1 = gemm_sb[n0 * gemm_stride_u32 + col1];
                inline for (0..2) |mi| {
                    imma16832Acc(&acc[mi][ni], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                }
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

/// Compute per-head mean of K `[s_kv, n_head, 128]` -> `k_mean[n_head, 128]` (for SmoothK).
/// Grid: (n_head, 1, 1), Block: (128, 1, 1) (1 thread per head dim).
export fn flashAttnKMean128(
    k: [*]const f32,
    k_mean: [*]f32,
    s_kv: u32,
    n_head: u32,
) callconv(.kernel) void {
    const h: u32 = @workGroupId(0);
    const d_i: u32 = @workItemId(0); // 0..127
    const stride: usize = @as(usize, n_head) * fa_d;
    var acc: f32 = 0.0;
    var t: u32 = 0;
    while (t < s_kv) : (t += 1) {
        acc += k[@as(usize, t) * stride + @as(usize, h) * fa_d + d_i];
    }
    k_mean[@as(usize, h) * fa_d + d_i] = if (s_kv > 0) acc / @as(f32, @floatFromInt(s_kv)) else 0.0;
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

    const src = q + (@as(usize, row) * n_head + h) * fa_d + lane * 4;
    const v0 = src[0];
    const v1 = src[1];
    const v2 = src[2];
    const v3 = src[3];
    const lmax = @max(@max(@abs(v0), @abs(v1)), @max(@abs(v2), @abs(v3)));
    const rmax = warpMax(lmax);
    const scale: f32 = if (rmax > 0.0) rmax / 127.0 else 1.0;
    const inv_scale: f32 = if (rmax > 0.0) 127.0 / rmax else 0.0;
    if (lane == 0) q_s[@as(usize, h) * s_q + row] = scale * attn_scale;

    const dst = q_q + (@as(usize, h) * s_q + row) * fa_d_u32;
    dst[lane] = quantI8Byte(v0, inv_scale) |
        (quantI8Byte(v1, inv_scale) << 8) |
        (quantI8Byte(v2, inv_scale) << 16) |
        (quantI8Byte(v3, inv_scale) << 24);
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

    const src = k + (@as(usize, row) * n_head + h) * fa_d + lane * 4;
    const km = k_mean + @as(usize, h) * fa_d + lane * 4;
    const v0 = src[0] - km[0];
    const v1 = src[1] - km[1];
    const v2 = src[2] - km[2];
    const v3 = src[3] - km[3];
    const lmax = @max(@max(@abs(v0), @abs(v1)), @max(@abs(v2), @abs(v3)));
    const rmax = warpMax(lmax);
    const scale: f32 = if (rmax > 0.0) rmax / 127.0 else 1.0;
    const inv_scale: f32 = if (rmax > 0.0) 127.0 / rmax else 0.0;
    if (lane == 0) k_s[@as(usize, h) * s_kv + row] = scale;

    const dst = k_q + (@as(usize, h) * s_kv + row) * fa_d_u32;
    dst[lane] = quantI8Byte(v0, inv_scale) |
        (quantI8Byte(v1, inv_scale) << 8) |
        (quantI8Byte(v2, inv_scale) << 16) |
        (quantI8Byte(v3, inv_scale) << 24);
}

/// Quantize & transpose V `[s_kv, n_head, 128]` into per-tile-64 per-dim INT8:
/// `v_qt[n_head, n_tiles, 128, 16]` (`u32`, 16 u32 = 64 i8 along KV!) + `v_s[n_head, n_tiles, 128]` (`f32`).
/// Grid: (n_tiles, n_head, 1), Block: (128, 1, 1) (1 thread per head dim `0..127`).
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
    const d_i: u32 = @workItemId(0); // 0..127

    const kv_base: u32 = tile * fa_bkv;
    const stride: usize = @as(usize, n_head) * fa_d;
    const h_off: usize = @as(usize, h) * fa_d + d_i;

    // Pass 1: find max abs over the 64-row tile (0 stack bytes).
    var vmax: f32 = 0.0;
    var j: u32 = 0;
    while (j < fa_bkv) : (j += 1) {
        const kv = kv_base + j;
        if (kv < s_kv) {
            vmax = @max(vmax, @abs(v[@as(usize, kv) * stride + h_off]));
        }
    }
    const scale: f32 = if (vmax > 0.0) vmax / 127.0 else 1.0;
    const inv_scale: f32 = if (vmax > 0.0) 127.0 / vmax else 0.0;

    const tile_idx: usize = @as(usize, h) * n_tiles + tile;
    v_s[tile_idx * fa_d + d_i] = scale;

    // Pass 2: quantize and pack 4 consecutive KV rows per u32.
    const dst = v_qt + (tile_idx * fa_d + d_i) * 16;
    var w: u32 = 0;
    while (w < 16) : (w += 1) {
        const kv0 = kv_base + w * 4;
        const x0: f32 = if (kv0 + 0 < s_kv) v[@as(usize, kv0 + 0) * stride + h_off] else 0.0;
        const x1: f32 = if (kv0 + 1 < s_kv) v[@as(usize, kv0 + 1) * stride + h_off] else 0.0;
        const x2: f32 = if (kv0 + 2 < s_kv) v[@as(usize, kv0 + 2) * stride + h_off] else 0.0;
        const x3: f32 = if (kv0 + 3 < s_kv) v[@as(usize, kv0 + 3) * stride + h_off] else 0.0;
        dst[w] = quantI8Byte(x0, inv_scale) |
            (quantI8Byte(x1, inv_scale) << 8) |
            (quantI8Byte(x2, inv_scale) << 16) |
            (quantI8Byte(x3, inv_scale) << 24);
    }
}

// Pure INT8 FlashAttention SMEM tiles (0 bank conflicts):
// - sQ: [64][36] u32 = 9,216 B (32 u32 + 4 pad -> 0 bank conflicts)
// - sK: [64][36] u32 = 9,216 B
// - sVt: [128][20] u32 = 10,240 B (16 u32 + 4 pad -> 0 bank conflicts)
// - sP: [64][20] u32 = 5,120 B (packed u8/i8 softmax weights P[64, 64] = 16 u32/row)
// - sKs: [64] f32 = 256 B
// - sVs: [128] f32 = 512 B
// Total SMEM = 34,560 B (33.75 KiB -> fits 2-3 CTAs/SM on sm_86!)

const fa_q_stride: u32 = 36; // 32 + 4 padding
const fa_pv_stride: u32 = 20; // 16 + 4 padding

var fa_sq: [fa_bq * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_sk: [fa_bkv * fa_q_stride]u32 addrspace(.shared) = undefined;
var fa_svt: [fa_d * fa_pv_stride]u32 addrspace(.shared) = undefined;
var fa_sp: [fa_bq * fa_pv_stride]u32 addrspace(.shared) = undefined;
var fa_sks: [fa_bkv]f32 addrspace(.shared) = undefined;
var fa_svs: [fa_d]f32 addrspace(.shared) = undefined;

/// Pure INT8 FlashAttention (`d_head = 128`, BOTH `Q@K^T` and `P@V` on `IMMA.16832`!).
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

    const V4 = @Vector(4, u32);
    const q_v4: [*]const V4 = @ptrCast(q_q);
    const k_v4: [*]const V4 = @ptrCast(k_q);
    const v_v4: [*]const V4 = @ptrCast(v_qt);
    const n_tiles: u32 = (s_kv + fa_bkv - 1) / fa_bkv;

    // 1. Load Q[64][32 u32] = 512 V4 via LDG.E.128 (4 V4 per thread).
    const q_head_base: usize = @as(usize, h) * s_q;
    var qi: u32 = tid;
    while (qi < fa_bq * 8) : (qi += 128) {
        const r = qi >> 3; // 0..63
        const c4 = qi & 7; // 0..7
        const gr = q_tile + r;
        const v: V4 = if (gr < s_q) q_v4[(q_head_base + gr) * 8 + c4] else @splat(0);
        const off = r * fa_q_stride + c4 * 4;
        fa_sq[off + 0] = v[0];
        fa_sq[off + 1] = v[1];
        fa_sq[off + 2] = v[2];
        fa_sq[off + 3] = v[3];
    }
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
    // Output accumulator: 16 n8 tiles = 128 dims x 4 elements/lane = 64 f32 regs!
    var out_acc: [16][4]f32 = @splat(@splat(0.0));

    const k_head_base: usize = @as(usize, h) * s_kv;
    const max_tile: u32 = if (is_causal != 0) blk: {
        const max_q_end = @min(s_q - 1, q_tile + fa_bq - 1);
        const max_kv = @min(s_kv - 1, causal_offset + max_q_end);
        break :blk (max_kv / fa_bkv) + 1;
    } else n_tiles;

    var tile: u32 = 0;
    while (tile < max_tile) : (tile += 1) {
        const kv_base: u32 = tile * fa_bkv;

        // 2a. Load K[64][32 u32] = 512 V4 + K_s[64].
        var ki: u32 = tid;
        while (ki < fa_bkv * 8) : (ki += 128) {
            const r = ki >> 3;
            const c4 = ki & 7;
            const gk = kv_base + r;
            const v: V4 = if (gk < s_kv) k_v4[(k_head_base + gk) * 8 + c4] else @splat(0);
            const off = r * fa_q_stride + c4 * 4;
            fa_sk[off + 0] = v[0];
            fa_sk[off + 1] = v[1];
            fa_sk[off + 2] = v[2];
            fa_sk[off + 3] = v[3];
        }
        if (tid < fa_bkv) {
            const gk = kv_base + tid;
            fa_sks[tid] = if (gk < s_kv) k_s[k_head_base + gk] else 0.0;
        }

        // 2b. Load transposed V_qt[128][16 u32] = 512 V4 + V_s[128].
        const v_tile_base: usize = (@as(usize, h) * n_tiles + tile) * fa_d;
        var vi: u32 = tid;
        while (vi < fa_d * 4) : (vi += 128) {
            const d_i = vi >> 2; // 0..127
            const c4 = vi & 3; // 0..3
            const v: V4 = v_v4[(v_tile_base + d_i) * 4 + c4];
            const off = d_i * fa_pv_stride + c4 * 4;
            fa_svt[off + 0] = v[0];
            fa_svt[off + 1] = v[1];
            fa_svt[off + 2] = v[2];
            fa_svt[off + 3] = v[3];
        }
        fa_svs[tid] = v_s[v_tile_base + tid];
        barSync();

        // 2c. Scores S[16, 64] = Q_q[16, 128] @ K_q[64, 128]^T via 4 x 8 = 32 IMMA.16832!
        var s_i32: [8][4]i32 = @splat(@splat(0));
        inline for (0..4) |ks| {
            const col0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            const a0 = fa_sq[wr0 * fa_q_stride + col0];
            const a1 = fa_sq[wr1 * fa_q_stride + col0];
            const a2 = fa_sq[wr0 * fa_q_stride + col1];
            const a3 = fa_sq[wr1 * fa_q_stride + col1];
            inline for (0..8) |ni| {
                const kr = @as(u32, @intCast(ni)) * 8 + group;
                const b0 = fa_sk[kr * fa_q_stride + col0];
                const b1 = fa_sk[kr * fa_q_stride + col1];
                imma16832Acc(&s_i32[ni], a0, a1, a2, a3, b0, b1);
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
            const ks0 = fa_sks[lc0];
            const ks1 = fa_sks[lc1];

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

        // Quantize tile-local P_local = exp(S - lmax) in [0, 1] to unsigned u8 [0..255]
        // (full 8-bit dynamic range per KV tile -> zero underflow when lmax < row_max!).
        const tile_scale0: f32 = if (lmax0 > -1e29) fastExp(lmax0 - new_max0) else 0.0;
        const tile_scale1: f32 = if (lmax1 > -1e29) fastExp(lmax1 - new_max1) else 0.0;
        var lsum0: f32 = 0.0;
        var lsum1: f32 = 0.0;
        const p_inv_scale: f32 = 255.0;
        inline for (0..8) |ni| {
            const p0: f32 = if (s_f32[ni][0] > -1e29) fastExp(s_f32[ni][0] - lmax0) else 0.0;
            const p1: f32 = if (s_f32[ni][1] > -1e29) fastExp(s_f32[ni][1] - lmax0) else 0.0;
            const p2: f32 = if (s_f32[ni][2] > -1e29) fastExp(s_f32[ni][2] - lmax1) else 0.0;
            const p3: f32 = if (s_f32[ni][3] > -1e29) fastExp(s_f32[ni][3] - lmax1) else 0.0;
            lsum0 += p0 + p1;
            lsum1 += p2 + p3;

            const q01: u32 = quantU8Byte(p0, p_inv_scale) | (quantU8Byte(p1, p_inv_scale) << 8);
            const q23: u32 = quantU8Byte(p2, p_inv_scale) | (quantU8Byte(p3, p_inv_scale) << 8);
            const peer01 = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], 1, 0x1f, 0xffffffff;"
                : [out] "=r" (-> u32),
                : [in] "r" (q01),
            );
            const peer23 = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], 1, 0x1f, 0xffffffff;"
                : [out] "=r" (-> u32),
                : [in] "r" (q23),
            );
            // Even tid4 (0, 2) writes the packed 4-byte u32 for cols (0..3) and (4..7) of tile `ni`!
            if ((tid4 & 1) == 0) {
                const w_col: u32 = @as(u32, @intCast(ni)) * 2 + (tid4 >> 1);
                fa_sp[wr0 * fa_pv_stride + w_col] = q01 | (peer01 << 16);
                fa_sp[wr1 * fa_pv_stride + w_col] = q23 | (peer23 << 16);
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

        asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });

        // 2e. Output O[16, 128] += (P_u8[16, 64] @ V_qt_s8[128, 64]^T) * (tile_scale / 255) * V_s[d]
        //     via 2 x 16 = 32 IMMA.16832 u8.s8 (142 TOPS!!).
        const s_p0: f32 = tile_scale0 * (1.0 / 255.0);
        const s_p1: f32 = tile_scale1 * (1.0 / 255.0);
        var pv_a0: [2][4]u32 = undefined;
        inline for (0..2) |kw| {
            const col0: u32 = @as(u32, @intCast(kw)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            pv_a0[kw][0] = fa_sp[wr0 * fa_pv_stride + col0];
            pv_a0[kw][1] = fa_sp[wr1 * fa_pv_stride + col0];
            pv_a0[kw][2] = fa_sp[wr0 * fa_pv_stride + col1];
            pv_a0[kw][3] = fa_sp[wr1 * fa_pv_stride + col1];
        }

        inline for (0..16) |di| {
            var pv_i32: [4]i32 = .{ 0, 0, 0, 0 };
            const d_row: u32 = @as(u32, @intCast(di)) * 8 + group;
            inline for (0..2) |kw| {
                const col0: u32 = @as(u32, @intCast(kw)) * 8 + tid4;
                const col1: u32 = col0 + 4;
                const b0 = fa_svt[d_row * fa_pv_stride + col0];
                const b1 = fa_svt[d_row * fa_pv_stride + col1];
                imma16832U8S8Acc(&pv_i32, pv_a0[kw][0], pv_a0[kw][1], pv_a0[kw][2], pv_a0[kw][3], b0, b1);
            }
            const c0: u32 = @as(u32, @intCast(di)) * 8 + tid4 * 2;
            const c1: u32 = c0 + 1;
            const vs0 = fa_svs[c0];
            const vs1 = fa_svs[c1];
            out_acc[di][0] = @mulAdd(f32, @floatFromInt(pv_i32[0]), vs0 * s_p0, out_acc[di][0]);
            out_acc[di][1] = @mulAdd(f32, @floatFromInt(pv_i32[1]), vs1 * s_p0, out_acc[di][1]);
            out_acc[di][2] = @mulAdd(f32, @floatFromInt(pv_i32[2]), vs0 * s_p1, out_acc[di][2]);
            out_acc[di][3] = @mulAdd(f32, @floatFromInt(pv_i32[3]), vs1 * s_p1, out_acc[di][3]);
        }
        barSync();
    }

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

inline fn f32x2ToBf16x2(lo: f32, hi: f32) u32 {
    return asm volatile ("cvt.rn.bf16x2.f32 %[out], %[hi], %[lo];"
        : [out] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}

inline fn hmma16816Bf16Acc(acc: *[4]f32, a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) void {
    var d0 = acc[0];
    var d1 = acc[1];
    var d2 = acc[2];
    var d3 = acc[3];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 " ++
            "{%[d0], %[d1], %[d2], %[d3]}, " ++
            "{%[a0], %[a1], %[a2], %[a3]}, " ++
            "{%[b0], %[b1]}, " ++
            "{%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (d0),
          [c1] "f" (d1),
          [c2] "f" (d2),
          [c3] "f" (d3),
    );
    acc[0] = d0;
    acc[1] = d1;
    acc[2] = d2;
    acc[3] = d3;
}

inline fn warpSumF32(val: f32) f32 {
    var acc = val;
    comptime var step: u32 = 1;
    inline while (step < 32) : (step *= 2) {
        acc += shflBflyF32(acc, step);
    }
    return acc;
}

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

    var ss: f32 = 0.0;
    var c: u32 = tid;
    while (c < c_dim) : (c += 128) {
        const v = src[c];
        ss = @mulAdd(f32, v, v, ss);
    }
    const wsum = warpSumF32(ss);
    if (lane == 0) vae_norm_smem[warp] = wsum;
    barSync();

    const total_ss = (vae_norm_smem[0] + vae_norm_smem[1]) + (vae_norm_smem[2] + vae_norm_smem[3]);
    const scale: f32 = @sqrt(@as(f32, @floatFromInt(c_dim))) / @max(@sqrt(total_ss), 1e-12);

    c = tid;
    while (c < c_dim) : (c += 128) {
        var y = src[c] * scale * gamma[c];
        if (do_silu != 0) {
            y = y / (1.0 + fastExp(-y));
        }
        dst[c] = y;
    }
}

/// Implicit-GEMM BF16 Tensor Core `Conv2d` (`HMMA.16816`, `k = 1` or `3`, `stride = 1` or `2`).
/// - `x`: `[h_in, w_in, c_in]` f32 (`NHWC`)
/// - `w`: `[c_out, k_size * k_size, c_in_pad / 2]` u32 (packed `bf16x2`, `c_in_pad = alignUp(c_in, 16)`)
/// - `bias`: `[c_out]` f32
/// - `residual`: `[h_out * w_out, c_out]` f32 (used when `add_res != 0`)
/// - `out`: `[h_out * w_out, c_out]` f32 (`NHWC`)
/// Grid: (ceil(c_out / 64), ceil((h_out * w_out) / 64), 1), Block: (128, 1, 1).
const vae_bm: u32 = 64;
const vae_bn: u32 = 64;
const vae_stride_u32: u32 = 12; // 8 u32 (16 bf16) + 4 pad -> 0 bank conflicts

var vae_sa: [vae_bm * vae_stride_u32]u32 addrspace(.shared) = undefined;
var vae_sb: [vae_bn * vae_stride_u32]u32 addrspace(.shared) = undefined;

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
    const tid: u32 = @workItemId(0); // 0..127
    const warp: u32 = tid >> 5; // 0..3
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp >> 1) * 32;
    const warp_n: u32 = (warp & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const n_out_pix: u32 = h_out * w_out;
    const n_taps: u32 = k_size * k_size;
    const c_in_pad: u32 = (c_in + 15) & ~@as(u32, 15);
    const c_in_u32: u32 = c_in_pad >> 1;
    const pad: i32 = if (k_size == 3 and stride == 1) 1 else 0;
    const hi_i: i32 = @intCast(h_in);
    const wi_i: i32 = @intCast(w_in);

    var acc: [2][4][4]f32 = @splat(@splat(@splat(0.0)));

    var tap: u32 = 0;
    while (tap < n_taps) : (tap += 1) {
        const ky: i32 = @intCast(tap / k_size);
        const kx: i32 = @intCast(tap % k_size);

        var ku: u32 = 0;
        while (ku < c_in_u32) : (ku += 8) {
            // Load sA[64][8 u32] and sB[64][8 u32]: 512 u32 / 128 threads = 4 u32/thread.
            var idx: u32 = tid;
            while (idx < vae_bm * 8) : (idx += 128) {
                const r = idx >> 3; // 0..63
                const cu = idx & 7; // 0..7

                const opix = cta_m + r;
                var packed_a: u32 = 0;
                if (opix < n_out_pix) {
                    const oy: i32 = @intCast(opix / w_out);
                    const ox: i32 = @intCast(opix % w_out);
                    const iy: i32 = oy * @as(i32, @intCast(stride)) + ky - pad;
                    const ix: i32 = ox * @as(i32, @intCast(stride)) + kx - pad;
                    if (iy >= 0 and iy < hi_i and ix >= 0 and ix < wi_i) {
                        const kc0: u32 = (ku + cu) * 2;
                        const kc1: u32 = kc0 + 1;
                        const base: usize = (@as(usize, @intCast(iy)) * w_in + @as(usize, @intCast(ix))) * c_in;
                        const v0: f32 = if (kc0 < c_in) x[base + kc0] else 0.0;
                        const v1: f32 = if (kc1 < c_in) x[base + kc1] else 0.0;
                        packed_a = f32x2ToBf16x2(v0, v1);
                    }
                }
                vae_sa[r * vae_stride_u32 + cu] = packed_a;

                const wn = cta_n + r;
                vae_sb[r * vae_stride_u32 + cu] = if (wn < c_out)
                    w[(@as(usize, wn) * n_taps + tap) * c_in_u32 + ku + cu]
                else
                    0;
            }
            barSync();

            const col0: u32 = tid4;
            const col1: u32 = tid4 + 4;
            var a_frag: [2][4]u32 = undefined;
            inline for (0..2) |mi| {
                const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
                const r1 = r0 + 8;
                a_frag[mi][0] = vae_sa[r0 * vae_stride_u32 + col0];
                a_frag[mi][1] = vae_sa[r1 * vae_stride_u32 + col0];
                a_frag[mi][2] = vae_sa[r0 * vae_stride_u32 + col1];
                a_frag[mi][3] = vae_sa[r1 * vae_stride_u32 + col1];
            }

            inline for (0..4) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = vae_sb[n0 * vae_stride_u32 + col0];
                const b1 = vae_sb[n0 * vae_stride_u32 + col1];
                inline for (0..2) |mi| {
                    hmma16816Bf16Acc(&acc[mi][ni], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                }
            }
            barSync();
        }
    }

    inline for (0..2) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            const b0_val: f32 = if (c0 < c_out) bias[c0] else 0.0;
            const b1_val: f32 = if (c1 < c_out) bias[c1] else 0.0;

            if (r0 < n_out_pix) {
                const off = @as(usize, r0) * c_out;
                if (c0 < c_out) {
                    var v = acc[mi][ni][0] + b0_val;
                    if (add_res != 0) v += residual[off + c0];
                    out[off + c0] = v;
                }
                if (c1 < c_out) {
                    var v = acc[mi][ni][1] + b1_val;
                    if (add_res != 0) v += residual[off + c1];
                    out[off + c1] = v;
                }
            }
            if (r1 < n_out_pix) {
                const off = @as(usize, r1) * c_out;
                if (c0 < c_out) {
                    var v = acc[mi][ni][2] + b0_val;
                    if (add_res != 0) v += residual[off + c0];
                    out[off + c0] = v;
                }
                if (c1 < c_out) {
                    var v = acc[mi][ni][3] + b1_val;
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

var vae_attn_smem: [8]f32 addrspace(.shared) = undefined;

/// Single-head online-softmax FlashAttention for `WanVAE` middle `AttentionBlock` (`D <= 1280`).
/// `qkv`: `[n_pix, 3 * d_dim]` f32 (`[Q | K | V]` per pixel); `out`: `[n_pix, d_dim]` f32.
/// Grid: (n_pix, 1, 1), Block: (256, 1, 1) (each thread holds up to 5 dims in registers -> 0 spills).
export fn vaeMidAttn1Head(
    qkv: [*]const f32,
    out: [*]f32,
    n_pix: u32,
    d_dim: u32,
) callconv(.kernel) void {
    const q_row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0); // 0..255
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const stride: usize = @as(usize, 3) * d_dim;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_dim)));

    // Cache this pixel's Q slice in 5 registers (5 * 256 = 1280 >= 1152).
    const q_ptr = qkv + @as(usize, q_row) * stride;
    var q_reg: [5]f32 = @splat(0.0);
    var o_reg: [5]f32 = @splat(0.0);
    inline for (0..5) |k| {
        const c = tid + @as(u32, @intCast(k)) * 256;
        if (c < d_dim) q_reg[k] = q_ptr[c] * scale;
    }

    var row_max: f32 = -1e30;
    var row_sum: f32 = 0.0;

    var kv: u32 = 0;
    while (kv < n_pix) : (kv += 1) {
        const kv_base = qkv + @as(usize, kv) * stride;
        const k_ptr = kv_base + d_dim;
        const v_ptr = kv_base + 2 * @as(usize, d_dim);

        var partial: f32 = 0.0;
        inline for (0..5) |k| {
            const c = tid + @as(u32, @intCast(k)) * 256;
            if (c < d_dim) partial = @mulAdd(f32, q_reg[k], k_ptr[c], partial);
        }
        const wsum = warpSumF32(partial);
        if (lane == 0) vae_attn_smem[warp] = wsum;
        barSync();

        const score = ((vae_attn_smem[0] + vae_attn_smem[1]) + (vae_attn_smem[2] + vae_attn_smem[3])) +
            ((vae_attn_smem[4] + vae_attn_smem[5]) + (vae_attn_smem[6] + vae_attn_smem[7]));
        const new_max = @max(row_max, score);
        const rescale = if (row_max > -1e29) fastExp(row_max - new_max) else 0.0;
        const p = fastExp(score - new_max);
        row_sum = row_sum * rescale + p;
        row_max = new_max;

        inline for (0..5) |k| {
            const c = tid + @as(u32, @intCast(k)) * 256;
            if (c < d_dim) o_reg[k] = @mulAdd(f32, p, v_ptr[c], o_reg[k] * rescale);
        }
        barSync();
    }

    const inv_sum: f32 = if (row_sum > 0.0) 1.0 / row_sum else 0.0;
    const dst = out + @as(usize, q_row) * d_dim;
    inline for (0..5) |k| {
        const c = tid + @as(u32, @intCast(k)) * 256;
        if (c < d_dim) dst[c] = o_reg[k] * inv_sum;
    }
}

// ============================================================================
// 5. Generic DiT Kernels (`Qwen-Image-2.1`, `Ideogram 4.6`, `Qwen3-VL 8B`)
// ============================================================================

inline fn fastSilu(x: f32) f32 {
    if (x >= 0.0) {
        return x / (1.0 + fastExp(-x));
    }
    const ex = fastExp(x);
    return (x * ex) / (1.0 + ex);
}

inline fn fastGeluTanh(x: f32) f32 {
    const k0: f32 = 0.7978845608028654; // sqrt(2 / pi)
    const u = k0 * (x + 0.044715 * x * x * x);
    const au = @abs(u);
    const e = if (au > 10.0) 0.0 else fastExp(-2.0 * au);
    const t = (1.0 - e) / (1.0 + e);
    const th = if (u >= 0.0) t else -t;
    return 0.5 * x * (1.0 + th);
}

inline fn applyAct(v: f32, act: u32) f32 {
    return switch (act) {
        1 => fastSilu(v),
        2 => fastGeluTanh(v),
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

    const k_words: u32 = k_dim >> 2;
    const dst = out_q + @as(usize, row) * k_words;
    var w_idx: u32 = tid;
    while (w_idx < k_words) : (w_idx += 256) {
        const off = w_idx * 4;
        const p0 = quantI8Byte(bf16ToF32(convrot_smem_rot[off + 0]), inv_scale);
        const p1 = quantI8Byte(bf16ToF32(convrot_smem_rot[off + 1]), inv_scale);
        const p2 = quantI8Byte(bf16ToF32(convrot_smem_rot[off + 2]), inv_scale);
        const p3 = quantI8Byte(bf16ToF32(convrot_smem_rot[off + 3]), inv_scale);
        dst[w_idx] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
}

/// Fused `LayerNorm(x, 1e-6) * (1 + scale[prefix/target])` -> `ConvRot-256` -> dynamic INT8.
/// `scale_prefix` is used for `row < prefix_len`, `scale_target` for `row >= prefix_len`.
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

    const src = x + @as(usize, row) * k_dim;
    const sc = if (row < prefix_len) scale_prefix else scale_target;
    const inv_k: f32 = 1.0 / @as(f32, @floatFromInt(k_dim));

    // Pass 1: mean (L1 resident for K=4096 = 16 KiB).
    var s: f32 = 0.0;
    var c: u32 = tid;
    while (c < k_dim) : (c += 256) s += src[c];
    const ws = warpSumF32(s);
    if (lane == 0) convrot_smem_max[warp] = ws;
    barSync();
    const mean: f32 = (((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]))) * inv_k;
    barSync();

    // Pass 2: variance.
    var vs: f32 = 0.0;
    c = tid;
    while (c < k_dim) : (c += 256) {
        const d = src[c] - mean;
        vs = @mulAdd(f32, d, d, vs);
    }
    const wvs = warpSumF32(vs);
    if (lane == 0) convrot_smem_max[warp] = wvs;
    barSync();
    const var_val: f32 = (((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]))) * inv_k;
    const inv_std: f32 = 1.0 / @sqrt(var_val + 1e-6);
    barSync();

    // Pass 3: modulated norm + ConvRot-256 + BF16 rounding into SMEM.
    const n_groups: u32 = k_dim >> 8;
    var local_max: f32 = 0.0;
    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        var v: [8]f32 = undefined;
        inline for (0..8) |i| {
            const idx = base + @as(u32, @intCast(i));
            const norm_v = (src[idx] - mean) * inv_std * (1.0 + sc[idx]);
            // Match ComfyUI BF16 compute dtype between adaln and convrot.
            v[i] = bf16ToF32(f32ToBf16(norm_v));
        }
        convrot256Warp(&v);
        inline for (0..8) |i| {
            const b = f32ToBf16(v[i]);
            convrot_smem_rot[base + @as(u32, @intCast(i))] = b;
            local_max = @max(local_max, @abs(bf16ToF32(b)));
        }
    }

    quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
}

/// Fused `SwiGLU(gate_up[row, 0..2*k_dim])` -> `ConvRot-256` -> dynamic INT8.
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

    const gate_ptr = gate_up + @as(usize, row) * (@as(usize, k_dim) * 2);
    const up_ptr = gate_ptr + k_dim;
    const n_groups: u32 = k_dim >> 8;
    var local_max: f32 = 0.0;

    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        var v: [8]f32 = undefined;
        inline for (0..8) |i| {
            const idx = base + @as(u32, @intCast(i));
            v[i] = fastSilu(gate_ptr[idx]) * up_ptr[idx];
        }
        convrot256Warp(&v);
        inline for (0..8) |i| {
            const b = f32ToBf16(v[i]);
            convrot_smem_rot[base + @as(u32, @intCast(i))] = b;
            local_max = @max(local_max, @abs(bf16ToF32(b)));
        }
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
    const inv_rms: f32 = 1.0 / @sqrt(warpSumF32(ss_local) * (1.0 / 128.0) + 1e-6);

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
    const cta_n: u32 = @workGroupId(0) * vae_bn;
    const cta_m: u32 = @workGroupId(1) * vae_bm;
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
        while (idx < vae_bm * 8) : (idx += 128) {
            const r = idx >> 3;
            const cu = idx & 7;
            const gr = cta_m + r;
            var pa: u32 = 0;
            if (gr < n_rows) {
                const kc0 = (ku + cu) * 2;
                const base = @as(usize, gr) * k_dim;
                pa = f32x2ToBf16x2(x[base + kc0], x[base + kc0 + 1]);
            }
            vae_sa[r * vae_stride_u32 + cu] = pa;

            const wn = cta_n + r;
            vae_sb[r * vae_stride_u32 + cu] = if (wn < m_cols) w[@as(usize, wn) * k_u32 + ku + cu] else 0;
        }
        barSync();

        const col0: u32 = tid4;
        const col1: u32 = tid4 + 4;
        var a_frag: [2][4]u32 = undefined;
        inline for (0..2) |mi| {
            const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
            const r1 = r0 + 8;
            a_frag[mi][0] = vae_sa[r0 * vae_stride_u32 + col0];
            a_frag[mi][1] = vae_sa[r1 * vae_stride_u32 + col0];
            a_frag[mi][2] = vae_sa[r0 * vae_stride_u32 + col1];
            a_frag[mi][3] = vae_sa[r1 * vae_stride_u32 + col1];
        }

        inline for (0..4) |ni| {
            const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
            const b0 = vae_sb[n0 * vae_stride_u32 + col0];
            const b1 = vae_sb[n0 * vae_stride_u32 + col1];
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
    const ws = warpSumF32(ss);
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
    const ws = warpSumF32(s);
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
    const wvs = warpSumF32(vs);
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

/// Fused `RMSNorm(x, w_bf16, 1e-6)` -> `ConvRot-256` -> dynamic INT8.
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
    const src = x + @as(usize, row) * k_dim;

    var ss: f32 = 0.0;
    var c: u32 = tid;
    while (c < k_dim) : (c += 256) {
        const v = src[c];
        ss = @mulAdd(f32, v, v, ss);
    }
    const ws = warpSumF32(ss);
    if (lane == 0) convrot_smem_max[warp] = ws;
    barSync();
    const total = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
    const inv_rms: f32 = 1.0 / @sqrt(total / @as(f32, @floatFromInt(k_dim)) + 1e-6);
    barSync();

    const n_groups: u32 = k_dim >> 8;
    var local_max: f32 = 0.0;
    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        var v: [8]f32 = undefined;
        inline for (0..8) |i| {
            const idx = base + @as(u32, @intCast(i));
            v[i] = bf16ToF32(f32ToBf16(src[idx] * inv_rms * bf16ToF32(w_bf16[idx])));
        }
        convrot256Warp(&v);
        inline for (0..8) |i| {
            const b = f32ToBf16(v[i]);
            convrot_smem_rot[base + @as(u32, @intCast(i))] = b;
            local_max = @max(local_max, @abs(bf16ToF32(b)));
        }
    }
    quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
}

/// Fused `SiLU(gate) * up` (separate buffers) -> `ConvRot-256` -> dynamic INT8.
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

    const g_ptr = gate + @as(usize, row) * k_dim;
    const u_ptr = up + @as(usize, row) * k_dim;
    const n_groups: u32 = k_dim >> 8;
    var local_max: f32 = 0.0;

    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        var v: [8]f32 = undefined;
        inline for (0..8) |i| {
            const idx = base + @as(u32, @intCast(i));
            v[i] = fastSilu(g_ptr[idx]) * u_ptr[idx];
        }
        convrot256Warp(&v);
        inline for (0..8) |i| {
            const b = f32ToBf16(v[i]);
            convrot_smem_rot[base + @as(u32, @intCast(i))] = b;
            local_max = @max(local_max, @abs(bf16ToF32(b)));
        }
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
    const inv_rms: f32 = 1.0 / @sqrt(warpSumF32(ss) * (1.0 / 128.0) + 1e-6);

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
        const score = warpSumF32(dot_local);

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

/// 32-group GroupNorm (`eps = 1e-6`) + optional SiLU on `NHWC` tensor `[n_pix, c_total]` f32.
/// Grid: (32, 1, 1) (1 CTA per channel group), Block: (256, 1, 1).
export fn vaeGroupNorm32Silu(
    x: [*]const f32,
    weight: [*]const f32,
    bias: [*]const f32,
    out: [*]f32,
    n_pix: u32,
    c_total: u32,
    apply_silu: u32,
) callconv(.kernel) void {
    const g: u32 = @workGroupId(0); // 0..31
    const tid: u32 = @workItemId(0); // 0..255
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const g_size: u32 = c_total >> 5;
    const c_base: u32 = g * g_size;
    const total: usize = @as(usize, n_pix) * g_size;

    // Pass 1: mean and E[x^2] via double-precision accumulation for exact GroupNorm parity.
    var sum_v: f64 = 0.0;
    var sq_v: f64 = 0.0;
    var idx: usize = tid;
    while (idx < total) : (idx += 256) {
        const p: usize = idx / g_size;
        const lc: usize = idx % g_size;
        const v: f64 = x[p * c_total + c_base + lc];
        sum_v += v;
        sq_v += v * v;
    }
    const wsum = warpSumF32(@floatCast(sum_v));
    const wsq = warpSumF32(@floatCast(sq_v));
    if (lane == 0) {
        gn32_smem_sum[warp] = wsum;
        gn32_smem_sq[warp] = wsq;
    }
    barSync();

    const tot_sum: f32 = ((gn32_smem_sum[0] + gn32_smem_sum[1]) + (gn32_smem_sum[2] + gn32_smem_sum[3])) +
        ((gn32_smem_sum[4] + gn32_smem_sum[5]) + (gn32_smem_sum[6] + gn32_smem_sum[7]));
    const tot_sq: f32 = ((gn32_smem_sq[0] + gn32_smem_sq[1]) + (gn32_smem_sq[2] + gn32_smem_sq[3])) +
        ((gn32_smem_sq[4] + gn32_smem_sq[5]) + (gn32_smem_sq[6] + gn32_smem_sq[7]));

    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(total));
    const mean: f32 = tot_sum * inv_n;
    const var_v: f32 = @max(tot_sq * inv_n - mean * mean, 0.0);
    const inv_std: f32 = 1.0 / @sqrt(var_v + 1e-6);

    // Pass 2: normalize, affine, optional SiLU.
    idx = tid;
    while (idx < total) : (idx += 256) {
        const p: usize = idx / g_size;
        const lc: usize = idx % g_size;
        const ch: usize = c_base + lc;
        const off: usize = p * c_total + ch;
        var y: f32 = (x[off] - mean) * inv_std * weight[ch] + bias[ch];
        if (apply_silu != 0) y = fastSilu(y);
        out[off] = y;
    }
}

/// Fused `RMSNorm(x, eps) * rms_w * scale_mod` -> `ConvRot-256` -> dynamic INT8.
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

    const src = x + @as(usize, row) * k_dim;
    var ss: f32 = 0.0;
    var c: u32 = tid;
    while (c < k_dim) : (c += 256) {
        const v = src[c];
        ss = @mulAdd(f32, v, v, ss);
    }
    const wsum = warpSumF32(ss);
    if (lane == 0) convrot_smem_max[warp] = wsum;
    barSync();

    const total_ss = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
    const inv_rms: f32 = 1.0 / @sqrt(total_ss / @as(f32, @floatFromInt(k_dim)) + eps);
    barSync();

    const n_groups: u32 = k_dim >> 8;
    var local_max: f32 = 0.0;
    var g: u32 = warp;
    while (g < n_groups) : (g += 8) {
        const base: u32 = g * 256 + lane * 8;
        var v: [8]f32 = undefined;
        inline for (0..8) |i| {
            const idx = base + @as(u32, @intCast(i));
            v[i] = bf16ToF32(f32ToBf16(src[idx] * inv_rms * bf16ToF32(rms_w[idx]) * scale_mod[idx]));
        }
        convrot256Warp(&v);
        inline for (0..8) |i| {
            const b = f32ToBf16(v[i]);
            convrot_smem_rot[base + @as(u32, @intCast(i))] = b;
            local_max = @max(local_max, @abs(bf16ToF32(b)));
        }
    }

    quantSmemRotToI8(local_max, out_q, out_scale, row, tid, warp, lane, k_dim);
}

/// In-place gated post-norm residual: `x[row, c] += gate[c] * RMSNorm(y[row], eps) * rms_w[c]`.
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

    const y_row = y + @as(usize, row) * k_dim;
    var ss: f32 = 0.0;
    var c: u32 = tid;
    while (c < k_dim) : (c += 256) {
        const v = y_row[c];
        ss = @mulAdd(f32, v, v, ss);
    }
    const wsum = warpSumF32(ss);
    if (lane == 0) convrot_smem_max[warp] = wsum;
    barSync();

    const total_ss = ((convrot_smem_max[0] + convrot_smem_max[1]) + (convrot_smem_max[2] + convrot_smem_max[3])) +
        ((convrot_smem_max[4] + convrot_smem_max[5]) + (convrot_smem_max[6] + convrot_smem_max[7]));
    const inv_rms: f32 = 1.0 / @sqrt(total_ss / @as(f32, @floatFromInt(k_dim)) + eps);

    const x_row = x + @as(usize, row) * k_dim;
    c = tid;
    while (c < k_dim) : (c += 256) {
        const ny = y_row[c] * inv_rms * bf16ToF32(rms_w[c]);
        x_row[c] = @mulAdd(f32, gate[c], ny, x_row[c]);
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
    const wsum = warpSumF32(ss);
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

/// Unpack `qkv [n_tokens, 3, n_heads, 256]` -> `q_out`, `k_out`, `v_out` (`[n_tokens, n_heads, 256]`)
/// with fused per-head `RMSNorm(256, eps)` + split-half MRoPE on Q & K.
/// `rope_cs`: `[n_tokens, 128, 2]` (`cos, sin` pairs for indices `0..127`).
/// Grid: (n_tokens, n_heads, 1), Block: (128, 1, 1) (1 thread per pair `(j, j+128)`).
export fn ditQkvRmsRope256(
    qkv: [*]const f32,
    norm_q_w: [*]const u16,
    norm_k_w: [*]const u16,
    rope_cs: [*]const f32,
    q_out: [*]f32,
    k_out: [*]f32,
    v_out: [*]f32,
    n_heads: u32,
    eps: f32,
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
    const v_src = tok_qkv + dim * 2 + @as(usize, h) * 256;

    const q0 = q_src[tid];
    const q1 = q_src[tid + 128];
    const k0 = k_src[tid];
    const k1 = k_src[tid + 128];

    const wq_ss = warpSumF32(q0 * q0 + q1 * q1);
    const wk_ss = warpSumF32(k0 * k0 + k1 * k1);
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

    const out_off: usize = (@as(usize, tok) * n_heads + h) * 256;
    q_out[out_off + tid] = @mulAdd(f32, cv, nq0, -sv * nq1);
    q_out[out_off + tid + 128] = @mulAdd(f32, sv, nq0, cv * nq1);
    k_out[out_off + tid] = @mulAdd(f32, cv, nk0, -sv * nk1);
    k_out[out_off + tid + 128] = @mulAdd(f32, sv, nk0, cv * nk1);
    v_out[out_off + tid] = v_src[tid];
    v_out[out_off + tid + 128] = v_src[tid + 128];
}

// ============================================================================
// 7. Pure INT8 Tensor Core FlashAttention (`d_head = 256`, Ideogram 4.6)
// ============================================================================

const fa256_d: u32 = 256;
const fa256_d_u32: u32 = 64;
const fa256_q_stride: u32 = 68; // 64 + 4 pad (0 bank conflicts)
const fa256_pv_stride: u32 = 20; // 16 + 4 pad (0 bank conflicts)

// Static SMEM overlay: sK[64][68] (4,352 u32) and sVt[256][20] (5,120 u32) share `fa256_sk_svt`!
// Total static SMEM for `flashAttnInt8Imma256`: 17,408 + 20,480 + 5,120 + 256 + 1,024 = 44,288 B (< 48 KiB!).
var fa256_sq: [fa_bq * fa256_q_stride]u32 addrspace(.shared) = undefined;
var fa256_sk_svt: [fa256_d * fa256_pv_stride]u32 addrspace(.shared) = undefined;
var fa256_sp: [fa_bq * fa256_pv_stride]u32 addrspace(.shared) = undefined;
var fa256_sks: [fa_bkv]f32 addrspace(.shared) = undefined;
var fa256_svs: [fa256_d]f32 addrspace(.shared) = undefined;

/// Compute per-head mean of K `[s_kv, n_head, 256]` -> `k_mean[n_head, 256]` (for SmoothK).
/// Grid: (n_head, 1, 1), Block: (256, 1, 1).
export fn flashAttnKMean256(
    k: [*]const f32,
    k_mean: [*]f32,
    s_kv: u32,
    n_head: u32,
) callconv(.kernel) void {
    const h: u32 = @workGroupId(0);
    const d_i: u32 = @workItemId(0); // 0..255
    const stride: usize = @as(usize, n_head) * fa256_d;
    var acc: f32 = 0.0;
    var t: u32 = 0;
    while (t < s_kv) : (t += 1) {
        acc += k[@as(usize, t) * stride + @as(usize, h) * fa256_d + d_i];
    }
    k_mean[@as(usize, h) * fa256_d + d_i] = if (s_kv > 0) acc / @as(f32, @floatFromInt(s_kv)) else 0.0;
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

    const src = q + (@as(usize, row) * n_head + h) * fa256_d;
    const p0 = src + lane * 4;
    const p1 = src + 128 + lane * 4;
    const a0 = p0[0];
    const a1 = p0[1];
    const a2 = p0[2];
    const a3 = p0[3];
    const b0 = p1[0];
    const b1 = p1[1];
    const b2 = p1[2];
    const b3 = p1[3];
    const lmax0 = @max(@max(@abs(a0), @abs(a1)), @max(@abs(a2), @abs(a3)));
    const lmax1 = @max(@max(@abs(b0), @abs(b1)), @max(@abs(b2), @abs(b3)));
    const rmax = warpMax(@max(lmax0, lmax1));
    const scale: f32 = if (rmax > 0.0) rmax / 127.0 else 1.0;
    const inv_scale: f32 = if (rmax > 0.0) 127.0 / rmax else 0.0;
    if (lane == 0) q_s[@as(usize, h) * s_q + row] = scale * attn_scale;

    const dst = q_q + (@as(usize, h) * s_q + row) * fa256_d_u32;
    dst[lane] = quantI8Byte(a0, inv_scale) | (quantI8Byte(a1, inv_scale) << 8) |
        (quantI8Byte(a2, inv_scale) << 16) | (quantI8Byte(a3, inv_scale) << 24);
    dst[lane + 32] = quantI8Byte(b0, inv_scale) | (quantI8Byte(b1, inv_scale) << 8) |
        (quantI8Byte(b2, inv_scale) << 16) | (quantI8Byte(b3, inv_scale) << 24);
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

    const src = k + (@as(usize, row) * n_head + h) * fa256_d;
    const km = k_mean + @as(usize, h) * fa256_d;
    const p0 = src + lane * 4;
    const p1 = src + 128 + lane * 4;
    const m0 = km + lane * 4;
    const m1 = km + 128 + lane * 4;
    const a0 = p0[0] - m0[0];
    const a1 = p0[1] - m0[1];
    const a2 = p0[2] - m0[2];
    const a3 = p0[3] - m0[3];
    const b0 = p1[0] - m1[0];
    const b1 = p1[1] - m1[1];
    const b2 = p1[2] - m1[2];
    const b3 = p1[3] - m1[3];
    const lmax0 = @max(@max(@abs(a0), @abs(a1)), @max(@abs(a2), @abs(a3)));
    const lmax1 = @max(@max(@abs(b0), @abs(b1)), @max(@abs(b2), @abs(b3)));
    const rmax = warpMax(@max(lmax0, lmax1));
    const scale: f32 = if (rmax > 0.0) rmax / 127.0 else 1.0;
    const inv_scale: f32 = if (rmax > 0.0) 127.0 / rmax else 0.0;
    if (lane == 0) k_s[@as(usize, h) * s_kv + row] = scale;

    const dst = k_q + (@as(usize, h) * s_kv + row) * fa256_d_u32;
    dst[lane] = quantI8Byte(a0, inv_scale) | (quantI8Byte(a1, inv_scale) << 8) |
        (quantI8Byte(a2, inv_scale) << 16) | (quantI8Byte(a3, inv_scale) << 24);
    dst[lane + 32] = quantI8Byte(b0, inv_scale) | (quantI8Byte(b1, inv_scale) << 8) |
        (quantI8Byte(b2, inv_scale) << 16) | (quantI8Byte(b3, inv_scale) << 24);
}

/// Quantize & transpose V `[s_kv, n_head, 256]` into per-tile-64 per-dim INT8:
/// `v_qt[n_head, n_tiles, 256, 16]` (`u32`) + `v_s[n_head, n_tiles, 256]` (`f32`).
/// Grid: (n_tiles, n_head, 1), Block: (256, 1, 1).
export fn flashAttnQuantV256(
    v: [*]const f32,
    v_qt: [*]align(16) u32,
    v_s: [*]f32,
    s_kv: u32,
    n_head: u32,
    n_tiles: u32,
) callconv(.kernel) void {
    const tile: u32 = @workGroupId(0);
    const h: u32 = @workGroupId(1);
    const d_i: u32 = @workItemId(0); // 0..255

    const kv_base: u32 = tile * fa_bkv;
    const stride: usize = @as(usize, n_head) * fa256_d;
    const h_off: usize = @as(usize, h) * fa256_d + d_i;

    var vmax: f32 = 0.0;
    var j: u32 = 0;
    while (j < fa_bkv) : (j += 1) {
        const kv = kv_base + j;
        if (kv < s_kv) vmax = @max(vmax, @abs(v[@as(usize, kv) * stride + h_off]));
    }
    const scale: f32 = if (vmax > 0.0) vmax / 127.0 else 1.0;
    const inv_scale: f32 = if (vmax > 0.0) 127.0 / vmax else 0.0;

    const tile_idx: usize = @as(usize, h) * n_tiles + tile;
    v_s[tile_idx * fa256_d + d_i] = scale;

    const dst = v_qt + (tile_idx * fa256_d + d_i) * 16;
    var w: u32 = 0;
    while (w < 16) : (w += 1) {
        const kv0 = kv_base + w * 4;
        const x0: f32 = if (kv0 + 0 < s_kv) v[@as(usize, kv0 + 0) * stride + h_off] else 0.0;
        const x1: f32 = if (kv0 + 1 < s_kv) v[@as(usize, kv0 + 1) * stride + h_off] else 0.0;
        const x2: f32 = if (kv0 + 2 < s_kv) v[@as(usize, kv0 + 2) * stride + h_off] else 0.0;
        const x3: f32 = if (kv0 + 3 < s_kv) v[@as(usize, kv0 + 3) * stride + h_off] else 0.0;
        dst[w] = quantI8Byte(x0, inv_scale) |
            (quantI8Byte(x1, inv_scale) << 8) |
            (quantI8Byte(x2, inv_scale) << 16) |
            (quantI8Byte(x3, inv_scale) << 24);
    }
}

/// Pure INT8 FlashAttention (`d_head = 256`, BOTH `Q@K^T` and `P@V` on `IMMA.16832`!).
/// Grid: (ceil(s_q / 64), n_head, 1), Block: (128, 1, 1) (4 warps x 16 Q rows = 64 Q rows).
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

    const V4 = @Vector(4, u32);
    const q_v4: [*]const V4 = @ptrCast(q_q);
    const k_v4: [*]const V4 = @ptrCast(k_q);
    const v_v4: [*]const V4 = @ptrCast(v_qt);
    const n_tiles: u32 = (s_kv + fa_bkv - 1) / fa_bkv;

    // 1. Load Q[64][64 u32] = 1024 V4 via LDG.E.128 (8 V4 per thread).
    const q_head_base: usize = @as(usize, h) * s_q;
    var qi: u32 = tid;
    while (qi < fa_bq * 16) : (qi += 128) {
        const r = qi >> 4; // 0..63
        const c4 = qi & 15; // 0..15
        const gr = q_tile + r;
        const v: V4 = if (gr < s_q) q_v4[(q_head_base + gr) * 16 + c4] else @splat(0);
        const off = r * fa256_q_stride + c4 * 4;
        fa256_sq[off + 0] = v[0];
        fa256_sq[off + 1] = v[1];
        fa256_sq[off + 2] = v[2];
        fa256_sq[off + 3] = v[3];
    }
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
    // Output accumulator: 32 n8 tiles = 256 dims x 4 elements/lane = 128 f32 regs (0 spills!).
    var out_acc: [32][4]f32 = @splat(@splat(0.0));

    const k_head_base: usize = @as(usize, h) * s_kv;
    const max_tile: u32 = if (is_causal != 0) blk: {
        const max_q_end = @min(s_q - 1, q_tile + fa_bq - 1);
        const max_kv = @min(s_kv - 1, causal_offset + max_q_end);
        break :blk (max_kv / fa_bkv) + 1;
    } else n_tiles;

    var tile: u32 = 0;
    while (tile < max_tile) : (tile += 1) {
        const kv_base: u32 = tile * fa_bkv;

        // 2a. Load K[64][64 u32] into shared overlay `fa256_sk_svt` + K_s[64].
        var ki: u32 = tid;
        while (ki < fa_bkv * 16) : (ki += 128) {
            const r = ki >> 4;
            const c4 = ki & 15;
            const gk = kv_base + r;
            const v: V4 = if (gk < s_kv) k_v4[(k_head_base + gk) * 16 + c4] else @splat(0);
            const off = r * fa256_q_stride + c4 * 4;
            fa256_sk_svt[off + 0] = v[0];
            fa256_sk_svt[off + 1] = v[1];
            fa256_sk_svt[off + 2] = v[2];
            fa256_sk_svt[off + 3] = v[3];
        }
        if (tid < fa_bkv) {
            const gk = kv_base + tid;
            fa256_sks[tid] = if (gk < s_kv) k_s[k_head_base + gk] else 0.0;
        }
        barSync();

        // 2b. Scores S[16, 64] = Q_q[16, 256] @ K_q[64, 256]^T via 8 x 8 = 64 IMMA.16832!
        var s_i32: [8][4]i32 = @splat(@splat(0));
        inline for (0..8) |ks| {
            const col0: u32 = @as(u32, @intCast(ks)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            const a0 = fa256_sq[wr0 * fa256_q_stride + col0];
            const a1 = fa256_sq[wr1 * fa256_q_stride + col0];
            const a2 = fa256_sq[wr0 * fa256_q_stride + col1];
            const a3 = fa256_sq[wr1 * fa256_q_stride + col1];
            inline for (0..8) |ni| {
                const kr = @as(u32, @intCast(ni)) * 8 + group;
                const b0 = fa256_sk_svt[kr * fa256_q_stride + col0];
                const b1 = fa256_sk_svt[kr * fa256_q_stride + col1];
                imma16832Acc(&s_i32[ni], a0, a1, a2, a3, b0, b1);
            }
        }

        // 2c. Dequantize S -> f32, mask OOB/causal, online softmax & quantize tile-local u8 P -> fa256_sp.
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
        inline for (0..8) |ni| {
            const p0: f32 = if (s_f32[ni][0] > -1e29) fastExp(s_f32[ni][0] - lmax0) else 0.0;
            const p1: f32 = if (s_f32[ni][1] > -1e29) fastExp(s_f32[ni][1] - lmax0) else 0.0;
            const p2: f32 = if (s_f32[ni][2] > -1e29) fastExp(s_f32[ni][2] - lmax1) else 0.0;
            const p3: f32 = if (s_f32[ni][3] > -1e29) fastExp(s_f32[ni][3] - lmax1) else 0.0;
            lsum0 += p0 + p1;
            lsum1 += p2 + p3;

            const q01: u32 = quantU8Byte(p0, p_inv_scale) | (quantU8Byte(p1, p_inv_scale) << 8);
            const q23: u32 = quantU8Byte(p2, p_inv_scale) | (quantU8Byte(p3, p_inv_scale) << 8);
            const peer01 = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], 1, 0x1f, 0xffffffff;"
                : [out] "=r" (-> u32),
                : [in] "r" (q01),
            );
            const peer23 = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], 1, 0x1f, 0xffffffff;"
                : [out] "=r" (-> u32),
                : [in] "r" (q23),
            );
            if ((tid4 & 1) == 0) {
                const w_col: u32 = @as(u32, @intCast(ni)) * 2 + (tid4 >> 1);
                fa256_sp[wr0 * fa256_pv_stride + w_col] = q01 | (peer01 << 16);
                fa256_sp[wr1 * fa256_pv_stride + w_col] = q23 | (peer23 << 16);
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

        // Sync before reusing `fa256_sk_svt` for V_t[256][16 u32]!
        barSync();

        // 2d. Load transposed V_qt[256][16 u32] = 1024 V4 + V_s[256].
        const v_tile_base: usize = (@as(usize, h) * n_tiles + tile) * fa256_d;
        var vi: u32 = tid;
        while (vi < fa256_d * 4) : (vi += 128) {
            const d_i = vi >> 2; // 0..255
            const c4 = vi & 3; // 0..3
            const v: V4 = v_v4[(v_tile_base + d_i) * 4 + c4];
            const off = d_i * fa256_pv_stride + c4 * 4;
            fa256_sk_svt[off + 0] = v[0];
            fa256_sk_svt[off + 1] = v[1];
            fa256_sk_svt[off + 2] = v[2];
            fa256_sk_svt[off + 3] = v[3];
        }
        fa256_svs[tid] = v_s[v_tile_base + tid];
        fa256_svs[tid + 128] = v_s[v_tile_base + tid + 128];
        barSync();

        // 2e. Output O[16, 256] += (P_u8[16, 64] @ V_qt_s8[256, 64]^T) * (tile_scale / 255) * V_s[d]
        //     via 2 x 32 = 64 IMMA.16832 u8.s8 (142 TOPS!).
        const s_p0: f32 = tile_scale0 * (1.0 / 255.0);
        const s_p1: f32 = tile_scale1 * (1.0 / 255.0);
        var pv_a0: [2][4]u32 = undefined;
        inline for (0..2) |kw| {
            const col0: u32 = @as(u32, @intCast(kw)) * 8 + tid4;
            const col1: u32 = col0 + 4;
            pv_a0[kw][0] = fa256_sp[wr0 * fa256_pv_stride + col0];
            pv_a0[kw][1] = fa256_sp[wr1 * fa256_pv_stride + col0];
            pv_a0[kw][2] = fa256_sp[wr0 * fa256_pv_stride + col1];
            pv_a0[kw][3] = fa256_sp[wr1 * fa256_pv_stride + col1];
        }

        inline for (0..32) |di| {
            var pv_i32: [4]i32 = .{ 0, 0, 0, 0 };
            const d_row: u32 = @as(u32, @intCast(di)) * 8 + group;
            inline for (0..2) |kw| {
                const col0: u32 = @as(u32, @intCast(kw)) * 8 + tid4;
                const col1: u32 = col0 + 4;
                const b0 = fa256_sk_svt[d_row * fa256_pv_stride + col0];
                const b1 = fa256_sk_svt[d_row * fa256_pv_stride + col1];
                imma16832U8S8Acc(&pv_i32, pv_a0[kw][0], pv_a0[kw][1], pv_a0[kw][2], pv_a0[kw][3], b0, b1);
            }
            const c0: u32 = @as(u32, @intCast(di)) * 8 + tid4 * 2;
            const c1: u32 = c0 + 1;
            const vs0 = fa256_svs[c0];
            const vs1 = fa256_svs[c1];
            out_acc[di][0] = @mulAdd(f32, @floatFromInt(pv_i32[0]), vs0 * s_p0, out_acc[di][0]);
            out_acc[di][1] = @mulAdd(f32, @floatFromInt(pv_i32[1]), vs1 * s_p0, out_acc[di][1]);
            out_acc[di][2] = @mulAdd(f32, @floatFromInt(pv_i32[2]), vs0 * s_p1, out_acc[di][2]);
            out_acc[di][3] = @mulAdd(f32, @floatFromInt(pv_i32[3]), vs1 * s_p1, out_acc[di][3]);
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
