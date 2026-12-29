//! Comptime-parameterized `sm_86` `IMMA.16832` INT8 Tensor Core GEMM tiles
//! (`Q8_0`, OCP `MXFP4`) with exact 32-element block scaling and optional
//! activation epilogues (`#124`).
//!
//! Shared between LLM model blocks and auxiliary NVPTX engines (`nemochonk`,
//! `vision`, future models). All GPU-only primitives compile cleanly on host
//! with exact CPU twins for unit testing.

const std = @import("std");
const builtin = @import("builtin");

/// Four `i32` output registers produced by one `mma.sync.aligned.m16n8k32` warp instruction.
pub const ImmaOut = struct {
    /// Accumulator fragment element `(r0, c0)`.
    d0: i32,
    /// Accumulator fragment element `(r0, c1)`.
    d1: i32,
    /// Accumulator fragment element `(r1, c0)`.
    d2: i32,
    /// Accumulator fragment element `(r1, c1)`.
    d3: i32,
};

/// Compile-time tile geometry for `Q8_0` `IMMA.16832` GEMM (`BM in {32, 64}, BN = 64, BK = 64`).
pub const Q8GemmConfig = struct {
    /// M tile height (`32` for `n_tok <= 32`, `64` for `n_tok > 32`).
    bm: u32,
    /// N tile width (fixed `64` = 4 warps × `2×2` warp layout).
    bn: u32 = 64,
    /// Padded SMEM row stride in `u32` words (`16` data + `4` padding = `0` bank conflicts).
    stride_u32: u32 = 20,
};

/// Compile-time tile geometry for native GGUF `Q4_K` `IMMA.16832` GEMM (`BM in {16, 64}, BN = 64, BK = 64`).
pub const Q4kGemmConfig = struct {
    /// M tile height (`16` for speculative verify/draft `2 <= n_tok <= 16`, `64` for prefill `n_tok > 16`).
    bm: u32,
    /// N tile width (fixed `64`).
    bn: u32 = 64,
    /// Padded SMEM row stride in `u32` words (`16` data + `4` padding = `0` bank conflicts).
    stride_u32: u32 = 20,
    /// True when caller provides precomputed `Q8_1` block sums `x_sum`; false computes `sum(x_q8) * x_sc` inline.
    has_x_sum: bool = true,
};

/// Compile-time geometry for `BM = 32, BN = 64, BK = 64` OCP `MXFP4` `IMMA.16832` tiles.
pub const Mxfp4TileConfig = struct {
    /// Inner contraction dimension `K` (must be a multiple of `64`).
    k_cols: u32,
    /// N tile width (`64`).
    bn: u32 = 64,
    /// Padded SMEM row stride in `u32` words (`20` = `16 + 4` padding).
    stride_u32: u32 = 20,
    /// When `true`, activation rows are gathered via `smem_rows[0..32]` instead of `row_base + r`.
    indirect_rows: bool = false,
};

/// Compile-time geometry for `BM = 32, BN = 64, BK = 64` Gauss8D-i8-63 (`g8i8`) `IMMA.16832` tiles.
pub const G8i8TileConfig = struct {
    /// Inner contraction dimension `K` (must be a multiple of `256`).
    k_cols: u32,
    /// N tile width (`64`).
    bn: u32 = 64,
    /// Padded SMEM row stride in `u32` words (`20` = `16 + 4` padding).
    stride_u32: u32 = 20,
    /// When `true`, activation rows are gathered via `smem_rows[0..32]` instead of `row_base + r`.
    indirect_rows: bool = false,
};

inline fn barSync() void {
    if (comptime builtin.cpu.arch == .nvptx64) {
        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
    }
}

inline fn f16ToF32(bits: u16) f32 {
    return @as(f32, @as(f16, @bitCast(bits)));
}

/// Signed 4-way 8-bit dot product accumulate (`dp4a.s32.s32` on `sm_86`, exact CPU twin on host).
pub inline fn dp4a(a: u32, b: u32, acc: i32) i32 {
    if (comptime builtin.cpu.arch == .nvptx64) {
        return asm ("dp4a.s32.s32 %[out], %[a], %[b], %[c];"
            : [out] "=r" (-> i32),
            : [a] "r" (a),
              [b] "r" (b),
              [c] "r" (acc),
        );
    }
    var sum: i32 = acc;
    inline for (0..4) |i| {
        const shift: u5 = @intCast(i * 8);
        const sa: i8 = @bitCast(@as(u8, @truncate(a >> shift)));
        const sb: i8 = @bitCast(@as(u8, @truncate(b >> shift)));
        sum += @as(i32, sa) * @as(i32, sb);
    }
    return sum;
}

/// Byte permute (`prmt.b32` on `sm_86`, exact CPU twin on host).
pub inline fn permute(a: u32, b: u32, sel: u32) u32 {
    if (comptime builtin.cpu.arch == .nvptx64) {
        return asm volatile ("prmt.b32 %[out], %[a], %[b], %[sel];"
            : [out] "=r" (-> u32),
            : [a] "r" (a),
              [b] "r" (b),
              [sel] "r" (sel),
        );
    }
    const bytes = [8]u8{
        @truncate(a),
        @truncate(a >> 8),
        @truncate(a >> 16),
        @truncate(a >> 24),
        @truncate(b),
        @truncate(b >> 8),
        @truncate(b >> 16),
        @truncate(b >> 24),
    };
    var out: u32 = 0;
    inline for (0..4) |i| {
        const nibble: u32 = (sel >> @as(u5, @intCast(i * 4))) & 0xF;
        const idx: usize = nibble & 7;
        const val: u8 = if ((nibble & 8) != 0)
            (if ((bytes[idx] & 0x80) != 0) 0xFF else 0x00)
        else
            bytes[idx];
        out |= @as(u32, val) << @as(u5, @intCast(i * 8));
    }
    return out;
}

/// Decodes 4 consecutive OCP `MXFP4` nibbles (`even=lo, odd=hi`) in low 16 bits
/// of `codes` into 4 doubled signed E2M1 `i8` bytes packed in a `u32`.
pub inline fn decodeMxfp4x4(codes: u32) u32 {
    const index = codes & 0x7777;
    const plus = permute(0x03020100, 0x0c080604, index);
    const minus = permute(0xfdfeff00, 0xf4f8fafc, index);
    return permute(plus, minus, 0x3210 | ((codes & 0x8888) >> 1));
}

/// Exact UE8M0 half-scale `0.5 * 2^(e - 127)` matching the doubled E2M1 integer LUT.
pub inline fn e8m0HalfScale(e: u32) f32 {
    if (e == 0 or e == 255) return 0.0;
    if (e == 1) return @bitCast(@as(u32, 0x00400000)); // 2^-128 subnormal
    return @bitCast((e - 1) << 23);
}

/// Zero-initialized `sm_86` INT8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
pub inline fn imma16832(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) ImmaOut {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    var d0: i32 = undefined;
    var d1: i32 = undefined;
    var d2: i32 = undefined;
    var d3: i32 = undefined;
    const zero: i32 = 0;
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
          [c0] "r" (zero),
          [c1] "r" (zero),
          [c2] "r" (zero),
          [c3] "r" (zero),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Accumulating `sm_86` INT8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
pub inline fn imma16832Acc(acc: *ImmaOut, a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    var d0 = acc.d0;
    var d1 = acc.d1;
    var d2 = acc.d2;
    var d3 = acc.d3;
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
    acc.d0 = d0;
    acc.d1 = d1;
    acc.d2 = d2;
    acc.d3 = d3;
}

/// Executes two `k32` `IMMA.16832` waves over a staged `BM x 64` / `64 x 64` SMEM tile,
/// immediately scaling each exact `K = 32` block `i32` dot product by `xs * ws` into `f32`.
pub inline fn mmaWaveK64(
    comptime m_tiles: u32,
    comptime stride_u32: u32,
    smem_sa: [*]addrspace(.shared) const u32,
    smem_sb: [*]addrspace(.shared) const u32,
    smem_xs: [*]addrspace(.shared) const f32,
    smem_ws: [*]addrspace(.shared) const f32,
    warp_m: u32,
    warp_n: u32,
    group: u32,
    tid4: u32,
    acc: *[m_tiles][4][4]f32,
) void {
    inline for (0..2) |ks| {
        const k_off: u32 = @as(u32, @intCast(ks)) * 8;
        const col0: u32 = k_off + tid4;
        const col1: u32 = col0 + 4;
        const sc_base: u32 = @as(u32, @intCast(ks)) * 64;

        var a_frag: [m_tiles][4]u32 = undefined;
        var xs0_arr: [m_tiles]f32 = undefined;
        var xs1_arr: [m_tiles]f32 = undefined;
        inline for (0..m_tiles) |mi| {
            const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
            const r1 = r0 + 8;
            a_frag[mi][0] = smem_sa[r0 * stride_u32 + col0];
            a_frag[mi][1] = smem_sa[r1 * stride_u32 + col0];
            a_frag[mi][2] = smem_sa[r0 * stride_u32 + col1];
            a_frag[mi][3] = smem_sa[r1 * stride_u32 + col1];
            xs0_arr[mi] = smem_xs[sc_base + r0];
            xs1_arr[mi] = smem_xs[sc_base + r1];
        }

        inline for (0..4) |ni| {
            const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
            const b0 = smem_sb[n0 * stride_u32 + col0];
            const b1 = smem_sb[n0 * stride_u32 + col1];
            const lc0 = warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const ws0 = smem_ws[sc_base + lc0];
            const ws1 = smem_ws[sc_base + lc0 + 1];

            inline for (0..m_tiles) |mi| {
                const d = imma16832(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                acc[mi][ni][0] = @mulAdd(f32, @floatFromInt(d.d0), xs0_arr[mi] * ws0, acc[mi][ni][0]);
                acc[mi][ni][1] = @mulAdd(f32, @floatFromInt(d.d1), xs0_arr[mi] * ws1, acc[mi][ni][1]);
                acc[mi][ni][2] = @mulAdd(f32, @floatFromInt(d.d2), xs1_arr[mi] * ws0, acc[mi][ni][2]);
                acc[mi][ni][3] = @mulAdd(f32, @floatFromInt(d.d3), xs1_arr[mi] * ws1, acc[mi][ni][3]);
            }
        }
    }
}

/// Complete `sm_86` `IMMA.16832` `Q8_0` GEMM CTA tile (`Y[M, N] = epilogue(X_q8[M, K] @ W_q8[N, K]^T)`).
/// Requires `k_cols` to be a multiple of `64` and `block = (128, 1, 1)`.
/// `Epilogue` is a comptime namespace exposing `inline fn apply(v: f32, ctx: anytype) f32`.
pub inline fn gemmQ8Imma(
    comptime cfg: Q8GemmConfig,
    smem_sa: [*]addrspace(.shared) u32,
    smem_sb: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_ws: [*]addrspace(.shared) f32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
    comptime Epilogue: type,
    epilogue_ctx: anytype,
) void {
    @setFloatMode(.optimized);
    comptime std.debug.assert(cfg.bm == 32 or cfg.bm == 64);
    comptime std.debug.assert(cfg.bn == 64);
    const m_tiles: u32 = cfg.bm / 32;
    const cta_n: u32 = @workGroupId(0) * cfg.bn;
    const cta_m: u32 = @workGroupId(1) * cfg.bm;
    const tid: u32 = @workItemId(0);
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * (m_tiles * 16);
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));
    const k_v4: u32 = k_cols >> 4;
    const n_blocks: u32 = k_cols >> 5;
    const n_k64: u32 = k_cols >> 6;
    const row_bytes: usize = @as(usize, k_cols) + @as(usize, n_blocks) * 2;

    const ar: u32 = tid >> 2;
    const ac4: u32 = tid & 3;

    var acc: [m_tiles][4][4]f32 = @splat(@splat(@splat(0.0)));

    var k_tile: u32 = 0;
    while (k_tile < n_k64) : (k_tile += 1) {
        const blk0: u32 = k_tile * 2;
        const k_v4_base: u32 = k_tile * 4;
        const k_byte_off: usize = @as(usize, k_tile) * 64 + @as(usize, ac4) * 16;

        inline for (0..m_tiles) |p| {
            const mr: u32 = @as(u32, @intCast(p)) * 32 + ar;
            const gr: u32 = cta_m + mr;
            const va: V4 = if (gr < n_tok)
                x_v4[@as(usize, gr) * k_v4 + k_v4_base + ac4]
            else
                @splat(0);
            const sa_off = mr * cfg.stride_u32 + ac4 * 4;
            smem_sa[sa_off + 0] = va[0];
            smem_sa[sa_off + 1] = va[1];
            smem_sa[sa_off + 2] = va[2];
            smem_sa[sa_off + 3] = va[3];
        }

        inline for (0..2) |p| {
            const nr: u32 = @as(u32, @intCast(p)) * 32 + ar;
            const gn: u32 = cta_n + nr;
            const vb: V4 = if (gn < n_rows)
                @as(*align(16) const V4, @ptrCast(@alignCast(w_base + @as(usize, gn) * row_bytes + k_byte_off))).*
            else
                @splat(0);
            const sb_off = nr * cfg.stride_u32 + ac4 * 4;
            smem_sb[sb_off + 0] = vb[0];
            smem_sb[sb_off + 1] = vb[1];
            smem_sb[sb_off + 2] = vb[2];
            smem_sb[sb_off + 3] = vb[3];
        }

        if (comptime cfg.bm == 64) {
            const half: u32 = tid >> 6;
            const r: u32 = tid & 63;
            const gr: u32 = cta_m + r;
            smem_xs[tid] = if (gr < n_tok) x_sc[@as(usize, gr) * n_blocks + blk0 + half] else 0.0;
        } else {
            if (tid < 64) {
                const half: u32 = tid >> 5;
                const r: u32 = tid & 31;
                const gr: u32 = cta_m + r;
                smem_xs[half * 64 + r] = if (gr < n_tok) x_sc[@as(usize, gr) * n_blocks + blk0 + half] else 0.0;
            }
        }
        {
            const half: u32 = tid >> 6;
            const c: u32 = tid & 63;
            const gn: u32 = cta_n + c;
            if (gn < n_rows) {
                const w_scales: [*]const u16 = @ptrCast(@alignCast(w_base + @as(usize, gn) * row_bytes + k_cols));
                smem_ws[tid] = f16ToF32(w_scales[blk0 + half]);
            } else {
                smem_ws[tid] = 0.0;
            }
        }

        barSync();
        mmaWaveK64(m_tiles, cfg.stride_u32, smem_sa, smem_sb, smem_xs, smem_ws, warp_m, warp_n, group, tid4, &acc);
        barSync();
    }

    inline for (0..m_tiles) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..4) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            if (r0 < n_tok) {
                const row_off = @as(usize, r0) * n_rows;
                if (c0 < n_rows) out[row_off + c0] = Epilogue.apply(acc[mi][ni][0], epilogue_ctx);
                if (c1 < n_rows) out[row_off + c1] = Epilogue.apply(acc[mi][ni][1], epilogue_ctx);
            }
            if (r1 < n_tok) {
                const row_off = @as(usize, r1) * n_rows;
                if (c0 < n_rows) out[row_off + c0] = Epilogue.apply(acc[mi][ni][2], epilogue_ctx);
                if (c1 < n_rows) out[row_off + c1] = Epilogue.apply(acc[mi][ni][3], epilogue_ctx);
            }
        }
    }
}

/// Executes the complete `BM = 32, BN = 64, BK = 64` `IMMA.16832` OCP `MXFP4` contraction loop
/// (`k_cols / 64` tiles, `1` coalesced `LDG.E.128`/thread for weights + exact UE8M0 scaling),
/// returning the calling thread's `[4][4]f32` register accumulator tile.
pub inline fn gemmMxfp4Imma(
    comptime cfg: Mxfp4TileConfig,
    smem_sa: [*]addrspace(.shared) u32,
    smem_sb: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_ws: [*]addrspace(.shared) f32,
    smem_rows: [*]addrspace(.shared) const u32,
    w_base: [*]const u8,
    s_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    cta_n: u32,
    row_base: u32,
    t_cnt: u32,
    tid: u32,
) [4][4]f32 {
    @setFloatMode(.optimized);
    comptime std.debug.assert(cfg.k_cols % 64 == 0);
    comptime std.debug.assert(cfg.bn == 64);

    const k_v4: u32 = cfg.k_cols >> 4;
    const n_blocks: u32 = cfg.k_cols >> 5;
    const n_k64: u32 = cfg.k_cols >> 6;
    const w_row_bytes: usize = cfg.k_cols >> 1;

    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * 16;
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));
    const ar: u32 = tid >> 2;
    const ac4: u32 = tid & 3;
    const wr: u32 = tid >> 1;
    const whalf: u32 = tid & 1;
    const gn: u32 = cta_n + wr;
    const row_ar: u32 = if (comptime cfg.indirect_rows) smem_rows[ar] else (row_base + ar);

    var acc: [1][4][4]f32 = @splat(@splat(@splat(0.0)));

    var k_tile: u32 = 0;
    while (k_tile < n_k64) : (k_tile += 1) {
        const blk0: u32 = k_tile * 2;

        // 1. Load X tile (`32 x 64` i8) via `LDG.E.128`
        const va: V4 = if (ar < t_cnt)
            x_v4[@as(usize, row_ar) * k_v4 + k_tile * 4 + ac4]
        else
            @splat(0);
        const sa_off = ar * cfg.stride_u32 + ac4 * 4;
        smem_sa[sa_off + 0] = va[0];
        smem_sa[sa_off + 1] = va[1];
        smem_sa[sa_off + 2] = va[2];
        smem_sa[sa_off + 3] = va[3];

        // 2. Load + decode `64 x 64` MXFP4 weight nibbles (`1` coalesced `LDG.E.128`/thread) + E8M0 scale
        const ww: [4]u32 = @as(*align(16) const V4, @ptrCast(@alignCast(
            w_base + @as(usize, gn) * w_row_bytes + @as(usize, k_tile) * 32 + @as(usize, whalf) * 16,
        ))).*;
        const sb_off = wr * cfg.stride_u32 + whalf * 8;
        inline for (0..4) |k| {
            smem_sb[sb_off + 2 * k] = decodeMxfp4x4(ww[k] & 0xffff);
            smem_sb[sb_off + 2 * k + 1] = decodeMxfp4x4(ww[k] >> 16);
        }
        smem_ws[whalf * 64 + wr] = e8m0HalfScale(s_base[@as(usize, gn) * n_blocks + blk0 + whalf]);

        // 3. Stage X per-32 scales
        if (tid < 64) {
            const half: u32 = tid >> 5;
            const r: u32 = tid & 31;
            const row_r: u32 = if (comptime cfg.indirect_rows) smem_rows[r] else (row_base + r);
            smem_xs[half * 64 + r] = if (r < t_cnt) x_sc[@as(usize, row_r) * n_blocks + blk0 + half] else 0.0;
        }

        barSync();
        mmaWaveK64(1, cfg.stride_u32, smem_sa, smem_sb, smem_xs, smem_ws, warp_m, warp_n, group, tid4, &acc);
        barSync();
    }

    return acc[0];
}

/// Branchless two's-complement per-byte negation for strictly non-zero positive `u8`
/// weights (`[6..63]` in `g8i8` `codebook_v2`, matching `quant.g8i8.applySign4NonZero`).
pub inline fn applySign4NonZero(w: u32, s4: u32) u32 {
    const m = (s4 *% 0x0020_4081) & 0x0101_0101;
    const mask = m *% 0xff;
    return (w ^ mask) +% m;
}

inline fn decodeG8Pair8Fast(
    smem_lut: [*]addrspace(.shared) const @Vector(2, u32),
    idx: u32,
    sign: u32,
) [2]u32 {
    const pair = smem_lut[idx];
    return .{
        applySign4NonZero(pair[0], sign & 0x0f),
        applySign4NonZero(pair[1], (sign >> 4) & 0x0f),
    };
}

/// Executes the complete `BM = 32, BN = 64, BK = 64` `IMMA.16832` Gauss8D-i8-63 (`g8i8`)
/// contraction loop (`k_cols / 64` tiles, coalesced `LDG.E.64` weight loads + SMEM codebook
/// decode + per-256 F16 weight scaling), returning the thread's `[4][4]f32` accumulator tile.
pub inline fn gemmG8i8Imma(
    comptime cfg: G8i8TileConfig,
    smem_sa: [*]addrspace(.shared) u32,
    smem_sb: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_ws: [*]addrspace(.shared) f32,
    smem_rows: [*]addrspace(.shared) const u32,
    smem_lut: [*]addrspace(.shared) const @Vector(2, u32),
    w_codes_base: [*]const u8,
    s_base: [*]align(2) const u16,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    cta_n: u32,
    row_base: u32,
    t_cnt: u32,
    tid: u32,
) [4][4]f32 {
    @setFloatMode(.optimized);
    comptime std.debug.assert(cfg.k_cols % 256 == 0);
    comptime std.debug.assert(cfg.bn == 64);

    const k_v4: u32 = cfg.k_cols >> 4;
    const n_blocks: u32 = cfg.k_cols >> 5;
    const n_k64: u32 = cfg.k_cols >> 6;
    const n_g8_blocks: usize = cfg.k_cols >> 8;
    const w_row_bytes: usize = cfg.k_cols >> 2;

    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * 16;
    const warp_n: u32 = (warp_id & 1) * 32;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4 = @Vector(4, u32);
    const V2 = @Vector(2, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));
    const ar: u32 = tid >> 2;
    const ac4: u32 = tid & 3;
    const wr: u32 = tid >> 1;
    const whalf: u32 = tid & 1;
    const gn: u32 = cta_n + wr;
    const row_ar: u32 = if (comptime cfg.indirect_rows) smem_rows[ar] else (row_base + ar);

    var acc: [1][4][4]f32 = @splat(@splat(@splat(0.0)));

    var k_tile: u32 = 0;
    while (k_tile < n_k64) : (k_tile += 1) {
        const blk0: u32 = k_tile * 2;

        // 1. Load X tile (`32 x 64` i8) via `LDG.E.128`
        const va: V4 = if (ar < t_cnt)
            x_v4[@as(usize, row_ar) * k_v4 + k_tile * 4 + ac4]
        else
            @splat(0);
        const sa_off = ar * cfg.stride_u32 + ac4 * 4;
        smem_sa[sa_off + 0] = va[0];
        smem_sa[sa_off + 1] = va[1];
        smem_sa[sa_off + 2] = va[2];
        smem_sa[sa_off + 3] = va[3];

        // 2. Load + decode `64 x 64` g8i8 weights (`1` coalesced `LDG.E.64`/thread = 32 weights)
        const cw: [2]u32 = @as(*align(8) const V2, @ptrCast(@alignCast(
            w_codes_base + @as(usize, gn) * w_row_bytes + @as(usize, k_tile) * 16 + @as(usize, whalf) * 8,
        ))).*;
        const sb_off = wr * cfg.stride_u32 + whalf * 8;
        const p0 = decodeG8Pair8Fast(smem_lut, cw[0] & 0xff, (cw[0] >> 8) & 0xff);
        smem_sb[sb_off + 0] = p0[0];
        smem_sb[sb_off + 1] = p0[1];
        const p1 = decodeG8Pair8Fast(smem_lut, (cw[0] >> 16) & 0xff, (cw[0] >> 24) & 0xff);
        smem_sb[sb_off + 2] = p1[0];
        smem_sb[sb_off + 3] = p1[1];
        const p2 = decodeG8Pair8Fast(smem_lut, cw[1] & 0xff, (cw[1] >> 8) & 0xff);
        smem_sb[sb_off + 4] = p2[0];
        smem_sb[sb_off + 5] = p2[1];
        const p3 = decodeG8Pair8Fast(smem_lut, (cw[1] >> 16) & 0xff, (cw[1] >> 24) & 0xff);
        smem_sb[sb_off + 6] = p3[0];
        smem_sb[sb_off + 7] = p3[1];

        // 1 F16 weight scale per 256 weights (= per 4 `k_tile`s); refresh on every 4th tile.
        if ((k_tile & 3) == 0) {
            smem_ws[whalf * 64 + wr] = f16ToF32(s_base[@as(usize, gn) * n_g8_blocks + (k_tile >> 2)]);
        }

        // 3. Stage X per-32 scales
        if (tid < 64) {
            const half: u32 = tid >> 5;
            const r: u32 = tid & 31;
            const row_r: u32 = if (comptime cfg.indirect_rows) smem_rows[r] else (row_base + r);
            smem_xs[half * 64 + r] = if (r < t_cnt) x_sc[@as(usize, row_r) * n_blocks + blk0 + half] else 0.0;
        }

        barSync();
        mmaWaveK64(1, cfg.stride_u32, smem_sa, smem_sb, smem_xs, smem_ws, warp_m, warp_n, group, tid4, &acc);
        barSync();
    }

    return acc[0];
}

inline fn decodeQ4kSubScaleMin(hdr: @Vector(4, u32), d_f: f32, dmin_f: f32, sub: u32) struct { d: f32, m: f32 } {
    // Branchless decode of GGUF `Q4_K` 6-bit scale & min codes (`sub in 0..7`).
    const is_hi: bool = sub >= 4;
    const bit: u5 = @intCast(8 * (sub & 3));
    const b_s: u32 = (hdr[1] >> bit) & 0xff;
    const b_m: u32 = (hdr[2] >> bit) & 0xff;
    const b_hi: u32 = (hdr[3] >> bit) & 0xff;
    const sc_code: u32 = if (is_hi) ((b_hi & 0x0f) | ((b_s >> 6) << 4)) else (b_s & 63);
    const m_code: u32 = if (is_hi) ((b_hi >> 4) | ((b_m >> 6) << 4)) else (b_m & 63);
    return .{
        .d = d_f * @as(f32, @floatFromInt(sc_code)),
        .m = dmin_f * @as(f32, @floatFromInt(m_code)),
    };
}

inline fn mmaWaveK64Q4k(
    comptime bm: u32,
    comptime m_tiles: u32,
    comptime n_tiles: u32,
    comptime stride_u32: u32,
    smem_sa: [*]addrspace(.shared) const u32,
    smem_sb: [*]addrspace(.shared) const u32,
    smem_xs: [*]addrspace(.shared) const f32,
    smem_xm: [*]addrspace(.shared) const f32,
    smem_ws: [*]addrspace(.shared) const f32,
    smem_wm: [*]addrspace(.shared) const f32,
    warp_m: u32,
    warp_n: u32,
    group: u32,
    tid4: u32,
    acc: *[m_tiles][n_tiles][4]f32,
) void {
    var ks: u32 = 0;
    while (ks < 2) : (ks += 1) {
        const k_off: u32 = ks * 8;
        const col0: u32 = k_off + tid4;
        const col1: u32 = col0 + 4;
        const x_sc_base: u32 = ks * bm;
        const w_sc_base: u32 = ks * 64;

        inline for (0..m_tiles) |mi| {
            const r0 = warp_m + @as(u32, @intCast(mi)) * 16 + group;
            const r1 = r0 + 8;
            const a0 = smem_sa[r0 * stride_u32 + col0];
            const a1 = smem_sa[r1 * stride_u32 + col0];
            const a2 = smem_sa[r0 * stride_u32 + col1];
            const a3 = smem_sa[r1 * stride_u32 + col1];
            const xs0 = smem_xs[x_sc_base + r0];
            const xs1 = smem_xs[x_sc_base + r1];
            const xm0 = smem_xm[x_sc_base + r0];
            const xm1 = smem_xm[x_sc_base + r1];

            inline for (0..n_tiles) |ni| {
                const n0 = warp_n + @as(u32, @intCast(ni)) * 8 + group;
                const b0 = smem_sb[n0 * stride_u32 + col0];
                const b1 = smem_sb[n0 * stride_u32 + col1];
                const lc0 = warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
                const ws0 = smem_ws[w_sc_base + lc0];
                const ws1 = smem_ws[w_sc_base + lc0 + 1];
                const wm0 = smem_wm[w_sc_base + lc0];
                const wm1 = smem_wm[w_sc_base + lc0 + 1];

                const d = imma16832(a0, a1, a2, a3, b0, b1);
                const c0 = @mulAdd(f32, -xm0, wm0, acc[mi][ni][0]);
                const c1 = @mulAdd(f32, -xm0, wm1, acc[mi][ni][1]);
                const c2 = @mulAdd(f32, -xm1, wm0, acc[mi][ni][2]);
                const c3 = @mulAdd(f32, -xm1, wm1, acc[mi][ni][3]);
                acc[mi][ni][0] = @mulAdd(f32, @floatFromInt(d.d0), xs0 * ws0, c0);
                acc[mi][ni][1] = @mulAdd(f32, @floatFromInt(d.d1), xs0 * ws1, c1);
                acc[mi][ni][2] = @mulAdd(f32, @floatFromInt(d.d2), xs1 * ws0, c2);
                acc[mi][ni][3] = @mulAdd(f32, @floatFromInt(d.d3), xs1 * ws1, c3);
            }
        }
    }
}

/// Superblock-coalesced, bank-conflict-free GGUF `Q4_K` × `Q8_1`/`Q8_0` `sm_86` `IMMA.16832` GEMM
/// (`BM = 16, BN = 32, BK = 256`, `block = (128, 1, 1)`, `#154`).
///
/// Key SASS optimizations:
/// - All `8` coalesced `128 B/warp` `qs` loads and `8` broadcast `hdr` loads per warp are issued
///   back-to-back with zero inner-loop divergence (no `BSSY`/`BSYNC`/`WARPSYNC`) so HBM latency
///   overlaps in a single memory wave.
/// - `smem_sb` uses `[32][65]` layout (`lo` at `0..31`, `hi` at `32..63`) for 0-way SMEM bank
///   conflicts on both 32-lane stores and 8-row `IMMA` loads.
/// - Grid: `(ceil(n_rows / 32), ceil(n_tok / 16), 1)`, Block: `(128, 1, 1)`.
pub inline fn gemmQ4kImma16(
    comptime has_x_sum: bool,
    smem_sa: [*]addrspace(.shared) u32,
    smem_sb: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_xm: [*]addrspace(.shared) f32,
    smem_ws: [*]addrspace(.shared) f32,
    smem_wm: [*]addrspace(.shared) f32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    @setFloatMode(.optimized);
    const row_stride_u32: u32 = 65;
    const cta_n: u32 = @workGroupId(0) * 32;
    const cta_m: u32 = @workGroupId(1) * 16;
    const tid: u32 = @workItemId(0);
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_n: u32 = warp_id * 8;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));
    const k_v4: u32 = k_cols >> 4;
    const n_blocks: u32 = k_cols >> 5;
    const n_sb: u32 = k_cols >> 8;
    const row_bytes: usize = @as(usize, n_sb) * 144;

    const xr: u32 = tid >> 4;
    const xc4: u32 = tid & 15;
    const sr: u32 = tid >> 3;
    const ss: u32 = tid & 7;

    // Precompute clamped row pointers once outside the K-loop (zero inner-loop branches).
    var w_row_ptrs: [8][*]const u8 = undefined;
    var w_valid: [8]bool = undefined;
    inline for (0..8) |p| {
        const nr: u32 = warp_id * 8 + @as(u32, @intCast(p));
        const gn: u32 = cta_n + nr;
        w_valid[p] = gn < n_rows;
        const gn_safe: u32 = if (gn < n_rows) gn else (n_rows - 1);
        w_row_ptrs[p] = w_base + @as(usize, gn_safe) * row_bytes;
    }

    const gr0_x: u32 = cta_m + xr;
    const gr1_x: u32 = gr0_x + 8;
    const x_valid0: bool = gr0_x < n_tok;
    const x_valid1: bool = gr1_x < n_tok;
    const x_ptr0 = x_v4 + @as(usize, if (x_valid0) gr0_x else 0) * k_v4 + xc4;
    const x_ptr1 = x_v4 + @as(usize, if (x_valid1) gr1_x else 0) * k_v4 + xc4;

    const gr_s: u32 = cta_m + sr;
    const s_valid: bool = gr_s < n_tok;
    const s_row_base: usize = @as(usize, if (s_valid) gr_s else 0) * n_blocks + ss;

    // All 32 lanes cooperate on header decode (`4` rows × `8` sub-blocks per wave = 0 idle lanes!).
    const hdr_p4: u32 = lane >> 3;
    const hdr_sub: u32 = lane & 7;

    var acc: [4]f32 = @splat(0.0);

    var sb: u32 = 0;
    while (sb < n_sb) : (sb += 1) {
        const sb_off: usize = @as(usize, sb) * 144;

        // 1. Issue ALL global loads back-to-back in a single memory wave!
        const va0: V4 = if (x_valid0) x_ptr0[@as(usize, sb) * 16] else @splat(0);
        const va1: V4 = if (x_valid1) x_ptr1[@as(usize, sb) * 16] else @splat(0);

        const bidx: usize = s_row_base + @as(usize, sb) * 8;
        const xs_val: f32 = if (s_valid) x_sc[bidx] else 0.0;
        const xm_val: f32 = if (s_valid) blk_xm: {
            if (comptime has_x_sum) {
                break :blk_xm x_sum.?[bidx];
            } else {
                const xr_p = x_q8 + bidx * 8;
                var si: i32 = 0;
                inline for (0..8) |w_i| si = dp4a(0x0101_0101, xr_p[w_i], si);
                break :blk_xm @as(f32, @floatFromInt(si)) * xs_val;
            }
        } else 0.0;

        var qw: [8]u32 = undefined;
        inline for (0..8) |p| {
            const qs_ptr: [*]align(4) const u32 = @ptrCast(@alignCast(w_row_ptrs[p] + sb_off + 16));
            qw[p] = qs_ptr[lane];
        }

        // Decode 8 row headers across all 32 lanes (2 waves of 4 rows × 8 sub-blocks, zero idle lanes).
        const h0_row_ptr = w_base + @as(usize, @min(cta_n + warp_id * 8 + hdr_p4, n_rows - 1)) * row_bytes + sb_off;
        const h1_row_ptr = w_base + @as(usize, @min(cta_n + warp_id * 8 + 4 + hdr_p4, n_rows - 1)) * row_bytes + sb_off;
        const hdr0: V4 = @as(*align(16) const V4, @ptrCast(@alignCast(h0_row_ptr))).*;
        const hdr1: V4 = @as(*align(16) const V4, @ptrCast(@alignCast(h1_row_ptr))).*;

        // 2. Store X + scales into SMEM (0-way bank conflict).
        const sa_off0: u32 = xr * row_stride_u32 + xc4 * 4;
        const sa_off1: u32 = (xr + 8) * row_stride_u32 + xc4 * 4;
        smem_sa[sa_off0 + 0] = va0[0];
        smem_sa[sa_off0 + 1] = va0[1];
        smem_sa[sa_off0 + 2] = va0[2];
        smem_sa[sa_off0 + 3] = va0[3];
        smem_sa[sa_off1 + 0] = va1[0];
        smem_sa[sa_off1 + 1] = va1[1];
        smem_sa[sa_off1 + 2] = va1[2];
        smem_sa[sa_off1 + 3] = va1[3];
        smem_xs[ss * 16 + sr] = xs_val;
        smem_xm[ss * 16 + sr] = xm_val;

        // 3. Unpack nibbles & scales into bank-conflict-free `[32][65]` SMEM.
        inline for (0..8) |p| {
            const nr: u32 = warp_id * 8 + @as(u32, @intCast(p));
            const wv: u32 = if (w_valid[p]) qw[p] else 0;
            const sb_base: u32 = nr * row_stride_u32 + lane;
            smem_sb[sb_base] = wv & 0x0f0f_0f0f;
            smem_sb[sb_base + 32] = (wv >> 4) & 0x0f0f_0f0f;
        }
        {
            const nr0: u32 = warp_id * 8 + hdr_p4;
            const d0 = f16ToF32(@truncate(hdr0[0]));
            const dm0 = f16ToF32(@truncate(hdr0[0] >> 16));
            const fm0 = decodeQ4kSubScaleMin(hdr0, d0, dm0, hdr_sub);
            const v0 = cta_n + nr0 < n_rows;
            smem_ws[hdr_sub * 32 + nr0] = if (v0) fm0.d else 0.0;
            smem_wm[hdr_sub * 32 + nr0] = if (v0) fm0.m else 0.0;

            const nr1: u32 = nr0 + 4;
            const d1 = f16ToF32(@truncate(hdr1[0]));
            const dm1 = f16ToF32(@truncate(hdr1[0] >> 16));
            const fm1 = decodeQ4kSubScaleMin(hdr1, d1, dm1, hdr_sub);
            const v1 = cta_n + nr1 < n_rows;
            smem_ws[hdr_sub * 32 + nr1] = if (v1) fm1.d else 0.0;
            smem_wm[hdr_sub * 32 + nr1] = if (v1) fm1.m else 0.0;
        }

        barSync();

        // 4. Contract all `4` chunks (`8` sub-blocks = `256` K elements) with `IMMA.16832`.
        const r0: u32 = group;
        const r1: u32 = r0 + 8;
        const n0: u32 = warp_n + group;
        const lc0: u32 = warp_n + tid4 * 2;
        const lc1: u32 = lc0 + 1;
        const sa_r0: u32 = r0 * row_stride_u32;
        const sa_r1: u32 = r1 * row_stride_u32;
        const sb_n0: u32 = n0 * row_stride_u32;

        var c: u32 = 0;
        while (c < 4) : (c += 1) {
            inline for (0..2) |ks| {
                const sub: u32 = c * 2 + @as(u32, @intCast(ks));
                const a_col0: u32 = sub * 8 + tid4;
                const a_col1: u32 = a_col0 + 4;
                const b_col0: u32 = @as(u32, @intCast(ks)) * 32 + c * 8 + tid4;
                const b_col1: u32 = b_col0 + 4;

                const a0 = smem_sa[sa_r0 + a_col0];
                const a1 = smem_sa[sa_r1 + a_col0];
                const a2 = smem_sa[sa_r0 + a_col1];
                const a3 = smem_sa[sa_r1 + a_col1];
                const b0 = smem_sb[sb_n0 + b_col0];
                const b1 = smem_sb[sb_n0 + b_col1];

                const d = imma16832(a0, a1, a2, a3, b0, b1);
                const xs0 = smem_xs[sub * 16 + r0];
                const xs1 = smem_xs[sub * 16 + r1];
                const xm0 = smem_xm[sub * 16 + r0];
                const xm1 = smem_xm[sub * 16 + r1];
                const ws0 = smem_ws[sub * 32 + lc0];
                const ws1 = smem_ws[sub * 32 + lc1];
                const wm0 = smem_wm[sub * 32 + lc0];
                const wm1 = smem_wm[sub * 32 + lc1];

                const c0 = @mulAdd(f32, -xm0, wm0, acc[0]);
                const c1 = @mulAdd(f32, -xm0, wm1, acc[1]);
                const c2 = @mulAdd(f32, -xm1, wm0, acc[2]);
                const c3 = @mulAdd(f32, -xm1, wm1, acc[3]);
                acc[0] = @mulAdd(f32, @floatFromInt(d.d0), xs0 * ws0, c0);
                acc[1] = @mulAdd(f32, @floatFromInt(d.d1), xs0 * ws1, c1);
                acc[2] = @mulAdd(f32, @floatFromInt(d.d2), xs1 * ws0, c2);
                acc[3] = @mulAdd(f32, @floatFromInt(d.d3), xs1 * ws1, c3);
            }
        }

        barSync();
    }

    const gr0: u32 = cta_m + group;
    const gr1: u32 = gr0 + 8;
    const gc0: u32 = cta_n + warp_n + tid4 * 2;
    const gc1: u32 = gc0 + 1;
    if (gr0 < n_tok) {
        const row_off = @as(usize, gr0) * n_rows;
        if (gc0 < n_rows) out[row_off + gc0] = acc[0];
        if (gc1 < n_rows) out[row_off + gc1] = acc[1];
    }
    if (gr1 < n_tok) {
        const row_off = @as(usize, gr1) * n_rows;
        if (gc0 < n_rows) out[row_off + gc0] = acc[2];
        if (gc1 < n_rows) out[row_off + gc1] = acc[3];
    }
}

/// 8-warp (`256`-thread, `4 × 2` warp layout) L2-swizzled GGUF `Q4_K` × `Q8_1`/`Q8_0` `sm_86`
/// `IMMA.16832` prefill GEMM core (`BM ∈ {64, 128}, BN = 64, BK = 64`, `#157`).
///
/// - `BM = 128` (`m_tiles = 2, n_tiles = 4`, `32 × 32`/warp, `21 KiB` SMEM): halves weight traffic,
///   halves `smem_sb`/`ws`/`wm` `LDS` per IMMA, and halves barriers/IMMA (`16` IMMAs per chunk).
/// - `BM = 64` (`m_tiles = 1, n_tiles = 4`, `16 × 32`/warp, `15 KiB` SMEM): peak occupancy for
///   smaller batches (`17..64` tokens).
/// - Grid: `(ceil(n_rows / 64) * ceil(n_tok / BM), 1, 1)`, Block: `(256, 1, 1)`.
pub inline fn gemmQ4kImma64Core(
    comptime cfg: Q4kGemmConfig,
    smem_sa: [*]addrspace(.shared) u32,
    smem_sb: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_xm: [*]addrspace(.shared) f32,
    smem_ws: [*]addrspace(.shared) f32,
    smem_wm: [*]addrspace(.shared) f32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out: [*]f32,
    n_rows: u32,
    local_cta_n: u32,
    cta_m: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    @setFloatMode(.optimized);
    comptime std.debug.assert((cfg.bm == 64 or cfg.bm == 128) and cfg.bn == 64);
    const m_tiles: u32 = cfg.bm / 64; // 1 for BM=64, 2 for BM=128
    const n_tiles: u32 = 4;

    const cta_n: u32 = local_cta_n;
    const tid: u32 = @workItemId(0); // 0..255 (8 warps)
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_m: u32 = (warp_id >> 1) * (m_tiles * 16); // 0, 16, 32, 48 (BM=64) or 0, 32, 64, 96 (BM=128)
    const warp_n: u32 = (warp_id & 1) * 32; // 0, 32
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));
    const k_v4: u32 = k_cols >> 4;
    const n_blocks: u32 = k_cols >> 5;
    const n_sb: u32 = k_cols >> 8;
    const row_bytes: usize = @as(usize, n_sb) * 144;

    // `X`: `m_tiles` passes of 256 threads loading `64 × 4` V4s each (`1` or `2` `LDG.E.128`/thread).
    const ar: u32 = tid >> 2; // 0..63
    const ac4: u32 = tid & 3; // 0..3
    var x_valid: [m_tiles]bool = undefined;
    var x_row_v4: [m_tiles][*]const V4 = undefined;
    var sa_off: [m_tiles]u32 = undefined;
    inline for (0..m_tiles) |p| {
        const mr: u32 = @as(u32, @intCast(p)) * 64 + ar;
        const gr_x: u32 = cta_m + mr;
        x_valid[p] = gr_x < n_tok;
        x_row_v4[p] = x_v4 + @as(usize, if (x_valid[p]) gr_x else 0) * k_v4 + ac4;
        sa_off[p] = mr * cfg.stride_u32 + ac4 * 4;
    }

    // `W`: 256 threads = 32 rows × 8 lanes (`100%` 32 B L2 sector coalescing), 2 passes for 64 rows.
    const wr32: u32 = tid >> 3; // 0..31
    const wc8: u32 = tid & 7; // 0..7
    const gn0: u32 = cta_n + wr32;
    const gn1: u32 = gn0 + 32;
    const w_valid0: bool = gn0 < n_rows;
    const w_valid1: bool = gn1 < n_rows;
    const w_ptr0 = w_base + @as(usize, if (w_valid0) gn0 else (n_rows - 1)) * row_bytes;
    const w_ptr1 = w_base + @as(usize, if (w_valid1) gn1 else (n_rows - 1)) * row_bytes;
    const sb_base0: u32 = wr32 * cfg.stride_u32 + wc8;
    const sb_base1: u32 = (wr32 + 32) * cfg.stride_u32 + wc8;

    // `X` scale/sum (`2 * BM` floats: `128` for BM=64 -> `tid < 128`; `256` for BM=128 -> all 256 threads!).
    const s_active: bool = (cfg.bm == 128) or (tid < 128);
    const s_half: u32 = if (comptime cfg.bm == 128) (tid >> 7) else ((tid >> 6) & 1);
    const s_r: u32 = if (comptime cfg.bm == 128) (tid & 127) else (tid & 63);
    const s_gr: u32 = cta_m + s_r;
    const s_valid: bool = s_active and (s_gr < n_tok);
    const s_row_base: usize = @as(usize, if (s_valid) s_gr else 0) * n_blocks + s_half;

    var acc: [m_tiles][n_tiles][4]f32 = @splat(@splat(@splat(0.0)));

    var sb: u32 = 0;
    while (sb < n_sb) : (sb += 1) {
        const sb_off: usize = @as(usize, sb) * 144;

        // Decode all 64 rows × 8 sub-block (d, m) pairs into SMEM ONCE per superblock (branchless).
        const bp0 = w_ptr0 + sb_off;
        const bp1 = w_ptr1 + sb_off;
        const hdr0: V4 = @as(*align(16) const V4, @ptrCast(@alignCast(bp0))).*;
        const hdr1: V4 = @as(*align(16) const V4, @ptrCast(@alignCast(bp1))).*;
        const fm0 = decodeQ4kSubScaleMin(hdr0, f16ToF32(@truncate(hdr0[0])), f16ToF32(@truncate(hdr0[0] >> 16)), wc8);
        const fm1 = decodeQ4kSubScaleMin(hdr1, f16ToF32(@truncate(hdr1[0])), f16ToF32(@truncate(hdr1[0] >> 16)), wc8);
        smem_ws[wc8 * 64 + wr32] = if (w_valid0) fm0.d else 0.0;
        smem_wm[wc8 * 64 + wr32] = if (w_valid0) fm0.m else 0.0;
        smem_ws[wc8 * 64 + wr32 + 32] = if (w_valid1) fm1.d else 0.0;
        smem_wm[wc8 * 64 + wr32 + 32] = if (w_valid1) fm1.m else 0.0;

        var chunk: u32 = 0;
        while (chunk < 4) : (chunk += 1) {
            const k_tile: u32 = sb * 4 + chunk;
            const blk0: u32 = k_tile * 2;
            const k_v4_base: u32 = k_tile * 4;
            const ws_chunk = smem_ws + @as(usize, chunk) * 128;
            const wm_chunk = smem_wm + @as(usize, chunk) * 128;

            // 1. Load X tile (`BM × 64` i8) via coalesced `LDG.E.128`.
            inline for (0..m_tiles) |p| {
                const va: V4 = if (x_valid[p]) x_row_v4[p][k_v4_base] else @splat(0);
                smem_sa[sa_off[p] + 0] = va[0];
                smem_sa[sa_off[p] + 1] = va[1];
                smem_sa[sa_off[p] + 2] = va[2];
                smem_sa[sa_off[p] + 3] = va[3];
            }

            // 2. Load + unpack `64 × 64` `Q4_K` nibbles (`2` coalesced `LDG.E.32` per thread, branchless).
            const chunk_off: usize = 16 + @as(usize, chunk) * 32;
            const qs0_ptr: [*]align(4) const u32 = @ptrCast(@alignCast(bp0 + chunk_off));
            const qs1_ptr: [*]align(4) const u32 = @ptrCast(@alignCast(bp1 + chunk_off));
            const qw0: u32 = if (w_valid0) qs0_ptr[wc8] else 0;
            const qw1: u32 = if (w_valid1) qs1_ptr[wc8] else 0;
            smem_sb[sb_base0] = qw0 & 0x0f0f_0f0f;
            smem_sb[sb_base0 + 8] = (qw0 >> 4) & 0x0f0f_0f0f;
            smem_sb[sb_base1] = qw1 & 0x0f0f_0f0f;
            smem_sb[sb_base1 + 8] = (qw1 >> 4) & 0x0f0f_0f0f;

            // 3. Stage per-32 X scales and sums (`smem_xs`, `smem_xm`).
            if (s_active) {
                if (s_valid) {
                    const bidx: usize = s_row_base + blk0;
                    const xs = x_sc[bidx];
                    smem_xs[tid] = xs;
                    if (comptime cfg.has_x_sum) {
                        smem_xm[tid] = x_sum.?[bidx];
                    } else {
                        const xr_p = x_q8 + bidx * 8;
                        var si: i32 = 0;
                        inline for (0..8) |w_i| si = dp4a(0x0101_0101, xr_p[w_i], si);
                        smem_xm[tid] = @as(f32, @floatFromInt(si)) * xs;
                    }
                } else {
                    smem_xs[tid] = 0.0;
                    smem_xm[tid] = 0.0;
                }
            }

            barSync();
            mmaWaveK64Q4k(cfg.bm, m_tiles, n_tiles, cfg.stride_u32, smem_sa, smem_sb, smem_xs, smem_xm, ws_chunk, wm_chunk, warp_m, warp_n, group, tid4, &acc);
            barSync();
        }
    }

    inline for (0..m_tiles) |mi| {
        const r0 = cta_m + warp_m + @as(u32, @intCast(mi)) * 16 + group;
        const r1 = r0 + 8;
        inline for (0..n_tiles) |ni| {
            const c0 = cta_n + warp_n + @as(u32, @intCast(ni)) * 8 + tid4 * 2;
            const c1 = c0 + 1;
            if (r0 < n_tok) {
                const row_off = @as(usize, r0) * n_rows;
                if (c0 < n_rows) out[row_off + c0] = acc[mi][ni][0];
                if (c1 < n_rows) out[row_off + c1] = acc[mi][ni][1];
            }
            if (r1 < n_tok) {
                const row_off = @as(usize, r1) * n_rows;
                if (c0 < n_rows) out[row_off + c0] = acc[mi][ni][2];
                if (c1 < n_rows) out[row_off + c1] = acc[mi][ni][3];
            }
        }
    }
}

/// Single-matrix L2-swizzled `BM ∈ {64, 128}, BN = 64` `Q4_K` `IMMA.16832` GEMM (`block = 256`).
/// Grid: `(ceil(n_rows / 64) * ceil(n_tok / BM), 1, 1)`.
pub inline fn gemmQ4kImma(
    comptime cfg: Q4kGemmConfig,
    smem_sa: [*]addrspace(.shared) u32,
    smem_sb: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_xm: [*]addrspace(.shared) f32,
    smem_ws: [*]addrspace(.shared) f32,
    smem_wm: [*]addrspace(.shared) f32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    const tok_tiles: u32 = (n_tok + cfg.bm - 1) / cfg.bm;
    const cta_id: u32 = @workGroupId(0);
    const row_cta: u32 = cta_id / tok_tiles;
    const tok_tile: u32 = cta_id - row_cta * tok_tiles;
    gemmQ4kImma64Core(cfg, smem_sa, smem_sb, smem_xs, smem_xm, smem_ws, smem_wm, w_base, x_q8, x_sc, x_sum, out, n_rows, row_cta * 64, tok_tile * cfg.bm, k_cols, n_tok);
}

/// Fused Dual-matrix (`FFN Gate + Up`) L2-swizzled `BM ∈ {64, 128}, BN = 64` `IMMA.16832` GEMM (`n0 % 64 == 0`, `block = 256`).
pub inline fn gemmQ4kImma64Dual(
    comptime cfg: Q4kGemmConfig,
    smem_sa: [*]addrspace(.shared) u32,
    smem_sb: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_xm: [*]addrspace(.shared) f32,
    smem_ws: [*]addrspace(.shared) f32,
    smem_wm: [*]addrspace(.shared) f32,
    w0: [*]const u8,
    w1: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    n0: u32,
    n1: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    const tok_tiles: u32 = (n_tok + cfg.bm - 1) / cfg.bm;
    const cta_id: u32 = @workGroupId(0);
    const row_cta: u32 = cta_id / tok_tiles;
    const tok_tile: u32 = cta_id - row_cta * tok_tiles;
    const g_cta_n: u32 = row_cta * 64;
    const cta_m: u32 = tok_tile * cfg.bm;
    const use_0 = g_cta_n < n0;
    const w_sel = if (use_0) w0 else w1;
    const out_sel = if (use_0) out0 else out1;
    const n_sel = if (use_0) n0 else n1;
    const local_n = if (use_0) g_cta_n else (g_cta_n - n0);
    gemmQ4kImma64Core(cfg, smem_sa, smem_sb, smem_xs, smem_xm, smem_ws, smem_wm, w_sel, x_q8, x_sc, x_sum, out_sel, n_sel, local_n, cta_m, k_cols, n_tok);
}

/// Fused Quad-matrix (`Q + K + V + Gate`) L2-swizzled `BM ∈ {64, 128}, BN = 64` `IMMA.16832` GEMM (`n0,n1,n2 % 64 == 0`, `block = 256`).
pub inline fn gemmQ4kImma64Quad(
    comptime cfg: Q4kGemmConfig,
    smem_sa: [*]addrspace(.shared) u32,
    smem_sb: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_xm: [*]addrspace(.shared) f32,
    smem_ws: [*]addrspace(.shared) f32,
    smem_wm: [*]addrspace(.shared) f32,
    w0: [*]const u8,
    w1: [*]const u8,
    w2: [*]const u8,
    w3: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    out2: [*]f32,
    out3: [*]f32,
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    const tok_tiles: u32 = (n_tok + cfg.bm - 1) / cfg.bm;
    const cta_id: u32 = @workGroupId(0);
    const row_cta: u32 = cta_id / tok_tiles;
    const tok_tile: u32 = cta_id - row_cta * tok_tiles;
    const g_cta_n: u32 = row_cta * 64;
    const cta_m: u32 = tok_tile * cfg.bm;
    const b1: u32 = n0 + n1;
    const b2: u32 = b1 + n2;
    var w_sel = w3;
    var out_sel = out3;
    var n_sel = n3;
    var local_n = g_cta_n - b2;
    if (g_cta_n < n0) {
        w_sel = w0;
        out_sel = out0;
        n_sel = n0;
        local_n = g_cta_n;
    } else if (g_cta_n < b1) {
        w_sel = w1;
        out_sel = out1;
        n_sel = n1;
        local_n = g_cta_n - n0;
    } else if (g_cta_n < b2) {
        w_sel = w2;
        out_sel = out2;
        n_sel = n2;
        local_n = g_cta_n - b1;
    }
    gemmQ4kImma64Core(cfg, smem_sa, smem_sb, smem_xs, smem_xm, smem_ws, smem_wm, w_sel, x_q8, x_sc, x_sum, out_sel, n_sel, local_n, cta_m, k_cols, n_tok);
}

inline fn warpSumF32(val: f32) f32 {
    var x = val;
    inline for (.{ 16, 8, 4, 2, 1 }) |off| {
        const bits: u32 = @bitCast(x);
        const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[off], 0x1f, 0xffffffff;"
            : [out] "=r" (-> u32),
            : [in] "r" (bits),
              [off] "r" (@as(u32, off)),
        );
        x += @as(f32, @bitCast(other));
    }
    return x;
}

inline fn shflIdxF32(val: f32, src_lane: u32) f32 {
    const bits: u32 = @bitCast(val);
    const other = asm volatile ("shfl.sync.idx.b32 %[out], %[in], %[src], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (bits),
          [src] "r" (src_lane),
    );
    return @bitCast(other);
}

inline fn shflBflyU32(val: u32, off: u32) u32 {
    return asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[off], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (val),
          [off] "r" (off),
    );
}

/// Transposes a `4 × 4` matrix of `u32` words held across 4 consecutive lanes (`tid4 = 0..3`)
/// in 4 `SHFL.BFLY` instructions and zero SMEM, turning `LDG.E.128` `64 B` row loads into
/// `IMMA.16832` `B`-operand register layout.
inline fn transpose4x4U32(v: @Vector(4, u32), tid4: u32) [4]u32 {
    const p1: bool = (tid4 & 1) != 0;
    const r0 = shflBflyU32(if (p1) v[0] else v[1], 1);
    const r2 = shflBflyU32(if (p1) v[2] else v[3], 1);
    const t0: u32 = if (p1) r0 else v[0];
    const t1: u32 = if (p1) v[1] else r0;
    const t2: u32 = if (p1) r2 else v[2];
    const t3: u32 = if (p1) v[3] else r2;

    const p2: bool = (tid4 & 2) != 0;
    const y0 = shflBflyU32(if (p2) t0 else t2, 2);
    const y1 = shflBflyU32(if (p2) t1 else t3, 2);
    return .{
        if (p2) y0 else t0,
        if (p2) y1 else t1,
        if (p2) t2 else y0,
        if (p2) t3 else y1,
    };
}

/// Software-pipelined register-direct GGUF `Q4_K` × `Q8_1`/`Q8_0` `sm_86` `IMMA.16832` GEMM
/// (`BM = max_m ∈ {8, 16}`, `BN = 64` = `8` warps/CTA (`256` threads), `BK = 256`, double-buffered
/// `X` SMEM = `1` `barSync` per superblock, `LDG.E.128` weight loads + 4×4 `SHFL.BFLY` transpose, `#157`).
///
/// Using `8` warps/CTA (`256` threads) shares one `10.1 KiB` (`max_m=16`) or `5.1 KiB` (`max_m=8`)
/// `X` tile across `2×` more warps -> doubles SM occupancy (`32–40` warps/SM) and halves `X` traffic.
/// Supports arbitrary `(w_base, out, n_rows, local_cta_n)` for single, dual (`Gate+Up`), and quad
/// (`Q+K+V+Gate`) fused projections.
pub inline fn gemmQ4kImma16DirectCore(
    comptime max_m: u32,
    comptime has_x_sum: bool,
    smem_sa: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_xm: [*]addrspace(.shared) f32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out: [*]f32,
    n_rows: u32,
    local_cta_n: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    @setFloatMode(.optimized);
    comptime std.debug.assert(max_m == 8 or max_m == 16);
    const row_stride_u32: u32 = 65;
    const sa_buf_u32: u32 = max_m * row_stride_u32;
    const sc_buf_f32: u32 = 8 * max_m;

    const cta_n: u32 = local_cta_n;
    const cta_m: u32 = @workGroupId(1) * max_m;
    const tid: u32 = @workItemId(0); // 0..255 (8 warps)
    const warp_id: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const warp_n: u32 = warp_id * 8;
    const group: u32 = lane >> 2;
    const tid4: u32 = lane & 3;

    const V4 = @Vector(4, u32);
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));
    const k_v4: u32 = k_cols >> 4;
    const n_blocks: u32 = k_cols >> 5;
    const n_sb: u32 = k_cols >> 8;
    const row_bytes: usize = @as(usize, n_sb) * 144;

    // `X` staging: `max_m * 16` V4s (256 for max_m=16 -> 1/thread; 128 for max_m=8 -> tid < 128).
    const xr: u32 = tid >> 4;
    const xc4: u32 = tid & 15;
    const load_x: bool = (max_m == 16) or (tid < 128);
    const gr_x: u32 = cta_m + xr;
    const x_valid: bool = load_x and (gr_x < n_tok);
    const x_ptr = x_v4 + @as(usize, if (x_valid) gr_x else 0) * k_v4 + xc4;
    const sa_off: u32 = xr * row_stride_u32 + xc4 * 4;

    // Scale/sum staging: `max_m * 8` floats (128 for max_m=16, 64 for max_m=8).
    const sr: u32 = tid >> 3;
    const ss: u32 = tid & 7;
    const load_s: bool = tid < sc_buf_f32;
    const gr_s: u32 = cta_m + sr;
    const s_valid: bool = load_s and (gr_s < n_tok);
    const s_row_base: usize = @as(usize, if (s_valid) gr_s else 0) * n_blocks + ss;
    const sc_store_idx: u32 = ss * max_m + sr;

    const my_gn: u32 = cta_n + warp_n + group;
    const my_gn_safe: u32 = if (my_gn < n_rows) my_gn else (n_rows - 1);
    const my_row_ptr = w_base + @as(usize, my_gn_safe) * row_bytes;

    const r0: u32 = group;
    const r1: u32 = r0 + 8;
    const sa_r0: u32 = r0 * row_stride_u32;
    const sa_r1: u32 = if (comptime max_m == 16) r1 * row_stride_u32 else 0;
    const src_lane0: u32 = (tid4 * 2) * 4;
    const src_lane1: u32 = (tid4 * 2 + 1) * 4;

    const n_acc: usize = if (comptime max_m == 16) 4 else 2;
    var acc: [n_acc]f32 = @splat(0.0);
    if (n_sb == 0) return;

    // Prologue: load superblock 0 (`3 × LDG.E.128` weights + `X`) into buffer 0.
    var hdr_cur: V4 = @as(*align(16) const V4, @ptrCast(@alignCast(my_row_ptr))).*;
    const qs0_v4: [*]align(16) const V4 = @ptrCast(@alignCast(my_row_ptr + 16));
    var qs_lo_cur: V4 = qs0_v4[tid4];
    var qs_hi_cur: V4 = qs0_v4[4 + tid4];
    {
        if (load_x) {
            const va: V4 = if (x_valid) x_ptr[0] else @splat(0);
            smem_sa[sa_off + 0] = va[0];
            smem_sa[sa_off + 1] = va[1];
            smem_sa[sa_off + 2] = va[2];
            smem_sa[sa_off + 3] = va[3];
        }
        if (load_s) {
            const xs_val: f32 = if (s_valid) x_sc[s_row_base] else 0.0;
            const xm_val: f32 = if (s_valid) blk_xm0: {
                if (comptime has_x_sum) {
                    break :blk_xm0 x_sum.?[s_row_base];
                } else {
                    const xr_p = x_q8 + s_row_base * 8;
                    var si: i32 = 0;
                    inline for (0..8) |w_i| si = dp4a(0x0101_0101, xr_p[w_i], si);
                    break :blk_xm0 @as(f32, @floatFromInt(si)) * xs_val;
                }
            } else 0.0;
            smem_xs[sc_store_idx] = xs_val;
            smem_xm[sc_store_idx] = xm_val;
        }
    }
    barSync();

    var cur_buf: u32 = 0;
    var sb: u32 = 0;
    while (sb < n_sb) : (sb += 1) {
        const nxt_buf: u32 = cur_buf ^ 1;
        const sa_cur = smem_sa + cur_buf * sa_buf_u32;
        const xs_cur = smem_xs + cur_buf * sc_buf_f32;
        const xm_cur = smem_xm + cur_buf * sc_buf_f32;

        const d_f = f16ToF32(@truncate(hdr_cur[0]));
        const dm_f = f16ToF32(@truncate(hdr_cur[0] >> 16));

        // Phase A: transpose `qs_lo_cur` (4 SHFL) and compute pairs 0..1 (`sub = 0..3`).
        const qt_lo = transpose4x4U32(qs_lo_cur, tid4);
        inline for (0..2) |c| {
            const ql = qt_lo[c * 2];
            const qh = qt_lo[c * 2 + 1];
            inline for (0..2) |ks| {
                const sub: u32 = @as(u32, @intCast(c * 2 + ks));
                const b0: u32 = if (ks == 0) (ql & 0x0f0f_0f0f) else ((ql >> 4) & 0x0f0f_0f0f);
                const b1: u32 = if (ks == 0) (qh & 0x0f0f_0f0f) else ((qh >> 4) & 0x0f0f_0f0f);
                const fm = decodeQ4kSubScaleMin(hdr_cur, d_f, dm_f, sub);
                const ws0 = shflIdxF32(fm.d, src_lane0);
                const ws1 = shflIdxF32(fm.d, src_lane1);
                const wm0 = shflIdxF32(fm.m, src_lane0);
                const wm1 = shflIdxF32(fm.m, src_lane1);
                const a_col0: u32 = sub * 8 + tid4;
                const a_col1: u32 = a_col0 + 4;
                const d = imma16832(
                    sa_cur[sa_r0 + a_col0],
                    if (comptime max_m == 16) sa_cur[sa_r1 + a_col0] else 0,
                    sa_cur[sa_r0 + a_col1],
                    if (comptime max_m == 16) sa_cur[sa_r1 + a_col1] else 0,
                    b0,
                    b1,
                );
                const xs0 = xs_cur[sub * max_m + r0];
                const xm0 = xm_cur[sub * max_m + r0];
                const c0 = @mulAdd(f32, -xm0, wm0, acc[0]);
                const c1 = @mulAdd(f32, -xm0, wm1, acc[1]);
                acc[0] = @mulAdd(f32, @floatFromInt(d.d0), xs0 * ws0, c0);
                acc[1] = @mulAdd(f32, @floatFromInt(d.d1), xs0 * ws1, c1);
                if (comptime max_m == 16) {
                    const xs1 = xs_cur[sub * max_m + r1];
                    const xm1 = xm_cur[sub * max_m + r1];
                    const c2 = @mulAdd(f32, -xm1, wm0, acc[2]);
                    const c3 = @mulAdd(f32, -xm1, wm1, acc[3]);
                    acc[2] = @mulAdd(f32, @floatFromInt(d.d2), xs1 * ws0, c2);
                    acc[3] = @mulAdd(f32, @floatFromInt(d.d3), xs1 * ws1, c3);
                }
            }
        }

        // Prefetch superblock `sb + 1` in 3 coalesced `LDG.E.128` weight loads while Phase B computes!
        const sb_nxt: u32 = if (sb + 1 < n_sb) (sb + 1) else sb;
        const sb_nxt_off: usize = @as(usize, sb_nxt) * 144;
        const bp_nxt = my_row_ptr + sb_nxt_off;
        const hdr_nxt: V4 = @as(*align(16) const V4, @ptrCast(@alignCast(bp_nxt))).*;
        const qs_nxt_v4: [*]align(16) const V4 = @ptrCast(@alignCast(bp_nxt + 16));
        const qs_lo_nxt: V4 = qs_nxt_v4[tid4];
        const qs_hi_nxt: V4 = qs_nxt_v4[4 + tid4];
        const va_nxt: V4 = if (x_valid) x_ptr[@as(usize, sb_nxt) * 16] else @splat(0);
        const bidx_nxt: usize = s_row_base + @as(usize, sb_nxt) * 8;
        const xs_nxt_val: f32 = if (s_valid) x_sc[bidx_nxt] else 0.0;
        const xm_nxt_val: f32 = if (s_valid) blk_xmn: {
            if (comptime has_x_sum) {
                break :blk_xmn x_sum.?[bidx_nxt];
            } else {
                const xr_p = x_q8 + bidx_nxt * 8;
                var si: i32 = 0;
                inline for (0..8) |w_i| si = dp4a(0x0101_0101, xr_p[w_i], si);
                break :blk_xmn @as(f32, @floatFromInt(si)) * xs_nxt_val;
            }
        } else 0.0;

        // Phase B: transpose `qs_hi_cur` (4 SHFL) and compute pairs 2..3 (`sub = 4..7`) overlapping HBM!
        const qt_hi = transpose4x4U32(qs_hi_cur, tid4);
        inline for (0..2) |c| {
            const ql = qt_hi[c * 2];
            const qh = qt_hi[c * 2 + 1];
            inline for (0..2) |ks| {
                const sub: u32 = @as(u32, @intCast(4 + c * 2 + ks));
                const b0: u32 = if (ks == 0) (ql & 0x0f0f_0f0f) else ((ql >> 4) & 0x0f0f_0f0f);
                const b1: u32 = if (ks == 0) (qh & 0x0f0f_0f0f) else ((qh >> 4) & 0x0f0f_0f0f);
                const fm = decodeQ4kSubScaleMin(hdr_cur, d_f, dm_f, sub);
                const ws0 = shflIdxF32(fm.d, src_lane0);
                const ws1 = shflIdxF32(fm.d, src_lane1);
                const wm0 = shflIdxF32(fm.m, src_lane0);
                const wm1 = shflIdxF32(fm.m, src_lane1);
                const a_col0: u32 = sub * 8 + tid4;
                const a_col1: u32 = a_col0 + 4;
                const d = imma16832(
                    sa_cur[sa_r0 + a_col0],
                    if (comptime max_m == 16) sa_cur[sa_r1 + a_col0] else 0,
                    sa_cur[sa_r0 + a_col1],
                    if (comptime max_m == 16) sa_cur[sa_r1 + a_col1] else 0,
                    b0,
                    b1,
                );
                const xs0 = xs_cur[sub * max_m + r0];
                const xm0 = xm_cur[sub * max_m + r0];
                const c0 = @mulAdd(f32, -xm0, wm0, acc[0]);
                const c1 = @mulAdd(f32, -xm0, wm1, acc[1]);
                acc[0] = @mulAdd(f32, @floatFromInt(d.d0), xs0 * ws0, c0);
                acc[1] = @mulAdd(f32, @floatFromInt(d.d1), xs0 * ws1, c1);
                if (comptime max_m == 16) {
                    const xs1 = xs_cur[sub * max_m + r1];
                    const xm1 = xm_cur[sub * max_m + r1];
                    const c2 = @mulAdd(f32, -xm1, wm0, acc[2]);
                    const c3 = @mulAdd(f32, -xm1, wm1, acc[3]);
                    acc[2] = @mulAdd(f32, @floatFromInt(d.d2), xs1 * ws0, c2);
                    acc[3] = @mulAdd(f32, @floatFromInt(d.d3), xs1 * ws1, c3);
                }
            }
        }

        // Stage next `X` into `nxt_buf` and sync ONCE per superblock!
        const sa_nxt = smem_sa + nxt_buf * sa_buf_u32;
        const xs_nxt = smem_xs + nxt_buf * sc_buf_f32;
        const xm_nxt = smem_xm + nxt_buf * sc_buf_f32;
        if (load_x) {
            sa_nxt[sa_off + 0] = va_nxt[0];
            sa_nxt[sa_off + 1] = va_nxt[1];
            sa_nxt[sa_off + 2] = va_nxt[2];
            sa_nxt[sa_off + 3] = va_nxt[3];
        }
        if (load_s) {
            xs_nxt[sc_store_idx] = xs_nxt_val;
            xm_nxt[sc_store_idx] = xm_nxt_val;
        }

        hdr_cur = hdr_nxt;
        qs_lo_cur = qs_lo_nxt;
        qs_hi_cur = qs_hi_nxt;
        cur_buf = nxt_buf;
        barSync();
    }

    const gr0: u32 = cta_m + group;
    const gc0: u32 = cta_n + warp_n + tid4 * 2;
    const gc1: u32 = gc0 + 1;
    if (gr0 < n_tok) {
        const row_off = @as(usize, gr0) * n_rows;
        if (gc0 < n_rows) out[row_off + gc0] = acc[0];
        if (gc1 < n_rows) out[row_off + gc1] = acc[1];
    }
    if (comptime max_m == 16) {
        const gr1: u32 = gr0 + 8;
        if (gr1 < n_tok) {
            const row_off = @as(usize, gr1) * n_rows;
            if (gc0 < n_rows) out[row_off + gc0] = acc[2];
            if (gc1 < n_rows) out[row_off + gc1] = acc[3];
        }
    }
}

/// Single-matrix entry point for `gemmQ4kImma16DirectCore` (`BN = 64`, `block = 256`).
pub inline fn gemmQ4kImma16Direct(
    comptime max_m: u32,
    comptime has_x_sum: bool,
    smem_sa: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_xm: [*]addrspace(.shared) f32,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    gemmQ4kImma16DirectCore(max_m, has_x_sum, smem_sa, smem_xs, smem_xm, w_base, x_q8, x_sc, x_sum, out, n_rows, @workGroupId(0) * 64, k_cols, n_tok);
}

/// Fused Dual-matrix (`FFN Gate + Up`) entry point for `gemmQ4kImma16DirectCore` (`n0 % 64 == 0`, `BN = 64`, `block = 256`).
pub inline fn gemmQ4kImma16DirectDual(
    comptime max_m: u32,
    comptime has_x_sum: bool,
    smem_sa: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_xm: [*]addrspace(.shared) f32,
    w0: [*]const u8,
    w1: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    n0: u32,
    n1: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    const g_cta_n: u32 = @workGroupId(0) * 64;
    const use_0 = g_cta_n < n0;
    const w_sel = if (use_0) w0 else w1;
    const out_sel = if (use_0) out0 else out1;
    const n_sel = if (use_0) n0 else n1;
    const local_n = if (use_0) g_cta_n else (g_cta_n - n0);
    gemmQ4kImma16DirectCore(max_m, has_x_sum, smem_sa, smem_xs, smem_xm, w_sel, x_q8, x_sc, x_sum, out_sel, n_sel, local_n, k_cols, n_tok);
}

/// Fused Triple-matrix (`Q + K + V`) entry point for `gemmQ4kImma16DirectCore` (`n0,n1 % 64 == 0`, `BN = 64`, `block = 256`).
pub inline fn gemmQ4kImma16DirectTriple(
    comptime max_m: u32,
    comptime has_x_sum: bool,
    smem_sa: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_xm: [*]addrspace(.shared) f32,
    w0: [*]const u8,
    w1: [*]const u8,
    w2: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    out2: [*]f32,
    n0: u32,
    n1: u32,
    n2: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    const g_cta_n: u32 = @workGroupId(0) * 64;
    const b1: u32 = n0 + n1;
    var w_sel = w2;
    var out_sel = out2;
    var n_sel = n2;
    var local_n = g_cta_n - b1;
    if (g_cta_n < n0) {
        w_sel = w0;
        out_sel = out0;
        n_sel = n0;
        local_n = g_cta_n;
    } else if (g_cta_n < b1) {
        w_sel = w1;
        out_sel = out1;
        n_sel = n1;
        local_n = g_cta_n - n0;
    }
    gemmQ4kImma16DirectCore(max_m, has_x_sum, smem_sa, smem_xs, smem_xm, w_sel, x_q8, x_sc, x_sum, out_sel, n_sel, local_n, k_cols, n_tok);
}

/// Fused Quad-matrix (`Q + K + V + Gate`) entry point for `gemmQ4kImma16DirectCore` (`n0,n1,n2 % 64 == 0`, `BN = 64`, `block = 256`).
pub inline fn gemmQ4kImma16DirectQuad(
    comptime max_m: u32,
    comptime has_x_sum: bool,
    smem_sa: [*]addrspace(.shared) u32,
    smem_xs: [*]addrspace(.shared) f32,
    smem_xm: [*]addrspace(.shared) f32,
    w0: [*]const u8,
    w1: [*]const u8,
    w2: [*]const u8,
    w3: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out0: [*]f32,
    out1: [*]f32,
    out2: [*]f32,
    out3: [*]f32,
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    const g_cta_n: u32 = @workGroupId(0) * 64;
    const b1: u32 = n0 + n1;
    const b2: u32 = b1 + n2;
    var w_sel = w3;
    var out_sel = out3;
    var n_sel = n3;
    var local_n = g_cta_n - b2;
    if (g_cta_n < n0) {
        w_sel = w0;
        out_sel = out0;
        n_sel = n0;
        local_n = g_cta_n;
    } else if (g_cta_n < b1) {
        w_sel = w1;
        out_sel = out1;
        n_sel = n1;
        local_n = g_cta_n - n0;
    } else if (g_cta_n < b2) {
        w_sel = w2;
        out_sel = out2;
        n_sel = n2;
        local_n = g_cta_n - b1;
    }
    gemmQ4kImma16DirectCore(max_m, has_x_sum, smem_sa, smem_xs, smem_xm, w_sel, x_q8, x_sc, x_sum, out_sel, n_sel, local_n, k_cols, n_tok);
}

inline fn shflBflyI32Mask(val: i32, off: u32, mask: u32) i32 {
    const bits: u32 = @bitCast(val);
    const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[off], 0x1f, %[mask];"
        : [out] "=r" (-> u32),
        : [in] "r" (bits),
          [off] "r" (off),
          [mask] "r" (mask),
    );
    return @bitCast(other);
}

/// Single-row `W=1` `LDG.E.128` `Q4_K` GEMV core for arbitrary `(w_base, out, local_row)`.
pub inline fn mmvqQ4kW1Row(
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: [*]const f32,
    out: [*]f32,
    out_row: u32,
    n_rows: u32,
    k_cols: u32,
) void {
    @setFloatMode(.optimized);
    if (out_row >= n_rows) return;
    const V4 = @Vector(4, u32);
    const lane: u32 = @workItemId(0) & 31;
    const n_sb: u32 = k_cols >> 8;
    const row_ptr = w_base + @as(usize, out_row) * @as(usize, n_sb) * 144;
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));

    const g: u32 = lane >> 3;
    const l8: u32 = lane & 7;
    const pair: u32 = l8 >> 1;
    const half: u32 = l8 & 1;
    const sub_lo: u32 = pair * 2;
    const sub_hi: u32 = sub_lo + 1;
    const qs_byte_off: usize = 16 + @as(usize, l8) * 16;

    var acc: f32 = 0.0;
    var blk: u32 = g;
    while (blk < n_sb) : (blk += 4) {
        const bp = row_ptr + @as(usize, blk) * 144;
        const hdr: V4 = @as(*align(16) const V4, @ptrCast(@alignCast(bp))).*;
        const qw: V4 = @as(*align(16) const V4, @ptrCast(@alignCast(bp + qs_byte_off))).*;

        const s_lo: usize = @as(usize, blk) * 8 + sub_lo;
        const s_hi: usize = s_lo + 1;
        const x_lo: V4 = x_v4[s_lo * 2 + half];
        const x_hi: V4 = x_v4[s_hi * 2 + half];

        var dp_lo: i32 = 0;
        dp_lo = dp4a(qw[0] & 0x0f0f_0f0f, x_lo[0], dp_lo);
        dp_lo = dp4a(qw[1] & 0x0f0f_0f0f, x_lo[1], dp_lo);
        dp_lo = dp4a(qw[2] & 0x0f0f_0f0f, x_lo[2], dp_lo);
        dp_lo = dp4a(qw[3] & 0x0f0f_0f0f, x_lo[3], dp_lo);

        var dp_hi: i32 = 0;
        dp_hi = dp4a((qw[0] >> 4) & 0x0f0f_0f0f, x_hi[0], dp_hi);
        dp_hi = dp4a((qw[1] >> 4) & 0x0f0f_0f0f, x_hi[1], dp_hi);
        dp_hi = dp4a((qw[2] >> 4) & 0x0f0f_0f0f, x_hi[2], dp_hi);
        dp_hi = dp4a((qw[3] >> 4) & 0x0f0f_0f0f, x_hi[3], dp_hi);

        // Combine `(half=0, half=1)` in exact `i32` so each 32-elem sub-block matches `IMMA.16832`
        // bit-for-bit before FP32 scaling, while halving FP32 FMAs and scale/sum loads.
        const grp_mask: u32 = @as(u32, 0xff) << @as(u5, @intCast(g * 8));
        const dp_lo_32: i32 = dp_lo + shflBflyI32Mask(dp_lo, 1, grp_mask);
        const dp_hi_32: i32 = dp_hi + shflBflyI32Mask(dp_hi, 1, grp_mask);
        if (half == 0) {
            const d_f = f16ToF32(@truncate(hdr[0]));
            const dm_f = f16ToF32(@truncate(hdr[0] >> 16));
            const f_lo = decodeQ4kSubScaleMin(hdr, d_f, dm_f, sub_lo);
            const f_hi = decodeQ4kSubScaleMin(hdr, d_f, dm_f, sub_hi);
            const c_lo = @mulAdd(f32, -x_sum[s_lo], f_lo.m, acc);
            const c_lo2 = @mulAdd(f32, @floatFromInt(dp_lo_32), x_sc[s_lo] * f_lo.d, c_lo);
            const c_hi = @mulAdd(f32, -x_sum[s_hi], f_hi.m, c_lo2);
            acc = @mulAdd(f32, @floatFromInt(dp_hi_32), x_sc[s_hi] * f_hi.d, c_hi);
        }
    }
    const tot = warpSumF32(acc);
    if (lane == 0) out[out_row] = tot;
}

/// Coalesced `LDG.E.128` GGUF `Q4_K` × `Q8_1`/`Q8_0` `dp4a` GEMV / small-batch MMVQ (`#157`).
///
/// Designed for memory-bandwidth-bound `W = 1..16` decode & DFlash-2 verify/draft on `sm_86`:
/// - `1` warp (`32` lanes) computes `1` output row (`4` warps/CTA = `4` rows/CTA, `0 B` SMEM, `0` barriers).
/// - `4` groups of `8` lanes process `4` consecutive `Q4_K` superblocks (`1,024` K-elems) in parallel:
///   each 8-lane group loads one full `128 B` `qs` array in ONE `100%`-coalesced `LDG.E.128` wave
///   plus ONE L1-broadcast `LDG.E.128` header load, issuing `8` `IDP4A` instructions per `LDG.E.128` per token.
/// - L2-friendly 1D CTA ordering (`row_cta = cta_id / tok_tiles`, `tok_tile = cta_id % tok_tiles`)
///   so `W = 16` (`tok_tiles = 2`) reuses the same weight rows from L2 cache across token tiles.
/// - Zero inner-loop branches (safe for arbitrary `n_tok >= 1` and any `k_cols % 256 == 0`).
/// - Grid: `(ceil(n_rows / 4) * ceil(n_tok / tile_m), 1, 1)`, Block: `(128, 1, 1)`.
pub inline fn mmvqQ4k(
    comptime tile_m: u32,
    comptime has_x_sum: bool,
    w_base: [*]const u8,
    x_q8: [*]const u32,
    x_sc: [*]const f32,
    x_sum: ?[*]const f32,
    out: [*]f32,
    n_rows: u32,
    k_cols: u32,
    n_tok: u32,
) void {
    @setFloatMode(.optimized);
    comptime std.debug.assert(tile_m >= 1 and tile_m <= 8);
    const V4 = @Vector(4, u32);

    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;

    const tok_tiles: u32 = if (comptime tile_m == 1) n_tok else (n_tok + tile_m - 1) / tile_m;
    const cta_id: u32 = @workGroupId(0);
    const row_cta: u32 = if (comptime tile_m == 1) cta_id else cta_id / tok_tiles;
    const tok_tile: u32 = if (comptime tile_m == 1) 0 else cta_id - row_cta * tok_tiles;

    const out_row: u32 = row_cta * 4 + warp;
    if (out_row >= n_rows) return;
    const tok_base: u32 = tok_tile * tile_m;

    const n_sb: u32 = k_cols >> 8;
    const n_sub32: usize = k_cols >> 5;
    const k_v4: usize = k_cols >> 4;
    const row_ptr = w_base + @as(usize, out_row) * @as(usize, n_sb) * 144;
    const x_v4: [*]const V4 = @ptrCast(@alignCast(x_q8));

    // 4 groups of 8 lanes: `g` selects superblock lane (0..3), `l8` selects 16 B slice of 128 B `qs`.
    const g: u32 = lane >> 3;
    const l8: u32 = lane & 7;
    const pair: u32 = l8 >> 1; // 0..3
    const half: u32 = l8 & 1; // 0 = elems 0..15, 1 = elems 16..31
    const sub_lo: u32 = pair * 2;
    const sub_hi: u32 = sub_lo + 1;
    const qs_byte_off: usize = 16 + @as(usize, l8) * 16;

    // Precompute clamped token offsets once outside the K-loop (zero branches inside K-loop).
    var tok_q_off: [tile_m]usize = undefined;
    var tok_s_off: [tile_m]usize = undefined;
    inline for (0..tile_m) |r| {
        const tr: usize = @min(tok_base + @as(u32, @intCast(r)), n_tok - 1);
        tok_q_off[r] = tr * k_v4;
        tok_s_off[r] = tr * n_sub32;
    }

    var acc: [tile_m]f32 = @splat(0.0);

    var blk: u32 = g;
    while (blk < n_sb) : (blk += 4) {
        const bp = row_ptr + @as(usize, blk) * 144;
        const hdr: V4 = @as(*align(16) const V4, @ptrCast(@alignCast(bp))).*;
        const qw: V4 = @as(*align(16) const V4, @ptrCast(@alignCast(bp + qs_byte_off))).*;

        const d_f = f16ToF32(@truncate(hdr[0]));
        const dm_f = f16ToF32(@truncate(hdr[0] >> 16));
        const f_lo = decodeQ4kSubScaleMin(hdr, d_f, dm_f, sub_lo);
        const f_hi = decodeQ4kSubScaleMin(hdr, d_f, dm_f, sub_hi);

        const w_lo0: u32 = qw[0] & 0x0f0f_0f0f;
        const w_lo1: u32 = qw[1] & 0x0f0f_0f0f;
        const w_lo2: u32 = qw[2] & 0x0f0f_0f0f;
        const w_lo3: u32 = qw[3] & 0x0f0f_0f0f;
        const w_hi0: u32 = (qw[0] >> 4) & 0x0f0f_0f0f;
        const w_hi1: u32 = (qw[1] >> 4) & 0x0f0f_0f0f;
        const w_hi2: u32 = (qw[2] >> 4) & 0x0f0f_0f0f;
        const w_hi3: u32 = (qw[3] >> 4) & 0x0f0f_0f0f;

        const s_lo: usize = @as(usize, blk) * 8 + sub_lo;
        const s_hi: usize = s_lo + 1;
        const v4_lo: usize = s_lo * 2 + half;
        const v4_hi: usize = s_hi * 2 + half;

        inline for (0..tile_m) |r| {
            const x_lo: V4 = x_v4[tok_q_off[r] + v4_lo];
            const x_hi: V4 = x_v4[tok_q_off[r] + v4_hi];

            var dp_lo: i32 = 0;
            dp_lo = dp4a(w_lo0, x_lo[0], dp_lo);
            dp_lo = dp4a(w_lo1, x_lo[1], dp_lo);
            dp_lo = dp4a(w_lo2, x_lo[2], dp_lo);
            dp_lo = dp4a(w_lo3, x_lo[3], dp_lo);

            var dp_hi: i32 = 0;
            dp_hi = dp4a(w_hi0, x_hi[0], dp_hi);
            dp_hi = dp4a(w_hi1, x_hi[1], dp_hi);
            dp_hi = dp4a(w_hi2, x_hi[2], dp_hi);
            dp_hi = dp4a(w_hi3, x_hi[3], dp_hi);

            const sc_lo = x_sc[tok_s_off[r] + s_lo];
            const sc_hi = x_sc[tok_s_off[r] + s_hi];

            const grp_mask: u32 = @as(u32, 0xff) << @as(u5, @intCast(g * 8));
            if (comptime has_x_sum) {
                const dp_lo_32: i32 = dp_lo + shflBflyI32Mask(dp_lo, 1, grp_mask);
                const dp_hi_32: i32 = dp_hi + shflBflyI32Mask(dp_hi, 1, grp_mask);
                if (half == 0) {
                    const c_lo = @mulAdd(f32, -x_sum.?[tok_s_off[r] + s_lo], f_lo.m, acc[r]);
                    const c_lo2 = @mulAdd(f32, @floatFromInt(dp_lo_32), sc_lo * f_lo.d, c_lo);
                    const c_hi = @mulAdd(f32, -x_sum.?[tok_s_off[r] + s_hi], f_hi.m, c_lo2);
                    acc[r] = @mulAdd(f32, @floatFromInt(dp_hi_32), sc_hi * f_hi.d, c_hi);
                }
            } else {
                var sum_lo: i32 = 0;
                sum_lo = dp4a(0x0101_0101, x_lo[0], sum_lo);
                sum_lo = dp4a(0x0101_0101, x_lo[1], sum_lo);
                sum_lo = dp4a(0x0101_0101, x_lo[2], sum_lo);
                sum_lo = dp4a(0x0101_0101, x_lo[3], sum_lo);
                var sum_hi: i32 = 0;
                sum_hi = dp4a(0x0101_0101, x_hi[0], sum_hi);
                sum_hi = dp4a(0x0101_0101, x_hi[1], sum_hi);
                sum_hi = dp4a(0x0101_0101, x_hi[2], sum_hi);
                sum_hi = dp4a(0x0101_0101, x_hi[3], sum_hi);
                const dp_lo_32: i32 = dp_lo + shflBflyI32Mask(dp_lo, 1, grp_mask);
                const dp_hi_32: i32 = dp_hi + shflBflyI32Mask(dp_hi, 1, grp_mask);
                const sum_lo_32: i32 = sum_lo + shflBflyI32Mask(sum_lo, 1, grp_mask);
                const sum_hi_32: i32 = sum_hi + shflBflyI32Mask(sum_hi, 1, grp_mask);
                if (half == 0) {
                    const c_lo = @mulAdd(f32, @floatFromInt(-sum_lo_32), sc_lo * f_lo.m, acc[r]);
                    const c_lo2 = @mulAdd(f32, @floatFromInt(dp_lo_32), sc_lo * f_lo.d, c_lo);
                    const c_hi = @mulAdd(f32, @floatFromInt(-sum_hi_32), sc_hi * f_hi.m, c_lo2);
                    acc[r] = @mulAdd(f32, @floatFromInt(dp_hi_32), sc_hi * f_hi.d, c_hi);
                }
            }
        }
    }

    inline for (0..tile_m) |r| {
        const tot = warpSumF32(acc[r]);
        const tr: u32 = tok_base + @as(u32, @intCast(r));
        if (lane == 0 and tr < n_tok) {
            out[@as(usize, tr) * n_rows + out_row] = tot;
        }
    }
}

test "decodeMxfp4x4 matches exact OCP E2M1 doubled LUT" {
    const lut = [16]i8{
        0, 1,  2,  3,  4,  6,  8,  12,
        0, -1, -2, -3, -4, -6, -8, -12,
    };
    for (0..16) |n0| {
        for (0..16) |n1| {
            const n2: usize = (n0 * 5 + 3) & 15;
            const n3: usize = (n1 * 7 + 1) & 15;
            const codes: u32 = @as(u32, @intCast(n0)) |
                (@as(u32, @intCast(n1)) << 4) |
                (@as(u32, @intCast(n2)) << 8) |
                (@as(u32, @intCast(n3)) << 12);
            const dec = decodeMxfp4x4(codes);
            try std.testing.expectEqual(lut[n0], @as(i8, @bitCast(@as(u8, @truncate(dec)))));
            try std.testing.expectEqual(lut[n1], @as(i8, @bitCast(@as(u8, @truncate(dec >> 8)))));
            try std.testing.expectEqual(lut[n2], @as(i8, @bitCast(@as(u8, @truncate(dec >> 16)))));
            try std.testing.expectEqual(lut[n3], @as(i8, @bitCast(@as(u8, @truncate(dec >> 24)))));
        }
    }
}

test "e8m0HalfScale and dp4a CPU twins match exact arithmetic" {
    try std.testing.expectEqual(@as(f32, 0.0), e8m0HalfScale(0));
    try std.testing.expectEqual(@as(f32, 0.0), e8m0HalfScale(255));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), e8m0HalfScale(127), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), e8m0HalfScale(128), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), e8m0HalfScale(126), 1e-7);
    try std.testing.expect(e8m0HalfScale(1) > 0.0);

    const a: u32 = @as(u32, @as(u8, @bitCast(@as(i8, -12)))) |
        (@as(u32, @as(u8, @bitCast(@as(i8, 6)))) << 8) |
        (@as(u32, @as(u8, @bitCast(@as(i8, -3)))) << 16) |
        (@as(u32, @as(u8, @bitCast(@as(i8, 4)))) << 24);
    const b: u32 = @as(u32, @as(u8, @bitCast(@as(i8, 10)))) |
        (@as(u32, @as(u8, @bitCast(@as(i8, -20)))) << 8) |
        (@as(u32, @as(u8, @bitCast(@as(i8, 5)))) << 16) |
        (@as(u32, @as(u8, @bitCast(@as(i8, 7)))) << 24);
    const expected: i32 = 100 + (-12 * 10) + (6 * -20) + (-3 * 5) + (4 * 7);
    try std.testing.expectEqual(expected, dp4a(a, b, 100));
}

test "applySign4NonZero is bit-exact for all non-zero magnitudes [6..63] and sign masks [0..15]" {
    for (0..16) |s4| {
        for ([_]u8{ 6, 17, 31, 63 }) |b0| {
            for ([_]u8{ 7, 42, 63 }) |b1| {
                const b2: u8 = if ((b0 & 1) == 0) 9 else 55;
                const b3: u8 = if ((b1 & 1) == 0) 63 else 12;
                const w: u32 = @as(u32, b0) | (@as(u32, b1) << 8) | (@as(u32, b2) << 16) | (@as(u32, b3) << 24);
                const got = applySign4NonZero(w, @intCast(s4));
                const bytes = [4]u8{ b0, b1, b2, b3 };
                inline for (0..4) |k| {
                    const got_i8: i8 = @bitCast(@as(u8, @truncate(got >> (8 * k))));
                    const want_i8: i8 = if (((s4 >> k) & 1) != 0) -@as(i8, @intCast(bytes[k])) else @as(i8, @intCast(bytes[k]));
                    try std.testing.expectEqual(want_i8, got_i8);
                }
            }
        }
    }
}
