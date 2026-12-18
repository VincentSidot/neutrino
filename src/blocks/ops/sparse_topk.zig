//! Parameterized 3-stage multi-CTA IEEE-754 radix top-K + deterministic
//! smallest-position tie-breaking + Bitonic ascending sort (`#124`).
//!
//! Supports arbitrary power-of-2 `K` (e.g. QSA `K = 512`, DSA `K = 2048`)
//! over `1M+` candidate positions using `LDG.E.128` streaming passes and
//! zero-divergence CTA barriers.

const std = @import("std");
const builtin = @import("builtin");

/// Compile-time geometry for the 3-stage multi-CTA radix top-K selector.
pub const RadixTopKConfig = struct {
    /// Number of top positions to select (power of 2 for Bitonic sort, e.g. `512` or `2048`).
    k: u32,
    /// Number of parallel CTAs launched in Stage 1 (`hist`) and Stage 2 (`filter`).
    n_ctas: u32 = 64,
    /// Maximum boundary-bucket (`b0 == thresh_b0`) candidates buffered in global `cands`.
    max_eq_cands: u32 = 16384,
    /// Threads per CTA (multiple of 32, default `256`).
    threads: u32 = 256,

    /// Total `(pos, key)` pair slots required in the per-token `cands` buffer.
    pub fn candsPairs(comptime self: RadixTopKConfig) usize {
        return @as(usize, self.k) + @as(usize, self.max_eq_cands);
    }
};

inline fn barSync() void {
    if (comptime builtin.cpu.arch == .nvptx64) {
        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
    }
}

inline fn shflBflyU32(val: u32, mask: u32) u32 {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    return asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (val),
          [mask] "r" (mask),
    );
}

inline fn warpBallot(pred: bool) u32 {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    const p: u32 = @intFromBool(pred);
    return asm volatile (
        \\{
        \\  .reg .pred %p;
        \\  setp.ne.u32 %p, %[in], 0;
        \\  vote.sync.ballot.b32 %[out], %p, 0xffffffff;
        \\}
        : [out] "=r" (-> u32),
        : [in] "r" (p),
    );
}

/// Order-preserving IEEE-754 `f32 -> u32` radix key (`-0.0 == +0.0 -> 0x8000_0000`).
pub inline fn floatOrderKey(v: f32) u32 {
    if (v == 0.0) return 0x8000_0000;
    const bits: u32 = @bitCast(v);
    return if ((bits & 0x8000_0000) != 0) ~bits else (bits | 0x8000_0000);
}

/// Stage 1 of multi-CTA radix top-K: builds the 11-bit MSB histogram (`2048` bins)
/// over `scores[0..n_vis]` via `LDG.E.128`, finds `(thresh_b0, gt0)` on the last
/// arriving CTA (`ld.global.cg`), resets `g_meta[2..5]`, and zeroes `g_hist`.
/// When `n_vis <= cfg.k`, CTA 0 writes dense `0..n_vis` directly into `sel_pos`.
pub inline fn stage1Hist(
    comptime cfg: RadixTopKConfig,
    scores: [*]const f32,
    g_hist: [*]u32,
    g_meta: [*]u32,
    sel_pos: [*]u32,
    smem_hist: [*]addrspace(.shared) u32,
    n_vis: u32,
    cta: u32,
    tid: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    if (n_vis <= cfg.k) {
        if (cta == 0) {
            var i = tid;
            while (i < n_vis) : (i += cfg.threads) sel_pos[i] = i;
        }
        return;
    }

    var bi = tid;
    while (bi < 2048) : (bi += cfg.threads) smem_hist[bi] = 0;
    barSync();

    const n_quads = n_vis >> 2;
    const stride: u32 = cfg.n_ctas * cfg.threads;
    var zero_cnt: u32 = 0;
    var q = cta * cfg.threads + tid;
    while (q < n_quads) : (q += stride) {
        const v4 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(scores + @as(usize, q) * 4))).*;
        inline for (0..4) |j| {
            if (v4[j] == 0.0) {
                zero_cnt += 1;
            } else {
                const k = floatOrderKey(v4[j]);
                _ = @atomicRmw(u32, &smem_hist[k >> 21], .Add, 1, .monotonic);
            }
        }
    }
    if (cta == 0 and tid < (n_vis & 3)) {
        const v = scores[(n_quads << 2) + tid];
        if (v == 0.0) {
            zero_cnt += 1;
        } else {
            const k = floatOrderKey(v);
            _ = @atomicRmw(u32, &smem_hist[k >> 21], .Add, 1, .monotonic);
        }
    }
    zero_cnt += shflBflyU32(zero_cnt, 16);
    zero_cnt += shflBflyU32(zero_cnt, 8);
    zero_cnt += shflBflyU32(zero_cnt, 4);
    zero_cnt += shflBflyU32(zero_cnt, 2);
    zero_cnt += shflBflyU32(zero_cnt, 1);
    if ((tid & 31) == 0 and zero_cnt > 0) {
        _ = @atomicRmw(u32, &smem_hist[1024], .Add, zero_cnt, .monotonic);
    }
    barSync();

    bi = tid;
    while (bi < 2048) : (bi += cfg.threads) {
        const c = smem_hist[bi];
        if (c > 0) _ = @atomicRmw(u32, &g_hist[bi], .Add, c, .monotonic);
    }
    barSync();

    if (tid == 0) {
        const done_ptr = &g_meta[2];
        const old = asm volatile ("atom.global.acq_rel.gpu.add.u32 %[old], [%[ptr]], 1;"
            : [old] "=r" (-> u32),
            : [ptr] "l" (done_ptr),
            : .{ .memory = true });
        smem_hist[0] = if (old == cfg.n_ctas - 1) 1 else 0;
    }
    barSync();
    if (smem_hist[0] == 0) return;

    if (tid == 0) {
        var acc: u32 = 0;
        var b0: u32 = 2047;
        while (true) {
            const cnt = asm volatile ("ld.global.cg.u32 %[v], [%[ptr]];"
                : [v] "=r" (-> u32),
                : [ptr] "l" (&g_hist[b0]),
            );
            if (acc + cnt >= cfg.k) {
                g_meta[0] = b0; // thresh_b0
                g_meta[1] = acc; // gt0
                g_meta[2] = 0; // reset done_cnt
                g_meta[3] = 0; // reset gt_cnt
                g_meta[4] = 0; // reset eq_cnt
                break;
            }
            acc += cnt;
            if (b0 == 0) break;
            b0 -= 1;
        }
    }
    barSync();

    bi = tid;
    while (bi < 2048) : (bi += cfg.threads) g_hist[bi] = 0;
}

/// Stage 2 of multi-CTA radix top-K: streams `scores[0..n_vis]` via `LDG.E.128`,
/// emitting `b0 > thresh_b0` into `cands[0..cfg.k)` and `b0 == thresh_b0` into
/// `cands[cfg.k..cfg.k + cfg.max_eq_cands)`.
pub inline fn stage2Filter(
    comptime cfg: RadixTopKConfig,
    scores: [*]const f32,
    g_meta: [*]u32,
    cands: [*]u32,
    n_vis: u32,
    cta: u32,
    tid: u32,
) void {
    if (n_vis <= cfg.k) return;

    const thresh_b0 = g_meta[0];
    const n_quads = n_vis >> 2;
    const stride: u32 = cfg.n_ctas * cfg.threads;
    var q = cta * cfg.threads + tid;
    while (q < n_quads) : (q += stride) {
        const v4 = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(scores + @as(usize, q) * 4))).*;
        const p_base = q << 2;
        inline for (0..4) |j| {
            const v = v4[j];
            if (!(thresh_b0 > 1024 and v == 0.0)) {
                const k = floatOrderKey(v);
                const b0 = k >> 21;
                if (b0 > thresh_b0) {
                    const slot = @atomicRmw(u32, &g_meta[3], .Add, 1, .monotonic);
                    if (slot < cfg.k) {
                        cands[slot * 2] = p_base + @as(u32, @intCast(j));
                        cands[slot * 2 + 1] = k;
                    }
                } else if (b0 == thresh_b0) {
                    const slot = @atomicRmw(u32, &g_meta[4], .Add, 1, .monotonic);
                    if (slot < cfg.max_eq_cands) {
                        cands[(cfg.k + slot) * 2] = p_base + @as(u32, @intCast(j));
                        cands[(cfg.k + slot) * 2 + 1] = k;
                    }
                }
            }
        }
    }
    if (cta == 0 and tid < (n_vis & 3)) {
        const p = (n_quads << 2) + tid;
        const k = floatOrderKey(scores[p]);
        const b0 = k >> 21;
        if (b0 > thresh_b0) {
            const slot = @atomicRmw(u32, &g_meta[3], .Add, 1, .monotonic);
            if (slot < cfg.k) {
                cands[slot * 2] = p;
                cands[slot * 2 + 1] = k;
            }
        } else if (b0 == thresh_b0) {
            const slot = @atomicRmw(u32, &g_meta[4], .Add, 1, .monotonic);
            if (slot < cfg.max_eq_cands) {
                cands[(cfg.k + slot) * 2] = p;
                cands[(cfg.k + slot) * 2 + 1] = k;
            }
        }
    }
}

/// In-place parallel Bitonic ascending sort over `n` (power-of-2) `u32` IDs in SMEM.
pub inline fn bitonicSortAsc(
    comptime n: u32,
    comptime threads: u32,
    smem_ids: anytype,
    tid: u32,
) void {
    comptime std.debug.assert(n >= 2 and (n & (n - 1)) == 0);
    var k_len: u32 = 2;
    while (k_len <= n) : (k_len <<= 1) {
        var j_step: u32 = k_len >> 1;
        while (j_step > 0) : (j_step >>= 1) {
            const mask = j_step - 1;
            var pair: u32 = tid;
            while (pair < (n >> 1)) : (pair += threads) {
                const i = ((pair & ~mask) << 1) | (pair & mask);
                const ixj = i | j_step;
                const a = smem_ids[i];
                const b = smem_ids[ixj];
                const asc = (i & k_len) == 0;
                if ((asc and a > b) or (!asc and a < b)) {
                    smem_ids[i] = b;
                    smem_ids[ixj] = a;
                }
            }
            barSync();
        }
    }
}

/// Stage 3 of multi-CTA radix top-K (`1` CTA × `cfg.threads`): completes radix
/// passes 2/3/4, breaks exact score ties deterministically by smallest `pos` via
/// warp-ballot parallel scan, Bitonic-sorts the `cfg.k` selected positions
/// ascending for coalesced KV reads, and writes `sel_pos[0..cfg.k]`.
pub inline fn stage3Finalize(
    comptime cfg: RadixTopKConfig,
    scores: [*]const f32,
    g_meta: [*]const u32,
    cands: [*]const u32,
    sel_pos: [*]u32,
    smem_hist: [*]addrspace(.shared) u32,
    smem_top_ids: [*]addrspace(.shared) u32,
    smem_meta: [*]addrspace(.shared) u32,
    smem_warp_cnt: [*]addrspace(.shared) u32,
    n_vis: u32,
    tid: u32,
) void {
    comptime std.debug.assert(builtin.cpu.arch == .nvptx64);
    comptime std.debug.assert(cfg.threads % 32 == 0);
    const n_warps: u32 = cfg.threads >> 5;
    if (n_vis <= cfg.k) return;

    const lane = tid & 31;
    const warp = tid >> 5;

    const thresh_b0 = g_meta[0];
    const gt0 = g_meta[1];
    const gt_cnt = g_meta[3];
    const eq_cnt = g_meta[4];
    const use_cands = (eq_cnt <= cfg.max_eq_cands);

    var ci = tid;
    while (ci < gt_cnt) : (ci += cfg.threads) {
        smem_top_ids[ci] = cands[ci * 2];
    }

    // Pass 2: middle 11-bit histogram [20:10] within thresh_b0
    var bi = tid;
    while (bi < 2048) : (bi += cfg.threads) smem_hist[bi] = 0;
    barSync();

    if (use_cands) {
        var ei = tid;
        while (ei < eq_cnt) : (ei += cfg.threads) {
            const k = cands[(cfg.k + ei) * 2 + 1];
            _ = @atomicRmw(u32, &smem_hist[(k >> 10) & 0x7FF], .Add, 1, .monotonic);
        }
    } else {
        var p = tid;
        while (p < n_vis) : (p += cfg.threads) {
            const k = floatOrderKey(scores[p]);
            if ((k >> 21) == thresh_b0) {
                _ = @atomicRmw(u32, &smem_hist[(k >> 10) & 0x7FF], .Add, 1, .monotonic);
            }
        }
    }
    barSync();

    if (tid == 0) {
        var acc: u32 = gt0;
        var b1: u32 = 2047;
        while (true) {
            const cnt = smem_hist[b1];
            if (acc + cnt >= cfg.k) {
                smem_meta[2] = b1;
                smem_meta[3] = acc;
                break;
            }
            acc += cnt;
            if (b1 == 0) break;
            b1 -= 1;
        }
    }
    barSync();
    const thresh_b1 = smem_meta[2];
    const gt1 = smem_meta[3];
    const hi22 = (thresh_b0 << 11) | thresh_b1;

    // Pass 3: low 10-bit histogram [9:0] within hi22
    bi = tid;
    while (bi < 1024) : (bi += cfg.threads) smem_hist[bi] = 0;
    barSync();

    if (use_cands) {
        var ei = tid;
        while (ei < eq_cnt) : (ei += cfg.threads) {
            const k = cands[(cfg.k + ei) * 2 + 1];
            if ((k >> 10) == hi22) {
                _ = @atomicRmw(u32, &smem_hist[k & 0x3FF], .Add, 1, .monotonic);
            }
        }
    } else {
        var p = tid;
        while (p < n_vis) : (p += cfg.threads) {
            const k = floatOrderKey(scores[p]);
            if ((k >> 10) == hi22) {
                _ = @atomicRmw(u32, &smem_hist[k & 0x3FF], .Add, 1, .monotonic);
            }
        }
    }
    barSync();

    if (tid == 0) {
        var acc: u32 = gt1;
        var b2: u32 = 1023;
        while (true) {
            const cnt = smem_hist[b2];
            if (acc + cnt >= cfg.k) {
                smem_meta[4] = (hi22 << 10) | b2; // thresh_key
                smem_meta[5] = cfg.k - acc; // need_eq
                smem_meta[6] = cnt; // eq_total
                smem_meta[7] = gt_cnt; // write_idx
                break;
            }
            acc += cnt;
            if (b2 == 0) break;
            b2 -= 1;
        }
    }
    barSync();
    const thresh_key = smem_meta[4];
    const need_eq = smem_meta[5];
    const eq_total = smem_meta[6];
    const take_all_eq = (eq_total == need_eq);

    // Pass 4: gather remaining winners `k > thresh_key` (plus `==` if no partial tie)
    if (use_cands) {
        var ei = tid;
        while (ei < eq_cnt) : (ei += cfg.threads) {
            const pid = cands[(cfg.k + ei) * 2];
            const k = cands[(cfg.k + ei) * 2 + 1];
            if (k > thresh_key or (take_all_eq and k == thresh_key)) {
                const slot = @atomicRmw(u32, &smem_meta[7], .Add, 1, .monotonic);
                if (slot < cfg.k) smem_top_ids[slot] = pid;
            }
        }
    } else {
        var p = tid;
        while (p < n_vis) : (p += cfg.threads) {
            const k = floatOrderKey(scores[p]);
            if ((k >> 21) == thresh_b0 and (k > thresh_key or (take_all_eq and k == thresh_key))) {
                const slot = @atomicRmw(u32, &smem_meta[7], .Add, 1, .monotonic);
                if (slot < cfg.k) smem_top_ids[slot] = p;
            }
        }
    }
    barSync();

    // Deterministic smallest-`pos` tie-breaking via warp-ballot parallel block scan
    if (!take_all_eq) {
        var base: u32 = 0;
        while (base < n_vis) : (base += cfg.threads) {
            const p = base + tid;
            const is_eq = (p < n_vis) and (floatOrderKey(scores[p]) == thresh_key);
            const ballot = warpBallot(is_eq);
            const lane_mask: u32 = (@as(u32, 1) << @intCast(lane)) - 1;
            const lane_off: u32 = @popCount(ballot & lane_mask);
            if (lane == 0) smem_warp_cnt[warp] = @popCount(ballot);
            barSync();

            var warp_base: u32 = 0;
            var w_i: u32 = 0;
            while (w_i < warp) : (w_i += 1) warp_base += smem_warp_cnt[w_i];
            var chunk_tot: u32 = 0;
            inline for (0..n_warps) |wi| chunk_tot += smem_warp_cnt[wi];

            const w_cur = smem_meta[7];
            if (is_eq) {
                const dst = w_cur + warp_base + lane_off;
                if (dst < cfg.k) smem_top_ids[dst] = p;
            }
            barSync();
            if (tid == 0) {
                smem_meta[7] = @as(u32, @min(cfg.k, w_cur + chunk_tot));
            }
            barSync();
            if (smem_meta[7] >= cfg.k) break;
        }
    }

    // Pass 5: Bitonic sort selected indices ascending
    bitonicSortAsc(cfg.k, cfg.threads, smem_top_ids, tid);

    var oi = tid;
    while (oi < cfg.k) : (oi += cfg.threads) {
        sel_pos[oi] = smem_top_ids[oi];
    }
}

test "floatOrderKey is strictly monotone and merges -0.0 with +0.0" {
    const neg_zero: f32 = -0.0;
    const pos_zero: f32 = 0.0;
    try std.testing.expectEqual(floatOrderKey(neg_zero), floatOrderKey(pos_zero));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), floatOrderKey(pos_zero));

    const ordered = [_]f32{
        -std.math.inf(f32),
        -1e30,
        -100.5,
        -1.0,
        -1e-6,
        -std.math.floatTrueMin(f32),
        0.0,
        std.math.floatTrueMin(f32),
        1e-6,
        1.0,
        100.5,
        1e30,
        std.math.inf(f32),
    };
    for (0..ordered.len - 1) |i| {
        try std.testing.expect(floatOrderKey(ordered[i]) < floatOrderKey(ordered[i + 1]));
    }
}

test "bitonicSortAsc sorts arbitrary power-of-2 arrays ascending" {
    var prng: std.Random.DefaultPrng = .init(0x50A5E709);
    const rng = prng.random();
    var arr: [64]u32 = undefined;
    for (&arr) |*slot| slot.* = rng.intRangeAtMost(u32, 0, 1_000_000);

    bitonicSortAsc(64, 1, &arr, 0);
    for (0..arr.len - 1) |i| {
        try std.testing.expect(arr[i] <= arr[i + 1]);
    }
}
