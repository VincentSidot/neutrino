//! Wave-tiled GPU Hot-Expert & Ring-Streamed Cold-Expert MoE prefill launchers
//! (`IMMA.16832` Tensor Core + scalar `dp4a` fallback) and zero-copy Chunk-0
//! DtoD direct promotion for NemoChonk (`MXFP4` and `g8i8`, `#168`, `#198`).

const std = @import("std");
const cuda = @import("cuda");
const engine_mod = @import("engine.zig");
const loader_mod = @import("loader.zig");
const cache_mod = @import("expert_cache.zig");
const prefill_mod = @import("prefill.zig");

const DevicePtr = cuda.DevicePtr;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const PrefillWorkspace = prefill_mod.PrefillWorkspace;
const PrefillStats = prefill_mod.PrefillStats;

const num_experts = engine_mod.num_experts;
const slab_total_bytes = engine_mod.slab_total_bytes;
const max_hot_wave_slots = prefill_mod.max_hot_wave_slots;
const num_stream_slabs = prefill_mod.num_stream_slabs;

/// One bounded CSR expert wave slice (`slot_limit - slot_base <= max_hot_wave_slots`).
pub const ExpertWave = struct {
    u_base: u32,
    n_u: u32,
    slot_base: u32,
    slot_limit: u32,
};

/// Slices CSR expert ranges `offsets[u_cur .. u_end_all]` into waves strictly
/// bounded to `<= max_wave_slots` slots so `d_hot_h1*` never overflows even when
/// a single expert receives `> 2048` tokens in a `2049..8192`-token super-chunk (`#168`).
pub fn nextPrefillWave(
    offsets: []const u32,
    u_end_all: u32,
    u_cur: *u32,
    slot_cur: *u32,
    max_wave_slots: u32,
) ?ExpertWave {
    while (u_cur.* < u_end_all) {
        const exp_end = offsets[u_cur.* + 1];
        if (slot_cur.* >= exp_end) {
            u_cur.* += 1;
            if (u_cur.* < u_end_all) slot_cur.* = offsets[u_cur.*];
            continue;
        }
        const slot_base = slot_cur.*;
        const u_base = u_cur.*;
        if (exp_end - slot_base > max_wave_slots) {
            const limit = slot_base + max_wave_slots;
            slot_cur.* = limit;
            return .{ .u_base = u_base, .n_u = 1, .slot_base = slot_base, .slot_limit = limit };
        }
        var u_end = u_base + 1;
        while (u_end < u_end_all and (offsets[u_end + 1] - slot_base) <= max_wave_slots) {
            u_end += 1;
        }
        const limit = offsets[u_end];
        u_cur.* = u_end;
        slot_cur.* = limit;
        return .{ .u_base = u_base, .n_u = u_end - u_base, .slot_base = slot_base, .slot_limit = limit };
    }
    return null;
}

/// Stages one cold expert `s` onto `ws.copy_stream` (overlapped with `eng.stream` compute!).
/// Fast-paths via `eng.cache.l2` (`#138`, zero-CPU `12.54 GB/s` direct pinned DMA) when enabled.
pub fn stageAndCopyColdExpert(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    moe_slot: u8,
    s: usize,
    stats: *PrefillStats,
) cuda.Error!void {
    const slot = s & (num_stream_slabs - 1);
    // Zero-CPU direct DMA fast-path if already resident in pinned L2 (`#138`), without
    // polluting L2 with one-shot cold prefill experts!
    if (eng.cache.l2.lookup(moe_slot, ws.stream_eids[s])) |pinned| {
        eng.cache.l2.hits += 1;
        if (ws.comp_armed[slot]) {
            try ws.copy_stream.waitEvent(ws.ev_comp_done[slot]);
        }
        try cuda.memory.copyHtoDAsync(ws.d_stream_slabs[slot], pinned, ws.copy_stream);
        try ws.ev_h2d_done[slot].record(ws.copy_stream);
        ws.h2d_armed[slot] = false;
        return;
    }
    if (ws.h2d_armed[slot]) {
        const ts0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        try ws.ev_h2d_done[slot].synchronize();
        const ts1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        if (ts1 > ts0) stats.stream_sync_us += @intCast(@divTrunc(ts1 - ts0, 1000));
    }
    const dst = ws.host_buf[ws.h_stream_off[slot]..][0..slab_total_bytes];
    const ptrs = ws.stream_ptrs[s];
    if (ws.comp_armed[slot]) {
        try ws.copy_stream.waitEvent(ws.ev_comp_done[slot]);
    }
    const tm0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    if (eng.ckpt.is_g8i8) {
        try cache_mod.streamPackG8i8ExpertHtoD(
            ws.d_stream_slabs[slot],
            dst[0..loader_mod.g8i8_slab_bytes],
            eng.ckpt.g8i8_experts.?[moe_slot][ws.stream_eids[s]],
            ws.copy_stream,
        );
    } else {
        // 4-chunk pipelined pack + async HtoD DMA so PCIe Copy Engine starts after 768 KiB!
        try cache_mod.streamPackExpertHtoD(ws.d_stream_slabs[slot], dst, ptrs, ws.copy_stream);
    }
    const tm1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    if (tm1 > tm0) stats.stream_memcpy_us += @intCast(@divTrunc(tm1 - tm0, 1000));
    try ws.ev_h2d_done[slot].record(ws.copy_stream);
    ws.h2d_armed[slot] = true;
}

/// Launches tile-chunked `IMMA.16832` (`MXFP4` or `g8i8`) `w1 -> quant/rht256 -> w2`
/// across `h_tiles[t_beg_all..t_end_all]` bounded strictly to `<= max_hot_wave_slots`
/// (`2048`) slots per wave (`#139` / `#168` safe even at `R = 8192`).
pub fn launchImmaTileWaves(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    slab_pool: DevicePtr,
    h_tiles: []const u32,
    t_beg_all: u32,
    t_end_all: u32,
) cuda.Error!void {
    const k_w1 = if (eng.ckpt.is_g8i8) eng.k.g8i8_hot_w1_imma else eng.k.mxfp4_hot_w1_imma;
    const k_w2 = if (eng.ckpt.is_g8i8) eng.k.g8i8_hot_w2_imma else eng.k.mxfp4_hot_w2_imma;

    var t_cur: u32 = t_beg_all;
    while (t_cur < t_end_all) {
        const first_desc = h_tiles[t_cur];
        const slot_base: u32 = first_desc >> 15;
        var t_next: u32 = t_cur + 1;
        var wave_end: u32 = slot_base + (((first_desc >> 10) & 0x1f) + 1);
        while (t_next < t_end_all) {
            const d = h_tiles[t_next];
            const end_s = (d >> 15) + (((d >> 10) & 0x1f) + 1);
            if (end_s - slot_base > max_hot_wave_slots) break;
            wave_end = end_s;
            t_next += 1;
        }
        const n_wave_tiles = t_next - t_cur;
        const n_wave_slots = wave_end - slot_base;
        const d_tiles = ws.d_hot_tiles + @as(usize, t_cur) * 4;

        try cuda.launch(k_w1, .{
            .grid = .{ .x = 64, .y = n_wave_tiles },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ slab_pool, ws.d_hot_slabs, d_tiles, ws.d_hot_toks, ws.d_routed_in_q8, ws.d_routed_in_sc, ws.d_hot_h1, slot_base });

        try eng.launchMoeInputQuant(ws.d_hot_h1, ws.d_hot_h1_q8, ws.d_hot_h1_sc, n_wave_slots * 4096);

        try cuda.launch(k_w2, .{
            .grid = .{ .x = 12, .y = n_wave_tiles },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ slab_pool, ws.d_hot_slabs, d_tiles, ws.d_hot_toks, ws.d_hot_h1_q8, ws.d_hot_h1_sc, ws.d_hot_out, slot_base });

        t_cur = t_next;
    }
}

/// Launches scalar `dp4a` `w1 -> quant/rht256 -> w2` across CSR experts `[u_beg .. u_end_all)`
/// using `slab_pool` with every wave strictly bounded to `<= max_hot_wave_slots` (`#168`).
pub fn launchScalarMoePrefillWaves(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    slab_pool: DevicePtr,
    h_offsets: []const u32,
    u_beg: u32,
    u_end_all: u32,
) cuda.Error!void {
    const k_w1_p = if (eng.ckpt.is_g8i8) eng.k.g8i8_hot_w1_prefill else eng.k.mxfp4_hot_w1_prefill;
    const k_w2_p = if (eng.ckpt.is_g8i8) eng.k.g8i8_hot_w2_prefill else eng.k.mxfp4_hot_w2_prefill;
    var u_cur: u32 = u_beg;
    var slot_cur: u32 = h_offsets[u_beg];
    while (nextPrefillWave(h_offsets, u_end_all, &u_cur, &slot_cur, max_hot_wave_slots)) |w| {
        const n_wave_slots = w.slot_limit - w.slot_base;
        try cuda.launch(k_w1_p, .{
            .grid = .{ .x = 1024, .y = w.n_u },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ slab_pool, ws.d_hot_slabs, ws.d_hot_offsets, ws.d_hot_toks, ws.d_routed_in_q8, ws.d_routed_in_sc, ws.d_hot_h1, w.u_base, w.slot_base, w.slot_limit });

        try eng.launchMoeInputQuant(ws.d_hot_h1, ws.d_hot_h1_q8, ws.d_hot_h1_sc, n_wave_slots * 4096);

        try cuda.launch(k_w2_p, .{
            .grid = .{ .x = 192, .y = w.n_u },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ slab_pool, ws.d_hot_slabs, ws.d_hot_offsets, ws.d_hot_toks, ws.d_hot_h1_q8, ws.d_hot_h1_sc, ws.d_hot_out, w.u_base, w.slot_base, w.slot_limit });
    }
}

/// Streams `n_stream` heavy cold experts via 4-slab ring PCIe DMA on `ws.copy_stream`
/// overlapped with hot MoE waves on `eng.stream` AND CPU `CpuMxfp4Pool`!
/// Assumes the first `min(4, n_stream)` experts were already pre-staged before Mixer.
/// When free backbone slabs remain (`direct_promote_budget > 0`), issues an in-stream
/// `copyDtoDAsync` (936 GB/s HBM, zero extra mmap/repack/PCIe traffic) from
/// `ws.d_stream_slabs[slot]` directly into a free `eng.slab_pool` slot!
/// Returns `true` when all experts complete, or `false` if aborted early via `cancel_flag` (`#204`).
pub fn launchStreamedColdExperts(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    moe_slot: u8,
    n_tok: u32,
    n_uniq_hot: u32,
    n_stream: u32,
    direct_promote_budget: u32,
    cancel_flag: ?*const std.atomic.Value(bool),
    stats: *PrefillStats,
) cuda.Error!bool {
    if (n_stream == 0) return true;

    const h_base = ws.host_buf[ws.h_hot_off..];
    const h_offsets: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_offsets..][0 .. (num_experts + 1) * 4]));
    const h_tiles: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_tiles..][0 .. ws.max_hot_tiles * 4]));

    var promoted_here: u32 = 0;
    for (0..n_stream) |s| {
        if (cancel_flag) |cf| if (cf.load(.acquire)) return false;
        const slot = s & (num_stream_slabs - 1);
        try eng.stream.waitEvent(ws.ev_h2d_done[slot]);

        const d_slab = ws.d_stream_slabs[slot];
        const u: u32 = n_uniq_hot + @as(u32, @intCast(s));

        if (n_tok > 4) {
            try launchImmaTileWaves(eng, ws, d_slab, h_tiles, ws.tile_starts[u], ws.tile_starts[u + 1]);
        } else {
            try launchScalarMoePrefillWaves(eng, ws, d_slab, h_offsets, u, u + 1);
        }

        // Direct VRAM-to-VRAM promotion during cold Chunk 0 (936 GB/s HBM, zero second
        // mmap read / repack / PCIe DMA!) issued BEFORE recording `ev_comp_done[slot]`.
        if (promoted_here < direct_promote_budget and eng.cfg.enable_promotion and eng.num_slabs > 0) {
            const eid = ws.stream_eids[s];
            if (try eng.cache.tryDirectPromoteDtoD(d_slab, moe_slot, eid, eng.stream)) {
                promoted_here += 1;
                stats.promoted += 1;
            }
        }

        try ws.ev_comp_done[slot].record(eng.stream);
        ws.comp_armed[slot] = true;

        if (s + num_stream_slabs < n_stream) {
            try stageAndCopyColdExpert(eng, ws, moe_slot, s + num_stream_slabs, stats);
        }
    }
    return true;
}

/// Launches wave-tiled GPU Hot-Expert (`MXFP4` or `g8i8`) `w1 -> quant/rht256 -> w2`
/// bounded to `max_hot_wave_slots` slots per wave (`IMMA.16832` Tensor Cores for
/// `n_tok > 4`, bit-exact `dp4a` GEMV for `n_tok <= 4`).
pub fn launchHotMoePrefillWaves(
    eng: *NemoChonkEngine,
    ws: *PrefillWorkspace,
    n_tok: u32,
    n_uniq_hot: u32,
) cuda.Error!void {
    if (n_uniq_hot == 0) return;

    const h_base = ws.host_buf[ws.h_hot_off..];
    const h_offsets: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_offsets..][0 .. (num_experts + 1) * 4]));

    if (n_tok > 4) {
        const h_tiles: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, h_base[ws.o_rel_hot_tiles..][0 .. ws.max_hot_tiles * 4]));
        try launchImmaTileWaves(eng, ws, eng.slab_pool, h_tiles, 0, ws.tile_starts[n_uniq_hot]);
        return;
    }

    try launchScalarMoePrefillWaves(eng, ws, eng.slab_pool, h_offsets, 0, n_uniq_hot);
}
