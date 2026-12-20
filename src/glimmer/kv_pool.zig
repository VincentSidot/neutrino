//! Dynamic Full-KV pool resizing (`64k -> 1M`) and host-RAM KV snapshots
//! (`39` SWA-2048 ring layers + `13` global NoPE Full layers + optional SealKV Sink16)
//! for `GlimmerEngine` (`#152`).

const std = @import("std");
const log = std.log.scoped(.glimmer);
const cuda = @import("cuda");
const cfg_mod = @import("config.zig");
const engine_mod = @import("engine.zig");

const Allocator = std.mem.Allocator;
const KvMode = cfg_mod.KvMode;
const GlimmerEngine = engine_mod.GlimmerEngine;
const Error = engine_mod.Error;

/// Host-RAM snapshot of a live Muse-Glimmer KV session (39 local SWA-2048 ring layers +
/// 13 global NoPE Full KV layers + optional SealKV Sink16), enabling fast (~80 ms @ 256k)
/// multi-session / agent-fork switching over PCIe with zero GPU memory cost at rest.
pub const KvSnapshot = struct {
    seq_len: u32,
    kv_mode: KvMode,
    swa_ring_cap: u32,
    full_per_layer_bytes: u64,
    swa_bytes: []u8,
    full_bytes: []u8,
    sink_bytes: []u8,

    /// Releases all host-RAM buffers owned by this snapshot.
    pub fn deinit(self: *KvSnapshot, gpa: Allocator) void {
        if (self.sink_bytes.len > 0) gpa.free(self.sink_bytes);
        if (self.full_bytes.len > 0) gpa.free(self.full_bytes);
        if (self.swa_bytes.len > 0) gpa.free(self.swa_bytes);
        self.* = undefined;
    }

    /// Total host RAM bytes occupied by this KV snapshot.
    pub fn totalBytes(self: *const KvSnapshot) usize {
        return self.swa_bytes.len + self.full_bytes.len + self.sink_bytes.len;
    }
};

/// Bytes stored per token per global NoPE Full-KV layer (`K + V`).
pub fn fullKvBytesPerTokenPerLayer(eng: *const GlimmerEngine) u64 {
    const kv_h: u64 = eng.cfg.num_kv_heads;
    return switch (eng.kv_mode) {
        .f16 => 2 * kv_h * @as(u64, eng.cfg.head_dim) * @sizeOf(f16),
        .sealkv_q4_1 => 2 * kv_h * cfg_mod.sealkv_q4_head_bytes,
    };
}

/// Dynamically grows the 13 global NoPE Full KV caches to hold at least `needed_tokens`
/// (`<= max_ctx`), doubling capacity up to `max_ctx` (`64k -> 128k -> 256k -> 512k -> 1M`).
/// Preserves all `[0..seq_len)` live KV rows via async D2D copy; if transient VRAM overlap
/// would exceed `vram_ceiling_bytes`, cleanly stages live rows through host RAM and frees
/// the old GPU buffer first so peak VRAM never spikes above `net_delta`.
pub fn ensureKvCap(eng: *GlimmerEngine, needed_tokens: u32) Error!void {
    if (needed_tokens <= eng.kv_cap) return;
    if (needed_tokens > eng.max_ctx) return error.ContextFull;

    var new_cap: u32 = @max(eng.kv_cap, 1);
    while (new_cap < needed_tokens and new_cap < eng.max_ctx) {
        const doubled: u64 = @as(u64, new_cap) * 2;
        new_cap = @intCast(@min(doubled, @as(u64, eng.max_ctx)));
    }
    if (new_cap < needed_tokens) new_cap = eng.max_ctx;

    const n_full: u64 = @max(eng.cfg.numFullLayers(), 1);
    const new_bytes = eng.cfg.fullKvBytes(new_cap, eng.kv_mode);
    const new_stride = new_bytes / n_full;
    const per_tok_bytes = fullKvBytesPerTokenPerLayer(eng);
    const live_layer_bytes: usize = @intCast(@as(u64, eng.seq_len) * per_tok_bytes);

    try eng.stream.synchronize();

    // Check whether transient overlap (old + new) fits under `vram_ceiling_bytes`.
    const mem = try cuda.memInfo();
    const used_now: u64 = mem.total - mem.free;
    const net_after: u64 = (used_now -| eng.full_kv_bytes) + new_bytes;
    if (net_after > eng.vram_ceiling_bytes) return error.VramLimitExceeded;

    if (used_now + new_bytes <= eng.vram_ceiling_bytes) {
        // Fast path: direct GPU-to-GPU copy with zero host staging.
        const new_ptr = try cuda.memory.alloc(@intCast(new_bytes));
        errdefer cuda.memory.free(new_ptr) catch |err| log.warn("grow full kv rollback free: {t}", .{err});
        if (live_layer_bytes > 0 and eng.full_kv_ptr != 0) {
            for (0..@as(usize, @intCast(n_full))) |l| {
                try cuda.memory.copyDtoDAsync(
                    new_ptr + @as(u64, l) * new_stride,
                    eng.full_kv_ptr + @as(u64, l) * eng.full_layer_stride,
                    live_layer_bytes,
                    eng.stream,
                );
            }
            try eng.stream.synchronize();
        }
        if (eng.full_kv_ptr != 0) {
            cuda.memory.free(eng.full_kv_ptr) catch |err| log.warn("old full kv free: {t}", .{err});
        }
        eng.full_kv_ptr = new_ptr;
    } else {
        // Tight VRAM path (e.g. 512k -> 1M): stage live KV in host RAM, free old VRAM first, then allocate new.
        const total_live: usize = live_layer_bytes * @as(usize, @intCast(n_full));
        const host_stage: []u8 = if (total_live > 0) try eng.gpa.alloc(u8, total_live) else &.{};
        defer if (host_stage.len > 0) eng.gpa.free(host_stage);

        if (live_layer_bytes > 0 and eng.full_kv_ptr != 0) {
            for (0..@as(usize, @intCast(n_full))) |l| {
                try cuda.memory.copyDtoH(
                    host_stage[l * live_layer_bytes ..][0..live_layer_bytes],
                    eng.full_kv_ptr + @as(u64, l) * eng.full_layer_stride,
                );
            }
        }
        const old_ptr = eng.full_kv_ptr;
        eng.full_kv_ptr = 0;
        eng.full_kv_bytes = 0;
        if (old_ptr != 0) {
            cuda.memory.free(old_ptr) catch |err| log.warn("old full kv staged free: {t}", .{err});
        }
        const new_ptr = try cuda.memory.alloc(@intCast(new_bytes));
        errdefer cuda.memory.free(new_ptr) catch |err| log.warn("staged grow full kv free: {t}", .{err});
        if (live_layer_bytes > 0) {
            for (0..@as(usize, @intCast(n_full))) |l| {
                try cuda.memory.copyHtoDAsync(
                    new_ptr + @as(u64, l) * new_stride,
                    host_stage[l * live_layer_bytes ..][0..live_layer_bytes],
                    eng.stream,
                );
            }
            try eng.stream.synchronize();
        }
        eng.full_kv_ptr = new_ptr;
    }

    const old_cap = eng.kv_cap;
    eng.kv_cap = new_cap;
    eng.full_kv_bytes = new_bytes;
    eng.full_layer_stride = new_stride;
    eng.graph_cache.clear();
    log.info("Glimmer dynamic Full-KV pool grew: {d} -> {d} ({t}, {d:.1} MiB, kept {d} tok)", .{
        old_cap,
        new_cap,
        eng.kv_mode,
        @as(f64, @floatFromInt(new_bytes)) / (1024.0 * 1024.0),
        eng.seq_len,
    });
}

/// Shrinks the 13 global NoPE Full KV caches back down to `initial_kv_cap` when
/// the session is reset (`seq_len == 0`), immediately returning up to `~3.8 GiB` VRAM.
pub fn reclaimKvToInitial(eng: *GlimmerEngine) Error!void {
    if (eng.kv_cap <= eng.initial_kv_cap or eng.seq_len != 0) return;
    const n_full: u64 = @max(eng.cfg.numFullLayers(), 1);
    const new_bytes = eng.cfg.fullKvBytes(eng.initial_kv_cap, eng.kv_mode);
    const new_stride = new_bytes / n_full;

    try eng.stream.synchronize();
    eng.graph_cache.clear();
    const old_cap = eng.kv_cap;
    if (eng.full_kv_ptr != 0) {
        cuda.memory.free(eng.full_kv_ptr) catch |err| log.warn("reclaim full kv free: {t}", .{err});
        eng.full_kv_ptr = 0;
    }
    eng.full_kv_ptr = if (new_bytes > 0) try cuda.memory.alloc(@intCast(new_bytes)) else 0;
    eng.kv_cap = eng.initial_kv_cap;
    eng.full_kv_bytes = new_bytes;
    eng.full_layer_stride = new_stride;
    log.info("Glimmer dynamic Full-KV pool reclaimed: {d} -> {d} ({d:.1} MiB)", .{
        old_cap,
        eng.kv_cap,
        @as(f64, @floatFromInt(new_bytes)) / (1024.0 * 1024.0),
    });
}

/// Snapshots the live KV state (`39` SWA ring layers + `13` Full NoPE layers `[0..seq_len)` +
/// optional SealKV Sink16) into host RAM for fast multi-session / agent-fork restore.
pub fn saveKvSnapshot(eng: *GlimmerEngine, gpa: Allocator) Error!KvSnapshot {
    try eng.stream.synchronize();
    const n_full: usize = @intCast(@max(eng.cfg.numFullLayers(), 1));
    const per_tok = fullKvBytesPerTokenPerLayer(eng);
    const full_per_layer: u64 = @as(u64, eng.seq_len) * per_tok;
    const full_total: usize = @intCast(full_per_layer * n_full);

    const swa_len: usize = if (eng.seq_len > 0) @intCast(eng.swa_kv_bytes) else 0;
    const sink_len: usize = if (eng.seq_len > 0 and eng.full_sink_ptr != 0) @intCast(eng.full_sink_bytes) else 0;

    const swa_bytes: []u8 = if (swa_len > 0) try gpa.alloc(u8, swa_len) else &.{};
    errdefer if (swa_bytes.len > 0) gpa.free(swa_bytes);
    const full_bytes: []u8 = if (full_total > 0) try gpa.alloc(u8, full_total) else &.{};
    errdefer if (full_bytes.len > 0) gpa.free(full_bytes);
    const sink_bytes: []u8 = if (sink_len > 0) try gpa.alloc(u8, sink_len) else &.{};
    errdefer if (sink_bytes.len > 0) gpa.free(sink_bytes);

    if (swa_len > 0) {
        try cuda.memory.copyDtoH(swa_bytes, eng.swa_kv_ptr);
    }
    if (full_per_layer > 0) {
        const per_layer_usize: usize = @intCast(full_per_layer);
        for (0..n_full) |l| {
            try cuda.memory.copyDtoH(
                full_bytes[l * per_layer_usize ..][0..per_layer_usize],
                eng.full_kv_ptr + @as(u64, l) * eng.full_layer_stride,
            );
        }
    }
    if (sink_len > 0) {
        try cuda.memory.copyDtoH(sink_bytes, eng.full_sink_ptr);
    }

    return .{
        .seq_len = eng.seq_len,
        .kv_mode = eng.kv_mode,
        .swa_ring_cap = eng.swa_ring_cap,
        .full_per_layer_bytes = full_per_layer,
        .swa_bytes = swa_bytes,
        .full_bytes = full_bytes,
        .sink_bytes = sink_bytes,
    };
}

/// Restores a host-RAM `KvSnapshot` back into GPU VRAM (growing the dynamic Full-KV
/// pool first if `snap.seq_len > eng.kv_cap`) and sets `eng.seq_len = snap.seq_len`.
pub fn restoreKvSnapshot(eng: *GlimmerEngine, snap: *const KvSnapshot) Error!void {
    if (snap.kv_mode != eng.kv_mode or snap.swa_ring_cap != eng.swa_ring_cap) {
        return error.SnapshotMismatch;
    }
    if (snap.seq_len > eng.max_ctx) return error.ContextFull;

    // Reset `seq_len = 0` before growing so `ensureKvCap` skips copying stale KV rows.
    eng.seq_len = 0;
    if (snap.seq_len > eng.kv_cap) {
        try ensureKvCap(eng, snap.seq_len);
    }

    const n_full: usize = @intCast(@max(eng.cfg.numFullLayers(), 1));
    if (snap.swa_bytes.len > 0) {
        if (snap.swa_bytes.len != eng.swa_kv_bytes) return error.SnapshotMismatch;
        try cuda.memory.copyHtoDAsync(eng.swa_kv_ptr, snap.swa_bytes, eng.stream);
    }
    if (snap.full_per_layer_bytes > 0) {
        const per_layer_usize: usize = @intCast(snap.full_per_layer_bytes);
        if (snap.full_bytes.len != per_layer_usize * n_full) return error.SnapshotMismatch;
        for (0..n_full) |l| {
            try cuda.memory.copyHtoDAsync(
                eng.full_kv_ptr + @as(u64, l) * eng.full_layer_stride,
                snap.full_bytes[l * per_layer_usize ..][0..per_layer_usize],
                eng.stream,
            );
        }
    }
    if (snap.sink_bytes.len > 0) {
        if (eng.full_sink_ptr == 0 or snap.sink_bytes.len != eng.full_sink_bytes) return error.SnapshotMismatch;
        try cuda.memory.copyHtoDAsync(eng.full_sink_ptr, snap.sink_bytes, eng.stream);
    }
    try eng.stream.synchronize();
    eng.seq_len = snap.seq_len;
}
