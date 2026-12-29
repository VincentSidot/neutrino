//! Fast `mincore(2)` residency probe + multi-threaded sequential page-cache
//! pre-warmer for NemoChonk `g8i8` expert mappings and `tok_embeddings` (`#205`).
//!
//! - On warm reloads / Qwen4 hot-swaps where >= 95% of sampled pages are already
//!   resident in Linux page cache, returns in `< 3 ms` with zero disk I/O.
//! - On cold boot / `drop_caches` / tight-RAM swaps, drives 4-6 worker threads
//!   pulling 2 MiB chunks sequentially under `MADV_SEQUENTIAL` to saturate
//!   multi-core `dm-crypt` AES-NI + NVMe queue depth while respecting
//!   `MemAvailable >= ram_min_free_mib`.

const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const weights = @import("weights");
const loader_mod = @import("loader.zig");
const cache_mod = @import("expert_cache.zig");

const log = std.log.scoped(.nemochonk_prewarm);

const page_size: usize = 4096;
const chunk_bytes: usize = 2 * 1024 * 1024;
const chunk_pages: usize = chunk_bytes / page_size;
const sample_stride: usize = chunk_bytes;
const max_ranges: usize = 64;
const max_workers: usize = 6;
const warm_resident_threshold: f64 = 0.95;
const min_default_budget_bytes: u64 = 512 * 1024 * 1024;
const min_reserve_mib: u64 = 6144;

/// Summary returned by `probeResidency`.
pub const ResidencyStats = struct {
    sampled: usize = 0,
    resident: usize = 0,

    /// Fraction of sampled pages currently resident in RAM (`[0.0, 1.0]`).
    pub fn ratio(self: ResidencyStats) f64 {
        if (self.sampled == 0) return 1.0;
        return @as(f64, @floatFromInt(self.resident)) / @as(f64, @floatFromInt(self.sampled));
    }
};

const Range = struct {
    ptr: [*]const u8,
    len: usize,
    n_chunks: usize,
    interleave_halves: bool,
};

const RangeList = struct {
    items: [max_ranges]Range = undefined,
    count: usize = 0,
    total_chunks: usize = 0,

    fn append(self: *RangeList, ptr: [*]const u8, len: usize, interleave_halves: bool) void {
        if (len == 0 or self.count >= max_ranges) return;
        const raw_addr = @intFromPtr(ptr);
        const aligned_addr = raw_addr & ~(page_size - 1);
        const aligned_len = (raw_addr + len) - aligned_addr;
        const n_chunks = (aligned_len + chunk_bytes - 1) / chunk_bytes;
        self.items[self.count] = .{
            .ptr = @ptrFromInt(aligned_addr),
            .len = aligned_len,
            .n_chunks = n_chunks,
            .interleave_halves = interleave_halves,
        };
        self.count += 1;
        self.total_chunks += n_chunks;
    }

    fn slice(self: *const RangeList) []const Range {
        return self.items[0..self.count];
    }
};

fn collectRanges(tok_emb: ?[]const u8, g8i8_mmaps: []const ?[]align(4096) const u8) RangeList {
    var list: RangeList = .{};
    if (tok_emb) |te| list.append(te.ptr, te.len, false);
    for (g8i8_mmaps) |maybe_mm| {
        const mm = maybe_mm orelse continue;
        list.append(mm.ptr, mm.len, true);
    }
    return list;
}

fn monotonicNs() i128 {
    if (comptime builtin.os.tag != .linux) return 0;
    var ts: std.os.linux.timespec = .{ .sec = 0, .nsec = 0 };
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

/// Maps logical chunk `c` in `[0, n)` to an interleaved `(w1, w2)` half index.
pub fn interleaveChunkIndex(logical: usize, n_chunks: usize) usize {
    const half = n_chunks / 2;
    if (logical >= half * 2) return logical;
    const pair = logical / 2;
    return if ((logical & 1) == 0) pair else half + pair;
}

/// Probes Linux page-cache residency across `tok_emb` and active `g8i8_mmaps`
/// using 2 MiB-strided 1-page `mincore(2)` calls (`< 3 ms` for ~24.5 GiB).
pub fn probeResidency(tok_emb: ?[]const u8, g8i8_mmaps: []const ?[]align(4096) const u8) ResidencyStats {
    if (comptime builtin.os.tag != .linux) return .{};
    const ranges = collectRanges(tok_emb, g8i8_mmaps);
    return probeRanges(ranges.slice());
}

fn probeRanges(ranges: []const Range) ResidencyStats {
    var stats: ResidencyStats = .{};
    var vec: [1]u8 = .{0};
    for (ranges) |r| {
        var off: usize = 0;
        while (off < r.len) : (off += sample_stride) {
            const p: [*]u8 = @constCast(r.ptr + off);
            const rc = std.os.linux.mincore(p, page_size, &vec);
            if (@as(isize, @bitCast(rc)) < 0) continue;
            stats.sampled += 1;
            if ((vec[0] & 1) != 0) stats.resident += 1;
        }
    }
    return stats;
}

const WorkerCtx = struct {
    ranges: []const Range,
    max_chunks: usize,
    ram_min_free_mib: u64,
    next_idx: std.atomic.Value(usize) = .init(0),
    warmed_bytes: std.atomic.Value(u64) = .init(0),
    stop_flag: std.atomic.Value(bool) = .init(false),
};

fn locateChunk(ranges: []const Range, global_idx: usize) ?struct { ptr: [*]const u8, len: usize } {
    var rem = global_idx;
    for (ranges) |r| {
        if (rem < r.n_chunks) {
            const phys_chunk = if (r.interleave_halves) interleaveChunkIndex(rem, r.n_chunks) else rem;
            const byte_off = phys_chunk * chunk_bytes;
            const len = @min(chunk_bytes, r.len - byte_off);
            return .{ .ptr = r.ptr + byte_off, .len = len };
        }
        rem -= r.n_chunks;
    }
    return null;
}

fn workerMain(ctx: *WorkerCtx, worker_id: usize) void {
    var vec: [chunk_pages]u8 = undefined;
    var local_chunks: usize = 0;
    while (!ctx.stop_flag.load(.acquire)) {
        const idx = ctx.next_idx.fetchAdd(1, .monotonic);
        if (idx >= ctx.max_chunks) break;
        const chunk = locateChunk(ctx.ranges, idx) orelse break;
        const n_pages = (chunk.len + page_size - 1) / page_size;
        if (n_pages == 0 or n_pages > chunk_pages) continue;

        const rc = std.os.linux.mincore(@constCast(chunk.ptr), chunk.len, &vec);
        if (@as(isize, @bitCast(rc)) >= 0) {
            var resident_pages: usize = 0;
            for (vec[0..n_pages]) |b| resident_pages += (b & 1);
            if (resident_pages * 10 >= n_pages * 9) continue;
        }

        var off: usize = 0;
        while (off < chunk.len) : (off += page_size) {
            const p: *const volatile u8 = &chunk.ptr[off];
            _ = p.*;
        }
        _ = ctx.warmed_bytes.fetchAdd(chunk.len, .monotonic);

        local_chunks += 1;
        if (worker_id == 0 and (local_chunks & 127) == 0 and ctx.ram_min_free_mib > 0) {
            const cur = weights.mmap.readProcMeminfoDirect();
            if (cur.totalMib() > 0 and cur.availableMib() < ctx.ram_min_free_mib) {
                ctx.stop_flag.store(true, .release);
                break;
            }
        }
    }
}

const PrewarmOutcome = struct {
    warmed_bytes: u64 = 0,
    skipped_warm: bool = false,
    stopped_low_ram: bool = false,
};

fn prewarmInternal(
    tok_emb: ?[]const u8,
    g8i8_mmaps: []const ?[]align(4096) const u8,
    ram_min_free_mib: u64,
    min_budget_bytes: u64,
    budget_override: ?u64,
) PrewarmOutcome {
    if (comptime builtin.os.tag != .linux) return .{};
    const ranges = collectRanges(tok_emb, g8i8_mmaps);
    const slice = ranges.slice();
    if (slice.len == 0 or ranges.total_chunks == 0) return .{};

    const t0 = monotonicNs();
    const stats = probeRanges(slice);
    const res_ratio = stats.ratio();
    if (stats.sampled > 0 and res_ratio >= warm_resident_threshold) {
        const probe_ms = @as(f64, @floatFromInt(@max(@as(i128, 0), monotonicNs() - t0))) / 1.0e6;
        log.debug("g8i8 prewarm skipped: {d:.1}% resident ({d}/{d} samples in {d:.2} ms)", .{
            res_ratio * 100.0,
            stats.resident,
            stats.sampled,
            probe_ms,
        });
        return .{ .skipped_warm = true };
    }

    const budget_bytes: u64 = budget_override orelse blk: {
        const mem = weights.mmap.readProcMeminfoDirect();
        const avail_mib = mem.availableMib();
        const reserve_mib = @max(ram_min_free_mib, min_reserve_mib);
        const avail_budget = (avail_mib -| reserve_mib) * 1024 * 1024;
        if (avail_budget < min_budget_bytes) {
            log.info("g8i8 prewarm skipped: MemAvailable={d} MiB <= reserve={d} MiB + 512 MiB", .{
                avail_mib,
                reserve_mib,
            });
            return .{};
        }
        break :blk avail_budget;
    };
    const budget_chunks: usize = @intCast(@min(@as(u64, ranges.total_chunks), budget_bytes / chunk_bytes));
    if (budget_chunks == 0) return .{};

    for (slice) |r| {
        _ = std.os.linux.madvise(@constCast(r.ptr), r.len, std.os.linux.MADV.SEQUENTIAL);
    }
    defer {
        for (slice) |r| {
            _ = std.os.linux.madvise(@constCast(r.ptr), r.len, std.os.linux.MADV.NORMAL);
        }
    }

    const cpus = std.Thread.getCpuCount() catch 4;
    const desired_workers = @min(max_workers, @max(@as(usize, 4), cpus / 2));
    const n_workers = @min(desired_workers, budget_chunks);

    var ctx: WorkerCtx = .{
        .ranges = slice,
        .max_chunks = budget_chunks,
        .ram_min_free_mib = ram_min_free_mib,
    };

    var threads: [max_workers - 1]?std.Thread = @splat(null);
    for (1..n_workers) |wid| {
        threads[wid - 1] = std.Thread.spawn(.{}, workerMain, .{ &ctx, wid }) catch |err| blk: {
            log.warn("g8i8 prewarm worker {d} spawn failed: {t}", .{ wid, err });
            break :blk null;
        };
    }
    workerMain(&ctx, 0);
    for (threads) |maybe_t| {
        if (maybe_t) |t| t.join();
    }

    const warmed = ctx.warmed_bytes.load(.monotonic);
    const elapsed_ms = @as(f64, @floatFromInt(@max(@as(i128, 1), monotonicNs() - t0))) / 1.0e6;
    const warmed_gib = @as(f64, @floatFromInt(warmed)) / (1024.0 * 1024.0 * 1024.0);
    const gbps = warmed_gib / (elapsed_ms / 1000.0);
    log.info("g8i8 prewarm: {d:.2} GiB warmed in {d:.0} ms ({d:.2} GiB/s, {d} threads, initial={d:.1}%{s})", .{
        warmed_gib,
        elapsed_ms,
        gbps,
        n_workers,
        res_ratio * 100.0,
        if (ctx.stop_flag.load(.acquire)) ", stopped-low-ram" else "",
    });
    return .{
        .warmed_bytes = warmed,
        .stopped_low_ram = ctx.stop_flag.load(.acquire),
    };
}

/// Probes residency of `tok_emb` + `g8i8_mmaps` via `mincore(2)` (`< 3 ms`) and,
/// if `< 95%` resident, sequentially pre-warms cold 2 MiB chunks across 4-6 threads
/// while preserving at least `max(ram_min_free_mib, 6144)` MiB of host RAM (`#205`).
pub fn prewarmColdMmaps(
    tok_emb: ?[]const u8,
    g8i8_mmaps: []const ?[]align(4096) const u8,
    ram_min_free_mib: u64,
) void {
    _ = prewarmInternal(tok_emb, g8i8_mmaps, ram_min_free_mib, min_default_budget_bytes, null);
}

const SlabJob = struct {
    slot: u8,
    eid: u16,
    slab_idx: u32,
};

const SlabPackCtx = struct {
    g8_experts: []const [512]loader_mod.G8i8ExpertMmapPtrs,
    stage_base: []u8,
    jobs: [4]SlabJob = undefined,
    count: usize = 0,
    buf_idx: usize = 0,
    wave: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    done: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    shutdown: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
};

fn slabPackWorker(ctx: *SlabPackCtx, wid: usize) void {
    var seen_wave: u32 = 0;
    while (true) {
        while (true) {
            const w = ctx.wave.load(.acquire);
            if (w != seen_wave) {
                seen_wave = w;
                break;
            }
            if (ctx.shutdown.load(.acquire)) return;
            std.atomic.spinLoopHint();
        }
        if (ctx.shutdown.load(.acquire)) return;
        if (wid < ctx.count) {
            const j = ctx.jobs[wid];
            const dst = ctx.stage_base[(ctx.buf_idx * 4 + wid) * cache_mod.g8i8_slab_bytes ..][0..cache_mod.g8i8_slab_bytes];
            cache_mod.packG8i8ExpertToStage(dst, ctx.g8_experts[j.slot][j.eid]);
        }
        _ = ctx.done.fetchAdd(1, .release);
    }
}

/// Pre-fills ~55-60% of free backbone VRAM slabs with `g8i8` experts during load using
/// 4-thread parallel repack overlapped with double-buffered PCIe HtoD DMA (`~12 GB/s`,
/// `~1.0 s`, 0 extra permanent RAM), leaving ~24 slabs/layer free for Chunk-0 direct DtoD
/// promotion so Request #1 on diverse 3k-token prompts completes in `< 2.5 s` (`#205`).
pub fn prefillHotSlabsG8i8(ckpt: *const loader_mod.Checkpoint, cache: *cache_mod.ExpertCache) void {
    if (!ckpt.is_g8i8 or cache.slab_pool == 0) return;
    const g8_experts = ckpt.g8i8_experts orelse return;
    const free_slabs = cache.policy.freeBackboneSlabs();
    const num_backbone: usize = 28;
    const per_layer_avail = free_slabs / num_backbone;
    const per_layer: usize = @min(@as(usize, 512), per_layer_avail -| 24);
    if (per_layer == 0) return;

    const slab_bytes = cache_mod.g8i8_slab_bytes;
    const stage_buf = cuda.memory.allocHost(8 * slab_bytes) catch return;
    defer cuda.memory.freeHost(stage_buf) catch |err| log.warn("g8i8 slab prefill freeHost failed: {t}", .{err});
    const copy_stream = cuda.Stream.create(.{ .non_blocking = true }) catch return;
    defer copy_stream.destroy() catch |err| log.warn("g8i8 slab prefill stream destroy failed: {t}", .{err});
    const ev: [2]cuda.Event = .{
        cuda.Event.create(.{ .disable_timing = true }) catch return,
        cuda.Event.create(.{ .disable_timing = true }) catch return,
    };
    defer {
        ev[0].destroy() catch |err| log.warn("g8i8 slab prefill event 0 destroy failed: {t}", .{err});
        ev[1].destroy() catch |err| log.warn("g8i8 slab prefill event 1 destroy failed: {t}", .{err});
    }
    var ev_armed: [2]bool = .{ false, false };

    const t0 = monotonicNs();
    var ctx: SlabPackCtx = .{ .g8_experts = g8_experts, .stage_base = stage_buf };
    var workers: [3]?std.Thread = @splat(null);
    for (0..3) |i| {
        workers[i] = std.Thread.spawn(.{}, slabPackWorker, .{ &ctx, i + 1 }) catch null;
    }
    defer {
        ctx.shutdown.store(true, .release);
        _ = ctx.wave.fetchAdd(1, .release);
        for (workers) |maybe_t| {
            if (maybe_t) |t| t.join();
        }
    }

    var n_workers_alive: u32 = 0;
    for (workers) |w| if (w != null) {
        n_workers_alive += 1;
    };

    var cur_jobs: [4]SlabJob = undefined;
    var cur_n: usize = 0;
    var buf_idx: usize = 0;
    var filled: usize = 0;

    var eid: usize = 0;
    while (eid < per_layer) : (eid += 1) {
        var slot: usize = 0;
        while (slot < num_backbone) : (slot += 1) {
            const slab_idx = cache.policy.findFreeSlab(@intCast(slot), @intCast(eid)) orelse continue;
            cur_jobs[cur_n] = .{ .slot = @intCast(slot), .eid = @intCast(eid), .slab_idx = slab_idx };
            cur_n += 1;
            if (cur_n == 4 or (eid + 1 == per_layer and slot + 1 == num_backbone)) {
                if (ev_armed[buf_idx]) {
                    ev[buf_idx].synchronize() catch break;
                    ev_armed[buf_idx] = false;
                }
                if (n_workers_alive == 3) {
                    ctx.jobs = cur_jobs;
                    ctx.count = cur_n;
                    ctx.buf_idx = buf_idx;
                    ctx.done.store(0, .release);
                    _ = ctx.wave.fetchAdd(1, .release);
                    // Main thread packs job 0 in parallel with workers 1..3.
                    const dst0 = stage_buf[(buf_idx * 4) * slab_bytes ..][0..slab_bytes];
                    cache_mod.packG8i8ExpertToStage(dst0, g8_experts[cur_jobs[0].slot][cur_jobs[0].eid]);
                    while (ctx.done.load(.acquire) < 3) std.atomic.spinLoopHint();
                } else {
                    for (0..cur_n) |k| {
                        const j = cur_jobs[k];
                        const dst = stage_buf[(buf_idx * 4 + k) * slab_bytes ..][0..slab_bytes];
                        cache_mod.packG8i8ExpertToStage(dst, g8_experts[j.slot][j.eid]);
                    }
                }
                for (0..cur_n) |k| {
                    const j = cur_jobs[k];
                    const src = stage_buf[(buf_idx * 4 + k) * slab_bytes ..][0..slab_bytes];
                    const dst_dev = cache.slab_pool + @as(usize, j.slab_idx) * slab_bytes;
                    cuda.memory.copyHtoDAsync(dst_dev, src, copy_stream) catch break;
                    cache.policy.commitFreeSlab(j.slab_idx, j.slot, j.eid);
                    filled += 1;
                }
                ev[buf_idx].record(copy_stream) catch |err| log.warn("g8i8 slab prefill event record failed: {t}", .{err});
                ev_armed[buf_idx] = true;
                buf_idx ^= 1;
                cur_n = 0;
            }
        }
    }
    copy_stream.synchronize() catch |err| log.warn("g8i8 slab prefill stream sync failed: {t}", .{err});

    const elapsed_ms = @as(f64, @floatFromInt(@max(@as(i128, 1), monotonicNs() - t0))) / 1.0e6;
    const gib = @as(f64, @floatFromInt(filled * slab_bytes)) / (1024.0 * 1024.0 * 1024.0);
    log.info("g8i8 slab prefill: {d} slabs ({d:.2} GiB, {d}/layer) in {d:.0} ms ({d:.2} GiB/s)", .{
        filled,
        gib,
        per_layer,
        elapsed_ms,
        gib / (elapsed_ms / 1000.0),
    });
}

test "interleaveChunkIndex is a bijection covering both w1 and w2 halves" {
    for ([_]usize{ 1, 2, 5, 8, 9 }) |n| {
        var seen: [16]bool = @splat(false);
        for (0..n) |i| {
            const idx = interleaveChunkIndex(i, n);
            try std.testing.expect(idx < n);
            try std.testing.expect(!seen[idx]);
            seen[idx] = true;
        }
        if (n >= 2) {
            try std.testing.expectEqual(@as(usize, 0), interleaveChunkIndex(0, n));
            try std.testing.expectEqual(n / 2, interleaveChunkIndex(1, n));
        }
    }
}

test "probeResidency and prewarmInternal warm cold mmap and fast-skip warm mmap (#205)" {
    if (comptime builtin.os.tag != .linux) return;
    const map_len: usize = 4 * 1024 * 1024;
    const mapped = try std.posix.mmap(
        null,
        map_len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(mapped);

    const mmaps = [_]?[]align(4096) const u8{mapped};
    const before = probeResidency(null, &mmaps);
    try std.testing.expectEqual(@as(usize, 2), before.sampled);
    try std.testing.expectEqual(@as(usize, 0), before.resident);

    const first = prewarmInternal(null, &mmaps, 0, 0, map_len);
    try std.testing.expect(!first.skipped_warm);
    try std.testing.expectEqual(@as(u64, map_len), first.warmed_bytes);

    const after = probeResidency(null, &mmaps);
    try std.testing.expectEqual(@as(usize, 2), after.sampled);
    try std.testing.expectEqual(@as(usize, 2), after.resident);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), after.ratio(), 1e-6);

    const second = prewarmInternal(null, &mmaps, 0, 0, map_len);
    try std.testing.expect(second.skipped_warm);
    try std.testing.expectEqual(@as(u64, 0), second.warmed_bytes);
}
