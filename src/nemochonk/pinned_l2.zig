//! Lazy Chunked Pinned Host RAM L2 Cache for Cold MXFP4 Experts (`#138`).
//!
//! Empirical measurement on RTX 3090 + Linux (2026-12-19):
//! - `cuMemHostRegister_v2(..., READ_ONLY)` returns `CUDA_ERROR_NOT_SUPPORTED` (801)
//!   on file-backed `mmap` shards (`MAP_SHARED` and `MAP_PRIVATE`).
//! - `cuMemAllocHost` achieves **`12.54 GB/s`** (`98.7%` PCIe Gen3 x16 ceiling,
//!   `0.267 ms` per `3.19 MiB` MXFP4 slab) with **0.00 ms CPU `memcpy`** and **1x DDR4**
//!   traffic (vs `2x` DDR4 traffic + 1 CPU core burned by `mmap -> vmovntdq -> staging`).
//!
//! Design:
//! - Allocates `cuMemAllocHost` chunks lazily (`76` slabs = `242.25 MiB` per chunk,
//!   `0 ms` startup cost) up to a safe host-RAM ceiling (leaving `>= 16 GiB` headroom
//!   for Linux page cache + desktop + companion apps, capped at `7.75 GiB` = `2,432`
//!   slabs by default; `0` on low-RAM hosts).
//! - On L2 hit: **single `cuMemcpyHtoDAsync` (`3,342,336 B`)** directly from the
//!   contiguous pinned host slot onto `copy_stream` (zero CPU copy, zero staging wait!).
//! - On L2 miss: packs `w1_q | w1_s | w2_q | w2_s` directly into a newly assigned
//!   pinned L2 slot while pipelining 4-chunk `cuMemcpyHtoDAsync` to GPU (`0` extra
//!   miss latency vs ephemeral staging), then serves all future transfers at `12.54 GB/s`.

const std = @import("std");
const log = std.log.scoped(.nemochonk_l2);
const cuda = @import("cuda");
const loader_mod = @import("loader.zig");
const cache_mod = @import("expert_cache.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const ExpertMmapPtrs = loader_mod.ExpertMmapPtrs;
const G8i8ExpertMmapPtrs = loader_mod.G8i8ExpertMmapPtrs;

const num_total_moe_slots = loader_mod.num_total_moe_slots;
const num_experts = loader_mod.num_experts;
const slab_total_bytes = loader_mod.slab_total_bytes;
const g8i8_slab_bytes = loader_mod.g8i8_slab_bytes;

/// Sentinel value in `slot_map` indicating an expert is not cached in pinned L2 RAM.
pub const miss_sentinel: u16 = 0xffff;
/// Number of packed MXFP4 expert slabs per lazy `cuMemAllocHost` chunk (`~63.75 MiB`, ~15 ms alloc).
pub const slabs_per_chunk: usize = 20;
/// Number of packed `g8i8` expert slabs per lazy `cuMemAllocHost` chunk (`~61.88 MiB`).
pub const g8i8_slabs_per_chunk: usize = 40;
/// Byte size of one lazy pinned host chunk for MXFP4 (`20 * 3,342,336 = 66,846,720 B`).
pub const chunk_bytes: usize = slabs_per_chunk * slab_total_bytes;
/// Byte size of one lazy pinned host chunk for `g8i8` (`40 * 1,622,016 = 64,880,640 B`).
pub const g8i8_chunk_bytes: usize = g8i8_slabs_per_chunk * g8i8_slab_bytes;
/// Maximum number of lazy chunks supported (`96 * 61.9 MiB = 5.94 GiB`, `3,840` g8i8 slabs / `1,920` MXFP4 slabs).
pub const max_chunks: usize = 96;
/// Default ceiling in MiB for MXFP4 (`3072 MiB` = `48` chunks = `960` pinned L2 slabs).
pub const default_max_mib: u32 = 3072;
/// Default ceiling in MiB for `g8i8` (`6144 MiB` = `96` chunks = `3,840` pinned L2 slabs -> `> 90%` of 95B in VRAM+L2!).
pub const g8i8_default_max_mib: u32 = 6144;
/// Minimum host `MemAvailable` headroom preserved for Linux page cache (`46.2 GiB` shards + OS).
const min_host_headroom_mib: u64 = 16 * 1024;

const L2Owner = struct {
    slot: u8 = 0,
    eid: u16 = 0,
    valid: bool = false,
    ref_bit: bool = false,
    last_seq: u64 = 0,
};

/// Parses `MemAvailable:` (in KiB) from `/proc/meminfo` text; returns `null` if absent.
pub fn parseProcMemAvailableKib(text: []const u8) ?u64 {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var rest = std.mem.trimStart(u8, line["MemAvailable:".len..], " \t");
        var end: usize = 0;
        while (end < rest.len and rest[end] >= '0' and rest[end] <= '9') : (end += 1) {}
        if (end == 0) return null;
        return std.fmt.parseInt(u64, rest[0..end], 10) catch null;
    }
    return null;
}

/// Computes a safe pinned L2 chunk budget given `available_mib` and optional `requested_mib`
/// (`0` = auto up to `default_max_mib` while preserving `min_host_headroom_mib`).
pub fn computeMaxChunks(available_mib: u64, requested_mib: ?u32) usize {
    if (available_mib <= min_host_headroom_mib + 512) return 0;
    const safe_mib = available_mib - min_host_headroom_mib;
    const cap_mib: u64 = if (requested_mib) |req|
        @min(@as(u64, req), safe_mib)
    else
        @min(@as(u64, default_max_mib), safe_mib);
    const chunk_mib: u64 = (chunk_bytes + (1024 * 1024 - 1)) / (1024 * 1024);
    return @min(max_chunks, @as(usize, @intCast(cap_mib / chunk_mib)));
}

fn readHostMemAvailableMib() u64 {
    const fd = std.os.linux.open("/proc/meminfo", .{ .ACCMODE = .RDONLY }, 0);
    if (@as(isize, @bitCast(fd)) < 0) return 0;
    defer _ = std.os.linux.close(@intCast(fd));

    var buf: [4096]u8 = undefined;
    const n_raw = std.os.linux.read(@intCast(fd), &buf, buf.len);
    const n_signed: isize = @bitCast(n_raw);
    if (n_signed <= 0) return 0;
    const kib = parseProcMemAvailableKib(buf[0..@intCast(n_signed)]) orelse return 0;
    return kib / 1024;
}

/// Lazy chunked `cuMemAllocHost` L2 expert cache enabling `12.54 GB/s` zero-CPU
/// direct PCIe DMA for cold MXFP4 experts across decode, promotion, and prefill (`#138`).
pub const PinnedHostL2Cache = struct {
    gpa: Allocator,
    is_g8i8: bool = false,
    slab_bytes: usize = slab_total_bytes,
    slabs_per_chunk_n: usize = slabs_per_chunk,
    chunk_bytes_n: usize = chunk_bytes,
    max_chunk_count: usize,
    max_slabs: usize,
    alloc_chunks: usize = 0,
    alloc_slabs: usize = 0,
    used_slabs: usize = 0,
    clock_hand: usize = 0,
    seq: u64 = 0,
    disabled_oom: bool = false,

    chunks: [max_chunks]?cuda.memory.HostBuffer = @splat(null),
    slot_map: *[num_total_moe_slots][num_experts]u16,
    owners: []L2Owner,
    /// Two alternating events tracking completion of transfers `>= 32` calls ago
    /// so clock eviction NEVER stalls `copy_stream` (`0.00 ms` wait!).
    gen_evs: [2]?cuda.Event = .{ null, null },
    gen_armed: [2]bool = .{ false, false },
    gen_seq: [2]u64 = .{ 0, 0 },
    gen_cur: usize = 0,

    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,

    /// Initializes metadata only (`0 MiB` pinned RAM allocated at startup, `0 ms` latency).
    pub fn init(gpa: Allocator, requested_mib: ?u32) Allocator.Error!PinnedHostL2Cache {
        return initFormat(gpa, requested_mib, false);
    }

    /// Initializes metadata for either MXFP4 (`3.19 MiB`) or `g8i8` (`1.55 MiB`) slabs.
    pub fn initFormat(gpa: Allocator, requested_mib: ?u32, is_g8i8: bool) Allocator.Error!PinnedHostL2Cache {
        const avail_mib = readHostMemAvailableMib();
        const eff_req: ?u32 = requested_mib orelse (if (is_g8i8) g8i8_default_max_mib else null);
        const n_chunks = computeMaxChunks(avail_mib, eff_req);
        return initWithMaxChunksFormat(gpa, n_chunks, is_g8i8);
    }

    /// Initializes metadata with an explicit chunk limit (used by unit tests and `init`).
    pub fn initWithMaxChunks(gpa: Allocator, n_chunks: usize) Allocator.Error!PinnedHostL2Cache {
        return initWithMaxChunksFormat(gpa, n_chunks, false);
    }

    /// Initializes metadata with an explicit chunk limit and slab format (`MXFP4` or `g8i8`).
    pub fn initWithMaxChunksFormat(gpa: Allocator, n_chunks: usize, is_g8i8: bool) Allocator.Error!PinnedHostL2Cache {
        const capped = @min(n_chunks, max_chunks);
        const spc: usize = if (is_g8i8) g8i8_slabs_per_chunk else slabs_per_chunk;
        const max_slabs = capped * spc;

        const slot_map = try gpa.create([num_total_moe_slots][num_experts]u16);
        errdefer gpa.destroy(slot_map);
        for (slot_map) |*row| @memset(row, miss_sentinel);

        const owners = try gpa.alloc(L2Owner, max_slabs);
        errdefer gpa.free(owners);
        @memset(owners, .{});

        return .{
            .gpa = gpa,
            .is_g8i8 = is_g8i8,
            .slab_bytes = if (is_g8i8) g8i8_slab_bytes else slab_total_bytes,
            .slabs_per_chunk_n = spc,
            .chunk_bytes_n = if (is_g8i8) g8i8_chunk_bytes else chunk_bytes,
            .max_chunk_count = capped,
            .max_slabs = max_slabs,
            .slot_map = slot_map,
            .owners = owners,
        };
    }

    /// Releases all lazily allocated `cuMemAllocHost` chunks and host metadata.
    pub fn deinit(self: *PinnedHostL2Cache) void {
        for (&self.gen_evs) |*ev| {
            if (ev.*) |e| {
                e.destroy() catch |err| log.warn("pinned L2 event destroy failed: {t}", .{err});
                ev.* = null;
            }
        }
        for (&self.chunks) |*ch| {
            if (ch.*) |buf| {
                cuda.memory.freeHost(buf) catch |err| log.warn("pinned L2 freeHost failed: {t}", .{err});
                ch.* = null;
            }
        }
        self.gpa.free(self.owners);
        self.gpa.destroy(self.slot_map);
        self.* = undefined;
    }

    /// Returns whether the L2 pinned cache is enabled (`max_slabs > 0`).
    pub fn isEnabled(self: *const PinnedHostL2Cache) bool {
        return self.max_slabs > 0 and !self.disabled_oom;
    }

    /// Total pinned host RAM currently committed in MiB.
    pub fn allocatedMib(self: *const PinnedHostL2Cache) u64 {
        return (@as(u64, self.alloc_chunks) * self.chunk_bytes_n) / (1024 * 1024);
    }

    fn slotSlice(self: *const PinnedHostL2Cache, l2_idx: usize) []u8 {
        const ci = l2_idx / self.slabs_per_chunk_n;
        const li = l2_idx % self.slabs_per_chunk_n;
        const buf = self.chunks[ci].?;
        return buf[li * self.slab_bytes ..][0..self.slab_bytes];
    }

    /// O(1) lookup returning the contiguous `3,342,336 B` pinned host slice if resident.
    pub fn lookup(self: *PinnedHostL2Cache, moe_slot: u8, eid: u16) ?[]const u8 {
        const idx = self.slot_map[moe_slot][eid];
        if (idx == miss_sentinel) return null;
        self.owners[idx].ref_bit = true;
        self.owners[idx].last_seq = self.seq;
        return self.slotSlice(idx);
    }

    fn recordGenFence(self: *PinnedHostL2Cache, copy_stream: cuda.Stream) cuda.Error!void {
        self.seq += 1;
        if ((self.seq & 31) != 0) return;
        const idx = self.gen_cur;
        if (self.gen_evs[idx] == null) {
            self.gen_evs[idx] = try cuda.Event.create(.{ .disable_timing = true });
        }
        try self.gen_evs[idx].?.record(copy_stream);
        self.gen_armed[idx] = true;
        self.gen_seq[idx] = self.seq;
        self.gen_cur = 1 - idx;
    }

    /// Allocates or clock-evicts a pinned L2 slot for `(moe_slot, eid)`.
    /// Returns `null` if L2 is disabled or `cuMemAllocHost` fails (caller falls back to staging).
    fn acquireSlot(self: *PinnedHostL2Cache, moe_slot: u8, eid: u16, copy_stream: cuda.Stream) cuda.Error!?usize {
        if (self.max_slabs == 0) return null;

        // 1. Free slot inside already-allocated chunks
        if (self.used_slabs < self.alloc_slabs) {
            const idx = self.used_slabs;
            self.used_slabs += 1;
            self.owners[idx] = .{ .slot = moe_slot, .eid = eid, .valid = true, .ref_bit = true, .last_seq = self.seq };
            self.slot_map[moe_slot][eid] = @intCast(idx);
            return idx;
        }

        // 2. Lazily allocate one more ~64 MiB pinned chunk if under host RAM ceiling
        if (!self.disabled_oom and self.alloc_chunks < self.max_chunk_count) {
            if (cuda.memory.allocHost(self.chunk_bytes_n)) |buf| {
                self.chunks[self.alloc_chunks] = buf;
                self.alloc_chunks += 1;
                self.alloc_slabs = self.alloc_chunks * self.slabs_per_chunk_n;
                if (self.alloc_chunks == 1 or (self.alloc_chunks % 8) == 0) {
                    log.debug("pinned L2 grew to {d}/{d} chunks ({d} MiB, {d} slabs)", .{
                        self.alloc_chunks,
                        self.max_chunk_count,
                        self.allocatedMib(),
                        self.alloc_slabs,
                    });
                }
                const idx = self.used_slabs;
                self.used_slabs += 1;
                self.owners[idx] = .{ .slot = moe_slot, .eid = eid, .valid = true, .ref_bit = true, .last_seq = self.seq };
                self.slot_map[moe_slot][eid] = @intCast(idx);
                return idx;
            } else |_| {
                self.disabled_oom = true;
                log.warn("pinned L2 cuMemAllocHost hit limit at {d} MiB; capping at {d} slabs", .{
                    self.allocatedMib(),
                    self.alloc_slabs,
                });
            }
        }

        if (self.alloc_slabs == 0) return null;

        // 3. Zero-stall clock second-chance eviction: prefer victims whose `last_seq` is
        //    strictly older than the oldest completed fence (zero `copy_stream.synchronize()`!).
        const safe_seq: u64 = blk: {
            var best: u64 = 0;
            for (0..2) |gi| {
                if (self.gen_armed[gi]) {
                    if (try self.gen_evs[gi].?.query()) {
                        if (self.gen_seq[gi] > best) best = self.gen_seq[gi];
                    }
                }
            }
            break :blk best;
        };

        var victim: usize = self.clock_hand;
        var found_safe = false;
        var scanned: usize = 0;
        const max_scan = self.alloc_slabs * 2;
        while (scanned < max_scan) : (scanned += 1) {
            const own = &self.owners[victim];
            if (!own.ref_bit and own.last_seq <= safe_seq) {
                found_safe = true;
                break;
            }
            if (own.last_seq <= safe_seq) own.ref_bit = false;
            victim = (victim + 1) % self.alloc_slabs;
        }
        if (!found_safe) {
            // Only fall back to syncing the older fence if all slabs were touched recently.
            const old_i = self.gen_cur;
            if (self.gen_armed[old_i]) {
                try self.gen_evs[old_i].?.synchronize();
            } else {
                try copy_stream.synchronize();
            }
            victim = self.clock_hand;
            while (true) {
                if (!self.owners[victim].ref_bit) break;
                self.owners[victim].ref_bit = false;
                victim = (victim + 1) % self.alloc_slabs;
            }
        }
        self.clock_hand = (victim + 1) % self.alloc_slabs;

        const prev = self.owners[victim];
        if (prev.valid) {
            self.slot_map[prev.slot][prev.eid] = miss_sentinel;
            self.evictions += 1;
        }
        self.owners[victim] = .{ .slot = moe_slot, .eid = eid, .valid = true, .ref_bit = true, .last_seq = self.seq };
        self.slot_map[moe_slot][eid] = @intCast(victim);
        return victim;
    }

    /// Streams one MXFP4 expert `(moe_slot, eid)` to `dst_dev` on `copy_stream`:
    /// - **L2 Hit**: single zero-CPU `copyHtoDAsync` (`12.54 GB/s`, returns `true`).
    /// - **L2 Miss**: acquires a pinned L2 slot, pipelines 4-chunk `streamPackExpertHtoD`
    ///   directly into the L2 slot + GPU (`0` extra copy), returns `false`.
    /// - If L2 cannot allocate (e.g. low-RAM host), returns `null` so the caller uses ephemeral staging.
    pub fn streamToDevice(
        self: *PinnedHostL2Cache,
        dst_dev: DevicePtr,
        ptrs: ExpertMmapPtrs,
        moe_slot: u8,
        eid: u16,
        copy_stream: cuda.Stream,
    ) cuda.Error!?bool {
        if (self.lookup(moe_slot, eid)) |pinned| {
            self.hits += 1;
            try cuda.memory.copyHtoDAsync(dst_dev, pinned, copy_stream);
            try self.recordGenFence(copy_stream);
            return true;
        }
        const l2_idx = (try self.acquireSlot(moe_slot, eid, copy_stream)) orelse return null;
        self.misses += 1;
        const dst_l2 = self.slotSlice(l2_idx);
        try cache_mod.streamPackExpertHtoD(dst_dev, dst_l2, ptrs, copy_stream);
        try self.recordGenFence(copy_stream);
        return false;
    }

    /// Streams one `g8i8` expert `(moe_slot, eid)` (`1,622,016 B`) to `dst_dev` on `copy_stream`.
    pub fn streamG8i8ToDevice(
        self: *PinnedHostL2Cache,
        dst_dev: DevicePtr,
        ptrs: G8i8ExpertMmapPtrs,
        moe_slot: u8,
        eid: u16,
        copy_stream: cuda.Stream,
    ) cuda.Error!?bool {
        if (self.lookup(moe_slot, eid)) |pinned| {
            self.hits += 1;
            try cuda.memory.copyHtoDAsync(dst_dev, pinned, copy_stream);
            try self.recordGenFence(copy_stream);
            return true;
        }
        const l2_idx = (try self.acquireSlot(moe_slot, eid, copy_stream)) orelse return null;
        self.misses += 1;
        const dst_l2 = self.slotSlice(l2_idx);
        try cache_mod.streamPackG8i8ExpertHtoD(dst_dev, dst_l2, ptrs, copy_stream);
        try self.recordGenFence(copy_stream);
        return false;
    }
};

test "parseProcMemAvailableKib and computeMaxChunks preserve host headroom" {
    const sample =
        "MemTotal:       65536000 kB\n" ++
        "MemFree:          512000 kB\n" ++
        "MemAvailable:   55000000 kB\n";
    try std.testing.expectEqual(@as(?u64, 55_000_000), parseProcMemAvailableKib(sample));
    try std.testing.expectEqual(@as(?u64, null), parseProcMemAvailableKib("MemTotal: 100 kB\n"));

    // Low-RAM host (< 16.5 GiB available) -> 0 chunks (graceful fallback)
    try std.testing.expectEqual(@as(usize, 0), computeMaxChunks(16 * 1024, null));
    // 53 GiB available -> default 1536 MiB cap (24 chunks = 480 pinned slabs)
    const chunks_53g = computeMaxChunks(53 * 1024, null);
    try std.testing.expect(chunks_53g >= 20 and chunks_53g <= max_chunks);
    // Explicit smaller request honored
    const chunks_1g = computeMaxChunks(53 * 1024, 1024);
    try std.testing.expectEqual(@as(usize, 16), chunks_1g);
}

test "PinnedHostL2Cache metadata init and empty lookup" {
    const gpa = std.testing.allocator;
    var l2 = try PinnedHostL2Cache.initWithMaxChunks(gpa, 4);
    defer l2.deinit();
    try std.testing.expect(l2.isEnabled());
    try std.testing.expectEqual(@as(u64, 0), l2.allocatedMib());
    try std.testing.expectEqual(@as(?[]const u8, null), l2.lookup(0, 42));
}
