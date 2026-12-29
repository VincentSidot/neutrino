//! L3 NVMe KV snapshot cold store adapter for Muse-Glimmer-1.5-30B (`#161`),
//! built on the shared `l3_cache.CheckpointStore` engine.
//!
//! Persists `kv_pool.KvSnapshot` (`39` SWA-2048 ring layers + `13` global NoPE
//! Full KV layers + optional SealKV `Sink16`) under `<kv_disk_dir>/glimmer/*.glkv`
//! with zero extra bulk RAM copies, LRU eviction, namespace pinning/eviction, and
//! schema isolation.

const std = @import("std");
const log = std.log.scoped(.glimmer_disk);
const l3_cache = @import("l3_cache");
const cfg_mod = @import("config.zig");
const kv_pool = @import("kv_pool.zig");

const Allocator = std.mem.Allocator;
const CheckpointStore = l3_cache.CheckpointStore;

/// Isolated subdirectory under `--kv-disk-dir` holding Muse-Glimmer `.glkv` files.
pub const subdir_name = "glimmer";
/// Default minimum token count required before auto-persisting a session to NVMe.
pub const default_min_persist_tokens: usize = 512;

/// Errors returned by Muse-Glimmer L3 disk cache operations.
pub const Error = l3_cache.Error;
/// Unified live telemetry snapshot for `/v1/cache/stats`.
pub const Stats = l3_cache.Stats;

/// Options passed to `DiskCache.open`.
pub const OpenOptions = struct {
    /// Maximum aggregate byte footprint allowed under `<dir>/glimmer/`.
    max_bytes: u64 = 24 * (1 << 30),
    /// Active global NoPE KV format (`.f16` or `.sealkv_q4_1`).
    kv_mode: cfg_mod.KvMode,
    /// Active context ceiling (`token_len < max_ctx` required for prefix restore).
    max_ctx: u32 = 32_768,
    /// SWA-2048 ring capacity (`swa_ring_cap` must match on reload).
    swa_ring_cap: u32 = 2048,
    /// Optional daemon-scoped L3 `KeyRing` for streaming `Aegis256` encryption (`#160`).
    key_ring: ?*l3_cache.KeyRing = null,
};

/// Hydrated Muse-Glimmer KV snapshot loaded from NVMe.
pub const LoadedSnapshot = struct {
    tokens: []u32,
    vision_hash: u64 = 0,
    namespace_hash: u64,
    pinned: bool,
    kv: kv_pool.KvSnapshot,

    /// Releases owned token slice and KV snapshot buffers.
    pub fn deinit(self: *LoadedSnapshot, gpa: Allocator) void {
        gpa.free(self.tokens);
        self.kv.deinit(gpa);
        self.* = undefined;
    }
};

fn computeSchemaFp(kv_mode: cfg_mod.KvMode, swa_ring_cap: u32) u64 {
    var h = std.hash.Wyhash.init(0x474c_4b56_5343_4831);
    const meta = [_]u64{
        @backingInt(kv_mode),
        swa_ring_cap,
    };
    h.update(std.mem.sliceAsBytes(&meta));
    const v = h.final();
    return if (v == 0) 1 else v;
}

fn encodeMeta(swa_len: u64, full_len: u64, sink_len: u64, full_per_layer: u64) [l3_cache.checkpoint_store.model_meta_bytes]u8 {
    var buf: [l3_cache.checkpoint_store.model_meta_bytes]u8 = @splat(0);
    std.mem.writeInt(u64, buf[0..8], swa_len, .little);
    std.mem.writeInt(u64, buf[8..16], full_len, .little);
    std.mem.writeInt(u64, buf[16..24], sink_len, .little);
    std.mem.writeInt(u64, buf[24..32], full_per_layer, .little);
    return buf;
}

const DecodedMeta = struct {
    swa_len: u64,
    full_len: u64,
    sink_len: u64,
    full_per_layer: u64,
};

fn decodeMeta(buf: *const [l3_cache.checkpoint_store.model_meta_bytes]u8) DecodedMeta {
    return .{
        .swa_len = std.mem.readInt(u64, buf[0..8], .little),
        .full_len = std.mem.readInt(u64, buf[8..16], .little),
        .sink_len = std.mem.readInt(u64, buf[16..24], .little),
        .full_per_layer = std.mem.readInt(u64, buf[24..32], .little),
    };
}

/// Persistent L3 NVMe KV snapshot store for Muse-Glimmer-1.5-30B (`<kv_disk_dir>/glimmer/`).
pub const DiskCache = struct {
    gpa: Allocator,
    io: std.Io,
    store: *CheckpointStore,
    kv_mode: cfg_mod.KvMode,
    swa_ring_cap: u32,

    /// Opens (or creates) `<base_dir>/glimmer/`, backed by `l3_cache.CheckpointStore`.
    pub fn open(gpa: Allocator, io: std.Io, base_dir: []const u8, opts: OpenOptions) Error!*DiskCache {
        const store = try CheckpointStore.open(gpa, io, base_dir, .{
            .subdir = subdir_name,
            .ext = ".glkv",
            .schema_fp = computeSchemaFp(opts.kv_mode, opts.swa_ring_cap),
            .max_bytes = opts.max_bytes,
            .max_ctx = opts.max_ctx,
            .key_ring = opts.key_ring,
        });
        errdefer store.deinit();

        const self = try gpa.create(DiskCache);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .store = store,
            .kv_mode = opts.kv_mode,
            .swa_ring_cap = opts.swa_ring_cap,
        };
        return self;
    }

    /// Releases index entries and closes the underlying `CheckpointStore`.
    pub fn deinit(self: *DiskCache) void {
        self.store.deinit();
        const gpa = self.gpa;
        self.* = undefined;
        gpa.destroy(self);
    }

    /// Returns live L3 telemetry statistics.
    pub fn stats(self: *const DiskCache) Stats {
        return self.store.stats();
    }

    /// Returns `true` if `tokens` is already persisted on disk.
    pub fn contains(self: *const DiskCache, tokens: []const u32) bool {
        return self.store.contains(tokens, 0);
    }

    /// Returns `true` if `tokens` is persisted under `kv_key_id` (`#160`).
    pub fn containsForKey(self: *const DiskCache, tokens: []const u32, kv_key_id: ?[]const u8) bool {
        return self.store.containsForKey(tokens, 0, kv_key_id);
    }

    /// Returns `true` if `(tokens, vision_hash)` is persisted under `kv_key_id` (`#193`).
    pub fn containsForKeyWithVision(self: *const DiskCache, tokens: []const u32, vision_hash: u64, kv_key_id: ?[]const u8) bool {
        return self.store.containsForKey(tokens, vision_hash, kv_key_id);
    }

    /// Indexes previously locked encrypted checkpoints matching `key_id_hash` (`#160`).
    pub fn unlockKey(self: *DiskCache, key_id_hash: u64) Error!u32 {
        return self.store.unlockKey(key_id_hash);
    }

    /// Moves unlocked encrypted checkpoints back to locked state on key lock (`#160`).
    pub fn lockKey(self: *DiskCache, key_id_hash: ?u64) u32 {
        return self.store.lockKey(key_id_hash);
    }

    /// Atomically persists a `KvSnapshot` to `<dir>/glimmer/<hash>.glkv`.
    pub fn save(
        self: *DiskCache,
        tokens: []const u32,
        namespace_hash: u64,
        pinned: bool,
        snap: *const kv_pool.KvSnapshot,
    ) Error!bool {
        return self.saveForKey(tokens, namespace_hash, pinned, null, snap);
    }

    /// Atomically persists a `KvSnapshot` under `kv_key_id` (`#160`).
    pub fn saveForKey(
        self: *DiskCache,
        tokens: []const u32,
        namespace_hash: u64,
        pinned: bool,
        kv_key_id: ?[]const u8,
        snap: *const kv_pool.KvSnapshot,
    ) Error!bool {
        return self.saveForKeyWithVision(tokens, 0, namespace_hash, pinned, kv_key_id, snap);
    }

    /// Atomically persists a `KvSnapshot` with `vision_hash` under `kv_key_id` (`#193`).
    pub fn saveForKeyWithVision(
        self: *DiskCache,
        tokens: []const u32,
        vision_hash: u64,
        namespace_hash: u64,
        pinned: bool,
        kv_key_id: ?[]const u8,
        snap: *const kv_pool.KvSnapshot,
    ) Error!bool {
        return self.saveForKeyWithFlags(tokens, vision_hash, namespace_hash, pinned, 0, kv_key_id, snap);
    }

    /// Atomically persists a `KvSnapshot` with `vision_hash` and extra `CheckpointStore`
    /// caller flags (e.g. `l3_cache.checkpoint_store.flag_shared_prefix`, `#196`) under `kv_key_id`.
    pub fn saveForKeyWithFlags(
        self: *DiskCache,
        tokens: []const u32,
        vision_hash: u64,
        namespace_hash: u64,
        pinned: bool,
        extra_user_flags: u32,
        kv_key_id: ?[]const u8,
        snap: *const kv_pool.KvSnapshot,
    ) Error!bool {
        if (tokens.len == 0 or snap.seq_len != tokens.len) return error.Incompatible;
        if (snap.kv_mode != self.kv_mode or snap.swa_ring_cap != self.swa_ring_cap) return error.Incompatible;

        const slices = [_][]const u8{ snap.swa_bytes, snap.full_bytes, snap.sink_bytes };
        return self.store.save(.{
            .tokens = tokens,
            .vision_hash = vision_hash,
            .namespace_hash = namespace_hash,
            .pinned = pinned,
            .user_flags = extra_user_flags,
            .model_meta = encodeMeta(snap.swa_bytes.len, snap.full_bytes.len, snap.sink_bytes.len, snap.full_per_layer_bytes),
            .kv_key_id = kv_key_id,
        }, &slices);
    }

    /// Finds the longest matching persisted prefix for `prompt_ids` and hydrates its `KvSnapshot`.
    pub fn findBestPrefixAndLoad(
        self: *DiskCache,
        gpa: Allocator,
        prompt_ids: []const u32,
    ) Error!?LoadedSnapshot {
        return self.findBestPrefixAndLoadForKey(gpa, prompt_ids, null);
    }

    /// Finds the longest matching persisted prefix under `kv_key_id` and hydrates its `KvSnapshot` (`#160`).
    pub fn findBestPrefixAndLoadForKey(
        self: *DiskCache,
        gpa: Allocator,
        prompt_ids: []const u32,
        kv_key_id: ?[]const u8,
    ) Error!?LoadedSnapshot {
        return self.findBestPrefixAndLoadWithQuery(gpa, prompt_ids, .{}, kv_key_id);
    }

    /// Finds the longest matching persisted prefix matching prefix-local vision `query` (`#193`).
    pub fn findBestPrefixAndLoadWithQuery(
        self: *DiskCache,
        gpa: Allocator,
        prompt_ids: []const u32,
        query: l3_cache.VisionPrefixQuery,
        kv_key_id: ?[]const u8,
    ) Error!?LoadedSnapshot {
        while (true) {
            const idx = self.store.findBestPrefixIndexWithQuery(prompt_ids, query, kv_key_id) orelse {
                self.store.recordMiss();
                return null;
            };
            const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
            if (self.loadEntry(gpa, idx)) |loaded| {
                const ms = @as(f64, @floatFromInt(@max(@as(i96, 0), std.Io.Clock.awake.now(self.io).nanoseconds - t0))) / 1e6;
                log.info("Glimmer L3 NVMe restored {d} tokens ({d:.1} MiB) in {d:.1} ms", .{
                    loaded.tokens.len,
                    @as(f64, @floatFromInt(self.store.entries.items[idx].file_bytes)) / (1024.0 * 1024.0),
                    ms,
                });
                return loaded;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.KeyLocked => return null,
                else => self.store.dropCorruptEntry(idx),
            }
        }
    }

    /// Evicts all checkpoints (including pinned ones) belonging to `namespace_hash` (`#199`).
    /// Never evicts `namespace_hash == 0`. Returns bytes reclaimed.
    pub fn evictNamespace(self: *DiskCache, namespace_hash: u64) u64 {
        return self.store.evictNamespace(namespace_hash);
    }

    /// Updates the `pinned` flag for all checkpoints in `namespace_hash`. Returns updated count.
    pub fn pinNamespace(self: *DiskCache, namespace_hash: u64, pinned: bool) u32 {
        return self.store.pinNamespace(namespace_hash, pinned);
    }

    fn loadEntry(self: *DiskCache, gpa: Allocator, idx: usize) Error!LoadedSnapshot {
        const e = self.store.entries.items[idx];
        const meta = decodeMeta(&e.model_meta);
        const tokens = try gpa.alloc(u32, e.tokens.len);
        errdefer gpa.free(tokens);

        const swa: []u8 = if (meta.swa_len > 0) try gpa.alloc(u8, @intCast(meta.swa_len)) else &.{};
        errdefer if (swa.len > 0) gpa.free(swa);
        const full: []u8 = if (meta.full_len > 0) try gpa.alloc(u8, @intCast(meta.full_len)) else &.{};
        errdefer if (full.len > 0) gpa.free(full);
        const sink: []u8 = if (meta.sink_len > 0) try gpa.alloc(u8, @intCast(meta.sink_len)) else &.{};
        errdefer if (sink.len > 0) gpa.free(sink);

        const dsts = [_][]u8{ swa, full, sink };
        try self.store.readVerifiedPayload(idx, tokens, &dsts);

        return .{
            .tokens = tokens,
            .vision_hash = e.vision_hash,
            .namespace_hash = e.namespace_hash,
            .pinned = e.pinned,
            .kv = .{
                .seq_len = @intCast(tokens.len),
                .kv_mode = self.kv_mode,
                .swa_ring_cap = self.swa_ring_cap,
                .full_per_layer_bytes = meta.full_per_layer,
                .swa_bytes = swa,
                .full_bytes = full,
                .sink_bytes = sink,
            },
        };
    }
};

test "Glimmer DiskCache round-trip save, reopen, prefix restore, and pin/evict (#161)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_glimmer_disk_cache";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const toks = [_]u32{ 10, 20, 30, 40 };
    var swa_buf = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var full_buf = [_]u8{ 9, 10, 11, 12, 13, 14, 15, 16 };
    var sink_buf = [_]u8{ 21, 22, 23, 24 };
    const snap: kv_pool.KvSnapshot = .{
        .seq_len = 4,
        .kv_mode = .sealkv_q4_1,
        .swa_ring_cap = 2048,
        .full_per_layer_bytes = 8,
        .swa_bytes = &swa_buf,
        .full_bytes = &full_buf,
        .sink_bytes = &sink_buf,
    };

    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{
            .max_bytes = 4 << 20,
            .kv_mode = .sealkv_q4_1,
            .max_ctx = 4096,
            .swa_ring_cap = 2048,
        });
        defer dc.deinit();
        try std.testing.expect(try dc.save(&toks, 0x55, false, &snap));
        try std.testing.expectEqual(@as(u32, 1), dc.stats().blocks);
    }

    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{
            .max_bytes = 4 << 20,
            .kv_mode = .sealkv_q4_1,
            .max_ctx = 4096,
            .swa_ring_cap = 2048,
        });
        defer dc.deinit();
        var loaded = (try dc.findBestPrefixAndLoad(gpa, &.{ 10, 20, 30, 40, 50 })).?;
        defer loaded.deinit(gpa);
        try std.testing.expectEqualSlices(u32, &toks, loaded.tokens);
        try std.testing.expectEqualSlices(u8, &swa_buf, loaded.kv.swa_bytes);
        try std.testing.expectEqualSlices(u8, &full_buf, loaded.kv.full_bytes);
        try std.testing.expectEqualSlices(u8, &sink_buf, loaded.kv.sink_bytes);
        try std.testing.expectEqual(@as(u64, 8), loaded.kv.full_per_layer_bytes);
        // Pin namespace 0x55 and verify explicit evictNamespace still reclaims it (#199).
        try std.testing.expectEqual(@as(u32, 1), dc.pinNamespace(0x55, true));
        try std.testing.expect(dc.evictNamespace(0x55) > 0);
        try std.testing.expectEqual(@as(u32, 0), dc.stats().blocks);
    }
}
