//! L3 NVMe KV & GDP checkpoint cold store adapter for NemoChonk-Nano-95B-A7B
//! (`#132`, centralized on `l3_cache.CheckpointStore` in `#161`).
//!
//! Persists NemoChonk session snapshots (`tokens`, `vision_hash`, `kv_mode`,
//! `max_ctx`, `namespace_hash`, `pinned`, `30.2 MiB` `GdpBlob` + `target_h`,
//! and compact `KvBlob` MQA K/V + DSA `int8` K + SealKV `Sink16`) under
//! `<kv_disk_dir>/nemochonk/` via zero-copy scatter-gather I/O on the shared
//! `l3_cache.CheckpointStore` engine.

const std = @import("std");
const log = std.log.scoped(.nemochonk_disk);
const l3_cache = @import("l3_cache");
const engine_mod = @import("engine.zig");
const dsa_mod = @import("dsa_indexer.zig");
const session_store_mod = @import("session_store.zig");

const Allocator = std.mem.Allocator;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const GdpBlob = session_store_mod.GdpBlob;
const KvBlob = session_store_mod.KvBlob;
const CheckpointStore = l3_cache.CheckpointStore;

/// Isolated subdirectory under `--kv-disk-dir` holding NemoChonk `.nckv` files.
pub const subdir_name = "nemochonk";
/// Default minimum token count required before auto-persisting a branch to NVMe.
pub const default_min_persist_tokens: usize = 512;
/// Fixed outer header byte size inherited from `l3_cache.CheckpointStore`.
pub const header_bytes: usize = l3_cache.checkpoint_store.header_bytes;

const flag_has_target_h: u32 = 1 << 1;

/// Errors returned by `DiskCache` operations.
pub const Error = l3_cache.Error;
/// Unified live telemetry snapshot for `/v1/cache/stats`.
pub const Stats = l3_cache.Stats;

/// Options passed to `DiskCache.open`.
pub const OpenOptions = struct {
    /// Maximum aggregate byte footprint allowed under `<dir>/nemochonk/`.
    max_bytes: u64 = 24 * (1 << 30),
    /// Active MQA KV cache storage mode (checkpoints with a different mode are incompatible).
    kv_mode: dsa_mod.KvMode,
    /// Active context ceiling (`token_len < max_ctx` required for prefix restore).
    max_ctx: u32 = 32_768,
    /// Whether native MTP KV cache & `target_h` are enabled in the active engine.
    has_mtp: bool = true,
    /// Optional daemon-scoped L3 `KeyRing` for streaming `Aegis256` encryption (`#160`).
    key_ring: ?*l3_cache.KeyRing = null,
};

/// Snapshot hydrated on demand from an `.nckv` file on NVMe.
pub const LoadedSnapshot = struct {
    tokens: []u32,
    vision_hash: u64,
    namespace_hash: u64,
    pinned: bool,
    shared_rules: bool = false,
    gdp: *GdpBlob,
    kv: *KvBlob,

    /// Releases the owned token slice and decrements refcounts on `gdp` and `kv`.
    pub fn deinit(self: *LoadedSnapshot, gpa: Allocator) void {
        gpa.free(self.tokens);
        self.gdp.release(gpa);
        self.kv.release(gpa);
        self.* = undefined;
    }
};

/// Parameters for `DiskCache.saveFromEngine` (used by `ServeAdapter` at turn end).
pub const LiveSaveSpec = struct {
    tokens: []const u32,
    vision_hash: u64 = 0,
    namespace_hash: u64 = 0,
    pinned: bool = false,
    target_h: [engine_mod.dim]f32 = @splat(0.0),
    has_target_h: bool = false,
    ckpt_tokens: []const u32 = &.{},
    ckpt_vision_hash: u64 = 0,
    ckpt_conv: ?[]const u8 = null,
    ckpt_ssm: ?[]const u8 = null,
    ckpt_target_h: [engine_mod.dim]f32 = @splat(0.0),
    ckpt_has_target_h: bool = false,
    min_tokens: usize = default_min_persist_tokens,
    /// Optional L3 `KeyRing` key ID (`#160`).
    kv_key_id: ?[]const u8 = null,
};

/// Computes a deterministic non-zero 64-bit content key for `(tokens, vision_hash)`.
pub const computeKeyHash = l3_cache.checkpoint_store.computeKeyHash;

fn computeSchemaFp(kv_mode: dsa_mod.KvMode, has_mtp: bool) u64 {
    // Bumped NCKVSCH3 -> NCKVSCH4 in #211 because Tekken v13+/v15 tool history no longer emits `[CALL_ID]`/`[TOOL_CONTENT]`.
    var h = std.hash.Wyhash.init(0x4e43_4b56_5343_4834);
    const meta = [_]u64{
        engine_mod.dim,
        engine_mod.num_mqa_blocks,
        engine_mod.num_gdp_blocks,
        dsa_mod.num_indexers,
        @backingInt(kv_mode),
        @intFromBool(has_mtp),
    };
    h.update(std.mem.sliceAsBytes(&meta));
    const v = h.final();
    return if (v == 0) 1 else v;
}

fn encodeModelMeta(conv_len: u64, ssm_len: u64, kv_payload_len: u64) [l3_cache.checkpoint_store.model_meta_bytes]u8 {
    var buf: [l3_cache.checkpoint_store.model_meta_bytes]u8 = @splat(0);
    std.mem.writeInt(u64, buf[0..8], conv_len, .little);
    std.mem.writeInt(u64, buf[8..16], ssm_len, .little);
    std.mem.writeInt(u64, buf[16..24], kv_payload_len, .little);
    return buf;
}

const DecodedMeta = struct {
    conv_len: u64,
    ssm_len: u64,
    kv_payload_len: u64,
};

fn decodeModelMeta(buf: *const [l3_cache.checkpoint_store.model_meta_bytes]u8) DecodedMeta {
    return .{
        .conv_len = std.mem.readInt(u64, buf[0..8], .little),
        .ssm_len = std.mem.readInt(u64, buf[8..16], .little),
        .kv_payload_len = std.mem.readInt(u64, buf[16..24], .little),
    };
}

/// Persistent L3 NVMe checkpoint cold store for NemoChonk (`<kv_disk_dir>/nemochonk/`).
pub const DiskCache = struct {
    gpa: Allocator,
    io: std.Io,
    store: *CheckpointStore,
    kv_mode: dsa_mod.KvMode,
    has_mtp: bool,

    /// Opens (or creates) `<base_dir>/nemochonk/`, delegating scan/LRU/I/O to `l3_cache.CheckpointStore`.
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        base_dir: []const u8,
        opts: OpenOptions,
    ) Error!*DiskCache {
        const store = try CheckpointStore.open(gpa, io, base_dir, .{
            .subdir = subdir_name,
            .ext = ".nckv",
            .schema_fp = computeSchemaFp(opts.kv_mode, opts.has_mtp),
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
            .has_mtp = opts.has_mtp,
        };
        return self;
    }

    /// Releases all in-memory index entries and closes the underlying `CheckpointStore`.
    pub fn deinit(self: *DiskCache) void {
        self.store.deinit();
        const gpa = self.gpa;
        self.* = undefined;
        gpa.destroy(self);
    }

    /// Returns a snapshot of live L3 disk cache statistics.
    pub fn stats(self: *const DiskCache) Stats {
        return self.store.stats();
    }

    /// Returns `true` if an exact `(tokens, vision_hash)` checkpoint is already indexed on disk.
    pub fn contains(self: *const DiskCache, tokens: []const u32, vision_hash: u64) bool {
        return self.store.contains(tokens, vision_hash);
    }

    /// Returns `true` if an exact `(tokens, vision_hash)` checkpoint is indexed under `kv_key_id` (`#160`).
    pub fn containsForKey(self: *const DiskCache, tokens: []const u32, vision_hash: u64, kv_key_id: ?[]const u8) bool {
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

    /// Atomically persists a NemoChonk `(GdpBlob, KvBlob)` snapshot to `<dir>/nemochonk/<hash>.nckv`.
    /// Supports sub-prefix writes (`kv.token_len >= tokens.len`) with zero extra blob copies.
    pub fn save(
        self: *DiskCache,
        tokens: []const u32,
        vision_hash: u64,
        namespace_hash: u64,
        pinned: bool,
        gdp: *const GdpBlob,
        kv: *const KvBlob,
    ) Error!bool {
        return self.saveForKey(tokens, vision_hash, namespace_hash, pinned, null, gdp, kv);
    }

    /// Atomically persists a NemoChonk `(GdpBlob, KvBlob)` snapshot under `kv_key_id` (`#160`).
    pub fn saveForKey(
        self: *DiskCache,
        tokens: []const u32,
        vision_hash: u64,
        namespace_hash: u64,
        pinned: bool,
        kv_key_id: ?[]const u8,
        gdp: *const GdpBlob,
        kv: *const KvBlob,
    ) Error!bool {
        return self.saveForKeyWithFlags(tokens, vision_hash, namespace_hash, pinned, 0, kv_key_id, gdp, kv);
    }

    /// Atomically persists a NemoChonk `(GdpBlob, KvBlob)` snapshot under `kv_key_id`
    /// with optional caller flag bits (e.g. `l3_cache.checkpoint_store.flag_shared_prefix`, `#196`).
    pub fn saveForKeyWithFlags(
        self: *DiskCache,
        tokens: []const u32,
        vision_hash: u64,
        namespace_hash: u64,
        pinned: bool,
        extra_user_flags: u32,
        kv_key_id: ?[]const u8,
        gdp: *const GdpBlob,
        kv: *const KvBlob,
    ) Error!bool {
        if (tokens.len == 0 or tokens.len > l3_cache.checkpoint_store.max_supported_tokens) return false;
        if (kv.kv_mode != self.kv_mode) return error.Incompatible;
        if (@as(usize, kv.token_len) < tokens.len) return error.Incompatible;
        if (gdp.conv.len == 0 or gdp.conv.len > session_store_mod.gdp_conv_bytes) return error.Incompatible;
        if (gdp.ssm.len == 0 or gdp.ssm.len > session_store_mod.gdp_ssm_bytes) return error.Incompatible;

        const tok_len: usize = tokens.len;
        const kv_payload_len: u64 = KvBlob.payloadBytes(@intCast(tok_len), self.kv_mode);

        // Scatter-gather slice list: target_h, conv, ssm, plus per-layer KV slices (<= 48 slices total).
        var slices: [3 + engine_mod.num_mqa_blocks * 2 + 2 + dsa_mod.num_indexers * 2 + 2][]const u8 = undefined;
        var n: usize = 0;
        slices[n] = std.mem.sliceAsBytes(&gdp.target_h);
        n += 1;
        slices[n] = gdp.conv;
        n += 1;
        slices[n] = gdp.ssm;
        n += 1;

        if (kv.token_len == tok_len) {
            slices[n] = kv.mqa_k;
            n += 1;
            slices[n] = kv.mqa_v;
            n += 1;
            slices[n] = kv.mtp_k;
            n += 1;
            slices[n] = kv.mtp_v;
            n += 1;
            slices[n] = kv.dsa_k_q8;
            n += 1;
            slices[n] = kv.dsa_k_sc;
            n += 1;
            slices[n] = kv.sink_k;
            n += 1;
            slices[n] = kv.sink_v;
            n += 1;
        } else {
            const row_b = dsa_mod.kvRowBytes(kv.kv_mode);
            const src_layer_kv = @as(usize, kv.token_len) * row_b;
            const dst_layer_kv = tok_len * row_b;
            const src_layer_q8 = @as(usize, kv.token_len) * dsa_mod.head_dim;
            const dst_layer_q8 = tok_len * dsa_mod.head_dim;
            const src_layer_sc = @as(usize, kv.token_len) * 4;
            const dst_layer_sc = tok_len * 4;

            for (0..engine_mod.num_mqa_blocks) |l| {
                slices[n] = kv.mqa_k[l * src_layer_kv .. l * src_layer_kv + dst_layer_kv];
                n += 1;
            }
            for (0..engine_mod.num_mqa_blocks) |l| {
                slices[n] = kv.mqa_v[l * src_layer_kv .. l * src_layer_kv + dst_layer_kv];
                n += 1;
            }
            slices[n] = kv.mtp_k[0..dst_layer_kv];
            n += 1;
            slices[n] = kv.mtp_v[0..dst_layer_kv];
            n += 1;
            for (0..dsa_mod.num_indexers) |l| {
                slices[n] = kv.dsa_k_q8[l * src_layer_q8 .. l * src_layer_q8 + dst_layer_q8];
                n += 1;
            }
            for (0..dsa_mod.num_indexers) |l| {
                slices[n] = kv.dsa_k_sc[l * src_layer_sc .. l * src_layer_sc + dst_layer_sc];
                n += 1;
            }
            slices[n] = kv.sink_k;
            n += 1;
            slices[n] = kv.sink_v;
            n += 1;
        }

        return self.store.save(.{
            .tokens = tokens,
            .vision_hash = vision_hash,
            .namespace_hash = namespace_hash,
            .pinned = pinned,
            .user_flags = (if (gdp.has_target_h) flag_has_target_h else 0) | extra_user_flags,
            .model_meta = encodeModelMeta(gdp.conv.len, gdp.ssm.len, kv_payload_len),
            .kv_key_id = kv_key_id,
        }, slices[0..n]);
    }

    /// Captures and persists the live branch (and shorter `prompt_ckpt` sharing the
    /// same single GPU KV capture) to NVMe when `>= min_tokens` and not yet cached.
    pub fn saveFromEngine(self: *DiskCache, eng: *const NemoChonkEngine, spec: LiveSaveSpec) void {
        var key_res = self.store.resolveKey(spec.kv_key_id);
        defer key_res.wipe();
        if (key_res == .skip_missing_key or key_res == .skip_require_key) return;

        const want_live = spec.tokens.len >= spec.min_tokens and
            !self.containsForKey(spec.tokens, spec.vision_hash, spec.kv_key_id);
        const want_ckpt = spec.ckpt_tokens.len >= spec.min_tokens and
            spec.ckpt_tokens.len < spec.tokens.len and
            spec.ckpt_vision_hash == spec.vision_hash and
            spec.ckpt_conv != null and
            spec.ckpt_ssm != null and
            !self.containsForKey(spec.ckpt_tokens, spec.ckpt_vision_hash, spec.kv_key_id);
        if (!want_live and !want_ckpt) return;

        const kv_blob = KvBlob.captureFromEngine(self.gpa, eng, @intCast(spec.tokens.len)) catch |err| {
            log.warn("L3 save KvBlob capture failed ({d} tok): {t}", .{ spec.tokens.len, err });
            return;
        };
        defer kv_blob.release(self.gpa);

        if (want_live) {
            if (GdpBlob.captureFromEngine(self.gpa, eng, spec.target_h, spec.has_target_h)) |live_gdp| {
                defer live_gdp.release(self.gpa);
                _ = self.saveForKey(spec.tokens, spec.vision_hash, spec.namespace_hash, spec.pinned, spec.kv_key_id, live_gdp, kv_blob) catch |err| {
                    log.warn("L3 save live checkpoint failed ({d} tok): {t}", .{ spec.tokens.len, err });
                };
            } else |err| {
                log.warn("L3 save GdpBlob capture failed: {t}", .{err});
            }
        }

        if (want_ckpt) {
            const ckpt_gdp: GdpBlob = .{
                .ref_count = 1,
                .conv = @constCast(spec.ckpt_conv.?),
                .ssm = @constCast(spec.ckpt_ssm.?),
                .target_h = spec.ckpt_target_h,
                .has_target_h = spec.ckpt_has_target_h,
            };
            _ = self.saveForKey(spec.ckpt_tokens, spec.ckpt_vision_hash, spec.namespace_hash, spec.pinned, spec.kv_key_id, &ckpt_gdp, kv_blob) catch |err| {
                log.warn("L3 save prompt checkpoint failed ({d} tok): {t}", .{ spec.ckpt_tokens.len, err });
            };
        }
    }

    /// Convenience bridge for `ServeAdapter`: persists the live branch and shorter
    /// `prompt_ckpt` to NVMe when non-ephemeral, disk-cache-enabled, and `>= default_min_persist_tokens`.
    pub fn saveLiveAdapter(self: *DiskCache, adapter: anytype) void {
        if (adapter.live_ephemeral or adapter.live_no_disk_cache) return;
        self.saveFromEngine(&adapter.eng, .{
            .tokens = adapter.cached_tokens.items,
            .vision_hash = adapter.cached_vision_hash,
            .namespace_hash = adapter.live_namespace_hash,
            .pinned = adapter.live_pinned,
            .target_h = adapter.last_target_h,
            .has_target_h = adapter.has_last_target_h,
            .ckpt_tokens = if (adapter.has_prompt_ckpt) adapter.prompt_ckpt_tokens.items else &.{},
            .ckpt_vision_hash = adapter.ckpt_vision_hash,
            .ckpt_conv = adapter.prompt_ckpt_conv,
            .ckpt_ssm = adapter.prompt_ckpt_ssm,
            .ckpt_target_h = adapter.prompt_ckpt_target_h,
            .ckpt_has_target_h = adapter.prompt_ckpt_has_target_h,
            .kv_key_id = adapter.liveKvKeyId(),
        });
    }

    /// Loads the longest matching L3 NVMe checkpoint and promotes it into `store`.
    pub fn promoteIntoStore(
        self: *DiskCache,
        store: *session_store_mod.SessionStore,
        prompt_ids: []const u32,
        req_vis_hash: u64,
        image_token_id: u32,
    ) Allocator.Error!?u64 {
        return self.promoteIntoStoreForKey(store, prompt_ids, req_vis_hash, image_token_id, null);
    }

    /// Loads the longest matching L3 NVMe checkpoint for `kv_key_id` and promotes it into `store` (`#160`).
    pub fn promoteIntoStoreForKey(
        self: *DiskCache,
        store: *session_store_mod.SessionStore,
        prompt_ids: []const u32,
        req_vis_hash: u64,
        image_token_id: u32,
        kv_key_id: ?[]const u8,
    ) Allocator.Error!?u64 {
        return self.promoteIntoStoreWithQuery(store, prompt_ids, l3_cache.VisionPrefixQuery.legacy(req_vis_hash, image_token_id), kv_key_id);
    }

    /// Loads the longest matching L3 NVMe checkpoint matching prefix-local vision `query` (`#193`)
    /// and promotes it into `store`.
    pub fn promoteIntoStoreWithQuery(
        self: *DiskCache,
        store: *session_store_mod.SessionStore,
        prompt_ids: []const u32,
        query: l3_cache.VisionPrefixQuery,
        kv_key_id: ?[]const u8,
    ) Allocator.Error!?u64 {
        var snap = (self.findBestPrefixAndLoadWithQuery(store.gpa, prompt_ids, query, kv_key_id) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        }) orelse return null;
        defer snap.deinit(store.gpa);
        if (snap.gdp.conv.len != session_store_mod.gdp_conv_bytes or snap.gdp.ssm.len != session_store_mod.gdp_ssm_bytes) {
            return null;
        }
        const id = if (snap.shared_rules)
            try store.putSharedRules(snap.tokens, snap.vision_hash, snap.gdp, snap.kv)
        else
            try store.putAutoBranch(snap.tokens, snap.vision_hash, snap.gdp, snap.kv, snap.namespace_hash, snap.pinned);
        return if (id != 0) id else null;
    }

    /// Finds the index of the longest strict prefix in the in-memory index matching `(prompt_ids, vision_hash)`.
    pub fn findBestPrefixIndex(
        self: *const DiskCache,
        prompt_ids: []const u32,
        vision_hash: u64,
        image_token_id: u32,
    ) ?usize {
        return self.store.findBestPrefixIndex(prompt_ids, vision_hash, image_token_id);
    }

    /// Finds the index of the longest strict prefix matching `(prompt_ids, vision_hash)` under `kv_key_id` (`#160`).
    pub fn findBestPrefixIndexForKey(
        self: *const DiskCache,
        prompt_ids: []const u32,
        vision_hash: u64,
        image_token_id: u32,
        kv_key_id: ?[]const u8,
    ) ?usize {
        return self.store.findBestPrefixIndexForKey(prompt_ids, vision_hash, image_token_id, kv_key_id);
    }

    /// Finds the index of the longest strict prefix matching prefix-local vision `query` (`#193`).
    pub fn findBestPrefixIndexWithQuery(
        self: *const DiskCache,
        prompt_ids: []const u32,
        query: l3_cache.VisionPrefixQuery,
        kv_key_id: ?[]const u8,
    ) ?usize {
        return self.store.findBestPrefixIndexWithQuery(prompt_ids, query, kv_key_id);
    }

    /// Finds the longest matching persisted prefix for `(prompt_ids, vision_hash)`.
    pub fn findBestPrefixAndLoad(
        self: *DiskCache,
        gpa: Allocator,
        prompt_ids: []const u32,
        vision_hash: u64,
        image_token_id: u32,
    ) Error!?LoadedSnapshot {
        return self.findBestPrefixAndLoadForKey(gpa, prompt_ids, vision_hash, image_token_id, null);
    }

    /// Finds the longest matching persisted prefix under `kv_key_id`, loads and verifies
    /// its `.nckv` blob from NVMe on demand, and returns `LoadedSnapshot` (`#160`).
    pub fn findBestPrefixAndLoadForKey(
        self: *DiskCache,
        gpa: Allocator,
        prompt_ids: []const u32,
        vision_hash: u64,
        image_token_id: u32,
        kv_key_id: ?[]const u8,
    ) Error!?LoadedSnapshot {
        return self.findBestPrefixAndLoadWithQuery(gpa, prompt_ids, l3_cache.VisionPrefixQuery.legacy(vision_hash, image_token_id), kv_key_id);
    }

    /// Finds the longest matching persisted prefix matching prefix-local vision `query` (`#193`),
    /// loads and verifies its `.nckv` blob from NVMe on demand, and returns `LoadedSnapshot`.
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
            if (self.loadEntry(gpa, idx)) |snap| {
                const ms = @as(f64, @floatFromInt(@max(@as(i96, 0), std.Io.Clock.awake.now(self.io).nanoseconds - t0))) / 1e6;
                log.info("L3 NVMe restored {d} tokens ({d:.1} MiB) in {d:.1} ms", .{
                    snap.tokens.len,
                    @as(f64, @floatFromInt(self.store.entries.items[idx].file_bytes)) / (1024.0 * 1024.0),
                    ms,
                });
                return snap;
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
        const meta = decodeModelMeta(&e.model_meta);
        const tok_len_u32: u32 = @intCast(e.tokens.len);
        if (meta.conv_len == 0 or meta.conv_len > session_store_mod.gdp_conv_bytes) return error.CorruptOrMissing;
        if (meta.ssm_len == 0 or meta.ssm_len > session_store_mod.gdp_ssm_bytes) return error.CorruptOrMissing;
        if (meta.kv_payload_len != KvBlob.payloadBytes(tok_len_u32, self.kv_mode)) return error.CorruptOrMissing;

        const tokens = try gpa.alloc(u32, e.tokens.len);
        errdefer gpa.free(tokens);
        const conv = try gpa.alloc(u8, @intCast(meta.conv_len));
        errdefer gpa.free(conv);
        const ssm = try gpa.alloc(u8, @intCast(meta.ssm_len));
        errdefer gpa.free(ssm);

        const gdp = try gpa.create(GdpBlob);
        errdefer gpa.destroy(gdp);
        gdp.* = .{
            .ref_count = 1,
            .conv = conv,
            .ssm = ssm,
            .target_h = undefined,
            .has_target_h = (e.user_flags & flag_has_target_h) != 0,
        };
        const kv = try KvBlob.allocEmpty(gpa, tok_len_u32, self.kv_mode);
        errdefer kv.release(gpa);

        const dsts = [_][]u8{
            std.mem.sliceAsBytes(&gdp.target_h),
            gdp.conv,
            gdp.ssm,
            kv.mqa_k,
            kv.mqa_v,
            kv.mtp_k,
            kv.mtp_v,
            kv.dsa_k_q8,
            kv.dsa_k_sc,
            kv.sink_k,
            kv.sink_v,
        };
        try self.store.readVerifiedPayload(idx, tokens, &dsts);

        return .{
            .tokens = tokens,
            .vision_hash = e.vision_hash,
            .namespace_hash = e.namespace_hash,
            .pinned = e.pinned,
            .shared_rules = (e.user_flags & l3_cache.checkpoint_store.flag_shared_prefix) != 0,
            .gdp = gdp,
            .kv = kv,
        };
    }
};

// =============================================================================
// CPU Unit Tests (0 GPU dependencies, OOM-checked via std.testing.allocator)
// =============================================================================

fn makeTestBlobs(gpa: Allocator, token_len: u32, mode: dsa_mod.KvMode, seed: u8) !struct { gdp: *GdpBlob, kv: *KvBlob } {
    var conv: [64]u8 = undefined;
    var ssm: [128]u8 = undefined;
    for (&conv, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i * 3 + 1));
    for (&ssm, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i * 7 + 5));
    var target_h: [engine_mod.dim]f32 = undefined;
    for (&target_h, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 97) + seed)) * 0.125;

    const gdp = try GdpBlob.createFromSlices(gpa, &conv, &ssm, target_h, true);
    errdefer gdp.release(gpa);

    const kv = try KvBlob.allocEmpty(gpa, token_len, mode);
    errdefer kv.release(gpa);
    for (kv.mqa_k, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i));
    for (kv.mqa_v, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i +% 17));
    for (kv.mtp_k, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i +% 31));
    for (kv.mtp_v, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i +% 47));
    for (kv.dsa_k_q8, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i +% 61));
    for (kv.dsa_k_sc, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i +% 73));
    for (kv.sink_k, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i +% 89));
    for (kv.sink_v, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i +% 103));
    return .{ .gdp = gdp, .kv = kv };
}

test "DiskCache round-trip write, reopen, longest-prefix match, dedup, and sub-prefix save (#132, #161)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_nc_disk_cache_roundtrip";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const short_toks = [_]u32{ 1, 36, 100, 37, 3, 200 };
    const long_toks = [_]u32{ 1, 36, 100, 37, 3, 200, 301, 302, 303 };

    const blobs = try makeTestBlobs(gpa, long_toks.len, .sealkv_q4_1, 0x2A);
    defer blobs.gdp.release(gpa);
    defer blobs.kv.release(gpa);

    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 32 << 20, .kv_mode = .sealkv_q4_1, .max_ctx = 4096, .has_mtp = true });
        defer dc.deinit();

        try std.testing.expect(try dc.save(&long_toks, 0, 0x11, false, blobs.gdp, blobs.kv));
        try std.testing.expect(!try dc.save(&long_toks, 0, 0x11, false, blobs.gdp, blobs.kv));
        try std.testing.expect(try dc.save(&short_toks, 0, 0x11, false, blobs.gdp, blobs.kv));

        const st = dc.stats();
        try std.testing.expect(st.enabled);
        try std.testing.expectEqual(@as(u32, 2), st.blocks);
        try std.testing.expectEqual(@as(u64, 2), st.writes);
        try std.testing.expect(st.used_bytes > 0);
    }

    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 32 << 20, .kv_mode = .sealkv_q4_1, .max_ctx = 4096, .has_mtp = true });
        defer dc.deinit();
        try std.testing.expectEqual(@as(u32, 2), dc.stats().blocks);

        const probe_long = [_]u32{ 1, 36, 100, 37, 3, 200, 301, 302, 303, 999 };
        var snap = (try dc.findBestPrefixAndLoad(gpa, &probe_long, 0, 10)).?;
        defer snap.deinit(gpa);
        try std.testing.expectEqualSlices(u32, &long_toks, snap.tokens);
        try std.testing.expect(snap.gdp.has_target_h);
        try std.testing.expectEqualSlices(f32, &blobs.gdp.target_h, &snap.gdp.target_h);
        try std.testing.expectEqualSlices(u8, blobs.gdp.conv, snap.gdp.conv);
        try std.testing.expectEqualSlices(u8, blobs.gdp.ssm, snap.gdp.ssm);
        try std.testing.expectEqualSlices(u8, blobs.kv.mqa_k, snap.kv.mqa_k);
        try std.testing.expectEqualSlices(u8, blobs.kv.mqa_v, snap.kv.mqa_v);
        try std.testing.expectEqualSlices(u8, blobs.kv.mtp_k, snap.kv.mtp_k);
        try std.testing.expectEqualSlices(u8, blobs.kv.mtp_v, snap.kv.mtp_v);
        try std.testing.expectEqualSlices(u8, blobs.kv.dsa_k_q8, snap.kv.dsa_k_q8);
        try std.testing.expectEqualSlices(u8, blobs.kv.dsa_k_sc, snap.kv.dsa_k_sc);
        try std.testing.expectEqualSlices(u8, blobs.kv.sink_k, snap.kv.sink_k);
        try std.testing.expectEqualSlices(u8, blobs.kv.sink_v, snap.kv.sink_v);

        const probe_div = [_]u32{ 1, 36, 100, 37, 3, 200, 777 };
        var snap_s = (try dc.findBestPrefixAndLoad(gpa, &probe_div, 0, 10)).?;
        defer snap_s.deinit(gpa);
        try std.testing.expectEqualSlices(u32, &short_toks, snap_s.tokens);
        try std.testing.expectEqual(@as(u32, 6), snap_s.kv.token_len);
        const row_b = dsa_mod.kvRowBytes(.sealkv_q4_1);
        try std.testing.expectEqualSlices(u8, blobs.kv.mqa_k[0 .. 6 * row_b], snap_s.kv.mqa_k[0 .. 6 * row_b]);

        try std.testing.expect((try dc.findBestPrefixAndLoad(gpa, &short_toks, 0, 10)) == null);
        try std.testing.expect((try dc.findBestPrefixAndLoad(gpa, &probe_long, 0xCAFE, 10)) == null);
        try std.testing.expectEqual(@as(u64, 2), dc.stats().hits);
        try std.testing.expectEqual(@as(u64, 2), dc.stats().misses);
    }
}

test "DiskCache rejects corrupt checksums, kv_mode/has_mtp mismatches, and prunes stale .tmp (#132, #161)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_nc_disk_cache_guards";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const short_toks = [_]u32{ 1, 2, 3, 4 };
    const long_toks = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const b_short = try makeTestBlobs(gpa, short_toks.len, .f16, 0x11);
    defer b_short.gdp.release(gpa);
    defer b_short.kv.release(gpa);
    const b_long = try makeTestBlobs(gpa, long_toks.len, .f16, 0x22);
    defer b_long.gdp.release(gpa);
    defer b_long.kv.release(gpa);

    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 16 << 20, .kv_mode = .f16, .has_mtp = true });
        defer dc.deinit();
        try std.testing.expect(try dc.save(&short_toks, 0, 0xAA, false, b_short.gdp, b_short.kv));
        try std.testing.expect(try dc.save(&long_toks, 0, 0xAA, false, b_long.gdp, b_long.kv));

        const stale = try dc.store.dir.createFile(io, "deadbeef00000001.tmp", .{ .truncate = true });
        stale.close(io);
        const junk = try dc.store.dir.createFile(io, "bad0000000000001.nckv", .{ .truncate = true });
        try junk.writePositionalAll(io, "NOT_NCKV_DATA", 0);
        junk.close(io);

        var name_buf: [32]u8 = undefined;
        const long_name = l3_cache.formatHexName(&name_buf, computeKeyHash(&long_toks, 0), ".nckv");
        const lf = try dc.store.dir.openFile(io, long_name, .{ .mode = .read_write });
        var flipped = [_]u8{0xFF};
        try lf.writePositionalAll(io, &flipped, header_bytes + long_toks.len * 4 + 32);
        lf.close(io);
    }

    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 16 << 20, .kv_mode = .f16, .has_mtp = true });
        defer dc.deinit();
        try std.testing.expectEqual(@as(u32, 2), dc.stats().blocks);

        const probe = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
        var snap = (try dc.findBestPrefixAndLoad(gpa, &probe, 0, 10)).?;
        defer snap.deinit(gpa);
        try std.testing.expectEqualSlices(u32, &short_toks, snap.tokens);
        try std.testing.expectEqual(@as(u32, 1), dc.stats().blocks);
    }

    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 16 << 20, .kv_mode = .q8_0, .has_mtp = true });
        defer dc.deinit();
        try std.testing.expectEqual(@as(u32, 0), dc.stats().blocks);
    }

    const b_q8 = try makeTestBlobs(gpa, short_toks.len, .q8_0, 0x33);
    defer b_q8.gdp.release(gpa);
    defer b_q8.kv.release(gpa);
    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 16 << 20, .kv_mode = .q8_0, .has_mtp = true });
        defer dc.deinit();
        try std.testing.expect(try dc.save(&short_toks, 0, 0, false, b_q8.gdp, b_q8.kv));
    }
    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 16 << 20, .kv_mode = .q8_0, .has_mtp = false });
        defer dc.deinit();
        try std.testing.expectEqual(@as(u32, 0), dc.stats().blocks);
    }
}

test "DiskCache LRU eviction, pinned protection across reopen, namespace evict/pin, and OOM safety (#132, #161)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_nc_disk_cache_lru";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const t1 = [_]u32{ 1, 10, 100, 1000 };
    const t2 = [_]u32{ 1, 20, 200, 2000 };
    const t3 = [_]u32{ 1, 30, 300, 3000 };
    const blobs = try makeTestBlobs(gpa, 4, .q8_0, 0x55);
    defer blobs.gdp.release(gpa);
    defer blobs.kv.release(gpa);

    const one_entry_bytes: u64 = header_bytes + 4 * 4 + engine_mod.dim * 4 + 64 + 128 + KvBlob.payloadBytes(4, .q8_0);
    const cap_bytes: u64 = one_entry_bytes * 2 + one_entry_bytes / 2;

    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = cap_bytes, .kv_mode = .q8_0, .has_mtp = true });
        defer dc.deinit();

        try std.testing.expect(try dc.save(&t1, 0, 0xAAA, false, blobs.gdp, blobs.kv));
        try std.testing.expect(try dc.save(&t2, 0, 0xBBB, false, blobs.gdp, blobs.kv));
        try std.testing.expectEqual(@as(u32, 2), dc.stats().blocks);

        try std.testing.expectEqual(@as(u32, 1), dc.pinNamespace(0xAAA, true));
        try std.testing.expect(try dc.save(&t3, 0, 0xCCC, false, blobs.gdp, blobs.kv));
        try std.testing.expectEqual(@as(u32, 2), dc.stats().blocks);
        try std.testing.expectEqual(@as(u64, 1), dc.stats().evictions);
        try std.testing.expect(dc.contains(&t1, 0));
        try std.testing.expect(!dc.contains(&t2, 0));
        try std.testing.expect(dc.contains(&t3, 0));
    }

    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = cap_bytes, .kv_mode = .q8_0, .has_mtp = true });
        defer dc.deinit();
        try std.testing.expectEqual(@as(u32, 2), dc.stats().blocks);

        // Automatic LRU across reopen still respects pinned 0xAAA (evicts unpinned 0xCCC instead).
        try std.testing.expect(try dc.save(&t2, 0, 0xBBB, false, blobs.gdp, blobs.kv));
        try std.testing.expect(dc.contains(&t1, 0));
        try std.testing.expect(dc.contains(&t2, 0));
        try std.testing.expect(!dc.contains(&t3, 0));

        // Explicit evictNamespace(0) is a no-op; explicit evictNamespace(0xAAA) reclaims EVEN pinned 0xAAA (#199)!
        try std.testing.expectEqual(@as(u64, 0), dc.evictNamespace(0));
        const freed = dc.evictNamespace(0xAAA);
        try std.testing.expectEqual(one_entry_bytes, freed);
        try std.testing.expect(!dc.contains(&t1, 0));
        try std.testing.expect(dc.contains(&t2, 0));
    }

    const oom_dir = "zig-out/test_nc_disk_cache_oom";
    defer std.Io.Dir.cwd().deleteTree(io, oom_dir) catch {};
    const oom_test = struct {
        fn run(alloc: Allocator) !void {
            std.Io.Dir.cwd().deleteTree(io, oom_dir) catch {};
            var dc = try DiskCache.open(alloc, io, oom_dir, .{ .max_bytes = 8 << 20, .kv_mode = .q8_0, .has_mtp = true });
            defer dc.deinit();
            const tb = try makeTestBlobs(alloc, 2, .q8_0, 0x07);
            defer tb.gdp.release(alloc);
            defer tb.kv.release(alloc);
            _ = try dc.save(&.{ 1, 2 }, 0, 0x42, false, tb.gdp, tb.kv);
            if (try dc.findBestPrefixAndLoad(alloc, &.{ 1, 2, 3 }, 0, 10)) |loaded| {
                var snap = loaded;
                snap.deinit(alloc);
            }
        }
    }.run;
    try std.testing.checkAllAllocationFailures(gpa, oom_test, .{});
}
