//! L3 Disk Cold Store (`#68`) — Content-Addressed Merkle CoW KV + Snapshot cache.
//!
//! Persists immutable `1,024`-token (`16` x `64`-token page) KV + `idx_k` blocks
//! and optional `RecurrentSnapshot` checkpoints (`~62.5 MiB`) to NVMe under
//! `--kv-disk-dir` with a strict `--kv-disk-max-gib` size cap:
//! - **Zero duplication across clients & forks**: each block is addressed by its
//!   cumulative Merkle prefix hash (`Wyhash(parent_hash, schema_fp, cache_tokens)`),
//!   so multiple sessions/subagents sharing a prefix store those blocks ONCE.
//! - **Zero stall at runtime**: a dedicated background I/O thread flushes new
//!   blocks/snapshots atomically (`.tmp` + `rename`) and enforces cost-aware LRU
//!   eviction.
//! - **Instant restart**: `open()` scans only 64-byte file headers (`< 10 ms`)
//!   and lazily loads matched chains from NVMe on L2 RAM miss (`~1 s` for 440k
//!   tokens of SealKV `q4_1` instead of ~4 min of prefill).
//! - **Schema & integrity safety**: every file checks a 64-bit `schema_fp`
//!   (model GGUF SHA-256 + KV format + `act_bits` + sizes) and a full `Wyhash`
//!   payload checksum; any mismatch or corruption cleanly falls back to prefill.

const std = @import("std");
const log = std.log.scoped(.disk);
const l3_cache = @import("l3_cache");
const page_cache = @import("page_cache.zig");

const Allocator = std.mem.Allocator;

/// Number of 64-token physical pages packed into one L3 Merkle block (`1,024` tokens).
pub const segment_pages: u32 = 16;
/// Number of tokens per L3 Merkle block (`16 * 64 = 1,024`, aligned to `prefill_rows`).
pub const segment_tokens: u32 = segment_pages * page_cache.page_size;

const block_magic: [8]u8 = "NKVB0001".*;
const snap_magic: [8]u8 = "NKVS0001".*;
const enc_block_magic: [8]u8 = "NKVE0001".*;
const enc_snap_magic: [8]u8 = "NKSE0001".*;
const header_bytes: usize = 64;
const enc_header_bytes: usize = 128;
const max_pending_jobs: usize = 16;
const keyed_merkle_domain: u64 = 0x4e4b_5645_3031_5354;

/// Errors returned by `DiskCache`.
pub const Error = error{
    OutOfMemory,
    CorruptOrMissing,
    IoFailed,
};

/// Live telemetry snapshot for `DiskCache` (`/v1/cache/stats` & `/health`, unified in `l3_cache`, `#161`).
pub const Stats = l3_cache.Stats;

/// Longest persisted prefix match returned by `DiskCache.matchLongest`.
pub const DiskMatch = struct {
    /// Number of complete `1,024`-token segments matched with a valid snapshot at the tail.
    matched_segments: usize = 0,
    /// Number of `64`-token pages (`matched_segments * 16`).
    matched_pages: usize = 0,
    /// Number of tokens (`matched_segments * 1,024`).
    matched_tokens: usize = 0,
    /// Merkle hash of the tail segment whose `.nsnp` snapshot should be loaded.
    tail_hash: u64 = 0,
};

/// Computes a 64-bit schema fingerprint binding L3 cache files to the exact model
/// GGUF header, KV quantization format, activation precision, and state layout.
pub fn computeSchemaFingerprint(
    model_sha_hex: []const u8,
    kv_format_tag: u8,
    act_bits: u8,
    kv_page_bytes: usize,
    idx_page_bytes: usize,
    snap_bytes: usize,
) u64 {
    var h = std.hash.Wyhash.init(0x6e6b_7663_3030_3031);
    h.update(model_sha_hex);
    const meta = [_]u64{
        kv_format_tag,
        act_bits,
        page_cache.page_size,
        segment_pages,
        kv_page_bytes,
        idx_page_bytes,
        snap_bytes,
    };
    h.update(std.mem.sliceAsBytes(&meta));
    const v = h.final();
    return if (v == 0) 1 else v;
}

/// Computes the next cumulative Merkle hash for a `1,024`-token segment.
/// Pass `parent_hash = 0` for segment 0 (tokens `0 .. 1023`).
pub fn stepHash(parent_hash: u64, schema_fp: u64, tokens: []const u32) u64 {
    std.debug.assert(tokens.len == segment_tokens);
    var h = std.hash.Wyhash.init(schema_fp ^ parent_hash);
    h.update(std.mem.asBytes(&parent_hash));
    h.update(std.mem.sliceAsBytes(tokens));
    const v = h.final();
    return if (v == 0) 1 else v;
}

/// Computes the next cryptographically keyed cumulative Merkle hash (`HMAC-SHA256`)
/// for an encrypted `1,024`-token segment (`#160`).
pub fn stepHashKeyed(parent_hash: u64, schema_fp: u64, key: *const [l3_cache.crypto.key_bytes]u8, tokens: []const u32) u64 {
    std.debug.assert(tokens.len == segment_tokens);
    return l3_cache.crypto.deriveKeyedHash(key, schema_fp ^ keyed_merkle_domain, &.{
        std.mem.asBytes(&parent_hash),
        std.mem.sliceAsBytes(tokens),
    });
}

/// Hashes a user-provided namespace string into a non-zero `u64` (`0` = default).
pub const hashNamespace = l3_cache.hashNamespace;

const FileHeader = struct {
    magic: [8]u8,
    schema_fp: u64,
    seg_hash: u64,
    parent_hash: u64,
    depth: u32,
    flags: u32,
    namespace_hash: u64,
    payload_bytes: u64,
    payload_checksum: u64,

    const flag_pinned: u32 = 1;

    fn encode(self: FileHeader) [header_bytes]u8 {
        var buf: [header_bytes]u8 = undefined;
        @memcpy(buf[0..8], &self.magic);
        std.mem.writeInt(u64, buf[8..16], self.schema_fp, .little);
        std.mem.writeInt(u64, buf[16..24], self.seg_hash, .little);
        std.mem.writeInt(u64, buf[24..32], self.parent_hash, .little);
        std.mem.writeInt(u32, buf[32..36], self.depth, .little);
        std.mem.writeInt(u32, buf[36..40], self.flags, .little);
        std.mem.writeInt(u64, buf[40..48], self.namespace_hash, .little);
        std.mem.writeInt(u64, buf[48..56], self.payload_bytes, .little);
        std.mem.writeInt(u64, buf[56..64], self.payload_checksum, .little);
        return buf;
    }

    fn decode(buf: *const [header_bytes]u8) FileHeader {
        return .{
            .magic = buf[0..8].*,
            .schema_fp = std.mem.readInt(u64, buf[8..16], .little),
            .seg_hash = std.mem.readInt(u64, buf[16..24], .little),
            .parent_hash = std.mem.readInt(u64, buf[24..32], .little),
            .depth = std.mem.readInt(u32, buf[32..36], .little),
            .flags = std.mem.readInt(u32, buf[36..40], .little),
            .namespace_hash = std.mem.readInt(u64, buf[40..48], .little),
            .payload_bytes = std.mem.readInt(u64, buf[48..56], .little),
            .payload_checksum = std.mem.readInt(u64, buf[56..64], .little),
        };
    }
};

/// Unencrypted 128-byte outer header for encrypted `NKVE0001`/`NKSE0001` files (`#160`).
const EncFileHeader = struct {
    magic: [8]u8,
    schema_fp: u64,
    seg_hash: u64,
    parent_hash: u64,
    depth: u32,
    flags: u32,
    namespace_hash: u64,
    key_id_hash: u64,
    payload_bytes: u64,
    file_nonce: [l3_cache.crypto.nonce_bytes]u8,

    fn encode(self: EncFileHeader) [enc_header_bytes]u8 {
        var buf: [enc_header_bytes]u8 = @splat(0);
        @memcpy(buf[0..8], &self.magic);
        std.mem.writeInt(u64, buf[8..16], self.schema_fp, .little);
        std.mem.writeInt(u64, buf[16..24], self.seg_hash, .little);
        std.mem.writeInt(u64, buf[24..32], self.parent_hash, .little);
        std.mem.writeInt(u32, buf[32..36], self.depth, .little);
        std.mem.writeInt(u32, buf[36..40], self.flags, .little);
        std.mem.writeInt(u64, buf[40..48], self.namespace_hash, .little);
        std.mem.writeInt(u64, buf[48..56], self.key_id_hash, .little);
        std.mem.writeInt(u64, buf[56..64], self.payload_bytes, .little);
        @memcpy(buf[64..96], &self.file_nonce);
        return buf;
    }

    fn decode(buf: *const [enc_header_bytes]u8) EncFileHeader {
        return .{
            .magic = buf[0..8].*,
            .schema_fp = std.mem.readInt(u64, buf[8..16], .little),
            .seg_hash = std.mem.readInt(u64, buf[16..24], .little),
            .parent_hash = std.mem.readInt(u64, buf[24..32], .little),
            .depth = std.mem.readInt(u32, buf[32..36], .little),
            .flags = std.mem.readInt(u32, buf[36..40], .little),
            .namespace_hash = std.mem.readInt(u64, buf[40..48], .little),
            .key_id_hash = std.mem.readInt(u64, buf[48..56], .little),
            .payload_bytes = std.mem.readInt(u64, buf[56..64], .little),
            .file_nonce = buf[64..96].*,
        };
    }

    fn encodeAad(self: EncFileHeader) [96]u8 {
        var copy = self;
        copy.flags &= ~FileHeader.flag_pinned;
        const full = copy.encode();
        return full[0..96].*;
    }

    fn expectedFileSize(self: EncFileHeader) ?u64 {
        const enc_len = l3_cache.crypto.encryptedPayloadSize(self.payload_bytes) orelse return null;
        return std.math.add(u64, enc_header_bytes, enc_len) catch null;
    }
};

const BlockMeta = struct {
    parent_hash: u64,
    depth: u32,
    block_bytes: u64 = 0,
    snap_bytes: u64 = 0,
    has_block: bool = false,
    has_snap: bool = false,
    last_access: u64 = 0,
    child_count: u32 = 0,
    pinned: bool = false,
    namespace_hash: u64 = 0,
    /// `0` for plaintext (`NKVB0001`/`NKVS0001`), non-zero `hashKeyId` for encrypted (`NKVE0001`/`NKSE0001`).
    key_id_hash: u64 = 0,
};

const WriteKind = enum {
    block,
    snap,
};

const WriteJob = struct {
    kind: WriteKind,
    seg_hash: u64,
    parent_hash: u64,
    depth: u32,
    pinned: bool,
    namespace_hash: u64,
    key_id_hash: u64 = 0,
    payload: []u8,
};

/// Content-addressed Merkle CoW L3 disk cache with an async background writer.
pub const DiskCache = struct {
    gpa: Allocator,
    io: std.Io,
    root_dir: std.Io.Dir,
    blocks_dir: std.Io.Dir,
    snaps_dir: std.Io.Dir,
    schema_fp: u64,
    max_bytes: u64,
    key_ring: ?*l3_cache.KeyRing = null,

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    flush_cond: std.Io.Condition = .init,
    stopping: bool = false,
    writing: bool = false,
    queue: std.ArrayList(WriteJob) = .empty,

    index: std.AutoHashMapUnmanaged(u64, BlockMeta) = .empty,
    tick: u64 = 0,
    used_bytes: u64 = 0,
    block_count: u32 = 0,
    snap_count: u32 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,

    writer_thread: ?std.Thread = null,

    /// Opens (or creates) an L3 disk cache directory without a `KeyRing` (cleartext default).
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        dir_path: []const u8,
        schema_fp: u64,
        max_bytes: u64,
    ) Error!*DiskCache {
        return openWithKeyRing(gpa, io, dir_path, schema_fp, max_bytes, null);
    }

    /// Opens (or creates) an L3 disk cache directory attached to an optional daemon `KeyRing` (`#160`).
    pub fn openWithKeyRing(
        gpa: Allocator,
        io: std.Io,
        dir_path: []const u8,
        schema_fp: u64,
        max_bytes: u64,
        key_ring: ?*l3_cache.KeyRing,
    ) Error!*DiskCache {
        std.Io.Dir.cwd().createDirPath(io, dir_path) catch return error.IoFailed;
        var root_dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return error.IoFailed;
        errdefer root_dir.close(io);

        root_dir.createDirPath(io, "blocks") catch return error.IoFailed;
        root_dir.createDirPath(io, "snaps") catch return error.IoFailed;
        var blocks_dir = root_dir.openDir(io, "blocks", .{ .iterate = true }) catch return error.IoFailed;
        errdefer blocks_dir.close(io);
        var snaps_dir = root_dir.openDir(io, "snaps", .{ .iterate = true }) catch return error.IoFailed;
        errdefer snaps_dir.close(io);

        const self = try gpa.create(DiskCache);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .root_dir = root_dir,
            .blocks_dir = blocks_dir,
            .snaps_dir = snaps_dir,
            .schema_fp = schema_fp,
            .max_bytes = max_bytes,
            .key_ring = key_ring,
        };
        errdefer self.index.deinit(gpa);

        try self.scanExisting();
        self.enforceCapLocked();

        self.writer_thread = std.Thread.spawn(.{}, writerLoop, .{self}) catch return error.OutOfMemory;
        return self;
    }

    /// Resolves encryption policy for a request (`#160`).
    pub fn resolveKey(self: *const DiskCache, kv_key_id: ?[]const u8) l3_cache.crypto.KeyResolution {
        if (self.key_ring) |ring| return ring.resolveForRequest(kv_key_id);
        if (kv_key_id) |kid| {
            if (kid.len > 0) return .skip_missing_key;
        }
        return .plaintext;
    }

    /// Counts indexed encrypted blocks matching `key_id_hash` now unlocked (`0 ms`, `#160`).
    pub fn unlockKey(self: *DiskCache, key_id_hash: u64) u32 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var n: u32 = 0;
        var it = self.index.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.key_id_hash == key_id_hash and e.value_ptr.has_block) n += 1;
        }
        return n;
    }

    /// Counts indexed encrypted blocks matching `key_id_hash` (or all encrypted when `null`) now locked (`#160`).
    pub fn lockKey(self: *DiskCache, key_id_hash: ?u64) u32 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var n: u32 = 0;
        var it = self.index.iterator();
        while (it.next()) |e| {
            const kh = e.value_ptr.key_id_hash;
            if (kh == 0 or !e.value_ptr.has_block) continue;
            if (key_id_hash == null or key_id_hash.? == kh) n += 1;
        }
        return n;
    }

    /// Flushes pending async writes, joins the background thread, and releases resources.
    pub fn deinit(self: *DiskCache) void {
        self.mu.lockUncancelable(self.io);
        self.stopping = true;
        self.cond.signal(self.io);
        self.mu.unlock(self.io);

        if (self.writer_thread) |th| th.join();

        for (self.queue.items) |job| self.gpa.free(job.payload);
        self.queue.deinit(self.gpa);
        self.index.deinit(self.gpa);
        self.snaps_dir.close(self.io);
        self.blocks_dir.close(self.io);
        self.root_dir.close(self.io);
        const gpa = self.gpa;
        self.* = undefined;
        gpa.destroy(self);
    }

    /// Blocks until all queued async disk writes have completed (useful for tests & shutdown).
    pub fn flush(self: *DiskCache) void {
        self.mu.lockUncancelable(self.io);
        while (self.queue.items.len > 0 or self.writing) {
            self.flush_cond.waitUncancelable(self.io, &self.mu);
        }
        self.mu.unlock(self.io);
    }

    /// Returns `true` if `seg_hash` is already persisted (or queued) as a KV block.
    pub fn hasBlock(self: *DiskCache, seg_hash: u64) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.index.get(seg_hash)) |meta| {
            if (meta.has_block) return true;
        }
        for (self.queue.items) |job| {
            if (job.kind == .block and job.seg_hash == seg_hash) return true;
        }
        return false;
    }

    /// Returns `true` if `seg_hash` already has a persisted (or queued) recurrent snapshot.
    pub fn hasSnapshot(self: *DiskCache, seg_hash: u64) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.index.get(seg_hash)) |meta| {
            if (meta.has_snap) return true;
        }
        for (self.queue.items) |job| {
            if (job.kind == .snap and job.seg_hash == seg_hash) return true;
        }
        return false;
    }

    /// Enqueues an owned `payload` buffer for async atomic persistence as a KV+`idx_k`
    /// Merkle block. Ownership of `payload` transfers to `DiskCache` (freed on drop
    /// if the queue is full or `max_bytes == 0`).
    pub fn enqueueBlock(
        self: *DiskCache,
        seg_hash: u64,
        parent_hash: u64,
        depth: u32,
        pinned: bool,
        namespace_hash: u64,
        payload: []u8,
    ) void {
        self.enqueueBlockForKey(seg_hash, parent_hash, depth, pinned, namespace_hash, 0, payload);
    }

    /// Enqueues an owned `payload` buffer for async atomic persistence as a KV+`idx_k`
    /// Merkle block under `key_id_hash` (`0` = plaintext, non-zero = `Aegis256`, `#160`).
    pub fn enqueueBlockForKey(
        self: *DiskCache,
        seg_hash: u64,
        parent_hash: u64,
        depth: u32,
        pinned: bool,
        namespace_hash: u64,
        key_id_hash: u64,
        payload: []u8,
    ) void {
        self.enqueueJob(.{
            .kind = .block,
            .seg_hash = seg_hash,
            .parent_hash = parent_hash,
            .depth = depth,
            .pinned = pinned,
            .namespace_hash = namespace_hash,
            .key_id_hash = key_id_hash,
            .payload = payload,
        });
    }

    /// Enqueues an owned `payload` buffer for async atomic persistence as a
    /// `RecurrentSnapshot` attached to `seg_hash`.
    pub fn enqueueSnapshot(
        self: *DiskCache,
        seg_hash: u64,
        parent_hash: u64,
        depth: u32,
        pinned: bool,
        namespace_hash: u64,
        payload: []u8,
    ) void {
        self.enqueueSnapshotForKey(seg_hash, parent_hash, depth, pinned, namespace_hash, 0, payload);
    }

    /// Enqueues an owned `payload` buffer for async atomic persistence as a
    /// `RecurrentSnapshot` under `key_id_hash` (`0` = plaintext, non-zero = `Aegis256`, `#160`).
    pub fn enqueueSnapshotForKey(
        self: *DiskCache,
        seg_hash: u64,
        parent_hash: u64,
        depth: u32,
        pinned: bool,
        namespace_hash: u64,
        key_id_hash: u64,
        payload: []u8,
    ) void {
        self.enqueueJob(.{
            .kind = .snap,
            .seg_hash = seg_hash,
            .parent_hash = parent_hash,
            .depth = depth,
            .pinned = pinned,
            .namespace_hash = namespace_hash,
            .key_id_hash = key_id_hash,
            .payload = payload,
        });
    }

    fn enqueueJob(self: *DiskCache, job: WriteJob) void {
        const est_bytes: u64 = if (job.key_id_hash != 0)
            (l3_cache.crypto.encryptedPayloadSize(job.payload.len) orelse std.math.maxInt(u64)) +| enc_header_bytes
        else
            job.payload.len + header_bytes;
        if (self.max_bytes == 0 or est_bytes > self.max_bytes) {
            self.gpa.free(job.payload);
            return;
        }
        self.mu.lockUncancelable(self.io);
        if (self.stopping) {
            self.mu.unlock(self.io);
            self.gpa.free(job.payload);
            return;
        }
        // Deduplicate against already-persisted entries and pending queue.
        if (self.index.get(job.seg_hash)) |meta| {
            if ((job.kind == .block and meta.has_block) or (job.kind == .snap and meta.has_snap)) {
                self.mu.unlock(self.io);
                self.gpa.free(job.payload);
                return;
            }
        }
        for (self.queue.items) |queued| {
            if (queued.kind == job.kind and queued.seg_hash == job.seg_hash) {
                self.mu.unlock(self.io);
                self.gpa.free(job.payload);
                return;
            }
        }
        if (self.queue.items.len >= max_pending_jobs and !job.pinned) {
            self.mu.unlock(self.io);
            self.gpa.free(job.payload);
            return;
        }
        self.queue.append(self.gpa, job) catch {
            self.mu.unlock(self.io);
            self.gpa.free(job.payload);
            return;
        };
        self.cond.signal(self.io);
        self.mu.unlock(self.io);
    }

    /// Walks `seg_hashes` (`0 .. n-1`, computed via `stepHash`) and returns the
    /// longest unbroken plaintext Merkle prefix with a persisted snapshot at the tail.
    pub fn matchLongest(self: *DiskCache, seg_hashes: []const u64) DiskMatch {
        return self.matchLongestForKey(seg_hashes, 0);
    }

    /// Walks `seg_hashes` (`0 .. n-1`) strictly isolated to `key_id_hash` (`0` = plaintext,
    /// non-zero = encrypted vault key that must currently be unlocked in `key_ring`, `#160`).
    pub fn matchLongestForKey(self: *DiskCache, seg_hashes: []const u64, key_id_hash: u64) DiskMatch {
        if (key_id_hash != 0) {
            const ring = self.key_ring orelse {
                self.mu.lockUncancelable(self.io);
                self.misses += 1;
                self.mu.unlock(self.io);
                return .{};
            };
            var rk = ring.getByHash(key_id_hash) orelse {
                self.mu.lockUncancelable(self.io);
                self.misses += 1;
                self.mu.unlock(self.io);
                return .{};
            };
            rk.wipe();
        }

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        if (seg_hashes.len == 0) {
            self.misses += 1;
            return .{};
        }
        self.tick += 1;
        const now = self.tick;

        var prev: u64 = 0;
        var best_segs: usize = 0;
        var best_hash: u64 = 0;

        for (seg_hashes, 0..) |h, i| {
            const ptr = self.index.getPtr(h) orelse break;
            if (!ptr.has_block or ptr.parent_hash != prev or ptr.key_id_hash != key_id_hash) break;
            ptr.last_access = now;
            if (ptr.has_snap) {
                best_segs = i + 1;
                best_hash = h;
            }
            prev = h;
        }

        if (best_segs > 0) {
            self.hits += 1;
            return .{
                .matched_segments = best_segs,
                .matched_pages = best_segs * segment_pages,
                .matched_tokens = best_segs * segment_tokens,
                .tail_hash = best_hash,
            };
        }
        self.misses += 1;
        return .{};
    }

    /// Reads and checksum/AEAD-verifies the KV+`idx_k` payload of `seg_hash` into `dst`.
    pub fn readBlock(self: *DiskCache, seg_hash: u64, dst: []u8) Error!void {
        return self.readChecked(.block, seg_hash, dst);
    }

    /// Reads and checksum/AEAD-verifies the `RecurrentSnapshot` payload of `seg_hash` into `dst`.
    pub fn readSnapshot(self: *DiskCache, seg_hash: u64, dst: []u8) Error!void {
        return self.readChecked(.snap, seg_hash, dst);
    }

    fn readChecked(self: *DiskCache, kind: WriteKind, seg_hash: u64, dst: []u8) Error!void {
        var name_buf: [32]u8 = undefined;
        const name = formatFilename(&name_buf, seg_hash, if (kind == .block) ".nkv" else ".nsnp");
        const dir = if (kind == .block) self.blocks_dir else self.snaps_dir;
        const expected_magic = if (kind == .block) block_magic else snap_magic;
        const expected_enc_magic = if (kind == .block) enc_block_magic else enc_snap_magic;

        const file = dir.openFile(self.io, name, .{}) catch {
            self.dropEntryOnError(kind, seg_hash);
            return error.CorruptOrMissing;
        };
        defer file.close(self.io);

        var magic_buf: [8]u8 = undefined;
        const mn = file.readPositionalAll(self.io, &magic_buf, 0) catch {
            self.dropEntryOnError(kind, seg_hash);
            return error.CorruptOrMissing;
        };
        if (mn != 8) {
            self.dropEntryOnError(kind, seg_hash);
            return error.CorruptOrMissing;
        }

        if (std.mem.eql(u8, &magic_buf, &expected_enc_magic)) {
            var ehdr_buf: [enc_header_bytes]u8 = undefined;
            const en = file.readPositionalAll(self.io, &ehdr_buf, 0) catch return error.CorruptOrMissing;
            if (en != enc_header_bytes) return error.CorruptOrMissing;
            const ehdr = EncFileHeader.decode(&ehdr_buf);
            if (ehdr.schema_fp != self.schema_fp or ehdr.seg_hash != seg_hash or ehdr.payload_bytes != dst.len or ehdr.key_id_hash == 0) {
                self.dropEntryOnError(kind, seg_hash);
                return error.CorruptOrMissing;
            }
            // Do NOT delete encrypted file if key is merely locked!
            const ring = self.key_ring orelse return error.CorruptOrMissing;
            var rk = ring.getByHash(ehdr.key_id_hash) orelse return error.CorruptOrMissing;
            defer rk.wipe();

            const outer_aad = ehdr.encodeAad();
            const dsts = [_][]u8{dst};
            const consumed = l3_cache.crypto.readDecryptedIntoSlices(
                self.gpa,
                self.io,
                file,
                enc_header_bytes,
                dst.len,
                &outer_aad,
                &rk.key,
                &ehdr.file_nonce,
                &dsts,
            ) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                dir.deleteFile(self.io, name) catch |derr| log.warn("disk_cache delete tampered enc file failed: {t}", .{derr});
                self.dropEntryOnError(kind, seg_hash);
                return error.CorruptOrMissing;
            };

            self.mu.lockUncancelable(self.io);
            self.bytes_read += enc_header_bytes + consumed;
            if (self.index.getPtr(seg_hash)) |meta| {
                self.tick += 1;
                meta.last_access = self.tick;
            }
            self.mu.unlock(self.io);
            return;
        }

        var hdr_buf: [header_bytes]u8 = undefined;
        const hdr_n = file.readPositionalAll(self.io, &hdr_buf, 0) catch {
            self.dropEntryOnError(kind, seg_hash);
            return error.CorruptOrMissing;
        };
        if (hdr_n != header_bytes) {
            self.dropEntryOnError(kind, seg_hash);
            return error.CorruptOrMissing;
        }
        const hdr = FileHeader.decode(&hdr_buf);
        if (!std.mem.eql(u8, &hdr.magic, &expected_magic) or
            hdr.schema_fp != self.schema_fp or
            hdr.seg_hash != seg_hash or
            hdr.payload_bytes != dst.len)
        {
            self.dropEntryOnError(kind, seg_hash);
            return error.CorruptOrMissing;
        }

        const data_n = file.readPositionalAll(self.io, dst, header_bytes) catch {
            self.dropEntryOnError(kind, seg_hash);
            return error.CorruptOrMissing;
        };
        if (data_n != dst.len) {
            self.dropEntryOnError(kind, seg_hash);
            return error.CorruptOrMissing;
        }
        const checksum = std.hash.Wyhash.hash(hdr.schema_fp, dst);
        if (checksum != hdr.payload_checksum) {
            dir.deleteFile(self.io, name) catch |err| log.warn("disk_cache delete corrupt file failed: {t}", .{err});
            self.dropEntryOnError(kind, seg_hash);
            return error.CorruptOrMissing;
        }

        self.mu.lockUncancelable(self.io);
        self.bytes_read += header_bytes + dst.len;
        if (self.index.getPtr(seg_hash)) |meta| {
            self.tick += 1;
            meta.last_access = self.tick;
        }
        self.mu.unlock(self.io);
    }

    /// Marks every block in `seg_hashes` as pinned or unpinned (pinned blocks
    /// are protected from automatic LRU cap eviction).
    pub fn pinChain(self: *DiskCache, seg_hashes: []const u64, pinned: bool) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (seg_hashes) |h| {
            if (self.index.getPtr(h)) |meta| meta.pinned = pinned;
        }
    }

    /// Marks all blocks belonging to `namespace_hash` as pinned or unpinned
    /// (including pending async write jobs). Returns the number of blocks updated.
    pub fn pinNamespace(self: *DiskCache, namespace_hash: u64, pinned: bool) u32 {
        if (namespace_hash == 0) return 0;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var updated: u32 = 0;
        for (self.queue.items) |*job| {
            if (job.namespace_hash == namespace_hash) {
                job.pinned = pinned;
            }
        }
        var it = self.index.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.namespace_hash == namespace_hash) {
                entry.value_ptr.pinned = pinned;
                updated += 1;
            }
        }
        return updated;
    }

    /// Deletes all leaf snapshots/blocks (including pinned ones) exclusively owned by
    /// `namespace_hash` (and cancels any queued writes for that namespace), preserving
    /// any parent blocks shared with other branches (`child_count > 0`) (`#199`).
    /// Never evicts `namespace_hash == 0`. Returns the number of bytes reclaimed on disk.
    pub fn evictNamespace(self: *DiskCache, namespace_hash: u64) u64 {
        if (namespace_hash == 0) return 0;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        // Wait for any in-flight single write to finish so it cannot resurrect
        // a file right after we delete this namespace's blocks.
        while (self.writing) {
            self.flush_cond.waitUncancelable(self.io, &self.mu);
        }

        // Drop any queued jobs (including pinned) targeting this namespace before deleting disk entries.
        var qi: usize = 0;
        while (qi < self.queue.items.len) {
            const job = self.queue.items[qi];
            if (job.namespace_hash == namespace_hash) {
                self.gpa.free(job.payload);
                _ = self.queue.orderedRemove(qi);
            } else {
                qi += 1;
            }
        }

        var reclaimed: u64 = 0;
        while (true) {
            var victim_hash: ?u64 = null;
            var it = self.index.iterator();
            while (it.next()) |entry| {
                const m = entry.value_ptr.*;
                if (m.namespace_hash == namespace_hash and m.child_count == 0) {
                    victim_hash = entry.key_ptr.*;
                    break;
                }
            }
            const vh = victim_hash orelse break;
            reclaimed += self.deleteLeafLocked(vh);
        }
        return reclaimed;
    }

    /// Returns a thread-safe telemetry snapshot.
    pub fn stats(self: *DiskCache) Stats {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var enc_unlocked: u32 = 0;
        var enc_locked: u32 = 0;
        var it = self.index.iterator();
        while (it.next()) |e| {
            const m = e.value_ptr.*;
            if (!m.has_block or m.key_id_hash == 0) continue;
            if (self.key_ring) |ring| {
                if (ring.getByHash(m.key_id_hash)) |rk_val| {
                    var rk = rk_val;
                    rk.wipe();
                    enc_unlocked += 1;
                } else {
                    enc_locked += 1;
                }
            } else {
                enc_locked += 1;
            }
        }
        return .{
            .enabled = true,
            .blocks = self.block_count,
            .snaps = self.snap_count,
            .used_bytes = self.used_bytes,
            .max_bytes = self.max_bytes,
            .hits = self.hits,
            .misses = self.misses,
            .evictions = self.evictions,
            .bytes_read = self.bytes_read,
            .bytes_written = self.bytes_written,
            .pending_writes = @intCast(self.queue.items.len),
            .encrypted_entries = enc_unlocked,
            .locked_entries = enc_locked,
            .keys_loaded = if (self.key_ring) |ring| ring.count() else 0,
            .require_key = if (self.key_ring) |ring| ring.require_key else false,
        };
    }

    // ---- Background Writer & Eviction ---------------------------------------

    fn writerLoop(self: *DiskCache) void {
        while (true) {
            self.mu.lockUncancelable(self.io);
            while (self.queue.items.len == 0 and !self.stopping) {
                self.cond.waitUncancelable(self.io, &self.mu);
            }
            if (self.queue.items.len == 0 and self.stopping) {
                self.mu.unlock(self.io);
                return;
            }
            const job = self.queue.orderedRemove(0);
            self.writing = true;
            self.mu.unlock(self.io);

            self.persistJob(job);
            self.gpa.free(job.payload);

            self.mu.lockUncancelable(self.io);
            self.writing = false;
            self.flush_cond.broadcast(self.io);
            self.mu.unlock(self.io);
        }
    }

    fn persistJob(self: *DiskCache, job: WriteJob) void {
        const dir = if (job.kind == .block) self.blocks_dir else self.snaps_dir;
        const ext = if (job.kind == .block) ".nkv" else ".nsnp";
        var final_buf: [32]u8 = undefined;
        var tmp_buf: [40]u8 = undefined;
        const final_name = formatFilename(&final_buf, job.seg_hash, ext);
        const tmp_name = formatFilename(&tmp_buf, job.seg_hash, ".tmp");

        if (job.key_id_hash != 0) {
            // Never downgrade an encrypted job to plaintext if key was locked while queued!
            const ring = self.key_ring orelse return;
            var rk = ring.getByHash(job.key_id_hash) orelse return;
            defer rk.wipe();

            var file_nonce: [l3_cache.crypto.nonce_bytes]u8 = undefined;
            self.io.random(&file_nonce);
            const ehdr: EncFileHeader = .{
                .magic = if (job.kind == .block) enc_block_magic else enc_snap_magic,
                .schema_fp = self.schema_fp,
                .seg_hash = job.seg_hash,
                .parent_hash = job.parent_hash,
                .depth = job.depth,
                .flags = if (job.pinned) FileHeader.flag_pinned else 0,
                .namespace_hash = job.namespace_hash,
                .key_id_hash = job.key_id_hash,
                .payload_bytes = job.payload.len,
                .file_nonce = file_nonce,
            };
            const ehdr_raw = ehdr.encode();
            const outer_aad = ehdr.encodeAad();
            const file_bytes = l3_cache.crypto.writeEncryptedSlicesAtomic(
                self.gpa,
                self.io,
                dir,
                tmp_name,
                final_name,
                &ehdr_raw,
                &.{},
                null,
                &outer_aad,
                &rk.key,
                &file_nonce,
                &.{job.payload},
            ) catch return;

            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            self.registerFileLocked(
                job.kind,
                ehdr.seg_hash,
                ehdr.parent_hash,
                ehdr.depth,
                ehdr.flags,
                ehdr.namespace_hash,
                ehdr.key_id_hash,
                file_bytes,
            ) catch return;
            self.bytes_written += file_bytes;
            self.enforceCapLocked();
            return;
        }

        const hdr: FileHeader = .{
            .magic = if (job.kind == .block) block_magic else snap_magic,
            .schema_fp = self.schema_fp,
            .seg_hash = job.seg_hash,
            .parent_hash = job.parent_hash,
            .depth = job.depth,
            .flags = if (job.pinned) FileHeader.flag_pinned else 0,
            .namespace_hash = job.namespace_hash,
            .payload_bytes = job.payload.len,
            .payload_checksum = std.hash.Wyhash.hash(self.schema_fp, job.payload),
        };
        const hdr_raw = hdr.encode();
        const slices = [_][]const u8{ &hdr_raw, job.payload };
        const file_bytes = l3_cache.blob_io.writeSlicesAtomic(self.io, dir, tmp_name, final_name, &slices) catch return;

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.registerFileLocked(
            job.kind,
            hdr.seg_hash,
            hdr.parent_hash,
            hdr.depth,
            hdr.flags,
            hdr.namespace_hash,
            0,
            file_bytes,
        ) catch return;
        self.bytes_written += file_bytes;
        self.enforceCapLocked();
    }

    fn scanExisting(self: *DiskCache) Error!void {
        try self.scanDir(.block, self.blocks_dir);
        try self.scanDir(.snap, self.snaps_dir);
        // Remove orphaned snapshots that have no backing block.
        var orphan_snaps: std.ArrayList(u64) = .empty;
        defer orphan_snaps.deinit(self.gpa);
        var it = self.index.iterator();
        while (it.next()) |entry| {
            if (!entry.value_ptr.has_block and entry.value_ptr.has_snap) {
                try orphan_snaps.append(self.gpa, entry.key_ptr.*);
            }
        }
        for (orphan_snaps.items) |oh| {
            _ = self.deleteLeafLocked(oh);
        }
    }

    fn scanDir(self: *DiskCache, kind: WriteKind, dir: std.Io.Dir) Error!void {
        const expected_magic = if (kind == .block) block_magic else snap_magic;
        const expected_enc_magic = if (kind == .block) enc_block_magic else enc_snap_magic;
        const expected_ext = if (kind == .block) ".nkv" else ".nsnp";
        var iter = dir.iterate();
        while (iter.next(self.io) catch return error.IoFailed) |entry| {
            if (entry.kind != .file) continue;
            if (std.mem.endsWith(u8, entry.name, ".tmp")) {
                dir.deleteFile(self.io, entry.name) catch |err| log.debug("disk_cache prune stale tmp failed: {t}", .{err});
                continue;
            }
            if (!std.mem.endsWith(u8, entry.name, expected_ext)) continue;

            const file = dir.openFile(self.io, entry.name, .{}) catch continue;
            const st = file.stat(self.io) catch {
                file.close(self.io);
                continue;
            };
            var magic_buf: [8]u8 = undefined;
            const mn = file.readPositionalAll(self.io, &magic_buf, 0) catch {
                file.close(self.io);
                continue;
            };
            if (mn != 8) {
                file.close(self.io);
                continue;
            }

            if (std.mem.eql(u8, &magic_buf, &expected_enc_magic)) {
                var ehdr_buf: [enc_header_bytes]u8 = undefined;
                const en = file.readPositionalAll(self.io, &ehdr_buf, 0) catch {
                    file.close(self.io);
                    continue;
                };
                file.close(self.io);
                if (en != enc_header_bytes) continue;
                const ehdr = EncFileHeader.decode(&ehdr_buf);
                if (ehdr.schema_fp != self.schema_fp or ehdr.key_id_hash == 0) continue;
                const exp_sz = ehdr.expectedFileSize() orelse continue;
                if (st.size != exp_sz) continue;
                try self.registerFileLocked(
                    kind,
                    ehdr.seg_hash,
                    ehdr.parent_hash,
                    ehdr.depth,
                    ehdr.flags,
                    ehdr.namespace_hash,
                    ehdr.key_id_hash,
                    st.size,
                );
                continue;
            }

            var hdr_buf: [header_bytes]u8 = undefined;
            const n = file.readPositionalAll(self.io, &hdr_buf, 0) catch {
                file.close(self.io);
                continue;
            };
            file.close(self.io);
            if (n != header_bytes) continue;

            const hdr = FileHeader.decode(&hdr_buf);
            if (!std.mem.eql(u8, &hdr.magic, &expected_magic) or hdr.schema_fp != self.schema_fp) continue;
            if (st.size != header_bytes + hdr.payload_bytes) continue;
            try self.registerFileLocked(
                kind,
                hdr.seg_hash,
                hdr.parent_hash,
                hdr.depth,
                hdr.flags,
                hdr.namespace_hash,
                0,
                header_bytes + hdr.payload_bytes,
            );
        }
    }

    fn registerFileLocked(
        self: *DiskCache,
        kind: WriteKind,
        seg_hash: u64,
        parent_hash: u64,
        depth: u32,
        flags: u32,
        namespace_hash: u64,
        key_id_hash: u64,
        file_bytes: u64,
    ) Allocator.Error!void {
        self.tick += 1;
        const gop = try self.index.getOrPut(self.gpa, seg_hash);
        const was_new = !gop.found_existing;
        if (was_new) {
            gop.value_ptr.* = .{
                .parent_hash = parent_hash,
                .depth = depth,
                .last_access = self.tick,
                .pinned = (flags & FileHeader.flag_pinned) != 0,
                .namespace_hash = namespace_hash,
                .key_id_hash = key_id_hash,
            };
            if (parent_hash != 0) {
                if (self.index.getPtr(parent_hash)) |parent| {
                    parent.child_count += 1;
                }
            }
            // Re-link any existing children that scanned before their parent.
            var it = self.index.iterator();
            while (it.next()) |e| {
                if (e.key_ptr.* != seg_hash and e.value_ptr.parent_hash == seg_hash) {
                    gop.value_ptr.child_count += 1;
                }
            }
        } else {
            gop.value_ptr.last_access = self.tick;
            if ((flags & FileHeader.flag_pinned) != 0) gop.value_ptr.pinned = true;
            if (namespace_hash != 0) gop.value_ptr.namespace_hash = namespace_hash;
            if (key_id_hash != 0) gop.value_ptr.key_id_hash = key_id_hash;
        }

        switch (kind) {
            .block => {
                if (!gop.value_ptr.has_block) {
                    gop.value_ptr.has_block = true;
                    gop.value_ptr.block_bytes = file_bytes;
                    self.used_bytes += file_bytes;
                    self.block_count += 1;
                }
            },
            .snap => {
                if (!gop.value_ptr.has_snap) {
                    gop.value_ptr.has_snap = true;
                    gop.value_ptr.snap_bytes = file_bytes;
                    self.used_bytes += file_bytes;
                    self.snap_count += 1;
                }
            },
        }
    }

    fn dropEntryOnError(self: *DiskCache, kind: WriteKind, seg_hash: u64) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const ptr = self.index.getPtr(seg_hash) orelse return;
        switch (kind) {
            .block => {
                if (ptr.has_block) {
                    ptr.has_block = false;
                    self.used_bytes -|= ptr.block_bytes;
                    ptr.block_bytes = 0;
                    self.block_count -|= 1;
                }
            },
            .snap => {
                if (ptr.has_snap) {
                    ptr.has_snap = false;
                    self.used_bytes -|= ptr.snap_bytes;
                    ptr.snap_bytes = 0;
                    self.snap_count -|= 1;
                }
            },
        }
    }

    /// Cost-aware LRU eviction: evicts unpinned leaf nodes minimizing
    /// `score = last_access * max(1, depth)` (preferring to keep deep,
    /// expensive-to-recompute prefixes over shallow one-shot prompts).
    fn enforceCapLocked(self: *DiskCache) void {
        if (self.max_bytes == 0) return;
        while (self.used_bytes > self.max_bytes) {
            var best_hash: ?u64 = null;
            var best_score: u128 = std.math.maxInt(u128);
            var it = self.index.iterator();
            while (it.next()) |entry| {
                const m = entry.value_ptr.*;
                if (m.pinned or m.child_count != 0) continue;
                const weight: u128 = @max(@as(u128, 1), @as(u128, m.depth));
                const score: u128 = @as(u128, m.last_access) * weight;
                if (score < best_score) {
                    best_score = score;
                    best_hash = entry.key_ptr.*;
                }
            }
            const vh = best_hash orelse break;
            _ = self.deleteLeafLocked(vh);
            self.evictions += 1;
        }
    }

    fn deleteLeafLocked(self: *DiskCache, seg_hash: u64) u64 {
        const kv = self.index.fetchRemove(seg_hash) orelse return 0;
        const m = kv.value;
        var freed: u64 = 0;
        var name_buf: [32]u8 = undefined;
        if (m.has_block) {
            self.blocks_dir.deleteFile(self.io, formatFilename(&name_buf, seg_hash, ".nkv")) catch |err| log.debug("disk_cache delete .nkv failed: {t}", .{err});
            self.used_bytes -|= m.block_bytes;
            self.block_count -|= 1;
            freed += m.block_bytes;
        }
        if (m.has_snap) {
            self.snaps_dir.deleteFile(self.io, formatFilename(&name_buf, seg_hash, ".nsnp")) catch |err| log.debug("disk_cache delete .nsnp failed: {t}", .{err});
            self.used_bytes -|= m.snap_bytes;
            self.snap_count -|= 1;
            freed += m.snap_bytes;
        }
        if (m.parent_hash != 0) {
            if (self.index.getPtr(m.parent_hash)) |parent| {
                parent.child_count -|= 1;
            }
        }
        return freed;
    }

    fn formatFilename(buf: []u8, seg_hash: u64, ext: []const u8) []const u8 {
        return l3_cache.formatHexName(buf, seg_hash, ext);
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "DiskCache Merkle CoW persistence across restart, namespace eviction, and corruption guard" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_disk_cache_68";
    // Clean any leftover directory from previous runs.
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const sha = "bf29c0ed4c61b48f292a4892e6a788cdc146279f247cbddab51aadf2714910eb";
    const fp = computeSchemaFingerprint(sha, 2, 8, 5120, 2112, 1024);

    var tok_s0: [segment_tokens]u32 = undefined;
    var tok_a1: [segment_tokens]u32 = undefined;
    var tok_b1: [segment_tokens]u32 = undefined;
    for (0..segment_tokens) |i| {
        tok_s0[i] = @intCast(10 + i);
        tok_a1[i] = @intCast(2000 + i);
        tok_b1[i] = @intCast(5000 + i);
    }
    const h0 = stepHash(0, fp, &tok_s0);
    const ha1 = stepHash(h0, fp, &tok_a1);
    const hb1 = stepHash(h0, fp, &tok_b1);
    const ns_a = hashNamespace("agent:a");
    const ns_b = hashNamespace("agent:b");

    // 1. Open, persist shared segment 0 + branch A segment 1 + branch B segment 1.
    {
        var dc = try DiskCache.open(gpa, io, dir_path, fp, 16 << 20);
        defer dc.deinit();

        const b0 = try gpa.alloc(u8, 256);
        @memset(b0, 0xA0);
        dc.enqueueBlock(h0, 0, 1, false, ns_a, b0);

        const ba1 = try gpa.alloc(u8, 256);
        @memset(ba1, 0xA1);
        dc.enqueueBlock(ha1, h0, 2, false, ns_a, ba1);

        const sa1 = try gpa.alloc(u8, 128);
        @memset(sa1, 0x5A);
        dc.enqueueSnapshot(ha1, h0, 2, false, ns_a, sa1);

        const bb1 = try gpa.alloc(u8, 256);
        @memset(bb1, 0xB1);
        dc.enqueueBlock(hb1, h0, 2, false, ns_b, bb1);

        const sb1 = try gpa.alloc(u8, 128);
        @memset(sb1, 0x5B);
        dc.enqueueSnapshot(hb1, h0, 2, false, ns_b, sb1);

        dc.flush();
        const st = dc.stats();
        try std.testing.expectEqual(@as(u32, 3), st.blocks);
        try std.testing.expectEqual(@as(u32, 2), st.snaps);
    }

    // 2. Reopen after simulated restart: verify both branches match and payloads read bit-exact.
    {
        var dc = try DiskCache.open(gpa, io, dir_path, fp, 16 << 20);
        defer dc.deinit();

        const ma = dc.matchLongest(&.{ h0, ha1 });
        try std.testing.expectEqual(@as(usize, 2), ma.matched_segments);
        try std.testing.expectEqual(ha1, ma.tail_hash);

        var rb0: [256]u8 = undefined;
        var rsa1: [128]u8 = undefined;
        try dc.readBlock(h0, &rb0);
        try dc.readSnapshot(ha1, &rsa1);
        try std.testing.expectEqual(@as(u8, 0xA0), rb0[0]);
        try std.testing.expectEqual(@as(u8, 0x5A), rsa1[0]);

        // 3. Evict namespace B: branch B disappears while shared h0 + branch A remain intact!
        const freed = dc.evictNamespace(ns_b);
        try std.testing.expect(freed > 0);
        try std.testing.expectEqual(@as(usize, 0), dc.matchLongest(&.{ h0, hb1 }).matched_segments);
        try std.testing.expectEqual(@as(usize, 2), dc.matchLongest(&.{ h0, ha1 }).matched_segments);
    }

    // 4. Schema mismatch isolation: different schema_fp sees 0 blocks (zero silent corruption).
    {
        const fp_other = computeSchemaFingerprint(sha, 1, 8, 5120, 2112, 1024);
        var dc = try DiskCache.open(gpa, io, dir_path, fp_other, 16 << 20);
        defer dc.deinit();
        try std.testing.expectEqual(@as(u32, 0), dc.stats().blocks);
        try std.testing.expectEqual(@as(usize, 0), dc.matchLongest(&.{ h0, ha1 }).matched_segments);
    }

    // 5. Corruption detection: flip 1 byte in ha1's block on disk -> readBlock returns CorruptOrMissing.
    {
        var name_buf: [32]u8 = undefined;
        const fname = std.mem.print(&name_buf, "{x:0>16}.nkv", .{ha1}) catch unreachable;
        const full = try std.Io.Dir.path.join(gpa, &.{ dir_path, "blocks", fname });
        defer gpa.free(full);
        const f = try std.Io.Dir.cwd().openFile(io, full, .{ .mode = .read_write });
        var one = [_]u8{0xFF};
        try f.writePositionalAll(io, &one, header_bytes);
        f.close(io);

        var dc = try DiskCache.open(gpa, io, dir_path, fp, 16 << 20);
        defer dc.deinit();
        var rb: [256]u8 = undefined;
        try std.testing.expectError(error.CorruptOrMissing, dc.readBlock(ha1, &rb));
    }
}

test "DiskCache NKVE0001/NKSE0001 keyed Merkle AEAD encryption, locked boot, and tamper guard (#160)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_disk_cache_160_enc";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const sha = "bf29c0ed4c61b48f292a4892e6a788cdc146279f247cbddab51aadf2714910eb";
    const fp = computeSchemaFingerprint(sha, 2, 8, 5120, 2112, 1024);
    const kid = "vault:abcdef0123456789";
    const kid_hash = l3_cache.crypto.hashKeyId(kid);
    const key_a: [l3_cache.crypto.key_bytes]u8 = @splat(0x5A);
    const key_wrong: [l3_cache.crypto.key_bytes]u8 = @splat(0xA5);

    var tok_s0: [segment_tokens]u32 = undefined;
    for (0..segment_tokens) |i| tok_s0[i] = @intCast(100 + i);
    const h0 = stepHashKeyed(0, fp, &key_a, &tok_s0);

    // 1. Persist encrypted block + snapshot (>64 KiB block spans 2 streaming AEAD chunks)
    {
        var ring = l3_cache.KeyRing.init(io, false);
        defer ring.deinit();
        _ = try ring.setKey(kid, &key_a);

        var dc = try DiskCache.openWithKeyRing(gpa, io, dir_path, fp, 16 << 20, &ring);
        defer dc.deinit();

        const blk = try gpa.alloc(u8, 75_000);
        for (blk, 0..) |*b, i| b.* = @truncate(i * 19 + 3);
        dc.enqueueBlockForKey(h0, 0, 1, false, 0, kid_hash, blk);

        const snp = try gpa.alloc(u8, 512);
        @memset(snp, 0x77);
        dc.enqueueSnapshotForKey(h0, 0, 1, false, 0, kid_hash, snp);
        dc.flush();

        const st = dc.stats();
        try std.testing.expectEqual(@as(u32, 1), st.encrypted_entries);
        try std.testing.expectEqual(@as(u32, 0), st.locked_entries);
    }

    // 2. Reopen locked (empty KeyRing): file is preserved as locked_entries & unreadable until unlocked!
    {
        var ring = l3_cache.KeyRing.init(io, true);
        defer ring.deinit();

        var dc = try DiskCache.openWithKeyRing(gpa, io, dir_path, fp, 16 << 20, &ring);
        defer dc.deinit();

        try std.testing.expectEqual(@as(u32, 0), dc.stats().encrypted_entries);
        try std.testing.expectEqual(@as(u32, 1), dc.stats().locked_entries);
        try std.testing.expectEqual(@as(usize, 0), dc.matchLongestForKey(&.{h0}, kid_hash).matched_segments);

        // Unlock with valid key -> instant match & exact decrypt!
        _ = try ring.setKey(kid, &key_a);
        try std.testing.expectEqual(@as(u32, 1), dc.unlockKey(kid_hash));
        try std.testing.expectEqual(@as(u32, 1), dc.stats().encrypted_entries);
        try std.testing.expectEqual(@as(usize, 1), dc.matchLongestForKey(&.{h0}, kid_hash).matched_segments);
        // Plaintext lookup cannot match encrypted block!
        try std.testing.expectEqual(@as(usize, 0), dc.matchLongest(&.{h0}).matched_segments);

        const rb = try gpa.alloc(u8, 75_000);
        defer gpa.free(rb);
        try dc.readBlock(h0, rb);
        for (rb, 0..) |b, i| try std.testing.expectEqual(@as(u8, @truncate(i * 19 + 3)), b);

        var rs: [512]u8 = undefined;
        try dc.readSnapshot(h0, &rs);
        try std.testing.expectEqual(@as(u8, 0x77), rs[0]);

        // Wrong key under same key_id fails AEAD auth cleanly!
        _ = try ring.setKey(kid, &key_wrong);
        try std.testing.expectError(error.CorruptOrMissing, dc.readBlock(h0, rb));
    }
}

test "DiskCache LRU respects pinned while explicit evictNamespace reclaims pinned blocks (#199)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_disk_cache_199_pinned";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const sha = "bf29c0ed4c61b48f292a4892e6a788cdc146279f247cbddab51aadf2714910eb";
    const fp = computeSchemaFingerprint(sha, 2, 8, 5120, 2112, 1024);

    var tok_a: [segment_tokens]u32 = undefined;
    var tok_b: [segment_tokens]u32 = undefined;
    var tok_c: [segment_tokens]u32 = undefined;
    for (0..segment_tokens) |i| {
        tok_a[i] = @intCast(100 + i);
        tok_b[i] = @intCast(2000 + i);
        tok_c[i] = @intCast(4000 + i);
    }
    const ha = stepHash(0, fp, &tok_a);
    const hb = stepHash(0, fp, &tok_b);
    const hc = stepHash(0, fp, &tok_c);
    const ns_a = hashNamespace("ns:pinned");
    const ns_b = hashNamespace("ns:unpinned");
    const ns_c = hashNamespace("ns:third");

    // Cap holds 2 blocks (2 * (64 + 256) = 640 B); a 3rd forces LRU eviction.
    var dc = try DiskCache.open(gpa, io, dir_path, fp, 700);
    defer dc.deinit();

    const ba = try gpa.alloc(u8, 256);
    @memset(ba, 0x11);
    dc.enqueueBlock(ha, 0, 1, true, ns_a, ba);

    const bb = try gpa.alloc(u8, 256);
    @memset(bb, 0x22);
    dc.enqueueBlock(hb, 0, 1, false, ns_b, bb);
    dc.flush();

    // 3rd block triggers LRU: pinned ns_a MUST survive while unpinned ns_b is evicted.
    const bc = try gpa.alloc(u8, 256);
    @memset(bc, 0x33);
    dc.enqueueBlock(hc, 0, 1, false, ns_c, bc);
    dc.flush();
    try std.testing.expect(dc.hasBlock(ha));
    try std.testing.expect(!dc.hasBlock(hb));
    try std.testing.expect(dc.hasBlock(hc));

    // Explicit evictNamespace(0) is a no-op; explicit evictNamespace(ns_a) MUST evict pinned ns_a!
    try std.testing.expectEqual(@as(u64, 0), dc.evictNamespace(0));
    try std.testing.expect(dc.evictNamespace(ns_a) > 0);
    try std.testing.expect(!dc.hasBlock(ha));
    try std.testing.expect(dc.hasBlock(hc));
}
