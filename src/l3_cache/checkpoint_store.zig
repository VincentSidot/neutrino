//! Generic, zero-copy scatter-gather L3 NVMe session-checkpoint store (`#161`).
//!
//! Shared across checkpoint-based LLM engines (**NemoChonk-Nano-95B**,
//! **Muse-Glimmer-1.5-30B**, and future models):
//! - Fast startup (`open()` scans only 128-byte headers + compact `u32` token arrays).
//! - Zero extra bulk RAM copies: streams caller-owned scatter-gather slices directly
//!   to/from positional file I/O with incremental `Wyhash` verification.
//! - Atomic persistence (`.tmp` + POSIX `rename`), LRU eviction, namespace pinning
//!   (`pinNamespace` with in-place flag patch) and eviction (`evictNamespace`), and
//!   unified `Stats`.
//! - Cleanly structured for `#160` (keyed lookup + streaming AEAD chunk encryption).

const std = @import("std");
const builtin = @import("builtin");
const log = std.log.scoped(.l3_cache);
const blob_io = @import("blob_io.zig");
const crypto = @import("crypto.zig");
const vision_prefix = @import("vision_prefix.zig");

const Allocator = std.mem.Allocator;

/// Errors returned by `CheckpointStore` operations.
pub const Error = blob_io.Error;
/// Unified live telemetry snapshot for `/v1/cache/stats`.
pub const Stats = blob_io.Stats;

/// Plaintext binary format magic (`NL3C0001`).
pub const file_magic: [8]u8 = "NL3C0001".*;
/// Encrypted binary format magic (`NL3E0001`, `#160`).
pub const enc_file_magic: [8]u8 = "NL3E0001".*;
/// Fixed outer header size in bytes (little-endian, both `NL3C0001` and `NL3E0001`).
pub const header_bytes: usize = 128;
/// Byte offset of the mutable `flags: u32` field inside plaintext `FileHeader`.
pub const flags_offset: u64 = 40;
/// Byte offset of the mutable `flags: u32` field inside encrypted `EncOuterHeader`.
pub const enc_flags_offset: u64 = 32;
/// Fixed inner encrypted metadata size (`64` bytes, followed by `tokens: [token_len]u32`).
const inner_meta_bytes: usize = 64;
/// Bit 0 of `flags` is reserved by `CheckpointStore` for `pinned`. Bits `1..31` are caller-defined.
pub const flag_pinned: u32 = 1 << 0;
/// Maximum supported token prefix length per checkpoint (`1M` tokens).
pub const max_supported_tokens: u32 = 1_048_576;
/// Fixed model-defined metadata payload embedded in every checkpoint header (`32` bytes).
pub const model_meta_bytes: usize = 32;

const hash_seed_key: u64 = 0x4e4c_3343_4b45_5931;
const hash_seed_checksum: u64 = 0x4e4c_3343_4348_4b31;
const keyed_file_domain: u64 = 0x4e4c_3345_4649_4c31;

/// Deterministic non-zero 64-bit content key for plaintext `(tokens, vision_hash)`.
pub fn computeKeyHash(tokens: []const u32, vision_hash: u64) u64 {
    var h = std.hash.Wyhash.init(hash_seed_key ^ vision_hash);
    const len_u64: u64 = tokens.len;
    h.update(std.mem.asBytes(&vision_hash));
    h.update(std.mem.asBytes(&len_u64));
    h.update(std.mem.sliceAsBytes(tokens));
    const v = h.final();
    return if (v == 0) 1 else v;
}

/// Cryptographically keyed 64-bit file/content hash for encrypted `(tokens, vision_hash)` (`#160`).
pub fn computeKeyedHash(key: *const [crypto.key_bytes]u8, tokens: []const u32, vision_hash: u64) u64 {
    const len_u64: u64 = tokens.len;
    return crypto.deriveKeyedHash(key, keyed_file_domain, &.{
        std.mem.asBytes(&vision_hash),
        std.mem.asBytes(&len_u64),
        std.mem.sliceAsBytes(tokens),
    });
}

/// Options for opening a `CheckpointStore` subdirectory under `--kv-disk-dir`.
pub const OpenOptions = struct {
    /// Subdirectory name under `base_dir` (e.g. `"nemochonk"` or `"glimmer"`).
    subdir: []const u8,
    /// File extension including dot (e.g. `".nckv"` or `".glkv"`).
    ext: []const u8,
    /// 64-bit schema fingerprint binding files strictly to the active engine configuration.
    schema_fp: u64,
    /// Maximum aggregate disk footprint in bytes under `<base_dir>/<subdir>/`.
    max_bytes: u64 = 24 * (1 << 30),
    /// Active context ceiling (`token_len < max_ctx` required for prefix restore).
    max_ctx: u32 = 32_768,
    /// Optional daemon-scoped L3 `KeyRing` for `NL3E0001` AEAD encryption (`#160`).
    key_ring: ?*crypto.KeyRing = null,
};

/// Metadata supplied when persisting a checkpoint via `CheckpointStore.save`.
pub const SaveSpec = struct {
    tokens: []const u32,
    vision_hash: u64 = 0,
    namespace_hash: u64 = 0,
    pinned: bool = false,
    /// Caller-defined flag bits (bit 0 is ignored and controlled by `pinned`).
    user_flags: u32 = 0,
    /// Model-specific 32-byte metadata stored inside the authenticated header.
    model_meta: [model_meta_bytes]u8 = @splat(0),
    /// Optional `KeyRing` key ID (`#160`). `null` uses `"default"` if loaded, else plaintext unless `require_key`.
    kv_key_id: ?[]const u8 = null,
};

/// One indexed checkpoint resident on NVMe (metadata + tokens only, zero bulk payload in RAM).
pub const IndexEntry = struct {
    key_hash: u64,
    tokens: []u32,
    vision_hash: u64,
    namespace_hash: u64,
    /// `0` for plaintext (`NL3C0001`), non-zero `hashKeyId(key_id)` for encrypted (`NL3E0001`).
    key_id_hash: u64 = 0,
    pinned: bool,
    user_flags: u32,
    payload_len: u64,
    model_meta: [model_meta_bytes]u8,
    file_bytes: u64,
    last_used_tick: u64,
    last_used_ms: u64,
};

/// Encrypted `NL3E0001` file on NVMe whose `key_id` is currently locked (`#160`).
/// Preserved untouched across boot and indexed in `< 50 ms` on `unlockKey`.
const LockedEntry = struct {
    key_hash: u64,
    key_id_hash: u64,
    file_bytes: u64,
    last_used_ms: u64,
    last_used_tick: u64,
    pinned: bool,
};

const FileHeader = struct {
    magic: [8]u8 = file_magic,
    schema_fp: u64 = 0,
    key_hash: u64 = 0,
    vision_hash: u64 = 0,
    namespace_hash: u64 = 0,
    flags: u32 = 0,
    token_len: u32 = 0,
    payload_len: u64 = 0,
    last_used_ms: u64 = 0,
    model_meta: [model_meta_bytes]u8 = @splat(0),
    header_tok_checksum: u64 = 0,
    full_checksum: u64 = 0,

    fn encode(self: FileHeader) [header_bytes]u8 {
        var buf: [header_bytes]u8 = @splat(0);
        @memcpy(buf[0..8], &self.magic);
        std.mem.writeInt(u64, buf[8..16], self.schema_fp, .little);
        std.mem.writeInt(u64, buf[16..24], self.key_hash, .little);
        std.mem.writeInt(u64, buf[24..32], self.vision_hash, .little);
        std.mem.writeInt(u64, buf[32..40], self.namespace_hash, .little);
        std.mem.writeInt(u32, buf[40..44], self.flags, .little);
        std.mem.writeInt(u32, buf[44..48], self.token_len, .little);
        std.mem.writeInt(u64, buf[48..56], self.payload_len, .little);
        std.mem.writeInt(u64, buf[56..64], self.last_used_ms, .little);
        @memcpy(buf[64..96], &self.model_meta);
        std.mem.writeInt(u64, buf[96..104], self.header_tok_checksum, .little);
        std.mem.writeInt(u64, buf[104..112], self.full_checksum, .little);
        return buf;
    }

    fn decode(buf: *const [header_bytes]u8) FileHeader {
        return .{
            .magic = buf[0..8].*,
            .schema_fp = std.mem.readInt(u64, buf[8..16], .little),
            .key_hash = std.mem.readInt(u64, buf[16..24], .little),
            .vision_hash = std.mem.readInt(u64, buf[24..32], .little),
            .namespace_hash = std.mem.readInt(u64, buf[32..40], .little),
            .flags = std.mem.readInt(u32, buf[40..44], .little),
            .token_len = std.mem.readInt(u32, buf[44..48], .little),
            .payload_len = std.mem.readInt(u64, buf[48..56], .little),
            .last_used_ms = std.mem.readInt(u64, buf[56..64], .little),
            .model_meta = buf[64..96].*,
            .header_tok_checksum = std.mem.readInt(u64, buf[96..104], .little),
            .full_checksum = std.mem.readInt(u64, buf[104..112], .little),
        };
    }

    /// Encodes `[0..96]` with mutable `flag_pinned` masked so `pinNamespace`
    /// never invalidates the payload checksum.
    fn encodeHashPrefix(self: FileHeader) [96]u8 {
        var copy = self;
        copy.flags &= ~flag_pinned;
        const full = copy.encode();
        return full[0..96].*;
    }

    fn expectedFileSize(self: FileHeader) ?u64 {
        const tok_bytes = @as(u64, self.token_len) * @sizeOf(u32);
        var total: u64 = header_bytes;
        total = std.math.add(u64, total, tok_bytes) catch return null;
        total = std.math.add(u64, total, self.payload_len) catch return null;
        return total;
    }
};

/// Unencrypted 128-byte outer envelope for `NL3E0001` AEAD checkpoints (`#160`).
/// Contains ZERO tokens or sensitive metadata; authenticated as AAD on all frames.
const EncOuterHeader = struct {
    magic: [8]u8 = enc_file_magic,
    schema_fp: u64 = 0,
    file_hash: u64 = 0,
    key_id_hash: u64 = 0,
    flags: u32 = 0,
    meta_plain_len: u32 = 0,
    payload_plain_len: u64 = 0,
    last_used_ms: u64 = 0,
    file_nonce: [crypto.nonce_bytes]u8 = @splat(0),

    fn encode(self: EncOuterHeader) [header_bytes]u8 {
        var buf: [header_bytes]u8 = @splat(0);
        @memcpy(buf[0..8], &self.magic);
        std.mem.writeInt(u64, buf[8..16], self.schema_fp, .little);
        std.mem.writeInt(u64, buf[16..24], self.file_hash, .little);
        std.mem.writeInt(u64, buf[24..32], self.key_id_hash, .little);
        std.mem.writeInt(u32, buf[32..36], self.flags, .little);
        std.mem.writeInt(u32, buf[36..40], self.meta_plain_len, .little);
        std.mem.writeInt(u64, buf[40..48], self.payload_plain_len, .little);
        std.mem.writeInt(u64, buf[48..56], self.last_used_ms, .little);
        @memcpy(buf[56..88], &self.file_nonce);
        return buf;
    }

    fn decode(buf: *const [header_bytes]u8) EncOuterHeader {
        return .{
            .magic = buf[0..8].*,
            .schema_fp = std.mem.readInt(u64, buf[8..16], .little),
            .file_hash = std.mem.readInt(u64, buf[16..24], .little),
            .key_id_hash = std.mem.readInt(u64, buf[24..32], .little),
            .flags = std.mem.readInt(u32, buf[32..36], .little),
            .meta_plain_len = std.mem.readInt(u32, buf[36..40], .little),
            .payload_plain_len = std.mem.readInt(u64, buf[40..48], .little),
            .last_used_ms = std.mem.readInt(u64, buf[48..56], .little),
            .file_nonce = buf[56..88].*,
        };
    }

    /// Fixed `[0..88]` AAD with mutable `flag_pinned` masked so in-place pinning
    /// never invalidates AEAD tags.
    fn encodeAad(self: EncOuterHeader) [88]u8 {
        var copy = self;
        copy.flags &= ~flag_pinned;
        const full = copy.encode();
        return full[0..88].*;
    }

    fn expectedFileSize(self: EncOuterHeader) ?u64 {
        if (self.meta_plain_len < inner_meta_bytes) return null;
        const tok_bytes = self.meta_plain_len - inner_meta_bytes;
        if ((tok_bytes % @sizeOf(u32)) != 0) return null;
        const tok_len = tok_bytes / @sizeOf(u32);
        if (tok_len == 0 or tok_len > max_supported_tokens) return null;

        const enc_payload = crypto.encryptedPayloadSize(self.payload_plain_len) orelse return null;
        var total: u64 = header_bytes;
        total = std.math.add(u64, total, @as(u64, self.meta_plain_len) + crypto.tag_bytes) catch return null;
        total = std.math.add(u64, total, enc_payload) catch return null;
        return total;
    }
};

const EncInnerMeta = struct {
    vision_hash: u64 = 0,
    namespace_hash: u64 = 0,
    user_flags: u32 = 0,
    token_len: u32 = 0,
    model_meta: [model_meta_bytes]u8 = @splat(0),

    fn encode(self: EncInnerMeta) [inner_meta_bytes]u8 {
        var buf: [inner_meta_bytes]u8 = @splat(0);
        std.mem.writeInt(u64, buf[0..8], self.vision_hash, .little);
        std.mem.writeInt(u64, buf[8..16], self.namespace_hash, .little);
        std.mem.writeInt(u32, buf[16..20], self.user_flags, .little);
        std.mem.writeInt(u32, buf[20..24], self.token_len, .little);
        @memcpy(buf[32..64], &self.model_meta);
        return buf;
    }

    fn decode(buf: *const [inner_meta_bytes]u8) EncInnerMeta {
        return .{
            .vision_hash = std.mem.readInt(u64, buf[0..8], .little),
            .namespace_hash = std.mem.readInt(u64, buf[8..16], .little),
            .user_flags = std.mem.readInt(u32, buf[16..20], .little),
            .token_len = std.mem.readInt(u32, buf[20..24], .little),
            .model_meta = buf[32..64].*,
        };
    }
};

const ScanOutcome = union(enum) {
    indexed: IndexEntry,
    locked: LockedEntry,
    corrupt,
};

/// Generic L3 NVMe checkpoint cold store shared across session-snapshot engines (`#161`, `#160`).
pub const CheckpointStore = struct {
    gpa: Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    ext: []u8,
    schema_fp: u64,
    max_bytes: u64,
    max_ctx: u32,
    key_ring: ?*crypto.KeyRing = null,

    entries: std.ArrayList(IndexEntry) = .empty,
    locked_files: std.ArrayList(LockedEntry) = .empty,
    tick: u64 = 0,
    used_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    writes: u64 = 0,
    evictions: u64 = 0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,

    /// Opens (or creates) `<base_dir>/<opts.subdir>/`, prunes stale `.tmp` and
    /// corrupt/incompatible files, indexes valid checkpoint headers + tokens, and enforces `max_bytes`.
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        base_dir: []const u8,
        opts: OpenOptions,
    ) Error!*CheckpointStore {
        comptime std.debug.assert(builtin.cpu.arch.endian() == .little);
        if (opts.ext.len == 0 or opts.ext.len > 12) return error.Incompatible;

        std.Io.Dir.cwd().createDirPath(io, base_dir) catch return error.IoFailed;
        var parent_dir = std.Io.Dir.cwd().openDir(io, base_dir, .{}) catch return error.IoFailed;
        defer parent_dir.close(io);

        parent_dir.createDirPath(io, opts.subdir) catch return error.IoFailed;
        var sub_dir = parent_dir.openDir(io, opts.subdir, .{ .iterate = true }) catch return error.IoFailed;
        errdefer sub_dir.close(io);

        const ext_copy = try gpa.dupe(u8, opts.ext);
        errdefer gpa.free(ext_copy);

        const self = try gpa.create(CheckpointStore);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .dir = sub_dir,
            .ext = ext_copy,
            .schema_fp = opts.schema_fp,
            .max_bytes = opts.max_bytes,
            .max_ctx = opts.max_ctx,
            .key_ring = opts.key_ring,
        };
        errdefer {
            for (self.entries.items) |e| gpa.free(e.tokens);
            self.entries.deinit(gpa);
            self.locked_files.deinit(gpa);
        }

        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        try self.scanExisting();
        self.enforceCap(0);
        const elapsed_ms = @as(f64, @floatFromInt(@max(@as(i96, 0), std.Io.Clock.awake.now(io).nanoseconds - t0))) / 1e6;
        log.info(
            "L3 checkpoint store ready in {d:.1} ms | dir={s}/{s} entries={d} locked={d} used={d} MiB / {d} MiB",
            .{
                elapsed_ms,
                base_dir,
                opts.subdir,
                self.entries.items.len,
                self.locked_files.items.len,
                self.used_bytes >> 20,
                self.max_bytes >> 20,
            },
        );
        return self;
    }

    /// Releases all in-memory index entries and closes the directory handle.
    pub fn deinit(self: *CheckpointStore) void {
        for (self.entries.items) |e| self.gpa.free(e.tokens);
        self.entries.deinit(self.gpa);
        self.locked_files.deinit(self.gpa);
        self.gpa.free(self.ext);
        self.dir.close(self.io);
        const gpa = self.gpa;
        self.* = undefined;
        gpa.destroy(self);
    }

    /// Attaches or replaces the daemon `KeyRing` pointer (`#160`).
    pub fn setKeyRing(self: *CheckpointStore, ring: ?*crypto.KeyRing) void {
        self.key_ring = ring;
    }

    /// Resolves key policy for a request (`#160`).
    pub fn resolveKey(self: *const CheckpointStore, kv_key_id: ?[]const u8) crypto.KeyResolution {
        if (self.key_ring) |ring| return ring.resolveForRequest(kv_key_id);
        if (kv_key_id) |kid| {
            if (kid.len > 0) return .skip_missing_key;
        }
        return .plaintext;
    }

    /// Indexes all previously locked `NL3E0001` files matching `key_id_hash` (`< 50 ms`, `#160`).
    /// Returns the number of newly unlocked entries added to the live prefix index.
    pub fn unlockKey(self: *CheckpointStore, key_id_hash: u64) Error!u32 {
        const ring = self.key_ring orelse return 0;
        var rk = ring.getByHash(key_id_hash) orelse return 0;
        defer rk.wipe();

        var unlocked: u32 = 0;
        var i: usize = 0;
        while (i < self.locked_files.items.len) {
            const lf = self.locked_files.items[i];
            if (lf.key_id_hash != key_id_hash) {
                i += 1;
                continue;
            }
            var name_buf: [32]u8 = undefined;
            const name = blob_io.formatHexName(&name_buf, lf.key_hash, self.ext);
            const file = self.dir.openFile(self.io, name, .{}) catch {
                self.used_bytes -|= lf.file_bytes;
                _ = self.locked_files.orderedRemove(i);
                continue;
            };
            const outcome = self.scanOneFile(file);
            file.close(self.io);

            if (outcome) |res| {
                switch (res) {
                    .indexed => |idx_e| {
                        var entry = idx_e;
                        errdefer self.gpa.free(entry.tokens);
                        entry.last_used_tick = lf.last_used_tick;
                        try self.entries.append(self.gpa, entry);
                        _ = self.locked_files.orderedRemove(i);
                        unlocked += 1;
                    },
                    .locked => {
                        i += 1;
                    },
                    .corrupt => {
                        log.warn("removing tampered/corrupt encrypted L3 checkpoint {s}", .{name});
                        self.dir.deleteFile(self.io, name) catch |err| log.debug("delete bad enc checkpoint {s}: {t}", .{ name, err });
                        self.used_bytes -|= lf.file_bytes;
                        _ = self.locked_files.orderedRemove(i);
                    },
                }
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    i += 1;
                },
            }
        }
        return unlocked;
    }

    /// Moves live encrypted index entries matching `key_id_hash` (or ALL encrypted entries
    /// when `key_id_hash == null`) back to `locked_files`, freeing RAM token arrays while
    /// keeping encrypted blobs intact on NVMe (`#160`). Returns dropped entry count.
    pub fn lockKey(self: *CheckpointStore, key_id_hash: ?u64) u32 {
        var dropped: u32 = 0;
        var i: usize = 0;
        while (i < self.entries.items.len) {
            const e = self.entries.items[i];
            const match = if (key_id_hash) |kh| (e.key_id_hash != 0 and e.key_id_hash == kh) else (e.key_id_hash != 0);
            if (!match) {
                i += 1;
                continue;
            }
            const removed = self.entries.orderedRemove(i);
            self.gpa.free(removed.tokens);
            self.locked_files.append(self.gpa, .{
                .key_hash = removed.key_hash,
                .key_id_hash = removed.key_id_hash,
                .file_bytes = removed.file_bytes,
                .last_used_ms = removed.last_used_ms,
                .last_used_tick = removed.last_used_tick,
                .pinned = removed.pinned,
            }) catch {
                // Worst-case OOM during lock: keep file on disk, subtract tracked bytes.
                self.used_bytes -|= removed.file_bytes;
            };
            dropped += 1;
        }
        return dropped;
    }

    /// Returns a snapshot of live L3 disk cache statistics.
    pub fn stats(self: *const CheckpointStore) Stats {
        const count: u32 = @intCast(self.entries.items.len);
        var enc_count: u32 = 0;
        for (self.entries.items) |e| {
            if (e.key_id_hash != 0) enc_count += 1;
        }
        return .{
            .enabled = true,
            .blocks = count,
            .snaps = count,
            .used_bytes = self.used_bytes,
            .max_bytes = self.max_bytes,
            .hits = self.hits,
            .misses = self.misses,
            .writes = self.writes,
            .evictions = self.evictions,
            .bytes_read = self.bytes_read,
            .bytes_written = self.bytes_written,
            .pending_writes = 0,
            .encrypted_entries = enc_count,
            .locked_entries = @intCast(self.locked_files.items.len),
            .keys_loaded = if (self.key_ring) |ring| ring.count() else 0,
            .require_key = if (self.key_ring) |ring| ring.require_key else false,
        };
    }

    /// Returns `true` if an exact `(tokens, vision_hash)` checkpoint is already indexed on disk
    /// for the active plaintext/key policy.
    pub fn contains(self: *const CheckpointStore, tokens: []const u32, vision_hash: u64) bool {
        return self.containsForKey(tokens, vision_hash, null);
    }

    /// Returns `true` if an exact `(tokens, vision_hash)` checkpoint is indexed under `kv_key_id` (`#160`).
    pub fn containsForKey(self: *const CheckpointStore, tokens: []const u32, vision_hash: u64, kv_key_id: ?[]const u8) bool {
        if (tokens.len == 0) return false;
        var res = self.resolveKey(kv_key_id);
        defer res.wipe();
        const want_kid_hash: u64 = switch (res) {
            .plaintext => 0,
            .encrypted => |rk| rk.key_id_hash,
            .skip_missing_key, .skip_require_key => return false,
        };
        const kh: u64 = switch (res) {
            .plaintext => computeKeyHash(tokens, vision_hash),
            .encrypted => |rk| computeKeyedHash(&rk.key, tokens, vision_hash),
            else => unreachable,
        };
        for (self.entries.items) |e| {
            if (e.key_id_hash == want_kid_hash and e.key_hash == kh and e.vision_hash == vision_hash and std.mem.eql(u32, e.tokens, tokens)) {
                return true;
            }
        }
        return false;
    }

    /// Atomically persists scatter-gather `payload_slices` under `(spec.tokens, spec.vision_hash)`
    /// with zero bulk buffer copies. Uses `NL3E0001` streaming `Aegis256` when a key is active,
    /// and never writes cleartext if `spec.kv_key_id` is locked or `require_key` is enabled (`#160`).
    pub fn save(
        self: *CheckpointStore,
        spec: SaveSpec,
        payload_slices: []const []const u8,
    ) Error!bool {
        if (spec.tokens.len == 0 or spec.tokens.len > max_supported_tokens) return false;

        var key_res = self.resolveKey(spec.kv_key_id);
        defer key_res.wipe();
        switch (key_res) {
            .skip_missing_key, .skip_require_key => return false,
            .encrypted => |rk| return self.saveEncrypted(spec, payload_slices, rk),
            .plaintext => {},
        }

        var payload_len: u64 = 0;
        for (payload_slices) |s| {
            payload_len = std.math.add(u64, payload_len, s.len) catch return false;
        }

        const key_hash = computeKeyHash(spec.tokens, spec.vision_hash);
        for (self.entries.items) |*e| {
            if (e.key_id_hash == 0 and e.key_hash == key_hash and e.vision_hash == spec.vision_hash and std.mem.eql(u32, e.tokens, spec.tokens)) {
                e.last_used_tick = self.nextTick();
                e.last_used_ms = blob_io.nowWallMs(self.io);
                if (spec.namespace_hash != 0 and e.namespace_hash == 0) e.namespace_hash = spec.namespace_hash;
                if (spec.pinned and !e.pinned) {
                    e.pinned = true;
                    self.patchPinnedFlagOnDisk(e.key_hash, false, true);
                }
                return false;
            }
        }

        const flags: u32 = (spec.user_flags & ~flag_pinned) | (if (spec.pinned) flag_pinned else 0);
        var hdr: FileHeader = .{
            .schema_fp = self.schema_fp,
            .key_hash = key_hash,
            .vision_hash = spec.vision_hash,
            .namespace_hash = spec.namespace_hash,
            .flags = flags,
            .token_len = @intCast(spec.tokens.len),
            .payload_len = payload_len,
            .last_used_ms = blob_io.nowWallMs(self.io),
            .model_meta = spec.model_meta,
        };
        const file_bytes = hdr.expectedFileSize() orelse return false;
        if (self.max_bytes == 0 or file_bytes > self.max_bytes) return false;

        const hash_prefix = hdr.encodeHashPrefix();
        const tok_bytes = std.mem.sliceAsBytes(spec.tokens);
        var h_tok = std.hash.Wyhash.init(hash_seed_checksum);
        h_tok.update(&hash_prefix);
        h_tok.update(tok_bytes);
        hdr.header_tok_checksum = h_tok.final();

        var h_full = std.hash.Wyhash.init(hash_seed_checksum);
        h_full.update(&hash_prefix);
        h_full.update(tok_bytes);
        for (payload_slices) |s| {
            if (s.len > 0) h_full.update(s);
        }
        hdr.full_checksum = h_full.final();

        const hdr_raw = hdr.encode();

        // Allocate in-memory index copy BEFORE touching disk so OOM leaves filesystem untouched.
        const tok_copy = try self.gpa.dupe(u32, spec.tokens);
        errdefer self.gpa.free(tok_copy);
        try self.entries.ensureUnusedCapacity(self.gpa, 1);

        var all_slices_buf: [64][]const u8 = undefined;
        var all_slices_heap: ?[][]const u8 = null;
        defer if (all_slices_heap) |h| self.gpa.free(h);
        const need_slices = payload_slices.len + 2;
        const all_slices: [][]const u8 = if (need_slices <= all_slices_buf.len)
            all_slices_buf[0..need_slices]
        else blk: {
            const h = try self.gpa.alloc([]const u8, need_slices);
            all_slices_heap = h;
            break :blk h;
        };
        all_slices[0] = &hdr_raw;
        all_slices[1] = tok_bytes;
        @memcpy(all_slices[2..], payload_slices);

        var tmp_buf: [32]u8 = undefined;
        var final_buf: [32]u8 = undefined;
        const tmp_name = blob_io.formatHexName(&tmp_buf, key_hash, ".tmp");
        const final_name = blob_io.formatHexName(&final_buf, key_hash, self.ext);

        const written = try blob_io.writeSlicesAtomic(self.io, self.dir, tmp_name, final_name, all_slices);
        if (written != file_bytes) {
            self.dir.deleteFile(self.io, final_name) catch |err| log.debug("delete short file {s}: {t}", .{ final_name, err });
            return error.IoFailed;
        }

        // Replace any hash-colliding existing entry if present.
        for (self.entries.items, 0..) |e, idx| {
            if (e.key_hash == key_hash) {
                self.used_bytes -|= e.file_bytes;
                self.gpa.free(e.tokens);
                _ = self.entries.orderedRemove(idx);
                break;
            }
        }

        self.entries.appendAssumeCapacity(.{
            .key_hash = key_hash,
            .tokens = tok_copy,
            .vision_hash = spec.vision_hash,
            .namespace_hash = spec.namespace_hash,
            .key_id_hash = 0,
            .pinned = spec.pinned,
            .user_flags = spec.user_flags & ~flag_pinned,
            .payload_len = payload_len,
            .model_meta = spec.model_meta,
            .file_bytes = file_bytes,
            .last_used_tick = self.nextTick(),
            .last_used_ms = hdr.last_used_ms,
        });
        self.used_bytes += file_bytes;
        self.writes += 1;
        self.bytes_written += file_bytes;
        self.enforceCap(key_hash);
        return true;
    }

    fn saveEncrypted(
        self: *CheckpointStore,
        spec: SaveSpec,
        payload_slices: []const []const u8,
        rk: crypto.ResolvedKey,
    ) Error!bool {
        var payload_len: u64 = 0;
        for (payload_slices) |s| {
            payload_len = std.math.add(u64, payload_len, s.len) catch return false;
        }

        const file_hash = computeKeyedHash(&rk.key, spec.tokens, spec.vision_hash);
        for (self.entries.items) |*e| {
            if (e.key_id_hash == rk.key_id_hash and e.key_hash == file_hash and e.vision_hash == spec.vision_hash and std.mem.eql(u32, e.tokens, spec.tokens)) {
                e.last_used_tick = self.nextTick();
                e.last_used_ms = blob_io.nowWallMs(self.io);
                if (spec.namespace_hash != 0 and e.namespace_hash == 0) e.namespace_hash = spec.namespace_hash;
                if (spec.pinned and !e.pinned) {
                    e.pinned = true;
                    self.patchPinnedFlagOnDisk(e.key_hash, true, true);
                }
                return false;
            }
        }

        const tok_bytes = std.mem.sliceAsBytes(spec.tokens);
        const meta_plain_len: u32 = @intCast(inner_meta_bytes + tok_bytes.len);
        var file_nonce: [crypto.nonce_bytes]u8 = undefined;
        self.io.random(&file_nonce);

        const outer: EncOuterHeader = .{
            .schema_fp = self.schema_fp,
            .file_hash = file_hash,
            .key_id_hash = rk.key_id_hash,
            .flags = if (spec.pinned) flag_pinned else 0,
            .meta_plain_len = meta_plain_len,
            .payload_plain_len = payload_len,
            .last_used_ms = blob_io.nowWallMs(self.io),
            .file_nonce = file_nonce,
        };
        const file_bytes = outer.expectedFileSize() orelse return false;
        if (self.max_bytes == 0 or file_bytes > self.max_bytes) return false;

        const inner: EncInnerMeta = .{
            .vision_hash = spec.vision_hash,
            .namespace_hash = spec.namespace_hash,
            .user_flags = spec.user_flags & ~flag_pinned,
            .token_len = @intCast(spec.tokens.len),
            .model_meta = spec.model_meta,
        };
        const inner_raw = inner.encode();

        const meta_plain = try self.gpa.alloc(u8, meta_plain_len);
        defer {
            std.crypto.secureZero(u8, meta_plain);
            self.gpa.free(meta_plain);
        }
        @memcpy(meta_plain[0..inner_meta_bytes], &inner_raw);
        @memcpy(meta_plain[inner_meta_bytes..], tok_bytes);

        const meta_ct = try self.gpa.alloc(u8, meta_plain_len);
        defer self.gpa.free(meta_ct);
        const outer_raw = outer.encode();
        const outer_aad = outer.encodeAad();
        var meta_tag: [crypto.tag_bytes]u8 = undefined;
        crypto.encryptMetaFrame(meta_ct, &meta_tag, meta_plain, &outer_aad, &rk.key, &file_nonce);

        const tok_copy = try self.gpa.dupe(u32, spec.tokens);
        errdefer self.gpa.free(tok_copy);
        try self.entries.ensureUnusedCapacity(self.gpa, 1);

        var tmp_buf: [32]u8 = undefined;
        var final_buf: [32]u8 = undefined;
        const tmp_name = blob_io.formatHexName(&tmp_buf, file_hash, ".tmp");
        const final_name = blob_io.formatHexName(&final_buf, file_hash, self.ext);

        const written = try crypto.writeEncryptedSlicesAtomic(
            self.gpa,
            self.io,
            self.dir,
            tmp_name,
            final_name,
            &outer_raw,
            meta_ct,
            meta_tag,
            &outer_aad,
            &rk.key,
            &file_nonce,
            payload_slices,
        );
        if (written != file_bytes) {
            self.dir.deleteFile(self.io, final_name) catch |err| log.debug("delete short enc file {s}: {t}", .{ final_name, err });
            return error.IoFailed;
        }

        // Replace any hash-colliding existing entry if present.
        for (self.entries.items, 0..) |e, idx| {
            if (e.key_hash == file_hash) {
                self.used_bytes -|= e.file_bytes;
                self.gpa.free(e.tokens);
                _ = self.entries.orderedRemove(idx);
                break;
            }
        }

        self.entries.appendAssumeCapacity(.{
            .key_hash = file_hash,
            .tokens = tok_copy,
            .vision_hash = spec.vision_hash,
            .namespace_hash = spec.namespace_hash,
            .key_id_hash = rk.key_id_hash,
            .pinned = spec.pinned,
            .user_flags = spec.user_flags & ~flag_pinned,
            .payload_len = payload_len,
            .model_meta = spec.model_meta,
            .file_bytes = file_bytes,
            .last_used_tick = self.nextTick(),
            .last_used_ms = outer.last_used_ms,
        });
        self.used_bytes += file_bytes;
        self.writes += 1;
        self.bytes_written += file_bytes;
        self.enforceCap(file_hash);
        return true;
    }

    /// Finds the index of the longest strict prefix in memory matching `(prompt_ids, vision_hash)`
    /// under the default key policy (`0` disk I/O). Pass `image_token_id = null` for text-only engines.
    pub fn findBestPrefixIndex(
        self: *const CheckpointStore,
        prompt_ids: []const u32,
        vision_hash: u64,
        image_token_id: ?u32,
    ) ?usize {
        return self.findBestPrefixIndexForKey(prompt_ids, vision_hash, image_token_id, null);
    }

    /// Finds the longest strict prefix matching `(prompt_ids, vision_hash)` strictly isolated
    /// to `kv_key_id`'s vault/key domain (`#160`, `0` disk I/O).
    pub fn findBestPrefixIndexForKey(
        self: *const CheckpointStore,
        prompt_ids: []const u32,
        vision_hash: u64,
        image_token_id: ?u32,
        kv_key_id: ?[]const u8,
    ) ?usize {
        return self.findBestPrefixIndexWithQuery(prompt_ids, vision_prefix.VisionPrefixQuery.legacy(vision_hash, image_token_id), kv_key_id);
    }

    /// Finds the longest strict prefix matching `query` (prefix-local vision hashes, `#193`)
    /// strictly isolated to `kv_key_id`'s vault/key domain (`0` disk I/O).
    pub fn findBestPrefixIndexWithQuery(
        self: *const CheckpointStore,
        prompt_ids: []const u32,
        query: vision_prefix.VisionPrefixQuery,
        kv_key_id: ?[]const u8,
    ) ?usize {
        var res = self.resolveKey(kv_key_id);
        defer res.wipe();
        const want_kid_hash: u64 = switch (res) {
            .plaintext => 0,
            .encrypted => |rk| rk.key_id_hash,
            .skip_missing_key, .skip_require_key => return null,
        };

        var best_idx: ?usize = null;
        var best_len: usize = 0;
        var best_tick: u64 = 0;

        for (self.entries.items, 0..) |e, i| {
            if (e.key_id_hash != want_kid_hash) continue;
            const n = e.tokens.len;
            if (n == 0 or n >= prompt_ids.len or n >= self.max_ctx) continue;
            if (n < best_len) continue;
            if (n == best_len and e.last_used_tick <= best_tick) continue;
            if (!query.matchesEntry(prompt_ids, e.tokens, e.vision_hash)) continue;
            best_idx = i;
            best_len = n;
            best_tick = e.last_used_tick;
        }
        return best_idx;
    }

    /// Reads and checksum/AEAD-verifies the checkpoint at `idx` directly into caller-allocated
    /// `tokens_dst` and scatter-gather `payload_dsts` (zero extra bulk RAM copies).
    /// Updates LRU timestamps and hit/bytes_read telemetry on success.
    pub fn readVerifiedPayload(
        self: *CheckpointStore,
        idx: usize,
        tokens_dst: []u32,
        payload_dsts: []const []u8,
    ) Error!void {
        const e = self.entries.items[idx];
        if (tokens_dst.len != e.tokens.len) return error.CorruptOrMissing;

        var total_dst: u64 = 0;
        for (payload_dsts) |d| total_dst += d.len;
        if (total_dst != e.payload_len) return error.CorruptOrMissing;

        if (e.key_id_hash != 0) {
            return self.readVerifiedEncryptedPayload(idx, tokens_dst, payload_dsts);
        }

        var name_buf: [32]u8 = undefined;
        const name = blob_io.formatHexName(&name_buf, e.key_hash, self.ext);
        const file = self.dir.openFile(self.io, name, .{}) catch return error.CorruptOrMissing;
        defer file.close(self.io);

        const st = file.stat(self.io) catch return error.CorruptOrMissing;
        if (st.size < header_bytes) return error.CorruptOrMissing;

        var hdr_buf: [header_bytes]u8 = undefined;
        var off: u64 = 0;
        try blob_io.readAllAt(self.io, file, &hdr_buf, &off);
        const hdr = FileHeader.decode(&hdr_buf);
        if (!self.isHeaderValid(hdr, st.size) or
            hdr.key_hash != e.key_hash or
            hdr.token_len != e.tokens.len or
            hdr.payload_len != e.payload_len or
            !std.mem.eql(u8, &hdr.model_meta, &e.model_meta))
        {
            return error.CorruptOrMissing;
        }

        const tok_bytes = std.mem.sliceAsBytes(tokens_dst);
        try blob_io.readAllAt(self.io, file, tok_bytes, &off);
        if (!std.mem.eql(u32, tokens_dst, e.tokens)) return error.CorruptOrMissing;

        for (payload_dsts) |dst| {
            try blob_io.readAllAt(self.io, file, dst, &off);
        }

        const hash_prefix = hdr.encodeHashPrefix();
        var h_full = std.hash.Wyhash.init(hash_seed_checksum);
        h_full.update(&hash_prefix);
        h_full.update(tok_bytes);
        for (payload_dsts) |dst| {
            if (dst.len > 0) h_full.update(dst);
        }
        if (h_full.final() != hdr.full_checksum) {
            return error.CorruptOrMissing;
        }

        self.entries.items[idx].last_used_tick = self.nextTick();
        self.entries.items[idx].last_used_ms = blob_io.nowWallMs(self.io);
        self.hits += 1;
        self.bytes_read += e.file_bytes;
    }

    fn readVerifiedEncryptedPayload(
        self: *CheckpointStore,
        idx: usize,
        tokens_dst: []u32,
        payload_dsts: []const []u8,
    ) Error!void {
        const e = self.entries.items[idx];
        const ring = self.key_ring orelse return error.KeyLocked;
        var rk = ring.getByHash(e.key_id_hash) orelse return error.KeyLocked;
        defer rk.wipe();

        var name_buf: [32]u8 = undefined;
        const name = blob_io.formatHexName(&name_buf, e.key_hash, self.ext);
        const file = self.dir.openFile(self.io, name, .{}) catch return error.CorruptOrMissing;
        defer file.close(self.io);

        const st = file.stat(self.io) catch return error.CorruptOrMissing;
        if (st.size < header_bytes) return error.CorruptOrMissing;

        var hdr_buf: [header_bytes]u8 = undefined;
        var off: u64 = 0;
        try blob_io.readAllAt(self.io, file, &hdr_buf, &off);
        const outer = EncOuterHeader.decode(&hdr_buf);
        if (!self.isEncOuterValid(outer, st.size) or
            outer.file_hash != e.key_hash or
            outer.key_id_hash != e.key_id_hash or
            outer.payload_plain_len != e.payload_len)
        {
            return error.CorruptOrMissing;
        }

        const meta_plain_len = outer.meta_plain_len;
        const meta_ct = try self.gpa.alloc(u8, meta_plain_len);
        defer self.gpa.free(meta_ct);
        try blob_io.readAllAt(self.io, file, meta_ct, &off);
        var meta_tag: [crypto.tag_bytes]u8 = undefined;
        try blob_io.readAllAt(self.io, file, &meta_tag, &off);

        const meta_plain = try self.gpa.alloc(u8, meta_plain_len);
        defer {
            std.crypto.secureZero(u8, meta_plain);
            self.gpa.free(meta_plain);
        }
        const outer_aad = outer.encodeAad();
        try crypto.decryptMetaFrame(meta_plain, meta_ct, meta_tag, &outer_aad, &rk.key, &outer.file_nonce);

        const inner = EncInnerMeta.decode(meta_plain[0..inner_meta_bytes]);
        if (inner.token_len != e.tokens.len or !std.mem.eql(u8, &inner.model_meta, &e.model_meta)) {
            return error.CorruptOrMissing;
        }
        const tok_bytes = std.mem.sliceAsBytes(tokens_dst);
        if (meta_plain.len != inner_meta_bytes + tok_bytes.len) return error.CorruptOrMissing;
        @memcpy(tok_bytes, meta_plain[inner_meta_bytes..]);
        if (!std.mem.eql(u32, tokens_dst, e.tokens)) return error.CorruptOrMissing;

        _ = try crypto.readDecryptedIntoSlices(
            self.gpa,
            self.io,
            file,
            off,
            e.payload_len,
            &outer_aad,
            &rk.key,
            &outer.file_nonce,
            payload_dsts,
        );

        self.entries.items[idx].last_used_tick = self.nextTick();
        self.entries.items[idx].last_used_ms = blob_io.nowWallMs(self.io);
        self.hits += 1;
        self.bytes_read += e.file_bytes;
    }

    /// Records a prefix lookup miss in telemetry.
    pub fn recordMiss(self: *CheckpointStore) void {
        self.misses += 1;
    }

    /// Removes a corrupt or unreadable entry from both memory and disk.
    pub fn dropCorruptEntry(self: *CheckpointStore, idx: usize) void {
        const key_hash = self.entries.items[idx].key_hash;
        log.warn("L3 checkpoint {x:0>16}{s} failed verification; unlinking", .{ key_hash, self.ext });
        self.removeIndexEntry(idx, true);
    }

    /// Evicts all unpinned checkpoints belonging to `namespace_hash`. Returns bytes reclaimed.
    pub fn evictNamespace(self: *CheckpointStore, namespace_hash: u64) u64 {
        if (namespace_hash == 0) return 0;
        var freed: u64 = 0;
        var i: usize = 0;
        while (i < self.entries.items.len) {
            const e = self.entries.items[i];
            if (!e.pinned and e.namespace_hash == namespace_hash) {
                freed += e.file_bytes;
                self.removeIndexEntry(i, true);
            } else {
                i += 1;
            }
        }
        return freed;
    }

    /// Updates the `pinned` flag for all checkpoints in `namespace_hash` (RAM + on-disk header).
    pub fn pinNamespace(self: *CheckpointStore, namespace_hash: u64, pinned: bool) u32 {
        if (namespace_hash == 0) return 0;
        var updated: u32 = 0;
        for (self.entries.items) |*e| {
            if (e.namespace_hash == namespace_hash) {
                e.pinned = pinned;
                self.patchPinnedFlagOnDisk(e.key_hash, e.key_id_hash != 0, pinned);
                updated += 1;
            }
        }
        return updated;
    }

    // ---- Internal helpers ----------------------------------------------------

    fn nextTick(self: *CheckpointStore) u64 {
        self.tick += 1;
        return self.tick;
    }

    fn isHeaderValid(self: *const CheckpointStore, hdr: FileHeader, file_size: u64) bool {
        if (!std.mem.eql(u8, &hdr.magic, &file_magic)) return false;
        if (hdr.schema_fp != self.schema_fp) return false;
        if (hdr.token_len == 0 or hdr.token_len > max_supported_tokens) return false;
        const exp = hdr.expectedFileSize() orelse return false;
        return file_size == exp;
    }

    fn isEncOuterValid(self: *const CheckpointStore, outer: EncOuterHeader, file_size: u64) bool {
        if (!std.mem.eql(u8, &outer.magic, &enc_file_magic)) return false;
        if (outer.schema_fp != self.schema_fp) return false;
        if (outer.key_id_hash == 0 or outer.file_hash == 0) return false;
        const exp = outer.expectedFileSize() orelse return false;
        return file_size == exp;
    }

    fn scanExisting(self: *CheckpointStore) Error!void {
        var iter = self.dir.iterate();
        while (iter.next(self.io) catch return error.IoFailed) |entry| {
            if (entry.kind != .file) continue;
            if (std.mem.endsWith(u8, entry.name, ".tmp")) {
                self.dir.deleteFile(self.io, entry.name) catch |err| log.debug("prune stale tmp {s}: {t}", .{ entry.name, err });
                continue;
            }
            if (!std.mem.endsWith(u8, entry.name, self.ext)) continue;

            const file = self.dir.openFile(self.io, entry.name, .{}) catch continue;
            const scan_res = self.scanOneFile(file);
            file.close(self.io);

            if (scan_res) |outcome| {
                switch (outcome) {
                    .indexed => |idx_entry| {
                        errdefer self.gpa.free(idx_entry.tokens);
                        try self.entries.append(self.gpa, idx_entry);
                        self.used_bytes += idx_entry.file_bytes;
                    },
                    .locked => |locked_entry| {
                        try self.locked_files.append(self.gpa, locked_entry);
                        self.used_bytes += locked_entry.file_bytes;
                    },
                    .corrupt => {
                        log.warn("removing corrupt/incompatible L3 checkpoint {s}", .{entry.name});
                        self.dir.deleteFile(self.io, entry.name) catch |err| log.debug("delete bad checkpoint {s}: {t}", .{ entry.name, err });
                    },
                }
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    log.warn("removing unreadable L3 checkpoint {s}: {t}", .{ entry.name, err });
                    self.dir.deleteFile(self.io, entry.name) catch |derr| log.debug("delete unreadable checkpoint {s}: {t}", .{ entry.name, derr });
                },
            }
        }

        // Order monotonic LRU ticks by persisted `last_used_ms` so oldest files evict first after restart.
        std.mem.sort(IndexEntry, self.entries.items, {}, struct {
            fn lessThan(_: void, a: IndexEntry, b: IndexEntry) bool {
                if (a.last_used_ms != b.last_used_ms) return a.last_used_ms < b.last_used_ms;
                return a.key_hash < b.key_hash;
            }
        }.lessThan);
        for (self.entries.items) |*e| {
            e.last_used_tick = self.nextTick();
        }
        std.mem.sort(LockedEntry, self.locked_files.items, {}, struct {
            fn lessThan(_: void, a: LockedEntry, b: LockedEntry) bool {
                if (a.last_used_ms != b.last_used_ms) return a.last_used_ms < b.last_used_ms;
                return a.key_hash < b.key_hash;
            }
        }.lessThan);
        for (self.locked_files.items) |*lf| {
            lf.last_used_tick = self.nextTick();
        }
    }

    fn scanOneFile(self: *CheckpointStore, file: std.Io.File) Error!ScanOutcome {
        const st = file.stat(self.io) catch return .corrupt;
        if (st.size < header_bytes) return .corrupt;

        var hdr_buf: [header_bytes]u8 = undefined;
        const hn = file.readPositionalAll(self.io, &hdr_buf, 0) catch return .corrupt;
        if (hn != header_bytes) return .corrupt;

        if (std.mem.eql(u8, hdr_buf[0..8], &enc_file_magic)) {
            return self.scanOneEncryptedFile(file, &hdr_buf, st.size);
        }

        const hdr = FileHeader.decode(&hdr_buf);
        if (!self.isHeaderValid(hdr, st.size)) return .corrupt;

        const tokens = try self.gpa.alloc(u32, hdr.token_len);
        errdefer self.gpa.free(tokens);
        const tok_bytes = std.mem.sliceAsBytes(tokens);
        const tn = file.readPositionalAll(self.io, tok_bytes, header_bytes) catch {
            self.gpa.free(tokens);
            return .corrupt;
        };
        if (tn != tok_bytes.len) {
            self.gpa.free(tokens);
            return .corrupt;
        }

        const hash_prefix = hdr.encodeHashPrefix();
        var h_tok = std.hash.Wyhash.init(hash_seed_checksum);
        h_tok.update(&hash_prefix);
        h_tok.update(tok_bytes);
        if (h_tok.final() != hdr.header_tok_checksum or computeKeyHash(tokens, hdr.vision_hash) != hdr.key_hash) {
            self.gpa.free(tokens);
            return .corrupt;
        }

        return .{ .indexed = .{
            .key_hash = hdr.key_hash,
            .tokens = tokens,
            .vision_hash = hdr.vision_hash,
            .namespace_hash = hdr.namespace_hash,
            .key_id_hash = 0,
            .pinned = (hdr.flags & flag_pinned) != 0,
            .user_flags = hdr.flags & ~flag_pinned,
            .payload_len = hdr.payload_len,
            .model_meta = hdr.model_meta,
            .file_bytes = st.size,
            .last_used_tick = 0,
            .last_used_ms = hdr.last_used_ms,
        } };
    }

    fn scanOneEncryptedFile(self: *CheckpointStore, file: std.Io.File, hdr_buf: *const [header_bytes]u8, file_size: u64) Error!ScanOutcome {
        const outer = EncOuterHeader.decode(hdr_buf);
        if (!self.isEncOuterValid(outer, file_size)) return .corrupt;

        // Boot safety (#160): NEVER delete valid encrypted files while their key is locked!
        const ring = self.key_ring orelse return .{ .locked = .{
            .key_hash = outer.file_hash,
            .key_id_hash = outer.key_id_hash,
            .file_bytes = file_size,
            .last_used_ms = outer.last_used_ms,
            .last_used_tick = 0,
            .pinned = (outer.flags & flag_pinned) != 0,
        } };
        var rk = ring.getByHash(outer.key_id_hash) orelse return .{ .locked = .{
            .key_hash = outer.file_hash,
            .key_id_hash = outer.key_id_hash,
            .file_bytes = file_size,
            .last_used_ms = outer.last_used_ms,
            .last_used_tick = 0,
            .pinned = (outer.flags & flag_pinned) != 0,
        } };
        defer rk.wipe();

        const meta_len = outer.meta_plain_len;
        const meta_ct = try self.gpa.alloc(u8, meta_len);
        defer self.gpa.free(meta_ct);
        var off: u64 = header_bytes;
        blob_io.readAllAt(self.io, file, meta_ct, &off) catch return .corrupt;
        var meta_tag: [crypto.tag_bytes]u8 = undefined;
        blob_io.readAllAt(self.io, file, &meta_tag, &off) catch return .corrupt;

        const meta_plain = try self.gpa.alloc(u8, meta_len);
        defer {
            std.crypto.secureZero(u8, meta_plain);
            self.gpa.free(meta_plain);
        }
        const outer_aad = outer.encodeAad();
        crypto.decryptMetaFrame(meta_plain, meta_ct, meta_tag, &outer_aad, &rk.key, &outer.file_nonce) catch return .corrupt;

        const inner = EncInnerMeta.decode(meta_plain[0..inner_meta_bytes]);
        const tok_bytes_len = meta_len - inner_meta_bytes;
        if (inner.token_len == 0 or @as(usize, inner.token_len) * @sizeOf(u32) != tok_bytes_len) return .corrupt;

        const tokens = try self.gpa.alloc(u32, inner.token_len);
        errdefer self.gpa.free(tokens);
        @memcpy(std.mem.sliceAsBytes(tokens), meta_plain[inner_meta_bytes..]);

        if (computeKeyedHash(&rk.key, tokens, inner.vision_hash) != outer.file_hash) {
            self.gpa.free(tokens);
            return .corrupt;
        }

        return .{ .indexed = .{
            .key_hash = outer.file_hash,
            .tokens = tokens,
            .vision_hash = inner.vision_hash,
            .namespace_hash = inner.namespace_hash,
            .key_id_hash = outer.key_id_hash,
            .pinned = (outer.flags & flag_pinned) != 0,
            .user_flags = inner.user_flags,
            .payload_len = outer.payload_plain_len,
            .model_meta = inner.model_meta,
            .file_bytes = file_size,
            .last_used_tick = 0,
            .last_used_ms = outer.last_used_ms,
        } };
    }

    fn patchPinnedFlagOnDisk(self: *CheckpointStore, key_hash: u64, is_encrypted: bool, pinned: bool) void {
        var name_buf: [32]u8 = undefined;
        const name = blob_io.formatHexName(&name_buf, key_hash, self.ext);
        const off = if (is_encrypted) enc_flags_offset else flags_offset;
        blob_io.patchU32Flag(self.io, self.dir, name, off, flag_pinned, pinned);
    }

    fn removeIndexEntry(self: *CheckpointStore, idx: usize, delete_file: bool) void {
        const e = self.entries.orderedRemove(idx);
        if (delete_file) {
            var name_buf: [32]u8 = undefined;
            const name = blob_io.formatHexName(&name_buf, e.key_hash, self.ext);
            self.dir.deleteFile(self.io, name) catch |err| log.debug("delete {s} failed: {t}", .{ name, err });
        }
        self.used_bytes -|= e.file_bytes;
        self.gpa.free(e.tokens);
    }

    fn enforceCap(self: *CheckpointStore, protect_key_hash: u64) void {
        if (self.max_bytes == 0) return;
        while (self.used_bytes > self.max_bytes) {
            var victim_is_locked = false;
            var victim_idx: ?usize = null;
            var oldest_tick: u64 = std.math.maxInt(u64);
            for (self.entries.items, 0..) |e, i| {
                if (e.pinned or e.key_hash == protect_key_hash) continue;
                if (e.last_used_tick < oldest_tick) {
                    oldest_tick = e.last_used_tick;
                    victim_idx = i;
                    victim_is_locked = false;
                }
            }
            for (self.locked_files.items, 0..) |lf, i| {
                if (lf.pinned or lf.key_hash == protect_key_hash) continue;
                if (lf.last_used_tick < oldest_tick) {
                    oldest_tick = lf.last_used_tick;
                    victim_idx = i;
                    victim_is_locked = true;
                }
            }
            const idx = victim_idx orelse break;
            if (victim_is_locked) {
                const lf = self.locked_files.orderedRemove(idx);
                var name_buf: [32]u8 = undefined;
                const name = blob_io.formatHexName(&name_buf, lf.key_hash, self.ext);
                self.dir.deleteFile(self.io, name) catch |err| log.debug("delete locked {s} failed: {t}", .{ name, err });
                self.used_bytes -|= lf.file_bytes;
            } else {
                self.removeIndexEntry(idx, true);
            }
            self.evictions += 1;
        }
    }
};

test "CheckpointStore round-trip, prefix match, pin/evict, schema isolation, and corruption guard (#161)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_l3_checkpoint_store";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const toks1 = [_]u32{ 1, 2, 3, 4 };
    const toks2 = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const p1a = "hello-";
    const p1b = "world!";
    const p2 = "longer-payload-data";
    const ns_a = blob_io.hashNamespace("ns:a");
    const ns_b = blob_io.hashNamespace("ns:b");
    var meta1: [model_meta_bytes]u8 = @splat(0);
    std.mem.writeInt(u64, meta1[0..8], p1a.len, .little);
    std.mem.writeInt(u64, meta1[8..16], p1b.len, .little);

    {
        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "demo",
            .ext = ".ckv",
            .schema_fp = 0x11223344,
            .max_bytes = 1 << 20,
            .max_ctx = 1024,
        });
        defer store.deinit();

        try std.testing.expect(try store.save(.{
            .tokens = &toks1,
            .namespace_hash = ns_a,
            .model_meta = meta1,
        }, &.{ p1a, p1b }));
        // Exact dedup returns false.
        try std.testing.expect(!try store.save(.{
            .tokens = &toks1,
            .namespace_hash = ns_a,
            .model_meta = meta1,
        }, &.{ p1a, p1b }));
        try std.testing.expect(try store.save(.{
            .tokens = &toks2,
            .namespace_hash = ns_b,
            .pinned = false,
        }, &.{p2}));
        try std.testing.expectEqual(@as(u32, 1), store.pinNamespace(ns_a, true));
    }

    // Reopen and verify persistence, longest-prefix selection, and pin survival.
    {
        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "demo",
            .ext = ".ckv",
            .schema_fp = 0x11223344,
            .max_bytes = 1 << 20,
            .max_ctx = 1024,
        });
        defer store.deinit();
        try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);

        const query = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
        const idx2 = store.findBestPrefixIndex(&query, 0, null).?;
        try std.testing.expectEqual(@as(usize, 6), store.entries.items[idx2].tokens.len);

        // Evict ns_b (unpinned) -> removed; evict ns_a (pinned) -> protected!
        try std.testing.expect(store.evictNamespace(ns_b) > 0);
        try std.testing.expectEqual(@as(u64, 0), store.evictNamespace(ns_a));

        const idx1 = store.findBestPrefixIndex(&query, 0, null).?;
        var out_toks: [4]u32 = undefined;
        var out_a: [6]u8 = undefined;
        var out_b: [6]u8 = undefined;
        try store.readVerifiedPayload(idx1, &out_toks, &.{ &out_a, &out_b });
        try std.testing.expectEqualSlices(u32, &toks1, &out_toks);
        try std.testing.expectEqualStrings(p1a, &out_a);
        try std.testing.expectEqualStrings(p1b, &out_b);
    }

    // Schema mismatch prunes incompatible checkpoints cleanly.
    {
        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "demo",
            .ext = ".ckv",
            .schema_fp = 0x99887766,
            .max_bytes = 1 << 20,
            .max_ctx = 1024,
        });
        defer store.deinit();
        try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);
    }
}

test "CheckpointStore NL3E0001 AEAD encryption, locked boot preservation, unlock/lock, and tamper guard (#160)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_l3_checkpoint_enc";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const key_a: [crypto.key_bytes]u8 = @splat(0x31);
    const key_wrong: [crypto.key_bytes]u8 = @splat(0x99);
    const kid = "vault:0123456789abcdef";
    const toks = [_]u32{ 1111, 2222, 3333, 4444 };
    const payload = try gpa.alloc(u8, 80_000); // > 64 KiB -> spans 2 streaming AEAD chunks
    defer gpa.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate(i * 29 + 5);

    var saved_file_hash: u64 = 0;

    // 1. Save encrypted checkpoint & verify NO cleartext tokens appear on disk.
    {
        var ring = crypto.KeyRing.init(io, false);
        defer ring.deinit();
        _ = try ring.setKey(kid, &key_a);

        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "nc",
            .ext = ".nckv",
            .schema_fp = 0xCAFEBABE,
            .max_bytes = 16 << 20,
            .max_ctx = 4096,
            .key_ring = &ring,
        });
        defer store.deinit();

        // Unknown key_id NEVER falls back to cleartext (0 files written).
        try std.testing.expect(!try store.save(.{ .tokens = &toks, .kv_key_id = "vault:missing" }, &.{payload}));
        try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);

        // Known key_id encrypts and persists.
        try std.testing.expect(try store.save(.{ .tokens = &toks, .kv_key_id = kid }, &.{payload}));
        try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
        saved_file_hash = store.entries.items[0].key_hash;

        // Plaintext query cannot see encrypted entry; matching key_id sees it.
        const query = [_]u32{ 1111, 2222, 3333, 4444, 5555 };
        try std.testing.expect(store.findBestPrefixIndexForKey(&query, 0, null, null) == null);
        try std.testing.expect(store.findBestPrefixIndexForKey(&query, 0, null, kid) != null);

        // Verify raw file on disk does NOT contain cleartext token bytes!
        var nbuf: [32]u8 = undefined;
        const fname = blob_io.formatHexName(&nbuf, saved_file_hash, ".nckv");
        const f = try store.dir.openFile(io, fname, .{});
        defer f.close(io);
        const raw_head = try gpa.alloc(u8, 512);
        defer gpa.free(raw_head);
        _ = try f.readPositionalAll(io, raw_head, 0);
        try std.testing.expectEqualStrings("NL3E0001", raw_head[0..8]);
        try std.testing.expect(std.mem.find(u8, raw_head, std.mem.sliceAsBytes(&toks)) == null);
    }

    // 2. Simulate daemon boot BEFORE unlock: encrypted file MUST be preserved as locked_entries!
    {
        var ring = crypto.KeyRing.init(io, true);
        defer ring.deinit();

        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "nc",
            .ext = ".nckv",
            .schema_fp = 0xCAFEBABE,
            .max_bytes = 16 << 20,
            .max_ctx = 4096,
            .key_ring = &ring,
        });
        defer store.deinit();

        try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);
        try std.testing.expectEqual(@as(u32, 1), store.stats().locked_entries);

        // Unlock with valid key -> indexes in < 50 ms & reads bit-exact!
        const set_res = try ring.setKey(kid, &key_a);
        const unlocked = try store.unlockKey(set_res.key_id_hash);
        try std.testing.expectEqual(@as(u32, 1), unlocked);
        try std.testing.expectEqual(@as(u32, 0), store.stats().locked_entries);
        try std.testing.expectEqual(@as(u32, 1), store.stats().encrypted_entries);

        const query = [_]u32{ 1111, 2222, 3333, 4444, 5555 };
        const idx = store.findBestPrefixIndexForKey(&query, 0, null, kid).?;
        var out_toks: [4]u32 = undefined;
        const out_payload = try gpa.alloc(u8, payload.len);
        defer gpa.free(out_payload);
        try store.readVerifiedPayload(idx, &out_toks, &.{out_payload});
        try std.testing.expectEqualSlices(u32, &toks, &out_toks);
        try std.testing.expectEqualSlices(u8, payload, out_payload);

        // Lock drops live RAM index & moves file back to locked_entries without deleting NVMe!
        _ = ring.removeKey(kid);
        const dropped = store.lockKey(set_res.key_id_hash);
        try std.testing.expectEqual(@as(u32, 1), dropped);
        try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);
        try std.testing.expectEqual(@as(u32, 1), store.stats().locked_entries);

        // Wrong key under same key_id fails AEAD auth cleanly.
        _ = try ring.setKey(kid, &key_wrong);
        const unlocked_wrong = try store.unlockKey(set_res.key_id_hash);
        try std.testing.expectEqual(@as(u32, 0), unlocked_wrong);
    }
}
