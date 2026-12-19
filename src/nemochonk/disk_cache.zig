//! L3 NVMe KV & GDP checkpoint cold store for NemoChonk-Nano-95B-A7B (`#132`).
//!
//! Persists NemoChonk session snapshots (`tokens`, `vision_hash`, `kv_mode`,
//! `max_ctx`, `namespace_hash`, `pinned`, `30.2 MiB` `GdpBlob` + `target_h`,
//! and compact `KvBlob` MQA K/V + DSA `int8` K + SealKV `Sink16`) under
//! `<kv_disk_dir>/nemochonk/` so it coexists cleanly with Qwen4's L3 cache in
//! the same `--kv-disk-dir`.
//!
//! Design properties:
//! - **Fast startup (`<= 2 s`)**: `open()` scans only 104-byte headers and
//!   compact `u32` token arrays — never multi-hundred-MB KV/GDP blobs.
//! - **Atomic persistence**: writes to `<hash>.tmp` and POSIX-renames to
//!   `<hash>.nckv` so crashes or `SIGTERM` never leave torn checkpoints.
//! - **Integrity & compatibility guards**: checks magic `NCKV1`, format
//!   version, `kv_mode`, `dim`, `num_mqa_blocks`, `num_gdp_blocks`, `has_mtp`,
//!   exact byte length, and 64-bit `Wyhash` checksums over header + tokens
//!   (on scan) and full header + payload (on load). Corrupt or incompatible
//!   files are cleanly skipped and unlinked, never crashing startup.
//! - **Zero extra bulk RAM copies**: streams `GdpBlob` and `KvBlob` slices
//!   directly to/from positional file I/O with incremental `Wyhash`.
//! - **LRU eviction & pinning**: enforces `--kv-disk-max-gib` (`max_bytes`)
//!   by evicting oldest unpinned checkpoints and supports namespace-scoped
//!   `evictNamespace` / `pinNamespace` for `/v1/cache/*`.

const std = @import("std");
const builtin = @import("builtin");
const log = std.log.scoped(.nemochonk_disk);
const engine_mod = @import("engine.zig");
const dsa_mod = @import("dsa_indexer.zig");
const session_store_mod = @import("session_store.zig");

const Allocator = std.mem.Allocator;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const GdpBlob = session_store_mod.GdpBlob;
const KvBlob = session_store_mod.KvBlob;

/// Isolated subdirectory under `--kv-disk-dir` holding NemoChonk `.nckv` files.
pub const subdir_name = "nemochonk";
/// Default minimum token count required before auto-persisting a branch to NVMe.
pub const default_min_persist_tokens: usize = 512;
/// Binary format magic (`NCKV1`).
pub const file_magic: [5]u8 = "NCKV1".*;
/// Binary format version.
pub const format_version: u16 = 1;
/// Fixed header byte size (`[0..88]` metadata + `[88..96]` header+tokens checksum + `[96..104]` full checksum).
pub const header_bytes: usize = 104;

const hash_seed_key: u64 = 0x4e43_4b56_314b_4559;
const hash_seed_checksum: u64 = 0x4e43_4b56_3143_484b;
const max_supported_tokens: u32 = 1_048_576;

const flag_has_mtp: u32 = 1 << 0;
const flag_has_target_h: u32 = 1 << 1;
const flag_pinned: u32 = 1 << 2;

/// Errors returned by `DiskCache` operations.
pub const Error = error{
    OutOfMemory,
    IoFailed,
    CorruptOrMissing,
    Incompatible,
};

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
};

/// Live telemetry snapshot for NemoChonk's L3 NVMe checkpoint store (`/v1/cache/stats`).
pub const Stats = struct {
    enabled: bool = false,
    entries: u32 = 0,
    bytes: u64 = 0,
    max_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    writes: u64 = 0,
    evictions: u64 = 0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,
};

/// Snapshot hydrated on demand from an `.nckv` file on NVMe.
pub const LoadedSnapshot = struct {
    tokens: []u32,
    vision_hash: u64,
    namespace_hash: u64,
    pinned: bool,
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
};

/// Computes a deterministic non-zero 64-bit content key for `(tokens, vision_hash)`.
pub fn computeKeyHash(tokens: []const u32, vision_hash: u64) u64 {
    var h = std.hash.Wyhash.init(hash_seed_key ^ vision_hash);
    const len_u64: u64 = tokens.len;
    h.update(std.mem.asBytes(&vision_hash));
    h.update(std.mem.asBytes(&len_u64));
    h.update(std.mem.sliceAsBytes(tokens));
    const v = h.final();
    return if (v == 0) 1 else v;
}

const FileHeader = struct {
    magic: [5]u8 = file_magic,
    kv_mode: u8 = 0,
    version: u16 = format_version,
    dim: u32 = engine_mod.dim,
    num_mqa_blocks: u16 = engine_mod.num_mqa_blocks,
    num_gdp_blocks: u16 = engine_mod.num_gdp_blocks,
    flags: u32 = 0,
    max_ctx: u32 = 0,
    token_len: u32 = 0,
    reserved: u32 = 0,
    key_hash: u64 = 0,
    vision_hash: u64 = 0,
    namespace_hash: u64 = 0,
    gdp_conv_len: u64 = 0,
    gdp_ssm_len: u64 = 0,
    kv_payload_len: u64 = 0,
    last_used_ms: u64 = 0,
    header_tok_checksum: u64 = 0,
    full_checksum: u64 = 0,

    fn encode(self: FileHeader) [header_bytes]u8 {
        var buf: [header_bytes]u8 = undefined;
        @memcpy(buf[0..5], &self.magic);
        buf[5] = self.kv_mode;
        std.mem.writeInt(u16, buf[6..8], self.version, .little);
        std.mem.writeInt(u32, buf[8..12], self.dim, .little);
        std.mem.writeInt(u16, buf[12..14], self.num_mqa_blocks, .little);
        std.mem.writeInt(u16, buf[14..16], self.num_gdp_blocks, .little);
        std.mem.writeInt(u32, buf[16..20], self.flags, .little);
        std.mem.writeInt(u32, buf[20..24], self.max_ctx, .little);
        std.mem.writeInt(u32, buf[24..28], self.token_len, .little);
        std.mem.writeInt(u32, buf[28..32], self.reserved, .little);
        std.mem.writeInt(u64, buf[32..40], self.key_hash, .little);
        std.mem.writeInt(u64, buf[40..48], self.vision_hash, .little);
        std.mem.writeInt(u64, buf[48..56], self.namespace_hash, .little);
        std.mem.writeInt(u64, buf[56..64], self.gdp_conv_len, .little);
        std.mem.writeInt(u64, buf[64..72], self.gdp_ssm_len, .little);
        std.mem.writeInt(u64, buf[72..80], self.kv_payload_len, .little);
        std.mem.writeInt(u64, buf[80..88], self.last_used_ms, .little);
        std.mem.writeInt(u64, buf[88..96], self.header_tok_checksum, .little);
        std.mem.writeInt(u64, buf[96..104], self.full_checksum, .little);
        return buf;
    }

    fn decode(buf: *const [header_bytes]u8) FileHeader {
        return .{
            .magic = buf[0..5].*,
            .kv_mode = buf[5],
            .version = std.mem.readInt(u16, buf[6..8], .little),
            .dim = std.mem.readInt(u32, buf[8..12], .little),
            .num_mqa_blocks = std.mem.readInt(u16, buf[12..14], .little),
            .num_gdp_blocks = std.mem.readInt(u16, buf[14..16], .little),
            .flags = std.mem.readInt(u32, buf[16..20], .little),
            .max_ctx = std.mem.readInt(u32, buf[20..24], .little),
            .token_len = std.mem.readInt(u32, buf[24..28], .little),
            .reserved = std.mem.readInt(u32, buf[28..32], .little),
            .key_hash = std.mem.readInt(u64, buf[32..40], .little),
            .vision_hash = std.mem.readInt(u64, buf[40..48], .little),
            .namespace_hash = std.mem.readInt(u64, buf[48..56], .little),
            .gdp_conv_len = std.mem.readInt(u64, buf[56..64], .little),
            .gdp_ssm_len = std.mem.readInt(u64, buf[64..72], .little),
            .kv_payload_len = std.mem.readInt(u64, buf[72..80], .little),
            .last_used_ms = std.mem.readInt(u64, buf[80..88], .little),
            .header_tok_checksum = std.mem.readInt(u64, buf[88..96], .little),
            .full_checksum = std.mem.readInt(u64, buf[96..104], .little),
        };
    }

    /// Encodes `[0..88]` with the mutable `flag_pinned` bit masked off so
    /// `pinNamespace` can update pin persistence without re-hashing the blob.
    fn encodeHashPrefix(self: FileHeader) [88]u8 {
        var copy = self;
        copy.flags &= ~flag_pinned;
        const full = copy.encode();
        return full[0..88].*;
    }

    fn expectedFileSize(self: FileHeader) ?u64 {
        const tok_bytes = @as(u64, self.token_len) * @sizeOf(u32);
        const th_bytes: u64 = @as(u64, engine_mod.dim) * @sizeOf(f32);
        var total: u64 = header_bytes;
        total = std.math.add(u64, total, tok_bytes) catch return null;
        total = std.math.add(u64, total, th_bytes) catch return null;
        total = std.math.add(u64, total, self.gdp_conv_len) catch return null;
        total = std.math.add(u64, total, self.gdp_ssm_len) catch return null;
        total = std.math.add(u64, total, self.kv_payload_len) catch return null;
        return total;
    }
};

const IndexEntry = struct {
    key_hash: u64,
    tokens: []u32,
    vision_hash: u64,
    namespace_hash: u64,
    pinned: bool,
    file_bytes: u64,
    last_used_tick: u64,
    last_used_ms: u64,
};

fn kvModeToTag(mode: dsa_mod.KvMode) u8 {
    return switch (mode) {
        .f16 => 0,
        .q8_0 => 1,
        .sealkv_q4_1 => 2,
    };
}

fn tagToKvMode(tag: u8) ?dsa_mod.KvMode {
    return switch (tag) {
        0 => .f16,
        1 => .q8_0,
        2 => .sealkv_q4_1,
        else => null,
    };
}

fn formatHexName(buf: *[24]u8, key_hash: u64, ext: []const u8) []const u8 {
    const digits = "0123456789abcdef";
    var i: usize = 0;
    while (i < 16) : (i += 1) {
        const shift: u6 = @intCast((15 - i) * 4);
        buf[i] = digits[@intCast((key_hash >> shift) & 0xf)];
    }
    const ext_len: usize = @min(ext.len, buf.len - 16);
    @memcpy(buf[16 .. 16 + ext_len], ext[0..ext_len]);
    return buf[0 .. 16 + ext_len];
}

fn nowWallMs(io: std.Io) u64 {
    const ns = std.Io.Clock.real.now(io).nanoseconds;
    if (ns <= 0) return 0;
    return @intCast(@divTrunc(ns, std.time.ns_per_ms));
}

fn writeAllAt(io: std.Io, file: std.Io.File, data: []const u8, off: *u64) Error!void {
    if (data.len == 0) return;
    file.writePositionalAll(io, data, off.*) catch return error.IoFailed;
    off.* += data.len;
}

fn readAllAt(io: std.Io, file: std.Io.File, dst: []u8, off: *u64) Error!void {
    if (dst.len == 0) return;
    const n = file.readPositionalAll(io, dst, off.*) catch return error.CorruptOrMissing;
    if (n != dst.len) return error.CorruptOrMissing;
    off.* += dst.len;
}

fn hashKvSlices(h: *std.hash.Wyhash, kv: *const KvBlob, token_len: usize) void {
    const row_b = dsa_mod.kvRowBytes(kv.kv_mode);
    const src_layer_kv = @as(usize, kv.token_len) * row_b;
    const dst_layer_kv = token_len * row_b;
    const src_layer_q8 = @as(usize, kv.token_len) * dsa_mod.head_dim;
    const dst_layer_q8 = token_len * dsa_mod.head_dim;
    const src_layer_sc = @as(usize, kv.token_len) * 4;
    const dst_layer_sc = token_len * 4;

    for (0..engine_mod.num_mqa_blocks) |l| {
        h.update(kv.mqa_k[l * src_layer_kv .. l * src_layer_kv + dst_layer_kv]);
    }
    for (0..engine_mod.num_mqa_blocks) |l| {
        h.update(kv.mqa_v[l * src_layer_kv .. l * src_layer_kv + dst_layer_kv]);
    }
    h.update(kv.mtp_k[0..dst_layer_kv]);
    h.update(kv.mtp_v[0..dst_layer_kv]);
    for (0..dsa_mod.num_indexers) |l| {
        h.update(kv.dsa_k_q8[l * src_layer_q8 .. l * src_layer_q8 + dst_layer_q8]);
    }
    for (0..dsa_mod.num_indexers) |l| {
        h.update(kv.dsa_k_sc[l * src_layer_sc .. l * src_layer_sc + dst_layer_sc]);
    }
    h.update(kv.sink_k);
    h.update(kv.sink_v);
}

fn writeKvSlices(io: std.Io, file: std.Io.File, kv: *const KvBlob, token_len: usize, off: *u64) Error!void {
    if (kv.token_len == token_len) {
        try writeAllAt(io, file, kv.mqa_k, off);
        try writeAllAt(io, file, kv.mqa_v, off);
        try writeAllAt(io, file, kv.mtp_k, off);
        try writeAllAt(io, file, kv.mtp_v, off);
        try writeAllAt(io, file, kv.dsa_k_q8, off);
        try writeAllAt(io, file, kv.dsa_k_sc, off);
        try writeAllAt(io, file, kv.sink_k, off);
        try writeAllAt(io, file, kv.sink_v, off);
        return;
    }

    const row_b = dsa_mod.kvRowBytes(kv.kv_mode);
    const src_layer_kv = @as(usize, kv.token_len) * row_b;
    const dst_layer_kv = token_len * row_b;
    const src_layer_q8 = @as(usize, kv.token_len) * dsa_mod.head_dim;
    const dst_layer_q8 = token_len * dsa_mod.head_dim;
    const src_layer_sc = @as(usize, kv.token_len) * 4;
    const dst_layer_sc = token_len * 4;

    for (0..engine_mod.num_mqa_blocks) |l| {
        try writeAllAt(io, file, kv.mqa_k[l * src_layer_kv .. l * src_layer_kv + dst_layer_kv], off);
    }
    for (0..engine_mod.num_mqa_blocks) |l| {
        try writeAllAt(io, file, kv.mqa_v[l * src_layer_kv .. l * src_layer_kv + dst_layer_kv], off);
    }
    try writeAllAt(io, file, kv.mtp_k[0..dst_layer_kv], off);
    try writeAllAt(io, file, kv.mtp_v[0..dst_layer_kv], off);
    for (0..dsa_mod.num_indexers) |l| {
        try writeAllAt(io, file, kv.dsa_k_q8[l * src_layer_q8 .. l * src_layer_q8 + dst_layer_q8], off);
    }
    for (0..dsa_mod.num_indexers) |l| {
        try writeAllAt(io, file, kv.dsa_k_sc[l * src_layer_sc .. l * src_layer_sc + dst_layer_sc], off);
    }
    try writeAllAt(io, file, kv.sink_k, off);
    try writeAllAt(io, file, kv.sink_v, off);
}

/// Persistent L3 NVMe checkpoint cold store for NemoChonk (`<kv_disk_dir>/nemochonk/`).
pub const DiskCache = struct {
    gpa: Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    max_bytes: u64,
    kv_mode: dsa_mod.KvMode,
    max_ctx: u32,
    has_mtp: bool,

    entries: std.ArrayList(IndexEntry) = .empty,
    tick: u64 = 0,
    used_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    writes: u64 = 0,
    evictions: u64 = 0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,

    /// Opens (or creates) `<base_dir>/nemochonk/`, prunes stale `.tmp`, corrupt,
    /// and incompatible `.nckv` files, and indexes valid checkpoint headers + tokens.
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        base_dir: []const u8,
        opts: OpenOptions,
    ) Error!*DiskCache {
        comptime std.debug.assert(builtin.cpu.arch.endian() == .little);
        std.Io.Dir.cwd().createDirPath(io, base_dir) catch return error.IoFailed;
        var parent_dir = std.Io.Dir.cwd().openDir(io, base_dir, .{}) catch return error.IoFailed;
        defer parent_dir.close(io);

        parent_dir.createDirPath(io, subdir_name) catch return error.IoFailed;
        var sub_dir = parent_dir.openDir(io, subdir_name, .{ .iterate = true }) catch return error.IoFailed;
        errdefer sub_dir.close(io);

        const self = try gpa.create(DiskCache);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .dir = sub_dir,
            .max_bytes = opts.max_bytes,
            .kv_mode = opts.kv_mode,
            .max_ctx = opts.max_ctx,
            .has_mtp = opts.has_mtp,
        };
        errdefer {
            for (self.entries.items) |e| gpa.free(e.tokens);
            self.entries.deinit(gpa);
        }

        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        try self.scanExisting();
        self.enforceCap(0);
        const elapsed_ms = @as(f64, @floatFromInt(@max(@as(i96, 0), std.Io.Clock.awake.now(io).nanoseconds - t0))) / 1e6;
        log.info(
            "NemoChonk L3 NVMe cache ready in {d:.1} ms | dir={s}/{s} entries={d} used={d} MiB / {d} MiB kv_mode={s} mtp={}",
            .{
                elapsed_ms,
                base_dir,
                subdir_name,
                self.entries.items.len,
                self.used_bytes >> 20,
                self.max_bytes >> 20,
                dsa_mod.kvModeName(self.kv_mode),
                self.has_mtp,
            },
        );
        return self;
    }

    /// Releases all in-memory index entries and closes the directory handle.
    pub fn deinit(self: *DiskCache) void {
        for (self.entries.items) |e| self.gpa.free(e.tokens);
        self.entries.deinit(self.gpa);
        self.dir.close(self.io);
        const gpa = self.gpa;
        self.* = undefined;
        gpa.destroy(self);
    }

    /// Returns a snapshot of live L3 disk cache statistics.
    pub fn stats(self: *const DiskCache) Stats {
        return .{
            .enabled = true,
            .entries = @intCast(self.entries.items.len),
            .bytes = self.used_bytes,
            .max_bytes = self.max_bytes,
            .hits = self.hits,
            .misses = self.misses,
            .writes = self.writes,
            .evictions = self.evictions,
            .bytes_read = self.bytes_read,
            .bytes_written = self.bytes_written,
        };
    }

    /// Returns `true` if an exact `(tokens, vision_hash)` checkpoint is already indexed on disk.
    pub fn contains(self: *const DiskCache, tokens: []const u32, vision_hash: u64) bool {
        if (tokens.len == 0) return false;
        const kh = computeKeyHash(tokens, vision_hash);
        for (self.entries.items) |e| {
            if (e.key_hash == kh and e.vision_hash == vision_hash and std.mem.eql(u32, e.tokens, tokens)) {
                return true;
            }
        }
        return false;
    }

    /// Atomically persists a NemoChonk `(GdpBlob, KvBlob)` snapshot to `<dir>/nemochonk/<hash>.nckv`.
    /// Returns `true` when newly written, or `false` when deduplicated or exceeding `max_bytes`.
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
        if (tokens.len == 0 or tokens.len > max_supported_tokens) return false;
        if (kv.kv_mode != self.kv_mode) return error.Incompatible;
        if (@as(usize, kv.token_len) < tokens.len) return error.Incompatible;
        if (gdp.conv.len == 0 or gdp.conv.len > session_store_mod.gdp_conv_bytes) return error.Incompatible;
        if (gdp.ssm.len == 0 or gdp.ssm.len > session_store_mod.gdp_ssm_bytes) return error.Incompatible;

        const key_hash = computeKeyHash(tokens, vision_hash);

        // Deduplicate exact `(tokens, vision_hash)` so repeated turns don't rewrite identical blobs.
        for (self.entries.items) |*e| {
            if (e.key_hash == key_hash and e.vision_hash == vision_hash and std.mem.eql(u32, e.tokens, tokens)) {
                e.last_used_tick = self.nextTick();
                e.last_used_ms = nowWallMs(self.io);
                if (namespace_hash != 0 and e.namespace_hash == 0) e.namespace_hash = namespace_hash;
                if (pinned and !e.pinned) {
                    e.pinned = true;
                    self.patchPinnedFlagOnDisk(e.key_hash, true);
                }
                return false;
            }
        }

        const tok_len_u32: u32 = @intCast(tokens.len);
        const kv_payload_len: u64 = KvBlob.payloadBytes(tok_len_u32, self.kv_mode);
        const flags: u32 = (if (self.has_mtp) flag_has_mtp else 0) |
            (if (gdp.has_target_h) flag_has_target_h else 0) |
            (if (pinned) flag_pinned else 0);

        var hdr: FileHeader = .{
            .kv_mode = kvModeToTag(self.kv_mode),
            .flags = flags,
            .max_ctx = self.max_ctx,
            .token_len = tok_len_u32,
            .key_hash = key_hash,
            .vision_hash = vision_hash,
            .namespace_hash = namespace_hash,
            .gdp_conv_len = gdp.conv.len,
            .gdp_ssm_len = gdp.ssm.len,
            .kv_payload_len = kv_payload_len,
            .last_used_ms = nowWallMs(self.io),
        };
        const file_bytes = hdr.expectedFileSize() orelse return false;
        if (self.max_bytes == 0 or file_bytes > self.max_bytes) return false;

        // Compute both checksums via streaming Wyhash (0 bulk buffer allocation).
        const hash_prefix = hdr.encodeHashPrefix();
        const tok_bytes = std.mem.sliceAsBytes(tokens);
        var h_tok = std.hash.Wyhash.init(hash_seed_checksum);
        h_tok.update(&hash_prefix);
        h_tok.update(tok_bytes);
        hdr.header_tok_checksum = h_tok.final();

        var h_full = std.hash.Wyhash.init(hash_seed_checksum);
        h_full.update(&hash_prefix);
        h_full.update(tok_bytes);
        h_full.update(std.mem.sliceAsBytes(&gdp.target_h));
        h_full.update(gdp.conv);
        h_full.update(gdp.ssm);
        hashKvSlices(&h_full, kv, tokens.len);
        hdr.full_checksum = h_full.final();

        const hdr_raw = hdr.encode();

        var tmp_buf: [24]u8 = undefined;
        var final_buf: [24]u8 = undefined;
        const tmp_name = formatHexName(&tmp_buf, key_hash, ".tmp");
        const final_name = formatHexName(&final_buf, key_hash, ".nckv");

        // Allocate in-memory index copy BEFORE touching disk so OOM leaves filesystem untouched.
        const tok_copy = try self.gpa.dupe(u32, tokens);
        errdefer self.gpa.free(tok_copy);
        try self.entries.ensureUnusedCapacity(self.gpa, 1);

        const file = self.dir.createFile(self.io, tmp_name, .{ .truncate = true }) catch return error.IoFailed;
        var write_ok = true;
        var off: u64 = 0;
        write_block: {
            writeAllAt(self.io, file, &hdr_raw, &off) catch {
                write_ok = false;
                break :write_block;
            };
            writeAllAt(self.io, file, tok_bytes, &off) catch {
                write_ok = false;
                break :write_block;
            };
            writeAllAt(self.io, file, std.mem.sliceAsBytes(&gdp.target_h), &off) catch {
                write_ok = false;
                break :write_block;
            };
            writeAllAt(self.io, file, gdp.conv, &off) catch {
                write_ok = false;
                break :write_block;
            };
            writeAllAt(self.io, file, gdp.ssm, &off) catch {
                write_ok = false;
                break :write_block;
            };
            writeKvSlices(self.io, file, kv, tokens.len, &off) catch {
                write_ok = false;
                break :write_block;
            };
        }
        file.close(self.io);
        if (!write_ok or off != file_bytes) {
            self.dir.deleteFile(self.io, tmp_name) catch |err| log.debug("delete failed .tmp {s}: {t}", .{ tmp_name, err });
            return error.IoFailed;
        }

        std.Io.Dir.rename(self.dir, tmp_name, self.dir, final_name, self.io) catch |err| {
            log.warn("atomic rename {s} -> {s} failed: {t}", .{ tmp_name, final_name, err });
            self.dir.deleteFile(self.io, tmp_name) catch |derr| log.debug("delete .tmp after rename failure: {t}", .{derr});
            return error.IoFailed;
        };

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
            .vision_hash = vision_hash,
            .namespace_hash = namespace_hash,
            .pinned = pinned,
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

    /// Captures and persists the live branch (and shorter `prompt_ckpt` sharing the
    /// same single GPU KV capture) to NVMe when `>= min_tokens` and not yet cached.
    /// Skips GPU DtoH completely when all eligible snapshots are already on disk.
    pub fn saveFromEngine(self: *DiskCache, eng: *const NemoChonkEngine, spec: LiveSaveSpec) void {
        const want_live = spec.tokens.len >= spec.min_tokens and
            !self.contains(spec.tokens, spec.vision_hash);
        const want_ckpt = spec.ckpt_tokens.len >= spec.min_tokens and
            spec.ckpt_tokens.len < spec.tokens.len and
            spec.ckpt_vision_hash == spec.vision_hash and
            spec.ckpt_conv != null and
            spec.ckpt_ssm != null and
            !self.contains(spec.ckpt_tokens, spec.ckpt_vision_hash);
        if (!want_live and !want_ckpt) return;

        const kv_blob = KvBlob.captureFromEngine(self.gpa, eng, @intCast(spec.tokens.len)) catch |err| {
            log.warn("L3 save KvBlob capture failed ({d} tok): {t}", .{ spec.tokens.len, err });
            return;
        };
        defer kv_blob.release(self.gpa);

        if (want_live) {
            if (GdpBlob.captureFromEngine(self.gpa, eng, spec.target_h, spec.has_target_h)) |live_gdp| {
                defer live_gdp.release(self.gpa);
                _ = self.save(spec.tokens, spec.vision_hash, spec.namespace_hash, spec.pinned, live_gdp, kv_blob) catch |err| {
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
            _ = self.save(spec.ckpt_tokens, spec.ckpt_vision_hash, spec.namespace_hash, spec.pinned, &ckpt_gdp, kv_blob) catch |err| {
                log.warn("L3 save prompt checkpoint failed ({d} tok): {t}", .{ spec.ckpt_tokens.len, err });
            };
        }
    }

    /// Convenience bridge for `ServeAdapter`: persists the live branch and shorter
    /// `prompt_ckpt` to NVMe when non-ephemeral and `>= default_min_persist_tokens`.
    pub fn saveLiveAdapter(self: *DiskCache, adapter: anytype) void {
        if (adapter.live_ephemeral) return;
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
        });
    }

    /// Loads the longest matching L3 NVMe checkpoint and promotes it into `store`
    /// (returns promoted `SessionEntry` ID, or `null` on miss/corrupt).
    pub fn promoteIntoStore(
        self: *DiskCache,
        store: *session_store_mod.SessionStore,
        prompt_ids: []const u32,
        req_vis_hash: u64,
        image_token_id: u32,
    ) Allocator.Error!?u64 {
        var snap = (self.findBestPrefixAndLoad(store.gpa, prompt_ids, req_vis_hash, image_token_id) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        }) orelse return null;
        defer snap.deinit(store.gpa);
        if (snap.gdp.conv.len != session_store_mod.gdp_conv_bytes or snap.gdp.ssm.len != session_store_mod.gdp_ssm_bytes) {
            return null;
        }
        const id = try store.putAutoBranch(snap.tokens, snap.vision_hash, snap.gdp, snap.kv, snap.namespace_hash, snap.pinned);
        return if (id != 0) id else null;
    }

    /// Finds the index of the longest strict prefix in the in-memory index matching
    /// `(prompt_ids, vision_hash)` (0 disk I/O).
    pub fn findBestPrefixIndex(
        self: *const DiskCache,
        prompt_ids: []const u32,
        vision_hash: u64,
        image_token_id: u32,
    ) ?usize {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        var best_tick: u64 = 0;

        for (self.entries.items, 0..) |e, i| {
            const n = e.tokens.len;
            if (n == 0 or n >= prompt_ids.len or n >= self.max_ctx) continue;
            if (e.vision_hash != vision_hash) continue;
            if (n < best_len) continue;
            if (n == best_len and e.last_used_tick <= best_tick) continue;
            if (!std.mem.eql(u32, prompt_ids[0..n], e.tokens)) continue;
            if (vision_hash != 0 and std.mem.findScalar(u32, prompt_ids[n..], image_token_id) != null) continue;
            best_idx = i;
            best_len = n;
            best_tick = e.last_used_tick;
        }
        return best_idx;
    }

    /// Finds the longest matching persisted prefix for `(prompt_ids, vision_hash)`,
    /// loads and checksum-verifies its `.nckv` blob from NVMe on demand, and returns
    /// the hydrated `LoadedSnapshot`. Corrupt files are unlinked and skipped cleanly.
    pub fn findBestPrefixAndLoad(
        self: *DiskCache,
        gpa: Allocator,
        prompt_ids: []const u32,
        vision_hash: u64,
        image_token_id: u32,
    ) Error!?LoadedSnapshot {
        while (true) {
            const idx = self.findBestPrefixIndex(prompt_ids, vision_hash, image_token_id) orelse {
                self.misses += 1;
                return null;
            };
            const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
            if (self.loadEntryLocked(gpa, idx)) |snap| {
                const ms = @as(f64, @floatFromInt(@max(@as(i96, 0), std.Io.Clock.awake.now(self.io).nanoseconds - t0))) / 1e6;
                self.entries.items[idx].last_used_tick = self.nextTick();
                self.entries.items[idx].last_used_ms = nowWallMs(self.io);
                self.hits += 1;
                self.bytes_read += self.entries.items[idx].file_bytes;
                log.info("L3 NVMe restored {d} tokens ({d:.1} MiB) in {d:.1} ms", .{
                    snap.tokens.len,
                    @as(f64, @floatFromInt(self.entries.items[idx].file_bytes)) / (1024.0 * 1024.0),
                    ms,
                });
                return snap;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    // Corrupt or missing on disk: unlink and remove from index, then retry next candidate.
                    const key_hash = self.entries.items[idx].key_hash;
                    log.warn("L3 NVMe checkpoint {x:0>16}.nckv failed verification ({t}); unlinking", .{ key_hash, err });
                    self.removeIndexEntry(idx, true);
                },
            }
        }
    }

    /// Evicts all unpinned checkpoints belonging to `namespace_hash`.
    /// Returns the total disk bytes reclaimed.
    pub fn evictNamespace(self: *DiskCache, namespace_hash: u64) u64 {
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

    /// Updates the `pinned` flag for all checkpoints belonging to `namespace_hash`
    /// (both in memory and in the on-disk `.nckv` header). Returns the updated count.
    pub fn pinNamespace(self: *DiskCache, namespace_hash: u64, pinned: bool) u32 {
        if (namespace_hash == 0) return 0;
        var updated: u32 = 0;
        for (self.entries.items) |*e| {
            if (e.namespace_hash == namespace_hash) {
                e.pinned = pinned;
                self.patchPinnedFlagOnDisk(e.key_hash, pinned);
                updated += 1;
            }
        }
        return updated;
    }

    // ---- Internal helpers ----------------------------------------------------

    fn nextTick(self: *DiskCache) u64 {
        self.tick += 1;
        return self.tick;
    }

    fn isHeaderCompatible(self: *const DiskCache, hdr: FileHeader, file_size: u64) bool {
        if (!std.mem.eql(u8, &hdr.magic, &file_magic)) return false;
        if (hdr.version != format_version) return false;
        if (hdr.dim != engine_mod.dim) return false;
        if (hdr.num_mqa_blocks != engine_mod.num_mqa_blocks) return false;
        if (hdr.num_gdp_blocks != engine_mod.num_gdp_blocks) return false;
        const mode = tagToKvMode(hdr.kv_mode) orelse return false;
        if (mode != self.kv_mode) return false;
        const hdr_has_mtp = (hdr.flags & flag_has_mtp) != 0;
        if (hdr_has_mtp != self.has_mtp) return false;
        if (hdr.token_len == 0 or hdr.token_len > max_supported_tokens) return false;
        if (hdr.gdp_conv_len == 0 or hdr.gdp_conv_len > session_store_mod.gdp_conv_bytes) return false;
        if (hdr.gdp_ssm_len == 0 or hdr.gdp_ssm_len > session_store_mod.gdp_ssm_bytes) return false;
        if (hdr.kv_payload_len != KvBlob.payloadBytes(hdr.token_len, mode)) return false;
        const exp_size = hdr.expectedFileSize() orelse return false;
        return file_size == exp_size;
    }

    fn scanExisting(self: *DiskCache) Error!void {
        var iter = self.dir.iterate();
        while (iter.next(self.io) catch return error.IoFailed) |entry| {
            if (entry.kind != .file) continue;
            if (std.mem.endsWith(u8, entry.name, ".tmp")) {
                self.dir.deleteFile(self.io, entry.name) catch |err| log.debug("prune stale tmp {s}: {t}", .{ entry.name, err });
                continue;
            }
            if (!std.mem.endsWith(u8, entry.name, ".nckv")) continue;

            const file = self.dir.openFile(self.io, entry.name, .{}) catch continue;
            const scan_res = self.scanOneFile(file);
            file.close(self.io);

            if (scan_res) |maybe_entry| {
                if (maybe_entry) |idx_entry| {
                    errdefer self.gpa.free(idx_entry.tokens);
                    try self.entries.append(self.gpa, idx_entry);
                    self.used_bytes += idx_entry.file_bytes;
                } else {
                    log.warn("removing corrupt/incompatible L3 checkpoint {s}", .{entry.name});
                    self.dir.deleteFile(self.io, entry.name) catch |err| log.debug("delete bad checkpoint {s}: {t}", .{ entry.name, err });
                }
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    log.warn("removing unreadable L3 checkpoint {s}: {t}", .{ entry.name, err });
                    self.dir.deleteFile(self.io, entry.name) catch |derr| log.debug("delete unreadable checkpoint {s}: {t}", .{ entry.name, derr });
                },
            }
        }

        // Assign monotonic LRU ticks ordered by persisted `last_used_ms` so oldest files evict first after restart.
        std.mem.sort(IndexEntry, self.entries.items, {}, struct {
            fn lessThan(_: void, a: IndexEntry, b: IndexEntry) bool {
                if (a.last_used_ms != b.last_used_ms) return a.last_used_ms < b.last_used_ms;
                return a.key_hash < b.key_hash;
            }
        }.lessThan);
        for (self.entries.items) |*e| {
            e.last_used_tick = self.nextTick();
        }
    }

    fn scanOneFile(self: *DiskCache, file: std.Io.File) Error!?IndexEntry {
        const st = file.stat(self.io) catch return null;
        if (st.size < header_bytes) return null;

        var hdr_buf: [header_bytes]u8 = undefined;
        const hn = file.readPositionalAll(self.io, &hdr_buf, 0) catch return null;
        if (hn != header_bytes) return null;

        const hdr = FileHeader.decode(&hdr_buf);
        if (!self.isHeaderCompatible(hdr, st.size)) return null;

        const tokens = try self.gpa.alloc(u32, hdr.token_len);
        errdefer self.gpa.free(tokens);
        const tok_bytes = std.mem.sliceAsBytes(tokens);
        const tn = file.readPositionalAll(self.io, tok_bytes, header_bytes) catch {
            self.gpa.free(tokens);
            return null;
        };
        if (tn != tok_bytes.len) {
            self.gpa.free(tokens);
            return null;
        }

        const hash_prefix = hdr.encodeHashPrefix();
        var h_tok = std.hash.Wyhash.init(hash_seed_checksum);
        h_tok.update(&hash_prefix);
        h_tok.update(tok_bytes);
        if (h_tok.final() != hdr.header_tok_checksum or computeKeyHash(tokens, hdr.vision_hash) != hdr.key_hash) {
            self.gpa.free(tokens);
            return null;
        }

        return .{
            .key_hash = hdr.key_hash,
            .tokens = tokens,
            .vision_hash = hdr.vision_hash,
            .namespace_hash = hdr.namespace_hash,
            .pinned = (hdr.flags & flag_pinned) != 0,
            .file_bytes = st.size,
            .last_used_tick = 0,
            .last_used_ms = hdr.last_used_ms,
        };
    }

    fn loadEntryLocked(self: *DiskCache, gpa: Allocator, idx: usize) Error!LoadedSnapshot {
        const e = self.entries.items[idx];
        var name_buf: [24]u8 = undefined;
        const name = formatHexName(&name_buf, e.key_hash, ".nckv");

        const file = self.dir.openFile(self.io, name, .{}) catch return error.CorruptOrMissing;
        defer file.close(self.io);

        const st = file.stat(self.io) catch return error.CorruptOrMissing;
        if (st.size < header_bytes) return error.CorruptOrMissing;

        var hdr_buf: [header_bytes]u8 = undefined;
        var off: u64 = 0;
        try readAllAt(self.io, file, &hdr_buf, &off);
        const hdr = FileHeader.decode(&hdr_buf);
        if (!self.isHeaderCompatible(hdr, st.size) or hdr.key_hash != e.key_hash or hdr.token_len != e.tokens.len) {
            return error.CorruptOrMissing;
        }

        const tokens = try gpa.alloc(u32, hdr.token_len);
        errdefer gpa.free(tokens);
        const tok_bytes = std.mem.sliceAsBytes(tokens);
        try readAllAt(self.io, file, tok_bytes, &off);
        if (!std.mem.eql(u32, tokens, e.tokens)) return error.CorruptOrMissing;

        var target_h: [engine_mod.dim]f32 = undefined;
        try readAllAt(self.io, file, std.mem.sliceAsBytes(&target_h), &off);

        const conv = try gpa.alloc(u8, @intCast(hdr.gdp_conv_len));
        errdefer gpa.free(conv);
        try readAllAt(self.io, file, conv, &off);

        const ssm = try gpa.alloc(u8, @intCast(hdr.gdp_ssm_len));
        errdefer gpa.free(ssm);
        try readAllAt(self.io, file, ssm, &off);

        const gdp = try gpa.create(GdpBlob);
        errdefer gpa.destroy(gdp);
        gdp.* = .{
            .ref_count = 1,
            .conv = conv,
            .ssm = ssm,
            .target_h = target_h,
            .has_target_h = (hdr.flags & flag_has_target_h) != 0,
        };
        const kv = try KvBlob.allocEmpty(gpa, hdr.token_len, self.kv_mode);
        errdefer kv.release(gpa);

        try readAllAt(self.io, file, kv.mqa_k, &off);
        try readAllAt(self.io, file, kv.mqa_v, &off);
        try readAllAt(self.io, file, kv.mtp_k, &off);
        try readAllAt(self.io, file, kv.mtp_v, &off);
        try readAllAt(self.io, file, kv.dsa_k_q8, &off);
        try readAllAt(self.io, file, kv.dsa_k_sc, &off);
        try readAllAt(self.io, file, kv.sink_k, &off);
        try readAllAt(self.io, file, kv.sink_v, &off);

        const hash_prefix = hdr.encodeHashPrefix();
        var h_full = std.hash.Wyhash.init(hash_seed_checksum);
        h_full.update(&hash_prefix);
        h_full.update(tok_bytes);
        h_full.update(std.mem.sliceAsBytes(&gdp.target_h));
        h_full.update(gdp.conv);
        h_full.update(gdp.ssm);
        hashKvSlices(&h_full, kv, hdr.token_len);
        if (h_full.final() != hdr.full_checksum) {
            return error.CorruptOrMissing;
        }

        return .{
            .tokens = tokens,
            .vision_hash = hdr.vision_hash,
            .namespace_hash = e.namespace_hash,
            .pinned = e.pinned,
            .gdp = gdp,
            .kv = kv,
        };
    }

    fn patchPinnedFlagOnDisk(self: *DiskCache, key_hash: u64, pinned: bool) void {
        var name_buf: [24]u8 = undefined;
        const name = formatHexName(&name_buf, key_hash, ".nckv");
        const file = self.dir.openFile(self.io, name, .{ .mode = .read_write }) catch |err| {
            log.debug("patchPinnedFlag open {s} failed: {t}", .{ name, err });
            return;
        };
        defer file.close(self.io);
        var flag_bytes: [4]u8 = undefined;
        const n = file.readPositionalAll(self.io, &flag_bytes, 16) catch return;
        if (n != 4) return;
        var flags = std.mem.readInt(u32, &flag_bytes, .little);
        if (pinned) flags |= flag_pinned else flags &= ~flag_pinned;
        std.mem.writeInt(u32, &flag_bytes, flags, .little);
        file.writePositionalAll(self.io, &flag_bytes, 16) catch |err| {
            log.debug("patchPinnedFlag write {s} failed: {t}", .{ name, err });
        };
    }

    fn removeIndexEntry(self: *DiskCache, idx: usize, delete_file: bool) void {
        const e = self.entries.orderedRemove(idx);
        if (delete_file) {
            var name_buf: [24]u8 = undefined;
            const name = formatHexName(&name_buf, e.key_hash, ".nckv");
            self.dir.deleteFile(self.io, name) catch |err| log.debug("delete {s} failed: {t}", .{ name, err });
        }
        self.used_bytes -|= e.file_bytes;
        self.gpa.free(e.tokens);
    }

    fn enforceCap(self: *DiskCache, protect_key_hash: u64) void {
        if (self.max_bytes == 0) return;
        while (self.used_bytes > self.max_bytes) {
            var victim_idx: ?usize = null;
            var oldest_tick: u64 = std.math.maxInt(u64);
            for (self.entries.items, 0..) |e, i| {
                if (e.pinned or e.key_hash == protect_key_hash) continue;
                if (e.last_used_tick < oldest_tick) {
                    oldest_tick = e.last_used_tick;
                    victim_idx = i;
                }
            }
            const idx = victim_idx orelse break;
            self.removeIndexEntry(idx, true);
            self.evictions += 1;
        }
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

test "DiskCache round-trip write, reopen, longest-prefix match, dedup, and sub-prefix save (#132)" {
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

    // 1. Open, save both full branch and shorter prompt prefix sharing the same KvBlob, verify dedup.
    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 32 << 20, .kv_mode = .sealkv_q4_1, .max_ctx = 4096, .has_mtp = true });
        defer dc.deinit();

        try std.testing.expect(try dc.save(&long_toks, 0, 0x11, false, blobs.gdp, blobs.kv));
        try std.testing.expect(!try dc.save(&long_toks, 0, 0x11, false, blobs.gdp, blobs.kv)); // dedup!
        try std.testing.expect(try dc.save(&short_toks, 0, 0x11, false, blobs.gdp, blobs.kv)); // sub-prefix from longer KvBlob!

        const st = dc.stats();
        try std.testing.expect(st.enabled);
        try std.testing.expectEqual(@as(u32, 2), st.entries);
        try std.testing.expectEqual(@as(u64, 2), st.writes);
        try std.testing.expect(st.bytes > 0);
    }

    // 2. Reopen in a fresh DiskCache (simulating server restart) and verify bit-exact load.
    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 32 << 20, .kv_mode = .sealkv_q4_1, .max_ctx = 4096, .has_mtp = true });
        defer dc.deinit();
        try std.testing.expectEqual(@as(u32, 2), dc.stats().entries);

        // Prompt extending long_toks selects the longest prefix (9 tokens) bit-exact.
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

        // Prompt diverging after short_toks falls back cleanly to the 6-token sub-prefix!
        const probe_div = [_]u32{ 1, 36, 100, 37, 3, 200, 777 };
        var snap_s = (try dc.findBestPrefixAndLoad(gpa, &probe_div, 0, 10)).?;
        defer snap_s.deinit(gpa);
        try std.testing.expectEqualSlices(u32, &short_toks, snap_s.tokens);
        try std.testing.expectEqual(@as(u32, 6), snap_s.kv.token_len);
        // Verify layer-0 MQA K prefix slice matches original long KvBlob's first 6 rows.
        const row_b = dsa_mod.kvRowBytes(.sealkv_q4_1);
        try std.testing.expectEqualSlices(u8, blobs.kv.mqa_k[0 .. 6 * row_b], snap_s.kv.mqa_k[0 .. 6 * row_b]);

        // Exact length match (no suffix token) must return null and bump misses.
        try std.testing.expect((try dc.findBestPrefixAndLoad(gpa, &short_toks, 0, 10)) == null);
        // Vision hash mismatch must return null.
        try std.testing.expect((try dc.findBestPrefixAndLoad(gpa, &probe_long, 0xCAFE, 10)) == null);
        try std.testing.expectEqual(@as(u64, 2), dc.stats().hits);
        try std.testing.expectEqual(@as(u64, 2), dc.stats().misses);
    }
}

test "DiskCache rejects corrupt checksums, kv_mode/has_mtp mismatches, and prunes stale .tmp (#132)" {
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

        // Plant a stale .tmp file and a garbage .nckv file.
        const stale = try dc.dir.createFile(io, "deadbeef00000001.tmp", .{ .truncate = true });
        stale.close(io);
        const junk = try dc.dir.createFile(io, "bad0000000000001.nckv", .{ .truncate = true });
        try junk.writePositionalAll(io, "NOT_NCKV_DATA", 0);
        junk.close(io);

        // Corrupt 1 byte inside long_toks payload on disk (leaving header+tokens intact).
        var name_buf: [24]u8 = undefined;
        const long_name = formatHexName(&name_buf, computeKeyHash(&long_toks, 0), ".nckv");
        const lf = try dc.dir.openFile(io, long_name, .{ .mode = .read_write });
        var flipped = [_]u8{0xFF};
        try lf.writePositionalAll(io, &flipped, header_bytes + long_toks.len * 4 + 32);
        lf.close(io);
    }

    // Reopen: stale .tmp & junk .nckv are unlinked; loading probe detects corrupt long_toks,
    // unlinks it, and cleanly falls back to valid short_toks!
    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 16 << 20, .kv_mode = .f16, .has_mtp = true });
        defer dc.deinit();
        try std.testing.expectEqual(@as(u32, 2), dc.stats().entries);

        const probe = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
        var snap = (try dc.findBestPrefixAndLoad(gpa, &probe, 0, 10)).?;
        defer snap.deinit(gpa);
        try std.testing.expectEqualSlices(u32, &short_toks, snap.tokens);
        // Corrupt long_toks was evicted from index & unlinked on disk.
        try std.testing.expectEqual(@as(u32, 1), dc.stats().entries);
    }

    // Reopen with incompatible kv_mode (.q8_0 vs .f16): skips & unlinks cleanly without crashing!
    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = 16 << 20, .kv_mode = .q8_0, .has_mtp = true });
        defer dc.deinit();
        try std.testing.expectEqual(@as(u32, 0), dc.stats().entries);
    }

    // Re-save under .q8_0 with has_mtp = true, then reopen with has_mtp = false -> rejected cleanly!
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
        try std.testing.expectEqual(@as(u32, 0), dc.stats().entries);
    }
}

test "DiskCache LRU eviction, pinned protection across reopen, namespace evict/pin, and OOM safety (#132)" {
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
    // Cap allows at most 2 entries (2.5x one entry).
    const cap_bytes: u64 = one_entry_bytes * 2 + one_entry_bytes / 2;

    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = cap_bytes, .kv_mode = .q8_0, .has_mtp = true });
        defer dc.deinit();

        try std.testing.expect(try dc.save(&t1, 0, 0xAAA, false, blobs.gdp, blobs.kv));
        try std.testing.expect(try dc.save(&t2, 0, 0xBBB, false, blobs.gdp, blobs.kv));
        try std.testing.expectEqual(@as(u32, 2), dc.stats().entries);

        // Pin namespace 0xAAA so adding t3 evicts unpinned 0xBBB instead of older pinned 0xAAA!
        try std.testing.expectEqual(@as(u32, 1), dc.pinNamespace(0xAAA, true));
        try std.testing.expect(try dc.save(&t3, 0, 0xCCC, false, blobs.gdp, blobs.kv));
        try std.testing.expectEqual(@as(u32, 2), dc.stats().entries);
        try std.testing.expectEqual(@as(u64, 1), dc.stats().evictions);
        try std.testing.expect(dc.contains(&t1, 0));
        try std.testing.expect(!dc.contains(&t2, 0));
        try std.testing.expect(dc.contains(&t3, 0));

        // Pinned 0xAAA resists evictNamespace until unpinned!
        try std.testing.expectEqual(@as(u64, 0), dc.evictNamespace(0xAAA));
        try std.testing.expect(dc.contains(&t1, 0));
    }

    // Reopen and verify pinned status survived restart, then unpin & evict cleanly.
    {
        var dc = try DiskCache.open(gpa, io, dir_path, .{ .max_bytes = cap_bytes, .kv_mode = .q8_0, .has_mtp = true });
        defer dc.deinit();
        try std.testing.expectEqual(@as(u32, 2), dc.stats().entries);
        try std.testing.expectEqual(@as(u64, 0), dc.evictNamespace(0xAAA)); // still pinned!

        try std.testing.expectEqual(@as(u32, 1), dc.pinNamespace(0xAAA, false));
        const freed = dc.evictNamespace(0xAAA);
        try std.testing.expectEqual(one_entry_bytes, freed);
        try std.testing.expect(!dc.contains(&t1, 0));
        try std.testing.expect(dc.contains(&t3, 0));
    }

    // Verify clean OOM recovery across open/save/load.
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
