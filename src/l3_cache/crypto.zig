//! Streaming AEAD encryption (`Aegis256`), keyed Merkle/filename hashing
//! (`HMAC-SHA256`), and daemon-scoped `KeyRing` for Neutrino L3 NVMe KV cold
//! stores (`#160`, paired with `tau #32`).
//!
//! Design properties:
//! - Hardware-accelerated `std.crypto.aead.aegis.Aegis256` (AES-NI on x86_64:
//!   ~3–5 GiB/s, matching NVMe sequential bandwidth with `< 10%` overhead).
//! - Fixed `64 KiB` streaming chunks with unique per-chunk nonce derivation and
//!   bound AAD (`outer_aad || chunk_index || chunk_len || is_final`), giving
//!   zero bulk RAM copies while preventing truncation, reordering, or splicing.
//! - Thread-safe `KeyRing` lives at daemon level (`ModelManagerBackend` or
//!   standalone server root), survives LLM hot-swaps and `idle_unload_s`, never
//!   logs raw key material, and wipes keys via `std.crypto.secureZero` on lock
//!   or `deinit`.

const std = @import("std");
const builtin = @import("builtin");
const log = std.log.scoped(.l3_crypto);
const blob_io = @import("blob_io.zig");

const Aegis256 = std.crypto.aead.aegis.Aegis256;
const HmacSha256 = std.crypto.auth.hmac.sha2.HmacSha256;

/// Symmetric key length in bytes (256-bit).
pub const key_bytes: usize = Aegis256.key_length;
/// File-level random nonce length in bytes (256-bit).
pub const nonce_bytes: usize = Aegis256.nonce_length;
/// Per-frame/chunk authentication tag length in bytes (128-bit).
pub const tag_bytes: usize = Aegis256.tag_length;
/// Streaming AEAD chunk size in bytes (`64 KiB`).
pub const chunk_bytes: usize = 64 * 1024;
/// Maximum UTF-8 length of a `key_id` identifier.
pub const max_key_id_len: usize = 64;
/// Maximum simultaneous keys held in one `KeyRing` (vault key + per-session DEKs).
pub const max_keys: usize = 32;
/// Default `key_id` when omitted on `POST /v1/cache/key` or loaded via `--kv-key-fd`.
pub const default_key_id = "default";

/// Frame-type domain tag separating metadata frame nonces from payload chunks.
pub const frame_tag_meta: u8 = 0x01;
/// Frame-type domain tag for streaming payload chunks.
pub const frame_tag_payload: u8 = 0x02;

/// Errors returned by key parsing, validation, and `KeyRing` operations.
pub const KeyError = error{
    InvalidKeyId,
    InvalidKeyMaterial,
    KeyRingFull,
    FdReadFailed,
};

/// Validates a `key_id` (`1..=64` ASCII chars in `[a-zA-Z0-9._:-]`).
pub fn isValidKeyId(id: []const u8) bool {
    if (id.len == 0 or id.len > max_key_id_len) return false;
    for (id) |c| {
        const ok = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or
            c == '.' or c == '_' or c == ':' or c == '-';
        if (!ok) return false;
    }
    return true;
}

/// Deterministic non-zero 64-bit hash of a `key_id` (stored in outer unencrypted envelopes
/// so `open()` can preserve locked files and `POST /v1/cache/key` can index matching ones).
pub fn hashKeyId(key_id: []const u8) u64 {
    const v = std.hash.Wyhash.hash(0x6b65_7969_645f_3136, key_id);
    return if (v == 0) 1 else v;
}

/// Computes a non-zero keyed 64-bit hash (`HMAC-SHA256` truncated to 64 bits LE) over
/// `domain` + length-prefixed `slices` so Merkle addresses and filenames never leak prefixes.
pub fn deriveKeyedHash(key: *const [key_bytes]u8, domain: u64, slices: []const []const u8) u64 {
    var mac = HmacSha256.init(key);
    mac.update(std.mem.asBytes(&domain));
    for (slices) |s| {
        const len_u64: u64 = s.len;
        mac.update(std.mem.asBytes(&len_u64));
        if (s.len > 0) mac.update(s);
    }
    var out: [HmacSha256.mac_length]u8 = undefined;
    mac.final(&out);
    const v = std.mem.readInt(u64, out[0..8], .little);
    return if (v == 0) 1 else v;
}

/// Decodes a strict standard-base64 32-byte key (used by `POST /v1/cache/key`).
pub fn decodeKeyBase64(b64_in: []const u8) KeyError![key_bytes]u8 {
    const trimmed = std.mem.trim(u8, b64_in, " \t\r\n");
    const decoder = std.base64.standard.Decoder;
    const dec_len = decoder.calcSizeForSlice(trimmed) catch return error.InvalidKeyMaterial;
    if (dec_len != key_bytes) return error.InvalidKeyMaterial;
    var key: [key_bytes]u8 = undefined;
    decoder.decode(&key, trimmed) catch {
        std.crypto.secureZero(u8, &key);
        return error.InvalidKeyMaterial;
    };
    return key;
}

/// Decodes either 32 raw key bytes or base64-encoded 32-byte key material (used by `--kv-key-fd`).
pub fn decodeKeyMaterial(raw_in: []const u8) KeyError![key_bytes]u8 {
    if (raw_in.len == key_bytes) {
        return raw_in[0..key_bytes].*;
    }
    return decodeKeyBase64(raw_in);
}

/// Reads 32 raw bytes or base64 key material from an inherited file descriptor (`--kv-key-fd`).
pub fn readKeyFromFd(fd_num: i32) KeyError![key_bytes]u8 {
    if (fd_num < 0) return error.FdReadFailed;
    if (comptime builtin.os.tag != .linux) return error.FdReadFailed;

    var buf: [128]u8 = @splat(0);
    defer std.crypto.secureZero(u8, &buf);

    var total: usize = 0;
    while (total < buf.len) {
        const rc = std.os.linux.read(fd_num, buf[total..].ptr, buf.len - total);
        const signed: isize = @bitCast(rc);
        if (signed < 0) {
            const err_no: std.os.linux.E = @fromBackingInt(@intCast(@as(u16, @intCast(-signed))));
            if (err_no == .INTR) continue;
            return error.FdReadFailed;
        }
        if (signed == 0) break;
        total += @intCast(signed);
    }
    if (total == 0) return error.FdReadFailed;
    return decodeKeyMaterial(buf[0..total]);
}

/// Value copy of an active key returned by `KeyRing` lookups. Callers should `defer rk.wipe()`.
pub const ResolvedKey = struct {
    key_id_hash: u64,
    key: [key_bytes]u8,

    /// Securely wipes the copied key bytes from the stack.
    pub fn wipe(self: *ResolvedKey) void {
        std.crypto.secureZero(u8, &self.key);
    }
};

/// Result of resolving encryption policy for a single request (`#160`).
pub const KeyResolution = union(enum) {
    /// Cleartext L3 allowed (`plain` mode with no `"default"` key and `!require_key`).
    plaintext,
    /// Encrypt/decrypt L3 using the resolved key.
    encrypted: ResolvedKey,
    /// Caller specified `kv_key_id`, but that key is not currently loaded (NEVER write cleartext!).
    skip_missing_key,
    /// `--kv-require-key` is active and no `"default"` key is loaded (NEVER write cleartext!).
    skip_require_key,

    /// Wipes key bytes if `.encrypted`.
    pub fn wipe(self: *KeyResolution) void {
        switch (self.*) {
            .encrypted => |*rk| rk.wipe(),
            else => {},
        }
    }
};

/// Result returned by `KeyRing.setKey`.
pub const SetResult = struct {
    key_id_hash: u64,
    keys_loaded: u32,
};

/// Result returned by `KeyRing.removeKey`.
pub const RemoveResult = struct {
    removed: u32,
    keys_loaded: u32,
    key_id_hash: ?u64,
};

/// Non-sensitive status snapshot returned by `KeyRing.status` (`GET /v1/cache/key`).
pub const StatusSnapshot = struct {
    require_key: bool,
    keys_loaded: u32,
    key_ids: []const []const u8,
};

/// Thread-safe daemon-scoped L3 key ring holding up to `max_keys` 256-bit keys (`#160`).
pub const KeyRing = struct {
    const Slot = struct {
        active: bool = false,
        id_len: u8 = 0,
        id_buf: [max_key_id_len]u8 = @splat(0),
        key_id_hash: u64 = 0,
        key: [key_bytes]u8 = @splat(0),

        fn idSlice(self: *const Slot) []const u8 {
            return self.id_buf[0..self.id_len];
        }

        fn clear(self: *Slot) void {
            std.crypto.secureZero(u8, &self.key);
            std.crypto.secureZero(u8, &self.id_buf);
            self.active = false;
            self.id_len = 0;
            self.key_id_hash = 0;
        }
    };

    io: std.Io,
    mu: std.Io.Mutex = .init,
    require_key: bool = false,
    slots: [max_keys]Slot = @splat(.{}),

    /// Initializes an empty `KeyRing`.
    pub fn init(io: std.Io, require_key: bool) KeyRing {
        return .{
            .io = io,
            .require_key = require_key,
        };
    }

    /// Zeroizes all held key material in RAM.
    pub fn deinit(self: *KeyRing) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (&self.slots) |*s| s.clear();
    }

    /// Inserts or updates `(key_id, key)` idempotently. Never logs key material.
    pub fn setKey(self: *KeyRing, key_id: []const u8, key: *const [key_bytes]u8) KeyError!SetResult {
        if (!isValidKeyId(key_id)) return error.InvalidKeyId;
        const kh = hashKeyId(key_id);

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        var free_slot: ?usize = null;
        for (&self.slots, 0..) |*s, idx| {
            if (s.active) {
                if (std.mem.eql(u8, s.idSlice(), key_id)) {
                    s.key = key.*;
                    s.key_id_hash = kh;
                    return .{ .key_id_hash = kh, .keys_loaded = self.countLocked() };
                }
            } else if (free_slot == null) {
                free_slot = idx;
            }
        }
        const dst_idx = free_slot orelse return error.KeyRingFull;
        var dst = &self.slots[dst_idx];
        dst.active = true;
        dst.id_len = @intCast(key_id.len);
        @memcpy(dst.id_buf[0..key_id.len], key_id);
        dst.key_id_hash = kh;
        dst.key = key.*;
        return .{ .key_id_hash = kh, .keys_loaded = self.countLocked() };
    }

    /// Locks & zeroizes one `key_id` (when non-null) or ALL keys (when `null`).
    pub fn removeKey(self: *KeyRing, key_id: ?[]const u8) RemoveResult {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        var removed: u32 = 0;
        var kh: ?u64 = null;
        if (key_id) |target| {
            kh = hashKeyId(target);
            for (&self.slots) |*s| {
                if (s.active and std.mem.eql(u8, s.idSlice(), target)) {
                    s.clear();
                    removed += 1;
                }
            }
        } else {
            for (&self.slots) |*s| {
                if (s.active) {
                    s.clear();
                    removed += 1;
                }
            }
        }
        return .{
            .removed = removed,
            .keys_loaded = self.countLocked(),
            .key_id_hash = kh,
        };
    }

    /// Returns a stack copy of the key for `key_id`, or `null` if locked/absent.
    pub fn getById(self: *KeyRing, key_id: []const u8) ?ResolvedKey {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (&self.slots) |*s| {
            if (s.active and std.mem.eql(u8, s.idSlice(), key_id)) {
                return .{ .key_id_hash = s.key_id_hash, .key = s.key };
            }
        }
        return null;
    }

    /// Returns a stack copy of the key matching `key_id_hash`, or `null` if locked/absent.
    pub fn getByHash(self: *KeyRing, key_id_hash: u64) ?ResolvedKey {
        if (key_id_hash == 0) return null;
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (&self.slots) |*s| {
            if (s.active and s.key_id_hash == key_id_hash) {
                return .{ .key_id_hash = s.key_id_hash, .key = s.key };
            }
        }
        return null;
    }

    /// Returns the number of currently unlocked keys.
    pub fn count(self: *KeyRing) u32 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.countLocked();
    }

    /// Copies currently loaded `key_id` strings into caller-supplied buffers (zero alloc, zero key exposure).
    pub fn status(
        self: *KeyRing,
        out_ids: *[max_keys][]const u8,
        str_buf: *[max_keys * max_key_id_len]u8,
    ) StatusSnapshot {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var n: usize = 0;
        var off: usize = 0;
        for (&self.slots) |*s| {
            if (!s.active) continue;
            const id = s.idSlice();
            @memcpy(str_buf[off .. off + id.len], id);
            out_ids[n] = str_buf[off .. off + id.len];
            off += id.len;
            n += 1;
        }
        return .{
            .require_key = self.require_key,
            .keys_loaded = @intCast(n),
            .key_ids = out_ids[0..n],
        };
    }

    /// Resolves L3 encryption policy for a request's optional `kv_key_id` (`#160`).
    /// Never downgrades an explicit `kv_key_id` or `require_key` to cleartext.
    pub fn resolveForRequest(self: *KeyRing, kv_key_id: ?[]const u8) KeyResolution {
        if (kv_key_id) |raw_id| {
            if (raw_id.len > 0) {
                if (self.getById(raw_id)) |rk| return .{ .encrypted = rk };
                return .skip_missing_key;
            }
        }
        if (self.getById(default_key_id)) |rk| return .{ .encrypted = rk };
        if (self.require_key) return .skip_require_key;
        return .plaintext;
    }

    fn countLocked(self: *const KeyRing) u32 {
        var n: u32 = 0;
        for (self.slots) |s| {
            if (s.active) n += 1;
        }
        return n;
    }
};

// =============================================================================
// Streaming Chunked AEAD (`Aegis256`)
// =============================================================================

/// Computes the exact encrypted byte size (`ciphertext + tags`) for `plain_len` bytes
/// split into `chunk_bytes` (`64 KiB`) AEAD chunks.
pub fn encryptedPayloadSize(plain_len: u64) ?u64 {
    if (plain_len == 0) return 0;
    const chunks = (plain_len - 1) / chunk_bytes + 1;
    const tag_total = std.math.mul(u64, chunks, tag_bytes) catch return null;
    return std.math.add(u64, plain_len, tag_total) catch null;
}

/// Derives a unique per-chunk nonce from `file_nonce`, `frame_tag`, and `chunk_index`.
fn deriveChunkNonce(file_nonce: *const [nonce_bytes]u8, frame_tag: u8, chunk_index: u64) [nonce_bytes]u8 {
    var n = file_nonce.*;
    var idx_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &idx_bytes, chunk_index, .little);
    for (0..8) |i| n[i] ^= idx_bytes[i];
    n[8] ^= frame_tag;
    return n;
}

/// Builds per-chunk AAD binding `outer_aad`, `frame_tag`, `chunk_index`, `chunk_len`, and `is_final`.
fn buildChunkAad(
    buf: []u8,
    outer_aad: []const u8,
    frame_tag: u8,
    chunk_index: u64,
    chunk_len: u32,
    is_final: bool,
) []const u8 {
    std.debug.assert(buf.len >= outer_aad.len + 14);
    @memcpy(buf[0..outer_aad.len], outer_aad);
    var off = outer_aad.len;
    buf[off] = frame_tag;
    off += 1;
    std.mem.writeInt(u64, buf[off..][0..8], chunk_index, .little);
    off += 8;
    std.mem.writeInt(u32, buf[off..][0..4], chunk_len, .little);
    off += 4;
    buf[off] = if (is_final) 1 else 0;
    off += 1;
    return buf[0..off];
}

/// Encrypts a single variable-length metadata frame (`meta_plain`) into `meta_ct` + `meta_tag`.
pub fn encryptMetaFrame(
    meta_ct: []u8,
    meta_tag: *[tag_bytes]u8,
    meta_plain: []const u8,
    outer_aad: []const u8,
    key: *const [key_bytes]u8,
    file_nonce: *const [nonce_bytes]u8,
) void {
    std.debug.assert(meta_ct.len == meta_plain.len);
    var aad_buf: [256]u8 = undefined;
    const aad = buildChunkAad(&aad_buf, outer_aad, frame_tag_meta, 0, @intCast(meta_plain.len), true);
    const nonce = deriveChunkNonce(file_nonce, frame_tag_meta, 0);
    Aegis256.encrypt(meta_ct, meta_tag, meta_plain, aad, nonce, key.*);
}

/// Authenticates and decrypts a single metadata frame (`meta_ct` + `meta_tag`) into `meta_plain`.
pub fn decryptMetaFrame(
    meta_plain: []u8,
    meta_ct: []const u8,
    meta_tag: [tag_bytes]u8,
    outer_aad: []const u8,
    key: *const [key_bytes]u8,
    file_nonce: *const [nonce_bytes]u8,
) blob_io.Error!void {
    if (meta_plain.len != meta_ct.len) return error.CorruptOrMissing;
    var aad_buf: [256]u8 = undefined;
    const aad = buildChunkAad(&aad_buf, outer_aad, frame_tag_meta, 0, @intCast(meta_ct.len), true);
    const nonce = deriveChunkNonce(file_nonce, frame_tag_meta, 0);
    Aegis256.decrypt(meta_plain, meta_ct, meta_tag, aad, nonce, key.*) catch return error.CorruptOrMissing;
}

/// Atomically writes `outer_hdr`, optional `meta_frame` (pre-encrypted `ct || tag`), and
/// streaming `64 KiB` `Aegis256`-encrypted scatter-gather `payload_slices` via `.tmp` + `rename`.
/// Uses one reusable `64 KiB` buffer (zero bulk payload copies in RAM).
pub fn writeEncryptedSlicesAtomic(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    tmp_name: []const u8,
    final_name: []const u8,
    outer_hdr: []const u8,
    meta_ct: []const u8,
    meta_tag: ?[tag_bytes]u8,
    outer_aad: []const u8,
    key: *const [key_bytes]u8,
    file_nonce: *const [nonce_bytes]u8,
    payload_slices: []const []const u8,
) blob_io.Error!u64 {
    var total_plain: u64 = 0;
    for (payload_slices) |s| {
        total_plain = std.math.add(u64, total_plain, s.len) catch return error.IoFailed;
    }

    const plain_buf = try gpa.alloc(u8, chunk_bytes);
    defer {
        std.crypto.secureZero(u8, plain_buf);
        gpa.free(plain_buf);
    }
    const ct_buf = try gpa.alloc(u8, chunk_bytes + tag_bytes);
    defer gpa.free(ct_buf);

    const file = dir.createFile(io, tmp_name, .{ .truncate = true }) catch return error.IoFailed;
    var off: u64 = 0;
    var write_ok = true;

    blk: {
        blob_io.writeAllAt(io, file, outer_hdr, &off) catch {
            write_ok = false;
            break :blk;
        };
        if (meta_ct.len > 0) {
            blob_io.writeAllAt(io, file, meta_ct, &off) catch {
                write_ok = false;
                break :blk;
            };
        }
        if (meta_tag) |mt| {
            blob_io.writeAllAt(io, file, &mt, &off) catch {
                write_ok = false;
                break :blk;
            };
        }

        var remaining = total_plain;
        var si: usize = 0;
        var s_off: usize = 0;
        var chunk_idx: u64 = 1;
        var aad_buf: [256]u8 = undefined;

        while (remaining > 0) {
            const take: usize = @intCast(@min(@as(u64, chunk_bytes), remaining));
            var filled: usize = 0;
            while (filled < take) {
                while (si < payload_slices.len and s_off >= payload_slices[si].len) {
                    si += 1;
                    s_off = 0;
                }
                const avail = payload_slices[si].len - s_off;
                const copy_n = @min(avail, take - filled);
                @memcpy(plain_buf[filled .. filled + copy_n], payload_slices[si][s_off .. s_off + copy_n]);
                filled += copy_n;
                s_off += copy_n;
            }
            remaining -= take;
            const is_final = (remaining == 0);
            const aad = buildChunkAad(&aad_buf, outer_aad, frame_tag_payload, chunk_idx, @intCast(take), is_final);
            const nonce = deriveChunkNonce(file_nonce, frame_tag_payload, chunk_idx);
            var tag: [tag_bytes]u8 = undefined;
            Aegis256.encrypt(ct_buf[0..take], &tag, plain_buf[0..take], aad, nonce, key.*);
            @memcpy(ct_buf[take .. take + tag_bytes], &tag);

            blob_io.writeAllAt(io, file, ct_buf[0 .. take + tag_bytes], &off) catch {
                write_ok = false;
                break :blk;
            };
            chunk_idx += 1;
        }
    }

    file.close(io);
    if (!write_ok) {
        dir.deleteFile(io, tmp_name) catch |err| log.debug("delete failed enc .tmp {s}: {t}", .{ tmp_name, err });
        return error.IoFailed;
    }

    std.Io.Dir.rename(dir, tmp_name, dir, final_name, io) catch |err| {
        log.warn("atomic rename {s} -> {s} failed: {t}", .{ tmp_name, final_name, err });
        dir.deleteFile(io, tmp_name) catch |derr| log.debug("delete enc .tmp after rename failure: {t}", .{derr});
        return error.IoFailed;
    };
    return off;
}

/// Streams encrypted `64 KiB` chunks from `file` starting at `start_off`, verifies each
/// `Aegis256` authentication tag, and scatters plaintext directly into `dst_slices`.
/// Returns total encrypted bytes consumed from `file`.
pub fn readDecryptedIntoSlices(
    gpa: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    start_off: u64,
    plain_len: u64,
    outer_aad: []const u8,
    key: *const [key_bytes]u8,
    file_nonce: *const [nonce_bytes]u8,
    dst_slices: []const []u8,
) blob_io.Error!u64 {
    var dst_total: u64 = 0;
    for (dst_slices) |d| dst_total += d.len;
    if (dst_total != plain_len) return error.CorruptOrMissing;
    if (plain_len == 0) return 0;

    const ct_buf = try gpa.alloc(u8, chunk_bytes + tag_bytes);
    defer gpa.free(ct_buf);
    const plain_buf = try gpa.alloc(u8, chunk_bytes);
    defer {
        std.crypto.secureZero(u8, plain_buf);
        gpa.free(plain_buf);
    }

    var off = start_off;
    var remaining = plain_len;
    var di: usize = 0;
    var d_off: usize = 0;
    var chunk_idx: u64 = 1;
    var aad_buf: [256]u8 = undefined;

    while (remaining > 0) {
        const take: usize = @intCast(@min(@as(u64, chunk_bytes), remaining));
        try blob_io.readAllAt(io, file, ct_buf[0 .. take + tag_bytes], &off);
        remaining -= take;
        const is_final = (remaining == 0);
        const aad = buildChunkAad(&aad_buf, outer_aad, frame_tag_payload, chunk_idx, @intCast(take), is_final);
        const nonce = deriveChunkNonce(file_nonce, frame_tag_payload, chunk_idx);
        const tag: [tag_bytes]u8 = ct_buf[take .. take + tag_bytes][0..tag_bytes].*;
        Aegis256.decrypt(plain_buf[0..take], ct_buf[0..take], tag, aad, nonce, key.*) catch return error.CorruptOrMissing;

        var copied: usize = 0;
        while (copied < take) {
            while (di < dst_slices.len and d_off >= dst_slices[di].len) {
                di += 1;
                d_off = 0;
            }
            const avail = dst_slices[di].len - d_off;
            const copy_n = @min(avail, take - copied);
            @memcpy(dst_slices[di][d_off .. d_off + copy_n], plain_buf[copied .. copied + copy_n]);
            copied += copy_n;
            d_off += copy_n;
        }
        chunk_idx += 1;
    }

    return off - start_off;
}

// =============================================================================
// Unit tests (zero leaks, zero GPU)
// =============================================================================

test "KeyRing set/resolve/lock zeroizes keys and never downgrades explicit kv_key_id to plaintext (#160)" {
    const io = std.testing.io;
    var ring = KeyRing.init(io, false);
    defer ring.deinit();

    // Base64 decode validation
    const raw_key: [key_bytes]u8 = @splat(0x42);
    var b64_buf: [64]u8 = undefined;
    const b64 = std.base64.standard.Encoder.encode(&b64_buf, &raw_key);
    const decoded = try decodeKeyBase64(b64);
    try std.testing.expectEqualSlices(u8, &raw_key, &decoded);
    try std.testing.expectError(error.InvalidKeyMaterial, decodeKeyBase64("short"));
    try std.testing.expectError(error.InvalidKeyId, ring.setKey("bad id with spaces", &raw_key));

    // Empty ring: plain allowed when kv_key_id == null, but explicit kv_key_id is NEVER plaintext!
    try std.testing.expect(ring.resolveForRequest(null) == .plaintext);
    try std.testing.expect(ring.resolveForRequest("vault:0123456789abcdef") == .skip_missing_key);

    // Register vault key
    const set_res = try ring.setKey("vault:0123456789abcdef", &raw_key);
    try std.testing.expectEqual(@as(u32, 1), set_res.keys_loaded);

    var resolved = ring.resolveForRequest("vault:0123456789abcdef");
    defer resolved.wipe();
    try std.testing.expect(resolved == .encrypted);
    try std.testing.expectEqualSlices(u8, &raw_key, &resolved.encrypted.key);

    // Non-matching key_id still never falls back to plaintext
    try std.testing.expect(ring.resolveForRequest("vault:other") == .skip_missing_key);

    // Status exposes key_ids without exposing raw key bytes
    var id_slices: [max_keys][]const u8 = undefined;
    var str_buf: [max_keys * max_key_id_len]u8 = undefined;
    const st = ring.status(&id_slices, &str_buf);
    try std.testing.expectEqual(@as(u32, 1), st.keys_loaded);
    try std.testing.expectEqualStrings("vault:0123456789abcdef", st.key_ids[0]);

    // Lock wipes key bytes in RAM and drops resolution
    const rem = ring.removeKey(null);
    try std.testing.expectEqual(@as(u32, 1), rem.removed);
    try std.testing.expectEqual(@as(u32, 0), rem.keys_loaded);
    try std.testing.expect(ring.resolveForRequest("vault:0123456789abcdef") == .skip_missing_key);

    // require_key=true forbids cleartext even when kv_key_id == null
    var strict_ring = KeyRing.init(io, true);
    defer strict_ring.deinit();
    try std.testing.expect(strict_ring.resolveForRequest(null) == .skip_require_key);
}

test "streaming Aegis256 multi-chunk round-trip, wrong-key rejection, and 1-bit tamper detection (#160)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_l3_crypto_aegis";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    // Multi-chunk payload spanning 2.3 chunks (~150 KiB) across 3 scatter-gather slices.
    const part1 = try gpa.alloc(u8, 70_000);
    defer gpa.free(part1);
    const part2 = try gpa.alloc(u8, 65_536);
    defer gpa.free(part2);
    const part3 = try gpa.alloc(u8, 14_464);
    defer gpa.free(part3);
    for (part1, 0..) |*b, i| b.* = @truncate(i * 31 + 7);
    for (part2, 0..) |*b, i| b.* = @truncate(i * 17 + 3);
    for (part3, 0..) |*b, i| b.* = @truncate(i * 13 + 11);

    const key_a: [key_bytes]u8 = @splat(0xAA);
    const key_b: [key_bytes]u8 = @splat(0xBB);
    var nonce: [nonce_bytes]u8 = undefined;
    io.random(&nonce);

    const outer_hdr = "HDR16BYTES_12345";
    const meta_plain = "secret-tokens-header-payload";
    var meta_ct: [meta_plain.len]u8 = undefined;
    var meta_tag: [tag_bytes]u8 = undefined;
    encryptMetaFrame(&meta_ct, &meta_tag, meta_plain, outer_hdr, &key_a, &nonce);

    const written = try writeEncryptedSlicesAtomic(
        gpa,
        io,
        dir,
        "blob.tmp",
        "blob.enc",
        outer_hdr,
        &meta_ct,
        meta_tag,
        outer_hdr,
        &key_a,
        &nonce,
        &.{ part1, part2, part3 },
    );
    const plain_total: u64 = part1.len + part2.len + part3.len;
    const enc_payload_len = encryptedPayloadSize(plain_total).?;
    try std.testing.expectEqual(@as(u64, outer_hdr.len + meta_ct.len + tag_bytes + enc_payload_len), written);

    // 1. Valid decrypt into scatter-gather destinations
    const out1 = try gpa.alloc(u8, part1.len);
    defer gpa.free(out1);
    const out2 = try gpa.alloc(u8, part2.len);
    defer gpa.free(out2);
    const out3 = try gpa.alloc(u8, part3.len);
    defer gpa.free(out3);

    {
        const f = try dir.openFile(io, "blob.enc", .{});
        defer f.close(io);
        var got_meta: [meta_plain.len]u8 = undefined;
        try decryptMetaFrame(&got_meta, &meta_ct, meta_tag, outer_hdr, &key_a, &nonce);
        try std.testing.expectEqualStrings(meta_plain, &got_meta);

        // Wrong key rejected on metadata frame
        try std.testing.expectError(error.CorruptOrMissing, decryptMetaFrame(&got_meta, &meta_ct, meta_tag, outer_hdr, &key_b, &nonce));

        const start_off: u64 = outer_hdr.len + meta_ct.len + tag_bytes;
        const consumed = try readDecryptedIntoSlices(gpa, io, f, start_off, plain_total, outer_hdr, &key_a, &nonce, &.{ out1, out2, out3 });
        try std.testing.expectEqual(enc_payload_len, consumed);
        try std.testing.expectEqualSlices(u8, part1, out1);
        try std.testing.expectEqualSlices(u8, part2, out2);
        try std.testing.expectEqualSlices(u8, part3, out3);

        // Wrong key rejected on payload
        try std.testing.expectError(
            error.CorruptOrMissing,
            readDecryptedIntoSlices(gpa, io, f, start_off, plain_total, outer_hdr, &key_b, &nonce, &.{ out1, out2, out3 }),
        );
    }

    // 2. Flip 1 bit in chunk 2 on disk -> authenticated decrypt fails cleanly
    {
        const f = try dir.openFile(io, "blob.enc", .{ .mode = .read_write });
        defer f.close(io);
        const flip_off: u64 = outer_hdr.len + meta_ct.len + tag_bytes + chunk_bytes + 100;
        var one: [1]u8 = undefined;
        _ = try f.readPositionalAll(io, &one, flip_off);
        one[0] ^= 0x01;
        try f.writePositionalAll(io, &one, flip_off);

        const start_off: u64 = outer_hdr.len + meta_ct.len + tag_bytes;
        try std.testing.expectError(
            error.CorruptOrMissing,
            readDecryptedIntoSlices(gpa, io, f, start_off, plain_total, outer_hdr, &key_a, &nonce, &.{ out1, out2, out3 }),
        );
    }
}
