//! Content-addressed host-RAM media store (`POST /v1/media` + `neutrino://media/<sha256>`, `#159`).
//!
//! Eliminates repeated multi-megabyte base64 image re-uploads across multi-turn
//! multimodal agent sessions (`tau #31`) while guaranteeing **100 % KV prefix cache
//! invariance**: resolving `neutrino://media/<sha256>` produces the exact same
//! `vision.RgbImage` (and therefore the exact same `mm_vision.hashRgbImage` and
//! `RadixPageCache` virtual token keys) as sending inline `data:image/...;base64,...`.
//!
//! Holds **0 MiB VRAM** at all times and enforces a strict host-RAM LRU cap
//! (`default_max_bytes = 256 MiB`, `default_max_entries = 256`).

const std = @import("std");
const log = std.log.scoped(.http);
const vision = @import("vision");
const transport = @import("http_transport.zig");
const openai = @import("openai.zig");
const mm_vision = @import("mm_vision.zig");

const Allocator = std.mem.Allocator;

/// Canonical lightweight URI prefix accepted inside `image_url.url` (`#159`).
pub const uri_prefix: []const u8 = "neutrino://media/";
/// Default host-RAM ceiling for cached raw + decoded media entries (`256 MiB`).
pub const default_max_bytes: usize = 256 << 20;
/// Default maximum number of cached media handles.
pub const default_max_entries: usize = 256;

/// Errors returned while storing or resolving content-addressed media handles (`#159`).
pub const ResolveError = error{
    MediaNotFound,
    InvalidMediaUri,
} || vision.image.Error;

/// Metadata returned when storing an image via `MediaStore.putEncodedBytes`.
pub const PutResult = struct {
    digest: [32]u8,
    bytes: usize,
    width: u32,
    height: u32,
    cached: bool,
};

/// Metadata returned by `MediaStore.stat`.
pub const StatResult = struct {
    digest: [32]u8,
    bytes: usize,
    width: u32,
    height: u32,
    decoded: bool,
};

const Entry = struct {
    raw_bytes: []u8,
    width: u32,
    height: u32,
    pixels: ?[]u8,
    last_use: u64,

    fn byteSize(self: Entry) usize {
        return self.raw_bytes.len + if (self.pixels) |p| p.len else 0;
    }

    fn deinit(self: *Entry, gpa: Allocator) void {
        gpa.free(self.raw_bytes);
        if (self.pixels) |p| gpa.free(p);
        self.* = undefined;
    }
};

/// Computes the canonical SHA-256 digest of raw encoded image bytes.
pub fn sha256Bytes(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &out, .{});
    return out;
}

/// Formats a 32-byte SHA-256 digest into 64 lowercase hexadecimal ASCII characters.
pub fn formatHex(digest: [32]u8) [64]u8 {
    const hex = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = hex[b >> 4];
        out[i * 2 + 1] = hex[b & 0x0f];
    }
    return out;
}

/// Formats a 32-byte SHA-256 digest into `"neutrino://media/<64-hex>"`.
pub fn formatMediaUri(digest: [32]u8) [uri_prefix.len + 64]u8 {
    var out: [uri_prefix.len + 64]u8 = undefined;
    @memcpy(out[0..uri_prefix.len], uri_prefix);
    const hex = formatHex(digest);
    @memcpy(out[uri_prefix.len..], &hex);
    return out;
}

fn hexNibble(c: u8) ?u4 {
    return switch (c) {
        '0'...'9' => @intCast(c - '0'),
        'a'...'f' => @intCast(c - 'a' + 10),
        'A'...'F' => @intCast(c - 'A' + 10),
        else => null,
    };
}

/// Parses a 64-character hexadecimal SHA-256 string into a 32-byte digest.
pub fn parseHexDigest(hex_str: []const u8) ?[32]u8 {
    if (hex_str.len != 64) return null;
    var out: [32]u8 = undefined;
    for (0..32) |i| {
        const hi = hexNibble(hex_str[i * 2]) orelse return null;
        const lo = hexNibble(hex_str[i * 2 + 1]) orelse return null;
        out[i] = (@as(u8, hi) << 4) | @as(u8, lo);
    }
    return out;
}

/// True when `uri` (ignoring surrounding ASCII whitespace) starts with `"neutrino://media/"`.
pub fn isMediaUri(uri: []const u8) bool {
    const trimmed = std.mem.trim(u8, uri, " \t\r\n");
    return std.mem.startsWith(u8, trimmed, uri_prefix);
}

/// Parses `"neutrino://media/<64-hex>"` into its 32-byte SHA-256 digest, or `null` if invalid.
pub fn parseMediaUri(uri: []const u8) ?[32]u8 {
    const trimmed = std.mem.trim(u8, uri, " \t\r\n");
    if (!std.mem.startsWith(u8, trimmed, uri_prefix)) return null;
    return parseHexDigest(trimmed[uri_prefix.len..]);
}

/// Thread-safe, bounded-memory, content-addressed host-RAM image store (`#159`).
pub const MediaStore = struct {
    gpa: Allocator,
    max_bytes: usize = default_max_bytes,
    max_entries: usize = default_max_entries,
    mu: std.Io.Mutex = .init,
    entries: std.AutoHashMapUnmanaged([32]u8, Entry) = .empty,
    total_bytes: usize = 0,
    tick: u64 = 0,

    /// Initializes an empty `MediaStore` with the default 256 MiB / 256-entry LRU budget.
    pub fn init(gpa: Allocator) MediaStore {
        return .{ .gpa = gpa };
    }

    /// Initializes an empty `MediaStore` with explicit byte and entry ceilings (for tests).
    pub fn initWithLimits(gpa: Allocator, max_bytes: usize, max_entries: usize) MediaStore {
        return .{
            .gpa = gpa,
            .max_bytes = max_bytes,
            .max_entries = max_entries,
        };
    }

    /// Frees all cached raw image payloads, decoded RGB buffers, and hash map storage.
    pub fn deinit(self: *MediaStore) void {
        var it = self.entries.valueIterator();
        while (it.next()) |entry| entry.deinit(self.gpa);
        self.entries.deinit(self.gpa);
        self.total_bytes = 0;
    }

    fn evictForLocked(self: *MediaStore, need_bytes: usize, adding_new: bool) void {
        const target_entries = if (adding_new and self.max_entries > 0) self.max_entries - 1 else self.max_entries;
        while (self.entries.count() > 0 and
            (self.total_bytes + need_bytes > self.max_bytes or self.entries.count() > target_entries))
        {
            var oldest_key: ?[32]u8 = null;
            var oldest_tick: u64 = std.math.maxInt(u64);
            var it = self.entries.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.last_use < oldest_tick) {
                    oldest_tick = kv.value_ptr.last_use;
                    oldest_key = kv.key_ptr.*;
                }
            }
            const victim_key = oldest_key orelse break;
            if (self.entries.fetchRemove(victim_key)) |removed| {
                var val = removed.value;
                self.total_bytes -= val.byteSize();
                val.deinit(self.gpa);
            }
        }
    }

    /// Validates, decodes, and caches raw encoded image bytes (`PNG`/`JPEG`/`BMP`/`PPM`),
    /// returning its canonical SHA-256 handle (`POST /v1/media`, `#159`).
    pub fn putEncodedBytes(self: *MediaStore, io: std.Io, raw_bytes: []const u8) ResolveError!PutResult {
        const digest = sha256Bytes(raw_bytes);

        // Fast path: already cached & decoded.
        self.mu.lockUncancelable(io);
        if (self.entries.getPtr(digest)) |existing| {
            if (existing.pixels != null) {
                self.tick += 1;
                existing.last_use = self.tick;
                const res: PutResult = .{
                    .digest = digest,
                    .bytes = existing.raw_bytes.len,
                    .width = existing.width,
                    .height = existing.height,
                    .cached = true,
                };
                self.mu.unlock(io);
                return res;
            }
        }
        self.mu.unlock(io);

        // Validate & decode outside the lock so concurrent requests never stall on PNG/JPEG zlib.
        var rgb = try vision.image.decode(self.gpa, raw_bytes);
        errdefer rgb.deinit(self.gpa);

        const raw_copy = try self.gpa.dupe(u8, raw_bytes);
        errdefer self.gpa.free(raw_copy);

        const entry_bytes = raw_copy.len + rgb.pixels.len;
        const w = rgb.width;
        const h = rgb.height;

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);

        if (self.entries.getPtr(digest)) |existing| {
            // Upgrade lazy raw-only entry or coalesce concurrent put.
            self.tick += 1;
            existing.last_use = self.tick;
            existing.width = w;
            existing.height = h;
            self.gpa.free(raw_copy);
            if (existing.pixels == null and self.total_bytes + rgb.pixels.len <= self.max_bytes) {
                existing.pixels = rgb.pixels;
                self.total_bytes += rgb.pixels.len;
            } else {
                rgb.deinit(self.gpa);
            }
            return .{
                .digest = digest,
                .bytes = existing.raw_bytes.len,
                .width = w,
                .height = h,
                .cached = true,
            };
        }

        if (entry_bytes > self.max_bytes or self.max_entries == 0) {
            // Valid image, but exceeds total cache ceiling: return digest without blowing RAM cap.
            self.gpa.free(raw_copy);
            rgb.deinit(self.gpa);
            return .{
                .digest = digest,
                .bytes = raw_bytes.len,
                .width = w,
                .height = h,
                .cached = false,
            };
        }

        self.evictForLocked(entry_bytes, true);
        self.tick += 1;
        try self.entries.put(self.gpa, digest, .{
            .raw_bytes = raw_copy,
            .width = w,
            .height = h,
            .pixels = rgb.pixels,
            .last_use = self.tick,
        });
        self.total_bytes += entry_bytes;
        return .{
            .digest = digest,
            .bytes = raw_bytes.len,
            .width = w,
            .height = h,
            .cached = false,
        };
    }

    /// Best-effort auto-ingest of an already-decoded inline image (so Turn 1 inline base64
    /// can switch to `neutrino://media/<sha256>` on Turn 2 with zero re-upload and 0 KV invalidation).
    pub fn putDecodedIfAbsent(self: *MediaStore, io: std.Io, raw_bytes: []const u8, rgb: vision.RgbImage) void {
        const digest = sha256Bytes(raw_bytes);
        const entry_bytes = raw_bytes.len + rgb.pixels.len;
        if (entry_bytes > self.max_bytes or self.max_entries == 0) return;

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);

        if (self.entries.getPtr(digest)) |existing| {
            self.tick += 1;
            existing.last_use = self.tick;
            if (existing.pixels == null and self.total_bytes + rgb.pixels.len <= self.max_bytes) {
                const pix = self.gpa.dupe(u8, rgb.pixels) catch return;
                existing.pixels = pix;
                existing.width = rgb.width;
                existing.height = rgb.height;
                self.total_bytes += pix.len;
            }
            return;
        }

        const raw_copy = self.gpa.dupe(u8, raw_bytes) catch return;
        const pix_copy = self.gpa.dupe(u8, rgb.pixels) catch {
            self.gpa.free(raw_copy);
            return;
        };
        self.evictForLocked(entry_bytes, true);
        self.tick += 1;
        self.entries.put(self.gpa, digest, .{
            .raw_bytes = raw_copy,
            .width = rgb.width,
            .height = rgb.height,
            .pixels = pix_copy,
            .last_use = self.tick,
        }) catch {
            self.gpa.free(raw_copy);
            self.gpa.free(pix_copy);
            return;
        };
        self.total_bytes += entry_bytes;
    }

    /// Lazily stores freshly generated image bytes (`POST /v1/images/generations|edits`) without
    /// paying PNG decode cost unless later referenced for vision (`getRgb`). Returns the SHA-256 digest.
    pub fn putGeneratedBytes(self: *MediaStore, io: std.Io, raw_bytes: []const u8, width: u32, height: u32) ?[32]u8 {
        const digest = sha256Bytes(raw_bytes);
        if (raw_bytes.len > self.max_bytes or self.max_entries == 0) return null;

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);

        if (self.entries.getPtr(digest)) |existing| {
            self.tick += 1;
            existing.last_use = self.tick;
            return digest;
        }

        const raw_copy = self.gpa.dupe(u8, raw_bytes) catch return null;
        self.evictForLocked(raw_copy.len, true);
        self.tick += 1;
        self.entries.put(self.gpa, digest, .{
            .raw_bytes = raw_copy,
            .width = width,
            .height = height,
            .pixels = null,
            .last_use = self.tick,
        }) catch {
            self.gpa.free(raw_copy);
            return null;
        };
        self.total_bytes += raw_copy.len;
        return digest;
    }

    /// Resolves `digest` into a caller-owned `vision.RgbImage` (promoting lazy raw-only entries
    /// once on first vision read so subsequent turns are pure memcpy).
    pub fn getRgb(self: *MediaStore, io: std.Io, out_gpa: Allocator, digest: [32]u8) ResolveError!vision.RgbImage {
        self.mu.lockUncancelable(io);
        if (self.entries.getPtr(digest)) |entry| {
            self.tick += 1;
            entry.last_use = self.tick;
            if (entry.pixels) |pix| {
                const w = entry.width;
                const h = entry.height;
                const out_pix = out_gpa.dupe(u8, pix) catch |err| {
                    self.mu.unlock(io);
                    return err;
                };
                self.mu.unlock(io);
                return .{ .width = w, .height = h, .pixels = out_pix };
            }
            // Lazy entry (from `/v1/images/*`): copy raw bytes to decode outside the lock.
            const raw_tmp = out_gpa.dupe(u8, entry.raw_bytes) catch |err| {
                self.mu.unlock(io);
                return err;
            };
            self.mu.unlock(io);
            defer out_gpa.free(raw_tmp);

            var decoded = try vision.image.decode(out_gpa, raw_tmp);
            errdefer decoded.deinit(out_gpa);

            // Best-effort cache promotion so subsequent turns skip PNG decode.
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            if (self.entries.getPtr(digest)) |e2| {
                if (e2.pixels == null and e2.raw_bytes.len + decoded.pixels.len <= self.max_bytes) {
                    if (self.gpa.dupe(u8, decoded.pixels)) |cached_pix| {
                        self.evictForLocked(cached_pix.len, false);
                        if (self.entries.getPtr(digest)) |e3| {
                            if (e3.pixels == null) {
                                e3.pixels = cached_pix;
                                e3.width = decoded.width;
                                e3.height = decoded.height;
                                self.total_bytes += cached_pix.len;
                            } else {
                                self.gpa.free(cached_pix);
                            }
                        } else {
                            self.gpa.free(cached_pix);
                        }
                    } else |err| {
                        log.debug("media store lazy pixel promotion skipped: {t}", .{err});
                    }
                }
            }
            return decoded;
        }
        self.mu.unlock(io);
        return error.MediaNotFound;
    }

    /// Resolves `digest` into a caller-owned copy of the raw encoded image bytes (for `/v1/images/edits`).
    pub fn getRawBytes(self: *MediaStore, io: std.Io, out_gpa: Allocator, digest: [32]u8) ResolveError![]u8 {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const entry = self.entries.getPtr(digest) orelse return error.MediaNotFound;
        self.tick += 1;
        entry.last_use = self.tick;
        return try out_gpa.dupe(u8, entry.raw_bytes);
    }

    /// Looks up cached handle metadata without copying pixels (`GET`/`HEAD /v1/media/<sha256>`).
    pub fn stat(self: *MediaStore, io: std.Io, digest: [32]u8) ?StatResult {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const entry = self.entries.getPtr(digest) orelse return null;
        return .{
            .digest = digest,
            .bytes = entry.raw_bytes.len,
            .width = entry.width,
            .height = entry.height,
            .decoded = entry.pixels != null,
        };
    }

    /// Removes `digest` from the store, returning true if it existed (`DELETE /v1/media/<sha256>`).
    pub fn remove(self: *MediaStore, io: std.Io, digest: [32]u8) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.entries.fetchRemove(digest)) |removed| {
            var val = removed.value;
            self.total_bytes -= val.byteSize();
            val.deinit(self.gpa);
            return true;
        }
        return false;
    }
};

/// Resolves either a lightweight `"neutrino://media/<sha256>"` handle or an inline
/// `data:image/...;base64,...` / raw base64 payload into an owned `vision.RgbImage` (`#159`).
/// When `store` is non-null, inline images are best-effort auto-cached under their SHA-256
/// digest so subsequent turns can switch to handles with zero re-upload and 0 KV invalidation.
pub fn resolveImageUrl(
    store: ?*MediaStore,
    io: std.Io,
    gpa: Allocator,
    url: []const u8,
) ResolveError!vision.RgbImage {
    if (isMediaUri(url)) {
        const digest = parseMediaUri(url) orelse return error.InvalidMediaUri;
        const s = store orelse return error.MediaNotFound;
        return s.getRgb(io, gpa, digest);
    }
    const raw = try vision.image.decodeDataUriRaw(gpa, url);
    defer gpa.free(raw);
    var rgb = try vision.image.decode(gpa, raw);
    errdefer rgb.deinit(gpa);
    if (store) |s| s.putDecodedIfAbsent(io, raw, rgb);
    return rgb;
}

/// Resolves either `"neutrino://media/<sha256>"` or inline base64/data-URI into raw encoded
/// image bytes (used by `POST /v1/images/edits` so clients can reference prior images by handle).
pub fn resolveImageRawBytes(
    store: ?*MediaStore,
    io: std.Io,
    gpa: Allocator,
    url: []const u8,
) ResolveError![]u8 {
    if (isMediaUri(url)) {
        const digest = parseMediaUri(url) orelse return error.InvalidMediaUri;
        const s = store orelse return error.MediaNotFound;
        return s.getRawBytes(io, gpa, digest);
    }
    return try vision.image.decodeDataUriRaw(gpa, url);
}

/// Writes a structured OpenAI-style JSON error with a machine-readable `code` field
/// (e.g. `"media_not_found"`) so clients like `tau #31` can transparently re-upload and retry.
pub fn respondCodedError(
    req: *std.http.Server.Request,
    status: std.http.Status,
    code: []const u8,
    message: []const u8,
) std.http.Server.Request.ExpectContinueError!void {
    var buf: [512]u8 = undefined;
    const body = std.mem.print(
        &buf,
        "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\",\"code\":\"{s}\"}}}}\n",
        .{ message, code },
    ) catch "{\"error\":{\"message\":\"media error\",\"type\":\"invalid_request_error\",\"code\":\"media_error\"}}\n";
    try req.respond(body, .{
        .status = status,
        .extra_headers = &transport.json_headers,
    });
}

/// Dispatches `POST /v1/media` and `GET|HEAD|DELETE /v1/media/<sha256>` (`#159`).
pub fn dispatch(
    gpa: Allocator,
    io: std.Io,
    store: ?*MediaStore,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const s = store orelse {
        try transport.respondError(req, .not_implemented, "media store is not enabled");
        return;
    };

    if (method == .POST and std.mem.eql(u8, path, "/v1/media")) {
        try handleUpload(gpa, io, s, req);
        return;
    }

    if (std.mem.startsWith(u8, path, "/v1/media/")) {
        const id_part = path["/v1/media/".len..];
        const digest = parseHexDigest(id_part) orelse {
            try respondCodedError(req, .bad_request, "invalid_media_id", "media id must be a 64-char hex sha256");
            return;
        };
        if (method == .GET or method == .HEAD) {
            const st = s.stat(io, digest) orelse {
                try respondCodedError(req, .not_found, "media_not_found", "media handle not found");
                return;
            };
            const hex = formatHex(st.digest);
            const uri = formatMediaUri(st.digest);
            var buf: [384]u8 = undefined;
            const json = std.mem.print(
                &buf,
                "{{\"id\":\"{s}\",\"url\":\"{s}\",\"bytes\":{d},\"width\":{d},\"height\":{d},\"decoded\":{}}}\n",
                .{ &hex, &uri, st.bytes, st.width, st.height, st.decoded },
            ) catch "{\"error\":\"format failed\"}\n";
            try req.respond(if (method == .HEAD) "" else json, .{
                .status = .ok,
                .extra_headers = &transport.json_headers,
            });
            return;
        }
        if (method == .DELETE) {
            const deleted = s.remove(io, digest);
            const hex = formatHex(digest);
            var buf: [160]u8 = undefined;
            const json = std.mem.print(&buf, "{{\"deleted\":{},\"id\":\"{s}\"}}\n", .{ deleted, &hex }) catch "{\"deleted\":false}\n";
            try req.respond(json, .{
                .status = .ok,
                .extra_headers = &transport.json_headers,
            });
            return;
        }
        try transport.respondError(req, .method_not_allowed, "unsupported method on /v1/media/<id>");
        return;
    }

    try transport.respondError(req, .not_found, "unknown media endpoint");
}

fn handleUpload(
    gpa: Allocator,
    io: std.Io,
    store: *MediaStore,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const is_json = transport.isJsonContentType(req.head.content_type);
    var req_arena = std.heap.ArenaAllocator.init(gpa);
    defer req_arena.deinit();
    const ra = req_arena.allocator();

    const body = (try transport.readBodyOr413(ra, req, false)) orelse return;
    if (body.len == 0) {
        try transport.respondError(req, .bad_request, "empty media upload body");
        return;
    }

    const raw_img: []const u8 = if (is_json) blk: {
        const parsed = std.json.parseFromSlice(std.json.Value, ra, body, .{}) catch {
            try transport.respondError(req, .bad_request, "invalid JSON payload on /v1/media");
            return;
        };
        if (parsed.value != .object) {
            try transport.respondError(req, .bad_request, "expected JSON object with `image`, `url`, or `data` field");
            return;
        }
        const obj = parsed.value.object;
        const field_val = obj.get("image") orelse obj.get("url") orelse obj.get("data") orelse {
            try transport.respondError(req, .bad_request, "missing `image`, `url`, or `data` field in JSON payload");
            return;
        };
        if (field_val != .string or field_val.string.len == 0) {
            try transport.respondError(req, .bad_request, "`image` field must be a non-empty base64 or data URI string");
            return;
        }
        break :blk vision.image.decodeDataUriRaw(ra, field_val.string) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                try transport.respondError(req, .bad_request, "invalid base64 image in JSON payload");
                return;
            },
        };
    } else body;

    const put = store.putEncodedBytes(io, raw_img) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ImageTooLarge => {
            try transport.respondError(req, .payload_too_large, "image dimensions exceed supported limit");
            return;
        },
        else => {
            try transport.respondError(req, .bad_request, "invalid or unsupported image (supported: PNG, baseline JPEG, BMP, PPM)");
            return;
        },
    };

    const hex = formatHex(put.digest);
    const uri = formatMediaUri(put.digest);
    var out_buf: [384]u8 = undefined;
    const json = std.mem.print(
        &out_buf,
        "{{\"id\":\"{s}\",\"url\":\"{s}\",\"bytes\":{d},\"width\":{d},\"height\":{d},\"cached\":{}}}\n",
        .{ &hex, &uri, put.bytes, put.width, put.height, put.cached },
    ) catch "{\"error\":\"format failed\"}\n";
    log.debug("media upload id={s} {d}x{d} ({d} B, cached={})", .{ hex[0..12], put.width, put.height, put.bytes, put.cached });
    try req.respond(json, .{
        .status = .ok,
        .extra_headers = &transport.json_headers,
    });
}

// ============================================================================
// Unit Tests (`#159`)
// ============================================================================

fn makeTestPpm(gpa: Allocator, w: u32, h: u32, seed: u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "P6\n{d} {d}\n255\n", .{ w, h });
    const n_pix = @as(usize, w) * h;
    for (0..n_pix) |i| {
        try out.append(gpa, @truncate(i +% seed));
        try out.append(gpa, @truncate((i *% 3) +% seed));
        try out.append(gpa, @truncate((i *% 7) +% seed));
    }
    return try out.toOwnedSlice(gpa);
}

fn makeDataUri(gpa: Allocator, raw: []const u8) ![]u8 {
    const enc_len = std.base64.standard.Encoder.calcSize(raw.len);
    const prefix = "data:image/x-portable-pixmap;base64,";
    const out = try gpa.alloc(u8, prefix.len + enc_len);
    @memcpy(out[0..prefix.len], prefix);
    _ = std.base64.standard.Encoder.encode(out[prefix.len..], raw);
    return out;
}

test "MediaStore URI parsing and formatting round-trip" {
    const digest = sha256Bytes("neutrino-test-image");
    const hex = formatHex(digest);
    const uri = formatMediaUri(digest);
    try std.testing.expect(isMediaUri(&uri));
    try std.testing.expect(!isMediaUri("data:image/png;base64,AAAA"));
    try std.testing.expectEqualSlices(u8, &digest, &(parseHexDigest(&hex).?));
    try std.testing.expectEqualSlices(u8, &digest, &(parseMediaUri(&uri).?));
    // Uppercase hex accepted; short/bad hex rejected.
    var upper = uri;
    for (upper[uri_prefix.len..]) |*c| c.* = std.ascii.toUpper(c.*);
    try std.testing.expectEqualSlices(u8, &digest, &(parseMediaUri(&upper).?));
    try std.testing.expect(parseMediaUri("neutrino://media/short") == null);
    try std.testing.expect(parseMediaUri("neutrino://media/zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz") == null);
}

test "MediaStore: inline vs neutrino://media/<sha256> produces identical KV prefix cache keys (#159)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var store = MediaStore.init(gpa);
    defer store.deinit();

    const ppm = try makeTestPpm(gpa, 16, 8, 17);
    defer gpa.free(ppm);
    const data_uri = try makeDataUri(gpa, ppm);
    defer gpa.free(data_uri);

    // Turn 1: inline base64 (auto-ingests into MediaStore by SHA-256).
    var rgb_inline = try resolveImageUrl(&store, io, gpa, data_uri);
    defer rgb_inline.deinit(gpa);

    // Turn 2: lightweight handle reference (`neutrino://media/<sha256>`), ~81 bytes vs megabytes!
    const uri = formatMediaUri(sha256Bytes(ppm));
    var rgb_ref = try resolveImageUrl(&store, io, gpa, &uri);
    defer rgb_ref.deinit(gpa);

    // Pixel-exact parity + identical vision hash + identical RadixPageCache virtual token keys!
    try std.testing.expectEqual(rgb_inline.width, rgb_ref.width);
    try std.testing.expectEqual(rgb_inline.height, rgb_ref.height);
    try std.testing.expectEqualSlices(u8, rgb_inline.pixels, rgb_ref.pixels);

    const h_inline = mm_vision.hashRgbImage(rgb_inline);
    const h_ref = mm_vision.hashRgbImage(rgb_ref);
    try std.testing.expectEqual(h_inline, h_ref);

    // Verify full multimodal KV radix cache token stream is 100% identical across turns.
    const prompt_toks = [_]u32{ 10, 11, 99, 99, 99, 99, 12 };
    var dummy_embd: [16]f32 = @splat(0.0);
    const imgs_inline = [_]mm_vision.PromptImage{.{
        .token_offset = 2,
        .nx = 2,
        .ny = 2,
        .embd = &dummy_embd,
        .content_hash = h_inline,
    }};
    const imgs_ref = [_]mm_vision.PromptImage{.{
        .token_offset = 2,
        .nx = 2,
        .ny = 2,
        .embd = &dummy_embd,
        .content_hash = h_ref,
    }};
    var meta_inline = try mm_vision.buildMultimodalMeta(gpa, &prompt_toks, &imgs_inline, 0);
    defer meta_inline.deinit(gpa);
    var meta_ref = try mm_vision.buildMultimodalMeta(gpa, &prompt_toks, &imgs_ref, 0);
    defer meta_ref.deinit(gpa);
    try std.testing.expectEqualSlices(u32, meta_inline.cache_tokens.items, meta_ref.cache_tokens.items);
    try std.testing.expectEqual(meta_inline.rope_delta, meta_ref.rope_delta);
}

test "MediaStore: putEncodedBytes deduplicates, lazy generated bytes promote, and LRU evicts cleanly" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const ppm1 = try makeTestPpm(gpa, 8, 8, 1);
    defer gpa.free(ppm1);
    const ppm2 = try makeTestPpm(gpa, 8, 8, 2);
    defer gpa.free(ppm2);
    const ppm3 = try makeTestPpm(gpa, 8, 8, 3);
    defer gpa.free(ppm3);

    // Entry size = ppm.len (~205 B) + 8*8*3 (192 B) = ~397 B. Cap at 2 entries.
    var store = MediaStore.initWithLimits(gpa, 16 * 1024, 2);
    defer store.deinit();

    const r1 = try store.putEncodedBytes(io, ppm1);
    try std.testing.expect(!r1.cached);
    try std.testing.expectEqual(@as(u32, 8), r1.width);
    const r1_again = try store.putEncodedBytes(io, ppm1);
    try std.testing.expect(r1_again.cached);
    try std.testing.expectEqualSlices(u8, &r1.digest, &r1_again.digest);

    // Lazy store (simulating `/v1/images/generations`): starts undecoded, promotes on first getRgb.
    const d2 = store.putGeneratedBytes(io, ppm2, 8, 8).?;
    try std.testing.expect(!store.stat(io, d2).?.decoded);
    const raw2 = try store.getRawBytes(io, gpa, d2);
    defer gpa.free(raw2);
    try std.testing.expectEqualSlices(u8, ppm2, raw2);
    var rgb2 = try store.getRgb(io, gpa, d2);
    defer rgb2.deinit(gpa);
    try std.testing.expect(store.stat(io, d2).?.decoded);

    // Touch r1 so d2 becomes the oldest; inserting ppm3 must evict d2 and keep r1.
    var rgb1 = try store.getRgb(io, gpa, r1.digest);
    defer rgb1.deinit(gpa);
    const r3 = try store.putEncodedBytes(io, ppm3);
    try std.testing.expect(store.stat(io, r1.digest) != null);
    try std.testing.expect(store.stat(io, r3.digest) != null);
    try std.testing.expect(store.stat(io, d2) == null);
    try std.testing.expectError(error.MediaNotFound, store.getRgb(io, gpa, d2));

    // Explicit delete frees entry cleanly.
    try std.testing.expect(store.remove(io, r1.digest));
    try std.testing.expect(!store.remove(io, r1.digest));
}

test "MediaStore: 12-image multi-turn chat payload using handles stays well below 1 MiB (#159)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var store = MediaStore.init(gpa);
    defer store.deinit();

    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(gpa);
    try json.appendSlice(gpa, "{\"model\":\"qwen4-35b-a3b\",\"messages\":[");
    for (0..12) |i| {
        const ppm = try makeTestPpm(gpa, 8, 8, @intCast(i + 1));
        defer gpa.free(ppm);
        const put = try store.putEncodedBytes(io, ppm);
        const uri = formatMediaUri(put.digest);
        if (i > 0) try json.append(gpa, ',');
        try json.print(
            gpa,
            "{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}},{{\"type\":\"text\",\"text\":\"describe image {d}\"}}]}}",
            .{ &uri, i },
        );
    }
    try json.appendSlice(gpa, "]}");
    // 12 images via handles = ~2.5 KiB total JSON body (vs ~48 MiB inline base64 for 1024x1024 PNGs!).
    try std.testing.expect(json.items.len < 4096);

    const parsed = try std.json.parseFromSlice(openai.ChatRequest, gpa, json.items, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    var imgs: std.ArrayList(vision.RgbImage) = .empty;
    defer {
        for (imgs.items) |*im| im.deinit(gpa);
        imgs.deinit(gpa);
    }
    var built = try openai.buildChatMessagesWithMedia(gpa, io, parsed.value.messages, &imgs, &store);
    defer built.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 12), imgs.items.len);
}
