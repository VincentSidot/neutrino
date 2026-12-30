//! Multimodal vision embedding LRU cache, image splicing, and 3D M-RoPE /
//! collision-free radix cache-key helpers extracted from `scheduler.zig` (`#89`).

const std = @import("std");
const cuda = @import("cuda");
const vision = @import("vision");
const page_cache = @import("page_cache.zig");
const progress = @import("progress.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const types = @import("scheduler_types.zig");

const Allocator = std.mem.Allocator;

/// Maximum host-RAM budget for cached vision embeddings (`64 MiB`).
pub const vision_cache_max_bytes: usize = 64 << 20;

/// One encoded image spliced into a prompt token stream (`#67`).
pub const PromptImage = struct {
    /// Start index of the image's `nx * ny` placeholder tokens in `prompt_tokens`.
    token_offset: usize,
    /// Merged visual grid width (`width / 32`).
    nx: u32,
    /// Merged visual grid height (`height / 32`).
    ny: u32,
    /// Row-major F32 embeddings `[nx * ny, d_model]`, owned by the request.
    embd: []f32,
    /// Content hash of the source RGB image (used to key `RadixPageCache` without aliasing `<|image_pad|>`).
    content_hash: u64 = 0,

    /// Number of visual tokens (`nx * ny`).
    pub fn nTokens(self: PromptImage) u32 {
        return self.nx * self.ny;
    }

    /// M-RoPE delta contributed by this image (`nx * ny - max(nx, ny)`).
    pub fn ropeDelta(self: PromptImage) u32 {
        return self.nTokens() - @max(self.nx, self.ny);
    }

    /// Release owned embeddings.
    pub fn deinit(self: *PromptImage, gpa: Allocator) void {
        gpa.free(self.embd);
        self.* = undefined;
    }

    /// Deep-clones this `PromptImage` (for persistent multimodal session fork/merge, `#70`).
    pub fn clone(self: PromptImage, gpa: Allocator) Allocator.Error!PromptImage {
        return .{
            .token_offset = self.token_offset,
            .nx = self.nx,
            .ny = self.ny,
            .embd = try gpa.dupe(f32, self.embd),
            .content_hash = self.content_hash,
        };
    }
};

/// Result of encoding raw images and splicing `<|image_pad|>` spans into tokens.
pub const MultimodalPrompt = struct {
    tokens: []u32,
    images: []PromptImage,

    /// Release both token slice and all image embeddings.
    pub fn deinit(self: *MultimodalPrompt, gpa: Allocator) void {
        for (self.images) |*img| img.deinit(gpa);
        gpa.free(self.images);
        gpa.free(self.tokens);
        self.* = undefined;
    }
};

/// One LRU entry in the scheduler's host-RAM vision embedding cache.
pub const CachedVisionEmbd = struct {
    hash: u64,
    nx: u32,
    ny: u32,
    embd: []f32,
    last_use: u64,

    /// Size of the cached F32 embedding buffer in bytes.
    pub fn byteSize(self: CachedVisionEmbd) usize {
        return self.embd.len * @sizeOf(f32);
    }
};

/// Bounded host-RAM LRU cache of projected vision embeddings keyed by `hashRgbImage` (`#193`).
/// Shared across Pixtral (`NemoChonkBackend`) and Glimmer Vision (`GlimmerBackend`).
pub const VisionEmbdCache = struct {
    gpa: Allocator,
    max_bytes: usize,
    bytes: usize = 0,
    tick: u64 = 0,
    entries: std.ArrayList(CachedVisionEmbd) = .empty,

    /// Initializes an empty cache bounded to `max_bytes` of host RAM.
    pub fn init(gpa: Allocator, max_bytes: usize) VisionEmbdCache {
        return .{ .gpa = gpa, .max_bytes = max_bytes };
    }

    /// Releases all cached embedding buffers.
    pub fn deinit(self: *VisionEmbdCache) void {
        for (self.entries.items) |entry| self.gpa.free(entry.embd);
        self.entries.deinit(self.gpa);
        self.bytes = 0;
    }

    /// Looks up `hash` and updates its LRU recency tick on hit.
    pub fn lookup(self: *VisionEmbdCache, hash: u64) ?*CachedVisionEmbd {
        for (self.entries.items) |*entry| {
            if (entry.hash == hash) {
                self.tick += 1;
                entry.last_use = self.tick;
                return entry;
            }
        }
        return null;
    }

    /// Non-mutating membership check for pre-lease miss detection.
    pub fn contains(self: *const VisionEmbdCache, hash: u64) bool {
        for (self.entries.items) |entry| {
            if (entry.hash == hash) return true;
        }
        return false;
    }

    /// Inserts a copy of `embd` under `hash`, evicting LRU entries to stay within `max_bytes`.
    pub fn insert(self: *VisionEmbdCache, hash: u64, nx: u32, ny: u32, embd: []const f32) void {
        const b = embd.len * @sizeOf(f32);
        if (b == 0 or b > self.max_bytes) return;
        if (self.lookup(hash) != null) return;
        while (self.bytes + b > self.max_bytes and self.entries.items.len > 0) {
            var oldest_i: usize = 0;
            for (self.entries.items, 0..) |entry, i| {
                if (entry.last_use < self.entries.items[oldest_i].last_use) oldest_i = i;
            }
            const victim = self.entries.swapRemove(oldest_i);
            self.bytes -= victim.byteSize();
            self.gpa.free(victim.embd);
        }
        const copy = self.gpa.dupe(f32, embd) catch return;
        self.tick += 1;
        self.entries.append(self.gpa, .{
            .hash = hash,
            .nx = nx,
            .ny = ny,
            .embd = copy,
            .last_use = self.tick,
        }) catch {
            self.gpa.free(copy);
            return;
        };
        self.bytes += b;
    }
};

/// Precomputed 3D M-RoPE coordinates, decode delta, and virtual cache keys.
pub const MultimodalMeta = struct {
    mrope_pos: std.ArrayList([3]u32) = .empty,
    cache_tokens: std.ArrayList(u32) = .empty,
    rope_delta: u32 = 0,

    /// Releases owned metadata buffers.
    pub fn deinit(self: *MultimodalMeta, gpa: Allocator) void {
        self.mrope_pos.deinit(gpa);
        self.cache_tokens.deinit(gpa);
    }
};

/// Hashes an RGB image's dimensions and pixels into a non-zero 64-bit key.
pub fn hashRgbImage(img: vision.RgbImage) u64 {
    var h = std.hash.Wyhash.init(0x7669_7369_6f6e_3637);
    const dims = [2]u32{ img.width, img.height };
    h.update(std.mem.asBytes(&dims));
    h.update(img.pixels);
    const v = h.final();
    return if (v == 0) 1 else v;
}

/// Fallback hash over `PromptImage` dimensions and embeddings when `content_hash == 0`.
pub fn hashPromptImageFallback(im: PromptImage) u64 {
    var h = std.hash.Wyhash.init(0x656d_6264_3637_3031);
    const dims = [2]u32{ im.nx, im.ny };
    h.update(std.mem.asBytes(&dims));
    h.update(std.mem.sliceAsBytes(im.embd));
    const v = h.final();
    return if (v == 0) 1 else v;
}

/// Maps `(content_hash, rel_idx)` into a virtual `u32` token key with bit 31 set
/// (`>= 0x8000_0000`), guaranteed disjoint from all real vocabulary IDs (`< 248,320`).
pub fn imageCacheKey(content_hash: u64, rel_idx: u32) u32 {
    var x = content_hash ^ (@as(u64, rel_idx) *% 0x9e37_79b9_7f4a_7c15);
    x ^= x >> 30;
    x *%= 0xbf58_476d_1ce4_e5b9;
    x ^= x >> 27;
    return 0x8000_0000 | @as(u32, @truncate(x));
}

/// Computes 3D M-RoPE coordinates, total decode RoPE delta, and collision-free
/// radix cache keys for `tokens` containing `images`.
pub fn buildMultimodalMeta(
    gpa: Allocator,
    tokens: []const u32,
    images: []const PromptImage,
    extra_cap: usize,
) Allocator.Error!MultimodalMeta {
    var out: MultimodalMeta = .{};
    errdefer out.deinit(gpa);
    if (images.len == 0) return out;

    try out.mrope_pos.ensureTotalCapacity(gpa, tokens.len + extra_cap);
    try out.cache_tokens.ensureTotalCapacity(gpa, tokens.len + extra_cap);
    try out.mrope_pos.resize(gpa, tokens.len);
    out.cache_tokens.appendSliceAssumeCapacity(tokens);

    var img_i: usize = 0;
    var rope_cursor: u32 = 0;
    var k: usize = 0;
    while (k < tokens.len) {
        if (img_i < images.len and k == images[img_i].token_offset) {
            const im = images[img_i];
            const img_h = if (im.content_hash != 0) im.content_hash else hashPromptImageFallback(im);
            const n_tok: usize = im.nTokens();
            const p0 = rope_cursor;
            for (0..n_tok) |rel| {
                const rel32: u32 = @intCast(rel);
                out.mrope_pos.items[k + rel] = .{ p0, p0 + (rel32 / im.nx), p0 + (rel32 % im.nx) };
                out.cache_tokens.items[k + rel] = imageCacheKey(img_h, rel32);
            }
            rope_cursor += @max(im.nx, im.ny);
            out.rope_delta += im.ropeDelta();
            k += n_tok;
            img_i += 1;
        } else {
            out.mrope_pos.items[k] = .{ rope_cursor, rope_cursor, rope_cursor };
            rope_cursor += 1;
            k += 1;
        }
    }
    return out;
}

/// Looks up `hash` in the scheduler's host-RAM vision LRU cache and bumps its tick.
pub fn lookupVisionCache(self: anytype, hash: u64) ?*CachedVisionEmbd {
    for (self.vision_cache.items) |*entry| {
        if (entry.hash == hash) {
            self.vision_cache_tick += 1;
            entry.last_use = self.vision_cache_tick;
            return entry;
        }
    }
    return null;
}

/// Inserts encoded vision embeddings into the 64 MiB host-RAM LRU cache, evicting
/// least-recently-used entries as needed.
pub fn insertVisionCache(self: anytype, hash: u64, nx: u32, ny: u32, embd: []const f32) void {
    const bytes = embd.len * @sizeOf(f32);
    if (bytes > vision_cache_max_bytes) return;
    if (lookupVisionCache(self, hash) != null) return;
    while (self.vision_cache_bytes + bytes > vision_cache_max_bytes and self.vision_cache.items.len > 0) {
        var oldest_i: usize = 0;
        for (self.vision_cache.items, 0..) |entry, i| {
            if (entry.last_use < self.vision_cache.items[oldest_i].last_use) oldest_i = i;
        }
        const victim = self.vision_cache.swapRemove(oldest_i);
        self.vision_cache_bytes -= victim.byteSize();
        self.gpa.free(victim.embd);
    }
    const copy = self.gpa.dupe(f32, embd) catch return;
    self.vision_cache_tick += 1;
    self.vision_cache.append(self.gpa, .{
        .hash = hash,
        .nx = nx,
        .ny = ny,
        .embd = copy,
        .last_use = self.vision_cache_tick,
    }) catch {
        self.gpa.free(copy);
        return;
    };
    self.vision_cache_bytes += bytes;
}

/// Ephemerally encodes `raw_images` on GPU (checking the 64 MiB host-RAM LRU cache
/// first so multi-turn repeats cost 0 ms / 0 VRAM borrow, borrowing elastic MoE slabs
/// only on misses, then immediately freeing 100 % of vision VRAM) and expands each
/// single `<|image_pad|>` marker in `prompt_tokens` into `nx * ny` placeholder tokens.
pub fn encodeAndSpliceImages(
    self: anytype,
    prompt_tokens: []const u32,
    raw_images: []const vision.RgbImage,
) types.Error!MultimodalPrompt {
    return encodeAndSpliceImagesWithProgress(self, prompt_tokens, raw_images, null);
}

/// Like `encodeAndSpliceImages`, forwarding `room` and `vision` progress into `req_prog` (`#188`).
pub fn encodeAndSpliceImagesWithProgress(
    self: anytype,
    prompt_tokens: []const u32,
    raw_images: []const vision.RgbImage,
    req_prog: ?*progress.RequestProgress,
) types.Error!MultimodalPrompt {
    const ve = &(self.vision_enc orelse return error.VisionNotConfigured);
    const pad_id = self.tok.image_pad_id orelse return error.VisionNotConfigured;

    // Count single `<|image_pad|>` markers before spending GPU time.
    var markers: usize = 0;
    for (prompt_tokens) |t| {
        if (t == pad_id) markers += 1;
    }
    if (markers != raw_images.len) return error.ImageCountMismatch;

    // Hash each raw image and serve already-encoded images from host-RAM LRU cache.
    const img_hashes = try self.gpa.alloc(u64, raw_images.len);
    defer self.gpa.free(img_hashes);
    const encoded = try self.gpa.alloc(vision.EncodedImage, raw_images.len);
    var enc_ready = try self.gpa.alloc(bool, raw_images.len);
    defer self.gpa.free(enc_ready);
    @memset(enc_ready, false);
    var transferred: usize = 0;
    errdefer {
        for (encoded, enc_ready, 0..) |*e, ready, idx| {
            if (idx >= transferred and ready) e.deinit(self.gpa);
        }
        self.gpa.free(encoded);
    }

    var miss_indices: std.ArrayList(usize) = .empty;
    defer miss_indices.deinit(self.gpa);
    var miss_imgs: std.ArrayList(vision.RgbImage) = .empty;
    defer miss_imgs.deinit(self.gpa);

    for (raw_images, 0..) |rgb, i| {
        const h = hashRgbImage(rgb);
        img_hashes[i] = h;
        if (lookupVisionCache(self, h)) |hit| {
            encoded[i] = .{
                .nx = hit.nx,
                .ny = hit.ny,
                .d_proj = ve.d_proj,
                .embd = try self.gpa.dupe(f32, hit.embd),
            };
            enc_ready[i] = true;
        } else {
            try miss_indices.append(self.gpa, i);
            try miss_imgs.append(self.gpa, rgb);
        }
    }

    if (miss_imgs.items.len > 0) {
        // Sync backbone stream before borrowing elastic slabs / allocating ephemeral vision arena.
        try self.main_gpu.wait();
        self.bindArbiterElastic();
        const arb = self.activeArbiter();
        ve.vram_ceiling_bytes = arb.livePolicyBounds().ceiling_mib << 20;
        const BorrowRelay = struct {
            arb: *vram_arbiter.VramArbiter,
            io: std.Io,
            room_hook: ?progress.RoomProgressHook,
            lease: vram_arbiter.Lease = .{ .res = .vision_vit, .kind = .vision, .requested_bytes = 0, .granted = false },
            last_need_bytes: u64 = 0,
            fn acquire(raw: *anyopaque, need: u64) bool {
                const r: *@This() = @ptrCast(@alignCast(raw));
                r.last_need_bytes = need;
                const now: i64 = @intCast(@divTrunc(std.Io.Clock.awake.now(r.io).nanoseconds, std.time.ns_per_ms));
                r.lease = r.arb.acquireWithRoom(.vision, need, now, r.room_hook);
                return r.lease.granted;
            }
            fn release(raw: *anyopaque, stay: bool) void {
                const r: *@This() = @ptrCast(@alignCast(raw));
                const now: i64 = @intCast(@divTrunc(std.Io.Clock.awake.now(r.io).nanoseconds, std.time.ns_per_ms));
                r.arb.release(r.lease, stay, now);
                r.lease.granted = false;
            }
        };
        var relay: BorrowRelay = .{
            .arb = arb,
            .io = self.io,
            .room_hook = if (req_prog) |rp| rp.asRoomHook() else null,
        };
        const borrow_hook: cuda.transfer.ResourceHook = .{
            .ctx = &relay,
            .acquireFn = BorrowRelay.acquire,
            .releaseFn = BorrowRelay.release,
        };
        const vis_prog: ?vision.VisionProgressHook = if (req_prog) |rp| .{
            .ctx = rp,
            .onProgressFn = rp.asVisionHook().onProgressFn,
        } else null;
        const fresh = ve.encodeBatchWithProgress(self.gpa, self.io, miss_imgs.items, null, borrow_hook, vis_prog) catch |err| {
            if (err == error.VramLimitExceeded) {
                const ceil_mib = ve.vram_ceiling_bytes >> 20;
                const used_mib: u64 = if (cuda.transfer.usedVramBytes()) |u| (u >> 20) else |_| arb.statusSnapshot().card_used_mib;
                const need_mib: u64 = (relay.last_need_bytes + (1 << 20) - 1) >> 20;
                arb.recordShortage(need_mib, ceil_mib -| used_mib);
            }
            return err;
        };
        defer self.gpa.free(fresh);
        for (fresh, miss_indices.items) |enc, dst_i| {
            encoded[dst_i] = enc;
            enc_ready[dst_i] = true;
            insertVisionCache(self, img_hashes[dst_i], enc.nx, enc.ny, enc.embd);
        }
    }

    var total_len: usize = prompt_tokens.len;
    for (encoded) |e| total_len += e.nTokens() - 1;

    const out_toks = try self.gpa.alloc(u32, total_len);
    errdefer self.gpa.free(out_toks);
    const out_imgs = try self.gpa.alloc(PromptImage, encoded.len);
    errdefer {
        for (out_imgs[0..transferred]) |*im| im.deinit(self.gpa);
        self.gpa.free(out_imgs);
    }

    var dst: usize = 0;
    var img_idx: usize = 0;
    for (prompt_tokens) |t| {
        if (t == pad_id) {
            const enc = encoded[img_idx];
            const n_tok: usize = enc.nTokens();
            out_imgs[img_idx] = .{
                .token_offset = dst,
                .nx = enc.nx,
                .ny = enc.ny,
                .embd = enc.embd,
                .content_hash = img_hashes[img_idx],
            };
            transferred = img_idx + 1;
            @memset(out_toks[dst .. dst + n_tok], pad_id);
            dst += n_tok;
            img_idx += 1;
        } else {
            out_toks[dst] = t;
            dst += 1;
        }
    }
    self.gpa.free(encoded);
    return .{ .tokens = out_toks, .images = out_imgs };
}

/// Uploads 3D M-RoPE coordinates, previous M-RoPE history, and overlapping image
/// embeddings into `prefill_gpu` (`p`) for the slice `[start_pos .. start_pos + chunk)`.
pub fn uploadPrefillChunk(
    p: anytype,
    d_model: usize,
    images: []const PromptImage,
    mrope_pos: []const [3]u32,
    start_pos: usize,
    chunk: usize,
) types.Error!void {
    var prev_mrope: [12]u32 = @splat(0);
    if (start_pos > 0) {
        const start_prev = if (start_pos >= 4) start_pos - 4 else 0;
        for (start_prev..start_pos) |pp| {
            const s_off = (pp & 3) * 3;
            prev_mrope[s_off + 0] = mrope_pos[pp][0];
            prev_mrope[s_off + 1] = mrope_pos[pp][1];
            prev_mrope[s_off + 2] = mrope_pos[pp][2];
        }
    }
    try p.writeRowsAsync("mrope_pos", std.mem.sliceAsBytes(mrope_pos[start_pos .. start_pos + chunk]));
    try p.writeRegister("mrope_prev_pos", std.mem.sliceAsBytes(&prev_mrope));
    for (images) |im| {
        const ov_lo = @max(start_pos, im.token_offset);
        const ov_hi = @min(start_pos + chunk, im.token_offset + im.nTokens());
        if (ov_lo < ov_hi) {
            const first_row: u32 = @intCast(ov_lo - start_pos);
            const img_off = (ov_lo - im.token_offset) * d_model;
            const img_len = (ov_hi - ov_lo) * d_model;
            try p.writeRowSliceAsync("embd", first_row, std.mem.sliceAsBytes(im.embd[img_off .. img_off + img_len]));
        }
    }
}

test "multimodal radix cache keys separate distinct images and match identical multi-turn history" {
    const gpa = std.testing.allocator;
    var px_a = [_]u8{ 10, 20, 30, 40, 50, 60 };
    var px_b = [_]u8{ 10, 20, 31, 40, 50, 60 };
    const ha = hashRgbImage(.{ .width = 2, .height = 1, .pixels = &px_a });
    const hb = hashRgbImage(.{ .width = 2, .height = 1, .pixels = &px_b });
    try std.testing.expect(ha != hb);

    for (0..64) |rel| {
        const ka = imageCacheKey(ha, @intCast(rel));
        const kb = imageCacheKey(hb, @intCast(rel));
        try std.testing.expect((ka & 0x8000_0000) != 0);
        try std.testing.expect((kb & 0x8000_0000) != 0);
        try std.testing.expect(ka != kb);
    }

    var pool = try page_cache.PagePool.init(gpa, 16);
    defer pool.deinit(gpa);
    var radix = try page_cache.RadixPageCache.init(gpa, 1 << 20);
    defer radix.deinit(&pool);

    var seq_a: [200]u32 = undefined;
    var seq_b: [200]u32 = undefined;
    for (0..64) |i| {
        seq_a[i] = @intCast(100 + i);
        seq_b[i] = @intCast(100 + i);
    }
    for (0..64) |i| {
        seq_a[64 + i] = imageCacheKey(ha, @intCast(i));
        seq_b[64 + i] = imageCacheKey(hb, @intCast(i));
    }
    for (0..72) |i| {
        seq_a[128 + i] = @intCast(500 + i);
        seq_b[128 + i] = @intCast(500 + i);
    }

    const p0 = pool.alloc().?;
    const p1 = pool.alloc().?;
    const p2 = pool.alloc().?;
    defer {
        pool.release(p0);
        pool.release(p1);
        pool.release(p2);
    }
    const snap0 = try page_cache.RecurrentSnapshot.alloc(gpa, &.{16});
    try radix.insertChain(&pool, seq_a[0..64], &.{p0}, snap0);
    const snap2 = try page_cache.RecurrentSnapshot.alloc(gpa, &.{16});
    try radix.insertChain(&pool, seq_a[0..192], &.{ p0, p1, p2 }, snap2);

    var matched: [4]u32 = undefined;
    const m_same = radix.matchPrefix(&seq_a, &matched);
    try std.testing.expectEqual(@as(usize, 192), m_same.matched_tokens);
    const m_diff = radix.matchPrefix(&seq_b, &matched);
    try std.testing.expectEqual(@as(usize, 64), m_diff.matched_tokens);
}

test "VisionEmbdCache caches by content hash and enforces bounded LRU eviction (#193)" {
    const gpa = std.testing.allocator;
    // Cap at 32 bytes (8 f32s) -> holds at most two 4-f32 entries.
    var cache = VisionEmbdCache.init(gpa, 32);
    defer cache.deinit();

    const e1 = [_]f32{ 1, 2, 3, 4 };
    const e2 = [_]f32{ 5, 6, 7, 8 };
    const e3 = [_]f32{ 9, 10, 11, 12 };

    cache.insert(101, 2, 2, &e1);
    cache.insert(202, 2, 2, &e2);
    try std.testing.expectEqual(@as(usize, 32), cache.bytes);
    // Touch 101 so 202 becomes LRU victim.
    const hit1 = cache.lookup(101) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(f32, &e1, hit1.embd);

    cache.insert(303, 2, 2, &e3);
    try std.testing.expect(cache.bytes <= 32);
    try std.testing.expect(cache.contains(101));
    try std.testing.expect(!cache.contains(202));
    try std.testing.expect(cache.contains(303));
}
