//! Prefix-local multimodal vision hashing and boundary matching (`#193`).
//!
//! Shared across NemoChonk (live branch, prompt checkpoint, L2 `SessionStore`,
//! L3 `CheckpointStore`) and Muse-Glimmer so adding a new image at the end of a
//! conversation reuses the entire preceding prefix while replacing an earlier
//! image or stopping mid-image is strictly rejected.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Wyhash seed preserved from `ServeAdapter.hashVisionEmbeds` so existing `.nckv`
/// files on disk with 0 or k complete images remain directly readable (`#193`).
pub const vision_hash_seed: u64 = 0x5049_5854_5241_4c31;

/// Cumulative non-zero vision hash after the first `image_tokens` image tokens
/// (recorded strictly at complete image boundaries).
pub const ImageBoundary = struct {
    /// Cumulative number of `image_token_id` tokens covered (`> 0`).
    image_tokens: usize,
    /// Non-zero `Wyhash(vision_hash_seed, embed_bytes[0 .. image_tokens * row_bytes])`.
    hash: u64,
};

/// Computes the canonical non-zero 64-bit Wyhash over raw vision embedding bytes (`0` when empty).
pub fn hashEmbedBytes(embed_bytes: []const u8) u64 {
    if (embed_bytes.len == 0) return 0;
    const h = std.hash.Wyhash.hash(vision_hash_seed, embed_bytes);
    return if (h == 0) 1 else h;
}

/// Computes cumulative `ImageBoundary` hashes in a single linear streaming `Wyhash` pass.
/// When `image_token_counts` is empty and `embed_bytes` is non-empty, emits one boundary
/// covering all `embed_bytes.len / row_bytes` tokens.
pub fn buildBoundariesFromBytes(
    gpa: Allocator,
    embed_bytes: []const u8,
    row_bytes: usize,
    image_token_counts: []const usize,
) Allocator.Error![]ImageBoundary {
    if (embed_bytes.len == 0 or row_bytes == 0) return &.{};
    const total_rows = embed_bytes.len / row_bytes;
    if (total_rows == 0) return &.{};

    if (image_token_counts.len == 0) {
        const out = try gpa.alloc(ImageBoundary, 1);
        out[0] = .{
            .image_tokens = total_rows,
            .hash = hashEmbedBytes(embed_bytes[0 .. total_rows * row_bytes]),
        };
        return out;
    }

    var list: std.ArrayList(ImageBoundary) = .empty;
    errdefer list.deinit(gpa);
    try list.ensureTotalCapacity(gpa, image_token_counts.len);

    var h = std.hash.Wyhash.init(vision_hash_seed);
    var cursor: usize = 0;
    for (image_token_counts) |cnt| {
        if (cnt == 0) continue;
        const take = @min(cnt, total_rows -| cursor);
        if (take == 0) break;
        const b0 = cursor * row_bytes;
        const b1 = (cursor + take) * row_bytes;
        h.update(embed_bytes[b0..b1]);
        cursor += take;
        var snap = h;
        const raw = snap.final();
        try list.append(gpa, .{
            .image_tokens = cursor,
            .hash = if (raw == 0) 1 else raw,
        });
    }
    if (cursor < total_rows) {
        const b0 = cursor * row_bytes;
        const b1 = total_rows * row_bytes;
        h.update(embed_bytes[b0..b1]);
        cursor = total_rows;
        var snap = h;
        const raw = snap.final();
        try list.append(gpa, .{
            .image_tokens = cursor,
            .hash = if (raw == 0) 1 else raw,
        });
    }
    return try list.toOwnedSlice(gpa);
}

/// Prefix-local vision matcher evaluated against candidate prefixes of `prompt_ids`.
pub const VisionPrefixQuery = struct {
    /// Token ID for image patches (`10` for Tekken `[IMG]`, `200092` for Glimmer). `null` = text-only.
    image_token_id: ?u32 = null,
    /// Optional Tekken `[IMG_BREAK]` (`12`) token ID (never stop before or after `[IMG_BREAK]`).
    image_break_token_id: ?u32 = null,
    /// Optional Tekken `[IMG_END]` (`13`) token ID (never stop inside an unclosed `[IMG]..[IMG_END]` span).
    image_end_token_id: ?u32 = null,
    /// Sorted cumulative hashes at every complete image boundary in the request.
    boundaries: []const ImageBoundary = &.{},
    /// Legacy exact-match fallback when `boundaries` is empty (synthetic tests passing a raw hash).
    legacy_exact_hash: u64 = 0,

    /// Builds a legacy exact-match query for callers without per-image boundaries.
    pub fn legacy(vision_hash: u64, image_token_id: ?u32) VisionPrefixQuery {
        return .{
            .image_token_id = image_token_id,
            .legacy_exact_hash = vision_hash,
        };
    }

    /// Returns the full vision hash covering all images in the request (`0` for text-only).
    pub fn fullHash(self: VisionPrefixQuery) u64 {
        if (self.boundaries.len > 0) return self.boundaries[self.boundaries.len - 1].hash;
        return self.legacy_exact_hash;
    }

    /// Looks up the cumulative hash for `k` image tokens (`0` when `k == 0`, `null` if mid-image).
    pub fn hashForImageTokens(self: VisionPrefixQuery, k: usize) ?u64 {
        if (self.boundaries.len > 0) {
            if (k == 0) return 0;
            for (self.boundaries) |b| {
                if (b.image_tokens == k) return b.hash;
                if (b.image_tokens > k) return null;
            }
            return null;
        }
        return if (self.legacy_exact_hash != 0) self.legacy_exact_hash else 0;
    }

    /// Counts `image_token_id` occurrences in `prompt_ids[0..prefix_len]`, returning `null`
    /// if cutting at `prefix_len` would split a picture.
    pub fn countPrefixImageTokens(
        self: VisionPrefixQuery,
        prompt_ids: []const u32,
        prefix_len: usize,
    ) ?usize {
        if (prefix_len == 0 or prefix_len >= prompt_ids.len) return null;
        const img_id = self.image_token_id orelse return 0;

        if (self.isMidImageCut(prompt_ids, prefix_len, img_id)) return null;

        var k: usize = 0;
        var in_img = false;
        for (prompt_ids[0..prefix_len]) |tid| {
            if (tid == img_id) {
                k += 1;
                in_img = true;
            } else if (self.image_end_token_id) |end_id| {
                if (tid == end_id) in_img = false;
            }
        }
        if (self.image_end_token_id != null and in_img) return null;
        return k;
    }

    /// Returns the required `vision_hash` for a prefix `prompt_ids[0..prefix_len]`, or `null`
    /// if `prefix_len` stops in the middle of a picture or violates boundary rules.
    pub fn expectedHashForPrefix(
        self: VisionPrefixQuery,
        prompt_ids: []const u32,
        prefix_len: usize,
    ) ?u64 {
        const k = self.countPrefixImageTokens(prompt_ids, prefix_len) orelse return null;
        if (self.boundaries.len > 0) {
            return self.hashForImageTokens(k);
        }
        if (self.legacy_exact_hash != 0) {
            if (self.image_token_id) |img_id| {
                if (std.mem.findScalar(u32, prompt_ids[prefix_len..], img_id) != null) return null;
            }
            return self.legacy_exact_hash;
        }
        return 0;
    }

    /// True iff `entry_tokens` is a valid strict prefix of `prompt_ids` whose stored
    /// `entry_vision_hash` matches the exact images held in `prompt_ids[0..entry_tokens.len]`.
    pub fn matchesEntry(
        self: VisionPrefixQuery,
        prompt_ids: []const u32,
        entry_tokens: []const u32,
        entry_vision_hash: u64,
    ) bool {
        const n = entry_tokens.len;
        if (n == 0 or n >= prompt_ids.len) return false;
        if (!std.mem.eql(u32, prompt_ids[0..n], entry_tokens)) return false;
        const want_hash = self.expectedHashForPrefix(prompt_ids, n) orelse return false;
        return entry_vision_hash == want_hash;
    }

    fn isMidImageCut(self: VisionPrefixQuery, prompt_ids: []const u32, cut: usize, img_id: u32) bool {
        if (cut == 0 or cut >= prompt_ids.len) return false;
        const prev = prompt_ids[cut - 1];
        const next = prompt_ids[cut];
        if (self.image_break_token_id) |brk| {
            if (prev == brk or next == brk) return true;
        }
        if (self.image_end_token_id) |end_id| {
            if (next == end_id) return true;
        }
        if (prev == img_id and next == img_id) return true;
        return false;
    }
};

/// Single-pass `O(N)` longest valid live-rollback prefix length for Transformer KV caches
/// (such as Muse-Glimmer) whose live branch can roll back to any `cand <= min(live.len, prompt.len - 1)`
/// that does not split an image and whose prefix vision hash matches on both sides.
pub fn longestValidRollbackPrefix(
    live_tokens: []const u32,
    live_query: VisionPrefixQuery,
    prompt_ids: []const u32,
    req_query: VisionPrefixQuery,
) usize {
    if (live_tokens.len == 0 or prompt_ids.len <= 1) return 0;
    const limit = @min(live_tokens.len, prompt_ids.len - 1);
    var lcp: usize = 0;
    while (lcp < limit and live_tokens[lcp] == prompt_ids[lcp]) : (lcp += 1) {}
    if (lcp == 0) return 0;

    const img_id = req_query.image_token_id orelse live_query.image_token_id orelse {
        return if (live_query.fullHash() == req_query.fullHash()) lcp else 0;
    };
    const end_id = req_query.image_end_token_id orelse live_query.image_end_token_id;
    const brk_id = req_query.image_break_token_id orelse live_query.image_break_token_id;

    var best: usize = 0;
    var k: usize = 0;
    var in_img = false;

    for (0..lcp) |i| {
        const tid = prompt_ids[i];
        if (tid == img_id) {
            k += 1;
            in_img = true;
        } else if (end_id) |eid| {
            if (tid == eid) in_img = false;
        }

        const cand = i + 1;
        if (end_id != null and in_img) continue;
        // Never stop mid-image in either prompt or live stream.
        const next_p = prompt_ids[cand];
        if (brk_id) |bid| {
            if (tid == bid or next_p == bid) continue;
            if (cand < live_tokens.len and live_tokens[cand] == bid) continue;
        }
        if (end_id) |eid| {
            if (next_p == eid) continue;
            if (cand < live_tokens.len and live_tokens[cand] == eid) continue;
        }
        if (tid == img_id and next_p == img_id) continue;
        if (tid == img_id and cand < live_tokens.len and live_tokens[cand] == img_id) continue;

        const req_h = req_query.hashForImageTokens(k) orelse continue;
        const live_h = live_query.hashForImageTokens(k) orelse continue;
        if (req_h == live_h) {
            best = cand;
        } else {
            // Once an image at `k` diverges, no longer prefix can ever match.
            break;
        }
    }
    return best;
}

test "buildBoundariesFromBytes matches one-shot Wyhash bit-for-bit across 1..3 images" {
    const gpa = std.testing.allocator;
    const row_bytes = 16;
    // 3 images with 2, 3, 2 rows = 7 rows = 112 bytes.
    var data: [7 * row_bytes]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @truncate(i *% 37 +% 11);

    const bounds = try buildBoundariesFromBytes(gpa, &data, row_bytes, &.{ 2, 3, 2 });
    defer gpa.free(bounds);

    try std.testing.expectEqual(@as(usize, 3), bounds.len);
    try std.testing.expectEqual(@as(usize, 2), bounds[0].image_tokens);
    try std.testing.expectEqual(hashEmbedBytes(data[0 .. 2 * row_bytes]), bounds[0].hash);
    try std.testing.expectEqual(@as(usize, 5), bounds[1].image_tokens);
    try std.testing.expectEqual(hashEmbedBytes(data[0 .. 5 * row_bytes]), bounds[1].hash);
    try std.testing.expectEqual(@as(usize, 7), bounds[2].image_tokens);
    try std.testing.expectEqual(hashEmbedBytes(data[0 .. 7 * row_bytes]), bounds[2].hash);
}

test "VisionPrefixQuery: picture added at end, replaced in middle, same-len different picture, mid-picture cut" {
    const gpa = std.testing.allocator;
    const img: u32 = 10;
    const brk: u32 = 12;
    const end: u32 = 13;
    const row_bytes = 8;

    // Distinct embeddings for Pic1 (2 tokens), Pic2 (2 tokens), Pic2_alt (2 tokens), Pic3 (2 tokens).
    const pic1: [2 * row_bytes]u8 = @splat(1);
    const pic2: [2 * row_bytes]u8 = @splat(2);
    const pic2_alt: [2 * row_bytes]u8 = @splat(9);
    const pic3: [2 * row_bytes]u8 = @splat(3);

    // Prefix 0 (text only before Pic1): [1, 100, 101]
    const p0 = [_]u32{ 1, 100, 101 };
    // Prefix 1 (holds Pic1 = [10, 12, 10, 13]):
    const p1 = [_]u32{ 1, 100, 101, img, brk, img, end, 200 };
    // Prefix 2 (holds Pic1 + Pic2):
    const p2 = [_]u32{ 1, 100, 101, img, brk, img, end, 200, img, brk, img, end, 300 };

    const h1 = hashEmbedBytes(&pic1);
    const h12 = hashEmbedBytes(&(pic1 ++ pic2));

    // Case 1: Request adds Pic2 at the end -> p1 (holding Pic1) and p0 (holding 0) both match!
    const req_12_bytes = pic1 ++ pic2;
    const b12 = try buildBoundariesFromBytes(gpa, &req_12_bytes, row_bytes, &.{ 2, 2 });
    defer gpa.free(b12);
    const q12: VisionPrefixQuery = .{
        .image_token_id = img,
        .image_break_token_id = brk,
        .image_end_token_id = end,
        .boundaries = b12,
    };
    const prompt_12 = p2 ++ [_]u32{301};
    try std.testing.expect(q12.matchesEntry(&prompt_12, &p0, 0));
    try std.testing.expect(q12.matchesEntry(&prompt_12, &p1, h1));
    try std.testing.expect(q12.matchesEntry(&prompt_12, &p2, h12));

    // Mid-picture cuts inside Pic1 are strictly refused even if hash happened to match.
    const mid1 = [_]u32{ 1, 100, 101, img }; // stopped before IMG_BREAK
    const mid2 = [_]u32{ 1, 100, 101, img, brk }; // stopped at IMG_BREAK
    const mid3 = [_]u32{ 1, 100, 101, img, brk, img }; // stopped before IMG_END
    try std.testing.expectEqual(@as(?u64, null), q12.expectedHashForPrefix(&prompt_12, mid1.len));
    try std.testing.expectEqual(@as(?u64, null), q12.expectedHashForPrefix(&prompt_12, mid2.len));
    try std.testing.expectEqual(@as(?u64, null), q12.expectedHashForPrefix(&prompt_12, mid3.len));

    // Case 2: Pic2 replaced in the middle with Pic2_alt (same token count!) + Pic3 at end.
    // p2 (holding [Pic1, Pic2]) MUST be refused, while p1 (holding [Pic1]) MUST match!
    const req_12alt3_bytes = pic1 ++ pic2_alt ++ pic3;
    const b12alt3 = try buildBoundariesFromBytes(gpa, &req_12alt3_bytes, row_bytes, &.{ 2, 2, 2 });
    defer gpa.free(b12alt3);
    const q12alt3: VisionPrefixQuery = .{
        .image_token_id = img,
        .image_break_token_id = brk,
        .image_end_token_id = end,
        .boundaries = b12alt3,
    };
    const prompt_12alt3 = p2 ++ [_]u32{ img, brk, img, end, 400 };
    try std.testing.expect(!q12alt3.matchesEntry(&prompt_12alt3, &p2, h12));
    try std.testing.expect(q12alt3.matchesEntry(&prompt_12alt3, &p1, h1));

    // Case 3: Same number of tokens, different Picture 1 -> p1 MUST be refused, p0 matches!
    const req_alt1_bytes = pic2_alt;
    const b_alt1 = try buildBoundariesFromBytes(gpa, &req_alt1_bytes, row_bytes, &.{2});
    defer gpa.free(b_alt1);
    const q_alt1: VisionPrefixQuery = .{
        .image_token_id = img,
        .image_break_token_id = brk,
        .image_end_token_id = end,
        .boundaries = b_alt1,
    };
    const prompt_alt1 = p1 ++ [_]u32{201};
    try std.testing.expect(!q_alt1.matchesEntry(&prompt_alt1, &p1, h1));
    try std.testing.expect(q_alt1.matchesEntry(&prompt_alt1, &p0, 0));

    // Case 4: Uncertain / corrupted old disk entries (vision_hash==0 with images, or vision_hash!=0 with 0 images) refused.
    try std.testing.expect(!q12.matchesEntry(&prompt_12, &p1, 0));
    try std.testing.expect(!q12.matchesEntry(&prompt_12, &p0, h1));
}

test "longestValidRollbackPrefix rolls back to last matching image boundary on Glimmer" {
    const gpa = std.testing.allocator;
    const patch: u32 = 200_092;
    const row_bytes = 8;

    const pic1: [2 * row_bytes]u8 = @splat(1);
    const pic2: [2 * row_bytes]u8 = @splat(2);
    const pic2_alt: [2 * row_bytes]u8 = @splat(7);

    const live_toks = [_]u32{ 1, 50, patch, patch, 60, patch, patch, 70 };
    const req_same = [_]u32{ 1, 50, patch, patch, 60, patch, patch, 70, 80 };
    const req_mid_change = [_]u32{ 1, 50, patch, patch, 60, patch, patch, 70, 80 };

    const b_live = try buildBoundariesFromBytes(gpa, &(pic1 ++ pic2), row_bytes, &.{ 2, 2 });
    defer gpa.free(b_live);
    const b_alt = try buildBoundariesFromBytes(gpa, &(pic1 ++ pic2_alt), row_bytes, &.{ 2, 2 });
    defer gpa.free(b_alt);

    const q_live: VisionPrefixQuery = .{ .image_token_id = patch, .boundaries = b_live };
    const q_alt: VisionPrefixQuery = .{ .image_token_id = patch, .boundaries = b_alt };

    // Identical images -> reuses all 8 tokens.
    try std.testing.expectEqual(@as(usize, 8), longestValidRollbackPrefix(&live_toks, q_live, &req_same, q_live));
    // Picture 2 replaced -> rolls back cleanly to index 5 (right before Picture 2: [1, 50, patch, patch, 60]).
    try std.testing.expectEqual(@as(usize, 5), longestValidRollbackPrefix(&live_toks, q_live, &req_mid_change, q_alt));
}

test "CheckpointStore on disk: picture added at end, replaced in middle, same-len diff picture, pre-existing files (#193)" {
    const CheckpointStore = @import("checkpoint_store.zig").CheckpointStore;
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base_dir);

    const img: u32 = 10;
    const brk: u32 = 12;
    const end: u32 = 13;
    const row_bytes = 8;
    const pic1: [2 * row_bytes]u8 = @splat(1);
    const pic2: [2 * row_bytes]u8 = @splat(2);
    const pic2_alt: [2 * row_bytes]u8 = @splat(9);
    const pic3: [2 * row_bytes]u8 = @splat(3);

    const p0 = [_]u32{ 1, 100, 101 };
    const p1 = [_]u32{ 1, 100, 101, img, brk, img, end, 200 };
    const p2 = [_]u32{ 1, 100, 101, img, brk, img, end, 200, img, brk, img, end, 300 };

    const h1 = hashEmbedBytes(&pic1);
    const h12 = hashEmbedBytes(&(pic1 ++ pic2));
    const payload: [32]u8 = @splat(0xab);

    // 1. Write pre-existing checkpoints (text-only, 1-pic, 2-pic, plus an uncertain/mismatched old entry).
    {
        var store = try CheckpointStore.open(gpa, io, base_dir, .{
            .subdir = "nc_vis_test",
            .ext = ".nckv",
            .schema_fp = 0x193_001,
            .max_ctx = 1024,
        });
        defer store.deinit();
        _ = try store.save(.{ .tokens = &p0, .vision_hash = 0 }, &.{&payload});
        _ = try store.save(.{ .tokens = &p1, .vision_hash = h1 }, &.{&payload});
        _ = try store.save(.{ .tokens = &p2, .vision_hash = h12 }, &.{&payload});
        // Uncertain legacy file: holds p1 tokens with wrong/zero vision_hash -> must be ignored without error.
        _ = try store.save(.{ .tokens = &p1, .vision_hash = 0 }, &.{&payload});
    }

    // 2. Reopen from disk (verifies pre-existing files on disk are scanned & honored cleanly).
    var store = try CheckpointStore.open(gpa, io, base_dir, .{
        .subdir = "nc_vis_test",
        .ext = ".nckv",
        .schema_fp = 0x193_001,
        .max_ctx = 1024,
    });
    defer store.deinit();

    // A) Picture 2 added at the end -> hits p1 (holding Picture 1)!
    const b12 = try buildBoundariesFromBytes(gpa, &(pic1 ++ pic2), row_bytes, &.{ 2, 2 });
    defer gpa.free(b12);
    const q12: VisionPrefixQuery = .{ .image_token_id = img, .image_break_token_id = brk, .image_end_token_id = end, .boundaries = b12 };
    const prompt_add_pic2 = p1 ++ [_]u32{ img, brk, img, end, 301 };
    const idx_add = store.findBestPrefixIndexWithQuery(&prompt_add_pic2, q12, null) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, p1.len), store.entries.items[idx_add].tokens.len);
    try std.testing.expectEqual(h1, store.entries.items[idx_add].vision_hash);

    // B) Picture 2 replaced in the middle with pic2_alt (same token count!) + pic3 at end -> skips p2, hits p1!
    const b_mid = try buildBoundariesFromBytes(gpa, &(pic1 ++ pic2_alt ++ pic3), row_bytes, &.{ 2, 2, 2 });
    defer gpa.free(b_mid);
    const q_mid: VisionPrefixQuery = .{ .image_token_id = img, .image_break_token_id = brk, .image_end_token_id = end, .boundaries = b_mid };
    const prompt_mid = p2 ++ [_]u32{ img, brk, img, end, 400 };
    const idx_mid = store.findBestPrefixIndexWithQuery(&prompt_mid, q_mid, null) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, p1.len), store.entries.items[idx_mid].tokens.len);
    try std.testing.expectEqual(h1, store.entries.items[idx_mid].vision_hash);

    // C) Picture 1 replaced with different image of same token count -> refuses p1, falls back to text-only p0!
    const b_alt1 = try buildBoundariesFromBytes(gpa, &pic2_alt, row_bytes, &.{2});
    defer gpa.free(b_alt1);
    const q_alt1: VisionPrefixQuery = .{ .image_token_id = img, .image_break_token_id = brk, .image_end_token_id = end, .boundaries = b_alt1 };
    const prompt_alt1 = p1 ++ [_]u32{201};
    const idx_alt1 = store.findBestPrefixIndexWithQuery(&prompt_alt1, q_alt1, null) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, p0.len), store.entries.items[idx_alt1].tokens.len);
    try std.testing.expectEqual(@as(u64, 0), store.entries.items[idx_alt1].vision_hash);
}
