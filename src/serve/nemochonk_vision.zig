//! Pixtral Vision encoding, bounded host-RAM embedding LRU caching, image-placeholder
//! expansion, and multi-image 1-pass `VQAScore` bridge for `NemoChonkBackend` (`#128`, `#131`, `#144`, `#193`).
//!
//! Extracted from `nemochonk_backend.zig` to keep backend adapters lean and
//! modular while preserving `0 MiB` VRAM at rest under `VramArbiter`.

const std = @import("std");
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const nemochonk = @import("nemochonk");
const common = @import("common.zig");
const mm_vision = @import("mm_vision.zig");
const vision_http = @import("vision_http.zig");
const llm_backend = @import("llm_backend.zig");

const Allocator = std.mem.Allocator;
const TekkenTokenizer = tokenizer.tekken.TekkenTokenizer;
const ServeAdapter = nemochonk.serve_adapter.ServeAdapter;

/// Expanded prompt tokens, flattened Pixtral embeddings `[total_img_toks, dim]`,
/// and per-image `[IMG]` token counts for prefix-local vision hashing (`#193`).
pub const ExpandedVision = struct {
    expanded: []u32,
    embeds: [][nemochonk.engine.dim]f32,
    image_counts: []usize,

    /// Releases all owned buffers.
    pub fn deinit(self: *ExpandedVision, gpa: Allocator) void {
        gpa.free(self.expanded);
        gpa.free(self.embeds);
        gpa.free(self.image_counts);
        self.* = undefined;
    }
};

/// Lazily opens (or updates VRAM ceiling on) the ephemeral Pixtral encoder.
pub fn ensureEncoder(
    gpa: Allocator,
    io: std.Io,
    slot: *?vision.PixtralEncoder,
    model_dir: []const u8,
    vram_ceiling_mib: u64,
) nemochonk.serve_adapter.Error!*vision.PixtralEncoder {
    if (slot.*) |*pe| {
        pe.vram_ceiling_bytes = vram_ceiling_mib << 20;
        return pe;
    }
    var pe = vision.PixtralEncoder.open(gpa, io, model_dir, .q8_tf32, 0) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.VramLimitExceeded => return error.VramLimitExceeded,
        else => return error.CallbackFailed,
    };
    pe.vram_ceiling_bytes = vram_ceiling_mib << 20;
    slot.* = pe;
    return &slot.*.?;
}

/// Estimates Pixtral GPU VRAM needed only for images not already present in `vis_cache` (`0` on full hit).
pub fn estimateMissingVramBytes(
    gpa: Allocator,
    vis_cache: *const mm_vision.VisionEmbdCache,
    raw_images: []const vision.RgbImage,
) u64 {
    if (raw_images.len == 0) return 0;
    var misses: std.ArrayList(vision.RgbImage) = .empty;
    defer misses.deinit(gpa);
    for (raw_images) |rgb| {
        if (!vis_cache.contains(mm_vision.hashRgbImage(rgb))) {
            misses.append(gpa, rgb) catch return vision.PixtralEncoder.estimateVramBytes(raw_images, .q8_tf32);
        }
    }
    if (misses.items.len == 0) return 0;
    return vision.PixtralEncoder.estimateVramBytes(misses.items, .q8_tf32);
}

/// Encodes cache-miss images via Pixtral ViT (reusing `vis_cache` hits at 0 ms / 0 VRAM)
/// and expands Tekken image placeholders in `prompt_ids`.
pub fn encodeAndExpandImages(
    gpa: Allocator,
    io: std.Io,
    enc_slot: *?vision.PixtralEncoder,
    vis_cache: *mm_vision.VisionEmbdCache,
    model_dir: []const u8,
    vram_ceiling_mib: u64,
    tok: *const TekkenTokenizer,
    max_ctx: u32,
    stream: ?cuda.Stream,
    prompt_ids: []const u32,
    raw_images: []const vision.RgbImage,
) nemochonk.serve_adapter.Error!ExpandedVision {
    return encodeAndExpandImagesWithProgress(gpa, io, enc_slot, vis_cache, model_dir, vram_ceiling_mib, tok, max_ctx, stream, prompt_ids, raw_images, null);
}

/// Like `encodeAndExpandImages`, forwarding per-image progress into `on_progress` (`#188`, `#193`).
pub fn encodeAndExpandImagesWithProgress(
    gpa: Allocator,
    io: std.Io,
    enc_slot: *?vision.PixtralEncoder,
    vis_cache: *mm_vision.VisionEmbdCache,
    model_dir: []const u8,
    vram_ceiling_mib: u64,
    tok: *const TekkenTokenizer,
    max_ctx: u32,
    stream: ?cuda.Stream,
    prompt_ids: []const u32,
    raw_images: []const vision.RgbImage,
    on_progress: ?vision.VisionProgressHook,
) nemochonk.serve_adapter.Error!ExpandedVision {
    // Reject placeholder/image count mismatches before spending GPU time (`#194`).
    var placeholders: usize = 0;
    for (prompt_ids) |tid| {
        if (tid == tok.image_token_id) placeholders += 1;
    }
    if (placeholders != raw_images.len) return error.ImageCountMismatch;

    const ImgSlot = struct {
        nx: u32 = 0,
        ny: u32 = 0,
        embd: []const f32 = &.{},
        owned: bool = false,
    };

    const hashes = try gpa.alloc(u64, raw_images.len);
    defer gpa.free(hashes);
    const slots = try gpa.alloc(ImgSlot, raw_images.len);
    defer {
        for (slots) |s| if (s.owned) gpa.free(s.embd);
        gpa.free(slots);
    }
    @memset(slots, .{});

    var miss_indices: std.ArrayList(usize) = .empty;
    defer miss_indices.deinit(gpa);
    var miss_imgs: std.ArrayList(vision.RgbImage) = .empty;
    defer miss_imgs.deinit(gpa);

    for (raw_images, 0..) |rgb, i| {
        const h = mm_vision.hashRgbImage(rgb);
        hashes[i] = h;
        if (vis_cache.lookup(h)) |hit| {
            // Duplicate the slice so later `vis_cache.insert()` evictions cannot invalidate it.
            const copy = try gpa.dupe(f32, hit.embd);
            slots[i] = .{ .nx = hit.nx, .ny = hit.ny, .embd = copy, .owned = true };
        } else {
            try miss_indices.append(gpa, i);
            try miss_imgs.append(gpa, rgb);
        }
    }

    if (miss_imgs.items.len > 0) {
        const pe = try ensureEncoder(gpa, io, enc_slot, model_dir, vram_ceiling_mib);
        const encoded = pe.encodeBatchWithProgress(gpa, miss_imgs.items, stream, null, on_progress) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.VramLimitExceeded => return error.VramLimitExceeded,
            else => return error.CallbackFailed,
        };
        defer {
            for (encoded) |*img| img.deinit(gpa);
            gpa.free(encoded);
        }
        for (encoded, miss_indices.items) |img, dst_i| {
            vis_cache.insert(hashes[dst_i], img.nx, img.ny, img.embd);
            const copy = try gpa.dupe(f32, img.embd);
            slots[dst_i] = .{ .nx = img.nx, .ny = img.ny, .embd = copy, .owned = true };
        }
    }

    const grids = try gpa.alloc(tokenizer.tekken.ImageGrid, slots.len);
    defer gpa.free(grids);
    const counts = try gpa.alloc(usize, slots.len);
    errdefer gpa.free(counts);
    var total_img_toks: usize = 0;
    for (slots, 0..) |s, i| {
        grids[i] = .{ .nx = s.nx, .ny = s.ny };
        const nt: usize = @as(usize, s.nx) * @as(usize, s.ny);
        counts[i] = nt;
        total_img_toks += nt;
    }

    const expanded = try tok.expandImagePlaceholders(gpa, prompt_ids, grids);
    errdefer gpa.free(expanded);
    if (expanded.len >= max_ctx) return error.ContextExceeded;

    const flat_embeds = try gpa.alloc([nemochonk.engine.dim]f32, total_img_toks);
    errdefer gpa.free(flat_embeds);
    var cursor: usize = 0;
    for (slots, counts) |s, nt| {
        const src_rows: []const [nemochonk.engine.dim]f32 = @alignCast(std.mem.bytesAsSlice([nemochonk.engine.dim]f32, std.mem.sliceAsBytes(s.embd)));
        @memcpy(flat_embeds[cursor .. cursor + nt], src_rows[0..nt]);
        cursor += nt;
    }
    return .{ .expanded = expanded, .embeds = flat_embeds, .image_counts = counts };
}

/// Resolves a single-token Yes/No answer ID in `TekkenTokenizer` via shared `vision_http.resolveAnswerTokenId` (`#166`).
pub fn resolveAnswerTokenId(
    tok: *const TekkenTokenizer,
    ra: Allocator,
    primary: []const u8,
    fallback: []const u8,
) ?u32 {
    return vision_http.resolveAnswerTokenId(ra, tok, primary, fallback);
}

/// Executes 1-pass multi-image Pixtral `VQAScore` across `images x clauses` (`#131`, `#144`).
/// Caller must hold `engine_mu`, active CUDA context, and a `.vision` `VramArbiter` lease.
pub fn scoreBatchLocked(
    gpa: Allocator,
    io: std.Io,
    ra: Allocator,
    enc_slot: *?vision.PixtralEncoder,
    vis_cache: *mm_vision.VisionEmbdCache,
    model_dir: []const u8,
    vram_ceiling_mib: u64,
    tok: *const TekkenTokenizer,
    adapter: *ServeAdapter,
    images: []const vision.RgbImage,
    clauses: []const []const u8,
    yes_id: u32,
    no_id: u32,
    out_scores: []llm_backend.VisionClauseScore,
) common.Error!void {
    const Slot = struct { nx: u32 = 0, ny: u32 = 0, embd: []const f32 = &.{} };
    const slots = try ra.alloc(Slot, images.len);
    var miss_indices: std.ArrayList(usize) = .empty;
    defer miss_indices.deinit(ra);
    var miss_imgs: std.ArrayList(vision.RgbImage) = .empty;
    defer miss_imgs.deinit(ra);
    const hashes = try ra.alloc(u64, images.len);

    for (images, 0..) |rgb, i| {
        const h = mm_vision.hashRgbImage(rgb);
        hashes[i] = h;
        if (vis_cache.lookup(h)) |hit| {
            slots[i] = .{ .nx = hit.nx, .ny = hit.ny, .embd = try ra.dupe(f32, hit.embd) };
        } else {
            try miss_indices.append(ra, i);
            try miss_imgs.append(ra, rgb);
        }
    }

    if (miss_imgs.items.len > 0) {
        const pe = ensureEncoder(gpa, io, enc_slot, model_dir, vram_ceiling_mib) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.VramLimitExceeded => error.VramLimitExceeded,
            else => error.CallbackFailed,
        };
        const encoded = pe.encodeBatch(gpa, miss_imgs.items, adapter.eng.stream, null) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.VramLimitExceeded => error.VramLimitExceeded,
            else => error.CallbackFailed,
        };
        defer {
            for (encoded) |*img| img.deinit(gpa);
            gpa.free(encoded);
        }
        for (encoded, miss_indices.items) |enc, dst_i| {
            vis_cache.insert(hashes[dst_i], enc.nx, enc.ny, enc.embd);
            slots[dst_i] = .{ .nx = enc.nx, .ny = enc.ny, .embd = try ra.dupe(f32, enc.embd) };
        }
    }

    const suffixes = try ra.alloc([]const u32, clauses.len);
    for (clauses, 0..) |clause, i| {
        const prompt_txt = try vision_http.formatClausePrompt(ra, clause);
        var suf: std.ArrayList(u32) = .empty;
        errdefer suf.deinit(ra);
        try tok.encodeInto(ra, prompt_txt, &suf);
        try suf.append(ra, tok.inst_close_id);
        suffixes[i] = try suf.toOwnedSlice(ra);
    }

    const raw_logits = try ra.alloc([2]f32, clauses.len);
    var base_prefix: std.ArrayList(u32) = .empty;
    defer base_prefix.deinit(ra);
    for (slots, 0..) |s, img_i| {
        const nt: usize = @as(usize, s.nx) * @as(usize, s.ny);
        const flat_embeds = try ra.alloc([nemochonk.engine.dim]f32, nt);
        const src_rows: []const [nemochonk.engine.dim]f32 = @alignCast(std.mem.bytesAsSlice([nemochonk.engine.dim]f32, std.mem.sliceAsBytes(s.embd)));
        @memcpy(flat_embeds, src_rows[0..nt]);

        base_prefix.clearRetainingCapacity();
        try base_prefix.append(ra, tok.bos_id);
        try base_prefix.append(ra, tok.settings_open_id);
        try tok.encodeInto(ra, "{\"reasoning_effort\":null}", &base_prefix);
        try base_prefix.append(ra, tok.settings_close_id);
        try base_prefix.append(ra, tok.inst_open_id);
        try tok.appendImageGrid(ra, .{ .nx = s.nx, .ny = s.ny }, &base_prefix);

        adapter.scoreVisionClauses(base_prefix.items, flat_embeds, tok.image_token_id, suffixes, yes_id, no_id, raw_logits) catch |err| return switch (err) {
            error.ContextFull, error.ContextExceeded => error.ContextExceeded,
            error.EmptyPrompt => error.EmptyPrompt,
            error.OutOfMemory => error.OutOfMemory,
            error.VramLimitExceeded => error.VramLimitExceeded,
            else => error.CallbackFailed,
        };
        const dst = out_scores[img_i * clauses.len ..][0..clauses.len];
        for (raw_logits, 0..) |pair, i| {
            dst[i] = .{ .logit_yes = pair[0], .logit_no = pair[1], .p_yes = vision_http.calibrateYesProbability(pair[0], pair[1]) };
        }
    }
}
