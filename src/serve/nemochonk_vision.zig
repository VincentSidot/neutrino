//! Pixtral Vision encoding, image-placeholder expansion, and multi-image
//! 1-pass `VQAScore` bridge for `NemoChonkBackend` (`#128`, `#131`, `#144`).
//!
//! Extracted from `nemochonk_backend.zig` to keep backend adapters lean and
//! modular while preserving `0 MiB` VRAM at rest under `VramArbiter`.

const std = @import("std");
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const nemochonk = @import("nemochonk");
const common = @import("common.zig");
const vision_http = @import("vision_http.zig");
const llm_backend = @import("llm_backend.zig");

const Allocator = std.mem.Allocator;
const TekkenTokenizer = tokenizer.tekken.TekkenTokenizer;
const ServeAdapter = nemochonk.serve_adapter.ServeAdapter;

/// Expanded prompt tokens and flattened Pixtral embeddings `[total_img_toks, dim]`.
pub const ExpandedVision = struct {
    expanded: []u32,
    embeds: [][nemochonk.engine.dim]f32,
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

/// Encodes `raw_images` via Pixtral ViT and expands Tekken image placeholders in `prompt_ids`.
pub fn encodeAndExpandImages(
    gpa: Allocator,
    io: std.Io,
    enc_slot: *?vision.PixtralEncoder,
    model_dir: []const u8,
    vram_ceiling_mib: u64,
    tok: *const TekkenTokenizer,
    max_ctx: u32,
    stream: ?cuda.Stream,
    prompt_ids: []const u32,
    raw_images: []const vision.RgbImage,
) nemochonk.serve_adapter.Error!ExpandedVision {
    return encodeAndExpandImagesWithProgress(gpa, io, enc_slot, model_dir, vram_ceiling_mib, tok, max_ctx, stream, prompt_ids, raw_images, null);
}

/// Like `encodeAndExpandImages`, forwarding per-image progress into `on_progress` (`#188`).
pub fn encodeAndExpandImagesWithProgress(
    gpa: Allocator,
    io: std.Io,
    enc_slot: *?vision.PixtralEncoder,
    model_dir: []const u8,
    vram_ceiling_mib: u64,
    tok: *const TekkenTokenizer,
    max_ctx: u32,
    stream: ?cuda.Stream,
    prompt_ids: []const u32,
    raw_images: []const vision.RgbImage,
    on_progress: ?vision.VisionProgressHook,
) nemochonk.serve_adapter.Error!ExpandedVision {
    const pe = try ensureEncoder(gpa, io, enc_slot, model_dir, vram_ceiling_mib);
    const encoded = pe.encodeBatchWithProgress(gpa, raw_images, stream, null, on_progress) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.VramLimitExceeded => return error.VramLimitExceeded,
        else => return error.CallbackFailed,
    };
    defer {
        for (encoded) |*img| img.deinit(gpa);
        gpa.free(encoded);
    }

    const grids = try gpa.alloc(tokenizer.tekken.ImageGrid, encoded.len);
    defer gpa.free(grids);
    var total_img_toks: usize = 0;
    for (encoded, 0..) |img, i| {
        grids[i] = .{ .nx = img.nx, .ny = img.ny };
        total_img_toks += img.nTokens();
    }

    const expanded = try tok.expandImagePlaceholders(gpa, prompt_ids, grids);
    errdefer gpa.free(expanded);
    if (expanded.len >= max_ctx) return error.ContextExceeded;

    const flat_embeds = try gpa.alloc([nemochonk.engine.dim]f32, total_img_toks);
    var cursor: usize = 0;
    for (encoded) |img| {
        const nt: usize = img.nTokens();
        const src_rows: []const [nemochonk.engine.dim]f32 = @alignCast(std.mem.bytesAsSlice([nemochonk.engine.dim]f32, std.mem.sliceAsBytes(img.embd)));
        @memcpy(flat_embeds[cursor .. cursor + nt], src_rows[0..nt]);
        cursor += nt;
    }
    return .{ .expanded = expanded, .embeds = flat_embeds };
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
    const pe = ensureEncoder(gpa, io, enc_slot, model_dir, vram_ceiling_mib) catch |err| return switch (err) {
        error.OutOfMemory, error.VramLimitExceeded => error.OutOfMemory,
        else => error.CallbackFailed,
    };
    const encoded = pe.encodeBatch(gpa, images, adapter.eng.stream, null) catch |err| switch (err) {
        error.OutOfMemory, error.VramLimitExceeded => return error.OutOfMemory,
        else => return error.CallbackFailed,
    };
    defer {
        for (encoded) |*img| img.deinit(gpa);
        gpa.free(encoded);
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
    for (encoded, 0..) |enc, img_i| {
        const nt = enc.nTokens();
        const flat_embeds = try ra.alloc([nemochonk.engine.dim]f32, nt);
        const src_rows: []const [nemochonk.engine.dim]f32 = @alignCast(std.mem.bytesAsSlice([nemochonk.engine.dim]f32, std.mem.sliceAsBytes(enc.embd)));
        @memcpy(flat_embeds, src_rows[0..nt]);

        base_prefix.clearRetainingCapacity();
        try base_prefix.append(ra, tok.bos_id);
        try base_prefix.append(ra, tok.settings_open_id);
        try tok.encodeInto(ra, "{\"reasoning_effort\":null}", &base_prefix);
        try base_prefix.append(ra, tok.settings_close_id);
        try base_prefix.append(ra, tok.inst_open_id);
        try tok.appendImageGrid(ra, .{ .nx = enc.nx, .ny = enc.ny }, &base_prefix);

        adapter.scoreVisionClauses(base_prefix.items, flat_embeds, tok.image_token_id, suffixes, yes_id, no_id, raw_logits) catch |err| return switch (err) {
            error.ContextFull, error.ContextExceeded => error.ContextExceeded,
            error.EmptyPrompt => error.EmptyPrompt,
            error.OutOfMemory, error.VramLimitExceeded => error.OutOfMemory,
            else => error.CallbackFailed,
        };
        const dst = out_scores[img_i * clauses.len ..][0..clauses.len];
        for (raw_logits, 0..) |pair, i| {
            dst[i] = .{ .logit_yes = pair[0], .logit_no = pair[1], .p_yes = vision_http.calibrateYesProbability(pair[0], pair[1]) };
        }
    }
}
