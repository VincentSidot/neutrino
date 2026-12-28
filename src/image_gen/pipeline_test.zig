//! Unit tests for `pipeline.zig` inline `<imageN>` splicing and reference auto-resize.

const std = @import("std");
const tokenizer = @import("tokenizer");
const pipeline = @import("pipeline.zig");
const te_mod = @import("qwen3vl.zig");

const Allocator = std.mem.Allocator;

fn buildByteTestTokenizer(gpa: Allocator) Allocator.Error!tokenizer.Tokenizer {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();

    // Minimal byte-level tokenizer (IDs 0..255 = raw ASCII bytes) + ChatML specials.
    const vocab = try a.alloc([]const u8, 256);
    var bpe_to_id: std.StringHashMapUnmanaged(u32) = .{};
    errdefer bpe_to_id.deinit(a);
    try bpe_to_id.ensureTotalCapacity(a, 256);
    var byte_ids: [256]u32 = undefined;
    for (0..256) |b| {
        const raw = try a.alloc(u8, 1);
        raw[0] = @intCast(b);
        vocab[b] = raw;
        byte_ids[b] = @intCast(b);
    }
    const SpecialTok = std.meta.Child(@TypeOf(@as(tokenizer.Tokenizer, undefined).specials));
    const specials = try a.alloc(SpecialTok, 2);
    specials[0] = .{ .text = "<|im_start|>", .id = te_mod.im_start_token_id };
    specials[1] = .{ .text = "<|im_end|>", .id = te_mod.im_start_token_id + 1 };

    return .{
        .arena = arena,
        .vocab = vocab,
        .bpe_to_id = bpe_to_id,
        .byte_token_id = byte_ids,
        .merge_table = .{},
        .specials = specials,
        .eos_id = te_mod.im_start_token_id + 1,
        .pad_id = 0,
        .bos_id = null,
        .add_bos = false,
        .im_start_id = te_mod.im_start_token_id,
        .im_end_id = te_mod.im_start_token_id + 1,
        .think_start_id = null,
        .think_end_id = null,
        .endoftext_id = null,
        .max_token_bytes = 1,
    };
}

test "computeRefDimensions applies smart auto-cap and explicit ref_resolution" {
    // 1 ref at 1024x1024 -> untouched (no resize)
    const r1 = pipeline.computeRefDimensions(1024, 1024, 1, 0);
    try std.testing.expectEqual(@as(u32, 1024), r1.w);
    try std.testing.expectEqual(@as(u32, 1024), r1.h);
    try std.testing.expect(!r1.needs_resize);

    // 1 oversized ref 2000x1500 (4:3) -> auto-capped to ~1024^2 preserving 4:3, multiples of 32
    const r_big = pipeline.computeRefDimensions(2000, 1500, 1, 0);
    try std.testing.expect(r_big.needs_resize);
    try std.testing.expectEqual(@as(u32, 0), r_big.w % 32);
    try std.testing.expectEqual(@as(u32, 0), r_big.h % 32);
    try std.testing.expectEqual(@as(u32, 1184), r_big.w);
    try std.testing.expectEqual(@as(u32, 896), r_big.h);

    // 4 refs at 1024x1024 -> auto-capped to 768x768 so 4 refs fit comfortably in 22 GiB VRAM
    const r4 = pipeline.computeRefDimensions(1024, 1024, 4, 0);
    try std.testing.expect(r4.needs_resize);
    try std.testing.expectEqual(@as(u32, 768), r4.w);
    try std.testing.expectEqual(@as(u32, 768), r4.h);

    // 4 small refs at 512x512 -> not upscaled in auto mode
    const r4_small = pipeline.computeRefDimensions(512, 512, 4, 0);
    try std.testing.expect(!r4_small.needs_resize);
    try std.testing.expectEqual(@as(u32, 512), r4_small.w);
    try std.testing.expectEqual(@as(u32, 512), r4_small.h);

    // Explicit ref_resolution = 512 on 1024x512 (2:1) -> sqrt(512^2 * 2)=724->736, sqrt(512^2 / 2)=362->352
    const r_exp = pipeline.computeRefDimensions(1024, 512, 1, 512);
    try std.testing.expect(r_exp.needs_resize);
    try std.testing.expectEqual(@as(u32, 736), r_exp.w);
    try std.testing.expectEqual(@as(u32, 352), r_exp.h);
}

test "tokenizeQwenImage21Prompt supports inline, repeated, out-of-order, and prepended <imageN> tags" {
    const gpa = std.testing.allocator;
    var tok = try buildByteTestTokenizer(gpa);
    defer tok.deinit();

    // 1. Prepended fallback when prompt has no `<imageN>` tags.
    var prep = try pipeline.tokenizeQwenImage21Prompt(gpa, &tok, "replace hat", 2);
    defer prep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), prep.image_slots.len);
    // Post-crop prefix starts with `<|im_start|>user\n` (1 + 5 = 6 tokens) + `<image1>` (8) -> slot 14, + ` <image2>` (9) -> slot 23
    try std.testing.expectEqual(@as(u32, 14), prep.image_slots[0]);
    try std.testing.expectEqual(@as(u32, 23), prep.image_slots[1]);

    // 2. Inline tags (including repeated mentions as in bfs_head_v1.1) splice at FIRST occurrence without prepending duplicates.
    const bfs_prompt = "head_swap: start with <image1> as base. remove head from <image1> and use <image2>, keeping <image2>.";
    var inl = try pipeline.tokenizeQwenImage21Prompt(gpa, &tok, bfs_prompt, 2);
    defer inl.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), inl.image_slots.len);
    const p1_end: u32 = @intCast(std.mem.find(u8, bfs_prompt, "<image1>").? + "<image1>".len);
    const p2_end: u32 = @intCast(std.mem.find(u8, bfs_prompt, "<image2>").? + "<image2>".len);
    try std.testing.expectEqual(@as(u32, 6) + p1_end, inl.image_slots[0]);
    try std.testing.expectEqual(@as(u32, 6) + p2_end, inl.image_slots[1]);

    // 3. Out-of-order `<image2>` before `<image1>` records exact per-ref slots.
    const rev_prompt = "put <image2> onto <image1> now";
    var rev = try pipeline.tokenizeQwenImage21Prompt(gpa, &tok, rev_prompt, 2);
    defer rev.deinit(gpa);
    try std.testing.expect(rev.image_slots[1] < rev.image_slots[0]);
    try std.testing.expectEqual(@as(u32, 6 + 12), rev.image_slots[1]);
    try std.testing.expectEqual(@as(u32, 6 + 26), rev.image_slots[0]);

    // 4. Partial tags: `<image1>` inline, `<image2>` missing -> `<image2>` prepended, `<image1>` inline.
    const part_prompt = "relight <image1> softly";
    var part = try pipeline.tokenizeQwenImage21Prompt(gpa, &tok, part_prompt, 2);
    defer part.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 6 + 8), part.image_slots[1]);
    try std.testing.expectEqual(@as(u32, 6 + 8 + 16), part.image_slots[0]);
}
