//! Unit tests for `pipeline.zig` inline `<imageN>` splicing and reference auto-resize.

const std = @import("std");
const tokenizer = @import("tokenizer");
const pipeline = @import("pipeline.zig");
const dit_mod = @import("qwen_image21.zig");
const schedule_mod = @import("schedule.zig");
const dicache = @import("dicache.zig");
const taylorseer = @import("taylorseer.zig");
const helpers = @import("pipeline_helpers.zig");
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

test "sameAspectWithin16 and computeEditRefDimensions match first source to result grid (#189)" {
    // Exact and 16-px-rounded matching proportions.
    try std.testing.expect(pipeline.sameAspectWithin16(2752, 1552, 2752, 1552));
    try std.testing.expect(pipeline.sameAspectWithin16(2752, 1552, 2752, 1536));
    try std.testing.expect(pipeline.sameAspectWithin16(2752, 1552, 2384, 1344));
    try std.testing.expect(pipeline.sameAspectWithin16(2752, 1552, 1376, 768));
    try std.testing.expect(pipeline.sameAspectWithin16(1920, 1080, 2752, 1536));
    try std.testing.expect(pipeline.sameAspectWithin16(1728, 2304, 1536, 2048));
    try std.testing.expect(pipeline.sameAspectWithin16(2048, 1360, 2048, 1360));

    // Distinct proportions must not match.
    try std.testing.expect(!pipeline.sameAspectWithin16(1024, 1024, 1024, 768));
    try std.testing.expect(!pipeline.sameAspectWithin16(2752, 1552, 1024, 1024));
    try std.testing.expect(!pipeline.sameAspectWithin16(1024, 1024, 1024, 992));
    try std.testing.expect(!pipeline.sameAspectWithin16(0, 1024, 1024, 1024));

    // 1. Whole-picture edit (`ri == 0`, `ref_resolution == 0`, same proportions): exact result size!
    // Even for `2048x1360` (non-multiple of 32) and `2752x1536` (> 2048 wide).
    const e_exact = pipeline.computeEditRefDimensions(0, 2048, 1360, 2048, 1360, 1, 0, true);
    try std.testing.expectEqual(@as(u32, 2048), e_exact.w);
    try std.testing.expectEqual(@as(u32, 1360), e_exact.h);
    try std.testing.expect(!e_exact.needs_resize);

    const e_wide = pipeline.computeEditRefDimensions(0, 2752, 1552, 2752, 1536, 1, 0, true);
    try std.testing.expectEqual(@as(u32, 2752), e_wide.w);
    try std.testing.expectEqual(@as(u32, 1536), e_wide.h);
    try std.testing.expect(e_wide.needs_resize);

    const e_photo = pipeline.computeEditRefDimensions(0, 1728, 2304, 1536, 2048, 1, 0, true);
    try std.testing.expectEqual(@as(u32, 1536), e_photo.w);
    try std.testing.expectEqual(@as(u32, 2048), e_photo.h);
    try std.testing.expect(e_photo.needs_resize);

    // 2. Secondary source (`ri > 0`) stays reduced as today (`768` cap for 4 refs, `1024` for 2 refs).
    const e_sec2 = pipeline.computeEditRefDimensions(1, 2048, 1152, 2048, 1152, 2, 0, true);
    const base_sec2 = pipeline.computeRefDimensions(2048, 1152, 2, 0);
    try std.testing.expectEqual(base_sec2.w, e_sec2.w);
    try std.testing.expectEqual(base_sec2.h, e_sec2.h);

    const e_sec4 = pipeline.computeEditRefDimensions(2, 1024, 1024, 2048, 2048, 4, 0, true);
    try std.testing.expectEqual(@as(u32, 768), e_sec4.w);
    try std.testing.expectEqual(@as(u32, 768), e_sec4.h);

    // 3. Explicit `ref_resolution` is obeyed as today even on `ri == 0`.
    const e_exp = pipeline.computeEditRefDimensions(0, 2048, 1152, 2048, 1152, 1, 1024, true);
    const base_exp = pipeline.computeRefDimensions(2048, 1152, 1, 1024);
    try std.testing.expectEqual(base_exp.w, e_exp.w);
    try std.testing.expectEqual(base_exp.h, e_exp.h);

    // 4. Different proportions fall back to `computeRefDimensions`.
    const e_diff = pipeline.computeEditRefDimensions(0, 2752, 1552, 1024, 1024, 1, 0, true);
    const base_diff = pipeline.computeRefDimensions(2752, 1552, 1, 0);
    try std.testing.expectEqual(base_diff.w, e_diff.w);
    try std.testing.expectEqual(base_diff.h, e_diff.h);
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

test "PromptCondCache 2-slot LRU hit, miss, eviction, and size cap (#187)" {
    const gpa = std.testing.allocator;
    var cache: pipeline.PromptCondCache = .{};
    defer cache.deinit(gpa);

    const k1 = [_]u32{ 10, 20, 30 };
    const k2 = [_]u32{ 10, 20, 31 };
    const k3 = [_]u32{ 10, 20, 32 };
    try std.testing.expect(cache.lookup(&k1) == null);

    const h1 = try gpa.alloc(f32, 6);
    @memcpy(h1, &[_]f32{ 1, 2, 3, 4, 5, 6 });
    try std.testing.expect(try cache.storeOwned(gpa, &k1, h1, 3, 2));

    const hit1 = cache.lookup(&k1) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 3), hit1.n_tokens);
    try std.testing.expectEqual(@as(u32, 2), hit1.dim);
    try std.testing.expectEqual(@as(f32, 6.0), hit1.hidden[5]);
    try std.testing.expect(cache.lookup(&k2) == null);

    // Second slot holds negative_prompt alongside positive prompt without evicting k1.
    const h2 = try gpa.alloc(f32, 4);
    @memcpy(h2, &[_]f32{ 9, 8, 7, 6 });
    try std.testing.expect(try cache.storeOwned(gpa, &k2, h2, 2, 2));
    try std.testing.expect(cache.lookup(&k1) != null);
    const hit2 = cache.lookup(&k2) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(f32, 9.0), hit2.hidden[0]);

    // Touch k1 so k2 becomes LRU; inserting k3 evicts k2 and keeps k1 + k3.
    try std.testing.expect(cache.lookupTouch(&k1) != null);
    const h3 = try gpa.alloc(f32, 2);
    @memcpy(h3, &[_]f32{ 4, 5 });
    try std.testing.expect(try cache.storeOwned(gpa, &k3, h3, 1, 2));
    try std.testing.expect(cache.lookup(&k1) != null);
    try std.testing.expect(cache.lookup(&k2) == null);
    try std.testing.expect(cache.lookup(&k3) != null);

    const big = try gpa.alloc(f32, pipeline.PromptCondCache.max_cached_bytes / @sizeOf(f32) + 1);
    defer gpa.free(big);
    try std.testing.expect(!try cache.storeOwned(gpa, &k2, big, 1024, 4096));
    try std.testing.expect(cache.lookup(&k3) != null);
}

test "FlowMatch sigma schedule, denoise truncation, CFG blend, and short-step cache guard (#112, #187)" {
    const gpa = std.testing.allocator;
    const sigmas = try dit_mod.computeFlowMatchSigmas(gpa, 6, 0.69);
    defer gpa.free(sigmas);
    try std.testing.expectEqual(@as(usize, 7), sigmas.len);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sigmas[0], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), sigmas[6]);
    for (0..6) |i| try std.testing.expect(sigmas[i] > sigmas[i + 1]);

    const s_half = dit_mod.truncateSigmasForDenoise(sigmas, 0.5);
    try std.testing.expectEqual(@as(usize, 4), s_half.len);
    try std.testing.expectApproxEqAbs(sigmas[3], s_half[0], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), s_half[3]);

    const noise = [_]f32{ 2.0, -4.0, 0.5, 1.0 };
    const z_base = [_]f32{ 10.0, 6.0, -3.5, 0.0 };
    var blended: [4]f32 = undefined;
    dit_mod.blendFlowMatchLatent(&blended, &noise, &z_base, 0.35);
    for (0..4) |i| {
        try std.testing.expectApproxEqAbs(0.35 * noise[i] + 0.65 * z_base[i], blended[i], 1e-6);
    }

    // CFG velocity mix: v = v_u + g * (v_c - v_u)
    var vc = [_]f32{ 3.0, -1.0, 2.0, 0.5 };
    const vu = [_]f32{ 1.0, 1.0, 2.0, -0.5 };
    helpers.combineCfgVelocityInPlace(&vc, &vu, 2.5);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), vc[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -4.0), vc[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), vc[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), vc[3], 1e-6);

    // Short-step cache guard (#187): disabled below min_safe_steps (10), enabled at >= 10.
    try std.testing.expect(!dicache.Config.balanced.effectiveForSteps(4).enabled);
    try std.testing.expect(!dicache.Config.fast.effectiveForSteps(8).enabled);
    try std.testing.expect(dicache.Config.balanced.effectiveForSteps(10).enabled);
    try std.testing.expect(!taylorseer.Config.balanced.effectiveForSteps(4).enabled);
    try std.testing.expect(!taylorseer.Config.fast.effectiveForSteps(8).enabled);
    try std.testing.expect(taylorseer.Config.balanced.effectiveForSteps(12).enabled);

    // Default model limits sanity checks (#187).
    try std.testing.expect(schedule_mod.qwen21_turbo_steps_limits.isValid());
    try std.testing.expect(schedule_mod.qwen21_turbo_guidance_limits.isValid());
    try std.testing.expect(!schedule_mod.qwen21_turbo_guidance_limits.supportsTwoPass());
    try std.testing.expect(schedule_mod.qwen21_base_steps_limits.isValid());
    try std.testing.expect(schedule_mod.qwen21_base_guidance_limits.isValid());
    try std.testing.expect(schedule_mod.qwen21_base_guidance_limits.supportsTwoPass());
    try std.testing.expect(schedule_mod.ideogram46_steps_limits.isValid());
    try std.testing.expect(!schedule_mod.ideogram46_guidance_limits.supportsTwoPass());
}

fn mockGenerateSingle(_: *anyopaque, gpa: Allocator, _: std.Io, req: pipeline.GenerateRequest) pipeline.Error!pipeline.GenerateResult {
    const s = req.seed orelse 7;
    const bytes = try gpa.dupe(u8, "PNG");
    return .{
        .png_bytes = bytes,
        .width = req.width,
        .height = req.height,
        .seed = s,
        .te_ms = 1.0,
        .dit_ms = 2.0,
        .vae_ms = 3.0,
    };
}

test "ImageGenBackend.generateBatch fallback runs all requested seeds (#112)" {
    const gpa = std.testing.allocator;
    var dummy: u8 = 0;
    const b: pipeline.ImageGenBackend = .{
        .ctx = &dummy,
        .model_name = "mock-img",
        .meta = .{ .supports_denoise = true },
        .generateFn = mockGenerateSingle,
    };
    const seeds = [_]u64{ 11, 22, 33 };
    var res = try b.generateBatch(gpa, std.testing.io, .{
        .prompt = "test",
        .width = 512,
        .height = 512,
        .seeds = &seeds,
    });
    defer res.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), res.items.len);
    try std.testing.expectEqual(@as(u64, 11), res.items[0].seed);
    try std.testing.expectEqual(@as(u64, 22), res.items[1].seed);
    try std.testing.expectEqual(@as(u64, 33), res.items[2].seed);
    try std.testing.expectEqualStrings("PNG", res.items[0].png_bytes);
}
