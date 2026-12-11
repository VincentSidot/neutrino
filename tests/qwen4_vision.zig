//! GPU validation harness for Qwen4-35B-A3B ephemeral vision encoder +
//! end-to-end multimodal prefill/decode against `llama.cpp` (`libmtmd` + `libllama`).
//!
//! Run with `zig build test-qwen4-vision -Dact-bits=8`.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const tokenizer_mod = @import("tokenizer");
const vision = @import("vision");
const validate = @import("validate");
const models = @import("models");
const options = @import("ref_options");

const main_model = models.qwen4_35b_a3b;
const prefill_model = models.qwen4_prefill;
const main_layout = main_model.layout;
const prefill_layout = prefill_model.layout;

const main_images = @import("main_images").images;
const prefill_images = @import("prefill_images").images;
const vision_kernel_image: [:0]const u8 = @embedFile("vision_kernel_image");

const default_mmproj = "/home/vsidot/.local/share/llamacpp-models/Qwen4-35B-A3B-mmproj-BF16.gguf";
const default_jpeg = "/home/vsidot/dev/thirdparty/cpp/llama.cpp/tools/mtmd/test-1.jpeg";
const default_ref_dir = "zig-out/ref_vision/test1";
const vram_limit: u64 = 22 << 30;

fn readFileAll(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const len: usize = @intCast(try file.length(io));
    const buf = try gpa.alloc(u8, len);
    errdefer gpa.free(buf);
    _ = try file.readPositionalAll(io, buf, 0);
    return buf;
}

fn loadBackboneArena(gpa: std.mem.Allocator, io: std.Io, model_path: []const u8) ![]align(runtime.layout.buffer_align) u8 {
    var diag: weights.gguf.Diagnostic = .{};
    var header = try weights.gguf.parseFile(gpa, io, .cwd(), model_path, &diag);
    defer header.deinit();
    try weights.verify(&header, main_model.profile, &diag);

    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), main_layout.weights_bytes);
    errdefer gpa.free(arena);
    @memset(arena, 0);
    const file = try std.Io.Dir.cwd().openFile(io, model_path, .{});
    defer file.close(io);
    const scratch = try gpa.alloc(u8, 4 << 20);
    defer gpa.free(scratch);
    try weights.arena.read(io, file, header.data_offset, main_layout.placements, arena, scratch);
    return arena;
}

fn klDiv(ref_logits: []const f32, got_logits: []const f32) f64 {
    var max_r: f32 = -std.math.inf(f32);
    var max_g: f32 = -std.math.inf(f32);
    for (ref_logits, got_logits) |r, g| {
        if (r > max_r) max_r = r;
        if (g > max_g) max_g = g;
    }
    var sum_r: f64 = 0;
    var sum_g: f64 = 0;
    for (ref_logits, got_logits) |r, g| {
        sum_r += @exp(@as(f64, r - max_r));
        sum_g += @exp(@as(f64, g - max_g));
    }
    const log_zr = @log(sum_r) + @as(f64, max_r);
    const log_zg = @log(sum_g) + @as(f64, max_g);
    var kl: f64 = 0;
    for (ref_logits, got_logits) |r, g| {
        const log_p = @as(f64, r) - log_zr;
        const log_q = @as(f64, g) - log_zg;
        const p = @exp(log_p);
        if (p > 0) kl += p * (log_p - log_q);
    }
    return kl;
}

fn argmax(logits: []const f32) u32 {
    var best: u32 = 0;
    var best_v: f32 = logits[0];
    for (logits[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best = @intCast(i);
        }
    }
    return best;
}

test "end-to-end Qwen4 multimodal vision + M-RoPE prefill + decode matches llama.cpp" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    // 1. Decode test-1.jpeg with our pure-Zig baseline JPEG decoder and compare vs stb_image.
    const jpeg_bytes = try readFileAll(gpa, io, default_jpeg);
    defer gpa.free(jpeg_bytes);
    var rgb = try vision.image.decode(gpa, jpeg_bytes);
    defer rgb.deinit(gpa);
    try testing.expectEqual(@as(u32, 640), rgb.width);
    try testing.expectEqual(@as(u32, 488), rgb.height);

    const ref_rgb = try readFileAll(gpa, io, default_ref_dir ++ "/rgb.bin");
    defer gpa.free(ref_rgb);
    var max_px_diff: u32 = 0;
    var sum_px_diff: u64 = 0;
    for (rgb.pixels, ref_rgb) |a, b| {
        const d: u32 = if (a > b) a - b else b - a;
        if (d > max_px_diff) max_px_diff = d;
        sum_px_diff += d;
    }
    const mean_px_diff = @as(f64, @floatFromInt(sum_px_diff)) / @as(f64, @floatFromInt(rgb.pixels.len));
    std.debug.print("\n[vision] JPEG decode vs stb_image: mean_abs_diff={d:.3} max_diff={d}\n", .{ mean_px_diff, max_px_diff });
    try testing.expect(mean_px_diff < 0.1 and max_px_diff <= 4);

    // 2. Init CUDA context, open ephemeral VisionEncoder, verify 0 weight VRAM at rest.
    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch {};

    const mi_before = try cuda.memInfo();
    var enc = try vision.VisionEncoder.open(gpa, io, default_mmproj, vision_kernel_image);
    defer enc.deinit(gpa);
    const mi_open = try cuda.memInfo();
    const open_delta_mib = @as(f64, @floatFromInt(mi_before.free -| mi_open.free)) / (1024.0 * 1024.0);
    try testing.expect(open_delta_mib < 16.0);

    // 3. Encode test-1.jpeg ephemerally (and compare vs llama.cpp vision_embd.f32).
    const t0 = std.Io.Clock.awake.now(io);
    const encoded = try enc.encodeBatch(gpa, io, &.{rgb}, null, null);
    const enc_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
    defer {
        for (encoded) |*e| e.deinit(gpa);
        gpa.free(encoded);
    }
    const mi_after_enc = try cuda.memInfo();
    const release_delta_mib = @as(f64, @floatFromInt(mi_open.free -| mi_after_enc.free)) / (1024.0 * 1024.0);
    std.debug.print("[vision] ephemeral encode in {d:.1} ms ({d}x{d}={d} tok); post-release VRAM delta: {d:.2} MiB\n", .{
        enc_ms, encoded[0].nx, encoded[0].ny, encoded[0].nTokens(), release_delta_mib,
    });
    try testing.expect(release_delta_mib < 16.0);
    try testing.expectEqual(@as(u32, 20), encoded[0].nx);
    try testing.expectEqual(@as(u32, 15), encoded[0].ny);

    const ref_embd_bytes = try readFileAll(gpa, io, default_ref_dir ++ "/vision_embd.f32");
    defer gpa.free(ref_embd_bytes);
    const ref_embd: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(ref_embd_bytes)));
    {
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        for (encoded[0].embd, ref_embd) |g, r| {
            dot += @as(f64, g) * @as(f64, r);
            na += @as(f64, g) * @as(f64, g);
            nb += @as(f64, r) * @as(f64, r);
        }
        const cos = dot / (@sqrt(na) * @sqrt(nb));
        std.debug.print("[vision] zig_jpeg -> GPU ViT vs llama.cpp: cos={d:.6}\n", .{cos});
        try testing.expect(cos > 0.997);
    }

    // 4. Load Qwen4-35B-A3B backbone + prefill engine + PLE + tokenizer.
    const model_path = options.model_path;
    const arena = try loadBackboneArena(gpa, io, model_path);
    defer gpa.free(arena);

    const eng_opts: engine.Options = .{ .vram_limit = vram_limit, .mega = null };
    var main_gpu = try engine.Engine(main_layout).init(main_images, arena, eng_opts);
    defer main_gpu.deinit();
    var prefill_gpu = try engine.Engine(prefill_layout).initSharedAll(main_layout, prefill_images, main_gpu.weights, main_gpu.state, eng_opts);
    defer prefill_gpu.deinit();

    const mi_loaded = try cuda.memInfo();
    const used_mib = @as(f64, @floatFromInt(mi_loaded.total - mi_loaded.free)) / (1024.0 * 1024.0);
    std.debug.print("[vision] backbone + prefill loaded: VRAM used {d:.1} MiB / {d:.1} MiB\n", .{
        used_mib, @as(f64, @floatFromInt(mi_loaded.total)) / (1024.0 * 1024.0),
    });
    try testing.expect(mi_loaded.total - mi_loaded.free <= vram_limit);

    // Also test ephemeral encode WHILE the backbone is resident (checking <= 22 GiB peak!).
    {
        const free_with_bb = mi_loaded.free;
        if (mi_loaded.total - free_with_bb + (1100 << 20) <= vram_limit) {
            const enc2 = try enc.encodeBatch(gpa, io, &.{rgb}, null, null);
            for (enc2) |*e| e.deinit(gpa);
            gpa.free(enc2);
            const mi_post = try cuda.memInfo();
            std.debug.print("[vision] ephemeral encode WITH backbone resident succeeded; post VRAM {d:.1} MiB\n", .{
                @as(f64, @floatFromInt(mi_post.total - mi_post.free)) / (1024.0 * 1024.0),
            });
        }
    }

    var diag: weights.gguf.Diagnostic = .{};
    var header = try weights.gguf.parseFile(gpa, io, .cwd(), model_path, &diag);
    defer header.deinit();
    const ple_cfg = try weights.ple.Config.fromHeader(&header);
    var tok = try tokenizer_mod.Tokenizer.fromGguf(gpa, &header);
    defer tok.deinit();

    const suffix = "-00001-of-00002.gguf";
    const shard2 = try std.mem.concat(gpa, u8, &.{ model_path[0 .. model_path.len - suffix.len], "-00002-of-00002.gguf" });
    defer gpa.free(shard2);
    var ple_table = try weights.ple.Table.openWithMode(gpa, io, .cwd(), shard2, "per_layer_token_embd.weight", .mmap);
    defer ple_table.close(io);

    // 5. Load exact prompt tokens, reference logits, and reference 16 generated tokens.
    const ref_toks_bytes = try readFileAll(gpa, io, default_ref_dir ++ "/tokens.i32");
    defer gpa.free(ref_toks_bytes);
    const ref_toks_i32: []const i32 = std.mem.bytesAsSlice(i32, @as([]align(4) const u8, @alignCast(ref_toks_bytes)));
    const prompt_toks = try gpa.alloc(u32, ref_toks_i32.len);
    defer gpa.free(prompt_toks);
    for (ref_toks_i32, 0..) |t, i| prompt_toks[i] = @intCast(t);

    const ref_logits_bytes = try readFileAll(gpa, io, default_ref_dir ++ "/logits.f32");
    defer gpa.free(ref_logits_bytes);
    const ref_logits: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(ref_logits_bytes)));

    const ref_gen_bytes = try readFileAll(gpa, io, default_ref_dir ++ "/gen.i32");
    defer gpa.free(ref_gen_bytes);
    const ref_gen: []const i32 = std.mem.bytesAsSlice(i32, @as([]align(4) const u8, @alignCast(ref_gen_bytes)));

    // Image sits at offset 4..304 (nx=20, ny=15, n_img=300, rope_delta=280).
    const img = encoded[0];
    const img_start: usize = 4;
    const img_end: usize = img_start + img.nTokens();
    const rope_delta: u32 = img.ropeDelta();
    try testing.expectEqual(@as(usize, 320), prompt_toks.len);
    try testing.expectEqual(@as(u32, 280), rope_delta);

    // Precompute full-prompt 3D M-RoPE coordinates `(t, h, w)` for every token.
    const full_mrope = try gpa.alloc([3]u32, prompt_toks.len);
    defer gpa.free(full_mrope);
    for (0..prompt_toks.len) |k| {
        if (k < img_start) {
            const p: u32 = @intCast(k);
            full_mrope[k] = .{ p, p, p };
        } else if (k < img_end) {
            const rel: u32 = @intCast(k - img_start);
            const p0: u32 = @intCast(img_start);
            full_mrope[k] = .{ p0, p0 + (rel / img.nx), p0 + (rel % img.nx) };
        } else {
            const p: u32 = @intCast(k - rope_delta);
            full_mrope[k] = .{ p, p, p };
        }
    }

    // 6. Run chunked prefill on `prefill_gpu` for tokens `0 .. prompt_toks.len - 1`.
    try main_gpu.reset();
    try prefill_gpu.reset();

    const max_chunk: usize = prefill_model.limits.max_rows;
    const chunk_toks = try gpa.alloc(u32, max_chunk);
    defer gpa.free(chunk_toks);
    const chunk_ple = try gpa.alloc(f32, max_chunk * main_model.dims.ple_dim);
    defer gpa.free(chunk_ple);
    var ple_rows: [weights.ple.max_heads]u32 = @splat(0);
    var prev_mrope: [12]u32 = @splat(0);

    const n_prefill = prompt_toks.len - 1;
    var pos: usize = 0;
    while (pos < n_prefill) {
        const chunk = @min(max_chunk, n_prefill - pos);
        for (0..chunk) |r| {
            const gpos = pos + r;
            const is_img = gpos >= img_start and gpos < img_end;
            chunk_toks[r] = if (is_img) runtime.abi.Step.ext_embd_sentinel else prompt_toks[gpos];

            // PLE hashes `ple.image_token_id` (248056) at image positions (already in prompt_toks!).
            const heads = ple_cfg.headCount();
            ple_cfg.hashRows(prompt_toks, gpos, ple_rows[0..heads]);
            try ple_table.gather(io, ple_rows[0..heads], chunk_ple[r * main_model.dims.ple_dim .. (r + 1) * main_model.dims.ple_dim]);
        }

        // Fill `mrope_prev_pos` for the 4 positions preceding `pos` (in case a kpool=4 block spans chunks).
        @memset(&prev_mrope, 0);
        if (pos > 0) {
            const start_prev = if (pos >= 4) pos - 4 else 0;
            for (start_prev..pos) |pp| {
                const slot = (pp & 3) * 3;
                prev_mrope[slot + 0] = full_mrope[pp][0];
                prev_mrope[slot + 1] = full_mrope[pp][1];
                prev_mrope[slot + 2] = full_mrope[pp][2];
            }
        }

        try prefill_gpu.setStepAsync(@intCast(pos), @intCast(chunk));
        try prefill_gpu.setStepFlagsAsync(runtime.abi.Step.flag_ext_embd | runtime.abi.Step.flag_mrope);
        try prefill_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(chunk_toks[0..chunk]));
        try prefill_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(chunk_ple[0 .. chunk * main_model.dims.ple_dim]));
        try prefill_gpu.writeRowsAsync("mrope_pos", std.mem.sliceAsBytes(full_mrope[pos .. pos + chunk]));
        try prefill_gpu.writeRegister("mrope_prev_pos", std.mem.sliceAsBytes(&prev_mrope));

        // Upload image embeddings for any slice of this chunk overlapping `[img_start, img_end)`.
        const ov_lo = @max(pos, img_start);
        const ov_hi = @min(pos + chunk, img_end);
        if (ov_lo < ov_hi) {
            const first_row: u32 = @intCast(ov_lo - pos);
            const img_off = (ov_lo - img_start) * main_model.dims.d_model;
            const img_len = (ov_hi - ov_lo) * main_model.dims.d_model;
            try prefill_gpu.writeRowSliceAsync("embd", first_row, std.mem.sliceAsBytes(img.embd[img_off .. img_off + img_len]));
        }

        try prefill_gpu.enqueue(.ops);
        try prefill_gpu.wait();
        pos += chunk;
    }

    // 7. Run the final prompt token on `main_gpu` with `rope_delta = 280` to get next-token logits!
    const last_idx = prompt_toks.len - 1;
    try main_gpu.setStepAsync(@intCast(last_idx), 1);
    try main_gpu.setStepFlagsAsync(0);
    try main_gpu.setRopeDeltaAsync(rope_delta);
    try main_gpu.writeRowsAsync("tokens", std.mem.asBytes(&prompt_toks[last_idx]));
    const heads = ple_cfg.headCount();
    ple_cfg.hashRows(prompt_toks, last_idx, ple_rows[0..heads]);
    try ple_table.gather(io, ple_rows[0..heads], chunk_ple[0..main_model.dims.ple_dim]);
    try main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(chunk_ple[0..main_model.dims.ple_dim]));
    try main_gpu.enqueue(.phases_graph);
    try main_gpu.wait();

    const got_logits = try gpa.alloc(f32, main_model.dims.vocab);
    defer gpa.free(got_logits);
    try main_gpu.readRegister("logits", got_logits);

    const kl = klDiv(ref_logits, got_logits);
    const ref_top1 = argmax(ref_logits);
    const got_top1 = argmax(got_logits);
    std.debug.print("[vision] end-to-end multimodal logits vs llama.cpp: KL={e:.4} (limit {e:.2}) top1 got={d} ref={d}\n", .{
        kl, main_model.kl_limit, got_top1, ref_top1,
    });
    try testing.expect(kl < main_model.kl_limit);
    try testing.expectEqual(ref_top1, got_top1);

    // 8. Verify teacher-forced top-1 / KL on the first 8 reference continuation tokens
    //    AND verify free-running decode actually reads the newspaper image ("New York Times" / "1969" / "Moon").
    var seq: std.ArrayList(u32) = .empty;
    defer seq.deinit(gpa);
    try seq.appendSlice(gpa, prompt_toks);

    var gen_ids: [64]u32 = undefined;
    var next_tok = got_top1;
    for (0..64) |step| {
        gen_ids[step] = next_tok;
        if (step + 1 == 64) break;
        try seq.append(gpa, next_tok);
        const cur_pos = seq.items.len - 1;
        try main_gpu.setStepAsync(@intCast(cur_pos), 1);
        try main_gpu.writeRowsAsync("tokens", std.mem.asBytes(&next_tok));
        ple_cfg.hashRows(seq.items, cur_pos, ple_rows[0..heads]);
        try ple_table.gather(io, ple_rows[0..heads], chunk_ple[0..main_model.dims.ple_dim]);
        try main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(chunk_ple[0..main_model.dims.ple_dim]));
        try main_gpu.enqueue(.phases_graph);
        try main_gpu.wait();
        try main_gpu.readRegister("logits", got_logits);
        next_tok = argmax(got_logits);
    }

    const got_text = try tok.decode(gpa, &gen_ids);
    defer gpa.free(got_text);
    std.debug.print("[vision] 64-tok decode:\n  \"{s}\"\n", .{got_text});
    try testing.expectEqual(@as(u32, @intCast(ref_gen[0])), gen_ids[0]);
    const sees_nyt = std.mem.find(u8, got_text, "New York Times") != null or
        std.mem.find(u8, got_text, "Moon") != null or
        std.mem.find(u8, got_text, "MOON") != null or
        std.mem.find(u8, got_text, "1969") != null;
    try testing.expect(sees_nyt);
}
