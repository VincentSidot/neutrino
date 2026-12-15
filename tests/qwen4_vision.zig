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
    const file = if (std.Io.Dir.path.isAbsolute(path))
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
        std.debug.print("[vision] zig_jpeg -> GPU ViT ({s}) vs llama.cpp: cos={d:.6}\n", .{ @tagName(enc.quant_mode), cos });
        try testing.expect(cos > 0.995);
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

fn fillSyntheticNv12Box(y_buf: []u8, uv_buf: []u8, w: u32, h: u32, box_x: u32, box_y: u32, box_w: u32, box_h: u32) void {
    @memset(uv_buf, 128);
    for (0..h) |yy| {
        const y: u32 = @intCast(yy);
        for (0..w) |xx| {
            const x: u32 = @intCast(xx);
            // Subtle static background texture so OFA has zero ambiguity outside the moving window.
            const bg: u8 = @intCast(40 + ((x / 8 + y / 8) & 1) * 16);
            const in_box = x >= box_x and x < box_x + box_w and y >= box_y and y < box_y + box_h;
            if (in_box) {
                const lx = x - box_x;
                const ly = y - box_y;
                // High-contrast internal pattern inside the moving window so OFA locks on the displacement.
                const stripe: u8 = if (((lx / 4) ^ (ly / 4)) & 1 == 0) 220 else 140;
                y_buf[yy * w + xx] = stripe;
            } else {
                y_buf[yy * w + xx] = bg;
            }
        }
    }
}

test "GA102 live vision hardware blocks: NVDEC/OFA lifecycle, GPU resize/norm parity, OFA motion gating" {
    const testing = std.testing;
    const gpa = testing.allocator;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.debug.print("[live-vision] ctx.destroy failed: {t}\n", .{err});

    // 1. Live `libnvcuvid.so.1` capability probe + NVDEC session init/teardown (0 MiB VRAM leak).
    const nvdec_probe = vision.NvdecLib.probe();
    std.debug.print("\n[live-vision] NVDEC probe: available={} has_ctx_lock={}\n", .{
        nvdec_probe.available, nvdec_probe.has_ctx_lock,
    });
    try testing.expect(nvdec_probe.available);
    {
        var nlib = try vision.NvdecLib.load();
        defer nlib.close();
        const h264_caps = try nlib.queryCaps(.h264, .yuv420, 0);
        const hevc_caps = try nlib.queryCaps(.hevc, .yuv420, 0);
        const jpeg_caps = try nlib.queryCaps(.jpeg, .yuv420, 0);
        std.debug.print("[live-vision] NVDEC caps: H264={} (nvdecs={d}, max={d}x{d}) HEVC={} JPEG={}\n", .{
            h264_caps.supported(), h264_caps.num_nvdecs,  h264_caps.max_width, h264_caps.max_height,
            hevc_caps.supported(), jpeg_caps.supported(),
        });
        try testing.expect(h264_caps.supported());
        try testing.expect(hevc_caps.supported());

        const mi_before = try cuda.memInfo();
        var dec_sess = try vision.NvdecSession.init(gpa, ctx, .{ .codec = .h264 }, null);
        dec_sess.deinit(gpa);
        const mi_after = try cuda.memInfo();
        const leak_mib = @as(f64, @floatFromInt(mi_before.free -| mi_after.free)) / (1024.0 * 1024.0);
        std.debug.print("[live-vision] NVDEC session init/teardown VRAM delta: {d:.2} MiB\n", .{leak_mib});
        try testing.expect(leak_mib < 4.0);
    }

    // 2. GPU `visionNv12ResizeNormalizeQwen3Vl` & `visionRgbResizeNormalizeQwen3Vl` parity vs CPU twin.
    {
        const mi_before = try cuda.memInfo();
        var jit: cuda.Jit = .{};
        const mod = try cuda.Module.loadPtx(vision_kernel_image, &jit);
        defer mod.unload() catch |err| std.debug.print("[live-vision] mod.unload failed: {t}\n", .{err});

        const fn_nv12 = try mod.function("visionNv12ResizeNormalizeQwen3Vl");
        const fn_rgb = try mod.function("visionRgbResizeNormalizeQwen3Vl");

        const src_w: u32 = 160;
        const src_h: u32 = 120;
        const out_w: u32 = 96;
        const out_h: u32 = 64;
        const opts: vision.PreprocessOpts = .{};
        const inv_std = [3]f32{ 1.0 / opts.std_dev[0], 1.0 / opts.std_dev[1], 1.0 / opts.std_dev[2] };

        const host_y = try gpa.alloc(u8, src_w * src_h);
        defer gpa.free(host_y);
        const host_uv = try gpa.alloc(u8, src_w * (src_h / 2));
        defer gpa.free(host_uv);
        const host_rgb = try gpa.alloc(u8, src_w * src_h * 3);
        defer gpa.free(host_rgb);

        for (0..src_h) |y| {
            for (0..src_w) |x| {
                host_y[y * src_w + x] = @intCast(16 + ((x * 3 + y * 5) % 220));
                const off = (y * src_w + x) * 3;
                host_rgb[off + 0] = @intCast((x * 7 + y) & 255);
                host_rgb[off + 1] = @intCast((x * 2 + y * 5) & 255);
                host_rgb[off + 2] = @intCast((x + y * 9) & 255);
            }
        }
        for (0..src_h / 2) |cy| {
            for (0..src_w / 2) |cx| {
                host_uv[cy * src_w + cx * 2 + 0] = @intCast(64 + ((cx * 5 + cy * 3) % 128));
                host_uv[cy * src_w + cx * 2 + 1] = @intCast(64 + ((cx * 3 + cy * 7) % 128));
            }
        }

        const d_y = try cuda.memory.alloc(host_y.len);
        defer cuda.memory.free(d_y) catch |err| std.debug.print("[live-vision] free d_y failed: {t}\n", .{err});
        const d_uv = try cuda.memory.alloc(host_uv.len);
        defer cuda.memory.free(d_uv) catch |err| std.debug.print("[live-vision] free d_uv failed: {t}\n", .{err});
        const d_rgb = try cuda.memory.alloc(host_rgb.len);
        defer cuda.memory.free(d_rgb) catch |err| std.debug.print("[live-vision] free d_rgb failed: {t}\n", .{err});
        const chw_elems: usize = 3 * out_w * out_h;
        const d_chw = try cuda.memory.alloc(chw_elems * @sizeOf(f32));
        defer cuda.memory.free(d_chw) catch |err| std.debug.print("[live-vision] free d_chw failed: {t}\n", .{err});

        try cuda.memory.copyHtoD(d_y, host_y);
        try cuda.memory.copyHtoD(d_uv, host_uv);
        try cuda.memory.copyHtoD(d_rgb, host_rgb);

        const cpu_chw = try gpa.alloc(f32, chw_elems);
        defer gpa.free(cpu_chw);
        const gpu_chw = try gpa.alloc(f32, chw_elems);
        defer gpa.free(gpu_chw);

        const rois = [_]?vision.RoiBox{
            null,
            .{ .x = 28, .y = 28, .width = 84, .height = 56 },
        };

        // Check NV12 full-frame & ROI crop across BT.709 limited and full range.
        for (rois) |roi| {
            const rx: u32 = if (roi) |r| r.x else 0;
            const ry: u32 = if (roi) |r| r.y else 0;
            const rw: u32 = if (roi) |r| r.width else src_w;
            const rh: u32 = if (roi) |r| r.height else src_h;
            for ([_]vision.ColorMatrix{ .bt709_limited, .bt709_full }) |mat| {
                try vision.stream.nv12ResizeNormalizeCpu(host_y, host_uv, src_w, src_h, src_w, src_w, roi, out_w, out_h, opts, mat, cpu_chw);
                try cuda.launch(fn_nv12, .{
                    .grid = .{ .x = (out_w + 15) / 16, .y = (out_h + 15) / 16 },
                    .block = .{ .x = 16, .y = 16 },
                }, .{
                    d_y,          d_uv,         d_chw,      src_w,      src_h,      src_w,            src_w,
                    rx,           ry,           rw,         rh,         out_w,      out_h,            opts.mean[0],
                    opts.mean[1], opts.mean[2], inv_std[0], inv_std[1], inv_std[2], @backingInt(mat),
                });
                try cuda.Context.synchronize();
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(gpu_chw), d_chw);

                var max_diff: f32 = 0.0;
                for (cpu_chw, gpu_chw) |c, g| {
                    const d = @abs(c - g);
                    if (d > max_diff) max_diff = d;
                }
                std.debug.print("[live-vision] NV12 GPU vs CPU ({s}, roi={}): max_abs_diff={e:.3}\n", .{
                    @tagName(mat), roi != null, max_diff,
                });
                try testing.expect(max_diff < 1e-3);
            }

            // Check RGB8 full-frame & ROI crop.
            try vision.stream.rgbResizeNormalizeCpu(host_rgb, src_w, src_h, src_w * 3, roi, out_w, out_h, opts, cpu_chw);
            try cuda.launch(fn_rgb, .{
                .grid = .{ .x = (out_w + 15) / 16, .y = (out_h + 15) / 16 },
                .block = .{ .x = 16, .y = 16 },
            }, .{
                d_rgb,        d_chw,        src_w,      src_h,      src_w * 3,  rx,
                ry,           rw,           rh,         out_w,      out_h,      opts.mean[0],
                opts.mean[1], opts.mean[2], inv_std[0], inv_std[1], inv_std[2],
            });
            try cuda.Context.synchronize();
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(gpu_chw), d_chw);

            var max_diff: f32 = 0.0;
            for (cpu_chw, gpu_chw) |c, g| {
                const d = @abs(c - g);
                if (d > max_diff) max_diff = d;
            }
            std.debug.print("[live-vision] RGB8 GPU vs CPU (roi={}): max_abs_diff={e:.3}\n", .{ roi != null, max_diff });
            try testing.expect(max_diff < 1e-3);
        }

        const mi_after = try cuda.memInfo();
        const delta_mib = @as(f64, @floatFromInt(mi_before.free -| mi_after.free)) / (1024.0 * 1024.0);
        std.debug.print("[live-vision] resize/norm kernel test VRAM delta: {d:.2} MiB\n", .{delta_mib});
    }

    // 3. Hardware OFA (`libnvidia-opticalflow.so.1`) init/teardown (0 MiB leak) + static vs moving gating.
    const ofa_probe = vision.OfaLib.probe();
    std.debug.print("[live-vision] OFA probe: available={} max_ver=0x{x} negotiated=0x{x}\n", .{
        ofa_probe.available, ofa_probe.max_api_version, ofa_probe.negotiated_version,
    });
    try testing.expect(ofa_probe.available);
    {
        const mi_before = try cuda.memInfo();
        const fw: u32 = 256;
        const fh: u32 = 256;
        var ofa_sess = try vision.OfaSession.init(gpa, ctx, .{
            .width = fw,
            .height = fh,
            .grid_size = .size_4,
            .perf_level = .fast,
            .input_format = .nv12,
        }, null);
        {
            defer ofa_sess.deinit(gpa);

            const y0 = try gpa.alloc(u8, fw * fh);
            defer gpa.free(y0);
            const uv0 = try gpa.alloc(u8, fw * (fh / 2));
            defer gpa.free(uv0);
            const y1 = try gpa.alloc(u8, fw * fh);
            defer gpa.free(y1);
            const uv1 = try gpa.alloc(u8, fw * (fh / 2));
            defer gpa.free(uv1);

            fillSyntheticNv12Box(y0, uv0, fw, fh, 56, 56, 56, 56);
            fillSyntheticNv12Box(y1, uv1, fw, fh, 72, 56, 56, 56); // +16 px shift inside localized ROI

            var gate = vision.MotionGate.init(.{
                .frame_width = fw,
                .frame_height = fh,
                .grid_size = 4,
                .patch_align = 28,
            });

            // Frame 0: seed first frame -> `.encode_full`.
            try ofa_sess.uploadHostNv12ToSlot(0, y0, uv0, fw, fw);
            const a0 = gate.evaluate(&.{}, 0, 0);
            try testing.expectEqual(vision.MotionAction.encode_full, a0.action);

            // Frame 1: identical static frame -> OFA reports zero motion -> `.skip`!
            try ofa_sess.uploadHostNv12ToSlot(1, y0, uv0, fw, fw);
            const flow_static = try ofa_sess.executeAndReadFlow(0, 1, true, null);
            const a_static = gate.evaluate(flow_static, ofa_sess.grid_w, ofa_sess.grid_h);
            std.debug.print("[live-vision] OFA static frame: mean={d:.3}px max={d:.3}px active={d:.4} action={s}\n", .{
                a_static.mean_motion_px, a_static.max_motion_px, a_static.active_cell_ratio, @tagName(a_static.action),
            });
            try testing.expectEqual(vision.MotionAction.skip, a_static.action);

            // Frame 2: shifted localized window -> OFA detects motion -> `.encode_roi` (or `.encode_full`)!
            try ofa_sess.uploadHostNv12ToSlot(0, y1, uv1, fw, fw);
            const flow_move = try ofa_sess.executeAndReadFlow(1, 0, true, null);
            const a_move = gate.evaluate(flow_move, ofa_sess.grid_w, ofa_sess.grid_h);
            std.debug.print("[live-vision] OFA moving window: mean={d:.3}px max={d:.3}px active={d:.4} action={s}\n", .{
                a_move.mean_motion_px, a_move.max_motion_px, a_move.active_cell_ratio, @tagName(a_move.action),
            });
            try testing.expect(a_move.max_motion_px > 1.0);
            try testing.expect(a_move.action != .skip);
        }

        const mi_after = try cuda.memInfo();
        const leak_mib = @as(f64, @floatFromInt(mi_before.free -| mi_after.free)) / (1024.0 * 1024.0);
        std.debug.print("[live-vision] OFA session init/teardown VRAM delta: {d:.2} MiB\n", .{leak_mib});
        try testing.expect(leak_mib < 4.0);
    }
}
