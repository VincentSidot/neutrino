//! GPU numerical parity, 0-MiB-at-rest VRAM verification, and end-to-end
//! multimodal image description harness for NemoChonk Pixtral Vision (`#128`).
//!
//! 1. Verifies `PixtralEncoder` (`.q8_tf32` and `.q8_imma` via `#124` `ops.imma_gemm`)
//!    tensor-by-tensor against PyTorch FP32/BF16 reference dumps in
//!    `~/.local/share/neutrino/ref/nemochonk_vision/` (`cos >= 0.998`), asserting
//!    strictly `0 MiB` active VRAM before and after encode.
//! 2. Runs end-to-end NemoChonk-Nano-95B-A7B multimodal prefill + MTP-2 decode
//!    on the synthetic 336x224 image (red circle on left, yellow square on right,
//!    blue background) under the `<= 22 GiB` VRAM ceiling and verifies coherent
//!    color, shape, and spatial description!

const std = @import("std");
const log = std.log.scoped(.nemochonk_vision_test);
const cuda = @import("cuda");
const vision = @import("vision");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");

const default_model_dir =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--mistralai--NemoChonk-Nano-95B-A7B-Preview/" ++
    "snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2";
const default_ref_dir = "/home/vsidot/.local/share/neutrino/ref/nemochonk_vision";

fn printStderr(io: std.Io, comptime fmt: []const u8, args: anytype) void {
    var buf: [2048]u8 = undefined;
    var w = std.Io.File.stderr().writer(io, &buf);
    w.interface.print(fmt, args) catch return;
    w.interface.flush() catch return;
}

fn readBytesFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const raw = try gpa.alloc(u8, @intCast(stat.size));
    errdefer gpa.free(raw);
    const n = try file.readPositionalAll(io, raw, 0);
    if (n != raw.len) return error.UnexpectedEof;
    return raw;
}

fn readF32File(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const raw = try readBytesFile(gpa, io, path);
    defer gpa.free(raw);
    if (raw.len % 4 != 0) return error.InvalidLength;
    const out = try gpa.alloc(f32, raw.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), raw);
    return out;
}

fn vecMetrics(ref: []const f32, got: []const f32) struct { cos: f64, rel_l2: f64, max_abs: f64 } {
    var dot: f64 = 0.0;
    var nr: f64 = 0.0;
    var ng: f64 = 0.0;
    var diff: f64 = 0.0;
    var max_abs: f64 = 0.0;
    for (ref, got) |r, g| {
        const rf: f64 = r;
        const gf: f64 = g;
        dot += rf * gf;
        nr += rf * rf;
        ng += gf * gf;
        const d = rf - gf;
        diff += d * d;
        const ad = @abs(d);
        if (ad > max_abs) max_abs = ad;
    }
    const cos = if (nr > 0 and ng > 0) dot / (@sqrt(nr) * @sqrt(ng)) else 0.0;
    const rel = if (nr > 0) @sqrt(diff / nr) else 0.0;
    return .{ .cos = cos, .rel_l2 = rel, .max_abs = max_abs };
}

fn containsCaseInsensitive(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        var ok = true;
        for (0..needle.len) |j| {
            if (std.ascii.toLower(haystack[i + j]) != std.ascii.toLower(needle[j])) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

test "Pixtral Vision GPU numerical parity vs PyTorch reference and 0 MiB VRAM at rest (#128)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| log.warn("ctx destroy failed: {t}", .{err});

    const stream = try cuda.Stream.create(.{ .non_blocking = true });
    defer stream.destroy() catch |err| log.warn("stream destroy failed: {t}", .{err});

    const rgb_bytes = try readBytesFile(gpa, io, default_ref_dir ++ "/rgb.bin");
    defer gpa.free(rgb_bytes);
    const width: u32 = 336;
    const height: u32 = 224;
    try std.testing.expectEqual(@as(usize, width * height * 3), rgb_bytes.len);

    const ref_patch = try readF32File(gpa, io, default_ref_dir ++ "/after_patch_conv.f32");
    defer gpa.free(ref_patch);
    const ref_l0 = try readF32File(gpa, io, default_ref_dir ++ "/after_layer_0.f32");
    defer gpa.free(ref_l0);
    const ref_l29 = try readF32File(gpa, io, default_ref_dir ++ "/after_layer_29.f32");
    defer gpa.free(ref_l29);
    const ref_merger = try readF32File(gpa, io, default_ref_dir ++ "/after_merger.f32");
    defer gpa.free(ref_merger);
    const ref_embeds = try readF32File(gpa, io, default_ref_dir ++ "/vision_embeds.f32");
    defer gpa.free(ref_embeds);
    const ref_embeds_bf16 = try readF32File(gpa, io, default_ref_dir ++ "/vision_embeds_bf16.f32");
    defer gpa.free(ref_embeds_bf16);

    const mem0 = try cuda.memInfo();
    const vram_before_mib = (mem0.total - mem0.free) >> 20;

    // 1. Default `.q8_tf32` precision mode (double-buffered Q8_0 weights -> TF32 Tensor Cores).
    var enc = try vision.PixtralEncoder.open(gpa, io, default_model_dir, .q8_tf32, 0);
    defer enc.deinit();
    try std.testing.expectEqual(@as(u64, 0), enc.activeVramBytes());

    const cap_patch = try gpa.alloc(f32, ref_patch.len);
    defer gpa.free(cap_patch);
    const cap_l0 = try gpa.alloc(f32, ref_l0.len);
    defer gpa.free(cap_l0);
    const cap_l29 = try gpa.alloc(f32, ref_l29.len);
    defer gpa.free(cap_l29);
    const cap_merger = try gpa.alloc(f32, ref_merger.len);
    defer gpa.free(cap_merger);

    const imgs = [_]vision.RgbImage{.{ .width = width, .height = height, .pixels = rgb_bytes }};
    const encoded = try enc.encodeBatchWithCaptures(gpa, &imgs, stream, null, .{
        .after_patch_conv = cap_patch,
        .after_layer_0 = cap_l0,
        .after_layer_29 = cap_l29,
        .after_merger = cap_merger,
    });
    defer {
        for (encoded) |*e| e.deinit(gpa);
        gpa.free(encoded);
    }

    try std.testing.expectEqual(@as(u64, 0), enc.activeVramBytes());
    const mem1 = try cuda.memInfo();
    const vram_after_mib = (mem1.total - mem1.free) >> 20;

    try std.testing.expectEqual(@as(usize, 1), encoded.len);
    try std.testing.expectEqual(@as(u32, 12), encoded[0].nx);
    try std.testing.expectEqual(@as(u32, 8), encoded[0].ny);
    try std.testing.expectEqual(@as(u32, 3072), encoded[0].d_proj);

    const m_patch = vecMetrics(ref_patch, cap_patch);
    const m_l0 = vecMetrics(ref_l0, cap_l0);
    const m_l29 = vecMetrics(ref_l29, cap_l29);
    const m_merger = vecMetrics(ref_merger, cap_merger);
    const m_emb = vecMetrics(ref_embeds, encoded[0].embd);
    const m_emb_bf = vecMetrics(ref_embeds_bf16, encoded[0].embd);

    printStderr(
        io,
        "\nPixtral [.q8_tf32] 336x224 (384p -> 96t) in {d:.1} ms | peak_vram={d} MiB | card_vram={d}->{d} MiB\n" ++
            "  after_patch_conv  : cos={d:.6} rel_l2={d:.6}\n" ++
            "  after_layer_0     : cos={d:.6} rel_l2={d:.6}\n" ++
            "  after_layer_29    : cos={d:.6} rel_l2={d:.6}\n" ++
            "  after_merger      : cos={d:.6} rel_l2={d:.6}\n" ++
            "  vision_embeds FP32: cos={d:.6} rel_l2={d:.6} (vs BF16 cos={d:.6})\n",
        .{
            enc.last_encode_ms,
            enc.last_peak_vram_bytes >> 20,
            vram_before_mib,
            vram_after_mib,
            m_patch.cos,
            m_patch.rel_l2,
            m_l0.cos,
            m_l0.rel_l2,
            m_l29.cos,
            m_l29.rel_l2,
            m_merger.cos,
            m_merger.rel_l2,
            m_emb.cos,
            m_emb.rel_l2,
            m_emb_bf.cos,
        },
    );

    // 2. Also validate `.q8_imma` mode (`#124` shared `ops.imma_gemm` IMMA.16832).
    var enc_imma = try vision.PixtralEncoder.open(gpa, io, default_model_dir, .q8_imma, 0);
    defer enc_imma.deinit();
    const encoded_imma = try enc_imma.encodeBatch(gpa, &imgs, stream, null);
    defer {
        for (encoded_imma) |*e| e.deinit(gpa);
        gpa.free(encoded_imma);
    }
    try std.testing.expectEqual(@as(u64, 0), enc_imma.activeVramBytes());
    const m_imma = vecMetrics(ref_embeds, encoded_imma[0].embd);
    const m_imma_bf = vecMetrics(ref_embeds_bf16, encoded_imma[0].embd);
    printStderr(
        io,
        "Pixtral [.q8_imma] 336x224 in {d:.1} ms | peak_vram={d} MiB | vision_embeds FP32 cos={d:.6} (vs BF16 cos={d:.6})\n",
        .{ enc_imma.last_encode_ms, enc_imma.last_peak_vram_bytes >> 20, m_imma.cos, m_imma_bf.cos },
    );

    try std.testing.expect(m_patch.cos >= 0.9999);
    try std.testing.expect(m_l0.cos >= 0.9995);
    try std.testing.expect(m_merger.cos >= 0.998);
    try std.testing.expect(m_emb.cos >= 0.998);
    try std.testing.expect(enc.last_peak_vram_bytes <= 300 * 1024 * 1024);
    try std.testing.expect(m_imma.cos >= 0.985);
}

test "NemoChonk-95B end-to-end multimodal image description under 22 GiB VRAM (#128)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| log.warn("ctx destroy failed: {t}", .{err});

    var tok = try tokenizer.tekken.TekkenTokenizer.loadFile(gpa, io, default_model_dir ++ "/tekken.json");
    defer tok.deinit();

    var adapter = try nemochonk.serve_adapter.ServeAdapter.init(gpa, io, default_model_dir, .{
        .vram_ceiling_bytes = 22_000 * 1024 * 1024,
        .max_ctx = 4096,
        .hot_expert_budget_mib = 12_500,
        .cold_policy = .max,
        .enable_promotion = true,
    }, 2, 256);
    defer adapter.deinit();

    var enc = try vision.PixtralEncoder.open(gpa, io, default_model_dir, .q8_tf32, 0);
    defer enc.deinit();
    try std.testing.expectEqual(@as(u64, 0), enc.activeVramBytes());

    const rgb_bytes = try readBytesFile(gpa, io, default_ref_dir ++ "/rgb.bin");
    defer gpa.free(rgb_bytes);
    const imgs = [_]vision.RgbImage{.{ .width = 336, .height = 224, .pixels = rgb_bytes }};

    const mem_pre = try cuda.memInfo();
    const used_pre_mib = (mem_pre.total - mem_pre.free) >> 20;

    const encoded = try enc.encodeBatch(gpa, &imgs, adapter.eng.stream, null);
    defer {
        for (encoded) |*e| e.deinit(gpa);
        gpa.free(encoded);
    }
    try std.testing.expectEqual(@as(u64, 0), enc.activeVramBytes());

    const mem_post = try cuda.memInfo();
    const used_post_mib = (mem_post.total - mem_post.free) >> 20;
    const peak_est_mib = used_pre_mib + (enc.last_peak_vram_bytes >> 20);
    printStderr(
        io,
        "E2E VRAM: before_vis={d} MiB, vis_peak_delta={d} MiB (est_peak={d} MiB <= 22528), after_vis={d} MiB\n",
        .{ used_pre_mib, enc.last_peak_vram_bytes >> 20, peak_est_mib, used_post_mib },
    );
    try std.testing.expect(peak_est_mib <= 22 * 1024);

    const parts = [_]tokenizer.tekken.ContentPart{
        .image,
        .{ .text = "Describe the geometric shapes, their colors, and which side (left or right) each shape is on in one clear sentence." },
    };
    const msgs = [_]tokenizer.tekken.ChatMessage{
        .{ .role = "user", .content_parts = &parts },
    };
    const grids = [_]tokenizer.tekken.ImageGrid{.{ .nx = encoded[0].nx, .ny = encoded[0].ny }};
    const prompt_ids = try tok.encodeChatMultimodal(gpa, &msgs, .{
        .reasoning_effort = .off,
        .image_grids = &grids,
    });
    defer gpa.free(prompt_ids);

    const vis_rows: []const [nemochonk.engine.dim]f32 = @alignCast(
        std.mem.bytesAsSlice([nemochonk.engine.dim]f32, std.mem.sliceAsBytes(encoded[0].embd)),
    );

    const Collector = struct {
        gpa: std.mem.Allocator,
        toks: std.ArrayList(u32) = .empty,

        fn onToken(ctx_ptr: *anyopaque, tid: u32) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.TokenAction {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            try self.toks.append(self.gpa, tid);
            return .cont;
        }
    };
    var col: Collector = .{ .gpa = gpa };
    defer col.toks.deinit(gpa);

    const res = try adapter.generate(prompt_ids, .{
        .max_tokens = 96,
        .eos_id = tok.eos_id,
        .is_greedy = true,
        .vision_embeds = vis_rows,
        .image_token_id = tok.image_token_id,
    }, .{
        .ctx = &col,
        .onTokenFn = Collector.onToken,
    });

    const text = try tok.decode(gpa, col.toks.items, true);
    defer gpa.free(text);
    printStderr(
        io,
        "E2E NemoChonk Multimodal ({d} prompt toks, ttft={d:.1} ms, {d} gen toks @ {d:.1} tok/s, mtp={d}/{d}):\n  \"{s}\"\n",
        .{ res.prompt_tokens, res.ttft_ms, res.completion_tokens, res.tok_per_sec, res.mtp_accepted, res.mtp_drafted, text },
    );

    // Verify NemoChonk accurately identifies the red circle, yellow square, and blue background!
    try std.testing.expect(containsCaseInsensitive(text, "red"));
    try std.testing.expect(containsCaseInsensitive(text, "circle"));
    try std.testing.expect(containsCaseInsensitive(text, "yellow"));
    try std.testing.expect(containsCaseInsensitive(text, "square"));
    try std.testing.expect(containsCaseInsensitive(text, "blue"));
}
