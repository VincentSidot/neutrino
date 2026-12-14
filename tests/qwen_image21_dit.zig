//! GPU parity & speed validation for `src/image_gen/qwen_image21.zig` (`#83` Lot 3):
//! - Ephemeral `0 MiB` VRAM at rest (`open()` + after `session.deinit()`).
//! - Full 32-layer T2I forward (`16x16` latent, 16 txt tokens) vs ComfyUI golden (`uncached` + `Prefix KV Cache`).
//! - Full 32-layer Edit forward (`16x16` target + `8x8` ref at `slot=4`) vs ComfyUI golden (`Prefix KV Cache`).
//! - Full 6-step `1024x1024` (`64x64` latent = 4096 tok) Turbo benchmark with Prefix KV Cache.

const std = @import("std");
const cuda = @import("cuda");
const image_gen = @import("image_gen");

const kernel_image: [:0]const u8 = @embedFile("image_gen_kernel_image");
const dit_path = "/home/vsidot/probe/ComfyUI/models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors";
const ref_dir = "zig-out/ref_image21/dit";

fn readF32File(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const len: usize = @intCast(try file.length(io));
    const bytes = try gpa.alloc(u8, len);
    defer gpa.free(bytes);
    _ = try file.readPositionalAll(io, bytes, 0);
    const out = try gpa.alloc(f32, len / 4);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

fn cosine(a: []const f32, b: []const f32) struct { cos: f64, mae: f64, max_err: f64 } {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var sum_abs: f64 = 0;
    var max_err: f64 = 0;
    for (a, b) |x, y| {
        const fx: f64 = x;
        const fy: f64 = y;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
        const d = @abs(fx - fy);
        sum_abs += d;
        if (d > max_err) max_err = d;
    }
    return .{
        .cos = dot / (@sqrt(na) * @sqrt(nb)),
        .mae = sum_abs / @as(f64, @floatFromInt(a.len)),
        .max_err = max_err,
    };
}

fn usedVramMiB() !f64 {
    const mi = try cuda.memInfo();
    return @as(f64, @floatFromInt(mi.total - mi.free)) / (1024.0 * 1024.0);
}

test "Lot 3: Qwen-Image-2.1 32L DiT T2I + Edit + Prefix KV Cache match ComfyUI and benchmark 1024x1024" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.debug.print("ctx.destroy failed: {t}\n", .{err});

    var fns = try image_gen.KernelFns.load(kernel_image);
    defer fns.unload();

    const vram_base = try usedVramMiB();

    var dit = try image_gen.QwenImage21Dit.open(gpa, io, dit_path);
    defer dit.deinit(gpa);

    const vram_open = try usedVramMiB();
    std.debug.print(
        "\n[image_gen] DiT open: weight_slab={d:.1} MiB, open_VRAM_delta={d:.2} MiB\n",
        .{ @as(f64, @floatFromInt(dit.layout.total_bytes)) / (1024.0 * 1024.0), vram_open - vram_base },
    );
    try testing.expect(@abs(vram_open - vram_base) < 1.0);

    {
        const t_load0 = std.Io.Timestamp.now(io, .awake);
        var sess = try dit.loadSession(io, &fns);
        defer sess.deinit();
        const t_load1 = std.Io.Timestamp.now(io, .awake);
        const load_ms = @as(f64, @floatFromInt(t_load0.durationTo(t_load1).nanoseconds)) / 1e6;
        const vram_loaded = try usedVramMiB();
        std.debug.print(
            "[image_gen] DiT loadSession: {d:.1} ms ({d:.2} GB/s), VRAM_delta={d:.1} MiB\n",
            .{ load_ms, (@as(f64, @floatFromInt(dit.layout.total_bytes)) / 1e9) / (load_ms / 1e3), vram_loaded - vram_base },
        );

        const x_in = try readF32File(gpa, io, ref_dir ++ "/x_in.f32");
        defer gpa.free(x_in);
        const ctx_in = try readF32File(gpa, io, ref_dir ++ "/ctx_in.f32");
        defer gpa.free(ctx_in);
        const t2i_ref = try readF32File(gpa, io, ref_dir ++ "/t2i_out.f32");
        defer gpa.free(t2i_ref);
        const ref0_in = try readF32File(gpa, io, ref_dir ++ "/ref_in.f32");
        defer gpa.free(ref0_in);
        const edit_ref = try readF32File(gpa, io, ref_dir ++ "/edit_out.f32");
        defer gpa.free(edit_ref);

        // 0. Stage-by-stage golden parity (mod_t, mod_0, txt_proj, img_proj, blk0_out)
        {
            const mod_t_ref = try readF32File(gpa, io, ref_dir ++ "/mod_t.f32");
            defer gpa.free(mod_t_ref);
            const mod_0_ref = try readF32File(gpa, io, ref_dir ++ "/mod_0.f32");
            defer gpa.free(mod_0_ref);
            const txt_ref = try readF32File(gpa, io, ref_dir ++ "/txt_proj.f32");
            defer gpa.free(txt_ref);
            const img_ref = try readF32File(gpa, io, ref_dir ++ "/img_proj.f32");
            defer gpa.free(img_ref);
            const blk0_ref = try readF32File(gpa, io, ref_dir ++ "/blk0_out.f32");
            defer gpa.free(blk0_ref);

            const got_mt = try gpa.alloc(f32, 4 * 4096);
            defer gpa.free(got_mt);
            const got_m0 = try gpa.alloc(f32, 4 * 4096);
            defer gpa.free(got_m0);
            const got_ix = try gpa.alloc(f32, 272 * 4096);
            defer gpa.free(got_ix);
            const got_b0 = try sess.debugForwardLayers(gpa, x_in, 16, 16, 0.75, ctx_in, 16, 1, got_mt, got_m0, got_ix, null);
            defer gpa.free(got_b0);

            std.debug.print(
                "[image_gen] Stage parity: mod_t={d:.6} mod_0={d:.6} txt_in={d:.6} img_in={d:.6} blk0_txt={d:.6} blk0_img={d:.6}\n",
                .{
                    cosine(got_mt, mod_t_ref).cos,
                    cosine(got_m0, mod_0_ref).cos,
                    cosine(got_ix[0 .. 16 * 4096], txt_ref).cos,
                    cosine(got_ix[16 * 4096 ..], img_ref).cos,
                    cosine(got_b0[0 .. 16 * 4096], blk0_ref[0 .. 16 * 4096]).cos,
                    cosine(got_b0[16 * 4096 ..], blk0_ref[16 * 4096 ..]).cos,
                },
            );
        }

        // 1. T2I uncached vs ComfyUI
        const t2i_unc = try sess.forwardOneStep(gpa, x_in, 16, 16, 0.75, ctx_in, 16, &.{}, &.{}, false, null);
        defer gpa.free(t2i_unc);
        const m_unc = cosine(t2i_unc, t2i_ref);
        std.debug.print(
            "[image_gen] DiT 32L T2I (uncached) vs ComfyUI:     cos={d:.6} mae={e:.3} max_err={e:.3}\n",
            .{ m_unc.cos, m_unc.mae, m_unc.max_err },
        );

        // 2. T2I with Prefix KV Cache vs ComfyUI & vs uncached
        const t2i_cac = try sess.forwardOneStep(gpa, x_in, 16, 16, 0.75, ctx_in, 16, &.{}, &.{}, true, null);
        defer gpa.free(t2i_cac);
        const m_cac = cosine(t2i_cac, t2i_ref);
        const m_cu = cosine(t2i_cac, t2i_unc);
        std.debug.print(
            "[image_gen] DiT 32L T2I (PrefixCache) vs ComfyUI:  cos={d:.6} mae={e:.3} (vs uncached cos={d:.6})\n",
            .{ m_cac.cos, m_cac.mae, m_cu.cos },
        );

        // 3. Multi-ref Edit (1 ref 8x8 at slot 4) with Prefix KV Cache vs ComfyUI
        const refs = [_]image_gen.qwen_image21.RefLatent{.{ .data = ref0_in, .h_lat = 8, .w_lat = 8 }};
        const slots = [_]u32{4};
        const edit_got = try sess.forwardOneStep(gpa, x_in, 16, 16, 0.75, ctx_in, 16, &refs, &slots, true, null);
        defer gpa.free(edit_got);
        const m_ed = cosine(edit_got, edit_ref);
        std.debug.print(
            "[image_gen] DiT 32L Edit (1 ref, PrefixCache):     cos={d:.6} mae={e:.3} max_err={e:.3}\n",
            .{ m_ed.cos, m_ed.mae, m_ed.max_err },
        );
        try testing.expect(m_unc.cos > 0.995);
        try testing.expect(m_cac.cos > 0.995);
        try testing.expect(m_cu.cos > 0.999);
        try testing.expect(m_ed.cos > 0.995);

        // 4. Speed benchmark: 6-step 1024x1024 Turbo (64x64 = 4096 img tokens, 64 txt tokens) with Prefix KV Cache!
        const x_1k = try gpa.alloc(f32, 64 * 64 * 64);
        defer gpa.free(x_1k);
        @memset(x_1k, 0.25);
        const ctx_64 = try gpa.alloc(f32, 64 * 4096);
        defer gpa.free(ctx_64);
        @memset(ctx_64, 0.1);

        const t0 = std.Io.Timestamp.now(io, .awake);
        const lat_1k = try sess.sample(gpa, x_1k, 64, 64, ctx_64, 64, &.{}, &.{}, .{ .steps = 6, .shift = 0.69, .use_prefix_cache = true }, null);
        defer gpa.free(lat_1k);
        const t1 = std.Io.Timestamp.now(io, .awake);
        const sample_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
        std.debug.print(
            "[image_gen] DiT 1024x1024 6-step Turbo (PrefixCache): {d:.1} ms total ({d:.1} ms/step)\n",
            .{ sample_ms, sample_ms / 6.0 },
        );
    }

    const vram_end = try usedVramMiB();
    std.debug.print("[image_gen] DiT after session.deinit(): VRAM_delta={d:.2} MiB\n", .{vram_end - vram_base});
    try testing.expect(vram_end - vram_base < 4.0);
}
