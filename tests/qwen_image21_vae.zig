//! GPU parity & speed validation for `src/image_gen/vae.zig` (`#83` Lot 2):
//! - Ephemeral `0 MiB` VRAM at rest (`open()` + after `decode()` / `encode()`).
//! - `decode([16, 16, 64] -> [256, 256, 4] RGBA)` vs ComfyUI `WanVAE` golden dump.
//! - `encode([256, 256, 4] RGBA -> [16, 16, 64])` vs ComfyUI `WanVAE` golden dump.
//! - Warm `1024x1024` (`64x64` latent) RGBA decode & encode throughput benchmark.

const std = @import("std");
const cuda = @import("cuda");
const image_gen = @import("image_gen");

const kernel_image: [:0]const u8 = @embedFile("image_gen_kernel_image");
const vae_path = "/home/vsidot/probe/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors";
const ref_dir = "zig-out/ref_image21/vae";

fn readFileAll(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const len: usize = @intCast(try file.length(io));
    const buf = try gpa.alloc(u8, len);
    errdefer gpa.free(buf);
    _ = try file.readPositionalAll(io, buf, 0);
    return buf;
}

fn readF32File(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const bytes = try readFileAll(gpa, io, path);
    defer gpa.free(bytes);
    const out = try gpa.alloc(f32, bytes.len / 4);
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

test "Lot 2: Qwen-Image-2.1 RGBA VAE decode and encode match ComfyUI and stay ephemeral" {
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

    var vae = try image_gen.QwenImage21Vae.open(gpa, io, vae_path);
    defer vae.deinit(gpa);

    const vram_after_open = try usedVramMiB();
    std.debug.print(
        "\n[image_gen] VAE open: dec_pack={d:.1} MiB, enc_pack={d:.1} MiB, VRAM delta={d:.2} MiB\n",
        .{
            @as(f64, @floatFromInt(vae.dec.total_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(vae.enc.total_bytes)) / (1024.0 * 1024.0),
            vram_after_open - vram_base,
        },
    );
    try testing.expect(@abs(vram_after_open - vram_base) < 1.0);

    // -------------------------------------------------------------------------
    // 1. Decode 256x256 RGBA parity ([16, 16, 64] -> [256, 256, 4])
    // -------------------------------------------------------------------------
    {
        const z_in = try readF32File(gpa, io, ref_dir ++ "/z_in.f32");
        defer gpa.free(z_in);
        const img_ref = try readF32File(gpa, io, ref_dir ++ "/img_dec.f32");
        defer gpa.free(img_ref);

        const img_got = try vae.decode(gpa, io, &fns, z_in, 16, 16, null);
        defer gpa.free(img_got);

        const m = cosine(img_got, img_ref);
        const vram_after_dec = try usedVramMiB();
        std.debug.print(
            "[image_gen] VAE decode 256x256 RGBA vs ComfyUI: cos={d:.6} mae={e:.3} max_err={e:.3} VRAM_delta={d:.2} MiB\n",
            .{ m.cos, m.mae, m.max_err, vram_after_dec - vram_base },
        );
        try testing.expect(m.cos > 0.999);
        try testing.expect(vram_after_dec - vram_base < 4.0);
    }

    // -------------------------------------------------------------------------
    // 2. Encode 256x256 RGBA parity ([256, 256, 4] -> [16, 16, 64])
    // -------------------------------------------------------------------------
    {
        const img_in = try readF32File(gpa, io, ref_dir ++ "/img_in.f32");
        defer gpa.free(img_in);
        const z_ref = try readF32File(gpa, io, ref_dir ++ "/z_enc.f32");
        defer gpa.free(z_ref);

        const z_got = try vae.encode(gpa, io, &fns, img_in, 256, 256, null);
        defer gpa.free(z_got);

        const m = cosine(z_got, z_ref);
        const vram_after_enc = try usedVramMiB();
        std.debug.print(
            "[image_gen] VAE encode 256x256 RGBA vs ComfyUI: cos={d:.6} mae={e:.3} max_err={e:.3} VRAM_delta={d:.2} MiB\n",
            .{ m.cos, m.mae, m.max_err, vram_after_enc - vram_base },
        );
        try testing.expect(m.cos > 0.999);
        try testing.expect(vram_after_enc - vram_base < 4.0);
    }

    // -------------------------------------------------------------------------
    // 3. Warm 1024x1024 speed benchmark (64x64 latent <-> 1024x1024 RGBA)
    // -------------------------------------------------------------------------
    {
        const z_1k = try gpa.alloc(f32, 64 * 64 * 64);
        defer gpa.free(z_1k);
        @memset(z_1k, 0.1);

        // Warmup (pinned host pack already populated above)
        const t0 = std.Io.Timestamp.now(io, .awake);
        const img_1k = try vae.decode(gpa, io, &fns, z_1k, 64, 64, null);
        defer gpa.free(img_1k);
        const t1 = std.Io.Timestamp.now(io, .awake);
        const dec_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

        const t2 = std.Io.Timestamp.now(io, .awake);
        const z_rt = try vae.encode(gpa, io, &fns, img_1k, 1024, 1024, null);
        defer gpa.free(z_rt);
        const t3 = std.Io.Timestamp.now(io, .awake);
        const enc_ms = @as(f64, @floatFromInt(t2.durationTo(t3).nanoseconds)) / 1e6;

        const vram_end = try usedVramMiB();
        std.debug.print(
            "[image_gen] VAE 1024x1024 RGBA (warm pinned): decode={d:.1} ms, encode={d:.1} ms, end_VRAM_delta={d:.2} MiB\n",
            .{ dec_ms, enc_ms, vram_end - vram_base },
        );
        try testing.expect(vram_end - vram_base < 4.0);
    }

    // -------------------------------------------------------------------------
    // 4. Optional offline linear-preview calibration dump (`tools/fit_preview_linear.py`, `#171`).
    // Runs only when `zig-out/preview_cal/run_dump.flag` exists.
    // -------------------------------------------------------------------------
    if (std.Io.Dir.cwd().access(io, "zig-out/preview_cal/run_dump.flag", .{})) |_| {
        const flux2_path = "/home/vsidot/probe/ComfyUI/models/vae/flux2-vae.safetensors";
        var flux2 = try image_gen.Flux2Vae.open(gpa, io, flux2_path);
        defer flux2.deinit();

        const manifest = try readFileAll(gpa, io, "zig-out/preview_cal/inputs/manifest.txt");
        defer gpa.free(manifest);
        var it = std.mem.splitScalar(u8, manifest, '\n');
        var dumped: usize = 0;
        while (it.next()) |raw_name| {
            const name = std.mem.trim(u8, raw_name, " \r\t");
            if (name.len == 0) continue;
            var path_buf: [256]u8 = undefined;
            const in_path = try std.mem.print(&path_buf, "zig-out/preview_cal/inputs/{s}.rgb", .{name});
            const rgb_bin = try readFileAll(gpa, io, in_path);
            defer gpa.free(rgb_bin);
            const w = std.mem.readInt(u32, rgb_bin[0..4], .little);
            const h = std.mem.readInt(u32, rgb_bin[4..8], .little);
            const pix = rgb_bin[8..];
            const n_pix: usize = @as(usize, w) * h;

            const rgba_m1 = try gpa.alloc(f32, n_pix * 4);
            defer gpa.free(rgba_m1);
            const rgb_01 = try gpa.alloc(f32, n_pix * 3);
            defer gpa.free(rgb_01);
            for (0..n_pix) |p| {
                const r01 = @as(f32, @floatFromInt(pix[p * 3 + 0])) / 255.0;
                const g01 = @as(f32, @floatFromInt(pix[p * 3 + 1])) / 255.0;
                const b01 = @as(f32, @floatFromInt(pix[p * 3 + 2])) / 255.0;
                rgb_01[p * 3 + 0] = r01;
                rgb_01[p * 3 + 1] = g01;
                rgb_01[p * 3 + 2] = b01;
                rgba_m1[p * 4 + 0] = r01 * 2.0 - 1.0;
                rgba_m1[p * 4 + 1] = g01 * 2.0 - 1.0;
                rgba_m1[p * 4 + 2] = b01 * 2.0 - 1.0;
                rgba_m1[p * 4 + 3] = 1.0;
            }

            const zq = try vae.encode(gpa, io, &fns, rgba_m1, h, w, null);
            defer gpa.free(zq);
            const zf = try flux2.encode(gpa, io, &fns, rgb_01, h, w, null);
            defer gpa.free(zf);

            const q_out = try std.mem.print(&path_buf, "zig-out/preview_cal/pairs/{s}_qwen.f32", .{name});
            const qf = try std.Io.Dir.cwd().createFile(io, q_out, .{});
            defer qf.close(io);
            try qf.writePositionalAll(io, std.mem.sliceAsBytes(zq), 0);

            const f_out = try std.mem.print(&path_buf, "zig-out/preview_cal/pairs/{s}_flux2.f32", .{name});
            const ff = try std.Io.Dir.cwd().createFile(io, f_out, .{});
            defer ff.close(io);
            try ff.writePositionalAll(io, std.mem.sliceAsBytes(zf), 0);
            dumped += 1;
        }
        std.debug.print("[image_gen] #171 preview calibration dumped {d} Qwen2.1 + Flux2 latent pairs\n", .{dumped});
    } else |_| {
        // Calibration flag absent during normal VAE test runs.
    }
}
