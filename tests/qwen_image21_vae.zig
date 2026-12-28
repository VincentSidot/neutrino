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
    // 3b. #179 Exact monolithic-vs-banded parity (same latent!) + 2K peak VRAM <= 2.0 GiB
    //     for BOTH Qwen-Image-2.1 VAE and Flux.2 VAE!
    // -------------------------------------------------------------------------
    {
        const two_gib: u64 = 2 * 1024 * 1024 * 1024;
        // Build a structured high-contrast 1024x1024 latent (gradients + high-freq ripples)
        const z_q = try gpa.alloc(f32, 64 * 64 * 64);
        defer gpa.free(z_q);
        for (0..64) |y| {
            for (0..64) |x| {
                const yf = @as(f32, @floatFromInt(y)) / 64.0;
                const xf = @as(f32, @floatFromInt(x)) / 64.0;
                for (0..64) |c| {
                    const cf = @as(f32, @floatFromInt(c)) * 0.27;
                    z_q[(y * 64 + x) * 64 + c] = 0.8 * @sin(xf * 9.0 + cf) * @cos(yf * 7.0 - cf) + 0.3 * (xf - yf);
                }
            }
        }
        const img_q_banded = try vae.decode(gpa, io, &fns, z_q, 64, 64, null);
        defer gpa.free(img_q_banded);
        vae.band_buf_cap_bytes = 2 * 1024 * 1024 * 1024;
        const img_q_mono = try vae.decode(gpa, io, &fns, z_q, 64, 64, null);
        defer gpa.free(img_q_mono);
        vae.band_buf_cap_bytes = image_gen.vae.max_band_buf_bytes;

        var mse_q: f64 = 0;
        var max_q: f64 = 0;
        for (img_q_banded, img_q_mono) |a, b| {
            const d: f64 = @abs(@as(f64, a) - @as(f64, b));
            mse_q += d * d;
            if (d > max_q) max_q = d;
        }
        mse_q /= @as(f64, @floatFromInt(img_q_banded.len));
        // Qwen VAE output is in [-1, 1] (dynamic range 2.0) -> PSNR = 10*log10(4.0 / mse).
        const psnr_q: f64 = if (mse_q <= 1e-18) 120.0 else 10.0 * @log10(4.0 / mse_q);
        const q_est_1k = vae.estimateDecodeVramBytes(64, 64);
        const q_est_2k = vae.estimateDecodeVramBytes(128, 128);
        const q_est_169 = vae.estimateDecodeVramBytes(96, 172);
        std.debug.print(
            "[#179 Qwen2.1 VAE] banded vs mono 1024x1024: PSNR={d:.2} dB max_err={e:.2} | VRAM est: 1K={d} MiB, 2048x2048={d} MiB, 2752x1536={d} MiB\n",
            .{ psnr_q, max_q, q_est_1k >> 20, q_est_2k >> 20, q_est_169 >> 20 },
        );
        try testing.expect(psnr_q >= 60.0);
        try testing.expect(q_est_2k <= two_gib);
        try testing.expect(q_est_169 <= two_gib);

        // Flux.2 VAE: monolithic vs tiled on the EXACT SAME 1024x1024 latent + 2K VRAM check!
        const flux2_path = "/home/vsidot/probe/ComfyUI/models/vae/flux2-vae.safetensors";
        var flux2 = try image_gen.Flux2Vae.open(gpa, io, flux2_path);
        defer flux2.deinit();

        const z_f = try gpa.alloc(f32, 128 * 64 * 64);
        defer gpa.free(z_f);
        for (0..128) |c| {
            const cf = @as(f32, @floatFromInt(c)) * 0.19;
            for (0..64) |y| {
                const yf = @as(f32, @floatFromInt(y)) / 64.0;
                for (0..64) |x| {
                    const xf = @as(f32, @floatFromInt(x)) / 64.0;
                    z_f[(c * 64 + y) * 64 + x] = 0.6 * @sin(xf * 8.0 + cf) * @cos(yf * 6.0 - cf) + 0.25 * (xf + yf - 1.0);
                }
            }
        }
        const tf0 = std.Io.Timestamp.now(io, .awake);
        const img_f_tiled = try flux2.decode(gpa, io, &fns, z_f, 64, 64, null);
        defer gpa.free(img_f_tiled);
        const tf1 = std.Io.Timestamp.now(io, .awake);
        const f_tiled_ms = @as(f64, @floatFromInt(tf0.durationTo(tf1).nanoseconds)) / 1e6;

        flux2.tile_lat_limit = 64;
        const tf2 = std.Io.Timestamp.now(io, .awake);
        const img_f_mono = try flux2.decode(gpa, io, &fns, z_f, 64, 64, null);
        defer gpa.free(img_f_mono);
        const tf3 = std.Io.Timestamp.now(io, .awake);
        const f_mono_ms = @as(f64, @floatFromInt(tf2.durationTo(tf3).nanoseconds)) / 1e6;
        flux2.tile_lat_limit = image_gen.flux2_vae.max_tile_lat;

        var mse_f: f64 = 0;
        var max_f: f64 = 0;
        for (img_f_tiled, img_f_mono) |a, b| {
            const d: f64 = @abs(@as(f64, a) - @as(f64, b));
            mse_f += d * d;
            if (d > max_f) max_f = d;
        }
        mse_f /= @as(f64, @floatFromInt(img_f_tiled.len));
        const psnr_f: f64 = if (mse_f <= 1e-18) 120.0 else 10.0 * @log10(1.0 / mse_f);
        const f_est_1k = flux2.estimateDecodeVramBytes(64, 64);
        const f_est_2k = flux2.estimateDecodeVramBytes(128, 128);
        const f_est_169 = flux2.estimateDecodeVramBytes(96, 172);

        // Also run a real 2048x2048 decode on Flux2 VAE to verify bounded VRAM + 0 MiB leak!
        const z_f2k = try gpa.alloc(f32, 128 * 128 * 128);
        defer gpa.free(z_f2k);
        @memset(z_f2k, 0.05);
        const tf4 = std.Io.Timestamp.now(io, .awake);
        const img_f2k = try flux2.decode(gpa, io, &fns, z_f2k, 128, 128, null);
        defer gpa.free(img_f2k);
        const tf5 = std.Io.Timestamp.now(io, .awake);
        const f_2k_ms = @as(f64, @floatFromInt(tf4.durationTo(tf5).nanoseconds)) / 1e6;
        const vram_f_end = try usedVramMiB();

        std.debug.print(
            "[#179 Flux2 VAE] tiled vs mono 1024x1024: PSNR={d:.2} dB max_err={e:.2} | tiled={d:.1} ms vs mono={d:.1} ms | 2048x2048={d:.1} ms | VRAM est: 1K={d} MiB, 2048x2048={d} MiB, 2752x1536={d} MiB | end_VRAM_delta={d:.2} MiB\n",
            .{ psnr_f, max_f, f_tiled_ms, f_mono_ms, f_2k_ms, f_est_1k >> 20, f_est_2k >> 20, f_est_169 >> 20, vram_f_end - vram_base },
        );
        try testing.expect(f_est_2k <= two_gib);
        try testing.expect(f_est_169 <= two_gib);
        try testing.expect(vram_f_end - vram_base < 16.0);
        try testing.expect(psnr_f >= 45.0);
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
