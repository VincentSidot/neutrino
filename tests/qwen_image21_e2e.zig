//! GPU parity & full end-to-end Text-to-Image validation (`#83` Lot 4):
//! 1. Shared ephemeral `Qwen3-VL 8B int8_convrot` encoder (`embed`, `layer0`, full 36L `t2i_cond`)
//!    vs ComfyUI golden dump (`zig-out/ref_image21/qwen3vl/`).
//! 2. Complete ephemeral 1024x1024 pure-Zig T2I pipeline:
//!    `Qwen3-VL 8B` (0 MiB rest) -> `Qwen-Image-2.1 Turbo` 6 steps (0 MiB rest)
//!    -> `Qwen-Image-2.1` RGBA VAE (0 MiB rest) -> `zig-out/ref_image21/e2e_red_panda.ppm`!

const std = @import("std");
const cuda = @import("cuda");
const image_gen = @import("image_gen");
const vision = @import("vision");

const kernel_image: [:0]const u8 = @embedFile("image_gen_kernel_image");
const te_path = "/home/vsidot/probe/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors";
const dit_path = "/home/vsidot/probe/ComfyUI/models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors";
const vae_path = "/home/vsidot/probe/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors";
const ref_dir = "zig-out/ref_image21/qwen3vl";
const out_ppm = "zig-out/ref_image21/e2e_red_panda.ppm";

// Exact token IDs for: "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
// ++ "<|im_start|>user\na cute red panda astronaut floating in space, cinematic lighting<|im_end|>\n<|im_start|>assistant\n"
const prompt_tokens = [_]u32{
    151644, 8948,   198,  1092,   30782, 408,   323,    23643, 279,    3897,  9934,
    13,     151645, 198,  151644, 872,   198,   64,     18838, 2518,   88222, 46633,
    19057,  304,    3550, 11,     64665, 17716, 151645, 198,   151644, 77091, 198,
};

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

fn fillGaussian(buf: []f32, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    var i: usize = 0;
    while (i + 1 < buf.len) : (i += 2) {
        const rv1 = @max(r.float(f64), 1e-12);
        const rv2 = r.float(f64);
        const mag = @sqrt(-2.0 * @log(rv1));
        const ang = 2.0 * std.math.pi * rv2;
        buf[i] = @floatCast(mag * @cos(ang));
        buf[i + 1] = @floatCast(mag * @sin(ang));
    }
    if (i < buf.len) buf[i] = 0.0;
}

fn writeRgbPpm(gpa: std.mem.Allocator, io: std.Io, path: []const u8, rgba: []const f32, h: u32, w: u32) !void {
    var hdr_buf: [64]u8 = undefined;
    const hdr = try std.mem.print(&hdr_buf, "P6\n{d} {d}\n255\n", .{ w, h });
    const pix = try gpa.alloc(u8, @as(usize, h) * w * 3);
    defer gpa.free(pix);
    for (0..@as(usize, h) * w) |i| {
        for (0..3) |c| {
            const v = std.math.clamp((rgba[i * 4 + c] + 1.0) * 0.5, 0.0, 1.0);
            pix[i * 3 + c] = @intFromFloat(@round(v * 255.0));
        }
    }
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writePositionalAll(io, hdr, 0);
    try file.writePositionalAll(io, pix, hdr.len);
}

test "Lot 4: Qwen3-VL 8B parity + full ephemeral 1024x1024 Qwen-Image-2.1 Turbo E2E generation" {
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

    // -------------------------------------------------------------------------
    // 1. Qwen3-VL 8B Encoder Parity vs ComfyUI (embed, layer0, full 36L cond)
    // -------------------------------------------------------------------------
    var enc = try image_gen.Qwen3VlEncoder.open(gpa, io, te_path);
    defer enc.deinit(gpa);

    const emb_ref = try readF32File(gpa, io, ref_dir ++ "/embed.f32");
    defer gpa.free(emb_ref);
    const emb_got = try enc.embedTokensCpu(gpa, io, &prompt_tokens);
    defer gpa.free(emb_got);
    const m_emb = cosine(emb_got, emb_ref);
    std.debug.print("\n[image_gen] Qwen3-VL embed_tokens (disk + inv H256) vs ComfyUI: cos={d:.6} max_err={e:.2}\n", .{ m_emb.cos, m_emb.max_err });
    try testing.expect(m_emb.cos > 0.9999);

    const l0_ref = try readF32File(gpa, io, ref_dir ++ "/layer0_out.f32");
    defer gpa.free(l0_ref);
    var l0_got = try enc.encodeTokens(gpa, io, &fns, &prompt_tokens, .{ .crop_system_turn = false, .max_layers = 1 }, null);
    defer l0_got.deinit(gpa);
    const m_l0 = cosine(l0_got.hidden, l0_ref);
    std.debug.print("[image_gen] Qwen3-VL layer 0 vs ComfyUI: cos={d:.6} mae={e:.3}\n", .{ m_l0.cos, m_l0.mae });
    try testing.expect(m_l0.cos > 0.998);

    const t_te0 = std.Io.Timestamp.now(io, .awake);
    var cond = try enc.encodeTokens(gpa, io, &fns, &prompt_tokens, .{ .crop_system_turn = true }, null);
    defer cond.deinit(gpa);
    const t_te1 = std.Io.Timestamp.now(io, .awake);
    const te_ms = @as(f64, @floatFromInt(t_te0.durationTo(t_te1).nanoseconds)) / 1e6;

    const cond_ref = try readF32File(gpa, io, ref_dir ++ "/t2i_cond.f32");
    defer gpa.free(cond_ref);
    const m_cond = cosine(cond.hidden, cond_ref);
    const vram_after_te = try usedVramMiB();
    std.debug.print(
        "[image_gen] Qwen3-VL 36L full cond ({d} tok) vs ComfyUI: cos={d:.6} mae={e:.3} | {d:.1} ms | VRAM_delta={d:.2} MiB\n",
        .{ cond.n_tokens, m_cond.cos, m_cond.mae, te_ms, vram_after_te - vram_base },
    );
    try testing.expectEqual(@as(u32, 19), cond.n_tokens);
    try testing.expect(m_cond.cos > 0.995);
    try testing.expect(vram_after_te - vram_base < 256.0);

    // -------------------------------------------------------------------------
    // 2. Full End-to-End 1024x1024 Qwen-Image-2.1 Turbo (6 steps) -> RGBA VAE -> PPM!
    // -------------------------------------------------------------------------
    const h_lat: u32 = 64;
    const w_lat: u32 = 64;
    const cmp_noise_path = "zig-out/ref_image21/cmp/init_noise.f32";
    const noise = readF32File(gpa, io, cmp_noise_path) catch blk: {
        const buf = try gpa.alloc(f32, @as(usize, h_lat) * w_lat * 64);
        fillGaussian(buf, 42);
        break :blk buf;
    };
    defer gpa.free(noise);

    const t_dit0 = std.Io.Timestamp.now(io, .awake);
    var dit = try image_gen.QwenImage21Dit.open(gpa, io, dit_path);
    defer dit.deinit(gpa);
    var dit_load_ms: f64 = 0;
    var dit_sample_cold_ms: f64 = 0;
    var dit_sample_warm_ms: f64 = 0;
    const lat_norm = blk: {
        var sess = try dit.loadSession(io, &fns);
        defer sess.deinit();
        const t_loaded = std.Io.Timestamp.now(io, .awake);
        dit_load_ms = @as(f64, @floatFromInt(t_dit0.durationTo(t_loaded).nanoseconds)) / 1e6;

        const out_cold = try sess.sample(gpa, noise, h_lat, w_lat, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
            .steps = 6,
            .shift = 0.69,
            .use_prefix_cache = true,
        }, null);
        errdefer gpa.free(out_cold);
        const t_s1 = std.Io.Timestamp.now(io, .awake);
        dit_sample_cold_ms = @as(f64, @floatFromInt(t_loaded.durationTo(t_s1).nanoseconds)) / 1e6;

        // Warm 2nd sample using ComfyUI's exact golden `cond_ref` (isolates DiT error from TE error!)
        const out_warm = try sess.sample(gpa, noise, h_lat, w_lat, cond_ref, cond.n_tokens, &.{}, &.{}, .{
            .steps = 6,
            .shift = 0.69,
            .use_prefix_cache = true,
        }, null);
        defer gpa.free(out_warm);
        const t_s2 = std.Io.Timestamp.now(io, .awake);
        dit_sample_warm_ms = @as(f64, @floatFromInt(t_s1.durationTo(t_s2).nanoseconds)) / 1e6;
        if (readF32File(gpa, io, "zig-out/ref_image21/cmp/comfy_latent.f32")) |clat_chk| {
            defer gpa.free(clat_chk);
            const m_dit_only = cosine(out_warm, clat_chk);
            std.debug.print("[image_gen] ABLATION DiT-ONLY (comfy_cond -> neutrino DiT 6-step): cos={d:.6} mae={e:.3}\n", .{ m_dit_only.cos, m_dit_only.mae });
        } else |err| if (err != error.FileNotFound) return err;

        // #95 TaylorSeer opt-in forecasting verification on 6-step Qwen-Image-2.1 Turbo (`4/6` full steps = `1.50x`).
        const qts0 = std.Io.Timestamp.now(io, .awake);
        const qts_lat = try sess.sample(gpa, noise, h_lat, w_lat, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
            .steps = 6,
            .shift = 0.69,
            .use_prefix_cache = true,
            .taylorseer = .{ .enabled = true, .order = 0, .stride = 2, .warmup_steps = 2, .exact_tail_steps = 1, .coord = .step },
        }, null);
        defer gpa.free(qts_lat);
        const qts1 = std.Io.Timestamp.now(io, .awake);
        const qts_ms = @as(f64, @floatFromInt(qts0.durationTo(qts1).nanoseconds)) / 1e6;
        const qm = cosine(qts_lat, out_cold);
        std.debug.print("[Qwen2.1 TaylorSeer 4/6] DiT_warm={d:.1} ms ({d:.2}x vs {d:.1} ms) | lat_cos={d:.5} mae={e:.3}\n", .{
            qts_ms,
            dit_sample_warm_ms / qts_ms,
            dit_sample_warm_ms,
            qm.cos,
            qm.mae,
        });
        try testing.expect(qm.cos > 0.994);

        // #170 Bit-exact StepObserver check + #171 live x0 linear preview check + mid-denoise cancel check.
        const ObsCtx = struct {
            gpa: std.mem.Allocator,
            io: std.Io,
            steps_seen: u32 = 0,
            cancel_at_step: u32 = 0,
            cancel_flag: ?*std.atomic.Value(bool) = null,
            render_previews: bool = false,
            preview_total_ns: u64 = 0,
            preview_ok: u32 = 0,
            preview_err: bool = false,
            fn onStep(raw: *anyopaque, ev: image_gen.StepEvent) void {
                const self: *@This() = @ptrCast(@alignCast(raw));
                self.steps_seen += 1;
                if (self.render_previews) {
                    const pt0 = std.Io.Timestamp.now(self.io, .awake);
                    var dec = image_gen.preview.renderLinearPreviewPng(self.gpa, .qwen21, ev) catch {
                        self.preview_err = true;
                        return;
                    };
                    defer dec.deinit(self.gpa);
                    const pt1 = std.Io.Timestamp.now(self.io, .awake);
                    self.preview_total_ns += @intCast(@max(0, pt0.durationTo(pt1).nanoseconds));
                    if (dec.width == 128 and dec.height == 128 and dec.png_bytes.len > 8 and
                        std.mem.eql(u8, dec.png_bytes[0..8], "\x89PNG\r\n\x1a\n"))
                    {
                        self.preview_ok += 1;
                        if (ev.step == 1 or ev.step == 3 or ev.step == 6) {
                            var pbuf: [96]u8 = undefined;
                            if (std.mem.print(&pbuf, "zig-out/ref_image21/preview_step{d}.png", .{ev.step})) |ppath| {
                                if (std.Io.Dir.cwd().createFile(self.io, ppath, .{})) |pf| {
                                    defer pf.close(self.io);
                                    pf.writePositionalAll(self.io, dec.png_bytes, 0) catch {
                                        self.preview_err = true;
                                    };
                                } else |_| {
                                    self.preview_err = true;
                                }
                            } else |_| {
                                self.preview_err = true;
                            }
                        }
                    } else {
                        self.preview_err = true;
                    }
                }
                if (self.cancel_at_step > 0 and ev.step == self.cancel_at_step) {
                    if (self.cancel_flag) |cf| cf.store(true, .release);
                }
            }
        };
        var obs_exact: ObsCtx = .{ .gpa = gpa, .io = io, .render_previews = true };
        const vram_pre_preview = try usedVramMiB();
        const obs_t0 = std.Io.Timestamp.now(io, .awake);
        const out_obs = try sess.sample(gpa, noise, h_lat, w_lat, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
            .steps = 6,
            .shift = 0.69,
            .use_prefix_cache = true,
            .observer = .{ .ctx = &obs_exact, .onStepFn = ObsCtx.onStep },
        }, null);
        defer gpa.free(out_obs);
        const obs_t1 = std.Io.Timestamp.now(io, .awake);
        const vram_post_preview = try usedVramMiB();
        const obs_ms = @as(f64, @floatFromInt(obs_t0.durationTo(obs_t1).nanoseconds)) / 1e6;
        const preview_ms = @as(f64, @floatFromInt(obs_exact.preview_total_ns)) / 1e6;
        const preview_pct = (preview_ms / dit_sample_warm_ms) * 100.0;
        try testing.expectEqual(@as(u32, 6), obs_exact.steps_seen);
        try testing.expect(!obs_exact.preview_err);
        try testing.expectEqual(@as(u32, 6), obs_exact.preview_ok);
        try testing.expect(preview_pct < 2.0);
        try testing.expect(vram_post_preview - vram_pre_preview < 1.0);
        const obs_m = cosine(out_cold, out_obs);
        // Note: `flashAttnKMean128` uses split-S `atomicAddF32` so repeat GPU runs vary slightly
        // (~cos 0.9985 even with observer=null); verify identical distribution (`cos > 0.997`) and <2% preview overhead.
        std.debug.print("[Qwen2.1 #170/#171 Observer+Preview] 6/6 steps | cos={d:.6} | obs={d:.1} ms vs base={d:.1} ms | preview_cpu={d:.2} ms ({d:.2} ms/step, {d:.2}%) | vram_delta={d:.2} MiB\n", .{
            obs_m.cos,
            obs_ms,
            dit_sample_warm_ms,
            preview_ms,
            preview_ms / 6.0,
            preview_pct,
            vram_post_preview - vram_pre_preview,
        });
        try testing.expect(obs_m.cos > 0.997);

        var cancel_flag = std.atomic.Value(bool).init(false);
        var obs_cancel: ObsCtx = .{ .gpa = gpa, .io = io, .cancel_at_step = 2, .cancel_flag = &cancel_flag };
        const cancel_res = sess.sample(gpa, noise, h_lat, w_lat, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
            .steps = 6,
            .shift = 0.69,
            .use_prefix_cache = true,
            .observer = .{ .ctx = &obs_cancel, .onStepFn = ObsCtx.onStep },
            .cancel_flag = &cancel_flag,
        }, null);
        try testing.expectError(error.Cancelled, cancel_res);
        try testing.expectEqual(@as(u32, 2), obs_cancel.steps_seen);
        std.debug.print("[Qwen2.1 #170 Cancel] aborted cleanly at step {d}/6\n", .{obs_cancel.steps_seen});

        break :blk out_cold;
    };
    defer gpa.free(lat_norm);

    // Compare final 6-step latent vs ComfyUI if golden dump is present.
    if (readF32File(gpa, io, "zig-out/ref_image21/cmp/comfy_latent.f32")) |comfy_lat| {
        defer gpa.free(comfy_lat);
        const ml = cosine(lat_norm, comfy_lat);
        std.debug.print("[image_gen] E2E 6-step latent vs ComfyUI (same noise): cos={d:.6} mae={e:.3}\n", .{ ml.cos, ml.mae });
    } else |err| if (err != error.FileNotFound) return err;

    // Unnormalize latent: z * latents_std + latents_mean
    for (0..@as(usize, h_lat) * w_lat) |pix| {
        const base = pix * 64;
        for (0..64) |c| {
            lat_norm[base + c] = lat_norm[base + c] * image_gen.vae.latents_std[c] + image_gen.vae.latents_mean[c];
        }
    }

    const t_vae0 = std.Io.Timestamp.now(io, .awake);
    var vae = try image_gen.QwenImage21Vae.open(gpa, io, vae_path);
    defer vae.deinit(gpa);
    const rgba = try vae.decode(gpa, io, &fns, lat_norm, h_lat, w_lat, null);
    defer gpa.free(rgba);
    const t_vae1 = std.Io.Timestamp.now(io, .awake);
    const vae_cold_ms = @as(f64, @floatFromInt(t_vae0.durationTo(t_vae1).nanoseconds)) / 1e6;

    // Warm 2nd VAE decode (pinned host pack already populated)
    const rgba_warm = try vae.decode(gpa, io, &fns, lat_norm, h_lat, w_lat, null);
    defer gpa.free(rgba_warm);
    const t_vae2 = std.Io.Timestamp.now(io, .awake);
    const vae_warm_ms = @as(f64, @floatFromInt(t_vae1.durationTo(t_vae2).nanoseconds)) / 1e6;

    try writeRgbPpm(gpa, io, out_ppm, rgba, h_lat * 16, w_lat * 16);

    // -------------------------------------------------------------------------
    // 3. #172 Region-limited image edit check: outside feathered box 100% bit-identical
    // -------------------------------------------------------------------------
    {
        const img_w: u32 = w_lat * 16;
        const img_h: u32 = h_lat * 16;
        const n_pix_reg: usize = @as(usize, img_w) * img_h;
        const src_rgb_u8 = try gpa.alloc(u8, n_pix_reg * 3);
        defer gpa.free(src_rgb_u8);
        for (0..n_pix_reg) |p| {
            for (0..3) |c| {
                const v = std.math.clamp((rgba[p * 4 + c] + 1.0) * 0.5, 0.0, 1.0);
                src_rgb_u8[p * 3 + c] = @intFromFloat(@round(v * 255.0));
            }
        }
        const base_lat_raw = try vae.encode(gpa, io, &fns, rgba, img_h, img_w, null);
        defer gpa.free(base_lat_raw);
        for (0..@as(usize, h_lat) * w_lat) |pix| {
            const base = pix * 64;
            for (0..64) |c| {
                base_lat_raw[base + c] = (base_lat_raw[base + c] - image_gen.vae.latents_mean[c]) / image_gen.vae.latents_std[c];
            }
        }
        const reg_noise = try gpa.alloc(f32, @as(usize, h_lat) * w_lat * 64);
        defer gpa.free(reg_noise);
        fillGaussian(reg_noise, 17201);
        const reg = image_gen.Region{ .y0 = 250, .x0 = 250, .y1 = 750, .x1 = 750, .feather = 16 };
        const reg_lat = blk_reg: {
            var sess_reg = try dit.loadSession(io, &fns);
            defer sess_reg.deinit();
            const noises_reg = [_][]const f32{reg_noise};
            const batch_reg = try sess_reg.sampleBatch(gpa, &noises_reg, base_lat_raw, h_lat, w_lat, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
                .steps = 6,
                .shift = 0.69,
                .denoise = 0.85,
                .use_prefix_cache = true,
                .region = reg.toLatentBox(img_w, img_h),
            }, null);
            defer gpa.free(batch_reg);
            break :blk_reg batch_reg[0];
        };
        defer gpa.free(reg_lat);
        for (0..@as(usize, h_lat) * w_lat) |pix| {
            const base = pix * 64;
            for (0..64) |c| {
                reg_lat[base + c] = reg_lat[base + c] * image_gen.vae.latents_std[c] + image_gen.vae.latents_mean[c];
            }
        }
        const reg_rgba = try vae.decode(gpa, io, &fns, reg_lat, h_lat, w_lat, null);
        defer gpa.free(reg_rgba);
        const comp_rgb = try image_gen.region.compositeRgbaF32ToU8(gpa, reg_rgba, src_rgb_u8, img_w, img_h, reg, .rgb);
        defer gpa.free(comp_rgb);
        const pb = reg.toPixelBox(img_w, img_h);
        var outside_checked: usize = 0;
        var outside_diffs: usize = 0;
        var inside_diffs: usize = 0;
        for (0..img_h) |y| {
            for (0..img_w) |x| {
                const a = image_gen.region.featherAlpha(@intCast(x), @intCast(y), pb, reg.feather);
                const off = (y * img_w + x) * 3;
                const same = std.mem.eql(u8, comp_rgb[off .. off + 3], src_rgb_u8[off .. off + 3]);
                if (a <= 0.0) {
                    outside_checked += 1;
                    if (!same) outside_diffs += 1;
                } else if (a >= 1.0 and !same) {
                    inside_diffs += 1;
                }
            }
        }
        try testing.expect(outside_checked > 0);
        try testing.expectEqual(@as(usize, 0), outside_diffs);
        try testing.expect(inside_diffs > 1000);
        const comp_png = try image_gen.png.encodeFromU8(gpa, comp_rgb, img_w, img_h, .rgb);
        defer gpa.free(comp_png);
        const rf = try std.Io.Dir.cwd().createFile(io, "zig-out/ref_image21/e2e_region_edit.png", .{});
        defer rf.close(io);
        try rf.writePositionalAll(io, comp_png, 0);
        std.debug.print("[Qwen2.1 #172 RegionEdit] outside={d} px (0 diffs, bit-identical) | inside_changed={d} px\n", .{
            outside_checked,
            inside_diffs,
        });
    }

    if (readF32File(gpa, io, "zig-out/ref_image21/cmp/comfy_rgba.f32")) |comfy_rgba| {
        defer gpa.free(comfy_rgba);
        const mi = cosine(rgba, comfy_rgba);
        var mse: f64 = 0.0;
        var mae_u8: f64 = 0.0;
        const n_pix: usize = @as(usize, h_lat * 16) * (w_lat * 16);
        for (0..n_pix) |p| {
            for (0..3) |c| {
                const a = std.math.clamp((rgba[p * 4 + c] + 1.0) * 0.5, 0.0, 1.0) * 255.0;
                const b = std.math.clamp((comfy_rgba[p * 4 + c] + 1.0) * 0.5, 0.0, 1.0) * 255.0;
                const d = a - b;
                mse += d * d;
                mae_u8 += @abs(d);
            }
        }
        const n_rgb: f64 = @floatFromInt(n_pix * 3);
        mse /= n_rgb;
        mae_u8 /= n_rgb;
        const psnr = if (mse > 0.0) 10.0 * @log10((255.0 * 255.0) / mse) else 99.0;
        std.debug.print(
            "[image_gen] E2E 1024x1024 RGB pixels vs ComfyUI (same noise): cos={d:.6} PSNR={d:.2} dB MAE={d:.2}/255\n",
            .{ mi.cos, psnr, mae_u8 },
        );

        // Ablation A: ComfyUI's own 6-step latent decoded by neutrino's VAE (isolates 100% of VAE error!)
        if (readF32File(gpa, io, "zig-out/ref_image21/cmp/comfy_latent.f32")) |clat| {
            defer gpa.free(clat);
            for (0..@as(usize, h_lat) * w_lat) |pix| {
                const base = pix * 64;
                for (0..64) |c| {
                    clat[base + c] = clat[base + c] * image_gen.vae.latents_std[c] + image_gen.vae.latents_mean[c];
                }
            }
            const rgba_from_comfy_lat = try vae.decode(gpa, io, &fns, clat, h_lat, w_lat, null);
            defer gpa.free(rgba_from_comfy_lat);
            var vmse: f64 = 0.0;
            var vmae: f64 = 0.0;
            for (0..n_pix) |p| {
                for (0..3) |c| {
                    const a = std.math.clamp((rgba_from_comfy_lat[p * 4 + c] + 1.0) * 0.5, 0.0, 1.0) * 255.0;
                    const b = std.math.clamp((comfy_rgba[p * 4 + c] + 1.0) * 0.5, 0.0, 1.0) * 255.0;
                    const d = a - b;
                    vmse += d * d;
                    vmae += @abs(d);
                }
            }
            vmse /= n_rgb;
            vmae /= n_rgb;
            const vpsnr = if (vmse > 0.0) 10.0 * @log10((255.0 * 255.0) / vmse) else 99.0;
            std.debug.print(
                "[image_gen] ABLATION VAE-ONLY (comfy_lat -> neutrino VAE): cos={d:.6} PSNR={d:.2} dB MAE={d:.2}/255\n",
                .{ cosine(rgba_from_comfy_lat, comfy_rgba).cos, vpsnr, vmae },
            );
            try writeRgbPpm(gpa, io, "zig-out/ref_image21/cmp/ablation_vae_only.ppm", rgba_from_comfy_lat, h_lat * 16, w_lat * 16);
        } else |err| if (err != error.FileNotFound) return err;
    } else |err| if (err != error.FileNotFound) return err;

    const vram_end = try usedVramMiB();
    const cold_total = te_ms + dit_load_ms + dit_sample_cold_ms + vae_cold_ms;
    const warm_resident_total = dit_sample_warm_ms + vae_warm_ms;
    std.debug.print(
        "[image_gen] E2E 1024x1024 COLD (0 MiB rest): TE={d:.0} ms + DiT(load={d:.0} ms + 6steps={d:.0} ms) + VAE={d:.0} ms = {d:.0} ms total\n",
        .{ te_ms, dit_load_ms, dit_sample_cold_ms, vae_cold_ms, cold_total },
    );
    std.debug.print(
        "[image_gen] E2E 1024x1024 WARM (resident):   DiT(6steps)={d:.0} ms ({d:.0} ms/step) + VAE(pinned)={d:.0} ms = {d:.0} ms total | end_VRAM_delta={d:.2} MiB -> {s}\n",
        .{ dit_sample_warm_ms, dit_sample_warm_ms / 6.0, vae_warm_ms, warm_resident_total, vram_end - vram_base, out_ppm },
    );
    try testing.expect(vram_end - vram_base < 256.0);
}

test "#176 Multi-LoRA GPU bit-exact + #177 official 8-step Turbo 2048x2048 / 2752x1536 & denoise 0.32" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const lora_a = "/home/vsidot/probe/ComfyUI/models/loras/qwen21/grainscape_qwen21.safetensors";
    const lora_b = "/home/vsidot/probe/ComfyUI/models/loras/qwen21/lenovo_qwen21.safetensors";

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.debug.print("ctx.destroy failed: {t}\n", .{err});

    var fns = try image_gen.KernelFns.load(kernel_image);
    defer fns.unload();

    const vram_base = try usedVramMiB();
    var enc = try image_gen.Qwen3VlEncoder.open(gpa, io, te_path);
    defer enc.deinit(gpa);
    var cond = try enc.encodeTokens(gpa, io, &fns, &prompt_tokens, .{ .crop_system_turn = true }, null);
    defer cond.deinit(gpa);

    var dit = try image_gen.QwenImage21Dit.open(gpa, io, dit_path);
    defer dit.deinit(gpa);

    // -------------------------------------------------------------------------
    // 1. #176 Multi-LoRA GPU bit-exact checks at 256x256 (k_splits=1, 100% deterministic!)
    // -------------------------------------------------------------------------
    {
        const n256 = try gpa.alloc(f32, 16 * 16 * 64);
        defer gpa.free(n256);
        fillGaussian(n256, 176);

        const lat_none = blk: {
            var s = try dit.loadSession(io, &fns);
            defer s.deinit();
            break :blk try s.sample(gpa, n256, 16, 16, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
                .steps = 2,
                .schedule_mode = .turbo,
            }, null);
        };
        defer gpa.free(lat_none);

        // Two LoRAs at strength 0 -> bit-identical to none!
        const lat_zero = blk: {
            const specs = [_]image_gen.lora.Spec{
                .{ .path = lora_a, .strength = 0.0 },
                .{ .path = lora_b, .strength = 0.0 },
            };
            var s = try dit.loadSessionWithLoras(gpa, io, &fns, &specs);
            defer s.deinit();
            break :blk try s.sample(gpa, n256, 16, 16, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
                .steps = 2,
                .schedule_mode = .turbo,
            }, null);
        };
        defer gpa.free(lat_zero);
        try testing.expectEqualSlices(f32, lat_none, lat_zero);

        // Legacy single loadSessionWithLora == loadSessionWithLoras([A]) bit-for-bit!
        const lat_single_old = blk: {
            var s = try dit.loadSessionWithLora(gpa, io, &fns, .{ .path = lora_a, .strength = 0.6 });
            defer s.deinit();
            break :blk try s.sample(gpa, n256, 16, 16, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
                .steps = 2,
                .schedule_mode = .turbo,
            }, null);
        };
        defer gpa.free(lat_single_old);

        const lat_single_new = blk: {
            const specs = [_]image_gen.lora.Spec{.{ .path = lora_a, .strength = 0.6 }};
            var s = try dit.loadSessionWithLoras(gpa, io, &fns, &specs);
            defer s.deinit();
            break :blk try s.sample(gpa, n256, 16, 16, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
                .steps = 2,
                .schedule_mode = .turbo,
            }, null);
        };
        defer gpa.free(lat_single_new);
        try testing.expectEqualSlices(f32, lat_single_old, lat_single_new);

        // A then B == B then A bit-for-bit!
        const lat_ab = blk: {
            const specs = [_]image_gen.lora.Spec{
                .{ .path = lora_a, .strength = 0.6 },
                .{ .path = lora_b, .strength = 0.4 },
            };
            var s = try dit.loadSessionWithLoras(gpa, io, &fns, &specs);
            defer s.deinit();
            break :blk try s.sample(gpa, n256, 16, 16, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
                .steps = 2,
                .schedule_mode = .turbo,
            }, null);
        };
        defer gpa.free(lat_ab);

        const lat_ba = blk: {
            const specs = [_]image_gen.lora.Spec{
                .{ .path = lora_b, .strength = 0.4 },
                .{ .path = lora_a, .strength = 0.6 },
            };
            var s = try dit.loadSessionWithLoras(gpa, io, &fns, &specs);
            defer s.deinit();
            break :blk try s.sample(gpa, n256, 16, 16, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
                .steps = 2,
                .schedule_mode = .turbo,
            }, null);
        };
        defer gpa.free(lat_ba);
        try testing.expectEqualSlices(f32, lat_ab, lat_ba);
        try testing.expect(!std.mem.eql(f32, lat_none, lat_ab));
        std.debug.print("\n[Qwen2.1 #176 Multi-LoRA GPU] 2x strength=0 == none (bit-exact) | legacy==list[1] (bit-exact) | A+B == B+A (bit-exact)\n", .{});
    }

    // -------------------------------------------------------------------------
    // 2. #177 Official 8-step Turbo schedule: denoise 0.32 closeness + 2048x2048 & 2752x1536 VRAM/timing
    // -------------------------------------------------------------------------
    var vae = try image_gen.QwenImage21Vae.open(gpa, io, vae_path);
    defer vae.deinit(gpa);

    // 2a. denoise 0.32 closeness check: official Turbo starting-sigma vs legacy 6-step shift 0.69
    {
        const n1k = try gpa.alloc(f32, 64 * 64 * 64);
        defer gpa.free(n1k);
        fillGaussian(n1k, 17701);
        const n_pol = try gpa.alloc(f32, 64 * 64 * 64);
        defer gpa.free(n_pol);
        fillGaussian(n_pol, 17702);

        var sess = try dit.loadSession(io, &fns);
        defer sess.deinit();
        const base_lat = try sess.sample(gpa, n1k, 64, 64, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
            .steps = 8,
            .schedule_mode = .turbo,
        }, null);
        defer gpa.free(base_lat);

        const noises = [_][]const f32{n_pol};
        const old_b = try sess.sampleBatch(gpa, &noises, base_lat, 64, 64, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
            .steps = 6,
            .shift = 0.69,
            .denoise = 0.32,
            .schedule_mode = .legacy_shift,
        }, null);
        defer gpa.free(old_b);
        defer gpa.free(old_b[0]);

        const new_b = try sess.sampleBatch(gpa, &noises, base_lat, 64, 64, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
            .steps = 8,
            .denoise = 0.32,
            .schedule_mode = .turbo,
        }, null);
        defer gpa.free(new_b);
        defer gpa.free(new_b[0]);

        const m_old = cosine(old_b[0], base_lat);
        const m_new = cosine(new_b[0], base_lat);
        std.debug.print("[Qwen2.1 #177 denoise=0.32] old(6step shift 0.69) mae={d:.4} cos={d:.5} | new(8step turbo start-sigma) mae={d:.4} cos={d:.5}\n", .{
            m_old.mae,
            m_old.cos,
            m_new.mae,
            m_new.cos,
        });
        try testing.expect(m_new.mae <= m_old.mae + 0.05);
        try testing.expect(m_new.cos >= m_old.cos - 0.01);
    }

    // 2b. Official 2048x2048 (1:1) and 2752x1536 (16:9) full 8-step Turbo + RGBA VAE under 22 GiB VRAM!
    const sizes = [_]struct { label: []const u8, w: u32, h: u32, out: []const u8 }{
        .{ .label = "1:1 2048x2048", .w = 2048, .h = 2048, .out = "zig-out/ref_image21/e2e_177_2048x2048.png" },
        .{ .label = "16:9 2752x1536", .w = 2752, .h = 1536, .out = "zig-out/ref_image21/e2e_177_2752x1536.png" },
    };
    for (sizes) |sz| {
        const hl = sz.h / 16;
        const wl = sz.w / 16;
        const nz = try gpa.alloc(f32, @as(usize, hl) * wl * 64);
        defer gpa.free(nz);
        fillGaussian(nz, 21);

        const t0 = std.Io.Timestamp.now(io, .awake);
        var peak_vram: f64 = 0.0;
        const lat = blk: {
            var s = try dit.loadSession(io, &fns);
            defer s.deinit();
            const l = try s.sample(gpa, nz, hl, wl, cond.hidden, cond.n_tokens, &.{}, &.{}, .{
                .steps = 8,
                .schedule_mode = .turbo,
            }, null);
            peak_vram = @max(peak_vram, try usedVramMiB());
            break :blk l;
        };
        defer gpa.free(lat);
        const t1 = std.Io.Timestamp.now(io, .awake);
        for (0..@as(usize, hl) * wl) |pix| {
            const base = pix * 64;
            for (0..64) |c| lat[base + c] = lat[base + c] * image_gen.vae.latents_std[c] + image_gen.vae.latents_mean[c];
        }
        const rgba = try vae.decode(gpa, io, &fns, lat, hl, wl, null);
        defer gpa.free(rgba);
        const t2 = std.Io.Timestamp.now(io, .awake);
        const png_b = try image_gen.png.encodeFromRgbaF32(gpa, rgba, sz.w, sz.h, .rgb);
        defer gpa.free(png_b);
        const f = try std.Io.Dir.cwd().createFile(io, sz.out, .{});
        defer f.close(io);
        try f.writePositionalAll(io, png_b, 0);

        const dit_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
        const vae_ms = @as(f64, @floatFromInt(t1.durationTo(t2).nanoseconds)) / 1e6;
        const est_vae_mib = @as(f64, @floatFromInt(vae.estimateDecodeVramBytes(hl, wl))) / (1024.0 * 1024.0);
        std.debug.print("[Qwen2.1 #177 {s}] 8-step Turbo DiT={d:.0} ms + VAE={d:.0} ms | DiT_peak={d:.0} MiB | VAE_est={d:.0} MiB -> {s}\n", .{
            sz.label,
            dit_ms,
            vae_ms,
            peak_vram,
            est_vae_mib,
            sz.out,
        });
    }
    const vram_end = try usedVramMiB();
    try testing.expect(vram_end - vram_base < 256.0);
}

fn buildDuskSky4MpPng(gpa: std.mem.Allocator, w: u32, h: u32) ![]u8 {
    // Smooth twilight dusk gradient at top + dark mountain silhouette & warm sunset glow at bottom.
    const rgba = try gpa.alloc(f32, @as(usize, w) * h * 4);
    defer gpa.free(rgba);
    const wf: f32 = @floatFromInt(w);
    const hf: f32 = @floatFromInt(h);
    for (0..h) |y| {
        const ty: f32 = @as(f32, @floatFromInt(y)) / hf;
        // Dusk sky: deep indigo at top -> dusty violet -> muted rose near horizon.
        const sky_r = 0.09 + 0.36 * std.math.pow(f32, ty, 2.2);
        const sky_g = 0.11 + 0.16 * std.math.pow(f32, ty, 1.8);
        const sky_b = 0.28 + 0.14 * (1.0 - @abs(ty - 0.55) * 1.4);
        for (0..w) |x| {
            const tx: f32 = @as(f32, @floatFromInt(x)) / wf;
            const ridge = 0.72 + 0.08 * @sin(tx * 7.5 + 0.4) + 0.04 * @cos(tx * 19.0);
            const idx = (y * w + x) * 4;
            if (ty > ridge) {
                // Dark foreground hills.
                rgba[idx + 0] = 0.04 * 2.0 - 1.0;
                rgba[idx + 1] = 0.05 * 2.0 - 1.0;
                rgba[idx + 2] = 0.09 * 2.0 - 1.0;
            } else {
                rgba[idx + 0] = std.math.clamp(sky_r, 0.0, 1.0) * 2.0 - 1.0;
                rgba[idx + 1] = std.math.clamp(sky_g, 0.0, 1.0) * 2.0 - 1.0;
                rgba[idx + 2] = std.math.clamp(sky_b, 0.0, 1.0) * 2.0 - 1.0;
            }
            rgba[idx + 3] = 1.0;
        }
    }
    return image_gen.png.encodeFromRgbaF32(gpa, rgba, w, h, .rgb);
}

fn inspectRegionOutput(
    src_rgb: []const u8,
    out_rgb: []const u8,
    w: u32,
    h: u32,
    pb: image_gen.region.PixelBox,
) struct { outside_diffs: usize, inside_mean_diff: f64, border_mean_jump: f64, border_max_jump: u8 } {
    var outside_diffs: usize = 0;
    var inside_sum: f64 = 0.0;
    var inside_cnt: usize = 0;
    for (0..h) |y| {
        const in_y = y >= pb.y0 and y < pb.y1;
        for (0..w) |x| {
            const in_x = x >= pb.x0 and x < pb.x1;
            const i = (y * w + x) * 3;
            const d0: i32 = @as(i32, out_rgb[i + 0]) - @as(i32, src_rgb[i + 0]);
            const d1: i32 = @as(i32, out_rgb[i + 1]) - @as(i32, src_rgb[i + 1]);
            const d2: i32 = @as(i32, out_rgb[i + 2]) - @as(i32, src_rgb[i + 2]);
            if (in_x and in_y) {
                inside_sum += @as(f64, @floatFromInt(@abs(d0) + @abs(d1) + @abs(d2)));
                inside_cnt += 3;
            } else if (d0 != 0 or d1 != 0 or d2 != 0) {
                outside_diffs += 1;
            }
        }
    }
    // Measure 1-px seam jump across all 4 region edges (just inside vs just outside).
    var jump_sum: f64 = 0.0;
    var jump_cnt: usize = 0;
    var max_jump: u8 = 0;
    const sample_pair = struct {
        fn add(a: []const u8, b: []const u8, sum: *f64, cnt: *usize, mx: *u8) void {
            for (0..3) |c| {
                const d: u8 = @intCast(@abs(@as(i32, a[c]) - @as(i32, b[c])));
                sum.* += @floatFromInt(d);
                cnt.* += 1;
                if (d > mx.*) mx.* = d;
            }
        }
    }.add;
    if (pb.y0 > 0) {
        for (pb.x0..pb.x1) |x| {
            const idx_in = (@as(usize, pb.y0) * w + x) * 3;
            const idx_out = (@as(usize, pb.y0 - 1) * w + x) * 3;
            sample_pair(out_rgb[idx_in..][0..3], out_rgb[idx_out..][0..3], &jump_sum, &jump_cnt, &max_jump);
        }
    }
    if (pb.y1 < h) {
        for (pb.x0..pb.x1) |x| {
            const idx_in = (@as(usize, pb.y1 - 1) * w + x) * 3;
            const idx_out = (@as(usize, pb.y1) * w + x) * 3;
            sample_pair(out_rgb[idx_in..][0..3], out_rgb[idx_out..][0..3], &jump_sum, &jump_cnt, &max_jump);
        }
    }
    if (pb.x0 > 0) {
        for (pb.y0..pb.y1) |y| {
            const idx_in = (y * w + pb.x0) * 3;
            const idx_out = (y * w + (pb.x0 - 1)) * 3;
            sample_pair(out_rgb[idx_in..][0..3], out_rgb[idx_out..][0..3], &jump_sum, &jump_cnt, &max_jump);
        }
    }
    if (pb.x1 < w) {
        for (pb.y0..pb.y1) |y| {
            const idx_in = (y * w + (pb.x1 - 1)) * 3;
            const idx_out = (y * w + pb.x1) * 3;
            sample_pair(out_rgb[idx_in..][0..3], out_rgb[idx_out..][0..3], &jump_sum, &jump_cnt, &max_jump);
        }
    }
    return .{
        .outside_diffs = outside_diffs,
        .inside_mean_diff = if (inside_cnt > 0) inside_sum / @as(f64, @floatFromInt(inside_cnt)) else 0.0,
        .border_mean_jump = if (jump_cnt > 0) jump_sum / @as(f64, @floatFromInt(jump_cnt)) else 0.0,
        .border_max_jump = max_jump,
    };
}

test "#182 cropped 4MP region edit A/B + #183 multi-LoRA grow_hold stability" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tok_dir = "/home/vsidot/probe/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
    const lora_a = "/home/vsidot/probe/ComfyUI/models/loras/qwen21/grainscape_qwen21.safetensors";
    const lora_b = "/home/vsidot/probe/ComfyUI/models/loras/qwen21/lenovo_qwen21.safetensors";

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.debug.print("ctx.destroy failed: {t}\n", .{err});

    const vram_base = try usedVramMiB();

    // Track VramHooks grow_hold lifecycle and peak stage requests (#183).
    const HookSpy = struct {
        hold_active: bool = false,
        hold_sets: u32 = 0,
        hold_clears: u32 = 0,
        acquires_while_held: u32 = 0,
        acquires_outside_hold: u32 = 0,
        max_need_bytes: u64 = 0,
        peak_vram_mib: f64 = 0.0,

        fn acquire(raw: *anyopaque, need: u64) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.hold_active) self.acquires_while_held += 1 else self.acquires_outside_hold += 1;
            if (need > self.max_need_bytes) self.max_need_bytes = need;
            if (usedVramMiB()) |m| {
                if (m > self.peak_vram_mib) self.peak_vram_mib = m;
            } else |_| {
                // Best-effort peak VRAM sampling.
            }
            return true;
        }
        fn release(raw: *anyopaque, _: bool) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (usedVramMiB()) |m| {
                if (m > self.peak_vram_mib) self.peak_vram_mib = m;
            } else |_| {
                // Best-effort peak VRAM sampling.
            }
        }
        fn setGrowHold(raw: *anyopaque, hold: bool) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (hold) {
                self.hold_sets += 1;
                self.hold_active = true;
            } else {
                self.hold_clears += 1;
                self.hold_active = false;
            }
        }
        fn available(_: *anyopaque) u64 {
            return 22 * 1024 * 1024 * 1024;
        }
        fn asHook(self: *@This()) cuda.transfer.ResourceHook {
            return .{
                .ctx = self,
                .acquireFn = acquire,
                .releaseFn = release,
                .maxAvailableBytesFn = available,
                .setGrowHoldFn = setGrowHold,
            };
        }
    };
    var spy: HookSpy = .{};

    var pipe = try image_gen.QwenImage21Pipeline.open(gpa, io, kernel_image, .{
        .te_path = te_path,
        .dit_path = dit_path,
        .vae_path = vae_path,
        .tokenizer_dir = tok_dir,
        .vram_hooks = spy.asHook(),
    });
    defer pipe.deinit(gpa);

    // 1. #182: 4 MP (2528x1696) dusk sky region edit [80, 550, 400, 900], A/B global_ref=false vs true.
    const w: u32 = 2528;
    const h: u32 = 1696;
    const reg: image_gen.region.Region = .{ .y0 = 80, .x0 = 550, .y1 = 400, .x1 = 900 };
    const pb = reg.toPixelBox(w, h);
    const src_png = try buildDuskSky4MpPng(gpa, w, h);
    defer gpa.free(src_png);
    var src_rgb = try vision.image.decode(gpa, src_png);
    defer src_rgb.deinit(gpa);

    const PreviewSpy = struct {
        gpa: std.mem.Allocator,
        count: u32 = 0,
        last_w: u32 = 0,
        last_h: u32 = 0,
        last_png: ?[]u8 = null,
        peak_vram_mib: f64 = 0.0,
        fn onStep(raw: *anyopaque, ev: image_gen.StepEvent) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (usedVramMiB()) |m| {
                if (m > self.peak_vram_mib) self.peak_vram_mib = m;
            } else |_| {
                // Best-effort peak VRAM sampling.
            }
            var p = image_gen.preview.renderLinearPreviewPng(self.gpa, .qwen21, ev) catch return;
            self.count += 1;
            self.last_w = p.width;
            self.last_h = p.height;
            if (self.last_png) |old| self.gpa.free(old);
            self.last_png = p.png_bytes;
            p.png_bytes = &.{};
        }
        fn deinit(self: *@This()) void {
            if (self.last_png) |b| self.gpa.free(b);
        }
    };

    const refs = [_][]const u8{src_png};
    {
        spy = .{};
        var pspy: PreviewSpy = .{ .gpa = gpa };
        defer pspy.deinit();
        const obs: image_gen.StepObserver = .{ .ctx = &pspy, .onStepFn = PreviewSpy.onStep };

        const t0 = std.Io.Timestamp.now(io, .awake);
        var res = try pipe.generate(gpa, io, .{
            .prompt = "add a glowing golden crescent moon in the dusk sky",
            .width = w,
            .height = h,
            .seed = 18242,
            .steps = 8,
            .ref_images = &refs,
            .region = reg,
            .observer = obs,
        });
        defer res.deinit(gpa);
        const wall_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;

        try testing.expectEqual(@as(u32, 1), spy.hold_sets);
        try testing.expectEqual(@as(u32, 1), spy.hold_clears);
        try testing.expect(!spy.hold_active);
        try testing.expectEqual(@as(u32, 0), spy.acquires_outside_hold);
        try testing.expectEqual(@as(u32, 8), pspy.count);
        // Full-frame proportion preview: 2528/8 = 316, 1696/8 = 212!
        try testing.expectEqual(@as(u32, w / 8), pspy.last_w);
        try testing.expectEqual(@as(u32, h / 8), pspy.last_h);

        var out_rgb = try vision.image.decode(gpa, res.png_bytes);
        defer out_rgb.deinit(gpa);
        try testing.expectEqual(w, out_rgb.width);
        try testing.expectEqual(h, out_rgb.height);

        const stats = inspectRegionOutput(src_rgb.pixels, out_rgb.pixels, w, h, pb);
        const peak_vram = @max(spy.peak_vram_mib, pspy.peak_vram_mib);
        const out_path = "zig-out/ref_image21/e2e_182_dusk_v2.png";
        const f = try std.Io.Dir.cwd().createFile(io, out_path, .{});
        defer f.close(io);
        try f.writePositionalAll(io, res.png_bytes, 0);
        if (pspy.last_png) |pp| {
            const pf = try std.Io.Dir.cwd().createFile(io, "zig-out/ref_image21/e2e_182_dusk_preview.png", .{});
            defer pf.close(io);
            try pf.writePositionalAll(io, pp, 0);
        }
        std.debug.print(
            "\n[#182 4MP dusk cropped] wall={d:.0} ms (TE={d:.0} DiT={d:.0} VAE={d:.0}) | peak_vram={d:.0} MiB (delta={d:.0} MiB) | preview={d}x{d} | outside_diff={d} | inside_mean={d:.2}/255 | border_jump mean={d:.3}/255 max={d}/255 -> {s}\n",
            .{ wall_ms, res.te_ms, res.dit_ms, res.vae_ms, peak_vram, peak_vram - vram_base, pspy.last_w, pspy.last_h, stats.outside_diffs, stats.inside_mean_diff, stats.border_mean_jump, stats.border_max_jump, out_path },
        );
        try testing.expectEqual(@as(usize, 0), stats.outside_diffs);
        try testing.expect(stats.border_mean_jump < 1.0);
        try testing.expect(stats.inside_mean_diff > 1.0);
    }

    // 2. #182 on real 4.23 MP textured scene (`e2e_177_2752x1536.png`) if present!
    if (std.Io.Dir.cwd().openFile(io, "zig-out/ref_image21/e2e_177_2752x1536.png", .{})) |rf| {
        defer rf.close(io);
        const rlen: usize = @intCast(try rf.length(io));
        const rbytes = try gpa.alloc(u8, rlen);
        defer gpa.free(rbytes);
        _ = try rf.readPositionalAll(io, rbytes, 0);
        var rsrc = try vision.image.decode(gpa, rbytes);
        defer rsrc.deinit(gpa);
        const reg2: image_gen.region.Region = .{ .y0 = 100, .x0 = 600, .y1 = 460, .x1 = 940 };
        const pb2 = reg2.toPixelBox(rsrc.width, rsrc.height);
        const refs2 = [_][]const u8{rbytes};
        const t0 = std.Io.Timestamp.now(io, .awake);
        var res = try pipe.generate(gpa, io, .{
            .prompt = "add a small glowing ringed planet in the background",
            .width = rsrc.width,
            .height = rsrc.height,
            .seed = 18299,
            .steps = 8,
            .ref_images = &refs2,
            .region = reg2,
        });
        defer res.deinit(gpa);
        const wall_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
        var out_rgb = try vision.image.decode(gpa, res.png_bytes);
        defer out_rgb.deinit(gpa);
        const stats = inspectRegionOutput(rsrc.pixels, out_rgb.pixels, rsrc.width, rsrc.height, pb2);
        const out_path = "zig-out/ref_image21/e2e_182_scene_v2.png";
        const f = try std.Io.Dir.cwd().createFile(io, out_path, .{});
        defer f.close(io);
        try f.writePositionalAll(io, res.png_bytes, 0);
        std.debug.print(
            "[#182 4.2MP scene cropped] wall={d:.0} ms (DiT={d:.0}) | outside_diff={d} | inside_mean={d:.2}/255 | border_jump mean={d:.3}/255 max={d}/255 -> {s}\n",
            .{ wall_ms, res.dit_ms, stats.outside_diffs, stats.inside_mean_diff, stats.border_mean_jump, stats.border_max_jump, out_path },
        );
        try testing.expectEqual(@as(usize, 0), stats.outside_diffs);
    } else |_| {
        // Optional local scene fixture not present; dusk-sky test above already validated #182.
    }

    // 3. #183: 1728x1152 multi-LoRA run verifying grow_hold + LoRA VRAM reservation + 0 MiB leak.
    spy = .{};
    const lspecs = [_]image_gen.lora.Spec{
        .{ .path = lora_a, .strength = 0.6 },
        .{ .path = lora_b, .strength = 0.4 },
    };
    const lora_est = try image_gen.lora.estimateVramMany(gpa, io, &lspecs);
    var res_lora = try pipe.generate(gpa, io, .{
        .prompt = "cinematic street portrait at dusk, warm film grain",
        .width = 1728,
        .height = 1152,
        .seed = 18301,
        .steps = 8,
        .loras = &lspecs,
    });
    defer res_lora.deinit(gpa);
    const vram_end = try usedVramMiB();
    std.debug.print(
        "[#183 1728x1152 2xLoRA] TE={d:.0} DiT={d:.0} VAE={d:.0} ms | lora_est={d:.1} MiB (max_rank_pad={d}) | max_reserved={d:.0} MiB | end_delta={d:.1} MiB\n",
        .{
            res_lora.te_ms,
            res_lora.dit_ms,
            res_lora.vae_ms,
            @as(f64, @floatFromInt(lora_est.weight_bytes)) / (1024.0 * 1024.0),
            lora_est.max_rank_pad,
            @as(f64, @floatFromInt(spy.max_need_bytes)) / (1024.0 * 1024.0),
            vram_end - vram_base,
        },
    );
    try testing.expectEqual(@as(u32, 1), spy.hold_sets);
    try testing.expectEqual(@as(u32, 1), spy.hold_clears);
    try testing.expect(!spy.hold_active);
    try testing.expectEqual(@as(u32, 0), spy.acquires_outside_hold);
    try testing.expect(lora_est.weight_bytes > 50 * 1024 * 1024);
    try testing.expect(vram_end - vram_base < 256.0);
}

test "Ticket #187: Qwen-Image-2.1 Base CFG (guidance 1 bit-exact, 2-pass timing, 4/8/40 steps, LoRA, cancel mid-2nd-pass)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const base_dit_path = "/home/vsidot/probe/ComfyUI/models/diffusion_models/qwen_image_2.1_int8_convrot.safetensors";
    const tok_dir = "/home/vsidot/probe/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
    const lora_4step = "/home/vsidot/probe/ComfyUI/models/loras/qwen21/Qwen-Image-2.1-viggle-turbo-4step-lora-r64.safetensors";

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.debug.print("ctx.destroy failed: {t}\n", .{err});

    const vram_base = try usedVramMiB();

    // 0. Turbo pipeline refuses guidance > 1.0 cleanly.
    {
        var turbo = try image_gen.AutoPipeline.open(gpa, io, kernel_image, .{
            .dit_path = dit_path,
            .te_path = te_path,
            .vae_path = vae_path,
            .tokenizer_dir = tok_dir,
        });
        defer turbo.deinit(gpa);
        try testing.expectEqualStrings("qwen-image-2.1-turbo", turbo.backend().model_name);
        try testing.expectError(error.InvalidGuidance, turbo.backend().generate(gpa, io, .{
            .prompt = "a red apple on a wooden desk",
            .width = 512,
            .height = 512,
            .steps = 8,
            .guidance = 2.5,
        }));
    }

    // Open Qwen-Image-2.1 Base (`0 MiB` VRAM at rest, auto-named `"qwen-image-2.1"`).
    var base = try image_gen.AutoPipeline.open(gpa, io, kernel_image, .{
        .dit_path = base_dit_path,
        .te_path = te_path,
        .vae_path = vae_path,
        .tokenizer_dir = tok_dir,
    });
    defer base.deinit(gpa);
    const b = base.backend();
    try testing.expectEqualStrings("qwen-image-2.1", b.model_name);
    try testing.expectEqual(@as(u32, 40), b.meta.steps.default);
    try testing.expect(b.meta.guidance.supportsTwoPass());

    // 1. guidance=1.0 vs default (null -> 1.0): bit-exact at 256x256 (s_kv <= 256 -> k_splits == 1, no atomicAdd race)!
    var r_def_256 = try b.generate(gpa, io, .{
        .prompt = "a ceramic coffee mug on a sunny oak table",
        .width = 256,
        .height = 256,
        .steps = 4,
        .seed = 18700,
    });
    defer r_def_256.deinit(gpa);
    var r_g1_256 = try b.generate(gpa, io, .{
        .prompt = "a ceramic coffee mug on a sunny oak table",
        .width = 256,
        .height = 256,
        .steps = 4,
        .guidance = 1.0,
        .seed = 18700,
    });
    defer r_g1_256.deinit(gpa);
    try testing.expectEqual(@as(u32, 4), r_def_256.steps);
    try testing.expectApproxEqAbs(@as(f32, 1.0), r_def_256.guidance, 1e-6);
    try testing.expectEqualSlices(u8, r_def_256.png_bytes, r_g1_256.png_bytes);

    // 2. guidance=1.0 vs guidance=2.5 (two passes per step) at 512x512 (8 steps) with negative_prompt:
    var r_g1 = try b.generate(gpa, io, .{
        .prompt = "a ceramic coffee mug on a sunny oak table, studio photo",
        .width = 512,
        .height = 512,
        .steps = 8,
        .guidance = 1.0,
        .seed = 18701,
    });
    defer r_g1.deinit(gpa);
    try testing.expectEqual(@as(u32, 8), r_g1.steps);
    try testing.expectApproxEqAbs(@as(f32, 1.0), r_g1.guidance, 1e-6);

    var r_cfg = try b.generate(gpa, io, .{
        .prompt = "a ceramic coffee mug on a sunny oak table, studio photo",
        .negative_prompt = "blurry, monochrome, low contrast",
        .width = 512,
        .height = 512,
        .steps = 8,
        .guidance = 2.5,
        .seed = 18701,
    });
    defer r_cfg.deinit(gpa);
    try testing.expectEqual(@as(u32, 8), r_cfg.steps);
    try testing.expectApproxEqAbs(@as(f32, 2.5), r_cfg.guidance, 1e-6);

    var rgb_g1 = try vision.image.decode(gpa, r_g1.png_bytes);
    defer rgb_g1.deinit(gpa);
    var rgb_cfg = try vision.image.decode(gpa, r_cfg.png_bytes);
    defer rgb_cfg.deinit(gpa);
    var sum_abs: f64 = 0.0;
    for (rgb_g1.pixels, rgb_cfg.pixels) |p1, p2| {
        sum_abs += @abs(@as(f64, @floatFromInt(p1)) - @as(f64, @floatFromInt(p2)));
    }
    const mean_diff = sum_abs / @as(f64, @floatFromInt(rgb_g1.pixels.len));
    std.debug.print(
        "\n[#187 CFG 512x512 8-step] g=1.0 DiT={d:.0} ms | g=2.5 DiT={d:.0} ms ({d:.2}x) | mean_rgb_diff={d:.2}/255\n",
        .{ r_g1.dit_ms, r_cfg.dit_ms, r_cfg.dit_ms / @max(r_g1.dit_ms, 1.0), mean_diff },
    );
    try testing.expect(mean_diff > 2.0);
    try testing.expect(r_cfg.dit_ms > r_g1.dit_ms * 1.25);

    // 3. 4-step (with 4-step LoRA) and 40-step Base drawings!
    const lspecs = [_]image_gen.lora.Spec{.{ .path = lora_4step, .strength = 1.0 }};
    var r_4 = try b.generate(gpa, io, .{
        .prompt = "a ceramic coffee mug on a sunny oak table, studio photo",
        .width = 512,
        .height = 512,
        .steps = 4,
        .seed = 18702,
        .loras = &lspecs,
    });
    defer r_4.deinit(gpa);
    try testing.expectEqual(@as(u32, 4), r_4.steps);

    var r_40 = try b.generate(gpa, io, .{
        .prompt = "a ceramic coffee mug on a sunny oak table, studio photo",
        .width = 512,
        .height = 512,
        .steps = 40,
        .seed = 18703,
    });
    defer r_40.deinit(gpa);
    try testing.expectEqual(@as(u32, 40), r_40.steps);
    std.debug.print(
        "[#187 4/40 steps 512x512] 4-step+LoRA DiT={d:.0} ms | 40-step Base DiT={d:.0} ms\n",
        .{ r_4.dit_ms, r_40.dit_ms },
    );

    // 4. Cooperative cancel mid-2nd-pass during CFG (`guidance=2.5`, 8 steps).
    var cancel_flag = std.atomic.Value(bool).init(false);
    const CancelTrigger = struct {
        flag: *std.atomic.Value(bool),
        step1_done: std.atomic.Value(bool) = .init(false),
        fn onStep(raw: *anyopaque, ev: image_gen.StepEvent) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (ev.step >= 1) self.step1_done.store(true, .release);
        }
        fn worker(self: *@This(), w_io: std.Io, delay_ms: u64) void {
            while (!self.step1_done.load(.acquire)) {
                w_io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch return;
            }
            // Wait ~60% of a 2-pass step so cancel lands inside step 2's 2nd (uncond) pass!
            w_io.sleep(std.Io.Duration.fromMilliseconds(@intCast(delay_ms)), .awake) catch return;
            self.flag.store(true, .release);
        }
    };
    var trig: CancelTrigger = .{ .flag = &cancel_flag };
    const step_ms_est: u64 = @max(@as(u64, 50), @as(u64, @intFromFloat((r_cfg.dit_ms / 8.0) * 0.6)));
    var thr = try std.Thread.spawn(.{}, CancelTrigger.worker, .{ &trig, io, step_ms_est });
    const t_c0 = std.Io.Timestamp.now(io, .awake);
    const cancel_res = b.generate(gpa, io, .{
        .prompt = "a ceramic coffee mug on a sunny oak table, studio photo",
        .negative_prompt = "blurry, monochrome, low contrast",
        .width = 512,
        .height = 512,
        .steps = 8,
        .guidance = 2.5,
        .seed = 18704,
        .cancel_flag = &cancel_flag,
        .observer = .{ .ctx = &trig, .onStepFn = CancelTrigger.onStep },
    });
    const cancel_ms = @as(f64, @floatFromInt(t_c0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
    trig.step1_done.store(true, .release);
    thr.join();
    try testing.expectError(error.Cancelled, cancel_res);

    const vram_end = try usedVramMiB();
    std.debug.print(
        "[#187 cancel mid-2nd-pass] cancelled cleanly in {d:.0} ms (delay={d} ms) | VRAM_end_delta={d:.1} MiB\n",
        .{ cancel_ms, step_ms_est, vram_end - vram_base },
    );
    try testing.expect(vram_end - vram_base < 256.0);
}
