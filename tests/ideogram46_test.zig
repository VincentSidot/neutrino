//! GPU validation harness for Ideogram 4.6 components (`#83` Lot 5b):
//! 1. Pure INT8 FlashAttention `d_head = 256` (`flashAttnInt8Imma256`) vs CPU FP32 SDPA
//! 2. `Qwen3VlEncoder` 13-layer tap (`[seq, 53248]`) vs ComfyUI `Ideogram4TEModel`
//! 3. `Flux2Vae` decode & encode vs ComfyUI `flux2-vae.safetensors` (+ 1024x1024 timing & 0 MiB leak)

const std = @import("std");
const cuda = @import("cuda");
const image_gen = @import("image_gen");
const tokenizer = @import("tokenizer");

const kernel_image: [:0]const u8 = @embedFile("image_gen_kernel_image");

const te_path = "/home/vsidot/probe/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors";
const vae_path = "/home/vsidot/probe/ComfyUI/models/vae/flux2-vae.safetensors";
const dit_path = "/home/vsidot/probe/ComfyUI/models/diffusion_models/ideogram_4.6_int8_convrot.safetensors";
const tok_dir = "/home/vsidot/probe/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
const ref_dir = "zig-out/ref_ideogram46";

test "Ideogram 4.6 FA256, 13-layer TE, and Flux2 VAE match ComfyUI" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.warn("ctx destroy failed: {t}", .{err});

    var fns = try image_gen.KernelFns.load(kernel_image);
    defer fns.unload();

    // 1. Validate `flashAttnInt8Imma256` against exact CPU FP32 attention
    try testFlashAttn256(gpa, &fns);

    // 2. Validate `Qwen3VlEncoder` 13-layer tap vs ComfyUI `Ideogram4TEModel`
    try testIdeogram4Te(gpa, io, &fns);

    // 3. Validate `Flux2Vae` decode & encode vs ComfyUI + 1024x1024 bench
    try testFlux2Vae(gpa, io, &fns);

    // 4. Validate `Ideogram46Dit` 1-step T2I & Edit parity + 1024x1024 12-step E2E PNG!
    try testIdeogram46Dit(gpa, io, &fns);

    // 5. Validate `#186` LoKr GPU kernels + Ideogram 4.6 Realism Engine LoKr parity vs ComfyUI + 1024x1024 E2E!
    try testLokrKernelsAndIdeogramParity(gpa, io, &fns);

    std.debug.print("IDEOGRAM 4.6 FULL STACK (FA256 + TE + FLUX2 VAE + 34L DiT T2I/EDIT + E2E + #186 LOKR) ALL PASSED!\n", .{});
}

fn testFlashAttn256(gpa: std.mem.Allocator, fns: *const image_gen.KernelFns) !void {
    const s_q: u32 = 137;
    const s_kv: u32 = 199;
    const n_head: u32 = 4;
    const d: u32 = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, d));

    const q = try gpa.alloc(f32, s_q * n_head * d);
    defer gpa.free(q);
    const k = try gpa.alloc(f32, s_kv * n_head * d);
    defer gpa.free(k);
    const v = try gpa.alloc(f32, s_kv * n_head * d);
    defer gpa.free(v);
    var st: u32 = 0x1234_5678;
    for (q) |*x| {
        st = st *% 1664525 +% 1013904223;
        x.* = (@as(f32, @floatFromInt(st >> 8)) / 16777216.0 - 0.5) * 2.0;
    }
    for (k) |*x| {
        st = st *% 1664525 +% 1013904223;
        x.* = (@as(f32, @floatFromInt(st >> 8)) / 16777216.0 - 0.5) * 2.0 + 0.3;
    }
    for (v) |*x| {
        st = st *% 1664525 +% 1013904223;
        x.* = (@as(f32, @floatFromInt(st >> 8)) / 16777216.0 - 0.5) * 2.0;
    }

    const q_dev = try cuda.memory.alloc(q.len * 4);
    defer cuda.memory.free(q_dev) catch |err| std.log.warn("free failed: {t}", .{err});
    const k_dev = try cuda.memory.alloc(k.len * 4);
    defer cuda.memory.free(k_dev) catch |err| std.log.warn("free failed: {t}", .{err});
    const v_dev = try cuda.memory.alloc(v.len * 4);
    defer cuda.memory.free(v_dev) catch |err| std.log.warn("free failed: {t}", .{err});
    const out_dev = try cuda.memory.alloc(q.len * 4);
    defer cuda.memory.free(out_dev) catch |err| std.log.warn("free failed: {t}", .{err});
    const sc = image_gen.KernelFns.AttnScratch.initForDim(s_q, s_kv, n_head, d);
    const sc_dev = try cuda.memory.alloc(sc.total_bytes);
    defer cuda.memory.free(sc_dev) catch |err| std.log.warn("free failed: {t}", .{err});

    try cuda.memory.copyHtoD(q_dev, std.mem.sliceAsBytes(q));
    try cuda.memory.copyHtoD(k_dev, std.mem.sliceAsBytes(k));
    try cuda.memory.copyHtoD(v_dev, std.mem.sliceAsBytes(v));

    try fns.launchFlashAttnInt8Dim256(q_dev, k_dev, v_dev, sc_dev, sc, out_dev, s_q, s_kv, n_head, scale, false, 0, null);
    try cuda.Context.synchronize();

    const got = try gpa.alloc(f32, q.len);
    defer gpa.free(got);
    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(got), out_dev);

    // Exact CPU reference
    const ref = try gpa.alloc(f32, q.len);
    defer gpa.free(ref);
    const probs = try gpa.alloc(f32, s_kv);
    defer gpa.free(probs);
    for (0..n_head) |h| {
        for (0..s_q) |qi| {
            var mmax: f32 = -1e30;
            for (0..s_kv) |ki| {
                var dot: f32 = 0.0;
                for (0..d) |di| {
                    dot += q[(qi * n_head + h) * d + di] * k[(ki * n_head + h) * d + di];
                }
                probs[ki] = dot * scale;
                if (probs[ki] > mmax) mmax = probs[ki];
            }
            var sum: f32 = 0.0;
            for (0..s_kv) |ki| {
                probs[ki] = @exp(probs[ki] - mmax);
                sum += probs[ki];
            }
            for (0..d) |di| {
                var acc: f32 = 0.0;
                for (0..s_kv) |ki| acc += probs[ki] * v[(ki * n_head + h) * d + di];
                ref[(qi * n_head + h) * d + di] = acc / sum;
            }
        }
    }

    const cos = cosineSim(got, ref);
    std.debug.print("[FA256] s_q={d} s_kv={d} H={d} D=256: cos={d:.6}\n", .{ s_q, s_kv, n_head, cos });
    if (cos < 0.999) return error.AttentionParityFailed;
}

fn testIdeogram4Te(gpa: std.mem.Allocator, io: std.Io, fns: *const image_gen.KernelFns) !void {
    const prompt = "A studio portrait photo of a fluffy ginger cat sitting on a wooden desk in warm afternoon sunlight, sharp focus, 85mm lens";
    var tok = try tokenizer.Tokenizer.fromHfDir(gpa, io, tok_dir);
    defer tok.deinit();

    const templated = try std.mem.concat(gpa, u8, &.{ "<|im_start|>user\n", prompt, "<|im_end|>\n<|im_start|>assistant\n" });
    defer gpa.free(templated);
    const ids = try tok.encode(gpa, templated, true);
    defer gpa.free(ids);

    const ref_cond = try loadNpyF32(gpa, io, ref_dir ++ "/te_cond.npy");
    defer gpa.free(ref_cond);

    const vram_before = try vramUsedMib();
    var te = try image_gen.Qwen3VlEncoder.open(gpa, io, te_path);
    defer te.deinit(gpa);

    const t0 = std.Io.Timestamp.now(io, .awake);
    var res = try te.encodeTokens(gpa, io, fns, ids, .{
        .crop_system_turn = false,
        .tap_layers = &image_gen.qwen3vl.ideogram4_tap_layers,
    }, null);
    defer res.deinit(gpa);
    const t1 = std.Io.Timestamp.now(io, .awake);
    const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
    const vram_after = try vramUsedMib();

    const cos = cosineSim(res.hidden, ref_cond);
    std.debug.print("[TE Ideogram4 13-tap] tokens={d} dim={d} time={d:.1} ms cos={d:.6} vram_delta={d:.2} MiB\n", .{
        res.n_tokens,
        res.hidden_dim,
        ms,
        cos,
        vram_after - vram_before,
    });
    if (res.hidden.len != ref_cond.len or cos < 0.995) return error.TeParityFailed;
    // Global `cuMemGetInfo` includes desktop compositor jitter (Hyprland/Sunshine ~16-32 MiB); any real leak is >= 256 MiB.
    if (vram_after - vram_before > 256.0) return error.VramLeak;
}

fn testFlux2Vae(gpa: std.mem.Allocator, io: std.Io, fns: *const image_gen.KernelFns) !void {
    const z_in = try loadNpyF32(gpa, io, ref_dir ++ "/vae_z_in.npy");
    defer gpa.free(z_in);
    const img_ref = try loadNpyF32(gpa, io, ref_dir ++ "/vae_img_out.npy");
    defer gpa.free(img_ref);
    const z_enc_ref = try loadNpyF32(gpa, io, ref_dir ++ "/vae_z_enc.npy");
    defer gpa.free(z_enc_ref);

    const vram_before = try vramUsedMib();
    var vae = try image_gen.Flux2Vae.open(gpa, io, vae_path);
    defer vae.deinit();

    const img_got = try vae.decode(gpa, io, fns, z_in, 16, 16, null);
    defer gpa.free(img_got);
    const dec_cos = cosineSim(img_got, img_ref);
    const dec_psnr = psnr01(img_got, img_ref);

    const z_enc_got = try vae.encode(gpa, io, fns, img_ref, 256, 256, null);
    defer gpa.free(z_enc_got);
    const enc_cos = cosineSim(z_enc_got, z_enc_ref);

    // 1024x1024 warm decode timing
    const z_1024 = try gpa.alloc(f32, 128 * 64 * 64);
    defer gpa.free(z_1024);
    @memset(z_1024, 0.0);
    const t0 = std.Io.Timestamp.now(io, .awake);
    const img_1024 = try vae.decode(gpa, io, fns, z_1024, 64, 64, null);
    defer gpa.free(img_1024);
    const t1 = std.Io.Timestamp.now(io, .awake);
    const ms_1024 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
    const vram_after = try vramUsedMib();

    std.debug.print("[Flux2 VAE] dec256 cos={d:.6} PSNR={d:.2} dB | enc256 cos={d:.6} | dec1024={d:.1} ms | vram_delta={d:.2} MiB\n", .{
        dec_cos,
        dec_psnr,
        enc_cos,
        ms_1024,
        vram_after - vram_before,
    });
    if (dec_cos < 0.9999 or dec_psnr < 48.0 or enc_cos < 0.9999) return error.VaeParityFailed;
    // Global `cuMemGetInfo` includes desktop compositor jitter (Hyprland/Sunshine ~16-32 MiB); any real leak is >= 256 MiB.
    if (vram_after - vram_before > 256.0) return error.VramLeak;
}

fn testIdeogram46Dit(gpa: std.mem.Allocator, io: std.Io, fns: *const image_gen.KernelFns) !void {
    const cond_ref = try loadNpyF32(gpa, io, ref_dir ++ "/te_cond.npy");
    defer gpa.free(cond_ref);
    const x_in = try loadNpyF32(gpa, io, ref_dir ++ "/dit_x_in.npy");
    defer gpa.free(x_in);
    const out_t2i_ref = try loadNpyF32(gpa, io, ref_dir ++ "/dit_out_t2i.npy");
    defer gpa.free(out_t2i_ref);
    const out_edit_ref = try loadNpyF32(gpa, io, ref_dir ++ "/dit_out_edit.npy");
    defer gpa.free(out_edit_ref);
    const ref_proc = try loadNpyF32(gpa, io, ref_dir ++ "/dit_ref_proc.npy");
    defer gpa.free(ref_proc);

    const n_tokens: u32 = @intCast(cond_ref.len / image_gen.ideogram46.llm_features_dim);
    const sigma0: f32 = 0.9998769760131836;

    const vram_before = try vramUsedMib();
    var dit = try image_gen.Ideogram46Dit.open(gpa, io, dit_path);
    defer dit.deinit(gpa);

    // 4a. 1-step T2I parity against ComfyUI
    const got_t2i = try dit.forwardStepOnce(gpa, io, fns, x_in, 16, 16, sigma0, cond_ref, n_tokens, &.{}, null);
    defer gpa.free(got_t2i);
    const cos_t2i = cosineSim(got_t2i, out_t2i_ref);

    // 4b. 1-step Edit parity against ComfyUI (1 reference latent, trailing 3 assistant tokens dropped!)
    const refs = [_]image_gen.ideogram46.RefLatent{.{ .data = ref_proc, .h_lat = 16, .w_lat = 16 }};
    const got_edit = try dit.forwardStepOnce(gpa, io, fns, x_in, 16, 16, sigma0, cond_ref, n_tokens, &refs, null);
    defer gpa.free(got_edit);
    const cos_edit = cosineSim(got_edit, out_edit_ref);

    // 4c. Full 1024x1024 12-step E2E T2I generation -> save PNG for visual inspection!
    const noise = try gpa.alloc(f32, 128 * 64 * 64);
    defer gpa.free(noise);
    fillGaussian(noise, 42);

    const t0 = std.Io.Timestamp.now(io, .awake);
    const lat = try dit.sample(gpa, io, fns, noise, 64, 64, cond_ref, n_tokens, &.{}, .{ .steps = 12 }, null);
    defer gpa.free(lat);
    const t1 = std.Io.Timestamp.now(io, .awake);
    const dit_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    image_gen.ideogram46.processLatentOut(lat, 64, 64);

    var vae = try image_gen.Flux2Vae.open(gpa, io, vae_path);
    defer vae.deinit();
    const t2 = std.Io.Timestamp.now(io, .awake);
    const rgb = try vae.decode(gpa, io, fns, lat, 64, 64, null);
    defer gpa.free(rgb);
    const t3 = std.Io.Timestamp.now(io, .awake);
    const vae_ms = @as(f64, @floatFromInt(t2.durationTo(t3).nanoseconds)) / 1e6;

    const png_bytes = try image_gen.png.encodeFromRgb01F32(gpa, rgb, 1024, 1024);
    defer gpa.free(png_bytes);
    const f = try std.Io.Dir.cwd().createFile(io, ref_dir ++ "/e2e_1024.png", .{});
    defer f.close(io);
    try f.writePositionalAll(io, png_bytes, 0);

    const vram_after = try vramUsedMib();
    std.debug.print("[Ideogram 4.6 DiT] 1-step T2I cos={d:.6} | 1-step Edit cos={d:.6} | 1024x1024 12-step DiT={d:.1} ms ({d:.1} ms/step) + VAE={d:.1} ms | vram_delta={d:.2} MiB\n", .{
        cos_t2i,
        cos_edit,
        dit_ms,
        dit_ms / 12.0,
        vae_ms,
        vram_after - vram_before,
    });
    if (cos_t2i < 0.995 or cos_edit < 0.995) return error.DitParityFailed;
    // Global `cuMemGetInfo` includes desktop compositor jitter (Hyprland/Sunshine ~16-32 MiB); any real leak is >= 256 MiB.
    if (vram_after - vram_before > 256.0) return error.VramLeak;

    // 4d. #95 TaylorSeer opt-in forecasting verification (calibrated `balanced` preset vs exact 12-step reference).
    const ts0 = std.Io.Timestamp.now(io, .awake);
    const ts_lat = try dit.sample(gpa, io, fns, noise, 64, 64, cond_ref, n_tokens, &.{}, .{
        .steps = 12,
        .taylorseer = image_gen.taylorseer.Config.balanced,
    }, null);
    defer gpa.free(ts_lat);
    const ts1 = std.Io.Timestamp.now(io, .awake);
    const ts_dit_ms = @as(f64, @floatFromInt(ts0.durationTo(ts1).nanoseconds)) / 1e6;

    image_gen.ideogram46.processLatentOut(ts_lat, 64, 64);
    const lat_cos = cosineSim(ts_lat, lat);

    const ts_rgb = try vae.decode(gpa, io, fns, ts_lat, 64, 64, null);
    defer gpa.free(ts_rgb);
    const ts_psnr = psnr01(ts_rgb, rgb);
    const ts_ssim = ssim01Rgb(ts_rgb, rgb, 1024, 1024);
    const ts_speedup = dit_ms / ts_dit_ms;
    const vram_final = try vramUsedMib();
    std.debug.print("[TaylorSeer balanced] DiT={d:.1} ms ({d:.2}x) | lat_cos={d:.5} | PSNR={d:.2} dB | SSIM={d:.4} | vram_delta={d:.2} MiB\n", .{
        ts_dit_ms,
        ts_speedup,
        lat_cos,
        ts_psnr,
        ts_ssim,
        vram_final - vram_before,
    });
    if (ts_speedup < 1.35 or lat_cos < 0.88 or ts_ssim < 0.85 or ts_psnr < 22.0) return error.TaylorSeerRegression;
    if (vram_final - vram_before > 256.0) return error.VramLeak;

    // 4e. #96 DiCache opt-in shallow-probe adaptive caching comparison (T2I 1024x1024: balanced + fast vs Exact & TaylorSeer).
    try benchDiCachePreset(
        gpa,
        io,
        fns,
        &dit,
        &vae,
        noise,
        cond_ref,
        n_tokens,
        &.{},
        lat,
        rgb,
        dit_ms,
        vram_before,
        "T2I DiCache balanced",
        image_gen.dicache.Config.balanced,
        ref_dir ++ "/e2e_1024_dicache_balanced.png",
    );
    try benchDiCachePreset(
        gpa,
        io,
        fns,
        &dit,
        &vae,
        noise,
        cond_ref,
        n_tokens,
        &.{},
        lat,
        rgb,
        dit_ms,
        vram_before,
        "T2I DiCache fast",
        image_gen.dicache.Config.fast,
        ref_dir ++ "/e2e_1024_dicache_fast.png",
    );

    // 4f. #96 Multi-ref Edit 1024x1024 comparison: Exact 12-step vs TaylorSeer #95 vs DiCache #96!
    const ed0 = std.Io.Timestamp.now(io, .awake);
    const edit_lat = try dit.sample(gpa, io, fns, noise, 64, 64, cond_ref, n_tokens, &refs, .{ .steps = 12 }, null);
    defer gpa.free(edit_lat);
    const ed1 = std.Io.Timestamp.now(io, .awake);
    const edit_dit_ms = @as(f64, @floatFromInt(ed0.durationTo(ed1).nanoseconds)) / 1e6;
    image_gen.ideogram46.processLatentOut(edit_lat, 64, 64);
    const edit_rgb = try vae.decode(gpa, io, fns, edit_lat, 64, 64, null);
    defer gpa.free(edit_rgb);
    std.debug.print("[Edit Exact 12-step] DiT={d:.1} ms ({d:.1} ms/step)\n", .{ edit_dit_ms, edit_dit_ms / 12.0 });

    const ed_ts0 = std.Io.Timestamp.now(io, .awake);
    const edit_ts_lat = try dit.sample(gpa, io, fns, noise, 64, 64, cond_ref, n_tokens, &refs, .{
        .steps = 12,
        .taylorseer = image_gen.taylorseer.Config.balanced,
    }, null);
    defer gpa.free(edit_ts_lat);
    const ed_ts1 = std.Io.Timestamp.now(io, .awake);
    const edit_ts_ms = @as(f64, @floatFromInt(ed_ts0.durationTo(ed_ts1).nanoseconds)) / 1e6;
    image_gen.ideogram46.processLatentOut(edit_ts_lat, 64, 64);
    const edit_ts_rgb = try vae.decode(gpa, io, fns, edit_ts_lat, 64, 64, null);
    defer gpa.free(edit_ts_rgb);
    std.debug.print("[Edit TaylorSeer balanced] DiT={d:.1} ms ({d:.2}x) | lat_cos={d:.5} | PSNR={d:.2} dB | SSIM={d:.4}\n", .{
        edit_ts_ms,
        edit_dit_ms / edit_ts_ms,
        cosineSim(edit_ts_lat, edit_lat),
        psnr01(edit_ts_rgb, edit_rgb),
        ssim01Rgb(edit_ts_rgb, edit_rgb, 1024, 1024),
    });

    try benchDiCachePreset(
        gpa,
        io,
        fns,
        &dit,
        &vae,
        noise,
        cond_ref,
        n_tokens,
        &refs,
        edit_lat,
        edit_rgb,
        edit_dit_ms,
        vram_before,
        "Edit DiCache balanced",
        image_gen.dicache.Config.balanced,
        ref_dir ++ "/e2e_1024_edit_dicache_balanced.png",
    );

    // 4g. #170 Bit-exact StepObserver check + #171 live x0 linear preview check + mid-denoise cancel check (0 MiB leak).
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
                var dec = image_gen.preview.renderLinearPreviewPng(self.gpa, .ideogram46, ev) catch {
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
                    if (ev.step == 1 or ev.step == 6 or ev.step == 12) {
                        var pbuf: [96]u8 = undefined;
                        if (std.mem.print(&pbuf, ref_dir ++ "/preview_step{d}.png", .{ev.step})) |ppath| {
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
    // Deterministic 256x256 (s_kv <= 256 -> k_splits = 1, zero atomicAdd race): prove 100% bit-exact GPU output.
    const small_noise = try gpa.alloc(f32, 128 * 16 * 16);
    defer gpa.free(small_noise);
    fillGaussian(small_noise, 170);
    const small_base = try dit.sample(gpa, io, fns, small_noise, 16, 16, cond_ref, n_tokens, &.{}, .{ .steps = 4 }, null);
    defer gpa.free(small_base);
    var obs_small: ObsCtx = .{ .gpa = gpa, .io = io };
    const small_obs = try dit.sample(gpa, io, fns, small_noise, 16, 16, cond_ref, n_tokens, &.{}, .{
        .steps = 4,
        .observer = .{ .ctx = &obs_small, .onStepFn = ObsCtx.onStep },
    }, null);
    defer gpa.free(small_obs);
    if (obs_small.steps_seen != 4) return error.UnexpectedStepCount;
    if (!std.mem.eql(f32, small_base, small_obs)) return error.ObserverNotBitExact;
    std.debug.print("[Ideogram46 #170 StepObserver 256x256] bit-exact 4/4 steps\n", .{});

    var obs_exact: ObsCtx = .{ .gpa = gpa, .io = io, .render_previews = true };
    const vram_pre_preview = try vramUsedMib();
    const obs_t0 = std.Io.Timestamp.now(io, .awake);
    const obs_lat = try dit.sample(gpa, io, fns, noise, 64, 64, cond_ref, n_tokens, &.{}, .{
        .steps = 12,
        .observer = .{ .ctx = &obs_exact, .onStepFn = ObsCtx.onStep },
    }, null);
    defer gpa.free(obs_lat);
    const obs_t1 = std.Io.Timestamp.now(io, .awake);
    const vram_post_preview = try vramUsedMib();
    const obs_ms = @as(f64, @floatFromInt(obs_t0.durationTo(obs_t1).nanoseconds)) / 1e6;
    const preview_ms = @as(f64, @floatFromInt(obs_exact.preview_total_ns)) / 1e6;
    const preview_pct = (preview_ms / dit_ms) * 100.0;
    image_gen.ideogram46.processLatentOut(obs_lat, 64, 64);
    if (obs_exact.steps_seen != 12) return error.UnexpectedStepCount;
    if (obs_exact.preview_err or obs_exact.preview_ok != 12) return error.PreviewRenderFailed;
    if (preview_pct >= 2.0) return error.PreviewTooSlow;
    if (vram_post_preview - vram_pre_preview > 256.0) return error.VramLeak;
    const obs_cos = cosineSim(obs_lat, lat);
    const obs_rgb = try vae.decode(gpa, io, fns, obs_lat, 64, 64, null);
    defer gpa.free(obs_rgb);
    const obs_psnr = psnr01(obs_rgb, rgb);
    const obs_ssim = ssim01Rgb(obs_rgb, rgb, 1024, 1024);
    std.debug.print("[Ideogram46 #170/#171 Observer+Preview 1024x1024] 12/12 steps | cos={d:.6} PSNR={d:.2} dB SSIM={d:.4} | obs={d:.1} ms vs base={d:.1} ms | preview_cpu={d:.2} ms ({d:.2} ms/step, {d:.2}%)\n", .{
        obs_cos,
        obs_psnr,
        obs_ssim,
        obs_ms,
        dit_ms,
        preview_ms,
        preview_ms / 12.0,
        preview_pct,
    });
    if (obs_cos < 0.90 or obs_ssim < 0.85) return error.ObserverNotBitExact;

    var cancel_flag = std.atomic.Value(bool).init(false);
    var obs_cancel: ObsCtx = .{ .gpa = gpa, .io = io, .cancel_at_step = 3, .cancel_flag = &cancel_flag };
    if (dit.sample(gpa, io, fns, noise, 64, 64, cond_ref, n_tokens, &.{}, .{
        .steps = 12,
        .observer = .{ .ctx = &obs_cancel, .onStepFn = ObsCtx.onStep },
        .cancel_flag = &cancel_flag,
    }, null)) |unexpected| {
        gpa.free(unexpected);
        return error.ExpectedCancelled;
    } else |err| {
        if (err != error.Cancelled) return err;
    }
    if (obs_cancel.steps_seen != 3) return error.UnexpectedStepCount;
    const vram_after_cancel = try vramUsedMib();
    std.debug.print("[Ideogram46 #170 Cancel] aborted cleanly at step {d}/12 | vram_delta={d:.2} MiB\n", .{
        obs_cancel.steps_seen,
        vram_after_cancel - vram_before,
    });
    if (vram_after_cancel - vram_before > 256.0) return error.VramLeak;

    // 4h. #172 Region-limited image edit check: outside feathered region 100% bit-identical to source.
    {
        const img_w: u32 = 1024;
        const img_h: u32 = 1024;
        const n_pix_reg: usize = @as(usize, img_w) * img_h;
        const src_rgb_u8 = try gpa.alloc(u8, n_pix_reg * 3);
        defer gpa.free(src_rgb_u8);
        for (0..n_pix_reg * 3) |i| {
            const v = std.math.clamp(rgb[i], 0.0, 1.0);
            src_rgb_u8[i] = @intFromFloat(@round(v * 255.0));
        }
        const base_lat = try vae.encode(gpa, io, fns, rgb, img_h, img_w, null);
        defer gpa.free(base_lat);
        image_gen.ideogram46.processLatentIn(base_lat, 64, 64);

        const reg_noise = try gpa.alloc(f32, 128 * 64 * 64);
        defer gpa.free(reg_noise);
        fillGaussian(reg_noise, 17202);
        const reg = image_gen.Region{ .y0 = 250, .x0 = 250, .y1 = 750, .x1 = 750, .feather = 16 };
        const noises_reg = [_][]const f32{reg_noise};
        const batch_reg = try dit.sampleBatch(gpa, io, fns, &noises_reg, base_lat, 64, 64, cond_ref, n_tokens, &.{}, .{
            .steps = 12,
            .denoise = 0.85,
            .region = reg.toLatentBox(img_w, img_h),
        }, null);
        defer gpa.free(batch_reg);
        const reg_lat = batch_reg[0];
        defer gpa.free(reg_lat);
        image_gen.ideogram46.processLatentOut(reg_lat, 64, 64);
        const reg_rgb = try vae.decode(gpa, io, fns, reg_lat, 64, 64, null);
        defer gpa.free(reg_rgb);
        const comp_rgb = try image_gen.region.compositeRgb01F32ToU8(gpa, reg_rgb, src_rgb_u8, img_w, img_h, reg);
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
        if (outside_checked == 0 or outside_diffs != 0) return error.RegionOutsideChanged;
        if (inside_diffs <= 1000) return error.RegionInsideUnchanged;
        const comp_png = try image_gen.png.encodeFromU8(gpa, comp_rgb, img_w, img_h, .rgb);
        defer gpa.free(comp_png);
        const rf = try std.Io.Dir.cwd().createFile(io, ref_dir ++ "/e2e_region_edit.png", .{});
        defer rf.close(io);
        try rf.writePositionalAll(io, comp_png, 0);
        const vram_after_reg = try vramUsedMib();
        std.debug.print("[Ideogram46 #172 RegionEdit] outside={d} px (0 diffs, bit-identical) | inside_changed={d} px | vram_delta={d:.2} MiB\n", .{
            outside_checked,
            inside_diffs,
            vram_after_reg - vram_before,
        });
        if (vram_after_reg - vram_before > 256.0) return error.VramLeak;
    }
}

fn benchDiCachePreset(
    gpa: std.mem.Allocator,
    io: std.Io,
    fns: *const image_gen.KernelFns,
    dit: *const image_gen.Ideogram46Dit,
    vae: *image_gen.Flux2Vae,
    noise: []const f32,
    cond_ref: []const f32,
    n_tokens: u32,
    refs: []const image_gen.ideogram46.RefLatent,
    ref_lat: []const f32,
    ref_rgb: []const f32,
    exact_dit_ms: f64,
    vram_before: f64,
    label: []const u8,
    cfg: image_gen.dicache.Config,
    png_path: []const u8,
) !void {
    const t0 = std.Io.Timestamp.now(io, .awake);
    const dc_lat = try dit.sample(gpa, io, fns, noise, 64, 64, cond_ref, n_tokens, refs, .{
        .steps = 12,
        .dicache = cfg,
    }, null);
    defer gpa.free(dc_lat);
    const t1 = std.Io.Timestamp.now(io, .awake);
    const dc_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    image_gen.ideogram46.processLatentOut(dc_lat, 64, 64);
    const lat_cos = cosineSim(dc_lat, ref_lat);

    const dc_rgb = try vae.decode(gpa, io, fns, dc_lat, 64, 64, null);
    defer gpa.free(dc_rgb);
    const dc_psnr = psnr01(dc_rgb, ref_rgb);
    const dc_ssim = ssim01Rgb(dc_rgb, ref_rgb, 1024, 1024);

    const png_bytes = try image_gen.png.encodeFromRgb01F32(gpa, dc_rgb, 1024, 1024);
    defer gpa.free(png_bytes);
    const out_file = try std.Io.Dir.cwd().createFile(io, png_path, .{});
    defer out_file.close(io);
    try out_file.writePositionalAll(io, png_bytes, 0);

    const vram_now = try vramUsedMib();
    std.debug.print("[{s}] DiT={d:.1} ms ({d:.2}x) | lat_cos={d:.5} | PSNR={d:.2} dB | SSIM={d:.4} | vram_delta={d:.2} MiB\n", .{
        label,
        dc_ms,
        exact_dit_ms / dc_ms,
        lat_cos,
        dc_psnr,
        dc_ssim,
        vram_now - vram_before,
    });
    if (lat_cos < 0.85 or dc_ssim < 0.80) return error.DiCacheRegression;
    if (vram_now - vram_before > 256.0) return error.VramLeak;
}

fn fillGaussian(out: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var i: usize = 0;
    while (i < out.len) : (i += 2) {
        const v1 = @max(rng.float(f64), 1e-12);
        const v2 = rng.float(f64);
        const r = @sqrt(-2.0 * @log(v1));
        const theta = 2.0 * std.math.pi * v2;
        out[i] = @floatCast(r * @cos(theta));
        if (i + 1 < out.len) out[i + 1] = @floatCast(r * @sin(theta));
    }
}

fn loadNpyF32(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    const raw = try gpa.alloc(u8, @intCast(st.size));
    defer gpa.free(raw);
    _ = try file.readPositionalAll(io, raw, 0);
    if (raw.len < 10 or !std.mem.eql(u8, raw[0..6], "\x93NUMPY")) return error.InvalidNpy;
    const hdr_len: usize = std.mem.readInt(u16, raw[8..10], .little);
    const data = raw[10 + hdr_len ..];
    const out = try gpa.alloc(f32, data.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), data);
    return out;
}

fn cosineSim(a: []const f32, b: []const f32) f64 {
    const n = @min(a.len, b.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (0..n) |i| {
        const x: f64 = a[i];
        const y: f64 = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
}

fn psnr01(a: []const f32, b: []const f32) f64 {
    var mse: f64 = 0;
    for (0..a.len) |i| {
        const d: f64 = @as(f64, a[i]) - @as(f64, b[i]);
        mse += d * d;
    }
    mse /= @as(f64, @floatFromInt(a.len));
    if (mse <= 1e-12) return 99.0;
    return -10.0 * std.math.log10(mse);
}

fn ssim01Rgb(a: []const f32, b: []const f32, width: usize, height: usize) f64 {
    // Standard Wang et al. (2004) 8x8 windowed SSIM averaged over 3 RGB channels on [0, 1].
    const c1: f64 = 0.01 * 0.01;
    const c2: f64 = 0.03 * 0.03;
    const win: usize = 8;
    const bx_n = width / win;
    const by_n = height / win;
    var sum_ssim: f64 = 0;
    var count: usize = 0;
    for (0..by_n) |by| {
        for (0..bx_n) |bx| {
            for (0..3) |ch| {
                var mu_a: f64 = 0;
                var mu_b: f64 = 0;
                for (0..win) |dy| {
                    const y = by * win + dy;
                    for (0..win) |dx| {
                        const x = bx * win + dx;
                        const idx = (y * width + x) * 3 + ch;
                        mu_a += a[idx];
                        mu_b += b[idx];
                    }
                }
                const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(win * win));
                mu_a *= inv_n;
                mu_b *= inv_n;
                var var_a: f64 = 0;
                var var_b: f64 = 0;
                var cov: f64 = 0;
                for (0..win) |dy| {
                    const y = by * win + dy;
                    for (0..win) |dx| {
                        const x = bx * win + dx;
                        const idx = (y * width + x) * 3 + ch;
                        const da = @as(f64, a[idx]) - mu_a;
                        const db = @as(f64, b[idx]) - mu_b;
                        var_a += da * da;
                        var_b += db * db;
                        cov += da * db;
                    }
                }
                var_a *= inv_n;
                var_b *= inv_n;
                cov *= inv_n;
                const num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2);
                const den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2);
                sum_ssim += num / den;
                count += 1;
            }
        }
    }
    return sum_ssim / @as(f64, @floatFromInt(count));
}

fn vramUsedMib() !f64 {
    const info = try cuda.memInfo();
    return @as(f64, @floatFromInt(info.total - info.free)) / (1024.0 * 1024.0);
}

fn testLokrKernelsAndIdeogramParity(gpa: std.mem.Allocator, io: std.Io, fns: *const image_gen.KernelFns) !void {
    const lokr_path = "/home/vsidot/probe/ComfyUI/models/loras/ideogram46/Realism_Engine_Ideogram_4_6_V1.safetensors";

    // A. Unit-test `ditDequantInvConvrot256` + `launchDitLokrDelta` (full + factorized, epilogue 0 & 1) vs CPU!
    {
        const n_rows: u32 = 5;
        const p1: u32 = 4;
        const q1: u32 = 4;
        const p2: u32 = 32;
        const q2: u32 = 64; // K = 256 (1 ConvRot group, q2 % 16 == 0)
        const r2: u32 = 8;
        const r2_pad: u32 = 16;
        const k_dim: u32 = q1 * q2;
        const m_cols: u32 = p1 * p2;
        const prefix_len: u32 = 2;
        const scale: f32 = 0.75;

        var prng = std.Random.DefaultPrng.init(0x186_6900);
        const rng = prng.random();

        const x_cpu = try gpa.alloc(f32, n_rows * k_dim);
        defer gpa.free(x_cpu);
        for (x_cpu) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;

        // 1. Verify `convrot256_quant_i8` -> `ditDequantInvConvrot256` roundtrip matches x_cpu (`cos > 0.9999`)!
        const x_dev = try cuda.memory.alloc(x_cpu.len * 4);
        defer cuda.memory.free(x_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const xq_dev = try cuda.memory.alloc(x_cpu.len);
        defer cuda.memory.free(xq_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const xs_dev = try cuda.memory.alloc(n_rows * 4);
        defer cuda.memory.free(xs_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const xrt_dev = try cuda.memory.alloc(x_cpu.len * 4);
        defer cuda.memory.free(xrt_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        try cuda.memory.copyHtoD(x_dev, std.mem.sliceAsBytes(x_cpu));
        try cuda.launch(fns.convrot256_quant_i8, .{ .grid = .{ .x = n_rows }, .block = .{ .x = 256 } }, .{ x_dev, xq_dev, xs_dev, k_dim });
        try fns.launchDequantInvConvrot256(xq_dev, xs_dev, xrt_dev, n_rows, k_dim, null);
        try cuda.Context.synchronize();
        const x_rt = try gpa.alloc(f32, x_cpu.len);
        defer gpa.free(x_rt);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(x_rt), xrt_dev);
        const rt_cos = cosineSim(x_cpu, x_rt);
        std.debug.print("[#186 GPU] ditDequantInvConvrot256 roundtrip cos={d:.6}\n", .{rt_cos});
        if (rt_cos < 0.999) return error.LokrKernelMismatch;

        // 2. Verify `launchDitLokrDelta` full-matrix + factorized + gated epilogue=1 vs dense CPU kron(w1, w2)!
        var w1: [p1 * q1]f32 = undefined;
        for (&w1) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
        const w2_a = try gpa.alloc(f32, p2 * r2);
        defer gpa.free(w2_a);
        for (w2_a) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
        const w2_b = try gpa.alloc(f32, r2 * q2);
        defer gpa.free(w2_b);
        for (w2_b) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
        const w2_full = try gpa.alloc(f32, p2 * q2);
        defer gpa.free(w2_full);
        for (0..p2) |i| {
            for (0..q2) |j| {
                var s: f32 = 0.0;
                for (0..r2) |k| s += w2_a[i * r2 + k] * w2_b[k * q2 + j];
                w2_full[i * q2 + j] = s;
            }
        }
        const w2_bf16 = try gpa.alloc(u16, p2 * q2);
        defer gpa.free(w2_bf16);
        for (w2_full, 0..) |v, i| w2_bf16[i] = image_gen.f32ToBf16Bits(v);
        const w2a_pad = try gpa.alloc(u16, p2 * r2_pad);
        defer gpa.free(w2a_pad);
        @memset(w2a_pad, 0);
        for (0..p2) |i| for (0..r2) |k| {
            w2a_pad[i * r2_pad + k] = image_gen.f32ToBf16Bits(w2_a[i * r2 + k]);
        };
        const w2b_pad = try gpa.alloc(u16, r2_pad * q2);
        defer gpa.free(w2b_pad);
        @memset(w2b_pad, 0);
        for (0..r2) |k| for (0..q2) |j| {
            w2b_pad[k * q2 + j] = image_gen.f32ToBf16Bits(w2_b[k * q2 + j]);
        };

        var g_p: [m_cols]f32 = undefined;
        var g_t: [m_cols]f32 = undefined;
        for (0..m_cols) |c| {
            g_p[c] = (rng.float(f32) - 0.5) * 1.6;
            g_t[c] = (rng.float(f32) - 0.5) * 1.6;
        }
        const base_out = try gpa.alloc(f32, n_rows * m_cols);
        defer gpa.free(base_out);
        for (base_out) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;

        const ref_out = try gpa.dupe(f32, base_out);
        defer gpa.free(ref_out);
        for (0..n_rows) |n| {
            const gate = if (n < prefix_len) &g_p else &g_t;
            for (0..p1) |i| {
                for (0..p2) |j| {
                    var acc: f32 = 0.0;
                    for (0..q1) |k| {
                        for (0..q2) |l| {
                            acc += x_cpu[n * k_dim + k * q2 + l] * (w1[i * q1 + k] * w2_full[j * q2 + l]);
                        }
                    }
                    const col = i * p2 + j;
                    ref_out[n * m_cols + col] += scale * gate[col] * acc;
                }
            }
        }

        const w1_dev = try cuda.memory.alloc(w1.len * 4);
        defer cuda.memory.free(w1_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const w2_dev = try cuda.memory.alloc(w2_bf16.len * 2);
        defer cuda.memory.free(w2_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const w2a_dev = try cuda.memory.alloc(w2a_pad.len * 2);
        defer cuda.memory.free(w2a_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const w2b_dev = try cuda.memory.alloc(w2b_pad.len * 2);
        defer cuda.memory.free(w2b_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const gp_dev = try cuda.memory.alloc(g_p.len * 4);
        defer cuda.memory.free(gp_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const gt_dev = try cuda.memory.alloc(g_t.len * 4);
        defer cuda.memory.free(gt_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const h_dev = try cuda.memory.alloc(n_rows * q1 * r2_pad * 4);
        defer cuda.memory.free(h_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const t_dev = try cuda.memory.alloc(n_rows * q1 * p2 * 4);
        defer cuda.memory.free(t_dev) catch |err| std.log.warn("free failed: {t}", .{err});
        const out_dev = try cuda.memory.alloc(base_out.len * 4);
        defer cuda.memory.free(out_dev) catch |err| std.log.warn("free failed: {t}", .{err});

        try cuda.memory.copyHtoD(w1_dev, std.mem.sliceAsBytes(&w1));
        try cuda.memory.copyHtoD(w2_dev, std.mem.sliceAsBytes(w2_bf16));
        try cuda.memory.copyHtoD(w2a_dev, std.mem.sliceAsBytes(w2a_pad));
        try cuda.memory.copyHtoD(w2b_dev, std.mem.sliceAsBytes(w2b_pad));
        try cuda.memory.copyHtoD(gp_dev, std.mem.sliceAsBytes(&g_p));
        try cuda.memory.copyHtoD(gt_dev, std.mem.sliceAsBytes(&g_t));

        // Full-matrix LoKr (gated epilogue = 1)
        try cuda.memory.copyHtoD(out_dev, std.mem.sliceAsBytes(base_out));
        try fns.launchDitLokrDelta(x_dev, w1_dev, w2_dev, 0, h_dev, t_dev, gp_dev, gt_dev, out_dev, n_rows, p1, q1, p2, q2, 0, prefix_len, 1, scale, null);
        try cuda.Context.synchronize();
        const got_full = try gpa.alloc(f32, base_out.len);
        defer gpa.free(got_full);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(got_full), out_dev);
        const cos_full = cosineSim(got_full, ref_out);

        // Factorized LoKr (w2_a @ w2_b, gated epilogue = 1)
        try cuda.memory.copyHtoD(out_dev, std.mem.sliceAsBytes(base_out));
        try fns.launchDitLokrDelta(x_dev, w1_dev, w2b_dev, w2a_dev, h_dev, t_dev, gp_dev, gt_dev, out_dev, n_rows, p1, q1, p2, q2, r2_pad, prefix_len, 1, scale, null);
        try cuda.Context.synchronize();
        const got_fac = try gpa.alloc(f32, base_out.len);
        defer gpa.free(got_fac);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(got_fac), out_dev);
        const cos_fac = cosineSim(got_fac, ref_out);

        std.debug.print("[#186 GPU] launchDitLokrDelta gated epilogue=1: full cos={d:.6} | factorized cos={d:.6}\n", .{ cos_full, cos_fac });
        if (cos_full < 0.999 or cos_fac < 0.999) return error.LokrKernelMismatch;
    }

    // B. Real Ideogram 4.6 34-layer DiT + `Realism_Engine_Ideogram_4_6_V1.safetensors` (`1.12 GiB` LoKr)!
    const vram_before = try vramUsedMib();
    var dit = try image_gen.Ideogram46Dit.open(gpa, io, dit_path);
    defer dit.deinit(gpa);

    const te_cond = try loadNpyF32(gpa, io, ref_dir ++ "/te_cond.npy");
    defer gpa.free(te_cond);
    const n_tokens: u32 = @intCast(te_cond.len / image_gen.ideogram46.llm_features_dim);
    const x_in = try loadNpyF32(gpa, io, ref_dir ++ "/dit_x_in.npy");
    defer gpa.free(x_in);
    const sigma0: f32 = 0.9998766183853149;

    // 1. strength=0.0 bit-exact with no-adapter baseline!
    const out_none = try dit.forwardStepOnceWithLoras(gpa, io, fns, x_in, 16, 16, sigma0, te_cond, n_tokens, &.{}, &.{}, null);
    defer gpa.free(out_none);
    const spec_zero = [_]image_gen.lora.Spec{.{ .path = lokr_path, .strength = 0.0 }};
    const out_zero = try dit.forwardStepOnceWithLoras(gpa, io, fns, x_in, 16, 16, sigma0, te_cond, n_tokens, &.{}, &spec_zero, null);
    defer gpa.free(out_zero);
    if (!std.mem.eql(f32, out_none, out_zero)) return error.LokrZeroNotBitExact;

    // 2. strength=1.0 1-step parity vs ComfyUI golden `dit_out_t2i_lokr.npy`!
    const spec_one = [_]image_gen.lora.Spec{.{ .path = lokr_path, .strength = 1.0 }};
    const out_lokr = try dit.forwardStepOnceWithLoras(gpa, io, fns, x_in, 16, 16, sigma0, te_cond, n_tokens, &.{}, &spec_one, null);
    defer gpa.free(out_lokr);
    const ref_lokr = try loadNpyF32(gpa, io, ref_dir ++ "/dit_out_t2i_lokr.npy");
    defer gpa.free(ref_lokr);
    const cos_comfy = cosineSim(out_lokr, ref_lokr);
    const cos_vs_base = cosineSim(out_lokr, out_none);
    std.debug.print(
        "[#186 Ideogram 4.6 1-step Realism Engine LoKr] vs ComfyUI golden: cos={d:.6} | vs base: cos={d:.6}\n",
        .{ cos_comfy, cos_vs_base },
    );
    if (cos_comfy < 0.99) return error.LokrComfyMismatch;

    // 3. Full 1024x1024 12-step E2E timing & PNG with Realism Engine LoKr + 0 MiB leak!
    const noise_1k = try gpa.alloc(f32, 128 * 64 * 64);
    defer gpa.free(noise_1k);
    fillGaussian(noise_1k, 42);
    const t0 = std.Io.Timestamp.now(io, .awake);
    const lat_lokr = try dit.sample(gpa, io, fns, noise_1k, 64, 64, te_cond, n_tokens, &.{}, .{
        .steps = 12,
        .loras = &spec_one,
    }, null);
    defer gpa.free(lat_lokr);
    const dit_lokr_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;

    image_gen.ideogram46.processLatentOut(lat_lokr, 64, 64);
    var vae = try image_gen.Flux2Vae.open(gpa, io, vae_path);
    defer vae.deinit();
    const rgb_lokr = try vae.decode(gpa, io, fns, lat_lokr, 64, 64, null);
    defer gpa.free(rgb_lokr);
    const png_bytes = try image_gen.png.encodeFromRgb01F32(gpa, rgb_lokr, 1024, 1024);
    defer gpa.free(png_bytes);
    const out_f = try std.Io.Dir.cwd().createFile(io, ref_dir ++ "/e2e_1024_lokr_realism.png", .{});
    defer out_f.close(io);
    try out_f.writePositionalAll(io, png_bytes, 0);

    const vram_after = try vramUsedMib();
    std.debug.print(
        "[#186 Ideogram 4.6 1024x1024 12-step Realism Engine LoKr] DiT+LoKr={d:.1} ms | VRAM_delta={d:.2} MiB -> zig-out/ref_ideogram46/e2e_1024_lokr_realism.png\n",
        .{ dit_lokr_ms, vram_after - vram_before },
    );
    if (vram_after - vram_before > 256.0) return error.VramLeak;
}
