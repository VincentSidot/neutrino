//! Live denoise preview decoding (`x0 = x_next - sigma_next * v`) for SSE streaming (`#171`).
//!
//! Pass 1 (always available, `0 MiB` VRAM, `< 1.5 ms`/step on CPU):
//! - Computes the denoised `x0` estimate directly from each `StepEvent` (`x`, `v`, `sigma_next`),
//!   handling model-specific normalization & layout (`Qwen-Image-2.1` 64-ch NHWC un-normalized via
//!   `vae.latents_std/mean`; `Ideogram 4.6` 128-ch NCHW un-normalized via `ideogram46.latent_scale/shift`).
//! - Applies offline DC-invariant ridge-OLS linear latent-to-2x2-RGB matrices (`preview_tables.zig`,
//!   fitted via `tools/fit_preview_linear.py`: `25.04 dB` val PSNR on Qwen-Image-2.1, `22.01 dB` on
//!   Ideogram 4.6, `<= 1/255` 2x2 subpixel spread at mean latent, `#171`, `#185`) to produce a crisp
//!   mesh-free `128x128` RGB PNG for a `1024x1024` generation.
//!
//! Pass 2 (tiny neural decoders — evaluated in `#171`):
//! - `madebyollin/taef2` (FLUX.2 32-ch, MIT, 10.7 MB) and `vladmandic/MicroDecoder` (Qwen-Image 64-ch)
//!   are optional future accelerators; when their weights are absent or exceed the DiT lease headroom,
//!   `"auto"` and `"tiny"` fall back cleanly to Pass 1 (`linear`) with zero VRAM overhead.

const std = @import("std");
const events = @import("events.zig");
const png = @import("png.zig");
const vae_mod = @import("vae.zig");
const ideogram_mod = @import("ideogram46.zig");
const tables = @import("preview_tables.zig");

const Allocator = std.mem.Allocator;

/// Client-requested preview decoding mode (`"preview"` JSON field on `/v1/images/*`, `#171`).
pub const Mode = enum(u8) {
    none,
    auto,
    linear,
    tiny,

    /// Parses `"none"`, `"auto"`, `"linear"`, or `"tiny"`.
    pub fn parse(raw: []const u8) ?Mode {
        if (std.mem.eql(u8, raw, "none")) return .none;
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        if (std.mem.eql(u8, raw, "linear")) return .linear;
        if (std.mem.eql(u8, raw, "tiny")) return .tiny;
        return null;
    }

    /// Canonical lowercase JSON name.
    pub fn asStr(self: Mode) []const u8 {
        return @tagName(self);
    }

    /// True when live preview decoding is enabled.
    pub fn isEnabled(self: Mode) bool {
        return self != .none;
    }
};

/// Image VAE family selecting the matching `x0` un-normalization and linear RGB table.
pub const Family = enum(u8) {
    qwen21,
    ideogram46,

    /// Resolves a `BackendMeta.family` string to its preview decoder family.
    pub fn fromFamilyName(name: []const u8) ?Family {
        if (std.ascii.eqlIgnoreCase(name, "Qwen-Image-2.1")) return .qwen21;
        if (std.ascii.eqlIgnoreCase(name, "Ideogram-4.6")) return .ideogram46;
        return null;
    }
};

/// Encoded PNG preview payload ready to base64-embed in a `step` SSE event.
pub const DecodedPreview = struct {
    png_bytes: []u8,
    width: u32,
    height: u32,

    /// Frees owned PNG bytes.
    pub fn deinit(self: *DecodedPreview, gpa: Allocator) void {
        gpa.free(self.png_bytes);
        self.* = undefined;
    }
};

/// Adaptive slow-client frame dropper guaranteeing preview encoding/writes never stall denoise (`#171`).
pub const FrameDropper = struct {
    /// Maximum tolerated encode + socket write latency in ms before skipping intermediate frames.
    budget_ms: u64 = 50,
    skip_remaining: u32 = 0,
    backoff_steps: u32 = 0,
    dropped_frames: u32 = 0,

    /// Returns `true` if a preview frame should be rendered for `(step, steps)`.
    /// Always drops intermediate frames while cooling down after a slow write.
    pub fn shouldRender(self: *FrameDropper, step: u32, steps: u32) bool {
        if (step == 1 or step >= steps) {
            self.skip_remaining = 0;
            return true;
        }
        if (self.skip_remaining > 0) {
            self.skip_remaining -= 1;
            self.dropped_frames += 1;
            return false;
        }
        return true;
    }

    /// Feeds measured preview encode + flush latency (`elapsed_ms`) back into the dropper.
    pub fn recordCostMs(self: *FrameDropper, elapsed_ms: u64) void {
        if (elapsed_ms > self.budget_ms) {
            self.backoff_steps = @min(4, self.backoff_steps + 1);
            self.skip_remaining = self.backoff_steps;
        } else {
            self.backoff_steps = 0;
            self.skip_remaining = 0;
        }
    }
};

/// Decodes a `2*w_lat x 2*h_lat` (`128x128` for `1024x1024`) RGB preview PNG directly from
/// `ev.x` and `ev.v` using the `x0 = x_next - sigma_next * v` estimate and Pass 1 linear maps (`#171`).
pub fn renderLinearPreviewPng(
    gpa: Allocator,
    family: Family,
    ev: events.StepEvent,
) error{ OutOfMemory, InvalidDimensions }!DecodedPreview {
    if (ev.h_lat == 0 or ev.w_lat == 0) return error.InvalidDimensions;
    const n_cells: usize = @as(usize, ev.h_lat) * ev.w_lat;
    const out_w: u32 = ev.w_lat * 2;
    const out_h: u32 = ev.h_lat * 2;
    const rgb_u8 = try gpa.alloc(u8, @as(usize, out_w) * out_h * 3);
    defer gpa.free(rgb_u8);

    switch (family) {
        .qwen21 => {
            if (ev.x.len != n_cells * 64 or ev.v.len != n_cells * 64) return error.InvalidDimensions;
            decodeQwen21Cells(ev.x, ev.v, ev.sigma_next, ev.h_lat, ev.w_lat, rgb_u8);
        },
        .ideogram46 => {
            if (ev.x.len != n_cells * 128 or ev.v.len != n_cells * 128) return error.InvalidDimensions;
            decodeIdeogram46Cells(ev.x, ev.v, ev.sigma_next, ev.h_lat, ev.w_lat, rgb_u8);
        },
    }

    const png_bytes = if (ev.region_overlay) |ov| blk: {
        const fw: u32 = ov.full_w / 8;
        const fh: u32 = ov.full_h / 8;
        if (fw == 0 or fh == 0 or ov.src_thumb_rgb.len != @as(usize, fw) * fh * 3) {
            break :blk try png.encodeFromU8(gpa, rgb_u8, out_w, out_h, .rgb);
        }
        const full_rgb = try gpa.dupe(u8, ov.src_thumb_rgb);
        defer gpa.free(full_rgb);
        const cx0: u32 = ov.crop_x0 / 8;
        const cy0: u32 = ov.crop_y0 / 8;
        const rx0: u32 = ov.reg_x0 / 8;
        const ry0: u32 = ov.reg_y0 / 8;
        const rx1: u32 = @min(fw, (ov.reg_x1 + 7) / 8);
        const ry1: u32 = @min(fh, (ov.reg_y1 + 7) / 8);
        for (0..out_h) |dy| {
            const fy: u32 = cy0 + @as(u32, @intCast(dy));
            if (fy < ry0 or fy >= ry1) continue;
            for (0..out_w) |dx| {
                const fx: u32 = cx0 + @as(u32, @intCast(dx));
                if (fx < rx0 or fx >= rx1) continue;
                const sp = (dy * out_w + dx) * 3;
                const dp = (@as(usize, fy) * fw + fx) * 3;
                full_rgb[dp + 0] = rgb_u8[sp + 0];
                full_rgb[dp + 1] = rgb_u8[sp + 1];
                full_rgb[dp + 2] = rgb_u8[sp + 2];
            }
        }
        const encoded = try png.encodeFromU8(gpa, full_rgb, fw, fh, .rgb);
        return .{ .png_bytes = encoded, .width = fw, .height = fh };
    } else try png.encodeFromU8(gpa, rgb_u8, out_w, out_h, .rgb);
    return .{
        .png_bytes = png_bytes,
        .width = out_w,
        .height = out_h,
    };
}

/// Computes `x0` for Qwen-Image-2.1 (NHWC 64-ch) and projects each cell to `2x2` RGB bytes.
pub fn decodeQwen21Cells(
    x: []const f32,
    v: []const f32,
    sigma_next: f32,
    h_lat: u32,
    w_lat: u32,
    rgb_u8: []u8,
) void {
    const out_w: usize = @as(usize, w_lat) * 2;
    var z_unnorm: [64]f32 = undefined;
    for (0..h_lat) |r| {
        for (0..w_lat) |c| {
            const off = (r * w_lat + c) * 64;
            for (0..64) |k| {
                const x0_norm = x[off + k] - sigma_next * v[off + k];
                z_unnorm[k] = x0_norm * vae_mod.latents_std[k] + vae_mod.latents_mean[k];
            }
            for (0..2) |pi| {
                const dst_y = r * 2 + pi;
                for (0..2) |pj| {
                    const dst_x = c * 2 + pj;
                    const sub_base = (pi * 2 + pj) * 3;
                    const dp = (dst_y * out_w + dst_x) * 3;
                    for (0..3) |rgb_c| {
                        const row_idx = sub_base + rgb_c;
                        var acc: f32 = tables.qwen21_b[row_idx];
                        const wrow = &tables.qwen21_w[row_idx];
                        for (0..64) |k| {
                            acc = @mulAdd(f32, wrow[k], z_unnorm[k], acc);
                        }
                        const clamped = std.math.clamp(acc, 0.0, 1.0);
                        rgb_u8[dp + rgb_c] = @intFromFloat(@round(clamped * 255.0));
                    }
                }
            }
        }
    }
}

/// Computes `x0` for Ideogram 4.6 (NCHW 128-ch) and projects each cell to `2x2` RGB bytes.
pub fn decodeIdeogram46Cells(
    x: []const f32,
    v: []const f32,
    sigma_next: f32,
    h_lat: u32,
    w_lat: u32,
    rgb_u8: []u8,
) void {
    const n_pix: usize = @as(usize, h_lat) * w_lat;
    const out_w: usize = @as(usize, w_lat) * 2;
    var z_flux2: [128]f32 = undefined;
    for (0..h_lat) |r| {
        for (0..w_lat) |c| {
            const pix = r * w_lat + c;
            for (0..128) |k| {
                const idx = k * n_pix + pix;
                const x0_ideo = x[idx] - sigma_next * v[idx];
                z_flux2[k] = (x0_ideo - ideogram_mod.latent_shift[k]) / ideogram_mod.latent_scale[k];
            }
            for (0..2) |pi| {
                const dst_y = r * 2 + pi;
                for (0..2) |pj| {
                    const dst_x = c * 2 + pj;
                    const sub_base = (pi * 2 + pj) * 3;
                    const dp = (dst_y * out_w + dst_x) * 3;
                    for (0..3) |rgb_c| {
                        const row_idx = sub_base + rgb_c;
                        var acc: f32 = tables.flux2_b[row_idx];
                        const wrow = &tables.flux2_w[row_idx];
                        for (0..128) |k| {
                            acc = @mulAdd(f32, wrow[k], z_flux2[k], acc);
                        }
                        const clamped = std.math.clamp(acc, 0.0, 1.0);
                        rgb_u8[dp + rgb_c] = @intFromFloat(@round(clamped * 255.0));
                    }
                }
            }
        }
    }
}

// =============================================================================
// Unit tests
// =============================================================================

test "x0 recovery cancels noise identically across sigmas for both Qwen2.1 (NHWC) and Ideogram46 (NCHW) (#171)" {
    const gpa = std.testing.allocator;
    const h_lat: u32 = 4;
    const w_lat: u32 = 4;
    const n_cells: usize = h_lat * w_lat;

    // 1. Qwen-Image-2.1 (64-ch NHWC)
    {
        var x0_true: [n_cells * 64]f32 = undefined;
        var eps: [n_cells * 64]f32 = undefined;
        var v_true: [n_cells * 64]f32 = undefined;
        for (0..x0_true.len) |i| {
            x0_true[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.08;
            eps[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.15;
            v_true[i] = eps[i] - x0_true[i];
        }
        var ref_prev = try renderLinearPreviewPng(gpa, .qwen21, .{
            .image = 0,
            .images = 1,
            .step = 6,
            .steps = 6,
            .sigma_next = 0.0,
            .x = &x0_true,
            .v = &v_true,
            .h_lat = h_lat,
            .w_lat = w_lat,
        });
        defer ref_prev.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 8), ref_prev.width);
        try std.testing.expectEqual(@as(u32, 8), ref_prev.height);
        try std.testing.expectEqualSlices(u8, "\x89PNG\r\n\x1a\n", ref_prev.png_bytes[0..8]);

        for ([_]f32{ 0.25, 0.65, 0.9 }) |sig| {
            var x_sig: [n_cells * 64]f32 = undefined;
            for (0..x_sig.len) |i| x_sig[i] = sig * eps[i] + (1.0 - sig) * x0_true[i];
            var p = try renderLinearPreviewPng(gpa, .qwen21, .{
                .image = 0,
                .images = 1,
                .step = 2,
                .steps = 6,
                .sigma_next = sig,
                .x = &x_sig,
                .v = &v_true,
                .h_lat = h_lat,
                .w_lat = w_lat,
            });
            defer p.deinit(gpa);
            try std.testing.expectEqualSlices(u8, ref_prev.png_bytes, p.png_bytes);
        }
    }

    // 2. Ideogram 4.6 (128-ch NCHW)
    {
        var x0_true: [n_cells * 128]f32 = undefined;
        var eps: [n_cells * 128]f32 = undefined;
        var v_true: [n_cells * 128]f32 = undefined;
        for (0..x0_true.len) |i| {
            x0_true[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.06;
            eps[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.14;
            v_true[i] = eps[i] - x0_true[i];
        }
        var ref_prev = try renderLinearPreviewPng(gpa, .ideogram46, .{
            .image = 0,
            .images = 1,
            .step = 12,
            .steps = 12,
            .sigma_next = 0.0,
            .x = &x0_true,
            .v = &v_true,
            .h_lat = h_lat,
            .w_lat = w_lat,
        });
        defer ref_prev.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 8), ref_prev.width);
        try std.testing.expectEqual(@as(u32, 8), ref_prev.height);

        for ([_]f32{ 0.2, 0.5, 0.85 }) |sig| {
            var x_sig: [n_cells * 128]f32 = undefined;
            for (0..x_sig.len) |i| x_sig[i] = sig * eps[i] + (1.0 - sig) * x0_true[i];
            var p = try renderLinearPreviewPng(gpa, .ideogram46, .{
                .image = 0,
                .images = 1,
                .step = 3,
                .steps = 12,
                .sigma_next = sig,
                .x = &x_sig,
                .v = &v_true,
                .h_lat = h_lat,
                .w_lat = w_lat,
            });
            defer p.deinit(gpa);
            try std.testing.expectEqualSlices(u8, ref_prev.png_bytes, p.png_bytes);
        }
    }
}

test "FrameDropper drops intermediate frames when client writes exceed budget and always renders step 1 & final (#171)" {
    var fd: FrameDropper = .{ .budget_ms = 50 };
    try std.testing.expect(fd.shouldRender(1, 6));
    fd.recordCostMs(80); // slow client write -> skip 1 frame
    try std.testing.expect(!fd.shouldRender(2, 6));
    try std.testing.expectEqual(@as(u32, 1), fd.dropped_frames);
    try std.testing.expect(fd.shouldRender(3, 6));
    fd.recordCostMs(120); // still slow -> skip 2 frames
    try std.testing.expect(!fd.shouldRender(4, 6));
    try std.testing.expect(!fd.shouldRender(5, 6));
    // Final step is always rendered even while cooling down.
    try std.testing.expect(fd.shouldRender(6, 6));
    fd.recordCostMs(5); // fast again -> resets backoff
    try std.testing.expectEqual(@as(u32, 0), fd.backoff_steps);
}

test "2x2 preview subpixels agree within 1 level on mean latent and keep period-2 mesh under 2 levels (#185)" {
    // 1. Mean latent check (`x = 0, v = 0` -> `vae.latents_mean` for Qwen2.1, `-shift/scale` for Ideogram 4.6).
    const h_lat: u32 = 8;
    const w_lat: u32 = 8;
    const out_w: usize = w_lat * 2;
    const out_h: usize = h_lat * 2;
    var rgb_u8: [out_h * out_w * 3]u8 = undefined;

    // Qwen-Image-2.1 on mean latent (`x0_norm = 0`)
    {
        const zeros_q: [h_lat * w_lat * 64]f32 = @splat(0.0);
        decodeQwen21Cells(&zeros_q, &zeros_q, 0.0, h_lat, w_lat, &rgb_u8);
        for (0..3) |c| {
            const p00: i32 = rgb_u8[(0 * out_w + 0) * 3 + c];
            const p01: i32 = rgb_u8[(0 * out_w + 1) * 3 + c];
            const p10: i32 = rgb_u8[(1 * out_w + 0) * 3 + c];
            const p11: i32 = rgb_u8[(1 * out_w + 1) * 3 + c];
            const lo = @min(@min(p00, p01), @min(p10, p11));
            const hi = @max(@max(p00, p01), @max(p10, p11));
            try std.testing.expect(hi - lo <= 1);
        }
        // Bias-only (`z = 0`) agreement across the 4 subpixels
        for (0..3) |c| {
            var lo: f32 = tables.qwen21_b[c];
            var hi: f32 = tables.qwen21_b[c];
            for (1..4) |s| {
                const v = tables.qwen21_b[s * 3 + c];
                lo = @min(lo, v);
                hi = @max(hi, v);
            }
            try std.testing.expect((hi - lo) * 255.0 <= 1.0);
        }
    }

    // Ideogram 4.6 / Flux.2 on mean latent (`x0_ideo = 0`)
    {
        const zeros_f: [h_lat * w_lat * 128]f32 = @splat(0.0);
        decodeIdeogram46Cells(&zeros_f, &zeros_f, 0.0, h_lat, w_lat, &rgb_u8);
        for (0..3) |c| {
            const p00: i32 = rgb_u8[(0 * out_w + 0) * 3 + c];
            const p01: i32 = rgb_u8[(0 * out_w + 1) * 3 + c];
            const p10: i32 = rgb_u8[(1 * out_w + 0) * 3 + c];
            const p11: i32 = rgb_u8[(1 * out_w + 1) * 3 + c];
            const lo = @min(@min(p00, p01), @min(p10, p11));
            const hi = @max(@max(p00, p01), @max(p10, p11));
            try std.testing.expect(hi - lo <= 1);
        }
    }

    // 2. Period-2 alternating row/column mesh on realistic zero-mean & smooth-gradient latents
    //    must stay strictly < 2.0 levels out of 255 for both families (old Qwen table was ~22 levels!).
    const measure_max_period2 = struct {
        fn calc(buf: []const u8, h: usize, w: usize) f64 {
            var max_p2: f64 = 0.0;
            for (0..3) |c| {
                var r_sum: f64 = 0.0;
                var r_cnt: f64 = 0.0;
                var y: usize = 0;
                while (y + 1 < h) : (y += 2) {
                    for (0..w) |x| {
                        r_sum += @as(f64, @floatFromInt(buf[(y * w + x) * 3 + c])) - @as(f64, @floatFromInt(buf[((y + 1) * w + x) * 3 + c]));
                        r_cnt += 1.0;
                    }
                }
                var c_sum: f64 = 0.0;
                var c_cnt: f64 = 0.0;
                for (0..h) |yy| {
                    var x: usize = 0;
                    while (x + 1 < w) : (x += 2) {
                        c_sum += @as(f64, @floatFromInt(buf[(yy * w + x) * 3 + c])) - @as(f64, @floatFromInt(buf[(yy * w + x + 1) * 3 + c]));
                        c_cnt += 1.0;
                    }
                }
                max_p2 = @max(max_p2, @max(@abs(r_sum / r_cnt), @abs(c_sum / c_cnt)));
            }
            return max_p2;
        }
    }.calc;

    var smooth_q: [h_lat * w_lat * 64]f32 = undefined;
    const zeros_q: [h_lat * w_lat * 64]f32 = @splat(0.0);
    for (0..h_lat) |r| {
        for (0..w_lat) |c| {
            const rf: f32 = @as(f32, @floatFromInt(r)) / @as(f32, @floatFromInt(h_lat));
            const cf: f32 = @as(f32, @floatFromInt(c)) / @as(f32, @floatFromInt(w_lat));
            for (0..64) |k| {
                const kf: f32 = @floatFromInt(k + 1);
                smooth_q[(r * w_lat + c) * 64 + k] = 0.5 * @sin(rf * 6.283185 + kf * 0.7) * @cos(cf * 6.283185 + kf * 0.3);
            }
        }
    }
    decodeQwen21Cells(&smooth_q, &zeros_q, 0.0, h_lat, w_lat, &rgb_u8);
    try std.testing.expect(measure_max_period2(&rgb_u8, out_h, out_w) < 2.0);

    var smooth_f: [h_lat * w_lat * 128]f32 = undefined;
    const zeros_f: [h_lat * w_lat * 128]f32 = @splat(0.0);
    const n_cells_f: usize = h_lat * w_lat;
    for (0..128) |k| {
        const kf: f32 = @floatFromInt(k + 1);
        for (0..h_lat) |r| {
            const rf: f32 = @as(f32, @floatFromInt(r)) / @as(f32, @floatFromInt(h_lat));
            for (0..w_lat) |c| {
                const cf: f32 = @as(f32, @floatFromInt(c)) / @as(f32, @floatFromInt(w_lat));
                smooth_f[k * n_cells_f + r * w_lat + c] = 0.5 * @sin(rf * 6.283185 + kf * 0.7) * @cos(cf * 6.283185 + kf * 0.3);
            }
        }
    }
    decodeIdeogram46Cells(&smooth_f, &zeros_f, 0.0, h_lat, w_lat, &rgb_u8);
    try std.testing.expect(measure_max_period2(&rgb_u8, out_h, out_w) < 2.0);
}
