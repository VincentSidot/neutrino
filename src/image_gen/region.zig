//! Shared region-limited image editing helpers (`#172`).
//!
//! Provides model-agnostic latent-grid rounding, Flow-Matching outside-region
//! latent replacement (`blendOutsideRegion`), and post-decode feathered pixel
//! compositing onto exact source `u8` RGB bytes so every pixel outside the
//! feathered region is 100% bit-identical to the source image.

const std = @import("std");
const png = @import("png.zig");

const Allocator = std.mem.Allocator;

/// Region-of-interest on the `0..1000` normalized grid (`[y0, x0, y1, x1]`, `#172`).
pub const Region = struct {
    y0: u32,
    x0: u32,
    y1: u32,
    x1: u32,
    /// Feather width in output pixels outside the core box (`0` = sharp box, max `256`).
    feather: u32 = 16,

    /// Validates coordinate ordering and bounds (`0 <= y0 < y1 <= 1000`, `0 <= x0 < x1 <= 1000`).
    pub fn validate(self: Region) error{InvalidRegion}!void {
        if (self.y0 >= self.y1 or self.x0 >= self.x1) return error.InvalidRegion;
        if (self.y1 > 1000 or self.x1 > 1000) return error.InvalidRegion;
        if (self.feather > 256) return error.InvalidRegion;
    }

    /// Converts the `0..1000` normalized box to exact pixel bounds `[x0, x1) x [y0, y1)`.
    pub fn toPixelBox(self: Region, width: u32, height: u32) PixelBox {
        const px_x0: u32 = @intCast((@as(u64, self.x0) * width) / 1000);
        const px_y0: u32 = @intCast((@as(u64, self.y0) * height) / 1000);
        const raw_x1: u32 = @intCast((@as(u64, self.x1) * width + 999) / 1000);
        const raw_y1: u32 = @intCast((@as(u64, self.y1) * height + 999) / 1000);
        const px_x1: u32 = @min(width, @max(px_x0 + 1, raw_x1));
        const px_y1: u32 = @min(height, @max(px_y0 + 1, raw_y1));
        return .{ .x0 = px_x0, .y0 = px_y0, .x1 = px_x1, .y1 = px_y1 };
    }

    /// Rounds the feathered pixel box OUTWARD onto the 16-pixel VAE latent grid.
    /// Guaranteed NEVER smaller than the requested box (including its feather margin).
    pub fn toLatentBox(self: Region, width: u32, height: u32) LatentBox {
        const pb = self.toPixelBox(width, height);
        const ex0: u32 = pb.x0 -| self.feather;
        const ey0: u32 = pb.y0 -| self.feather;
        const ex1: u32 = @min(width, pb.x1 +| self.feather);
        const ey1: u32 = @min(height, pb.y1 +| self.feather);
        const w_lat = width / 16;
        const h_lat = height / 16;
        return .{
            .lx0 = ex0 / 16,
            .ly0 = ey0 / 16,
            .lx1 = @min(w_lat, (ex1 + 15) / 16),
            .ly1 = @min(h_lat, (ey1 + 15) / 16),
        };
    }
};

/// Exclusive pixel bounds `[x0, x1) x [y0, y1)` in image space.
pub const PixelBox = struct {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
};

/// Exclusive latent-grid bounds `[lx0, lx1) x [ly0, ly1)` in `H/16 x W/16` latent space.
pub const LatentBox = struct {
    lx0: u32,
    ly0: u32,
    lx1: u32,
    ly1: u32,
};

/// Latent tensor memory layout shared across DiT architectures.
pub const LatentLayout = enum {
    /// `[h_lat, w_lat, channels]` (Qwen-Image-2.1, 64 channels).
    nhwc,
    /// `[channels, h_lat, w_lat]` (Ideogram 4.6, 128 channels).
    nchw,
};

/// Replaces latent cells strictly outside `lbox` with `base_latent` re-noised at `sigma_next`
/// using the exact initial Gaussian noise (`sigma_next * init_noise + (1 - sigma_next) * base_latent`).
///
/// Cells inside `lbox` are left untouched. At `sigma_next == 0`, outside cells equal `base_latent`;
/// at `sigma_next == 1`, outside cells equal `init_noise`.
pub fn blendOutsideRegion(
    x: []f32,
    base_latent: []const f32,
    init_noise: []const f32,
    sigma_next: f32,
    h_lat: u32,
    w_lat: u32,
    channels: u32,
    layout: LatentLayout,
    lbox: LatentBox,
) void {
    const inv_s: f32 = 1.0 - sigma_next;
    const n_pix: usize = @as(usize, h_lat) * w_lat;
    const ch: usize = channels;

    switch (layout) {
        .nhwc => {
            for (0..h_lat) |r| {
                const in_y = r >= lbox.ly0 and r < lbox.ly1;
                for (0..w_lat) |c| {
                    if (in_y and c >= lbox.lx0 and c < lbox.lx1) continue;
                    const off = (r * w_lat + c) * ch;
                    for (0..ch) |k| {
                        x[off + k] = sigma_next * init_noise[off + k] + inv_s * base_latent[off + k];
                    }
                }
            }
        },
        .nchw => {
            for (0..h_lat) |r| {
                const in_y = r >= lbox.ly0 and r < lbox.ly1;
                for (0..w_lat) |c| {
                    if (in_y and c >= lbox.lx0 and c < lbox.lx1) continue;
                    const pix = r * w_lat + c;
                    for (0..ch) |k| {
                        const idx = k * n_pix + pix;
                        x[idx] = sigma_next * init_noise[idx] + inv_s * base_latent[idx];
                    }
                }
            }
        },
    }
}

/// Computes the smooth blending weight in `[0.0, 1.0]` for pixel `(px, py)`:
/// - `1.0` inside `pb` (edited region)
/// - `0.0` at or beyond `feather` pixels outside `pb` (untouched source)
/// - smoothstep `t*t*(3 - 2*t)` inside the feather band
pub fn featherAlpha(px: u32, py: u32, pb: PixelBox, feather: u32) f32 {
    const dx: u32 = if (px < pb.x0) pb.x0 - px else if (px >= pb.x1) px - pb.x1 + 1 else 0;
    const dy: u32 = if (py < pb.y0) pb.y0 - py else if (py >= pb.y1) py - pb.y1 + 1 else 0;
    if (dx == 0 and dy == 0) return 1.0;
    if (feather == 0) return 0.0;
    const dist_sq: u64 = @as(u64, dx) * dx + @as(u64, dy) * dy;
    const f_sq: u64 = @as(u64, feather) * feather;
    if (dist_sq >= f_sq) return 0.0;
    const dist = @sqrt(@as(f32, @floatFromInt(dist_sq)));
    const t = 1.0 - dist / @as(f32, @floatFromInt(feather));
    return t * t * (3.0 - 2.0 * t);
}

/// Native-resolution crop plan for a region edit (`#182`).
/// When the edited region covers `<= 60%` of a > 1 MP picture, denoising runs only on
/// a padded native-resolution crop (`>= 1 MP` when available, aligned to 16 px) instead
/// of the full 4 MP canvas, then composites back bit-identically outside the region.
pub const CropPlan = struct {
    cropped: bool,
    /// Crop rectangle `[x0, x1) x [y0, y1)` in full-image pixel coordinates (multiples of 16).
    crop: PixelBox,
    /// Full-image edited region pixel box `[x0, x1) x [y0, y1)`.
    full_pb: PixelBox,
    /// Latent-grid box inside the crop (`[0..crop_w/16) x [0..crop_h/16)`).
    local_lbox: LatentBox,

    /// Crop width in pixels (multiple of 16).
    pub fn cropW(self: CropPlan) u32 {
        return self.crop.x1 - self.crop.x0;
    }

    /// Crop height in pixels (multiple of 16).
    pub fn cropH(self: CropPlan) u32 {
        return self.crop.y1 - self.crop.y0;
    }
};

/// Computes the native-resolution crop plan for `reg` on an `img_w x img_h` image (`#182`).
/// Falls back to full-frame when the region covers `> 60%` of the image or the crop would
/// already cover `>= 85%` of the image.
pub fn planRegionCrop(reg: Region, img_w: u32, img_h: u32) CropPlan {
    const full_pb = reg.toPixelBox(img_w, img_h);
    const full_crop: PixelBox = .{ .x0 = 0, .y0 = 0, .x1 = img_w, .y1 = img_h };
    const img_area: u64 = @as(u64, img_w) * img_h;
    const reg_w: u32 = full_pb.x1 - full_pb.x0;
    const reg_h: u32 = full_pb.y1 - full_pb.y0;
    const reg_area: u64 = @as(u64, reg_w) * reg_h;

    // Region > 60% of picture or small picture (<= ~1.1 MP): keep full-frame path.
    if (reg_area * 100 > img_area * 60 or img_area <= 1_150_000) {
        return .{
            .cropped = false,
            .crop = full_crop,
            .full_pb = full_pb,
            .local_lbox = reg.toLatentBox(img_w, img_h),
        };
    }

    // Generous margin around the region so light/lines flow and new objects aren't clipped at the edge.
    const margin: u32 = std.math.clamp(@max(reg_w, reg_h) / 2, 160, 384);
    var cx0: u32 = full_pb.x0 -| margin;
    var cy0: u32 = full_pb.y0 -| margin;
    var cx1: u32 = @min(img_w, full_pb.x1 +| margin);
    var cy1: u32 = @min(img_h, full_pb.y1 +| margin);

    // Ensure at least ~1 MP context when the image is large enough.
    const min_crop_area: u64 = @min(@as(u64, 1_048_576), img_area);
    const cur_w: u64 = cx1 - cx0;
    const cur_h: u64 = cy1 - cy0;
    if (cur_w * cur_h < min_crop_area and cur_w > 0 and cur_h > 0) {
        const scale = @sqrt(@as(f64, @floatFromInt(min_crop_area)) / @as(f64, @floatFromInt(cur_w * cur_h)));
        const want_w: u32 = @min(img_w, @max(@as(u32, @intFromFloat(@ceil(@as(f64, @floatFromInt(cur_w)) * scale))), 256));
        const want_h: u32 = @min(img_h, @max(@as(u32, @intFromFloat(@ceil(@as(f64, @floatFromInt(cur_h)) * scale))), 256));
        const mid_x: u32 = (full_pb.x0 + full_pb.x1) / 2;
        const mid_y: u32 = (full_pb.y0 + full_pb.y1) / 2;
        cx0 = if (mid_x > want_w / 2) @min(mid_x - want_w / 2, img_w - want_w) else 0;
        cy0 = if (mid_y > want_h / 2) @min(mid_y - want_h / 2, img_h - want_h) else 0;
        cx1 = @min(img_w, cx0 + want_w);
        cy1 = @min(img_h, cy0 + want_h);
    }

    // Snap outward to 16-px VAE/DiT grid and guarantee >= 256 px sides when image allows.
    cx0 = (cx0 / 16) * 16;
    cy0 = (cy0 / 16) * 16;
    cx1 = @min(img_w, ((cx1 + 15) / 16) * 16);
    cy1 = @min(img_h, ((cy1 + 15) / 16) * 16);
    if (cx1 - cx0 < 256 and img_w >= 256) {
        cx0 = @min(cx0, img_w - 256);
        cx1 = @min(img_w, cx0 + 256);
    }
    if (cy1 - cy0 < 256 and img_h >= 256) {
        cy0 = @min(cy0, img_h - 256);
        cy1 = @min(img_h, cy0 + 256);
    }

    const crop_w: u32 = cx1 - cx0;
    const crop_h: u32 = cy1 - cy0;
    if (@as(u64, crop_w) * crop_h * 100 >= img_area * 85) {
        return .{
            .cropped = false,
            .crop = full_crop,
            .full_pb = full_pb,
            .local_lbox = reg.toLatentBox(img_w, img_h),
        };
    }

    // Latent box inside the crop: snap strictly INWARD inside `full_pb` so the DiT sees the real
    // locked surrounding pixels right at the region boundary and keeps new objects (e.g. a moon)
    // cleanly inside `full_pb` instead of overflowing and getting clipped by pixel compositing (`#182`).
    const rel_x0: u32 = full_pb.x0 - cx0;
    const rel_y0: u32 = full_pb.y0 - cy0;
    const rel_x1: u32 = full_pb.x1 - cx0;
    const rel_y1: u32 = full_pb.y1 - cy0;
    const in_lx0: u32 = (rel_x0 + 15) / 16;
    const in_ly0: u32 = (rel_y0 + 15) / 16;
    const in_lx1: u32 = rel_x1 / 16;
    const in_ly1: u32 = rel_y1 / 16;
    const lx0: u32 = if (in_lx1 > in_lx0) in_lx0 else rel_x0 / 16;
    const ly0: u32 = if (in_ly1 > in_ly0) in_ly0 else rel_y0 / 16;
    const lx1: u32 = if (in_lx1 > in_lx0) in_lx1 else @min(crop_w / 16, @max(lx0 + 1, (rel_x1 + 15) / 16));
    const ly1: u32 = if (in_ly1 > in_ly0) in_ly1 else @min(crop_h / 16, @max(ly0 + 1, (rel_y1 + 15) / 16));
    return .{
        .cropped = true,
        .crop = .{ .x0 = cx0, .y0 = cy0, .x1 = cx1, .y1 = cy1 },
        .full_pb = full_pb,
        .local_lbox = .{
            .lx0 = lx0,
            .ly0 = ly0,
            .lx1 = lx1,
            .ly1 = ly1,
        },
    };
}

/// Extracts RGB u8 pixels inside `crop` from a full `img_w x img_h` RGB buffer (`#182`).
pub fn extractCropRgb(gpa: Allocator, src_rgb_u8: []const u8, img_w: u32, crop: PixelBox) error{OutOfMemory}![]u8 {
    const cw: usize = crop.x1 - crop.x0;
    const ch: usize = crop.y1 - crop.y0;
    const out = try gpa.alloc(u8, cw * ch * 3);
    for (0..ch) |ry| {
        const src_off = ((@as(usize, crop.y0) + ry) * img_w + crop.x0) * 3;
        @memcpy(out[ry * cw * 3 ..][0 .. cw * 3], src_rgb_u8[src_off..][0 .. cw * 3]);
    }
    return out;
}

/// Builds a `1/8`-scale RGB thumbnail (`[img_h/8, img_w/8, 3]`) from `src_rgb_u8` for full-frame previews (`#182`).
pub fn buildPreviewThumbRgb(gpa: Allocator, src_rgb_u8: []const u8, img_w: u32, img_h: u32) error{OutOfMemory}![]u8 {
    const tw: u32 = img_w / 8;
    const th: u32 = img_h / 8;
    const out = try gpa.alloc(u8, @as(usize, tw) * th * 3);
    for (0..th) |ty| {
        const sy: usize = ty * 8 + 4;
        for (0..tw) |tx| {
            const sx: usize = tx * 8 + 4;
            const sp = (@min(sy, img_h - 1) * img_w + @min(sx, img_w - 1)) * 3;
            const dp = (ty * tw + tx) * 3;
            out[dp + 0] = src_rgb_u8[sp + 0];
            out[dp + 1] = src_rgb_u8[sp + 1];
            out[dp + 2] = src_rgb_u8[sp + 2];
        }
    }
    return out;
}

/// Computes the adaptive inward-only feather width (in pixels) for `reg` on `pb` (`#182`).
/// Scales with the smaller region side (`[24..112]` px) when `reg.feather > 0`; returns `0` when `reg.feather == 0`.
pub fn effectiveInwardFeather(reg: Region, pb: PixelBox) u32 {
    if (reg.feather == 0) return 0;
    const min_dim = @min(pb.x1 - pb.x0, pb.y1 - pb.y0);
    const auto_f = std.math.clamp(min_dim / 5, 24, 112);
    return @min(min_dim / 2, @max(reg.feather, auto_f));
}

/// Computes the inward-only smoothstep blending alpha in `[0.0, 1.0]` for `(px, py)` (`#182`):
/// - Strictly `0.0` outside `pb` (guarantees 0 pixels ever change outside the region!).
/// - Smoothly ramps from `0.0` at internal region edges to `1.0` at depth `>= eff_feather` inwards.
/// - Edges touching the outer image canvas (`pb.x0 == 0`, etc.) stay `1.0` (no artificial vignette).
pub fn inwardFeatherAlpha(px: u32, py: u32, pb: PixelBox, img_w: u32, img_h: u32, eff_feather: u32) f32 {
    if (px < pb.x0 or px >= pb.x1 or py < pb.y0 or py >= pb.y1) return 0.0;
    if (eff_feather == 0) return 1.0;
    const ef_f: f32 = @floatFromInt(eff_feather);
    const d_left: u32 = if (pb.x0 > 0) px - pb.x0 else eff_feather;
    const d_right: u32 = if (pb.x1 < img_w) (pb.x1 - 1) - px else eff_feather;
    const d_top: u32 = if (pb.y0 > 0) py - pb.y0 else eff_feather;
    const d_bot: u32 = if (pb.y1 < img_h) (pb.y1 - 1) - py else eff_feather;
    const dx: u32 = @min(d_left, d_right);
    const dy: u32 = @min(d_top, d_bot);
    const tx: f32 = if (dx >= eff_feather) 1.0 else blk: {
        const u = (@as(f32, @floatFromInt(dx)) + 0.5) / ef_f;
        break :blk u * u * (3.0 - 2.0 * u);
    };
    const ty: f32 = if (dy >= eff_feather) 1.0 else blk: {
        const u = (@as(f32, @floatFromInt(dy)) + 0.5) / ef_f;
        break :blk u * u * (3.0 - 2.0 * u);
    };
    return tx * ty;
}

const EdgeDeltas = struct {
    top: [3]f32 = .{ 0, 0, 0 },
    bot: [3]f32 = .{ 0, 0, 0 },
    left: [3]f32 = .{ 0, 0, 0 },
    right: [3]f32 = .{ 0, 0, 0 },
    has_top: bool = false,
    has_bot: bool = false,
    has_left: bool = false,
    has_right: bool = false,

    /// Interpolates local border RGB correction smoothly across `pb` using inverse-distance edge weights.
    fn evalAt(self: EdgeDeltas, px: u32, py: u32, pb: PixelBox) [3]f32 {
        var acc = [3]f32{ 0, 0, 0 };
        var wsum: f32 = 0;
        const eps: f32 = 16.0;
        if (self.has_top) {
            const w = 1.0 / (@as(f32, @floatFromInt(py - pb.y0)) + eps);
            for (0..3) |c| acc[c] += self.top[c] * w;
            wsum += w;
        }
        if (self.has_bot) {
            const w = 1.0 / (@as(f32, @floatFromInt((pb.y1 - 1) - py)) + eps);
            for (0..3) |c| acc[c] += self.bot[c] * w;
            wsum += w;
        }
        if (self.has_left) {
            const w = 1.0 / (@as(f32, @floatFromInt(px - pb.x0)) + eps);
            for (0..3) |c| acc[c] += self.left[c] * w;
            wsum += w;
        }
        if (self.has_right) {
            const w = 1.0 / (@as(f32, @floatFromInt((pb.x1 - 1) - px)) + eps);
            for (0..3) |c| acc[c] += self.right[c] * w;
            wsum += w;
        }
        if (wsum <= 0.0) return .{ 0, 0, 0 };
        const inv = 1.0 / wsum;
        return .{ acc[0] * inv, acc[1] * inv, acc[2] * inv };
    }
};

fn readEditedRgb255(edited: []const f32, idx: usize, comptime is_rgba_m11: bool) [3]f32 {
    if (is_rgba_m11) {
        const sp = idx * 4;
        return .{
            std.math.clamp((edited[sp + 0] + 1.0) * 0.5, 0.0, 1.0) * 255.0,
            std.math.clamp((edited[sp + 1] + 1.0) * 0.5, 0.0, 1.0) * 255.0,
            std.math.clamp((edited[sp + 2] + 1.0) * 0.5, 0.0, 1.0) * 255.0,
        };
    }
    const sp = idx * 3;
    return .{
        std.math.clamp(edited[sp + 0], 0.0, 1.0) * 255.0,
        std.math.clamp(edited[sp + 1], 0.0, 1.0) * 255.0,
        std.math.clamp(edited[sp + 2], 0.0, 1.0) * 255.0,
    };
}

/// Computes outlier-rejected per-edge background RGB drift (`src - edited` at matching `(x, y)`
/// inside each edge's inner rim) so uniform skies/backgrounds match seamlessly without bright or
/// dark foreground edits near an edge poisoning the shift (`#182`).
fn computeBorderDeltas(
    edited: []const f32,
    src_rgb_u8: []const u8,
    img_w: u32,
    img_h: u32,
    crop: PixelBox,
    pb: PixelBox,
    comptime is_rgba_m11: bool,
) EdgeDeltas {
    var out: EdgeDeltas = .{};
    const cw: usize = crop.x1 - crop.x0;
    const pb_w: u32 = pb.x1 - pb.x0;
    const pb_h: u32 = pb.y1 - pb.y0;
    const band: u32 = 8;
    const max_corr: f32 = 20.0;
    const outlier_thresh: f32 = 36.0;
    const inset_y: u32 = @min(@as(u32, 16), pb_h / 4);
    const inset_x: u32 = @min(@as(u32, 16), pb_w / 4);

    const accum = struct {
        fn pixel(src: []const u8, ed: [3]f32, sum_d: *[3]f64, bg_cnt: *u64, tot_cnt: *u64) void {
            tot_cnt.* += 1;
            const d0 = @as(f32, @floatFromInt(src[0])) - ed[0];
            const d1 = @as(f32, @floatFromInt(src[1])) - ed[1];
            const d2 = @as(f32, @floatFromInt(src[2])) - ed[2];
            if (@max(@abs(d0), @max(@abs(d1), @abs(d2))) <= outlier_thresh) {
                sum_d[0] += d0;
                sum_d[1] += d1;
                sum_d[2] += d2;
                bg_cnt.* += 1;
            }
        }
    }.pixel;

    // Top edge (`pb.y0 > 0`)
    if (pb.y0 > 0) {
        var sum_d = [3]f64{ 0, 0, 0 };
        var bg_cnt: u64 = 0;
        var tot_cnt: u64 = 0;
        const rows = @min(band, pb_h - inset_y);
        for (0..rows) |r| {
            const sy: usize = pb.y0 + inset_y + r;
            const cy: usize = sy - crop.y0;
            for (pb.x0..pb.x1) |x| {
                const rp = (sy * img_w + x) * 3;
                const ed = readEditedRgb255(edited, cy * cw + (x - crop.x0), is_rgba_m11);
                accum(src_rgb_u8[rp..][0..3], ed, &sum_d, &bg_cnt, &tot_cnt);
            }
        }
        if (bg_cnt > 0 and bg_cnt * 4 >= tot_cnt) {
            out.has_top = true;
            const denom: f64 = @floatFromInt(bg_cnt);
            for (0..3) |c| out.top[c] = std.math.clamp(@as(f32, @floatCast(sum_d[c] / denom)), -max_corr, max_corr);
        }
    }
    // Bottom edge (`pb.y1 < img_h`)
    if (pb.y1 < img_h) {
        var sum_d = [3]f64{ 0, 0, 0 };
        var bg_cnt: u64 = 0;
        var tot_cnt: u64 = 0;
        const rows = @min(band, pb_h - inset_y);
        for (0..rows) |r| {
            const sy: usize = pb.y1 - 1 - inset_y - r;
            const cy: usize = sy - crop.y0;
            for (pb.x0..pb.x1) |x| {
                const rp = (sy * img_w + x) * 3;
                const ed = readEditedRgb255(edited, cy * cw + (x - crop.x0), is_rgba_m11);
                accum(src_rgb_u8[rp..][0..3], ed, &sum_d, &bg_cnt, &tot_cnt);
            }
        }
        if (bg_cnt > 0 and bg_cnt * 4 >= tot_cnt) {
            out.has_bot = true;
            const denom: f64 = @floatFromInt(bg_cnt);
            for (0..3) |c| out.bot[c] = std.math.clamp(@as(f32, @floatCast(sum_d[c] / denom)), -max_corr, max_corr);
        }
    }
    // Left edge (`pb.x0 > 0`)
    if (pb.x0 > 0) {
        var sum_d = [3]f64{ 0, 0, 0 };
        var bg_cnt: u64 = 0;
        var tot_cnt: u64 = 0;
        const cols = @min(band, pb_w - inset_x);
        for (pb.y0..pb.y1) |y| {
            const cy: usize = y - crop.y0;
            for (0..cols) |k| {
                const sx: usize = pb.x0 + inset_x + k;
                const rp = (y * img_w + sx) * 3;
                const ed = readEditedRgb255(edited, cy * cw + (sx - crop.x0), is_rgba_m11);
                accum(src_rgb_u8[rp..][0..3], ed, &sum_d, &bg_cnt, &tot_cnt);
            }
        }
        if (bg_cnt > 0 and bg_cnt * 4 >= tot_cnt) {
            out.has_left = true;
            const denom: f64 = @floatFromInt(bg_cnt);
            for (0..3) |c| out.left[c] = std.math.clamp(@as(f32, @floatCast(sum_d[c] / denom)), -max_corr, max_corr);
        }
    }
    // Right edge (`pb.x1 < img_w`)
    if (pb.x1 < img_w) {
        var sum_d = [3]f64{ 0, 0, 0 };
        var bg_cnt: u64 = 0;
        var tot_cnt: u64 = 0;
        const cols = @min(band, pb_w - inset_x);
        for (pb.y0..pb.y1) |y| {
            const cy: usize = y - crop.y0;
            for (0..cols) |k| {
                const sx: usize = pb.x1 - 1 - inset_x - k;
                const rp = (y * img_w + sx) * 3;
                const ed = readEditedRgb255(edited, cy * cw + (sx - crop.x0), is_rgba_m11);
                accum(src_rgb_u8[rp..][0..3], ed, &sum_d, &bg_cnt, &tot_cnt);
            }
        }
        if (bg_cnt > 0 and bg_cnt * 4 >= tot_cnt) {
            out.has_right = true;
            const denom: f64 = @floatFromInt(bg_cnt);
            for (0..3) |c| out.right[c] = std.math.clamp(@as(f32, @floatCast(sum_d[c] / denom)), -max_corr, max_corr);
        }
    }
    return out;
}

/// Composites a cropped (or full-frame) Qwen-Image-2.1 `[-1, 1]` NHWC RGBA output onto exact source
/// `u8` RGB bytes using inward-only adaptive feathering + per-edge border color matching (`#182`).
/// Every pixel strictly outside `pb` is 100% bit-identical to `src_rgb_u8`.
pub fn compositeCropRgbaF32ToU8(
    gpa: Allocator,
    edited_rgba: []const f32,
    src_rgb_u8: []const u8,
    width: u32,
    height: u32,
    crop: PixelBox,
    reg: Region,
    fmt: png.Format,
) error{ OutOfMemory, InvalidDimensions }![]u8 {
    return compositeCropImpl(gpa, edited_rgba, src_rgb_u8, width, height, crop, reg, fmt, true);
}

/// Composites a cropped (or full-frame) Ideogram 4.6 `[0, 1]` NHWC RGB output onto exact source
/// `u8` RGB bytes using inward-only adaptive feathering + per-edge border color matching (`#182`).
pub fn compositeCropRgb01F32ToU8(
    gpa: Allocator,
    edited_rgb: []const f32,
    src_rgb_u8: []const u8,
    width: u32,
    height: u32,
    crop: PixelBox,
    reg: Region,
) error{ OutOfMemory, InvalidDimensions }![]u8 {
    return compositeCropImpl(gpa, edited_rgb, src_rgb_u8, width, height, crop, reg, .rgb, false);
}

fn compositeCropImpl(
    gpa: Allocator,
    edited: []const f32,
    src_rgb_u8: []const u8,
    width: u32,
    height: u32,
    crop: PixelBox,
    reg: Region,
    fmt: png.Format,
    comptime is_rgba_m11: bool,
) error{ OutOfMemory, InvalidDimensions }![]u8 {
    const n_pix: usize = @as(usize, width) * height;
    const cw: usize = crop.x1 - crop.x0;
    const ch_crop: usize = crop.y1 - crop.y0;
    const in_ch: usize = if (is_rgba_m11) 4 else 3;
    if (width == 0 or height == 0 or edited.len != cw * ch_crop * in_ch or src_rgb_u8.len != n_pix * 3) {
        return error.InvalidDimensions;
    }
    const ch: usize = if (fmt == .rgba) 4 else 3;
    const out = try gpa.alloc(u8, n_pix * ch);
    const pb = reg.toPixelBox(width, height);
    const eff_feather = effectiveInwardFeather(reg, pb);
    const deltas = if (eff_feather > 0)
        computeBorderDeltas(edited, src_rgb_u8, width, height, crop, pb, is_rgba_m11)
    else
        EdgeDeltas{};

    for (0..height) |y| {
        const y_u32: u32 = @intCast(y);
        for (0..width) |x| {
            const x_u32: u32 = @intCast(x);
            const pidx = y * width + x;
            const rp = pidx * 3;
            const dp = pidx * ch;
            const alpha = inwardFeatherAlpha(x_u32, y_u32, pb, width, height, eff_feather);
            if (alpha <= 0.0) {
                out[dp + 0] = src_rgb_u8[rp + 0];
                out[dp + 1] = src_rgb_u8[rp + 1];
                out[dp + 2] = src_rgb_u8[rp + 2];
                if (ch == 4) out[dp + 3] = 255;
            } else {
                const cidx = (y - crop.y0) * cw + (x - crop.x0);
                var ed = readEditedRgb255(edited, cidx, is_rgba_m11);
                if (eff_feather > 0) {
                    const d = deltas.evalAt(x_u32, y_u32, pb);
                    // Apply full border color match along the rim, gently tapering into the core.
                    const corr_w: f32 = 1.0 - 0.5 * alpha;
                    for (0..3) |c| ed[c] = std.math.clamp(ed[c] + d[c] * corr_w, 0.0, 255.0);
                }
                const inv_a = 1.0 - alpha;
                for (0..3) |c| {
                    const sr: f32 = @floatFromInt(src_rgb_u8[rp + c]);
                    out[dp + c] = @intFromFloat(@round(std.math.clamp(alpha * ed[c] + inv_a * sr, 0.0, 255.0)));
                }
                if (ch == 4) {
                    const ed_a = if (is_rgba_m11)
                        std.math.clamp((edited[cidx * 4 + 3] + 1.0) * 0.5, 0.0, 1.0) * 255.0
                    else
                        255.0;
                    out[dp + 3] = @intFromFloat(@round(std.math.clamp(alpha * ed_a + inv_a * 255.0, 0.0, 255.0)));
                }
            }
        }
    }
    return out;
}

/// Composites a full-frame Qwen-Image-2.1 `[-1, 1]` NHWC RGBA output onto exact source `u8` RGB bytes.
pub fn compositeRgbaF32ToU8(
    gpa: Allocator,
    edited_rgba: []const f32,
    src_rgb_u8: []const u8,
    width: u32,
    height: u32,
    reg: Region,
    fmt: png.Format,
) error{ OutOfMemory, InvalidDimensions }![]u8 {
    return compositeCropRgbaF32ToU8(gpa, edited_rgba, src_rgb_u8, width, height, .{ .x0 = 0, .y0 = 0, .x1 = width, .y1 = height }, reg, fmt);
}

/// Composites a full-frame Ideogram 4.6 `[0, 1]` NHWC RGB output onto exact source `u8` RGB bytes.
pub fn compositeRgb01F32ToU8(
    gpa: Allocator,
    edited_rgb: []const f32,
    src_rgb_u8: []const u8,
    width: u32,
    height: u32,
    reg: Region,
) error{ OutOfMemory, InvalidDimensions }![]u8 {
    return compositeCropRgb01F32ToU8(gpa, edited_rgb, src_rgb_u8, width, height, .{ .x0 = 0, .y0 = 0, .x1 = width, .y1 = height }, reg);
}

// =============================================================================
// Unit tests
// =============================================================================

test "Region.validate rejects invalid boxes and accepts valid 0..1000 regions (#172)" {
    try (Region{ .y0 = 0, .x0 = 0, .y1 = 1000, .x1 = 1000, .feather = 0 }).validate();
    try (Region{ .y0 = 100, .x0 = 200, .y1 = 600, .x1 = 800, .feather = 32 }).validate();

    try std.testing.expectError(error.InvalidRegion, (Region{ .y0 = 500, .x0 = 0, .y1 = 500, .x1 = 100 }).validate());
    try std.testing.expectError(error.InvalidRegion, (Region{ .y0 = 600, .x0 = 0, .y1 = 400, .x1 = 100 }).validate());
    try std.testing.expectError(error.InvalidRegion, (Region{ .y0 = 0, .x0 = 300, .y1 = 100, .x1 = 300 }).validate());
    try std.testing.expectError(error.InvalidRegion, (Region{ .y0 = 0, .x0 = 0, .y1 = 1001, .x1 = 500 }).validate());
    try std.testing.expectError(error.InvalidRegion, (Region{ .y0 = 0, .x0 = 0, .y1 = 500, .x1 = 1001 }).validate());
    try std.testing.expectError(error.InvalidRegion, (Region{ .y0 = 0, .x0 = 0, .y1 = 500, .x1 = 500, .feather = 257 }).validate());
}

test "Region.toLatentBox rounds outward and is never smaller than the requested box (#172)" {
    const cases = [_]Region{
        .{ .y0 = 123, .x0 = 234, .y1 = 567, .x1 = 789, .feather = 0 },
        .{ .y0 = 123, .x0 = 234, .y1 = 567, .x1 = 789, .feather = 16 },
        .{ .y0 = 1, .x0 = 1, .y1 = 2, .x1 = 2, .feather = 0 },
        .{ .y0 = 0, .x0 = 0, .y1 = 1000, .x1 = 1000, .feather = 24 },
        .{ .y0 = 950, .x0 = 950, .y1 = 1000, .x1 = 1000, .feather = 32 },
    };
    for (cases) |r| {
        const w: u32 = 1024;
        const h: u32 = 768;
        const pb = r.toPixelBox(w, h);
        const lb = r.toLatentBox(w, h);
        try std.testing.expect(lb.lx0 * 16 <= pb.x0 -| r.feather);
        try std.testing.expect(lb.ly0 * 16 <= pb.y0 -| r.feather);
        try std.testing.expect(lb.lx1 * 16 >= @min(w, pb.x1 +| r.feather));
        try std.testing.expect(lb.ly1 * 16 >= @min(h, pb.y1 +| r.feather));
        try std.testing.expect(lb.lx1 <= w / 16);
        try std.testing.expect(lb.ly1 <= h / 16);
        try std.testing.expect(lb.lx0 < lb.lx1 and lb.ly0 < lb.ly1);
    }
}

test "blendOutsideRegion matches sigma=0 and sigma=1 exactly on both NHWC and NCHW layouts (#172)" {
    const h_lat: u32 = 4;
    const w_lat: u32 = 4;
    const ch: u32 = 3;
    const n: usize = h_lat * w_lat * ch;
    const lbox: LatentBox = .{ .lx0 = 1, .ly0 = 1, .lx1 = 3, .ly1 = 3 };

    var base: [n]f32 = undefined;
    var noise: [n]f32 = undefined;
    for (0..n) |i| {
        base[i] = @as(f32, @floatFromInt(i)) * 0.1;
        noise[i] = -@as(f32, @floatFromInt(i)) * 0.25 - 1.0;
    }

    for ([_]LatentLayout{ .nhwc, .nchw }) |layout| {
        for ([_]f32{ 0.0, 0.5, 1.0 }) |sigma| {
            var x: [n]f32 = @splat(42.0);
            blendOutsideRegion(&x, &base, &noise, sigma, h_lat, w_lat, ch, layout, lbox);
            for (0..h_lat) |r| {
                for (0..w_lat) |c| {
                    const inside = r >= lbox.ly0 and r < lbox.ly1 and c >= lbox.lx0 and c < lbox.lx1;
                    for (0..ch) |k| {
                        const idx = if (layout == .nhwc)
                            (r * w_lat + c) * ch + k
                        else
                            k * (h_lat * w_lat) + (r * w_lat + c);
                        if (inside) {
                            try std.testing.expectEqual(@as(f32, 42.0), x[idx]);
                        } else if (sigma == 0.0) {
                            try std.testing.expectEqual(base[idx], x[idx]);
                        } else if (sigma == 1.0) {
                            try std.testing.expectEqual(noise[idx], x[idx]);
                        } else {
                            try std.testing.expectApproxEqAbs(0.5 * noise[idx] + 0.5 * base[idx], x[idx], 1e-6);
                        }
                    }
                }
            }
        }
    }
}

test "composite pixel helpers keep every pixel outside the feathered region bit-identical to source (#172)" {
    const gpa = std.testing.allocator;
    const w: u32 = 64;
    const h: u32 = 64;
    const n_pix: usize = w * h;

    var src_u8: [n_pix * 3]u8 = undefined;
    for (0..n_pix) |i| {
        src_u8[i * 3 + 0] = @intCast((i * 7 + 13) & 0xff);
        src_u8[i * 3 + 1] = @intCast((i * 11 + 37) & 0xff);
        src_u8[i * 3 + 2] = @intCast((i * 17 + 91) & 0xff);
    }

    // Edited image is pure white (+1.0 for RGBA [-1,1] and 1.0 for RGB [0,1]).
    var ed_rgba: [n_pix * 4]f32 = @splat(1.0);
    var ed_rgb01: [n_pix * 3]f32 = @splat(1.0);
    const reg: Region = .{ .y0 = 250, .x0 = 250, .y1 = 750, .x1 = 750, .feather = 0 };
    const pb = reg.toPixelBox(w, h);

    const out_qwen = try compositeRgbaF32ToU8(gpa, &ed_rgba, &src_u8, w, h, reg, .rgb);
    defer gpa.free(out_qwen);
    const out_ideo = try compositeRgb01F32ToU8(gpa, &ed_rgb01, &src_u8, w, h, reg);
    defer gpa.free(out_ideo);

    for (0..h) |y| {
        for (0..w) |x| {
            const a = inwardFeatherAlpha(@intCast(x), @intCast(y), pb, w, h, 0);
            const p = (y * w + x) * 3;
            if (a == 0.0) {
                try std.testing.expectEqualSlices(u8, src_u8[p..][0..3], out_qwen[p..][0..3]);
                try std.testing.expectEqualSlices(u8, src_u8[p..][0..3], out_ideo[p..][0..3]);
            } else if (a == 1.0) {
                try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255 }, out_qwen[p..][0..3]);
                try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255 }, out_ideo[p..][0..3]);
            }
        }
    }
}

test "planRegionCrop crops 4 MP small regions to ~1 MP and keeps >60% full-frame (#182)" {
    // 11% region on 2528x1696 (the exact #182 benchmark case!):
    const small: Region = .{ .y0 = 80, .x0 = 550, .y1 = 400, .x1 = 900, .feather = 16 };
    const plan = planRegionCrop(small, 2528, 1696);
    try std.testing.expect(plan.cropped);
    try std.testing.expectEqual(@as(u32, 0), plan.crop.x0 % 16);
    try std.testing.expectEqual(@as(u32, 0), plan.crop.y0 % 16);
    try std.testing.expectEqual(@as(u32, 0), plan.cropW() % 16);
    try std.testing.expectEqual(@as(u32, 0), plan.cropH() % 16);
    try std.testing.expect(plan.crop.x0 <= plan.full_pb.x0 and plan.crop.x1 >= plan.full_pb.x1);
    try std.testing.expect(plan.crop.y0 <= plan.full_pb.y0 and plan.crop.y1 >= plan.full_pb.y1);
    const crop_pix: u64 = @as(u64, plan.cropW()) * plan.cropH();
    try std.testing.expect(crop_pix >= 1_000_000 and crop_pix <= 2_200_000);

    // > 60% region stays full-frame!
    const large: Region = .{ .y0 = 100, .x0 = 100, .y1 = 900, .x1 = 900, .feather = 16 };
    const plan_large = planRegionCrop(large, 2528, 1696);
    try std.testing.expect(!plan_large.cropped);
    try std.testing.expectEqual(@as(u32, 2528), plan_large.cropW());
    try std.testing.expectEqual(@as(u32, 1696), plan_large.cropH());
}

test "inward feather + border matching keeps outside bit-identical and sky border jump < 1/255 (#182)" {
    const gpa = std.testing.allocator;
    const w: u32 = 512;
    const h: u32 = 512;
    const n_pix: usize = w * h;
    // Uniform dusk sky (40, 52, 88)
    const src = try gpa.alloc(u8, n_pix * 3);
    defer gpa.free(src);
    for (0..n_pix) |i| {
        src[i * 3 + 0] = 40;
        src[i * 3 + 1] = 52;
        src[i * 3 + 2] = 88;
    }

    // Region `[150, 200, 650, 800]` with edited sky shifted by +12 levels + bright moon in center!
    const reg: Region = .{ .y0 = 150, .x0 = 200, .y1 = 650, .x1 = 800, .feather = 16 };
    const pb = reg.toPixelBox(w, h);
    const ed = try gpa.alloc(f32, n_pix * 3);
    defer gpa.free(ed);
    const mx: f32 = @floatFromInt((pb.x0 + pb.x1) / 2);
    const my: f32 = @floatFromInt((pb.y0 + pb.y1) / 2);
    for (0..h) |y| {
        for (0..w) |x| {
            const dx = @as(f32, @floatFromInt(x)) - mx;
            const dy = @as(f32, @floatFromInt(y)) - my;
            const moon = @exp(-(dx * dx + dy * dy) / (2.0 * 30.0 * 30.0));
            const p = (y * w + x) * 3;
            ed[p + 0] = std.math.clamp((52.0 + 190.0 * moon) / 255.0, 0.0, 1.0);
            ed[p + 1] = std.math.clamp((64.0 + 180.0 * moon) / 255.0, 0.0, 1.0);
            ed[p + 2] = std.math.clamp((100.0 + 130.0 * moon) / 255.0, 0.0, 1.0);
        }
    }

    const out = try compositeRgb01F32ToU8(gpa, ed, src, w, h, reg);
    defer gpa.free(out);

    // 1. Strictly outside `pb`: 0 pixels modified (bit-identical to source)!
    for (0..h) |y| {
        for (0..w) |x| {
            if (x < pb.x0 or x >= pb.x1 or y < pb.y0 or y >= pb.y1) {
                const p = (y * w + x) * 3;
                try std.testing.expectEqualSlices(u8, src[p..][0..3], out[p..][0..3]);
            }
        }
    }

    // 2. Along the border of `pb`: mean difference vs pixels just outside MUST be < 1.0 / 255!
    var sum_diff: f64 = 0;
    var count: f64 = 0;
    for (pb.x0..pb.x1) |x| {
        const p_in = (pb.y0 * w + x) * 3;
        const p_out = ((pb.y0 - 1) * w + x) * 3;
        for (0..3) |c| sum_diff += @abs(@as(f64, @floatFromInt(out[p_in + c])) - @as(f64, @floatFromInt(out[p_out + c])));
        count += 3.0;
    }
    try std.testing.expect(sum_diff / count < 1.0);
}
