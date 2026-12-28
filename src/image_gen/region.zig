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

/// Composites a Qwen-Image-2.1 `[-1, 1]` NHWC RGBA output onto exact source `u8` RGB bytes.
/// Every pixel strictly outside the feathered region is copied bit-for-bit from `src_rgb_u8`.
pub fn compositeRgbaF32ToU8(
    gpa: Allocator,
    edited_rgba: []const f32,
    src_rgb_u8: []const u8,
    width: u32,
    height: u32,
    reg: Region,
    fmt: png.Format,
) error{ OutOfMemory, InvalidDimensions }![]u8 {
    const n_pix: usize = @as(usize, width) * height;
    if (width == 0 or height == 0 or edited_rgba.len != n_pix * 4 or src_rgb_u8.len != n_pix * 3) {
        return error.InvalidDimensions;
    }
    const ch: usize = if (fmt == .rgba) 4 else 3;
    const out = try gpa.alloc(u8, n_pix * ch);
    const pb = reg.toPixelBox(width, height);

    for (0..height) |y| {
        const y_u32: u32 = @intCast(y);
        for (0..width) |x| {
            const x_u32: u32 = @intCast(x);
            const pidx = y * width + x;
            const sp = pidx * 4;
            const rp = pidx * 3;
            const dp = pidx * ch;
            const alpha = featherAlpha(x_u32, y_u32, pb, reg.feather);

            if (alpha <= 0.0) {
                out[dp + 0] = src_rgb_u8[rp + 0];
                out[dp + 1] = src_rgb_u8[rp + 1];
                out[dp + 2] = src_rgb_u8[rp + 2];
                if (ch == 4) out[dp + 3] = 255;
            } else if (alpha >= 1.0) {
                for (0..ch) |c| {
                    const v = std.math.clamp((edited_rgba[sp + c] + 1.0) * 0.5, 0.0, 1.0);
                    out[dp + c] = @intFromFloat(@round(v * 255.0));
                }
            } else {
                const inv_a = 1.0 - alpha;
                for (0..3) |c| {
                    const ed = std.math.clamp((edited_rgba[sp + c] + 1.0) * 0.5, 0.0, 1.0) * 255.0;
                    const sr: f32 = @floatFromInt(src_rgb_u8[rp + c]);
                    out[dp + c] = @intFromFloat(@round(std.math.clamp(alpha * ed + inv_a * sr, 0.0, 255.0)));
                }
                if (ch == 4) {
                    const ed_a = std.math.clamp((edited_rgba[sp + 3] + 1.0) * 0.5, 0.0, 1.0) * 255.0;
                    out[dp + 3] = @intFromFloat(@round(std.math.clamp(alpha * ed_a + inv_a * 255.0, 0.0, 255.0)));
                }
            }
        }
    }
    return out;
}

/// Composites an Ideogram 4.6 `[0, 1]` NHWC RGB output onto exact source `u8` RGB bytes.
/// Every pixel strictly outside the feathered region is copied bit-for-bit from `src_rgb_u8`.
pub fn compositeRgb01F32ToU8(
    gpa: Allocator,
    edited_rgb: []const f32,
    src_rgb_u8: []const u8,
    width: u32,
    height: u32,
    reg: Region,
) error{ OutOfMemory, InvalidDimensions }![]u8 {
    const n_pix: usize = @as(usize, width) * height;
    if (width == 0 or height == 0 or edited_rgb.len != n_pix * 3 or src_rgb_u8.len != n_pix * 3) {
        return error.InvalidDimensions;
    }
    const out = try gpa.alloc(u8, n_pix * 3);
    const pb = reg.toPixelBox(width, height);

    for (0..height) |y| {
        const y_u32: u32 = @intCast(y);
        for (0..width) |x| {
            const x_u32: u32 = @intCast(x);
            const pidx = y * width + x;
            const rp = pidx * 3;
            const alpha = featherAlpha(x_u32, y_u32, pb, reg.feather);

            if (alpha <= 0.0) {
                out[rp + 0] = src_rgb_u8[rp + 0];
                out[rp + 1] = src_rgb_u8[rp + 1];
                out[rp + 2] = src_rgb_u8[rp + 2];
            } else if (alpha >= 1.0) {
                for (0..3) |c| {
                    const v = std.math.clamp(edited_rgb[rp + c], 0.0, 1.0);
                    out[rp + c] = @intFromFloat(@round(v * 255.0));
                }
            } else {
                const inv_a = 1.0 - alpha;
                for (0..3) |c| {
                    const ed = std.math.clamp(edited_rgb[rp + c], 0.0, 1.0) * 255.0;
                    const sr: f32 = @floatFromInt(src_rgb_u8[rp + c]);
                    out[rp + c] = @intFromFloat(@round(std.math.clamp(alpha * ed + inv_a * sr, 0.0, 255.0)));
                }
            }
        }
    }
    return out;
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
    const reg: Region = .{ .y0 = 250, .x0 = 250, .y1 = 750, .x1 = 750, .feather = 8 };
    const pb = reg.toPixelBox(w, h);

    const out_qwen = try compositeRgbaF32ToU8(gpa, &ed_rgba, &src_u8, w, h, reg, .rgb);
    defer gpa.free(out_qwen);
    const out_ideo = try compositeRgb01F32ToU8(gpa, &ed_rgb01, &src_u8, w, h, reg);
    defer gpa.free(out_ideo);

    for (0..h) |y| {
        for (0..w) |x| {
            const a = featherAlpha(@intCast(x), @intCast(y), pb, reg.feather);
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
