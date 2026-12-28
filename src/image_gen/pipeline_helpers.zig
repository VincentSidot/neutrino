//! Pure-CPU image preprocessing and deterministic Gaussian noise helpers
//! shared by `QwenImage21Pipeline` and `Ideogram46Pipeline`.

const std = @import("std");
const vision = @import("vision");

const Allocator = std.mem.Allocator;

fn sampleBilinearRgb01(rgb: vision.image.RgbImage, x_f: f32, y_f: f32) [3]f32 {
    const max_x: f32 = @floatFromInt(rgb.width - 1);
    const max_y: f32 = @floatFromInt(rgb.height - 1);
    const cx = std.math.clamp(x_f, 0.0, max_x);
    const cy = std.math.clamp(y_f, 0.0, max_y);
    const x0: usize = @intFromFloat(@floor(cx));
    const y0: usize = @intFromFloat(@floor(cy));
    const x1: usize = @min(x0 + 1, rgb.width - 1);
    const y1: usize = @min(y0 + 1, rgb.height - 1);
    const fx = cx - @as(f32, @floatFromInt(x0));
    const fy = cy - @as(f32, @floatFromInt(y0));
    const w00 = (1.0 - fx) * (1.0 - fy);
    const w10 = fx * (1.0 - fy);
    const w01 = (1.0 - fx) * fy;
    const w11 = fx * fy;
    const p00 = (y0 * rgb.width + x0) * 3;
    const p10 = (y0 * rgb.width + x1) * 3;
    const p01 = (y1 * rgb.width + x0) * 3;
    const p11 = (y1 * rgb.width + x1) * 3;
    var out: [3]f32 = undefined;
    for (0..3) |c| {
        const v00: f32 = @as(f32, @floatFromInt(rgb.pixels[p00 + c])) / 255.0;
        const v10: f32 = @as(f32, @floatFromInt(rgb.pixels[p10 + c])) / 255.0;
        const v01: f32 = @as(f32, @floatFromInt(rgb.pixels[p01 + c])) / 255.0;
        const v11: f32 = @as(f32, @floatFromInt(rgb.pixels[p11 + c])) / 255.0;
        out[c] = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11;
    }
    return out;
}

/// Converts an `RgbImage` to f32 `[target_h, target_w, 3|4]` (optional bilinear resize and `[-1, 1]` RGBA mapping).
pub fn convertRgbImage(
    gpa: Allocator,
    rgb: vision.image.RgbImage,
    target_w: u32,
    target_h: u32,
    comptime resize: bool,
    comptime rgba_m11: bool,
) error{OutOfMemory}![]f32 {
    const out_ch: usize = if (rgba_m11) 4 else 3;
    const out = try gpa.alloc(f32, @as(usize, target_h) * target_w * out_ch);
    const sx_scale: f32 = if (resize) @as(f32, @floatFromInt(rgb.width)) / @as(f32, @floatFromInt(target_w)) else 1.0;
    const sy_scale: f32 = if (resize) @as(f32, @floatFromInt(rgb.height)) / @as(f32, @floatFromInt(target_h)) else 1.0;
    for (0..target_h) |y| {
        const sy_f = if (resize) (@as(f32, @floatFromInt(y)) + 0.5) * sy_scale - 0.5 else 0.0;
        const sy = if (!resize) @min(y, rgb.height - 1) else 0;
        for (0..target_w) |x| {
            const c: [3]f32 = if (resize)
                sampleBilinearRgb01(rgb, (@as(f32, @floatFromInt(x)) + 0.5) * sx_scale - 0.5, sy_f)
            else blk: {
                const sp = (sy * rgb.width + @min(x, rgb.width - 1)) * 3;
                break :blk .{
                    @as(f32, @floatFromInt(rgb.pixels[sp + 0])) / 255.0,
                    @as(f32, @floatFromInt(rgb.pixels[sp + 1])) / 255.0,
                    @as(f32, @floatFromInt(rgb.pixels[sp + 2])) / 255.0,
                };
            };
            const dp = (y * target_w + x) * out_ch;
            if (rgba_m11) {
                out[dp + 0] = c[0] * 2.0 - 1.0;
                out[dp + 1] = c[1] * 2.0 - 1.0;
                out[dp + 2] = c[2] * 2.0 - 1.0;
                out[dp + 3] = 1.0;
            } else {
                out[dp + 0] = c[0];
                out[dp + 1] = c[1];
                out[dp + 2] = c[2];
            }
        }
    }
    return out;
}

/// Bilinear-resizes `rgb` to `[target_h, target_w, 3]` f32 in `[0, 1]`.
pub fn rgbToF3201Resize(gpa: Allocator, rgb: vision.image.RgbImage, target_w: u32, target_h: u32) error{OutOfMemory}![]f32 {
    return convertRgbImage(gpa, rgb, target_w, target_h, true, false);
}

/// Crops/clamps `rgb` to `[target_h, target_w, 3]` f32 in `[0, 1]`.
pub fn rgbToF3201Crop(gpa: Allocator, rgb: vision.image.RgbImage, target_w: u32, target_h: u32) error{OutOfMemory}![]f32 {
    return convertRgbImage(gpa, rgb, target_w, target_h, false, false);
}

/// Bilinear-resizes `rgb` to `[target_h, target_w, 4]` RGBA f32 in `[-1, 1]` with `alpha = 1.0`.
pub fn rgbToRgbaF32Resize(gpa: Allocator, rgb: vision.image.RgbImage, target_w: u32, target_h: u32) error{OutOfMemory}![]f32 {
    return convertRgbImage(gpa, rgb, target_w, target_h, true, true);
}

/// Crops/clamps `rgb` to `[target_h, target_w, 4]` RGBA f32 in `[-1, 1]` with `alpha = 1.0`.
pub fn rgbToRgbaF32Crop(gpa: Allocator, rgb: vision.image.RgbImage, target_w: u32, target_h: u32) error{OutOfMemory}![]f32 {
    return convertRgbImage(gpa, rgb, target_w, target_h, false, true);
}

/// Fills `buf` with Box-Muller standard normal noise seeded by `seed`.
pub fn fillGaussian(buf: []f32, seed: u64) void {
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

test "bilinear resize helpers preserve constant images and output exact ranges (#112)" {
    const gpa = std.testing.allocator;
    var pixels = [_]u8{
        255, 128, 0, 255, 128, 0,
        255, 128, 0, 255, 128, 0,
    };
    const img: vision.image.RgbImage = .{ .width = 2, .height = 2, .pixels = &pixels };

    const rgb01 = try rgbToF3201Resize(gpa, img, 4, 4);
    defer gpa.free(rgb01);
    try std.testing.expectEqual(@as(usize, 4 * 4 * 3), rgb01.len);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), rgb01[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 128.0 / 255.0), rgb01[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), rgb01[2], 1e-5);

    const rgba = try rgbToRgbaF32Resize(gpa, img, 4, 4);
    defer gpa.free(rgba);
    try std.testing.expectEqual(@as(usize, 4 * 4 * 4), rgba.len);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), rgba[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), rgba[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), rgba[3], 1e-5);
}
