//! Pure-Zig image decoding (PNG, baseline JPEG, BMP, PPM) and Qwen3-VL / Qwen4
//! visual preprocessing (`smart_resize`, Pillow 22-bit fixed-point bicubic
//! resampling, and CHW normalisation).
//!
//! No external C dependencies. Matches `llama.cpp`'s `mtmd-image.cpp`
//! (`mtmd_image_preprocessor_qwen3vl` + `resize_pillow`) so the downstream ViT
//! sees the exact same normalised pixel tensor.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Optional progress callback for vision encoding (`#188`: images or parts).
pub const VisionProgressHook = struct {
    ctx: *anyopaque,
    onProgressFn: *const fn (ctx: *anyopaque, done: u32, total: u32, is_parts: bool) void,

    /// Reports vision progress (`done` out of `total` images or parts).
    pub fn report(self: VisionProgressHook, done: u32, total: u32, is_parts: bool) void {
        self.onProgressFn(self.ctx, done, total, is_parts);
    }
};

/// Decoded 8-bit RGB image in row-major interleaved `RGBRGB...` layout.
pub const RgbImage = struct {
    width: u32,
    height: u32,
    pixels: []u8,

    /// Release the owned pixel buffer.
    pub fn deinit(self: *RgbImage, gpa: Allocator) void {
        gpa.free(self.pixels);
        self.* = undefined;
    }
};

/// Preprocessing parameters for Qwen3-VL / Qwen4 and Pixtral vision models.
pub const PreprocessOpts = struct {
    patch_size: u32 = 16,
    merge_size: u32 = 2,
    /// Minimum pixel count (`8 * 32 * 32 = 8192` in `llama.cpp`).
    min_pixels: u64 = 8 * 32 * 32,
    /// Maximum pixel count (`46 * 46 * 32 * 32 = 2,166,784` default cap in `llama.cpp`).
    max_pixels: u64 = 46 * 46 * 32 * 32,
    /// Longest-edge pixel cap for Pixtral (`1540` in NemoChonk; `0` = unused).
    max_image_size: u32 = 0,
    mean: [3]f32 = .{ 0.5, 0.5, 0.5 },
    std_dev: [3]f32 = .{ 0.5, 0.5, 0.5 },

    /// Pixtral / NemoChonk-Nano-95B-A7B preprocessing preset (`patch=14`, `merge=2`,
    /// `max_image_size=1540`, CLIP mean/std).
    pub fn pixtral() PreprocessOpts {
        return .{
            .patch_size = 14,
            .merge_size = 2,
            .min_pixels = 28 * 28,
            .max_pixels = 1540 * 1540,
            .max_image_size = 1540,
            .mean = .{ 0.48145466, 0.4578275, 0.40821073 },
            .std_dev = .{ 0.26862954, 0.26130258, 0.27577711 },
        };
    }
};

/// Preprocessed floating-point image ready for the ViT patch convolution.
pub const PreprocessedImage = struct {
    /// Resized pixel width (multiple of `patch_size * merge_size`).
    width: u32,
    /// Resized pixel height (multiple of `patch_size * merge_size`).
    height: u32,
    /// Merged visual token grid width (`width / (patch_size * merge_size)`).
    nx: u32,
    /// Merged visual token grid height (`height / (patch_size * merge_size)`).
    ny: u32,
    /// Normalised planar CHW pixels `[3][height][width]`.
    chw: []f32,

    /// Total number of merged image tokens emitted into the LLM (`nx * ny`).
    pub fn nTokens(self: PreprocessedImage) u32 {
        return self.nx * self.ny;
    }

    /// Release the owned planar F32 buffer.
    pub fn deinit(self: *PreprocessedImage, gpa: Allocator) void {
        gpa.free(self.chw);
        self.* = undefined;
    }
};

/// Errors returned by image decoding and preprocessing.
pub const Error = error{
    OutOfMemory,
    UnsupportedFormat,
    InvalidImage,
    ImageTooLarge,
    InvalidBase64,
};

const max_image_dim: u32 = 16384;
const max_raw_bytes: usize = 128 * 1024 * 1024;

/// Image pixel dimensions decoded from a container header (`#181`).
pub const ImageDimensions = struct {
    width: u32,
    height: u32,
};

/// Fast header-only dimension probe for PNG, JPEG, BMP, and binary PPM (`P6`) (`#181`).
/// Allocates zero heap memory and validates the header in `< 0.1 ms` before GPU work starts.
pub fn peekDimensions(bytes: []const u8) Error!ImageDimensions {
    if (bytes.len >= 24 and std.mem.eql(u8, bytes[0..8], "\x89PNG\r\n\x1a\n")) {
        if (!std.mem.eql(u8, bytes[12..16], "IHDR")) return error.InvalidImage;
        const w = std.mem.readInt(u32, bytes[16..20], .big);
        const h = std.mem.readInt(u32, bytes[20..24], .big);
        if (w == 0 or h == 0) return error.InvalidImage;
        if (w > max_image_dim or h > max_image_dim) return error.ImageTooLarge;
        return .{ .width = w, .height = h };
    }
    if (bytes.len >= 4 and bytes[0] == 0xff and bytes[1] == 0xd8) {
        var pos: usize = 2;
        while (pos + 4 <= bytes.len) {
            if (bytes[pos] != 0xff) return error.InvalidImage;
            while (pos < bytes.len and bytes[pos] == 0xff) pos += 1;
            if (pos >= bytes.len) break;
            const marker = bytes[pos];
            pos += 1;
            if (marker == 0xd9 or marker == 0xda) break; // EOI / SOS
            if (marker == 0x01 or (marker >= 0xd0 and marker <= 0xd7)) continue; // standalone
            if (pos + 2 > bytes.len) return error.InvalidImage;
            const seg_len: usize = std.mem.readInt(u16, bytes[pos..][0..2], .big);
            if (seg_len < 2 or pos + seg_len > bytes.len) return error.InvalidImage;
            const is_sof = (marker >= 0xc0 and marker <= 0xc3) or (marker >= 0xc5 and marker <= 0xc7) or
                (marker >= 0xc9 and marker <= 0xcb) or (marker >= 0xcd and marker <= 0xcf);
            if (is_sof) {
                if (seg_len < 7) return error.InvalidImage;
                const h: u32 = std.mem.readInt(u16, bytes[pos + 3 ..][0..2], .big);
                const w: u32 = std.mem.readInt(u16, bytes[pos + 5 ..][0..2], .big);
                if (w == 0 or h == 0) return error.InvalidImage;
                if (w > max_image_dim or h > max_image_dim) return error.ImageTooLarge;
                return .{ .width = w, .height = h };
            }
            pos += seg_len;
        }
        return error.InvalidImage;
    }
    if (bytes.len >= 26 and bytes[0] == 'B' and bytes[1] == 'M') {
        const w_i = std.mem.readInt(i32, bytes[18..22], .little);
        const h_i = std.mem.readInt(i32, bytes[22..26], .little);
        if (w_i <= 0 or h_i == 0) return error.InvalidImage;
        const w: u32 = @intCast(w_i);
        const h: u32 = @intCast(@abs(h_i));
        if (w > max_image_dim or h > max_image_dim) return error.ImageTooLarge;
        return .{ .width = w, .height = h };
    }
    if (bytes.len >= 7 and bytes[0] == 'P' and bytes[1] == '6') {
        var pos: usize = 2;
        const w = peekPpmUint(bytes, &pos) orelse return error.InvalidImage;
        const h = peekPpmUint(bytes, &pos) orelse return error.InvalidImage;
        if (w == 0 or h == 0) return error.InvalidImage;
        if (w > max_image_dim or h > max_image_dim) return error.ImageTooLarge;
        return .{ .width = w, .height = h };
    }
    return error.UnsupportedFormat;
}

fn peekPpmUint(bytes: []const u8, pos: *usize) ?u32 {
    while (pos.* < bytes.len) {
        const c = bytes[pos.*];
        if (c == '#') {
            while (pos.* < bytes.len and bytes[pos.*] != '\n') pos.* += 1;
            continue;
        }
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            pos.* += 1;
            continue;
        }
        break;
    }
    const start = pos.*;
    while (pos.* < bytes.len and bytes[pos.*] >= '0' and bytes[pos.*] <= '9') pos.* += 1;
    if (pos.* == start) return null;
    return std.fmt.parseInt(u32, bytes[start..pos.*], 10) catch null;
}

/// Decode a PNG, baseline JPEG, 24/32-bit BMP, or binary PPM (`P6`) byte slice
/// into an owned 8-bit RGB image.
pub fn decode(gpa: Allocator, bytes: []const u8) Error!RgbImage {
    if (bytes.len >= 8 and std.mem.eql(u8, bytes[0..8], "\x89PNG\r\n\x1a\n")) {
        return decodePng(gpa, bytes);
    }
    if (bytes.len >= 2 and bytes[0] == 0xff and bytes[1] == 0xd8) {
        return decodeJpeg(gpa, bytes);
    }
    if (bytes.len >= 54 and bytes[0] == 'B' and bytes[1] == 'M') {
        return decodeBmp(gpa, bytes);
    }
    if (bytes.len >= 3 and bytes[0] == 'P' and bytes[1] == '6') {
        return decodePpm(gpa, bytes);
    }
    return error.UnsupportedFormat;
}

/// Decode a `data:image/...;base64,<payload>` URI (or raw base64 bytes) into its
/// raw encoded image byte slice (`PNG`, `JPEG`, `BMP`, `PPM`). Caller owns the returned slice.
pub fn decodeDataUriRaw(gpa: Allocator, uri: []const u8) Error![]u8 {
    var payload = std.mem.trim(u8, uri, " \t\r\n");
    if (std.mem.startsWith(u8, payload, "data:")) {
        const comma = std.mem.findScalar(u8, payload, ',') orelse return error.InvalidBase64;
        payload = payload[comma + 1 ..];
    }
    // Strip optional whitespace/newlines inside base64 strings.
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(gpa);
    try clean.ensureTotalCapacity(gpa, payload.len);
    for (payload) |ch| {
        if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') continue;
        clean.appendAssumeCapacity(ch);
    }
    const decoder = std.base64.standard.Decoder;
    const dec_len = decoder.calcSizeForSlice(clean.items) catch return error.InvalidBase64;
    const raw = try gpa.alloc(u8, dec_len);
    errdefer gpa.free(raw);
    decoder.decode(raw, clean.items) catch return error.InvalidBase64;
    return raw;
}

/// Decode a `data:image/...;base64,<payload>` URI (or raw base64 bytes) into an
/// owned 8-bit RGB image.
pub fn decodeDataUri(gpa: Allocator, uri: []const u8) Error!RgbImage {
    const raw = try decodeDataUriRaw(gpa, uri);
    defer gpa.free(raw);
    return decode(gpa, raw);
}

// ============================================================================
// Qwen3-VL / Qwen4 preprocessing (smart_resize + Pillow bicubic + CHW norm)
// ============================================================================

/// IEEE round-half-to-even (`std::nearbyint` / Python `round()`).
fn roundHalfEven(val: f64) i64 {
    const fl = @floor(val);
    const frac = val - fl;
    const base: i64 = @intFromFloat(fl);
    if (frac > 0.5) return base + 1;
    if (frac < 0.5) return base;
    return if ((base & 1) == 0) base else base + 1;
}

/// Exact Qwen3-VL / Qwen4 `smart_resize` matching `mtmd-image.cpp:865-890`.
pub fn smartResize(width: u32, height: u32, factor: u32, min_pixels: u64, max_pixels: u64) struct { width: u32, height: u32 } {
    std.debug.assert(width > 0 and height > 0 and factor > 0);
    const h: f64 = @floatFromInt(height);
    const w: f64 = @floatFromInt(width);
    const f: f64 = @floatFromInt(factor);
    const max_p: f64 = @floatFromInt(max_pixels);
    const min_p: f64 = @floatFromInt(min_pixels);

    var h_bar: i64 = roundHalfEven(h / f) * @as(i64, factor);
    var w_bar: i64 = roundHalfEven(w / f) * @as(i64, factor);

    const area: i128 = @as(i128, h_bar) * @as(i128, w_bar);
    if (area > @as(i128, max_pixels)) {
        const beta = @sqrt((h * w) / max_p);
        h_bar = @as(i64, @intFromFloat(@floor(h / beta / f))) * @as(i64, factor);
        w_bar = @as(i64, @intFromFloat(@floor(w / beta / f))) * @as(i64, factor);
    } else if (area < @as(i128, min_pixels)) {
        const beta = @sqrt(min_p / (h * w));
        h_bar = @as(i64, @intFromFloat(@ceil(h * beta / f))) * @as(i64, factor);
        w_bar = @as(i64, @intFromFloat(@ceil(w * beta / f))) * @as(i64, factor);
    }

    const out_w: u32 = @intCast(@max(@as(i64, factor), w_bar));
    const out_h: u32 = @intCast(@max(@as(i64, factor), h_bar));
    return .{ .width = out_w, .height = out_h };
}

fn bicubicFilter(x_in: f64) f64 {
    const x = @abs(x_in);
    const a: f64 = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

inline fn clipU8(val: i32) u8 {
    if (val <= 0) return 0;
    if (val >= 255) return 255;
    return @intCast(val);
}

const ResampleTable = struct {
    ksize: usize,
    bounds: []i32,
    weights: []i32,

    fn deinit(self: *ResampleTable, gpa: Allocator) void {
        gpa.free(self.bounds);
        gpa.free(self.weights);
    }
};

const pillow_precision_bits: u5 = 22;

fn precomputeBicubicWeights(gpa: Allocator, in_size: u32, out_size: u32) Allocator.Error!ResampleTable {
    const scale: f64 = @as(f64, @floatFromInt(in_size)) / @as(f64, @floatFromInt(out_size));
    const filterscale: f64 = if (scale < 1.0) 1.0 else scale;
    const support: f64 = 2.0 * filterscale;
    const ksize: usize = @as(usize, @intFromFloat(@ceil(support))) * 2 + 1;

    const bounds = try gpa.alloc(i32, @as(usize, out_size) * 2);
    errdefer gpa.free(bounds);
    const weights = try gpa.alloc(i32, @as(usize, out_size) * ksize);
    errdefer gpa.free(weights);
    const pre_weights = try gpa.alloc(f64, @as(usize, out_size) * ksize);
    defer gpa.free(pre_weights);

    const inv_fs: f64 = 1.0 / filterscale;
    const in_i: i32 = @intCast(in_size);
    for (0..out_size) |xx| {
        const center: f64 = (@as(f64, @floatFromInt(xx)) + 0.5) * scale;
        var xmin: i32 = @intFromFloat(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        var xmax: i32 = @intFromFloat(center + support + 0.5);
        if (xmax > in_i) xmax = in_i;
        const xcnt: i32 = xmax - xmin;

        var ww: f64 = 0.0;
        const row = pre_weights[xx * ksize .. (xx + 1) * ksize];
        var x: i32 = 0;
        while (x < xcnt) : (x += 1) {
            const dist = (@as(f64, @floatFromInt(x + xmin)) - center + 0.5) * inv_fs;
            const w = bicubicFilter(dist);
            row[@intCast(x)] = w;
            ww += w;
        }
        if (ww != 0.0) {
            x = 0;
            while (x < xcnt) : (x += 1) {
                row[@intCast(x)] /= ww;
            }
        }
        var pad: usize = @intCast(@max(0, xcnt));
        while (pad < ksize) : (pad += 1) {
            row[pad] = 0.0;
        }
        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = xcnt;
    }

    const fxp_scale: f64 = @floatFromInt(@as(u32, 1) << pillow_precision_bits);
    for (pre_weights, weights) |pw, *out_w| {
        const rounded = pw * fxp_scale + (if (pw < 0.0) @as(f64, -0.5) else @as(f64, 0.5));
        out_w.* = @intFromFloat(rounded);
    }

    return .{ .ksize = ksize, .bounds = bounds, .weights = weights };
}

/// Exact Pillow 2-pass separable 22-bit fixed-point bicubic resize (`a = -0.5`),
/// matching `mtmd-image.cpp:resize_pillow`.
pub fn resizeBicubicPillow(gpa: Allocator, src: RgbImage, target_w: u32, target_h: u32) Error!RgbImage {
    if (target_w == 0 or target_h == 0 or target_w > max_image_dim or target_h > max_image_dim) {
        return error.InvalidImage;
    }
    if (src.width == target_w and src.height == target_h) {
        const copy = try gpa.dupe(u8, src.pixels);
        return .{ .width = target_w, .height = target_h, .pixels = copy };
    }

    var cur_pixels: []const u8 = src.pixels;
    var owned_horiz: ?[]u8 = null;
    defer if (owned_horiz) |buf| gpa.free(buf);
    var cur_w: u32 = src.width;

    // Pass 1: Horizontal
    if (src.width != target_w) {
        var htab = try precomputeBicubicWeights(gpa, src.width, target_w);
        defer htab.deinit(gpa);

        const h_out = try gpa.alloc(u8, @as(usize, target_w) * src.height * 3);
        const half: i32 = @as(i32, 1) << (pillow_precision_bits - 1);
        for (0..src.height) |yy| {
            const src_row = src.pixels[yy * src.width * 3 ..];
            const dst_row = h_out[yy * target_w * 3 ..];
            for (0..target_w) |xx| {
                const xmin: usize = @intCast(htab.bounds[xx * 2 + 0]);
                const xcnt: usize = @intCast(htab.bounds[xx * 2 + 1]);
                const kw = htab.weights[xx * htab.ksize ..];
                var ss0: i32 = half;
                var ss1: i32 = half;
                var ss2: i32 = half;
                for (0..xcnt) |x| {
                    const p_off = (xmin + x) * 3;
                    const w = kw[x];
                    ss0 += @as(i32, src_row[p_off + 0]) * w;
                    ss1 += @as(i32, src_row[p_off + 1]) * w;
                    ss2 += @as(i32, src_row[p_off + 2]) * w;
                }
                dst_row[xx * 3 + 0] = clipU8(ss0 >> pillow_precision_bits);
                dst_row[xx * 3 + 1] = clipU8(ss1 >> pillow_precision_bits);
                dst_row[xx * 3 + 2] = clipU8(ss2 >> pillow_precision_bits);
            }
        }
        owned_horiz = h_out;
        cur_pixels = h_out;
        cur_w = target_w;
    }

    // Pass 2: Vertical
    if (src.height == target_h) {
        if (owned_horiz) |h_out| {
            owned_horiz = null;
            return .{ .width = target_w, .height = target_h, .pixels = h_out };
        }
        const copy = try gpa.dupe(u8, cur_pixels);
        return .{ .width = target_w, .height = target_h, .pixels = copy };
    }

    var vtab = try precomputeBicubicWeights(gpa, src.height, target_h);
    defer vtab.deinit(gpa);

    const row_elems: usize = @as(usize, cur_w) * 3;
    const v_out = try gpa.alloc(u8, row_elems * target_h);
    errdefer gpa.free(v_out);
    const acc = try gpa.alloc(i32, row_elems);
    defer gpa.free(acc);

    const half: i32 = @as(i32, 1) << (pillow_precision_bits - 1);
    for (0..target_h) |yy| {
        const ymin: usize = @intCast(vtab.bounds[yy * 2 + 0]);
        const ycnt: usize = @intCast(vtab.bounds[yy * 2 + 1]);
        const kw = vtab.weights[yy * vtab.ksize ..];
        @memset(acc, half);
        for (0..ycnt) |y| {
            const src_row = cur_pixels[(ymin + y) * row_elems .. (ymin + y + 1) * row_elems];
            const w = kw[y];
            for (0..row_elems) |i| {
                acc[i] += @as(i32, src_row[i]) * w;
            }
        }
        const dst_row = v_out[yy * row_elems .. (yy + 1) * row_elems];
        for (0..row_elems) |i| {
            dst_row[i] = clipU8(acc[i] >> pillow_precision_bits);
        }
    }

    return .{ .width = target_w, .height = target_h, .pixels = v_out };
}

/// Preprocess an RGB image for Qwen3-VL / Qwen4: `smart_resize`, Pillow
/// bicubic resize, and planar CHW `(px/255 - mean) / std` normalisation.
pub fn preprocessQwen3Vl(gpa: Allocator, src: RgbImage, opts: PreprocessOpts) Error!PreprocessedImage {
    const factor = opts.patch_size * opts.merge_size;
    const target = smartResize(src.width, src.height, factor, opts.min_pixels, opts.max_pixels);
    var resized = try resizeBicubicPillow(gpa, src, target.width, target.height);
    defer resized.deinit(gpa);

    const n_pix: usize = @as(usize, target.width) * target.height;
    const chw = try gpa.alloc(f32, n_pix * 3);
    errdefer gpa.free(chw);

    const inv255: f32 = 1.0 / 255.0;
    const inv_std = [3]f32{ 1.0 / opts.std_dev[0], 1.0 / opts.std_dev[1], 1.0 / opts.std_dev[2] };
    for (0..n_pix) |i| {
        const r = (@as(f32, @floatFromInt(resized.pixels[i * 3 + 0])) * inv255 - opts.mean[0]) * inv_std[0];
        const g = (@as(f32, @floatFromInt(resized.pixels[i * 3 + 1])) * inv255 - opts.mean[1]) * inv_std[1];
        const b = (@as(f32, @floatFromInt(resized.pixels[i * 3 + 2])) * inv255 - opts.mean[2]) * inv_std[2];
        chw[i] = r;
        chw[n_pix + i] = g;
        chw[2 * n_pix + i] = b;
    }

    return .{
        .width = target.width,
        .height = target.height,
        .nx = target.width / factor,
        .ny = target.height / factor,
        .chw = chw,
    };
}

/// Exact Pixtral resize target dimensions matching `PixtralImageProcessor.get_resize_output_image_size`
/// with `factor = patch_size * spatial_merge_size` (`28`) and `max_image_size` (`1540`).
/// Preserves aspect ratio when either edge exceeds `max_image_size`, then rounds each
/// dimension up to a multiple of `factor` (`(dim - 1) / factor + 1`).
pub fn pixtralResizeDims(width: u32, height: u32, max_size: u32, factor: u32) struct { width: u32, height: u32 } {
    std.debug.assert(width > 0 and height > 0 and max_size > 0 and factor > 0);
    var h: u32 = height;
    var w: u32 = width;
    const max_f: f64 = @floatFromInt(max_size);
    const ratio = @max(@as(f64, @floatFromInt(h)) / max_f, @as(f64, @floatFromInt(w)) / max_f);
    if (ratio > 1.0) {
        h = @max(@as(u32, 1), @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(h)) / ratio))));
        w = @max(@as(u32, 1), @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(w)) / ratio))));
    }
    const ny: u32 = (h - 1) / factor + 1;
    const nx: u32 = (w - 1) / factor + 1;
    return .{ .width = nx * factor, .height = ny * factor };
}

/// Preprocess an RGB image for Pixtral / NemoChonk: aspect-preserving resize aligned
/// to `patch_size * merge_size` (`28`) capped at `max_image_size` (`1540`), Pillow
/// bicubic resampling, and planar CHW CLIP `(px/255 - mean) / std` normalisation.
pub fn preprocessPixtral(gpa: Allocator, src: RgbImage, opts: PreprocessOpts) Error!PreprocessedImage {
    if (src.width == 0 or src.height == 0) return error.InvalidImage;
    const factor = opts.patch_size * opts.merge_size;
    const max_size = if (opts.max_image_size > 0) opts.max_image_size else 1540;
    const target = pixtralResizeDims(src.width, src.height, max_size, factor);
    var resized = try resizeBicubicPillow(gpa, src, target.width, target.height);
    defer resized.deinit(gpa);

    const n_pix: usize = @as(usize, target.width) * target.height;
    const chw = try gpa.alloc(f32, n_pix * 3);
    errdefer gpa.free(chw);

    const inv255: f32 = 1.0 / 255.0;
    const inv_std = [3]f32{ 1.0 / opts.std_dev[0], 1.0 / opts.std_dev[1], 1.0 / opts.std_dev[2] };
    for (0..n_pix) |i| {
        const r = (@as(f32, @floatFromInt(resized.pixels[i * 3 + 0])) * inv255 - opts.mean[0]) * inv_std[0];
        const g = (@as(f32, @floatFromInt(resized.pixels[i * 3 + 1])) * inv255 - opts.mean[1]) * inv_std[1];
        const b = (@as(f32, @floatFromInt(resized.pixels[i * 3 + 2])) * inv255 - opts.mean[2]) * inv_std[2];
        chw[i] = r;
        chw[n_pix + i] = g;
        chw[2 * n_pix + i] = b;
    }

    return .{
        .width = target.width,
        .height = target.height,
        .nx = target.width / factor,
        .ny = target.height / factor,
        .chw = chw,
    };
}

// ============================================================================
// Pure-Zig PNG decoder (RFC 2083, non-interlaced 8-bit Gray/RGB/PLTE/GA/RGBA)
// ============================================================================

fn paethPredictor(a: u8, b: u8, c: u8) u8 {
    const ai: i32 = a;
    const bi: i32 = b;
    const ci: i32 = c;
    const p = ai + bi - ci;
    const pa = @abs(p - ai);
    const pb = @abs(p - bi);
    const pc = @abs(p - ci);
    if (pa <= pb and pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

fn decodePng(gpa: Allocator, bytes: []const u8) Error!RgbImage {
    var pos: usize = 8;
    var width: u32 = 0;
    var height: u32 = 0;
    var bit_depth: u8 = 0;
    var color_type: u8 = 0;
    var interlace: u8 = 0;
    var have_ihdr = false;

    var palette: [256 * 3]u8 = undefined;
    var palette_len: usize = 0;

    var idat: std.ArrayList(u8) = .empty;
    defer idat.deinit(gpa);

    while (pos + 12 <= bytes.len) {
        const chunk_len = std.mem.readInt(u32, bytes[pos..][0..4], .big);
        const chunk_type = bytes[pos + 4 .. pos + 8];
        pos += 8;
        if (pos + chunk_len + 4 > bytes.len) return error.InvalidImage;
        const data = bytes[pos .. pos + chunk_len];
        pos += chunk_len + 4; // skip CRC

        if (std.mem.eql(u8, chunk_type, "IHDR")) {
            if (data.len != 13) return error.InvalidImage;
            width = std.mem.readInt(u32, data[0..4], .big);
            height = std.mem.readInt(u32, data[4..8], .big);
            bit_depth = data[8];
            color_type = data[9];
            const compression = data[10];
            const filter_method = data[11];
            interlace = data[12];
            if (width == 0 or height == 0 or width > max_image_dim or height > max_image_dim) {
                return error.ImageTooLarge;
            }
            if (compression != 0 or filter_method != 0) return error.InvalidImage;
            if (interlace != 0) return error.UnsupportedFormat;
            if (bit_depth != 8 and bit_depth != 16) return error.UnsupportedFormat;
            have_ihdr = true;
        } else if (std.mem.eql(u8, chunk_type, "PLTE")) {
            if (data.len % 3 != 0 or data.len > palette.len) return error.InvalidImage;
            @memcpy(palette[0..data.len], data);
            palette_len = data.len / 3;
        } else if (std.mem.eql(u8, chunk_type, "IDAT")) {
            try idat.appendSlice(gpa, data);
        } else if (std.mem.eql(u8, chunk_type, "IEND")) {
            break;
        }
    }

    if (!have_ihdr or idat.items.len == 0) return error.InvalidImage;

    const channels: usize = switch (color_type) {
        0 => 1, // Grayscale
        2 => 3, // RGB
        3 => 1, // Indexed palette
        4 => 2, // Grayscale + Alpha
        6 => 4, // RGBA
        else => return error.UnsupportedFormat,
    };
    if (color_type == 3 and (bit_depth != 8 or palette_len == 0)) return error.UnsupportedFormat;

    const bytes_per_sample: usize = bit_depth / 8;
    const bpp: usize = channels * bytes_per_sample;
    const row_bytes: usize = @as(usize, width) * bpp;
    const expected_raw: usize = @as(usize, height) * (1 + row_bytes);
    if (expected_raw > max_raw_bytes) return error.ImageTooLarge;

    // Inflate zlib stream.
    var in_reader = std.Io.Reader.fixed(idat.items);
    const window = try gpa.alloc(u8, std.compress.flate.max_window_len);
    defer gpa.free(window);
    var decomp = std.compress.flate.Decompress.init(&in_reader, .zlib, window);
    const raw = decomp.reader.allocRemaining(gpa, .limited(expected_raw + 64)) catch return error.InvalidImage;
    defer gpa.free(raw);
    if (raw.len < expected_raw) return error.InvalidImage;

    // Reconstruct filtered scanlines.
    const prev = try gpa.alloc(u8, row_bytes);
    defer gpa.free(prev);
    @memset(prev, 0);
    const cur = try gpa.alloc(u8, row_bytes);
    defer gpa.free(cur);

    const out = try gpa.alloc(u8, @as(usize, width) * height * 3);
    errdefer gpa.free(out);

    for (0..height) |y| {
        const line = raw[y * (1 + row_bytes) .. (y + 1) * (1 + row_bytes)];
        const filter = line[0];
        const src_line = line[1..];
        switch (filter) {
            0 => @memcpy(cur, src_line),
            1 => {
                for (0..row_bytes) |i| {
                    const left: u8 = if (i >= bpp) cur[i - bpp] else 0;
                    cur[i] = src_line[i] +% left;
                }
            },
            2 => {
                for (0..row_bytes) |i| {
                    cur[i] = src_line[i] +% prev[i];
                }
            },
            3 => {
                for (0..row_bytes) |i| {
                    const left: u16 = if (i >= bpp) cur[i - bpp] else 0;
                    const up: u16 = prev[i];
                    cur[i] = src_line[i] +% @as(u8, @intCast((left + up) >> 1));
                }
            },
            4 => {
                for (0..row_bytes) |i| {
                    const left: u8 = if (i >= bpp) cur[i - bpp] else 0;
                    const up: u8 = prev[i];
                    const up_left: u8 = if (i >= bpp) prev[i - bpp] else 0;
                    cur[i] = src_line[i] +% paethPredictor(left, up, up_left);
                }
            },
            else => return error.InvalidImage,
        }

        const dst_row = out[y * width * 3 .. (y + 1) * width * 3];
        for (0..width) |x| {
            const p = cur[x * bpp ..];
            switch (color_type) {
                0 => {
                    const g = p[0];
                    dst_row[x * 3 + 0] = g;
                    dst_row[x * 3 + 1] = g;
                    dst_row[x * 3 + 2] = g;
                },
                2 => {
                    dst_row[x * 3 + 0] = p[0];
                    dst_row[x * 3 + 1] = p[bytes_per_sample];
                    dst_row[x * 3 + 2] = p[2 * bytes_per_sample];
                },
                3 => {
                    const idx = p[0];
                    if (idx >= palette_len) return error.InvalidImage;
                    dst_row[x * 3 + 0] = palette[@as(usize, idx) * 3 + 0];
                    dst_row[x * 3 + 1] = palette[@as(usize, idx) * 3 + 1];
                    dst_row[x * 3 + 2] = palette[@as(usize, idx) * 3 + 2];
                },
                4 => {
                    const g = p[0];
                    dst_row[x * 3 + 0] = g;
                    dst_row[x * 3 + 1] = g;
                    dst_row[x * 3 + 2] = g;
                },
                6 => {
                    dst_row[x * 3 + 0] = p[0];
                    dst_row[x * 3 + 1] = p[bytes_per_sample];
                    dst_row[x * 3 + 2] = p[2 * bytes_per_sample];
                },
                else => unreachable,
            }
        }
        @memcpy(prev, cur);
    }

    return .{ .width = width, .height = height, .pixels = out };
}

// ============================================================================
// Pure-Zig Baseline JPEG decoder (SOF0, 8-bit 1/3-component YCbCr / Gray)
// ============================================================================

const jpeg_zigzag = [64]u8{
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

const JpegHuffman = struct {
    valid: bool = false,
    max_code: [17]i32 = @splat(0),
    val_offset: [17]i32 = @splat(0),
    values: [256]u8 = @splat(0),
    num_values: usize = 0,

    fn build(self: *JpegHuffman, counts: [16]u8, vals: []const u8) Error!void {
        var total: usize = 0;
        for (counts) |c| total += c;
        if (total > 256 or vals.len < total) return error.InvalidImage;
        @memcpy(self.values[0..total], vals[0..total]);
        self.num_values = total;

        var code: i32 = 0;
        var k: i32 = 0;
        for (1..17) |bits| {
            const cnt: i32 = counts[bits - 1];
            if (cnt == 0) {
                self.max_code[bits] = -1;
            } else {
                self.val_offset[bits] = k - code;
                code += cnt;
                self.max_code[bits] = code - 1;
                k += cnt;
            }
            code <<= 1;
        }
        self.valid = true;
    }
};

const JpegBitReader = struct {
    data: []const u8,
    pos: usize,
    bit_buf: u64 = 0,
    bit_cnt: u8 = 0,
    marker: u8 = 0,

    fn fill(self: *JpegBitReader) void {
        while (self.bit_cnt <= 24) {
            if (self.pos >= self.data.len) {
                self.bit_buf <<= 8;
                self.bit_cnt += 8;
                continue;
            }
            const b = self.data[self.pos];
            if (b == 0xff) {
                if (self.pos + 1 < self.data.len) {
                    const next = self.data[self.pos + 1];
                    if (next == 0x00) {
                        self.pos += 2;
                        self.bit_buf = (self.bit_buf << 8) | 0xff;
                        self.bit_cnt += 8;
                        continue;
                    } else if (next == 0xff) {
                        self.pos += 1;
                        continue;
                    } else {
                        self.marker = next;
                        self.bit_buf <<= 8;
                        self.bit_cnt += 8;
                        continue;
                    }
                }
            }
            self.pos += 1;
            self.bit_buf = (self.bit_buf << 8) | b;
            self.bit_cnt += 8;
        }
    }

    fn readBit(self: *JpegBitReader) u32 {
        if (self.bit_cnt == 0) self.fill();
        self.bit_cnt -= 1;
        return @intCast((self.bit_buf >> @as(u6, @intCast(self.bit_cnt))) & 1);
    }

    fn readBits(self: *JpegBitReader, n: u5) u32 {
        if (n == 0) return 0;
        if (self.bit_cnt < n) self.fill();
        self.bit_cnt -= n;
        const mask: u64 = (@as(u64, 1) << n) - 1;
        return @intCast((self.bit_buf >> @as(u6, @intCast(self.bit_cnt))) & mask);
    }

    fn decodeHuff(self: *JpegBitReader, tbl: *const JpegHuffman) Error!u8 {
        if (!tbl.valid) return error.InvalidImage;
        var code: i32 = 0;
        for (1..17) |bits| {
            code = (code << 1) | @as(i32, @intCast(self.readBit()));
            if (code <= tbl.max_code[bits]) {
                const idx: usize = @intCast(code + tbl.val_offset[bits]);
                if (idx >= tbl.num_values) return error.InvalidImage;
                return tbl.values[idx];
            }
        }
        return error.InvalidImage;
    }

    fn receiveExtend(self: *JpegBitReader, n_in: u8) Error!i32 {
        if (n_in == 0) return 0;
        if (n_in > 16) return error.InvalidImage;
        const n: u5 = @intCast(n_in);
        const v: i32 = @intCast(self.readBits(n));
        const thresh: i32 = @as(i32, 1) << (n - 1);
        if (v < thresh) {
            return v - ((@as(i32, 1) << n) - 1);
        }
        return v;
    }

    fn resetForRestart(self: *JpegBitReader) void {
        self.bit_buf = 0;
        self.bit_cnt = 0;
        if (self.marker >= 0xd0 and self.marker <= 0xd7) {
            // Advance past the 0xFF 0xDn marker in data.
            if (self.pos + 1 < self.data.len and self.data[self.pos] == 0xff) {
                self.pos += 2;
            }
            self.marker = 0;
        } else {
            // Scan forward to next RST marker if not already seen.
            while (self.pos + 1 < self.data.len) {
                if (self.data[self.pos] == 0xff and self.data[self.pos + 1] >= 0xd0 and self.data[self.pos + 1] <= 0xd7) {
                    self.pos += 2;
                    break;
                }
                self.pos += 1;
            }
        }
    }
};

/// Standard floating-point separable 8×8 IDCT (matches `stb_image` within <= 1 LSB).
fn idct8x8(block: *const [64]i32, out: *[64]u8) void {
    const cos_tab = comptime blk: {
        var tab: [8][8]f32 = undefined;
        const pi = std.math.pi;
        for (0..8) |x| {
            for (0..8) |u| {
                const c: f32 = if (u == 0) 0.7071067811865475 else 1.0;
                const angle = @as(f64, @floatFromInt(2 * x + 1)) * @as(f64, @floatFromInt(u)) * pi / 16.0;
                tab[x][u] = c * @as(f32, @floatCast(@cos(angle))) * 0.5;
            }
        }
        break :blk tab;
    };

    var tmp: [64]f32 = undefined;
    for (0..8) |y| {
        for (0..8) |x| {
            var sum: f32 = 0.0;
            inline for (0..8) |u| {
                sum += @as(f32, @floatFromInt(block[y * 8 + u])) * cos_tab[x][u];
            }
            tmp[y * 8 + x] = sum;
        }
    }
    for (0..8) |y| {
        for (0..8) |x| {
            var sum: f32 = 0.0;
            inline for (0..8) |v| {
                sum += tmp[v * 8 + x] * cos_tab[y][v];
            }
            const val: i32 = @intFromFloat(@round(sum + 128.0));
            out[y * 8 + x] = clipU8(val);
        }
    }
}

const JpegComp = struct {
    id: u8 = 0,
    h_samp: u8 = 1,
    v_samp: u8 = 1,
    qt_id: u8 = 0,
    dc_id: u8 = 0,
    ac_id: u8 = 0,
    dc_pred: i32 = 0,
};

fn decodeJpeg(gpa: Allocator, bytes: []const u8) Error!RgbImage {
    var pos: usize = 2; // past 0xFF 0xD8
    var qt: [4][64]i32 = @splat(@splat(0));
    var qt_valid: [4]bool = @splat(false);
    var huff_dc: [4]JpegHuffman = @splat(.{});
    var huff_ac: [4]JpegHuffman = @splat(.{});

    var width: u32 = 0;
    var height: u32 = 0;
    var n_comp: usize = 0;
    var comps: [3]JpegComp = @splat(.{});
    var restart_interval: u32 = 0;
    var have_sof = false;

    while (pos + 2 <= bytes.len) {
        if (bytes[pos] != 0xff) return error.InvalidImage;
        while (pos < bytes.len and bytes[pos] == 0xff) pos += 1;
        if (pos >= bytes.len) return error.InvalidImage;
        const marker = bytes[pos];
        pos += 1;

        if (marker == 0xd9) break; // EOI
        if (marker == 0x01 or (marker >= 0xd0 and marker <= 0xd7)) continue;

        if (pos + 2 > bytes.len) return error.InvalidImage;
        const seg_len = std.mem.readInt(u16, bytes[pos..][0..2], .big);
        if (seg_len < 2 or pos + seg_len > bytes.len) return error.InvalidImage;
        const seg = bytes[pos + 2 .. pos + seg_len];
        pos += seg_len;

        switch (marker) {
            0xdb => { // DQT
                var i: usize = 0;
                while (i < seg.len) {
                    const pq = seg[i] >> 4;
                    const tq = seg[i] & 0x0f;
                    i += 1;
                    if (tq >= 4) return error.InvalidImage;
                    if (pq == 0) {
                        if (i + 64 > seg.len) return error.InvalidImage;
                        for (0..64) |k| qt[tq][jpeg_zigzag[k]] = seg[i + k];
                        i += 64;
                    } else if (pq == 1) {
                        if (i + 128 > seg.len) return error.InvalidImage;
                        for (0..64) |k| {
                            qt[tq][jpeg_zigzag[k]] = std.mem.readInt(u16, seg[i + k * 2 ..][0..2], .big);
                        }
                        i += 128;
                    } else {
                        return error.InvalidImage;
                    }
                    qt_valid[tq] = true;
                }
            },
            0xc4 => { // DHT
                var i: usize = 0;
                while (i < seg.len) {
                    if (i + 17 > seg.len) return error.InvalidImage;
                    const tc = seg[i] >> 4;
                    const th = seg[i] & 0x0f;
                    if (tc > 1 or th >= 4) return error.InvalidImage;
                    var counts: [16]u8 = undefined;
                    @memcpy(&counts, seg[i + 1 .. i + 17]);
                    i += 17;
                    var total: usize = 0;
                    for (counts) |c| total += c;
                    if (i + total > seg.len) return error.InvalidImage;
                    const tbl = if (tc == 0) &huff_dc[th] else &huff_ac[th];
                    try tbl.build(counts, seg[i .. i + total]);
                    i += total;
                }
            },
            0xdd => { // DRI
                if (seg.len != 2) return error.InvalidImage;
                restart_interval = std.mem.readInt(u16, seg[0..2], .big);
            },
            0xc0 => { // SOF0 (Baseline DCT)
                if (seg.len < 6) return error.InvalidImage;
                if (seg[0] != 8) return error.UnsupportedFormat;
                height = std.mem.readInt(u16, seg[1..3], .big);
                width = std.mem.readInt(u16, seg[3..5], .big);
                n_comp = seg[5];
                if (width == 0 or height == 0 or width > max_image_dim or height > max_image_dim) {
                    return error.ImageTooLarge;
                }
                if ((n_comp != 1 and n_comp != 3) or seg.len < 6 + n_comp * 3) {
                    return error.UnsupportedFormat;
                }
                for (0..n_comp) |c| {
                    comps[c].id = seg[6 + c * 3 + 0];
                    const hv = seg[6 + c * 3 + 1];
                    comps[c].h_samp = hv >> 4;
                    comps[c].v_samp = hv & 0x0f;
                    comps[c].qt_id = seg[6 + c * 3 + 2];
                    if (comps[c].h_samp == 0 or comps[c].h_samp > 2 or
                        comps[c].v_samp == 0 or comps[c].v_samp > 2 or
                        comps[c].qt_id >= 4)
                    {
                        return error.UnsupportedFormat;
                    }
                }
                have_sof = true;
            },
            0xc1, 0xc2, 0xc3 => return error.UnsupportedFormat, // Progressive / lossless JPEG
            0xda => { // SOS
                if (!have_sof or seg.len < 1) return error.InvalidImage;
                const ns = seg[0];
                if (ns != n_comp or seg.len < 1 + @as(usize, ns) * 2 + 3) {
                    return error.UnsupportedFormat;
                }
                var scan_order: [3]usize = .{ 0, 1, 2 };
                for (0..ns) |s| {
                    const cid = seg[1 + s * 2];
                    const tdta = seg[2 + s * 2];
                    var found = false;
                    for (0..n_comp) |c| {
                        if (comps[c].id == cid) {
                            comps[c].dc_id = tdta >> 4;
                            comps[c].ac_id = tdta & 0x0f;
                            if (comps[c].dc_id >= 4 or comps[c].ac_id >= 4) return error.InvalidImage;
                            scan_order[s] = c;
                            found = true;
                            break;
                        }
                    }
                    if (!found) return error.InvalidImage;
                }
                for (0..n_comp) |c| {
                    if (!qt_valid[comps[c].qt_id]) return error.InvalidImage;
                }

                const max_h: u32 = if (n_comp == 1) 1 else @max(comps[0].h_samp, @max(comps[1].h_samp, comps[2].h_samp));
                const max_v: u32 = if (n_comp == 1) 1 else @max(comps[0].v_samp, @max(comps[1].v_samp, comps[2].v_samp));
                const mcu_w: u32 = max_h * 8;
                const mcu_h: u32 = max_v * 8;
                const mcus_x: u32 = (width + mcu_w - 1) / mcu_w;
                const mcus_y: u32 = (height + mcu_h - 1) / mcu_h;

                // Decode each component into its full plane so 4:2:0 / 4:2:2
                // chroma upsampling can use exact 3:1 / 9:3:3:1 triangle filtering
                // across MCU boundaries (matching libjpeg / stb_image).
                var planes: [3][]u8 = .{ &.{}, &.{}, &.{} };
                var plane_w: [3]usize = .{ 0, 0, 0 };
                var plane_h: [3]usize = .{ 0, 0, 0 };
                defer for (0..n_comp) |c| {
                    if (planes[c].len > 0) gpa.free(planes[c]);
                };
                for (0..n_comp) |c| {
                    plane_w[c] = @as(usize, mcus_x) * comps[c].h_samp * 8;
                    plane_h[c] = @as(usize, mcus_y) * comps[c].v_samp * 8;
                    planes[c] = try gpa.alloc(u8, plane_w[c] * plane_h[c]);
                }

                var br = JpegBitReader{ .data = bytes, .pos = pos };
                var mcu_idx: u32 = 0;

                for (0..mcus_y) |my| {
                    for (0..mcus_x) |mx| {
                        if (restart_interval > 0 and mcu_idx > 0 and (mcu_idx % restart_interval) == 0) {
                            br.resetForRestart();
                            for (0..n_comp) |c| comps[c].dc_pred = 0;
                        }
                        mcu_idx += 1;

                        for (0..n_comp) |s| {
                            const c = scan_order[s];
                            const hs: usize = comps[c].h_samp;
                            const vs: usize = comps[c].v_samp;
                            const qtbl = &qt[comps[c].qt_id];
                            const dc_tbl = &huff_dc[comps[c].dc_id];
                            const ac_tbl = &huff_ac[comps[c].ac_id];

                            for (0..vs) |by| {
                                for (0..hs) |bx| {
                                    var coeffs: [64]i32 = @splat(0);
                                    const dc_sym = try br.decodeHuff(dc_tbl);
                                    const diff = try br.receiveExtend(dc_sym);
                                    comps[c].dc_pred += diff;
                                    coeffs[0] = comps[c].dc_pred * qtbl[0];

                                    var k: usize = 1;
                                    while (k < 64) {
                                        const sym = try br.decodeHuff(ac_tbl);
                                        if (sym == 0) break; // EOB
                                        const run: usize = sym >> 4;
                                        const size: u8 = sym & 0x0f;
                                        if (sym == 0xf0) {
                                            k += 16;
                                            continue;
                                        }
                                        k += run;
                                        if (k >= 64) break;
                                        const ac_val = try br.receiveExtend(size);
                                        const zz = jpeg_zigzag[k];
                                        coeffs[zz] = ac_val * qtbl[zz];
                                        k += 1;
                                    }

                                    var blk_px: [64]u8 = undefined;
                                    idct8x8(&coeffs, &blk_px);
                                    const base_px = (mx * hs + bx) * 8;
                                    const base_py = (my * vs + by) * 8;
                                    const pw = plane_w[c];
                                    for (0..8) |py| {
                                        const dst_off = (base_py + py) * pw + base_px;
                                        @memcpy(planes[c][dst_off .. dst_off + 8], blk_px[py * 8 .. py * 8 + 8]);
                                    }
                                }
                            }
                        }
                    }
                }

                const out = try gpa.alloc(u8, @as(usize, width) * height * 3);
                errdefer gpa.free(out);

                const sample_comp = struct {
                    inline fn get(plane: []const u8, pw: usize, ph: usize, x: usize, y: usize, hs: u8, vs: u8, mh: u32, mv: u32) f32 {
                        const sx_ratio = mh / hs;
                        const sy_ratio = mv / vs;
                        if (sx_ratio == 1 and sy_ratio == 1) {
                            return @floatFromInt(plane[y * pw + x]);
                        }
                        // Exact 3:1 / 9:3:3:1 triangle upsampling (libjpeg / stb_image).
                        const cx0: usize = x / sx_ratio;
                        const cx1: usize = if (sx_ratio == 2) blk: {
                            if ((x & 1) == 0) {
                                break :blk if (cx0 > 0) cx0 - 1 else 0;
                            } else {
                                break :blk @min(cx0 + 1, pw - 1);
                            }
                        } else cx0;
                        const cy0: usize = y / sy_ratio;
                        const cy1: usize = if (sy_ratio == 2) blk: {
                            if ((y & 1) == 0) {
                                break :blk if (cy0 > 0) cy0 - 1 else 0;
                            } else {
                                break :blk @min(cy0 + 1, ph - 1);
                            }
                        } else cy0;

                        if (sx_ratio == 2 and sy_ratio == 2) {
                            const s00: u32 = plane[cy0 * pw + cx0];
                            const s01: u32 = plane[cy0 * pw + cx1];
                            const s10: u32 = plane[cy1 * pw + cx0];
                            const s11: u32 = plane[cy1 * pw + cx1];
                            return @floatFromInt((9 * s00 + 3 * s01 + 3 * s10 + s11 + 8) >> 4);
                        } else if (sx_ratio == 2) {
                            const s0: u32 = plane[cy0 * pw + cx0];
                            const s1: u32 = plane[cy0 * pw + cx1];
                            return @floatFromInt((3 * s0 + s1 + 2) >> 2);
                        } else {
                            const s0: u32 = plane[cy0 * pw + cx0];
                            const s1: u32 = plane[cy1 * pw + cx0];
                            return @floatFromInt((3 * s0 + s1 + 2) >> 2);
                        }
                    }
                }.get;

                for (0..height) |y| {
                    const out_row = out[y * width * 3 ..];
                    for (0..width) |x| {
                        if (n_comp == 1) {
                            const yv = planes[0][y * plane_w[0] + x];
                            out_row[x * 3 + 0] = yv;
                            out_row[x * 3 + 1] = yv;
                            out_row[x * 3 + 2] = yv;
                        } else {
                            const y_f = sample_comp(planes[0], plane_w[0], plane_h[0], x, y, comps[0].h_samp, comps[0].v_samp, max_h, max_v);
                            const cb_f = sample_comp(planes[1], plane_w[1], plane_h[1], x, y, comps[1].h_samp, comps[1].v_samp, max_h, max_v) - 128.0;
                            const cr_f = sample_comp(planes[2], plane_w[2], plane_h[2], x, y, comps[2].h_samp, comps[2].v_samp, max_h, max_v) - 128.0;

                            const r: i32 = @intFromFloat(@round(y_f + 1.402 * cr_f));
                            const g: i32 = @intFromFloat(@round(y_f - 0.344136 * cb_f - 0.714136 * cr_f));
                            const b: i32 = @intFromFloat(@round(y_f + 1.772 * cb_f));
                            out_row[x * 3 + 0] = clipU8(r);
                            out_row[x * 3 + 1] = clipU8(g);
                            out_row[x * 3 + 2] = clipU8(b);
                        }
                    }
                }
                return .{ .width = width, .height = height, .pixels = out };
            },
            else => {}, // APP0..APP15, COM, etc.
        }
    }
    return error.InvalidImage;
}

// ============================================================================
// Uncompressed 24/32-bit BMP and binary PPM (P6) decoders
// ============================================================================

fn decodeBmp(gpa: Allocator, bytes: []const u8) Error!RgbImage {
    const pixel_off = std.mem.readInt(u32, bytes[10..14], .little);
    const w_i = std.mem.readInt(i32, bytes[18..22], .little);
    const h_i = std.mem.readInt(i32, bytes[22..26], .little);
    const bpp = std.mem.readInt(u16, bytes[28..30], .little);
    const comp = std.mem.readInt(u32, bytes[30..34], .little);
    if (w_i <= 0 or h_i == 0 or comp != 0 or (bpp != 24 and bpp != 32)) {
        return error.UnsupportedFormat;
    }
    const width: u32 = @intCast(w_i);
    const top_down = h_i < 0;
    const height: u32 = @intCast(if (top_down) -h_i else h_i);
    if (width > max_image_dim or height > max_image_dim) return error.ImageTooLarge;

    const src_bpp: usize = bpp / 8;
    const stride: usize = ((@as(usize, width) * src_bpp) + 3) & ~@as(usize, 3);
    if (@as(usize, pixel_off) + stride * height > bytes.len) return error.InvalidImage;

    const out = try gpa.alloc(u8, @as(usize, width) * height * 3);
    errdefer gpa.free(out);
    for (0..height) |y| {
        const src_y = if (top_down) y else height - 1 - y;
        const src_row = bytes[@as(usize, pixel_off) + src_y * stride ..];
        const dst_row = out[y * width * 3 ..];
        for (0..width) |x| {
            dst_row[x * 3 + 0] = src_row[x * src_bpp + 2]; // R
            dst_row[x * 3 + 1] = src_row[x * src_bpp + 1]; // G
            dst_row[x * 3 + 2] = src_row[x * src_bpp + 0]; // B
        }
    }
    return .{ .width = width, .height = height, .pixels = out };
}

fn nextPpmToken(bytes: []const u8, pos: *usize) ?[]const u8 {
    while (pos.* < bytes.len) {
        const ch = bytes[pos.*];
        if (ch == '#') {
            while (pos.* < bytes.len and bytes[pos.*] != '\n') pos.* += 1;
        } else if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') {
            pos.* += 1;
        } else break;
    }
    const start = pos.*;
    while (pos.* < bytes.len) {
        const ch = bytes[pos.*];
        if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n' or ch == '#') break;
        pos.* += 1;
    }
    if (pos.* == start) return null;
    return bytes[start..pos.*];
}

fn decodePpm(gpa: Allocator, bytes: []const u8) Error!RgbImage {
    var pos: usize = 2;
    const w_tok = nextPpmToken(bytes, &pos) orelse return error.InvalidImage;
    const h_tok = nextPpmToken(bytes, &pos) orelse return error.InvalidImage;
    const m_tok = nextPpmToken(bytes, &pos) orelse return error.InvalidImage;
    const width = std.fmt.parseInt(u32, w_tok, 10) catch return error.InvalidImage;
    const height = std.fmt.parseInt(u32, h_tok, 10) catch return error.InvalidImage;
    const maxval = std.fmt.parseInt(u32, m_tok, 10) catch return error.InvalidImage;
    if (width == 0 or height == 0 or width > max_image_dim or height > max_image_dim or maxval != 255) {
        return error.InvalidImage;
    }
    if (pos >= bytes.len) return error.InvalidImage;
    pos += 1; // single whitespace separator after maxval
    const need: usize = @as(usize, width) * height * 3;
    if (pos + need > bytes.len) return error.InvalidImage;
    const out = try gpa.dupe(u8, bytes[pos .. pos + need]);
    return .{ .width = width, .height = height, .pixels = out };
}

// ============================================================================
// Unit tests
// ============================================================================

test "smartResize matches Qwen3-VL / mtmd-image.cpp" {
    const testing = std.testing;
    // 640x488 (test-1.jpeg): 640/32=20, 488/32=15.25 -> roundHalfEven=15 -> 480
    const r1 = smartResize(640, 488, 32, 8 * 32 * 32, 46 * 46 * 32 * 32);
    try testing.expectEqual(@as(u32, 640), r1.width);
    try testing.expectEqual(@as(u32, 480), r1.height);

    // Ties-to-even check: 48/32 = 1.5 -> 2 -> 64; 80/32 = 2.5 -> 2 -> 64
    try testing.expectEqual(@as(i64, 2), roundHalfEven(1.5));
    try testing.expectEqual(@as(i64, 2), roundHalfEven(2.5));
    try testing.expectEqual(@as(i64, 4), roundHalfEven(3.5));

    // Tiny image upscaled to min_pixels
    const r2 = smartResize(16, 16, 32, 8 * 32 * 32, 46 * 46 * 32 * 32);
    try testing.expect(@as(u64, r2.width) * r2.height >= 8 * 32 * 32);
    try testing.expectEqual(@as(u32, 0), r2.width % 32);
    try testing.expectEqual(@as(u32, 0), r2.height % 32);

    // Huge 4K image downscaled under max_pixels
    const r3 = smartResize(3840, 2160, 32, 8 * 32 * 32, 46 * 46 * 32 * 32);
    try testing.expect(@as(u64, r3.width) * r3.height <= 46 * 46 * 32 * 32);
    try testing.expectEqual(@as(u32, 0), r3.width % 32);
    try testing.expectEqual(@as(u32, 0), r3.height % 32);
}

test "resizeBicubicPillow preserves constant image and normalises CHW" {
    const testing = std.testing;
    const gpa = testing.allocator;

    const pix = try gpa.alloc(u8, 64 * 48 * 3);
    defer gpa.free(pix);
    for (0..64 * 48) |i| {
        pix[i * 3 + 0] = 255;
        pix[i * 3 + 1] = 128;
        pix[i * 3 + 2] = 0;
    }
    var pre = try preprocessQwen3Vl(gpa, .{ .width = 64, .height = 48, .pixels = pix }, .{
        .min_pixels = 32 * 32,
        .max_pixels = 128 * 128,
    });
    defer pre.deinit(gpa);
    try testing.expectEqual(@as(u32, 64), pre.width);
    try testing.expectEqual(@as(u32, 64), pre.height);
    try testing.expectEqual(@as(u32, 2), pre.nx);
    try testing.expectEqual(@as(u32, 2), pre.ny);
    try testing.expectApproxEqAbs(@as(f32, 1.0), pre.chw[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, (128.0 / 255.0 - 0.5) / 0.5), pre.chw[64 * 64], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, -1.0), pre.chw[2 * 64 * 64], 1e-4);
}

test "PPM decode roundtrip" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const ppm = "P6\n2 1\n255\n\xff\x00\x80\x10\x20\x30";
    var img = try decode(gpa, ppm);
    defer img.deinit(gpa);
    try testing.expectEqual(@as(u32, 2), img.width);
    try testing.expectEqual(@as(u32, 1), img.height);
    try testing.expectEqualSlices(u8, &.{ 0xff, 0x00, 0x80, 0x10, 0x20, 0x30 }, img.pixels);
}

test "pixtralResizeDims and preprocessPixtral match PixtralImageProcessor" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // Exact multiple of 28 stays unchanged.
    const r0 = pixtralResizeDims(336, 224, 1540, 28);
    try testing.expectEqual(@as(u32, 336), r0.width);
    try testing.expectEqual(@as(u32, 224), r0.height);

    // Non-multiple rounds up to next multiple of 28.
    const r1 = pixtralResizeDims(300, 200, 1540, 28);
    try testing.expectEqual(@as(u32, 308), r1.width);
    try testing.expectEqual(@as(u32, 224), r1.height);

    // Oversized 4K downscales preserving aspect ratio with longest edge <= 1540.
    const r2 = pixtralResizeDims(3840, 2160, 1540, 28);
    try testing.expect(r2.width <= 1540 and r2.height <= 1540);
    try testing.expectEqual(@as(u32, 0), r2.width % 28);
    try testing.expectEqual(@as(u32, 0), r2.height % 28);
    try testing.expectEqual(@as(u32, 1540), r2.width);
    try testing.expectEqual(@as(u32, 868), r2.height);

    // Tiny image rounds up to 28x28 (1 merged token).
    const r3 = pixtralResizeDims(1, 1, 1540, 28);
    try testing.expectEqual(@as(u32, 28), r3.width);
    try testing.expectEqual(@as(u32, 28), r3.height);

    const pix = try gpa.alloc(u8, 56 * 28 * 3);
    defer gpa.free(pix);
    for (0..56 * 28) |i| {
        pix[i * 3 + 0] = 255;
        pix[i * 3 + 1] = 0;
        pix[i * 3 + 2] = 128;
    }
    const opts = PreprocessOpts.pixtral();
    var pre = try preprocessPixtral(gpa, .{ .width = 56, .height = 28, .pixels = pix }, opts);
    defer pre.deinit(gpa);
    try testing.expectEqual(@as(u32, 56), pre.width);
    try testing.expectEqual(@as(u32, 28), pre.height);
    try testing.expectEqual(@as(u32, 2), pre.nx);
    try testing.expectEqual(@as(u32, 1), pre.ny);
    try testing.expectApproxEqAbs(@as(f32, (1.0 - opts.mean[0]) / opts.std_dev[0]), pre.chw[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, (0.0 - opts.mean[1]) / opts.std_dev[1]), pre.chw[56 * 28], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, (128.0 / 255.0 - opts.mean[2]) / opts.std_dev[2]), pre.chw[2 * 56 * 28], 1e-5);
}
