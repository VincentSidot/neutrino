//! Pure-CPU image preprocessing and deterministic Gaussian noise helpers
//! shared by `QwenImage21Pipeline` and `Ideogram46Pipeline`.

const std = @import("std");
const vision = @import("vision");
const events = @import("events.zig");
const png = @import("png.zig");
const region_mod = @import("region.zig");

const Allocator = std.mem.Allocator;

/// Wraps a `StepObserver` to attach full-frame `RegionPreviewOverlay` onto cropped region step events (`#182`).
pub const CropPreviewObserver = struct {
    inner: events.StepObserver,
    overlay: events.RegionPreviewOverlay,

    /// Returns a `StepObserver` delegating stage/image callbacks directly and enriching step events.
    pub fn asStepObserver(self: *CropPreviewObserver) events.StepObserver {
        return .{
            .ctx = self,
            .onStepFn = onStep,
            .onStageFn = onStage,
            .onStageProgressFn = onStageProgress,
            .onImageFn = onImage,
        };
    }

    fn onStep(raw: *anyopaque, ev: events.StepEvent) void {
        const self: *CropPreviewObserver = @ptrCast(@alignCast(raw));
        var enriched = ev;
        enriched.region_overlay = self.overlay;
        self.inner.emitStep(enriched);
    }

    fn onStage(raw: *anyopaque, stage: events.Stage) void {
        const self: *CropPreviewObserver = @ptrCast(@alignCast(raw));
        self.inner.emitStage(stage);
    }

    fn onStageProgress(raw: *anyopaque, prog: events.StageProgress) void {
        const self: *CropPreviewObserver = @ptrCast(@alignCast(raw));
        self.inner.emitStageProgress(prog);
    }

    fn onImage(raw: *anyopaque, ev: events.ImageEvent) void {
        const self: *CropPreviewObserver = @ptrCast(@alignCast(raw));
        self.inner.emitImage(ev);
    }

    /// Initializes `wrap` when a cropped region preview overlay is active and returns the effective observer.
    pub fn wrapOptional(
        wrap: *CropPreviewObserver,
        inner: ?events.StepObserver,
        crop_plan: region_mod.CropPlan,
        width: u32,
        height: u32,
        region_thumb_rgb: ?[]const u8,
    ) ?events.StepObserver {
        if (!crop_plan.cropped or inner == null or region_thumb_rgb == null) return inner;
        wrap.* = .{
            .inner = inner.?,
            .overlay = .{
                .full_w = width,
                .full_h = height,
                .crop_x0 = crop_plan.crop.x0,
                .crop_y0 = crop_plan.crop.y0,
                .reg_x0 = crop_plan.full_pb.x0,
                .reg_y0 = crop_plan.full_pb.y0,
                .reg_x1 = crop_plan.full_pb.x1,
                .reg_y1 = crop_plan.full_pb.y1,
                .src_thumb_rgb = region_thumb_rgb.?,
            },
        };
        return wrap.asStepObserver();
    }
};

/// Owns a batch of deterministic Gaussian latent noise tensors (`1..8` seeds) plus const views.
pub const NoiseBatch = struct {
    owned: [][]f32,
    views: [8][]const f32,

    /// Allocates and fills `seeds.len` latent noise buffers of length `n_lat`.
    pub fn init(gpa: Allocator, seeds: []const u64, n_lat: usize) Allocator.Error!NoiseBatch {
        const owned = try gpa.alloc([]f32, seeds.len);
        var done: usize = 0;
        errdefer {
            for (owned[0..done]) |n| gpa.free(n);
            gpa.free(owned);
        }
        var views: [8][]const f32 = undefined;
        for (seeds, 0..) |s, k| {
            const buf = try gpa.alloc(f32, n_lat);
            fillGaussian(buf, s);
            owned[k] = buf;
            views[k] = buf;
            done = k + 1;
        }
        return .{ .owned = owned, .views = views };
    }

    /// Returns the active slice of read-only noise views.
    pub fn slice(self: *const NoiseBatch) []const []const f32 {
        return self.views[0..self.owned.len];
    }

    /// Releases all owned noise buffers.
    pub fn deinit(self: *NoiseBatch, gpa: Allocator) void {
        for (self.owned) |n| gpa.free(n);
        gpa.free(self.owned);
        self.* = undefined;
    }
};

/// Shared per-image VAE decode callback encoding each decoded image (and optional cropped/full region
/// composite) into PNG bytes and flushing it live via `StepObserver.onImageFn` (`#179`, `#182`).
pub fn DecodePngSink(comptime BatchItemT: type, comptime ErrT: type, comptime is_rgba_m11: bool) type {
    return struct {
        gpa: Allocator,
        width: u32,
        height: u32,
        rgba_out: bool,
        region: ?region_mod.Region,
        crop: region_mod.PixelBox,
        region_src: ?[]const u8,
        seeds: []const u64,
        observer: ?events.StepObserver,
        cancel_flag: ?*const std.atomic.Value(bool),
        items: []BatchItemT,
        encoded: *usize,
        err: ?ErrT = null,

        /// Callback invoked by `decodeBatchWithSink` for each decoded image (`#179`, `#182`).
        pub fn onImg(raw: *anyopaque, idx: usize, decoded: []const f32) anyerror!void {
            const c: *@This() = @ptrCast(@alignCast(raw));
            if (c.err != null) return;
            events.checkCancel(c.cancel_flag) catch |e| {
                c.err = e;
                return e;
            };
            const png_bytes = if (c.region) |reg| blk_reg: {
                if (is_rgba_m11) {
                    const fmt: png.Format = if (c.rgba_out) .rgba else .rgb;
                    const comp = try region_mod.compositeCropRgbaF32ToU8(c.gpa, decoded, c.region_src.?, c.width, c.height, c.crop, reg, fmt);
                    defer c.gpa.free(comp);
                    break :blk_reg try png.encodeFromU8(c.gpa, comp, c.width, c.height, fmt);
                } else {
                    const comp = try region_mod.compositeCropRgb01F32ToU8(c.gpa, decoded, c.region_src.?, c.width, c.height, c.crop, reg);
                    defer c.gpa.free(comp);
                    break :blk_reg try png.encodeFromU8(c.gpa, comp, c.width, c.height, .rgb);
                }
            } else if (is_rgba_m11)
                try png.encodeFromRgbaF32(c.gpa, decoded, c.width, c.height, if (c.rgba_out) .rgba else .rgb)
            else
                try png.encodeFromRgb01F32(c.gpa, decoded, c.width, c.height);

            c.items[idx] = .{ .png_bytes = png_bytes, .seed = c.seeds[idx] };
            c.encoded.* = idx + 1;
            if (c.observer) |obs| {
                obs.emitImage(.{ .image = @intCast(idx), .seed = c.seeds[idx], .width = c.width, .height = c.height, .png_bytes = png_bytes });
            }
        }
    };
}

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

const tokenizer = @import("tokenizer");
const te_mod = @import("qwen3vl.zig");
const vae_mod = @import("vae.zig");

const system_prefix = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n";
const assistant_suffix = "<|im_end|>\n<|im_start|>assistant\n";

/// Host-RAM 2-slot LRU prompt conditioning cache (`<= 32 MiB`, `#86`, `#187`).
/// Holding 2 slots keeps both the active positive prompt and the CFG negative prompt
/// (typically `""`) warm in host RAM with `0 MiB` VRAM.
pub const PromptCondCache = struct {
    /// Hard host-RAM cap per entry (`16 MiB`, covers both Qwen-Image-2.1 and 13-tap Ideogram 4.6 prompts).
    pub const max_cached_bytes: usize = 16 * 1024 * 1024;

    /// Borrowed view returned on cache hit (valid until that slot is evicted or `deinit`).
    pub const Hit = struct {
        hidden: []const f32,
        n_tokens: u32,
        dim: u32,
    };

    const Slot = struct {
        hash: u64 = 0,
        tokens: []u32 = &.{},
        hidden: []f32 = &.{},
        n_tokens: u32 = 0,
        dim: u32 = 0,

        fn deinit(self: *Slot, gpa: Allocator) void {
            if (self.tokens.len > 0) gpa.free(self.tokens);
            if (self.hidden.len > 0) gpa.free(self.hidden);
            self.* = .{};
        }
    };

    slots: [2]Slot = .{ .{}, .{} },
    mru: u1 = 0,

    /// Free owned token keys and cached conditioning tensors.
    pub fn deinit(self: *PromptCondCache, gpa: Allocator) void {
        for (&self.slots) |*s| s.deinit(gpa);
        self.* = .{};
    }

    /// Look up cached conditioning by exact token-ID match (const-safe).
    pub fn lookup(self: *const PromptCondCache, ids: []const u32) ?Hit {
        if (ids.len == 0) return null;
        const h = hashIds(ids);
        for (&self.slots) |*s| {
            if (s.tokens.len == ids.len and s.hidden.len > 0 and s.hash == h and std.mem.eql(u32, s.tokens, ids)) {
                return .{ .hidden = s.hidden, .n_tokens = s.n_tokens, .dim = s.dim };
            }
        }
        return null;
    }

    /// Look up cached conditioning and mark the hit slot as MRU (`#187`).
    pub fn lookupTouch(self: *PromptCondCache, ids: []const u32) ?Hit {
        if (ids.len == 0) return null;
        const h = hashIds(ids);
        for (&self.slots, 0..) |*s, idx| {
            if (s.tokens.len == ids.len and s.hidden.len > 0 and s.hash == h and std.mem.eql(u32, s.tokens, ids)) {
                self.mru = @intCast(idx);
                return .{ .hidden = s.hidden, .n_tokens = s.n_tokens, .dim = s.dim };
            }
        }
        return null;
    }

    /// Take ownership of `hidden` (`gpa`-allocated) if it fits under `max_cached_bytes`.
    pub fn storeOwned(
        self: *PromptCondCache,
        gpa: Allocator,
        ids: []const u32,
        hidden: []f32,
        n_tokens: u32,
        dim: u32,
    ) error{OutOfMemory}!bool {
        if (ids.len == 0 or hidden.len == 0) return false;
        if (hidden.len * @sizeOf(f32) > max_cached_bytes) return false;
        const h = hashIds(ids);
        // Reuse existing matching slot, else empty slot, else LRU slot (`1 - mru`).
        var target_idx: usize = 1 - @as(usize, self.mru);
        for (&self.slots, 0..) |*s, idx| {
            if (s.tokens.len == ids.len and s.hash == h and std.mem.eql(u32, s.tokens, ids)) {
                target_idx = idx;
                break;
            }
            if (s.hidden.len == 0) {
                target_idx = idx;
                break;
            }
        }
        const tok_copy = try gpa.dupe(u32, ids);
        self.slots[target_idx].deinit(gpa);
        self.slots[target_idx] = .{
            .hash = h,
            .tokens = tok_copy,
            .hidden = hidden,
            .n_tokens = n_tokens,
            .dim = dim,
        };
        self.mru = @intCast(target_idx);
        return true;
    }

    fn hashIds(ids: []const u32) u64 {
        return std.hash.Wyhash.hash(0x517cc1b727220a95, std.mem.sliceAsBytes(ids));
    }
};

/// Returns the active region `CropPlan` (or a full-frame uncropped plan when `region == null`).
pub fn initCropPlan(region: ?region_mod.Region, width: u32, height: u32) region_mod.CropPlan {
    if (region) |reg| return region_mod.planRegionCrop(reg, width, height);
    return .{
        .cropped = false,
        .crop = .{ .x0 = 0, .y0 = 0, .x1 = width, .y1 = height },
        .full_pb = .{ .x0 = 0, .y0 = 0, .x1 = width, .y1 = height },
        .local_lbox = .{ .lx0 = 0, .ly0 = 0, .lx1 = width / 16, .ly1 = height / 16 },
    };
}

/// Combines conditional and unconditional DiT velocities via standard CFG:
/// `v_cond[i] = v_uncond[i] + guidance * (v_cond[i] - v_uncond[i])` in place (`#187`).
pub fn combineCfgVelocityInPlace(v_cond: []f32, v_uncond: []const f32, guidance: f32) void {
    std.debug.assert(v_cond.len == v_uncond.len);
    for (v_cond, v_uncond) |*vc, vu| {
        vc.* = vu + guidance * (vc.* - vu);
    }
}

/// Target dimensions and resize flag computed for one reference image.
pub const RefDims = struct {
    w: u32,
    h: u32,
    needs_resize: bool,
};

/// Returns `true` when `(src_w, src_h)` and `(dst_w, dst_h)` have the same aspect ratio
/// within one 16-pixel grid step on the shorter output side (`#189`).
pub fn sameAspectWithin16(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) bool {
    if (src_w == 0 or src_h == 0 or dst_w == 0 or dst_h == 0) return false;
    const lhs: u64 = @as(u64, src_w) * dst_h;
    const rhs: u64 = @as(u64, dst_w) * src_h;
    const diff: u64 = if (lhs >= rhs) lhs - rhs else rhs - lhs;
    return diff <= 16 * @as(u64, @max(src_w, src_h));
}

/// Computes reference image dimensions for one source in an edit (`#189`).
/// When `match_first_to_result` is `true` (whole-picture edit, `region == null`),
/// `ri == 0`, `ref_resolution == 0`, and source and result share the same proportions
/// within rounding to 16, the first source is taken at the exact result size `(dst_w, dst_h)`
/// so source and result share the exact same latent grid with zero edge drift.
/// Secondary sources (`ri > 0`), mismatched proportions, and explicit `ref_resolution > 0`
/// keep `computeRefDimensions` behavior unchanged.
pub fn computeEditRefDimensions(
    ri: usize,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    n_refs: usize,
    ref_resolution: u32,
    match_first_to_result: bool,
) RefDims {
    if (match_first_to_result and ri == 0 and ref_resolution == 0 and sameAspectWithin16(src_w, src_h, dst_w, dst_h)) {
        return .{
            .w = dst_w,
            .h = dst_h,
            .needs_resize = (dst_w != src_w or dst_h != src_h),
        };
    }
    return computeRefDimensions(src_w, src_h, n_refs, ref_resolution);
}

/// Computes reference image dimensions preserving aspect ratio (`w = round(sqrt(res^2 * ratio) / 32) * 32`).
pub fn computeRefDimensions(src_w: u32, src_h: u32, n_refs: usize, ref_resolution: u32) RefDims {
    const safe_w: u32 = @max(src_w, 16);
    const safe_h: u32 = @max(src_h, 16);

    const target_res: ?u32 = blk: {
        if (ref_resolution > 0) break :blk ref_resolution;
        const auto_cap: u32 = if (n_refs >= 5) 512 else if (n_refs >= 3) 768 else 1024;
        const src_area: u64 = @as(u64, safe_w) * safe_h;
        const cap_area: u64 = @as(u64, auto_cap) * auto_cap;
        if (src_area > cap_area) break :blk auto_cap;
        break :blk null;
    };

    if (target_res) |res| {
        const ratio: f64 = @as(f64, @floatFromInt(safe_w)) / @as(f64, @floatFromInt(safe_h));
        const res_f: f64 = @floatFromInt(res);
        const raw_w = @sqrt(res_f * res_f * ratio);
        const raw_h = @sqrt(res_f * res_f / ratio);
        const w_round: u32 = @intFromFloat(@round(raw_w / 32.0));
        const h_round: u32 = @intFromFloat(@round(raw_h / 32.0));
        const w: u32 = std.math.clamp(@max(w_round, 1) * 32, 32, 2048);
        const h: u32 = std.math.clamp(@max(h_round, 1) * 32, 32, 2048);
        return .{ .w = w, .h = h, .needs_resize = (w != src_w or h != src_h) };
    }

    const w: u32 = @max((safe_w / 16) * 16, 16);
    const h: u32 = @max((safe_h / 16) * 16, 16);
    return .{ .w = w, .h = h, .needs_resize = false };
}

/// Pre-computed fixed work plan for `encode/vae` across all reference images,
/// optional global region ref, and optional img2img base latent (`#209`).
pub const EncodeVaeWorkPlan = struct {
    unit: events.Unit,
    total: u32,
    offset: u32 = 0,
    observer: ?events.StepObserver,
    cancel_flag: ?*const std.atomic.Value(bool),

    /// Computes a fixed `(unit, total)` from `src_dims` before entering the ref encode loop.
    pub fn fromRefs(
        src_dims: []const vision.image.ImageDimensions,
        n_refs_total: usize,
        work_w: u32,
        work_h: u32,
        ref_resolution: u32,
        denoise: f32,
        has_region: bool,
        cropped: bool,
        use_global_ref: bool,
        countTilesFn: *const fn (h_img: u32, w_img: u32) u32,
        observer: ?events.StepObserver,
        cancel_flag: ?*const std.atomic.Value(bool),
    ) EncodeVaeWorkPlan {
        var n_calls: u32 = 0;
        var sum_tiles: u32 = 0;
        for (src_dims, 0..) |d, ri| {
            if (ri == 0 and has_region and cropped) {
                n_calls += 1;
                sum_tiles += @max(@as(u32, 1), countTilesFn(work_h, work_w));
                if (use_global_ref) {
                    const gd = computeRefDimensions(d.width, d.height, 5, 512);
                    n_calls += 1;
                    sum_tiles += @max(@as(u32, 1), countTilesFn(gd.h, gd.w));
                }
                continue;
            }
            const rdims = if (ri == 0 and has_region)
                RefDims{ .w = work_w, .h = work_h, .needs_resize = false }
            else
                computeEditRefDimensions(ri, d.width, d.height, work_w, work_h, n_refs_total, ref_resolution, !has_region);
            n_calls += 1;
            sum_tiles += @max(@as(u32, 1), countTilesFn(rdims.h, rdims.w));
            if (ri == 0 and (denoise < 1.0 or has_region) and (rdims.h / 16 != work_h / 16 or rdims.w / 16 != work_w / 16)) {
                n_calls += 1;
                sum_tiles += @max(@as(u32, 1), countTilesFn(work_h, work_w));
            }
        }
        const single_block = (n_calls == 1 and sum_tiles == 1);
        return .{
            .unit = if (single_block) .blocks else .tiles,
            .total = if (single_block) 6 else @max(@as(u32, 1), sum_tiles),
            .observer = observer,
            .cancel_flag = cancel_flag,
        };
    }

    /// Resets progress to `done: 0` and emits the opening `encode/vae` event (also used on retry).
    pub fn emitStart(self: *EncodeVaeWorkPlan) void {
        self.offset = 0;
        if (self.observer) |obs| {
            obs.emitStageProgress(.{ .stage = .encode, .part = .vae, .done = 0, .total = self.total, .unit = self.unit });
        }
    }

    /// Returns a `VaeProgressRange` for one `vae.encodeWithProgress` call of `n_tiles` tiles and advances `offset`.
    pub fn nextRange(self: *EncodeVaeWorkPlan, n_tiles: u32) events.VaeProgressRange {
        const cur_off = self.offset;
        const step: u32 = if (self.unit == .blocks) 6 else @max(@as(u32, 1), n_tiles);
        self.offset = @min(self.total, self.offset + step);
        return .{
            .observer = self.observer,
            .cancel_flag = self.cancel_flag,
            .stage = .encode,
            .unit = self.unit,
            .offset = cur_off,
            .total = self.total,
        };
    }
};

/// Tokenizes an Ideogram 4.6 prompt using the ChatML template (anti-injection: user body `allow_special = false`).
pub fn tokenizeIdeogram4Prompt(gpa: Allocator, tok: *const tokenizer.Tokenizer, prompt: []const u8) tokenizer.Error![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(gpa);
    const pfx = try tok.encode(gpa, "<|im_start|>user\n", true);
    defer gpa.free(pfx);
    try ids.appendSlice(gpa, pfx);
    const body = try tok.encode(gpa, prompt, false);
    defer gpa.free(body);
    try ids.appendSlice(gpa, body);
    const sfx = try tok.encode(gpa, assistant_suffix, true);
    defer gpa.free(sfx);
    try ids.appendSlice(gpa, sfx);
    return try ids.toOwnedSlice(gpa);
}

/// Tokenized `Qwen-Image-2.1` prompt IDs and post-crop reference-image splice indices.
pub const PromptTokens = struct {
    ids: []u32,
    image_slots: []u32,

    /// Free owned token IDs and image splice slot indices.
    pub fn deinit(self: *PromptTokens, gpa: Allocator) void {
        gpa.free(self.ids);
        gpa.free(self.image_slots);
        self.* = undefined;
    }
};

/// Format and tokenize a `Qwen-Image-2.1` prompt (T2I or multi-ref edit) using `tok`.
pub fn tokenizeQwenImage21Prompt(
    gpa: Allocator,
    tok: *const tokenizer.Tokenizer,
    prompt: []const u8,
    n_refs: usize,
) tokenizer.Error!PromptTokens {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(gpa);

    const sys_ids = try tok.encode(gpa, system_prefix, true);
    defer gpa.free(sys_ids);
    try ids.appendSlice(gpa, sys_ids);

    var drop: usize = 0;
    var seen: u32 = 0;
    for (sys_ids, 0..) |tid, i| {
        if (tid == te_mod.im_start_token_id) {
            seen += 1;
            if (seen == 2) {
                drop = i;
                break;
            }
        }
    }

    const slots = try gpa.alloc(u32, n_refs);
    errdefer gpa.free(slots);

    if (n_refs > 0) {
        const InlineHit = struct {
            ref_idx: usize,
            end_byte: usize,
            fn lessThan(_: void, a: @This(), b: @This()) bool {
                return if (a.end_byte != b.end_byte) a.end_byte < b.end_byte else a.ref_idx < b.ref_idx;
            }
        };

        var hits: std.ArrayList(InlineHit) = .empty;
        defer hits.deinit(gpa);
        var missing: std.ArrayList(usize) = .empty;
        defer missing.deinit(gpa);

        var tag_buf: [32]u8 = undefined;
        for (0..n_refs) |ri| {
            const needle = std.mem.print(&tag_buf, "<image{d}>", .{ri + 1}) catch return error.OutOfMemory;
            if (std.mem.find(u8, prompt, needle)) |pos| {
                try hits.append(gpa, .{ .ref_idx = ri, .end_byte = pos + needle.len });
            } else {
                try missing.append(gpa, ri);
            }
        }

        for (missing.items, 0..) |ri, mi| {
            const tag = std.mem.print(&tag_buf, "{s}<image{d}>", .{ if (mi > 0) " " else "", ri + 1 }) catch return error.OutOfMemory;
            const tag_ids = try tok.encode(gpa, tag, false);
            defer gpa.free(tag_ids);
            try ids.appendSlice(gpa, tag_ids);
            slots[ri] = @intCast(ids.items.len - drop);
        }

        if (hits.items.len > 0) {
            std.mem.sort(InlineHit, hits.items, {}, InlineHit.lessThan);
            var cursor: usize = 0;
            for (hits.items) |hit| {
                const chunk = prompt[cursor..hit.end_byte];
                if (chunk.len > 0) {
                    const chunk_ids = try tok.encode(gpa, chunk, false);
                    defer gpa.free(chunk_ids);
                    try ids.appendSlice(gpa, chunk_ids);
                }
                slots[hit.ref_idx] = @intCast(ids.items.len - drop);
                cursor = hit.end_byte;
            }
            if (cursor < prompt.len) {
                const tail_ids = try tok.encode(gpa, prompt[cursor..], false);
                defer gpa.free(tail_ids);
                try ids.appendSlice(gpa, tail_ids);
            }
        } else {
            const body_ids = try tok.encode(gpa, prompt, false);
            defer gpa.free(body_ids);
            try ids.appendSlice(gpa, body_ids);
        }
    } else {
        const body_ids = try tok.encode(gpa, prompt, false);
        defer gpa.free(body_ids);
        try ids.appendSlice(gpa, body_ids);
    }

    const suf_ids = try tok.encode(gpa, assistant_suffix, true);
    defer gpa.free(suf_ids);
    try ids.appendSlice(gpa, suf_ids);

    return .{
        .ids = try ids.toOwnedSlice(gpa),
        .image_slots = slots,
    };
}

/// Normalizes a raw `Qwen-Image-2.1` VAE latent `(z - mean) / std` in place.
pub fn normalizeQwenLatentInPlace(z: []f32, h_lat: u32, w_lat: u32) void {
    const n_pix: usize = @as(usize, h_lat) * w_lat;
    for (0..n_pix) |p| {
        const base = p * 64;
        for (0..64) |c| {
            z[base + c] = (z[base + c] - vae_mod.latents_mean[c]) / vae_mod.latents_std[c];
        }
    }
}

test "EncodeVaeWorkPlan chooses blocks for single 1-tile ref and fixed tile totals for multi-tile/multi-ref (#209)" {
    const count_fn = struct {
        fn bands(h: u32, w: u32) u32 {
            return if (h <= 512 and w <= 512) 1 else 2;
        }
    }.bands;

    // Single 512x512 ref -> 1 single-tile call -> blocks (total = 6).
    const dims1 = [_]vision.image.ImageDimensions{.{ .width = 512, .height = 512 }};
    var p1 = EncodeVaeWorkPlan.fromRefs(&dims1, 1, 512, 512, 0, 1.0, false, false, false, count_fn, null, null);
    try std.testing.expectEqual(events.Unit.blocks, p1.unit);
    try std.testing.expectEqual(@as(u32, 6), p1.total);
    const r1 = p1.nextRange(1);
    try std.testing.expectEqual(@as(u32, 0), r1.offset);
    try std.testing.expectEqual(@as(u32, 6), p1.offset);

    // Single 1024x1024 ref -> 2 bands -> tiles (total = 2).
    const dims2 = [_]vision.image.ImageDimensions{.{ .width = 1024, .height = 1024 }};
    const p2 = EncodeVaeWorkPlan.fromRefs(&dims2, 1, 1024, 1024, 0, 1.0, false, false, false, count_fn, null, null);
    try std.testing.expectEqual(events.Unit.tiles, p2.unit);
    try std.testing.expectEqual(@as(u32, 2), p2.total);

    // Two 512x512 refs -> 2 calls of 1 band each -> tiles (total = 2), monotonic offsets, retry resets offset to 0.
    const dims3 = [_]vision.image.ImageDimensions{
        .{ .width = 512, .height = 512 },
        .{ .width = 512, .height = 512 },
    };
    var p3 = EncodeVaeWorkPlan.fromRefs(&dims3, 2, 512, 512, 512, 1.0, false, false, false, count_fn, null, null);
    try std.testing.expectEqual(events.Unit.tiles, p3.unit);
    try std.testing.expectEqual(@as(u32, 2), p3.total);
    const ra = p3.nextRange(1);
    const rb = p3.nextRange(1);
    try std.testing.expectEqual(@as(u32, 0), ra.offset);
    try std.testing.expectEqual(@as(u32, 1), rb.offset);
    p3.emitStart(); // retry resets offset to 0!
    try std.testing.expectEqual(@as(u32, 0), p3.offset);
}
