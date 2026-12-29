//! Per-stage VRAM pre-flight planning, decode retry without losing latents,
//! and live `max_pixels_now` calculation for image generation pipelines (`#178`).

const std = @import("std");
const log = std.log.scoped(.image_gen);
const cuda = @import("cuda");
const vision = @import("vision");
const events = @import("events.zig");
const schedule = @import("schedule.zig");
const region_mod = @import("region.zig");
const lora_mod = @import("lora.zig");
const helpers = @import("pipeline_helpers.zig");
const dit_mod = @import("qwen_image21.zig");
const ideogram_mod = @import("ideogram46.zig");
const vae_mod = @import("vae.zig");
const flux2_vae_mod = @import("flux2_vae.zig");

/// Default VRAM reservation for the ephemeral `Qwen3-VL 8B` text encoder (`~7.4 GiB`).
pub const te_lease_bytes: u64 = 7600 * 1024 * 1024;
/// Safety margin added on top of exact per-stage tensor estimates for driver overhead.
pub const stage_margin_bytes: u64 = 256 * 1024 * 1024;
/// Default number of retry attempts when acquiring VRAM for VAE decode (`60 * 250 ms = 15 s`).
pub const default_decode_retry_attempts: u32 = 60;
/// Sleep interval between decode VRAM retry attempts in milliseconds.
pub const default_decode_retry_sleep_ms: u32 = 250;

/// Extra VRAM headroom requested on a stage-start allocation retry (`#183`).
pub const stage_retry_extra_bytes: u64 = 512 * 1024 * 1024;
/// Sleep interval (ms) before retrying a failed stage-start allocation (`#183`).
pub const stage_retry_sleep_ms: u32 = 250;

/// Largest `(w, h)` with the requested proportions (in steps of 16) that fits in free VRAM (`#189`).
pub const FitsDims = struct {
    w: u32,
    h: u32,
};

/// Maximum number of source reference images tracked during pre-flight planning (`#189`).
pub const max_plan_refs: usize = 16;

/// Structured diagnostics populated on `VramTooSmall`, `VramLimitExceeded`, or stage `OutOfMemory` (`#178`, `#182`, `#183`, `#189`).
pub const VramShortage = struct {
    need_mib: u64 = 0,
    available_mib: u64 = 0,
    max_pixels_now: u64 = 0,
    max_pixels_now_edit: u64 = 0,
    stage: ?events.Stage = null,
    /// Largest `(w, h)` with the requested proportions that fits right now (`null` when nothing fits, `#189`).
    fits: ?FitsDims = null,
};

/// Worst-case VRAM requirement across all sequential stages of one image generation request (`#178`).
pub const StageBudget = struct {
    encode_bytes: u64 = 0,
    te_bytes: u64 = 0,
    dit_bytes: u64 = 0,
    decode_bytes: u64 = 0,

    /// Maximum single-stage VRAM footprint (stages run sequentially with `0 MiB` between them).
    pub fn peakBytes(self: StageBudget) u64 {
        return @max(@max(self.encode_bytes, self.te_bytes), @max(self.dit_bytes, self.decode_bytes));
    }

    /// Returns the stage responsible for `peakBytes()` (`#183`).
    pub fn peakStage(self: StageBudget) events.Stage {
        var best: u64 = self.dit_bytes;
        var st: events.Stage = .denoise;
        if (self.decode_bytes > best) {
            best = self.decode_bytes;
            st = .decode;
        }
        if (self.te_bytes > best) {
            best = self.te_bytes;
            st = .encode;
        }
        if (self.encode_bytes > best) {
            st = .encode;
        }
        return st;
    }
};

/// Rounds byte counts up to whole MiB.
pub fn ceilMib(bytes: u64) u64 {
    return (bytes + (1 << 20) - 1) >> 20;
}

/// Queries the maximum VRAM bytes currently acquirable under `ceiling_bytes` (`#178`).
/// Prefers the live `VramArbiter` probe (`hooks.maxAvailableBytes`), falling back to
/// `ceiling_bytes - usedVramBytes()` when running standalone without an arbiter.
pub fn queryAvailableVramBytes(hooks: ?cuda.transfer.ResourceHook, ceiling_bytes: u64) u64 {
    if (hooks) |h| {
        if (h.maxAvailableBytes()) |avail| return @min(avail, ceiling_bytes);
    }
    if (cuda.transfer.usedVramBytes()) |used| {
        return ceiling_bytes -| used;
    } else |_| {
        return ceiling_bytes;
    }
}

/// Verifies that every stage in `budget` can fit inside `avail_bytes` BEFORE denoising starts (`#178`, `#182`, `#183`, `#189`).
/// Populates `shortage_out` with exact MiB, stage, `max_pixels_now`, `max_pixels_now_edit`, and optional `fits` on refusal.
pub fn checkPreflight(
    avail_bytes: u64,
    budget: StageBudget,
    max_pixels_now: u64,
    max_pixels_now_edit: u64,
    shortage_out: ?*VramShortage,
) error{VramTooSmall}!void {
    const peak = budget.peakBytes();
    if (peak > avail_bytes) {
        if (shortage_out) |out| {
            out.* = .{
                .need_mib = ceilMib(peak),
                .available_mib = avail_bytes >> 20,
                .max_pixels_now = max_pixels_now,
                .max_pixels_now_edit = max_pixels_now_edit,
                .stage = budget.peakStage(),
                .fits = null,
            };
        }
        return error.VramTooSmall;
    }
}

/// Like `checkPreflight`, and on refusal lazily computes the largest `(w, h)` with the requested
/// `(req_w, req_h)` proportions (in steps of `spec.multiple`) that fits in `avail_bytes` for
/// **this** exact request (`#189`).
pub fn checkPreflightWithFitSearch(
    spec: schedule.ModelSizeSpec,
    req_w: u32,
    req_h: u32,
    avail_bytes: u64,
    budget: StageBudget,
    max_pixels_now: u64,
    max_pixels_now_edit: u64,
    ctx: *const anyopaque,
    peakForSizeFn: *const fn (ctx: *const anyopaque, w: u32, h: u32) u64,
    shortage_out: ?*VramShortage,
) error{VramTooSmall}!void {
    const peak = budget.peakBytes();
    if (peak > avail_bytes) {
        if (shortage_out) |out| {
            out.* = .{
                .need_mib = ceilMib(peak),
                .available_mib = avail_bytes >> 20,
                .max_pixels_now = max_pixels_now,
                .max_pixels_now_edit = max_pixels_now_edit,
                .stage = budget.peakStage(),
                .fits = computeLargestFittingSize(spec, req_w, req_h, avail_bytes, ctx, peakForSizeFn),
            };
        }
        return error.VramTooSmall;
    }
}

/// Computes the largest `(w, h)` with the requested `(req_w, req_h)` proportions (in steps of
/// `spec.multiple`) that satisfies `schedule.validateSize` and fits within `avail_bytes` (`#189`).
/// Returns `null` when even the smallest valid size with those proportions does not fit.
pub fn computeLargestFittingSize(
    spec: schedule.ModelSizeSpec,
    req_w: u32,
    req_h: u32,
    avail_bytes: u64,
    ctx: *const anyopaque,
    peakForSizeFn: *const fn (ctx: *const anyopaque, w: u32, h: u32) u64,
) ?FitsDims {
    if (req_w == 0 or req_h == 0) return null;
    const m: u32 = @max(@as(u32, 1), spec.multiple);
    const landscape = req_w >= req_h;
    const long_req: u64 = if (landscape) req_w else req_h;
    const short_req: u64 = if (landscape) req_h else req_w;
    const k_hi: u32 = @min(@as(u32, @intCast(long_req)), spec.max_side) / m;
    const k_lo: u32 = (spec.min_side + m - 1) / m;
    if (k_hi < k_lo) return null;

    var k: u32 = k_hi;
    while (k >= k_lo) : (k -= 1) {
        const long_side: u32 = k * m;
        const denom: u64 = long_req * m;
        const short_steps: u64 = (@as(u64, long_side) * short_req + denom / 2) / denom;
        const short_side: u32 = @intCast(@min(short_steps * m, @as(u64, spec.max_side)));
        const cand_w: u32 = if (landscape) long_side else short_side;
        const cand_h: u32 = if (landscape) short_side else long_side;
        schedule.validateSize(spec, cand_w, cand_h) catch {
            if (k == k_lo) break;
            continue;
        };
        if (peakForSizeFn(ctx, cand_w, cand_h) <= avail_bytes) {
            return .{ .w = cand_w, .h = cand_h };
        }
        if (k == k_lo) break;
    }
    return null;
}

/// Peeked source image dimensions (`width x height`) captured once per request for exact
/// pre-flight budgeting and per-request `fits` search (`#189`).
pub const SourceDimsList = struct {
    items: [max_plan_refs]vision.image.ImageDimensions = undefined,
    len: usize = 0,
    total_refs: usize = 0,

    /// Peeks headers of `ref_images` (falling back to `fallback_w x fallback_h` on unknown headers)
    /// and validates `RegionSizeMismatch` when `region != null` (`#189`).
    pub fn peek(
        ref_images: []const []const u8,
        fallback_w: u32,
        fallback_h: u32,
        region: ?region_mod.Region,
    ) error{RegionSizeMismatch}!SourceDimsList {
        var out: SourceDimsList = .{ .total_refs = ref_images.len };
        for (ref_images, 0..) |img_bytes, ri| {
            const dims = vision.image.peekDimensions(img_bytes) catch vision.image.ImageDimensions{
                .width = fallback_w,
                .height = fallback_h,
            };
            if (ri == 0 and region != null) {
                if (dims.width != fallback_w or dims.height != fallback_h) return error.RegionSizeMismatch;
            }
            if (out.len < max_plan_refs) {
                out.items[out.len] = dims;
                out.len += 1;
            }
        }
        return out;
    }
};

/// Exact per-request stage-budget evaluator for `Qwen-Image-2.1` pre-flight and `fits` search (`#189`).
pub const Qwen21RequestPlan = struct {
    dit: *const dit_mod.QwenImage21Dit,
    vae: *const vae_mod.QwenImage21Vae,
    src_dims: *const SourceDimsList,
    ref_resolution: u32,
    region: ?region_mod.Region,
    region_global_ref: bool,
    n_txt: u32,
    use_cfg: bool,
    lora_est: lora_mod.VramEstimate,
    te_cached: bool,

    /// Computes exact sequential stage VRAM budget for this request at output size `(w, h)`.
    pub fn budgetForSize(self: *const Qwen21RequestPlan, w: u32, h: u32) StageBudget {
        const crop_plan = helpers.initCropPlan(self.region, w, h);
        const work_w = crop_plan.cropW();
        const work_h = crop_plan.cropH();
        const h_lat = work_h / 16;
        const w_lat = work_w / 16;
        const use_global_ref = crop_plan.cropped and self.region_global_ref;

        var pred_refs: [max_plan_refs]dit_mod.RefLatent = undefined;
        var pred_refs_n: usize = 0;
        var max_enc_h: u32 = 0;
        var max_enc_w: u32 = 0;
        for (self.src_dims.items[0..self.src_dims.len], 0..) |d, ri| {
            if (ri == 0 and self.region != null) {
                max_enc_h = @max(max_enc_h, work_h);
                max_enc_w = @max(max_enc_w, work_w);
                if (pred_refs_n < pred_refs.len) {
                    pred_refs[pred_refs_n] = .{ .data = &.{}, .h_lat = h_lat, .w_lat = w_lat };
                    pred_refs_n += 1;
                }
                if (use_global_ref) {
                    const gd = helpers.computeRefDimensions(w, h, 5, 512);
                    max_enc_h = @max(max_enc_h, gd.h);
                    max_enc_w = @max(max_enc_w, gd.w);
                    if (pred_refs_n < pred_refs.len) {
                        pred_refs[pred_refs_n] = .{ .data = &.{}, .h_lat = gd.h / 16, .w_lat = gd.w / 16 };
                        pred_refs_n += 1;
                    }
                }
            } else {
                const rd = helpers.computeEditRefDimensions(
                    ri,
                    d.width,
                    d.height,
                    work_w,
                    work_h,
                    self.src_dims.total_refs,
                    self.ref_resolution,
                    self.region == null,
                );
                max_enc_h = @max(max_enc_h, rd.h);
                max_enc_w = @max(max_enc_w, rd.w);
                if (pred_refs_n < pred_refs.len) {
                    pred_refs[pred_refs_n] = .{ .data = &.{}, .h_lat = rd.h / 16, .w_lat = rd.w / 16 };
                    pred_refs_n += 1;
                }
            }
        }
        return .{
            .encode_bytes = if (self.src_dims.total_refs > 0)
                self.vae.estimateEncodeVramBytes(max_enc_h, max_enc_w) + stage_margin_bytes
            else
                0,
            .te_bytes = if (self.te_cached) 0 else te_lease_bytes,
            .dit_bytes = self.dit.estimateSessionVramBytesWithAdapters(
                h_lat,
                w_lat,
                self.n_txt,
                pred_refs[0..pred_refs_n],
                !self.use_cfg,
                self.lora_est,
            ) + stage_margin_bytes,
            .decode_bytes = self.vae.estimateDecodeVramBytes(h_lat, w_lat) + stage_margin_bytes,
        };
    }

    /// Type-erased callback for `computeLargestFittingSize` / `checkPreflightWithFitSearch`.
    pub fn peakForSize(raw: *const anyopaque, w: u32, h: u32) u64 {
        const self: *const Qwen21RequestPlan = @ptrCast(@alignCast(raw));
        return self.budgetForSize(w, h).peakBytes();
    }
};

/// Exact per-request stage-budget evaluator for `Ideogram 4.6` pre-flight and `fits` search (`#189`).
pub const Ideogram46RequestPlan = struct {
    dit: *const ideogram_mod.Ideogram46Dit,
    vae: *const flux2_vae_mod.Flux2Vae,
    src_dims: *const SourceDimsList,
    ref_resolution: u32,
    region: ?region_mod.Region,
    region_global_ref: bool,
    n_txt: u32,
    lora_est: lora_mod.VramEstimate,
    te_cached: bool,

    /// Computes exact sequential stage VRAM budget for this request at output size `(w, h)`.
    pub fn budgetForSize(self: *const Ideogram46RequestPlan, w: u32, h: u32) StageBudget {
        const crop_plan = helpers.initCropPlan(self.region, w, h);
        const work_w = crop_plan.cropW();
        const work_h = crop_plan.cropH();
        const h_lat = work_h / 16;
        const w_lat = work_w / 16;
        const use_global_ref = crop_plan.cropped and self.region_global_ref;

        var pred_refs: [max_plan_refs]ideogram_mod.RefLatent = undefined;
        var pred_refs_n: usize = 0;
        var max_enc_h: u32 = 0;
        var max_enc_w: u32 = 0;
        for (self.src_dims.items[0..self.src_dims.len], 0..) |d, ri| {
            if (ri == 0 and self.region != null) {
                max_enc_h = @max(max_enc_h, work_h);
                max_enc_w = @max(max_enc_w, work_w);
                if (pred_refs_n < pred_refs.len) {
                    pred_refs[pred_refs_n] = .{ .data = &.{}, .h_lat = h_lat, .w_lat = w_lat };
                    pred_refs_n += 1;
                }
                if (use_global_ref) {
                    const gd = helpers.computeRefDimensions(w, h, 5, 512);
                    max_enc_h = @max(max_enc_h, gd.h);
                    max_enc_w = @max(max_enc_w, gd.w);
                    if (pred_refs_n < pred_refs.len) {
                        pred_refs[pred_refs_n] = .{ .data = &.{}, .h_lat = gd.h / 16, .w_lat = gd.w / 16 };
                        pred_refs_n += 1;
                    }
                }
            } else {
                const rd = helpers.computeEditRefDimensions(
                    ri,
                    d.width,
                    d.height,
                    work_w,
                    work_h,
                    self.src_dims.total_refs,
                    self.ref_resolution,
                    self.region == null,
                );
                max_enc_h = @max(max_enc_h, rd.h);
                max_enc_w = @max(max_enc_w, rd.w);
                if (pred_refs_n < pred_refs.len) {
                    pred_refs[pred_refs_n] = .{ .data = &.{}, .h_lat = rd.h / 16, .w_lat = rd.w / 16 };
                    pred_refs_n += 1;
                }
            }
        }
        return .{
            .encode_bytes = if (self.src_dims.total_refs > 0)
                self.vae.estimateEncodeVramBytes(max_enc_h, max_enc_w) + stage_margin_bytes
            else
                0,
            .te_bytes = if (self.te_cached) 0 else te_lease_bytes,
            .dit_bytes = self.dit.estimateSessionVramBytesWithAdapters(
                h_lat,
                w_lat,
                self.n_txt,
                pred_refs[0..pred_refs_n],
                self.lora_est,
            ) + stage_margin_bytes,
            .decode_bytes = self.vae.estimateDecodeVramBytes(h_lat, w_lat) + stage_margin_bytes,
        };
    }

    /// Type-erased callback for `computeLargestFittingSize` / `checkPreflightWithFitSearch`.
    pub fn peakForSize(raw: *const anyopaque, w: u32, h: u32) u64 {
        const self: *const Ideogram46RequestPlan = @ptrCast(@alignCast(raw));
        return self.budgetForSize(w, h).peakBytes();
    }
};

/// Records stage-specific VRAM shortage diagnostics when a stage fails with `OutOfMemory` / `VramLimitExceeded` (`#183`).
pub fn recordStageFailure(
    shortage_out: ?*VramShortage,
    stage: events.Stage,
    need_bytes: u64,
    avail_bytes: u64,
    max_pixels_now: u64,
    max_pixels_now_edit: u64,
) void {
    if (shortage_out) |out| {
        out.* = .{
            .need_mib = ceilMib(need_bytes),
            .available_mib = avail_bytes >> 20,
            .max_pixels_now = max_pixels_now,
            .max_pixels_now_edit = max_pixels_now_edit,
            .stage = stage,
        };
    }
}

/// Computes the largest pixel count `<= spec.max_pixels` whose peak stage VRAM fits in `avail_bytes` (`#178`).
/// Returns `0` when even `spec.min_side x spec.min_side` exceeds `avail_bytes`.
pub fn computeMaxPixelsNow(
    spec: schedule.ModelSizeSpec,
    avail_bytes: u64,
    ctx: *const anyopaque,
    peakForSizeFn: *const fn (ctx: *const anyopaque, w: u32, h: u32) u64,
) u64 {
    const m: u32 = @max(@as(u32, 1), spec.multiple);
    // Fast path: check full native ceiling (e.g. 2048x2048 / 2752x1536) directly.
    const max_sq_side: u32 = @min(spec.max_side, @as(u32, @intFromFloat(@sqrt(@as(f64, @floatFromInt(spec.max_pixels))))) / m * m);
    if (max_sq_side >= spec.min_side and peakForSizeFn(ctx, max_sq_side, max_sq_side) <= avail_bytes) {
        // Also verify max_pixels rectangular extreme (e.g. 2752x1536) if larger than max_sq_side^2.
        const max_sq_pix: u64 = @as(u64, max_sq_side) * max_sq_side;
        if (spec.max_pixels <= max_sq_pix) return spec.max_pixels;
        const rect_w: u32 = @min(spec.max_side, ((@as(u32, @intCast((spec.max_pixels + max_sq_side - 1) / max_sq_side)) + m - 1) / m) * m);
        const rect_h: u32 = @max(spec.min_side, (@as(u32, @intCast(spec.max_pixels / rect_w)) / m) * m);
        if (peakForSizeFn(ctx, rect_w, rect_h) <= avail_bytes) return spec.max_pixels;
        return max_sq_pix;
    }
    if (peakForSizeFn(ctx, spec.min_side, spec.min_side) > avail_bytes) return 0;

    var lo: u32 = spec.min_side / m;
    var hi: u32 = max_sq_side / m;
    var best_side: u32 = spec.min_side;
    while (lo <= hi) {
        const mid = lo + (hi - lo) / 2;
        const side = mid * m;
        if (peakForSizeFn(ctx, side, side) <= avail_bytes) {
            best_side = side;
            lo = mid + 1;
        } else {
            if (mid == 0) break;
            hi = mid - 1;
        }
    }
    return @min(spec.max_pixels, @as(u64, best_side) * best_side);
}

/// Computes live `max_pixels_now` for `Qwen-Image-2.1` given `dit`, `vae`, `hooks`, and `ceiling_bytes` (`#178`).
pub fn maxPixelsNowQwen21(
    dit: *const dit_mod.QwenImage21Dit,
    vae: *const vae_mod.QwenImage21Vae,
    hooks: ?cuda.transfer.ResourceHook,
    ceiling_bytes: u64,
    te_cached: bool,
) u64 {
    const Ctx = struct {
        dit: *const dit_mod.QwenImage21Dit,
        vae: *const vae_mod.QwenImage21Vae,
        te_cached: bool,
        fn peak(raw: *const anyopaque, w: u32, h: u32) u64 {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const h_lat = h / 16;
            const w_lat = w / 16;
            const dit_b = c.dit.estimateSessionVramBytes(h_lat, w_lat, 128, &.{}, true, 0, 0) + stage_margin_bytes;
            const dec_b = c.vae.estimateDecodeVramBytes(h_lat, w_lat) + stage_margin_bytes;
            const te_b: u64 = if (c.te_cached) 0 else te_lease_bytes;
            return @max(@max(dit_b, dec_b), te_b);
        }
    };
    const ctx: Ctx = .{ .dit = dit, .vae = vae, .te_cached = te_cached };
    const avail = queryAvailableVramBytes(hooks, ceiling_bytes);
    return computeMaxPixelsNow(schedule.qwen21_sizes, avail, &ctx, Ctx.peak);
}

/// Computes live `max_pixels_now` for `Ideogram 4.6` given `dit`, `vae`, `hooks`, and `ceiling_bytes` (`#178`).
pub fn maxPixelsNowIdeogram46(
    dit: *const ideogram_mod.Ideogram46Dit,
    vae: *const flux2_vae_mod.Flux2Vae,
    hooks: ?cuda.transfer.ResourceHook,
    ceiling_bytes: u64,
    te_cached: bool,
) u64 {
    const Ctx = struct {
        dit: *const ideogram_mod.Ideogram46Dit,
        vae: *const flux2_vae_mod.Flux2Vae,
        te_cached: bool,
        fn peak(raw: *const anyopaque, w: u32, h: u32) u64 {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const h_lat = h / 16;
            const w_lat = w / 16;
            const dit_b = c.dit.estimateSessionVramBytes(h_lat, w_lat, 128, &.{}) + stage_margin_bytes;
            const dec_b = c.vae.estimateDecodeVramBytes(h_lat, w_lat) + stage_margin_bytes;
            const te_b: u64 = if (c.te_cached) 0 else te_lease_bytes;
            return @max(@max(dit_b, dec_b), te_b);
        }
    };
    const ctx: Ctx = .{ .dit = dit, .vae = vae, .te_cached = te_cached };
    const avail = queryAvailableVramBytes(hooks, ceiling_bytes);
    return computeMaxPixelsNow(schedule.ideogram46_sizes, avail, &ctx, Ctx.peak);
}

/// Computes live `max_pixels_now_edit` for `Qwen-Image-2.1` (1 full-size reference + encode + DiT + decode, `#182`).
pub fn maxPixelsNowEditQwen21(
    dit: *const dit_mod.QwenImage21Dit,
    vae: *const vae_mod.QwenImage21Vae,
    hooks: ?cuda.transfer.ResourceHook,
    ceiling_bytes: u64,
    te_cached: bool,
) u64 {
    const Ctx = struct {
        dit: *const dit_mod.QwenImage21Dit,
        vae: *const vae_mod.QwenImage21Vae,
        te_cached: bool,
        fn peak(raw: *const anyopaque, w: u32, h: u32) u64 {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const h_lat = h / 16;
            const w_lat = w / 16;
            const ref = [_]dit_mod.RefLatent{.{ .data = &.{}, .h_lat = h_lat, .w_lat = w_lat }};
            const enc_b = c.vae.estimateEncodeVramBytes(h, w) + stage_margin_bytes;
            const dit_b = c.dit.estimateSessionVramBytes(h_lat, w_lat, 128, &ref, true, 0, 0) + stage_margin_bytes;
            const dec_b = c.vae.estimateDecodeVramBytes(h_lat, w_lat) + stage_margin_bytes;
            const te_b: u64 = if (c.te_cached) 0 else te_lease_bytes;
            return @max(@max(enc_b, te_b), @max(dit_b, dec_b));
        }
    };
    const ctx: Ctx = .{ .dit = dit, .vae = vae, .te_cached = te_cached };
    const avail = queryAvailableVramBytes(hooks, ceiling_bytes);
    return computeMaxPixelsNow(schedule.qwen21_sizes, avail, &ctx, Ctx.peak);
}

/// Computes live `max_pixels_now_edit` for `Ideogram 4.6` (1 full-size reference + encode + DiT + decode, `#182`).
pub fn maxPixelsNowEditIdeogram46(
    dit: *const ideogram_mod.Ideogram46Dit,
    vae: *const flux2_vae_mod.Flux2Vae,
    hooks: ?cuda.transfer.ResourceHook,
    ceiling_bytes: u64,
    te_cached: bool,
) u64 {
    const Ctx = struct {
        dit: *const ideogram_mod.Ideogram46Dit,
        vae: *const flux2_vae_mod.Flux2Vae,
        te_cached: bool,
        fn peak(raw: *const anyopaque, w: u32, h: u32) u64 {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const h_lat = h / 16;
            const w_lat = w / 16;
            const ref = [_]ideogram_mod.RefLatent{.{ .data = &.{}, .h_lat = h_lat, .w_lat = w_lat }};
            const enc_b = c.vae.estimateEncodeVramBytes(h, w) + stage_margin_bytes;
            const dit_b = c.dit.estimateSessionVramBytes(h_lat, w_lat, 128, &ref) + stage_margin_bytes;
            const dec_b = c.vae.estimateDecodeVramBytes(h_lat, w_lat) + stage_margin_bytes;
            const te_b: u64 = if (c.te_cached) 0 else te_lease_bytes;
            return @max(@max(enc_b, te_b), @max(dit_b, dec_b));
        }
    };
    const ctx: Ctx = .{ .dit = dit, .vae = vae, .te_cached = te_cached };
    const avail = queryAvailableVramBytes(hooks, ceiling_bytes);
    return computeMaxPixelsNow(schedule.ideogram46_sizes, avail, &ctx, Ctx.peak);
}

/// Waits briefly for MoE slabs to finish freeing before retrying a failed stage-start allocation (`#183`).
pub fn waitBeforeStageRetry(io: std.Io, cancel_flag: ?*const std.atomic.Value(bool)) error{Cancelled}!void {
    try events.checkCancel(cancel_flag);
    io.sleep(std.Io.Duration.fromMilliseconds(stage_retry_sleep_ms), .awake) catch |err| {
        log.debug("stage retry sleep interrupted: {t}", .{err});
    };
    try events.checkCancel(cancel_flag);
}

/// Acquires VRAM for VAE decode with bounded wait/retry so a transient VRAM spike
/// NEVER discards already-denoised latents held in host RAM (`#178`).
pub fn acquireDecodeWithRetry(
    io: std.Io,
    hooks: ?cuda.transfer.ResourceHook,
    need_bytes: u64,
    observer: ?events.StepObserver,
    cancel_flag: ?*const std.atomic.Value(bool),
    max_attempts: u32,
    retry_sleep_ms: u32,
) error{ VramLimitExceeded, Cancelled }!void {
    try events.checkCancel(cancel_flag);
    const h = hooks orelse return;
    if (observer) |obs| obs.emitStage(.waiting);

    const attempts = @max(@as(u32, 1), max_attempts);
    for (0..attempts) |i| {
        try events.checkCancel(cancel_flag);
        if (h.acquire(need_bytes)) {
            if (events.isCancelled(cancel_flag)) {
                h.release(false);
                return error.Cancelled;
            }
            return;
        }
        if (i + 1 < attempts and retry_sleep_ms > 0) {
            io.sleep(std.Io.Duration.fromMilliseconds(retry_sleep_ms), .awake) catch |err| {
                log.debug("vae decode retry sleep interrupted: {t}", .{err});
            };
        }
    }
    return error.VramLimitExceeded;
}

// =============================================================================
// Unit tests
// =============================================================================

test "checkPreflight rejects oversized requests before step 0 with shortage details (#178)" {
    var shortage: VramShortage = .{};
    const budget: StageBudget = .{
        .te_bytes = 7600 << 20,
        .dit_bytes = 12800 << 20,
        .decode_bytes = 1900 << 20,
    };
    try std.testing.expectError(
        error.VramTooSmall,
        checkPreflight(10_000 << 20, budget, 1_048_576, 786_432, &shortage),
    );
    try std.testing.expectEqual(@as(u64, 12800), shortage.need_mib);
    try std.testing.expectEqual(@as(u64, 10000), shortage.available_mib);
    try std.testing.expectEqual(@as(u64, 1_048_576), shortage.max_pixels_now);
    try std.testing.expectEqual(@as(u64, 786_432), shortage.max_pixels_now_edit);
    try std.testing.expectEqual(@as(?events.Stage, .denoise), shortage.stage);

    try checkPreflight(13_000 << 20, budget, 4_227_072, 2_097_152, &shortage);
}

test "computeMaxPixelsNow scales smoothly with available VRAM (#178)" {
    const linear_model = struct {
        fn peak(_: *const anyopaque, w: u32, h: u32) u64 {
            const pix: u64 = @as(u64, w) * h;
            return (8000 << 20) + pix * 1024;
        }
    };
    var dummy: u8 = 0;
    // Below base 8 GiB -> 0 pixels fit.
    try std.testing.expectEqual(@as(u64, 0), computeMaxPixelsNow(schedule.qwen21_sizes, 7000 << 20, &dummy, linear_model.peak));
    // Plenty of VRAM -> full model ceiling.
    try std.testing.expectEqual(schedule.qwen21_sizes.max_pixels, computeMaxPixelsNow(schedule.qwen21_sizes, 16_000 << 20, &dummy, linear_model.peak));
    // Intermediate budget (10 GiB -> 2 GiB slack -> ~2.09M pixels) -> between 1 MP and 3 MP.
    const mid = computeMaxPixelsNow(schedule.qwen21_sizes, 10_000 << 20, &dummy, linear_model.peak);
    try std.testing.expect(mid >= 1_500_000 and mid <= 2_200_000);

    // Edit budget (2x per-pixel cost for ref+target KV) is strictly smaller than t2i budget at same VRAM,
    // and any square size <= max_pixels_now_edit fits while the next 16-aligned square above exceeds avail (#182).
    const edit_model = struct {
        fn peak(_: *const anyopaque, w: u32, h: u32) u64 {
            const pix: u64 = @as(u64, w) * h;
            return (8000 << 20) + pix * 2048;
        }
    };
    const avail_edit: u64 = 10_500 << 20;
    const max_edit = computeMaxPixelsNow(schedule.qwen21_sizes, avail_edit, &dummy, edit_model.peak);
    const max_t2i = computeMaxPixelsNow(schedule.qwen21_sizes, avail_edit, &dummy, linear_model.peak);
    try std.testing.expect(max_edit > 0 and max_edit < max_t2i);
    const side_ok: u32 = (@as(u32, @intFromFloat(@sqrt(@as(f64, @floatFromInt(max_edit))))) / 16) * 16;
    try std.testing.expect(edit_model.peak(&dummy, side_ok, side_ok) <= avail_edit);
    const side_over: u32 = side_ok + 16;
    try std.testing.expect(edit_model.peak(&dummy, side_over, side_over) > avail_edit);
}

test "acquireDecodeWithRetry retries transient refusal without failing (#178)" {
    const MockHook = struct {
        fail_remaining: u32 = 2,
        calls: u32 = 0,
        fn acquire(raw: *anyopaque, _: u64) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            if (self.fail_remaining > 0) {
                self.fail_remaining -= 1;
                return false;
            }
            return true;
        }
        fn release(_: *anyopaque, _: bool) void {
            // Mock hook: no GPU resource to release.
        }
    };
    var mock: MockHook = .{};
    const hook: cuda.transfer.ResourceHook = .{
        .ctx = &mock,
        .acquireFn = MockHook.acquire,
        .releaseFn = MockHook.release,
    };
    try acquireDecodeWithRetry(std.testing.io, hook, 1800 << 20, null, null, 5, 1);
    try std.testing.expectEqual(@as(u32, 3), mock.calls);

    // Exhausted retries return VramLimitExceeded.
    var always_busy: MockHook = .{ .fail_remaining = 99 };
    const busy_hook: cuda.transfer.ResourceHook = .{
        .ctx = &always_busy,
        .acquireFn = MockHook.acquire,
        .releaseFn = MockHook.release,
    };
    try std.testing.expectError(
        error.VramLimitExceeded,
        acquireDecodeWithRetry(std.testing.io, busy_hook, 1800 << 20, null, null, 3, 1),
    );
    try std.testing.expectEqual(@as(u32, 3), always_busy.calls);
}

test "computeLargestFittingSize and checkPreflightWithFitSearch return exact per-request fits (#189)" {
    const Model = struct {
        n_extra_refs: u64,
        base_bytes: u64,
        bytes_per_px: u64,
        extra_ref_bytes: u64,

        fn peak(raw: *const anyopaque, w: u32, h: u32) u64 {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            const pix: u64 = @as(u64, w) * h;
            return self.base_bytes + pix * self.bytes_per_px + self.n_extra_refs * self.extra_ref_bytes;
        }
    };

    // 1. 16:9 2752x1552 edit with 1 source -> refused at 15455 MiB, fits 2384x1344, and re-asking at fits passes!
    const avail_1: u64 = 15455 << 20;
    const m1: Model = .{
        .n_extra_refs = 0,
        .base_bytes = 9000 << 20,
        .bytes_per_px = 2100, // 2384*1344*2100 = 6.73 GB -> ~15416 MiB <= 15455 MiB; 2400*1344*2100 = ~15460 MiB > 15455
        .extra_ref_bytes = 900 << 20,
    };
    var shortage: VramShortage = .{};
    const b_over: StageBudget = .{ .dit_bytes = Model.peak(&m1, 2752, 1552) };
    try std.testing.expectError(
        error.VramTooSmall,
        checkPreflightWithFitSearch(schedule.qwen21_sizes, 2752, 1552, avail_1, b_over, 4_300_800, 3_211_264, &m1, Model.peak, &shortage),
    );
    const fits1 = shortage.fits orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 0), fits1.w % 16);
    try std.testing.expectEqual(@as(u32, 0), fits1.h % 16);
    try std.testing.expect(helpers.sameAspectWithin16(2752, 1552, fits1.w, fits1.h));
    try std.testing.expectEqual(@as(u32, 2384), fits1.w);
    try std.testing.expectEqual(@as(u32, 1344), fits1.h);
    // Re-asking at `fits` passes preflight!
    const b_fits: StageBudget = .{ .dit_bytes = Model.peak(&m1, fits1.w, fits1.h) };
    try checkPreflightWithFitSearch(schedule.qwen21_sizes, fits1.w, fits1.h, avail_1, b_fits, 4_300_800, 3_211_264, &m1, Model.peak, &shortage);

    // 2. Multi-source request (4 sources -> 3 extra refs) yields strictly smaller `fits`, which also passes!
    const m4: Model = .{
        .n_extra_refs = 3,
        .base_bytes = m1.base_bytes,
        .bytes_per_px = m1.bytes_per_px,
        .extra_ref_bytes = m1.extra_ref_bytes,
    };
    const fits4 = computeLargestFittingSize(schedule.qwen21_sizes, 2752, 1552, avail_1, &m4, Model.peak) orelse return error.TestUnexpectedResult;
    try std.testing.expect(fits4.w < fits1.w and fits4.h < fits1.h);
    try std.testing.expect(Model.peak(&m4, fits4.w, fits4.h) <= avail_1);
    try std.testing.expect(helpers.sameAspectWithin16(2752, 1552, fits4.w, fits4.h));

    // 3. Portrait proportions (`1728x2304`, 3:4) preserve portrait orientation.
    const fits_p = computeLargestFittingSize(schedule.qwen21_sizes, 1728, 2304, avail_1, &m1, Model.peak) orelse return error.TestUnexpectedResult;
    try std.testing.expect(fits_p.h > fits_p.w);
    try std.testing.expect(helpers.sameAspectWithin16(1728, 2304, fits_p.w, fits_p.h));
    try std.testing.expect(Model.peak(&m1, fits_p.w, fits_p.h) <= avail_1);

    // 4. When nothing fits (avail < base_bytes), `fits` is `null`.
    try std.testing.expect(computeLargestFittingSize(schedule.qwen21_sizes, 2752, 1552, 8000 << 20, &m1, Model.peak) == null);
}
