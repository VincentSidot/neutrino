//! Per-step observer hook, stage lifecycle events, and cooperative cancellation
//! helpers for image generation pipelines (`#170`).
//!
//! Designed for zero cost and bit-exact equivalence when `StepObserver` is `null`:
//! denoise loops check `if (observer)` only once per Euler step on the host.

const std = @import("std");

/// Coarse execution stage emitted during `/v1/images/*` SSE streaming (`#170`).
pub const Stage = enum(u8) {
    /// Blocked waiting for `VramArbiter` to grant GPU VRAM headroom.
    waiting,
    /// Encoding reference images (VAE) and text prompt (Qwen3-VL 8B TE).
    encode,
    /// Running iterative DiT Euler denoising steps.
    denoise,
    /// Decoding denoised latents via VAE and encoding output PNG bytes.
    decode,

    /// Canonical lowercase JSON string.
    pub fn asStr(self: Stage) []const u8 {
        return @tagName(self);
    }
};

/// Full-frame context used by `preview.renderLinearPreviewPng` to composite a cropped
/// region edit's live step preview back into full-image proportions (`#182`).
pub const RegionPreviewOverlay = struct {
    full_w: u32,
    full_h: u32,
    crop_x0: u32,
    crop_y0: u32,
    /// Core edited region pixel box `[x0, x1) x [y0, y1)` in full-image coordinates.
    reg_x0: u32,
    reg_y0: u32,
    reg_x1: u32,
    reg_y1: u32,
    /// Pre-downscaled source thumbnail (`[full_h/8, full_w/8, 3]` u8 RGB).
    src_thumb_rgb: []const u8,
};

/// Host-side latent snapshot passed to `StepObserver.onStepFn` after each Euler update (`#170`).
pub const StepEvent = struct {
    /// 0-based index of the current seed image within a macro-batch.
    image: u32,
    /// Total number of images in the macro-batch (`1..8`).
    images: u32,
    /// 1-based completed step number (`1..steps`).
    step: u32,
    /// Total active denoising steps for this image (after `denoise` truncation).
    steps: u32,
    /// Next noise schedule sigma (`sigmas[step]`, `0.0` on final step).
    sigma_next: f32,
    /// Updated latent tensor `x` in model native layout (`NHWC` for Qwen-Image-2.1, `NCHW` for Ideogram 4.6).
    x: []const f32,
    /// Velocity prediction `v` applied during this Euler step (same layout as `x`).
    v: []const f32,
    /// Latent height (`height / 16`).
    h_lat: u32,
    /// Latent width (`width / 16`).
    w_lat: u32,
    /// True when this step used cached/forecast velocity (TaylorSeer or DiCache).
    cached: bool = false,
    /// Optional full-frame overlay for cropped region edits (`#182`).
    region_overlay: ?RegionPreviewOverlay = null,
};

/// Completed PNG image payload passed to `StepObserver.onImageFn` as each image finishes VAE decode (`#179`).
pub const ImageEvent = struct {
    /// 0-based index of the finished image within a macro-batch.
    image: u32,
    /// Seed used for this image.
    seed: u64,
    /// Output width in pixels.
    width: u32,
    /// Output height in pixels.
    height: u32,
    /// Encoded PNG bytes (borrowed for the duration of the callback).
    png_bytes: []const u8,
};

/// Optional host-side callback interface for live progress, SSE events, and previews (`#170`, `#179`).
pub const StepObserver = struct {
    ctx: *anyopaque,
    /// Invoked on the host immediately after each Euler step update.
    onStepFn: *const fn (ctx: *anyopaque, ev: StepEvent) void,
    /// Optional callback invoked on coarse stage transitions (`waiting`, `encode`, `denoise`, `decode`).
    onStageFn: ?*const fn (ctx: *anyopaque, stage: Stage) void = null,
    /// Optional callback invoked immediately as each image finishes VAE decode + PNG encode (`#179`).
    onImageFn: ?*const fn (ctx: *anyopaque, ev: ImageEvent) void = null,

    /// Dispatches a completed Euler step event to `onStepFn`.
    pub inline fn emitStep(self: StepObserver, ev: StepEvent) void {
        self.onStepFn(self.ctx, ev);
    }

    /// Dispatches a coarse stage transition to `onStageFn` when installed.
    pub inline fn emitStage(self: StepObserver, stage: Stage) void {
        if (self.onStageFn) |f| f(self.ctx, stage);
    }

    /// Dispatches a decoded image event to `onImageFn` when installed (`#179`).
    pub inline fn emitImage(self: StepObserver, ev: ImageEvent) void {
        if (self.onImageFn) |f| f(self.ctx, ev);
    }
};

/// Returns `true` when `cancel_flag` is present and set.
pub inline fn isCancelled(cancel_flag: ?*const std.atomic.Value(bool)) bool {
    const f = cancel_flag orelse return false;
    return f.load(.acquire);
}

/// Returns `error.Cancelled` if `cancel_flag` is present and set.
pub inline fn checkCancel(cancel_flag: ?*const std.atomic.Value(bool)) error{Cancelled}!void {
    if (isCancelled(cancel_flag)) return error.Cancelled;
}

test "events helpers report stage names and check cancel_flag (#170)" {
    try std.testing.expectEqualStrings("waiting", Stage.waiting.asStr());
    try std.testing.expectEqualStrings("encode", Stage.encode.asStr());
    try std.testing.expectEqualStrings("denoise", Stage.denoise.asStr());
    try std.testing.expectEqualStrings("decode", Stage.decode.asStr());

    try checkCancel(null);
    var flag = std.atomic.Value(bool).init(false);
    try checkCancel(&flag);
    flag.store(true, .release);
    try std.testing.expectError(error.Cancelled, checkCancel(&flag));
}
