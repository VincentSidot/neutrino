//! Per-step observer hook, stage lifecycle events, and cooperative cancellation
//! helpers for image generation pipelines (`#170`).
//!
//! Designed for zero cost and bit-exact equivalence when `StepObserver` is `null`:
//! denoise loops check `if (observer)` only once per Euler step on the host.

const std = @import("std");
const cuda = @import("cuda");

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

/// Sub-part running inside an image generation stage (`#209`).
pub const Part = enum(u8) {
    vae,
    text,
    weights,

    /// Canonical lowercase JSON string.
    pub fn asStr(self: Part) []const u8 {
        return @tagName(self);
    }
};

/// Real unit of work reported for a stage sub-part (`#209`).
pub const Unit = enum(u8) {
    tiles,
    blocks,
    layers,
    mib,

    /// Canonical JSON string (`"tiles"`, `"blocks"`, `"layers"`, `"MiB"`).
    pub fn asStr(self: Unit) []const u8 {
        return switch (self) {
            .tiles => "tiles",
            .blocks => "blocks",
            .layers => "layers",
            .mib => "MiB",
        };
    }
};

/// Structured progress update emitted on `type: "stage"` SSE events (`#209`).
pub const StageProgress = struct {
    stage: Stage,
    part: Part,
    done: u32,
    total: u32,
    unit: Unit,
    /// 0-based image index (present on `decode`, matching `StepEvent`).
    image: ?u32 = null,
    /// Total image count in the batch (present on `decode`, matching `StepEvent`).
    images: ?u32 = null,
    /// True when a text encoding was satisfied directly from `te_cache`.
    cached: bool = false,
};

/// Shared multi-call progress offset passed into VAE encode/decode helpers (`#209`).
pub const VaeProgressRange = struct {
    observer: ?StepObserver = null,
    cancel_flag: ?*const std.atomic.Value(bool) = null,
    stage: Stage = .encode,
    unit: Unit = .tiles,
    offset: u32 = 0,
    total: u32 = 0,
    image: ?u32 = null,
    images: ?u32 = null,

    /// Emits `offset + local_done` (clamped to `total`) when `observer` is present.
    pub fn report(self: VaeProgressRange, local_done: u32) void {
        if (self.observer) |obs| {
            const done = @min(self.offset + local_done, self.total);
            obs.emitStageProgress(.{
                .stage = self.stage,
                .part = .vae,
                .done = done,
                .total = self.total,
                .unit = self.unit,
                .image = self.image,
                .images = self.images,
            });
        }
    }
};

/// Adapter converting `cuda.transfer.ByteProgressHook` byte counts into `denoise/weights` MiB events (`#209`).
pub const ByteWeightsProgress = struct {
    observer: ?StepObserver,
    offset_bytes: u64 = 0,
    total_bytes: u64,
    total_mib: u32,

    /// Initializes a byte->MiB weight upload progress reporter (`total_mib >= 1`).
    pub fn init(observer: ?StepObserver, total_bytes: u64) ByteWeightsProgress {
        const mib: u64 = (total_bytes + (1 << 20) - 1) >> 20;
        return .{
            .observer = observer,
            .total_bytes = total_bytes,
            .total_mib = @intCast(@max(@as(u64, 1), @min(mib, std.math.maxInt(u32)))),
        };
    }

    /// Emits the opening `done: 0` event for `denoise/weights`.
    pub fn emitStart(self: *const ByteWeightsProgress) void {
        if (self.observer) |obs| {
            obs.emitStageProgress(.{
                .stage = .denoise,
                .part = .weights,
                .done = 0,
                .total = self.total_mib,
                .unit = .mib,
            });
        }
    }

    /// Emits the terminal `done == total` event for `denoise/weights`.
    pub fn emitDone(self: *const ByteWeightsProgress) void {
        if (self.observer) |obs| {
            obs.emitStageProgress(.{
                .stage = .denoise,
                .part = .weights,
                .done = self.total_mib,
                .total = self.total_mib,
                .unit = .mib,
            });
        }
    }

    /// Returns a `cuda.transfer.ByteProgressHook` (`null` when `observer == null`).
    pub fn asHook(self: *ByteWeightsProgress) ?cuda.transfer.ByteProgressHook {
        if (self.observer == null) return null;
        return .{ .ctx = self, .onBytesFn = onBytes };
    }

    fn onBytes(raw: *anyopaque, done_in_span: u64, _: u64) void {
        const self: *ByteWeightsProgress = @ptrCast(@alignCast(raw));
        const obs = self.observer orelse return;
        const abs_done = @min(self.offset_bytes + done_in_span, self.total_bytes);
        const done_mib: u32 = if (abs_done >= self.total_bytes)
            self.total_mib
        else
            @intCast(@min(abs_done >> 20, self.total_mib));
        obs.emitStageProgress(.{
            .stage = .denoise,
            .part = .weights,
            .done = done_mib,
            .total = self.total_mib,
            .unit = .mib,
        });
    }
};

/// Non-blocking CUDA event fence tracker reporting true GPU-completed layers/blocks
/// via `cuEventQuery` without adding extra GPU synchronization (`#209`).
/// When `observer == null`, creates 0 CUDA events (zero overhead).
pub fn EventFenceTracker(comptime max_events: usize) type {
    return struct {
        const Self = @This();

        evs: [max_events]cuda.Event = undefined,
        created: usize = 0,
        recorded: usize = 0,
        reported: usize = 0,
        observer: ?StepObserver = null,
        cancel_flag: ?*const std.atomic.Value(bool) = null,
        stage: Stage = .encode,
        part: Part = .text,
        unit: Unit = .layers,
        offset: u32 = 0,
        total: u32 = 0,
        image: ?u32 = null,
        images: ?u32 = null,

        /// Allocates `n` `disable_timing` events only when `observer != null`.
        pub fn init(
            n: usize,
            observer: ?StepObserver,
            cancel_flag: ?*const std.atomic.Value(bool),
            stage: Stage,
            part: Part,
            unit: Unit,
            offset: u32,
            total: u32,
            image: ?u32,
            images: ?u32,
        ) cuda.Error!Self {
            var self: Self = .{
                .observer = observer,
                .cancel_flag = cancel_flag,
                .stage = stage,
                .part = part,
                .unit = unit,
                .offset = offset,
                .total = total,
                .image = image,
                .images = images,
            };
            if (observer != null) {
                const count = @min(n, max_events);
                errdefer self.deinit();
                for (0..count) |i| {
                    self.evs[i] = try cuda.Event.create(.{ .disable_timing = true });
                    self.created = i + 1;
                }
            }
            return self;
        }

        /// Destroys all created CUDA events.
        pub fn deinit(self: *Self) void {
            for (0..self.created) |i| {
                self.evs[i].destroy() catch |err| std.log.warn("events fence destroy failed: {t}", .{err});
            }
            self.created = 0;
        }

        /// Records an async GPU fence on `stream` and polls already-completed fences without blocking.
        pub fn recordAndPoll(self: *Self, idx: usize, stream: ?cuda.Stream) cuda.Error!void {
            if (self.observer == null or idx >= self.created) return;
            try self.evs[idx].record(stream);
            if (idx + 1 > self.recorded) self.recorded = idx + 1;
            try self.pollCompleted();
        }

        /// Advances `reported` for every contiguous fence whose `cuEventQuery` is already ready.
        pub fn pollCompleted(self: *Self) cuda.Error!void {
            const obs = self.observer orelse return;
            var advanced = false;
            while (self.reported < self.recorded) {
                if (!(try self.evs[self.reported].query())) break;
                self.reported += 1;
                advanced = true;
            }
            if (advanced) {
                obs.emitStageProgress(.{
                    .stage = self.stage,
                    .part = self.part,
                    .done = @min(self.offset + @as(u32, @intCast(self.reported)), self.total),
                    .total = self.total,
                    .unit = self.unit,
                    .image = self.image,
                    .images = self.images,
                });
            }
        }

        /// Waits for all recorded fences (checking `cancel_flag` every 2 ms), emitting GPU-completed progress.
        pub fn waitAndReport(self: *Self, io: std.Io, stream: ?cuda.Stream) (error{Cancelled} || cuda.Error)!void {
            if (self.observer == null or self.recorded == 0) {
                if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
                try checkCancel(self.cancel_flag);
                return;
            }
            while (self.reported < self.recorded) {
                if (isCancelled(self.cancel_flag)) {
                    if (stream) |s| s.synchronize() catch |err| std.log.warn("events cancel sync failed: {t}", .{err}) else cuda.Context.synchronize() catch |err| std.log.warn("events cancel sync failed: {t}", .{err});
                    return error.Cancelled;
                }
                try self.pollCompleted();
                if (self.reported < self.recorded) {
                    io.sleep(.fromMilliseconds(2), .awake) catch |err| std.log.warn("events poll sleep failed: {t}", .{err});
                }
            }
            if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
        }
    };
}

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
    /// Optional callback invoked on structured part-level stage progress (`#209`).
    onStageProgressFn: ?*const fn (ctx: *anyopaque, prog: StageProgress) void = null,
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

    /// Dispatches a structured stage progress update (`#209`), falling back to `emitStage`
    /// on opening/cached updates for legacy observers that only install `onStageFn`.
    pub inline fn emitStageProgress(self: StepObserver, prog: StageProgress) void {
        if (self.onStageProgressFn) |f| {
            f(self.ctx, prog);
        } else if (prog.done == 0 or prog.cached) {
            self.emitStage(prog.stage);
        }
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

test "ByteWeightsProgress chains multi-upload offsets monotonically in MiB (#209)" {
    const Rec = struct {
        events: [8]StageProgress = undefined,
        len: usize = 0,
        fn onStep(_: *anyopaque, _: StepEvent) void {
            // unused in this test
        }
        fn onProg(raw: *anyopaque, p: StageProgress) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.len < self.events.len) {
                self.events[self.len] = p;
                self.len += 1;
            }
        }
    };
    var rec: Rec = .{};
    const obs: StepObserver = .{
        .ctx = &rec,
        .onStepFn = Rec.onStep,
        .onStageProgressFn = Rec.onProg,
    };

    const proj_bytes: u64 = 490 << 20;
    const dit_bytes: u64 = 8_440 << 20;
    var wp = ByteWeightsProgress.init(obs, proj_bytes + dit_bytes);
    const hk = wp.asHook().?;
    wp.emitStart();
    hk.report(proj_bytes, proj_bytes);
    wp.offset_bytes = proj_bytes;
    hk.report(2_000 << 20, dit_bytes);
    hk.report(dit_bytes, dit_bytes);
    wp.emitDone();

    try std.testing.expectEqual(@as(usize, 5), rec.len);
    for (rec.events[0..rec.len]) |ev| {
        try std.testing.expectEqual(Stage.denoise, ev.stage);
        try std.testing.expectEqual(Part.weights, ev.part);
        try std.testing.expectEqual(Unit.mib, ev.unit);
        try std.testing.expectEqual(@as(u32, 8_930), ev.total);
    }
    try std.testing.expectEqual(@as(u32, 0), rec.events[0].done);
    try std.testing.expectEqual(@as(u32, 490), rec.events[1].done);
    try std.testing.expectEqual(@as(u32, 2_490), rec.events[2].done);
    try std.testing.expectEqual(@as(u32, 8_930), rec.events[3].done);
    try std.testing.expectEqual(@as(u32, 8_930), rec.events[4].done);
}
