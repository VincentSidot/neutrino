//! Per-stage VRAM pre-flight planning, decode retry without losing latents,
//! and live `max_pixels_now` calculation for image generation pipelines (`#178`).

const std = @import("std");
const log = std.log.scoped(.image_gen);
const cuda = @import("cuda");
const events = @import("events.zig");
const schedule = @import("schedule.zig");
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

/// Structured diagnostics populated on `VramTooSmall`, `VramLimitExceeded`, or stage `OutOfMemory` (`#178`, `#182`, `#183`).
pub const VramShortage = struct {
    need_mib: u64 = 0,
    available_mib: u64 = 0,
    max_pixels_now: u64 = 0,
    max_pixels_now_edit: u64 = 0,
    stage: ?events.Stage = null,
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

/// Verifies that every stage in `budget` can fit inside `avail_bytes` BEFORE denoising starts (`#178`, `#182`, `#183`).
/// Populates `shortage_out` with exact MiB, stage, `max_pixels_now`, and `max_pixels_now_edit` on refusal.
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
            };
        }
        return error.VramTooSmall;
    }
}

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
