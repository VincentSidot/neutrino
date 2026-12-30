//! Server-Sent Events (SSE) streaming progress and cooperative cancellation
//! bridge for `POST /v1/images/generations` and `POST /v1/images/edits` (`#170`).
//!
//! Wire format (`text/event-stream`):
//! - `data: {"type":"stage","stage":"waiting|encode|denoise|decode"}\n\n`
//! - `data: {"type":"step","image":0,"images":4,"step":3,"steps":6,"elapsed_ms":441,"cached":false}\n\n`
//! - `data: {"type":"image","image":0,"seed":...,"b64_json":"...","media_id":"..."}\n\n`
//! - `data: {"type":"done","timings":{"te_ms":...,"dit_ms":...,"vae_ms":...,"total_ms":...}}\n\n`
//! - `data: {"type":"error","message":"..."}\n\n`
//!
//! Any write failure (client disconnect) flips `cancel_flag` so the underlying
//! DiT loop aborts within one step and releases 100% of VRAM via `defer`.

const std = @import("std");
const image_gen = @import("image_gen");
const openai = @import("openai.zig");
const transport = @import("http_transport.zig");
const image_errors = @import("image_errors.zig");
const media_store_mod = @import("media_store.zig");
const cancel_registry = @import("cancel_registry.zig");

const Allocator = std.mem.Allocator;

/// Minimum interval (ms) between intermediate `type: "stage"` progress events within one part (`#209`).
pub const stage_progress_throttle_ms: i64 = 100;

const StageProgressKey = struct {
    stage: image_gen.Stage,
    part: image_gen.Part,
    image: ?u32,

    fn eql(a: StageProgressKey, b: StageProgressKey) bool {
        return a.stage == b.stage and a.part == b.part and a.image == b.image;
    }
};

/// Streaming observer bridging `image_gen.StepObserver` callbacks onto an HTTP SSE writer (`#170`, `#209`).
pub const SseObserver = struct {
    gpa: Allocator,
    io: std.Io,
    sse: transport.SseWriter,
    cancel_flag: *std.atomic.Value(bool),
    media_store: ?*media_store_mod.MediaStore = null,
    preview_mode: image_gen.PreviewMode = .none,
    preview_family: ?image_gen.preview.Family = null,
    dropper: image_gen.preview.FrameDropper = .{},
    last_tick_ms: i64,
    last_stage_prog_ms: i64 = 0,
    last_stage_key: ?StageProgressKey = null,
    last_stage_done: u32 = 0,
    clock_override_ms: ?*const i64 = null,
    images_emitted: u32 = 0,
    write_failed: bool = false,
    oom: bool = false,
    scratch: std.ArrayList(u8) = .empty,

    /// Initializes a streaming observer bound to `sse`, `cancel_flag`, and optional live preview mode.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        sse: transport.SseWriter,
        cancel_flag: *std.atomic.Value(bool),
        preview_mode: image_gen.PreviewMode,
        preview_family: ?image_gen.preview.Family,
    ) SseObserver {
        return .{
            .gpa = gpa,
            .io = io,
            .sse = sse,
            .cancel_flag = cancel_flag,
            .preview_mode = preview_mode,
            .preview_family = preview_family,
            .last_tick_ms = monotonicMs(io),
        };
    }

    /// Releases the reusable scratch buffer.
    pub fn deinit(self: *SseObserver) void {
        self.scratch.deinit(self.gpa);
    }

    /// Returns the `image_gen.StepObserver` vtable view for `GenerateRequest.observer`.
    pub fn asStepObserver(self: *SseObserver) image_gen.StepObserver {
        return .{
            .ctx = self,
            .onStepFn = onStepTrampoline,
            .onStageFn = onStageTrampoline,
            .onStageProgressFn = onStageProgressTrampoline,
            .onImageFn = onImageTrampoline,
        };
    }

    fn onImageTrampoline(raw: *anyopaque, ev: image_gen.events.ImageEvent) void {
        const self: *SseObserver = @ptrCast(@alignCast(raw));
        if (self.write_failed or self.oom) return;
        const ok = writeImageEvent(
            self.gpa,
            self.io,
            &self.scratch,
            self.sse,
            self.media_store,
            ev.image,
            ev.width,
            ev.height,
            .{ .png_bytes = @constCast(ev.png_bytes), .seed = ev.seed },
        ) catch {
            self.oom = true;
            self.cancel_flag.store(true, .release);
            return;
        };
        if (!ok) {
            self.write_failed = true;
            self.cancel_flag.store(true, .release);
            return;
        }
        self.images_emitted += 1;
    }

    fn onStageTrampoline(raw: *anyopaque, stage: image_gen.Stage) void {
        const self: *SseObserver = @ptrCast(@alignCast(raw));
        if (self.write_failed or self.oom) return;
        self.last_tick_ms = self.nowMs();
        self.last_stage_key = null;
        self.scratch.clearRetainingCapacity();
        self.scratch.print(
            self.gpa,
            "data: {{\"type\":\"stage\",\"stage\":\"{s}\"}}\n\n",
            .{stage.asStr()},
        ) catch {
            self.oom = true;
            self.cancel_flag.store(true, .release);
            return;
        };
        self.flushScratch();
    }

    fn nowMs(self: *const SseObserver) i64 {
        if (self.clock_override_ms) |ptr| return ptr.*;
        return monotonicMs(self.io);
    }

    fn onStageProgressTrampoline(raw: *anyopaque, prog: image_gen.StageProgress) void {
        const self: *SseObserver = @ptrCast(@alignCast(raw));
        if (self.write_failed or self.oom) return;
        const now_ms = self.nowMs();
        const key: StageProgressKey = .{ .stage = prog.stage, .part = prog.part, .image = prog.image };
        const same_key = if (self.last_stage_key) |prev| prev.eql(key) else false;
        const done = @min(prog.done, prog.total);
        const is_retry_reset = same_key and done == 0 and self.last_stage_done > 0;
        const is_start = (!same_key) or is_retry_reset;
        const is_final = done == prog.total;

        if (!prog.cached and !is_start) {
            // Within the same part: suppress duplicate terminal or non-monotonic updates, and throttle intermediates to 100 ms.
            if (done <= self.last_stage_done) return;
            if (!is_final and now_ms - self.last_stage_prog_ms < stage_progress_throttle_ms) return;
        }

        self.last_tick_ms = now_ms;
        self.last_stage_prog_ms = now_ms;
        self.last_stage_key = key;
        self.last_stage_done = done;

        self.scratch.clearRetainingCapacity();
        self.scratch.print(
            self.gpa,
            "data: {{\"type\":\"stage\",\"stage\":\"{s}\",\"part\":\"{s}\"",
            .{ prog.stage.asStr(), prog.part.asStr() },
        ) catch {
            self.oom = true;
            self.cancel_flag.store(true, .release);
            return;
        };
        if (prog.image) |img_idx| {
            const imgs = prog.images orelse 1;
            self.scratch.print(self.gpa, ",\"image\":{d},\"images\":{d}", .{ img_idx, imgs }) catch {
                self.oom = true;
                self.cancel_flag.store(true, .release);
                return;
            };
        }
        self.scratch.print(
            self.gpa,
            ",\"done\":{d},\"total\":{d},\"unit\":\"{s}\"",
            .{ done, prog.total, prog.unit.asStr() },
        ) catch {
            self.oom = true;
            self.cancel_flag.store(true, .release);
            return;
        };
        if (prog.cached) {
            self.scratch.appendSlice(self.gpa, ",\"cached\":true") catch {
                self.oom = true;
                self.cancel_flag.store(true, .release);
                return;
            };
        }
        self.scratch.appendSlice(self.gpa, "}\n\n") catch {
            self.oom = true;
            self.cancel_flag.store(true, .release);
            return;
        };
        self.flushScratch();
    }

    fn onStepTrampoline(raw: *anyopaque, ev: image_gen.StepEvent) void {
        const self: *SseObserver = @ptrCast(@alignCast(raw));
        if (self.write_failed or self.oom) return;
        const now_ms = monotonicMs(self.io);
        const elapsed_ms: u64 = if (now_ms > self.last_tick_ms) @intCast(now_ms - self.last_tick_ms) else 0;
        self.last_tick_ms = now_ms;

        var preview_opt: ?image_gen.preview.DecodedPreview = null;
        defer if (preview_opt) |*p| p.deinit(self.gpa);
        const prev_t0 = monotonicMs(self.io);
        if (self.preview_mode.isEnabled()) {
            if (self.preview_family) |fam| {
                if (self.dropper.shouldRender(ev.step, ev.steps)) {
                    preview_opt = image_gen.preview.renderLinearPreviewPng(self.gpa, fam, ev) catch |err| switch (err) {
                        error.OutOfMemory => {
                            self.oom = true;
                            self.cancel_flag.store(true, .release);
                            return;
                        },
                        error.InvalidDimensions => null,
                    };
                }
            }
        }

        self.scratch.clearRetainingCapacity();
        self.scratch.print(
            self.gpa,
            "data: {{\"type\":\"step\",\"image\":{d},\"images\":{d},\"step\":{d},\"steps\":{d},\"elapsed_ms\":{d},\"cached\":{}",
            .{ ev.image, ev.images, ev.step, ev.steps, elapsed_ms, ev.cached },
        ) catch {
            self.oom = true;
            self.cancel_flag.store(true, .release);
            return;
        };
        if (preview_opt) |prev| {
            const b64_len = std.base64.standard.Encoder.calcSize(prev.png_bytes.len);
            const b64 = self.gpa.alloc(u8, b64_len) catch {
                self.oom = true;
                self.cancel_flag.store(true, .release);
                return;
            };
            defer self.gpa.free(b64);
            _ = std.base64.standard.Encoder.encode(b64, prev.png_bytes);
            self.scratch.print(
                self.gpa,
                ",\"preview\":{{\"mime\":\"image/png\",\"w\":{d},\"h\":{d},\"b64\":\"",
                .{ prev.width, prev.height },
            ) catch {
                self.oom = true;
                self.cancel_flag.store(true, .release);
                return;
            };
            self.scratch.appendSlice(self.gpa, b64) catch {
                self.oom = true;
                self.cancel_flag.store(true, .release);
                return;
            };
            self.scratch.appendSlice(self.gpa, "\"}") catch {
                self.oom = true;
                self.cancel_flag.store(true, .release);
                return;
            };
        }
        self.scratch.appendSlice(self.gpa, "}\n\n") catch {
            self.oom = true;
            self.cancel_flag.store(true, .release);
            return;
        };
        self.flushScratch();
        if (preview_opt != null and !self.write_failed) {
            const prev_t1 = monotonicMs(self.io);
            self.dropper.recordCostMs(if (prev_t1 > prev_t0) @intCast(prev_t1 - prev_t0) else 0);
        }
    }

    fn flushScratch(self: *SseObserver) void {
        if (!self.sse.writeAndFlush(self.scratch.items)) {
            self.write_failed = true;
            self.cancel_flag.store(true, .release);
        }
    }
};

/// Applied LoRA id + strength echoed in SSE `done` and JSON responses (`#176`).
pub const AppliedLora = struct {
    id: []const u8,
    strength: f32,
};

/// Executes `backend.generateBatch` and streams `stage`, `step`, `image`, and `done`/`error` SSE events (`#170`, `#171`).
pub fn runStreamingRequest(
    gpa: Allocator,
    io: std.Io,
    backend: image_gen.ImageGenBackend,
    base_req: image_gen.pipeline.GenerateRequest,
    writer: *std.Io.Writer,
    cancel_flag: *std.atomic.Value(bool),
    media_store: ?*media_store_mod.MediaStore,
    preview_mode: image_gen.PreviewMode,
) Allocator.Error!void {
    return runStreamingRequestWithSse(gpa, io, backend, base_req, .{ .raw_writer = writer }, cancel_flag, media_store, preview_mode, &.{});
}

/// Executes `backend.generateBatch` on an HTTP `BodyWriter`, flushing both HTTP layers after every SSE frame (`#176`, `#180`).
pub fn runStreamingRequestWithLoras(
    gpa: Allocator,
    io: std.Io,
    backend: image_gen.ImageGenBackend,
    base_req: image_gen.pipeline.GenerateRequest,
    bw: *std.http.BodyWriter,
    cancel_flag: *std.atomic.Value(bool),
    media_store: ?*media_store_mod.MediaStore,
    preview_mode: image_gen.PreviewMode,
    applied_loras: []const AppliedLora,
) Allocator.Error!void {
    return runStreamingRequestWithSse(gpa, io, backend, base_req, .{ .body_writer = bw }, cancel_flag, media_store, preview_mode, applied_loras);
}

/// Executes `backend.generateBatch` and streams SSE frames via `transport.SseWriter` (`#180`).
pub fn runStreamingRequestWithSse(
    gpa: Allocator,
    io: std.Io,
    backend: image_gen.ImageGenBackend,
    base_req: image_gen.pipeline.GenerateRequest,
    sse: transport.SseWriter,
    cancel_flag: *std.atomic.Value(bool),
    media_store: ?*media_store_mod.MediaStore,
    preview_mode: image_gen.PreviewMode,
    applied_loras: []const AppliedLora,
) Allocator.Error!void {
    const fam = image_gen.preview.Family.fromFamilyName(backend.meta.family);
    var obs = SseObserver.init(gpa, io, sse, cancel_flag, preview_mode, fam);
    obs.media_store = media_store;
    defer obs.deinit();

    var local_shortage: image_gen.vram_plan.VramShortage = .{};
    var req = base_req;
    req.observer = obs.asStepObserver();
    req.cancel_flag = cancel_flag;
    const shortage_ptr = req.vram_shortage orelse &local_shortage;
    req.vram_shortage = shortage_ptr;

    var res = backend.generateBatch(gpa, io, req) catch |err| {
        if (obs.oom) return error.OutOfMemory;
        if (obs.write_failed) return;
        if (err == error.OutOfMemory and shortage_ptr.stage == null and shortage_ptr.need_mib == 0) return error.OutOfMemory;
        try image_errors.writeSseError(gpa, &obs.scratch, sse, err, .{ .vram_shortage = shortage_ptr.* });
        return;
    };
    defer res.deinit(gpa);

    if (obs.oom) return error.OutOfMemory;
    if (obs.write_failed) return;

    // Emit any remaining images not already flushed live via `StepObserver.onImageFn` (`#179`).
    for (res.items, 0..) |it, idx| {
        if (idx < obs.images_emitted) continue;
        if (cancel_flag.load(.acquire)) {
            try writeErrorEvent(gpa, &obs.scratch, sse, "cancelled");
            return;
        }
        const ok = try writeImageEvent(gpa, io, &obs.scratch, sse, media_store, @intCast(idx), res.width, res.height, it);
        if (!ok) {
            cancel_flag.store(true, .release);
            return;
        }
    }

    const total_ms = res.te_ms + res.dit_ms + res.vae_ms;
    const eff_steps: u32 = if (res.steps > 0) res.steps else (req.steps orelse backend.meta.steps.default);
    const eff_guidance: f32 = res.guidance;
    obs.scratch.clearRetainingCapacity();
    try obs.scratch.print(
        gpa,
        "data: {{\"type\":\"done\",\"steps\":{d},\"guidance\":{d:.2},\"timings\":{{\"te_ms\":{d:.1},\"dit_ms\":{d:.1},\"vae_ms\":{d:.1},\"total_ms\":{d:.1}}},\"loras\":[",
        .{ eff_steps, eff_guidance, res.te_ms, res.dit_ms, res.vae_ms, total_ms },
    );
    for (applied_loras, 0..) |al, i| {
        if (i > 0) try obs.scratch.append(gpa, ',');
        try obs.scratch.appendSlice(gpa, "{\"id\":");
        try openai.appendJsonString(gpa, &obs.scratch, al.id);
        try obs.scratch.print(gpa, ",\"strength\":{d:.2}}}", .{al.strength});
    }
    try obs.scratch.appendSlice(gpa, "]}\n\n");
    _ = sse.writeAndFlush(obs.scratch.items);
}

fn writeImageEvent(
    gpa: Allocator,
    io: std.Io,
    scratch: *std.ArrayList(u8),
    sse: transport.SseWriter,
    media_store: ?*media_store_mod.MediaStore,
    image_idx: u32,
    width: u32,
    height: u32,
    item: image_gen.pipeline.BatchItem,
) Allocator.Error!bool {
    const enc_len = std.base64.standard.Encoder.calcSize(item.png_bytes.len);
    const b64 = try gpa.alloc(u8, enc_len);
    defer gpa.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, item.png_bytes);

    var media_id_buf: [64]u8 = undefined;
    var has_media_id = false;
    if (media_store) |ms| {
        if (ms.putGeneratedBytes(io, item.png_bytes, width, height)) |digest| {
            media_id_buf = media_store_mod.formatHex(digest);
            has_media_id = true;
        }
    }

    scratch.clearRetainingCapacity();
    try scratch.print(
        gpa,
        "data: {{\"type\":\"image\",\"image\":{d},\"seed\":{d},\"b64_json\":\"",
        .{ image_idx, item.seed },
    );
    try scratch.appendSlice(gpa, b64);
    try scratch.appendSlice(gpa, "\",\"media_id\":");
    if (has_media_id) {
        try openai.appendJsonString(gpa, scratch, &media_id_buf);
    } else {
        try scratch.appendSlice(gpa, "null");
    }
    try scratch.appendSlice(gpa, "}\n\n");
    return sse.writeAndFlush(scratch.items);
}

fn writeErrorEvent(
    gpa: Allocator,
    scratch: *std.ArrayList(u8),
    sse: transport.SseWriter,
    msg: []const u8,
) Allocator.Error!void {
    scratch.clearRetainingCapacity();
    try scratch.appendSlice(gpa, "data: {\"type\":\"error\",\"code\":\"cancelled\",\"message\":");
    try openai.appendJsonString(gpa, scratch, msg);
    try scratch.appendSlice(gpa, "}\n\n");
    _ = sse.writeAndFlush(scratch.items);
}

fn monotonicMs(io: std.Io) i64 {
    const ts = std.Io.Clock.awake.now(io);
    return @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_ms));
}

// =============================================================================
// Unit tests
// =============================================================================

const MockImagePipeline = struct {
    steps: u32 = 3,
    n_images: u32 = 2,
    cancel_on_stage: ?image_gen.Stage = null,
    cancel_on_step: ?u32 = null,
    cancel_reg: ?*cancel_registry.CancelRegistry = null,
    cancel_req_id: []const u8 = "",
    steps_executed: u32 = 0,
    vram_leases_held: u32 = 0,

    fn asBackend(self: *MockImagePipeline) image_gen.ImageGenBackend {
        return .{
            .ctx = self,
            .model_name = "mock-image-2.1",
            .meta = .{ .family = "Qwen-Image-2.1", .supports_lora = true, .default_steps = 3 },
            .generateFn = generateOne,
            .generateBatchFn = generateBatch,
        };
    }

    fn generateOne(_: *anyopaque, _: Allocator, _: std.Io, _: image_gen.pipeline.GenerateRequest) image_gen.pipeline.Error!image_gen.pipeline.GenerateResult {
        return error.InvalidPrompt;
    }

    fn generateBatch(raw: *anyopaque, gpa: Allocator, io: std.Io, req: image_gen.pipeline.GenerateRequest) image_gen.pipeline.Error!image_gen.pipeline.GenerateBatchResult {
        const self: *MockImagePipeline = @ptrCast(@alignCast(raw));
        const stages = [_]image_gen.Stage{ .waiting, .encode, .denoise, .decode };
        var dummy_lat: [4 * 64]f32 = @splat(0.1);

        for (stages) |st| {
            if (req.observer) |obs| obs.emitStage(st);
            if (self.cancel_on_stage == st) {
                if (self.cancel_reg) |reg| _ = reg.cancelById(io, self.cancel_req_id);
            }
            try image_gen.events.checkCancel(req.cancel_flag);

            if (st == .denoise) {
                self.vram_leases_held += 1;
                defer self.vram_leases_held -= 1;

                const n_img: u32 = if (req.seeds.len > 0) @intCast(req.seeds.len) else self.n_images;
                const total_steps = req.steps orelse self.steps;
                for (0..n_img) |im| {
                    for (0..total_steps) |step_i| {
                        try image_gen.events.checkCancel(req.cancel_flag);
                        self.steps_executed += 1;
                        if (req.observer) |obs| {
                            obs.emitStep(.{
                                .image = @intCast(im),
                                .images = n_img,
                                .step = @intCast(step_i + 1),
                                .steps = total_steps,
                                .sigma_next = 0.5,
                                .x = &dummy_lat,
                                .v = &dummy_lat,
                                .h_lat = 2,
                                .w_lat = 2,
                                .cached = (step_i == 1),
                            });
                        }
                        if (self.cancel_on_step) |cs| {
                            if (self.steps_executed == cs) {
                                if (self.cancel_reg) |reg| _ = reg.cancelById(io, self.cancel_req_id);
                            }
                        }
                        try image_gen.events.checkCancel(req.cancel_flag);
                    }
                }
            }
        }

        const n_img: usize = if (req.seeds.len > 0) req.seeds.len else self.n_images;
        const items = try gpa.alloc(image_gen.pipeline.BatchItem, n_img);
        var done_cnt: usize = 0;
        errdefer {
            for (items[0..done_cnt]) |it| gpa.free(it.png_bytes);
            gpa.free(items);
        }
        const rgba = [_]f32{ 0.0, 0.0, 0.0, 1.0 };
        for (0..n_img) |i| {
            const seed: u64 = if (req.seeds.len > 0) req.seeds[i] else (100 + i);
            items[i] = .{
                .png_bytes = try image_gen.png.encodeFromRgbaF32(gpa, &rgba, 1, 1, .rgb),
                .seed = seed,
            };
            done_cnt = i + 1;
        }
        return .{
            .items = items,
            .width = req.width,
            .height = req.height,
            .te_ms = 12.5,
            .dit_ms = 340.0,
            .vae_ms = 45.0,
        };
    }
};

test "image_sse framing preserves exact event order (stage -> step -> image -> done) (#170)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var mock: MockImagePipeline = .{ .steps = 2, .n_images = 2 };
    var flag = std.atomic.Value(bool).init(false);
    var ms = media_store_mod.MediaStore.init(gpa);
    defer ms.deinit();

    var buf: [16384]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    const seeds = [_]u64{ 42, 43 };
    try runStreamingRequest(gpa, io, mock.asBackend(), .{
        .prompt = "a red cube",
        .width = 64,
        .height = 64,
        .seeds = &seeds,
    }, &w, &flag, &ms, .none);

    const out = buf[0..w.end];
    const p_wait = std.mem.find(u8, out, "\"type\":\"stage\",\"stage\":\"waiting\"").?;
    const p_enc = std.mem.find(u8, out, "\"type\":\"stage\",\"stage\":\"encode\"").?;
    const p_den = std.mem.find(u8, out, "\"type\":\"stage\",\"stage\":\"denoise\"").?;
    const p_s1 = std.mem.find(u8, out, "\"type\":\"step\",\"image\":0,\"images\":2,\"step\":1,\"steps\":2").?;
    const p_s2 = std.mem.find(u8, out, "\"type\":\"step\",\"image\":0,\"images\":2,\"step\":2,\"steps\":2").?;
    const p_cached = std.mem.find(u8, out, "\"cached\":true").?;
    const p_dec = std.mem.find(u8, out, "\"type\":\"stage\",\"stage\":\"decode\"").?;
    const p_img0 = std.mem.find(u8, out, "\"type\":\"image\",\"image\":0,\"seed\":42").?;
    const p_img1 = std.mem.find(u8, out, "\"type\":\"image\",\"image\":1,\"seed\":43").?;
    const p_done = std.mem.find(u8, out, "\"type\":\"done\",").?;
    try std.testing.expect(std.mem.find(u8, out[p_done..], "\"steps\":") != null);
    try std.testing.expect(std.mem.find(u8, out[p_done..], "\"guidance\":") != null);
    try std.testing.expect(std.mem.find(u8, out[p_done..], "\"timings\":") != null);

    try std.testing.expect(p_wait < p_enc and p_enc < p_den and p_den < p_s1 and p_s1 < p_s2 and p_s2 < p_dec and p_dec < p_img0 and p_img0 < p_img1 and p_img1 < p_done);
    try std.testing.expect(p_cached > p_s1);
    try std.testing.expect(std.mem.find(u8, out, "\"media_id\":\"") != null);
    try std.testing.expectEqual(@as(u32, 0), mock.vram_leases_held);
}

test "image_sse targeted cancel via CancelRegistry aborts in every stage and releases VRAM lease (#170)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const stages = [_]image_gen.Stage{ .waiting, .encode, .denoise, .decode };
    for (stages) |st| {
        var reg: cancel_registry.CancelRegistry = .{};
        var flag = std.atomic.Value(bool).init(false);
        const h = reg.register(io, "img-req-cancel", &flag);
        defer reg.unregister(io, h);

        var mock: MockImagePipeline = .{
            .steps = 4,
            .n_images = 2,
            .cancel_on_stage = st,
            .cancel_reg = &reg,
            .cancel_req_id = "img-req-cancel",
        };
        var buf: [8192]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        try runStreamingRequest(gpa, io, mock.asBackend(), .{
            .prompt = "cancel test",
            .width = 64,
            .height = 64,
        }, &w, &flag, null, .none);

        const out = buf[0..w.end];
        try std.testing.expect(std.mem.find(u8, out, "\"type\":\"error\",\"code\":\"cancelled\",\"message\":\"image generation cancelled\"") != null);
        try std.testing.expect(std.mem.find(u8, out, "\"type\":\"done\"") == null);
        try std.testing.expectEqual(@as(u32, 0), mock.vram_leases_held);
    }

    // Mid-denoise cancel stops within 1 step and releases VRAM lease.
    var reg: cancel_registry.CancelRegistry = .{};
    var flag = std.atomic.Value(bool).init(false);
    const h = reg.register(io, "img-mid-step", &flag);
    defer reg.unregister(io, h);

    var mock: MockImagePipeline = .{
        .steps = 6,
        .n_images = 2,
        .cancel_on_step = 2,
        .cancel_reg = &reg,
        .cancel_req_id = "img-mid-step",
    };
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try runStreamingRequest(gpa, io, mock.asBackend(), .{
        .prompt = "mid step cancel",
        .width = 64,
        .height = 64,
    }, &w, &flag, null, .none);
    try std.testing.expectEqual(@as(u32, 2), mock.steps_executed);
    try std.testing.expectEqual(@as(u32, 0), mock.vram_leases_held);
    try std.testing.expect(std.mem.find(u8, buf[0..w.end], "\"type\":\"error\",\"code\":\"cancelled\",\"message\":\"image generation cancelled\"") != null);
}

test "image_sse client disconnect flips cancel_flag and aborts within one step (#170)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var mock: MockImagePipeline = .{ .steps = 6, .n_images = 2 };
    var flag = std.atomic.Value(bool).init(false);

    // Tiny writer buffer overflows on the very first stage/step write -> simulates disconnect.
    var tiny: [32]u8 = undefined;
    var w = std.Io.Writer.fixed(&tiny);
    try runStreamingRequest(gpa, io, mock.asBackend(), .{
        .prompt = "disconnect test",
        .width = 64,
        .height = 64,
    }, &w, &flag, null, .none);
    try std.testing.expect(flag.load(.acquire));
    try std.testing.expect(mock.steps_executed <= 1);
    try std.testing.expectEqual(@as(u32, 0), mock.vram_leases_held);
}

test "image_sse handles OOM cleanly with zero memory leaks (#170)" {
    const io = std.testing.io;
    const runner = struct {
        fn run(alloc: Allocator) !void {
            var mock: MockImagePipeline = .{ .steps = 2, .n_images = 1 };
            var flag = std.atomic.Value(bool).init(false);
            var buf: [16384]u8 = undefined;
            var w = std.Io.Writer.fixed(&buf);
            try runStreamingRequest(alloc, io, mock.asBackend(), .{
                .prompt = "oom test",
                .width = 64,
                .height = 64,
            }, &w, &flag, null, .linear);
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, runner.run, .{});
}

test "image_sse embeds live preview PNG in step events when preview=linear/auto (#171)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var mock: MockImagePipeline = .{ .steps = 2, .n_images = 1 };
    var flag = std.atomic.Value(bool).init(false);

    var buf: [16384]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try runStreamingRequest(gpa, io, mock.asBackend(), .{
        .prompt = "preview test",
        .width = 32,
        .height = 32,
    }, &w, &flag, null, .auto);

    const out = buf[0..w.end];
    try std.testing.expect(std.mem.find(u8, out, "\"preview\":{\"mime\":\"image/png\",\"w\":4,\"h\":4,\"b64\":\"iVBORw0KGgo") != null);
    try std.testing.expect(std.mem.find(u8, out, "\"type\":\"done\"") != null);
}

test "image_sse stage progress enforces 100ms throttle, retry reset, cached text, and decode batch fields (#209)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var flag = std.atomic.Value(bool).init(false);
    var buf: [16384]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);

    var now_ms: i64 = 1000;
    var obs = SseObserver.init(gpa, io, .{ .raw_writer = &w }, &flag, .none, null);
    defer obs.deinit();
    obs.clock_override_ms = &now_ms;
    const step_obs = obs.asStepObserver();

    // 1. encode/vae: opening done=0, duplicate 0 suppressed, 50ms dropped, 100ms emitted, final done=total always emitted even at +10ms.
    step_obs.emitStageProgress(.{ .stage = .encode, .part = .vae, .done = 0, .total = 4, .unit = .tiles });
    step_obs.emitStageProgress(.{ .stage = .encode, .part = .vae, .done = 0, .total = 4, .unit = .tiles }); // dup 0 dropped
    now_ms += 50;
    step_obs.emitStageProgress(.{ .stage = .encode, .part = .vae, .done = 1, .total = 4, .unit = .tiles }); // <100ms dropped
    now_ms += 50;
    step_obs.emitStageProgress(.{ .stage = .encode, .part = .vae, .done = 2, .total = 4, .unit = .tiles }); // ==100ms emitted
    now_ms += 10;
    step_obs.emitStageProgress(.{ .stage = .encode, .part = .vae, .done = 4, .total = 4, .unit = .tiles }); // final always emitted

    // 2. encode/text cache hit: single event with done == total and cached:true.
    step_obs.emitStageProgress(.{ .stage = .encode, .part = .text, .done = 36, .total = 36, .unit = .layers, .cached = true });

    // 3. denoise/weights retry: progress to 2048 -> retry restarts at done:0 -> completes at 7300.
    now_ms += 200;
    step_obs.emitStageProgress(.{ .stage = .denoise, .part = .weights, .done = 0, .total = 7300, .unit = .mib });
    now_ms += 120;
    step_obs.emitStageProgress(.{ .stage = .denoise, .part = .weights, .done = 2048, .total = 7300, .unit = .mib });
    now_ms += 20;
    step_obs.emitStageProgress(.{ .stage = .denoise, .part = .weights, .done = 0, .total = 7300, .unit = .mib }); // retry reset!
    now_ms += 10;
    step_obs.emitStageProgress(.{ .stage = .denoise, .part = .weights, .done = 7300, .total = 7300, .unit = .mib });

    // 4. decode/vae batch of 4: image 0..3 with images:4.
    for (0..4) |im| {
        step_obs.emitStageProgress(.{ .stage = .decode, .part = .vae, .image = @intCast(im), .images = 4, .done = 0, .total = 12, .unit = .tiles });
        now_ms += 100;
        step_obs.emitStageProgress(.{ .stage = .decode, .part = .vae, .image = @intCast(im), .images = 4, .done = 3, .total = 12, .unit = .tiles });
        now_ms += 5;
        step_obs.emitStageProgress(.{ .stage = .decode, .part = .vae, .image = @intCast(im), .images = 4, .done = 12, .total = 12, .unit = .tiles });
    }

    const out = buf[0..w.end];
    // Verify exact wire format & throttling rules:
    try std.testing.expect(std.mem.find(u8, out, "data: {\"type\":\"stage\",\"stage\":\"encode\",\"part\":\"vae\",\"done\":0,\"total\":4,\"unit\":\"tiles\"}\n\n") != null);
    try std.testing.expect(std.mem.find(u8, out, "\"part\":\"vae\",\"done\":1,\"total\":4") == null); // throttled!
    try std.testing.expect(std.mem.find(u8, out, "data: {\"type\":\"stage\",\"stage\":\"encode\",\"part\":\"vae\",\"done\":2,\"total\":4,\"unit\":\"tiles\"}\n\n") != null);
    try std.testing.expect(std.mem.find(u8, out, "data: {\"type\":\"stage\",\"stage\":\"encode\",\"part\":\"vae\",\"done\":4,\"total\":4,\"unit\":\"tiles\"}\n\n") != null);
    try std.testing.expect(std.mem.find(u8, out, "data: {\"type\":\"stage\",\"stage\":\"encode\",\"part\":\"text\",\"done\":36,\"total\":36,\"unit\":\"layers\",\"cached\":true}\n\n") != null);
    try std.testing.expect(std.mem.find(u8, out, "data: {\"type\":\"stage\",\"stage\":\"denoise\",\"part\":\"weights\",\"done\":2048,\"total\":7300,\"unit\":\"MiB\"}\n\n") != null);
    // Retry emitted a second done:0 after done:2048:
    const p_2048 = std.mem.find(u8, out, "\"done\":2048,\"total\":7300").?;
    const p_reset = std.mem.findPos(u8, out, p_2048, "\"done\":0,\"total\":7300");
    try std.testing.expect(p_reset != null);
    try std.testing.expect(std.mem.findPos(u8, out, p_reset.?, "\"done\":7300,\"total\":7300") != null);
    // Batch of 4 decode events:
    try std.testing.expect(std.mem.find(u8, out, "data: {\"type\":\"stage\",\"stage\":\"decode\",\"part\":\"vae\",\"image\":0,\"images\":4,\"done\":3,\"total\":12,\"unit\":\"tiles\"}\n\n") != null);
    try std.testing.expect(std.mem.find(u8, out, "data: {\"type\":\"stage\",\"stage\":\"decode\",\"part\":\"vae\",\"image\":3,\"images\":4,\"done\":12,\"total\":12,\"unit\":\"tiles\"}\n\n") != null);
}
