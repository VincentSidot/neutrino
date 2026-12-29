//! OpenAI-compatible `/v1/images/*` HTTP handlers (`#83` Lot 5).
//!
//! Kept in a dedicated module (matching `audio_http.zig`) so `src/serve/http.zig`
//! stays lean (+4 lines of dispatch).
//!
//! Supported routes:
//! - `POST /v1/images/generations`: OpenAI JSON `{prompt, size, steps, shift, seed, seeds, n, denoise, rgba, response_format}`
//!   returning `{"created": ..., "model": ..., "data": [{"b64_json": "...", "seed": ...}], "timings": ...}`
//!   (or raw `image/png` when `response_format == "png"` and `n == 1`).
//! - `POST /v1/images/edits`: JSON `{prompt, images: ["data:image/png;base64,..."], size, steps, shift, seed, seeds, n, denoise, rgba, response_format}`
//!   for multi-reference image editing and low-denoise `img2img` refinement via `image_gen.ImageGenBackend`.

const std = @import("std");
const image_gen = @import("image_gen");
const vision = @import("vision");
const openai = @import("openai.zig");
const transport = @import("http_transport.zig");
const media_store_mod = @import("media_store.zig");
const cancel_registry = @import("cancel_registry.zig");
const image_sse = @import("image_sse.zig");
const image_errors = @import("image_errors.zig");
const lora_catalog = @import("lora_catalog.zig");
const Allocator = std.mem.Allocator;

const readBodyLimited = transport.readBodyLimited;
const respondJsonError = transport.respondJsonError;
const json_headers = transport.json_headers;

/// Maximum accepted JSON body size (64 MiB — allows multiple base64 reference PNGs for `/v1/images/edits`).
pub const max_image_body_bytes: usize = 64 << 20;

/// Maximum number of concurrent ephemeral image generation backends (`#111`).
pub const max_image_backends: usize = 4;

/// Maximum number of seeds accepted in one multi-seed macro-batch request (`#112`).
pub const max_batch_seeds: usize = image_gen.pipeline.max_batch_seeds;

/// Runtime image generation service handle passed into `dispatch`.
pub const ImageContext = struct {
    /// Primary/default ephemeral image generation backend (`null` if `--image-dit` was not passed).
    backend: ?image_gen.ImageGenBackend = null,
    /// Optional additional backends selectable via `"model"` (e.g. Qwen-Image-2.1 + Ideogram 4.6, `#111`).
    extra_backends: [max_image_backends - 1]?image_gen.ImageGenBackend = .{ null, null, null },
    /// Optional directory containing runtime DiT LoRA `.safetensors` files (`image_loras_dir`).
    loras_dir: ?[]const u8 = null,

    /// Collects all registered backends into `buf` (primary first) and returns the populated slice.
    pub fn listBackends(self: ImageContext, buf: *[max_image_backends]image_gen.ImageGenBackend) []const image_gen.ImageGenBackend {
        var n: usize = 0;
        if (self.backend) |b| {
            buf[n] = b;
            n += 1;
        }
        for (self.extra_backends) |maybe_b| {
            if (maybe_b) |b| {
                buf[n] = b;
                n += 1;
            }
        }
        return buf[0..n];
    }

    /// True if at least one image generation backend is registered.
    pub fn hasAny(self: ImageContext) bool {
        var buf: [max_image_backends]image_gen.ImageGenBackend = undefined;
        return self.listBackends(&buf).len > 0;
    }

    /// Resolves `requested_model` (`null` / `""` / `"auto"` -> primary backend; otherwise exact or
    /// case-insensitive prefix/family match across registered backends).
    pub fn resolve(self: ImageContext, requested_model: ?[]const u8) ?image_gen.ImageGenBackend {
        var buf: [max_image_backends]image_gen.ImageGenBackend = undefined;
        const all = self.listBackends(&buf);
        if (all.len == 0) return null;
        const req_m = requested_model orelse return all[0];
        const trimmed = std.mem.trim(u8, req_m, " \t\r\n");
        if (trimmed.len == 0 or std.ascii.eqlIgnoreCase(trimmed, "auto")) return all[0];
        // Exact model id match first (so "qwen-image-2.1" selects Base over Turbo's family name, `#187`).
        for (all) |b| {
            if (std.ascii.eqlIgnoreCase(b.model_name, trimmed)) return b;
        }
        // Exact family match second.
        for (all) |b| {
            if (std.ascii.eqlIgnoreCase(b.meta.family, trimmed)) return b;
        }
        // Prefix / shorthand alias match (e.g. "ideogram", "qwen").
        for (all) |b| {
            if (startsWithIgnoreCase(b.model_name, trimmed) or startsWithIgnoreCase(b.meta.family, trimmed)) {
                return b;
            }
        }
        return null;
    }
};

fn startsWithIgnoreCase(haystack: []const u8, prefix: []const u8) bool {
    if (prefix.len == 0 or prefix.len > haystack.len) return false;
    return std.ascii.eqlIgnoreCase(haystack[0..prefix.len], prefix);
}

const png_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "image/png" },
};

const ResponseFormat = enum { b64_json, png };

const RequestedLora = struct {
    id: []const u8,
    strength: f32 = 1.0,
};

const ParsedImageRequest = struct {
    model: ?[]const u8 = null,
    prompt: []const u8,
    width: u32 = 1024,
    height: u32 = 1024,
    has_explicit_size: bool = false,
    aspect: ?[]const u8 = null,
    tier: ?[]const u8 = null,
    steps: ?u32 = null,
    guidance: ?f32 = null,
    negative_prompt: []const u8 = "",
    shift: ?f32 = null,
    sigmas_buf: [image_gen.schedule.max_custom_sigmas]f32 = @splat(0),
    sigmas_len: usize = 0,
    seed: ?u64 = null,
    denoise: f32 = 1.0,
    n: u32 = 1,
    seeds_buf: [max_batch_seeds]u64 = @splat(0),
    seeds_len: usize = 0,
    rgba: bool = false,
    ref_resolution: u32 = 0,
    lora_name: ?[]const u8 = null,
    lora_strength: f32 = 1.0,
    loras_buf: [image_gen.lora.max_loras]RequestedLora = undefined,
    loras_len: usize = 0,
    region: ?image_gen.Region = null,
    stream: bool = false,
    preview: image_gen.PreviewMode = .none,
    response_format: ResponseFormat = .b64_json,
    taylorseer: image_gen.taylorseer.Config = .disabled,
    dicache: image_gen.dicache.Config = .disabled,

    fn seedsSlice(self: *const ParsedImageRequest) []const u64 {
        return self.seeds_buf[0..self.seeds_len];
    }

    fn sigmasSlice(self: *const ParsedImageRequest) ?[]const f32 {
        return if (self.sigmas_len > 0) self.sigmas_buf[0..self.sigmas_len] else null;
    }

    fn lorasSlice(self: *const ParsedImageRequest) []const RequestedLora {
        return self.loras_buf[0..self.loras_len];
    }

    fn batchCount(self: *const ParsedImageRequest) usize {
        return if (self.seeds_len > 0) self.seeds_len else @as(usize, self.n);
    }
};

/// Dispatches `/v1/images/*` requests cleanly without bloating `src/serve/http.zig`.
pub fn dispatch(
    gpa: Allocator,
    io: std.Io,
    ctx: ImageContext,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    stream_fd: std.posix.fd_t,
    req_id: u64,
    cancel_reg: ?*cancel_registry.CancelRegistry,
    media_store: ?*media_store_mod.MediaStore,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    return dispatchWithOptions(gpa, io, ctx, req, method, path, "", stream_fd, req_id, cancel_reg, media_store, null, null);
}

/// Dispatches `/v1/images/*` requests with optional query string, shared draw lock, and warm `LoraCatalog` (`#176`, `#177`).
pub fn dispatchWithOptions(
    gpa: Allocator,
    io: std.Io,
    ctx: ImageContext,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    query: []const u8,
    stream_fd: std.posix.fd_t,
    req_id: u64,
    cancel_reg: ?*cancel_registry.CancelRegistry,
    media_store: ?*media_store_mod.MediaStore,
    draw_mu: ?*std.Io.Mutex,
    catalog: ?*lora_catalog.LoraCatalog,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (method == .GET and (std.mem.eql(u8, path, "/v1/images/loras") or std.mem.startsWith(u8, path, "/v1/images/loras/"))) {
        var bbuf: [max_image_backends]image_gen.ImageGenBackend = undefined;
        const backends = ctx.listBackends(&bbuf);
        try lora_catalog.handleGetRoute(gpa, io, catalog, ctx.loras_dir, backends, req, path, query);
        return;
    }
    if (method == .POST and std.mem.eql(u8, path, "/v1/images/generations")) {
        try handleImageRequest(gpa, io, ctx, req, false, stream_fd, req_id, cancel_reg, media_store, draw_mu, catalog);
        return;
    }
    if (method == .POST and std.mem.eql(u8, path, "/v1/images/edits")) {
        try handleImageRequest(gpa, io, ctx, req, true, stream_fd, req_id, cancel_reg, media_store, draw_mu, catalog);
        return;
    }
    try respondJsonError(gpa, req, .not_found, "unknown image endpoint");
}

fn acquireDrawLockCancelable(
    io: std.Io,
    mu: *std.Io.Mutex,
    cancel_flag: *std.atomic.Value(bool),
    sse_opt: ?transport.SseWriter,
) bool {
    if (cancel_flag.load(.acquire)) return false;
    if (mu.tryLock()) return true;

    // Another drawing holds `draw_mu`: announce `queued` immediately on SSE streams and ping every 10 s (#180).
    if (sse_opt) |sse| {
        if (!sse.writeAndFlush("data: {\"type\":\"stage\",\"stage\":\"queued\"}\n\n")) {
            cancel_flag.store(true, .release);
            return false;
        }
    }
    var last_ping_ns = std.Io.Clock.awake.now(io).nanoseconds;
    const ping_interval_ns: i96 = 10 * std.time.ns_per_s;
    while (true) {
        if (cancel_flag.load(.acquire)) return false;
        if (mu.tryLock()) return true;
        if (sse_opt) |sse| {
            const now_ns = std.Io.Clock.awake.now(io).nanoseconds;
            if (now_ns - last_ping_ns >= ping_interval_ns) {
                last_ping_ns = now_ns;
                if (!sse.sendPing()) {
                    cancel_flag.store(true, .release);
                    return false;
                }
            }
        }
        io.sleep(.fromMilliseconds(25), .awake) catch return false;
    }
}

fn handleImageRequest(
    gpa: Allocator,
    io: std.Io,
    ctx: ImageContext,
    req: *std.http.Server.Request,
    is_edit: bool,
    stream_fd: std.posix.fd_t,
    req_id: u64,
    cancel_reg: ?*cancel_registry.CancelRegistry,
    media_store: ?*media_store_mod.MediaStore,
    draw_mu: ?*std.Io.Mutex,
    catalog: ?*lora_catalog.LoraCatalog,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (!ctx.hasAny()) {
        try respondJsonError(gpa, req, .not_implemented, "no image generation model loaded (start neutrino-serve with --image-dit/--image-te/--image-vae/--image-tokenizer)");
        return;
    }

    // Copy `x-request-id` BEFORE `readBodyLimited`: bodies > 16 KiB overwrite `req`'s header
    // receive buffer in place (`#175`). IDs longer than 128 bytes are ignored.
    var client_req_id_buf: [128]u8 = undefined;
    const hdr_client_req_id = transport.copyRequestHeaderExact(req, "x-request-id", &client_req_id_buf);

    const body = (try readBodyLimited(gpa, req, max_image_body_bytes)) orelse {
        try respondJsonError(gpa, req, .payload_too_large, "image request body exceeds 64 MiB limit");
        return;
    };
    defer gpa.free(body);

    var parsed = std.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch {
        try respondJsonError(gpa, req, .bad_request, "invalid JSON body");
        return;
    };
    defer parsed.deinit();

    var params = parseImageRequest(parsed.value) catch |err| {
        switch (err) {
            error.ConflictingSizeParams => try media_store_mod.respondCodedError(req, .bad_request, "invalid_size_params", "specify either aspect/tier or width/height/size, not both"),
            error.InvalidSigmas => try media_store_mod.respondCodedError(req, .bad_request, "invalid_sigmas", "sigmas must be 2..100 strictly decreasing values in [0.0, 1.0]"),
            error.ConflictingLoraParams => try media_store_mod.respondCodedError(req, .bad_request, "invalid_lora_params", "specify either `loras` or `lora`/`lora_strength`, not both"),
            error.TooManyLoras => try media_store_mod.respondCodedError(req, .bad_request, "too_many_loras", "at most 4 LoRAs are supported per request"),
            error.InvalidRequest => try respondJsonError(gpa, req, .bad_request, "invalid image request fields"),
        }
        return;
    };

    const backend = ctx.resolve(params.model) orelse {
        try respondJsonError(gpa, req, .bad_request, "unknown image model (inspect GET /v1/capabilities for loaded models)");
        return;
    };

    // Resolve `aspect`/`tier` against the selected model's official presets, then enforce per-model limits (`#177`).
    if (params.aspect) |asp| {
        const tier_str = params.tier orelse "full";
        const preset = backend.meta.sizes.findPreset(asp, tier_str) orelse {
            try media_store_mod.respondCodedError(req, .bad_request, "unknown_aspect", "unknown aspect/tier for selected model (inspect capabilities.image.models[].sizes.presets)");
            return;
        };
        params.width = preset.w;
        params.height = preset.h;
    } else if (params.tier != null) {
        try media_store_mod.respondCodedError(req, .bad_request, "invalid_size_params", "`tier` requires `aspect`");
        return;
    }
    image_gen.schedule.validateSize(backend.meta.sizes, params.width, params.height) catch |serr| {
        var msg_buf: [128]u8 = undefined;
        const msg = image_gen.schedule.formatSizeErrorMessage(&msg_buf, backend.meta.sizes, serr);
        try media_store_mod.respondCodedError(req, .bad_request, image_gen.schedule.sizeErrorCode(serr), msg);
        return;
    };
    if (params.steps) |st| {
        if (!backend.meta.steps.contains(st)) {
            var mbuf: [160]u8 = undefined;
            const msg = if (backend.meta.steps.min == backend.meta.steps.max)
                std.mem.print(&mbuf, "steps is fixed at {d} for {s} (got {d})", .{ backend.meta.steps.min, backend.model_name, st }) catch "steps out of range"
            else
                std.mem.print(&mbuf, "steps must be between {d} and {d} for {s} (got {d})", .{ backend.meta.steps.min, backend.meta.steps.max, backend.model_name, st }) catch "steps out of range";
            try media_store_mod.respondCodedError(req, .bad_request, "invalid_steps", msg);
            return;
        }
    }
    if (params.guidance) |g| {
        if (!backend.meta.guidance.contains(g)) {
            var mbuf: [192]u8 = undefined;
            const msg = if (backend.meta.guidance.min == backend.meta.guidance.max)
                std.mem.print(&mbuf, "guidance is fixed at {d:.1} for {s} (got {d:.2}); this model does not support guidance", .{ backend.meta.guidance.min, backend.model_name, g }) catch "guidance not supported"
            else
                std.mem.print(&mbuf, "guidance must be between {d:.1} and {d:.1} for {s} (got {d:.2})", .{ backend.meta.guidance.min, backend.meta.guidance.max, backend.model_name, g }) catch "guidance out of range";
            try media_store_mod.respondCodedError(req, .bad_request, "invalid_guidance", msg);
            return;
        }
    }

    // Resolve & validate all requested LoRAs BEFORE waiting for the GPU or taking a VRAM lease (`#176`).
    var resolved_lora_paths: [image_gen.lora.max_loras]?[]u8 = @splat(null);
    defer for (resolved_lora_paths) |maybe_p| {
        if (maybe_p) |p| gpa.free(p);
    };
    var lora_specs: [image_gen.lora.max_loras]image_gen.lora.Spec = undefined;
    var applied_loras: [image_gen.lora.max_loras]image_sse.AppliedLora = undefined;
    const req_loras = params.lorasSlice();
    if (req_loras.len > 0) {
        if (!backend.meta.supports_lora) {
            try media_store_mod.respondCodedError(req, .bad_request, "lora_unsupported", "selected image model does not support runtime LoRA");
            return;
        }
        const ldir = ctx.loras_dir orelse {
            var mbuf: [192]u8 = undefined;
            const msg = std.mem.print(&mbuf, "LoRA '{s}' not found (image_loras_dir not configured)", .{req_loras[0].id}) catch "LoRA not found";
            try media_store_mod.respondCodedError(req, .not_found, "lora_not_found", msg);
            return;
        };
        var local_cat: lora_catalog.LoraCatalog = .{};
        defer local_cat.deinit(gpa);
        const cat = catalog orelse &local_cat;

        for (req_loras, 0..) |rl, idx| {
            const abs_p = resolveLoraPath(gpa, io, ldir, rl.id) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidLoraName => {
                    try media_store_mod.respondCodedError(req, .bad_request, "invalid_lora_name", "invalid LoRA name (relative name only, no '..' or absolute paths)");
                    return;
                },
                error.AmbiguousLoraName => {
                    try media_store_mod.respondCodedError(req, .bad_request, "ambiguous_lora_name", "ambiguous LoRA name prefix (specify exact id from GET /v1/images/loras)");
                    return;
                },
                error.LoraNotFound => {
                    var mbuf: [192]u8 = undefined;
                    const msg = std.mem.print(&mbuf, "LoRA '{s}' not found", .{rl.id}) catch "LoRA not found";
                    try media_store_mod.respondCodedError(req, .not_found, "lora_not_found", msg);
                    return;
                },
            };
            resolved_lora_paths[idx] = abs_p;
            var rbuf: [160]u8 = undefined;
            const chk = try cat.inspectByPath(gpa, io, rl.id, abs_p, &rbuf);
            if (!chk.isCompatible(backend.meta.family)) {
                const reason = if (chk.reason_len > 0) rbuf[0..chk.reason_len] else "made for another model";
                try media_store_mod.respondCodedError(req, .bad_request, "lora_wrong_model", reason);
                return;
            }
            lora_specs[idx] = .{ .path = abs_p, .strength = rl.strength };
            applied_loras[idx] = .{ .id = rl.id, .strength = rl.strength };
        }
    }

    // Decode optional base64 reference images for `/v1/images/edits` (or `"images"` array on either route).
    var ref_owned: std.ArrayList([]u8) = .empty;
    defer {
        for (ref_owned.items) |buf| gpa.free(buf);
        ref_owned.deinit(gpa);
    }
    var ref_slices: std.ArrayList([]const u8) = .empty;
    defer ref_slices.deinit(gpa);

    if (parsed.value == .object) {
        if (parsed.value.object.get("images")) |imgs_val| {
            if (imgs_val != .array) {
                try respondJsonError(gpa, req, .bad_request, "`images` must be an array of base64 strings or data URIs");
                return;
            }
            for (imgs_val.array.items) |item| {
                if (item != .string) {
                    try respondJsonError(gpa, req, .bad_request, "each element of `images` must be a string");
                    return;
                }
                const decoded = media_store_mod.resolveImageRawBytes(media_store, io, gpa, item.string) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.MediaNotFound => {
                        try media_store_mod.respondCodedError(req, .bad_request, "media_not_found", "media handle not found (re-upload via POST /v1/media)");
                        return;
                    },
                    error.InvalidMediaUri => {
                        try media_store_mod.respondCodedError(req, .bad_request, "invalid_media_uri", "invalid neutrino://media/<sha256> URI (expected 64 hex chars)");
                        return;
                    },
                    else => {
                        try respondJsonError(gpa, req, .bad_request, "invalid base64 image in `images`");
                        return;
                    },
                };
                try ref_owned.append(gpa, decoded);
                try ref_slices.append(gpa, decoded);
            }
        } else if (parsed.value.object.get("image")) |img_val| {
            if (img_val == .string) {
                const decoded = media_store_mod.resolveImageRawBytes(media_store, io, gpa, img_val.string) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.MediaNotFound => {
                        try media_store_mod.respondCodedError(req, .bad_request, "media_not_found", "media handle not found (re-upload via POST /v1/media)");
                        return;
                    },
                    error.InvalidMediaUri => {
                        try media_store_mod.respondCodedError(req, .bad_request, "invalid_media_uri", "invalid neutrino://media/<sha256> URI (expected 64 hex chars)");
                        return;
                    },
                    else => {
                        try respondJsonError(gpa, req, .bad_request, "invalid base64 image in `image`");
                        return;
                    },
                };
                try ref_owned.append(gpa, decoded);
                try ref_slices.append(gpa, decoded);
            }
        }
    }
    if (is_edit and ref_slices.items.len == 0) {
        try respondJsonError(gpa, req, .bad_request, "/v1/images/edits requires at least one base64 image in `images` or `image`");
        return;
    }
    if (params.region != null and ref_slices.items.len == 0) {
        try respondPreLockImageError(gpa, req, params.stream, error.InvalidRegion, .{});
        return;
    }

    // Early request & image-header validation BEFORE acquiring `draw_mu` or emitting any SSE `stage` event (`#181`).
    if (params.region) |reg| {
        reg.validate() catch {
            try respondPreLockImageError(gpa, req, params.stream, error.InvalidRegion, .{});
            return;
        };
    }
    var src0_dims: ?vision.image.ImageDimensions = null;
    for (ref_slices.items, 0..) |img_bytes, ri| {
        const dims = vision.image.peekDimensions(img_bytes) catch |err| {
            try respondPreLockImageError(gpa, req, params.stream, err, .{});
            return;
        };
        if (ri == 0) src0_dims = dims;
    }
    if (params.region != null) {
        if (src0_dims) |d| {
            if (d.width != params.width or d.height != params.height) {
                try respondPreLockImageError(gpa, req, params.stream, error.RegionSizeMismatch, .{
                    .expected_w = d.width,
                    .expected_h = d.height,
                    .got_w = params.width,
                    .got_h = params.height,
                });
                return;
            }
        }
    }
    image_gen.schedule.validateSize(backend.meta.sizes, params.width, params.height) catch {
        try respondPreLockImageError(gpa, req, params.stream, error.InvalidDimensions, .{});
        return;
    };

    var derived_seeds: [max_batch_seeds]u64 = undefined;
    const req_seeds: []const u64 = if (params.seeds_len > 0)
        params.seedsSlice()
    else if (params.n > 1) blk: {
        const base_seed: u64 = params.seed orelse @as(u64, @truncate(@as(u96, @bitCast(std.Io.Timestamp.now(io, .awake).nanoseconds))));
        for (0..params.n) |i| {
            derived_seeds[i] = base_seed +% @as(u64, @intCast(i));
        }
        break :blk derived_seeds[0..params.n];
    } else &.{};

    var local_cancel_flag = std.atomic.Value(bool).init(false);
    var fallback_id_buf: [32]u8 = undefined;
    const eff_req_id = hdr_client_req_id orelse (std.mem.print(&fallback_id_buf, "req-{d}", .{req_id}) catch "");
    const cancel_handle = if (cancel_reg) |reg| reg.register(io, eff_req_id, &local_cancel_flag) else null;
    defer if (cancel_reg) |reg| reg.unregister(io, cancel_handle);
    var disconnect_watcher = transport.PeerDisconnectWatcher.start(stream_fd, &local_cancel_flag);
    defer disconnect_watcher.stop();

    var vram_shortage: image_gen.vram_plan.VramShortage = .{};
    const gen_req: image_gen.pipeline.GenerateRequest = .{
        .prompt = params.prompt,
        .width = params.width,
        .height = params.height,
        .steps = params.steps,
        .guidance = params.guidance,
        .negative_prompt = params.negative_prompt,
        .shift = params.shift,
        .sigmas = params.sigmasSlice(),
        .seed = params.seed,
        .seeds = req_seeds,
        .denoise = params.denoise,
        .rgba = params.rgba,
        .ref_images = ref_slices.items,
        .ref_resolution = params.ref_resolution,
        .loras = lora_specs[0..req_loras.len],
        .taylorseer = params.taylorseer,
        .dicache = params.dicache,
        .cancel_flag = if (cancel_reg != null or stream_fd >= 0) &local_cancel_flag else null,
        .region = params.region,
        .vram_shortage = &vram_shortage,
    };

    if (params.stream) {
        // Send HTTP 200 SSE headers BEFORE waiting on `draw_mu` so queued clients immediately
        // receive `stage: "queued"` + periodic `: ping` keep-alives and free their slot on disconnect (#180).
        var stream_buf: [4096]u8 = undefined;
        var bw = try req.respondStreaming(&stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &transport.sse_headers,
            },
        });
        const sse: transport.SseWriter = .{ .body_writer = &bw };
        if (draw_mu) |mu| {
            if (!acquireDrawLockCancelable(io, mu, &local_cancel_flag, sse)) {
                bw.end() catch return;
                return;
            }
        }
        defer if (draw_mu) |mu| mu.unlock(io);
        try image_sse.runStreamingRequestWithLoras(gpa, io, backend, gen_req, &bw, &local_cancel_flag, media_store, params.preview, applied_loras[0..req_loras.len]);
        bw.end() catch return;
        return;
    }

    // Serialize across image backends so a concurrent request on a sibling image model waits its turn (#177).
    if (draw_mu) |mu| {
        if (!acquireDrawLockCancelable(io, mu, &local_cancel_flag, null)) {
            try respondJsonError(gpa, req, .request_timeout, "image generation cancelled");
            return;
        }
    }
    defer if (draw_mu) |mu| mu.unlock(io);
    if (local_cancel_flag.load(.acquire)) {
        try respondJsonError(gpa, req, .request_timeout, "image generation cancelled");
        return;
    }

    var res = backend.generateBatch(gpa, io, gen_req) catch |err| {
        if (err == error.OutOfMemory and vram_shortage.stage == null and vram_shortage.need_mib == 0) return error.OutOfMemory;
        try image_errors.respondHttpError(gpa, req, err, .{
            .vram_shortage = vram_shortage,
            .expected_w = if (src0_dims) |d| d.width else 0,
            .expected_h = if (src0_dims) |d| d.height else 0,
            .got_w = params.width,
            .got_h = params.height,
        });
        return;
    };
    defer res.deinit(gpa);

    switch (params.response_format) {
        .png => {
            try req.respond(res.items[0].png_bytes, .{ .status = .ok, .extra_headers = &png_headers });
        },
        .b64_json => {
            var total_b64: usize = 0;
            for (res.items) |it| {
                total_b64 += std.base64.standard.Encoder.calcSize(it.png_bytes.len) + 48;
            }
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpa);
            try out.ensureTotalCapacity(gpa, total_b64 + 256);
            try out.print(gpa, "{{\"created\":{d},\"model\":", .{@divTrunc(std.Io.Timestamp.now(io, .real).toNanoseconds(), std.time.ns_per_s)});
            try openai.appendJsonString(gpa, &out, backend.model_name);
            try out.appendSlice(gpa, ",\"data\":[");
            for (res.items, 0..) |it, idx| {
                if (idx > 0) try out.append(gpa, ',');
                const enc_len = std.base64.standard.Encoder.calcSize(it.png_bytes.len);
                const b64 = try gpa.alloc(u8, enc_len);
                defer gpa.free(b64);
                _ = std.base64.standard.Encoder.encode(b64, it.png_bytes);
                try out.appendSlice(gpa, "{\"b64_json\":\"");
                try out.appendSlice(gpa, b64);
                try out.print(gpa, "\",\"seed\":{d}", .{it.seed});
                if (media_store) |ms| {
                    if (ms.putGeneratedBytes(io, it.png_bytes, res.width, res.height)) |digest| {
                        const hex = media_store_mod.formatHex(digest);
                        const uri = media_store_mod.formatMediaUri(digest);
                        try out.print(gpa, ",\"media_id\":\"{s}\",\"media_url\":\"{s}\"", .{ &hex, &uri });
                    }
                }
                try out.append(gpa, '}');
            }
            const eff_steps: u32 = if (res.steps > 0) res.steps else (params.steps orelse backend.meta.steps.default);
            try out.print(
                gpa,
                "],\"width\":{d},\"height\":{d},\"seed\":{d},\"steps\":{d},\"guidance\":{d:.2},\"loras\":[",
                .{ res.width, res.height, res.items[0].seed, eff_steps, res.guidance },
            );
            for (applied_loras[0..req_loras.len], 0..) |al, i| {
                if (i > 0) try out.append(gpa, ',');
                try out.appendSlice(gpa, "{\"id\":");
                try openai.appendJsonString(gpa, &out, al.id);
                try out.print(gpa, ",\"strength\":{d:.2}}}", .{al.strength});
            }
            try out.print(
                gpa,
                "],\"timings\":{{\"te_ms\":{d:.1},\"dit_ms\":{d:.1},\"vae_ms\":{d:.1},\"total_ms\":{d:.1}}}}}\n",
                .{ res.te_ms, res.dit_ms, res.vae_ms, res.te_ms + res.dit_ms + res.vae_ms },
            );
            try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
        },
    }
}

fn respondPreLockImageError(
    gpa: Allocator,
    req: *std.http.Server.Request,
    stream: bool,
    err: image_gen.pipeline.Error,
    details: image_errors.ErrorDetails,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    if (stream) {
        var stream_buf: [1024]u8 = undefined;
        var bw = try req.respondStreaming(&stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &transport.sse_headers,
            },
        });
        var scratch: std.ArrayList(u8) = .empty;
        defer scratch.deinit(gpa);
        try image_errors.writeSseError(gpa, &scratch, .{ .body_writer = &bw }, err, details);
        bw.end() catch return;
        return;
    }
    try image_errors.respondHttpError(gpa, req, err, details);
}

const ParseImageError = error{
    InvalidRequest,
    ConflictingSizeParams,
    InvalidSigmas,
    ConflictingLoraParams,
    TooManyLoras,
};

fn parseImageRequest(val: std.json.Value) ParseImageError!ParsedImageRequest {
    const obj = switch (val) {
        .object => |o| o,
        else => return error.InvalidRequest,
    };
    const prompt_v = obj.get("prompt") orelse return error.InvalidRequest;
    const prompt = switch (prompt_v) {
        .string => |s| std.mem.trim(u8, s, " \t\r\n"),
        else => return error.InvalidRequest,
    };
    if (prompt.len == 0) return error.InvalidRequest;

    var out: ParsedImageRequest = .{ .prompt = prompt };
    if (obj.get("model")) |mv| {
        if (mv != .string) return error.InvalidRequest;
        out.model = mv.string;
    }

    if (obj.get("size")) |sv| {
        if (sv != .string) return error.InvalidRequest;
        const x_pos = std.mem.findScalar(u8, sv.string, 'x') orelse return error.InvalidRequest;
        out.width = std.fmt.parseInt(u32, sv.string[0..x_pos], 10) catch return error.InvalidRequest;
        out.height = std.fmt.parseInt(u32, sv.string[x_pos + 1 ..], 10) catch return error.InvalidRequest;
        out.has_explicit_size = true;
    }
    if (obj.get("width")) |wv| {
        if (wv != .integer or wv.integer <= 0) return error.InvalidRequest;
        out.width = @intCast(wv.integer);
        out.has_explicit_size = true;
    }
    if (obj.get("height")) |hv| {
        if (hv != .integer or hv.integer <= 0) return error.InvalidRequest;
        out.height = @intCast(hv.integer);
        out.has_explicit_size = true;
    }
    if (obj.get("aspect")) |av| {
        if (av != .string) return error.InvalidRequest;
        const trimmed = std.mem.trim(u8, av.string, " \t\r\n");
        if (trimmed.len == 0) return error.InvalidRequest;
        out.aspect = trimmed;
    }
    if (obj.get("tier")) |tv| {
        if (tv != .string) return error.InvalidRequest;
        const trimmed = std.mem.trim(u8, tv.string, " \t\r\n");
        if (!std.mem.eql(u8, trimmed, "full") and !std.mem.eql(u8, trimmed, "draft")) return error.InvalidRequest;
        out.tier = trimmed;
    }
    if (out.has_explicit_size and (out.aspect != null or out.tier != null)) {
        return error.ConflictingSizeParams;
    }

    if (obj.get("steps")) |stv| {
        if (stv != .integer or stv.integer < 1 or stv.integer > 100) return error.InvalidRequest;
        out.steps = @intCast(stv.integer);
    }
    if (obj.get("guidance")) |gv| {
        const g: f32 = switch (gv) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => return error.InvalidRequest,
        };
        if (!std.math.isFinite(g)) return error.InvalidRequest;
        out.guidance = g;
    }
    if (obj.get("negative_prompt")) |npv| {
        if (npv != .null) {
            if (npv != .string) return error.InvalidRequest;
            out.negative_prompt = npv.string;
        }
    }
    if (obj.get("shift")) |shv| {
        const s: f32 = switch (shv) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => return error.InvalidRequest,
        };
        if (!std.math.isFinite(s)) return error.InvalidRequest;
        out.shift = s;
    }
    if (obj.get("sigmas")) |sgv| {
        if (sgv != .array or sgv.array.items.len < 2 or sgv.array.items.len > image_gen.schedule.max_custom_sigmas) {
            return error.InvalidSigmas;
        }
        for (sgv.array.items, 0..) |item, idx| {
            out.sigmas_buf[idx] = switch (item) {
                .float => |f| @floatCast(f),
                .integer => |n| @floatFromInt(n),
                else => return error.InvalidSigmas,
            };
        }
        out.sigmas_len = sgv.array.items.len;
        image_gen.schedule.validateCustomSigmas(out.sigmas_buf[0..out.sigmas_len]) catch return error.InvalidSigmas;
    }
    if (obj.get("seed")) |sdv| {
        if (sdv == .integer and sdv.integer >= 0) out.seed = @intCast(sdv.integer);
    }
    if (obj.get("denoise") orelse obj.get("strength")) |dv| {
        const d: f32 = switch (dv) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => return error.InvalidRequest,
        };
        if (!std.math.isFinite(d) or d < 0.05 or d > 1.0) return error.InvalidRequest;
        out.denoise = d;
    }
    var has_n = false;
    if (obj.get("n")) |nv| {
        if (nv != .integer or nv.integer < 1 or nv.integer > max_batch_seeds) return error.InvalidRequest;
        out.n = @intCast(nv.integer);
        has_n = true;
    }
    if (obj.get("seeds")) |ssv| {
        if (ssv != .array or ssv.array.items.len == 0 or ssv.array.items.len > max_batch_seeds) {
            return error.InvalidRequest;
        }
        for (ssv.array.items, 0..) |item, idx| {
            if (item != .integer or item.integer < 0) return error.InvalidRequest;
            out.seeds_buf[idx] = @intCast(item.integer);
        }
        out.seeds_len = ssv.array.items.len;
    }
    if (has_n and out.seeds_len > 0 and out.n != out.seeds_len) return error.InvalidRequest;
    if (obj.get("rgba")) |rv| {
        if (rv == .bool) out.rgba = rv.bool;
    }
    if (obj.get("ref_resolution")) |rrv| {
        if (rrv != .integer) return error.InvalidRequest;
        if (rrv.integer != 0 and (rrv.integer < 128 or rrv.integer > 2048)) return error.InvalidRequest;
        out.ref_resolution = @intCast(rrv.integer);
    }
    const has_legacy_lora = (obj.get("lora") != null and obj.get("lora").? != .null) or obj.get("lora_strength") != null;
    const has_loras_arr = obj.get("loras") != null and obj.get("loras").? != .null;
    if (has_legacy_lora and has_loras_arr) return error.ConflictingLoraParams;

    if (obj.get("loras")) |lav| {
        if (lav != .null) {
            if (lav != .array) return error.InvalidRequest;
            if (lav.array.items.len > image_gen.lora.max_loras) return error.TooManyLoras;
            for (lav.array.items) |item| {
                if (item != .object) return error.InvalidRequest;
                const id_v = item.object.get("id") orelse item.object.get("name") orelse return error.InvalidRequest;
                if (id_v != .string) return error.InvalidRequest;
                const trimmed = std.mem.trim(u8, id_v.string, " \t\r\n");
                if (trimmed.len == 0) return error.InvalidRequest;
                var st_val: f32 = 1.0;
                if (item.object.get("strength") orelse item.object.get("scale")) |sv| {
                    st_val = switch (sv) {
                        .float => |f| @floatCast(f),
                        .integer => |n| @floatFromInt(n),
                        else => return error.InvalidRequest,
                    };
                    if (!std.math.isFinite(st_val) or st_val < -4.0 or st_val > 4.0) return error.InvalidRequest;
                }
                out.loras_buf[out.loras_len] = .{ .id = trimmed, .strength = st_val };
                out.loras_len += 1;
            }
        }
    }
    if (obj.get("lora_strength")) |lsv| {
        const ls: f32 = switch (lsv) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => return error.InvalidRequest,
        };
        if (!std.math.isFinite(ls) or ls < -4.0 or ls > 4.0) return error.InvalidRequest;
        out.lora_strength = ls;
    }
    if (obj.get("lora")) |lv| {
        switch (lv) {
            .null => {},
            .string => |s| {
                const trimmed = std.mem.trim(u8, s, " \t\r\n");
                if (trimmed.len == 0) return error.InvalidRequest;
                out.lora_name = trimmed;
            },
            .object => |lo| {
                const nv = lo.get("id") orelse lo.get("name") orelse return error.InvalidRequest;
                if (nv != .string) return error.InvalidRequest;
                const trimmed = std.mem.trim(u8, nv.string, " \t\r\n");
                if (trimmed.len == 0) return error.InvalidRequest;
                out.lora_name = trimmed;
                if (lo.get("strength") orelse lo.get("scale")) |sv| {
                    const ls: f32 = switch (sv) {
                        .float => |f| @floatCast(f),
                        .integer => |n| @floatFromInt(n),
                        else => return error.InvalidRequest,
                    };
                    if (!std.math.isFinite(ls) or ls < -4.0 or ls > 4.0) return error.InvalidRequest;
                    out.lora_strength = ls;
                }
            },
            else => return error.InvalidRequest,
        }
    }
    if (out.lora_name) |ln| {
        out.loras_buf[0] = .{ .id = ln, .strength = out.lora_strength };
        out.loras_len = 1;
    }
    if (obj.get("taylorseer")) |tsv| {
        switch (tsv) {
            .bool => |b| {
                if (b) out.taylorseer = image_gen.taylorseer.Config.balanced;
            },
            .string => |s| {
                if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) {
                    out.taylorseer = .disabled;
                } else if (std.mem.eql(u8, s, "balanced")) {
                    out.taylorseer = image_gen.taylorseer.Config.balanced;
                } else if (std.mem.eql(u8, s, "fast")) {
                    out.taylorseer = image_gen.taylorseer.Config.fast;
                } else {
                    return error.InvalidRequest;
                }
            },
            else => return error.InvalidRequest,
        }
    }
    if (obj.get("taylorseer_order")) |tov| {
        if (tov != .integer or tov.integer < 0 or tov.integer > 2) return error.InvalidRequest;
        out.taylorseer.enabled = true;
        out.taylorseer.order = @intCast(tov.integer);
    }
    if (obj.get("taylorseer_stride")) |tsdv| {
        if (tsdv != .integer or tsdv.integer < 1 or tsdv.integer > 6) return error.InvalidRequest;
        out.taylorseer.stride = @intCast(tsdv.integer);
        if (tsdv.integer > 1) out.taylorseer.enabled = true;
    }
    if (obj.get("dicache")) |dcv| {
        switch (dcv) {
            .bool => |b| {
                out.dicache = if (b) image_gen.dicache.Config.balanced else .disabled;
            },
            .string => |s| {
                if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) {
                    out.dicache = .disabled;
                } else if (std.mem.eql(u8, s, "balanced")) {
                    out.dicache = image_gen.dicache.Config.balanced;
                } else if (std.mem.eql(u8, s, "fast")) {
                    out.dicache = image_gen.dicache.Config.fast;
                } else {
                    return error.InvalidRequest;
                }
            },
            else => return error.InvalidRequest,
        }
    }
    if (obj.get("dicache_thresh")) |dtv| {
        const thresh: f32 = switch (dtv) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => return error.InvalidRequest,
        };
        if (!std.math.isFinite(thresh) or thresh <= 0.0 or thresh > 1.0) return error.InvalidRequest;
        if (!out.dicache.enabled) out.dicache = image_gen.dicache.Config.balanced;
        out.dicache.rel_l1_thresh = thresh;
    }
    if (out.taylorseer.enabled and out.dicache.enabled) return error.InvalidRequest;
    if (obj.get("region")) |regv| {
        if (regv != .null) {
            if (regv != .array or regv.array.items.len != 4) return error.InvalidRequest;
            var coords: [4]u32 = undefined;
            for (regv.array.items, 0..) |c, idx| {
                if (c != .integer or c.integer < 0 or c.integer > 1000) return error.InvalidRequest;
                coords[idx] = @intCast(c.integer);
            }
            var reg: image_gen.Region = .{
                .y0 = coords[0],
                .x0 = coords[1],
                .y1 = coords[2],
                .x1 = coords[3],
            };
            if (obj.get("feather")) |fv| {
                if (fv != .integer or fv.integer < 0 or fv.integer > 256) return error.InvalidRequest;
                reg.feather = @intCast(fv.integer);
            }
            reg.validate() catch return error.InvalidRequest;
            out.region = reg;
        }
    } else if (obj.get("feather")) |fv| {
        if (fv != .integer or fv.integer < 0 or fv.integer > 256) return error.InvalidRequest;
    }
    if (obj.get("stream")) |sv| {
        if (sv != .bool) return error.InvalidRequest;
        out.stream = sv.bool;
    }
    if (obj.get("preview")) |pv| {
        if (pv != .string) return error.InvalidRequest;
        out.preview = image_gen.PreviewMode.parse(pv.string) orelse return error.InvalidRequest;
    }
    if (out.preview.isEnabled() and !out.stream) return error.InvalidRequest;
    if (obj.get("response_format")) |rfv| {
        if (rfv != .string) return error.InvalidRequest;
        if (std.mem.eql(u8, rfv.string, "b64_json")) {
            out.response_format = .b64_json;
        } else if (std.mem.eql(u8, rfv.string, "png")) {
            out.response_format = .png;
        } else {
            return error.InvalidRequest;
        }
    }
    if (out.response_format == .png and out.batchCount() > 1) return error.InvalidRequest;
    return out;
}

/// Errors returned by `resolveLoraPath`.
pub const LoraResolveError = error{
    InvalidLoraName,
    LoraNotFound,
    AmbiguousLoraName,
    OutOfMemory,
};

const max_lora_scan_depth: usize = 4;
const max_lora_list_entries: usize = 128;

fn isSafeRelativeLoraName(name: []const u8) bool {
    if (name.len == 0 or name.len > 256) return false;
    if (name[0] == '/' or name[0] == '\\') return false;
    if (std.mem.findScalar(u8, name, 0) != null) return false;
    if (std.mem.findScalar(u8, name, '\\') != null) return false;
    var segs = std.mem.splitScalar(u8, name, '/');
    while (segs.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

fn fileExists(io: std.Io, path: []const u8) bool {
    const f = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return false;
    f.close(io);
    return true;
}

fn stripSafetensorsExt(s: []const u8) []const u8 {
    return if (std.mem.endsWith(u8, s, ".safetensors"))
        s[0 .. s.len - ".safetensors".len]
    else
        s;
}

fn collectLoraRelPaths(
    gpa: Allocator,
    io: std.Io,
    base_dir: []const u8,
    rel_prefix: []const u8,
    depth: usize,
    out: *std.ArrayList([]u8),
) Allocator.Error!void {
    if (depth > max_lora_scan_depth or out.items.len >= max_lora_list_entries) return;
    const cur_dir_path = if (rel_prefix.len == 0)
        try gpa.dupe(u8, base_dir)
    else
        try std.Io.Dir.path.join(gpa, &.{ base_dir, rel_prefix });
    defer gpa.free(cur_dir_path);

    var dir = std.Io.Dir.cwd().openDir(io, cur_dir_path, .{ .iterate = true }) catch return;
    defer dir.close(io);

    var iter = dir.iterate();
    while (iter.next(io) catch null) |entry| {
        if (out.items.len >= max_lora_list_entries) break;
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        const child_rel = if (rel_prefix.len == 0)
            try gpa.dupe(u8, entry.name)
        else
            try gpa.print("{s}/{s}", .{ rel_prefix, entry.name });

        if (entry.kind == .directory) {
            defer gpa.free(child_rel);
            try collectLoraRelPaths(gpa, io, base_dir, child_rel, depth + 1, out);
        } else if ((entry.kind == .file or entry.kind == .sym_link) and std.mem.endsWith(u8, entry.name, ".safetensors")) {
            try out.append(gpa, child_rel);
        } else {
            gpa.free(child_rel);
        }
    }
}

/// Lists available `.safetensors` LoRA stems (relative to `loras_dir`, sorted lexically,
/// capped at 128 entries and depth 4) for `GET /v1/capabilities`.
pub fn listAvailableLoras(gpa: Allocator, io: std.Io, loras_dir: []const u8) Allocator.Error![][]u8 {
    var rels: std.ArrayList([]u8) = .empty;
    errdefer {
        for (rels.items) |r| gpa.free(r);
        rels.deinit(gpa);
    }
    try collectLoraRelPaths(gpa, io, loras_dir, "", 0, &rels);

    // Strip `.safetensors` extension in-place by reallocating clean stems.
    const stems = try gpa.alloc([]u8, rels.items.len);
    var filled: usize = 0;
    errdefer {
        for (stems[0..filled]) |s| gpa.free(s);
        gpa.free(stems);
    }
    for (rels.items, 0..) |rel, idx| {
        stems[idx] = try gpa.dupe(u8, stripSafetensorsExt(rel));
        filled = idx + 1;
    }
    for (rels.items) |r| gpa.free(r);
    rels.deinit(gpa);

    std.sort.heap([]u8, stems, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);
    return stems;
}

/// Safely resolves a client-requested LoRA name inside `loras_dir` with path-traversal protection.
///
/// Resolution priority:
/// 1. Direct file `<loras_dir>/<name>`
/// 2. Direct file `<loras_dir>/<name>.safetensors`
/// 3. Recursive exact match on relative path, basename, or filename stem (`qwen21/<name>.safetensors`)
/// 4. Unique case-insensitive filename-stem prefix match (e.g. `bfs_head_v1.1` -> `qwen21/bfs_head_v1.1_qwen_2.1.safetensors`)
pub fn resolveLoraPath(gpa: Allocator, io: std.Io, loras_dir: []const u8, name: []const u8) LoraResolveError![]u8 {
    if (!isSafeRelativeLoraName(name)) return error.InvalidLoraName;

    // 1. Direct `<loras_dir>/<name>`
    const direct = try std.Io.Dir.path.join(gpa, &.{ loras_dir, name });
    if (std.mem.endsWith(u8, direct, ".safetensors") and fileExists(io, direct)) {
        return direct;
    }
    gpa.free(direct);

    // 2. Direct `<loras_dir>/<name>.safetensors`
    if (!std.mem.endsWith(u8, name, ".safetensors")) {
        const with_ext_name = try gpa.print("{s}.safetensors", .{name});
        defer gpa.free(with_ext_name);
        const direct_ext = try std.Io.Dir.path.join(gpa, &.{ loras_dir, with_ext_name });
        if (fileExists(io, direct_ext)) return direct_ext;
        gpa.free(direct_ext);
    }

    // 3. Bounded recursive scan for exact relative/basename/stem match, then unique stem prefix.
    var rels: std.ArrayList([]u8) = .empty;
    defer {
        for (rels.items) |r| gpa.free(r);
        rels.deinit(gpa);
    }
    try collectLoraRelPaths(gpa, io, loras_dir, "", 0, &rels);

    const want_stem = stripSafetensorsExt(name);
    var exact_match: ?[]const u8 = null;
    var exact_count: usize = 0;
    var prefix_match: ?[]const u8 = null;
    var prefix_count: usize = 0;

    for (rels.items) |rel| {
        const rel_stem = stripSafetensorsExt(rel);
        const base = std.Io.Dir.path.basename(rel);
        const base_stem = stripSafetensorsExt(base);
        if (std.ascii.eqlIgnoreCase(rel, name) or
            std.ascii.eqlIgnoreCase(rel_stem, want_stem) or
            std.ascii.eqlIgnoreCase(base, name) or
            std.ascii.eqlIgnoreCase(base_stem, want_stem))
        {
            exact_match = rel;
            exact_count += 1;
        } else if (startsWithIgnoreCase(base_stem, want_stem) or startsWithIgnoreCase(rel_stem, want_stem)) {
            prefix_match = rel;
            prefix_count += 1;
        }
    }

    if (exact_count == 1) {
        return try std.Io.Dir.path.join(gpa, &.{ loras_dir, exact_match.? });
    }
    if (exact_count > 1) return error.AmbiguousLoraName;
    if (prefix_count == 1) {
        return try std.Io.Dir.path.join(gpa, &.{ loras_dir, prefix_match.? });
    }
    if (prefix_count > 1) return error.AmbiguousLoraName;
    return error.LoraNotFound;
}

fn decodeBase64OrDataUri(gpa: Allocator, raw: []const u8) error{ OutOfMemory, InvalidBase64 }![]u8 {
    var payload = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.startsWith(u8, payload, "data:")) {
        const comma = std.mem.findScalar(u8, payload, ',') orelse return error.InvalidBase64;
        payload = payload[comma + 1 ..];
    }
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(gpa);
    try clean.ensureTotalCapacity(gpa, payload.len);
    for (payload) |ch| {
        if (ch != ' ' and ch != '\t' and ch != '\r' and ch != '\n') clean.appendAssumeCapacity(ch);
    }
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(clean.items) catch return error.InvalidBase64;
    const out = try gpa.alloc(u8, dec_len);
    errdefer gpa.free(out);
    std.base64.standard.Decoder.decode(out, clean.items) catch return error.InvalidBase64;
    return out;
}

test "parseImageRequest validates OpenAI fields, size, and defaults" {
    const gpa = std.testing.allocator;
    var p = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"prompt\":\"red panda astronaut\",\"size\":\"768x1024\",\"steps\":6,\"seed\":42,\"rgba\":true,\"response_format\":\"png\"}",
        .{},
    );
    defer p.deinit();
    const r = try parseImageRequest(p.value);
    try std.testing.expectEqualStrings("red panda astronaut", r.prompt);
    try std.testing.expectEqual(@as(u32, 768), r.width);
    try std.testing.expectEqual(@as(u32, 1024), r.height);
    try std.testing.expectEqual(@as(?u32, 6), r.steps);
    try std.testing.expectEqual(@as(?u64, 42), r.seed);
    try std.testing.expect(r.rgba);
    try std.testing.expectEqual(ResponseFormat.png, r.response_format);

    var bad = try std.json.parseFromSlice(std.json.Value, gpa, "{\"prompt\":\"hi\",\"size\":\"100x100\"}", .{});
    defer bad.deinit();
    const r_bad = try parseImageRequest(bad.value);
    try std.testing.expectError(error.SizeNotMultiple, image_gen.schedule.validateSize(image_gen.schedule.qwen21_sizes, r_bad.width, r_bad.height));

    var conflict = try std.json.parseFromSlice(std.json.Value, gpa, "{\"prompt\":\"hi\",\"aspect\":\"16:9\",\"width\":1024}", .{});
    defer conflict.deinit();
    try std.testing.expectError(error.ConflictingSizeParams, parseImageRequest(conflict.value));

    var ts_ok = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"prompt\":\"hi\",\"taylorseer\":\"fast\",\"taylorseer_order\":2,\"taylorseer_stride\":3}",
        .{},
    );
    defer ts_ok.deinit();
    const r_ts = try parseImageRequest(ts_ok.value);
    try std.testing.expect(r_ts.taylorseer.enabled);
    try std.testing.expectEqual(@as(u8, 2), r_ts.taylorseer.order);
    try std.testing.expectEqual(@as(u32, 3), r_ts.taylorseer.stride);

    var ts_bad = try std.json.parseFromSlice(std.json.Value, gpa, "{\"prompt\":\"hi\",\"taylorseer_order\":5}", .{});
    defer ts_bad.deinit();
    try std.testing.expectError(error.InvalidRequest, parseImageRequest(ts_bad.value));

    var dc_bool = try std.json.parseFromSlice(std.json.Value, gpa, "{\"prompt\":\"hi\",\"dicache\":true}", .{});
    defer dc_bool.deinit();
    const r_dc_bool = try parseImageRequest(dc_bool.value);
    try std.testing.expect(r_dc_bool.dicache.enabled);
    try std.testing.expectApproxEqAbs(image_gen.dicache.Config.balanced.rel_l1_thresh, r_dc_bool.dicache.rel_l1_thresh, 1e-6);

    var dc_fast = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"prompt\":\"hi\",\"dicache\":\"fast\",\"dicache_thresh\":0.12}",
        .{},
    );
    defer dc_fast.deinit();
    const r_dc_fast = try parseImageRequest(dc_fast.value);
    try std.testing.expect(r_dc_fast.dicache.enabled);
    try std.testing.expectEqual(image_gen.dicache.Config.fast.warmup_steps, r_dc_fast.dicache.warmup_steps);
    try std.testing.expectApproxEqAbs(@as(f32, 0.12), r_dc_fast.dicache.rel_l1_thresh, 1e-6);

    var dc_off = try std.json.parseFromSlice(std.json.Value, gpa, "{\"prompt\":\"hi\",\"dicache\":\"off\"}", .{});
    defer dc_off.deinit();
    try std.testing.expect(!(try parseImageRequest(dc_off.value)).dicache.enabled);

    var dc_bad_mode = try std.json.parseFromSlice(std.json.Value, gpa, "{\"prompt\":\"hi\",\"dicache\":\"turbo\"}", .{});
    defer dc_bad_mode.deinit();
    try std.testing.expectError(error.InvalidRequest, parseImageRequest(dc_bad_mode.value));

    var dc_bad_thresh = try std.json.parseFromSlice(std.json.Value, gpa, "{\"prompt\":\"hi\",\"dicache_thresh\":0.0}", .{});
    defer dc_bad_thresh.deinit();
    try std.testing.expectError(error.InvalidRequest, parseImageRequest(dc_bad_thresh.value));

    var dc_bad_hi = try std.json.parseFromSlice(std.json.Value, gpa, "{\"prompt\":\"hi\",\"dicache_thresh\":1.5}", .{});
    defer dc_bad_hi.deinit();
    try std.testing.expectError(error.InvalidRequest, parseImageRequest(dc_bad_hi.value));

    var both_bad = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"prompt\":\"hi\",\"taylorseer\":\"balanced\",\"dicache\":\"balanced\"}",
        .{},
    );
    defer both_bad.deinit();
    try std.testing.expectError(error.InvalidRequest, parseImageRequest(both_bad.value));
}

test "parseImageRequest validates denoise, n, and seeds bounds (#112)" {
    const gpa = std.testing.allocator;

    // Valid denoise + multi-seed array
    var ok = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"prompt\":\"refine\",\"denoise\":0.35,\"seeds\":[101,202,303,404]}",
        .{},
    );
    defer ok.deinit();
    const r_ok = try parseImageRequest(ok.value);
    try std.testing.expectApproxEqAbs(@as(f32, 0.35), r_ok.denoise, 1e-6);
    try std.testing.expectEqual(@as(usize, 4), r_ok.batchCount());
    try std.testing.expectEqualSlices(u64, &.{ 101, 202, 303, 404 }, r_ok.seedsSlice());

    // Valid `strength` alias + `n`
    var ok_n = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"prompt\":\"refine\",\"strength\":0.5,\"n\":3,\"seed\":10}",
        .{},
    );
    defer ok_n.deinit();
    const r_n = try parseImageRequest(ok_n.value);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), r_n.denoise, 1e-6);
    try std.testing.expectEqual(@as(u32, 3), r_n.n);
    try std.testing.expectEqual(@as(usize, 3), r_n.batchCount());

    // Invalid denoise bounds (< 0.05 or > 1.0)
    const bad_payloads = [_][]const u8{
        "{\"prompt\":\"hi\",\"denoise\":0.0}",
        "{\"prompt\":\"hi\",\"denoise\":0.04}",
        "{\"prompt\":\"hi\",\"denoise\":1.05}",
        "{\"prompt\":\"hi\",\"denoise\":\"half\"}",
        "{\"prompt\":\"hi\",\"n\":0}",
        "{\"prompt\":\"hi\",\"n\":9}",
        "{\"prompt\":\"hi\",\"seeds\":[]}",
        "{\"prompt\":\"hi\",\"seeds\":[1,2,3,4,5,6,7,8,9]}",
        "{\"prompt\":\"hi\",\"seeds\":[1,-2]}",
        "{\"prompt\":\"hi\",\"n\":2,\"seeds\":[1,2,3]}",
        "{\"prompt\":\"hi\",\"n\":2,\"response_format\":\"png\"}",
        "{\"prompt\":\"hi\",\"seeds\":[1,2],\"response_format\":\"png\"}",
    };
    for (bad_payloads) |payload| {
        var bad = try std.json.parseFromSlice(std.json.Value, gpa, payload, .{});
        defer bad.deinit();
        try std.testing.expectError(error.InvalidRequest, parseImageRequest(bad.value));
    }
}

test "decodeBase64OrDataUri strips data URI prefix and decodes bytes" {
    const gpa = std.testing.allocator;
    const raw = try decodeBase64OrDataUri(gpa, "data:image/png;base64,aGVsbG8=");
    defer gpa.free(raw);
    try std.testing.expectEqualStrings("hello", raw);
}

fn dummyImageGen(_: *anyopaque, _: Allocator, _: std.Io, _: image_gen.pipeline.GenerateRequest) image_gen.pipeline.Error!image_gen.pipeline.GenerateResult {
    return error.InvalidPrompt;
}

test "ImageContext resolves primary, secondary, auto, and alias image models (#111)" {
    var dummy_a: u8 = 0;
    var dummy_b: u8 = 1;
    const qwen_b: image_gen.ImageGenBackend = .{
        .ctx = &dummy_a,
        .model_name = "qwen-image-2.1-turbo",
        .meta = .{
            .family = "Qwen-Image-2.1",
            .prompt_format = .natural_text,
            .supports_rgba = true,
            .default_steps = 6,
        },
        .generateFn = dummyImageGen,
    };
    const ideo_b: image_gen.ImageGenBackend = .{
        .ctx = &dummy_b,
        .model_name = "ideogram-4.6",
        .meta = .{
            .family = "Ideogram-4.6",
            .prompt_format = .json_bbox,
            .supports_rgba = false,
            .default_steps = 12,
        },
        .generateFn = dummyImageGen,
    };
    const ctx: ImageContext = .{
        .backend = qwen_b,
        .extra_backends = .{ ideo_b, null, null },
    };

    try std.testing.expect(ctx.hasAny());
    var buf: [max_image_backends]image_gen.ImageGenBackend = undefined;
    try std.testing.expectEqual(@as(usize, 2), ctx.listBackends(&buf).len);

    try std.testing.expectEqualStrings("qwen-image-2.1-turbo", ctx.resolve(null).?.model_name);
    try std.testing.expectEqualStrings("qwen-image-2.1-turbo", ctx.resolve("auto").?.model_name);
    try std.testing.expectEqualStrings("ideogram-4.6", ctx.resolve("ideogram-4.6").?.model_name);
    try std.testing.expectEqualStrings("ideogram-4.6", ctx.resolve("ideogram").?.model_name);
    try std.testing.expectEqualStrings("qwen-image-2.1-turbo", ctx.resolve("qwen-image-2.1").?.model_name);
    try std.testing.expect(ctx.resolve("flux-unknown") == null);
}

test "parseImageRequest parses lora string, lora object, lora_strength, and ref_resolution" {
    const gpa = std.testing.allocator;

    var p1 = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"prompt\":\"swap head\",\"lora\":\"bfs_head_v1.1\",\"lora_strength\":0.85,\"ref_resolution\":768}",
        .{},
    );
    defer p1.deinit();
    const r1 = try parseImageRequest(p1.value);
    try std.testing.expectEqualStrings("bfs_head_v1.1", r1.lora_name.?);
    try std.testing.expectApproxEqAbs(@as(f32, 0.85), r1.lora_strength, 1e-6);
    try std.testing.expectEqual(@as(u32, 768), r1.ref_resolution);

    var p2 = try std.json.parseFromSlice(
        std.json.Value,
        gpa,
        "{\"prompt\":\"swap head\",\"lora\":{\"name\":\"qwen21/bfs_head_v1.1\",\"strength\":1.25}}",
        .{},
    );
    defer p2.deinit();
    const r2 = try parseImageRequest(p2.value);
    try std.testing.expectEqualStrings("qwen21/bfs_head_v1.1", r2.lora_name.?);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), r2.lora_strength, 1e-6);

    const bad_payloads = [_][]const u8{
        "{\"prompt\":\"hi\",\"lora\":\"\"}",
        "{\"prompt\":\"hi\",\"lora\":123}",
        "{\"prompt\":\"hi\",\"lora\":{\"strength\":1.0}}",
        "{\"prompt\":\"hi\",\"lora_strength\":5.0}",
        "{\"prompt\":\"hi\",\"ref_resolution\":64}",
        "{\"prompt\":\"hi\",\"ref_resolution\":4096}",
    };
    for (bad_payloads) |payload| {
        var bad = try std.json.parseFromSlice(std.json.Value, gpa, payload, .{});
        defer bad.deinit();
        try std.testing.expectError(error.InvalidRequest, parseImageRequest(bad.value));
    }
}

test "resolveLoraPath resolves nested files, stem prefix, and blocks path traversal" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "qwen21");
    const f = try tmp.dir.createFile(io, "qwen21/bfs_head_v1.1_qwen_2.1.safetensors", .{ .truncate = true });
    f.close(io);

    const base_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base_path);

    // Path traversal & absolute paths must be rejected.
    try std.testing.expectError(error.InvalidLoraName, resolveLoraPath(gpa, io, base_path, "../secret.safetensors"));
    try std.testing.expectError(error.InvalidLoraName, resolveLoraPath(gpa, io, base_path, "/etc/passwd"));
    try std.testing.expectError(error.InvalidLoraName, resolveLoraPath(gpa, io, base_path, "qwen21/../../foo"));

    // Exact subdir + stem match
    const p_sub = try resolveLoraPath(gpa, io, base_path, "qwen21/bfs_head_v1.1_qwen_2.1");
    defer gpa.free(p_sub);
    try std.testing.expect(std.mem.endsWith(u8, p_sub, "qwen21/bfs_head_v1.1_qwen_2.1.safetensors"));

    // Stem prefix match (`bfs_head_v1.1`)
    const p_pfx = try resolveLoraPath(gpa, io, base_path, "bfs_head_v1.1");
    defer gpa.free(p_pfx);
    try std.testing.expectEqualStrings(p_sub, p_pfx);

    // Listing returns sorted relative stem without `.safetensors`
    const listed = try listAvailableLoras(gpa, io, base_path);
    defer {
        for (listed) |s| gpa.free(s);
        gpa.free(listed);
    }
    try std.testing.expectEqual(@as(usize, 1), listed.len);
    try std.testing.expectEqualStrings("qwen21/bfs_head_v1.1_qwen_2.1", listed[0]);
}

test "parseImageRequest validates region, feather, stream, and preview combinations (#171, #172)" {
    const gpa = std.testing.allocator;
    const cases = struct {
        fn parse(a: Allocator, json: []const u8) !ParsedImageRequest {
            var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
            defer p.deinit();
            return parseImageRequest(p.value);
        }
    };

    // Valid region + feather + stream + preview
    const ok = try cases.parse(gpa, "{\"prompt\":\"fix hand\",\"region\":[200,300,600,700],\"feather\":24,\"stream\":true,\"preview\":\"auto\"}");
    try std.testing.expect(ok.region != null);
    try std.testing.expectEqual(@as(u32, 200), ok.region.?.y0);
    try std.testing.expectEqual(@as(u32, 300), ok.region.?.x0);
    try std.testing.expectEqual(@as(u32, 600), ok.region.?.y1);
    try std.testing.expectEqual(@as(u32, 700), ok.region.?.x1);
    try std.testing.expectEqual(@as(u32, 24), ok.region.?.feather);
    try std.testing.expect(ok.stream);
    try std.testing.expectEqual(image_gen.PreviewMode.auto, ok.preview);

    // preview != none without stream:true must be rejected
    try std.testing.expectError(error.InvalidRequest, cases.parse(gpa, "{\"prompt\":\"hi\",\"preview\":\"linear\"}"));
    // invalid preview mode
    try std.testing.expectError(error.InvalidRequest, cases.parse(gpa, "{\"prompt\":\"hi\",\"stream\":true,\"preview\":\"bogus\"}"));
    // invalid region boxes
    try std.testing.expectError(error.InvalidRequest, cases.parse(gpa, "{\"prompt\":\"hi\",\"region\":[500,0,500,100]}"));
    try std.testing.expectError(error.InvalidRequest, cases.parse(gpa, "{\"prompt\":\"hi\",\"region\":[0,0,1001,100]}"));
    try std.testing.expectError(error.InvalidRequest, cases.parse(gpa, "{\"prompt\":\"hi\",\"region\":[0,0,500]}"));
}
