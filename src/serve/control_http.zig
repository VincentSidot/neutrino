//! Control-plane, telemetry, and Web UI HTTP handlers extracted from `http.zig` (`#89`):
//! `/`, `/metrics`, `/v1/metrics`, `/health`, `/v1/models`, `/v1/vram/budget`,
//! `/v1/sessions*`, and `/v1/cache*`.

const std = @import("std");
const l3_cache = @import("l3_cache");
const weights = @import("weights");
const vision = @import("vision");
const image_gen = @import("image_gen");
const scheduler = @import("scheduler.zig");
const elastic_moe = @import("elastic_moe.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const vram_events = @import("vram_events.zig");
const vram_predictor = @import("vram_predictor.zig");
const disk_cache = @import("disk_cache.zig");
const openai = @import("openai.zig");
const hub_mod = @import("hub.zig");
const transport = @import("http_transport.zig");
const llm_backend = @import("llm_backend.zig");
const model_defaults = @import("model_defaults.zig");
const media_store_mod = @import("media_store.zig");

const Allocator = std.mem.Allocator;
const Config = hub_mod.Config;
const TelemetrySnapshot = hub_mod.TelemetrySnapshot;
const LlmBackend = llm_backend.LlmBackend;

/// Embedded zero-dependency single-file Web UI served on `GET /`.
pub const ui_html: []const u8 = @embedFile("ui.html");

/// Embedded live metrics dashboard served on `GET /metrics`.
pub const metrics_html: []const u8 = @embedFile("metrics.html");

/// Embedded PWA Web App Manifest served on `GET /manifest.webmanifest`.
pub const pwa_manifest: []const u8 = @embedFile("pwa/manifest.webmanifest");

/// Embedded PWA Service Worker served on `GET /sw.js`.
pub const pwa_sw_js: []const u8 = @embedFile("pwa/sw.js");

/// Embedded 180×180 Apple Touch Icon PNG served on `GET /apple-touch-icon.png`.
pub const pwa_apple_icon: []const u8 = @embedFile("pwa/apple-touch-icon.png");

/// Embedded 192×192 PWA icon PNG served on `GET /icon-192.png`.
pub const pwa_icon_192: []const u8 = @embedFile("pwa/icon-192.png");

/// Embedded 512×512 PWA icon PNG served on `GET /icon-512.png`.
pub const pwa_icon_512: []const u8 = @embedFile("pwa/icon-512.png");

/// Serves an embedded HTML page, checking `config.ui_dir` first for live overrides (`#64`).
pub fn respondUiFile(
    gpa: Allocator,
    io: std.Io,
    config: Config,
    req: *std.http.Server.Request,
    filename: []const u8,
    fallback: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (config.ui_dir) |dir_path| {
        const full_path = try std.Io.Dir.path.join(gpa, &.{ dir_path, filename });
        defer gpa.free(full_path);
        if (std.Io.Dir.cwd().readFileAlloc(io, full_path, gpa, .limited(2 << 20))) |disk_html| {
            defer gpa.free(disk_html);
            try req.respond(disk_html, .{ .status = .ok, .extra_headers = &transport.html_headers });
            return;
        } else |_| {
            // Fall back to embedded HTML if the override file is absent or unreadable.
        }
    }
    try req.respond(fallback, .{ .status = .ok, .extra_headers = &transport.html_headers });
}

/// Converts a `TelemetrySnapshot` into a `metrics.ServerSnapshot` for `/v1/metrics`.
pub const serverSnapshotFromTelemetry = llm_backend.serverSnapshotFromTelemetry;

/// System host RAM sample in MiB (`MemTotal` and `MemTotal - MemAvailable`).
pub const SystemRamMib = struct {
    used_mib: u64 = 0,
    total_mib: u64 = 0,
};

/// Parses Linux `/proc/meminfo` bytes into total and used MiB (`MemTotal - MemAvailable`),
/// delegating to canonical `weights.mmap.parseProcMeminfo` (`#166`).
pub fn parseProcMeminfo(raw: []const u8) SystemRamMib {
    const info = weights.mmap.parseProcMeminfo(raw);
    return .{
        .total_mib = info.totalMib(),
        .used_mib = info.usedMib(),
    };
}

/// Reads current system host RAM usage (`MemTotal` and `MemTotal - MemAvailable`) on Linux (`#166`).
pub fn readSystemRamMib(io: std.Io) SystemRamMib {
    const info = weights.mmap.readProcMeminfo(io);
    return .{
        .total_mib = info.totalMib(),
        .used_mib = info.usedMib(),
    };
}

/// Handles `GET /health` with VRAM, Host RAM, elastic MoE, KV, and `VramArbiter` auxiliary status.
pub fn handleHealth(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    const active_model = backend.modelName();
    const t = backend.telemetry();
    const hard_ceiling_mib: u64 = if (backend.arbiter()) |a| a.livePolicyBounds().hard_ceiling_mib else t.vram_ceiling_mib;
    const ram = readSystemRamMib(io);
    var sfa = transport.StackFallback(2048).init(gpa);
    const a = sfa.allocator();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"status\":\"ok\",\"model\":");
    try openai.appendJsonString(a, &out, active_model);
    try out.print(
        a,
        ",\"max_ctx\":{d},\"prefill_rows\":{d}," ++
            "\"vram_used_mib\":{d},\"vram_total_mib\":{d}," ++
            "\"ram_used_mib\":{d},\"ram_total_mib\":{d}," ++
            "\"active_slots\":{d},\"max_slots\":{d},\"queued_requests\":{d}," ++
            "\"kv_used_tokens\":{d},\"kv_total_tokens\":{d}," ++
            "\"kv_vram_mib\":{d},\"kv_host_mib\":{d}," ++
            "\"shared_prefix_pages\":{d},\"aggregate_decode_tps\":{d:.2},\"aggregate_prefill_tps\":{d:.1}," ++
            "\"elastic_enabled\":{},\"auto_vram\":{},\"vram_ceiling_mib\":{d},\"hard_ceiling_mib\":{d},\"moe_vram_mib\":{d},\"moe_host_mib\":{d}," ++
            "\"moe_resident_pct\":{d:.1},\"moe_hit_rate\":{d:.4},\"moe_policy\":\"{s}\",\"vision\":{},",
        .{
            t.max_ctx,
            t.prefill_rows,
            t.vram_used_mib,
            t.vram_total_mib,
            ram.used_mib,
            ram.total_mib,
            t.active_slots,
            t.max_slots,
            t.queued_requests,
            t.kv_used_tokens,
            t.kv_total_tokens,
            t.kv_vram_mib,
            t.kv_host_mib,
            t.shared_prefix_pages,
            t.aggregate_decode_tps,
            t.aggregate_prefill_tps,
            t.elastic_enabled,
            t.auto_vram,
            t.vram_ceiling_mib,
            hard_ceiling_mib,
            t.moe_vram_mib,
            t.moe_host_mib,
            t.moe_resident_pct,
            t.moe_hit_rate,
            t.moe_policy.asStr(),
            t.vision_enabled,
        },
    );
    try out.print(
        a,
        "\"aux\":{{\"vision\":\"{s}\",\"stt\":\"{s}\",\"tts\":\"{s}\",\"image_gen\":\"{s}\",\"audio_decide\":\"{s}\"," ++
            "\"vision_vram_mib\":{d},\"stt_vram_mib\":{d},\"tts_vram_mib\":{d},\"img_vram_mib\":{d},\"jev_vram_mib\":{d}," ++
            "\"vram_mib\":{d},\"pinned_mib\":{d}}}",
        .{
            t.aux.vision.state.asStr(),
            t.aux.stt.state.asStr(),
            t.aux.tts.state.asStr(),
            t.aux.image_gen.state.asStr(),
            t.aux.audio_decide.state.asStr(),
            t.aux.vision.vram_bytes >> 20,
            t.aux.stt.vram_bytes >> 20,
            t.aux.tts.vram_bytes >> 20,
            t.aux.image_gen.vram_bytes >> 20,
            t.aux.audio_decide.vram_bytes >> 20,
            t.aux.total_aux_vram_mib,
            t.aux.total_aux_pinned_mib,
        },
    );
    if (t.vram_breakdown) |vb| {
        try out.print(
            a,
            ",\"vram_breakdown\":{{\"dense_mib\":{d},\"kv_dsa_mib\":{d},\"hot_slabs_mib\":{d},\"cold_mmap_mib\":{d},\"hot_hit_pct\":{d:.2}}}",
            .{ vb.dense_mib, vb.kv_dsa_mib, vb.hot_slabs_mib, vb.cold_mmap_mib, vb.hot_hit_pct },
        );
    }
    try out.appendSlice(a, "}\n");
    try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.json_headers });
}

/// Handles `GET /v1/models` and `GET /models` returning OpenAI/router-compatible model metadata.
/// Never triggers model autoload (`#148`, `#173`).
pub fn handleModels(
    gpa: Allocator,
    backend: LlmBackend,
    config: Config,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    if (try backend.listModelsJson(gpa)) |custom_json| {
        defer gpa.free(custom_json);
        try req.respond(custom_json, .{ .status = .ok, .extra_headers = &transport.json_headers });
        return;
    }
    const active_model = backend.modelName();
    const has_vis = backend.hasVision();
    const input_json = if (has_vis) "[\"text\",\"image\"]" else "[\"text\"]";
    const defaults = model_defaults.fromStandaloneBackend(backend, config);
    var sfa = transport.StackFallback(2048).init(gpa);
    const a = sfa.allocator();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"object\":\"list\",\"data\":[{\"id\":");
    try openai.appendJsonString(a, &out, active_model);
    try out.print(
        a,
        ",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"neutrino\",\"max_model_len\":{d},\"input\":{s},\"capabilities\":{{\"vision\":{}}},",
        .{ backend.maxContext(), input_json, has_vis },
    );
    try model_defaults.appendDefaultsFieldJson(a, &out, defaults);
    try out.appendSlice(a, "}]}\n");
    try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.json_headers });
}

fn respondControlModelOpError(
    req: *std.http.Server.Request,
    backend: LlmBackend,
    err: llm_backend.ModelOpError,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.UnknownModel => try transport.respondControlError(req, .not_found, "unknown model id"),
        error.ModelBusy => try transport.respondControlError(req, .conflict, "model busy or unload unsupported in single-model mode"),
        error.NoModelLoaded => try transport.respondControlError(req, .service_unavailable, "no model currently loaded"),
        error.LoadFailed => try transport.respondControlError(req, .internal_server_error, "failed to load model"),
        error.CudaContextPoisoned => try transport.respondControlError(req, .internal_server_error, "cuda_context_poisoned: GPU context faulted; daemon restart required"),
        error.VramLimitExceeded => {
            var msg_buf: [320]u8 = undefined;
            const msg = if (backend.lastVramLoadRefusal()) |ref| ref.formatMessage(&msg_buf) else "model cannot fit under the current VRAM limit";
            try transport.respondControlError(req, .insufficient_storage, msg);
        },
    }
}

/// Handles `POST /v1/models/load` and `POST /models/load` (`{"model":"<id>"}`, `#148`).
pub fn handleModelLoad(
    gpa: Allocator,
    backend: LlmBackend,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const body = (try transport.readBodyOr413(gpa, req, true)) orelse return;
    defer gpa.free(body);

    const Payload = struct { model: []const u8 };
    const parsed = std.json.parseFromSlice(Payload, gpa, body, .{
        .ignore_unknown_fields = true,
    }) catch {
        try transport.respondControlError(req, .bad_request, "expected JSON body {\"model\":\"<id>\"}");
        return;
    };
    defer parsed.deinit();

    if (parsed.value.model.len == 0) {
        try transport.respondControlError(req, .bad_request, "model id must not be empty");
        return;
    }

    backend.loadModel(parsed.value.model) catch |err| {
        try respondControlModelOpError(req, backend, err);
        return;
    };

    var sfa = transport.StackFallback(256).init(gpa);
    const a = sfa.allocator();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"success\":true,\"model\":");
    try openai.appendJsonString(a, &out, parsed.value.model);
    try out.appendSlice(a, "}\n");
    try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
}

/// Handles `POST /v1/models/unload` and `POST /models/unload` (`{"model":"<id>","force":false}` or empty, `#148`).
pub fn handleModelUnload(
    gpa: Allocator,
    backend: LlmBackend,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const body_opt = transport.readBodyLimited(gpa, req, 4096) catch null;
    defer if (body_opt) |b| gpa.free(b);

    const UnloadPayload = struct { model: ?[]const u8 = null, force: ?bool = null };
    var target_model: ?[]const u8 = null;
    var force = false;
    var parsed_opt: ?std.json.Parsed(UnloadPayload) = null;
    defer if (parsed_opt) |*p| p.deinit();

    if (body_opt) |b| {
        const trimmed = std.mem.trim(u8, b, " \t\r\n");
        if (trimmed.len > 0) {
            const parsed = std.json.parseFromSlice(UnloadPayload, gpa, trimmed, .{
                .ignore_unknown_fields = true,
            }) catch {
                try transport.respondControlError(req, .bad_request, "invalid JSON payload for unload");
                return;
            };
            parsed_opt = parsed;
            target_model = parsed.value.model;
            force = parsed.value.force orelse false;
        }
    }

    backend.unloadModel(target_model, force) catch |err| {
        try respondControlModelOpError(req, backend, err);
        return;
    };

    try req.respond("{\"success\":true}\n", .{ .status = .ok, .extra_headers = &transport.control_json_headers });
}

/// Formats `GET /v1/capabilities` JSON describing active LLM/Vision, Audio, and Image models (`#111`).
pub fn formatCapabilitiesJson(
    gpa: Allocator,
    active_model: []const u8,
    max_ctx: u32,
    has_vision: bool,
    t: TelemetrySnapshot,
    config: Config,
) Allocator.Error![]u8 {
    return formatCapabilitiesJsonWithCaps(gpa, null, active_model, max_ctx, .{
        .vision = has_vision,
        .vqa_score = has_vision,
        .max_slots = @max(@as(u32, 1), t.max_slots),
    }, t, config);
}

fn formatCapabilitiesJsonWithCaps(
    gpa: Allocator,
    io_opt: ?std.Io,
    active_model: []const u8,
    max_ctx: u32,
    caps: llm_backend.Capabilities,
    t: TelemetrySnapshot,
    config: Config,
) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"llm\":{\"model\":");
    try openai.appendJsonString(gpa, &out, active_model);
    try out.print(
        gpa,
        ",\"max_ctx\":{d},\"max_slots\":{d},\"vision\":{},\"elastic_vram\":{},\"vram_ceiling_mib\":{d}," ++
            "\"cancel_by_request_id\":{},\"judge\":{},\"latent_steps\":{},\"json_schema\":{}," ++
            "\"no_disk_cache\":{},\"kv_encryption\":{}",
        .{
            max_ctx,
            @max(@as(u32, 1), caps.max_slots),
            caps.vision,
            t.elastic_enabled,
            t.vram_ceiling_mib,
            caps.cancel_by_request_id,
            caps.judge,
            caps.latent_steps,
            caps.json_schema,
            caps.no_disk_cache,
            caps.kv_encryption,
        },
    );
    if (t.vram_breakdown) |vb| {
        try out.print(
            gpa,
            ",\"vram_breakdown\":{{\"dense_mib\":{d},\"kv_dsa_mib\":{d},\"hot_slabs_mib\":{d},\"cold_mmap_mib\":{d},\"hot_hit_pct\":{d:.2}}}",
            .{ vb.dense_mib, vb.kv_dsa_mib, vb.hot_slabs_mib, vb.cold_mmap_mib, vb.hot_hit_pct },
        );
    }
    try out.print(
        gpa,
        "}},\"audio\":{{\"stt\":{},\"tts\":{},\"jev\":{}}}," ++
            "\"vision\":{{\"vqa_score\":{},\"vqa_score_batch\":{},\"media_refs\":true,\"media_uri_prefix\":\"{s}\",\"media_endpoint\":\"/v1/media\"}}," ++
            "\"rag\":{{\"embeddings\":{},\"rerank\":{}}}," ++
            "\"guard\":{{\"prompt_injection\":{}}}," ++
            "\"image\":{{",
        .{
            config.audio_ctx.stt != null,
            config.audio_ctx.tts != null,
            config.audio_ctx.decide != null,
            caps.vqa_score,
            caps.vqa_score_batch,
            media_store_mod.uri_prefix,
            config.rag_ctx.hasEmbed(),
            config.rag_ctx.hasRerank(),
            config.guard_ctx.isEnabled(),
        },
    );
    const img_http = @import("image_http.zig");
    var img_buf: [img_http.max_image_backends]@import("image_gen").ImageGenBackend = undefined;
    const img_backends = config.image_ctx.listBackends(&img_buf);
    try out.print(gpa, "\"enabled\":{},\"step_events\":true,\"previews\":true,\"region_edit\":true,\"loras_configured\":{},\"default_model\":", .{
        img_backends.len > 0,
        config.image_ctx.loras_dir != null,
    });
    if (img_backends.len > 0) {
        try openai.appendJsonString(gpa, &out, img_backends[0].model_name);
    } else {
        try out.appendSlice(gpa, "null");
    }
    try out.appendSlice(gpa, ",\"loras\":[");
    if (config.image_ctx.loras_dir) |ldir| {
        if (io_opt) |io| {
            const loras = try img_http.listAvailableLoras(gpa, io, ldir);
            defer {
                for (loras) |s| gpa.free(s);
                gpa.free(loras);
            }
            for (loras, 0..) |name, idx| {
                if (idx > 0) try out.append(gpa, ',');
                try openai.appendJsonString(gpa, &out, name);
            }
        }
    }
    try out.appendSlice(gpa, "],\"models\":[");
    for (img_backends, 0..) |b, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, "{\"id\":");
        try openai.appendJsonString(gpa, &out, b.model_name);
        try out.appendSlice(gpa, ",\"family\":");
        try openai.appendJsonString(gpa, &out, b.meta.family);
        try out.print(
            gpa,
            ",\"modes\":[\"generate\",\"edit\"],\"prompt_format\":\"{s}\"," ++
                "\"supports_rgba\":{},\"supports_denoise\":{},\"supports_lora\":{}," ++
                "\"supports_acceleration\":[\"dicache\",\"taylorseer\"],\"acceleration_min_steps\":{d}," ++
                "\"default_steps\":{d}," ++
                "\"steps\":{{\"min\":{d},\"max\":{d},\"default\":{d}}}," ++
                "\"guidance\":{{\"min\":{d:.1},\"max\":{d:.1},\"default\":{d:.1},\"two_pass_above\":1.0,\"cost_note\":\"guidance above 1 runs two passes per step (~2x time)\"}}," ++
                "\"sizes\":{{\"multiple\":{d},\"min_side\":{d},\"max_side\":{d},\"max_pixels\":{d},\"max_pixels_now\":{d},\"max_pixels_now_edit\":{d},\"max_ratio\":{d:.1}," ++
                "\"default\":{{\"w\":{d},\"h\":{d}}},\"presets\":[",
            .{
                b.meta.prompt_format.asStr(),
                b.meta.supports_rgba,
                b.meta.supports_denoise,
                b.meta.supports_lora,
                image_gen.schedule.acceleration_min_safe_steps,
                b.meta.steps.default,
                b.meta.steps.min,
                b.meta.steps.max,
                b.meta.steps.default,
                b.meta.guidance.min,
                b.meta.guidance.max,
                b.meta.guidance.default,
                b.meta.sizes.multiple,
                b.meta.sizes.min_side,
                b.meta.sizes.max_side,
                b.meta.sizes.max_pixels,
                b.maxPixelsNow(),
                b.maxPixelsNowEdit(),
                b.meta.sizes.max_ratio,
                b.meta.sizes.default_w,
                b.meta.sizes.default_h,
            },
        );
        for (b.meta.sizes.presets, 0..) |p, pi| {
            if (pi > 0) try out.append(gpa, ',');
            try out.print(gpa, "{{\"aspect\":\"{s}\",\"w\":{d},\"h\":{d},\"tier\":\"{s}\"}}", .{ p.aspect, p.w, p.h, p.tier });
        }
        try out.appendSlice(gpa, "]}}");
    }
    try out.appendSlice(gpa, "]}}\n");
    return try out.toOwnedSlice(gpa);
}

/// Handles `GET /v1/capabilities` returning structured LLM/Vision, Audio, and Image capabilities (`#111`).
pub fn handleCapabilities(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    config: Config,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    var caps = backend.capabilities();
    const can_vqa = backend.hasVision() and caps.vqa_score and (backend.hasScoreVisionHook() or backend.qwen4Tokenizer() != null);
    caps.vqa_score = can_vqa;
    caps.vqa_score_batch = can_vqa and caps.vqa_score_batch;
    const body = try formatCapabilitiesJsonWithCaps(
        gpa,
        io,
        backend.modelName(),
        backend.maxContext(),
        caps,
        backend.telemetry(),
        config,
    );
    defer gpa.free(body);
    try req.respond(body, .{ .status = .ok, .extra_headers = &transport.json_headers });
}

/// Handles `GET`/`POST /v1/vram/budget` for elastic MoE VRAM inspection and resizing (`#126`).
pub fn handleVramBudget(
    gpa: Allocator,
    backend: LlmBackend,
    req: *std.http.Server.Request,
    method: std.http.Method,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (method == .GET) {
        if (backend.elasticStatus()) |st| {
            var sfa = transport.StackFallback(1024).init(gpa);
            const a = sfa.allocator();
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            try out.print(
                a,
                "{{\"enabled\":true,\"vram_moe_mib\":{d},\"host_mirror_mib\":{d},\"allocated_slabs\":{d},\"max_slabs\":{d}," ++
                    "\"resident_experts\":{d},\"total_experts\":{d},\"policy\":\"{s}\",\"active_policy\":\"{s}\"," ++
                    "\"hit_rate\":{d:.4},\"total_hits\":{d},\"total_misses\":{d},\"total_promotions\":{d}," ++
                    "\"vram_ceiling_mib\":{d},\"vram_used_mib\":{d}",
                .{
                    st.vram_moe_mib,
                    st.host_mirror_mib,
                    st.allocated_slabs,
                    st.max_slabs,
                    st.resident_experts,
                    st.total_experts,
                    st.policy.asStr(),
                    st.active_policy.asStr(),
                    st.hit_rate,
                    st.total_hits,
                    st.total_misses,
                    st.total_promotions,
                    st.vram_ceiling_mib,
                    st.vram_used_mib,
                },
            );
            if (st.vram_breakdown) |vb| {
                try out.print(a, ",\"dense_mib\":{d},\"kv_dsa_mib\":{d}", .{ vb.dense_mib, vb.kv_dsa_mib });
            }
            try out.appendSlice(a, "}\n");
            try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
        } else {
            try req.respond("{\"enabled\":false}\n", .{ .status = .ok, .extra_headers = &transport.control_json_headers });
        }
        return;
    }

    if (method == .POST) {
        const body = (try transport.readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(openai.VramBudgetRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try transport.respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        defer parsed.deinit();
        const p = parsed.value;

        var pol: ?elastic_moe.Policy = null;
        if (p.policy) |raw_pol| {
            pol = elastic_moe.Policy.parse(raw_pol) orelse {
                try transport.respondControlError(req, .bad_request, "invalid policy (expected auto|wtinylfu|decay_lfu|lru|pinned)");
                return;
            };
        }

        const br = backend.resizeElastic(.{
            .moe_vram_mib = p.moe_vram_mib,
            .free_mib = p.free_mib,
            .vram_ceiling_mib = p.vram_ceiling_mib,
            .auto_vram = p.auto_vram,
            .policy = pol,
            .sync_hydrate = p.sync_hydrate orelse false,
        }) catch |err| switch (err) {
            error.ElasticVramNotEnabled => {
                try transport.respondControlError(req, .bad_request, "server was built without -Delastic-vram=true");
                return;
            },
            error.ResizeFailed => {
                try transport.respondControlError(req, .internal_server_error, "failed to resize VRAM budget");
                return;
            },
        };

        var buf: [512]u8 = undefined;
        const resp_body = std.mem.print(
            &buf,
            "{{\"target_moe_mib\":{d},\"actual_moe_mib\":{d},\"allocated_slabs\":{d},\"resident_experts\":{d},\"elapsed_ms\":{d:.2},\"policy\":\"{s}\",\"auto_vram\":{},\"vram_ceiling_mib\":{d},\"vram_used_mib\":{d}}}\n",
            .{ br.target_moe_mib, br.actual_moe_mib, br.allocated_slabs, br.resident_experts, br.elapsed_ms, br.policy.asStr(), br.auto_vram, br.vram_ceiling_mib, br.vram_used_mib },
        ) catch "{}\n";
        try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
        return;
    }

    try transport.respondControlError(req, .method_not_allowed, "use GET or POST");
}

/// Formats a `VramArbiter v2` `StatusSnapshot` as JSON for `/v1/vram/*` (`#88`, `#174`).
pub const renderVramStatusJson = vram_events.renderVramStatusJson;

/// Handles `GET /v1/vram/status` returning the unified `VramArbiter v2` snapshot (`#88`, `#126`).
pub fn handleVramStatus(
    gpa: Allocator,
    backend: LlmBackend,
    req: *std.http.Server.Request,
    method: std.http.Method,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    if (method != .GET) {
        try transport.respondControlError(req, .method_not_allowed, "use GET");
        return;
    }
    const st = backend.vramStatus() orelse {
        try transport.respondControlError(req, .bad_request, "VRAM status API requires a VramArbiter-enabled backend");
        return;
    };
    const body = try renderVramStatusJson(gpa, st);
    defer gpa.free(body);
    try req.respond(body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
}

/// Handles `POST /v1/vram/policy` for bounds, presets, per-resource modes, preload, and evict (`#88`, `#126`).
pub fn handleVramPolicy(
    gpa: Allocator,
    backend: LlmBackend,
    req: *std.http.Server.Request,
    method: std.http.Method,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (method != .POST) {
        try transport.respondControlError(req, .method_not_allowed, "use POST");
        return;
    }
    const body = (try transport.readBodyOr413(gpa, req, true)) orelse return;
    defer gpa.free(body);
    const parsed = std.json.parseFromSlice(openai.VramPolicyRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
        try transport.respondControlError(req, .bad_request, "invalid JSON payload");
        return;
    };
    defer parsed.deinit();
    const p = parsed.value;

    if (p.preset) |pr| {
        const valid = std.mem.eql(u8, pr, "auto") or std.mem.eql(u8, pr, "voice") or
            std.mem.eql(u8, pr, "code") or std.mem.eql(u8, pr, "image");
        if (!valid) {
            try transport.respondControlError(req, .bad_request, "invalid preset (expected auto|voice|code|image)");
            return;
        }
    }

    var mode_buf: [vram_arbiter.ResourceId.count]hub_mod.ModeUpdate = undefined;
    var mode_len: usize = 0;
    if (p.modes) |mv| {
        if (mv != .object) {
            try transport.respondControlError(req, .bad_request, "modes must be a JSON object");
            return;
        }
        var it = mv.object.iterator();
        while (it.next()) |kv| {
            if (mode_len >= mode_buf.len) break;
            const res = vram_arbiter.ResourceId.parse(kv.key_ptr.*) orelse {
                try transport.respondControlError(req, .bad_request, "unknown resource name in modes");
                return;
            };
            if (kv.value_ptr.* != .string) {
                try transport.respondControlError(req, .bad_request, "resource mode must be a string (auto|pinned|ephemeral|off)");
                return;
            }
            const mode = vram_arbiter.ResourceMode.parse(kv.value_ptr.string) orelse {
                try transport.respondControlError(req, .bad_request, "invalid resource mode (expected auto|pinned|ephemeral|off)");
                return;
            };
            mode_buf[mode_len] = .{ .res = res, .mode = mode };
            mode_len += 1;
        }
    }

    var preload_buf: [vram_arbiter.ResourceId.count]vram_arbiter.ResourceId = undefined;
    var preload_len: usize = 0;
    if (p.preload) |pl| {
        for (pl) |raw| {
            if (preload_len >= preload_buf.len) break;
            const res = vram_arbiter.ResourceId.parse(raw) orelse {
                try transport.respondControlError(req, .bad_request, "unknown resource name in preload");
                return;
            };
            preload_buf[preload_len] = res;
            preload_len += 1;
        }
    }

    var evict_buf: [vram_arbiter.ResourceId.count]vram_arbiter.ResourceId = undefined;
    var evict_len: usize = 0;
    if (p.evict) |ev| {
        for (ev) |raw| {
            if (evict_len >= evict_buf.len) break;
            const res = vram_arbiter.ResourceId.parse(raw) orelse {
                try transport.respondControlError(req, .bad_request, "unknown resource name in evict");
                return;
            };
            evict_buf[evict_len] = res;
            evict_len += 1;
        }
    }

    const st = backend.applyVramPolicy(.{
        .ceiling_mib = p.ceiling_mib,
        .moe_min_mib = p.moe_min_mib,
        .kv_hot_min_mib = p.kv_hot_min_mib,
        .max_pinned_mib = p.max_pinned_mib,
        .auto_vram = p.auto_vram,
        .preset = p.preset,
        .modes = mode_buf[0..mode_len],
        .preload = preload_buf[0..preload_len],
        .evict = evict_buf[0..evict_len],
    }) orelse {
        try transport.respondControlError(req, .bad_request, "VRAM policy API requires a VramArbiter-enabled backend");
        return;
    };
    const resp = try renderVramStatusJson(gpa, st);
    defer gpa.free(resp);
    try req.respond(resp, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
}

/// Handles `POST /v1/vram/workflows` to declare predictive transition rules or presets (`#88`, `#126`).
pub fn handleVramWorkflows(
    gpa: Allocator,
    backend: LlmBackend,
    req: *std.http.Server.Request,
    method: std.http.Method,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (method != .POST) {
        try transport.respondControlError(req, .method_not_allowed, "use POST");
        return;
    }
    const body = (try transport.readBodyOr413(gpa, req, true)) orelse return;
    defer gpa.free(body);
    const parsed = std.json.parseFromSlice(openai.VramWorkflowsRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
        try transport.respondControlError(req, .bad_request, "invalid JSON payload");
        return;
    };
    defer parsed.deinit();
    const p = parsed.value;

    if (p.preset) |pr| {
        const valid = std.mem.eql(u8, pr, "voice") or std.mem.eql(u8, pr, "image") or std.mem.eql(u8, pr, "vision");
        if (!valid) {
            try transport.respondControlError(req, .bad_request, "invalid workflow preset (expected voice|image|vision)");
            return;
        }
    }

    var rule_buf: [vram_predictor.max_workflow_rules]vram_arbiter.WorkflowRule = undefined;
    var rule_len: usize = 0;
    if (p.rules) |raw_rules| {
        for (raw_rules) |rr| {
            if (rule_len >= rule_buf.len) break;
            const from_res = vram_arbiter.ResourceId.parse(rr.from) orelse {
                try transport.respondControlError(req, .bad_request, "unknown from resource in workflow rule");
                return;
            };
            const ev = vram_arbiter.StageEvent.parse(rr.event) orelse {
                try transport.respondControlError(req, .bad_request, "invalid event in workflow rule (expected start|progress|done)");
                return;
            };
            const act = vram_arbiter.ActionKind.parse(rr.action) orelse {
                try transport.respondControlError(req, .bad_request, "invalid action in workflow rule (expected preload|offload|regrow_moe)");
                return;
            };
            const target_res = vram_arbiter.ResourceId.parse(rr.target) orelse {
                try transport.respondControlError(req, .bad_request, "unknown target resource in workflow rule");
                return;
            };
            const min_prog: f32 = if (rr.min_progress) |mp| @floatCast(std.math.clamp(mp, 0.0, 1.0)) else 0.0;
            const prior: f32 = if (rr.prior) |pr| @floatCast(std.math.clamp(pr, 0.05, 1.0)) else 0.85;
            rule_buf[rule_len] = .{
                .trigger_res = from_res,
                .trigger_event = ev,
                .min_progress = min_prog,
                .action = act,
                .target_res = target_res,
                .prior = prior,
            };
            rule_len += 1;
        }
    }

    const st = backend.applyVramWorkflows(.{
        .preset = p.preset,
        .rules = rule_buf[0..rule_len],
        .replace = p.replace orelse true,
        .reset_learning = p.reset_learning orelse false,
    }) orelse {
        try transport.respondControlError(req, .bad_request, "VRAM workflows API requires a VramArbiter-enabled backend");
        return;
    };
    const resp = try renderVramStatusJson(gpa, st);
    defer gpa.free(resp);
    try req.respond(resp, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
}

/// Handles `/v1/sessions` (list, create, fork, merge, delete).
pub fn handleSessions(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    media_store: ?*media_store_mod.MediaStore,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (method == .GET and std.mem.eql(u8, path, "/v1/sessions")) {
        switch (backend.runControl(.list_sessions) orelse .none) {
            .list => |list| {
                defer gpa.free(list);
                var out: std.ArrayList(u8) = .empty;
                defer out.deinit(gpa);
                try out.appendSlice(gpa, "{\"object\":\"list\",\"data\":[");
                for (list, 0..) |s, i| {
                    if (i > 0) try out.append(gpa, ',');
                    try out.print(gpa, "{{\"id\":{d},\"parent_id\":", .{s.id});
                    if (s.parent_id) |pid| try out.print(gpa, "{d}", .{pid}) else try out.appendSlice(gpa, "null");
                    try out.print(gpa, ",\"token_count\":{d},\"kv_pos\":{d},\"total_pages\":{d},\"shared_pages\":{d},\"private_pages\":{d},\"resident_slot\":", .{
                        s.token_count, s.kv_pos, s.total_pages, s.shared_pages, s.private_pages,
                    });
                    if (s.resident_slot) |sl| try out.print(gpa, "{d}", .{sl}) else try out.appendSlice(gpa, "null");
                    try out.print(gpa, ",\"busy\":{}}}", .{s.busy});
                }
                try out.appendSlice(gpa, "]}\n");
                try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            },
            .err => try transport.respondControlError(req, .internal_server_error, "failed to list sessions"),
            else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/sessions")) {
        var req_arena = std.heap.ArenaAllocator.init(gpa);
        defer req_arena.deinit();
        const ra = req_arena.allocator();

        const body = (try transport.readBodyOr413(ra, req, true)) orelse return;
        const parsed = std.json.parseFromSlice(openai.CreateSessionRequest, ra, body, .{ .ignore_unknown_fields = true }) catch {
            try transport.respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        const p = parsed.value;

        var prompt_ids: []u32 = &.{};
        var raw_images: std.ArrayList(vision.RgbImage) = .empty;
        defer {
            for (raw_images.items) |*img| {
                if (img.pixels.len > 0) img.deinit(gpa);
            }
            raw_images.deinit(gpa);
        }
        if (p.messages) |raw_msgs| {
            if (raw_msgs.len == 0) {
                try transport.respondError(req, .bad_request, "messages must not be empty");
                return;
            }
            var built = openai.buildChatMessagesWithMedia(gpa, io, raw_msgs, &raw_images, media_store) catch |err| switch (err) {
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
                    try transport.respondError(req, .bad_request, "invalid or unsupported image in image_url (supported: neutrino://media/<sha256>, base64 PNG, baseline JPEG, BMP, PPM)");
                    return;
                },
            };
            defer built.deinit(gpa);
            if (raw_images.items.len > 0 and !backend.hasVision()) {
                try transport.respondError(req, .bad_request, "vision input requires starting neutrino-serve with --mmproj <mmproj.gguf>");
                return;
            }
            const effort = openai.resolveReasoningEffort(.{
                .messages = raw_msgs,
                .reasoning_effort = p.reasoning_effort,
                .enable_thinking = p.enable_thinking,
                .chat_template_kwargs = p.chat_template_kwargs,
                .thinking_budget_tokens = p.thinking_budget_tokens,
            }, config.default_reasoning_effort);
            prompt_ids = backend.chatFormat(ra, .{
                .raw_messages = raw_msgs,
                .messages = built.msgs,
                .tools = p.tools,
                .reasoning_effort = effort,
                .add_generation_prompt = false,
            }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ContextExceeded => {
                    try transport.respondError(req, .bad_request, "prompt exceeds max_ctx");
                    return;
                },
                else => {
                    try transport.respondError(req, .bad_request, "failed to tokenize messages");
                    return;
                },
            };
        } else if (p.prompt) |raw_prompt| {
            prompt_ids = backend.encodeText(ra, raw_prompt, true) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ContextExceeded => {
                    try transport.respondError(req, .bad_request, "prompt exceeds max_ctx");
                    return;
                },
                else => {
                    try transport.respondError(req, .bad_request, "failed to tokenize prompt");
                    return;
                },
            };
        } else {
            try transport.respondError(req, .bad_request, "either prompt or messages is required");
            return;
        }
        if (prompt_ids.len == 0) {
            try transport.respondError(req, .bad_request, "empty prompt");
            return;
        }

        const no_disk_cache = p.no_disk_cache orelse false;
        if (p.kv_key_id) |kid| {
            if (kid.len > 0 and !l3_cache.crypto.isValidKeyId(kid)) {
                try transport.respondControlError(req, .bad_request, "invalid kv_key_id");
                return;
            }
            if (!no_disk_cache and (p.kv_key_strict orelse false) and kid.len > 0) {
                const have_key = if (config.kv_key_ring) |ring| blk_k: {
                    if (ring.getById(kid)) |rk_val| {
                        var rk = rk_val;
                        rk.wipe();
                        break :blk_k true;
                    }
                    break :blk_k false;
                } else false;
                if (!have_key) {
                    try transport.respondControlError(req, .locked, "kv_key_locked: requested L3 kv_key_id is not loaded");
                    return;
                }
            }
        }

        switch (backend.runControl(.{ .create_session = .{
            .tokens = prompt_ids,
            .raw_images = raw_images.items,
            .no_disk_cache = no_disk_cache,
            .kv_key_id = p.kv_key_id,
        } }) orelse .none) {
            .created => |info| {
                var buf: [384]u8 = undefined;
                const resp_body = std.mem.print(
                    &buf,
                    "{{\"id\":{d},\"token_count\":{d},\"kv_pos\":{d},\"total_pages\":{d},\"shared_pages\":{d},\"private_pages\":{d}}}\n",
                    .{ info.id, info.token_count, info.kv_pos, info.total_pages, info.shared_pages, info.private_pages },
                ) catch "{}\n";
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            },
            .err => |err| {
                if (err == error.VramLimitExceeded) {
                    try transport.respondControlVramTooSmall(req, backend.lastVramShortage());
                } else {
                    try respondSessionError(req, err);
                }
            },
            else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/sessions/merge")) {
        var req_arena = std.heap.ArenaAllocator.init(gpa);
        defer req_arena.deinit();
        const ra = req_arena.allocator();

        const body = (try transport.readBodyOr413(ra, req, true)) orelse return;
        const parsed = std.json.parseFromSlice(openai.MergeSessionsRequest, ra, body, .{ .ignore_unknown_fields = true }) catch {
            try transport.respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        if (parsed.value.session_ids.len == 0) {
            try transport.respondError(req, .bad_request, "session_ids must not be empty");
            return;
        }
        var sep_ids: []u32 = &.{};
        if (parsed.value.separator) |sep| {
            if (sep.len > 0) {
                sep_ids = backend.encodeText(ra, sep, false) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {
                        try transport.respondError(req, .bad_request, "failed to tokenize separator");
                        return;
                    },
                };
            }
        }
        switch (backend.runControl(.{ .merge_sessions = .{ .ids = parsed.value.session_ids, .sep = sep_ids } }) orelse .none) {
            .merged => |mr| {
                var buf: [384]u8 = undefined;
                const resp_body = std.mem.print(
                    &buf,
                    "{{\"id\":{d},\"base_session_id\":{d},\"token_count\":{d},\"reused_tokens\":{d},\"replayed_tokens\":{d},\"merge_ms\":{d:.3}}}\n",
                    .{ mr.id, mr.base_session_id, mr.token_count, mr.reused_tokens, mr.replayed_tokens, mr.merge_ms },
                ) catch "{}\n";
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            },
            .err => |err| {
                if (err == error.VramLimitExceeded) {
                    try transport.respondControlVramTooSmall(req, backend.lastVramShortage());
                } else {
                    try respondSessionError(req, err);
                }
            },
            else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    if (std.mem.startsWith(u8, path, "/v1/sessions/")) {
        const rest = path["/v1/sessions/".len..];
        if (method == .POST and std.mem.endsWith(u8, rest, "/fork")) {
            const id_str = rest[0 .. rest.len - "/fork".len];
            const sid = std.fmt.parseInt(scheduler.SessionId, id_str, 10) catch {
                try transport.respondControlError(req, .bad_request, "invalid session id");
                return;
            };
            switch (backend.runControl(.{ .fork_session = sid }) orelse .none) {
                .forked => |fr| {
                    var buf: [384]u8 = undefined;
                    const resp_body = std.mem.print(
                        &buf,
                        "{{\"id\":{d},\"parent_id\":{d},\"token_count\":{d},\"shared_pages\":{d},\"private_pages\":{d},\"fork_us\":{d:.1},\"in_vram\":{}}}\n",
                        .{ fr.id, fr.parent_id, fr.token_count, fr.shared_pages, fr.private_pages, fr.fork_us, fr.in_vram },
                    ) catch "{}\n";
                    try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
                },
                .err => |err| {
                    if (err == error.VramLimitExceeded) {
                        try transport.respondControlVramTooSmall(req, backend.lastVramShortage());
                    } else {
                        try respondSessionError(req, err);
                    }
                },
                else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
            }
            return;
        }
        if (method == .DELETE) {
            const sid = std.fmt.parseInt(scheduler.SessionId, rest, 10) catch {
                try transport.respondControlError(req, .bad_request, "invalid session id");
                return;
            };
            switch (backend.runControl(.{ .delete_session = sid }) orelse .none) {
                .deleted => {
                    var buf: [128]u8 = undefined;
                    const resp_body = std.mem.print(&buf, "{{\"deleted\":true,\"id\":{d}}}\n", .{sid}) catch "{\"deleted\":true}\n";
                    try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
                },
                .err => |err| {
                    if (err == error.VramLimitExceeded) {
                        try transport.respondControlVramTooSmall(req, backend.lastVramShortage());
                    } else {
                        try respondSessionError(req, err);
                    }
                },
                else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
            }
            return;
        }
    }

    try transport.respondError(req, .not_found, "unknown sessions endpoint");
}

/// Extracts `?key_id=<value>` from an HTTP query string (`#160`).
fn extractQueryKeyId(query: []const u8) ?[]const u8 {
    if (query.len == 0) return null;
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        if (std.mem.startsWith(u8, pair, "key_id=")) {
            const val = pair["key_id=".len..];
            if (val.len > 0) return val;
        }
    }
    return null;
}

/// Handles `/v1/cache` (stats, namespace eviction, namespace pinning, L3 encryption keys `#160`).
pub fn handleCache(
    gpa: Allocator,
    backend: LlmBackend,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    query: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (std.mem.eql(u8, path, "/v1/cache/key")) {
        const ring = config.kv_key_ring orelse {
            try transport.respondControlError(req, .service_unavailable, "L3 key ring not configured");
            return;
        };
        if (method == .GET) {
            var id_slices: [l3_cache.crypto.max_keys][]const u8 = undefined;
            var str_buf: [l3_cache.crypto.max_keys * l3_cache.crypto.max_key_id_len]u8 = undefined;
            const st = ring.status(&id_slices, &str_buf);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpa);
            try out.print(gpa, "{{\"kv_encryption\":true,\"require_key\":{},\"keys_loaded\":{d},\"key_ids\":[", .{
                st.require_key,
                st.keys_loaded,
            });
            for (st.key_ids, 0..) |kid, i| {
                if (i > 0) try out.append(gpa, ',');
                try openai.appendJsonString(gpa, &out, kid);
            }
            try out.appendSlice(gpa, "]}\n");
            try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            return;
        }
        if (method == .POST) {
            const body = (try transport.readBodyOr413(gpa, req, true)) orelse return;
            defer {
                std.crypto.secureZero(u8, body);
                gpa.free(body);
            }
            const parsed = std.json.parseFromSlice(openai.CacheKeyRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
                try transport.respondControlError(req, .bad_request, "invalid JSON payload");
                return;
            };
            defer parsed.deinit();

            const kid = parsed.value.key_id orelse l3_cache.crypto.default_key_id;
            if (!l3_cache.crypto.isValidKeyId(kid)) {
                try transport.respondControlError(req, .bad_request, "invalid key_id (expected 1..64 ASCII [a-zA-Z0-9._:-])");
                return;
            }
            var raw_key = l3_cache.crypto.decodeKeyBase64(parsed.value.key_b64) catch {
                try transport.respondControlError(req, .bad_request, "invalid key_b64 (expected base64-encoded 32-byte key)");
                return;
            };
            defer std.crypto.secureZero(u8, &raw_key);

            const set_res = ring.setKey(kid, &raw_key) catch |err| switch (err) {
                error.KeyRingFull => {
                    try transport.respondControlError(req, .conflict, "key ring capacity reached");
                    return;
                },
                else => {
                    try transport.respondControlError(req, .bad_request, "failed to register key");
                    return;
                },
            };
            const indexed: u32 = switch (backend.runControl(.{ .unlock_cache_key = set_res.key_id_hash }) orelse .none) {
                .cache_key_unlocked => |n| n,
                else => 0,
            };

            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpa);
            try out.appendSlice(gpa, "{\"status\":\"unlocked\",\"key_id\":");
            try openai.appendJsonString(gpa, &out, kid);
            try out.print(gpa, ",\"keys_loaded\":{d},\"indexed_entries\":{d}}}\n", .{ set_res.keys_loaded, indexed });
            try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            return;
        }
        if (method == .DELETE) {
            const opt_kid = extractQueryKeyId(query);
            if (opt_kid) |kid| {
                if (!l3_cache.crypto.isValidKeyId(kid)) {
                    try transport.respondControlError(req, .bad_request, "invalid key_id query parameter");
                    return;
                }
            }
            const rem = ring.removeKey(opt_kid);
            const dropped: u32 = switch (backend.runControl(.{ .lock_cache_key = rem.key_id_hash }) orelse .none) {
                .cache_key_locked => |n| n,
                else => 0,
            };
            var buf: [192]u8 = undefined;
            const resp = std.mem.print(
                &buf,
                "{{\"status\":\"locked\",\"keys_loaded\":{d},\"entries_dropped\":{d}}}\n",
                .{ rem.keys_loaded, dropped },
            ) catch "{}\n";
            try req.respond(resp, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            return;
        }
        try transport.respondControlError(req, .method_not_allowed, "expected GET, POST, or DELETE /v1/cache/key");
        return;
    }

    if (method == .GET and (std.mem.eql(u8, path, "/v1/cache/stats") or std.mem.eql(u8, path, "/v1/cache"))) {
        switch (backend.runControl(.get_cache_stats) orelse .none) {
            .cache_stats => |cs| {
                const keys_loaded: u32 = if (config.kv_key_ring) |ring| ring.count() else cs.disk.keys_loaded;
                const require_key: bool = if (config.kv_key_ring) |ring| ring.require_key else cs.disk.require_key;
                var buf: [1280]u8 = undefined;
                const resp_body = std.mem.print(
                    &buf,
                    "{{\"radix\":{{\"cached_pages\":{d},\"pinned_pages\":{d},\"checkpoints\":{d},\"checkpoint_bytes\":{d},\"max_checkpoint_bytes\":{d}}}," ++
                        "\"disk\":{{\"enabled\":{},\"blocks\":{d},\"snaps\":{d},\"used_bytes\":{d},\"max_bytes\":{d},\"hits\":{d},\"misses\":{d},\"evictions\":{d},\"bytes_read\":{d},\"bytes_written\":{d},\"pending_writes\":{d},\"encrypted_entries\":{d},\"locked_entries\":{d},\"keys_loaded\":{d},\"require_key\":{}}}}}\n",
                    .{
                        cs.radix.cached_pages,
                        cs.radix.pinned_pages,
                        cs.radix.checkpoints,
                        cs.radix.checkpoint_bytes,
                        cs.radix.max_checkpoint_bytes,
                        cs.disk.enabled,
                        cs.disk.blocks,
                        cs.disk.snaps,
                        cs.disk.used_bytes,
                        cs.disk.max_bytes,
                        cs.disk.hits,
                        cs.disk.misses,
                        cs.disk.evictions,
                        cs.disk.bytes_read,
                        cs.disk.bytes_written,
                        cs.disk.pending_writes,
                        cs.disk.encrypted_entries,
                        cs.disk.locked_entries,
                        keys_loaded,
                        require_key,
                    },
                ) catch "{}\n";
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            },
            else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    if (method == .DELETE and std.mem.startsWith(u8, path, "/v1/cache/namespace/")) {
        const ns = path["/v1/cache/namespace/".len..];
        if (ns.len == 0 or !std.unicode.utf8ValidateSlice(ns)) {
            try transport.respondControlError(req, .bad_request, "invalid or empty namespace");
            return;
        }
        const ns_hash = disk_cache.hashNamespace(ns);
        switch (backend.runControl(.{ .evict_cache_namespace = ns_hash }) orelse .none) {
            .cache_evicted => |ev| {
                var out: std.ArrayList(u8) = .empty;
                defer out.deinit(gpa);
                try out.appendSlice(gpa, "{\"namespace\":");
                try openai.appendJsonString(gpa, &out, ns);
                try out.print(
                    gpa,
                    ",\"ram_pages_freed\":{d},\"ram_checkpoints_freed\":{d},\"ram_bytes_freed\":{d},\"disk_bytes_freed\":{d}}}\n",
                    .{ ev.ram_pages_freed, ev.ram_checkpoints_freed, ev.ram_bytes_freed, ev.disk_bytes_freed },
                );
                try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            },
            else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/cache/pin")) {
        const body = (try transport.readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(openai.CachePinRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try transport.respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        defer parsed.deinit();
        const ns = parsed.value.namespace;
        if (ns.len == 0 or !std.unicode.utf8ValidateSlice(ns)) {
            try transport.respondControlError(req, .bad_request, "namespace must not be empty");
            return;
        }
        const pinned = parsed.value.pinned orelse true;
        const ns_hash = disk_cache.hashNamespace(ns);
        switch (backend.runControl(.{ .pin_cache_namespace = .{ .ns_hash = ns_hash, .pinned = pinned } }) orelse .none) {
            .cache_pinned => |pr| {
                var out: std.ArrayList(u8) = .empty;
                defer out.deinit(gpa);
                try out.appendSlice(gpa, "{\"namespace\":");
                try openai.appendJsonString(gpa, &out, ns);
                try out.print(
                    gpa,
                    ",\"pinned\":{},\"ram_nodes_updated\":{d},\"disk_blocks_updated\":{d}}}\n",
                    .{ pinned, pr.ram_nodes_updated, pr.disk_blocks_updated },
                );
                try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            },
            else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    try transport.respondControlError(req, .not_found, "unknown cache endpoint");
}

fn respondSessionError(
    req: *std.http.Server.Request,
    err: scheduler.Error,
) std.http.Server.Request.ExpectContinueError!void {
    switch (err) {
        error.SessionNotFound => try transport.respondControlError(req, .not_found, "session not found"),
        error.SessionBusy => try transport.respondControlError(req, .conflict, "session is busy or all VRAM slots are active"),
        error.EmptyPrompt => try transport.respondControlError(req, .bad_request, "empty prompt"),
        error.EmptyMerge => try transport.respondControlError(req, .bad_request, "session_ids must not be empty"),
        error.ContextExceeded => try transport.respondControlError(req, .bad_request, "prompt exceeds max_ctx"),
        error.OutOfPages => try transport.respondControlError(req, .service_unavailable, "physical KV page pool exhausted"),
        else => try transport.respondControlError(req, .internal_server_error, "session operation failed"),
    }
}

test "embedded Web UI and metrics HTML are present" {
    try std.testing.expect(std.mem.startsWith(u8, ui_html, "<!doctype html>"));
    try std.testing.expect(std.mem.find(u8, ui_html, "/v1/chat/completions") != null);
    try std.testing.expect(std.mem.startsWith(u8, metrics_html, "<!doctype html>"));
    try std.testing.expect(std.mem.find(u8, metrics_html, "/v1/metrics") != null);
}

test "renderVramStatusJson produces valid JSON covering all 9 atomic resources (#88)" {
    const gpa = std.testing.allocator;
    var arb = vram_arbiter.VramArbiter.init(std.testing.io, 22_000);
    arb.configureAutoVram(true, 23_200, 23_400, 520, 2_000);
    _ = arb.applyPreset("voice");
    const st = arb.statusSnapshot();
    const json = try renderVramStatusJson(gpa, st);
    defer gpa.free(json);

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 23_200), root.get("vram_ceiling_mib").?.integer);
    try std.testing.expectEqual(@as(i64, 23_400), root.get("hard_ceiling_mib").?.integer);
    try std.testing.expect(root.get("auto_vram").?.bool);
    const resources = root.get("resources").?.array.items;
    try std.testing.expectEqual(vram_arbiter.ResourceId.count, resources.len);
    try std.testing.expectEqualStrings("llm.moe", resources[0].object.get("id").?.string);
    try std.testing.expectEqualStrings("pinned", resources[@backingInt(vram_arbiter.ResourceId.audio_tts)].object.get("mode").?.string);
}

test "parseProcMeminfo extracts total and used MiB from Linux /proc/meminfo" {
    const sample =
        \\MemTotal:       65536000 kB
        \\MemFree:        10485760 kB
        \\MemAvailable:   32768000 kB
        \\Buffers:          512000 kB
    ;
    const ram = parseProcMeminfo(sample);
    try std.testing.expectEqual(@as(u64, 64_000), ram.total_mib);
    try std.testing.expectEqual(@as(u64, 32_000), ram.used_mib);

    const empty = parseProcMeminfo("invalid\n");
    try std.testing.expectEqual(@as(u64, 0), empty.total_mib);
    try std.testing.expectEqual(@as(u64, 0), empty.used_mib);
}

fn dummyCapImageGen(_: *anyopaque, _: Allocator, _: std.Io, _: @import("image_gen").pipeline.GenerateRequest) @import("image_gen").pipeline.Error!@import("image_gen").pipeline.GenerateResult {
    return error.InvalidPrompt;
}

test "formatCapabilitiesJson emits valid JSON with dual image models (#111)" {
    const gpa = std.testing.allocator;
    var da: u8 = 0;
    var db: u8 = 1;
    const cfg: Config = .{
        .image_ctx = .{
            .backend = .{
                .ctx = &da,
                .model_name = "qwen-image-2.1-turbo",
                .meta = .{
                    .family = "Qwen-Image-2.1",
                    .prompt_format = .natural_text,
                    .supports_rgba = true,
                    .supports_denoise = true,
                    .supports_lora = true,
                    .default_steps = 6,
                },
                .generateFn = dummyCapImageGen,
            },
            .extra_backends = .{
                .{
                    .ctx = &db,
                    .model_name = "ideogram-4.6",
                    .meta = .{
                        .family = "Ideogram-4.6",
                        .prompt_format = .json_bbox,
                        .supports_rgba = false,
                        .supports_denoise = true,
                        .default_steps = 12,
                    },
                    .generateFn = dummyCapImageGen,
                },
                null,
                null,
            },
        },
    };
    const json = try formatCapabilitiesJson(gpa, "qwen4-35b-a3b", 1_048_576, true, .{
        .max_ctx = 1_048_576,
        .prefill_rows = 1024,
        .vram_used_mib = 18_000,
        .vram_total_mib = 24_576,
        .elastic_enabled = true,
        .vram_ceiling_mib = 22_000,
    }, cfg);
    defer gpa.free(json);

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expect(root.get("llm").?.object.get("vision").?.bool);
    try std.testing.expect(root.get("vision").?.object.get("vqa_score").?.bool);
    try std.testing.expect(root.get("vision").?.object.get("media_refs").?.bool);
    try std.testing.expectEqualStrings("neutrino://media/", root.get("vision").?.object.get("media_uri_prefix").?.string);
    try std.testing.expectEqualStrings("/v1/media", root.get("vision").?.object.get("media_endpoint").?.string);
    const img = root.get("image").?.object;
    try std.testing.expect(img.get("enabled").?.bool);
    try std.testing.expectEqualStrings("qwen-image-2.1-turbo", img.get("default_model").?.string);
    const models = img.get("models").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), models.len);
    try std.testing.expectEqualStrings("natural_text", models[0].object.get("prompt_format").?.string);
    try std.testing.expect(models[0].object.get("supports_rgba").?.bool);
    try std.testing.expect(models[0].object.get("supports_denoise").?.bool);
    try std.testing.expect(models[0].object.get("supports_lora").?.bool);
    try std.testing.expectEqualStrings("json_bbox", models[1].object.get("prompt_format").?.string);
    try std.testing.expect(!models[1].object.get("supports_rgba").?.bool);
    try std.testing.expect(models[1].object.get("supports_denoise").?.bool);
    try std.testing.expect(!models[1].object.get("supports_lora").?.bool);
    // Per-model steps/guidance limits + acceleration_min_steps (#187).
    try std.testing.expectEqual(@as(i64, 10), models[0].object.get("acceleration_min_steps").?.integer);
    const st0 = models[0].object.get("steps").?.object;
    try std.testing.expectEqual(@as(i64, 4), st0.get("min").?.integer);
    try std.testing.expectEqual(@as(i64, 12), st0.get("max").?.integer);
    try std.testing.expectEqual(@as(i64, 8), st0.get("default").?.integer);
    const g0 = models[0].object.get("guidance").?.object;
    try std.testing.expectEqual(@as(f64, 1.0), g0.get("min").?.float);
    try std.testing.expectEqual(@as(f64, 1.0), g0.get("max").?.float);
    try std.testing.expect(g0.get("cost_note").?.string.len > 0);

    // When vision is disabled, `vision.vqa_score` must advertise false (#113).
    const json_no_vis = try formatCapabilitiesJson(gpa, "qwen4-35b-a3b", 1_048_576, false, .{
        .max_ctx = 1_048_576,
        .prefill_rows = 1024,
        .vram_used_mib = 18_000,
        .vram_total_mib = 24_576,
    }, .{});
    defer gpa.free(json_no_vis);
    const parsed_no_vis = try std.json.parseFromSlice(std.json.Value, gpa, json_no_vis, .{});
    defer parsed_no_vis.deinit();
    try std.testing.expect(!parsed_no_vis.value.object.get("vision").?.object.get("vqa_score").?.bool);
}

test "embedded PWA manifest, service worker, PNG icons, and mobile UI are valid" {
    const gpa = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, pwa_manifest, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqualStrings("neutrino", root.get("name").?.string);
    try std.testing.expectEqualStrings("standalone", root.get("display").?.string);
    try std.testing.expectEqualStrings("/", root.get("start_url").?.string);
    try std.testing.expect(root.get("icons").?.array.items.len >= 2);

    const png_magic = "\x89PNG\r\n\x1a\n";
    try std.testing.expect(std.mem.startsWith(u8, pwa_apple_icon, png_magic));
    try std.testing.expect(std.mem.startsWith(u8, pwa_icon_192, png_magic));
    try std.testing.expect(std.mem.startsWith(u8, pwa_icon_512, png_magic));
    try std.testing.expect(std.mem.find(u8, pwa_sw_js, "/v1/") != null);
    try std.testing.expect(std.mem.find(u8, ui_html, "/manifest.webmanifest") != null);
    try std.testing.expect(std.mem.find(u8, ui_html, "/apple-touch-icon.png") != null);
    try std.testing.expect(std.mem.find(u8, ui_html, "viewport-fit=cover") != null);
    try std.testing.expect(std.mem.find(u8, ui_html, "/v1/models/load") != null);
    try std.testing.expect(std.mem.find(u8, ui_html, "/v1/images/generations") != null);
}
