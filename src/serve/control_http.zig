//! Control-plane, telemetry, and Web UI HTTP handlers extracted from `http.zig` (`#89`):
//! `/`, `/metrics`, `/v1/metrics`, `/health`, `/v1/models`, `/v1/vram/budget`,
//! `/v1/sessions*`, and `/v1/cache*`.

const std = @import("std");
const builtin = @import("builtin");
const vision = @import("vision");
const scheduler = @import("scheduler.zig");
const elastic_moe = @import("elastic_moe.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const vram_predictor = @import("vram_predictor.zig");
const disk_cache = @import("disk_cache.zig");
const tool_call = @import("tool_call.zig");
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const hub_mod = @import("hub.zig");
const transport = @import("http_transport.zig");

const Allocator = std.mem.Allocator;
const Config = hub_mod.Config;
const TelemetrySnapshot = hub_mod.TelemetrySnapshot;

/// Embedded zero-dependency single-file Web UI served on `GET /`.
pub const ui_html: []const u8 = @embedFile("ui.html");

/// Embedded live metrics dashboard served on `GET /metrics`.
pub const metrics_html: []const u8 = @embedFile("metrics.html");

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
pub fn serverSnapshotFromTelemetry(active_model: []const u8, t: TelemetrySnapshot) metrics.ServerSnapshot {
    return .{
        .model = active_model,
        .max_ctx = t.max_ctx,
        .prefill_rows = t.prefill_rows,
        .vram_used_mib = t.vram_used_mib,
        .vram_total_mib = t.vram_total_mib,
        .active_slots = @intCast(t.active_slots),
        .max_slots = @intCast(t.max_slots),
        .queued_requests = @intCast(t.queued_requests),
        .kv_used_tokens = t.kv_used_tokens,
        .kv_total_tokens = t.kv_total_tokens,
        .shared_prefix_pages = @intCast(t.shared_prefix_pages),
        .aggregate_decode_tps = t.aggregate_decode_tps,
        .aggregate_prefill_tps = t.aggregate_prefill_tps,
        .elastic_enabled = t.elastic_enabled,
        .auto_vram = t.auto_vram,
        .moe_vram_mib = t.moe_vram_mib,
        .moe_resident_pct = t.moe_resident_pct,
        .moe_hit_rate = t.moe_hit_rate,
        .moe_policy = t.moe_policy.asStr(),
        .aux_vram_mib = t.aux.total_aux_vram_mib,
        .aux_pinned_mib = t.aux.total_aux_pinned_mib,
        .prefetch_hits = t.aux.prefetch_hits,
        .prefetch_wasted = t.aux.prefetch_wasted,
        .vram_breakdown = t.vram_breakdown,
    };
}

/// System host RAM sample in MiB (`MemTotal` and `MemTotal - MemAvailable`).
pub const SystemRamMib = struct {
    used_mib: u64 = 0,
    total_mib: u64 = 0,
};

/// Parses Linux `/proc/meminfo` bytes into total and used MiB (`MemTotal - MemAvailable`),
/// matching `free`/`htop`/`btop` accounting so reclaimable page cache is not counted as used.
pub fn parseProcMeminfo(raw: []const u8) SystemRamMib {
    var total_kib: ?u64 = null;
    var avail_kib: ?u64 = null;
    var free_kib: ?u64 = null;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemTotal:")) {
            total_kib = parseMeminfoKib(line["MemTotal:".len..]);
        } else if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            avail_kib = parseMeminfoKib(line["MemAvailable:".len..]);
        } else if (std.mem.startsWith(u8, line, "MemFree:")) {
            free_kib = parseMeminfoKib(line["MemFree:".len..]);
        }
        if (total_kib != null and avail_kib != null) break;
    }
    const tot = total_kib orelse return .{};
    const av = avail_kib orelse free_kib orelse 0;
    return .{
        .total_mib = tot >> 10,
        .used_mib = (tot -| av) >> 10,
    };
}

fn parseMeminfoKib(rest: []const u8) ?u64 {
    const trimmed = std.mem.trimStart(u8, rest, " \t");
    var end: usize = 0;
    while (end < trimmed.len and trimmed[end] >= '0' and trimmed[end] <= '9') : (end += 1) {}
    if (end == 0) return null;
    return std.fmt.parseInt(u64, trimmed[0..end], 10) catch null;
}

fn readSystemRamMib(io: std.Io) SystemRamMib {
    if (comptime builtin.os.tag != .linux) return .{};
    const file = std.Io.Dir.openFileAbsolute(io, "/proc/meminfo", .{}) catch return .{};
    defer file.close(io);
    var buf: [2048]u8 = undefined;
    var reader = file.readerStreaming(io, &.{});
    var filled: usize = 0;
    while (filled < buf.len) {
        var slices = [_][]u8{buf[filled..]};
        const n = reader.interface.readVec(&slices) catch break;
        if (n == 0) break;
        filled += n;
    }
    return parseProcMeminfo(buf[0..filled]);
}

/// Handles `GET /health` with VRAM, Host RAM, elastic MoE, KV, and `VramArbiter` auxiliary status.
pub fn handleHealth(
    gpa: Allocator,
    io: std.Io,
    backend: anytype,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    const active_model = backend.modelName();
    const t = backend.telemetry();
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
            "\"elastic_enabled\":{},\"auto_vram\":{},\"vram_ceiling_mib\":{d},\"moe_vram_mib\":{d},\"moe_host_mib\":{d}," ++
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

/// Handles `GET /v1/models` returning OpenAI-compatible model metadata.
pub fn handleModels(
    gpa: Allocator,
    backend: anytype,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    const active_model = backend.modelName();
    const has_vis = backend.hasVision();
    const input_json = if (has_vis) "[\"text\",\"image\"]" else "[\"text\"]";
    var sfa = transport.StackFallback(1024).init(gpa);
    const a = sfa.allocator();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"object\":\"list\",\"data\":[{\"id\":");
    try openai.appendJsonString(a, &out, active_model);
    try out.print(
        a,
        ",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"neutrino\",\"max_model_len\":{d},\"input\":{s},\"capabilities\":{{\"vision\":{}}}}}]}}\n",
        .{ backend.maxContext(), input_json, has_vis },
    );
    try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.json_headers });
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
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"llm\":{\"model\":");
    try openai.appendJsonString(gpa, &out, active_model);
    try out.print(
        gpa,
        ",\"max_ctx\":{d},\"vision\":{},\"elastic_vram\":{},\"vram_ceiling_mib\":{d}",
        .{
            max_ctx,
            has_vision,
            t.elastic_enabled,
            t.vram_ceiling_mib,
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
            "\"vision\":{{\"vqa_score\":{}}}," ++
            "\"image\":{{",
        .{
            config.audio_ctx.stt != null,
            config.audio_ctx.tts != null,
            config.audio_ctx.decide != null,
            has_vision,
        },
    );
    var img_buf: [@import("image_http.zig").max_image_backends]@import("image_gen").ImageGenBackend = undefined;
    const img_backends = config.image_ctx.listBackends(&img_buf);
    try out.print(gpa, "\"enabled\":{},\"default_model\":", .{img_backends.len > 0});
    if (img_backends.len > 0) {
        try openai.appendJsonString(gpa, &out, img_backends[0].model_name);
    } else {
        try out.appendSlice(gpa, "null");
    }
    try out.appendSlice(gpa, ",\"models\":[");
    for (img_backends, 0..) |b, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, "{\"id\":");
        try openai.appendJsonString(gpa, &out, b.model_name);
        try out.appendSlice(gpa, ",\"family\":");
        try openai.appendJsonString(gpa, &out, b.meta.family);
        try out.print(
            gpa,
            ",\"modes\":[\"generate\",\"edit\"],\"prompt_format\":\"{s}\"," ++
                "\"supports_rgba\":{},\"supports_denoise\":{}," ++
                "\"supports_acceleration\":[\"dicache\",\"taylorseer\"],\"default_steps\":{d}}}",
            .{
                b.meta.prompt_format.asStr(),
                b.meta.supports_rgba,
                b.meta.supports_denoise,
                b.meta.default_steps,
            },
        );
    }
    try out.appendSlice(gpa, "]}}\n");
    return try out.toOwnedSlice(gpa);
}

/// Handles `GET /v1/capabilities` returning structured LLM/Vision, Audio, and Image capabilities (`#111`).
pub fn handleCapabilities(
    gpa: Allocator,
    backend: anytype,
    config: Config,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    const body = try formatCapabilitiesJson(
        gpa,
        backend.modelName(),
        backend.maxContext(),
        backend.hasVision(),
        backend.telemetry(),
        config,
    );
    defer gpa.free(body);
    try req.respond(body, .{ .status = .ok, .extra_headers = &transport.json_headers });
}

/// Handles `GET`/`POST /v1/vram/budget` for elastic MoE VRAM inspection and resizing.
pub fn handleVramBudget(
    gpa: Allocator,
    backend: anytype,
    req: *std.http.Server.Request,
    method: std.http.Method,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const hub = backend.multiHub();

    if (method == .GET) {
        switch (hub.runControl(.get_vram_budget)) {
            .vram_stats => |maybe_st| {
                if (maybe_st) |st| {
                    var buf: [512]u8 = undefined;
                    const body = std.mem.print(
                        &buf,
                        "{{\"enabled\":true,\"vram_moe_mib\":{d},\"host_mirror_mib\":{d},\"allocated_slabs\":{d},\"max_slabs\":{d}," ++
                            "\"resident_experts\":{d},\"total_experts\":{d},\"policy\":\"{s}\",\"active_policy\":\"{s}\"," ++
                            "\"hit_rate\":{d:.4},\"total_hits\":{d},\"total_misses\":{d},\"total_promotions\":{d}}}\n",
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
                        },
                    ) catch "{\"enabled\":true}\n";
                    try req.respond(body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
                } else {
                    try req.respond("{\"enabled\":false}\n", .{ .status = .ok, .extra_headers = &transport.control_json_headers });
                }
            },
            else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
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

        const max_moe_mib: u64 = elastic_moe.host_mirror_bytes >> 20;
        const target_moe_mib: ?u64 = if (p.moe_vram_mib) |m|
            m
        else if (p.free_mib) |f|
            (if (f >= max_moe_mib) 0 else max_moe_mib - f)
        else
            null;

        var pol: ?elastic_moe.Policy = null;
        if (p.policy) |raw_pol| {
            pol = elastic_moe.Policy.parse(raw_pol) orelse {
                try transport.respondControlError(req, .bad_request, "invalid policy (expected auto|wtinylfu|decay_lfu|lru|pinned)");
                return;
            };
        }

        switch (hub.runControl(.{ .set_vram_budget = .{
            .target_moe_mib = target_moe_mib,
            .vram_ceiling_mib = p.vram_ceiling_mib,
            .auto_vram = p.auto_vram,
            .policy = pol,
            .sync_hydrate = p.sync_hydrate orelse false,
        } })) {
            .vram_budget => |br| {
                const snap = hub.snapshotTelemetry();
                var buf: [512]u8 = undefined;
                const resp_body = std.mem.print(
                    &buf,
                    "{{\"target_moe_mib\":{d},\"actual_moe_mib\":{d},\"allocated_slabs\":{d},\"resident_experts\":{d},\"elapsed_ms\":{d:.2},\"policy\":\"{s}\",\"auto_vram\":{},\"vram_ceiling_mib\":{d},\"vram_used_mib\":{d}}}\n",
                    .{ br.target_moe_mib, br.actual_moe_mib, br.allocated_slabs, br.resident_experts, br.elapsed_ms, br.policy.asStr(), snap.auto_vram, snap.vram_ceiling_mib, snap.vram_used_mib },
                ) catch "{}\n";
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            },
            .err => |err| switch (err) {
                error.ElasticVramNotEnabled => try transport.respondControlError(req, .bad_request, "server was built without -Delastic-vram=true"),
                else => try transport.respondControlError(req, .internal_server_error, "failed to resize VRAM budget"),
            },
            else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    try transport.respondControlError(req, .method_not_allowed, "use GET or POST");
}

/// Formats a `VramArbiter v2` `StatusSnapshot` as JSON for `/v1/vram/*` (`#88`).
pub fn renderVramStatusJson(gpa: Allocator, st: vram_arbiter.StatusSnapshot) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(
        gpa,
        "{{\"card_used_mib\":{d},\"card_total_mib\":{d},\"vram_ceiling_mib\":{d},\"hard_ceiling_mib\":{d}," ++
            "\"auto_vram\":{},\"moe_vram_mib\":{d},\"moe_max_mib\":{d},\"moe_min_mib\":{d},\"moe_hit_rate\":{d:.4}," ++
            "\"kv_hot_mib\":{d},\"kv_hot_min_mib\":{d},\"total_aux_vram_mib\":{d},\"total_pinned_mib\":{d}," ++
            "\"max_pinned_mib\":{d},\"prefetch_hits\":{d},\"prefetch_wasted\":{d},\"workflow_rules\":{d},\"resources\":[",
        .{
            st.card_used_mib,
            st.card_total_mib,
            st.vram_ceiling_mib,
            st.hard_ceiling_mib,
            st.auto_vram_enabled,
            st.moe_vram_mib,
            st.moe_max_mib,
            st.moe_min_mib,
            st.moe_hit_rate,
            st.kv_hot_mib,
            st.kv_hot_min_mib,
            st.total_aux_vram_mib,
            st.total_pinned_mib,
            st.max_pinned_mib,
            st.prefetch_hits,
            st.prefetch_wasted,
            st.workflow_rules,
        },
    );
    for (st.resources, 0..) |r, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try out.print(
            gpa,
            "{{\"id\":\"{s}\",\"registered\":{},\"state\":\"{s}\",\"mode\":\"{s}\"," ++
                "\"vram_mib\":{d},\"pinned_mib\":{d},\"idle_ttl_ms\":{d}," ++
                "\"active_leases\":{d},\"reloads\":{d},\"evictions\":{d},\"gdsf_score\":{d:.3}}}",
            .{
                r.id.asStr(),
                r.registered,
                r.state.asStr(),
                r.mode.asStr(),
                r.vram_bytes >> 20,
                r.pinned_bytes >> 20,
                r.idle_ttl_ms,
                r.active_leases,
                r.total_reloads,
                r.total_evictions,
                r.gdsf_score,
            },
        );
    }
    try out.appendSlice(gpa, "]}\n");
    return out.toOwnedSlice(gpa);
}

/// Handles `GET /v1/vram/status` returning the unified `VramArbiter v2` snapshot (`#88`).
pub fn handleVramStatus(
    gpa: Allocator,
    backend: anytype,
    req: *std.http.Server.Request,
    method: std.http.Method,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    if (method != .GET) {
        try transport.respondControlError(req, .method_not_allowed, "use GET");
        return;
    }
    const hub = backend.multiHub();
    switch (hub.runControl(.get_vram_status)) {
        .vram_status => |st| {
            const body = try renderVramStatusJson(gpa, st);
            defer gpa.free(body);
            try req.respond(body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
        },
        else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
    }
}

/// Handles `POST /v1/vram/policy` for bounds, presets, per-resource modes, preload, and evict (`#88`).
pub fn handleVramPolicy(
    gpa: Allocator,
    backend: anytype,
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

    const hub = backend.multiHub();
    switch (hub.runControl(.{ .set_vram_policy = .{
        .ceiling_mib = p.ceiling_mib,
        .moe_min_mib = p.moe_min_mib,
        .kv_hot_min_mib = p.kv_hot_min_mib,
        .max_pinned_mib = p.max_pinned_mib,
        .auto_vram = p.auto_vram,
        .preset = p.preset,
        .modes = mode_buf[0..mode_len],
        .preload = preload_buf[0..preload_len],
        .evict = evict_buf[0..evict_len],
    } })) {
        .vram_status => |st| {
            const resp = try renderVramStatusJson(gpa, st);
            defer gpa.free(resp);
            try req.respond(resp, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
        },
        else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
    }
}

/// Handles `POST /v1/vram/workflows` to declare predictive transition rules or presets (`#88`).
pub fn handleVramWorkflows(
    gpa: Allocator,
    backend: anytype,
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

    const hub = backend.multiHub();
    switch (hub.runControl(.{ .set_vram_workflows = .{
        .preset = p.preset,
        .rules = rule_buf[0..rule_len],
        .replace = p.replace orelse true,
        .reset_learning = p.reset_learning orelse false,
    } })) {
        .vram_status => |st| {
            const resp = try renderVramStatusJson(gpa, st);
            defer gpa.free(resp);
            try req.respond(resp, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
        },
        else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
    }
}

/// Handles `/v1/sessions` (list, create, fork, merge, delete).
pub fn handleSessions(
    gpa: Allocator,
    backend: anytype,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const hub = backend.multiHub();

    if (method == .GET and std.mem.eql(u8, path, "/v1/sessions")) {
        switch (hub.runControl(.list_sessions)) {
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
        const body = (try transport.readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(openai.CreateSessionRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try transport.respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        defer parsed.deinit();
        const p = parsed.value;

        var prompt_ids: []u32 = &.{};
        defer if (prompt_ids.len > 0) gpa.free(prompt_ids);
        var raw_images: std.ArrayList(vision.RgbImage) = .empty;
        defer {
            for (raw_images.items) |*img| {
                if (img.pixels.len > 0) img.deinit(gpa);
            }
            raw_images.deinit(gpa);
        }
        var tools_block: ?[]u8 = null;
        defer if (tools_block) |tb| gpa.free(tb);
        if (p.tools) |tools| {
            if (tools.len > 0) {
                tools_block = try tool_call.formatToolsSection(gpa, tools);
            }
        }
        if (p.messages) |raw_msgs| {
            if (raw_msgs.len == 0) {
                try transport.respondError(req, .bad_request, "messages must not be empty");
                return;
            }
            var built = openai.buildChatMessages(gpa, raw_msgs, &raw_images) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    try transport.respondError(req, .bad_request, "invalid or unsupported image in image_url (supported: base64 PNG, baseline JPEG, BMP, PPM)");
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
            prompt_ids = backend.tok().encodeChat(gpa, built.msgs, .{
                .reasoning_effort = effort,
                .add_generation_prompt = false,
                .tools_block = tools_block,
            }) catch {
                try transport.respondError(req, .bad_request, "failed to tokenize messages");
                return;
            };
        } else if (p.prompt) |raw_prompt| {
            prompt_ids = backend.tok().encode(gpa, raw_prompt, true) catch {
                try transport.respondError(req, .bad_request, "failed to tokenize prompt");
                return;
            };
        } else {
            try transport.respondError(req, .bad_request, "either prompt or messages is required");
            return;
        }
        if (prompt_ids.len == 0) {
            try transport.respondError(req, .bad_request, "empty prompt");
            return;
        }

        switch (hub.runControl(.{ .create_session = .{
            .tokens = prompt_ids,
            .raw_images = raw_images.items,
        } })) {
            .created => |info| {
                var buf: [384]u8 = undefined;
                const resp_body = std.mem.print(
                    &buf,
                    "{{\"id\":{d},\"token_count\":{d},\"kv_pos\":{d},\"total_pages\":{d},\"shared_pages\":{d},\"private_pages\":{d}}}\n",
                    .{ info.id, info.token_count, info.kv_pos, info.total_pages, info.shared_pages, info.private_pages },
                ) catch "{}\n";
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            },
            .err => |err| try respondSessionError(req, err),
            else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/sessions/merge")) {
        const body = (try transport.readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(openai.MergeSessionsRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try transport.respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        defer parsed.deinit();
        if (parsed.value.session_ids.len == 0) {
            try transport.respondError(req, .bad_request, "session_ids must not be empty");
            return;
        }
        var sep_ids: []u32 = &.{};
        defer if (sep_ids.len > 0) gpa.free(sep_ids);
        if (parsed.value.separator) |sep| {
            if (sep.len > 0) {
                sep_ids = backend.tok().encode(gpa, sep, false) catch {
                    try transport.respondError(req, .bad_request, "failed to tokenize separator");
                    return;
                };
            }
        }
        switch (hub.runControl(.{ .merge_sessions = .{ .ids = parsed.value.session_ids, .sep = sep_ids } })) {
            .merged => |mr| {
                var buf: [384]u8 = undefined;
                const resp_body = std.mem.print(
                    &buf,
                    "{{\"id\":{d},\"base_session_id\":{d},\"token_count\":{d},\"reused_tokens\":{d},\"replayed_tokens\":{d},\"merge_ms\":{d:.3}}}\n",
                    .{ mr.id, mr.base_session_id, mr.token_count, mr.reused_tokens, mr.replayed_tokens, mr.merge_ms },
                ) catch "{}\n";
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            },
            .err => |err| try respondSessionError(req, err),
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
            switch (hub.runControl(.{ .fork_session = sid })) {
                .forked => |fr| {
                    var buf: [384]u8 = undefined;
                    const resp_body = std.mem.print(
                        &buf,
                        "{{\"id\":{d},\"parent_id\":{d},\"token_count\":{d},\"shared_pages\":{d},\"private_pages\":{d},\"fork_us\":{d:.1},\"in_vram\":{}}}\n",
                        .{ fr.id, fr.parent_id, fr.token_count, fr.shared_pages, fr.private_pages, fr.fork_us, fr.in_vram },
                    ) catch "{}\n";
                    try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
                },
                .err => |err| try respondSessionError(req, err),
                else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
            }
            return;
        }
        if (method == .DELETE) {
            const sid = std.fmt.parseInt(scheduler.SessionId, rest, 10) catch {
                try transport.respondControlError(req, .bad_request, "invalid session id");
                return;
            };
            switch (hub.runControl(.{ .delete_session = sid })) {
                .deleted => {
                    var buf: [128]u8 = undefined;
                    const resp_body = std.mem.print(&buf, "{{\"deleted\":true,\"id\":{d}}}\n", .{sid}) catch "{\"deleted\":true}\n";
                    try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
                },
                .err => |err| try respondSessionError(req, err),
                else => try transport.respondControlError(req, .internal_server_error, "unexpected response"),
            }
            return;
        }
    }

    try transport.respondError(req, .not_found, "unknown sessions endpoint");
}

/// Handles `/v1/cache` (stats, namespace eviction, namespace pinning).
pub fn handleCache(
    gpa: Allocator,
    backend: anytype,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const hub = backend.multiHub();

    if (method == .GET and (std.mem.eql(u8, path, "/v1/cache/stats") or std.mem.eql(u8, path, "/v1/cache"))) {
        switch (hub.runControl(.get_cache_stats)) {
            .cache_stats => |cs| {
                var buf: [1024]u8 = undefined;
                const resp_body = std.mem.print(
                    &buf,
                    "{{\"radix\":{{\"cached_pages\":{d},\"pinned_pages\":{d},\"checkpoints\":{d},\"checkpoint_bytes\":{d},\"max_checkpoint_bytes\":{d}}}," ++
                        "\"disk\":{{\"enabled\":{},\"blocks\":{d},\"snaps\":{d},\"used_bytes\":{d},\"max_bytes\":{d},\"hits\":{d},\"misses\":{d},\"evictions\":{d},\"bytes_read\":{d},\"bytes_written\":{d},\"pending_writes\":{d}}}}}\n",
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
        switch (hub.runControl(.{ .evict_cache_namespace = ns_hash })) {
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
        switch (hub.runControl(.{ .pin_cache_namespace = .{ .ns_hash = ns_hash, .pinned = pinned } })) {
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
    const img = root.get("image").?.object;
    try std.testing.expect(img.get("enabled").?.bool);
    try std.testing.expectEqualStrings("qwen-image-2.1-turbo", img.get("default_model").?.string);
    const models = img.get("models").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), models.len);
    try std.testing.expectEqualStrings("natural_text", models[0].object.get("prompt_format").?.string);
    try std.testing.expect(models[0].object.get("supports_rgba").?.bool);
    try std.testing.expect(models[0].object.get("supports_denoise").?.bool);
    try std.testing.expectEqualStrings("json_bbox", models[1].object.get("prompt_format").?.string);
    try std.testing.expect(!models[1].object.get("supports_rgba").?.bool);
    try std.testing.expect(models[1].object.get("supports_denoise").?.bool);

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
