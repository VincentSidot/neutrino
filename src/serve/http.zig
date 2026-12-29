//! Unified OpenAI-compatible HTTP/1.1 + SSE server entry point and request
//! router backed by `LlmBackend` (`#89`, `#126`).
//!
//! Cohesive route/transport modules:
//! - `llm_backend.zig`: thin host-side `LlmBackend` vtable + Qwen4 adapters.
//! - `http_transport.zig`: socket timeouts, Host/Origin/Bearer/CSRF checks,
//!   `readBodyOr413`, JSON/SSE error framing, and shared header tables.
//! - `control_http.zig`: `/`, `/metrics`, `/v1/metrics`, `/health`, `/v1/models`,
//!   `/v1/capabilities`, `/v1/vram/*`, `/v1/sessions*`, and `/v1/cache*`.
//! - `chat_http.zig`: `/v1/chat/completions` and `/v1/completions` (JSON + SSE).
//! - `audio_http.zig`: `/v1/audio/*` (STT, streaming TTS, Jev-Tiny decide).
//! - `image_http.zig`: `/v1/images/*` (Qwen-Image-2.1 & Ideogram 4.6).
//! - `vision_http.zig`: `/v1/vision/score` (native 1-pass `VQAScore`, `#113`).

const std = @import("std");
const log = std.log.scoped(.http);
const spec_mod = @import("spec.zig");
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const audio_http = @import("audio_http.zig");
const image_http = @import("image_http.zig");
const lora_catalog_mod = @import("lora_catalog.zig");
const vision_http = @import("vision_http.zig");
const rag_http = @import("rag_http.zig");
const guard_http = @import("guard_http.zig");
const hub_mod = @import("hub.zig");
const transport = @import("http_transport.zig");
const control_http = @import("control_http.zig");
const vram_events = @import("vram_events.zig");
const chat_http = @import("chat_http.zig");
const judge_http = @import("judge_http.zig");
const cancel_registry = @import("cancel_registry.zig");
const llm_backend = @import("llm_backend.zig");
const media_store_mod = @import("media_store.zig");

const Allocator = std.mem.Allocator;
const LlmBackend = llm_backend.LlmBackend;

/// Public model identifier advertised by `/v1/models` and responses.
pub const model_id: []const u8 = spec_mod.default.model_id;
/// Embedded zero-dependency single-file Web UI served on `GET /`.
pub const ui_html: []const u8 = control_http.ui_html;
/// Embedded live metrics dashboard served on `GET /metrics`.
pub const metrics_html: []const u8 = control_http.metrics_html;

/// Errors returned while starting or running the HTTP server.
pub const Error = error{
    OutOfMemory,
    InvalidAddress,
} || std.Io.net.IpAddress.ListenError;

/// Configuration for the HTTP listener.
pub const Config = hub_mod.Config;
/// Live server telemetry returned by `GET /health`.
pub const TelemetrySnapshot = hub_mod.TelemetrySnapshot;
/// Parsed OpenAI `/v1/chat/completions` request payload.
pub const ChatRequest = openai.ChatRequest;
/// Parsed OpenAI `/v1/completions` request payload.
pub const CompletionRequest = openai.CompletionRequest;
/// Parsed `POST /v1/cache/pin` request payload (`#69`).
pub const CachePinRequest = openai.CachePinRequest;
/// Parsed `POST /v1/sessions` payload (creates a persistent branchable session).
pub const CreateSessionRequest = openai.CreateSessionRequest;
/// Parsed `POST /v1/sessions/merge` payload (Longest-Branch CoW + Exact Delta Replay).
pub const MergeSessionsRequest = openai.MergeSessionsRequest;
/// Parsed `POST /v1/vram/budget` payload (`#22` dynamic elastic MoE VRAM resize).
pub const VramBudgetRequest = openai.VramBudgetRequest;
/// Parsed `POST /v1/vram/policy` payload (`VramArbiter v2`, `#88`).
pub const VramPolicyRequest = openai.VramPolicyRequest;
/// Parsed `POST /v1/vram/workflows` payload (`VramArbiter v2`, `#88`).
pub const VramWorkflowsRequest = openai.VramWorkflowsRequest;
/// Extracts up to `max_stop_sequences` non-empty UTF-8 stop strings.
pub const extractStopSequences = openai.extractStopSequences;
/// Extracts plain UTF-8 text from an OpenAI message `content` field.
pub const extractMessageText = openai.extractMessageText;
/// Formats a single OpenAI SSE chat chunk.
pub const formatChatSseChunk = openai.formatChatSseChunk;
/// Formats a single OpenAI SSE tool-call delta chunk.
pub const formatChatToolCallSseChunk = openai.formatChatToolCallSseChunk;
/// Formats a non-streaming `/v1/chat/completions` JSON response.
pub const formatChatResponse = openai.formatChatResponse;
/// Formats a non-streaming `/v1/completions` JSON response.
pub const formatCompletionResponse = openai.formatCompletionResponse;
/// Appends `s` as a valid RFC 8259 JSON string literal.
pub const appendJsonString = openai.appendJsonString;

/// Validates HTTP `Host` header against the bound address (`#44`).
pub const isAllowedHost = transport.isAllowedHost;
/// Validates `Origin` header for state-changing control endpoints (`#44`).
pub const isAllowedControlOrigin = transport.isAllowedControlOrigin;
/// Checks that a POST `Content-Type` header specifies `application/json` (`#44`).
pub const isJsonContentType = transport.isJsonContentType;
/// Constant-time check for `Authorization: Bearer <api_key>` (`#44`).
pub const checkBearerAuth = transport.checkBearerAuth;

const ServerRuntime = struct {
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    config: Config,
    listener: *std.Io.net.Server,
    req_seq: std.atomic.Value(u64) = .init(0),
    active_connections: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(bool) = .init(false),
    cancel_reg: cancel_registry.CancelRegistry = .{},
    media_store: media_store_mod.MediaStore,
    image_mu: std.Io.Mutex = .init,
    lora_catalog: lora_catalog_mod.LoraCatalog = .{},
    concurrent: bool,
};

/// Starts the unified OpenAI-compatible HTTP/1.1 + SSE server for any `LlmBackend`
/// (Qwen4 solo/multi-client, NemoChonk-95B, or future models, `#126`).
///
/// Backends with a main-thread GPU scheduler loop (`backend.hasEventLoop() == true`)
/// run that loop on the calling thread to preserve CUDA context affinity while the
/// TCP accept loop runs in a background thread. All other backends run the accept
/// loop directly on the calling thread (concurrent workers when `capabilities().concurrent_http`
/// is true, or sequential otherwise).
pub fn serveHttp(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    config: Config,
) Error!void {
    const addr = std.Io.net.IpAddress.parse(config.host, config.port) catch return error.InvalidAddress;
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    const info = backend.modelInfo();
    const caps = backend.capabilities();
    const t = backend.telemetry();
    log.info(
        "neutrino-serve listening on http://{s}:{d} (model={s}, max_ctx={d}, slots={d}, mtp={d}, vram={d}/{d} MiB)",
        .{ config.host, config.port, info.model_name, info.max_ctx, t.max_slots, info.mtp_depth, t.vram_used_mib, t.vram_total_mib },
    );

    var local_mstore = metrics.MetricsStore.init(io);
    const mstore = backend.metricsStore() orelse &local_mstore;

    var rt: ServerRuntime = .{
        .gpa = gpa,
        .io = io,
        .backend = backend,
        .mstore = mstore,
        .config = config,
        .listener = &listener,
        .media_store = media_store_mod.MediaStore.init(gpa),
        .concurrent = caps.concurrent_http,
    };
    defer {
        rt.stopping.store(true, .release);
        backend.stopEventLoop();
        rt.lora_catalog.deinit(gpa);
        rt.media_store.deinit();
    }

    if (backend.wantsAutoVramWatchdog(config.auto_vram)) {
        if (config.auto_vram) {
            log.info(
                "auto-vram guard enabled (ceiling={d} MiB, step={d} MiB, cooldown={d} ms)",
                .{ config.vram_high_water_mib, config.vram_step_mib, config.vram_grow_cooldown_ms },
            );
        }
        const guard_thread = std.Thread.spawn(.{}, autoVramWatchdogLoop, .{&rt}) catch return error.OutOfMemory;
        guard_thread.detach();
    }

    if (backend.hasEventLoop()) {
        const accept_thread = std.Thread.spawn(.{}, acceptLoop, .{&rt}) catch return error.OutOfMemory;
        defer accept_thread.detach();
        backend.runEventLoop();
    } else {
        acceptLoop(&rt);
    }
}

fn autoVramWatchdogLoop(rt: *ServerRuntime) void {
    while (!rt.stopping.load(.acquire)) {
        rt.io.sleep(.fromMilliseconds(200), .awake) catch |err| log.debug("auto-vram watchdog sleep interrupted: {t}", .{err});
        if (rt.stopping.load(.acquire)) break;
        // Must match `Clock.awake` used by `ModelManagerBackend.nowMs()` and `VramArbiter` TTL/cooldowns.
        const now_ms: i64 = @intCast(@divTrunc(std.Io.Clock.awake.now(rt.io).nanoseconds, std.time.ns_per_ms));
        rt.backend.tickAutoVram(now_ms);
    }
}

fn acceptLoop(rt: *ServerRuntime) void {
    const busy_resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: 45\r\n\r\n{\"error\":{\"message\":\"too many connections\"}}\n";
    while (!rt.stopping.load(.acquire)) {
        const stream = rt.listener.accept(rt.io) catch |err| {
            log.err("accept failed: {t}", .{err});
            continue;
        };
        if (!rt.concurrent) {
            defer stream.close(rt.io);
            transport.setSocketReadTimeout(stream, @min(rt.config.read_timeout_sec, 10));
            handleConnection(rt.gpa, rt.io, rt.backend, rt.mstore, rt.config, stream, &rt.req_seq, &rt.cancel_reg, &rt.media_store, &rt.image_mu, &rt.lora_catalog, false);
            continue;
        }
        const cur = rt.active_connections.fetchAdd(1, .acq_rel);
        if (cur >= rt.config.max_connections) {
            _ = rt.active_connections.fetchSub(1, .acq_rel);
            transport.writeRawHttpAndClose(rt.io, stream, busy_resp);
            continue;
        }
        const worker = std.Thread.spawn(.{}, handleWorkerConnection, .{ rt, stream }) catch |err| {
            _ = rt.active_connections.fetchSub(1, .acq_rel);
            log.err("worker spawn failed: {t}", .{err});
            stream.close(rt.io);
            continue;
        };
        worker.detach();
    }
}

fn handleWorkerConnection(rt: *ServerRuntime, stream: std.Io.net.Stream) void {
    defer _ = rt.active_connections.fetchSub(1, .acq_rel);
    defer stream.close(rt.io);
    transport.setSocketReadTimeout(stream, rt.config.read_timeout_sec);
    handleConnection(rt.gpa, rt.io, rt.backend, rt.mstore, rt.config, stream, &rt.req_seq, &rt.cancel_reg, &rt.media_store, &rt.image_mu, &rt.lora_catalog, true);
}

fn handleConnection(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    config: Config,
    stream: std.Io.net.Stream,
    req_seq: *std.atomic.Value(u64),
    cancel_reg: *cancel_registry.CancelRegistry,
    media_store: *media_store_mod.MediaStore,
    image_mu: *std.Io.Mutex,
    lora_cat: *lora_catalog_mod.LoraCatalog,
    allow_keep_alive: bool,
) void {
    var read_buf: [16384]u8 = undefined;
    var write_buf: [16384]u8 = undefined;
    var stream_reader = stream.reader(io, &read_buf);
    var stream_writer = stream.writer(io, &write_buf);
    var http_srv = std.http.Server.init(&stream_reader.interface, &stream_writer.interface);

    while (true) {
        var req = http_srv.receiveHead() catch |err| switch (err) {
            error.HttpConnectionClosing => return,
            error.HttpHeadersOversize => {
                const resp_431 = "HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: 55\r\n\r\n{\"error\":{\"message\":\"request headers exceed 16 KiB\"}}\n";
                stream_writer.interface.writeAll(resp_431) catch |werr| log.debug("431 write failed: {t}", .{werr});
                stream_writer.interface.flush() catch |ferr| log.debug("431 flush failed: {t}", .{ferr});
                return;
            },
            else => {
                log.warn("receiveHead failed: {t}", .{err});
                return;
            },
        };
        if (!allow_keep_alive) req.head.keep_alive = false;
        const method = req.head.method;
        var target_buf: [256]u8 = undefined;
        const raw_target = req.head.target;
        const target_len = @min(raw_target.len, target_buf.len);
        @memcpy(target_buf[0..target_len], raw_target[0..target_len]);
        const full_target = target_buf[0..target_len];
        const q_idx = std.mem.findScalar(u8, full_target, '?');
        const path = if (q_idx) |q| full_target[0..q] else full_target;
        const query = if (q_idx) |q| full_target[q + 1 ..] else "";

        const req_id = req_seq.fetchAdd(1, .monotonic) + 1;
        dispatchRequestFull(gpa, io, backend, mstore, config, &req, method, path, query, stream.socket.handle, req_id, cancel_reg, media_store, image_mu, lora_cat) catch |err| {
            log.err("request #{d} {s} {s} failed: {t}", .{ req_id, @tagName(method), path, err });
            return;
        };
        if (!allow_keep_alive or !req.head.keep_alive) return;
    }
}

/// Dispatches one validated HTTP request to the unified `LlmBackend` + auxiliary route table.
pub fn dispatchRequest(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    query: []const u8,
    stream_fd: std.posix.fd_t,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    return dispatchRequestWithRuntime(gpa, io, backend, mstore, config, req, method, path, query, stream_fd, req_id, null, null);
}

/// Dispatches one validated HTTP request with optional per-request cancellation tracking (`#141`).
pub fn dispatchRequestWithCancel(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    query: []const u8,
    stream_fd: std.posix.fd_t,
    req_id: u64,
    cancel_reg: ?*cancel_registry.CancelRegistry,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    return dispatchRequestWithRuntime(gpa, io, backend, mstore, config, req, method, path, query, stream_fd, req_id, cancel_reg, null);
}

/// Dispatches one validated HTTP request with optional cancellation registry and content-addressed `MediaStore` (`#159`).
pub fn dispatchRequestWithRuntime(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    query: []const u8,
    stream_fd: std.posix.fd_t,
    req_id: u64,
    cancel_reg: ?*cancel_registry.CancelRegistry,
    media_store: ?*media_store_mod.MediaStore,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    return dispatchRequestFull(gpa, io, backend, mstore, config, req, method, path, query, stream_fd, req_id, cancel_reg, media_store, null, null);
}

fn dispatchRequestFull(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    query: []const u8,
    stream_fd: std.posix.fd_t,
    req_id: u64,
    cancel_reg: ?*cancel_registry.CancelRegistry,
    media_store: ?*media_store_mod.MediaStore,
    image_mu: ?*std.Io.Mutex,
    lora_cat: ?*lora_catalog_mod.LoraCatalog,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const host_hdr = transport.findRequestHeader(req, "host");
    if (!transport.isAllowedHost(host_hdr, config.host, config.port)) {
        try transport.respondControlError(req, .forbidden, "invalid Host header");
        return;
    }

    const control = transport.isControlPath(path);
    const origin_hdr = transport.findRequestHeader(req, "origin");
    if (control and !transport.isAllowedControlOrigin(origin_hdr, config.host, config.port)) {
        try transport.respondControlError(req, .forbidden, "cross-origin access forbidden on control endpoint");
        return;
    }

    if (method == .OPTIONS) {
        if (control) {
            try req.respond("", .{ .status = .no_content });
        } else {
            try req.respond("", .{ .status = .no_content, .extra_headers = &transport.cors_headers });
        }
        return;
    }

    if (config.api_key) |key| {
        if (std.mem.startsWith(u8, path, "/v1/")) {
            const auth_hdr = transport.findRequestHeader(req, "authorization");
            if (!transport.checkBearerAuth(auth_hdr, key)) {
                try transport.respondControlError(req, .unauthorized, "invalid or missing API key");
                return;
            }
        }
    }

    if (method == .POST and std.mem.startsWith(u8, path, "/v1/")) {
        const is_fork = std.mem.startsWith(u8, path, "/v1/sessions/") and std.mem.endsWith(u8, path, "/fork");
        const is_cancel = std.mem.eql(u8, path, "/v1/cancel");
        const is_unload = std.mem.eql(u8, path, "/v1/models/unload");
        const is_audio_upload = std.mem.eql(u8, path, "/v1/audio/transcriptions") or
            std.mem.eql(u8, path, "/v1/audio/speech/stream") or
            std.mem.eql(u8, path, "/v1/audio/decide");
        const is_media_upload = std.mem.eql(u8, path, "/v1/media");
        if (!is_fork and !is_cancel and !is_unload and !is_audio_upload and !is_media_upload and !transport.isJsonContentType(req.head.content_type)) {
            if (control) {
                try transport.respondControlError(req, .unsupported_media_type, "Content-Type must be application/json");
            } else {
                try transport.respondError(req, .unsupported_media_type, "Content-Type must be application/json");
            }
            return;
        }
    }

    if (method == .GET and (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/index.html"))) {
        try control_http.respondUiFile(gpa, io, config, req, "ui.html", ui_html);
        return;
    }

    if (method == .GET and (std.mem.eql(u8, path, "/manifest.webmanifest") or std.mem.eql(u8, path, "/manifest.json"))) {
        try req.respond(control_http.pwa_manifest, .{ .status = .ok, .extra_headers = &transport.manifest_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/sw.js")) {
        try req.respond(control_http.pwa_sw_js, .{ .status = .ok, .extra_headers = &transport.js_headers });
        return;
    }

    if (method == .GET and (std.mem.eql(u8, path, "/apple-touch-icon.png") or
        std.mem.eql(u8, path, "/apple-touch-icon-precomposed.png") or
        std.mem.eql(u8, path, "/apple-touch-icon-180x180.png") or
        std.mem.eql(u8, path, "/apple-touch-icon-180x180-precomposed.png") or
        std.mem.eql(u8, path, "/favicon.ico")))
    {
        try req.respond(control_http.pwa_apple_icon, .{ .status = .ok, .extra_headers = &transport.png_icon_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/icon-192.png")) {
        try req.respond(control_http.pwa_icon_192, .{ .status = .ok, .extra_headers = &transport.png_icon_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/icon-512.png")) {
        try req.respond(control_http.pwa_icon_512, .{ .status = .ok, .extra_headers = &transport.png_icon_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/metrics")) {
        const accept_hdr = transport.findRequestHeader(req, "accept");
        const wants_html = query.len == 0 and accept_hdr != null and std.mem.find(u8, accept_hdr.?, "text/html") != null;
        if (wants_html) {
            try control_http.respondUiFile(gpa, io, config, req, "metrics.html", metrics_html);
        } else {
            const body = try mstore.renderPrometheus(gpa, backend.metricsSnapshot());
            defer gpa.free(body);
            try req.respond(body, .{ .status = .ok, .extra_headers = &transport.prometheus_headers });
        }
        return;
    }

    if (method == .GET and (std.mem.eql(u8, path, "/slots") or std.mem.eql(u8, path, "/v1/slots"))) {
        const body = try mstore.renderSlotsJson(gpa, backend.metricsSnapshot());
        defer gpa.free(body);
        try req.respond(body, .{ .status = .ok, .extra_headers = &transport.json_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/v1/metrics")) {
        const body = try mstore.renderJson(gpa, backend.metricsSnapshot());
        defer gpa.free(body);
        try req.respond(body, .{ .status = .ok, .extra_headers = &transport.json_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/health")) {
        try control_http.handleHealth(gpa, io, backend, req);
        return;
    }

    if (method == .GET and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        try control_http.handleModels(gpa, backend, config, req);
        return;
    }

    if (method == .POST and (std.mem.eql(u8, path, "/v1/models/load") or std.mem.eql(u8, path, "/models/load"))) {
        try control_http.handleModelLoad(gpa, backend, req);
        return;
    }

    if (method == .POST and (std.mem.eql(u8, path, "/v1/models/unload") or std.mem.eql(u8, path, "/models/unload"))) {
        try control_http.handleModelUnload(gpa, backend, req);
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/v1/capabilities")) {
        try control_http.handleCapabilities(gpa, io, backend, config, req);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/cancel")) {
        const body_opt = transport.readBodyLimited(gpa, req, 4096) catch null;
        defer if (body_opt) |b| gpa.free(b);
        const body_bytes = body_opt orelse "";
        if (cancel_registry.parseCancelRequestId(gpa, body_bytes)) |target_id| {
            defer gpa.free(target_id);
            const matched = if (cancel_reg) |reg| reg.cancelById(io, target_id) else false;
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpa);
            try out.print(gpa, "{{\"cancelled\":{},\"request_id\":", .{matched});
            try openai.appendJsonString(gpa, &out, target_id);
            try out.appendSlice(gpa, "}\n");
            try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.json_headers });
        } else {
            const reg_cancelled = if (cancel_reg) |reg| reg.cancelAll(io) else false;
            const cancelled = reg_cancelled or backend.cancelActive();
            const body = if (cancelled) "{\"cancelled\":true}\n" else "{\"cancelled\":false}\n";
            try req.respond(body, .{ .status = .ok, .extra_headers = &transport.json_headers });
        }
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/judge")) {
        try judge_http.handleJudge(gpa, io, backend, config.guard_ctx, req);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/embeddings")) {
        try rag_http.handleEmbeddings(gpa, config.rag_ctx, req);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/rerank")) {
        try rag_http.handleRerank(gpa, config.rag_ctx, req);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/guard/scan")) {
        try guard_http.handleScan(gpa, io, config.guard_ctx, req);
        return;
    }

    if (std.mem.eql(u8, path, "/v1/media") or std.mem.startsWith(u8, path, "/v1/media/")) {
        try media_store_mod.dispatch(gpa, io, media_store, req, method, path);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/chat/completions")) {
        try chat_http.handleChatCompletions(gpa, io, backend, mstore, config, req, req_id, stream_fd, cancel_reg, media_store);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/completions")) {
        try chat_http.handleCompletions(gpa, io, backend, mstore, config, req, req_id, stream_fd, cancel_reg);
        return;
    }

    if (std.mem.startsWith(u8, path, "/v1/audio/")) {
        try audio_http.dispatch(gpa, io, config.audio_ctx, req, method, path, query, stream_fd);
        return;
    }

    if (std.mem.startsWith(u8, path, "/v1/images/")) {
        try image_http.dispatchWithOptions(gpa, io, config.image_ctx, req, method, path, query, stream_fd, req_id, cancel_reg, media_store, image_mu, lora_cat);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/vision/score")) {
        try vision_http.handleScoreBackend(gpa, io, backend, req, req_id, media_store);
        return;
    }

    const caps = backend.capabilities();

    if (std.mem.eql(u8, path, "/v1/sessions") or std.mem.startsWith(u8, path, "/v1/sessions/")) {
        if (caps.sessions) {
            try control_http.handleSessions(gpa, io, backend, config, req, method, path, media_store);
        } else {
            try transport.respondError(req, .bad_request, "sessions API requires multi-client Qwen4 backend (-Dmax-slots > 1)");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/budget")) {
        if (caps.vram_arbiter or caps.elastic_vram) {
            try control_http.handleVramBudget(gpa, backend, req, method);
        } else {
            try transport.respondError(req, .bad_request, "VRAM budget API requires an elastic-VRAM-enabled backend");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/status")) {
        if (caps.vram_arbiter) {
            try control_http.handleVramStatus(gpa, backend, req, method);
        } else {
            try transport.respondControlError(req, .bad_request, "VRAM status API requires a VramArbiter-enabled backend");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/events")) {
        if (caps.vram_arbiter) {
            try vram_events.handleVramEvents(gpa, io, backend, req, method, query);
        } else {
            try transport.respondControlError(req, .bad_request, "VRAM events API requires a VramArbiter-enabled backend");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/policy")) {
        if (caps.vram_arbiter) {
            try control_http.handleVramPolicy(gpa, backend, req, method);
        } else {
            try transport.respondControlError(req, .bad_request, "VRAM policy API requires a VramArbiter-enabled backend");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/workflows")) {
        if (caps.vram_arbiter) {
            try control_http.handleVramWorkflows(gpa, backend, req, method);
        } else {
            try transport.respondControlError(req, .bad_request, "VRAM workflows API requires a VramArbiter-enabled backend");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/cache") or std.mem.startsWith(u8, path, "/v1/cache/")) {
        if (caps.cache_control or std.mem.eql(u8, path, "/v1/cache/key")) {
            try control_http.handleCache(gpa, backend, config, req, method, path, query);
        } else {
            try transport.respondControlError(req, .bad_request, "cache lifecycle API requires multi-client Qwen4 build (-Dmax-slots > 1)");
        }
        return;
    }

    try transport.respondError(req, .not_found, "unknown endpoint");
}

test {
    _ = transport;
    _ = chat_http;
    _ = control_http;
    _ = vision_http;
    _ = media_store_mod;
}
