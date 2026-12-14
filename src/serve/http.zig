//! OpenAI-compatible HTTP/1.1 + SSE server for `Qwen4Session`.
//!
//! Endpoints:
//! - `GET /health` — liveness, model name, max context, and VRAM usage.
//! - `GET /v1/models` — OpenAI model list (`qwen4-35b-a3b`).
//! - `POST /v1/chat/completions` — chat completions with optional SSE streaming
//!   and `reasoning_content` / `content` split.
//! - `POST /v1/completions` — raw prompt completions with optional SSE streaming.
//! - `OPTIONS *` — CORS preflight for browser / OpenWebUI clients.

const std = @import("std");
const builtin = @import("builtin");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const spec_mod = @import("spec.zig");
const session = @import("session.zig");
const scheduler = @import("scheduler.zig");
const elastic_moe = @import("elastic_moe.zig");
const page_cache = @import("page_cache.zig");
const disk_cache = @import("disk_cache.zig");
const tool_call = @import("tool_call.zig");
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const audio_http = @import("audio_http.zig");
const image_http = @import("image_http.zig");
const hub_mod = @import("hub.zig");

const Allocator = std.mem.Allocator;

/// Maximum accepted HTTP request body size (32 MiB, sized for base64 multimodal screenshots).
const max_body_bytes: usize = 32 << 20;

/// Public model identifier advertised by `/v1/models` and responses.
pub const model_id: []const u8 = spec_mod.default.model_id;

/// Embedded zero-dependency single-file Web UI served on `GET /`.
pub const ui_html: []const u8 = @embedFile("ui.html");

/// Embedded live metrics dashboard served on `GET /metrics`.
pub const metrics_html: []const u8 = @embedFile("metrics.html");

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

const MultiClientHub = hub_mod.MultiClientHub;
const max_stop_sequences = openai.max_stop_sequences;
const resolveReasoningEffort = openai.resolveReasoningEffort;
const buildChatMessages = openai.buildChatMessages;
const toolsEnabled = openai.toolsEnabled;

const cors_headers = [_]std.http.Header{
    .{ .name = "access-control-allow-origin", .value = "*" },
    .{ .name = "access-control-allow-methods", .value = "GET, POST, DELETE, OPTIONS" },
    .{ .name = "access-control-allow-headers", .value = "content-type, authorization" },
};

const json_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
};

/// Same-origin JSON headers (no wildcard CORS) for state-changing control routes
/// (`/v1/vram/budget`, `/v1/sessions*`, `#44`).
const control_json_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
};

const html_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "text/html; charset=utf-8" },
    .{ .name = "cache-control", .value = "no-cache" },
};

const sse_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
    .{ .name = "cache-control", .value = "no-cache" },
    .{ .name = "x-accel-buffering", .value = "no" },
};

/// Comptime-specialized backend handle so multi-client builds never compile or
/// instantiate `Qwen4Session` (and solo builds never compile `ContinuousScheduler`, `#63`).
const Backend = if (scheduler.is_multi_client) struct {
    hub: *MultiClientHub,

    fn tok(self: @This()) *const tokenizer.Tokenizer {
        return &self.hub.sched.tok;
    }

    fn modelName(self: @This()) []const u8 {
        return self.hub.sched.model_name;
    }

    fn maxContext(_: @This()) u32 {
        return scheduler.ContinuousScheduler.max_ctx;
    }

    fn telemetry(self: @This()) TelemetrySnapshot {
        return self.hub.snapshotTelemetry();
    }

    fn hasVision(self: @This()) bool {
        return self.hub.sched.hasVision();
    }

    fn generate(
        self: @This(),
        prompt_ids: []const u32,
        opts: session.GenerateOptions,
        sink: ?session.DeltaSink,
        session_id: ?scheduler.SessionId,
        raw_images: []vision.RgbImage,
    ) session.Error!session.GenerateStats {
        return self.hub.generate(prompt_ids, opts, sink, session_id, raw_images);
    }

    fn multiHub(self: @This()) *MultiClientHub {
        return self.hub;
    }
} else struct {
    sess: *session.Qwen4Session,

    fn tok(self: @This()) *const tokenizer.Tokenizer {
        return &self.sess.tok;
    }

    fn modelName(self: @This()) []const u8 {
        return self.sess.model_name;
    }

    fn maxContext(_: @This()) u32 {
        return session.Qwen4Session.maxContext();
    }

    fn telemetry(self: @This()) TelemetrySnapshot {
        return .{
            .max_ctx = session.Qwen4Session.maxContext(),
            .prefill_rows = spec_mod.default.prefill_model.limits.max_rows,
            .vram_used_mib = self.sess.vram_used_mib,
            .vram_total_mib = self.sess.vram_total_mib,
            .active_slots = 0,
            .max_slots = 1,
            .queued_requests = 0,
            .kv_used_tokens = self.sess.live_tokens.items.len,
            .kv_total_tokens = session.Qwen4Session.maxContext(),
            .shared_prefix_pages = 0,
            .aggregate_decode_tps = 0.0,
        };
    }

    fn hasVision(_: @This()) bool {
        return false;
    }

    fn generate(
        self: @This(),
        prompt_ids: []const u32,
        opts: session.GenerateOptions,
        sink: ?session.DeltaSink,
        _: ?scheduler.SessionId,
        raw_images: []vision.RgbImage,
    ) session.Error!session.GenerateStats {
        if (raw_images.len > 0) return error.CallbackFailed;
        return self.sess.generate(prompt_ids, opts, sink);
    }
};

/// Starts the concurrent multi-client HTTP/1.1 + SSE server backed by
/// `ContinuousScheduler`. Runs the GPU scheduler loop on the calling thread
/// (preserving CUDA context affinity) while spawning a TCP accept thread and
/// one worker thread per client connection.
pub fn serveMultiClient(
    gpa: Allocator,
    io: std.Io,
    sched: *scheduler.ContinuousScheduler,
    config: Config,
) Error!void {
    const addr = std.Io.net.IpAddress.parse(config.host, config.port) catch return error.InvalidAddress;
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    var hub = MultiClientHub.init(gpa, io, sched, config);
    defer hub.deinit();

    const ps = sched.poolStats();
    std.debug.print(
        "neutrino-serve (multi-client) listening on http://{s}:{d} (model={s}, max_ctx={d}, slots={d}, vram={d}/{d} MiB)\n",
        .{ config.host, config.port, sched.model_name, scheduler.ContinuousScheduler.max_ctx, ps.max_slots, ps.vram_used_mib, ps.vram_total_mib },
    );

    const accept_thread = std.Thread.spawn(.{}, acceptLoop, .{ &hub, &listener }) catch return error.OutOfMemory;
    defer {
        hub.stopping.store(true, .release);
        accept_thread.detach();
    }

    if (sched.elasticStats() != null) {
        if (config.auto_vram) {
            std.debug.print(
                "auto-vram guard enabled (ceiling={d} MiB, step={d} MiB, cooldown={d} ms)\n",
                .{ config.vram_high_water_mib, config.vram_step_mib, config.vram_grow_cooldown_ms },
            );
        }
        const guard_thread = std.Thread.spawn(.{}, autoVramWatchdogLoop, .{&hub}) catch return error.OutOfMemory;
        guard_thread.detach();
    }

    // Run GPU scheduler on the main thread (owns the CUDA context).
    hub.runSchedulerLoop();
}

fn autoVramWatchdogLoop(hub: *MultiClientHub) void {
    while (!hub.stopping.load(.acquire)) {
        hub.io.sleep(.fromMilliseconds(200), .awake) catch |err| std.log.debug("auto-vram watchdog sleep interrupted: {t}", .{err});
        if (hub.stopping.load(.acquire)) break;
        hub.auto_vram_tick_pending.store(true, .release);
        hub.mu.lockUncancelable(hub.io);
        hub.cond.signal(hub.io);
        hub.mu.unlock(hub.io);
    }
}

fn setSocketReadTimeout(stream: std.Io.net.Stream, timeout_sec: u32) void {
    if (comptime builtin.os.tag == .linux) {
        if (timeout_sec == 0) return;
        const tv: std.posix.timeval = .{ .sec = @intCast(timeout_sec), .usec = 0 };
        std.posix.setsockopt(
            stream.socket.handle,
            std.posix.SOL.SOCKET,
            std.posix.SO.RCVTIMEO,
            std.mem.asBytes(&tv),
        ) catch |err| std.log.debug("setsockopt SO_RCVTIMEO failed: {t}", .{err});
    }
}

fn writeRawHttpAndClose(io: std.Io, stream: std.Io.net.Stream, raw: []const u8) void {
    var wbuf: [256]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    sw.interface.writeAll(raw) catch |err| std.log.debug("raw http write failed: {t}", .{err});
    sw.interface.flush() catch |err| std.log.debug("raw http flush failed: {t}", .{err});
    stream.close(io);
}

fn acceptLoop(hub: *MultiClientHub, listener: *std.Io.net.Server) void {
    const busy_resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: 45\r\n\r\n{\"error\":{\"message\":\"too many connections\"}}\n";
    while (!hub.stopping.load(.acquire)) {
        const stream = listener.accept(hub.io) catch |err| {
            std.log.err("accept failed: {t}", .{err});
            continue;
        };
        const cur = hub.active_connections.fetchAdd(1, .acq_rel);
        if (cur >= hub.config.max_connections) {
            _ = hub.active_connections.fetchSub(1, .acq_rel);
            writeRawHttpAndClose(hub.io, stream, busy_resp);
            continue;
        }
        const worker = std.Thread.spawn(.{}, handleMultiConnection, .{ hub, stream }) catch |err| {
            _ = hub.active_connections.fetchSub(1, .acq_rel);
            std.log.err("worker spawn failed: {t}", .{err});
            stream.close(hub.io);
            continue;
        };
        worker.detach();
    }
}

fn handleMultiConnection(hub: *MultiClientHub, stream: std.Io.net.Stream) void {
    defer _ = hub.active_connections.fetchSub(1, .acq_rel);
    defer stream.close(hub.io);
    setSocketReadTimeout(stream, hub.config.read_timeout_sec);
    handleConnection(hub.gpa, hub.io, .{ .hub = hub }, &hub.metrics_store, hub.config, stream, &hub.req_seq, true);
}

/// Starts the blocking HTTP/1.1 server loop and serves requests sequentially
/// against `sess`.
pub fn serve(
    gpa: Allocator,
    io: std.Io,
    sess: *session.Qwen4Session,
    config: Config,
) Error!void {
    const addr = std.Io.net.IpAddress.parse(config.host, config.port) catch return error.InvalidAddress;
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    std.debug.print(
        "neutrino-serve listening on http://{s}:{d} (model={s}, max_ctx={d}, vram={d}/{d} MiB)\n",
        .{ config.host, config.port, sess.model_name, session.Qwen4Session.maxContext(), sess.vram_used_mib, sess.vram_total_mib },
    );

    var mstore = metrics.MetricsStore.init(io);
    var req_seq: std.atomic.Value(u64) = .init(0);
    while (true) {
        const stream = listener.accept(io) catch |err| {
            std.log.err("accept failed: {t}", .{err});
            continue;
        };
        defer stream.close(io);
        // Short read timeout + single request per connection in solo mode so an
        // idle keep-alive browser tab cannot block other clients (#50).
        setSocketReadTimeout(stream, @min(config.read_timeout_sec, 10));
        handleConnection(gpa, io, .{ .sess = sess }, &mstore, config, stream, &req_seq, false);
    }
}

fn handleConnection(
    gpa: Allocator,
    io: std.Io,
    backend: Backend,
    mstore: *metrics.MetricsStore,
    config: Config,
    stream: std.Io.net.Stream,
    req_seq: *std.atomic.Value(u64),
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
                // Reply 431 instead of silently dropping the socket (#51).
                const resp_431 = "HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: 55\r\n\r\n{\"error\":{\"message\":\"request headers exceed 16 KiB\"}}\n";
                stream_writer.interface.writeAll(resp_431) catch |werr| std.log.debug("431 write failed: {t}", .{werr});
                stream_writer.interface.flush() catch |ferr| std.log.debug("431 flush failed: {t}", .{ferr});
                return;
            },
            else => {
                std.log.warn("receiveHead failed: {t}", .{err});
                return;
            },
        };
        if (!allow_keep_alive) req.head.keep_alive = false;
        const method = req.head.method;
        // Copy `target` before reading body because `readerExpectContinue` invalidates head strings.
        var target_buf: [256]u8 = undefined;
        const raw_target = req.head.target;
        const target_len = @min(raw_target.len, target_buf.len);
        @memcpy(target_buf[0..target_len], raw_target[0..target_len]);
        const full_target = target_buf[0..target_len];
        const q_idx = std.mem.findScalar(u8, full_target, '?');
        const path = if (q_idx) |q| full_target[0..q] else full_target;
        const query = if (q_idx) |q| full_target[q + 1 ..] else "";

        const req_id = req_seq.fetchAdd(1, .monotonic) + 1;
        dispatchRequest(gpa, io, backend, mstore, config, &req, method, path, query, stream.socket.handle, req_id) catch |err| {
            std.log.err("request #{d} {s} {s} failed: {t}", .{ req_id, @tagName(method), path, err });
            return;
        };
        if (!allow_keep_alive or !req.head.keep_alive) return;
    }
}

fn isControlPath(path: []const u8) bool {
    return std.mem.eql(u8, path, "/v1/vram/budget") or
        std.mem.eql(u8, path, "/v1/sessions") or
        std.mem.startsWith(u8, path, "/v1/sessions/") or
        std.mem.eql(u8, path, "/v1/cache") or
        std.mem.startsWith(u8, path, "/v1/cache/");
}

fn isLoopbackHost(host: []const u8) bool {
    return std.mem.eql(u8, host, "127.0.0.1") or
        std.mem.eql(u8, host, "localhost") or
        std.mem.eql(u8, host, "::1") or
        std.mem.eql(u8, host, "[::1]");
}

/// Validates HTTP `Host` header against the bound address to block DNS rebinding (#44).
pub fn isAllowedHost(host_hdr: ?[]const u8, bound_host: []const u8, bound_port: u16) bool {
    if (std.mem.eql(u8, bound_host, "0.0.0.0") or std.mem.eql(u8, bound_host, "::")) return true;
    const raw = host_hdr orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0) return false;
    // Strip optional `:port` (taking care with IPv6 `[::1]:port`).
    var name = trimmed;
    var port_str: ?[]const u8 = null;
    if (trimmed[0] == '[') {
        if (std.mem.findScalar(u8, trimmed, ']')) |rb| {
            name = trimmed[0 .. rb + 1];
            if (rb + 1 < trimmed.len and trimmed[rb + 1] == ':') port_str = trimmed[rb + 2 ..];
        } else return false;
    } else if (std.mem.findScalar(u8, trimmed, ':')) |colon| {
        name = trimmed[0..colon];
        port_str = trimmed[colon + 1 ..];
    }
    if (port_str) |ps| {
        const parsed = std.fmt.parseInt(u16, ps, 10) catch return false;
        if (parsed != bound_port) return false;
    }
    if (std.ascii.eqlIgnoreCase(name, bound_host)) return true;
    if (isLoopbackHost(bound_host) and isLoopbackHost(name)) return true;
    return false;
}

/// Validates `Origin` header for state-changing control endpoints (`#44`):
/// absent `Origin` (CLI / non-browser) or same-origin (`http://<bound_host>:<port>`).
pub fn isAllowedControlOrigin(origin_hdr: ?[]const u8, bound_host: []const u8, bound_port: u16) bool {
    const raw = origin_hdr orelse return true;
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0) return true;
    const after_scheme = if (std.mem.startsWith(u8, trimmed, "http://"))
        trimmed["http://".len..]
    else if (std.mem.startsWith(u8, trimmed, "https://"))
        trimmed["https://".len..]
    else
        return false;
    return isAllowedHost(after_scheme, bound_host, bound_port);
}

/// Checks that a POST `Content-Type` header specifies `application/json` (#44).
pub fn isJsonContentType(ct_hdr: ?[]const u8) bool {
    const raw = ct_hdr orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t");
    const semi = std.mem.findScalar(u8, trimmed, ';') orelse trimmed.len;
    const media = std.mem.trim(u8, trimmed[0..semi], " \t");
    return std.ascii.eqlIgnoreCase(media, "application/json");
}

/// Constant-time check for `Authorization: Bearer <api_key>` (#44).
pub fn checkBearerAuth(auth_hdr: ?[]const u8, expected_key: []const u8) bool {
    const raw = auth_hdr orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t");
    const prefix = "Bearer ";
    if (trimmed.len < prefix.len or !std.ascii.eqlIgnoreCase(trimmed[0..prefix.len], prefix)) return false;
    const token = std.mem.trim(u8, trimmed[prefix.len..], " \t");
    if (token.len != expected_key.len) return false;
    var diff: u8 = 0;
    for (token, expected_key) |a, b| diff |= (a ^ b);
    return diff == 0;
}

fn findRequestHeader(req: *const std.http.Server.Request, name: []const u8) ?[]const u8 {
    var it = req.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, name)) return h.value;
    }
    return null;
}

fn copyRequestHeader(req: *const std.http.Server.Request, name: []const u8, buf: []u8) ?[]const u8 {
    const val = findRequestHeader(req, name) orelse return null;
    const trimmed = std.mem.trim(u8, val, " \t");
    if (trimmed.len == 0) return null;
    const n = @min(trimmed.len, buf.len);
    @memcpy(buf[0..n], trimmed[0..n]);
    return buf[0..n];
}

fn dispatchRequest(
    gpa: Allocator,
    io: std.Io,
    backend: Backend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    query: []const u8,
    stream_fd: std.posix.fd_t,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const host_hdr = findRequestHeader(req, "host");
    if (!isAllowedHost(host_hdr, config.host, config.port)) {
        try respondControlError(req, .forbidden, "invalid Host header");
        return;
    }

    const control = isControlPath(path);
    const origin_hdr = findRequestHeader(req, "origin");
    if (control and !isAllowedControlOrigin(origin_hdr, config.host, config.port)) {
        try respondControlError(req, .forbidden, "cross-origin access forbidden on control endpoint");
        return;
    }

    if (method == .OPTIONS) {
        if (control) {
            try req.respond("", .{ .status = .no_content });
        } else {
            try req.respond("", .{ .status = .no_content, .extra_headers = &cors_headers });
        }
        return;
    }

    if (config.api_key) |key| {
        if (std.mem.startsWith(u8, path, "/v1/")) {
            const auth_hdr = findRequestHeader(req, "authorization");
            if (!checkBearerAuth(auth_hdr, key)) {
                try respondControlError(req, .unauthorized, "invalid or missing API key");
                return;
            }
        }
    }

    if (method == .POST and std.mem.startsWith(u8, path, "/v1/")) {
        // Require `Content-Type: application/json` on state-changing/inference POSTs
        // (blocks `text/plain` simple-request CSRF, `#44`). Skip for body-less fork POSTs
        // and binary/multipart audio uploads (`/v1/audio/transcriptions`, `#72`).
        const is_fork = std.mem.startsWith(u8, path, "/v1/sessions/") and std.mem.endsWith(u8, path, "/fork");
        const is_audio_upload = std.mem.eql(u8, path, "/v1/audio/transcriptions") or
            std.mem.eql(u8, path, "/v1/audio/speech/stream") or
            std.mem.eql(u8, path, "/v1/audio/decide");
        if (!is_fork and !is_audio_upload and !isJsonContentType(req.head.content_type)) {
            if (control) {
                try respondControlError(req, .unsupported_media_type, "Content-Type must be application/json");
            } else {
                try respondError(req, .unsupported_media_type, "Content-Type must be application/json");
            }
            return;
        }
    }

    if (method == .GET and (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/index.html"))) {
        try respondUiFile(gpa, io, config, req, "ui.html", ui_html);
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/metrics")) {
        try respondUiFile(gpa, io, config, req, "metrics.html", metrics_html);
        return;
    }

    const active_model = backend.modelName();
    if (method == .GET and std.mem.eql(u8, path, "/v1/metrics")) {
        const body = try mstore.renderJson(gpa, serverSnapshotFromTelemetry(active_model, backend.telemetry()));
        defer gpa.free(body);
        try req.respond(body, .{ .status = .ok, .extra_headers = &json_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/health")) {
        const t = backend.telemetry();
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try out.appendSlice(gpa, "{\"status\":\"ok\",\"model\":");
        try appendJsonString(gpa, &out, active_model);
        try out.print(
            gpa,
            ",\"max_ctx\":{d},\"prefill_rows\":{d}," ++
                "\"vram_used_mib\":{d},\"vram_total_mib\":{d}," ++
                "\"active_slots\":{d},\"max_slots\":{d},\"queued_requests\":{d}," ++
                "\"kv_used_tokens\":{d},\"kv_total_tokens\":{d}," ++
                "\"shared_prefix_pages\":{d},\"aggregate_decode_tps\":{d:.2}," ++
                "\"elastic_enabled\":{},\"auto_vram\":{},\"vram_ceiling_mib\":{d},\"moe_vram_mib\":{d}," ++
                "\"moe_resident_pct\":{d:.1},\"moe_hit_rate\":{d:.4},\"moe_policy\":\"{s}\",\"vision\":{}," ++
                "\"aux\":{{\"vision\":\"{s}\",\"stt\":\"{s}\",\"tts\":\"{s}\",\"image_gen\":\"{s}\",\"audio_decide\":\"{s}\",\"vram_mib\":{d},\"pinned_mib\":{d}}}}}\n",
            .{
                t.max_ctx,
                t.prefill_rows,
                t.vram_used_mib,
                t.vram_total_mib,
                t.active_slots,
                t.max_slots,
                t.queued_requests,
                t.kv_used_tokens,
                t.kv_total_tokens,
                t.shared_prefix_pages,
                t.aggregate_decode_tps,
                t.elastic_enabled,
                t.auto_vram,
                t.vram_ceiling_mib,
                t.moe_vram_mib,
                t.moe_resident_pct,
                t.moe_hit_rate,
                t.moe_policy.asStr(),
                t.vision_enabled,
                t.aux.vision.state.asStr(),
                t.aux.stt.state.asStr(),
                t.aux.tts.state.asStr(),
                t.aux.image_gen.state.asStr(),
                t.aux.audio_decide.state.asStr(),
                t.aux.total_aux_vram_mib,
                t.aux.total_aux_pinned_mib,
            },
        );
        try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/v1/models")) {
        const has_vis = backend.hasVision();
        const input_json = if (has_vis) "[\"text\",\"image\"]" else "[\"text\"]";
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try out.appendSlice(gpa, "{\"object\":\"list\",\"data\":[{\"id\":");
        try appendJsonString(gpa, &out, active_model);
        try out.print(
            gpa,
            ",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"neutrino\",\"max_model_len\":{d},\"input\":{s},\"capabilities\":{{\"vision\":{}}}}}]}}\n",
            .{ backend.maxContext(), input_json, has_vis },
        );
        try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/chat/completions")) {
        try handleChatCompletions(gpa, io, backend, mstore, config, req, req_id);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/completions")) {
        try handleCompletions(gpa, io, backend, mstore, req, req_id);
        return;
    }

    if (std.mem.startsWith(u8, path, "/v1/audio/")) {
        try audio_http.dispatch(gpa, io, config.audio_ctx, req, method, path, query, stream_fd);
        return;
    }

    if (std.mem.startsWith(u8, path, "/v1/images/")) {
        try image_http.dispatch(gpa, io, config.image_ctx, req, method, path);
        return;
    }

    if (std.mem.eql(u8, path, "/v1/sessions") or std.mem.startsWith(u8, path, "/v1/sessions/")) {
        if (comptime scheduler.is_multi_client) {
            try handleSessions(gpa, backend, config, req, method, path);
        } else {
            try respondError(req, .bad_request, "sessions API requires multi-client build (-Dmax-slots > 1)");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/budget")) {
        if (comptime scheduler.is_multi_client) {
            try handleVramBudget(gpa, backend, req, method);
        } else {
            try respondError(req, .bad_request, "VRAM budget API requires multi-client build (-Dmax-slots > 1 -Delastic-vram=true)");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/cache") or std.mem.startsWith(u8, path, "/v1/cache/")) {
        if (comptime scheduler.is_multi_client) {
            try handleCache(gpa, backend, req, method, path);
        } else {
            try respondControlError(req, .bad_request, "cache lifecycle API requires multi-client build (-Dmax-slots > 1)");
        }
        return;
    }

    try respondError(req, .not_found, "unknown endpoint");
}

fn respondUiFile(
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
            try req.respond(disk_html, .{ .status = .ok, .extra_headers = &html_headers });
            return;
        } else |_| {
            // Fall back to embedded HTML if the override file is absent or unreadable.
        }
    }
    try req.respond(fallback, .{ .status = .ok, .extra_headers = &html_headers });
}

fn handleVramBudget(
    gpa: Allocator,
    backend: Backend,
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
                    try req.respond(body, .{ .status = .ok, .extra_headers = &control_json_headers });
                } else {
                    try req.respond("{\"enabled\":false}\n", .{ .status = .ok, .extra_headers = &control_json_headers });
                }
            },
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    if (method == .POST) {
        const body = (try readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(VramBudgetRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try respondControlError(req, .bad_request, "invalid JSON payload");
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
                try respondControlError(req, .bad_request, "invalid policy (expected auto|wtinylfu|decay_lfu|lru|pinned)");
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
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            .err => |err| switch (err) {
                error.ElasticVramNotEnabled => try respondControlError(req, .bad_request, "server was built without -Delastic-vram=true"),
                else => try respondControlError(req, .internal_server_error, "failed to resize VRAM budget"),
            },
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    try respondControlError(req, .method_not_allowed, "use GET or POST");
}

fn handleSessions(
    gpa: Allocator,
    backend: Backend,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const hub = backend.multiHub();

    // GET /v1/sessions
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
                try req.respond(out.items, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            .err => try respondControlError(req, .internal_server_error, "failed to list sessions"),
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    // POST /v1/sessions (create new persistent session from `prompt` or `messages`)
    if (method == .POST and std.mem.eql(u8, path, "/v1/sessions")) {
        const body = (try readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(CreateSessionRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try respondControlError(req, .bad_request, "invalid JSON payload");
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
                try respondError(req, .bad_request, "messages must not be empty");
                return;
            }
            var built = buildChatMessages(gpa, raw_msgs, &raw_images) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    try respondError(req, .bad_request, "invalid or unsupported image in image_url (supported: base64 PNG, baseline JPEG, BMP, PPM)");
                    return;
                },
            };
            defer built.deinit(gpa);
            if (raw_images.items.len > 0 and !backend.hasVision()) {
                try respondError(req, .bad_request, "vision input requires starting neutrino-serve with --mmproj <mmproj.gguf>");
                return;
            }
            const effort = resolveReasoningEffort(.{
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
                try respondError(req, .bad_request, "failed to tokenize messages");
                return;
            };
        } else if (p.prompt) |raw_prompt| {
            prompt_ids = backend.tok().encode(gpa, raw_prompt, true) catch {
                try respondError(req, .bad_request, "failed to tokenize prompt");
                return;
            };
        } else {
            try respondError(req, .bad_request, "either prompt or messages is required");
            return;
        }
        if (prompt_ids.len == 0) {
            try respondError(req, .bad_request, "empty prompt");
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
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            .err => |err| try respondSessionError(req, err),
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    // POST /v1/sessions/merge
    if (method == .POST and std.mem.eql(u8, path, "/v1/sessions/merge")) {
        const body = (try readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(MergeSessionsRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        defer parsed.deinit();
        if (parsed.value.session_ids.len == 0) {
            try respondError(req, .bad_request, "session_ids must not be empty");
            return;
        }
        var sep_ids: []u32 = &.{};
        defer if (sep_ids.len > 0) gpa.free(sep_ids);
        if (parsed.value.separator) |sep| {
            if (sep.len > 0) {
                sep_ids = backend.tok().encode(gpa, sep, false) catch {
                    try respondError(req, .bad_request, "failed to tokenize separator");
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
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            .err => |err| try respondSessionError(req, err),
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    // POST /v1/sessions/{id}/fork or DELETE /v1/sessions/{id}
    if (std.mem.startsWith(u8, path, "/v1/sessions/")) {
        const rest = path["/v1/sessions/".len..];
        if (method == .POST and std.mem.endsWith(u8, rest, "/fork")) {
            const id_str = rest[0 .. rest.len - "/fork".len];
            const sid = std.fmt.parseInt(scheduler.SessionId, id_str, 10) catch {
                try respondControlError(req, .bad_request, "invalid session id");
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
                    try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
                },
                .err => |err| try respondSessionError(req, err),
                else => try respondControlError(req, .internal_server_error, "unexpected response"),
            }
            return;
        }
        if (method == .DELETE) {
            const sid = std.fmt.parseInt(scheduler.SessionId, rest, 10) catch {
                try respondControlError(req, .bad_request, "invalid session id");
                return;
            };
            switch (hub.runControl(.{ .delete_session = sid })) {
                .deleted => {
                    var buf: [128]u8 = undefined;
                    const resp_body = std.mem.print(&buf, "{{\"deleted\":true,\"id\":{d}}}\n", .{sid}) catch "{\"deleted\":true}\n";
                    try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
                },
                .err => |err| try respondSessionError(req, err),
                else => try respondControlError(req, .internal_server_error, "unexpected response"),
            }
            return;
        }
    }

    try respondError(req, .not_found, "unknown sessions endpoint");
}

fn handleCache(
    gpa: Allocator,
    backend: Backend,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const hub = backend.multiHub();

    // GET /v1/cache/stats (or GET /v1/cache)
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
                try req.respond(resp_body, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    // DELETE /v1/cache/namespace/<id>
    if (method == .DELETE and std.mem.startsWith(u8, path, "/v1/cache/namespace/")) {
        const ns = path["/v1/cache/namespace/".len..];
        if (ns.len == 0 or !std.unicode.utf8ValidateSlice(ns)) {
            try respondControlError(req, .bad_request, "invalid or empty namespace");
            return;
        }
        const ns_hash = disk_cache.hashNamespace(ns);
        switch (hub.runControl(.{ .evict_cache_namespace = ns_hash })) {
            .cache_evicted => |ev| {
                var out: std.ArrayList(u8) = .empty;
                defer out.deinit(gpa);
                try out.appendSlice(gpa, "{\"namespace\":");
                try appendJsonString(gpa, &out, ns);
                try out.print(
                    gpa,
                    ",\"ram_pages_freed\":{d},\"ram_checkpoints_freed\":{d},\"ram_bytes_freed\":{d},\"disk_bytes_freed\":{d}}}\n",
                    .{ ev.ram_pages_freed, ev.ram_checkpoints_freed, ev.ram_bytes_freed, ev.disk_bytes_freed },
                );
                try req.respond(out.items, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    // POST /v1/cache/pin
    if (method == .POST and std.mem.eql(u8, path, "/v1/cache/pin")) {
        const body = (try readBodyOr413(gpa, req, true)) orelse return;
        defer gpa.free(body);
        const parsed = std.json.parseFromSlice(CachePinRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try respondControlError(req, .bad_request, "invalid JSON payload");
            return;
        };
        defer parsed.deinit();
        const ns = parsed.value.namespace;
        if (ns.len == 0 or !std.unicode.utf8ValidateSlice(ns)) {
            try respondControlError(req, .bad_request, "namespace must not be empty");
            return;
        }
        const pinned = parsed.value.pinned orelse true;
        const ns_hash = disk_cache.hashNamespace(ns);
        switch (hub.runControl(.{ .pin_cache_namespace = .{ .ns_hash = ns_hash, .pinned = pinned } })) {
            .cache_pinned => |pr| {
                var out: std.ArrayList(u8) = .empty;
                defer out.deinit(gpa);
                try out.appendSlice(gpa, "{\"namespace\":");
                try appendJsonString(gpa, &out, ns);
                try out.print(
                    gpa,
                    ",\"pinned\":{},\"ram_nodes_updated\":{d},\"disk_blocks_updated\":{d}}}\n",
                    .{ pinned, pr.ram_nodes_updated, pr.disk_blocks_updated },
                );
                try req.respond(out.items, .{ .status = .ok, .extra_headers = &control_json_headers });
            },
            else => try respondControlError(req, .internal_server_error, "unexpected response"),
        }
        return;
    }

    try respondControlError(req, .not_found, "unknown cache endpoint");
}

fn respondSessionError(
    req: *std.http.Server.Request,
    err: scheduler.Error,
) std.http.Server.Request.ExpectContinueError!void {
    switch (err) {
        error.SessionNotFound => try respondControlError(req, .not_found, "session not found"),
        error.SessionBusy => try respondControlError(req, .conflict, "session is busy or all VRAM slots are active"),
        error.EmptyPrompt => try respondControlError(req, .bad_request, "empty prompt"),
        error.EmptyMerge => try respondControlError(req, .bad_request, "session_ids must not be empty"),
        error.ContextExceeded => try respondControlError(req, .bad_request, "prompt exceeds max_ctx"),
        error.OutOfPages => try respondControlError(req, .service_unavailable, "physical KV page pool exhausted"),
        else => try respondControlError(req, .internal_server_error, "session operation failed"),
    }
}

fn readRequestBody(gpa: Allocator, req: *std.http.Server.Request) (std.http.Server.Request.ExpectContinueError || std.Io.Reader.LimitedAllocError)![]u8 {
    var transfer_buf: [8192]u8 = undefined;
    const reader = req.readerExpectContinue(&transfer_buf) catch |err| return err;
    return try reader.allocRemaining(gpa, .limited(max_body_bytes));
}

/// Reads the request body up to `max_body_bytes`, answering HTTP `413 Payload Too Large`
/// instead of dropping the connection when exceeded (`#51`).
fn readBodyOr413(
    gpa: Allocator,
    req: *std.http.Server.Request,
    is_control: bool,
) (std.http.Server.Request.ExpectContinueError || std.Io.Reader.LimitedAllocError)!?[]u8 {
    if (req.head.content_length) |cl| {
        if (cl > max_body_bytes) {
            req.head.keep_alive = false;
            if (is_control) {
                try respondControlError(req, .payload_too_large, "request body exceeds 32 MiB limit");
            } else {
                try respondError(req, .payload_too_large, "request body exceeds 32 MiB limit");
            }
            return null;
        }
    }
    return readRequestBody(gpa, req) catch |err| switch (err) {
        error.StreamTooLong => {
            req.head.keep_alive = false;
            if (is_control) {
                try respondControlError(req, .payload_too_large, "request body exceeds 32 MiB limit");
            } else {
                try respondError(req, .payload_too_large, "request body exceeds 32 MiB limit");
            }
            return null;
        },
        else => return err,
    };
}

fn respondErrorWithHeaders(
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
    headers: []const std.http.Header,
) std.http.Server.Request.ExpectContinueError!void {
    var buf: [512]u8 = undefined;
    const body = std.mem.print(
        &buf,
        "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\"}}}}\n",
        .{message},
    ) catch "{\"error\":{\"message\":\"request error\"}}\n";
    try req.respond(body, .{ .status = status, .extra_headers = headers });
}

fn respondError(
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
) std.http.Server.Request.ExpectContinueError!void {
    try respondErrorWithHeaders(req, status, message, &json_headers);
}

fn respondControlError(
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
) std.http.Server.Request.ExpectContinueError!void {
    try respondErrorWithHeaders(req, status, message, &control_json_headers);
}

fn writeSseErrorAndEnd(bw: *std.http.BodyWriter, err: session.Error) std.Io.Writer.Error!void {
    const msg = switch (err) {
        error.ContextExceeded => "prompt exceeds max_ctx",
        error.EmptyPrompt => "empty prompt",
        else => "generation failed",
    };
    var buf: [256]u8 = undefined;
    const event = std.mem.print(
        &buf,
        "data: {{\"error\":{{\"message\":\"{s}\",\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
        .{msg},
    ) catch "data: {\"error\":{\"message\":\"generation failed\"}}\n\ndata: [DONE]\n\n";
    try bw.writer.writeAll(event);
    try bw.writer.flush();
    try bw.flush();
    try bw.end();
}

fn serverSnapshotFromTelemetry(active_model: []const u8, t: TelemetrySnapshot) metrics.ServerSnapshot {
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
        .elastic_enabled = t.elastic_enabled,
        .auto_vram = t.auto_vram,
        .moe_vram_mib = t.moe_vram_mib,
        .moe_resident_pct = t.moe_resident_pct,
        .moe_hit_rate = t.moe_hit_rate,
        .moe_policy = t.moe_policy.asStr(),
    };
}

fn recordRequestMetrics(
    mstore: *metrics.MetricsStore,
    backend: Backend,
    stats: session.GenerateStats,
    streamed: bool,
    tool_calls_count: u32,
    finish_reason: []const u8,
) void {
    var rec: metrics.RequestRecord = .{
        .stream = streamed,
        .prompt_tokens = stats.prompt_tokens,
        .cached_tokens = stats.cached_tokens,
        .completion_tokens = stats.completion_tokens,
        .prompt_ms = stats.ttft_ms,
        .prompt_tps = stats.prompt_per_second,
        .ttft_ms = stats.ttft_ms,
        .decode_ms = stats.decode_ms,
        .decode_tps = stats.tok_per_sec,
        .mtp_accepted = stats.mtp_accepted,
        .mtp_drafted = stats.mtp_drafted,
        .tool_calls = tool_calls_count,
        .vram_used_mib = backend.telemetry().vram_used_mib,
    };
    rec.setFinishReason(finish_reason);
    mstore.record(rec);
}

fn handleChatCompletions(
    gpa: Allocator,
    io: std.Io,
    backend: Backend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    // Capture optional cache & tool-mode headers before reading body (readerExpectContinue invalidates head strings).
    var hdr_policy_buf: [32]u8 = undefined;
    const hdr_policy = copyRequestHeader(req, "x-neutrino-cache-policy", &hdr_policy_buf);
    var hdr_ns_buf: [128]u8 = undefined;
    const hdr_ns = copyRequestHeader(req, "x-neutrino-namespace", &hdr_ns_buf) orelse
        copyRequestHeader(req, "x-session-key", &hdr_ns_buf);
    var hdr_tool_mode_buf: [16]u8 = undefined;
    const hdr_tool_mode = copyRequestHeader(req, "x-neutrino-tool-mode", &hdr_tool_mode_buf);

    const body = (try readBodyOr413(gpa, req, false)) orelse return;
    defer gpa.free(body);

    const parsed = std.json.parseFromSlice(ChatRequest, gpa, body, .{
        .ignore_unknown_fields = true,
    }) catch {
        try respondError(req, .bad_request, "invalid JSON payload");
        return;
    };
    defer parsed.deinit();
    const payload = parsed.value;

    if (payload.messages.len == 0) {
        try respondError(req, .bad_request, "messages must not be empty");
        return;
    }

    var raw_images: std.ArrayList(vision.RgbImage) = .empty;
    defer {
        for (raw_images.items) |*img| {
            if (img.pixels.len > 0) img.deinit(gpa);
        }
        raw_images.deinit(gpa);
    }

    var built = buildChatMessages(gpa, payload.messages, &raw_images) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try respondError(req, .bad_request, "invalid or unsupported image in image_url (supported: base64 PNG, baseline JPEG, BMP, PPM)");
            return;
        },
    };
    defer built.deinit(gpa);

    if (raw_images.items.len > 0 and !backend.hasVision()) {
        try respondError(req, .bad_request, "vision input requires starting neutrino-serve with --mmproj <mmproj.gguf>");
        return;
    }

    const has_tools = toolsEnabled(payload);
    var tools_block: ?[]u8 = null;
    defer if (tools_block) |tb| gpa.free(tb);
    if (has_tools) {
        tools_block = try tool_call.formatToolsSection(gpa, payload.tools.?);
    }

    // Early byte-length context check before BPE tokenization (#52).
    var total_input_bytes: usize = if (tools_block) |tb| tb.len else 0;
    for (built.msgs) |m| total_input_bytes += m.content.len + m.reasoning_content.len + m.tool_calls_xml.len;
    if (backend.tok().exceedsMaxContextBytes(total_input_bytes, backend.maxContext())) {
        try respondError(req, .bad_request, "prompt exceeds max_ctx");
        return;
    }

    const effort = resolveReasoningEffort(payload, config.default_reasoning_effort);
    const prompt_ids = backend.tok().encodeChat(gpa, built.msgs, .{
        .reasoning_effort = effort,
        .add_generation_prompt = true,
        .tools_block = tools_block,
    }) catch |err| {
        const msg = switch (err) {
            error.InvalidRole => "unsupported message role for this chat template",
            error.UnsupportedTools => "tools are not supported by this model's chat template",
            else => "failed to tokenize messages",
        };
        try respondError(req, .bad_request, msg);
        return;
    };
    defer gpa.free(prompt_ids);
    if (prompt_ids.len >= backend.maxContext()) {
        try respondError(req, .bad_request, "prompt exceeds max_ctx");
        return;
    }

    var stop_buf: [max_stop_sequences][]const u8 = undefined;
    const stop_seqs = extractStopSequences(payload.stop, &stop_buf);

    const raw_policy = payload.cache_policy orelse hdr_policy;
    const cache_policy: page_cache.CachePolicy = if (raw_policy) |rp|
        page_cache.CachePolicy.parse(rp) orelse {
            try respondError(req, .bad_request, "invalid cache_policy (expected: normal, ephemeral, pin)");
            return;
        }
    else
        .normal;
    const cache_ns_hash = disk_cache.hashNamespace(payload.cache_namespace orelse payload.session_key orelse hdr_ns);

    var single_tool_buf: [1][]const u8 = undefined;
    const tool_ctrl = openai.resolveToolControl(payload, hdr_tool_mode, &single_tool_buf) catch {
        try respondError(req, .bad_request, "invalid tool_mode or tool_choice (expected: auto, none, required)");
        return;
    };

    const gen_opts: session.GenerateOptions = .{
        .max_tokens = payload.max_completion_tokens orelse payload.max_tokens orelse 10240,
        .sampling = .{
            .temperature = payload.temperature orelse 0.0,
            .top_p = payload.top_p orelse 0.95,
            .top_k = payload.top_k orelse 40,
            .seed = payload.seed orelse 0,
        },
        .reasoning_effort = effort,
        .stop_sequences = stop_seqs,
        .cache_policy = cache_policy,
        .cache_namespace_hash = cache_ns_hash,
        .tool_mode = tool_ctrl.mode,
        .allowed_tools = tool_ctrl.allowed_tools,
    };
    const is_stream = payload.stream orelse false;
    const created: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).toNanoseconds(), std.time.ns_per_s));

    if (is_stream) {
        var stream_buf: [4096]u8 = undefined;
        var bw = try req.respondStreaming(&stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &sse_headers,
            },
        });
        var sse_ctx: SseChatContext = .{
            .gpa = gpa,
            .bw = &bw,
            .model = backend.modelName(),
            .req_id = req_id,
            .created = created,
            .scratch = .empty,
            .tool_parser = tool_call.StreamParser.initWithTools(gpa, has_tools, payload.tools),
        };
        defer sse_ctx.scratch.deinit(gpa);
        defer sse_ctx.tool_parser.deinit();

        // Emit initial role chunk per OpenAI streaming spec.
        sse_ctx.writeRoleHeader() catch return;

        const stats = backend.generate(prompt_ids, gen_opts, .{
            .ctx = &sse_ctx,
            .emitFn = SseChatContext.onDelta,
        }, payload.session_id, raw_images.items) catch |err| {
            std.log.err("chat stream #{d} failed: {t}", .{ req_id, err });
            // Always terminate the chunked SSE stream with an error event (#51).
            writeSseErrorAndEnd(&bw, err) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        };

        const finish_str = sse_ctx.writeFinal(stats) catch {
            req.head.keep_alive = false;
            return error.WriteFailed;
        };
        bw.end() catch {
            req.head.keep_alive = false;
            return error.WriteFailed;
        };
        logStats("chat", true, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, true, sse_ctx.tool_parser.call_count, finish_str);
    } else {
        var acc: CollectContext = .{ .gpa = gpa };
        defer acc.deinit();

        const stats = backend.generate(prompt_ids, gen_opts, .{
            .ctx = &acc,
            .emitFn = CollectContext.onDelta,
        }, payload.session_id, raw_images.items) catch |err| {
            const msg = switch (err) {
                error.ContextExceeded => "prompt exceeds max_ctx",
                error.EmptyPrompt => "empty prompt",
                else => "generation failed",
            };
            try respondError(req, .bad_request, msg);
            return;
        };

        var clean_content: std.ArrayList(u8) = .empty;
        defer clean_content.deinit(gpa);
        var parsed_calls: std.ArrayList(tool_call.ToolCall) = .empty;
        defer {
            for (parsed_calls.items) |*tc| tc.deinit(gpa);
            parsed_calls.deinit(gpa);
        }

        const content_to_emit: []const u8 = if (has_tools) blk: {
            var sp = tool_call.StreamParser.initWithTools(gpa, true, payload.tools);
            defer sp.deinit();
            const CollectSink = struct {
                gpa: Allocator,
                text: *std.ArrayList(u8),
                calls: *std.ArrayList(tool_call.ToolCall),

                fn onText(self: *@This(), s: []const u8) anyerror!void {
                    try self.text.appendSlice(self.gpa, s);
                }

                fn onCall(self: *@This(), _: u32, call: *const tool_call.ToolCall) anyerror!void {
                    const id_dup = try self.gpa.dupe(u8, call.id);
                    errdefer self.gpa.free(id_dup);
                    const name_dup = try self.gpa.dupe(u8, call.name);
                    errdefer self.gpa.free(name_dup);
                    const args_dup = try self.gpa.dupe(u8, call.arguments);
                    errdefer self.gpa.free(args_dup);
                    try self.calls.append(self.gpa, .{
                        .id = id_dup,
                        .name = name_dup,
                        .arguments = args_dup,
                    });
                }
            };
            var sink: CollectSink = .{ .gpa = gpa, .text = &clean_content, .calls = &parsed_calls };
            sp.feed(acc.content.items, &sink, CollectSink.onText, CollectSink.onCall) catch return error.OutOfMemory;
            sp.finish(&sink, CollectSink.onText, CollectSink.onCall) catch return error.OutOfMemory;
            break :blk clean_content.items;
        } else acc.content.items;

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try openai.formatChatResponseForModel(gpa, &out, backend.modelName(), req_id, created, content_to_emit, acc.reasoning.items, parsed_calls.items, stats);
        try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
        const finish_str = if (stats.finish_reason == .length)
            "length"
        else if (parsed_calls.items.len > 0)
            "tool_calls"
        else
            stats.finish_reason.asStr();
        logStats("chat", false, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, false, @intCast(parsed_calls.items.len), finish_str);
    }
}

fn handleCompletions(
    gpa: Allocator,
    io: std.Io,
    backend: Backend,
    mstore: *metrics.MetricsStore,
    req: *std.http.Server.Request,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    var hdr_policy_buf: [32]u8 = undefined;
    const hdr_policy = copyRequestHeader(req, "x-neutrino-cache-policy", &hdr_policy_buf);
    var hdr_ns_buf: [128]u8 = undefined;
    const hdr_ns = copyRequestHeader(req, "x-neutrino-namespace", &hdr_ns_buf) orelse
        copyRequestHeader(req, "x-session-key", &hdr_ns_buf);

    const body = (try readBodyOr413(gpa, req, false)) orelse return;
    defer gpa.free(body);

    const parsed = std.json.parseFromSlice(CompletionRequest, gpa, body, .{
        .ignore_unknown_fields = true,
    }) catch {
        try respondError(req, .bad_request, "invalid JSON payload");
        return;
    };
    defer parsed.deinit();
    const payload = parsed.value;

    if (backend.tok().exceedsMaxContextBytes(payload.prompt.len, backend.maxContext())) {
        try respondError(req, .bad_request, "prompt exceeds max_ctx");
        return;
    }

    const prompt_ids = backend.tok().encode(gpa, payload.prompt, true) catch {
        try respondError(req, .bad_request, "failed to tokenize prompt");
        return;
    };
    defer gpa.free(prompt_ids);
    if (prompt_ids.len == 0) {
        try respondError(req, .bad_request, "prompt must not be empty");
        return;
    }
    if (prompt_ids.len >= backend.maxContext()) {
        try respondError(req, .bad_request, "prompt exceeds max_ctx");
        return;
    }

    var stop_buf: [max_stop_sequences][]const u8 = undefined;
    const stop_seqs = extractStopSequences(payload.stop, &stop_buf);

    const raw_policy = payload.cache_policy orelse hdr_policy;
    const cache_policy: page_cache.CachePolicy = if (raw_policy) |rp|
        page_cache.CachePolicy.parse(rp) orelse {
            try respondError(req, .bad_request, "invalid cache_policy (expected: normal, ephemeral, pin)");
            return;
        }
    else
        .normal;
    const cache_ns_hash = disk_cache.hashNamespace(payload.cache_namespace orelse payload.session_key orelse hdr_ns);

    const gen_opts: session.GenerateOptions = .{
        .max_tokens = payload.max_tokens orelse 256,
        .sampling = .{
            .temperature = payload.temperature orelse 0.0,
            .top_p = payload.top_p orelse 0.95,
            .top_k = payload.top_k orelse 40,
            .seed = payload.seed orelse 0,
        },
        .reasoning_effort = .off,
        .stop_sequences = stop_seqs,
        .cache_policy = cache_policy,
        .cache_namespace_hash = cache_ns_hash,
    };
    const is_stream = payload.stream orelse false;
    const created: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).toNanoseconds(), std.time.ns_per_s));

    if (is_stream) {
        var stream_buf: [4096]u8 = undefined;
        var bw = try req.respondStreaming(&stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &sse_headers,
            },
        });
        var sse_ctx: SseCompletionContext = .{
            .gpa = gpa,
            .bw = &bw,
            .model = backend.modelName(),
            .req_id = req_id,
            .created = created,
            .scratch = .empty,
        };
        defer sse_ctx.scratch.deinit(gpa);

        const stats = backend.generate(prompt_ids, gen_opts, .{
            .ctx = &sse_ctx,
            .emitFn = SseCompletionContext.onDelta,
        }, payload.session_id, &.{}) catch |err| {
            std.log.err("completion stream #{d} failed: {t}", .{ req_id, err });
            writeSseErrorAndEnd(&bw, err) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        };

        sse_ctx.writeFinal(stats) catch {
            req.head.keep_alive = false;
            return error.WriteFailed;
        };
        bw.end() catch {
            req.head.keep_alive = false;
            return error.WriteFailed;
        };
        logStats("cmpl", true, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, true, 0, stats.finish_reason.asStr());
    } else {
        var acc: CollectContext = .{ .gpa = gpa };
        defer acc.deinit();

        const stats = backend.generate(prompt_ids, gen_opts, .{
            .ctx = &acc,
            .emitFn = CollectContext.onDelta,
        }, payload.session_id, &.{}) catch |err| {
            const msg = switch (err) {
                error.ContextExceeded => "prompt exceeds max_ctx",
                else => "generation failed",
            };
            try respondError(req, .bad_request, msg);
            return;
        };

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try openai.formatCompletionResponseForModel(gpa, &out, backend.modelName(), req_id, created, acc.content.items, stats);
        try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
        logStats("cmpl", false, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, false, 0, stats.finish_reason.asStr());
    }
}

fn logStats(kind: []const u8, streamed: bool, req_id: u64, stats: session.GenerateStats) void {
    const acc_pct: f64 = if (stats.mtp_drafted > 0)
        100.0 * @as(f64, @floatFromInt(stats.mtp_accepted)) / @as(f64, @floatFromInt(stats.mtp_drafted))
    else
        0.0;
    std.debug.print(
        "[#{d}] {s} stream={} prompt={d} ({d:.1} tok/s) gen={d} ttft={d:.1}ms dec={d:.1}ms ({d:.1} tok/s) mtp_acc={d:.1}% ({d}/{d}) stop={s}\n",
        .{
            req_id,
            kind,
            streamed,
            stats.prompt_tokens,
            stats.prompt_per_second,
            stats.completion_tokens,
            stats.ttft_ms,
            stats.decode_ms,
            stats.tok_per_sec,
            acc_pct,
            stats.mtp_accepted,
            stats.mtp_drafted,
            stats.finish_reason.asStr(),
        },
    );
}

const CollectContext = struct {
    gpa: Allocator,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,

    fn deinit(self: *CollectContext) void {
        self.content.deinit(self.gpa);
        self.reasoning.deinit(self.gpa);
    }

    fn onDelta(ctx: *anyopaque, kind: session.DeltaKind, text: []const u8) session.Error!void {
        const self: *CollectContext = @ptrCast(@alignCast(ctx));
        switch (kind) {
            .content => try self.content.appendSlice(self.gpa, text),
            .reasoning => try self.reasoning.appendSlice(self.gpa, text),
        }
    }
};

const SseChatContext = struct {
    gpa: Allocator,
    bw: *std.http.BodyWriter,
    model: []const u8,
    req_id: u64,
    created: i64,
    scratch: std.ArrayList(u8),
    tool_parser: tool_call.StreamParser,

    fn writeRoleHeader(self: *SseChatContext) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":",
            .{ self.req_id, self.created },
        );
        try appendJsonString(self.gpa, &self.scratch, self.model);
        try self.scratch.appendSlice(
            self.gpa,
            ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
        );
        try self.bw.writer.writeAll(self.scratch.items);
        // Zig 0.17 `BodyWriter.flush()` only flushes `http_protocol_output`, not
        // `bw.writer`'s 4 KiB buffer; drain `bw.writer` first for live token streaming.
        try self.bw.writer.flush();
        try self.bw.flush();
    }

    fn emitTextChunk(self: *SseChatContext, text: []const u8) anyerror!void {
        self.scratch.clearRetainingCapacity();
        try openai.formatChatSseChunkForModel(self.gpa, &self.scratch, self.model, self.req_id, self.created, .content, text);
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.writer.flush();
        try self.bw.flush();
    }

    fn emitToolCallChunk(self: *SseChatContext, index: u32, call: *const tool_call.ToolCall) anyerror!void {
        self.scratch.clearRetainingCapacity();
        try openai.formatChatToolCallSseChunkForModel(self.gpa, &self.scratch, self.model, self.req_id, self.created, index, call);
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.writer.flush();
        try self.bw.flush();
    }

    fn onDelta(ctx: *anyopaque, kind: session.DeltaKind, text: []const u8) session.Error!void {
        const self: *SseChatContext = @ptrCast(@alignCast(ctx));
        switch (kind) {
            .reasoning => {
                self.scratch.clearRetainingCapacity();
                try openai.formatChatSseChunkForModel(self.gpa, &self.scratch, self.model, self.req_id, self.created, .reasoning, text);
                self.bw.writer.writeAll(self.scratch.items) catch return error.CallbackFailed;
                self.bw.writer.flush() catch return error.CallbackFailed;
                self.bw.flush() catch return error.CallbackFailed;
            },
            .content => {
                self.tool_parser.feed(text, self, emitTextChunk, emitToolCallChunk) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.CallbackFailed,
                };
            },
        }
    }

    fn writeFinal(self: *SseChatContext, stats: session.GenerateStats) (Allocator.Error || std.Io.Writer.Error)![]const u8 {
        self.tool_parser.finish(self, emitTextChunk, emitToolCallChunk) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.WriteFailed,
        };
        const finish_str = if (stats.finish_reason == .length)
            "length"
        else if (self.tool_parser.call_count > 0)
            "tool_calls"
        else
            stats.finish_reason.asStr();
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":",
            .{ self.req_id, self.created },
        );
        try appendJsonString(self.gpa, &self.scratch, self.model);
        try self.scratch.print(
            self.gpa,
            ",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"cached_tokens\":{d},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"mtp_accepted\":{d},\"mtp_drafted\":{d}}}}}\n\ndata: [DONE]\n\n",
            .{
                finish_str,
                stats.prompt_tokens,
                stats.completion_tokens,
                stats.prompt_tokens + stats.completion_tokens,
                stats.ttft_ms,
                stats.prompt_per_second,
                stats.cached_tokens,
                stats.ttft_ms,
                stats.decode_ms,
                stats.tok_per_sec,
                stats.mtp_accepted,
                stats.mtp_drafted,
            },
        );
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.writer.flush();
        try self.bw.flush();
        return finish_str;
    }
};

const SseCompletionContext = struct {
    gpa: Allocator,
    bw: *std.http.BodyWriter,
    model: []const u8,
    req_id: u64,
    created: i64,
    scratch: std.ArrayList(u8),

    fn onDelta(ctx: *anyopaque, _: session.DeltaKind, text: []const u8) session.Error!void {
        const self: *SseCompletionContext = @ptrCast(@alignCast(ctx));
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":",
            .{ self.req_id, self.created },
        );
        try appendJsonString(self.gpa, &self.scratch, self.model);
        try self.scratch.appendSlice(self.gpa, ",\"choices\":[{\"index\":0,\"text\":");
        try appendJsonString(self.gpa, &self.scratch, text);
        try self.scratch.appendSlice(self.gpa, ",\"finish_reason\":null}]}\n\n");
        self.bw.writer.writeAll(self.scratch.items) catch return error.CallbackFailed;
        self.bw.writer.flush() catch return error.CallbackFailed;
        self.bw.flush() catch return error.CallbackFailed;
    }

    fn writeFinal(self: *SseCompletionContext, stats: session.GenerateStats) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":",
            .{ self.req_id, self.created },
        );
        try appendJsonString(self.gpa, &self.scratch, self.model);
        try self.scratch.print(
            self.gpa,
            ",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2}}}}}\n\ndata: [DONE]\n\n",
            .{
                stats.finish_reason.asStr(),
                stats.prompt_tokens,
                stats.completion_tokens,
                stats.prompt_tokens + stats.completion_tokens,
                stats.ttft_ms,
                stats.prompt_per_second,
                stats.ttft_ms,
                stats.decode_ms,
                stats.tok_per_sec,
            },
        );
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.writer.flush();
        try self.bw.flush();
    }
};

test "embedded Web UI and metrics HTML are present" {
    try std.testing.expect(std.mem.startsWith(u8, ui_html, "<!doctype html>"));
    try std.testing.expect(std.mem.find(u8, ui_html, "/v1/chat/completions") != null);
    try std.testing.expect(std.mem.startsWith(u8, metrics_html, "<!doctype html>"));
    try std.testing.expect(std.mem.find(u8, metrics_html, "/v1/metrics") != null);
}

test "security validators block DNS rebinding, cross-origin control, non-JSON POST, and bad Bearer (#44)" {
    // Host validation
    try std.testing.expect(isAllowedHost("127.0.0.1:8081", "127.0.0.1", 8081));
    try std.testing.expect(isAllowedHost("localhost:8081", "127.0.0.1", 8081));
    try std.testing.expect(isAllowedHost("[::1]:8081", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedHost("evil.com:8081", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedHost("127.0.0.1:9999", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedHost(null, "127.0.0.1", 8081));
    try std.testing.expect(isAllowedHost("anything.lan:8081", "0.0.0.0", 8081));

    // Control Origin validation
    try std.testing.expect(isAllowedControlOrigin(null, "127.0.0.1", 8081));
    try std.testing.expect(isAllowedControlOrigin("http://127.0.0.1:8081", "127.0.0.1", 8081));
    try std.testing.expect(isAllowedControlOrigin("http://localhost:8081", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedControlOrigin("https://evil.example", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedControlOrigin("http://127.0.0.1:3000", "127.0.0.1", 8081));

    // Content-Type JSON enforcement
    try std.testing.expect(isJsonContentType("application/json"));
    try std.testing.expect(isJsonContentType("Application/JSON; charset=utf-8"));
    try std.testing.expect(!isJsonContentType("text/plain"));
    try std.testing.expect(!isJsonContentType(null));

    // Bearer token auth
    try std.testing.expect(checkBearerAuth("Bearer secret123", "secret123"));
    try std.testing.expect(checkBearerAuth("bearer secret123", "secret123"));
    try std.testing.expect(!checkBearerAuth("Bearer wrong", "secret123"));
    try std.testing.expect(!checkBearerAuth("Basic abc", "secret123"));
    try std.testing.expect(!checkBearerAuth(null, "secret123"));

    // Control path classification includes /v1/cache/* (#69)
    try std.testing.expect(isControlPath("/v1/cache"));
    try std.testing.expect(isControlPath("/v1/cache/stats"));
    try std.testing.expect(isControlPath("/v1/cache/pin"));
    try std.testing.expect(isControlPath("/v1/cache/namespace/sess-1"));
    try std.testing.expect(!isControlPath("/v1/chat/completions"));
}
