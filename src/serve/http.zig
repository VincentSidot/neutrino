//! OpenAI-compatible HTTP/1.1 + SSE server entry point and request router.
//!
//! Cohesive route/transport modules (`#89`):
//! - `http_transport.zig`: socket timeouts, Host/Origin/Bearer/CSRF checks,
//!   `readBodyOr413`, JSON/SSE error framing, and shared header tables.
//! - `control_http.zig`: `/`, `/metrics`, `/v1/metrics`, `/health`, `/v1/models`,
//!   `/v1/vram/budget`, `/v1/sessions*`, and `/v1/cache*`.
//! - `chat_http.zig`: `/v1/chat/completions` and `/v1/completions` (JSON + SSE).
//! - `audio_http.zig`: `/v1/audio/*` (STT, streaming TTS, Jev-Tiny decide).
//! - `image_http.zig`: `/v1/images/*` (Qwen-Image-2.1 & Ideogram 4.6).
//! - `vision_http.zig`: `/v1/vision/score` (native 1-pass `VQAScore`, `#113`).

const std = @import("std");
const log = std.log.scoped(.http);
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const spec_mod = @import("spec.zig");
const session = @import("session.zig");
const scheduler = @import("scheduler.zig");
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const audio_http = @import("audio_http.zig");
const image_http = @import("image_http.zig");
const vision_http = @import("vision_http.zig");
const hub_mod = @import("hub.zig");
const transport = @import("http_transport.zig");
const control_http = @import("control_http.zig");
const chat_http = @import("chat_http.zig");
const nemochonk_backend = @import("nemochonk_backend.zig");

const Allocator = std.mem.Allocator;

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

const MultiClientHub = hub_mod.MultiClientHub;

/// Comptime-specialized backend handle so multi-client builds never compile or
/// instantiate `DefaultSession` (and solo builds never compile `ContinuousScheduler`, `#63`).
const Backend = if (scheduler.is_multi_client) struct {
    hub: *MultiClientHub,

    /// Returns the loaded BPE tokenizer.
    pub fn tok(self: @This()) *const tokenizer.Tokenizer {
        return &self.hub.sched.tok;
    }

    /// Returns the advertised model identifier.
    pub fn modelName(self: @This()) []const u8 {
        return self.hub.sched.model_name;
    }

    /// Returns the maximum context length in tokens.
    pub fn maxContext(_: @This()) u32 {
        return scheduler.ContinuousScheduler.max_ctx;
    }

    /// Returns a lock-protected server telemetry snapshot.
    pub fn telemetry(self: @This()) TelemetrySnapshot {
        return self.hub.snapshotTelemetry();
    }

    /// True when an ephemeral vision encoder is loaded.
    pub fn hasVision(self: @This()) bool {
        return self.hub.sched.hasVision();
    }

    /// Submits a generation request through `MultiClientHub`.
    pub fn generate(
        self: @This(),
        prompt_ids: []const u32,
        opts: session.GenerateOptions,
        sink: ?session.DeltaSink,
        session_id: ?scheduler.SessionId,
        raw_images: []vision.RgbImage,
    ) session.Error!session.GenerateStats {
        return self.hub.generate(prompt_ids, opts, sink, session_id, raw_images);
    }

    /// Returns the underlying `MultiClientHub` for control-plane RPCs.
    pub fn multiHub(self: @This()) *MultiClientHub {
        return self.hub;
    }
} else struct {
    sess: *session.DefaultSession,

    /// Returns the loaded BPE tokenizer.
    pub fn tok(self: @This()) *const tokenizer.Tokenizer {
        return &self.sess.tok;
    }

    /// Returns the advertised model identifier.
    pub fn modelName(self: @This()) []const u8 {
        return self.sess.model_name;
    }

    /// Returns the maximum context length in tokens.
    pub fn maxContext(_: @This()) u32 {
        return session.DefaultSession.maxContext();
    }

    /// Returns a telemetry snapshot for the solo session.
    pub fn telemetry(self: @This()) TelemetrySnapshot {
        return .{
            .max_ctx = session.DefaultSession.maxContext(),
            .prefill_rows = spec_mod.default.prefill_model.limits.max_rows,
            .vram_used_mib = self.sess.vram_used_mib,
            .vram_total_mib = self.sess.vram_total_mib,
            .active_slots = 0,
            .max_slots = 1,
            .queued_requests = 0,
            .kv_used_tokens = self.sess.live_tokens.items.len,
            .kv_total_tokens = session.DefaultSession.maxContext(),
            .shared_prefix_pages = 0,
            .aggregate_decode_tps = 0.0,
        };
    }

    /// Vision is unavailable in solo mode.
    pub fn hasVision(_: @This()) bool {
        return false;
    }

    /// Runs synchronous single-client generation on `DefaultSession`.
    pub fn generate(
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
    log.info(
        "neutrino-serve (multi-client) listening on http://{s}:{d} (model={s}, max_ctx={d}, slots={d}, vram={d}/{d} MiB)",
        .{ config.host, config.port, sched.model_name, scheduler.ContinuousScheduler.max_ctx, ps.max_slots, ps.vram_used_mib, ps.vram_total_mib },
    );

    const accept_thread = std.Thread.spawn(.{}, acceptLoop, .{ &hub, &listener }) catch return error.OutOfMemory;
    defer {
        hub.stopping.store(true, .release);
        accept_thread.detach();
    }

    if (sched.elasticStats() != null) {
        if (config.auto_vram) {
            log.info(
                "auto-vram guard enabled (ceiling={d} MiB, step={d} MiB, cooldown={d} ms)",
                .{ config.vram_high_water_mib, config.vram_step_mib, config.vram_grow_cooldown_ms },
            );
        }
        const guard_thread = std.Thread.spawn(.{}, autoVramWatchdogLoop, .{&hub}) catch return error.OutOfMemory;
        guard_thread.detach();
    }

    hub.runSchedulerLoop();
}

/// Starts the blocking HTTP/1.1 server loop and serves requests sequentially
/// against `sess`.
pub fn serve(
    gpa: Allocator,
    io: std.Io,
    sess: *session.DefaultSession,
    config: Config,
) Error!void {
    const addr = std.Io.net.IpAddress.parse(config.host, config.port) catch return error.InvalidAddress;
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    log.info(
        "neutrino-serve listening on http://{s}:{d} (model={s}, max_ctx={d}, vram={d}/{d} MiB)",
        .{ config.host, config.port, sess.model_name, session.DefaultSession.maxContext(), sess.vram_used_mib, sess.vram_total_mib },
    );

    var mstore = metrics.MetricsStore.init(io);
    var req_seq: std.atomic.Value(u64) = .init(0);
    while (true) {
        const stream = listener.accept(io) catch |err| {
            log.err("accept failed: {t}", .{err});
            continue;
        };
        defer stream.close(io);
        transport.setSocketReadTimeout(stream, @min(config.read_timeout_sec, 10));
        handleConnection(gpa, io, Backend{ .sess = sess }, &mstore, config, stream, &req_seq, false);
    }
}

const NemoChonkConnCtx = struct {
    gpa: Allocator,
    io: std.Io,
    nc: *nemochonk_backend.NemoChonkBackend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req_seq: *std.atomic.Value(u64),
    active_connections: *std.atomic.Value(u32),
};

/// Starts the concurrent HTTP/1.1 + SSE server backed by `NemoChonkBackend` (`#121`).
/// Non-GPU control/telemetry endpoints (`/health`, `/v1/models`, `/v1/capabilities`,
/// `/v1/metrics`, `/v1/vram/status`) respond immediately without blocking behind
/// active streaming completions.
pub fn serveNemoChonk(
    gpa: Allocator,
    io: std.Io,
    nc: *nemochonk_backend.NemoChonkBackend,
    config: Config,
) Error!void {
    const addr = std.Io.net.IpAddress.parse(config.host, config.port) catch return error.InvalidAddress;
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    const t = nc.telemetry();
    log.info(
        "neutrino-serve (nemochonk) listening on http://{s}:{d} (model={s}, max_ctx={d}, mtp={d}, vram={d}/{d} MiB)",
        .{ config.host, config.port, nc.modelName(), nc.maxContext(), nc.adapter.mtp_depth, t.vram_used_mib, t.vram_total_mib },
    );

    var mstore = metrics.MetricsStore.init(io);
    var req_seq: std.atomic.Value(u64) = .init(0);
    var active_connections: std.atomic.Value(u32) = .init(0);
    var stopping: std.atomic.Value(bool) = .init(false);

    if (config.auto_vram) {
        const wd = std.Thread.spawn(.{}, nemoChonkAutoVramLoop, .{ nc, &stopping }) catch return error.OutOfMemory;
        wd.detach();
    }
    defer stopping.store(true, .release);

    const busy_resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: 45\r\n\r\n{\"error\":{\"message\":\"too many connections\"}}\n";
    var conn_ctx: NemoChonkConnCtx = .{
        .gpa = gpa,
        .io = io,
        .nc = nc,
        .mstore = &mstore,
        .config = config,
        .req_seq = &req_seq,
        .active_connections = &active_connections,
    };

    while (true) {
        const stream = listener.accept(io) catch |err| {
            log.err("accept failed: {t}", .{err});
            continue;
        };
        const cur = active_connections.fetchAdd(1, .acq_rel);
        if (cur >= config.max_connections) {
            _ = active_connections.fetchSub(1, .acq_rel);
            transport.writeRawHttpAndClose(io, stream, busy_resp);
            continue;
        }
        const worker = std.Thread.spawn(.{}, handleNemoChonkConnection, .{ &conn_ctx, stream }) catch |err| {
            _ = active_connections.fetchSub(1, .acq_rel);
            log.err("nemochonk worker spawn failed: {t}", .{err});
            stream.close(io);
            continue;
        };
        worker.detach();
    }
}

fn nemoChonkAutoVramLoop(nc: *nemochonk_backend.NemoChonkBackend, stopping: *const std.atomic.Value(bool)) void {
    while (!stopping.load(.acquire)) {
        nc.io.sleep(.fromMilliseconds(250), .awake) catch |err| log.debug("nemochonk auto-vram sleep interrupted: {t}", .{err});
        if (stopping.load(.acquire)) break;
        const now_ms: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(nc.io, .real).toNanoseconds(), 1_000_000));
        _ = nc.arbiter.tickAutoVram(now_ms);
    }
}

fn handleNemoChonkConnection(ctx: *NemoChonkConnCtx, stream: std.Io.net.Stream) void {
    defer _ = ctx.active_connections.fetchSub(1, .acq_rel);
    defer stream.close(ctx.io);
    transport.setSocketReadTimeout(stream, ctx.config.read_timeout_sec);
    handleConnection(ctx.gpa, ctx.io, ctx.nc, ctx.mstore, ctx.config, stream, ctx.req_seq, true);
}

fn autoVramWatchdogLoop(hub: *MultiClientHub) void {
    while (!hub.stopping.load(.acquire)) {
        hub.io.sleep(.fromMilliseconds(200), .awake) catch |err| log.debug("auto-vram watchdog sleep interrupted: {t}", .{err});
        if (hub.stopping.load(.acquire)) break;
        hub.auto_vram_tick_pending.store(true, .release);
        hub.mu.lockUncancelable(hub.io);
        hub.cond.signal(hub.io);
        hub.mu.unlock(hub.io);
    }
}

fn acceptLoop(hub: *MultiClientHub, listener: *std.Io.net.Server) void {
    const busy_resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: 45\r\n\r\n{\"error\":{\"message\":\"too many connections\"}}\n";
    while (!hub.stopping.load(.acquire)) {
        const stream = listener.accept(hub.io) catch |err| {
            log.err("accept failed: {t}", .{err});
            continue;
        };
        const cur = hub.active_connections.fetchAdd(1, .acq_rel);
        if (cur >= hub.config.max_connections) {
            _ = hub.active_connections.fetchSub(1, .acq_rel);
            transport.writeRawHttpAndClose(hub.io, stream, busy_resp);
            continue;
        }
        const worker = std.Thread.spawn(.{}, handleMultiConnection, .{ hub, stream }) catch |err| {
            _ = hub.active_connections.fetchSub(1, .acq_rel);
            log.err("worker spawn failed: {t}", .{err});
            stream.close(hub.io);
            continue;
        };
        worker.detach();
    }
}

fn handleMultiConnection(hub: *MultiClientHub, stream: std.Io.net.Stream) void {
    defer _ = hub.active_connections.fetchSub(1, .acq_rel);
    defer stream.close(hub.io);
    transport.setSocketReadTimeout(stream, hub.config.read_timeout_sec);
    handleConnection(hub.gpa, hub.io, Backend{ .hub = hub }, &hub.metrics_store, hub.config, stream, &hub.req_seq, true);
}

fn handleConnection(
    gpa: Allocator,
    io: std.Io,
    backend: anytype,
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
        dispatchRequest(gpa, io, backend, mstore, config, &req, method, path, query, stream.socket.handle, req_id) catch |err| {
            log.err("request #{d} {s} {s} failed: {t}", .{ req_id, @tagName(method), path, err });
            return;
        };
        if (!allow_keep_alive or !req.head.keep_alive) return;
    }
}

fn dispatchRequest(
    gpa: Allocator,
    io: std.Io,
    backend: anytype,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    query: []const u8,
    stream_fd: std.posix.fd_t,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const B = @TypeOf(backend);
    const BackendT = if (@typeInfo(B) == .pointer) @typeInfo(B).pointer.child else B;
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
        const is_audio_upload = std.mem.eql(u8, path, "/v1/audio/transcriptions") or
            std.mem.eql(u8, path, "/v1/audio/speech/stream") or
            std.mem.eql(u8, path, "/v1/audio/decide");
        if (!is_fork and !is_audio_upload and !transport.isJsonContentType(req.head.content_type)) {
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

    if (method == .GET and std.mem.eql(u8, path, "/metrics")) {
        try control_http.respondUiFile(gpa, io, config, req, "metrics.html", metrics_html);
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/v1/metrics")) {
        const body = try mstore.renderJson(gpa, control_http.serverSnapshotFromTelemetry(backend.modelName(), backend.telemetry()));
        defer gpa.free(body);
        try req.respond(body, .{ .status = .ok, .extra_headers = &transport.json_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/health")) {
        try control_http.handleHealth(gpa, io, backend, req);
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/v1/models")) {
        try control_http.handleModels(gpa, backend, req);
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/v1/capabilities")) {
        try control_http.handleCapabilities(gpa, backend, config, req);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/chat/completions")) {
        if (comptime @hasDecl(BackendT, "handleChatCompletions")) {
            try backend.handleChatCompletions(gpa, io, mstore, config, req, req_id);
        } else {
            try chat_http.handleChatCompletions(gpa, io, backend, mstore, config, req, req_id);
        }
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/completions")) {
        if (comptime @hasDecl(BackendT, "handleCompletions")) {
            try backend.handleCompletions(gpa, io, mstore, req, req_id);
        } else {
            try chat_http.handleCompletions(gpa, io, backend, mstore, req, req_id);
        }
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

    if (method == .POST and std.mem.eql(u8, path, "/v1/vision/score")) {
        if (comptime @hasDecl(BackendT, "tok")) {
            try vision_http.handleScore(gpa, io, backend, req, req_id);
        } else {
            try transport.respondError(req, .bad_request, "vision score requires a Qwen4 --mmproj backend");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/sessions") or std.mem.startsWith(u8, path, "/v1/sessions/")) {
        if (comptime @hasDecl(BackendT, "multiHub")) {
            try control_http.handleSessions(gpa, backend, config, req, method, path);
        } else {
            try transport.respondError(req, .bad_request, "sessions API requires multi-client Qwen4 backend (-Dmax-slots > 1)");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/budget")) {
        if (comptime @hasDecl(BackendT, "handleVramBudget")) {
            try backend.handleVramBudget(gpa, req, method);
        } else if (comptime @hasDecl(BackendT, "multiHub")) {
            try control_http.handleVramBudget(gpa, backend, req, method);
        } else {
            try transport.respondError(req, .bad_request, "VRAM budget API requires multi-client build (-Dmax-slots > 1 -Delastic-vram=true)");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/status")) {
        if (comptime @hasDecl(BackendT, "handleVramStatus")) {
            try backend.handleVramStatus(gpa, req, method);
        } else if (comptime @hasDecl(BackendT, "multiHub")) {
            try control_http.handleVramStatus(gpa, backend, req, method);
        } else {
            try transport.respondControlError(req, .bad_request, "VRAM status API requires multi-client build (-Dmax-slots > 1)");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/policy")) {
        if (comptime @hasDecl(BackendT, "multiHub")) {
            try control_http.handleVramPolicy(gpa, backend, req, method);
        } else {
            try transport.respondControlError(req, .bad_request, "VRAM policy API requires multi-client Qwen4 build (-Dmax-slots > 1)");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/vram/workflows")) {
        if (comptime @hasDecl(BackendT, "multiHub")) {
            try control_http.handleVramWorkflows(gpa, backend, req, method);
        } else {
            try transport.respondControlError(req, .bad_request, "VRAM workflows API requires multi-client Qwen4 build (-Dmax-slots > 1)");
        }
        return;
    }

    if (std.mem.eql(u8, path, "/v1/cache") or std.mem.startsWith(u8, path, "/v1/cache/")) {
        if (comptime @hasDecl(BackendT, "multiHub")) {
            try control_http.handleCache(gpa, backend, req, method, path);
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
}
