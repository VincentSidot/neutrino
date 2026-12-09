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
const tokenizer = @import("tokenizer");
const session = @import("session.zig");

const Allocator = std.mem.Allocator;

/// Maximum accepted HTTP request body size (4 MiB).
const max_body_bytes: usize = 4 << 20;

/// Public model identifier advertised by `/v1/models` and responses.
pub const model_id: []const u8 = "qwen4-35b-a3b";

/// Embedded zero-dependency single-file Web UI served on `GET /`.
pub const ui_html: []const u8 = @embedFile("ui.html");

/// Errors returned while starting or running the HTTP server.
pub const Error = error{
    OutOfMemory,
    InvalidAddress,
} || std.Io.net.IpAddress.ListenError;

/// Configuration for the HTTP listener.
pub const Config = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8081,
    default_reasoning_effort: tokenizer.ReasoningEffort = .high,
};

const cors_headers = [_]std.http.Header{
    .{ .name = "access-control-allow-origin", .value = "*" },
    .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
    .{ .name = "access-control-allow-headers", .value = "content-type, authorization" },
};

const json_headers = cors_headers ++ [_]std.http.Header{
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

const MessageJson = struct {
    role: []const u8,
    content: ?[]const u8 = null,
    reasoning_content: ?[]const u8 = null,
};

/// Parsed OpenAI `/v1/chat/completions` request payload.
pub const ChatRequest = struct {
    model: ?[]const u8 = null,
    messages: []const MessageJson,
    max_tokens: ?u32 = null,
    max_completion_tokens: ?u32 = null,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    stream: ?bool = null,
    reasoning_effort: ?[]const u8 = null,
    enable_thinking: ?bool = null,
    seed: ?u64 = null,
    stop: ?std.json.Value = null,
};

/// Parsed OpenAI `/v1/completions` request payload.
pub const CompletionRequest = struct {
    model: ?[]const u8 = null,
    prompt: []const u8,
    max_tokens: ?u32 = null,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    stream: ?bool = null,
    seed: ?u64 = null,
    stop: ?std.json.Value = null,
};

/// Maximum number of user-supplied stop sequences honored per request.
const max_stop_sequences: usize = 8;

/// Extracts up to `max_stop_sequences` non-empty UTF-8 stop strings from an
/// OpenAI `stop` field (either a single JSON string or a JSON array of strings).
pub fn extractStopSequences(val: ?std.json.Value, out: *[max_stop_sequences][]const u8) []const []const u8 {
    const v = val orelse return &.{};
    var count: usize = 0;
    switch (v) {
        .string => |s| {
            if (s.len > 0) {
                out[0] = s;
                count = 1;
            }
        },
        .array => |arr| {
            for (arr.items) |item| {
                if (count >= max_stop_sequences) break;
                switch (item) {
                    .string => |s| {
                        if (s.len > 0) {
                            out[count] = s;
                            count += 1;
                        }
                    },
                    else => {},
                }
            }
        },
        else => {},
    }
    return out[0..count];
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
        .{ config.host, config.port, model_id, session.Qwen4Session.maxContext(), sess.vram_used_mib, sess.vram_total_mib },
    );

    var req_seq: u64 = 0;
    while (true) {
        const stream = listener.accept(io) catch |err| {
            std.log.err("accept failed: {t}", .{err});
            continue;
        };
        defer stream.close(io);
        handleConnection(gpa, io, sess, config, stream, &req_seq);
    }
}

fn handleConnection(
    gpa: Allocator,
    io: std.Io,
    sess: *session.Qwen4Session,
    config: Config,
    stream: std.Io.net.Stream,
    req_seq: *u64,
) void {
    var read_buf: [16384]u8 = undefined;
    var write_buf: [16384]u8 = undefined;
    var stream_reader = stream.reader(io, &read_buf);
    var stream_writer = stream.writer(io, &write_buf);
    var http_srv = std.http.Server.init(&stream_reader.interface, &stream_writer.interface);

    while (true) {
        var req = http_srv.receiveHead() catch |err| switch (err) {
            error.HttpConnectionClosing => return,
            else => {
                std.log.warn("receiveHead failed: {t}", .{err});
                return;
            },
        };
        const method = req.head.method;
        // Copy `target` before reading body because `readerExpectContinue` invalidates head strings.
        var target_buf: [256]u8 = undefined;
        const raw_target = req.head.target;
        const target_len = @min(raw_target.len, target_buf.len);
        @memcpy(target_buf[0..target_len], raw_target[0..target_len]);
        const full_target = target_buf[0..target_len];
        const path = if (std.mem.findScalar(u8, full_target, '?')) |q| full_target[0..q] else full_target;

        req_seq.* += 1;
        dispatchRequest(gpa, io, sess, config, &req, method, path, req_seq.*) catch |err| {
            std.log.err("request #{d} {s} {s} failed: {t}", .{ req_seq.*, @tagName(method), path, err });
            return;
        };
    }
}

fn dispatchRequest(
    gpa: Allocator,
    io: std.Io,
    sess: *session.Qwen4Session,
    config: Config,
    req: *std.http.Server.Request,
    method: std.http.Method,
    path: []const u8,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (method == .OPTIONS) {
        try req.respond("", .{ .status = .no_content, .extra_headers = &cors_headers });
        return;
    }

    if (method == .GET and (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/index.html"))) {
        try req.respond(ui_html, .{ .status = .ok, .extra_headers = &html_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/health")) {
        var buf: [320]u8 = undefined;
        const body = std.fmt.bufPrint(
            &buf,
            "{{\"status\":\"ok\",\"model\":\"{s}\",\"max_ctx\":{d},\"prefill_rows\":{d},\"vram_used_mib\":{d},\"vram_total_mib\":{d}}}\n",
            .{ model_id, session.Qwen4Session.maxContext(), session.Qwen4Session.prefillRows(), sess.vram_used_mib, sess.vram_total_mib },
        ) catch "{\"status\":\"ok\"}\n";
        try req.respond(body, .{ .status = .ok, .extra_headers = &json_headers });
        return;
    }

    if (method == .GET and std.mem.eql(u8, path, "/v1/models")) {
        var buf: [512]u8 = undefined;
        const body = std.fmt.bufPrint(
            &buf,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"neutrino\",\"max_model_len\":{d}}}]}}\n",
            .{ model_id, session.Qwen4Session.maxContext() },
        ) catch "{\"object\":\"list\",\"data\":[]}\n";
        try req.respond(body, .{ .status = .ok, .extra_headers = &json_headers });
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/chat/completions")) {
        try handleChatCompletions(gpa, io, sess, config, req, req_id);
        return;
    }

    if (method == .POST and std.mem.eql(u8, path, "/v1/completions")) {
        try handleCompletions(gpa, io, sess, req, req_id);
        return;
    }

    try respondError(req, .not_found, "unknown endpoint");
}

fn readRequestBody(gpa: Allocator, req: *std.http.Server.Request) (std.http.Server.Request.ExpectContinueError || std.Io.Reader.LimitedAllocError)![]u8 {
    var transfer_buf: [8192]u8 = undefined;
    const reader = req.readerExpectContinue(&transfer_buf) catch |err| return err;
    return try reader.allocRemaining(gpa, .limited(max_body_bytes));
}

fn respondError(
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
) std.http.Server.Request.ExpectContinueError!void {
    var buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(
        &buf,
        "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\"}}}}\n",
        .{message},
    ) catch "{\"error\":{\"message\":\"request error\"}}\n";
    try req.respond(body, .{ .status = status, .extra_headers = &json_headers });
}

fn resolveReasoningEffort(req: ChatRequest, default_effort: tokenizer.ReasoningEffort) tokenizer.ReasoningEffort {
    if (req.reasoning_effort) |raw| {
        if (tokenizer.ReasoningEffort.parse(raw)) |parsed| return parsed;
    }
    if (req.enable_thinking) |enable| {
        return if (enable) .low else .off;
    }
    return default_effort;
}

fn handleChatCompletions(
    gpa: Allocator,
    io: std.Io,
    sess: *session.Qwen4Session,
    config: Config,
    req: *std.http.Server.Request,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const body = try readRequestBody(gpa, req);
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

    const msgs = try gpa.alloc(tokenizer.ChatMessage, payload.messages.len);
    defer gpa.free(msgs);
    for (payload.messages, msgs) |src, *dst| {
        dst.* = .{
            .role = src.role,
            .content = src.content orelse "",
            .reasoning_content = src.reasoning_content orelse "",
        };
    }

    const effort = resolveReasoningEffort(payload, config.default_reasoning_effort);
    const prompt_ids = sess.tok.encodeChat(gpa, msgs, .{
        .reasoning_effort = effort,
        .add_generation_prompt = true,
    }) catch {
        try respondError(req, .bad_request, "failed to tokenize messages");
        return;
    };
    defer gpa.free(prompt_ids);

    var stop_buf: [max_stop_sequences][]const u8 = undefined;
    const stop_seqs = extractStopSequences(payload.stop, &stop_buf);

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
            .req_id = req_id,
            .created = created,
            .scratch = .empty,
        };
        defer sse_ctx.scratch.deinit(gpa);

        // Emit initial role chunk per OpenAI streaming spec.
        sse_ctx.writeRoleHeader() catch return;

        const stats = sess.generate(prompt_ids, gen_opts, .{
            .ctx = &sse_ctx,
            .emitFn = SseChatContext.onDelta,
        }) catch |err| {
            std.log.err("chat stream #{d} failed: {t}", .{ req_id, err });
            return;
        };

        sse_ctx.writeFinal(stats) catch return;
        bw.end() catch return;
        logStats("chat", true, req_id, stats);
    } else {
        var acc: CollectContext = .{ .gpa = gpa };
        defer acc.deinit();

        const stats = sess.generate(prompt_ids, gen_opts, .{
            .ctx = &acc,
            .emitFn = CollectContext.onDelta,
        }) catch |err| {
            const msg = switch (err) {
                error.ContextExceeded => "prompt exceeds max_ctx",
                error.EmptyPrompt => "empty prompt",
                else => "generation failed",
            };
            try respondError(req, .bad_request, msg);
            return;
        };

        var out: std.ArrayListUnmanaged(u8) = .empty;
        defer out.deinit(gpa);
        try formatChatResponse(gpa, &out, req_id, created, acc.content.items, acc.reasoning.items, stats);
        try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
        logStats("chat", false, req_id, stats);
    }
}

fn handleCompletions(
    gpa: Allocator,
    io: std.Io,
    sess: *session.Qwen4Session,
    req: *std.http.Server.Request,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const body = try readRequestBody(gpa, req);
    defer gpa.free(body);

    const parsed = std.json.parseFromSlice(CompletionRequest, gpa, body, .{
        .ignore_unknown_fields = true,
    }) catch {
        try respondError(req, .bad_request, "invalid JSON payload");
        return;
    };
    defer parsed.deinit();
    const payload = parsed.value;

    const prompt_ids = sess.tok.encode(gpa, payload.prompt, true) catch {
        try respondError(req, .bad_request, "failed to tokenize prompt");
        return;
    };
    defer gpa.free(prompt_ids);
    if (prompt_ids.len == 0) {
        try respondError(req, .bad_request, "prompt must not be empty");
        return;
    }

    var stop_buf: [max_stop_sequences][]const u8 = undefined;
    const stop_seqs = extractStopSequences(payload.stop, &stop_buf);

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
            .req_id = req_id,
            .created = created,
            .scratch = .empty,
        };
        defer sse_ctx.scratch.deinit(gpa);

        const stats = sess.generate(prompt_ids, gen_opts, .{
            .ctx = &sse_ctx,
            .emitFn = SseCompletionContext.onDelta,
        }) catch |err| {
            std.log.err("completion stream #{d} failed: {t}", .{ req_id, err });
            return;
        };

        sse_ctx.writeFinal(stats) catch return;
        bw.end() catch return;
        logStats("cmpl", true, req_id, stats);
    } else {
        var acc: CollectContext = .{ .gpa = gpa };
        defer acc.deinit();

        const stats = sess.generate(prompt_ids, gen_opts, .{
            .ctx = &acc,
            .emitFn = CollectContext.onDelta,
        }) catch |err| {
            const msg = switch (err) {
                error.ContextExceeded => "prompt exceeds max_ctx",
                else => "generation failed",
            };
            try respondError(req, .bad_request, msg);
            return;
        };

        var out: std.ArrayListUnmanaged(u8) = .empty;
        defer out.deinit(gpa);
        try formatCompletionResponse(gpa, &out, req_id, created, acc.content.items, stats);
        try req.respond(out.items, .{ .status = .ok, .extra_headers = &json_headers });
        logStats("cmpl", false, req_id, stats);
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
    content: std.ArrayListUnmanaged(u8) = .empty,
    reasoning: std.ArrayListUnmanaged(u8) = .empty,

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
    req_id: u64,
    created: i64,
    scratch: std.ArrayListUnmanaged(u8),

    fn writeRoleHeader(self: *SseChatContext) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
            .{ self.req_id, self.created, model_id },
        );
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.flush();
    }

    fn onDelta(ctx: *anyopaque, kind: session.DeltaKind, text: []const u8) session.Error!void {
        const self: *SseChatContext = @ptrCast(@alignCast(ctx));
        self.scratch.clearRetainingCapacity();
        try formatChatSseChunk(self.gpa, &self.scratch, self.req_id, self.created, kind, text);
        self.bw.writer.writeAll(self.scratch.items) catch return error.CallbackFailed;
        self.bw.flush() catch return error.CallbackFailed;
    }

    fn writeFinal(self: *SseChatContext, stats: session.GenerateStats) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"cached_tokens\":{d},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"mtp_accepted\":{d},\"mtp_drafted\":{d}}}}}\n\ndata: [DONE]\n\n",
            .{
                self.req_id,
                self.created,
                model_id,
                stats.finish_reason.asStr(),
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
        try self.bw.flush();
    }
};

const SseCompletionContext = struct {
    gpa: Allocator,
    bw: *std.http.BodyWriter,
    req_id: u64,
    created: i64,
    scratch: std.ArrayListUnmanaged(u8),

    fn onDelta(ctx: *anyopaque, _: session.DeltaKind, text: []const u8) session.Error!void {
        const self: *SseCompletionContext = @ptrCast(@alignCast(ctx));
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":",
            .{ self.req_id, self.created, model_id },
        );
        try appendJsonString(self.gpa, &self.scratch, text);
        try self.scratch.appendSlice(self.gpa, ",\"finish_reason\":null}]}\n\n");
        self.bw.writer.writeAll(self.scratch.items) catch return error.CallbackFailed;
        self.bw.flush() catch return error.CallbackFailed;
    }

    fn writeFinal(self: *SseCompletionContext, stats: session.GenerateStats) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2}}}}}\n\ndata: [DONE]\n\n",
            .{
                self.req_id,
                self.created,
                model_id,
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
        try self.bw.flush();
    }
};

/// Formats one SSE `data: {...}\n\n` chunk for `/v1/chat/completions`.
pub fn formatChatSseChunk(
    gpa: Allocator,
    out: *std.ArrayListUnmanaged(u8),
    req_id: u64,
    created: i64,
    kind: session.DeltaKind,
    text: []const u8,
) Allocator.Error!void {
    const field = switch (kind) {
        .content => "content",
        .reasoning => "reasoning_content",
    };
    try out.print(
        gpa,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":",
        .{ req_id, created, model_id, field },
    );
    try appendJsonString(gpa, out, text);
    try out.appendSlice(gpa, "},\"finish_reason\":null}]}\n\n");
}

/// Formats a non-streaming `/v1/chat/completions` JSON response.
pub fn formatChatResponse(
    gpa: Allocator,
    out: *std.ArrayListUnmanaged(u8),
    req_id: u64,
    created: i64,
    content: []const u8,
    reasoning: []const u8,
    stats: session.GenerateStats,
) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":",
        .{ req_id, created, model_id },
    );
    try appendJsonString(gpa, out, content);
    if (reasoning.len > 0) {
        try out.appendSlice(gpa, ",\"reasoning_content\":");
        try appendJsonString(gpa, out, reasoning);
    }
    try out.print(
        gpa,
        "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"cached_tokens\":{d},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"mtp_accepted\":{d},\"mtp_drafted\":{d}}}}}\n",
        .{
            stats.finish_reason.asStr(),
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
}

/// Formats a non-streaming `/v1/completions` JSON response.
pub fn formatCompletionResponse(
    gpa: Allocator,
    out: *std.ArrayListUnmanaged(u8),
    req_id: u64,
    created: i64,
    text: []const u8,
    stats: session.GenerateStats,
) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":",
        .{ req_id, created, model_id },
    );
    try appendJsonString(gpa, out, text);
    try out.print(
        gpa,
        ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2}}}}}\n",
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
}

/// Appends `s` as a valid RFC 8259 JSON string literal (including surrounding quotes).
pub fn appendJsonString(gpa: Allocator, out: *std.ArrayListUnmanaged(u8), s: []const u8) Allocator.Error!void {
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0x08 => try out.appendSlice(gpa, "\\b"),
            0x0c => try out.appendSlice(gpa, "\\f"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try out.print(gpa, "\\u{x:0>4}", .{c}),
            else => try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
}

test "appendJsonString escapes control characters and quotes" {
    const gpa = std.testing.allocator;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(gpa);
    try appendJsonString(gpa, &out, "hi \"zig\"\n\\tab\t\x01é");
    try std.testing.expectEqualStrings("\"hi \\\"zig\\\"\\n\\\\tab\\t\\u0001é\"", out.items);
}

test "formatChatSseChunk produces valid JSON for content and reasoning" {
    const gpa = std.testing.allocator;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(gpa);
    try formatChatSseChunk(gpa, &out, 7, 1700000001, .reasoning, "step 1\n");
    try std.testing.expect(std.mem.startsWith(u8, out.items, "data: {"));
    try std.testing.expect(std.mem.endsWith(u8, out.items, "\n\n"));
    const json_slice = out.items["data: ".len .. out.items.len - 2];
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_slice, .{});
    defer parsed.deinit();
    const choices = parsed.value.object.get("choices").?.array;
    const delta = choices.items[0].object.get("delta").?.object;
    try std.testing.expectEqualStrings("step 1\n", delta.get("reasoning_content").?.string);
}

test "ChatRequest parses OpenAI payload with unknown fields" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Bonjour"}],"max_tokens":64,"temperature":0.6,"stream":true,"reasoning_effort":"low","extra_field":123}
    ;
    const parsed = try std.json.parseFromSlice(ChatRequest, gpa, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 1), parsed.value.messages.len);
    try std.testing.expectEqualStrings("Bonjour", parsed.value.messages[0].content.?);
    try std.testing.expectEqual(@as(u32, 64), parsed.value.max_tokens.?);
    try std.testing.expectEqual(true, parsed.value.stream.?);
    try std.testing.expectEqual(tokenizer.ReasoningEffort.low, resolveReasoningEffort(parsed.value, .off));
}

test "extractStopSequences handles string, array, empty, and null" {
    const gpa = std.testing.allocator;
    var stop_buf: [max_stop_sequences][]const u8 = undefined;
    try std.testing.expectEqual(@as(usize, 0), extractStopSequences(null, &stop_buf).len);

    const single_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"stop":"###"}
    ;
    const single = try std.json.parseFromSlice(ChatRequest, gpa, single_raw, .{ .ignore_unknown_fields = true });
    defer single.deinit();
    const s1 = extractStopSequences(single.value.stop, &stop_buf);
    try std.testing.expectEqual(@as(usize, 1), s1.len);
    try std.testing.expectEqualStrings("###", s1[0]);

    const arr_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"stop":["","\nUser:","END"]}
    ;
    const arr = try std.json.parseFromSlice(ChatRequest, gpa, arr_raw, .{ .ignore_unknown_fields = true });
    defer arr.deinit();
    const s2 = extractStopSequences(arr.value.stop, &stop_buf);
    try std.testing.expectEqual(@as(usize, 2), s2.len);
    try std.testing.expectEqualStrings("\nUser:", s2[0]);
    try std.testing.expectEqualStrings("END", s2[1]);
}

test "formatChatResponse emits prompt_per_second and predicted_per_second timings" {
    const gpa = std.testing.allocator;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(gpa);
    try formatChatResponse(gpa, &out, 42, 1700000002, "Salut", "plan", .{
        .prompt_tokens = 256,
        .completion_tokens = 64,
        .ttft_ms = 160.0,
        .prompt_per_second = 1600.0,
        .decode_ms = 300.0,
        .tok_per_sec = 213.33,
        .mtp_accepted = 30,
        .mtp_drafted = 40,
        .finish_reason = .stop,
    });
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();
    const timings = parsed.value.object.get("timings").?.object;
    try std.testing.expectApproxEqAbs(@as(f64, 1600.0), timings.get("prompt_per_second").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 160.0), timings.get("prompt_ms").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 213.33), timings.get("predicted_per_second").?.float, 0.01);
}

test "embedded Web UI HTML is present" {
    try std.testing.expect(std.mem.startsWith(u8, ui_html, "<!doctype html>"));
    try std.testing.expect(std.mem.find(u8, ui_html, "/v1/chat/completions") != null);
}
