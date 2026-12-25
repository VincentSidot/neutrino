//! Shared HTTP/1.1 transport, security validators, headers, body readers, and
//! JSON/SSE error framing helpers reused across `http.zig`, `control_http.zig`,
//! `chat_http.zig`, `audio_http.zig`, and `image_http.zig` (`#89`).

const std = @import("std");
const log = std.log.scoped(.http);
const builtin = @import("builtin");
const common = @import("common.zig");
const openai = @import("openai.zig");

const Allocator = std.mem.Allocator;

/// Maximum accepted HTTP request body size (`32 MiB`, sized for base64 multimodal screenshots).
pub const max_body_bytes: usize = 32 << 20;

/// Standard permissive CORS headers for public inference routes.
pub const cors_headers = [_]std.http.Header{
    .{ .name = "access-control-allow-origin", .value = "*" },
    .{ .name = "access-control-allow-methods", .value = "GET, POST, DELETE, OPTIONS" },
    .{ .name = "access-control-allow-headers", .value = "content-type, authorization" },
};

/// JSON response headers with CORS enabled.
pub const json_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
};

/// JSON response headers signaling a missing L3 `kv_key_id` (`X-Neutrino-Kv-Key-Status: missing`, `#160`).
pub const json_headers_kv_missing = json_headers ++ [_]std.http.Header{
    .{ .name = "x-neutrino-kv-key-status", .value = "missing" },
};

/// Same-origin JSON headers (no wildcard CORS) for state-changing control routes
/// (`/v1/vram/budget`, `/v1/sessions*`, `/v1/cache*`, `#44`).
pub const control_json_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
};

/// HTML response headers for embedded Web UI and metrics pages.
pub const html_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "text/html; charset=utf-8" },
    .{ .name = "cache-control", .value = "no-cache" },
};

/// Web App Manifest response headers (`GET /manifest.webmanifest`).
pub const manifest_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "application/manifest+json; charset=utf-8" },
    .{ .name = "cache-control", .value = "no-cache" },
};

/// Service Worker JavaScript response headers (`GET /sw.js`).
pub const js_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "application/javascript; charset=utf-8" },
    .{ .name = "cache-control", .value = "no-cache" },
    .{ .name = "service-worker-allowed", .value = "/" },
};

/// Static PNG icon response headers (`GET /icon-*.png`, `/apple-touch-icon.png`).
pub const png_icon_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "image/png" },
    .{ .name = "cache-control", .value = "public, max-age=86400" },
};

/// Prometheus text exposition headers (`GET /metrics?autoload=false&model=...`, `#149`).
pub const prometheus_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "text/plain; version=0.0.4; charset=utf-8" },
    .{ .name = "cache-control", .value = "no-cache" },
};

/// Server-Sent Events (SSE) response headers for token streaming.
pub const sse_headers = cors_headers ++ [_]std.http.Header{
    .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
    .{ .name = "cache-control", .value = "no-cache" },
    .{ .name = "x-accel-buffering", .value = "no" },
};

/// SSE response headers signaling a missing L3 `kv_key_id` (`X-Neutrino-Kv-Key-Status: missing`, `#160`).
pub const sse_headers_kv_missing = sse_headers ++ [_]std.http.Header{
    .{ .name = "x-neutrino-kv-key-status", .value = "missing" },
};

/// Applies `SO_RCVTIMEO` on Linux so idle sockets cannot pin server threads indefinitely.
pub fn setSocketReadTimeout(stream: std.Io.net.Stream, timeout_sec: u32) void {
    if (comptime builtin.os.tag == .linux) {
        if (timeout_sec == 0) return;
        const tv: std.posix.timeval = .{ .sec = @intCast(timeout_sec), .usec = 0 };
        std.posix.setsockopt(
            stream.socket.handle,
            std.posix.SOL.SOCKET,
            std.posix.SO.RCVTIMEO,
            std.mem.asBytes(&tv),
        ) catch |err| log.debug("setsockopt SO_RCVTIMEO failed: {t}", .{err});
    }
}

/// Writes a pre-formatted raw HTTP response (e.g. `503` overload) and closes the socket.
pub fn writeRawHttpAndClose(io: std.Io, stream: std.Io.net.Stream, raw: []const u8) void {
    var wbuf: [256]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    sw.interface.writeAll(raw) catch |err| log.debug("raw http write failed: {t}", .{err});
    sw.interface.flush() catch |err| log.debug("raw http flush failed: {t}", .{err});
    stream.close(io);
}

/// True when `path` targets a state-changing control endpoint subject to same-origin checks (`#44`).
pub fn isControlPath(path: []const u8) bool {
    return std.mem.eql(u8, path, "/v1/vram") or
        std.mem.startsWith(u8, path, "/v1/vram/") or
        std.mem.eql(u8, path, "/v1/sessions") or
        std.mem.startsWith(u8, path, "/v1/sessions/") or
        std.mem.eql(u8, path, "/v1/cache") or
        std.mem.startsWith(u8, path, "/v1/cache/") or
        std.mem.eql(u8, path, "/v1/cancel") or
        std.mem.eql(u8, path, "/v1/models/load") or
        std.mem.eql(u8, path, "/v1/models/unload") or
        std.mem.eql(u8, path, "/models/load") or
        std.mem.eql(u8, path, "/models/unload");
}

/// True when `host` is a standard loopback hostname or literal address.
pub fn isLoopbackHost(host: []const u8) bool {
    return std.mem.eql(u8, host, "127.0.0.1") or
        std.mem.eql(u8, host, "localhost") or
        std.mem.eql(u8, host, "::1") or
        std.mem.eql(u8, host, "[::1]");
}

/// Validates HTTP `Host` header against the bound address to block DNS rebinding (`#44`).
pub fn isAllowedHost(host_hdr: ?[]const u8, bound_host: []const u8, bound_port: u16) bool {
    if (std.mem.eql(u8, bound_host, "0.0.0.0") or std.mem.eql(u8, bound_host, "::")) return true;
    const raw = host_hdr orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0) return false;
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

/// Checks that a POST `Content-Type` header specifies `application/json` (`#44`).
pub fn isJsonContentType(ct_hdr: ?[]const u8) bool {
    const raw = ct_hdr orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t");
    const semi = std.mem.findScalar(u8, trimmed, ';') orelse trimmed.len;
    const media = std.mem.trim(u8, trimmed[0..semi], " \t");
    return std.ascii.eqlIgnoreCase(media, "application/json");
}

/// Constant-time check for `Authorization: Bearer <api_key>` (`#44`).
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

/// Finds the first header matching `name` (ASCII case-insensitive), or `null`.
pub fn findRequestHeader(req: *const std.http.Server.Request, name: []const u8) ?[]const u8 {
    var it = req.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, name)) return h.value;
    }
    return null;
}

/// Copies a trimmed header value into caller-provided `buf` before body reads invalidate head strings.
pub fn copyRequestHeader(req: *const std.http.Server.Request, name: []const u8, buf: []u8) ?[]const u8 {
    const val = findRequestHeader(req, name) orelse return null;
    const trimmed = std.mem.trim(u8, val, " \t");
    if (trimmed.len == 0) return null;
    const n = @min(trimmed.len, buf.len);
    @memcpy(buf[0..n], trimmed[0..n]);
    return buf[0..n];
}

/// Reads the full request body up to `max_bytes`, returning `null` if the body exceeds `max_bytes`.
pub fn readBodyLimited(
    gpa: Allocator,
    req: *std.http.Server.Request,
    max_bytes: usize,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!?[]u8 {
    var transfer_buf: [8192]u8 = undefined;
    const reader = try req.readerExpectContinue(&transfer_buf);
    return reader.allocRemaining(gpa, .limited(max_bytes)) catch |err| switch (err) {
        error.StreamTooLong => return null,
        else => return err,
    };
}

/// Reads the request body up to `max_body_bytes`, answering HTTP `413 Payload Too Large`
/// instead of dropping the connection when exceeded (`#51`).
pub fn readBodyOr413(
    gpa: Allocator,
    req: *std.http.Server.Request,
    is_control: bool,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!?[]u8 {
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
    const maybe_body = try readBodyLimited(gpa, req, max_body_bytes);
    if (maybe_body == null) {
        req.head.keep_alive = false;
        if (is_control) {
            try respondControlError(req, .payload_too_large, "request body exceeds 32 MiB limit");
        } else {
            try respondError(req, .payload_too_large, "request body exceeds 32 MiB limit");
        }
        return null;
    }
    return maybe_body;
}

/// Sends a JSON error object with caller-chosen response headers (stack-formatted, zero alloc).
pub fn respondErrorWithHeaders(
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

/// Sends a JSON error object with standard CORS headers.
pub fn respondError(
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
) std.http.Server.Request.ExpectContinueError!void {
    try respondErrorWithHeaders(req, status, message, &json_headers);
}

/// Sends a JSON error object with same-origin control headers (no wildcard CORS).
pub fn respondControlError(
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
) std.http.Server.Request.ExpectContinueError!void {
    try respondErrorWithHeaders(req, status, message, &control_json_headers);
}

/// Fixed-size stack buffer backed by a fallback `Allocator` (`#77`).
/// Serves small per-request / per-SSE-token formatting buffers directly from the
/// stack (`0` heap allocations in steady state) and spills cleanly to `fallback`
/// if an oversized payload exceeds `size` bytes.
pub fn StackFallback(comptime size: usize) type {
    return struct {
        const Self = @This();

        buf: [size]u8 = undefined,
        fba: std.heap.FixedBufferAllocator = undefined,
        fallback: Allocator,

        /// Initializes the stack-first allocator with `fallback`.
        pub fn init(fallback: Allocator) Self {
            return .{ .fallback = fallback };
        }

        /// Returns an `Allocator` backed by the stack buffer first, then `fallback`.
        pub fn allocator(self: *Self) Allocator {
            self.fba = std.heap.FixedBufferAllocator.init(&self.buf);
            return .{
                .ptr = self,
                .vtable = &.{
                    .alloc = allocFn,
                    .resize = resizeFn,
                    .remap = remapFn,
                    .free = freeFn,
                },
            };
        }

        fn inStack(self: *const Self, ptr: [*]u8) bool {
            const addr = @intFromPtr(ptr);
            const lo = @intFromPtr(&self.buf);
            return addr >= lo and addr < lo + size;
        }

        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *Self = @ptrCast(@alignCast(ctx));
            return self.fba.allocator().rawAlloc(len, alignment, ret_addr) orelse
                self.fallback.rawAlloc(len, alignment, ret_addr);
        }

        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *Self = @ptrCast(@alignCast(ctx));
            if (self.inStack(memory.ptr)) {
                return self.fba.allocator().rawResize(memory, alignment, new_len, ret_addr);
            }
            return self.fallback.rawResize(memory, alignment, new_len, ret_addr);
        }

        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *Self = @ptrCast(@alignCast(ctx));
            if (self.inStack(memory.ptr)) {
                return self.fba.allocator().rawRemap(memory, alignment, new_len, ret_addr);
            }
            return self.fallback.rawRemap(memory, alignment, new_len, ret_addr);
        }

        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *Self = @ptrCast(@alignCast(ctx));
            if (self.inStack(memory.ptr)) {
                self.fba.allocator().rawFree(memory, alignment, ret_addr);
            } else {
                self.fallback.rawFree(memory, alignment, ret_addr);
            }
        }
    };
}

/// Sends a JSON error object with proper RFC 8259 string escaping for arbitrary `message` text.
/// Formats on a 1 KiB stack buffer first (`0` heap allocs for typical errors, `#77`).
pub fn respondJsonError(
    gpa: Allocator,
    req: *std.http.Server.Request,
    status: std.http.Status,
    message: []const u8,
) (Allocator.Error || std.http.Server.Request.ExpectContinueError)!void {
    var sfa = StackFallback(1024).init(gpa);
    const a = sfa.allocator();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"error\":{\"message\":");
    try openai.appendJsonString(a, &out, message);
    try out.appendSlice(a, ",\"type\":\"invalid_request_error\"}}\n");
    try req.respond(out.items, .{ .status = status, .extra_headers = &json_headers });
}

/// Emits a terminal SSE error event followed by `data: [DONE]` and ends the chunked stream (`#51`).
pub fn writeSseErrorAndEnd(bw: *std.http.BodyWriter, err: common.Error) std.Io.Writer.Error!void {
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

test "security validators block DNS rebinding, cross-origin control, non-JSON POST, and bad Bearer (#44)" {
    try std.testing.expect(isAllowedHost("127.0.0.1:8081", "127.0.0.1", 8081));
    try std.testing.expect(isAllowedHost("localhost:8081", "127.0.0.1", 8081));
    try std.testing.expect(isAllowedHost("[::1]:8081", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedHost("evil.com:8081", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedHost("127.0.0.1:9999", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedHost(null, "127.0.0.1", 8081));
    try std.testing.expect(isAllowedHost("anything.lan:8081", "0.0.0.0", 8081));

    try std.testing.expect(isAllowedControlOrigin(null, "127.0.0.1", 8081));
    try std.testing.expect(isAllowedControlOrigin("http://127.0.0.1:8081", "127.0.0.1", 8081));
    try std.testing.expect(isAllowedControlOrigin("http://localhost:8081", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedControlOrigin("https://evil.example", "127.0.0.1", 8081));
    try std.testing.expect(!isAllowedControlOrigin("http://127.0.0.1:3000", "127.0.0.1", 8081));

    try std.testing.expect(isJsonContentType("application/json"));
    try std.testing.expect(isJsonContentType("Application/JSON; charset=utf-8"));
    try std.testing.expect(!isJsonContentType("text/plain"));
    try std.testing.expect(!isJsonContentType(null));

    try std.testing.expect(checkBearerAuth("Bearer secret123", "secret123"));
    try std.testing.expect(checkBearerAuth("bearer secret123", "secret123"));
    try std.testing.expect(!checkBearerAuth("Bearer wrong", "secret123"));
    try std.testing.expect(!checkBearerAuth("Basic abc", "secret123"));
    try std.testing.expect(!checkBearerAuth(null, "secret123"));

    try std.testing.expect(isControlPath("/v1/cache"));
    try std.testing.expect(isControlPath("/v1/cache/stats"));
    try std.testing.expect(isControlPath("/v1/cache/pin"));
    try std.testing.expect(isControlPath("/v1/cache/namespace/sess-1"));
    try std.testing.expect(isControlPath("/v1/vram/budget"));
    try std.testing.expect(isControlPath("/v1/vram/status"));
    try std.testing.expect(isControlPath("/v1/vram/policy"));
    try std.testing.expect(isControlPath("/v1/vram/workflows"));
    try std.testing.expect(isControlPath("/v1/cancel"));
    try std.testing.expect(!isControlPath("/v1/chat/completions"));
}

test "StackFallback serves small buffers with zero heap allocations and spills cleanly (#77)" {
    var sfa = StackFallback(256).init(std.testing.allocator);
    const a = sfa.allocator();

    // Small formatting fits in the 256 B stack buffer (0 fallback allocs).
    var small: std.ArrayList(u8) = .empty;
    defer small.deinit(a);
    try small.appendSlice(a, "{\"status\":\"ok\"}");
    try std.testing.expect(sfa.inStack(small.items.ptr));

    // Oversized allocation spills to fallback allocator and frees cleanly without leaks.
    const big = try a.alloc(u8, 1024);
    defer a.free(big);
    try std.testing.expect(!sfa.inStack(big.ptr));
}
