//! Shared HTTP/1.1 transport, security validators, headers, body readers, and
//! JSON/SSE error framing helpers reused across `http.zig`, `control_http.zig`,
//! `chat_http.zig`, `audio_http.zig`, and `image_http.zig` (`#89`).

const std = @import("std");
const log = std.log.scoped(.http);
const builtin = @import("builtin");
const openai = @import("openai.zig");
const vram_types = @import("vram_types.zig");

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

/// Safe, non-looping header lookup on raw HTTP/1.1 head bytes (`#175`).
/// Never assumes valid CRLF framing: strictly advances `pos` on every iteration
/// and always terminates on arbitrary or corrupted byte slices.
pub fn findHeaderInBytes(bytes: []const u8, name: []const u8) ?[]const u8 {
    if (name.len == 0 or bytes.len < 4) return null;
    const first_crlf = std.mem.findPosLinear(u8, bytes, 0, "\r\n") orelse return null;
    var pos: usize = first_crlf + 2;
    while (pos < bytes.len) {
        const line_end = std.mem.findPosLinear(u8, bytes, pos, "\r\n") orelse break;
        // Empty line marks end of HTTP header block (`\r\n\r\n`).
        if (line_end == pos) break;
        const line = bytes[pos..line_end];
        pos = line_end + 2;
        const colon = std.mem.findScalar(u8, line, ':') orelse continue;
        const h_name = line[0..colon];
        if (h_name.len == 0) continue;
        if (std.ascii.eqlIgnoreCase(h_name, name)) {
            return std.mem.trim(u8, line[colon + 1 ..], " \t");
        }
    }
    return null;
}

/// Finds the first header matching `name` (ASCII case-insensitive), or `null`.
/// Returns `null` if body reading has already started (preventing walks over
/// overwritten `read_buf` body bytes, `#175`).
pub fn findRequestHeader(req: *const std.http.Server.Request, name: []const u8) ?[]const u8 {
    if (req.server.reader.state != .received_head) return null;
    return findHeaderInBytes(req.head_buffer, name);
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

/// Copies a trimmed header value into `buf` only when it fits completely (`trimmed.len <= buf.len`).
/// Values exceeding `buf.len` are ignored (`null`) rather than truncated into colliding IDs (`#175`).
pub fn copyRequestHeaderExact(req: *const std.http.Server.Request, name: []const u8, buf: []u8) ?[]const u8 {
    const val = findRequestHeader(req, name) orelse return null;
    const trimmed = std.mem.trim(u8, val, " \t");
    if (trimmed.len == 0 or trimmed.len > buf.len) return null;
    @memcpy(buf[0..trimmed.len], trimmed);
    return buf[0..trimmed.len];
}

/// Unified Server-Sent Events (SSE) frame writer shared across all streaming routes (`#180`).
/// Always flushes BOTH `BodyWriter.writer` AND `BodyWriter` (`http_protocol_output`) on every
/// frame so small SSE events reach the TCP socket immediately rather than sitting in the 16 KiB
/// HTTP output buffer until the response finishes.
pub const SseWriter = union(enum) {
    body_writer: *std.http.BodyWriter,
    raw_writer: *std.Io.Writer,

    /// Writes `bytes` and flushes every buffering layer down to the underlying socket/writer.
    /// Returns `false` on any write/flush error (e.g. client disconnect).
    pub fn writeAndFlush(self: SseWriter, bytes: []const u8) bool {
        switch (self) {
            .body_writer => |bw| {
                bw.writer.writeAll(bytes) catch return false;
                bw.writer.flush() catch return false;
                bw.flush() catch return false;
                return true;
            },
            .raw_writer => |w| {
                w.writeAll(bytes) catch return false;
                w.flush() catch return false;
                return true;
            },
        }
    }

    /// Emits a flushed SSE keep-alive comment (`: ping\n\n`, `#180`).
    pub fn sendPing(self: SseWriter) bool {
        return self.writeAndFlush(": ping\n\n");
    }
};

/// Zero-CPU Linux peer-disconnect watcher (`#175`, `#177`):
/// monitors a client socket with `poll(POLLRDHUP|POLLHUP|POLLERR|POLLIN)` while a long
/// non-streaming or streaming GPU job runs, flipping `cancel_flag` as soon as the peer
/// closes the connection, and exits cleanly via `eventfd` when `stop()` is called.
pub const PeerDisconnectWatcher = struct {
    wake_fd: std.posix.fd_t = -1,
    client_fd: std.posix.fd_t = -1,
    cancel_flag: ?*std.atomic.Value(bool) = null,
    thread: ?std.Thread = null,

    /// Starts watching `client_fd` for peer close; no-op when `client_fd < 0` or on non-Linux.
    pub fn start(client_fd: std.posix.fd_t, cancel_flag: *std.atomic.Value(bool)) PeerDisconnectWatcher {
        if (comptime builtin.os.tag != .linux) return .{};
        if (client_fd < 0) return .{};
        const rc = std.os.linux.eventfd(0, std.os.linux.EFD.CLOEXEC | std.os.linux.EFD.NONBLOCK);
        const efd_signed: isize = @bitCast(rc);
        if (efd_signed < 0) return .{};
        const wake_fd: std.posix.fd_t = @intCast(efd_signed);
        var self = PeerDisconnectWatcher{
            .wake_fd = wake_fd,
            .client_fd = client_fd,
            .cancel_flag = cancel_flag,
        };
        self.thread = std.Thread.spawn(.{}, watchLoop, .{ client_fd, wake_fd, cancel_flag }) catch {
            _ = std.os.linux.close(wake_fd);
            return .{};
        };
        return self;
    }

    /// Signals the watcher to exit, joins the thread, and closes the `eventfd`.
    pub fn stop(self: *PeerDisconnectWatcher) void {
        if (comptime builtin.os.tag != .linux) return;
        if (self.wake_fd >= 0) {
            const one: u64 = 1;
            _ = std.os.linux.write(self.wake_fd, std.mem.asBytes(&one), @sizeOf(u64));
        }
        if (self.thread) |t| {
            t.join();
            self.thread = null;
        }
        if (self.wake_fd >= 0) {
            _ = std.os.linux.close(self.wake_fd);
            self.wake_fd = -1;
        }
    }

    fn watchLoop(client_fd: std.posix.fd_t, wake_fd: std.posix.fd_t, cancel_flag: *std.atomic.Value(bool)) void {
        const linux = std.os.linux;
        const poll_rdhup: i16 = 0x2000;
        var fds = [_]linux.pollfd{
            .{ .fd = wake_fd, .events = linux.POLL.IN, .revents = 0 },
            .{ .fd = client_fd, .events = poll_rdhup | linux.POLL.HUP | linux.POLL.ERR | linux.POLL.IN, .revents = 0 },
        };
        while (true) {
            fds[0].revents = 0;
            fds[1].revents = 0;
            const rc = linux.poll(&fds, fds.len, -1);
            const signed: isize = @bitCast(rc);
            if (signed < 0) {
                const err = linux.errno(rc);
                if (err == .INTR) continue;
                return;
            }
            if ((fds[0].revents & (linux.POLL.IN | linux.POLL.ERR | linux.POLL.NVAL)) != 0) return;
            if ((fds[1].revents & (poll_rdhup | linux.POLL.HUP | linux.POLL.ERR | linux.POLL.NVAL)) != 0) {
                cancel_flag.store(true, .release);
                return;
            }
            if ((fds[1].revents & linux.POLL.IN) != 0) {
                var peek: [1]u8 = undefined;
                const prc = linux.recvfrom(client_fd, &peek, 1, linux.MSG.PEEK | linux.MSG.DONTWAIT, null, null);
                const psigned: isize = @bitCast(prc);
                if (psigned == 0) {
                    // Clean FIN from peer.
                    cancel_flag.store(true, .release);
                    return;
                }
                if (psigned < 0) {
                    const perr = linux.errno(prc);
                    if (perr != .AGAIN and perr != .INTR) {
                        cancel_flag.store(true, .release);
                        return;
                    }
                } else {
                    // Pipelined unread bytes present; drop POLL.IN to avoid busy-spin, keep watching RDHUP/HUP/ERR.
                    fds[1].events = poll_rdhup | linux.POLL.HUP | linux.POLL.ERR;
                }
            }
        }
    }
};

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

/// Formats the canonical JSON error body for a `507 vram_too_small` refusal (`#208`).
pub fn formatVramTooSmallJson(buf: *[512]u8, shortage: ?vram_types.VramShortage) []const u8 {
    if (shortage) |sh| {
        var msg_buf: [320]u8 = undefined;
        const msg = sh.formatMessage(&msg_buf);
        return std.mem.print(
            buf,
            "{{\"error\":{{\"code\":\"vram_too_small\",\"type\":\"insufficient_storage\",\"message\":\"{s}\",\"need_mib\":{d},\"available_mib\":{d}}}}}\n",
            .{ msg, sh.need_mib, sh.available_mib },
        ) catch "{\"error\":{\"code\":\"vram_too_small\",\"type\":\"insufficient_storage\",\"message\":\"not enough GPU VRAM for this request\"}}\n";
    }
    return "{\"error\":{\"code\":\"vram_too_small\",\"type\":\"insufficient_storage\",\"message\":\"not enough GPU VRAM for this request\"}}\n";
}

/// Sends an HTTP `507 Insufficient Storage` JSON response naming what VRAM was needed and what was free (`#208`).
pub fn respondVramTooSmall(
    req: *std.http.Server.Request,
    shortage: ?vram_types.VramShortage,
) std.http.Server.Request.ExpectContinueError!void {
    var buf: [512]u8 = undefined;
    const body = formatVramTooSmallJson(&buf, shortage);
    try req.respond(body, .{ .status = .insufficient_storage, .extra_headers = &json_headers });
}

/// Sends an HTTP `507 Insufficient Storage` JSON response on control routes (no wildcard CORS, `#208`).
pub fn respondControlVramTooSmall(
    req: *std.http.Server.Request,
    shortage: ?vram_types.VramShortage,
) std.http.Server.Request.ExpectContinueError!void {
    var buf: [512]u8 = undefined;
    const body = formatVramTooSmallJson(&buf, shortage);
    try req.respond(body, .{ .status = .insufficient_storage, .extra_headers = &control_json_headers });
}

/// Emits a terminal SSE `vram_too_small` error event with `need_mib` & `available_mib` followed by `data: [DONE]` (`#208`).
pub fn writeSseVramTooSmallAndEnd(
    bw: *std.http.BodyWriter,
    shortage: ?vram_types.VramShortage,
) std.Io.Writer.Error!void {
    var json_buf: [512]u8 = undefined;
    const body_nl = formatVramTooSmallJson(&json_buf, shortage);
    const body = std.mem.trimEnd(u8, body_nl, "\n");
    try bw.writer.writeAll("data: ");
    try bw.writer.writeAll(body);
    try bw.writer.writeAll("\n\ndata: [DONE]\n\n");
    try bw.writer.flush();
    try bw.flush();
    try bw.end();
}

/// Emits a terminal SSE error event with an explicit message followed by `data: [DONE]` (`#191`).
pub fn writeSseErrorMessageAndEnd(bw: *std.http.BodyWriter, msg: []const u8) std.Io.Writer.Error!void {
    var buf: [512]u8 = undefined;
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

/// Emits a terminal SSE error event followed by `data: [DONE]` and ends the chunked stream (`#51`).
pub fn writeSseErrorAndEnd(bw: *std.http.BodyWriter, err: anyerror) std.Io.Writer.Error!void {
    const msg = switch (err) {
        error.ContextExceeded => "prompt exceeds max_ctx",
        error.EmptyPrompt => "empty prompt",
        error.ImageCountMismatch => "image placeholder count in prompt does not match number of attached images",
        error.UnknownModel => "unknown model",
        error.NoModelLoaded => "no model loaded (use POST /v1/models/load)",
        error.ModelBusy => "model swap blocked by active requests",
        error.LoadFailed => "failed to load requested model",
        error.VramLimitExceeded => "model cannot fit under the current VRAM limit",
        error.CudaContextPoisoned => "cuda_context_poisoned: GPU context faulted; daemon restart required",
        error.InvalidRole => "unsupported message role for this chat template",
        error.UnsupportedTools => "tools are not supported by this model's chat template",
        error.TokenizeFailed => "failed to tokenize prompt",
        error.VisionNotConfigured => "vision input requires starting neutrino-serve with --mmproj <mmproj.gguf>",
        else => "generation failed",
    };
    try writeSseErrorMessageAndEnd(bw, msg);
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

test "findHeaderInBytes parses valid headers and always terminates on random or corrupted bytes (#175)" {
    const head = "POST /v1/images/edits HTTP/1.1\r\nHost: 127.0.0.1:13703\r\nX-Request-Id:   edit-42  \r\nContent-Type: application/json\r\n\r\n{\"ignored\":1}";
    try std.testing.expectEqualStrings("edit-42", findHeaderInBytes(head, "x-request-id").?);
    try std.testing.expectEqualStrings("127.0.0.1:13703", findHeaderInBytes(head, "HOST").?);
    try std.testing.expect(findHeaderInBytes(head, "missing") == null);
    try std.testing.expect(findHeaderInBytes("", "x-request-id") == null);
    try std.testing.expect(findHeaderInBytes("no crlf at all", "x-request-id") == null);
    try std.testing.expect(findHeaderInBytes("GET / HTTP/1.1\r\n: emptyname\r\nno-colon-line\r\n", "x-request-id") == null);

    // Random corrupted bytes (e.g. PNG/JPEG body overwriting read_buf): must ALWAYS terminate.
    var prng = std.Random.DefaultPrng.init(0x175_CAFE);
    const rng = prng.random();
    var buf: [512]u8 = undefined;
    for (0..512) |trial| {
        const len = (trial % buf.len);
        rng.bytes(buf[0..len]);
        _ = findHeaderInBytes(buf[0..len], "x-request-id");
    }
}

test "formatVramTooSmallJson encodes 507 vram_too_small with need_mib and available_mib (#208)" {
    const gpa = std.testing.allocator;
    var buf: [512]u8 = undefined;

    const with_sh = formatVramTooSmallJson(&buf, .{ .need_mib = 1028, .available_mib = 400, .ceiling_mib = 23_098 });
    var p1 = try std.json.parseFromSlice(std.json.Value, gpa, with_sh, .{});
    defer p1.deinit();
    const err_obj = p1.value.object.get("error").?.object;
    try std.testing.expectEqualStrings("vram_too_small", err_obj.get("code").?.string);
    try std.testing.expectEqualStrings("insufficient_storage", err_obj.get("type").?.string);
    try std.testing.expectEqual(@as(i64, 1028), err_obj.get("need_mib").?.integer);
    try std.testing.expectEqual(@as(i64, 400), err_obj.get("available_mib").?.integer);
    try std.testing.expect(std.mem.find(u8, err_obj.get("message").?.string, "1028 MiB") != null);
    try std.testing.expect(std.mem.find(u8, err_obj.get("message").?.string, "400 MiB") != null);

    const no_sh = formatVramTooSmallJson(&buf, null);
    var p2 = try std.json.parseFromSlice(std.json.Value, gpa, no_sh, .{});
    defer p2.deinit();
    try std.testing.expectEqualStrings("vram_too_small", p2.value.object.get("error").?.object.get("code").?.string);
}
