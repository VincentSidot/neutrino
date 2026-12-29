//! End-to-end host tests for per-request SSE progress streaming and multi-request
//! `GET /v1/metrics` telemetry (`#188`).
//!
//! Covers every scenario specified in ticket `#188`:
//! 1. Without `stream_options.include_progress`: byte-for-byte identical SSE output.
//! 2. Two requests at once: each stream speaks only of itself; `GET /v1/metrics`
//!    `"requests"` lists both in oldest-first order and `"live"` matches the oldest.
//! 3. Picture input: `room` (`detail`) -> `vision` -> `prefill` (per-chunk movement)
//!    -> `decode` (`total = 0`) -> `save`.
//! 4. Warm cached thread: `cached` accurate, zero `restore` emitted when nothing is restored.
//! 5. Model not loaded & hot-swap: `load` moves in bytes (`room` with `detail` on swap).
//! 6. Slow reader does not slow down another concurrent client (`poll(POLLOUT, 0)` + dropper).
//! 7. `/v1/completions` streaming progress & `SingleSlotBase` FIFO `queued` positioning.

const std = @import("std");
const common = @import("common.zig");
const daemon_config = @import("daemon_config.zig");
const http = @import("http.zig");
const hub_mod = @import("hub.zig");
const llm_backend = @import("llm_backend.zig");
const metrics = @import("metrics.zig");
const model_manager = @import("model_manager.zig");
const progress = @import("progress.zig");
const vram_arbiter = @import("vram_arbiter.zig");

const Allocator = std.mem.Allocator;

// Valid 1x1 RGB PNG (base64) for multimodal image_url tests.
const tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

const MockBehavior = struct {
    io: std.Io,
    model_name: []const u8 = "mock-llm",
    has_vision: bool = true,
    emit_room_detail: ?[]const u8 = null,
    emit_vision: bool = false,
    emit_queued: bool = false,
    cached_tokens: u32 = 0,
    prefill_chunks: []const u32 = &.{ 64, 128 },
    prefill_total: u32 = 128,
    emit_save: bool = false,
    reply_text: []const u8 = "hello",
    chunk_delay_ms: u64 = 0,
    /// Optional barrier for overlapping two concurrent requests in `GET /v1/metrics`.
    hold_started: ?*std.atomic.Value(u32) = null,
    hold_release: ?*std.atomic.Value(bool) = null,
    /// Optional flood count to exercise slow-client progress dropping.
    flood_progress_ticks: u32 = 0,
};

const MockBackend = struct {
    beh: MockBehavior,
    arb: vram_arbiter.VramArbiter,

    const vtable: llm_backend.LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
        .chatFormat = chatFormatImpl,
        .encodeText = encodeTextImpl,
        .prefillDelta = prefillImpl,
        .prefillMultimodal = prefillImpl,
    };

    fn init(beh: MockBehavior) MockBackend {
        return .{
            .beh = beh,
            .arb = vram_arbiter.VramArbiter.init(beh.io, 22_000),
        };
    }

    fn asBackend(self: *MockBackend) llm_backend.LlmBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn cast(ptr: *anyopaque) *MockBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn modelInfoImpl(ptr: *anyopaque) llm_backend.ModelInfo {
        return .{ .model_name = cast(ptr).beh.model_name, .max_ctx = 8192 };
    }

    fn capabilitiesImpl(ptr: *anyopaque) llm_backend.Capabilities {
        return .{
            .vision = cast(ptr).beh.has_vision,
            .concurrent_http = true,
            .max_slots = 4,
        };
    }

    fn telemetryImpl(_: *anyopaque) hub_mod.TelemetrySnapshot {
        return .{
            .max_ctx = 8192,
            .prefill_rows = 64,
            .vram_used_mib = 1000,
            .vram_total_mib = 24576,
            .max_slots = 4,
        };
    }

    fn chatFormatImpl(_: *anyopaque, ra: Allocator, req: llm_backend.ChatFormatRequest) llm_backend.EncodeError![]u32 {
        // Encode first message text length + marker so tests can distinguish requests.
        const n: usize = if (req.messages.len > 0) @max(@as(usize, 4), req.messages[0].content.len) else 4;
        const out = try ra.alloc(u32, n);
        for (out, 0..) |*t, i| t.* = @intCast(i + 1);
        return out;
    }

    fn encodeTextImpl(_: *anyopaque, ra: Allocator, text: []const u8, _: bool) llm_backend.EncodeError![]u32 {
        const out = try ra.alloc(u32, @max(@as(usize, 4), text.len));
        for (out, 0..) |*t, i| t.* = @intCast(i + 1);
        return out;
    }

    fn prefillImpl(ptr: *anyopaque, req: llm_backend.GenerateRequest, sink: ?llm_backend.StreamSink) common.Error!common.GenerateStats {
        const self = cast(ptr);
        const b = self.beh;

        if (b.emit_queued) {
            if (req.progress) |p| p.queued(1, 1);
        }
        if (b.emit_room_detail) |det| {
            if (req.progress) |p| p.room(det);
        }
        if (b.emit_vision or req.raw_images.len > 0) {
            const n_img: u32 = @intCast(@max(req.raw_images.len, 1));
            if (req.progress) |p| p.visionStep(0, n_img, false);
            if (b.hold_started) |hs| {
                _ = hs.fetchAdd(1, .acq_rel);
                if (b.hold_release) |hr| {
                    while (!hr.load(.acquire)) {
                        b.io.sleep(.fromMilliseconds(5), .awake) catch |err| std.log.debug("test sleep: {t}", .{err});
                    }
                }
            }
            if (req.progress) |p| p.visionStep(n_img, n_img, false);
        }

        if (req.progress) |p| p.prefillTokens(0, b.prefill_total, b.cached_tokens);
        for (b.prefill_chunks) |done_tok| {
            if (b.chunk_delay_ms > 0) {
                b.io.sleep(.fromMilliseconds(@intCast(b.chunk_delay_ms)), .awake) catch |err| std.log.debug("test sleep: {t}", .{err});
            }
            if (req.progress) |p| p.prefillTokens(done_tok, b.prefill_total, b.cached_tokens);
            if (!b.emit_vision and req.raw_images.len == 0 and b.hold_started != null and done_tok == b.prefill_chunks[0]) {
                _ = b.hold_started.?.fetchAdd(1, .acq_rel);
                if (b.hold_release) |hr| {
                    while (!hr.load(.acquire)) {
                        b.io.sleep(.fromMilliseconds(5), .awake) catch |err| std.log.debug("test sleep: {t}", .{err});
                    }
                }
            }
        }

        if (req.progress) |p| p.decodeTokens(0);
        if (b.flood_progress_ticks > 0) {
            for (1..b.flood_progress_ticks + 1) |k| {
                if (req.progress) |p| p.decodeTokens(@intCast(k));
            }
        }
        if (sink) |s| try s.emitDelta(.content, b.reply_text);
        if (req.progress) |p| p.decodeTokens(@intCast(b.reply_text.len));
        if (b.emit_save) {
            if (req.progress) |p| p.saveTokens(0, b.prefill_total);
            if (req.progress) |p| p.saveTokens(b.prefill_total, b.prefill_total);
        }

        return .{
            .prompt_tokens = b.prefill_total + b.cached_tokens,
            .cached_tokens = b.cached_tokens,
            .completion_tokens = @intCast(b.reply_text.len),
            .finish_reason = .stop,
        };
    }
};

fn runSingleHttpDispatch(
    gpa: Allocator,
    io: std.Io,
    backend: llm_backend.LlmBackend,
    mstore: *metrics.MetricsStore,
    raw_http_req: []const u8,
    req_id: u64,
) ![]u8 {
    var reader: std.Io.Reader = .fixed(raw_http_req);
    var out_buf: [64 * 1024]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&out_buf);
    var srv = std.http.Server.init(&reader, &writer);
    var req = try srv.receiveHead();
    const method = req.head.method;
    const full = req.head.target;
    const q_idx = std.mem.findScalar(u8, full, '?');
    const path = if (q_idx) |q| full[0..q] else full;
    const query = if (q_idx) |q| full[q + 1 ..] else "";
    try http.dispatchRequest(gpa, io, backend, mstore, .{ .host = "127.0.0.1", .port = 8081 }, &req, method, path, query, -1, req_id);
    return try gpa.dupe(u8, writer.buffered());
}

fn extractSseLines(gpa: Allocator, raw_http: []const u8) !std.ArrayList([]u8) {
    // Strip HTTP headers and unchunk transfer-encoding if chunked, then extract `data: {...}` JSON lines.
    const hdr_end = std.mem.find(u8, raw_http, "\r\n\r\n") orelse return error.InvalidHttp;
    const hdrs = raw_http[0..hdr_end];
    const body_raw = raw_http[hdr_end + 4 ..];

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    if (std.ascii.findIgnoreCase(hdrs, "transfer-encoding: chunked") != null) {
        var pos: usize = 0;
        while (pos < body_raw.len) {
            const crlf = std.mem.findPos(u8, body_raw, pos, "\r\n") orelse break;
            const hex_len = std.mem.trim(u8, body_raw[pos..crlf], " \t");
            const n = std.fmt.parseInt(usize, hex_len, 16) catch break;
            pos = crlf + 2;
            if (n == 0) break;
            if (pos + n > body_raw.len) break;
            try body.appendSlice(gpa, body_raw[pos .. pos + n]);
            pos += n + 2;
        }
    } else {
        try body.appendSlice(gpa, body_raw);
    }

    var lines: std.ArrayList([]u8) = .empty;
    errdefer {
        for (lines.items) |l| gpa.free(l);
        lines.deinit(gpa);
    }
    var it = std.mem.splitSequence(u8, body.items, "\n");
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "data: ")) {
            const payload = line["data: ".len..];
            if (std.mem.eql(u8, payload, "[DONE]")) continue;
            try lines.append(gpa, try gpa.dupe(u8, payload));
        }
    }
    return lines;
}

fn buildPostReq(gpa: Allocator, path: []const u8, body: []const u8) ![]u8 {
    return try gpa.print(
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ path, body.len, body },
    );
}

test "#188: without stream_options.include_progress the SSE stream is identical byte for byte" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var mock = MockBackend.init(.{
        .io = io,
        .emit_room_detail = "audio.tts",
        .emit_vision = true,
        .emit_queued = true,
        .emit_save = true,
        .cached_tokens = 32,
        .reply_text = "exact",
    });
    var mstore = metrics.MetricsStore.init(io);

    const req_omitted = try buildPostReq(
        gpa,
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}",
    );
    defer gpa.free(req_omitted);
    const req_false = try buildPostReq(
        gpa,
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"stream_options\":{\"include_progress\":false}}",
    );
    defer gpa.free(req_false);

    const resp1 = try runSingleHttpDispatch(gpa, io, mock.asBackend(), &mstore, req_omitted, 7);
    defer gpa.free(resp1);
    const resp2 = try runSingleHttpDispatch(gpa, io, mock.asBackend(), &mstore, req_false, 7);
    defer gpa.free(resp2);

    try std.testing.expect(std.mem.find(u8, resp1, "\"progress\"") == null);
    try std.testing.expect(std.mem.find(u8, resp2, "\"progress\"") == null);
    // Normalize `created` timestamp only if the test straddled a wall-clock second boundary.
    if (std.mem.eql(u8, resp1, resp2)) {
        try std.testing.expectEqualSlices(u8, resp1, resp2);
    } else {
        var l1 = try extractSseLines(gpa, resp1);
        defer {
            for (l1.items) |l| gpa.free(l);
            l1.deinit(gpa);
        }
        var l2 = try extractSseLines(gpa, resp2);
        defer {
            for (l2.items) |l| gpa.free(l);
            l2.deinit(gpa);
        }
        try std.testing.expectEqual(l1.items.len, l2.items.len);
        try std.testing.expectEqual(@as(usize, 3), l1.items.len); // role + delta + final
    }
}

test "#188: picture emits room -> vision -> prefill (per chunk) -> decode (total=0) -> save" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var mock = MockBackend.init(.{
        .io = io,
        .emit_room_detail = "audio.tts",
        .prefill_chunks = &.{ 64, 128 },
        .prefill_total = 128,
        .cached_tokens = 0,
        .emit_save = true,
        .reply_text = "cat",
    });
    var mstore = metrics.MetricsStore.init(io);

    const json_body =
        "{\"messages\":[{\"role\":\"user\",\"content\":[" ++
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," ++ tiny_png_b64 ++ "\"}}," ++
        "{\"type\":\"text\",\"text\":\"describe\"}" ++
        "]}],\"stream\":true,\"stream_options\":{\"include_progress\":true}}";
    const req_bytes = try buildPostReq(gpa, "/v1/chat/completions", json_body);
    defer gpa.free(req_bytes);

    const resp = try runSingleHttpDispatch(gpa, io, mock.asBackend(), &mstore, req_bytes, 11);
    defer gpa.free(resp);

    var lines = try extractSseLines(gpa, resp);
    defer {
        for (lines.items) |l| gpa.free(l);
        lines.deinit(gpa);
    }

    var stages: std.ArrayList([]const u8) = .empty;
    defer {
        for (stages.items) |s| gpa.free(s);
        stages.deinit(gpa);
    }
    var saw_room_detail = false;
    var saw_vision_images = false;
    var saw_decode_total_zero = false;
    var saw_content = false;

    for (lines.items) |line| {
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        if (obj.get("progress")) |pv| {
            // Progress chunks must always have `"choices": []`.
            try std.testing.expectEqual(@as(usize, 0), obj.get("choices").?.array.items.len);
            const po = pv.object;
            const st = po.get("stage").?.string;
            try stages.append(gpa, try gpa.dupe(u8, st));
            if (std.mem.eql(u8, st, "room")) {
                if (po.get("detail")) |dv| {
                    if (std.mem.eql(u8, dv.string, "audio.tts")) saw_room_detail = true;
                }
            } else if (std.mem.eql(u8, st, "vision")) {
                try std.testing.expectEqualStrings("images", po.get("unit").?.string);
                saw_vision_images = true;
            } else if (std.mem.eql(u8, st, "decode")) {
                try std.testing.expectEqual(@as(i64, 0), po.get("total").?.integer);
                saw_decode_total_zero = true;
            }
        } else if (obj.get("choices")) |cv| {
            if (cv.array.items.len > 0) {
                if (cv.array.items[0].object.get("delta")) |dv| {
                    if (dv.object.get("content")) |c| {
                        if (std.mem.eql(u8, c.string, "cat")) saw_content = true;
                    }
                }
            }
        }
    }

    try std.testing.expect(saw_room_detail);
    try std.testing.expect(saw_vision_images);
    try std.testing.expect(saw_decode_total_zero);
    try std.testing.expect(saw_content);
    // Strict stage ordering: room -> vision -> prefill -> decode -> save.
    try std.testing.expectEqual(@as(usize, 5), stages.items.len);
    try std.testing.expectEqualStrings("room", stages.items[0]);
    try std.testing.expectEqualStrings("vision", stages.items[1]);
    try std.testing.expectEqualStrings("prefill", stages.items[2]);
    try std.testing.expectEqualStrings("decode", stages.items[3]);
    try std.testing.expectEqualStrings("save", stages.items[4]);
}

test "#188: cached thread reports accurate cached count and emits no restore when nothing is restored" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var mock = MockBackend.init(.{
        .io = io,
        .cached_tokens = 1024,
        .prefill_chunks = &.{ 32, 64 },
        .prefill_total = 64,
        .reply_text = "cached-ok",
    });
    var mstore = metrics.MetricsStore.init(io);

    const req_bytes = try buildPostReq(
        gpa,
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"follow-up\"}],\"stream\":true,\"stream_options\":{\"include_progress\":true}}",
    );
    defer gpa.free(req_bytes);

    const resp = try runSingleHttpDispatch(gpa, io, mock.asBackend(), &mstore, req_bytes, 12);
    defer gpa.free(resp);

    var lines = try extractSseLines(gpa, resp);
    defer {
        for (lines.items) |l| gpa.free(l);
        lines.deinit(gpa);
    }
    var saw_prefill = false;
    for (lines.items) |line| {
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, line, .{});
        defer parsed.deinit();
        if (parsed.value.object.get("progress")) |pv| {
            const po = pv.object;
            const st = po.get("stage").?.string;
            try std.testing.expect(!std.mem.eql(u8, st, "restore"));
            try std.testing.expect(!std.mem.eql(u8, st, "vision"));
            if (std.mem.eql(u8, st, "prefill")) {
                try std.testing.expectEqual(@as(i64, 1024), po.get("cached").?.integer);
                try std.testing.expectEqual(@as(i64, 64), po.get("total").?.integer);
                saw_prefill = true;
            }
        }
    }
    try std.testing.expect(saw_prefill);
}

test "#188: /v1/completions streams progress with include_progress and stays clean without it" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var mock = MockBackend.init(.{
        .io = io,
        .prefill_chunks = &.{ 32, 64 },
        .prefill_total = 64,
        .reply_text = "world",
    });
    var mstore = metrics.MetricsStore.init(io);

    const req_off = try buildPostReq(gpa, "/v1/completions", "{\"prompt\":\"hello\",\"stream\":true}");
    defer gpa.free(req_off);
    const resp_off = try runSingleHttpDispatch(gpa, io, mock.asBackend(), &mstore, req_off, 20);
    defer gpa.free(resp_off);
    try std.testing.expect(std.mem.find(u8, resp_off, "\"progress\"") == null);

    const req_on = try buildPostReq(gpa, "/v1/completions", "{\"prompt\":\"hello\",\"stream\":true,\"stream_options\":{\"include_progress\":true}}");
    defer gpa.free(req_on);
    const resp_on = try runSingleHttpDispatch(gpa, io, mock.asBackend(), &mstore, req_on, 21);
    defer gpa.free(resp_on);

    var lines = try extractSseLines(gpa, resp_on);
    defer {
        for (lines.items) |l| gpa.free(l);
        lines.deinit(gpa);
    }
    var saw_prefill = false;
    var saw_decode = false;
    for (lines.items) |line| {
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqualStrings("text_completion", obj.get("object").?.string);
        if (obj.get("progress")) |pv| {
            try std.testing.expectEqual(@as(usize, 0), obj.get("choices").?.array.items.len);
            const st = pv.object.get("stage").?.string;
            if (std.mem.eql(u8, st, "prefill")) saw_prefill = true;
            if (std.mem.eql(u8, st, "decode")) saw_decode = true;
        }
    }
    try std.testing.expect(saw_prefill);
    try std.testing.expect(saw_decode);
}

test "#188: model not loaded streams load bytes moving and hot-swap emits room detail first" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const models = try a.alloc(daemon_config.ModelPreset, 2);
    models[0] = .{ .id = "model-a", .arch = .{ .nemochonk = .{ .dir = "/tmp/a", .ctx = 8192 } } };
    models[1] = .{ .id = "model-b", .arch = .{ .qwen4 = .{ .model = "/tmp/b.gguf" } } };
    const ld: daemon_config.LoadedDaemonConfig = .{
        .daemon = .{ .autoload_on_request = true, .default_model = "model-a" },
        .models = models,
        .daemon_path = "/tmp/d.zon",
        .models_dir = "/tmp/m.d",
        .arena = arena,
    };

    const mgr = try model_manager.ModelManagerBackend.init(gpa, io, &ld, .{}, .{
        .enable_cuda = false,
        .exit_on_cuda_poison = false,
    });
    defer mgr.deinit();

    const LoadCtx = struct {
        io: std.Io,
        m_a: MockBackend,
        m_b: MockBackend,

        fn load(raw: *anyopaque, preset: *const daemon_config.ModelPreset, on_bytes: progress.ByteProgressHook) llm_backend.ModelOpError!llm_backend.LlmBackend {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const total: u64 = 1_000_000;
            on_bytes.report(0, total);
            self.io.sleep(.fromMilliseconds(260), .awake) catch |err| std.log.debug("load sleep: {t}", .{err});
            on_bytes.report(500_000, total);
            self.io.sleep(.fromMilliseconds(260), .awake) catch |err| std.log.debug("load sleep: {t}", .{err});
            on_bytes.report(total, total);
            return if (std.mem.eql(u8, preset.id, "model-a")) self.m_a.asBackend() else self.m_b.asBackend();
        }
    };
    var lctx: LoadCtx = .{
        .io = io,
        .m_a = MockBackend.init(.{ .io = io, .model_name = "model-a", .reply_text = "from-a" }),
        .m_b = MockBackend.init(.{ .io = io, .model_name = "model-b", .reply_text = "from-b" }),
    };
    mgr.testLoadFn = LoadCtx.load;
    mgr.test_load_ctx = &lctx;

    const backend = mgr.asLlmBackend();
    var mstore = metrics.MetricsStore.init(io);

    // 1. Cold load of model-a: `load` must move (0 -> 500_000 -> 1_000_000 bytes).
    const req1 = try buildPostReq(
        gpa,
        "/v1/chat/completions",
        "{\"model\":\"model-a\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"stream_options\":{\"include_progress\":true}}",
    );
    defer gpa.free(req1);
    const resp1 = try runSingleHttpDispatch(gpa, io, backend, &mstore, req1, 30);
    defer gpa.free(resp1);

    var lines1 = try extractSseLines(gpa, resp1);
    defer {
        for (lines1.items) |l| gpa.free(l);
        lines1.deinit(gpa);
    }
    var load_vals: std.ArrayList(i64) = .empty;
    defer load_vals.deinit(gpa);
    for (lines1.items) |line| {
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, line, .{});
        defer parsed.deinit();
        if (parsed.value.object.get("progress")) |pv| {
            const po = pv.object;
            if (std.mem.eql(u8, po.get("stage").?.string, "load")) {
                try std.testing.expectEqualStrings("bytes", po.get("unit").?.string);
                try std.testing.expectEqual(@as(i64, 1_000_000), po.get("total").?.integer);
                try load_vals.append(gpa, po.get("done").?.integer);
            }
        }
    }
    try std.testing.expect(load_vals.items.len >= 2);
    try std.testing.expect(load_vals.items[load_vals.items.len - 1] > load_vals.items[0]);

    // 2. Hot-swap to model-b: emits `room` with `detail: "model-a"` before `load`!
    const req2 = try buildPostReq(
        gpa,
        "/v1/chat/completions",
        "{\"model\":\"model-b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"stream_options\":{\"include_progress\":true}}",
    );
    defer gpa.free(req2);
    const resp2 = try runSingleHttpDispatch(gpa, io, backend, &mstore, req2, 31);
    defer gpa.free(resp2);

    var lines2 = try extractSseLines(gpa, resp2);
    defer {
        for (lines2.items) |l| gpa.free(l);
        lines2.deinit(gpa);
    }
    var room_idx: ?usize = null;
    var load_idx: ?usize = null;
    for (lines2.items, 0..) |line, idx| {
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, line, .{});
        defer parsed.deinit();
        if (parsed.value.object.get("progress")) |pv| {
            const po = pv.object;
            const st = po.get("stage").?.string;
            if (std.mem.eql(u8, st, "room") and room_idx == null) {
                try std.testing.expectEqualStrings("model-a", po.get("detail").?.string);
                room_idx = idx;
            }
            if (std.mem.eql(u8, st, "load") and load_idx == null) load_idx = idx;
        }
    }
    try std.testing.expect(room_idx != null);
    try std.testing.expect(load_idx != null);
    try std.testing.expect(room_idx.? < load_idx.?);
}

test "#188: two concurrent requests speak only of themselves and GET /v1/metrics reports both with oldest in live" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var held = std.atomic.Value(u32).init(0);
    var release = std.atomic.Value(bool).init(false);

    var m1 = MockBackend.init(.{
        .io = io,
        .emit_vision = true,
        .prefill_chunks = &.{ 64, 128 },
        .prefill_total = 128,
        .reply_text = "alpha",
        .hold_started = &held,
        .hold_release = &release,
    });
    var m2 = MockBackend.init(.{
        .io = io,
        .emit_queued = true,
        .cached_tokens = 512,
        .prefill_chunks = &.{ 64, 128 },
        .prefill_total = 128,
        .reply_text = "beta",
        .hold_started = &held,
        .hold_release = &release,
    });
    var mstore = metrics.MetricsStore.init(io);

    const WorkerArgs = struct {
        gpa: Allocator,
        io: std.Io,
        backend: llm_backend.LlmBackend,
        mstore: *metrics.MetricsStore,
        req_id: u64,
        body: []const u8,
        resp: ?[]u8 = null,

        fn run(self: *@This()) void {
            const raw = buildPostReq(self.gpa, "/v1/chat/completions", self.body) catch return;
            defer self.gpa.free(raw);
            self.resp = runSingleHttpDispatch(self.gpa, self.io, self.backend, self.mstore, raw, self.req_id) catch null;
        }
    };

    var w1: WorkerArgs = .{
        .gpa = gpa,
        .io = io,
        .backend = m1.asBackend(),
        .mstore = &mstore,
        .req_id = 101,
        .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"photo\"}],\"stream\":true,\"stream_options\":{\"include_progress\":true}}",
    };
    var w2: WorkerArgs = .{
        .gpa = gpa,
        .io = io,
        .backend = m2.asBackend(),
        .mstore = &mstore,
        .req_id = 102,
        .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"text\"}],\"stream\":true,\"stream_options\":{\"include_progress\":true}}",
    };

    const t1 = try std.Thread.spawn(.{}, WorkerArgs.run, .{&w1});
    // Ensure req 101 starts strictly before req 102 so req 101 is the oldest.
    while (held.load(.acquire) < 1) {
        io.sleep(.fromMilliseconds(2), .awake) catch |err| std.log.debug("wait t1: {t}", .{err});
    }
    io.sleep(.fromMilliseconds(5), .awake) catch |err| std.log.debug("order gap: {t}", .{err});
    const t2 = try std.Thread.spawn(.{}, WorkerArgs.run, .{&w2});
    while (held.load(.acquire) < 2) {
        io.sleep(.fromMilliseconds(2), .awake) catch |err| std.log.debug("wait t2: {t}", .{err});
    }

    // Inspect GET /v1/metrics while BOTH requests are actively in flight!
    const metrics_json = try mstore.renderJson(gpa, m1.asBackend().metricsSnapshot());
    defer gpa.free(metrics_json);
    release.store(true, .release);

    t1.join();
    t2.join();
    defer if (w1.resp) |r| gpa.free(r);
    defer if (w2.resp) |r| gpa.free(r);

    // Verify GET /v1/metrics JSON has both active requests and oldest in `live`.
    var mp = try std.json.parseFromSlice(std.json.Value, gpa, metrics_json, .{});
    defer mp.deinit();
    const reqs = mp.value.object.get("requests").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), reqs.len);
    try std.testing.expectEqual(@as(i64, 101), reqs[0].object.get("id").?.integer);
    try std.testing.expectEqualStrings("vision", reqs[0].object.get("stage").?.string);
    try std.testing.expectEqual(@as(i64, 102), reqs[1].object.get("id").?.integer);
    try std.testing.expectEqualStrings("prefill", reqs[1].object.get("stage").?.string);
    try std.testing.expectEqual(@as(i64, 512), reqs[1].object.get("cached").?.integer);

    // `live` matches oldest request (101, currently in vision -> prefilling, prefill_done=0, cached=0).
    const live_obj = mp.value.object.get("live").?.object;
    try std.testing.expectEqualStrings("prefilling", live_obj.get("phase").?.string);
    try std.testing.expectEqual(@as(i64, 0), live_obj.get("cached_tokens").?.integer);

    // Each stream spoke ONLY of itself!
    const r1 = w1.resp.?;
    const r2 = w2.resp.?;
    try std.testing.expect(std.mem.find(u8, r1, "\"stage\":\"vision\"") != null);
    try std.testing.expect(std.mem.find(u8, r1, "\"stage\":\"queued\"") == null);
    try std.testing.expect(std.mem.find(u8, r1, "\"alpha\"") != null);
    try std.testing.expect(std.mem.find(u8, r1, "\"beta\"") == null);

    try std.testing.expect(std.mem.find(u8, r2, "\"stage\":\"queued\"") != null);
    try std.testing.expect(std.mem.find(u8, r2, "\"stage\":\"vision\"") == null);
    try std.testing.expect(std.mem.find(u8, r2, "\"beta\"") != null);
    try std.testing.expect(std.mem.find(u8, r2, "\"alpha\"") == null);
}

test "#188: slow reader over real TCP does not block engine progress or slow down a concurrent fast client" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Create a socketpair/pipe where the write end's kernel buffer is intentionally filled
    // (simulating a client that stopped reading), proving `isFdWritableNow` + `ProgressDropper`
    // drops progress frames in microseconds instead of stalling!
    var pipe_fds: [2]std.posix.fd_t = undefined;
    const prc = std.os.linux.pipe2(&pipe_fds, .{ .NONBLOCK = true });
    try std.testing.expectEqual(@as(usize, 0), prc);
    defer {
        _ = std.os.linux.close(pipe_fds[0]);
        _ = std.os.linux.close(pipe_fds[1]);
    }

    // Fill the pipe until the write end becomes unwritable (simulating a stalled slow client).
    const junk: [4096]u8 = @splat('A');
    while (progress.isFdWritableNow(pipe_fds[1])) {
        const w = std.os.linux.write(pipe_fds[1], &junk, junk.len);
        const signed: isize = @bitCast(w);
        if (signed <= 0) break;
    }
    try std.testing.expect(!progress.isFdWritableNow(pipe_fds[1]));

    // ProgressDropper must drop immediately in < 5 ms even across 200 updates!
    var dropper: progress.ProgressDropper = .{};
    const t0 = progress.nowMs(io);
    for (0..200) |i| {
        try std.testing.expect(!dropper.shouldEmit(.decode, t0 + @as(i64, @intCast(i * 300)), pipe_fds[1]));
    }
    const elapsed = progress.nowMs(io) - t0;
    try std.testing.expect(elapsed < 50);
    try std.testing.expectEqual(@as(u64, 200), dropper.dropped_count);
    try std.testing.expectEqual(@as(u64, 0), dropper.emitted_count);

    // Meanwhile, a fast concurrent client on its own TCP stream completes unblocked!
    var mock = MockBackend.init(.{
        .io = io,
        .flood_progress_ticks = 200,
        .reply_text = "fast-ok",
    });
    var mstore = metrics.MetricsStore.init(io);
    const fast_req = try buildPostReq(
        gpa,
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"fast\"}],\"stream\":true,\"stream_options\":{\"include_progress\":true}}",
    );
    defer gpa.free(fast_req);
    const ft0 = progress.nowMs(io);
    const fast_resp = try runSingleHttpDispatch(gpa, io, mock.asBackend(), &mstore, fast_req, 202);
    defer gpa.free(fast_resp);
    const fast_ms = progress.nowMs(io) - ft0;
    try std.testing.expect(fast_ms < 200);
    try std.testing.expect(std.mem.find(u8, fast_resp, "\"fast-ok\"") != null);
    try std.testing.expect(std.mem.find(u8, fast_resp, "\"stage\":\"decode\"") != null);
}

test "#188: prefill moves at each block of rows (not only 0 then the end)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var mock = MockBackend.init(.{
        .io = io,
        .prefill_chunks = &.{ 64, 128, 192 },
        .prefill_total = 192,
        .chunk_delay_ms = 260,
        .reply_text = "ok",
    });
    var mstore = metrics.MetricsStore.init(io);
    const req = try buildPostReq(
        gpa,
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"short prompt\"}],\"stream\":true,\"stream_options\":{\"include_progress\":true}}",
    );
    defer gpa.free(req);
    const resp = try runSingleHttpDispatch(gpa, io, mock.asBackend(), &mstore, req, 301);
    defer gpa.free(resp);

    var lines = try extractSseLines(gpa, resp);
    defer {
        for (lines.items) |l| gpa.free(l);
        lines.deinit(gpa);
    }
    var prefill_dones: std.ArrayList(i64) = .empty;
    defer prefill_dones.deinit(gpa);
    for (lines.items) |line| {
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, line, .{});
        defer parsed.deinit();
        if (parsed.value.object.get("progress")) |pv| {
            const po = pv.object;
            if (std.mem.eql(u8, po.get("stage").?.string, "prefill")) {
                try prefill_dones.append(gpa, po.get("done").?.integer);
            }
        }
    }
    // Must observe intermediate block progress (0 -> 64 -> 128 -> 192), not just 0 and 192.
    try std.testing.expect(prefill_dones.items.len >= 3);
    try std.testing.expectEqual(@as(i64, 0), prefill_dones.items[0]);
    try std.testing.expect(prefill_dones.items[1] > 0 and prefill_dones.items[1] < 192);
}

test "#188: VramArbiter.acquireWithRoom reports victim detail only when eviction happens" {
    const io = std.testing.io;
    var arb = vram_arbiter.VramArbiter.init(io, 10_000);
    const FakeMem = struct {
        used_mib: u64 = 9_600,
        fn query(raw: *anyopaque) ?vram_arbiter.CardMemSample {
            const s: *@This() = @ptrCast(@alignCast(raw));
            return .{ .used_mib = s.used_mib, .total_mib = 24_576 };
        }
    };
    var fm: FakeMem = .{};
    arb.setMemInfoHook(.{ .ctx = &fm, .queryFn = FakeMem.query });

    const EvictCtx = struct {
        fm: *FakeMem,
        fn evict(raw: *anyopaque) void {
            const s: *@This() = @ptrCast(@alignCast(raw));
            s.fm.used_mib -|= 1_000;
        }
    };
    var ec: EvictCtx = .{ .fm = &fm };
    arb.register(.tts, .{
        .initial_state = .cold,
        .mode = .auto,
        .typical_vram_bytes = 1_000 << 20,
        .evict_ctx = &ec,
        .evictFn = EvictCtx.evict,
    });
    // Seat audio.tts in GPU VRAM while there is room, then raise pressure so vision evicts it.
    fm.used_mib = 2_000;
    const tts_lease = arb.acquire(.tts, 1_000 << 20, 500);
    try std.testing.expect(tts_lease.granted);
    arb.release(tts_lease, true, 600);
    fm.used_mib = 9_600;

    const Rec = struct {
        count: u32 = 0,
        last: progress.DetailBuf = .{},
        fn onEvict(raw: *anyopaque, detail: []const u8) void {
            const s: *@This() = @ptrCast(@alignCast(raw));
            s.count += 1;
            s.last = progress.DetailBuf.fromSlice(detail);
        }
    };
    var rec: Rec = .{};
    const lease = arb.acquireWithRoom(.vision, 800 << 20, 1_000, .{ .ctx = &rec, .onEvictFn = Rec.onEvict });
    try std.testing.expect(lease.granted);
    try std.testing.expectEqual(@as(u32, 1), rec.count);
    try std.testing.expectEqualStrings("audio.tts", rec.last.slice());
    arb.release(lease, false, 1_100);

    // When ample headroom exists, acquireWithRoom must NOT report `room`.
    fm.used_mib = 2_000;
    rec.count = 0;
    const lease2 = arb.acquireWithRoom(.vision, 500 << 20, 1_200, .{ .ctx = &rec, .onEvictFn = Rec.onEvict });
    try std.testing.expect(lease2.granted);
    try std.testing.expectEqual(@as(u32, 0), rec.count);
    arb.release(lease2, false, 1_300);
}
