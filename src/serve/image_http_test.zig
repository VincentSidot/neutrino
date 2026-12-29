//! Host integration tests for HTTP image edit transport, large-body header safety,
//! cooperative cancel, client disconnect, and `ModelManagerBackend` vision hook delegation (`#175`).

const std = @import("std");
const image_gen = @import("image_gen");
const vision = @import("vision");
const common = @import("common.zig");
const hub_mod = @import("hub.zig");
const llm_backend = @import("llm_backend.zig");
const daemon_config = @import("daemon_config.zig");
const model_manager = @import("model_manager.zig");
const cancel_registry = @import("cancel_registry.zig");
const image_http = @import("image_http.zig");
const lora_catalog = @import("lora_catalog.zig");
const vision_http = @import("vision_http.zig");

const Allocator = std.mem.Allocator;

const MockImageState = struct {
    calls: std.atomic.Value(u32) = .init(0),
    wait_for_cancel: bool = false,
    fail_vram_busy: bool = false,
    started: std.atomic.Value(bool) = .init(false),
    saw_cancel: std.atomic.Value(bool) = .init(false),
    cancel_reg: ?*cancel_registry.CancelRegistry = null,
    expected_cancel_id: ?[]const u8 = null,
    matched_registered_id: std.atomic.Value(bool) = .init(false),
    last_ref_len: std.atomic.Value(usize) = .init(0),
    last_width: std.atomic.Value(u32) = .init(0),
    last_height: std.atomic.Value(u32) = .init(0),
    last_loras_len: std.atomic.Value(usize) = .init(0),
    supports_lora: bool = true,
    sizes: image_gen.schedule.ModelSizeSpec = image_gen.schedule.qwen21_sizes,

    fn asBackend(self: *MockImageState) image_gen.ImageGenBackend {
        return .{
            .ctx = self,
            .model_name = "qwen-image-2.1-turbo",
            .meta = .{
                .supports_rgba = true,
                .supports_denoise = true,
                .supports_lora = self.supports_lora,
                .default_steps = 8,
                .sizes = self.sizes,
            },
            .generateFn = generateImpl,
        };
    }

    fn generateImpl(
        ptr: *anyopaque,
        gpa: Allocator,
        io: std.Io,
        req: image_gen.pipeline.GenerateRequest,
    ) image_gen.pipeline.Error!image_gen.pipeline.GenerateResult {
        const self: *MockImageState = @ptrCast(@alignCast(ptr));
        _ = self.calls.fetchAdd(1, .monotonic);
        self.last_width.store(req.width, .release);
        self.last_height.store(req.height, .release);
        self.last_loras_len.store(req.loras.len, .release);
        if (self.fail_vram_busy) return error.VramLimitExceeded;
        if (req.ref_images.len > 0) {
            self.last_ref_len.store(req.ref_images[0].len, .release);
        }
        if (self.cancel_reg) |reg| {
            if (self.expected_cancel_id) |eid| {
                // Verify the exact X-Request-Id is registered in CancelRegistry right now.
                if (reg.isActive(io, eid)) {
                    self.matched_registered_id.store(true, .release);
                }
            }
        }
        self.started.store(true, .release);

        if (req.observer) |obs| obs.emitStage(.denoise);
        if (self.wait_for_cancel) {
            for (0..300) |_| {
                if (req.cancel_flag) |cf| {
                    if (cf.load(.acquire)) {
                        self.saw_cancel.store(true, .release);
                        return error.Cancelled;
                    }
                }
                io.sleep(.fromMilliseconds(10), .awake) catch break;
            }
            return error.Cancelled;
        }

        const png_bytes = try gpa.dupe(u8, "\x89PNG\r\n\x1a\nMOCK");
        return .{
            .png_bytes = png_bytes,
            .seed = req.seed orelse 42,
            .te_ms = 1.0,
            .dit_ms = 2.0,
            .vae_ms = 1.0,
            .width = req.width,
            .height = req.height,
        };
    }
};

fn buildSizedEditBody(gpa: Allocator, target_len: usize, stream: bool) ![]u8 {
    // Prefix + suffix wrap a valid base64 PNG header + padding whose total HTTP body fills target_len exactly.
    // 24-byte PNG IHDR header (1024x1024) encodes to exactly 32 base64 chars so #181 pre-lock header validation passes.
    const png_hdr_24 = [_]u8{
        0x89, 'P',  'N',  'G',  0x0D, 0x0A, 0x1A, 0x0A,
        0x00, 0x00, 0x00, 0x0D, 'I',  'H',  'D',  'R',
        0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x00,
    };
    var png_hdr_b64: [32]u8 = undefined;
    _ = std.base64.standard.Encoder.encode(&png_hdr_b64, &png_hdr_24);

    const stream_str = if (stream) "true" else "false";
    const prefix = try gpa.print("{{\"prompt\":\"retouch\",\"stream\":{s},\"image\":\"", .{stream_str});
    defer gpa.free(prefix);
    const suffix = "\"}";
    const overhead = prefix.len + suffix.len;
    const pad_len = if (target_len > overhead) target_len - overhead else 32;
    // Base64 string of length multiple of 4 (`'A'` decodes cleanly to zeros); adjust extra JSON spaces for exact target_len.
    const b64_len = (pad_len / 4) * 4;
    const rem_spaces = pad_len - b64_len;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, prefix);
    if (b64_len >= png_hdr_b64.len) {
        try out.appendSlice(gpa, &png_hdr_b64);
        try out.appendNTimes(gpa, 'A', b64_len - png_hdr_b64.len);
    } else {
        try out.appendNTimes(gpa, 'A', b64_len);
    }
    try out.appendSlice(gpa, "\"");
    try out.appendNTimes(gpa, ' ', rem_spaces);
    try out.append(gpa, '}');
    return out.toOwnedSlice(gpa);
}

fn runOneShotImageServer(
    gpa: Allocator,
    io: std.Io,
    listener: *std.Io.net.Server,
    img_ctx: image_http.ImageContext,
    cancel_reg: *cancel_registry.CancelRegistry,
    done_flag: *std.atomic.Value(bool),
) void {
    defer done_flag.store(true, .release);
    const stream = listener.accept(io) catch return;
    defer stream.close(io);

    // Exact 16 KiB read_buf matching `src/serve/http.zig:233`!
    var read_buf: [16384]u8 = undefined;
    var write_buf: [16384]u8 = undefined;
    var sr = stream.reader(io, &read_buf);
    var sw = stream.writer(io, &write_buf);
    var http_srv = std.http.Server.init(&sr.interface, &sw.interface);

    var req = http_srv.receiveHead() catch return;
    req.head.keep_alive = false;
    const method = req.head.method;
    var target_buf: [256]u8 = undefined;
    const raw_target = req.head.target;
    const n = @min(raw_target.len, target_buf.len);
    @memcpy(target_buf[0..n], raw_target[0..n]);
    const path = target_buf[0..n];

    image_http.dispatch(gpa, io, img_ctx, &req, method, path, stream.socket.handle, 1, cancel_reg, null) catch return;
}

fn sendRawHttpAndRead(
    gpa: Allocator,
    io: std.Io,
    addr: std.Io.net.IpAddress,
    path: []const u8,
    req_id_hdr: ?[]const u8,
    body: []const u8,
) ![]u8 {
    const conn = try addr.connect(io, .{ .mode = .stream });
    defer conn.close(io);
    var wbuf: [16384]u8 = undefined;
    var sw = conn.writer(io, &wbuf);
    try sw.interface.print(
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n",
        .{ path, body.len },
    );
    if (req_id_hdr) |rid| {
        try sw.interface.print("X-Request-Id: {s}\r\n", .{rid});
    }
    try sw.interface.writeAll("\r\n");
    try sw.interface.writeAll(body);
    try sw.interface.flush();

    var rbuf: [16384]u8 = undefined;
    var sr = conn.reader(io, &rbuf);
    return try sr.interface.allocRemaining(gpa, .limited(4 << 20));
}

test "POST /v1/images/edits succeeds across 16 KiB boundary and 1 MiB bodies with/without X-Request-Id and stream (#175)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const sizes = [_]usize{ 16383, 16384, 16385, 1 << 20 };
    const cases = [_]struct { req_id: ?[]const u8, stream: bool }{
        .{ .req_id = "edit-req-175", .stream = false },
        .{ .req_id = null, .stream = false },
        .{ .req_id = "edit-stream-175", .stream = true },
    };

    for (sizes) |body_size| {
        for (cases) |c| {
            const body = try buildSizedEditBody(gpa, body_size, c.stream);
            defer gpa.free(body);
            try std.testing.expectEqual(body_size, body.len);

            var cancel_reg: cancel_registry.CancelRegistry = .{};
            var mock: MockImageState = .{
                .cancel_reg = &cancel_reg,
                .expected_cancel_id = c.req_id,
            };
            const img_ctx: image_http.ImageContext = .{ .backend = mock.asBackend() };

            const bind_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
            var listener = try bind_addr.listen(io, .{ .reuse_address = true });
            defer listener.deinit(io);
            const listen_addr = listener.socket.address;

            var done = std.atomic.Value(bool).init(false);
            const srv_thread = try std.Thread.spawn(.{}, runOneShotImageServer, .{
                gpa,
                io,
                &listener,
                img_ctx,
                &cancel_reg,
                &done,
            });
            defer srv_thread.join();

            const resp = try sendRawHttpAndRead(gpa, io, listen_addr, "/v1/images/edits", c.req_id, body);
            defer gpa.free(resp);

            try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
            try std.testing.expectEqual(@as(u32, 1), mock.calls.load(.acquire));
            if (c.req_id != null) {
                try std.testing.expect(mock.matched_registered_id.load(.acquire));
            }
            if (c.stream) {
                try std.testing.expect(std.mem.find(u8, resp, "\"type\":\"done\"") != null);
            } else {
                try std.testing.expect(std.mem.find(u8, resp, "\"b64_json\"") != null);
            }
        }
    }
}

test "POST /v1/cancel stops an in-flight 1 MiB /v1/images/edits via X-Request-Id (#175)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const body = try buildSizedEditBody(gpa, 1 << 20, false);
    defer gpa.free(body);

    var cancel_reg: cancel_registry.CancelRegistry = .{};
    var mock: MockImageState = .{
        .wait_for_cancel = true,
        .cancel_reg = &cancel_reg,
        .expected_cancel_id = "cancel-1mib-edit",
    };
    const img_ctx: image_http.ImageContext = .{ .backend = mock.asBackend() };

    const bind_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var listener = try bind_addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    const listen_addr = listener.socket.address;

    var done = std.atomic.Value(bool).init(false);
    const srv_thread = try std.Thread.spawn(.{}, runOneShotImageServer, .{
        gpa,
        io,
        &listener,
        img_ctx,
        &cancel_reg,
        &done,
    });
    defer srv_thread.join();

    // Send the 1 MiB request from a client thread so we can cancel it while in-flight.
    const ClientCtx = struct {
        gpa: Allocator,
        io: std.Io,
        addr: std.Io.net.IpAddress,
        body: []const u8,
        resp: ?[]u8 = null,
        fn run(self: *@This()) void {
            self.resp = sendRawHttpAndRead(self.gpa, self.io, self.addr, "/v1/images/edits", "cancel-1mib-edit", self.body) catch null;
        }
    };
    var cctx: ClientCtx = .{ .gpa = gpa, .io = io, .addr = listen_addr, .body = body };
    const cli_thread = try std.Thread.spawn(.{}, ClientCtx.run, .{&cctx});
    defer {
        cli_thread.join();
        if (cctx.resp) |r| gpa.free(r);
    }

    // Wait for mock backend to enter generateBatch, then trigger CancelRegistry.
    for (0..300) |_| {
        if (mock.started.load(.acquire)) break;
        io.sleep(.fromMilliseconds(10), .awake) catch break;
    }
    try std.testing.expect(mock.started.load(.acquire));
    try std.testing.expect(mock.matched_registered_id.load(.acquire));
    try std.testing.expect(cancel_reg.cancelById(io, "cancel-1mib-edit"));

    for (0..300) |_| {
        if (done.load(.acquire)) break;
        io.sleep(.fromMilliseconds(10), .awake) catch break;
    }
    try std.testing.expect(done.load(.acquire));
    try std.testing.expect(mock.saw_cancel.load(.acquire));
}

test "client disconnect during non-streaming /v1/images/edits cancels work and frees thread (#175)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const body = try buildSizedEditBody(gpa, 32768, false);
    defer gpa.free(body);

    var cancel_reg: cancel_registry.CancelRegistry = .{};
    var mock: MockImageState = .{ .wait_for_cancel = true };
    const img_ctx: image_http.ImageContext = .{ .backend = mock.asBackend() };

    const bind_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var listener = try bind_addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    const listen_addr = listener.socket.address;

    var done = std.atomic.Value(bool).init(false);
    const srv_thread = try std.Thread.spawn(.{}, runOneShotImageServer, .{
        gpa,
        io,
        &listener,
        img_ctx,
        &cancel_reg,
        &done,
    });
    defer srv_thread.join();

    // Open connection, send full edit request, wait until handler enters DiT, then abruptly close socket!
    {
        const conn = try listen_addr.connect(io, .{ .mode = .stream });
        defer conn.close(io);
        var wbuf: [16384]u8 = undefined;
        var sw = conn.writer(io, &wbuf);
        try sw.interface.print(
            "POST /v1/images/edits HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
            .{body.len},
        );
        try sw.interface.writeAll(body);
        try sw.interface.flush();

        for (0..300) |_| {
            if (mock.started.load(.acquire)) break;
            io.sleep(.fromMilliseconds(10), .awake) catch break;
        }
        try std.testing.expect(mock.started.load(.acquire));
    }

    // Peer closed -> PeerDisconnectWatcher must flip cancel_flag and exit the handler thread quickly.
    for (0..300) |_| {
        if (done.load(.acquire)) break;
        io.sleep(.fromMilliseconds(10), .awake) catch break;
    }
    try std.testing.expect(done.load(.acquire));
    try std.testing.expect(mock.saw_cancel.load(.acquire));
}

const MiniLlmMock = struct {
    name: []const u8,
    with_score_hook: bool,
    with_vision: bool,
    fail_score: bool = false,

    fn asLlmBackend(self: *MiniLlmMock) llm_backend.LlmBackend {
        return .{
            .ptr = self,
            .vtable = if (self.with_score_hook) &vtable_with_score else &vtable_no_score,
        };
    }

    const vtable_with_score: llm_backend.LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
        .chatFormat = chatFormatImpl,
        .encodeText = encodeTextImpl,
        .prefillDelta = prefillDeltaImpl,
        .prefillMultimodal = prefillMultimodalImpl,
        .scoreVision = scoreVisionImpl,
        .scoreVisionBatch = scoreVisionBatchImpl,
    };

    const vtable_no_score: llm_backend.LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
        .chatFormat = chatFormatImpl,
        .encodeText = encodeTextImpl,
        .prefillDelta = prefillDeltaImpl,
        .prefillMultimodal = prefillMultimodalImpl,
    };

    fn cast(ptr: *anyopaque) *MiniLlmMock {
        return @ptrCast(@alignCast(ptr));
    }

    fn modelInfoImpl(ptr: *anyopaque) llm_backend.ModelInfo {
        return .{ .model_name = cast(ptr).name, .max_ctx = 4096 };
    }

    fn capabilitiesImpl(ptr: *anyopaque) llm_backend.Capabilities {
        const self = cast(ptr);
        return .{
            .vision = self.with_vision,
            .vqa_score = self.with_vision,
            .vqa_score_batch = self.with_vision,
        };
    }

    fn telemetryImpl(_: *anyopaque) hub_mod.TelemetrySnapshot {
        return .{ .max_ctx = 4096, .prefill_rows = 64, .vram_used_mib = 0, .vram_total_mib = 24000 };
    }

    fn chatFormatImpl(_: *anyopaque, ra: Allocator, _: llm_backend.ChatFormatRequest) llm_backend.EncodeError![]u32 {
        return try ra.dupe(u32, &.{1});
    }

    fn encodeTextImpl(_: *anyopaque, ra: Allocator, _: []const u8, _: bool) llm_backend.EncodeError![]u32 {
        return try ra.dupe(u32, &.{1});
    }

    fn prefillDeltaImpl(_: *anyopaque, _: llm_backend.GenerateRequest, _: ?llm_backend.StreamSink) common.Error!common.GenerateStats {
        return .{};
    }

    fn prefillMultimodalImpl(_: *anyopaque, _: llm_backend.GenerateRequest, _: ?llm_backend.StreamSink) common.Error!common.GenerateStats {
        return .{};
    }

    fn scoreVisionImpl(
        ptr: *anyopaque,
        _: Allocator,
        _: *const vision.RgbImage,
        clauses: []const []const u8,
        out_scores: []llm_backend.VisionClauseScore,
    ) common.Error!void {
        if (cast(ptr).fail_score) return error.CallbackFailed;
        for (0..clauses.len) |i| out_scores[i] = .{ .p_yes = 0.9, .logit_yes = 2.0, .logit_no = -0.2 };
    }

    fn scoreVisionBatchImpl(
        ptr: *anyopaque,
        _: Allocator,
        images: []const vision.RgbImage,
        clauses: []const []const u8,
        out_scores: []llm_backend.VisionClauseScore,
    ) common.Error!void {
        if (cast(ptr).fail_score) return error.CallbackFailed;
        for (0..images.len * clauses.len) |i| out_scores[i] = .{ .p_yes = 0.9, .logit_yes = 2.0, .logit_no = -0.2 };
    }
};

test "ModelManagerBackend delegates hasScoreVisionHook/Batch across hot-swaps and vision_http returns 500 on fault (#175)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var loaded = daemon_config.LoadedDaemonConfig{
        .daemon = .{ .vram_ceiling = 22000 },
        .models = &.{},
        .daemon_path = "test-daemon.zon",
        .models_dir = "test-models.d",
        .arena = std.heap.ArenaAllocator.init(gpa),
    };
    defer loaded.deinit();
    const mgr = try model_manager.ModelManagerBackend.init(gpa, io, &loaded, .{}, .{
        .persistent_cuda = false,
        .enable_cuda = false,
    });
    defer mgr.deinit();
    const llm = mgr.asLlmBackend();

    // Unloaded: all optional hooks and vqa_score capabilities must be false.
    try std.testing.expect(!llm.hasScoreVisionHook());
    try std.testing.expect(!llm.hasScoreVisionBatchHook());
    try std.testing.expect(!llm.hasVision());
    try std.testing.expect(!llm.capabilities().vqa_score);
    try std.testing.expect(!llm.capabilities().vqa_score_batch);

    // Loaded with scoreVision hook (NemoChonk-like): hooks and vqa_score are true.
    var mock_with: MiniLlmMock = .{ .name = "nemochonk-mock", .with_score_hook = true, .with_vision = true };
    mgr.setCustomActiveForTest(mock_with.asLlmBackend());
    try std.testing.expect(llm.hasScoreVisionHook());
    try std.testing.expect(llm.hasScoreVisionBatchHook());
    try std.testing.expect(llm.capabilities().vqa_score);
    try std.testing.expect(llm.capabilities().vqa_score_batch);

    // Hot-swap to backend WITHOUT scoreVision hook (and no qwen4Tokenizer): hook is false, vqa_score is false!
    var mock_without: MiniLlmMock = .{ .name = "qwen4-mock", .with_score_hook = false, .with_vision = true };
    mgr.setCustomActiveForTest(mock_without.asLlmBackend());
    try std.testing.expect(!llm.hasScoreVisionHook());
    try std.testing.expect(!llm.hasScoreVisionBatchHook());
    try std.testing.expect(!llm.capabilities().vqa_score);
    try std.testing.expect(!llm.capabilities().vqa_score_batch);

    // Hot-swap back to scoreVision backend with server fault -> POST /v1/vision/score must answer 500 (not 400)!
    mock_with.fail_score = true;
    mgr.setCustomActiveForTest(mock_with.asLlmBackend());
    const ppm_b64 = "UDYKMSAxCjI1NQogICAg"; // valid 1x1 P6 PPM ("P6\n1 1\n255\n   ")
    const req_body = try gpa.print("{{\"image\":\"{s}\",\"clauses\":[\"is blue?\"]}}", .{ppm_b64});
    defer gpa.free(req_body);
    const raw_http = try gpa.print(
        "POST /v1/vision/score HTTP/1.1\r\nHost: 127.0.0.1:13703\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ req_body.len, req_body },
    );
    defer gpa.free(raw_http);
    var in_r = std.Io.Reader.fixed(raw_http);
    var out_w: std.Io.Writer.Allocating = .init(gpa);
    defer out_w.deinit();
    var srv = std.http.Server.init(&in_r, &out_w.writer);
    var req = try srv.receiveHead();
    try vision_http.handleScoreBackend(gpa, io, llm, &req, 1, null);
    try out_w.writer.flush();
    const resp = out_w.written();
    try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 500 "));
}

fn dispatchImageJsonInMemory(
    gpa: Allocator,
    io: std.Io,
    img_ctx: image_http.ImageContext,
    path: []const u8,
    body: []const u8,
) ![]u8 {
    const raw = try gpa.print(
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:13703\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ path, body.len, body },
    );
    defer gpa.free(raw);
    var in_r = std.Io.Reader.fixed(raw);
    var out_w: std.Io.Writer.Allocating = .init(gpa);
    errdefer out_w.deinit();
    var srv = std.http.Server.init(&in_r, &out_w.writer);
    var req = try srv.receiveHead();
    try image_http.dispatch(gpa, io, img_ctx, &req, .POST, path, -1, 1, null, null);
    try out_w.writer.flush();
    return try out_w.toOwnedSlice();
}

test "image HTTP resolves aspect/tier, enforces per-model limits with error codes, and returns 503 retry_after_ms (#177)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var mock: MockImageState = .{ .sizes = image_gen.schedule.qwen21_sizes };
    const ctx: image_http.ImageContext = .{ .backend = mock.asBackend() };

    // 1. Official 16:9 full preset -> 2752x1536 succeeds on Qwen-Image-2.1.
    {
        const resp = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"bakery\",\"aspect\":\"16:9\",\"tier\":\"full\"}");
        defer gpa.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqual(@as(u32, 2752), mock.last_width.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1536), mock.last_height.load(.acquire));
    }
    // 2. Draft 16:9 preset -> 1376x768.
    {
        const resp = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"bakery\",\"aspect\":\"16:9\",\"tier\":\"draft\"}");
        defer gpa.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqual(@as(u32, 1376), mock.last_width.load(.acquire));
        try std.testing.expectEqual(@as(u32, 768), mock.last_height.load(.acquire));
    }
    // 3. Actionable error codes: size_too_large, size_not_multiple, ratio_too_long, invalid_size_params, invalid_sigmas.
    {
        const r1 = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"bakery\",\"width\":2752,\"height\":2048}");
        defer gpa.free(r1);
        try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 400 "));
        try std.testing.expect(std.mem.find(u8, r1, "\"code\":\"size_too_large\"") != null);
        try std.testing.expect(std.mem.find(u8, r1, "2752") != null);

        const r2 = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"bakery\",\"width\":1000,\"height\":1024}");
        defer gpa.free(r2);
        try std.testing.expect(std.mem.find(u8, r2, "\"code\":\"size_not_multiple\"") != null);

        const r3 = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"bakery\",\"width\":2048,\"height\":256}");
        defer gpa.free(r3);
        try std.testing.expect(std.mem.find(u8, r3, "\"code\":\"ratio_too_long\"") != null);

        const r4 = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"bakery\",\"aspect\":\"16:9\",\"width\":1024}");
        defer gpa.free(r4);
        try std.testing.expect(std.mem.find(u8, r4, "\"code\":\"invalid_size_params\"") != null);

        const r5 = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"bakery\",\"sigmas\":[0.5,0.8,0.0]}");
        defer gpa.free(r5);
        try std.testing.expect(std.mem.find(u8, r5, "\"code\":\"invalid_sigmas\"") != null);
    }
    // 4. Busy VRAM -> HTTP 503 with retry_after_ms + Retry-After header.
    {
        mock.fail_vram_busy = true;
        const r503 = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"bakery\"}");
        defer gpa.free(r503);
        try std.testing.expect(std.mem.startsWith(u8, r503, "HTTP/1.1 503 "));
        try std.testing.expect(std.mem.find(u8, r503, "\"retry_after_ms\":2000") != null);
    }
}

fn dispatchGetImageInMemory(
    gpa: Allocator,
    io: std.Io,
    img_ctx: image_http.ImageContext,
    path: []const u8,
    query: []const u8,
    cat: *lora_catalog.LoraCatalog,
) ![]u8 {
    const raw = if (query.len > 0)
        try gpa.print("GET {s}?{s} HTTP/1.1\r\nHost: 127.0.0.1:13703\r\n\r\n", .{ path, query })
    else
        try gpa.print("GET {s} HTTP/1.1\r\nHost: 127.0.0.1:13703\r\n\r\n", .{path});
    defer gpa.free(raw);
    var in_r = std.Io.Reader.fixed(raw);
    var out_w: std.Io.Writer.Allocating = .init(gpa);
    errdefer out_w.deinit();
    var srv = std.http.Server.init(&in_r, &out_w.writer);
    var req = try srv.receiveHead();
    try image_http.dispatchWithOptions(gpa, io, img_ctx, &req, .GET, path, query, -1, 1, null, null, null, cat);
    try out_w.writer.flush();
    return try out_w.toOwnedSlice();
}

test "image LoRAs early pre-GPU validation refuses all 4 error codes with 0 backend calls and supports multi-LoRA (#176)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try gpa.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir_path);

    // Create two valid Qwen-Image-2.1 LoRAs + one wrong-model LoRA (60 layers of 1536).
    const a_bytes: u64 = 16 * 4096 * 2;
    const b_bytes: u64 = 4096 * 16 * 2;
    for ([_][]const u8{ "good_a.safetensors", "good_b.safetensors" }) |fname| {
        const p = try std.Io.Dir.path.join(gpa, &.{ dir_path, fname });
        defer gpa.free(p);
        const hdr = try gpa.print(
            "{{\"__metadata__\":{{\"modelspec.title\":\"{s}\",\"modelspec.thumbnail\":\"data:image/png;base64,iVBORw0KGgo=\"}}," ++
                "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[16,4096],\"data_offsets\":[0,{d}]}}," ++
                "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[4096,16],\"data_offsets\":[{d},{d}]}}}}",
            .{ fname, a_bytes, a_bytes, a_bytes + b_bytes },
        );
        defer gpa.free(hdr);
        const f = try std.Io.Dir.cwd().createFile(io, p, .{});
        defer f.close(io);
        var lbuf: [8]u8 = undefined;
        std.mem.writeInt(u64, &lbuf, @intCast(hdr.len), .little);
        try f.writePositionalAll(io, &lbuf, 0);
        try f.writePositionalAll(io, hdr, 8);
        const zero = [_]u8{0};
        try f.writePositionalAll(io, &zero, 8 + hdr.len + a_bytes + b_bytes - 1);
    }
    {
        const p = try std.Io.Dir.path.join(gpa, &.{ dir_path, "wrong_moss.safetensors" });
        defer gpa.free(p);
        const wa: u64 = 8 * 1536 * 2;
        const wb: u64 = 1536 * 8 * 2;
        const hdr = try gpa.print(
            "{{\"transformer_blocks.59.attn.to_q.lora_down.weight\":{{\"dtype\":\"BF16\",\"shape\":[8,1536],\"data_offsets\":[0,{d}]}}," ++
                "\"transformer_blocks.59.attn.to_q.lora_up.weight\":{{\"dtype\":\"BF16\",\"shape\":[1536,8],\"data_offsets\":[{d},{d}]}}}}",
            .{ wa, wa, wa + wb },
        );
        defer gpa.free(hdr);
        const f = try std.Io.Dir.cwd().createFile(io, p, .{});
        defer f.close(io);
        var lbuf: [8]u8 = undefined;
        std.mem.writeInt(u64, &lbuf, @intCast(hdr.len), .little);
        try f.writePositionalAll(io, &lbuf, 0);
        try f.writePositionalAll(io, hdr, 8);
        const zero = [_]u8{0};
        try f.writePositionalAll(io, &zero, 8 + hdr.len + wa + wb - 1);
    }

    var mock: MockImageState = .{ .supports_lora = true };
    const ctx: image_http.ImageContext = .{ .backend = mock.asBackend(), .loras_dir = dir_path };
    var cat: lora_catalog.LoraCatalog = .{};
    defer cat.deinit(gpa);

    // 1. All 4 early-refusal error codes MUST return without calling backend (0 VRAM leases!).
    {
        const r_nf = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"hi\",\"loras\":[{\"id\":\"does_not_exist\",\"strength\":0.8}]}");
        defer gpa.free(r_nf);
        try std.testing.expect(std.mem.startsWith(u8, r_nf, "HTTP/1.1 404 "));
        try std.testing.expect(std.mem.find(u8, r_nf, "\"code\":\"lora_not_found\"") != null);
        try std.testing.expect(std.mem.find(u8, r_nf, "does_not_exist") != null);

        const r_wm = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"hi\",\"loras\":[{\"id\":\"wrong_moss\",\"strength\":1.0}]}");
        defer gpa.free(r_wm);
        try std.testing.expect(std.mem.startsWith(u8, r_wm, "HTTP/1.1 400 "));
        try std.testing.expect(std.mem.find(u8, r_wm, "\"code\":\"lora_wrong_model\"") != null);
        try std.testing.expect(std.mem.find(u8, r_wm, "60 layers of 1536") != null);

        const r_tm = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"hi\",\"loras\":[{\"id\":\"good_a\"},{\"id\":\"good_a\"},{\"id\":\"good_a\"},{\"id\":\"good_a\"},{\"id\":\"good_a\"}]}");
        defer gpa.free(r_tm);
        try std.testing.expect(std.mem.startsWith(u8, r_tm, "HTTP/1.1 400 "));
        try std.testing.expect(std.mem.find(u8, r_tm, "\"code\":\"too_many_loras\"") != null);

        const r_both = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"hi\",\"lora\":\"good_a\",\"loras\":[{\"id\":\"good_b\"}]}");
        defer gpa.free(r_both);
        try std.testing.expect(std.mem.startsWith(u8, r_both, "HTTP/1.1 400 "));
        try std.testing.expect(std.mem.find(u8, r_both, "\"code\":\"invalid_lora_params\"") != null);

        var mock_nolora: MockImageState = .{ .supports_lora = false };
        const ctx_nolora: image_http.ImageContext = .{ .backend = mock_nolora.asBackend(), .loras_dir = dir_path };
        const r_unsup = try dispatchImageJsonInMemory(gpa, io, ctx_nolora, "/v1/images/generations", "{\"prompt\":\"hi\",\"loras\":[{\"id\":\"good_a\"}]}");
        defer gpa.free(r_unsup);
        try std.testing.expect(std.mem.startsWith(u8, r_unsup, "HTTP/1.1 400 "));
        try std.testing.expect(std.mem.find(u8, r_unsup, "\"code\":\"lora_unsupported\"") != null);
        try std.testing.expectEqual(@as(u32, 0), mock_nolora.calls.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), mock.calls.load(.acquire));
    }

    // 2. Multi-LoRA succeeds, passes 2 specs, and echoes applied `"loras"` in the JSON response.
    {
        const r_ok = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"hi\",\"loras\":[{\"id\":\"good_a\",\"strength\":0.6},{\"id\":\"good_b\",\"strength\":0.4}]}");
        defer gpa.free(r_ok);
        try std.testing.expect(std.mem.startsWith(u8, r_ok, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectEqual(@as(u32, 1), mock.calls.load(.acquire));
        try std.testing.expectEqual(@as(usize, 2), mock.last_loras_len.load(.acquire));
        try std.testing.expect(std.mem.find(u8, r_ok, "\"loras\":[{\"id\":\"good_a\",\"strength\":0.60},{\"id\":\"good_b\",\"strength\":0.40}]") != null);
    }

    // 3. GET /v1/images/loras[?model=...] and GET /v1/images/loras/good_a/thumbnail work end-to-end.
    {
        const r_list = try dispatchGetImageInMemory(gpa, io, ctx, "/v1/images/loras", "model=qwen-image-2.1-turbo", &cat);
        defer gpa.free(r_list);
        try std.testing.expect(std.mem.startsWith(u8, r_list, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.find(u8, r_list, "\"id\":\"good_a\"") != null);
        try std.testing.expect(std.mem.find(u8, r_list, "\"id\":\"wrong_moss\"") == null);

        const r_th = try dispatchGetImageInMemory(gpa, io, ctx, "/v1/images/loras/good_a/thumbnail", "", &cat);
        defer gpa.free(r_th);
        try std.testing.expect(std.mem.startsWith(u8, r_th, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.find(u8, r_th, "content-type: image/png") != null);
        try std.testing.expect(std.mem.find(u8, r_th, "\x89PNG\r\n\x1a\n") != null);
    }
}

test "image SSE flushes step 1 over real TCP before step 2 starts and streams queued stage + disconnect (#180)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const SlowStepBackend = struct {
        step1_done: std.atomic.Value(bool) = .init(false),
        step2_started: std.atomic.Value(bool) = .init(false),
        calls: std.atomic.Value(u32) = .init(0),

        fn asBackend(self: *@This()) image_gen.ImageGenBackend {
            return .{
                .ctx = self,
                .model_name = "qwen-image-2.1-turbo",
                .meta = .{ .family = "Qwen-Image-2.1", .default_steps = 2, .sizes = image_gen.schedule.qwen21_sizes },
                .generateFn = gen,
            };
        }

        fn gen(
            ptr: *anyopaque,
            a: Allocator,
            cio: std.Io,
            req: image_gen.pipeline.GenerateRequest,
        ) image_gen.pipeline.Error!image_gen.pipeline.GenerateResult {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            _ = self.calls.fetchAdd(1, .monotonic);
            if (req.observer) |obs| {
                obs.emitStage(.denoise);
                obs.emitStep(.{ .image = 0, .images = 1, .step = 1, .steps = 2, .sigma_next = 0.5, .h_lat = 0, .w_lat = 0, .x = &.{}, .v = &.{} });
                self.step1_done.store(true, .release);
                // Sleep 250 ms before step 2 so client MUST receive step 1 live over TCP before step 2 runs.
                cio.sleep(.fromMilliseconds(250), .awake) catch {};
                self.step2_started.store(true, .release);
                obs.emitStep(.{ .image = 0, .images = 1, .step = 2, .steps = 2, .sigma_next = 0.0, .h_lat = 0, .w_lat = 0, .x = &.{}, .v = &.{} });
                obs.emitStage(.decode);
            }
            return .{
                .png_bytes = try a.dupe(u8, "\x89PNG\r\n\x1a\nLIVE"),
                .width = req.width,
                .height = req.height,
                .seed = 42,
                .te_ms = 1.0,
                .dit_ms = 250.0,
                .vae_ms = 1.0,
            };
        }
    };

    // 1. Live step-1 arrival BEFORE step-2 starts over a real 16 KiB-buffered TCP HTTP server!
    {
        var slow: SlowStepBackend = .{};
        const img_ctx: image_http.ImageContext = .{ .backend = slow.asBackend() };
        const bind_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
        var listener = try bind_addr.listen(io, .{ .reuse_address = true });
        defer listener.deinit(io);
        const listen_addr = listener.socket.address;

        var done = std.atomic.Value(bool).init(false);
        var cancel_reg: cancel_registry.CancelRegistry = .{};
        const srv_thread = try std.Thread.spawn(.{}, runOneShotImageServer, .{
            gpa,
            io,
            &listener,
            img_ctx,
            &cancel_reg,
            &done,
        });
        defer srv_thread.join();

        const conn = try listen_addr.connect(io, .{ .mode = .stream });
        defer conn.close(io);
        const body = "{\"prompt\":\"live test\",\"stream\":true}";
        var wbuf: [1024]u8 = undefined;
        var sw = conn.writer(io, &wbuf);
        try sw.interface.print(
            "POST /v1/images/generations HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ body.len, body },
        );
        try sw.interface.flush();

        // Read incrementally from the socket until we see `"step":1`!
        var acc: std.ArrayList(u8) = .empty;
        defer acc.deinit(gpa);
        var saw_step1_before_step2 = false;
        var chunk: [1024]u8 = undefined;
        while (true) {
            const rc = std.os.linux.read(conn.socket.handle, &chunk, chunk.len);
            const signed: isize = @bitCast(rc);
            if (signed <= 0) break;
            try acc.appendSlice(gpa, chunk[0..@intCast(signed)]);
            if (!saw_step1_before_step2 and std.mem.find(u8, acc.items, "\"step\":1") != null) {
                saw_step1_before_step2 = !slow.step2_started.load(.acquire);
            }
        }
        try std.testing.expect(saw_step1_before_step2);
        try std.testing.expect(std.mem.find(u8, acc.items, "\"step\":2") != null);
        try std.testing.expect(std.mem.find(u8, acc.items, "\"type\":\"done\"") != null);
    }

    // 2. Queued SSE stream emits `stage: "queued"` immediately before draw_mu unlocks,
    //    and client disconnect while queued frees the thread immediately with 0 backend calls!
    {
        var slow: SlowStepBackend = .{};
        const img_ctx: image_http.ImageContext = .{ .backend = slow.asBackend() };
        var draw_mu: std.Io.Mutex = .init;
        draw_mu.lockUncancelable(io);
        defer draw_mu.unlock(io);

        const bind_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
        var listener = try bind_addr.listen(io, .{ .reuse_address = true });
        defer listener.deinit(io);
        const listen_addr = listener.socket.address;

        var done = std.atomic.Value(bool).init(false);
        const SrvCtx = struct {
            gpa: Allocator,
            io: std.Io,
            listener: *std.Io.net.Server,
            ctx: image_http.ImageContext,
            mu: *std.Io.Mutex,
            done: *std.atomic.Value(bool),
            fn run(s: *@This()) void {
                defer s.done.store(true, .release);
                const stream = s.listener.accept(s.io) catch return;
                defer stream.close(s.io);
                var rb: [16384]u8 = undefined;
                var wb: [16384]u8 = undefined;
                var sr = stream.reader(s.io, &rb);
                var sw2 = stream.writer(s.io, &wb);
                var hsrv = std.http.Server.init(&sr.interface, &sw2.interface);
                var req = hsrv.receiveHead() catch return;
                req.head.keep_alive = false;
                image_http.dispatchWithOptions(s.gpa, s.io, s.ctx, &req, .POST, "/v1/images/generations", "", stream.socket.handle, 1, null, null, s.mu, null) catch return;
            }
        };
        var sctx: SrvCtx = .{ .gpa = gpa, .io = io, .listener = &listener, .ctx = img_ctx, .mu = &draw_mu, .done = &done };
        const srv_thread = try std.Thread.spawn(.{}, SrvCtx.run, .{&sctx});
        defer srv_thread.join();

        {
            const conn = try listen_addr.connect(io, .{ .mode = .stream });
            defer conn.close(io);
            const body = "{\"prompt\":\"queued test\",\"stream\":true}";
            var wbuf: [1024]u8 = undefined;
            var sw = conn.writer(io, &wbuf);
            try sw.interface.print(
                "POST /v1/images/generations HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ body.len, body },
            );
            try sw.interface.flush();

            var acc: std.ArrayList(u8) = .empty;
            defer acc.deinit(gpa);
            var chunk: [1024]u8 = undefined;
            while (std.mem.find(u8, acc.items, "\"stage\":\"queued\"") == null) {
                const rc = std.os.linux.read(conn.socket.handle, &chunk, chunk.len);
                const signed: isize = @bitCast(rc);
                if (signed <= 0) break;
                try acc.appendSlice(gpa, chunk[0..@intCast(signed)]);
            }
            try std.testing.expect(std.mem.find(u8, acc.items, "\"stage\":\"queued\"") != null);
        } // Close client socket while draw_mu is STILL locked!

        for (0..200) |_| {
            if (done.load(.acquire)) break;
            io.sleep(.fromMilliseconds(10), .awake) catch break;
        }
        try std.testing.expect(done.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), slow.calls.load(.acquire));
    }
}

test "oversized image returns 507 vram_too_small in <100ms before step 0, and capabilities exposes max_pixels_now (#178)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const PreflightMock = struct {
        steps_run: std.atomic.Value(u32) = .init(0),
        avail_bytes: u64 = 10_000 << 20,

        fn asBackend(self: *@This()) image_gen.ImageGenBackend {
            return .{
                .ctx = self,
                .model_name = "qwen-image-2.1-turbo",
                .meta = .{ .family = "Qwen-Image-2.1", .default_steps = 8, .sizes = image_gen.schedule.qwen21_sizes },
                .generateFn = gen,
                .maxPixelsNowFn = maxPix,
                .maxPixelsNowEditFn = maxPixEdit,
            };
        }

        fn maxPix(raw: *anyopaque) u64 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return if (self.avail_bytes >= 12_000 << 20) 4_227_072 else 1_048_576;
        }

        fn maxPixEdit(_: *anyopaque) u64 {
            return 786_432;
        }

        fn peak(_: *const anyopaque, w: u32, h: u32) u64 {
            return if (@as(u64, w) * h > 1_048_576) 13_500 << 20 else 9_000 << 20;
        }

        fn gen(
            raw: *anyopaque,
            a: Allocator,
            _: std.Io,
            req: image_gen.pipeline.GenerateRequest,
        ) image_gen.pipeline.Error!image_gen.pipeline.GenerateResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const need_bytes = peak(raw, req.width, req.height);
            try image_gen.vram_plan.checkPreflightWithFitSearch(
                image_gen.schedule.qwen21_sizes,
                req.width,
                req.height,
                self.avail_bytes,
                .{ .dit_bytes = need_bytes, .decode_bytes = 1800 << 20 },
                maxPix(raw),
                maxPixEdit(raw),
                raw,
                peak,
                req.vram_shortage,
            );
            _ = self.steps_run.fetchAdd(1, .monotonic);
            return .{
                .png_bytes = try a.dupe(u8, "\x89PNG\r\n\x1a\nOK"),
                .width = req.width,
                .height = req.height,
                .seed = 1,
                .te_ms = 1.0,
                .dit_ms = 1.0,
                .vae_ms = 1.0,
            };
        }
    };

    var mock: PreflightMock = .{};
    const ctx: image_http.ImageContext = .{ .backend = mock.asBackend() };

    // 1. Non-stream oversized request -> 507 vram_too_small in < 100 ms with 0 steps executed and `fits`!
    const t0 = std.Io.Timestamp.now(io, .awake);
    const r507 = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"big\",\"width\":2048,\"height\":2048}");
    defer gpa.free(r507);
    const elapsed_ms = @divTrunc(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds, std.time.ns_per_ms);
    try std.testing.expect(elapsed_ms < 100);
    try std.testing.expectEqual(@as(u32, 0), mock.steps_run.load(.acquire));
    try std.testing.expect(std.mem.startsWith(u8, r507, "HTTP/1.1 507 "));
    try std.testing.expect(std.mem.find(u8, r507, "\"code\":\"vram_too_small\"") != null);
    try std.testing.expect(std.mem.find(u8, r507, "\"need_mib\":13500") != null);
    try std.testing.expect(std.mem.find(u8, r507, "\"available_mib\":10000") != null);
    try std.testing.expect(std.mem.find(u8, r507, "\"max_pixels_now\":1048576") != null);
    try std.testing.expect(std.mem.find(u8, r507, "\"max_pixels_now_edit\":786432") != null);
    try std.testing.expect(std.mem.find(u8, r507, "\"fits\":{\"w\":1024,\"h\":1024}") != null);
    try std.testing.expect(std.mem.find(u8, r507, "The largest that fits with these proportions is 1024x1024: ask for that size or smaller.") != null);

    // 2. Streaming oversized request -> structured SSE error with identical `fits` and sentence (#189).
    const rsse = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"big\",\"width\":2048,\"height\":2048,\"stream\":true}");
    defer gpa.free(rsse);
    try std.testing.expect(std.mem.find(u8, rsse, "\"type\":\"error\",\"code\":\"vram_too_small\"") != null);
    try std.testing.expect(std.mem.find(u8, rsse, "\"max_pixels_now\":1048576") != null);
    try std.testing.expect(std.mem.find(u8, rsse, "\"max_pixels_now_edit\":786432") != null);
    try std.testing.expect(std.mem.find(u8, rsse, "\"fits\":{\"w\":1024,\"h\":1024}") != null);
    try std.testing.expect(std.mem.find(u8, rsse, "The largest that fits with these proportions is 1024x1024: ask for that size or smaller.") != null);
    try std.testing.expectEqual(@as(u32, 0), mock.steps_run.load(.acquire));

    // 2b. Re-asking the refused request at `fits` (`1024x1024`) succeeds with HTTP 200 (#189)!
    const r200 = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"big\",\"width\":1024,\"height\":1024}");
    defer gpa.free(r200);
    try std.testing.expect(std.mem.startsWith(u8, r200, "HTTP/1.1 200 "));
    try std.testing.expectEqual(@as(u32, 1), mock.steps_run.load(.acquire));

    // 3. capabilities.image.models[].sizes exposes BOTH max_pixels_now AND max_pixels_now_edit!
    const control_http = @import("control_http.zig");
    const caps_json = try control_http.formatCapabilitiesJson(
        gpa,
        "qwen4",
        32768,
        false,
        .{ .max_ctx = 32768, .prefill_rows = 256, .vram_used_mib = 12000, .vram_total_mib = 24576 },
        .{ .image_ctx = ctx },
    );
    defer gpa.free(caps_json);
    try std.testing.expect(std.mem.find(u8, caps_json, "\"max_pixels\":4300800,\"max_pixels_now\":1048576,\"max_pixels_now_edit\":786432") != null);
}

test "decode refused once then accepted finishes with 1 DiT run and streams multi-seed images live (#178, #179)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const RetryDecodeBackend = struct {
        dit_runs: std.atomic.Value(u32) = .init(0),
        decode_acquire_calls: std.atomic.Value(u32) = .init(0),
        fail_first_decode: std.atomic.Value(bool) = .init(true),
        img0_emitted: std.atomic.Value(bool) = .init(false),
        img1_started: std.atomic.Value(bool) = .init(false),

        fn acquireHook(raw: *anyopaque, _: u64) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.decode_acquire_calls.fetchAdd(1, .monotonic);
            if (self.fail_first_decode.swap(false, .acq_rel)) return false;
            return true;
        }
        fn releaseHook(_: *anyopaque, _: bool) void {
            // Mock hook: no GPU resource to release.
        }

        fn asBackend(self: *@This()) image_gen.ImageGenBackend {
            return .{
                .ctx = self,
                .model_name = "qwen-image-2.1-turbo",
                .meta = .{ .family = "Qwen-Image-2.1", .default_steps = 1, .sizes = image_gen.schedule.qwen21_sizes },
                .generateFn = genSingle,
                .generateBatchFn = genBatch,
            };
        }

        fn genSingle(raw: *anyopaque, a: Allocator, cio: std.Io, req: image_gen.pipeline.GenerateRequest) image_gen.pipeline.Error!image_gen.pipeline.GenerateResult {
            const b = try genBatch(raw, a, cio, req);
            defer a.free(b.items);
            return .{
                .png_bytes = b.items[0].png_bytes,
                .width = b.width,
                .height = b.height,
                .seed = b.items[0].seed,
                .te_ms = b.te_ms,
                .dit_ms = b.dit_ms,
                .vae_ms = b.vae_ms,
            };
        }

        fn genBatch(raw: *anyopaque, a: Allocator, cio: std.Io, req: image_gen.pipeline.GenerateRequest) image_gen.pipeline.Error!image_gen.pipeline.GenerateBatchResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            // 1. Run DiT ONCE; latents stay in RAM.
            _ = self.dit_runs.fetchAdd(1, .monotonic);
            // 2. Acquire VRAM for decode with retry: first attempt refused -> retries without re-running DiT!
            const hook: @import("cuda").transfer.ResourceHook = .{
                .ctx = self,
                .acquireFn = acquireHook,
                .releaseFn = releaseHook,
            };
            try image_gen.vram_plan.acquireDecodeWithRetry(cio, hook, 1800 << 20, req.observer, req.cancel_flag, 5, 1);
            defer hook.release(false);

            const n_imgs = if (req.seeds.len > 0) req.seeds.len else 1;
            const items = try a.alloc(image_gen.pipeline.BatchItem, n_imgs);
            for (0..n_imgs) |i| {
                if (i == 1) self.img1_started.store(true, .release);
                const png_b = try a.dupe(u8, "\x89PNG\r\n\x1a\nRETRY");
                const seed: u64 = if (req.seeds.len > 0) req.seeds[i] else 7;
                items[i] = .{ .png_bytes = png_b, .seed = seed };
                if (req.observer) |obs| {
                    obs.emitImage(.{ .image = @intCast(i), .seed = seed, .width = req.width, .height = req.height, .png_bytes = png_b });
                    if (i == 0) self.img0_emitted.store(true, .release);
                }
            }
            return .{ .items = items, .width = req.width, .height = req.height, .te_ms = 1.0, .dit_ms = 2.0, .vae_ms = 3.0 };
        }
    };

    var mock: RetryDecodeBackend = .{};
    const ctx: image_http.ImageContext = .{ .backend = mock.asBackend() };
    const resp = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"prompt\":\"retry\",\"n\":2,\"stream\":true}");
    defer gpa.free(resp);

    // Produced both images with exactly 1 DiT run and 2 decode acquire attempts (1 refusal + 1 success)!
    try std.testing.expectEqual(@as(u32, 1), mock.dit_runs.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), mock.decode_acquire_calls.load(.acquire));
    try std.testing.expect(mock.img0_emitted.load(.acquire));
    try std.testing.expect(std.mem.find(u8, resp, "\"type\":\"image\",\"image\":0") != null);
    try std.testing.expect(std.mem.find(u8, resp, "\"type\":\"image\",\"image\":1") != null);
    // Verify no duplicate `"image":0` events were emitted after live sink emission!
    const first_img0 = std.mem.find(u8, resp, "\"type\":\"image\",\"image\":0").?;
    try std.testing.expect(std.mem.find(u8, resp[first_img0 + 1 ..], "\"type\":\"image\",\"image\":0") == null);
    try std.testing.expect(std.mem.find(u8, resp, "\"type\":\"done\"") != null);
}

test "region edit size mismatch is refused before draw_mu with zero stage events and identical code/dims (#181)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var mock: MockImageState = .{};
    const ctx: image_http.ImageContext = .{ .backend = mock.asBackend() };

    // Minimal valid 24-byte PNG header declaring 1264x848 dimensions (no pixel data needed for header peek!).
    var png_hdr = [_]u8{
        0x89, 'P',  'N',  'G',  0x0d, 0x0a, 0x1a, 0x0a,
        0x00, 0x00, 0x00, 0x0d, 'I',  'H',  'D',  'R',
        0x00, 0x00, 0x04, 0xf0, // 1264
        0x00, 0x00, 0x03, 0x50, // 848
    };
    const b64_len = std.base64.standard.Encoder.calcSize(png_hdr.len);
    const b64 = try gpa.alloc(u8, b64_len);
    defer gpa.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, &png_hdr);

    // 1. Plain HTTP: 400 region_size_mismatch with expected 1264x848, got 2528x1696, 0 backend calls.
    const body_plain = try gpa.print(
        "{{\"prompt\":\"add moon\",\"width\":2528,\"height\":1696,\"region\":[80,550,400,900],\"images\":[\"{s}\"]}}",
        .{b64},
    );
    defer gpa.free(body_plain);
    const r_plain = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/edits", body_plain);
    defer gpa.free(r_plain);
    try std.testing.expect(std.mem.startsWith(u8, r_plain, "HTTP/1.1 400 "));
    try std.testing.expect(std.mem.find(u8, r_plain, "\"code\":\"region_size_mismatch\"") != null);
    try std.testing.expect(std.mem.find(u8, r_plain, "\"expected\":{\"w\":1264,\"h\":848}") != null);
    try std.testing.expect(std.mem.find(u8, r_plain, "\"got\":{\"w\":2528,\"h\":1696}") != null);
    try std.testing.expectEqual(@as(u32, 0), mock.calls.load(.acquire));

    // 2. Streamed SSE: SAME code/message/expected/got, ZERO `"type":"stage"` events, 0 backend calls!
    const body_stream = try gpa.print(
        "{{\"prompt\":\"add moon\",\"width\":2528,\"height\":1696,\"region\":[80,550,400,900],\"images\":[\"{s}\"],\"stream\":true}}",
        .{b64},
    );
    defer gpa.free(body_stream);
    const r_sse = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/edits", body_stream);
    defer gpa.free(r_sse);
    try std.testing.expect(std.mem.find(u8, r_sse, "\"type\":\"stage\"") == null);
    try std.testing.expect(std.mem.find(u8, r_sse, "\"type\":\"error\",\"code\":\"region_size_mismatch\"") != null);
    try std.testing.expect(std.mem.find(u8, r_sse, "\"expected\":{\"w\":1264,\"h\":848}") != null);
    try std.testing.expect(std.mem.find(u8, r_sse, "\"got\":{\"w\":2528,\"h\":1696}") != null);
    try std.testing.expectEqual(@as(u32, 0), mock.calls.load(.acquire));

    // 3. Unreadable image bytes -> refused before draw_mu with ZERO stage events.
    const r_bad_img = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/edits", "{\"prompt\":\"fix\",\"images\":[\"Tk9UX0FOX0lNQUdF\"],\"stream\":true}");
    defer gpa.free(r_bad_img);
    try std.testing.expect(std.mem.find(u8, r_bad_img, "\"type\":\"stage\"") == null);
    try std.testing.expect(std.mem.find(u8, r_bad_img, "\"code\":\"unsupported_image_format\"") != null);
    try std.testing.expectEqual(@as(u32, 0), mock.calls.load(.acquire));
}

test "guidance and steps per-model limits return explicit 400 and done returns actual steps/guidance (#187)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const LimitMock = struct {
        last_steps: u32 = 0,
        last_guidance: f32 = 0.0,
        last_neg_len: usize = 0,
        calls: u32 = 0,

        fn asTurbo(self: *@This()) image_gen.ImageGenBackend {
            return .{
                .ctx = self,
                .model_name = "qwen-image-2.1-turbo",
                .meta = .{
                    .family = "Qwen-Image-2.1",
                    .steps = image_gen.schedule.qwen21_turbo_steps_limits,
                    .guidance = image_gen.schedule.qwen21_turbo_guidance_limits,
                    .default_steps = 8,
                    .sizes = image_gen.schedule.qwen21_sizes,
                },
                .generateFn = gen,
            };
        }

        fn asBase(self: *@This()) image_gen.ImageGenBackend {
            return .{
                .ctx = self,
                .model_name = "qwen-image-2.1",
                .meta = .{
                    .family = "Qwen-Image-2.1",
                    .steps = image_gen.schedule.qwen21_base_steps_limits,
                    .guidance = image_gen.schedule.qwen21_base_guidance_limits,
                    .default_steps = 40,
                    .sizes = image_gen.schedule.qwen21_sizes,
                },
                .generateFn = gen,
            };
        }

        fn gen(raw: *anyopaque, a: Allocator, _: std.Io, req: image_gen.pipeline.GenerateRequest) image_gen.pipeline.Error!image_gen.pipeline.GenerateResult {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            self.last_steps = req.steps orelse 40;
            self.last_guidance = req.guidance orelse 1.0;
            self.last_neg_len = req.negative_prompt.len;
            return .{
                .png_bytes = try a.dupe(u8, "\x89PNG\r\n\x1a\nCFG"),
                .width = req.width,
                .height = req.height,
                .seed = req.seed orelse 42,
                .steps = self.last_steps,
                .guidance = self.last_guidance,
                .te_ms = 1.0,
                .dit_ms = 2.0,
                .vae_ms = 3.0,
            };
        }
    };

    var m_turbo: LimitMock = .{};
    var m_base: LimitMock = .{};
    const ctx: image_http.ImageContext = .{
        .backend = m_turbo.asTurbo(),
        .extra_backends = .{ m_base.asBase(), null, null },
    };

    // 1. Guidance > 1 on Turbo (fixed 1.0) -> explicit HTTP 400 invalid_guidance, 0 backend calls!
    const r_bad_g = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"model\":\"qwen-image-2.1-turbo\",\"prompt\":\"cat\",\"guidance\":2.5}");
    defer gpa.free(r_bad_g);
    try std.testing.expect(std.mem.startsWith(u8, r_bad_g, "HTTP/1.1 400 "));
    try std.testing.expect(std.mem.find(u8, r_bad_g, "\"code\":\"invalid_guidance\"") != null);
    try std.testing.expect(std.mem.find(u8, r_bad_g, "fixed at 1.0") != null);
    try std.testing.expectEqual(@as(u32, 0), m_turbo.calls);

    // 2. Out-of-range steps (steps=1 < min=4) -> explicit HTTP 400 invalid_steps stating bounds!
    const r_bad_s = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"model\":\"qwen-image-2.1-turbo\",\"prompt\":\"cat\",\"steps\":1}");
    defer gpa.free(r_bad_s);
    try std.testing.expect(std.mem.startsWith(u8, r_bad_s, "HTTP/1.1 400 "));
    try std.testing.expect(std.mem.find(u8, r_bad_s, "\"code\":\"invalid_steps\"") != null);
    try std.testing.expect(std.mem.find(u8, r_bad_s, "between 4 and 12") != null);
    try std.testing.expectEqual(@as(u32, 0), m_turbo.calls);

    // 3. Valid CFG on Base (guidance=2.5, steps=30, negative_prompt) -> forwarded, JSON + SSE done echo actual steps & guidance!
    const r_ok_json = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"model\":\"qwen-image-2.1\",\"prompt\":\"cat\",\"negative_prompt\":\"blurry\",\"steps\":30,\"guidance\":2.5}");
    defer gpa.free(r_ok_json);
    try std.testing.expect(std.mem.startsWith(u8, r_ok_json, "HTTP/1.1 200 "));
    try std.testing.expectEqual(@as(u32, 30), m_base.last_steps);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), m_base.last_guidance, 1e-6);
    try std.testing.expectEqual(@as(usize, 6), m_base.last_neg_len);
    try std.testing.expect(std.mem.find(u8, r_ok_json, "\"steps\":30,\"guidance\":2.50") != null);

    const r_ok_sse = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"model\":\"qwen-image-2.1\",\"prompt\":\"cat\",\"steps\":8,\"guidance\":2.0,\"stream\":true}");
    defer gpa.free(r_ok_sse);
    try std.testing.expect(std.mem.find(u8, r_ok_sse, "\"type\":\"done\",\"steps\":8,\"guidance\":2.00") != null);

    // 4. Guidance above Base max (6.0) -> explicit HTTP 400 stating 1.0..6.0!
    const r_hi_g = try dispatchImageJsonInMemory(gpa, io, ctx, "/v1/images/generations", "{\"model\":\"qwen-image-2.1\",\"prompt\":\"cat\",\"guidance\":9.0}");
    defer gpa.free(r_hi_g);
    try std.testing.expect(std.mem.startsWith(u8, r_hi_g, "HTTP/1.1 400 "));
    try std.testing.expect(std.mem.find(u8, r_hi_g, "\"code\":\"invalid_guidance\"") != null);
    try std.testing.expect(std.mem.find(u8, r_hi_g, "between 1.0 and 6.0") != null);
}
