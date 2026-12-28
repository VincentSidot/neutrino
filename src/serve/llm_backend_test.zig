//! Unit tests for `LlmBackend` polymorphic dispatch and unified HTTP routing (`#126`).

const std = @import("std");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const common = @import("common.zig");
const sampler = @import("sampler.zig");
const sampling_presets = @import("sampling_presets.zig");
const config_mod = @import("config.zig");
const daemon_config = @import("daemon_config.zig");
const tool_call = @import("tool_call.zig");
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const hub_mod = @import("hub.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const llm_backend = @import("llm_backend.zig");

const Allocator = std.mem.Allocator;
const LlmBackend = llm_backend.LlmBackend;

/// Complete mock `LlmBackend` implementation proving that adding a new model
/// backend (including multimodal `prefillMultimodal`, speculative stepping,
/// prefix snapshots, `VramArbiter`, elastic resize, and native tool calls)
/// fits well under the `<= 200` line adapter budget (`#126`).
const MockBackend = struct {
    io: std.Io,
    arb: vram_arbiter.VramArbiter,
    vision_enabled: bool = true,
    moe_mib: u64 = 10_000,
    vram_ceiling_mib: u64 = 22_000,
    auto_vram: bool = false,
    text_calls: u32 = 0,
    multimodal_calls: u32 = 0,
    last_image_count: usize = 0,
    speculative_steps: u32 = 0,
    next_snap_id: llm_backend.PrefixSnapshotId = 1,
    last_snap_len: u32 = 0,
    vqa_score_calls: u32 = 0,
    last_sampling: sampler.Params = .{},
    last_effort: tokenizer.ReasoningEffort = .off,
    custom_info: ?llm_backend.ModelInfo = null,

    const vtable_with_mm: LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
        .chatFormat = chatFormatImpl,
        .encodeText = encodeTextImpl,
        .prefillDelta = prefillDeltaImpl,
        .prefillMultimodal = prefillMultimodalImpl,
        .stepSpeculative = stepSpeculativeImpl,
        .snapshotPrefix = snapshotPrefixImpl,
        .restorePrefix = restorePrefixImpl,
        .vramBreakdown = vramBreakdownImpl,
        .arbiter = arbiterImpl,
        .elasticStatus = elasticStatusImpl,
        .resizeElastic = resizeElasticImpl,
        .applyVramPolicy = applyVramPolicyImpl,
        .applyVramWorkflows = applyVramWorkflowsImpl,
        .scoreVision = scoreVisionImpl,
    };
    const vtable_text_only: LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
        .chatFormat = chatFormatImpl,
        .encodeText = encodeTextImpl,
        .prefillDelta = prefillDeltaImpl,
    };

    fn init(io: std.Io, vision_enabled: bool) MockBackend {
        return .{ .io = io, .arb = vram_arbiter.VramArbiter.init(io, 22_000), .vision_enabled = vision_enabled };
    }
    fn asLlmBackend(self: *MockBackend) LlmBackend {
        return .{ .ptr = self, .vtable = if (self.vision_enabled) &vtable_with_mm else &vtable_text_only };
    }
    fn cast(ptr: *anyopaque) *MockBackend {
        return @ptrCast(@alignCast(ptr));
    }
    fn modelInfoImpl(ptr: *anyopaque) llm_backend.ModelInfo {
        if (cast(ptr).custom_info) |ci| return ci;
        return .{
            .model_name = "mock-llm-7b",
            .max_ctx = 65_536,
            .mtp_depth = 2,
            .prefill_chunk = 512,
            .default_chat_sampling = .{ .temperature = 0.7, .top_p = 0.95, .top_k = 0, .min_p = 0.01 },
        };
    }
    fn capabilitiesImpl(ptr: *anyopaque) llm_backend.Capabilities {
        const has_vis = cast(ptr).vision_enabled;
        return .{
            .vision = has_vis,
            .vqa_score = has_vis,
            .vqa_score_batch = has_vis,
            .elastic_vram = true,
            .vram_arbiter = true,
            .concurrent_http = true,
            .native_tool_calls = true,
            .max_slots = 4,
            .cancel_by_request_id = true,
            .judge = true,
            .latent_steps = true,
            .json_schema = true,
        };
    }
    fn telemetryImpl(ptr: *anyopaque) hub_mod.TelemetrySnapshot {
        const self = cast(ptr);
        return .{
            .max_ctx = 65_536,
            .prefill_rows = 512,
            .vram_used_mib = 14_000,
            .vram_total_mib = 24_576,
            .elastic_enabled = true,
            .auto_vram = self.auto_vram,
            .vram_ceiling_mib = self.vram_ceiling_mib,
            .moe_vram_mib = self.moe_mib,
            .vision_enabled = self.vision_enabled,
            .aux = self.arb.snapshot(),
            .vram_breakdown = vramBreakdownImpl(ptr),
        };
    }
    fn vramBreakdownImpl(ptr: *anyopaque) ?metrics.VramBreakdown {
        return .{ .dense_mib = 2_400, .kv_dsa_mib = 1_600, .hot_slabs_mib = cast(ptr).moe_mib, .cold_mmap_mib = 20_000, .hot_hit_pct = 96.5 };
    }
    fn chatFormatImpl(_: *anyopaque, ra: Allocator, req: llm_backend.ChatFormatRequest) llm_backend.EncodeError![]u32 {
        if (req.messages.len == 0) return error.TokenizeFailed;
        const ids = try ra.alloc(u32, @max(@as(usize, 1), req.messages.len));
        for (ids, 0..) |*id, i| id.* = @intCast(100 + i);
        return ids;
    }
    fn encodeTextImpl(_: *anyopaque, ra: Allocator, text: []const u8, _: bool) llm_backend.EncodeError![]u32 {
        const ids = try ra.alloc(u32, text.len);
        for (text, ids) |b, *id| id.* = b;
        return ids;
    }
    fn prefillDeltaImpl(ptr: *anyopaque, req: llm_backend.GenerateRequest, sink: ?llm_backend.StreamSink) common.Error!common.GenerateStats {
        const self = cast(ptr);
        self.text_calls += 1;
        self.last_sampling = req.opts.sampling;
        self.last_effort = req.opts.reasoning_effort;
        if (sink) |s| {
            try s.emitDelta(.reasoning, "plan");
            try s.emitDelta(.content, "hello");
            var id_buf = "call_0".*;
            var name_buf = "ping".*;
            var args_buf = "{}".*;
            const tc: tool_call.ToolCall = .{ .id = &id_buf, .name = &name_buf, .arguments = &args_buf };
            try s.emitToolCall(0, &tc);
        }
        return .{ .prompt_tokens = @intCast(req.prompt_ids.len), .completion_tokens = 2, .finish_reason = .stop };
    }
    fn prefillMultimodalImpl(ptr: *anyopaque, req: llm_backend.GenerateRequest, sink: ?llm_backend.StreamSink) common.Error!common.GenerateStats {
        const self = cast(ptr);
        self.multimodal_calls += 1;
        self.last_image_count = req.raw_images.len;
        if (sink) |s| try s.emitDelta(.content, "saw image");
        return .{ .prompt_tokens = @intCast(req.prompt_ids.len), .completion_tokens = 2, .finish_reason = .stop };
    }
    fn stepSpeculativeImpl(ptr: *anyopaque, req: llm_backend.SpeculativeStepRequest, sink: ?llm_backend.StreamSink) common.Error!llm_backend.SpeculativeStepResult {
        cast(ptr).speculative_steps += 1;
        if (sink) |s| try s.emitDelta(.content, "tok");
        return .{ .accepted_tokens = 1 + req.draft_k, .drafted_tokens = req.draft_k, .accepted_draft_tokens = req.draft_k };
    }
    fn snapshotPrefixImpl(ptr: *anyopaque, tokens: []const u32) common.Error!llm_backend.PrefixSnapshotId {
        const self = cast(ptr);
        const id = self.next_snap_id;
        self.next_snap_id += 1;
        self.last_snap_len = @intCast(tokens.len);
        return id;
    }
    fn restorePrefixImpl(ptr: *anyopaque, _: llm_backend.PrefixSnapshotId) common.Error!u32 {
        return cast(ptr).last_snap_len;
    }
    fn arbiterImpl(ptr: *anyopaque) ?*vram_arbiter.VramArbiter {
        return &cast(ptr).arb;
    }
    fn elasticStatusImpl(ptr: *anyopaque) ?llm_backend.ElasticStatus {
        const self = cast(ptr);
        return .{ .vram_moe_mib = self.moe_mib, .host_mirror_mib = 20_000, .vram_ceiling_mib = self.vram_ceiling_mib, .vram_used_mib = 14_000, .vram_breakdown = vramBreakdownImpl(ptr) };
    }
    fn resizeElasticImpl(ptr: *anyopaque, req: llm_backend.ElasticResizeRequest) llm_backend.ElasticResizeError!llm_backend.ElasticResizeResult {
        const self = cast(ptr);
        if (req.moe_vram_mib) |m| self.moe_mib = m;
        if (req.vram_ceiling_mib) |c| self.vram_ceiling_mib = c;
        if (req.auto_vram) |av| self.auto_vram = av;
        return .{ .target_moe_mib = self.moe_mib, .actual_moe_mib = self.moe_mib, .auto_vram = self.auto_vram, .vram_ceiling_mib = self.vram_ceiling_mib, .vram_used_mib = 14_000 };
    }
    fn applyVramPolicyImpl(ptr: *anyopaque, upd: llm_backend.VramPolicyUpdate) ?vram_arbiter.StatusSnapshot {
        const self = cast(ptr);
        return llm_backend.applyPolicyToArbiter(&self.arb, self.io, upd);
    }
    fn applyVramWorkflowsImpl(ptr: *anyopaque, upd: llm_backend.VramWorkflowsUpdate) ?vram_arbiter.StatusSnapshot {
        return llm_backend.applyWorkflowsToArbiter(&cast(ptr).arb, upd);
    }
    fn scoreVisionImpl(
        ptr: *anyopaque,
        _: Allocator,
        _: *const vision.RgbImage,
        clauses: []const []const u8,
        out_scores: []llm_backend.VisionClauseScore,
    ) common.Error!void {
        cast(ptr).vqa_score_calls += 1;
        for (clauses, 0..) |c, i| {
            const is_red = std.mem.find(u8, c, "red") != null;
            out_scores[i] = if (is_red)
                .{ .logit_yes = 4.0, .logit_no = 0.0, .p_yes = 0.98201379 }
            else
                .{ .logit_yes = -2.0, .logit_no = 2.0, .p_yes = 0.01798621 };
        }
    }
};

test "LlmBackend dispatches text, multimodal vision hook, speculative step, and prefix snapshots (#126)" {
    const gpa = std.testing.allocator;
    var mock = MockBackend.init(std.testing.io, true);
    const llm = mock.asLlmBackend();

    const info = llm.modelInfo();
    try std.testing.expectEqualStrings("mock-llm-7b", info.model_name);
    try std.testing.expectEqual(@as(u32, 65_536), llm.maxContext());
    try std.testing.expectEqual(@as(u32, 2), info.mtp_depth);
    try std.testing.expect(llm.hasVision());
    try std.testing.expect(llm.capabilities().native_tool_calls);
    const vb = llm.vramBreakdown().?;
    try std.testing.expectEqual(@as(u64, 10_000), vb.hot_slabs_mib);
    const msnap = llm.metricsSnapshot();
    try std.testing.expectEqualStrings("mock-llm-7b", msnap.model);
    try std.testing.expectEqual(@as(u64, 2_400), msnap.vram_breakdown.?.dense_mib);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const ra = arena.allocator();
    const msg = [_]tokenizer.ChatMessage{.{ .role = "user", .content = "hi" }};
    const raw_msg = [_]openai.MessageJson{.{ .role = "user" }};
    const prompt_ids = try llm.chatFormat(ra, .{
        .raw_messages = &raw_msg,
        .messages = &msg,
        .reasoning_effort = .low,
    });
    try std.testing.expectEqualSlices(u32, &.{100}, prompt_ids);
    const raw_ids = try llm.encodeText(ra, "ABC", true);
    try std.testing.expectEqualSlices(u32, &.{ 'A', 'B', 'C' }, raw_ids);

    const SinkRecorder = struct {
        gpa: Allocator,
        reasoning: std.ArrayList(u8) = .empty,
        content: std.ArrayList(u8) = .empty,
        tool_calls: u32 = 0,

        fn deinit(self: *@This()) void {
            self.reasoning.deinit(self.gpa);
            self.content.deinit(self.gpa);
        }

        fn onDelta(ctx: *anyopaque, kind: common.DeltaKind, text: []const u8) common.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            switch (kind) {
                .reasoning => try self.reasoning.appendSlice(self.gpa, text),
                .content => try self.content.appendSlice(self.gpa, text),
            }
        }

        fn onToolCall(ctx: *anyopaque, _: u32, _: *const tool_call.ToolCall) common.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.tool_calls += 1;
        }
    };
    var rec: SinkRecorder = .{ .gpa = gpa };
    defer rec.deinit();
    const sink: llm_backend.StreamSink = .{
        .ctx = &rec,
        .onDeltaFn = SinkRecorder.onDelta,
        .onToolCallFn = SinkRecorder.onToolCall,
    };

    const text_stats = try llm.generate(.{ .prompt_ids = prompt_ids, .opts = .{} }, sink);
    try std.testing.expectEqual(@as(u32, 1), mock.text_calls);
    try std.testing.expectEqual(@as(u32, 0), mock.multimodal_calls);
    try std.testing.expectEqual(@as(u32, 1), text_stats.prompt_tokens);
    try std.testing.expectEqualStrings("plan", rec.reasoning.items);
    try std.testing.expectEqualStrings("hello", rec.content.items);
    try std.testing.expectEqual(@as(u32, 1), rec.tool_calls);

    var pixel_buf = [_]u8{ 255, 0, 0 };
    var imgs = [_]vision.RgbImage{.{ .width = 1, .height = 1, .pixels = &pixel_buf }};
    rec.content.clearRetainingCapacity();
    _ = try llm.generate(.{ .prompt_ids = prompt_ids, .opts = .{}, .raw_images = &imgs }, sink);
    try std.testing.expectEqual(@as(u32, 1), mock.text_calls);
    try std.testing.expectEqual(@as(u32, 1), mock.multimodal_calls);
    try std.testing.expectEqual(@as(usize, 1), mock.last_image_count);
    try std.testing.expectEqualStrings("saw image", rec.content.items);

    const step_res = try llm.stepSpeculative(.{ .draft_k = 3 }, sink);
    try std.testing.expectEqual(@as(u32, 1), mock.speculative_steps);
    try std.testing.expectEqual(@as(u32, 4), step_res.accepted_tokens);
    const snap_id = try llm.snapshotPrefix(&.{ 1, 2, 3, 4 });
    try std.testing.expectEqual(@as(u32, 4), try llm.restorePrefix(snap_id));

    const resized = try llm.resizeElastic(.{ .moe_vram_mib = 8_192, .vram_ceiling_mib = 20_000, .auto_vram = true });
    try std.testing.expectEqual(@as(u64, 8_192), resized.actual_moe_mib);
    try std.testing.expect(resized.auto_vram);
    const vst = llm.applyVramPolicy(.{ .preset = "voice", .ceiling_mib = 21_500 }).?;
    try std.testing.expectEqual(@as(u64, 21_500), vst.vram_ceiling_mib);
    try std.testing.expect(llm.applyVramWorkflows(.{ .preset = "voice" }) != null);
    try std.testing.expect(llm.vramStatus() != null);
}

test "LlmBackend rejects multimodal dispatch cleanly when prefillMultimodal is null (#126)" {
    var mock = MockBackend.init(std.testing.io, false);
    const llm = mock.asLlmBackend();
    try std.testing.expect(!llm.hasVision());
    try std.testing.expect(!llm.hasMultimodalPrefill());

    var pixel_buf = [_]u8{ 0, 255, 0 };
    var imgs = [_]vision.RgbImage{.{ .width = 1, .height = 1, .pixels = &pixel_buf }};
    try std.testing.expectError(
        error.CallbackFailed,
        llm.generate(.{ .prompt_ids = &.{1}, .opts = .{}, .raw_images = &imgs }, null),
    );
    try std.testing.expectEqual(@as(u32, 0), mock.text_calls);
    try std.testing.expectEqual(@as(u32, 0), mock.multimodal_calls);
    try std.testing.expectError(error.ElasticVramNotEnabled, llm.resizeElastic(.{ .moe_vram_mib = 4096 }));
}

fn dispatchInMemoryHttpWithConfig(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    cfg: hub_mod.Config,
    raw_http: []const u8,
) ![]u8 {
    const http = @import("http.zig");
    var in_reader = std.Io.Reader.fixed(raw_http);
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();

    var srv = std.http.Server.init(&in_reader, &out.writer);
    var req = try srv.receiveHead();
    const method = req.head.method;
    var target_buf: [256]u8 = undefined;
    const raw_target = req.head.target;
    const n = @min(raw_target.len, target_buf.len);
    @memcpy(target_buf[0..n], raw_target[0..n]);
    const full_target = target_buf[0..n];
    const q_idx = std.mem.findScalar(u8, full_target, '?');
    const path = if (q_idx) |q| full_target[0..q] else full_target;
    const query = if (q_idx) |q| full_target[q + 1 ..] else "";

    try http.dispatchRequest(gpa, io, backend, mstore, cfg, &req, method, path, query, -1, 1);
    try out.writer.flush();
    return try out.toOwnedSlice();
}

fn dispatchInMemoryHttp(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    raw_http: []const u8,
) ![]u8 {
    return dispatchInMemoryHttpWithConfig(gpa, io, backend, mstore, .{}, raw_http);
}

test "unified HTTP router dispatches /health, /v1/models, /v1/capabilities, /v1/vram/*, /v1/chat/completions, /v1/completions, and /v1/metrics (#126)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var mock = MockBackend.init(io, true);
    const llm = mock.asLlmBackend();
    var mstore = metrics.MetricsStore.init(io);

    {
        const resp = try dispatchInMemoryHttp(gpa, io, llm, &mstore, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8081\r\n\r\n");
        defer gpa.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.find(u8, resp, "\"model\":\"mock-llm-7b\"") != null);
        try std.testing.expect(std.mem.find(u8, resp, "\"vram_breakdown\":{\"dense_mib\":2400") != null);
    }

    {
        const resp = try dispatchInMemoryHttp(gpa, io, llm, &mstore, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:8081\r\n\r\n");
        defer gpa.free(resp);
        try std.testing.expect(std.mem.find(u8, resp, "\"id\":\"mock-llm-7b\"") != null);
        try std.testing.expect(std.mem.find(u8, resp, "\"input\":[\"text\",\"image\"]") != null);

        const caps = try dispatchInMemoryHttp(gpa, io, llm, &mstore, "GET /v1/capabilities HTTP/1.1\r\nHost: 127.0.0.1:8081\r\n\r\n");
        defer gpa.free(caps);
        try std.testing.expect(std.mem.find(u8, caps, "\"vision\":true") != null);
        try std.testing.expect(std.mem.find(u8, caps, "\"vqa_score\":true") != null);
        try std.testing.expect(std.mem.find(u8, caps, "\"hot_slabs_mib\":10000") != null);
    }

    {
        const vst = try dispatchInMemoryHttp(gpa, io, llm, &mstore, "GET /v1/vram/status HTTP/1.1\r\nHost: 127.0.0.1:8081\r\n\r\n");
        defer gpa.free(vst);
        try std.testing.expect(std.mem.startsWith(u8, vst, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.find(u8, vst, "\"vram_ceiling_mib\":22000") != null);

        const body = "{\"moe_vram_mib\":8192,\"auto_vram\":true}";
        const raw = try gpa.print(
            "POST /v1/vram/budget HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer gpa.free(raw);
        const res = try dispatchInMemoryHttp(gpa, io, llm, &mstore, raw);
        defer gpa.free(res);
        try std.testing.expect(std.mem.startsWith(u8, res, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.find(u8, res, "\"actual_moe_mib\":8192") != null);
        try std.testing.expectEqual(@as(u64, 8192), mock.moe_mib);
    }

    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}";
        const raw = try gpa.print(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer gpa.free(raw);
        const res = try dispatchInMemoryHttp(gpa, io, llm, &mstore, raw);
        defer gpa.free(res);
        try std.testing.expect(std.mem.startsWith(u8, res, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.find(u8, res, "\"reasoning_content\":\"plan\"") != null);
        try std.testing.expect(std.mem.find(u8, res, "\"content\":\"hello\"") != null);
        try std.testing.expect(std.mem.find(u8, res, "\"name\":\"ping\"") != null);
        try std.testing.expect(std.mem.find(u8, res, "\"finish_reason\":\"tool_calls\"") != null);
        try std.testing.expectEqual(@as(u32, 1), mock.text_calls);
    }

    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}";
        const raw = try gpa.print(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer gpa.free(raw);
        const res = try dispatchInMemoryHttp(gpa, io, llm, &mstore, raw);
        defer gpa.free(res);
        try std.testing.expect(std.mem.find(u8, res, "text/event-stream") != null);
        try std.testing.expect(std.mem.find(u8, res, "\"reasoning_content\":\"plan\"") != null);
        try std.testing.expect(std.mem.find(u8, res, "\"content\":\"hello\"") != null);
        try std.testing.expect(std.mem.find(u8, res, "\"name\":\"ping\"") != null);
        try std.testing.expect(std.mem.find(u8, res, "data: [DONE]") != null);
    }

    {
        const ppm_bytes = "P6\n1 1\n255\n\xff\x00\x00";
        var b64_buf: [64]u8 = undefined;
        const b64 = std.base64.standard.Encoder.encode(&b64_buf, ppm_bytes);
        const body = try gpa.print(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/x-portable-pixmap;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"describe\"}}]}}],\"stream\":false}}",
            .{b64},
        );
        defer gpa.free(body);
        const raw = try gpa.print(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer gpa.free(raw);
        const res = try dispatchInMemoryHttp(gpa, io, llm, &mstore, raw);
        defer gpa.free(res);
        try std.testing.expect(std.mem.startsWith(u8, res, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.find(u8, res, "\"content\":\"saw image\"") != null);
        try std.testing.expectEqual(@as(u32, 1), mock.multimodal_calls);
        try std.testing.expectEqual(@as(usize, 1), mock.last_image_count);

        var no_vis = MockBackend.init(io, false);
        const rej = try dispatchInMemoryHttp(gpa, io, no_vis.asLlmBackend(), &mstore, raw);
        defer gpa.free(rej);
        try std.testing.expect(std.mem.startsWith(u8, rej, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expectEqual(@as(u32, 0), no_vis.multimodal_calls);

        const vqa_body = try gpa.print(
            "{{\"image\":\"data:image/x-portable-pixmap;base64,{s}\",\"clauses\":[\"Is there a red pixel?\",\"Is there a blue dog?\"]}}",
            .{b64},
        );
        defer gpa.free(vqa_body);
        const vqa_raw = try gpa.print(
            "POST /v1/vision/score HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ vqa_body.len, vqa_body },
        );
        defer gpa.free(vqa_raw);
        const vqa_res = try dispatchInMemoryHttp(gpa, io, llm, &mstore, vqa_raw);
        defer gpa.free(vqa_res);
        try std.testing.expect(std.mem.startsWith(u8, vqa_res, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.find(u8, vqa_res, "\"mean_score\":0.500000") != null);
        try std.testing.expectEqual(@as(u32, 1), mock.vqa_score_calls);
    }

    {
        const body = "{\"prompt\":\"hello\",\"stream\":false}";
        const raw = try gpa.print(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ body.len, body },
        );
        defer gpa.free(raw);
        const res = try dispatchInMemoryHttp(gpa, io, llm, &mstore, raw);
        defer gpa.free(res);
        try std.testing.expect(std.mem.startsWith(u8, res, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expect(std.mem.find(u8, res, "\"text\":\"hello\"") != null);

        const met = try dispatchInMemoryHttp(gpa, io, llm, &mstore, "GET /v1/metrics HTTP/1.1\r\nHost: 127.0.0.1:8081\r\n\r\n");
        defer gpa.free(met);
        try std.testing.expect(std.mem.find(u8, met, "\"model\":\"mock-llm-7b\"") != null);
        try std.testing.expect(std.mem.find(u8, met, "\"total_requests\":4") != null);
    }
}

fn postJsonInMemory(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    cfg: hub_mod.Config,
    path: []const u8,
    body: []const u8,
) ![]u8 {
    const raw = try gpa.print(
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ path, body.len, body },
    );
    defer gpa.free(raw);
    return dispatchInMemoryHttpWithConfig(gpa, io, backend, mstore, cfg, raw);
}

test "3-level HTTP sampling resolution: request > preset .zon > model-family x reasoning_effort + explicit 0.0 greedy (#169)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var mstore = metrics.MetricsStore.init(io);

    // 1. Parse models.d/*.zon with .sampling / .sampling_thinking / .sampling_non_thinking overrides.
    var loaded_daemon = try daemon_config.parseDaemonAndModels(gpa, ".{ .default_model = \"qwen4-custom\" }", &.{
        .{
            .path = "10-nemochonk.zon",
            .bytes =
            \\.{
            \\    .id = "nemochonk-nano-95b-a7b",
            \\    .reasoning_effort = "high",
            \\    .nemochonk = .{ .dir = "/tmp/nc" },
            \\}
            ,
        },
        .{
            .path = "20-qwen4.zon",
            .bytes =
            \\.{
            \\    .id = "qwen4-custom",
            \\    .reasoning_effort = "high",
            \\    .sampling = .{ .top_k = 30, .min_p = 0.02 },
            \\    .sampling_thinking = .{ .temperature = 0.85 },
            \\    .sampling_non_thinking = .{ .temperature = 0.6 },
            \\    .qwen4 = .{ .model = "/tmp/qwen4.gguf" },
            \\}
            ,
        },
    }, .{ .log_errors = false });
    defer loaded_daemon.deinit();

    const nc_preset = loaded_daemon.findModel("nemochonk-nano-95b-a7b").?;
    const q4_preset = loaded_daemon.findModel("qwen4-custom").?;
    try std.testing.expect(nc_preset.sampling_presets.isEmpty());
    try std.testing.expectEqual(@as(?u32, 30), q4_preset.sampling_presets.base.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.85), q4_preset.sampling_presets.thinking.temperature.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), q4_preset.sampling_presets.non_thinking.temperature.?, 1e-6);

    // Also verify single-model FileConfig (.zon) parsing and validation.
    var cfg_arena = std.heap.ArenaAllocator.init(gpa);
    defer cfg_arena.deinit();
    const file_cfg = try config_mod.parseFileBytes(gpa, cfg_arena.allocator(), "serve.zon",
        \\.{
        \\    .model = "/tmp/qwen4.gguf",
        \\    .sampling = .{ .min_p = 0.03 },
        \\    .sampling_thinking = .{ .temperature = 0.95 },
        \\    .sampling_non_thinking = .{ .temperature = 0.65, .top_p = 0.82 },
        \\}
    , false);
    var sc = config_mod.ServeConfig.initDefaults("/tmp/default.gguf");
    try config_mod.applyFileConfig(cfg_arena.allocator(), &sc, file_cfg, null, false);
    try config_mod.validate(&sc, .{}, false);
    try std.testing.expectApproxEqAbs(@as(f32, 0.03), sc.sampling_presets.base.min_p.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), sc.sampling_presets.thinking.temperature.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.82), sc.sampling_presets.non_thinking.top_p.?, 1e-6);

    // 2. NemoChonk-Nano-95B Level 3 defaults (thinking vs off/none) over HTTP.
    var mock = MockBackend.init(io, false);
    mock.custom_info = .{
        .model_name = "nemochonk-nano-95b-a7b",
        .max_ctx = 65_536,
        .default_chat_sampling = sampling_presets.FamilyDefaults.nemochonk.thinking,
        .default_chat_sampling_off = sampling_presets.FamilyDefaults.nemochonk.non_thinking,
        .sampling_presets = nc_preset.sampling_presets,
        .default_reasoning_effort = nc_preset.reasoning_effort,
    };
    const llm = mock.asLlmBackend();

    {
        const r1 = try postJsonInMemory(gpa, io, llm, &mstore, .{}, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"max\"}");
        defer gpa.free(r1);
        try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 200 OK\r\n"));
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), mock.last_sampling.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.95), mock.last_sampling.top_p, 1e-6);
        try std.testing.expectEqual(@as(u32, 0), mock.last_sampling.top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.005), mock.last_sampling.min_p, 1e-6);
        try std.testing.expect(!mock.last_sampling.isGreedy());
    }
    {
        const r2 = try postJsonInMemory(gpa, io, llm, &mstore, .{}, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"none\"}");
        defer gpa.free(r2);
        try std.testing.expectApproxEqAbs(@as(f32, 0.7), mock.last_sampling.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.95), mock.last_sampling.top_p, 1e-6);
        try std.testing.expect(!mock.last_sampling.isGreedy());
    }

    // 3. Qwen4 with Level 2 preset overrides (thinking & non-thinking) and Level 1 request overrides.
    mock.custom_info = .{
        .model_name = "qwen4-custom",
        .max_ctx = 65_536,
        .default_chat_sampling = sampling_presets.FamilyDefaults.qwen.thinking,
        .default_chat_sampling_off = sampling_presets.FamilyDefaults.qwen.non_thinking,
        .sampling_presets = q4_preset.sampling_presets,
        .default_reasoning_effort = q4_preset.reasoning_effort,
    };
    {
        // Omitted request sampling + thinking -> preset.thinking.temperature=0.85, family top_p=0.95, preset.base top_k=30/min_p=0.02
        const r = try postJsonInMemory(gpa, io, llm, &mstore, .{}, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"high\"}");
        defer gpa.free(r);
        try std.testing.expectApproxEqAbs(@as(f32, 0.85), mock.last_sampling.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.95), mock.last_sampling.top_p, 1e-6);
        try std.testing.expectEqual(@as(u32, 30), mock.last_sampling.top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.02), mock.last_sampling.min_p, 1e-6);
    }
    {
        // Omitted request sampling + off -> preset.non_thinking.temperature=0.6, Qwen non-thinking top_p=0.8, preset.base top_k=30/min_p=0.02
        const r = try postJsonInMemory(gpa, io, llm, &mstore, .{}, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"off\"}");
        defer gpa.free(r);
        try std.testing.expectApproxEqAbs(@as(f32, 0.6), mock.last_sampling.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.8), mock.last_sampling.top_p, 1e-6);
        try std.testing.expectEqual(@as(u32, 30), mock.last_sampling.top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.02), mock.last_sampling.min_p, 1e-6);
    }
    {
        // Level 1 explicit HTTP request fields always beat Level 2 & Level 3
        const r = try postJsonInMemory(gpa, io, llm, &mstore, .{}, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"high\",\"temperature\":0.4,\"top_p\":0.75,\"top_k\":12,\"min_p\":0.05,\"seed\":77}");
        defer gpa.free(r);
        try std.testing.expectApproxEqAbs(@as(f32, 0.4), mock.last_sampling.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.75), mock.last_sampling.top_p, 1e-6);
        try std.testing.expectEqual(@as(u32, 12), mock.last_sampling.top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.05), mock.last_sampling.min_p, 1e-6);
        try std.testing.expectEqual(@as(u64, 77), mock.last_sampling.seed);
    }
    {
        // Explicit "temperature": 0 MUST hit the GPU greedy fast path (isGreedy() == true)
        const r = try postJsonInMemory(gpa, io, llm, &mstore, .{}, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"high\",\"temperature\":0}");
        defer gpa.free(r);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), mock.last_sampling.temperature, 1e-6);
        try std.testing.expect(mock.last_sampling.isGreedy());
    }

    // 4. Other/generic model with minimal ModelInfo defaults: thinking=1.0/0.95, non-thinking=0.7/0.95, completions=0.0 greedy.
    mock.custom_info = .{
        .model_name = "other-model-8b",
        .max_ctx = 32_768,
    };
    {
        const r1 = try postJsonInMemory(gpa, io, llm, &mstore, .{}, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"low\"}");
        defer gpa.free(r1);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), mock.last_sampling.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.95), mock.last_sampling.top_p, 1e-6);
        try std.testing.expect(!mock.last_sampling.isGreedy());

        const r2 = try postJsonInMemory(gpa, io, llm, &mstore, .{}, "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"off\"}");
        defer gpa.free(r2);
        try std.testing.expectApproxEqAbs(@as(f32, 0.7), mock.last_sampling.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.95), mock.last_sampling.top_p, 1e-6);
        try std.testing.expect(!mock.last_sampling.isGreedy());

        const rc = try postJsonInMemory(gpa, io, llm, &mstore, .{}, "/v1/completions", "{\"prompt\":\"hello\"}");
        defer gpa.free(rc);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), mock.last_sampling.temperature, 1e-6);
        try std.testing.expect(mock.last_sampling.isGreedy());
    }
}

test "GET /v1/models exposes defaults for standalone loaded and daemon unloaded models without autoload (#173)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const model_manager = @import("model_manager.zig");

    var mstore = metrics.MetricsStore.init(io);
    const get_models_req = "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:8081\r\n\r\n";

    // 1. Standalone single-model server (`handleModels` in control_http.zig).
    var mock = MockBackend.init(io, false);
    mock.custom_info = .{
        .model_name = "qwen4-35b-a3b",
        .max_ctx = 65_536,
        .default_chat_sampling = sampling_presets.FamilyDefaults.qwen.thinking,
        .default_chat_sampling_off = sampling_presets.FamilyDefaults.qwen.non_thinking,
        .sampling_presets = .{ .non_thinking = .{ .temperature = 0.65 } },
        .default_reasoning_effort = .high,
    };
    {
        const raw = try dispatchInMemoryHttp(gpa, io, mock.asLlmBackend(), &mstore, get_models_req);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK\r\n"));
        const sep = std.mem.find(u8, raw, "\r\n\r\n").?;
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw[sep + 4 ..], .{});
        defer parsed.deinit();
        const item = parsed.value.object.get("data").?.array.items[0].object;
        const defs = item.get("defaults").?.object;
        try std.testing.expectEqualStrings("high", defs.get("reasoning_effort").?.string);
        try std.testing.expectEqual(@as(usize, 4), defs.get("reasoning_efforts").?.array.items.len);
        try std.testing.expectEqualStrings("family", defs.get("source").?.object.get("thinking").?.string);
        try std.testing.expectEqualStrings("preset", defs.get("source").?.object.get("non_thinking").?.string);
        const t_temp = defs.get("sampling").?.object.get("thinking").?.object.get("temperature").?;
        const n_temp = defs.get("sampling").?.object.get("non_thinking").?.object.get("temperature").?;
        const t_val: f64 = if (t_temp == .float) t_temp.float else @floatFromInt(t_temp.integer);
        const n_val: f64 = if (n_temp == .float) n_temp.float else @floatFromInt(n_temp.integer);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), t_val, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f64, 0.65), n_val, 1e-5);
        try std.testing.expect(defs.get("vram").?.object.get("elastic").?.bool);
    }

    // 2. Daemon ModelManagerBackend with unloaded models (must NEVER trigger autoload).
    var loaded_cfg = try daemon_config.parseDaemonAndModels(gpa, ".{ .autoload_on_request = true }", &.{
        .{
            .path = "10-nc.zon",
            .bytes =
            \\.{
            \\    .id = "nemochonk-nano-95b-a7b",
            \\    .reasoning_effort = "max",
            \\    .nemochonk = .{ .dir = "/tmp/nc", .vram_budget = 15000 },
            \\}
            ,
        },
        .{
            .path = "30-gl.zon",
            .bytes =
            \\.{
            \\    .id = "muse-glimmer-1.5-30b",
            \\    .reasoning_effort = "high",
            \\    .glimmer = .{ .model = "/tmp/glimmer.gguf" },
            \\}
            ,
        },
    }, .{ .log_errors = false });
    defer loaded_cfg.deinit();
    const mm = try model_manager.ModelManagerBackend.init(gpa, io, &loaded_cfg, .{}, .{ .enable_cuda = false });
    defer mm.deinit();

    const raw_mm = try dispatchInMemoryHttp(gpa, io, mm.asLlmBackend(), &mstore, get_models_req);
    defer gpa.free(raw_mm);
    try std.testing.expect(std.mem.startsWith(u8, raw_mm, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(mm.activeModelId() == null); // zero autoload!

    const sep_mm = std.mem.find(u8, raw_mm, "\r\n\r\n").?;
    var parsed_mm = try std.json.parseFromSlice(std.json.Value, gpa, raw_mm[sep_mm + 4 ..], .{});
    defer parsed_mm.deinit();
    const data_mm = parsed_mm.value.object.get("data").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), data_mm.len);

    // NemoChonk unloaded preset
    const nc_defs = data_mm[0].object.get("defaults").?.object;
    try std.testing.expectEqualStrings("max", nc_defs.get("reasoning_effort").?.string);
    try std.testing.expectEqual(@as(i64, 15000), nc_defs.get("vram").?.object.get("budget_mib").?.integer);
    try std.testing.expect(nc_defs.get("vram").?.object.get("elastic").?.bool);

    // Muse-Glimmer unloaded dense preset: vram must be null
    const gl_defs = data_mm[1].object.get("defaults").?.object;
    try std.testing.expectEqualStrings("high", gl_defs.get("reasoning_effort").?.string);
    try std.testing.expect(gl_defs.get("vram").? == .null);
}
