//! Streaming token driver, live metrics bridge, and `DecodePolicy` sampler adapter
//! for `GlimmerBackend` (`#152`, mirroring `nemochonk_drivers.zig`).

const std = @import("std");
const tokenizer = @import("tokenizer");
const glimmer = @import("glimmer");
const common = @import("common.zig");
const decode_policy = @import("decode_policy.zig");
const json_schema_mask = @import("json_schema_mask.zig");
const sampler = @import("sampler.zig");
const tool_call = @import("tool_call.zig");
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const llm_backend = @import("llm_backend.zig");
const loop_detector = @import("loop_detector.zig");

const Allocator = std.mem.Allocator;

/// Thin `SampleHook` bridge forwarding Muse-Glimmer sampling & JSON schema masking to `DecodePolicy`.
pub const SamplerBridge = struct {
    policy: decode_policy.DecodePolicy,
    tok: *const glimmer.GlimmerTokenizer,
    last_entropy: ?f32 = null,

    /// Initializes a `SamplerBridge` over `opts` and `tok`.
    pub fn init(opts: common.GenerateOptions, tok: *const glimmer.GlimmerTokenizer) SamplerBridge {
        return .{
            .policy = .{
                .samp = sampler.Sampler.init(opts.sampling.seed),
                .params = opts.sampling,
                .json_mask = json_schema_mask.JsonSchemaMask.init(opts.json_schema, tok.special.eot, null),
                .compute_entropy = opts.include_entropy or !opts.sampling.isGreedy(),
                .think_close_id = tok.special.eom,
            },
            .tok = tok,
        };
    }

    /// Returns a `SampleHook` vtable pointing to `self`.
    pub fn asHook(self: *SamplerBridge) glimmer.serve_adapter.SampleHook {
        return .{
            .ctx = self,
            .sampleFn = sampleFn,
            .verifyDraftFullFn = verifyDraftFullFn,
            .needsHostLogitsFn = needsHostLogitsFn,
            .blocksTop1Fn = blocksTop1Fn,
            .triggersBoundaryFn = triggersBoundaryFn,
            .onCommittedFn = onCommittedFn,
            .pieceFn = pieceFn,
        };
    }

    fn castSelf(ctx: *anyopaque) *SamplerBridge {
        return @ptrCast(@alignCast(ctx));
    }

    fn vocabView(self: *const SamplerBridge) decode_policy.VocabView {
        return .{ .tekken = .{ .bytes = self.tok.base.vocab, .is_special = self.tok.is_special_table } };
    }

    fn sampleFn(ctx: *anyopaque, logits: []f32, pos: usize, in_thinking: bool) glimmer.serve_adapter.SampleOutcome {
        const s = castSelf(ctx);
        const r = s.policy.sampleLogits(logits, pos, s.vocabView(), in_thinking);
        if (std.math.isFinite(r.entropy)) s.last_entropy = r.entropy;
        return .{ .token = r.token, .entropy = r.entropy };
    }

    fn verifyDraftFullFn(
        ctx: *anyopaque,
        draft: *const glimmer.serve_adapter.DraftDist,
        logits: []f32,
        pos: usize,
        in_thinking: bool,
    ) glimmer.serve_adapter.VerifyOutcome {
        const s = castSelf(ctx);
        const sd: sampler.DraftDist = .{
            .token = draft.token,
            .token_prob = draft.token_prob,
            .len = draft.len,
            .ids = draft.ids,
            .probs = draft.probs,
        };
        const r = s.policy.verifyDraftDistLogits(&sd, logits, pos, s.vocabView(), in_thinking);
        if (std.math.isFinite(r.entropy)) s.last_entropy = r.entropy;
        return .{ .accepted = r.accepted, .token = r.token, .entropy = r.entropy };
    }

    fn needsHostLogitsFn(ctx: *anyopaque, in_thinking: bool) bool {
        return castSelf(ctx).policy.needsHostLogits(in_thinking);
    }

    fn blocksTop1Fn(ctx: *anyopaque, top1_tok: u32, in_thinking: bool) bool {
        return castSelf(ctx).policy.blocksTop1(top1_tok, in_thinking);
    }

    fn triggersBoundaryFn(ctx: *anyopaque, tok_id: u32, prev_t: bool, next_t: bool) bool {
        return castSelf(ctx).policy.triggersMtpBoundary(tok_id, prev_t, next_t);
    }

    fn onCommittedFn(ctx: *anyopaque, tok_id: u32, in_thinking: bool) void {
        const s = castSelf(ctx);
        s.policy.onCommitted(tok_id, s.tok.tokenBytes(tok_id), in_thinking);
    }

    fn pieceFn(ctx: *anyopaque, tok_id: u32) []const u8 {
        return castSelf(ctx).tok.tokenBytes(tok_id);
    }
};

/// Forwards prefill/decode progress callbacks into lock-free `MetricsStore`.
pub const LiveMetricsBridge = struct {
    ms: ?*metrics.MetricsStore,
    io: std.Io,

    /// Returns a `ProgressHook` vtable pointing to `self`.
    pub fn asHook(self: *LiveMetricsBridge) glimmer.serve_adapter.ProgressHook {
        return .{
            .ctx = self,
            .onPrefillStartFn = onP0,
            .onPrefillChunkFn = onPC,
            .onDecodeStartFn = onD0,
            .onDecodeTokenFn = onDT,
        };
    }

    fn onP0(ctx: *anyopaque, n: u32, c: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.beginPrefill(n, c, metrics.nowMs(s.io));
    }

    fn onPC(ctx: *anyopaque, d: u32, _: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.updatePrefill(d, metrics.nowMs(s.io));
    }

    fn onD0(ctx: *anyopaque) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.beginDecode(metrics.nowMs(s.io));
    }

    fn onDT(ctx: *anyopaque, g: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.updateDecode(g, metrics.nowMs(s.io));
    }
};

/// Streams ATEM chat channels (`to=self`, `to=user`, `to=<tool>`) or raw completion UTF-8
/// pieces (stop-matched) into a unified `llm_backend.StreamSink`.
pub const StreamDriver = struct {
    gpa: Allocator,
    tok: *const glimmer.GlimmerTokenizer,
    sink: ?llm_backend.StreamSink,
    is_chat: bool,
    parser: glimmer.AtemStreamParser,
    utf8_dec: tokenizer.StreamDecoder = .{},
    utf8_buf: std.ArrayList(u8) = .empty,
    stop_matcher: common.StopMatcher,
    loop_det: loop_detector.LoopDetector = .{},
    samp: ?*SamplerBridge = null,
    loop_hit: ?loop_detector.LoopMetrics = null,

    /// Releases stop-matcher, UTF-8 buffer, and ATEM stream parser state.
    pub fn deinit(self: *StreamDriver) void {
        self.stop_matcher.deinit(self.gpa);
        self.utf8_buf.deinit(self.gpa);
        self.parser.deinit();
    }

    /// Returns a `TokenSink` vtable pointing to `self`.
    pub fn asTokenSink(self: *StreamDriver) glimmer.serve_adapter.TokenSink {
        return .{ .ctx = self, .onTokenFn = onToken };
    }

    fn onReasoning(self: *StreamDriver, text: []const u8) anyerror!void {
        if (self.sink) |s| try s.emitDelta(.reasoning, text);
    }

    fn onContent(self: *StreamDriver, text: []const u8) anyerror!void {
        const ds: ?common.DeltaSink = if (self.sink) |s| s.asDeltaSink() else null;
        _ = try self.stop_matcher.push(self.gpa, .content, text, ds);
    }

    fn onToolCall(self: *StreamDriver, idx: u32, call: *const glimmer.chat.ParsedToolCall) anyerror!void {
        const s = self.sink orelse return;
        const tc: tool_call.ToolCall = .{
            .id = @constCast(call.id),
            .name = @constCast(call.name),
            .arguments = @constCast(call.arguments),
        };
        try s.emitToolCall(idx, &tc);
    }

    fn onToken(ctx: *anyopaque, tid: u32) glimmer.serve_adapter.Error!glimmer.serve_adapter.TokenAction {
        const self: *StreamDriver = @ptrCast(@alignCast(ctx));
        if (self.is_chat) {
            self.parser.feedToken(self.tok, tid, self, onReasoning, onContent, onToolCall) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else error.CallbackFailed;
        } else if (!self.tok.isSpecial(tid)) {
            self.utf8_buf.clearRetainingCapacity();
            try self.utf8_dec.push(self.tok.tokenBytes(tid), self.gpa, &self.utf8_buf);
            if (self.utf8_buf.items.len > 0) {
                self.onContent(self.utf8_buf.items) catch |err|
                    return if (err == error.OutOfMemory) error.OutOfMemory else error.CallbackFailed;
            }
        }
        if (self.stop_matcher.matched) return .stop;
        const step_ent: ?f32 = if (self.samp) |s| blk: {
            const v = s.last_entropy;
            s.last_entropy = null;
            break :blk v;
        } else null;
        if (self.loop_det.push(tid, step_ent)) |lm| {
            self.loop_hit = lm;
            return .stop;
        }
        return .cont;
    }

    /// Flushes any buffered UTF-8 bytes, pending ATEM tool calls, and stop-matcher tail.
    pub fn finish(self: *StreamDriver) anyerror!void {
        if (self.is_chat) {
            try self.parser.finish(self, onReasoning, onContent, onToolCall);
        } else {
            self.utf8_buf.clearRetainingCapacity();
            try self.utf8_dec.flush(self.gpa, &self.utf8_buf);
            if (self.utf8_buf.items.len > 0) try self.onContent(self.utf8_buf.items);
        }
        const ds: ?common.DeltaSink = if (self.sink) |s| s.asDeltaSink() else null;
        try self.stop_matcher.flush(ds);
    }
};

/// Converts OpenAI JSON messages + extracted text messages into `glimmer.chat.ChatMessage`s.
pub fn buildGlimmerMessages(
    ra: Allocator,
    raw: []const openai.MessageJson,
    ext: []const tokenizer.ChatMessage,
) Allocator.Error![]glimmer.chat.ChatMessage {
    const out = try ra.alloc(glimmer.chat.ChatMessage, raw.len);
    for (raw, 0..) |rm, i| {
        var tcs: []glimmer.chat.ToolCallInput = &.{};
        if (rm.tool_calls) |raw_tcs| if (raw_tcs.len > 0) {
            tcs = try ra.alloc(glimmer.chat.ToolCallInput, raw_tcs.len);
            for (raw_tcs, 0..) |rtc, ti| {
                const args_str: []const u8 = if (rtc.function.arguments) |av| switch (av) {
                    .string => |s| s,
                    else => try std.json.Stringify.valueAlloc(ra, av, .{}),
                } else "{}";
                tcs[ti] = .{ .id = rtc.id, .name = rtc.function.name, .arguments_json = args_str };
            }
        };
        out[i] = .{
            .role = rm.role,
            .content = if (i < ext.len) ext[i].content else "",
            .reasoning_content = rm.reasoning_content orelse "",
            .tool_calls = tcs,
            .tool_call_id = rm.tool_call_id,
            .name = rm.name,
            .parts = if (i < ext.len and ext[i].content_parts.len > 0) ext[i].content_parts else null,
        };
    }
    return out;
}
