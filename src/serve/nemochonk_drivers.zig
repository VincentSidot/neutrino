//! Streaming token drivers, live metrics bridge, and sampler/mask adapter for
//! `NemoChonkBackend` (`#121`, `#130`, `#134`, `#143`).

const std = @import("std");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");
const common = @import("common.zig");
const decode_policy = @import("decode_policy.zig");
const sampler = @import("sampler.zig");
const tool_call = @import("tool_call.zig");
const metrics = @import("metrics.zig");
const llm_backend = @import("llm_backend.zig");
const loop_detector = @import("loop_detector.zig");

const Allocator = std.mem.Allocator;
const TekkenTokenizer = tokenizer.tekken.TekkenTokenizer;

/// Thin `SampleHook` bridge forwarding NemoChonk sampling & masking to shared `DecodePolicy` (`#130`, `#143`).
pub const SamplerAdapter = struct {
    policy: decode_policy.DecodePolicy,
    tok: *const TekkenTokenizer,
    last_entropy: ?f32 = null,

    /// Returns a `SampleHook` vtable pointing to `self`.
    pub fn asHook(self: *SamplerAdapter) nemochonk.serve_adapter.SampleHook {
        return .{
            .ctx = self,
            .sampleFn = sampleFn,
            .sampleTopKFn = sampleTopKFn,
            .sampleDraftTopKFn = sampleDraftTopKFn,
            .verifyDraftTopKFn = verifyDraftTopKFn,
            .verifyDraftFullFn = verifyDraftFullFn,
            .needsHostLogitsFn = needsHostLogitsFn,
            .blocksTop1Fn = blocksTop1Fn,
            .triggersBoundaryFn = triggersBoundaryFn,
            .onCommittedFn = onCommittedFn,
        };
    }

    fn castSelf(ctx: *anyopaque) *SamplerAdapter {
        return @ptrCast(@alignCast(ctx));
    }

    fn vocabView(self: *const SamplerAdapter) decode_policy.VocabView {
        return .{ .tekken = .{ .bytes = self.tok.id_to_bytes, .is_special = self.tok.is_special } };
    }

    fn toAdapterDraft(d: sampler.DraftDist) nemochonk.serve_adapter.DraftDist {
        return .{
            .token = d.token,
            .token_prob = d.token_prob,
            .len = d.len,
            .ids = d.ids,
            .probs = d.probs,
        };
    }

    fn fromAdapterDraft(d: *const nemochonk.serve_adapter.DraftDist) sampler.DraftDist {
        return .{
            .token = d.token,
            .token_prob = d.token_prob,
            .len = d.len,
            .ids = d.ids,
            .probs = d.probs,
        };
    }

    fn sampleDraftTopKFn(ctx: *anyopaque, ids: []const u32, vals: []const f32, pos: usize) nemochonk.serve_adapter.DraftDist {
        return toAdapterDraft(castSelf(ctx).policy.sampleDraftTopK(ids, vals, pos));
    }

    fn verifyDraftTopKFn(
        ctx: *anyopaque,
        draft: *const nemochonk.serve_adapter.DraftDist,
        ids: []const u32,
        vals: []const f32,
        pos: usize,
        in_thinking: bool,
    ) ?nemochonk.serve_adapter.VerifyOutcome {
        const self = castSelf(ctx);
        const d = fromAdapterDraft(draft);
        const res = self.policy.verifyDraftDistTopK(&d, ids, vals, pos, in_thinking) orelse return null;
        if (std.math.isFinite(res.entropy)) self.last_entropy = res.entropy;
        return .{ .accepted = res.accepted, .token = res.token, .entropy = res.entropy };
    }

    fn verifyDraftFullFn(
        ctx: *anyopaque,
        draft: *const nemochonk.serve_adapter.DraftDist,
        logits: []f32,
        pos: usize,
        in_thinking: bool,
    ) nemochonk.serve_adapter.VerifyOutcome {
        const self = castSelf(ctx);
        const d = fromAdapterDraft(draft);
        const res = self.policy.verifyDraftDistLogits(&d, logits, pos, self.vocabView(), in_thinking);
        if (std.math.isFinite(res.entropy)) self.last_entropy = res.entropy;
        return .{ .accepted = res.accepted, .token = res.token, .entropy = res.entropy };
    }

    fn sampleTopKFn(ctx: *anyopaque, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?nemochonk.serve_adapter.SampleOutcome {
        const self = castSelf(ctx);
        const res = self.policy.sampleTopK(ids, vals, pos, in_thinking) orelse return null;
        if (std.math.isFinite(res.entropy)) self.last_entropy = res.entropy;
        return .{ .token = res.token, .entropy = res.entropy };
    }

    fn sampleFn(ctx: *anyopaque, logits: []f32, pos: usize, in_thinking: bool) nemochonk.serve_adapter.SampleOutcome {
        const self = castSelf(ctx);
        const res = self.policy.sampleLogits(logits, pos, self.vocabView(), in_thinking);
        if (std.math.isFinite(res.entropy)) self.last_entropy = res.entropy;
        return .{ .token = res.token, .entropy = res.entropy };
    }

    fn needsHostLogitsFn(ctx: *anyopaque, in_thinking: bool) bool {
        return castSelf(ctx).policy.needsHostLogits(in_thinking);
    }

    fn blocksTop1Fn(ctx: *anyopaque, top1_tok: u32, in_thinking: bool) bool {
        return castSelf(ctx).policy.blocksTop1(top1_tok, in_thinking);
    }

    fn triggersBoundaryFn(ctx: *anyopaque, tok_id: u32, in_thinking: bool) bool {
        const self = castSelf(ctx);
        const next_thinking = if (tok_id == self.tok.think_close_id) false else if (tok_id == self.tok.think_open_id) true else in_thinking;
        return self.policy.triggersMtpBoundary(tok_id, in_thinking, next_thinking);
    }

    fn onCommittedFn(ctx: *anyopaque, tok_id: u32, in_thinking: bool) void {
        const self = castSelf(ctx);
        self.policy.onCommitted(tok_id, self.tok.piece(tok_id), in_thinking);
    }
};

/// Forwards prefill/decode progress callbacks into lock-free `MetricsStore` (`#134`).
pub const LiveMetricsBridge = struct {
    ms: ?*metrics.MetricsStore,
    io: std.Io,

    /// Returns a `ProgressHook` vtable pointing to `self`.
    pub fn asHook(self: *LiveMetricsBridge) nemochonk.serve_adapter.ProgressHook {
        return .{
            .ctx = self,
            .onPrefillStartFn = onPrefillStart,
            .onPrefillChunkFn = onPrefillChunk,
            .onDecodeStartFn = onDecodeStart,
            .onDecodeTokenFn = onDecodeToken,
        };
    }

    fn onPrefillStart(ctx: *anyopaque, total_new: u32, cached: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.beginPrefill(total_new, cached, metrics.nowMs(s.io));
    }

    fn onPrefillChunk(ctx: *anyopaque, done: u32, _: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.updatePrefill(done, metrics.nowMs(s.io));
    }

    fn onDecodeStart(ctx: *anyopaque) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.beginDecode(metrics.nowMs(s.io));
    }

    fn onDecodeToken(ctx: *anyopaque, gen: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.updateDecode(gen, metrics.nowMs(s.io));
    }
};

/// Streams Tekken v15 `[THINK]`, content (stop-matched), and `[TOOL_CALLS]` directly
/// into a unified `llm_backend.StreamSink` (serving both SSE and non-streaming JSON).
pub const ChatTokenDriver = struct {
    gpa: Allocator,
    tok: *const TekkenTokenizer,
    sink: ?llm_backend.StreamSink,
    parser: tokenizer.tekken.StreamParser,
    stop_matcher: common.StopMatcher,
    loop_det: loop_detector.LoopDetector = .{},
    samp: ?*SamplerAdapter = null,
    loop_hit: ?loop_detector.LoopMetrics = null,

    /// Releases stop-matcher and stream parser buffers.
    pub fn deinit(self: *ChatTokenDriver) void {
        self.stop_matcher.deinit(self.gpa);
        self.parser.deinit();
    }

    /// Returns a `TokenSink` vtable pointing to `self`.
    pub fn asTokenSink(self: *ChatTokenDriver) nemochonk.serve_adapter.TokenSink {
        return .{ .ctx = self, .onTokenFn = onToken };
    }

    fn onReasoning(self: *ChatTokenDriver, text: []const u8) anyerror!void {
        if (self.sink) |s| try s.emitDelta(.reasoning, text);
    }

    fn onContent(self: *ChatTokenDriver, text: []const u8) anyerror!void {
        const delta_sink: ?common.DeltaSink = if (self.sink) |s| s.asDeltaSink() else null;
        _ = try self.stop_matcher.push(self.gpa, .content, text, delta_sink);
    }

    fn onToolCall(self: *ChatTokenDriver, idx: u32, call: *const tokenizer.tekken.ParsedToolCall) anyerror!void {
        const s = self.sink orelse return;
        const tc: tool_call.ToolCall = .{
            .id = call.id,
            .name = call.name,
            .arguments = call.arguments,
        };
        try s.emitToolCall(idx, &tc);
    }

    fn onToken(ctx: *anyopaque, tid: u32) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.TokenAction {
        const self: *ChatTokenDriver = @ptrCast(@alignCast(ctx));
        self.parser.feedToken(self.tok, tid, self, onReasoning, onContent, onToolCall) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.CallbackFailed,
        };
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

    /// Flushes any buffered UTF-8 bytes or pending tool-call state at end of generation.
    pub fn finish(self: *ChatTokenDriver) anyerror!void {
        try self.parser.finish(self, onReasoning, onContent, onToolCall);
        const delta_sink: ?common.DeltaSink = if (self.sink) |s| s.asDeltaSink() else null;
        try self.stop_matcher.flush(delta_sink);
    }
};

/// Streams raw Tekken UTF-8 pieces (skipping special tokens, stop-matched) into
/// a unified `llm_backend.StreamSink` for `/v1/completions`.
pub const CompletionTokenDriver = struct {
    gpa: Allocator,
    tok: *const TekkenTokenizer,
    sink: ?llm_backend.StreamSink,
    utf8_dec: tokenizer.tekken.Utf8StreamDecoder = .{},
    utf8_buf: std.ArrayList(u8) = .empty,
    stop_matcher: common.StopMatcher,
    loop_det: loop_detector.LoopDetector = .{},
    samp: ?*SamplerAdapter = null,
    loop_hit: ?loop_detector.LoopMetrics = null,

    /// Releases stop-matcher and UTF-8 scratch buffers.
    pub fn deinit(self: *CompletionTokenDriver) void {
        self.stop_matcher.deinit(self.gpa);
        self.utf8_buf.deinit(self.gpa);
    }

    /// Returns a `TokenSink` vtable pointing to `self`.
    pub fn asTokenSink(self: *CompletionTokenDriver) nemochonk.serve_adapter.TokenSink {
        return .{ .ctx = self, .onTokenFn = onToken };
    }

    fn onToken(ctx: *anyopaque, tid: u32) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.TokenAction {
        const self: *CompletionTokenDriver = @ptrCast(@alignCast(ctx));
        if (tid >= self.tok.vocab_size or self.tok.is_special[tid]) return .cont;
        self.utf8_buf.clearRetainingCapacity();
        try self.utf8_dec.push(self.gpa, self.tok.piece(tid), &self.utf8_buf);
        if (self.utf8_buf.items.len > 0) {
            const delta_sink: ?common.DeltaSink = if (self.sink) |s| s.asDeltaSink() else null;
            _ = self.stop_matcher.push(self.gpa, .content, self.utf8_buf.items, delta_sink) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.CallbackFailed,
            };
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

    /// Flushes any buffered UTF-8 bytes or stop-matcher tail at end of generation.
    pub fn finish(self: *CompletionTokenDriver) anyerror!void {
        const delta_sink: ?common.DeltaSink = if (self.sink) |s| s.asDeltaSink() else null;
        self.utf8_buf.clearRetainingCapacity();
        try self.utf8_dec.flush(self.gpa, &self.utf8_buf);
        if (self.utf8_buf.items.len > 0) {
            _ = try self.stop_matcher.push(self.gpa, .content, self.utf8_buf.items, delta_sink);
        }
        try self.stop_matcher.flush(delta_sink);
    }
};
