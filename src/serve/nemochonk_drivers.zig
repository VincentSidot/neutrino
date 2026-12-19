//! Streaming token drivers, live metrics bridge, and sampler/mask adapter for
//! `NemoChonkBackend` (`#121`, `#130`, `#134`, `#143`).

const std = @import("std");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");
const common = @import("common.zig");
const sampler_mod = @import("sampler.zig");
const tool_call = @import("tool_call.zig");
const tool_mask_mod = @import("tool_mask.zig");
const json_schema_mask = @import("json_schema_mask.zig");
const metrics = @import("metrics.zig");
const llm_backend = @import("llm_backend.zig");

const Allocator = std.mem.Allocator;
const TekkenTokenizer = tokenizer.tekken.TekkenTokenizer;

fn tekkenPieceFn(ctx: *const anyopaque, id: u32) []const u8 {
    const tok: *const TekkenTokenizer = @ptrCast(@alignCast(ctx));
    if (id >= tok.vocab_size or tok.is_special[id]) return "";
    return tok.piece(id);
}

/// Bridges `Sampler`, `TekkenToolMask` (`#130`), and `JsonSchemaMask` (`#143`)
/// into `nemochonk.serve_adapter.SampleHook`.
pub const SamplerAdapter = struct {
    sampler: sampler_mod.Sampler,
    params: sampler_mod.Params,
    tok: *const TekkenTokenizer,
    tool_mask: tool_mask_mod.TekkenToolMask = .{},
    json_mask: json_schema_mask.JsonSchemaMask = .{},
    compute_entropy: bool = false,

    /// Returns a `SampleHook` vtable pointing to `self`.
    pub fn asHook(self: *SamplerAdapter) nemochonk.serve_adapter.SampleHook {
        return .{
            .ctx = self,
            .sampleFn = sampleFn,
            .sampleTopKFn = sampleTopKFn,
            .needsHostLogitsFn = needsHostLogitsFn,
            .blocksTop1Fn = blocksTop1Fn,
            .triggersBoundaryFn = triggersBoundaryFn,
            .onCommittedFn = onCommittedFn,
        };
    }

    fn castSelf(ctx: *anyopaque) *SamplerAdapter {
        return @ptrCast(@alignCast(ctx));
    }

    fn sampleTopKFn(ctx: *anyopaque, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?nemochonk.serve_adapter.SampleOutcome {
        const self = castSelf(ctx);
        if ((self.tool_mask.isEnabled() or self.json_mask.isEnabled()) and !in_thinking) return null;
        var ent: f32 = std.math.nan(f32);
        const tok = self.sampler.sampleFromTopK(ids, vals, self.params, pos, if (self.compute_entropy) &ent else null) orelse return null;
        return .{ .token = tok, .entropy = ent };
    }

    fn sampleFn(ctx: *anyopaque, logits: []f32, pos: usize, in_thinking: bool) nemochonk.serve_adapter.SampleOutcome {
        const self = castSelf(ctx);
        if (self.tool_mask.isEnabled() and !in_thinking) {
            self.tool_mask.applyMask(logits, self.tok.id_to_bytes, self.tok.is_special, in_thinking);
        }
        if (self.json_mask.isEnabled() and !in_thinking) {
            self.json_mask.applyMask(logits, tekkenPieceFn, self.tok, in_thinking);
        }
        if (self.compute_entropy) {
            const res = self.sampler.sampleAtWithEntropy(logits, self.params, pos);
            return .{ .token = res.token, .entropy = res.entropy };
        }
        return .{ .token = self.sampler.sampleAt(logits, self.params, pos) };
    }

    fn needsHostLogitsFn(ctx: *anyopaque, in_thinking: bool) bool {
        const self = castSelf(ctx);
        return self.tool_mask.needsHostLogits(in_thinking) or self.json_mask.needsHostLogits(in_thinking);
    }

    fn blocksTop1Fn(ctx: *anyopaque, top1_tok: u32, in_thinking: bool) bool {
        const self = castSelf(ctx);
        return self.tool_mask.blocksTop1(top1_tok, in_thinking) or self.json_mask.needsHostLogits(in_thinking);
    }

    fn triggersBoundaryFn(ctx: *anyopaque, tok_id: u32, in_thinking: bool) bool {
        const self = castSelf(ctx);
        if (self.json_mask.isEnabled() and tok_id == self.tok.think_close_id) return true;
        return self.tool_mask.triggersBoundary(tok_id, in_thinking);
    }

    fn onCommittedFn(ctx: *anyopaque, tok_id: u32, in_thinking: bool) void {
        const self = castSelf(ctx);
        const piece = self.tok.piece(tok_id);
        self.tool_mask.onToken(tok_id, piece, in_thinking);
        self.json_mask.onCommitted(tok_id, piece, in_thinking);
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
        return if (self.stop_matcher.matched) .stop else .cont;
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
        return if (self.stop_matcher.matched) .stop else .cont;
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
