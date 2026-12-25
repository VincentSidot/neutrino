//! Streaming token driver and `DecodePolicy` sampler adapter for `GlimmerBackend`
//! (`#152`), delegating shared sampler/metrics/loop plumbing to `backend_drivers.zig` (`#162`).

const std = @import("std");
const dflash = @import("dflash");
const tokenizer = @import("tokenizer");
const glimmer = @import("glimmer");
const common = @import("common.zig");
const decode_policy = @import("decode_policy.zig");
const json_schema_mask = @import("json_schema_mask.zig");
const sampler = @import("sampler.zig");
const tool_call = @import("tool_call.zig");
const openai = @import("openai.zig");
const llm_backend = @import("llm_backend.zig");
const loop_detector = @import("loop_detector.zig");
const backend_drivers = @import("backend_drivers.zig");

const Allocator = std.mem.Allocator;

const glimmer_sampler_traits = struct {
    /// Glimmer runs full-vocab host logits verification rather than Top-64 GPU shortlist.
    pub const supports_topk = false;
    /// Exposes raw token pieces for `GlimmerThinkingTracker`.
    pub const supports_piece = true;

    /// Returns a `DecodePolicy` vocabulary view over `tok`.
    pub fn vocabView(tok: *const glimmer.GlimmerTokenizer) decode_policy.VocabView {
        return .{ .tekken = .{ .bytes = tok.base.vocab, .is_special = tok.is_special_table } };
    }

    /// Returns the raw byte piece for `tid`.
    pub fn piece(tok: *const glimmer.GlimmerTokenizer, tid: u32) []const u8 {
        return tok.tokenBytes(tid);
    }
};

/// Thin `SampleHook` bridge forwarding Muse-Glimmer sampling & JSON schema masking to `DecodePolicy` (`#162`).
pub const SamplerBridge = backend_drivers.GenericSamplerBridge(glimmer.GlimmerTokenizer, glimmer_sampler_traits);

/// Initializes a `SamplerBridge` configured for `GlimmerBackend` (`#152`, `#162`).
pub fn initGlimmerSampler(opts: common.GenerateOptions, tok: *const glimmer.GlimmerTokenizer) SamplerBridge {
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

/// Forwards prefill/decode progress callbacks into lock-free `MetricsStore` (`#162`).
pub const LiveMetricsBridge = backend_drivers.LiveMetricsBridge;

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

    fn onToken(ctx: *anyopaque, tid: u32) dflash.serve_hooks.TokenSinkError!glimmer.serve_adapter.TokenAction {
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
        return backend_drivers.postTokenCheck(
            self.stop_matcher.matched,
            &self.loop_det,
            &self.loop_hit,
            if (self.samp) |s| &s.last_entropy else null,
            tid,
        );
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
                const args_str = try backend_drivers.stringifyToolCallArgs(ra, rtc.function.arguments);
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
