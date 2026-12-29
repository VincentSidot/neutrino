//! Streaming token drivers and sampler adapter for `NemoChonkBackend` (`#121`, `#130`, `#134`, `#143`),
//! delegating shared sampler/metrics/loop plumbing to `backend_drivers.zig` (`#162`).

const std = @import("std");
const dflash = @import("dflash");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");
const common = @import("common.zig");
const decode_policy = @import("decode_policy.zig");
const tool_call = @import("tool_call.zig");
const llm_backend = @import("llm_backend.zig");
const loop_detector = @import("loop_detector.zig");
const backend_drivers = @import("backend_drivers.zig");

const Allocator = std.mem.Allocator;
const TekkenTokenizer = tokenizer.tekken.TekkenTokenizer;

const tekken_sampler_traits = struct {
    /// Enables GPU Top-64 shortlist sampling & verification callbacks.
    pub const supports_topk = true;
    /// Tekken does not require raw token piece callbacks in `SampleHook`.
    pub const supports_piece = false;

    /// Returns a `DecodePolicy` vocabulary view over `tok`.
    pub fn vocabView(tok: *const TekkenTokenizer) decode_policy.VocabView {
        return .{ .tekken = .{ .bytes = tok.id_to_bytes, .is_special = tok.is_special } };
    }

    /// Returns the raw byte piece for `tid`.
    pub fn piece(tok: *const TekkenTokenizer, tid: u32) []const u8 {
        return tok.piece(tid);
    }

    /// Encodes deterministic forced JSON bytes into `out` via stack FBA (zero heap allocs, `#197`).
    pub fn encodeForced(tok: *const TekkenTokenizer, bytes: []const u8, out: []u32) usize {
        if (bytes.len == 0 or out.len == 0) return 0;
        var fba_buf: [4096]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&fba_buf);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(fba.allocator());
        tok.encodeInto(fba.allocator(), bytes, &ids) catch return 0;
        const n = @min(ids.items.len, out.len);
        @memcpy(out[0..n], ids.items[0..n]);
        return n;
    }
};

/// Thin `SampleHook` bridge forwarding NemoChonk sampling & masking to shared `DecodePolicy` (`#130`, `#143`, `#162`).
pub const SamplerAdapter = backend_drivers.GenericSamplerBridge(TekkenTokenizer, tekken_sampler_traits);

/// Forwards prefill/decode progress callbacks into lock-free `MetricsStore` (`#134`, `#162`).
pub const LiveMetricsBridge = backend_drivers.LiveMetricsBridge;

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

    fn onToken(ctx: *anyopaque, tid: u32) dflash.serve_hooks.TokenSinkError!nemochonk.serve_adapter.TokenAction {
        const self: *ChatTokenDriver = @ptrCast(@alignCast(ctx));
        self.parser.feedToken(self.tok, tid, self, onReasoning, onContent, onToolCall) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.CallbackFailed,
        };
        return backend_drivers.postTokenCheck(
            self.stop_matcher.matched,
            &self.loop_det,
            &self.loop_hit,
            if (self.samp) |s| &s.last_entropy else null,
            tid,
        );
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

    fn onToken(ctx: *anyopaque, tid: u32) dflash.serve_hooks.TokenSinkError!nemochonk.serve_adapter.TokenAction {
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
        return backend_drivers.postTokenCheck(
            self.stop_matcher.matched,
            &self.loop_det,
            &self.loop_hit,
            if (self.samp) |s| &s.last_entropy else null,
            tid,
        );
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
