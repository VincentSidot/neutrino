//! Shared serving primitives reused across single-client (`session.zig`) and
//! multi-client (`scheduler.zig`) backends: generation options/stats, streaming
//! stop-sequence matching, host PLE table lookup, O(1) prompt-lookup n-gram
//! indexing, CUDA graph size ladders, and GGUF weight-arena loading.

const std = @import("std");
const log = std.log.scoped(.serve);
const cuda = @import("cuda");
const l3_cache = @import("l3_cache");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const tokenizer = @import("tokenizer");
const sampler = @import("sampler.zig");
const page_cache = @import("page_cache.zig");
const tool_mask = @import("tool_mask.zig");
const loop_detector = @import("loop_detector.zig");

const Allocator = std.mem.Allocator;

/// Explicit termination cause (`choices[0].stop_reason`, `#156`).
pub const StopReason = loop_detector.StopReason;
/// Diagnostic metrics captured when a streaming repetition loop triggers (`#156`).
pub const LoopMetrics = loop_detector.LoopMetrics;

/// Base errors shared by `DefaultSession` and `ContinuousScheduler`.
pub const Error = error{
    OutOfMemory,
    VramLimitExceeded,
    EmptyPrompt,
    ContextExceeded,
    ImageCountMismatch,
    InvalidPleShardPath,
    CallbackFailed,
} || cuda.Error || engine.Error || weights.gguf.ParseFileError || weights.gguf.VerifyError || weights.arena.ReadFromHeaderWithLoraError || weights.ple.ConfigError || weights.ple.OpenError || weights.ple.ReadError || tokenizer.Error || std.Io.File.OpenError || std.Io.File.ReadPositionalError || std.Io.File.StatError;

/// Optional load-time LoRA adapter specification passed to `loadWeightsArenaWithLora` (`#153`).
pub const LoraLoadOptions = struct {
    path: ?[]const u8 = null,
    scale: f32 = 1.0,
    mode: weights.lora.ApplyMode = .auto,
    /// Optional byte-level weight-loading progress hook (`#188`).
    load_progress: ?weights.arena.ByteProgressHook = null,
};

/// Stream channel for emitted text deltas.
pub const DeltaKind = enum {
    reasoning,
    content,
};

/// Reason generation terminated.
pub const FinishReason = enum {
    stop,
    length,

    /// OpenAI API string representation.
    pub fn asStr(self: FinishReason) []const u8 {
        return switch (self) {
            .stop => "stop",
            .length => "length",
        };
    }
};

/// Per-request generation parameters.
pub const GenerateOptions = struct {
    max_tokens: u32 = 1024,
    sampling: sampler.Params = .{},
    reasoning_effort: tokenizer.ReasoningEffort = .off,
    /// Stop MTP drafting early when `top1 - top2` logit margin drops below this
    /// threshold (`null` drafts a fixed `max_rows - 1` tokens).
    margin_thresh: ?f32 = 2.5,
    /// Prompt-lookup n-gram length (`0` disables CPU n-gram drafting).
    prompt_lookup_n: u32 = 4,
    /// Optional UTF-8 stop sequences applied to the `.content` channel.
    stop_sequences: []const []const u8 = &.{},
    /// L2/L3 prefix cache persistence & eviction policy (`#69`: `.normal`, `.ephemeral`, `.pin`).
    cache_policy: page_cache.CachePolicy = .normal,
    /// Optional owner namespace hash (`0` = default) for `/v1/cache/*` lifecycle control (`#69`).
    cache_namespace_hash: u64 = 0,
    /// Hard opt-out of L3 NVMe reads/writes while keeping VRAM/L2 RAM prefix speed (`--private`, `#160`).
    no_disk_cache: bool = false,
    /// Optional L3 `KeyRing` key ID (`#160`; e.g. `"vault:..."`). Never falls back to cleartext when locked.
    kv_key_id: ?[]const u8 = null,
    /// When `true` and `kv_key_id` is locked/missing, reject request with `423 Locked` (`#160`).
    kv_key_strict: bool = false,
    /// Dynamic tool-calling mode enforced in the sampler without altering the prompt (`#70`).
    tool_mode: tool_mask.ToolMode = .auto,
    /// Optional subset of tool names permitted inside `<tool_call><function=<name>>` (`#70`).
    allowed_tools: []const []const u8 = &.{},
    /// Optional pair of vocabulary token IDs whose raw logits are captured on the
    /// first decode step (`#113` 1-pass VQAScore). `null` keeps the fast GPU-only
    /// `top1` path untouched with zero extra D2H traffic.
    probe_logit_ids: ?[2]u32 = null,
    /// Optional 3-way logit probe `[allow_id, deny_id, uncertain_id]` captured on step 0 (`POST /v1/judge`, `#141`).
    probe_logit_ids3: ?[3]u32 = null,
    /// Optional cooperative per-request cancellation flag (`X-Request-Id` + `POST /v1/cancel`, `#141`).
    cancel_flag: ?*const std.atomic.Value(bool) = null,
    /// Optional compiled JSON Schema enforced at sampler level with zero KV invalidation (`#143`).
    json_schema: ?@import("json_schema_mask.zig").CompiledSchema = null,
    /// Optional mid-generation cap on emitted thinking tokens (`#110`).
    /// When non-null and `> 0` while `in_thinking == true`, reaching the cap
    /// cleanly force-emits `</think>` on the next decode step and flips
    /// `in_thinking = false` so the model immediately produces its answer or tool call.
    /// `null` keeps the decode fast path untouched with zero overhead.
    thinking_budget_tokens: ?u32 = null,
    /// When `true`, forces a host-side top-k Shannon entropy read on decode step 0
    /// even for greedy (`temperature == 0`) requests (`#110`). Stochastic requests
    /// already compute entropy for free from host logits already read for sampling.
    include_entropy: bool = false,
    /// When `true`, captures the step-0 post-final-norm residual vector `result_norm`
    /// (`f32[d_model]`) for linear-probe research (`#115`). Zero overhead when `false`.
    include_hidden_state: bool = false,
    /// Opt-in training-free LaTER latent exploration steps before explicit CoT (`#99`).
    /// `0` disables completely with zero overhead.
    latent_steps: u32 = 0,
    /// Top-K logits mixed into each continuous soft embedding (`#99`).
    latent_top_k: u32 = 16,
    /// Softmax temperature for LaTER soft embeddings (`#99`).
    latent_temp: f32 = 1.0,
    /// Minimum top-K entropy (nats) to continue LaTER latent steps (`#99`; `0.0` = no early exit on subword confidence).
    latent_min_entropy: f32 = 0.0,
    /// Stop-token probability threshold (`</think>` / `eos`) to switch to explicit CoT (`#99`).
    latent_stop_prob: f32 = 0.5,
    /// Enable zero-alloc streaming repetition-loop detector (`#156`; `true` by default on chat).
    loop_detection: bool = true,
};

/// Timing and acceptance statistics returned after `generate`.
pub const GenerateStats = struct {
    prompt_tokens: u32 = 0,
    /// Number of leading prompt tokens reused from live state or prefix cache (`#11`).
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    /// Number of reasoning tokens emitted inside `<think>...</think>` (`#110`).
    thinking_tokens: u32 = 0,
    ttft_ms: f64 = 0,
    prompt_per_second: f64 = 0,
    decode_ms: f64 = 0,
    tok_per_sec: f64 = 0,
    mtp_drafted: u32 = 0,
    mtp_accepted: u32 = 0,
    finish_reason: FinishReason = .stop,
    /// Explicit machine-readable stop reason (`choices[0].stop_reason`, `#156`).
    stop_reason: StopReason = .eos,
    /// True when `thinking_budget_tokens` force-closed the thinking block (`#156`).
    thinking_budget_hit: bool = false,
    /// Diagnostic metrics populated when `stop_reason == .repetition_loop` (`#156`).
    loop_metrics: ?LoopMetrics = null,
    /// Raw logits for `opts.probe_logit_ids` captured on the first decode step (`#113`).
    probe_logits: ?[2]f32 = null,
    /// Raw 3-way logits for `opts.probe_logit_ids3` captured on step 0 (`POST /v1/judge`, `#141`).
    probe_logits3: ?[3]f32 = null,
    /// Top-k raw-logit Shannon entropy (in nats) of decode step 0 (`#110`), or `null`
    /// when step 0 ran on the 0-copy GPU `top1` fast path without host logits.
    first_step_entropy: ?f32 = null,
    /// Mean top-k raw-logit Shannon entropy (in nats) across decode steps with host logits (`#110`).
    mean_entropy: ?f32 = null,
    /// Optional owned step-0 `result_norm` hidden vector (`f32[d_model]`, `#115`). Caller frees.
    hidden_state: ?[]f32 = null,
    /// Number of continuous LaTER latent exploration steps executed (`#99`).
    latent_steps_used: u32 = 0,
};

/// Token transition event reported by `ThinkingBudget.onToken` (`#110`).
pub const ThinkingEvent = enum {
    entered_thinking,
    exited_thinking,
    reasoning_token,
    content_token,
};

/// Returns `true` when generation starts inside `<think>...</think>` based on
/// `reasoning_effort` or a prompt suffix ending with `<think>` / `<think>\n` (`#110`).
pub fn promptStartsInThinking(
    effort: tokenizer.ReasoningEffort,
    budget: ?u32,
    prompt_tokens: []const u32,
    think_start_id: ?u32,
    think_end_id: ?u32,
) bool {
    if (effort != .off) return true;
    const b = budget orelse return false;
    if (b == 0) return false;
    const ts = think_start_id orelse return false;
    const scan_len = @min(prompt_tokens.len, 4);
    var i: usize = prompt_tokens.len;
    const stop_at = prompt_tokens.len - scan_len;
    while (i > stop_at) {
        i -= 1;
        const tid = prompt_tokens[i];
        if (think_end_id) |te| {
            if (tid == te) return false;
        }
        if (tid == ts) return true;
    }
    return false;
}

/// Per-request mid-generation thinking budget state machine (`#110`).
/// Tracks `in_thinking` and emitted reasoning tokens, caps MTP draft length so
/// speculative steps never overshoot `budget`, and signals when to force-emit
/// `</think>` on the next decode step. Zero overhead when `budget == null`.
pub const ThinkingBudget = struct {
    budget: ?u32 = null,
    emitted: u32 = 0,
    in_thinking: bool = false,

    /// Initializes the state machine for a newly submitted request.
    pub fn init(
        effort: tokenizer.ReasoningEffort,
        budget: ?u32,
        prompt_tokens: []const u32,
        think_start_id: ?u32,
        think_end_id: ?u32,
    ) ThinkingBudget {
        const eff_budget: ?u32 = if (budget) |b| (if (b > 0) b else null) else null;
        return .{
            .budget = eff_budget,
            .emitted = 0,
            .in_thinking = promptStartsInThinking(effort, eff_budget, prompt_tokens, think_start_id, think_end_id),
        };
    }

    /// Returns remaining thinking tokens before forced `</think>`, or `null` when
    /// no budget is actively gating generation.
    pub fn remaining(self: ThinkingBudget, think_end_id: ?u32) ?u32 {
        if (!self.in_thinking or think_end_id == null) return null;
        const b = self.budget orelse return null;
        return if (b > self.emitted) b - self.emitted else 0;
    }

    /// True when the next decode step must force-emit `think_end_id` (`</think>`).
    pub fn shouldForceClose(self: ThinkingBudget, think_end_id: ?u32) bool {
        const rem = self.remaining(think_end_id) orelse return false;
        return rem == 0;
    }

    /// Caps speculative draft count `max_k` so `1 + draft_k` emitted tokens can
    /// never overshoot `budget` while `in_thinking == true`.
    pub fn maxDraftTokens(self: ThinkingBudget, think_end_id: ?u32, max_k: u32) u32 {
        const rem = self.remaining(think_end_id) orelse return max_k;
        if (rem <= 1) return 0;
        return @min(max_k, rem - 1);
    }

    /// Advances thinking state for emitted `tok_id` and returns its channel event.
    pub fn onToken(self: *ThinkingBudget, tok_id: u32, think_start_id: ?u32, think_end_id: ?u32) ThinkingEvent {
        if (think_start_id) |ts| {
            if (tok_id == ts) {
                self.in_thinking = true;
                return .entered_thinking;
            }
        }
        if (think_end_id) |te| {
            if (tok_id == te) {
                self.in_thinking = false;
                return .exited_thinking;
            }
        }
        if (self.in_thinking) {
            self.emitted += 1;
            return .reasoning_token;
        }
        return .content_token;
    }
};

/// Callback interface receiving UTF-8 text deltas during streaming generation.
pub const DeltaSink = struct {
    ctx: *anyopaque,
    emitFn: *const fn (ctx: *anyopaque, kind: DeltaKind, text: []const u8) Error!void,

    /// Delivers a UTF-8 delta slice to the sink.
    pub fn emit(self: DeltaSink, kind: DeltaKind, text: []const u8) Error!void {
        if (text.len == 0) return;
        return self.emitFn(self.ctx, kind, text);
    }
};

/// Streaming stop-sequence matcher for the `.content` channel.
/// Buffers only the shortest trailing suffix that could be a prefix of any stop
/// sequence (zero streaming lag when no stop prefix is active), suppresses the
/// matched sequence and any following bytes, and flushes cleanly at EOS.
pub const StopMatcher = struct {
    stops: []const []const u8,
    pending: std.ArrayList(u8) = .empty,
    matched: bool = false,

    /// Creates a matcher watching `stops` (empty strings are ignored).
    pub fn init(stops: []const []const u8) StopMatcher {
        return .{ .stops = stops };
    }

    /// Releases the internal lookahead buffer.
    pub fn deinit(self: *StopMatcher, gpa: Allocator) void {
        self.pending.deinit(gpa);
    }

    /// Feeds `chunk` on `kind`, emitting guaranteed-safe text to `sink`.
    /// Returns `true` once any stop sequence has matched.
    pub fn push(
        self: *StopMatcher,
        gpa: Allocator,
        kind: DeltaKind,
        chunk: []const u8,
        sink: ?DeltaSink,
    ) Error!bool {
        if (self.matched) return true;
        if (chunk.len == 0) return false;
        if (kind != .content or !self.hasActiveStop()) {
            if (sink) |s| try s.emit(kind, chunk);
            return false;
        }
        try self.pending.appendSlice(gpa, chunk);
        if (self.earliestMatch()) |idx| {
            self.matched = true;
            if (idx > 0) {
                if (sink) |s| try s.emit(.content, self.pending.items[0..idx]);
            }
            self.pending.clearRetainingCapacity();
            return true;
        }
        const hold = self.longestPendingPrefix();
        const safe_len = self.pending.items.len - hold;
        if (safe_len > 0) {
            if (sink) |s| try s.emit(.content, self.pending.items[0..safe_len]);
            if (hold > 0) {
                std.mem.copyForwards(u8, self.pending.items[0..hold], self.pending.items[safe_len..]);
            }
            self.pending.shrinkRetainingCapacity(hold);
        }
        return false;
    }

    /// Emits any buffered non-matching lookahead bytes at end of generation.
    pub fn flush(self: *StopMatcher, sink: ?DeltaSink) Error!void {
        if (self.matched or self.pending.items.len == 0) return;
        if (sink) |s| try s.emit(.content, self.pending.items);
        self.pending.clearRetainingCapacity();
    }

    fn hasActiveStop(self: *const StopMatcher) bool {
        for (self.stops) |s| {
            if (s.len > 0) return true;
        }
        return false;
    }

    fn earliestMatch(self: *const StopMatcher) ?usize {
        var best: ?usize = null;
        for (self.stops) |pat| {
            if (pat.len == 0) continue;
            if (std.mem.find(u8, self.pending.items, pat)) |pos| {
                if (best == null or pos < best.?) best = pos;
            }
        }
        return best;
    }

    fn longestPendingPrefix(self: *const StopMatcher) usize {
        const buf = self.pending.items;
        var longest: usize = 0;
        for (self.stops) |pat| {
            if (pat.len <= 1) continue;
            const max_k = @min(buf.len, pat.len - 1);
            var k = max_k;
            while (k > longest) : (k -= 1) {
                if (std.mem.eql(u8, buf[buf.len - k ..], pat[0..k])) {
                    longest = k;
                    break;
                }
            }
        }
        return longest;
    }
};

/// Parsed llama.cpp split GGUF filename (`<prefix>-<index>-of-<total>.gguf`).
pub const SplitSuffix = struct {
    prefix: []const u8,
    index: u32,
    total: u32,
};

/// Parses a standard llama.cpp split suffix (`-00001-of-00002.gguf`,
/// `-00001-of-00003.gguf`, etc.), returning `null` for non-split paths.
pub fn parseSplitSuffix(path: []const u8) ?SplitSuffix {
    const ext = ".gguf";
    const of_sep = "-of-";
    // Minimum suffix: "-00001-of-00002.gguf" (20 bytes).
    if (path.len <= 1 + 5 + of_sep.len + 5 + ext.len) return null;
    if (!std.mem.endsWith(u8, path, ext)) return null;
    const total_start = path.len - ext.len - 5;
    const of_start = total_start - of_sep.len;
    if (!std.mem.eql(u8, path[of_start..total_start], of_sep)) return null;
    const idx_start = of_start - 5;
    if (path[idx_start - 1] != '-') return null;
    const index = std.fmt.parseInt(u32, path[idx_start..of_start], 10) catch return null;
    const total = std.fmt.parseInt(u32, path[total_start .. path.len - ext.len], 10) catch return null;
    if (index == 0 or total < 2 or index > total) return null;
    return .{
        .prefix = path[0 .. idx_start - 1],
        .index = index,
        .total = total,
    };
}

/// Host-backed Per-Layer Embedding (PLE / Engram) shard table lookup helper.
pub const PleSource = struct {
    cfg: weights.ple.Config,
    table: weights.ple.Table,
    rows: [weights.ple.max_heads]u32 = @splat(0),
    values: []f32,

    const ple_tensor_name = "per_layer_token_embd.weight";

    /// Opens the PLE table associated with `model_path` (either embedded inside
    /// `model_path` or in a companion `-0000X-of-0000N.gguf` shard).
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        header: *const weights.gguf.Header,
        model_path: []const u8,
        mode: weights.ple.Mode,
    ) Error!PleSource {
        return openWithPath(gpa, io, header, model_path, null, mode);
    }

    /// Opens the PLE table with an optional explicit `ple_path` override:
    /// 1. `ple_path` if provided (`--ple-path`),
    /// 2. `model_path` itself if `per_layer_token_embd.weight` is embedded in
    ///    the main GGUF (single-file GGUF),
    /// 3. any companion shard `2..N` of a split `-00001-of-0000N.gguf` set that
    ///    contains `per_layer_token_embd.weight`.
    pub fn openWithPath(
        gpa: Allocator,
        io: std.Io,
        header: *const weights.gguf.Header,
        model_path: []const u8,
        ple_path: ?[]const u8,
        mode: weights.ple.Mode,
    ) Error!PleSource {
        const cfg = try weights.ple.Config.fromHeader(header);

        var table = if (ple_path) |explicit_path|
            try weights.ple.Table.openWithMode(gpa, io, .cwd(), explicit_path, ple_tensor_name, mode)
        else if (header.findTensor(ple_tensor_name) != null)
            try weights.ple.Table.openWithMode(gpa, io, .cwd(), model_path, ple_tensor_name, mode)
        else blk: {
            const split = parseSplitSuffix(model_path) orelse return error.InvalidPleShardPath;
            var found: ?weights.ple.Table = null;
            var last_err: ?Error = null;
            var shard_idx: u32 = 1;
            while (shard_idx <= split.total) : (shard_idx += 1) {
                if (shard_idx == split.index) continue;
                const candidate = try gpa.print(
                    "{s}-{d:0>5}-of-{d:0>5}.gguf",
                    .{ split.prefix, shard_idx, split.total },
                );
                defer gpa.free(candidate);
                if (weights.ple.Table.openWithMode(gpa, io, .cwd(), candidate, ple_tensor_name, mode)) |tbl| {
                    found = tbl;
                    break;
                } else |err| switch (err) {
                    error.MissingTensor => last_err = err,
                    else => return err,
                }
            }
            break :blk found orelse return last_err orelse error.MissingTensor;
        };
        errdefer table.close(io);
        const values = try gpa.alloc(f32, cfg.totalWidth());
        return .{ .cfg = cfg, .table = table, .values = values };
    }

    /// Closes the underlying PLE table and releases the gather buffer.
    pub fn deinit(self: *PleSource, gpa: Allocator, io: std.Io) void {
        self.table.close(io);
        gpa.free(self.values);
    }

    /// Gathers the host PLE embedding vector for `token_ids[pos]`.
    pub fn gather(self: *PleSource, io: std.Io, token_ids: []const u32, pos: usize) Error![]const f32 {
        const heads = self.cfg.headCount();
        self.cfg.hashRows(token_ids, pos, self.rows[0..heads]);
        try self.table.gather(io, self.rows[0..heads], self.values);
        return self.values;
    }
};

/// Computes the descending power-of-two CUDA graph batch-size ladder from `cap`
/// down to `>= 32` and `> max_rows`.
pub fn computeGraphSizes(comptime cap: u32, comptime max_rows: u32) []const u32 {
    comptime {
        var sizes: [8]u32 = undefined;
        var count: usize = 0;
        var s: u32 = cap;
        while (s >= 32 and s > max_rows and count < sizes.len) : (s /= 2) {
            sizes[count] = s;
            count += 1;
            if ((s & 1) != 0) break;
        }
        const final = sizes[0..count].*;
        return &final;
    }
}

/// Searches `history[0..pos_base]` backwards for a matching `n`-gram ending at
/// `history[pos_base]` and copies up to `max_k` following tokens into `out`.
pub fn lookupNgramDraft(history: []const u32, pos_base: usize, n: u32, max_k: u32, out: []u32) u32 {
    if (n == 0 or pos_base < n) return 0;
    const pat_start = pos_base + 1 - n;
    const pat = history[pat_start .. pos_base + 1];
    var end_idx: usize = pos_base;
    while (end_idx > n) {
        end_idx -= 1;
        if (std.mem.eql(u32, history[end_idx + 1 - n .. end_idx + 1], pat)) {
            const avail: usize = @min(@as(usize, max_k), pos_base - (end_idx + 1));
            if (avail > 0) {
                @memcpy(out[0..avail], history[end_idx + 1 .. end_idx + 1 + avail]);
                return @intCast(avail);
            }
        }
    }
    return 0;
}

/// O(1) 2-way direct-mapped 4-gram hash index for prompt-lookup speculative drafting
/// (`2 MiB` host RAM, 0 MiB VRAM). Replaces the O(N) linear scan in `lookupNgramDraft`
/// (`~1 ms/step` at 430k ctx) with a constant `~20 ns` lookup up to `1M` context,
/// preferring a 5-gram match when both ways match the trailing 4-gram.
pub const NgramIndex = struct {
    const num_buckets: usize = 1 << 18; // 262,144 buckets x 2 ways x 4 B = 2 MiB
    const bucket_mask: usize = num_buckets - 1;

    slots: [][2]u32,
    indexed_req_id: u64 = 0,
    indexed_upto: usize = 0,

    /// Allocates the 2 MiB host hash table.
    pub fn init(gpa: Allocator) Allocator.Error!NgramIndex {
        const slots = try gpa.alloc([2]u32, num_buckets);
        @memset(slots, .{ 0, 0 });
        return .{ .slots = slots };
    }

    /// Releases the hash table.
    pub fn deinit(self: *NgramIndex, gpa: Allocator) void {
        gpa.free(self.slots);
        self.* = undefined;
    }

    inline fn hash4(a: u32, b: u32, c: u32, d: u32) usize {
        var h: u64 = (@as(u64, a) << 32) | @as(u64, b);
        h ^= (@as(u64, c) << 32) | @as(u64, d);
        h *%= 0x9e37_79b9_7f4a_7c15;
        h ^= h >> 30;
        h *%= 0xbf58_476d_1ce4_e5b9;
        h ^= h >> 27;
        return @as(usize, @truncate(h)) & bucket_mask;
    }

    /// Incrementally indexes `history[0 .. pos_base]` for `req_id` (excluding
    /// `pos_base` itself so the current tail cannot self-match) and performs an
    /// O(1) lookup for the trailing 4-gram ending at `pos_base`.
    pub fn lookupAndSync(
        self: *NgramIndex,
        req_id: u64,
        history: []const u32,
        pos_base: usize,
        max_k: u32,
        out: []u32,
    ) u32 {
        if (pos_base < 4 or max_k == 0) return 0;
        if (self.indexed_req_id != req_id or pos_base < self.indexed_upto) {
            @memset(self.slots, .{ 0, 0 });
            self.indexed_req_id = req_id;
            self.indexed_upto = 3;
        }
        var idx = self.indexed_upto;
        while (idx < pos_base) : (idx += 1) {
            const b = hash4(history[idx - 3], history[idx - 2], history[idx - 1], history[idx]);
            const tag: u32 = @intCast(idx + 1);
            if (self.slots[b][0] != tag) {
                self.slots[b][1] = self.slots[b][0];
                self.slots[b][0] = tag;
            }
        }
        self.indexed_upto = pos_base;

        const p0 = history[pos_base - 3];
        const p1 = history[pos_base - 2];
        const p2 = history[pos_base - 1];
        const p3 = history[pos_base];
        const b = hash4(p0, p1, p2, p3);
        const ways = self.slots[b];

        var best_cand: ?usize = null;
        var best_is_5gram = false;
        inline for (0..2) |w| {
            const raw = ways[w];
            if (raw != 0) {
                const cand: usize = @as(usize, raw) - 1;
                if (cand >= 3 and cand < pos_base and
                    history[cand - 3] == p0 and
                    history[cand - 2] == p1 and
                    history[cand - 1] == p2 and
                    history[cand] == p3)
                {
                    const is_5 = (cand >= 4 and pos_base >= 4 and history[cand - 4] == history[pos_base - 4]);
                    if (best_cand == null or (is_5 and !best_is_5gram)) {
                        best_cand = cand;
                        best_is_5gram = is_5;
                    }
                }
            }
        }
        if (best_cand) |cand| {
            const avail: usize = @min(@as(usize, max_k), pos_base - (cand + 1));
            if (avail > 0) {
                @memcpy(out[0..avail], history[cand + 1 .. cand + 1 + avail]);
                return @intCast(avail);
            }
        }
        return 0;
    }
};

/// Resolves the advertised model identifier: explicit CLI override if valid,
/// then GGUF `general.name` if valid UTF-8 and bounded, else `fallback`.
/// The returned slice borrows from `override`, `header`, or `fallback`.
pub fn resolveModelId(override: ?[]const u8, header: *const weights.gguf.Header, fallback: []const u8) []const u8 {
    if (override) |name| {
        const trimmed = std.mem.trim(u8, name, " \t\r\n");
        if (trimmed.len > 0 and trimmed.len <= 128 and std.unicode.utf8ValidateSlice(trimmed)) {
            return trimmed;
        }
    }
    if (header.get("general.name")) |val| {
        if (val == .string) {
            const trimmed = std.mem.trim(u8, val.string, " \t\r\n");
            if (trimmed.len > 0 and trimmed.len <= 128 and std.unicode.utf8ValidateSlice(trimmed)) {
                return trimmed;
            }
        }
    }
    return fallback;
}

/// Checks that `header` provides all tensors required by `DraftModel` with
/// compatible formats and shapes (handling `-Dmtp-head-q4k=true`, where
/// `output.weight` is read as `Q6_K` from the GGUF and requantized on load).
pub fn verifyDraftCompatible(
    header: *const weights.gguf.Header,
    comptime MainModel: type,
    comptime DraftModel: type,
    diag: ?*weights.gguf.Diagnostic,
) weights.gguf.VerifyError!void {
    if (!DraftModel.head_q4k) {
        return weights.verifyCompatible(header, DraftModel.profile.arch, DraftModel.layout.placements, diag);
    }
    var local_diag: weights.gguf.Diagnostic = .{};
    const out_diag = diag orelse &local_diag;
    const arch = header.getString("general.architecture") catch return error.ArchMismatch;
    if (!std.mem.eql(u8, arch, DraftModel.profile.arch)) return error.ArchMismatch;

    const src_output = comptime blk: {
        @setEvalBranchQuota(100_000);
        break :blk MainModel.profile.find("output.weight").?;
    };
    for (DraftModel.layout.placements, 0..) |placed, index| {
        const want = if (std.mem.eql(u8, placed.tensor.name, "output.weight")) src_output else placed.tensor;
        out_diag.tensor_index = index;
        out_diag.setSubject(want.name);
        const got = header.findTensor(want.name) orelse return error.TensorMissing;
        if (got.format != want.format) return error.TensorFormatMismatch;
        if (!std.mem.eql(u64, got.shape, want.shape)) return error.TensorShapeMismatch;
        if (got.bytes != want.bytes) return error.TensorBytesMismatch;
    }
    out_diag.tensor_index = null;
    out_diag.subject_len = 0;
}

/// Loads a model weight arena from `model_path` using runtime tensor offsets
/// from `header`, automatically requantizing `output.weight` from Q6_K to SoA
/// Q4_K when loading a compact MTP draft head.
pub fn loadWeightsArena(
    gpa: Allocator,
    io: std.Io,
    model_path: []const u8,
    header: *const weights.gguf.Header,
    comptime MainModel: type,
    comptime DraftModel: type,
    comptime Layout: type,
) Error![]align(runtime.layout.buffer_align) u8 {
    return loadWeightsArenaWithLora(gpa, io, model_path, header, MainModel, DraftModel, Layout, .{});
}

/// Like `loadWeightsArena`, optionally merging a LoRA adapter at load time
/// (`0 MiB` extra VRAM, `0 %` runtime overhead) and failing fast if any target
/// tensor in the adapter is left unmatched (`#153`).
pub fn loadWeightsArenaWithLora(
    gpa: Allocator,
    io: std.Io,
    model_path: []const u8,
    header: *const weights.gguf.Header,
    comptime MainModel: type,
    comptime DraftModel: type,
    comptime Layout: type,
    lora_opts: LoraLoadOptions,
) Error![]align(runtime.layout.buffer_align) u8 {
    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), Layout.weights_bytes);
    errdefer gpa.free(arena);
    @memset(arena, 0);

    const file = try std.Io.Dir.cwd().openFile(io, model_path, .{});
    defer file.close(io);

    if (Layout == DraftModel.layout and DraftModel.head_q4k) {
        const src_output = comptime blk: {
            @setEvalBranchQuota(100_000);
            break :blk MainModel.profile.find("output.weight").?;
        };
        const scratch = try gpa.alloc(u8, 4 << 20);
        defer gpa.free(scratch);
        for (Layout.placements) |placed| {
            if (std.mem.eql(u8, placed.tensor.name, "output.weight")) {
                const got_output = header.findTensor("output.weight") orelse return error.TensorMissing;
                if (got_output.format != .q6_k) return error.TensorFormatMismatch;
                if (!std.mem.eql(u64, got_output.shape, src_output.shape)) return error.TensorShapeMismatch;
                if (got_output.bytes != src_output.bytes) return error.TensorBytesMismatch;
                const dest = arena[placed.arena_offset..][0..placed.device_bytes];
                try weights.arena.requantQ6ToSoaQ4Parallel(
                    gpa,
                    io,
                    file,
                    header.data_offset + got_output.offset,
                    dest,
                    @intCast(got_output.shape[0]),
                    DraftModel.draft_vocab,
                );
            } else {
                try weights.arena.readFromHeader(io, file, header, (&placed)[0..1], arena, scratch);
            }
        }
    } else if (lora_opts.path) |lora_path| {
        const t0 = std.Io.Clock.awake.now(io);
        var adapter = try weights.lora.LoraAdapter.open(gpa, io, lora_path);
        defer adapter.deinit();
        var tracker = try weights.lora.MatchTracker.init(gpa, &adapter);
        defer tracker.deinit();

        var max_a_elems: usize = 0;
        var max_in_dim: usize = 0;
        for (adapter.pairs) |p| {
            const ae: usize = @as(usize, p.rank) * @as(usize, p.in_dim);
            if (ae > max_a_elems) max_a_elems = ae;
            if (p.in_dim > max_in_dim) max_in_dim = p.in_dim;
        }
        const a_scratch = try gpa.alloc(f32, @max(max_a_elems, 1));
        defer gpa.free(a_scratch);
        const row_scratch = try gpa.alloc(f32, @max(max_in_dim, 1));
        defer gpa.free(row_scratch);

        var lctx: weights.arena.LoraLoadContext = .{
            .tracker = &tracker,
            .scale = lora_opts.scale,
            .mode = lora_opts.mode,
            .a_scratch = a_scratch,
            .row_scratch = row_scratch,
        };
        try weights.arena.readFromHeaderWithLoraParallelProgress(gpa, io, file, header, Layout.placements, arena, &lctx, lora_opts.load_progress);
        try tracker.verifyAllMatched(MainModel.desc.name);
        const dt_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;
        log.info("LoRA ({s}): loadtime-merged {d}/{d} tensors in {d:.1} ms (scale={d:.3}, fmt={s}, 0 MiB extra VRAM)", .{
            MainModel.desc.name,
            adapter.pairs.len,
            adapter.pairs.len,
            dt_ms,
            lora_opts.scale,
            @tagName(adapter.source_format),
        });
    } else {
        try weights.arena.readFromHeaderWithLoraParallelProgress(gpa, io, file, header, Layout.placements, arena, null, lora_opts.load_progress);
    }
    return arena;
}

/// Length of the longest identical prefix shared by `a` and `b` (`l3_cache`, `#167`).
pub fn longestCommonPrefix(a: []const u32, b: []const u32) usize {
    return l3_cache.longestCommonPrefix(a, b);
}

/// Logs any CUDA error returned during `deinit` / `errdefer` cleanup.
pub fn releaseCuda(result: cuda.Error!void) void {
    result catch |err| log.err("CUDA cleanup failed: {t}", .{err});
}

test "lookupNgramDraft finds most recent matching span" {
    const history = [_]u32{ 10, 20, 30, 40, 50, 60, 10, 20, 30, 70, 80, 10, 20, 30 };
    var out: [2]u32 = @splat(0);
    const found = lookupNgramDraft(&history, history.len - 1, 3, 2, &out);
    try std.testing.expectEqual(@as(u32, 2), found);
    try std.testing.expectEqualSlices(u32, &.{ 70, 80 }, out[0..2]);
}

test "NgramIndex O(1) lookup matches recent 4-gram and prefers 5-gram" {
    const gpa = std.testing.allocator;
    var idx = try NgramIndex.init(gpa);
    defer idx.deinit(gpa);

    const history = [_]u32{ 99, 10, 20, 30, 40, 777, 888, 55, 10, 20, 30, 40, 111, 222, 99, 10, 20, 30, 40 };
    var out: [4]u32 = undefined;
    const found = idx.lookupAndSync(1, &history, history.len - 1, 2, &out);
    try std.testing.expectEqual(@as(u32, 2), found);
    try std.testing.expectEqualSlices(u32, &.{ 777, 888 }, out[0..found]);
}

test "StopMatcher streams immediately, buffers partial prefix, and cuts cleanly on cross-chunk match" {
    const gpa = std.testing.allocator;
    const SinkCtx = struct {
        content: std.ArrayList(u8) = .empty,
        reasoning: std.ArrayList(u8) = .empty,
        fn emit(ctx: *anyopaque, kind: DeltaKind, text: []const u8) Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            switch (kind) {
                .content => try self.content.appendSlice(gpa, text),
                .reasoning => try self.reasoning.appendSlice(gpa, text),
            }
        }
    };

    var out: SinkCtx = .{};
    defer out.content.deinit(gpa);
    defer out.reasoning.deinit(gpa);
    const sink: DeltaSink = .{ .ctx = &out, .emitFn = SinkCtx.emit };

    const stops = [_][]const u8{ "\nUser:", "END" };
    var matcher = StopMatcher.init(&stops);
    defer matcher.deinit(gpa);

    try std.testing.expect(!try matcher.push(gpa, .reasoning, "thinking END here", sink));
    try std.testing.expectEqualStrings("thinking END here", out.reasoning.items);

    try std.testing.expect(!try matcher.push(gpa, .content, "Bonjour ", sink));
    try std.testing.expectEqualStrings("Bonjour ", out.content.items);

    try std.testing.expect(!try matcher.push(gpa, .content, "monde\nUs", sink));
    try std.testing.expectEqualStrings("Bonjour monde", out.content.items);
    try std.testing.expect(!try matcher.push(gpa, .content, "ine ok\nU", sink));
    try std.testing.expectEqualStrings("Bonjour monde\nUsine ok", out.content.items);

    try std.testing.expect(try matcher.push(gpa, .content, "ser: ignored", sink));
    try matcher.flush(sink);
    try std.testing.expectEqualStrings("Bonjour monde\nUsine ok", out.content.items);
}

test "StopMatcher flushes trailing partial prefix on EOS without match" {
    const gpa = std.testing.allocator;
    const SinkCtx = struct {
        buf: std.ArrayList(u8) = .empty,
        fn emit(ctx: *anyopaque, _: DeltaKind, text: []const u8) Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try self.buf.appendSlice(gpa, text);
        }
    };
    var out: SinkCtx = .{};
    defer out.buf.deinit(gpa);
    const sink: DeltaSink = .{ .ctx = &out, .emitFn = SinkCtx.emit };

    const stops = [_][]const u8{"STOP"};
    var matcher = StopMatcher.init(&stops);
    defer matcher.deinit(gpa);

    try std.testing.expect(!try matcher.push(gpa, .content, "almost ST", sink));
    try std.testing.expectEqualStrings("almost ", out.buf.items);
    try matcher.flush(sink);
    try std.testing.expectEqualStrings("almost ST", out.buf.items);
}

test "parseSplitSuffix parses 2-shard and N-shard GGUF names and rejects non-split paths" {
    const s2 = parseSplitSuffix("/models/Swift-Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf").?;
    try std.testing.expectEqualStrings("/models/Swift-Qwen4-35B-A3B-UD-IQ4_XS", s2.prefix);
    try std.testing.expectEqual(@as(u32, 1), s2.index);
    try std.testing.expectEqual(@as(u32, 2), s2.total);

    const s3 = parseSplitSuffix("Swift-Qwen4-00002-of-00003.gguf").?;
    try std.testing.expectEqualStrings("Swift-Qwen4", s3.prefix);
    try std.testing.expectEqual(@as(u32, 2), s3.index);
    try std.testing.expectEqual(@as(u32, 3), s3.total);

    try std.testing.expect(parseSplitSuffix("Swift-Qwen4-UD-IQ4_XS.gguf") == null);
    try std.testing.expect(parseSplitSuffix("Swift-Qwen4-00001-of-00001.gguf") == null);
    try std.testing.expect(parseSplitSuffix("Swift-Qwen4-00003-of-00002.gguf") == null);
    try std.testing.expect(parseSplitSuffix("Swift-Qwen4-00000-of-00002.gguf") == null);
    try std.testing.expect(parseSplitSuffix("-00001-of-00002.gguf") == null);
}

test "resolveModelId prefers override, then GGUF general.name, then fallback" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var meta = std.array_hash_map.String(weights.gguf.Value).empty;
    try meta.put(arena.allocator(), "general.name", .{ .string = "Swift-Qwen4-35B-A3B" });

    const hdr: weights.gguf.Header = .{
        .arena = arena,
        .version = 3,
        .alignment = 32,
        .data_offset = 64,
        .file_size = 64,
        .metadata = meta,
        .tensors = &.{},
        .sha256 = @splat(0),
        .sha256_hex = "",
    };

    try std.testing.expectEqualStrings("custom-id", resolveModelId("  custom-id  ", &hdr, "qwen4-35b-a3b"));
    try std.testing.expectEqualStrings("Swift-Qwen4-35B-A3B", resolveModelId(null, &hdr, "qwen4-35b-a3b"));
    try std.testing.expectEqualStrings("Swift-Qwen4-35B-A3B", resolveModelId("   ", &hdr, "qwen4-35b-a3b"));

    const empty_hdr: weights.gguf.Header = .{
        .arena = std.heap.ArenaAllocator.init(gpa),
        .version = 3,
        .alignment = 32,
        .data_offset = 64,
        .file_size = 64,
        .metadata = .empty,
        .tensors = &.{},
        .sha256 = @splat(0),
        .sha256_hex = "",
    };
    try std.testing.expectEqualStrings("qwen4-35b-a3b", resolveModelId(null, &empty_hdr, "qwen4-35b-a3b"));
}

test "ThinkingBudget enforces soft </think> transition and caps MTP drafts without overshoot (#110)" {
    const ts: u32 = 151667; // <think>
    const te: u32 = 151668; // </think>
    const nl: u32 = 198; // \n

    // 1. Prompt ending with <think>\n initializes in_thinking=true even if effort=.off when budget > 0.
    const prompt_think = [_]u32{ 10, 20, ts, nl };
    var tb = ThinkingBudget.init(.off, 3, &prompt_think, ts, te);
    try std.testing.expect(tb.in_thinking);
    try std.testing.expectEqual(@as(?u32, 3), tb.remaining(te));
    try std.testing.expect(!tb.shouldForceClose(te));
    // With 3 remaining, max draft is 2 (so 1 + 2 = 3 tokens cannot overshoot).
    try std.testing.expectEqual(@as(u32, 2), tb.maxDraftTokens(te, 5));

    // Emit 2 thinking tokens -> 1 remaining -> max draft = 0 (single-row step to hit exact budget).
    try std.testing.expectEqual(ThinkingEvent.reasoning_token, tb.onToken(100, ts, te));
    try std.testing.expectEqual(ThinkingEvent.reasoning_token, tb.onToken(101, ts, te));
    try std.testing.expectEqual(@as(u32, 2), tb.emitted);
    try std.testing.expectEqual(@as(?u32, 1), tb.remaining(te));
    try std.testing.expectEqual(@as(u32, 0), tb.maxDraftTokens(te, 5));
    try std.testing.expect(!tb.shouldForceClose(te));

    // Emit 3rd thinking token -> budget reached -> next step must force </think>.
    try std.testing.expectEqual(ThinkingEvent.reasoning_token, tb.onToken(102, ts, te));
    try std.testing.expectEqual(@as(u32, 3), tb.emitted);
    try std.testing.expect(tb.shouldForceClose(te));
    try std.testing.expectEqual(@as(u32, 0), tb.maxDraftTokens(te, 5));

    // Forced </think> flips in_thinking=false and lifts draft cap for final answer.
    try std.testing.expectEqual(ThinkingEvent.exited_thinking, tb.onToken(te, ts, te));
    try std.testing.expect(!tb.in_thinking);
    try std.testing.expect(!tb.shouldForceClose(te));
    try std.testing.expectEqual(@as(u32, 5), tb.maxDraftTokens(te, 5));

    // Content tokens do not increment thinking counter.
    try std.testing.expectEqual(ThinkingEvent.content_token, tb.onToken(200, ts, te));
    try std.testing.expectEqual(@as(u32, 3), tb.emitted);

    // 2. Natural </think> before budget completes cleanly.
    var natural = ThinkingBudget.init(.high, 16, &.{ 1, 2, ts }, ts, te);
    try std.testing.expectEqual(ThinkingEvent.reasoning_token, natural.onToken(42, ts, te));
    try std.testing.expectEqual(ThinkingEvent.exited_thinking, natural.onToken(te, ts, te));
    try std.testing.expect(!natural.in_thinking);
    try std.testing.expect(!natural.shouldForceClose(te));
    try std.testing.expectEqual(@as(u32, 1), natural.emitted);

    // 3. Unset budget (null) never forces close and never caps drafts.
    var unbounded = ThinkingBudget.init(.high, null, &.{ 1, ts }, ts, te);
    for (0..20) |i| {
        try std.testing.expectEqual(ThinkingEvent.reasoning_token, unbounded.onToken(@intCast(300 + i), ts, te));
    }
    try std.testing.expect(!unbounded.shouldForceClose(te));
    try std.testing.expectEqual(@as(u32, 7), unbounded.maxDraftTokens(te, 7));
    try std.testing.expectEqual(@as(u32, 20), unbounded.emitted);

    // 4. Closed prompt (<think></think>) does not start in_thinking when effort=.off.
    const prompt_closed = [_]u32{ 10, ts, te };
    const closed = ThinkingBudget.init(.off, 8, &prompt_closed, ts, te);
    try std.testing.expect(!closed.in_thinking);
}
