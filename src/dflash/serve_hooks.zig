//! Shared serving hook interfaces, entropy/thinking trackers, and training-free
//! LaTER top-K analysis reused across `serve`, `nemochonk`, and `glimmer` (`#162`).

const std = @import("std");
const sampling = @import("sampling.zig");

/// Stack-resident stochastic draft proposal distribution `q(x)`.
pub const DraftDist = sampling.DraftDist;

/// Result of one host-side sampling call (`#130`).
pub const SampleOutcome = struct {
    token: u32,
    /// Top-k raw-logit Shannon entropy in nats (`NaN` when not computed).
    entropy: f32 = std.math.nan(f32),
};

/// Result of verifying one speculative draft proposal against target logits.
pub const VerifyOutcome = struct {
    accepted: bool,
    token: u32,
    entropy: f32 = std.math.nan(f32),
};

/// Unified pluggable host-side token sampler, dynamic logit mask, and lossless
/// Leviathan speculative verification hook (`#130`, `#152`, `#162`).
pub const SampleHook = struct {
    ctx: *anyopaque,
    sampleFn: *const fn (ctx: *anyopaque, logits: []f32, pos: usize, in_thinking: bool) SampleOutcome,
    sampleTopKFn: ?*const fn (ctx: *anyopaque, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?SampleOutcome = null,
    sampleDraftTopKFn: ?*const fn (ctx: *anyopaque, ids: []const u32, vals: []const f32, pos: usize) DraftDist = null,
    verifyDraftTopKFn: ?*const fn (ctx: *anyopaque, draft: *const DraftDist, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?VerifyOutcome = null,
    verifyDraftFullFn: ?*const fn (ctx: *anyopaque, draft: *const DraftDist, logits: []f32, pos: usize, in_thinking: bool) VerifyOutcome = null,
    needsHostLogitsFn: ?*const fn (ctx: *anyopaque, in_thinking: bool) bool = null,
    blocksTop1Fn: ?*const fn (ctx: *anyopaque, top1_tok: u32, in_thinking: bool) bool = null,
    blocksSpeculationFn: ?*const fn (ctx: *anyopaque, in_thinking: bool) bool = null,
    allowsTokenFn: ?*const fn (ctx: *anyopaque, tok_id: u32, in_thinking: bool) bool = null,
    specBeginFn: ?*const fn (ctx: *anyopaque) void = null,
    specAdvanceFn: ?*const fn (ctx: *anyopaque, tok_id: u32, was_in_thinking: bool) void = null,
    specEndFn: ?*const fn (ctx: *anyopaque) void = null,
    forcedTokensFn: ?*const fn (ctx: *anyopaque, in_thinking: bool, out: []u32) usize = null,
    triggersBoundaryFn: ?*const fn (ctx: *anyopaque, tok_id: u32, prev_thinking: bool, next_thinking: bool) bool = null,
    onCommittedFn: ?*const fn (ctx: *anyopaque, tok_id: u32, in_thinking: bool) void = null,
    pieceFn: ?*const fn (ctx: *anyopaque, tok_id: u32) []const u8 = null,

    /// Fast GPU top-64 shortlist sampler (`88 us` / `2 KiB` DtoH); returns `null` to fall back to full logits.
    pub fn sampleTopK(self: SampleHook, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?SampleOutcome {
        if (self.sampleTopKFn) |f| return f(self.ctx, ids, vals, pos, in_thinking);
        return null;
    }

    /// Samples a stochastic draft token + normalized proposal distribution `q(x)` from GPU top-64 drafter logits.
    pub fn sampleDraftTopK(self: SampleHook, ids: []const u32, vals: []const f32, pos: usize) ?DraftDist {
        if (self.sampleDraftTopKFn) |f| return f(self.ctx, ids, vals, pos);
        return null;
    }

    /// Exact lossless Leviathan verification against a GPU target top-64 shortlist (`null` -> full vocab fallback).
    pub fn verifyDraftTopK(self: SampleHook, draft: *const DraftDist, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?VerifyOutcome {
        if (self.verifyDraftTopKFn) |f| return f(self.ctx, draft, ids, vals, pos, in_thinking);
        return null;
    }

    /// Exact lossless Leviathan verification against full-vocabulary mutable `logits`.
    pub fn verifyDraftFull(self: SampleHook, draft: *const DraftDist, logits: []f32, pos: usize, in_thinking: bool) VerifyOutcome {
        if (self.verifyDraftFullFn) |f| return f(self.ctx, draft, logits, pos, in_thinking);
        const s = self.sampleFn(self.ctx, logits, pos, in_thinking);
        return .{ .accepted = s.token == draft.token, .token = s.token, .entropy = s.entropy };
    }

    /// Draws one token ID from mutable `logits` at sequence position `pos`.
    pub fn sample(self: SampleHook, logits: []f32, pos: usize, in_thinking: bool) SampleOutcome {
        return self.sampleFn(self.ctx, logits, pos, in_thinking);
    }

    /// True when the current decode step requires reading host logits (masking / sampling).
    pub fn needsHostLogits(self: SampleHook, in_thinking: bool) bool {
        if (self.needsHostLogitsFn) |f| return f(self.ctx, in_thinking);
        return false;
    }

    /// True when a greedy GPU `top1` token is forbidden by an active mask.
    pub fn blocksTop1(self: SampleHook, top1_tok: u32, in_thinking: bool) bool {
        if (self.blocksTop1Fn) |f| return f(self.ctx, top1_tok, in_thinking);
        return false;
    }

    /// True when speculative drafting must pause (defaults to `needsHostLogits` when unset, `#197`).
    pub fn blocksSpeculation(self: SampleHook, in_thinking: bool) bool {
        if (self.blocksSpeculationFn) |f| return f(self.ctx, in_thinking);
        return self.needsHostLogits(in_thinking);
    }

    /// True when candidate `tok_id` is permitted by active constraints (`!blocksTop1` fallback, `#197`).
    pub fn allowsToken(self: SampleHook, tok_id: u32, in_thinking: bool) bool {
        if (self.allowsTokenFn) |f| return f(self.ctx, tok_id, in_thinking);
        return !self.blocksTop1(tok_id, in_thinking);
    }

    /// Snapshots stateful mask automata before speculative draft trimming or multi-slot verify (`#197`).
    pub fn specBegin(self: SampleHook) void {
        if (self.specBeginFn) |f| f(self.ctx);
    }

    /// Advances speculative mask state across an accepted/drafted token (`#197`).
    pub fn specAdvance(self: SampleHook, tok_id: u32, was_in_thinking: bool) void {
        if (self.specAdvanceFn) |f| f(self.ctx, tok_id, was_in_thinking);
    }

    /// Restores stateful mask automata saved by `specBegin` (`#197`).
    pub fn specEnd(self: SampleHook) void {
        if (self.specEndFn) |f| f(self.ctx);
    }

    /// Encodes deterministic forced tokens (e.g. JSON schema boilerplate) into `out` (`#197`).
    pub fn forcedTokens(self: SampleHook, in_thinking: bool, out: []u32) usize {
        if (self.forcedTokensFn) |f| return f(self.ctx, in_thinking, out);
        return 0;
    }

    /// True when committing `tok_id` crosses a constrained mask boundary requiring `k_draft = 0` next step.
    pub fn triggersBoundary(self: SampleHook, tok_id: u32, prev_thinking: bool, next_thinking: bool) bool {
        if (self.triggersBoundaryFn) |f| return f(self.ctx, tok_id, prev_thinking, next_thinking);
        return false;
    }

    /// Notifies the hook that `tok_id` has been committed to the output stream.
    pub fn onCommitted(self: SampleHook, tok_id: u32, in_thinking: bool) void {
        if (self.onCommittedFn) |f| f(self.ctx, tok_id, in_thinking);
    }

    /// Returns the raw byte piece for `tok_id` when supported by the tokenizer bridge.
    pub fn piece(self: SampleHook, tok_id: u32) []const u8 {
        if (self.pieceFn) |f| return f(self.ctx, tok_id);
        return "";
    }
};

/// Live request phase progress callbacks forwarded into `MetricsStore` / per-request SSE (`#134`, `#162`, `#188`).
pub const ProgressHook = struct {
    ctx: *anyopaque,
    onPrefillStartFn: *const fn (ctx: *anyopaque, total_new: u32, cached: u32) void,
    onPrefillChunkFn: *const fn (ctx: *anyopaque, done: u32, total: u32) void,
    onDecodeStartFn: *const fn (ctx: *anyopaque) void,
    onDecodeTokenFn: *const fn (ctx: *anyopaque, generated: u32) void,
    /// Optional callback when KV/recurrent cache is restored from RAM or disk (`#188`).
    onRestoreFn: ?*const fn (ctx: *anyopaque, done: u32, total: u32) void = null,
    /// Optional callback when KV/recurrent cache persistence delays completion after the last token (`#188`).
    onSaveFn: ?*const fn (ctx: *anyopaque, done: u32, total: u32) void = null,

    /// Reports start of delta prefill.
    pub fn onPrefillStart(self: ProgressHook, total_new: u32, cached: u32) void {
        self.onPrefillStartFn(self.ctx, total_new, cached);
    }

    /// Reports completion of one prefill chunk.
    pub fn onPrefillChunk(self: ProgressHook, done: u32, total: u32) void {
        self.onPrefillChunkFn(self.ctx, done, total);
    }

    /// Reports transition from prefill to decode.
    pub fn onDecodeStart(self: ProgressHook) void {
        self.onDecodeStartFn(self.ctx);
    }

    /// Reports cumulative generated completion tokens.
    pub fn onDecodeToken(self: ProgressHook, generated: u32) void {
        self.onDecodeTokenFn(self.ctx, generated);
    }

    /// Reports cache restore progress from RAM or disk (`done` out of `total` tokens).
    pub fn onRestore(self: ProgressHook, done: u32, total: u32) void {
        if (self.onRestoreFn) |f| f(self.ctx, done, total);
    }

    /// Reports post-decode cache save progress (`done` out of `total` tokens).
    pub fn onSave(self: ProgressHook, done: u32, total: u32) void {
        if (self.onSaveFn) |f| f(self.ctx, done, total);
    }
};

/// Flow-control signal returned by `TokenSink.onTokenFn`.
pub const TokenAction = enum {
    cont,
    stop,
};

/// Error set returned by `TokenSink.onTokenFn` callbacks (`#162`).
pub const TokenSinkError = error{
    OutOfMemory,
    CallbackFailed,
};

/// Callback invoked immediately for every accepted/generated token ID (`#162`).
pub const TokenSink = struct {
    ctx: *anyopaque,
    onTokenFn: *const fn (ctx: *anyopaque, tid: u32) TokenSinkError!TokenAction,

    /// Delivers one committed token ID to the caller.
    pub fn onToken(self: TokenSink, tid: u32) TokenSinkError!TokenAction {
        return self.onTokenFn(self.ctx, tid);
    }
};

/// Running top-k Shannon entropy accumulator over emitted tokens (`#130`, `#162`).
pub const EntropyAccumulator = struct {
    first: ?f32 = null,
    sum: f64 = 0.0,
    max: ?f32 = null,
    count: u32 = 0,

    /// Records one finite entropy observation (in nats). Non-finite values are ignored.
    pub fn record(self: *EntropyAccumulator, h: f32) void {
        if (!std.math.isFinite(h)) return;
        if (self.first == null) self.first = h;
        self.sum += @as(f64, h);
        self.count += 1;
        if (self.max == null or h > self.max.?) self.max = h;
    }

    /// Returns the mean entropy across recorded observations, or `null` if none recorded.
    pub fn mean(self: EntropyAccumulator) ?f32 {
        if (self.count == 0) return null;
        return @floatCast(self.sum / @as(f64, @floatFromInt(self.count)));
    }
};

/// Mid-generation thinking budget tracker for paired open/close reasoning tokens (`#130`, `#162`).
pub const ThinkingBudgetState = struct {
    budget: ?u32 = null,
    think_open_id: u32 = 34,
    think_close_id: u32 = 35,
    /// Optional secondary token that ends thinking immediately (e.g. Tekken `[TOOL_CALLS]`, `#211`).
    alt_close_id: ?u32 = null,
    emitted: u32 = 0,
    in_thinking: bool = false,

    /// Initializes thinking state by inspecting whether the prompt tail ends inside `think_open_id`.
    pub fn init(budget: ?u32, prompt_ids: []const u32, think_open_id: u32, think_close_id: u32) ThinkingBudgetState {
        return initWithAltClose(budget, prompt_ids, think_open_id, think_close_id, null);
    }

    /// Initializes thinking state with an optional secondary closing token (`alt_close_id`, `#211`).
    pub fn initWithAltClose(
        budget: ?u32,
        prompt_ids: []const u32,
        think_open_id: u32,
        think_close_id: u32,
        alt_close_id: ?u32,
    ) ThinkingBudgetState {
        const eff_budget: ?u32 = if (budget) |b| (if (b > 0) b else null) else null;
        var in_think = false;
        const scan = @min(prompt_ids.len, 4);
        var i: usize = prompt_ids.len;
        const stop_at = prompt_ids.len - scan;
        while (i > stop_at) {
            i -= 1;
            const tid = prompt_ids[i];
            if (tid == think_close_id or (alt_close_id != null and tid == alt_close_id.?)) {
                in_think = false;
                break;
            }
            if (tid == think_open_id) {
                in_think = true;
                break;
            }
        }
        return .{
            .budget = eff_budget,
            .think_open_id = think_open_id,
            .think_close_id = think_close_id,
            .alt_close_id = alt_close_id,
            .in_thinking = in_think,
        };
    }

    /// True when the next emitted token must be forced to `think_close_id`.
    pub fn shouldForceClose(self: ThinkingBudgetState) bool {
        const b = self.budget orelse return false;
        return self.in_thinking and self.emitted >= b;
    }

    /// Caps speculative draft count `max_k` so verification never overshoots `budget`.
    pub fn maxDraftTokens(self: ThinkingBudgetState, max_k: usize) usize {
        const b = self.budget orelse return max_k;
        if (!self.in_thinking) return max_k;
        const rem: usize = if (b > self.emitted) @as(usize, b - self.emitted) else 0;
        if (rem <= 1) return 0;
        return @min(max_k, rem - 1);
    }

    /// Advances thinking state after emitting `tid`.
    pub fn onToken(self: *ThinkingBudgetState, tid: u32) void {
        if (tid == self.think_open_id) {
            self.in_thinking = true;
            return;
        }
        if (tid == self.think_close_id or (self.alt_close_id != null and tid == self.alt_close_id.?)) {
            self.in_thinking = false;
            return;
        }
        if (self.in_thinking) {
            self.emitted += 1;
        }
    }
};

/// Training-free LaTER shared configuration, exit reasons, and top-K softmax analysis (`#99`, `#133`, `#162`).
pub const later = struct {
    /// Maximum top-K vocabulary entries mixed into a single continuous LaTER soft embedding.
    pub const max_top_k: usize = 32;

    /// Per-request training-free LaTER configuration (`#99`, `#133`, `#162`).
    pub const Config = struct {
        /// Maximum continuous latent exploration steps before explicit CoT (`0` disables).
        steps: u32 = 0,
        /// Number of top logits mixed into the soft input embedding (`1..32`).
        top_k: u32 = 16,
        /// Softmax temperature applied when weighting top-K embeddings.
        temp: f32 = 1.0,
        /// Early-exit threshold on top-K Shannon entropy (nats; `0.0` disables single-step exit).
        min_entropy: f32 = 0.0,
        /// Early-exit threshold on stop-token probability (`P(</think>)` or `P(eos)`).
        stop_prob: f32 = 0.5,
    };

    /// Reason a training-free LaTER latent exploration loop terminated.
    pub const ExitReason = enum {
        disabled,
        budget_reached,
        low_entropy,
        stop_token,
        context_limit,
        cancelled,
    };

    /// Result of evaluating one LaTER latent step's top-K logit distribution.
    pub const StepDecision = struct {
        continue_latent: bool,
        exit_reason: ExitReason,
        entropy: f32,
        stop_prob: f32,
        top1: u32,
        effective_k: usize,
    };

    /// Computes top-K softmax weights, Shannon entropy (nats), and stop-token probability
    /// from descending-sorted top-K logits (`ids`, `vals`). Optional `extra_stop_logits`
    /// lets full-vocab callers supply exact raw logits for `think_end_id`/`eos_id` even when
    /// outside the top-K shortlist.
    pub fn analyzeTopK(
        ids: []const u32,
        vals: []const f32,
        cfg: Config,
        think_end_id: ?u32,
        eos_id: ?u32,
        extra_stop_logits: [2]?f32,
        out_probs: *[max_top_k]f32,
    ) StepDecision {
        std.debug.assert(ids.len == vals.len and ids.len > 0);
        const k: usize = @max(@as(usize, 1), @min(@as(usize, cfg.top_k), @min(max_top_k, ids.len)));
        const inv_t: f32 = if (cfg.temp > 1e-4) 1.0 / cfg.temp else 1.0;
        const max_l = vals[0];

        var sum_w: f64 = 0.0;
        for (0..k) |i| {
            const w = @exp(@as(f64, (vals[i] - max_l) * inv_t));
            out_probs[i] = @floatCast(w);
            sum_w += w;
        }
        if (sum_w <= 0.0) sum_w = 1.0;

        var entropy_acc: f64 = 0.0;
        for (0..k) |i| {
            const p = @as(f64, out_probs[i]) / sum_w;
            out_probs[i] = @floatCast(p);
            if (p > 1e-12) entropy_acc -= p * @log(p);
        }

        var stop_p: f32 = 0.0;
        const stop_ids = [2]?u32{ think_end_id, eos_id };
        for (stop_ids, extra_stop_logits) |sid_opt, exact_logit| {
            if (exact_logit) |lv| {
                const sp: f32 = @floatCast(@exp(@as(f64, (lv - max_l) * inv_t)) / sum_w);
                if (sp > stop_p) stop_p = sp;
            } else if (sid_opt) |sid| {
                for (ids, vals) |tid, lv| {
                    if (tid == sid) {
                        const sp: f32 = @floatCast(@exp(@as(f64, (lv - max_l) * inv_t)) / sum_w);
                        if (sp > stop_p) stop_p = sp;
                        break;
                    }
                }
            }
        }
        stop_p = @min(stop_p, 1.0);
        const entropy: f32 = @floatCast(entropy_acc);

        if (cfg.min_entropy > 0.0 and entropy < cfg.min_entropy) {
            return .{
                .continue_latent = false,
                .exit_reason = .low_entropy,
                .entropy = entropy,
                .stop_prob = stop_p,
                .top1 = ids[0],
                .effective_k = k,
            };
        }
        if (stop_p >= cfg.stop_prob) {
            return .{
                .continue_latent = false,
                .exit_reason = .stop_token,
                .entropy = entropy,
                .stop_prob = stop_p,
                .top1 = ids[0],
                .effective_k = k,
            };
        }
        return .{
            .continue_latent = true,
            .exit_reason = .budget_reached,
            .entropy = entropy,
            .stop_prob = stop_p,
            .top1 = ids[0],
            .effective_k = k,
        };
    }
};

test "ThinkingBudgetState enforces soft close at exact budget and caps drafts (#162)" {
    var tb = ThinkingBudgetState.init(4, &.{ 1, 3, 100, 4 }, 34, 35);
    try std.testing.expect(!tb.in_thinking);
    try std.testing.expectEqual(@as(usize, 3), tb.maxDraftTokens(3));
    tb.onToken(34);
    try std.testing.expect(tb.in_thinking);
    tb.onToken(1001);
    tb.onToken(1002);
    try std.testing.expectEqual(@as(usize, 1), tb.maxDraftTokens(3));
    tb.onToken(1003);
    try std.testing.expectEqual(@as(usize, 0), tb.maxDraftTokens(3));
    tb.onToken(1004);
    try std.testing.expect(tb.shouldForceClose());
    tb.onToken(35);
    try std.testing.expect(!tb.in_thinking);

    // #211: secondary closing token (`[TOOL_CALLS]` = 9) exits thinking even without `[/THINK]`.
    var tb2 = ThinkingBudgetState.initWithAltClose(10, &.{ 1, 34, 100 }, 34, 35, 9);
    try std.testing.expect(tb2.in_thinking);
    tb2.onToken(9);
    try std.testing.expect(!tb2.in_thinking);
    // Prompt tail with `[THINK] ... [TOOL_CALLS]` starts outside thinking.
    const tb3 = ThinkingBudgetState.initWithAltClose(10, &.{ 34, 100, 9 }, 34, 35, 9);
    try std.testing.expect(!tb3.in_thinking);
}

test "EntropyAccumulator tracks first, mean, and max ignoring non-finite values (#162)" {
    var acc: EntropyAccumulator = .{};
    acc.record(std.math.nan(f32));
    acc.record(std.math.inf(f32));
    try std.testing.expectEqual(@as(u32, 0), acc.count);
    acc.record(1.2);
    acc.record(0.4);
    acc.record(2.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.2), acc.first.?, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.2), acc.mean().?, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), acc.max.?, 1e-5);
}

test "later.analyzeTopK computes exact entropy and stop-token early exit (#162)" {
    const ids = [_]u32{ 100, 200, 300, 35 };
    const vals = [_]f32{ 5.0, 5.0, 5.0, 5.0 };
    var probs: [later.max_top_k]f32 = undefined;
    const dec = later.analyzeTopK(&ids, &vals, .{ .steps = 8, .top_k = 4, .temp = 1.0, .stop_prob = 0.5 }, 35, 2, .{ null, null }, &probs);
    try std.testing.expect(dec.continue_latent);
    try std.testing.expectApproxEqAbs(@log(@as(f32, 4.0)), dec.entropy, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), dec.stop_prob, 1e-4);
}
