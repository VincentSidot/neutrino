//! Training-free LaTER: Latent-Then-Explicit Test-Time Reasoning for NemoChonk (`#133`, arXiv:2605.07315).
//!
//! Performs bounded continuous latent exploration directly through NemoChonk's 3-stream Wide
//! Residual + 32-layer GDP + 8-layer NoPE Sparse MQA + Shortcut MoE backbone with ZERO GPU
//! kernel changes and ZERO extra VRAM:
//! - Uses the existing `71 us` GPU Top-K64 kernel (`eng.extractTopKLogits`) instead of copying
//!   all `262,144` logits (`1 MiB`) to host RAM.
//! - Synthesizes the probability-weighted top-K soft input embedding
//!   `e_t = sum_{i=0..K-1} p_i * E[v_i]` directly from mmap'd BF16 `tok_embeddings` (`~15 us`).
//! - Advances both the 40-block backbone (`eng.stepEmbed`) and (when enabled) the native
//!   `mtp_layers.0` KV cache so MTP-2/3 kicks in cleanly on the first explicit token.
//! - Monitors top-K Shannon entropy `H(p)` and stop-token probability (`P([/THINK])`, `P(eos)`)
//!   for clean early transition into explicit CoT verification.

const std = @import("std");
const cuda = @import("cuda");
const engine_mod = @import("engine.zig");
const loader_mod = @import("loader.zig");
const mtp_mod = @import("mtp.zig");

const NemoChonkEngine = engine_mod.NemoChonkEngine;
const dim = engine_mod.dim;
const max_batch = engine_mod.max_batch;

/// Maximum top-K vocabulary entries mixed into a single continuous soft embedding.
pub const max_top_k: usize = 32;

/// Per-request training-free LaTER configuration (exact parity with Qwen4 `#99`).
pub const Config = struct {
    /// Maximum continuous latent exploration steps before explicit decode (`0` disables).
    steps: u32 = 0,
    /// Number of top logits mixed into each soft embedding (`1..32`).
    top_k: u32 = 16,
    /// Softmax temperature applied when weighting top-K embeddings.
    temp: f32 = 1.0,
    /// Optional minimum top-K Shannon entropy (nats) to continue (`0.0` disables single-step exit).
    min_entropy: f32 = 0.0,
    /// Stop-token probability threshold (`P([/THINK])` or `P(eos)`) to exit latent mode early.
    stop_prob: f32 = 0.5,
};

/// Reason the latent exploration loop terminated.
pub const ExitReason = enum {
    disabled,
    budget_reached,
    low_entropy,
    stop_token,
    context_limit,
    cancelled,
};

/// Result of evaluating one latent step's top-K logit distribution.
pub const StepDecision = struct {
    continue_latent: bool,
    exit_reason: ExitReason,
    entropy: f32,
    stop_prob: f32,
    top1: u32,
    effective_k: usize,
};

/// Aggregate telemetry returned after executing `runLatentSteps`.
pub const RunResult = struct {
    steps_used: u32 = 0,
    final_pos: u32 = 0,
    final_next_token: u32 = 0,
    first_entropy: f32 = std.math.nan(f32),
    mean_entropy: f32 = std.math.nan(f32),
    last_entropy: f32 = std.math.nan(f32),
    last_stop_prob: f32 = 0.0,
    exit_reason: ExitReason = .disabled,
    total_ns: i96 = 0,
    hot_experts: u64 = 0,
    cold_experts: u64 = 0,
    promoted: u32 = 0,
};

/// Computes top-K softmax weights, Shannon entropy (nats), and stop-token probability
/// from descending-sorted GPU Top-K64 logits (`ids`, `vals`).
pub fn analyzeTopK(
    ids: []const u32,
    vals: []const f32,
    cfg: Config,
    think_end_id: ?u32,
    eos_id: ?u32,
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
    inline for (.{ think_end_id, eos_id }) |sid_opt| {
        if (sid_opt) |sid| {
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

/// Mixes `k` BF16 checkpoint embedding rows weighted by `probs[0..k]` into `out_emb`.
pub fn mixEmbeddings(
    ckpt: *const loader_mod.Checkpoint,
    ids: []const u32,
    probs: []const f32,
    out_emb: *[dim]f32,
) void {
    @memset(out_emb, 0.0);
    var row_buf: [dim]f32 = undefined;
    for (ids, probs) |tid, p| {
        if (p <= 1e-7) continue;
        ckpt.lookupEmbedF32(tid, &row_buf);
        for (out_emb, row_buf) |*dst, v| {
            dst.* += p * v;
        }
    }
}

/// Executes up to `cfg.steps` continuous LaTER latent exploration steps starting from
/// `eng.d_logits` at `start_pos` (leaving `eng.d_logits` and `eng.d_target_h` updated
/// at `final_pos` for immediate explicit decode + MTP continuation).
pub fn runLatentSteps(
    eng: *NemoChonkEngine,
    cfg: Config,
    start_pos: u32,
    initial_next_token: u32,
    think_end_id: ?u32,
    eos_id: ?u32,
    populate_mtp: bool,
    cancel_flag: ?*const std.atomic.Value(bool),
) engine_mod.Error!RunResult {
    var res: RunResult = .{
        .final_pos = start_pos,
        .final_next_token = initial_next_token,
    };
    if (cfg.steps == 0) return res;

    const t0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    var tk_ids: [max_batch][64]u32 = undefined;
    var tk_vals: [max_batch][64]f32 = undefined;
    var probs: [max_top_k]f32 = @splat(0.0);
    var soft_emb: [dim]f32 = undefined;
    var ent_sum: f64 = 0.0;
    var ent_cnt: u32 = 0;

    res.exit_reason = .budget_reached;
    for (0..cfg.steps) |_| {
        if (cancel_flag) |flag| {
            if (flag.load(.acquire)) {
                res.exit_reason = .cancelled;
                break;
            }
        }
        if (res.final_pos + 2 >= eng.cfg.max_ctx) {
            res.exit_reason = .context_limit;
            break;
        }

        try eng.extractTopKLogits(1, &tk_ids, &tk_vals);
        const dec = analyzeTopK(&tk_ids[0], &tk_vals[0], cfg, think_end_id, eos_id, &probs);
        if (ent_cnt == 0) res.first_entropy = dec.entropy;
        ent_sum += @as(f64, dec.entropy);
        ent_cnt += 1;
        res.last_entropy = dec.entropy;
        res.last_stop_prob = dec.stop_prob;

        if (!dec.continue_latent) {
            res.exit_reason = dec.exit_reason;
            break;
        }

        mixEmbeddings(&eng.ckpt, tk_ids[0][0..dec.effective_k], probs[0..dec.effective_k], &soft_emb);

        const next_pos = res.final_pos + 1;
        if (populate_mtp) {
            // Keep MTP KV cache aligned across latent positions using top-1 proxy token.
            _ = try mtp_mod.mtpStepBatch(eng, &.{dec.top1}, eng.d_target_h, res.final_pos, false);
        }

        const st = try eng.stepEmbed(&soft_emb, next_pos, null);
        if (populate_mtp) {
            try cuda.memory.copyDtoDAsync(eng.d_target_h, eng.d_x_f32, dim * 4, eng.stream);
        }

        res.final_pos = next_pos;
        res.final_next_token = st.next_token;
        res.steps_used += 1;
        res.hot_experts += st.hot_experts;
        res.cold_experts += st.cold_experts;
        res.promoted += st.promoted;
    }

    if (ent_cnt > 0) {
        res.mean_entropy = @floatCast(ent_sum / @as(f64, @floatFromInt(ent_cnt)));
    }
    res.total_ns = std.Io.Clock.awake.now(eng.io).nanoseconds - t0;
    return res;
}

/// Steps one explicit control token (`[THINK]`) into the backbone (and MTP cache
/// when `populate_mtp` is true), then runs `runLatentSteps` inside `[THINK]` (`#133`).
pub fn stepTokenThenRunLatent(
    eng: *NemoChonkEngine,
    explicit_tok: u32,
    cfg: Config,
    start_pos: u32,
    think_end_id: ?u32,
    eos_id: ?u32,
    populate_mtp: bool,
    cancel_flag: ?*const std.atomic.Value(bool),
) engine_mod.Error!RunResult {
    const next_pos = start_pos + 1;
    if (next_pos >= eng.cfg.max_ctx) return error.ContextFull;
    if (populate_mtp) {
        _ = try mtp_mod.mtpStepBatch(eng, &.{explicit_tok}, eng.d_target_h, start_pos, false);
    }
    const st = try eng.stepToken(explicit_tok, next_pos, null);
    if (populate_mtp) {
        try cuda.memory.copyDtoDAsync(eng.d_target_h, eng.d_x_f32, dim * 4, eng.stream);
    }
    var res = try runLatentSteps(eng, cfg, next_pos, st.next_token, think_end_id, eos_id, populate_mtp, cancel_flag);
    res.hot_experts += st.hot_experts;
    res.cold_experts += st.cold_experts;
    res.promoted += st.promoted;
    return res;
}

/// Mid-generation thinking budget tracker for Tekken v15 `[THINK]` (`34`) / `[/THINK]` (`35`) (`#130`).
pub const ThinkingBudgetState = struct {
    budget: ?u32 = null,
    think_open_id: u32 = 34,
    think_close_id: u32 = 35,
    emitted: u32 = 0,
    in_thinking: bool = false,

    /// Initializes thinking state by inspecting whether the prompt tail ends inside `[THINK]`.
    pub fn init(budget: ?u32, prompt_ids: []const u32, think_open_id: u32, think_close_id: u32) ThinkingBudgetState {
        const eff_budget: ?u32 = if (budget) |b| (if (b > 0) b else null) else null;
        var in_think = false;
        const scan = @min(prompt_ids.len, 4);
        var i: usize = prompt_ids.len;
        const stop_at = prompt_ids.len - scan;
        while (i > stop_at) {
            i -= 1;
            const tid = prompt_ids[i];
            if (tid == think_close_id) {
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
            .in_thinking = in_think,
        };
    }

    /// True when the next emitted token must be forced to `think_close_id` (`[/THINK]`).
    pub fn shouldForceClose(self: ThinkingBudgetState) bool {
        const b = self.budget orelse return false;
        return self.in_thinking and self.emitted >= b;
    }

    /// Caps MTP draft count `max_k` so speculative verify never overshoots `budget`.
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
        if (tid == self.think_close_id) {
            self.in_thinking = false;
            return;
        }
        if (self.in_thinking) {
            self.emitted += 1;
        }
    }
};

/// Running top-k Shannon entropy accumulator over emitted tokens (`#130`).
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

// ---- CPU Unit Tests (`zig build test-nemochonk-unit`) -----------------------

test "ThinkingBudgetState enforces soft [/THINK] at exact budget and caps MTP drafts (#130)" {
    var tb = ThinkingBudgetState.init(4, &.{ 1, 3, 100, 4 }, 34, 35);
    try std.testing.expect(!tb.in_thinking);
    try std.testing.expect(!tb.shouldForceClose());
    try std.testing.expectEqual(@as(usize, 3), tb.maxDraftTokens(3));

    tb.onToken(34);
    try std.testing.expect(tb.in_thinking);
    try std.testing.expectEqual(@as(u32, 0), tb.emitted);
    try std.testing.expectEqual(@as(usize, 3), tb.maxDraftTokens(3));

    tb.onToken(1001);
    tb.onToken(1002);
    try std.testing.expectEqual(@as(u32, 2), tb.emitted);
    try std.testing.expectEqual(@as(usize, 1), tb.maxDraftTokens(3));

    tb.onToken(1003);
    try std.testing.expectEqual(@as(usize, 0), tb.maxDraftTokens(3));
    try std.testing.expect(!tb.shouldForceClose());

    tb.onToken(1004);
    try std.testing.expectEqual(@as(u32, 4), tb.emitted);
    try std.testing.expect(tb.shouldForceClose());

    tb.onToken(35);
    try std.testing.expect(!tb.in_thinking);
    try std.testing.expect(!tb.shouldForceClose());
    try std.testing.expectEqual(@as(usize, 3), tb.maxDraftTokens(3));

    const tb2 = ThinkingBudgetState.init(2, &.{ 1, 3, 100, 4, 34 }, 34, 35);
    try std.testing.expect(tb2.in_thinking);
    try std.testing.expectEqual(@as(usize, 1), tb2.maxDraftTokens(3));
}

test "EntropyAccumulator tracks first, mean, and max ignoring NaN/Inf (#130)" {
    var acc: EntropyAccumulator = .{};
    try std.testing.expect(acc.first == null);
    try std.testing.expect(acc.mean() == null);
    try std.testing.expect(acc.max == null);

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

test "LaTER analyzeTopK computes exact entropy and stop-token early exit" {
    const ids = [_]u32{ 100, 200, 300, 35 };
    const vals_uniform = [_]f32{ 5.0, 5.0, 5.0, 5.0 };
    var probs: [max_top_k]f32 = undefined;

    const dec_u = analyzeTopK(&ids, &vals_uniform, .{ .steps = 8, .top_k = 4, .temp = 1.0, .stop_prob = 0.5 }, 35, 2, &probs);
    try std.testing.expect(dec_u.continue_latent);
    try std.testing.expectEqual(@as(u32, 100), dec_u.top1);
    try std.testing.expectApproxEqAbs(@log(@as(f32, 4.0)), dec_u.entropy, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), dec_u.stop_prob, 1e-4);

    // High stop probability on `[/THINK]` (35) triggers early exit cleanly
    const ids_stop = [_]u32{ 35, 100, 200, 300 };
    const vals_stop = [_]f32{ 10.0, 4.0, 3.0, 2.0 };
    const dec_s = analyzeTopK(&ids_stop, &vals_stop, .{ .steps = 8, .top_k = 4, .temp = 1.0, .stop_prob = 0.5 }, 35, 2, &probs);
    try std.testing.expect(!dec_s.continue_latent);
    try std.testing.expectEqual(ExitReason.stop_token, dec_s.exit_reason);
    try std.testing.expect(dec_s.stop_prob > 0.99);

    // Low entropy triggers early exit when `min_entropy > 0`
    const vals_sharp = [_]f32{ 20.0, 1.0, 0.0, -1.0 };
    const dec_e = analyzeTopK(&ids, &vals_sharp, .{ .steps = 8, .top_k = 4, .temp = 1.0, .min_entropy = 0.05 }, 35, 2, &probs);
    try std.testing.expect(!dec_e.continue_latent);
    try std.testing.expectEqual(ExitReason.low_entropy, dec_e.exit_reason);
    try std.testing.expect(dec_e.entropy < 1e-5);
}
