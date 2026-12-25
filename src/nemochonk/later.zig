//! Training-free LaTER: Latent-Then-Explicit Test-Time Reasoning for NemoChonk (`#133`, arXiv:2605.07315).
//!
//! Performs bounded continuous latent exploration directly through NemoChonk's 3-stream Wide
//! Residual + 32-layer GDP + 8-layer NoPE Sparse MQA + Shortcut MoE backbone with ZERO GPU
//! kernel changes and ZERO extra VRAM (reusing canonical LaTER/thinking/entropy primitives
//! from `dflash.serve_hooks`, `#162`).

const std = @import("std");
const cuda = @import("cuda");
const dflash = @import("dflash");
const engine_mod = @import("engine.zig");
const loader_mod = @import("loader.zig");
const mtp_mod = @import("mtp.zig");

const NemoChonkEngine = engine_mod.NemoChonkEngine;
const dim = engine_mod.dim;
const max_batch = engine_mod.max_batch;

const shared_later = dflash.serve_hooks.later;
/// Maximum top-K vocabulary entries mixed into a single continuous soft embedding.
pub const max_top_k: usize = shared_later.max_top_k;
/// Per-request training-free LaTER configuration (`#99`, `#133`, `#162`).
pub const Config = shared_later.Config;
/// Reason the latent exploration loop terminated (`#162`).
pub const ExitReason = shared_later.ExitReason;
/// Result of evaluating one latent step's top-K logit distribution (`#162`).
pub const StepDecision = shared_later.StepDecision;
/// Mid-generation thinking budget tracker for Tekken v15 `[THINK]` / `[/THINK]` (`#130`, `#162`).
pub const ThinkingBudgetState = dflash.serve_hooks.ThinkingBudgetState;
/// Running top-k Shannon entropy accumulator over emitted tokens (`#130`, `#162`).
pub const EntropyAccumulator = dflash.serve_hooks.EntropyAccumulator;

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
/// from descending-sorted GPU Top-K64 logits (`ids`, `vals`) (`dflash.serve_hooks`, `#162`).
pub fn analyzeTopK(
    ids: []const u32,
    vals: []const f32,
    cfg: Config,
    think_end_id: ?u32,
    eos_id: ?u32,
    out_probs: *[max_top_k]f32,
) StepDecision {
    return shared_later.analyzeTopK(ids, vals, cfg, think_end_id, eos_id, .{ null, null }, out_probs);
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

// ---- CPU Unit Tests (`zig build test-nemochonk-unit`) -----------------------

test "LaTER analyzeTopK computes exact entropy and stop-token early exit" {
    const ids = [_]u32{ 100, 200, 300, 35 };
    const vals_uniform = [_]f32{ 5.0, 5.0, 5.0, 5.0 };
    var probs: [max_top_k]f32 = undefined;

    const dec_u = analyzeTopK(&ids, &vals_uniform, .{ .steps = 8, .top_k = 4, .temp = 1.0, .stop_prob = 0.5 }, 35, 2, &probs);
    try std.testing.expect(dec_u.continue_latent);
    try std.testing.expectEqual(@as(u32, 100), dec_u.top1);
    try std.testing.expectApproxEqAbs(@log(@as(f32, 4.0)), dec_u.entropy, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), dec_u.stop_prob, 1e-4);

    const ids_stop = [_]u32{ 35, 100, 200, 300 };
    const vals_stop = [_]f32{ 10.0, 4.0, 3.0, 2.0 };
    const dec_s = analyzeTopK(&ids_stop, &vals_stop, .{ .steps = 8, .top_k = 4, .temp = 1.0, .stop_prob = 0.5 }, 35, 2, &probs);
    try std.testing.expect(!dec_s.continue_latent);
    try std.testing.expectEqual(ExitReason.stop_token, dec_s.exit_reason);
    try std.testing.expect(dec_s.stop_prob > 0.99);

    const vals_sharp = [_]f32{ 20.0, 1.0, 0.0, -1.0 };
    const dec_e = analyzeTopK(&ids, &vals_sharp, .{ .steps = 8, .top_k = 4, .temp = 1.0, .min_entropy = 0.05 }, 35, 2, &probs);
    try std.testing.expect(!dec_e.continue_latent);
    try std.testing.expectEqual(ExitReason.low_entropy, dec_e.exit_reason);
    try std.testing.expect(dec_e.entropy < 1e-5);
}
