//! Approximate Speculative Decoding (ASD, arXiv:2608.03447, `#93`):
//! training-free, regret-gated suffix reuse for greedy MTP verification.
//!
//! Standard lossless speculative verification discards the entire target-scored
//! draft suffix past the first mismatch, even when subsequent verified draft
//! tokens match the target model's greedy argmax. ASD replaces binary
//! first-mismatch truncation with a budgeted longest-prefix selection gated by
//! local target-logit regret (`target_max_logit - target_draft_logit <= regret_eps`),
//! reusing already-computed KV/GDN/hidden states with zero extra forward passes
//! and zero GPU kernel changes.
//!
//! Strict lossless MTP (`enabled = false` or `regret_eps = 0.0`) remains the
//! default and executes the exact first-mismatch rule with 0 extra PCIe reads
//! and 100% bit-identical behavior.

const std = @import("std");
const cuda = @import("cuda");
const page_cache = @import("page_cache.zig");
const common = @import("common.zig");
const sampler = @import("sampler.zig");
const solo_mtp = @import("solo_mtp.zig");
const types = @import("scheduler_types.zig");

const page_shift: u5 = std.math.log2_int(u32, page_cache.page_size);

/// Opt-in configuration for Approximate Speculative Decoding (`#93`).
pub const AsdConfig = struct {
    /// Master opt-in switch (`false` = strict lossless MTP, 100% bit-exact).
    enabled: bool = false,
    /// Maximum local logit regret (`target_max_logit - target_draft_logit`)
    /// tolerated at a mismatch position (`<= 0.0` keeps strict verification).
    regret_eps: f32 = 0.0,
    /// Cumulative logit regret cap per verification step (`<= 0.0` defaults to `regret_eps`).
    max_regret_budget: f32 = 0.0,
    /// Maximum number of mismatched draft tokens relaxed in one draft block.
    max_relaxed_mismatches: u8 = 1,
    /// When `true`, only relax a mismatch at position `i` if at least one
    /// subsequent draft token (`i + 1 ..`) is an exact target-greedy match.
    require_suffix_match: bool = true,

    /// Returns `true` when regret-gated relaxation is active.
    pub fn isActive(self: AsdConfig) bool {
        return self.enabled and
            std.math.isFinite(self.regret_eps) and
            self.regret_eps > 0.0 and
            self.max_relaxed_mismatches > 0;
    }

    /// Returns the effective cumulative logit-regret budget for one step.
    pub fn effectiveBudget(self: AsdConfig) f32 {
        if (std.math.isFinite(self.max_regret_budget) and self.max_regret_budget > 0.0) {
            return self.max_regret_budget;
        }
        return self.regret_eps;
    }

    /// Convenience constructor for regret-threshold sweeps (`eps <= 0` disables ASD).
    pub fn withEps(eps: f32) AsdConfig {
        if (!std.math.isFinite(eps) or eps <= 0.0) return .{};
        return .{
            .enabled = true,
            .regret_eps = eps,
        };
    }
};

/// Per-row target verification summary for one draft token position.
pub const VerifiedRow = struct {
    /// Target model's greedy argmax token ID for this row.
    target_argmax: u32,
    /// Target model's maximum logit (`logits[target_argmax]`).
    target_max_logit: f32,
    /// Target model's logit assigned to the proposed draft token (`logits[draft_tok]`).
    target_draft_logit: f32,

    /// Non-negative local logit regret `max(0, target_max_logit - target_draft_logit)`.
    /// Non-finite logits return `+inf` so corrupted rows are never relaxed.
    pub fn localRegret(self: VerifiedRow) f32 {
        if (!std.math.isFinite(self.target_max_logit) or !std.math.isFinite(self.target_draft_logit)) {
            return std.math.inf(f32);
        }
        const delta = self.target_max_logit - self.target_draft_logit;
        return if (delta > 0.0) delta else 0.0;
    }
};

/// Verification outcome returned by `selectAcceptedPrefix` and its logit wrappers.
pub const Decision = struct {
    /// Total draft tokens accepted (`0 .. draft_tokens.len`).
    accepted_count: u32,
    /// Leading draft tokens accepted under strict first-mismatch verification.
    strict_accepted: u32,
    /// Number of mismatched draft tokens relaxed within the regret budget.
    relaxed_count: u8,
    /// Exact target-greedy suffix tokens salvaged after the first mismatch.
    salvaged_suffix_tokens: u32,
    /// Cumulative local target-logit regret incurred by relaxed tokens in this step.
    total_regret: f32,
    /// Next target token emitted immediately after the `accepted_count` draft tokens.
    bonus_token: u32,
};

/// Cumulative telemetry counters for comparing ASD against strict lossless MTP.
pub const AsdStats = struct {
    /// Number of greedy MTP verification steps recorded.
    steps: u64 = 0,
    /// Cumulative draft tokens accepted under strict first-mismatch rules.
    strict_accepted: u64 = 0,
    /// Cumulative draft tokens accepted under ASD.
    asd_accepted: u64 = 0,
    /// Cumulative mismatched draft tokens relaxed within the regret budget.
    relaxed_tokens: u64 = 0,
    /// Cumulative exact target-greedy suffix tokens salvaged after a mismatch.
    salvaged_suffix_tokens: u64 = 0,
    /// Cumulative local target-logit regret across all relaxed tokens.
    cumulative_regret: f64 = 0.0,

    /// Accumulates one verification `Decision` into the running totals.
    pub fn record(self: *AsdStats, decision: Decision) void {
        self.steps += 1;
        self.strict_accepted += decision.strict_accepted;
        self.asd_accepted += decision.accepted_count;
        self.relaxed_tokens += decision.relaxed_count;
        self.salvaged_suffix_tokens += decision.salvaged_suffix_tokens;
        self.cumulative_regret += @as(f64, decision.total_regret);
    }

    /// Resets all telemetry counters to zero.
    pub fn reset(self: *AsdStats) void {
        self.* = .{};
    }

    /// Mean draft tokens accepted per step under strict lossless matching.
    pub fn meanStrictAccepted(self: AsdStats) f64 {
        if (self.steps == 0) return 0.0;
        return @as(f64, @floatFromInt(self.strict_accepted)) / @as(f64, @floatFromInt(self.steps));
    }

    /// Mean draft tokens accepted per step under ASD.
    pub fn meanAsdAccepted(self: AsdStats) f64 {
        if (self.steps == 0) return 0.0;
        return @as(f64, @floatFromInt(self.asd_accepted)) / @as(f64, @floatFromInt(self.steps));
    }

    /// Net extra draft tokens accepted by ASD over strict lossless matching.
    pub fn extraAcceptedTokens(self: AsdStats) u64 {
        return self.asd_accepted - self.strict_accepted;
    }

    /// Mean local target-logit regret per relaxed token.
    pub fn meanRegretPerRelaxed(self: AsdStats) f64 {
        if (self.relaxed_tokens == 0) return 0.0;
        return self.cumulative_regret / @as(f64, @floatFromInt(self.relaxed_tokens));
    }
};

/// Executes the exact strict first-mismatch rule directly on GPU `top1` pairs
/// (`[argmax_0, margin_0, ..., argmax_k, margin_k]`) with zero logit reads.
pub fn selectStrictFromTop1(draft_tokens: []const u32, verify_top1: []const u32) Decision {
    std.debug.assert(verify_top1.len >= 2 * (draft_tokens.len + 1));
    var n: u32 = 0;
    while (n < draft_tokens.len and verify_top1[2 * n] == draft_tokens[n]) : (n += 1) {}
    return .{
        .accepted_count = n,
        .strict_accepted = n,
        .relaxed_count = 0,
        .salvaged_suffix_tokens = 0,
        .total_regret = 0.0,
        .bonus_token = verify_top1[2 * n],
    };
}

/// Fast-path gate deciding whether a verification step needs a full DtoH
/// `"logits"` transfer to evaluate regret thresholds.
///
/// Returns `false` (0 PCIe overhead) when ASD is inactive, when all drafts
/// match strictly, or when `require_suffix_match` is enabled and no exact
/// greedy match exists past the first mismatch.
pub fn shouldReadLogits(cfg: AsdConfig, draft_tokens: []const u32, verify_top1: []const u32) bool {
    std.debug.assert(verify_top1.len >= 2 * (draft_tokens.len + 1));
    if (!cfg.isActive() or draft_tokens.len == 0) return false;

    var first_mis: usize = 0;
    while (first_mis < draft_tokens.len and verify_top1[2 * first_mis] == draft_tokens[first_mis]) : (first_mis += 1) {}
    if (first_mis == draft_tokens.len) return false;
    if (!cfg.require_suffix_match) return true;

    for (first_mis + 1..draft_tokens.len) |j| {
        if (verify_top1[2 * j] == draft_tokens[j]) return true;
    }
    return false;
}

/// Pure, zero-allocation ASD prefix selector operating on per-row
/// `(target_argmax, target_max_logit, target_draft_logit)` summaries.
///
/// When `!cfg.enabled` or `cfg.regret_eps <= 0.0`, executes the exact strict
/// first-mismatch rule. When active, selects the longest contiguous draft
/// prefix within `(regret_eps, max_regret_budget, max_relaxed_mismatches)`,
/// rolling back any trailing relaxed mismatch when `require_suffix_match` is set.
pub fn selectAcceptedPrefix(
    cfg: AsdConfig,
    draft_tokens: []const u32,
    rows: []const VerifiedRow,
    bonus_target_argmax: u32,
) Decision {
    std.debug.assert(rows.len == draft_tokens.len);
    const Adapter = struct {
        rows: []const VerifiedRow,
        bonus: u32,

        inline fn argmaxAt(self: @This(), idx: usize) u32 {
            return self.rows[idx].target_argmax;
        }
        inline fn regretAt(self: @This(), idx: usize) f32 {
            return self.rows[idx].localRegret();
        }
        inline fn bonusArgmax(self: @This()) u32 {
            return self.bonus;
        }
    };
    return selectImpl(cfg, draft_tokens, Adapter{ .rows = rows, .bonus = bonus_target_argmax });
}

/// Pure, zero-allocation ASD prefix selector reading `(target_max_logit,
/// target_draft_logit)` in O(1) per row from `logits_batch` using GPU-computed
/// `verify_top1` argmax indices.
pub fn selectAcceptedPrefixFromLogits(
    cfg: AsdConfig,
    draft_tokens: []const u32,
    verify_top1: []const u32,
    logits_batch: []const f32,
    vocab_size: usize,
) Decision {
    std.debug.assert(vocab_size > 0);
    std.debug.assert(verify_top1.len >= 2 * (draft_tokens.len + 1));
    std.debug.assert(logits_batch.len >= (draft_tokens.len + 1) * vocab_size);
    if (!cfg.isActive()) return selectStrictFromTop1(draft_tokens, verify_top1);

    const Adapter = struct {
        drafts: []const u32,
        top1: []const u32,
        logits: []const f32,
        vocab: usize,

        inline fn argmaxAt(self: @This(), idx: usize) u32 {
            return self.top1[2 * idx];
        }
        inline fn regretAt(self: @This(), idx: usize) f32 {
            const top_id = self.top1[2 * idx];
            const draft_id = self.drafts[idx];
            if (top_id >= self.vocab or draft_id >= self.vocab) return std.math.inf(f32);
            const row = self.logits[idx * self.vocab ..][0..self.vocab];
            const vr: VerifiedRow = .{
                .target_argmax = top_id,
                .target_max_logit = row[top_id],
                .target_draft_logit = row[draft_id],
            };
            return vr.localRegret();
        }
        inline fn bonusArgmax(self: @This()) u32 {
            return self.top1[2 * self.drafts.len];
        }
    };
    return selectImpl(cfg, draft_tokens, Adapter{
        .drafts = draft_tokens,
        .top1 = verify_top1,
        .logits = logits_batch,
        .vocab = vocab_size,
    });
}

/// Pure, zero-allocation ASD prefix selector operating directly on full target
/// logits (`(draft_tokens.len + 1) * vocab_size` floats) without precomputed `top1`.
pub fn selectAcceptedPrefixFromFullLogits(
    cfg: AsdConfig,
    draft_tokens: []const u32,
    logits_batch: []const f32,
    vocab_size: usize,
) Decision {
    std.debug.assert(vocab_size > 0);
    std.debug.assert(logits_batch.len >= (draft_tokens.len + 1) * vocab_size);

    const Adapter = struct {
        drafts: []const u32,
        logits: []const f32,
        vocab: usize,

        inline fn argmaxAt(self: @This(), idx: usize) u32 {
            return sampler.argmax(self.logits[idx * self.vocab ..][0..self.vocab]);
        }
        inline fn regretAt(self: @This(), idx: usize) f32 {
            const row = self.logits[idx * self.vocab ..][0..self.vocab];
            const top_id = sampler.argmax(row);
            const draft_id = self.drafts[idx];
            if (draft_id >= self.vocab) return std.math.inf(f32);
            const vr: VerifiedRow = .{
                .target_argmax = top_id,
                .target_max_logit = row[top_id],
                .target_draft_logit = row[draft_id],
            };
            return vr.localRegret();
        }
        inline fn bonusArgmax(self: @This()) u32 {
            return sampler.argmax(self.logits[self.drafts.len * self.vocab ..][0..self.vocab]);
        }
    };
    return selectImpl(cfg, draft_tokens, Adapter{
        .drafts = draft_tokens,
        .logits = logits_batch,
        .vocab = vocab_size,
    });
}

fn selectImpl(cfg: AsdConfig, draft_tokens: []const u32, ctx: anytype) Decision {
    const k: usize = draft_tokens.len;
    var strict: u32 = 0;
    while (strict < k and ctx.argmaxAt(strict) == draft_tokens[strict]) : (strict += 1) {}

    if (!cfg.isActive() or strict == k) {
        const bonus = if (strict < k) ctx.argmaxAt(strict) else ctx.bonusArgmax();
        return .{
            .accepted_count = strict,
            .strict_accepted = strict,
            .relaxed_count = 0,
            .salvaged_suffix_tokens = 0,
            .total_regret = 0.0,
            .bonus_token = bonus,
        };
    }

    const budget = cfg.effectiveBudget();
    var best_accepted: u32 = strict;
    var best_relaxed: u8 = 0;
    var best_salvaged: u32 = 0;
    var best_regret: f32 = 0.0;

    var relaxed_so_far: u8 = 0;
    var salvaged_so_far: u32 = 0;
    var regret_so_far: f32 = 0.0;

    var i: usize = strict;
    while (i < k) : (i += 1) {
        if (ctx.argmaxAt(i) == draft_tokens[i]) {
            salvaged_so_far += 1;
            best_accepted = @intCast(i + 1);
            best_relaxed = relaxed_so_far;
            best_salvaged = salvaged_so_far;
            best_regret = regret_so_far;
            continue;
        }

        const regret = ctx.regretAt(i);
        if (!(regret <= cfg.regret_eps)) break;
        if (relaxed_so_far >= cfg.max_relaxed_mismatches) break;
        const next_regret = regret_so_far + regret;
        if (!(next_regret <= budget)) break;

        relaxed_so_far += 1;
        regret_so_far = next_regret;
        if (!cfg.require_suffix_match) {
            best_accepted = @intCast(i + 1);
            best_relaxed = relaxed_so_far;
            best_salvaged = salvaged_so_far;
            best_regret = regret_so_far;
        }
    }

    const bonus = if (best_accepted < k) ctx.argmaxAt(best_accepted) else ctx.bonusArgmax();
    return .{
        .accepted_count = best_accepted,
        .strict_accepted = strict,
        .relaxed_count = best_relaxed,
        .salvaged_suffix_tokens = best_salvaged,
        .total_regret = best_regret,
        .bonus_token = bonus,
    };
}

/// Executes one speculative solo-MTP step for `ContinuousScheduler` using
/// regret-gated ASD verification (`#93`).
///
/// Delegates directly to lossless `solo_mtp.stepSoloMtp` whenever ASD is
/// inactive, the request is seeding `prev_h_dev`, sampling is stochastic, or
/// dynamic tool masking is enabled.
pub fn stepSoloMtpAsd(self: anytype, req_idx: usize) types.Error!u32 {
    const Self = @TypeOf(self.*);
    const spec = Self.spec;
    const max_rows = Self.max_rows;
    const ple_dim = Self.ple_dim;
    const hc_row_bytes = Self.hc_row_bytes;
    const vocab_size = Self.vocab_size;

    const req = &self.requests.items[req_idx];
    if (!self.asd_cfg.isActive() or
        self.solo_mtp_req != req.id or
        !self.solo_mtp_have_h or
        !req.opts.sampling.isGreedy() or
        req.tool_mask.isEnabled() or
        req.json_mask.isEnabled() or
        req.thinking.remaining(self.tok.think_end_id) != null)
    {
        return solo_mtp.stepSoloMtp(self, req_idx);
    }

    const slot = req.slot.?;
    const slot_arr = [_]u32{slot};
    const mtp = &self.mtp_gpu.?;
    const rem_gen = req.opts.max_tokens - req.stats.completion_tokens;
    const rem_ctx = Self.max_ctx - req.pos - 1;
    const lookup_max_k: u32 = @intCast(@min(@as(usize, max_rows - 1), @min(rem_gen - 1, rem_ctx)));
    const mtp_max_k: u32 = @min(lookup_max_k, 5);
    if (lookup_max_k == 0) {
        try solo_mtp.exitSoloMtp(self);
        const batch = [_]usize{req_idx};
        try self.stepBatchedDecode(&batch);
        return 1;
    }

    var pass_tokens: [max_rows]u32 = undefined;
    pass_tokens[0] = req.pending_token;
    var actual_k: u32 = 0;

    var lookup_k = if (req.opts.prompt_lookup_n == 4)
        self.ngram_index.lookupAndSync(req.id, req.tokens.items, req.pos, lookup_max_k, pass_tokens[1..])
    else if (req.opts.prompt_lookup_n > 0)
        common.lookupNgramDraft(req.tokens.items, req.pos, req.opts.prompt_lookup_n, lookup_max_k, pass_tokens[1..])
    else
        0;
    if (lookup_k > 0) {
        for (0..lookup_k) |li| {
            if (self.tok.isStopToken(pass_tokens[1 + li])) {
                lookup_k = @intCast(li + 1);
                break;
            }
        }
    }

    if (lookup_k > 0) {
        actual_k = lookup_k;
        if (self.solo_mtp_pending_from_main) {
            try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", self.solo_mtp_pending), hc_row_bytes, mtp.stream);
            if (self.solo_mtp_pending >= 1) {
                try mtp.setPosition(self.solo_mtp_pos - self.solo_mtp_pending);
                try mtp.setRows(self.solo_mtp_pending);
                try mtp.writeRows("tokens", std.mem.sliceAsBytes(self.solo_mtp_pending_toks[0..self.solo_mtp_pending]));
                try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.main_gpu.registerPtr("res_hc", 0), self.solo_mtp_pending * hc_row_bytes, mtp.stream);
                try mtp.runGraph(self.catchup_graphs[self.solo_mtp_pending - 1].?);
            } else {
                try mtp.wait();
            }
            self.solo_mtp_pending = 0;
            self.solo_mtp_pending_from_main = false;
        }
    } else {
        var d_in: u32 = req.pending_token;
        var d0_rows: u32 = 1;
        var d0_toks: [max_rows]u32 = undefined;
        for (0..mtp_max_k) |d_idx| {
            if (d_idx == 0) {
                d0_rows = self.solo_mtp_pending + 1;
                for (0..self.solo_mtp_pending) |pi| d0_toks[pi] = self.solo_mtp_pending_toks[pi];
                d0_toks[self.solo_mtp_pending] = req.pending_token;
                const h_src = if (self.solo_mtp_pending_from_main) self.main_gpu.registerPtr("res_hc", 0) else self.prev_h_dev;
                try mtp.setStepAsync(self.solo_mtp_pos - self.solo_mtp_pending, d0_rows);
                try mtp.writeRowsAsync("tokens", std.mem.sliceAsBytes(d0_toks[0..d0_rows]));
                try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), h_src, d0_rows * hc_row_bytes, mtp.stream);
                self.solo_mtp_pending = 0;
                self.solo_mtp_pending_from_main = false;
            } else {
                const h_src = if (d_idx == 1) mtp.registerPtr("res_hc", d0_rows - 1) else mtp.registerPtr("res_hc", 0);
                try mtp.setStepAsync(self.solo_mtp_pos + @as(u32, @intCast(d_idx)), 1);
                try mtp.writeRowsAsync("tokens", std.mem.asBytes(&d_in));
                try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), h_src, hc_row_bytes, mtp.stream);
            }
            try mtp.enqueue(.phases_graph);
            var mtp_top1: [2]u32 = undefined;
            try mtp.readInts("top1", &mtp_top1);
            const draft_tok = mtp_top1[0];
            const margin: f32 = @bitCast(mtp_top1[1]);
            pass_tokens[1 + d_idx] = draft_tok;
            d_in = draft_tok;
            actual_k += 1;
            if (self.tok.isStopToken(draft_tok)) break;
            if (req.opts.margin_thresh) |thresh| {
                if (margin < thresh) break;
            }
        }
    }

    const verify_rows = 1 + actual_k;
    const first_lp = req.pos >> page_shift;
    const last_lp = (req.pos + verify_rows - 1) >> page_shift;
    try self.ensureWritablePages(req, first_lp, last_lp);

    if (comptime spec.has_ple) {
        var local_win: [2 + max_rows]u32 = undefined;
        const prefix_len = @min(@as(usize, 2), req.pos);
        for (0..prefix_len) |i| local_win[i] = req.tokens.items[req.pos - prefix_len + i];
        for (0..verify_rows) |i| local_win[prefix_len + i] = pass_tokens[i];
        for (0..verify_rows) |i| {
            const pv = try self.ple.gather(self.io, local_win[0 .. prefix_len + verify_rows], prefix_len + i);
            @memcpy(self.ple_batch[i * ple_dim ..][0..ple_dim], pv);
        }
    }

    try self.main_gpu.setStepFlagsAsync(0);
    try self.main_gpu.setRopeDeltaAsync(req.rope_delta);
    try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
    try self.main_gpu.setStepAsync(@intCast(req.pos), verify_rows);
    try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(pass_tokens[0..verify_rows]));
    if (comptime spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. verify_rows * ple_dim]));
    if (comptime spec.is_moe) {
        if (self.elastic_pool) |*ep| ep.armHybridIfActive();
    }
    try self.main_gpu.enqueue(.phases_graph);

    var verify_top1: [2 * max_rows]u32 = undefined;
    try self.main_gpu.readInts("top1", verify_top1[0 .. 2 * verify_rows]);

    const drafts = pass_tokens[1 .. 1 + actual_k];
    const top1_slice = verify_top1[0 .. 2 * verify_rows];
    const decision = if (shouldReadLogits(self.asd_cfg, drafts, top1_slice)) blk: {
        const rows_logits = self.logits_batch[0 .. verify_rows * vocab_size];
        try self.main_gpu.readRows("logits", rows_logits);
        break :blk selectAcceptedPrefixFromLogits(self.asd_cfg, drafts, top1_slice, rows_logits, vocab_size);
    } else selectStrictFromTop1(drafts, top1_slice);
    self.asd_stats.record(decision);

    const accepted = decision.accepted_count;
    var emitted: [max_rows]u32 = undefined;
    for (0..accepted) |i| emitted[i] = pass_tokens[i + 1];
    emitted[accepted] = decision.bonus_token;

    const n_emit = 1 + accepted;
    req.stats.mtp_drafted += actual_k;
    req.stats.mtp_accepted += accepted;

    var committed: u32 = 0;
    for (0..n_emit) |i| {
        req.pos += 1;
        committed += 1;
        try self.commitEmittedToken(req, emitted[i]);
        if (req.status != .decoding) break;
    }

    if (req.status == .decoding) {
        if (lookup_k > 0) {
            const catch_rows = n_emit;
            try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.prev_h_dev, hc_row_bytes, mtp.stream);
            if (accepted >= 1) {
                try cuda.memory.copyDtoDAsync(
                    mtp.registerPtr("mtp_h", 1),
                    self.main_gpu.registerPtr("res_hc", 0),
                    accepted * hc_row_bytes,
                    mtp.stream,
                );
            }
            try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", accepted), hc_row_bytes, mtp.stream);
            try mtp.setPosition(self.solo_mtp_pos);
            try mtp.setRows(catch_rows);
            try mtp.writeRows("tokens", std.mem.sliceAsBytes(pass_tokens[0..catch_rows]));
            try mtp.runGraph(self.catchup_graphs[catch_rows - 1].?);
            self.solo_mtp_pos += n_emit;
            self.solo_mtp_pending = 0;
            self.solo_mtp_pending_from_main = false;
        } else {
            self.solo_mtp_pos += n_emit;
            self.solo_mtp_pending = accepted;
            self.solo_mtp_pending_from_main = true;
            for (0..accepted) |i| self.solo_mtp_pending_toks[i] = pass_tokens[i + 1];
        }
    }
    if (comptime spec.is_moe) {
        if (self.elastic_pool) |*ep| {
            if (!ep.isFullyResident()) {
                try self.main_gpu.readMoeLog(self.moe_log_buf);
                try ep.onDecodeStep(self.moe_log_buf, max_rows, verify_rows, self.main_gpu.stream);
            }
        }
    }
    return committed;
}

test "strict default (disabled and eps=0) matches exact first-mismatch truncation" {
    const drafts = [_]u32{ 10, 20, 30, 40 };
    const rows = [_]VerifiedRow{
        .{ .target_argmax = 10, .target_max_logit = 9.0, .target_draft_logit = 9.0 },
        .{ .target_argmax = 99, .target_max_logit = 8.0, .target_draft_logit = 7.99 },
        .{ .target_argmax = 30, .target_max_logit = 10.0, .target_draft_logit = 10.0 },
        .{ .target_argmax = 40, .target_max_logit = 11.0, .target_draft_logit = 11.0 },
    };
    const bonus: u32 = 55;

    // Default config: disabled, eps = 0.0.
    const d_default = selectAcceptedPrefix(.{}, &drafts, &rows, bonus);
    try std.testing.expectEqual(@as(u32, 1), d_default.accepted_count);
    try std.testing.expectEqual(@as(u32, 1), d_default.strict_accepted);
    try std.testing.expectEqual(@as(u8, 0), d_default.relaxed_count);
    try std.testing.expectEqual(@as(u32, 0), d_default.salvaged_suffix_tokens);
    try std.testing.expectEqual(@as(f32, 0.0), d_default.total_regret);
    try std.testing.expectEqual(@as(u32, 99), d_default.bonus_token);

    // Explicitly enabled with eps = 0.0 still stays strict.
    const d_zero = selectAcceptedPrefix(.{ .enabled = true, .regret_eps = 0.0 }, &drafts, &rows, bonus);
    try std.testing.expectEqual(d_default, d_zero);

    // Disabled with non-zero eps stays strict.
    const d_disabled = selectAcceptedPrefix(.{ .enabled = false, .regret_eps = 1.0 }, &drafts, &rows, bonus);
    try std.testing.expectEqual(d_default, d_disabled);

    // All-match case returns all drafts + bonus token.
    const all_match_rows = [_]VerifiedRow{
        .{ .target_argmax = 10, .target_max_logit = 9.0, .target_draft_logit = 9.0 },
        .{ .target_argmax = 20, .target_max_logit = 8.0, .target_draft_logit = 8.0 },
        .{ .target_argmax = 30, .target_max_logit = 10.0, .target_draft_logit = 10.0 },
        .{ .target_argmax = 40, .target_max_logit = 11.0, .target_draft_logit = 11.0 },
    };
    const d_all = selectAcceptedPrefix(.{}, &drafts, &all_match_rows, bonus);
    try std.testing.expectEqual(@as(u32, 4), d_all.accepted_count);
    try std.testing.expectEqual(@as(u32, 4), d_all.strict_accepted);
    try std.testing.expectEqual(@as(u32, 55), d_all.bonus_token);

    // Empty draft slice returns bonus token directly.
    const d_empty = selectAcceptedPrefix(.{}, &.{}, &.{}, 777);
    try std.testing.expectEqual(@as(u32, 0), d_empty.accepted_count);
    try std.testing.expectEqual(@as(u32, 777), d_empty.bonus_token);
}

test "isolated low-regret mismatch followed by matching suffix salvages entire suffix" {
    const drafts = [_]u32{ 10, 20, 30, 40 };
    const rows = [_]VerifiedRow{
        .{ .target_argmax = 10, .target_max_logit = 9.0, .target_draft_logit = 9.0 },
        .{ .target_argmax = 99, .target_max_logit = 8.08, .target_draft_logit = 8.00 }, // Δlogit = 0.08 <= 0.10
        .{ .target_argmax = 30, .target_max_logit = 10.0, .target_draft_logit = 10.0 },
        .{ .target_argmax = 40, .target_max_logit = 11.0, .target_draft_logit = 11.0 },
    };
    const cfg = AsdConfig.withEps(0.10);
    const d = selectAcceptedPrefix(cfg, &drafts, &rows, 50);

    try std.testing.expectEqual(@as(u32, 4), d.accepted_count);
    try std.testing.expectEqual(@as(u32, 1), d.strict_accepted);
    try std.testing.expectEqual(@as(u8, 1), d.relaxed_count);
    try std.testing.expectEqual(@as(u32, 2), d.salvaged_suffix_tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 0.08), d.total_regret, 1e-5);
    try std.testing.expectEqual(@as(u32, 50), d.bonus_token);

    var stats: AsdStats = .{};
    stats.record(d);
    try std.testing.expectEqual(@as(u64, 1), stats.steps);
    try std.testing.expectEqual(@as(u64, 1), stats.strict_accepted);
    try std.testing.expectEqual(@as(u64, 4), stats.asd_accepted);
    try std.testing.expectEqual(@as(u64, 1), stats.relaxed_tokens);
    try std.testing.expectEqual(@as(u64, 2), stats.salvaged_suffix_tokens);
    try std.testing.expectEqual(@as(u64, 3), stats.extraAcceptedTokens());
    try std.testing.expectApproxEqAbs(@as(f64, 0.08), stats.cumulative_regret, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), stats.meanAsdAccepted(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), stats.meanStrictAccepted(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.08), stats.meanRegretPerRelaxed(), 1e-5);
}

test "low-regret mismatch at last position rejected when require_suffix_match is true" {
    const drafts = [_]u32{ 10, 20, 30 };
    const rows = [_]VerifiedRow{
        .{ .target_argmax = 10, .target_max_logit = 9.0, .target_draft_logit = 9.0 },
        .{ .target_argmax = 20, .target_max_logit = 8.5, .target_draft_logit = 8.5 },
        .{ .target_argmax = 99, .target_max_logit = 7.05, .target_draft_logit = 7.00 }, // last pos, Δ = 0.05
    };

    const strict_suffix_cfg: AsdConfig = .{
        .enabled = true,
        .regret_eps = 0.10,
        .require_suffix_match = true,
    };
    const d_rej = selectAcceptedPrefix(strict_suffix_cfg, &drafts, &rows, 40);
    try std.testing.expectEqual(@as(u32, 2), d_rej.accepted_count);
    try std.testing.expectEqual(@as(u32, 2), d_rej.strict_accepted);
    try std.testing.expectEqual(@as(u8, 0), d_rej.relaxed_count);
    try std.testing.expectEqual(@as(u32, 0), d_rej.salvaged_suffix_tokens);
    try std.testing.expectEqual(@as(f32, 0.0), d_rej.total_regret);
    try std.testing.expectEqual(@as(u32, 99), d_rej.bonus_token);

    // With require_suffix_match = false, the trailing near-tie is accepted.
    const relaxed_end_cfg: AsdConfig = .{
        .enabled = true,
        .regret_eps = 0.10,
        .require_suffix_match = false,
    };
    const d_acc = selectAcceptedPrefix(relaxed_end_cfg, &drafts, &rows, 40);
    try std.testing.expectEqual(@as(u32, 3), d_acc.accepted_count);
    try std.testing.expectEqual(@as(u8, 1), d_acc.relaxed_count);
    try std.testing.expectEqual(@as(u32, 0), d_acc.salvaged_suffix_tokens);
    try std.testing.expectEqual(@as(u32, 40), d_acc.bonus_token);
}

test "high-regret mismatch is rejected even when full suffix matches" {
    const drafts = [_]u32{ 10, 20, 30, 40 };
    const rows = [_]VerifiedRow{
        .{ .target_argmax = 10, .target_max_logit = 9.0, .target_draft_logit = 9.0 },
        .{ .target_argmax = 99, .target_max_logit = 8.50, .target_draft_logit = 8.00 }, // Δlogit = 0.50 > 0.10
        .{ .target_argmax = 30, .target_max_logit = 10.0, .target_draft_logit = 10.0 },
        .{ .target_argmax = 40, .target_max_logit = 11.0, .target_draft_logit = 11.0 },
    };
    const d = selectAcceptedPrefix(AsdConfig.withEps(0.10), &drafts, &rows, 50);
    try std.testing.expectEqual(@as(u32, 1), d.accepted_count);
    try std.testing.expectEqual(@as(u8, 0), d.relaxed_count);
    try std.testing.expectEqual(@as(u32, 0), d.salvaged_suffix_tokens);
    try std.testing.expectEqual(@as(f32, 0.0), d.total_regret);
    try std.testing.expectEqual(@as(u32, 99), d.bonus_token);

    // NaN / Inf logits are also never relaxed.
    const nan_rows = [_]VerifiedRow{
        .{ .target_argmax = 10, .target_max_logit = 9.0, .target_draft_logit = 9.0 },
        .{ .target_argmax = 99, .target_max_logit = std.math.nan(f32), .target_draft_logit = 8.0 },
        .{ .target_argmax = 30, .target_max_logit = 10.0, .target_draft_logit = 10.0 },
    };
    const d_nan = selectAcceptedPrefix(AsdConfig.withEps(0.50), drafts[0..3], &nan_rows, 50);
    try std.testing.expectEqual(@as(u32, 1), d_nan.accepted_count);
    try std.testing.expectEqual(@as(u8, 0), d_nan.relaxed_count);
}

test "max_regret_budget and max_relaxed_mismatches cap multi-mismatch relaxation and rollback trailing mismatches" {
    const drafts = [_]u32{ 1, 2, 3, 4, 5 };
    const rows = [_]VerifiedRow{
        .{ .target_argmax = 10, .target_max_logit = 5.06, .target_draft_logit = 5.00 }, // Δ = 0.06
        .{ .target_argmax = 2, .target_max_logit = 6.00, .target_draft_logit = 6.00 }, // match
        .{ .target_argmax = 30, .target_max_logit = 5.06, .target_draft_logit = 5.00 }, // Δ = 0.06 (cum = 0.12)
        .{ .target_argmax = 4, .target_max_logit = 7.00, .target_draft_logit = 7.00 }, // match
        .{ .target_argmax = 50, .target_max_logit = 5.02, .target_draft_logit = 5.00 }, // trailing low-regret mismatch
    };

    // Budget = 0.10 allows mismatch #0 (0.06) + match #1, then stops before mismatch #2 (0.12 > 0.10).
    const budget_cfg: AsdConfig = .{
        .enabled = true,
        .regret_eps = 0.10,
        .max_regret_budget = 0.10,
        .max_relaxed_mismatches = 3,
        .require_suffix_match = true,
    };
    const d_budget = selectAcceptedPrefix(budget_cfg, &drafts, &rows, 99);
    try std.testing.expectEqual(@as(u32, 2), d_budget.accepted_count);
    try std.testing.expectEqual(@as(u8, 1), d_budget.relaxed_count);
    try std.testing.expectEqual(@as(u32, 1), d_budget.salvaged_suffix_tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 0.06), d_budget.total_regret, 1e-5);
    try std.testing.expectEqual(@as(u32, 30), d_budget.bonus_token);

    // Budget = 0.20, max_relaxed = 1: still stops before mismatch #2 due to mismatch count cap.
    const count_cfg: AsdConfig = .{
        .enabled = true,
        .regret_eps = 0.10,
        .max_regret_budget = 0.20,
        .max_relaxed_mismatches = 1,
        .require_suffix_match = true,
    };
    const d_count = selectAcceptedPrefix(count_cfg, &drafts, &rows, 99);
    try std.testing.expectEqual(@as(u32, 2), d_count.accepted_count);
    try std.testing.expectEqual(@as(u8, 1), d_count.relaxed_count);
    try std.testing.expectEqual(@as(u32, 30), d_count.bonus_token);

    // Budget = 0.20, max_relaxed = 3: bridges #0 and #2 to salvage #1 and #3,
    // and cleanly rolls back trailing mismatch #4 (no match after #4).
    const wide_cfg: AsdConfig = .{
        .enabled = true,
        .regret_eps = 0.10,
        .max_regret_budget = 0.20,
        .max_relaxed_mismatches = 3,
        .require_suffix_match = true,
    };
    const d_wide = selectAcceptedPrefix(wide_cfg, &drafts, &rows, 99);
    try std.testing.expectEqual(@as(u32, 4), d_wide.accepted_count);
    try std.testing.expectEqual(@as(u8, 2), d_wide.relaxed_count);
    try std.testing.expectEqual(@as(u32, 2), d_wide.salvaged_suffix_tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 0.12), d_wide.total_regret, 1e-5);
    try std.testing.expectEqual(@as(u32, 50), d_wide.bonus_token);
}

test "logits-backed selectors and shouldReadLogits gate work with zero heap allocations" {
    // 5 rows (4 drafts + 1 bonus), vocab_size = 6.
    const vocab: usize = 6;
    const drafts = [_]u32{ 1, 2, 3, 4 };
    const logits = [_]f32{
        // row 0: argmax = 1 (exact match)
        0.0,  5.0, 1.0,  0.0, 0.0, 0.0,
        // row 1: argmax = 0 (logit 4.07), draft = 2 (logit 4.00) -> Δ = 0.07
        4.07, 1.0, 4.00, 0.0, 0.0, 0.0,
        // row 2: argmax = 3 (exact match)
        0.0,  0.0, 0.0,  6.0, 1.0, 0.0,
        // row 3: argmax = 4 (exact match)
        0.0,  0.0, 0.0,  0.0, 7.0, 1.0,
        // row 4 (bonus): argmax = 5
        0.0,  0.0, 0.0,  0.0, 0.0, 8.0,
    };
    const top1 = [_]u32{ 1, 0, 0, 0, 3, 0, 4, 0, 5, 0 };

    const cfg = AsdConfig.withEps(0.10);
    try std.testing.expect(!shouldReadLogits(.{}, &drafts, &top1));
    try std.testing.expect(shouldReadLogits(cfg, &drafts, &top1));

    // When no suffix token matches after first mismatch, shouldReadLogits returns false (0 PCIe copy).
    const no_suffix_top1 = [_]u32{ 1, 0, 0, 0, 0, 0, 0, 0, 5, 0 };
    try std.testing.expect(!shouldReadLogits(cfg, &drafts, &no_suffix_top1));

    // When all drafts match strictly, shouldReadLogits returns false (0 PCIe copy).
    const all_match_top1 = [_]u32{ 1, 0, 2, 0, 3, 0, 4, 0, 5, 0 };
    try std.testing.expect(!shouldReadLogits(cfg, &drafts, &all_match_top1));

    // Both O(1) top1+logits and full-logits selectors agree with each other and allocate 0 bytes.
    const d_top1 = selectAcceptedPrefixFromLogits(cfg, &drafts, &top1, &logits, vocab);
    const d_full = selectAcceptedPrefixFromFullLogits(cfg, &drafts, &logits, vocab);
    try std.testing.expectEqual(d_top1, d_full);
    try std.testing.expectEqual(@as(u32, 4), d_top1.accepted_count);
    try std.testing.expectEqual(@as(u32, 1), d_top1.strict_accepted);
    try std.testing.expectEqual(@as(u8, 1), d_top1.relaxed_count);
    try std.testing.expectEqual(@as(u32, 2), d_top1.salvaged_suffix_tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 0.07), d_top1.total_regret, 1e-5);
    try std.testing.expectEqual(@as(u32, 5), d_top1.bonus_token);

    // Strict mode via logits wrapper stays bit-exact with selectStrictFromTop1.
    const d_strict_wrap = selectAcceptedPrefixFromLogits(.{}, &drafts, &top1, &logits, vocab);
    const d_strict_fast = selectStrictFromTop1(&drafts, &top1);
    try std.testing.expectEqual(d_strict_fast, d_strict_wrap);
    try std.testing.expectEqual(@as(u32, 1), d_strict_wrap.accepted_count);
    try std.testing.expectEqual(@as(u32, 0), d_strict_wrap.bonus_token);

    // Zero-allocation contract: none of the hot verification entrypoints accept an Allocator,
    // and repeated sweep evaluation succeeds under a failing allocator.
    const sweep_runner = struct {
        fn run(_: std.mem.Allocator, d: []const u32, t1: []const u32, lg: []const f32, v: usize) !AsdStats {
            var st: AsdStats = .{};
            for ([_]f32{ 0.0, 0.05, 0.1, 0.25, 0.5 }) |eps| {
                const c = AsdConfig.withEps(eps);
                const dec = if (shouldReadLogits(c, d, t1))
                    selectAcceptedPrefixFromLogits(c, d, t1, lg, v)
                else
                    selectStrictFromTop1(d, t1);
                st.record(dec);
            }
            return st;
        }
    };
    const sweep_stats = try sweep_runner.run(std.testing.failing_allocator, &drafts, &top1, &logits, vocab);
    try std.testing.expectEqual(@as(u64, 5), sweep_stats.steps);
    try std.testing.expectEqual(@as(u64, 5), sweep_stats.strict_accepted);
    // eps = 0.0 (1) + eps = 0.05 (1, since 0.07 > 0.05) + eps = 0.1/0.25/0.5 (4 each) = 14.
    try std.testing.expectEqual(@as(u64, 14), sweep_stats.asd_accepted);
    try std.testing.expectEqual(@as(u64, 3), sweep_stats.relaxed_tokens);
    try std.testing.expectEqual(@as(u64, 6), sweep_stats.salvaged_suffix_tokens);
}

test "consecutive mismatches roll back when second exceeds budget and edge configs stay safe" {
    const drafts = [_]u32{ 1, 2, 3 };
    const rows = [_]VerifiedRow{
        .{ .target_argmax = 10, .target_max_logit = 5.06, .target_draft_logit = 5.00 }, // Δ = 0.06
        .{ .target_argmax = 20, .target_max_logit = 5.06, .target_draft_logit = 5.00 }, // Δ = 0.06 (cum 0.12 > 0.10)
        .{ .target_argmax = 3, .target_max_logit = 9.00, .target_draft_logit = 9.00 }, // unreachable match
    };
    const cfg: AsdConfig = .{
        .enabled = true,
        .regret_eps = 0.10,
        .max_regret_budget = 0.10,
        .max_relaxed_mismatches = 2,
        .require_suffix_match = true,
    };
    const d = selectAcceptedPrefix(cfg, &drafts, &rows, 99);
    try std.testing.expectEqual(@as(u32, 0), d.accepted_count);
    try std.testing.expectEqual(@as(u8, 0), d.relaxed_count);
    try std.testing.expectEqual(@as(u32, 0), d.salvaged_suffix_tokens);
    try std.testing.expectEqual(@as(f32, 0.0), d.total_regret);
    try std.testing.expectEqual(@as(u32, 10), d.bonus_token);

    // Non-positive and non-finite eps values disable ASD safely.
    try std.testing.expect(!AsdConfig.withEps(0.0).isActive());
    try std.testing.expect(!AsdConfig.withEps(-0.25).isActive());
    try std.testing.expect(!AsdConfig.withEps(std.math.nan(f32)).isActive());
    try std.testing.expect(!AsdConfig.withEps(std.math.inf(f32)).isActive());
    try std.testing.expect(AsdConfig.withEps(0.05).isActive());

    var stats: AsdStats = .{};
    stats.record(d);
    try std.testing.expectEqual(@as(u64, 1), stats.steps);
    stats.reset();
    try std.testing.expectEqual(@as(u64, 0), stats.steps);
    try std.testing.expectEqual(@as(f64, 0.0), stats.meanAsdAccepted());
    try std.testing.expectEqual(@as(f64, 0.0), stats.meanStrictAccepted());
    try std.testing.expectEqual(@as(f64, 0.0), stats.meanRegretPerRelaxed());
}
