//! Token sampling for greedy and stochastic decoding, including exact
//! speculative rejection sampling for MTP (`blk.40`) without copying draft
//! logits off the GPU.
//!
//! When drafting greedily (`q(x) = 1_{x = d}`), accepting draft `d` with
//! probability `p(d)` and otherwise resampling from `p(x) / (1 - p(d))` over
//! `x != d` yields the **exact** target distribution `p(x)`:
//! - `P(emit d) = p(d)`
//! - `P(emit x != d) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x)`.

const std = @import("std");

/// Sampling hyperparameters for one generation request.
pub const Params = struct {
    /// Softmax temperature (`<= 1e-4` selects deterministic greedy argmax).
    temperature: f32 = 0.0,
    /// Nucleus probability threshold in `(0, 1]`.
    top_p: f32 = 0.95,
    /// Top-K candidate shortlist (`0` or `> max_top_k` clamps to `max_top_k`; `1` = greedy).
    top_k: u32 = 40,
    /// PRNG seed (`0` picks a non-deterministic timestamp-derived seed in session).
    seed: u64 = 0,

    /// Maximum top-K shortlist retained on the stack.
    pub const max_top_k: usize = 256;

    /// True when deterministic argmax decoding applies (enables 0-copy GPU `top1` fast path).
    pub fn isGreedy(self: Params) bool {
        return self.temperature <= 1e-4 or self.top_k == 1;
    }
};

/// Outcome of verifying one speculative draft token against target logits.
pub const SpecOutcome = struct {
    accepted: bool,
    token: u32,
};

const Candidate = struct {
    id: u32,
    logit: f32,
    prob: f32 = 0,
};

/// Deterministic argmax over `logits` (lowest index breaks ties, matching on-device `argmaxPhases`).
pub fn argmax(logits: []const f32) u32 {
    var best_val: f32 = -std.math.inf(f32);
    var best_id: u32 = 0;
    for (logits, 0..) |val, idx| {
        if (val > best_val) {
            best_val = val;
            best_id = @intCast(idx);
        }
    }
    return best_id;
}

/// Stateful token sampler backed by `Xoshiro256`.
pub const Sampler = struct {
    prng: std.Random.DefaultPrng,

    /// Initializes the sampler with `seed`.
    pub fn init(seed: u64) Sampler {
        return .{ .prng = std.Random.DefaultPrng.init(seed) };
    }

    /// Samples one token from `logits` according to `params`.
    pub fn sample(self: *Sampler, logits: []const f32, params: Params) u32 {
        if (params.isGreedy()) return argmax(logits);
        var buf: [Params.max_top_k]Candidate = undefined;
        const count = buildDistribution(logits, params, &buf);
        return self.drawFrom(buf[0..count]);
    }

    /// Verifies `draft_tok` against `target_logits` using exact point-mass
    /// speculative rejection sampling: preserves the exact `sample(target_logits, params)`
    /// marginal distribution while accepting whenever `u < p_target(draft_tok)`.
    pub fn verifyDraft(self: *Sampler, draft_tok: u32, target_logits: []const f32, params: Params) SpecOutcome {
        if (params.isGreedy()) {
            const top = argmax(target_logits);
            return .{ .accepted = top == draft_tok, .token = top };
        }
        var buf: [Params.max_top_k]Candidate = undefined;
        const count = buildDistribution(target_logits, params, &buf);

        var draft_slot: ?usize = null;
        var draft_prob: f32 = 0;
        for (buf[0..count], 0..) |cand, i| {
            if (cand.id == draft_tok) {
                draft_slot = i;
                draft_prob = cand.prob;
                break;
            }
        }

        const u_accept = self.prng.random().float(f32);
        if (u_accept < draft_prob) {
            return .{ .accepted = true, .token = draft_tok };
        }

        // Rejected: sample from residual distribution `p(x) / (1 - p(draft))` over `x != draft`.
        if (draft_slot) |slot| {
            buf[slot].prob = 0;
            const remain = 1.0 - draft_prob;
            if (remain <= 1e-7) {
                // Degenerate case where `draft_tok` held ~100% mass.
                return .{ .accepted = true, .token = draft_tok };
            }
            const inv_remain = 1.0 / remain;
            for (buf[0..count]) |*cand| cand.prob *= inv_remain;
        }
        return .{ .accepted = false, .token = self.drawFrom(buf[0..count]) };
    }

    fn drawFrom(self: *Sampler, cands: []const Candidate) u32 {
        const u = self.prng.random().float(f32);
        var cdf: f32 = 0;
        for (cands) |cand| {
            cdf += cand.prob;
            if (u <= cdf and cand.prob > 0) return cand.id;
        }
        // Fallback to highest-probability non-zero entry (floating-point rounding tail).
        for (cands) |cand| {
            if (cand.prob > 0) return cand.id;
        }
        return cands[0].id;
    }
};

/// Selects top-K candidates, applies temperature scaling and nucleus top-P
/// truncation, and normalizes `buf[0..count]` probabilities to sum to 1.
fn buildDistribution(logits: []const f32, params: Params, buf: *[Params.max_top_k]Candidate) usize {
    const k_limit: usize = if (params.top_k == 0 or params.top_k > Params.max_top_k)
        Params.max_top_k
    else
        @min(@as(usize, params.top_k), logits.len);

    // Single-pass top-K maintenance using a small min-tracked array (`k_limit <= 256`).
    var count: usize = 0;
    var min_val: f32 = std.math.inf(f32);
    var min_idx: usize = 0;

    for (logits, 0..) |val, idx| {
        if (count < k_limit) {
            buf[count] = .{ .id = @intCast(idx), .logit = val };
            if (val < min_val) {
                min_val = val;
                min_idx = count;
            }
            count += 1;
        } else if (val > min_val) {
            buf[min_idx] = .{ .id = @intCast(idx), .logit = val };
            // Refresh minimum slot in `buf[0..count]`.
            var new_min = buf[0].logit;
            var new_min_idx: usize = 0;
            for (buf[1..count], 1..) |c, i| {
                if (c.logit < new_min) {
                    new_min = c.logit;
                    new_min_idx = i;
                }
            }
            min_val = new_min;
            min_idx = new_min_idx;
        }
    }

    // Sort descending by logit (lowest ID breaks ties).
    std.mem.sort(Candidate, buf[0..count], {}, struct {
        fn lessThan(_: void, lhs: Candidate, rhs: Candidate) bool {
            if (lhs.logit != rhs.logit) return lhs.logit > rhs.logit;
            return lhs.id < rhs.id;
        }
    }.lessThan);

    const inv_temp: f32 = 1.0 / @max(params.temperature, 1e-4);
    const max_logit = buf[0].logit;
    var sum_exp: f32 = 0;
    for (buf[0..count]) |*cand| {
        const w = @exp((cand.logit - max_logit) * inv_temp);
        cand.prob = w;
        sum_exp += w;
    }
    const inv_sum = 1.0 / sum_exp;
    for (buf[0..count]) |*cand| cand.prob *= inv_sum;

    // Nucleus top-P truncation (always keep at least 1 token).
    const top_p = std.math.clamp(params.top_p, 1e-6, 1.0);
    if (top_p < 1.0) {
        var cum: f32 = 0;
        var kept: usize = 0;
        for (buf[0..count]) |cand| {
            cum += cand.prob;
            kept += 1;
            if (cum >= top_p) break;
        }
        const inv_kept = 1.0 / cum;
        for (buf[0..kept]) |*cand| cand.prob *= inv_kept;
        return kept;
    }
    return count;
}

test "greedy sampling and exact speculative rejection distribution match target" {
    const logits = [_]f32{ 1.0, 2.0, 1.5, 0.5 };
    var sampler = Sampler.init(42);
    try std.testing.expectEqual(@as(u32, 1), sampler.sample(&logits, .{ .temperature = 0.0 }));

    // Empirical check: 40,000 draws of `verifyDraft(draft=0)` must match exact softmax probabilities.
    const params: Params = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 4 };
    var exact_buf: [Params.max_top_k]Candidate = undefined;
    const n = buildDistribution(&logits, params, &exact_buf);
    var expected: [4]f64 = @splat(0);
    for (exact_buf[0..n]) |c| expected[c.id] = c.prob;

    var counts = [_]u32{ 0, 0, 0, 0 };
    const trials: usize = 40_000;
    for (0..trials) |_| {
        const res = sampler.verifyDraft(0, &logits, params);
        counts[res.token] += 1;
    }
    for (0..4) |id| {
        const empirical = @as(f64, @floatFromInt(counts[id])) / @as(f64, @floatFromInt(trials));
        try std.testing.expect(@abs(empirical - expected[id]) < 0.01);
    }
}
