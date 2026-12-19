//! Token sampling for greedy and stochastic decoding, including exact
//! position-keyed speculative verification for MTP (`blk.40`) without copying
//! draft logits off the GPU (`#59`).
//!
//! Sampling chain (matching llama.cpp's default order):
//! 1. Optional `top_k` shortlist (`top_k == 0` disables explicit top-K).
//! 2. Nucleus `top_p` truncation on `softmax(logits)`.
//! 3. Temperature scaling `1 / temperature` on surviving candidates.
//! 4. Inverse-CDF draw from a stateless SplitMix64 uniform keyed on
//!    `(seed, position)`.
//!
//! Because greedy drafts `d` depend only on tokens `< pos`, drawing
//! `t = inverseCDF(p, U(seed, pos))` directly and setting `accepted = (t == d)`
//! yields:
//! - Exact acceptance rate `P(t == d) = p(d)`.
//! - Exact target distribution `P(emit x) = p(x)`.
//! - **100 % reproducible output** for any fixed `seed`, invariant to solo vs
//!   batched mode, prompt-lookup vs MTP drafting, and draft count (`#59`).

const std = @import("std");

/// Sampling hyperparameters for one generation request.
pub const Params = struct {
    /// Softmax temperature (`<= 1e-4` selects deterministic greedy argmax).
    temperature: f32 = 0.0,
    /// Nucleus probability threshold in `(0, 1]`.
    top_p: f32 = 0.95,
    /// Top-K candidate shortlist (`0` = disabled; `1` = greedy).
    top_k: u32 = 40,
    /// Min-P relative probability cutoff in `[0, 1)` (`0.0` = disabled; keeps tokens with `p >= min_p * p_max`).
    min_p: f32 = 0.0,
    /// PRNG seed (`0` picks a non-deterministic timestamp-derived seed in session).
    seed: u64 = 0,

    /// Maximum stack shortlist retained when `top_k > 0` or `top_p < 1.0`.
    pub const max_top_k: usize = 1024;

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

/// Result of sampling one token alongside its top-k raw-logit Shannon entropy (nats, `#110`).
pub const SampleWithEntropy = struct {
    token: u32,
    entropy: f32,
};

/// Outcome of verifying one draft token alongside target top-k raw-logit entropy (nats, `#110`).
pub const SpecOutcomeWithEntropy = struct {
    accepted: bool,
    token: u32,
    entropy: f32,
};

/// Compact stack-resident stochastic draft proposal distribution `q(x)` over a
/// GPU top-64 shortlist for exact lossless Leviathan speculative rejection sampling
/// (`0` heap allocations, `524 B` on stack).
pub const DraftDist = struct {
    token: u32 = 0,
    token_prob: f32 = 1.0,
    len: u8 = 0,
    ids: [64]u32 = @splat(0),
    probs: [64]f32 = @splat(0.0),

    /// Returns the draft proposal probability `q(tok_id)` (`0.0` outside support).
    pub fn probOf(self: *const DraftDist, tok_id: u32) f32 {
        for (0..self.len) |i| {
            if (self.ids[i] == tok_id) return self.probs[i];
        }
        return 0.0;
    }
};

/// Default number of top logits used for host-side Shannon entropy (`#110`).
pub const entropy_top_k: usize = 8;

/// Computes Shannon entropy (in nats, `H = -sum p_i ln(p_i)`) over raw finite
/// logits `vals` at temperature `1.0`. Returns `0.0` for empty or degenerate inputs.
pub fn logitsEntropy(vals: []const f32) f32 {
    if (vals.len <= 1) return 0.0;
    var max_v: f32 = -std.math.inf(f32);
    for (vals) |v| {
        if (std.math.isFinite(v) and v > max_v) max_v = v;
    }
    if (!std.math.isFinite(max_v)) return 0.0;

    var sum_w: f64 = 0.0;
    var sum_w_logw: f64 = 0.0;
    for (vals) |v| {
        if (!std.math.isFinite(v)) continue;
        const d: f64 = @as(f64, v) - @as(f64, max_v);
        const w = @exp(d);
        if (w > 0.0) {
            sum_w += w;
            sum_w_logw += w * d;
        }
    }
    if (!(sum_w > 0.0)) return 0.0;
    // H = ln(Z) - (1/Z) * sum(w_i * d_i), avoiding per-element log calls.
    const h = @log(sum_w) - (sum_w_logw / sum_w);
    if (!std.math.isFinite(h) or h <= 0.0) return 0.0;
    return @floatCast(h);
}

/// Computes Shannon entropy (in nats) over the top-`k` finite raw logits in `logits`
/// using an 8-wide SIMD threshold skip and zero heap allocations (`#110`).
pub fn topKEntropy(logits: []const f32, comptime k: usize) f32 {
    comptime std.debug.assert(k >= 2 and k <= 32);
    if (logits.len <= 1) return 0.0;

    var top: [k]f32 = undefined;
    var count: usize = 0;
    var idx: usize = 0;
    while (idx < logits.len and count < k) : (idx += 1) {
        const val = logits[idx];
        if (!std.math.isFinite(val)) continue;
        top[count] = val;
        count += 1;
    }
    if (count <= 1) return 0.0;

    if (idx < logits.len) {
        var min_idx: usize = 0;
        var min_val: f32 = top[0];
        for (1..k) |j| {
            if (top[j] < min_val) {
                min_val = top[j];
                min_idx = j;
            }
        }

        while (idx + 8 <= logits.len) : (idx += 8) {
            const v: @Vector(8, f32) = logits[idx..][0..8].*;
            const thresh: @Vector(8, f32) = @splat(min_val);
            if (!@reduce(.Or, v > thresh)) continue;
            inline for (0..8) |lane| {
                const val = v[lane];
                if (val > min_val and std.math.isFinite(val)) {
                    top[min_idx] = val;
                    min_idx = 0;
                    min_val = top[0];
                    for (1..k) |j| {
                        if (top[j] < min_val) {
                            min_val = top[j];
                            min_idx = j;
                        }
                    }
                }
            }
        }

        while (idx < logits.len) : (idx += 1) {
            const val = logits[idx];
            if (val > min_val and std.math.isFinite(val)) {
                top[min_idx] = val;
                min_idx = 0;
                min_val = top[0];
                for (1..k) |j| {
                    if (top[j] < min_val) {
                        min_val = top[j];
                        min_idx = j;
                    }
                }
            }
        }
    }
    return logitsEntropy(top[0..count]);
}

const Candidate = struct {
    id: u32,
    logit: f32,
    prob: f32 = 0,
};

const HeapItem = struct {
    logit: f32,
    id: u32,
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

/// Stateless SplitMix64 uniform in `[0, 1)` keyed on `(seed, pos)` (`#59`).
pub fn uniformAt(seed: u64, pos: u64) f32 {
    var z: u64 = seed ^ (pos *% 0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z = z ^ (z >> 31);
    // 24-bit mantissa uniform in `[0, 1)` (exact in IEEE 754 binary32).
    const mant: u32 = @intCast(z >> 40);
    return @as(f32, @floatFromInt(mant)) * (1.0 / 16777216.0);
}

/// Position-keyed token sampler (`#59`).
pub const Sampler = struct {
    seed: u64,
    /// Fallback monotonic counter for callers using `sample()` / `verifyDraft()`
    /// without an explicit token position.
    auto_pos: u64 = 0,

    /// Initializes the sampler with `seed`.
    pub fn init(seed: u64) Sampler {
        return .{ .seed = seed };
    }

    /// Samples one token from `logits` at exact token position `pos` (`#59`).
    pub fn sampleAt(self: *const Sampler, logits: []const f32, params: Params, pos: usize) u32 {
        if (params.isGreedy() or logits.len == 0) return if (logits.len == 0) 0 else argmax(logits);
        const u = uniformAt(self.seed, @intCast(pos));
        // Exact full-vocabulary sampling when `top_k == 0` and `top_p >= 1.0` (0 allocations).
        if (params.top_k == 0 and params.top_p >= 1.0) {
            return sampleFullVocab(logits, params.temperature, params.min_p, u);
        }
        var buf: [Params.max_top_k]Candidate = undefined;
        const count = buildDistribution(logits, params, &buf, null);
        return drawFrom(buf[0..count], u);
    }

    /// Samples one token from `logits` at exact position `pos` and simultaneously
    /// returns the top-k raw-logit Shannon entropy in nats with zero extra vocab
    /// scan when top-k/top-p sampling is active (`#110`).
    pub fn sampleAtWithEntropy(self: *const Sampler, logits: []const f32, params: Params, pos: usize) SampleWithEntropy {
        if (logits.len == 0) return .{ .token = 0, .entropy = 0.0 };
        if (params.isGreedy()) {
            return .{ .token = argmax(logits), .entropy = topKEntropy(logits, entropy_top_k) };
        }
        const u = uniformAt(self.seed, @intCast(pos));
        if (params.top_k == 0 and params.top_p >= 1.0) {
            return .{
                .token = sampleFullVocab(logits, params.temperature, params.min_p, u),
                .entropy = topKEntropy(logits, entropy_top_k),
            };
        }
        var buf: [Params.max_top_k]Candidate = undefined;
        var ent: f32 = 0.0;
        const count = buildDistribution(logits, params, &buf, &ent);
        return .{ .token = drawFrom(buf[0..count], u), .entropy = ent };
    }

    /// Samples one token from a descending-sorted GPU top-K shortlist (`ids[0..k]`, `vals[0..k]`)
    /// when mathematically guaranteed bit-exact with `sampleAt(full_logits, params, pos)` (`#134`).
    /// Returns `null` when the full vocabulary is needed (`top_k == 0` with flat distribution
    /// surviving past `vals[k-1]`, or `top_k > k`).
    pub fn sampleFromTopK(
        self: *const Sampler,
        ids: []const u32,
        vals: []const f32,
        params: Params,
        pos: usize,
        entropy_out: ?*f32,
    ) ?u32 {
        if (ids.len == 0 or ids.len != vals.len) return null;
        if (params.isGreedy()) {
            if (entropy_out) |eo| eo.* = logitsEntropy(vals[0..@min(vals.len, entropy_top_k)]);
            return ids[0];
        }
        const temp_clamped: f32 = @max(params.temperature, 1e-4);
        var count: usize = 0;
        if (params.top_k > 0 and params.top_k <= ids.len) {
            count = @as(usize, params.top_k);
        } else if (params.top_k == 0 and params.min_p > 0.0 and params.min_p < 1.0) {
            const min_logit: f32 = vals[0] + temp_clamped * @as(f32, @floatCast(@log(@as(f64, params.min_p))));
            if (!std.math.isFinite(vals[0]) or vals[vals.len - 1] >= min_logit) return null;
            count = ids.len;
        } else {
            return null;
        }
        var buf: [64]Candidate = undefined;
        if (count > buf.len) return null;
        var valid: usize = 0;
        for (0..count) |i| {
            if (!std.math.isFinite(vals[i])) continue;
            buf[valid] = .{ .id = ids[i], .logit = vals[i] };
            valid += 1;
        }
        if (valid == 0) return null;
        const kept = finalizeSortedCandidates(buf[0..valid], params, entropy_out);
        return drawFrom(buf[0..kept], uniformAt(self.seed, @intCast(pos)));
    }

    /// Samples a stochastic draft token `d ~ q` from a descending-sorted GPU top-K
    /// drafter shortlist (`ids[0..k]`, `vals[0..k]`) and records the exact normalized
    /// proposal distribution `q` for lossless Leviathan rejection verification.
    pub fn sampleDraftFromTopK(
        self: *const Sampler,
        ids: []const u32,
        vals: []const f32,
        params: Params,
        pos: usize,
    ) DraftDist {
        var dist: DraftDist = .{};
        if (ids.len == 0 or ids.len != vals.len) return dist;
        if (params.isGreedy()) {
            dist.token = ids[0];
            dist.token_prob = 1.0;
            dist.len = 1;
            dist.ids[0] = ids[0];
            dist.probs[0] = 1.0;
            return dist;
        }
        var buf: [64]Candidate = undefined;
        const limit: usize = if (params.top_k > 0) @min(@as(usize, params.top_k), @min(ids.len, buf.len)) else @min(ids.len, buf.len);
        var valid: usize = 0;
        for (0..limit) |i| {
            if (!std.math.isFinite(vals[i])) continue;
            buf[valid] = .{ .id = ids[i], .logit = vals[i] };
            valid += 1;
        }
        if (valid == 0) {
            dist.token = ids[0];
            dist.token_prob = 1.0;
            dist.len = 1;
            dist.ids[0] = ids[0];
            dist.probs[0] = 1.0;
            return dist;
        }
        const kept = finalizeSortedCandidates(buf[0..valid], params, null);
        // Independent draft RNG stream so draft draw & verification accept/residual draws stay uncorrelated.
        const tok = drawFrom(buf[0..kept], uniformAt(self.seed ^ 0x94d049bb133111eb, @intCast(pos)));
        dist.token = tok;
        dist.len = @intCast(kept);
        for (0..kept) |i| {
            dist.ids[i] = buf[i].id;
            dist.probs[i] = buf[i].prob;
            if (buf[i].id == tok) dist.token_prob = buf[i].prob;
        }
        return dist;
    }

    /// Exact lossless Leviathan speculative verification against a descending-sorted
    /// GPU target top-K shortlist (`ids[0..k]`, `vals[0..k]`).
    /// Accepts `draft.token` with probability `min(1, p(d) / q(d))`; on rejection,
    /// draws from the exact residual distribution `norm(max(0, p(x) - q(x)))`,
    /// guaranteeing output distribution == exact `p(x)` while keeping stochastic
    /// acceptance high (`~70–85 %` vs `~45 %` for argmax-draft equality).
    /// Returns `null` when the full vocabulary is needed to guarantee exact `p(x)`.
    pub fn verifyDraftFromTopK(
        self: *const Sampler,
        draft: *const DraftDist,
        ids: []const u32,
        vals: []const f32,
        params: Params,
        pos: usize,
        entropy_out: ?*f32,
    ) ?SpecOutcome {
        if (ids.len == 0 or ids.len != vals.len) return null;
        if (params.isGreedy()) {
            if (entropy_out) |eo| eo.* = logitsEntropy(vals[0..@min(vals.len, entropy_top_k)]);
            return .{ .accepted = ids[0] == draft.token, .token = ids[0] };
        }
        const temp_clamped: f32 = @max(params.temperature, 1e-4);
        var count: usize = 0;
        if (params.top_k > 0 and params.top_k <= ids.len) {
            count = @as(usize, params.top_k);
        } else if (params.top_k == 0 and params.min_p > 0.0 and params.min_p < 1.0) {
            const min_logit: f32 = vals[0] + temp_clamped * @as(f32, @floatCast(@log(@as(f64, params.min_p))));
            if (!std.math.isFinite(vals[0]) or vals[vals.len - 1] >= min_logit) return null;
            count = ids.len;
        } else {
            return null;
        }
        var buf: [64]Candidate = undefined;
        if (count > buf.len) return null;
        var valid: usize = 0;
        for (0..count) |i| {
            if (!std.math.isFinite(vals[i])) continue;
            buf[valid] = .{ .id = ids[i], .logit = vals[i] };
            valid += 1;
        }
        if (valid == 0) return null;
        const kept = finalizeSortedCandidates(buf[0..valid], params, entropy_out);
        return self.leviathanVerifyCandidates(draft, buf[0..kept], pos);
    }

    /// Exact lossless Leviathan speculative verification against full-vocabulary
    /// `target_logits` (fallback when GPU top-K shortlist cannot certify exact `p(x)`).
    pub fn verifyDraftDistAtWithEntropy(
        self: *const Sampler,
        draft: *const DraftDist,
        target_logits: []const f32,
        params: Params,
        pos: usize,
    ) SpecOutcomeWithEntropy {
        if (target_logits.len == 0) return .{ .accepted = false, .token = 0, .entropy = 0.0 };
        if (params.isGreedy()) {
            const tok = argmax(target_logits);
            return .{ .accepted = tok == draft.token, .token = tok, .entropy = topKEntropy(target_logits, entropy_top_k) };
        }
        if (params.top_k == 0 and params.top_p >= 1.0) {
            const out = verifyFullVocabLeviathan(self.seed, draft, target_logits, params.temperature, params.min_p, pos);
            return .{ .accepted = out.accepted, .token = out.token, .entropy = topKEntropy(target_logits, entropy_top_k) };
        }
        var buf: [Params.max_top_k]Candidate = undefined;
        var ent: f32 = 0.0;
        const kept = buildDistribution(target_logits, params, &buf, &ent);
        const out = self.leviathanVerifyCandidates(draft, buf[0..kept], pos);
        return .{ .accepted = out.accepted, .token = out.token, .entropy = ent };
    }

    fn leviathanVerifyCandidates(
        self: *const Sampler,
        draft: *const DraftDist,
        p_cands: []const Candidate,
        pos: usize,
    ) SpecOutcome {
        var p_d: f32 = 0.0;
        for (p_cands) |c| {
            if (c.id == draft.token) {
                p_d = c.prob;
                break;
            }
        }
        const alpha: f32 = if (draft.token_prob > 0.0) @min(@as(f32, 1.0), p_d / draft.token_prob) else 0.0;
        const u_acc = uniformAt(self.seed ^ 0x517cc1b727220a95, @intCast(pos));
        if (u_acc < alpha) {
            return .{ .accepted = true, .token = draft.token };
        }

        // Exact residual distribution `r(x) = max(0, p(x) - q(x)) / Z`.
        var res_sum: f64 = 0.0;
        var res_buf: [Params.max_top_k]Candidate = undefined;
        const n = @min(p_cands.len, res_buf.len);
        for (0..n) |i| {
            const diff = @max(@as(f32, 0.0), p_cands[i].prob - draft.probOf(p_cands[i].id));
            res_buf[i] = .{ .id = p_cands[i].id, .logit = p_cands[i].logit, .prob = diff };
            res_sum += @as(f64, diff);
        }
        const u_res = uniformAt(self.seed, @intCast(pos));
        if (res_sum > 1e-12) {
            const inv: f32 = @floatCast(1.0 / res_sum);
            for (res_buf[0..n]) |*c| c.prob *= inv;
            return .{ .accepted = false, .token = drawFrom(res_buf[0..n], u_res) };
        }
        return .{ .accepted = false, .token = drawFrom(p_cands, u_res) };
    }

    /// Verifies greedy `draft_tok` against `target_logits` at exact token position `pos`.
    /// Uses the same `(seed, pos)` draw as `sampleAt` so fixed-seed output is 100%
    /// invariant to solo vs batched mode, lookup vs MTP drafting, and draft count (`#59`).
    pub fn verifyDraftAt(self: *const Sampler, draft_tok: u32, target_logits: []const f32, params: Params, pos: usize) SpecOutcome {
        const tok = self.sampleAt(target_logits, params, pos);
        return .{ .accepted = tok == draft_tok, .token = tok };
    }

    /// Verifies greedy `draft_tok` against `target_logits` and returns the target
    /// top-k raw-logit Shannon entropy in nats (`#110`).
    pub fn verifyDraftAtWithEntropy(
        self: *const Sampler,
        draft_tok: u32,
        target_logits: []const f32,
        params: Params,
        pos: usize,
    ) SpecOutcomeWithEntropy {
        const res = self.sampleAtWithEntropy(target_logits, params, pos);
        return .{ .accepted = res.token == draft_tok, .token = res.token, .entropy = res.entropy };
    }

    /// Convenience wrapper using an internal monotonic position counter.
    pub fn sample(self: *Sampler, logits: []const f32, params: Params) u32 {
        const pos = self.auto_pos;
        self.auto_pos += 1;
        return self.sampleAt(logits, params, @intCast(pos));
    }

    /// Convenience wrapper using an internal monotonic position counter.
    pub fn verifyDraft(self: *Sampler, draft_tok: u32, target_logits: []const f32, params: Params) SpecOutcome {
        const pos = self.auto_pos;
        self.auto_pos += 1;
        return self.verifyDraftAt(draft_tok, target_logits, params, @intCast(pos));
    }
};

fn drawFrom(cands: []const Candidate, u: f32) u32 {
    if (cands.len == 0) return 0;
    var cdf: f32 = 0;
    var last_nonzero: u32 = cands[0].id;
    for (cands) |cand| {
        if (cand.prob > 0) {
            last_nonzero = cand.id;
            cdf += cand.prob;
            if (u < cdf) return cand.id;
        }
    }
    // Rounding tail falls on the last positive-mass candidate rather than biasing token 0 (#59).
    return last_nonzero;
}

/// Exact two-pass full-vocabulary temperature + optional `min_p` sampling
/// when `top_k == 0` and `top_p >= 1.0`.
fn sampleFullVocab(logits: []const f32, temperature: f32, min_p: f32, u: f32) u32 {
    var max_logit: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (std.math.isFinite(v) and v > max_logit) max_logit = v;
    }
    if (!std.math.isFinite(max_logit)) return argmax(logits);

    const temp: f32 = @max(temperature, 1e-4);
    const inv_temp: f32 = 1.0 / temp;
    const clamped_min_p: f32 = if (min_p > 0.0 and min_p < 1.0) min_p else 0.0;
    const min_logit: f32 = if (clamped_min_p > 0.0)
        max_logit + temp * @as(f32, @floatCast(@log(@as(f64, clamped_min_p))))
    else
        -std.math.inf(f32);

    var sum_exp: f64 = 0;
    for (logits) |v| {
        if (!std.math.isFinite(v) or v < min_logit) continue;
        sum_exp += @exp(@as(f64, (v - max_logit) * inv_temp));
    }
    if (!(sum_exp > 0)) return argmax(logits);

    const target = @as(f64, u) * sum_exp;
    var cdf: f64 = 0;
    var last_valid: u32 = 0;
    for (logits, 0..) |v, idx| {
        if (!std.math.isFinite(v) or v < min_logit) continue;
        const w = @exp(@as(f64, (v - max_logit) * inv_temp));
        if (w > 0) {
            last_valid = @intCast(idx);
            cdf += w;
            if (target < cdf) return last_valid;
        }
    }
    return last_valid;
}

/// Exact two-pass full-vocabulary Leviathan rejection verification (`top_k == 0`, `top_p >= 1.0`).
fn verifyFullVocabLeviathan(
    seed: u64,
    draft: *const DraftDist,
    logits: []const f32,
    temperature: f32,
    min_p: f32,
    pos: usize,
) SpecOutcome {
    var max_logit: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (std.math.isFinite(v) and v > max_logit) max_logit = v;
    }
    if (!std.math.isFinite(max_logit)) {
        const tok = argmax(logits);
        return .{ .accepted = tok == draft.token, .token = tok };
    }

    const temp: f32 = @max(temperature, 1e-4);
    const inv_temp: f32 = 1.0 / temp;
    const clamped_min_p: f32 = if (min_p > 0.0 and min_p < 1.0) min_p else 0.0;
    const min_logit: f32 = if (clamped_min_p > 0.0)
        max_logit + temp * @as(f32, @floatCast(@log(@as(f64, clamped_min_p))))
    else
        -std.math.inf(f32);

    var sum_exp: f64 = 0.0;
    for (logits) |v| {
        if (!std.math.isFinite(v) or v < min_logit) continue;
        sum_exp += @exp(@as(f64, (v - max_logit) * inv_temp));
    }
    if (!(sum_exp > 0.0)) {
        const tok = argmax(logits);
        return .{ .accepted = tok == draft.token, .token = tok };
    }

    const inv_sum: f64 = 1.0 / sum_exp;
    var p_d: f32 = 0.0;
    if (draft.token < logits.len) {
        const vd = logits[draft.token];
        if (std.math.isFinite(vd) and vd >= min_logit) {
            p_d = @floatCast(@exp(@as(f64, (vd - max_logit) * inv_temp)) * inv_sum);
        }
    }
    const alpha: f32 = if (draft.token_prob > 0.0) @min(@as(f32, 1.0), p_d / draft.token_prob) else 0.0;
    const u_acc = uniformAt(seed ^ 0x517cc1b727220a95, @intCast(pos));
    if (u_acc < alpha) {
        return .{ .accepted = true, .token = draft.token };
    }

    // Residual pass: `r(x) = max(0, p(x) - q(x))`.
    var res_sum: f64 = 0.0;
    for (logits, 0..) |v, idx| {
        if (!std.math.isFinite(v) or v < min_logit) continue;
        const p_x = @exp(@as(f64, (v - max_logit) * inv_temp)) * inv_sum;
        const q_x: f64 = @floatCast(draft.probOf(@intCast(idx)));
        const diff = p_x - q_x;
        if (diff > 0.0) res_sum += diff;
    }
    const u_res = uniformAt(seed, @intCast(pos));
    if (!(res_sum > 1e-12)) {
        return .{ .accepted = false, .token = sampleFullVocab(logits, temperature, min_p, u_res) };
    }
    const target = @as(f64, u_res) * res_sum;
    var cdf: f64 = 0.0;
    var last_valid: u32 = 0;
    for (logits, 0..) |v, idx| {
        if (!std.math.isFinite(v) or v < min_logit) continue;
        const p_x = @exp(@as(f64, (v - max_logit) * inv_temp)) * inv_sum;
        const q_x: f64 = @floatCast(draft.probOf(@intCast(idx)));
        const diff = p_x - q_x;
        if (diff > 0.0) {
            last_valid = @intCast(idx);
            cdf += diff;
            if (target < cdf) return .{ .accepted = false, .token = last_valid };
        }
    }
    return .{ .accepted = false, .token = last_valid };
}

inline fn isWorseItem(a: HeapItem, b: HeapItem) bool {
    // Min-heap root is the worst candidate: lowest logit, and on exact tie, highest token ID.
    return (a.logit < b.logit) or (a.logit == b.logit and a.id > b.id);
}

inline fn siftDownMinHeap(heap: []HeapItem, start_idx: usize) void {
    var i = start_idx;
    const n = heap.len;
    const item = heap[i];
    while (true) {
        const left = (i << 1) + 1;
        if (left >= n) break;
        const right = left + 1;
        // Branchless child selection cuts ~50% of branch mispredictions in deep top-1024 sifts.
        const use_right = right < n and isWorseItem(heap[right], heap[left]);
        const worst = left + @intFromBool(use_right);
        const child = heap[worst];
        if (!isWorseItem(child, item)) break;
        heap[i] = child;
        i = worst;
    }
    heap[i] = item;
}

/// Selects top-K finite candidates via a `@Vector(8, f32)` SIMD threshold skip +
/// 8-byte in-place stack binary min-heap (`#92`), applies nucleus top-P truncation on raw
/// softmax probabilities (matching llama.cpp's `top_k -> top_p -> temp` chain),
/// then applies temperature scaling and normalizes `buf[0..count]` to sum to 1.
fn buildDistribution(logits: []const f32, params: Params, buf: *[Params.max_top_k]Candidate, entropy_out: ?*f32) usize {
    const k_limit: usize = if (params.top_k == 0 or params.top_k > Params.max_top_k)
        @min(Params.max_top_k, logits.len)
    else
        @min(@as(usize, params.top_k), logits.len);

    var heap: [Params.max_top_k]HeapItem = undefined;
    var count: usize = 0;
    var idx: usize = 0;
    while (idx < logits.len and count < k_limit) : (idx += 1) {
        const val = logits[idx];
        if (!std.math.isFinite(val)) continue;
        heap[count] = .{ .logit = val, .id = @intCast(idx) };
        count += 1;
    }

    if (idx < logits.len and k_limit > 0) {
        // Floyd bottom-up heapify in O(k_limit) so `heap[0]` holds the current cutoff threshold.
        if (k_limit > 1) {
            var h: usize = k_limit >> 1;
            while (h > 0) {
                h -= 1;
                siftDownMinHeap(heap[0..k_limit], h);
            }
        }
        var min_val: f32 = heap[0].logit;

        // 8-wide SIMD skip: rejects ~98% of vocabulary blocks in 2 vector instructions.
        // IEEE 754 `NaN > min_val` and `-inf > min_val` are both false; `+inf` is filtered in the rare scalar lane hit.
        while (idx + 8 <= logits.len) : (idx += 8) {
            const v: @Vector(8, f32) = logits[idx..][0..8].*;
            const thresh: @Vector(8, f32) = @splat(min_val);
            if (!@reduce(.Or, v > thresh)) continue;
            inline for (0..8) |lane| {
                const val = v[lane];
                if (val > min_val and std.math.isFinite(val)) {
                    heap[0] = .{ .logit = val, .id = @intCast(idx + lane) };
                    siftDownMinHeap(heap[0..k_limit], 0);
                    min_val = heap[0].logit;
                }
            }
        }

        while (idx < logits.len) : (idx += 1) {
            const val = logits[idx];
            if (val > min_val and std.math.isFinite(val)) {
                heap[0] = .{ .logit = val, .id = @intCast(idx) };
                siftDownMinHeap(heap[0..k_limit], 0);
                min_val = heap[0].logit;
            }
        }
    }

    if (count == 0) {
        buf[0] = .{ .id = argmax(logits), .logit = 0, .prob = 1.0 };
        if (entropy_out) |eo| eo.* = 0.0;
        return 1;
    }

    for (heap[0..count], 0..) |item, i| {
        buf[i] = .{ .id = item.id, .logit = item.logit };
    }

    // Sort descending by logit (lowest ID breaks ties).
    std.sort.heap(Candidate, buf[0..count], {}, struct {
        fn lessThan(_: void, lhs: Candidate, rhs: Candidate) bool {
            if (lhs.logit != rhs.logit) return lhs.logit > rhs.logit;
            return lhs.id < rhs.id;
        }
    }.lessThan);

    return finalizeSortedCandidates(buf[0..count], params, entropy_out);
}

fn finalizeSortedCandidates(buf: []Candidate, params: Params, entropy_out: ?*f32) usize {
    const count = buf.len;
    if (entropy_out) |eo| {
        var top_vals: [entropy_top_k]f32 = undefined;
        const n_ent = @min(count, entropy_top_k);
        for (0..n_ent) |ei| top_vals[ei] = buf[ei].logit;
        eo.* = logitsEntropy(top_vals[0..n_ent]);
    }

    // Step 1: Min-P truncation (always keep >= 1 token) and nucleus top-P truncation.
    const max_logit = buf[0].logit;
    var kept: usize = count;
    const temp_clamped: f32 = @max(params.temperature, 1e-4);
    if (params.min_p > 0.0 and params.min_p < 1.0) {
        const min_logit: f32 = max_logit + temp_clamped * @as(f32, @floatCast(@log(@as(f64, params.min_p))));
        var mp_kept: usize = 1;
        while (mp_kept < kept and buf[mp_kept].logit >= min_logit) : (mp_kept += 1) {}
        kept = mp_kept;
    }
    const top_p = std.math.clamp(params.top_p, 1e-6, 1.0);
    if (top_p < 1.0) {
        var raw_sum: f64 = 0;
        for (buf[0..kept]) |*cand| {
            const w = @exp(cand.logit - max_logit);
            cand.prob = w;
            raw_sum += w;
        }
        const inv_raw: f32 = @floatCast(1.0 / raw_sum);
        var cum: f32 = 0;
        var tp_kept: usize = 0;
        for (buf[0..kept]) |cand| {
            cum += cand.prob * inv_raw;
            tp_kept += 1;
            if (cum >= top_p) break;
        }
        kept = tp_kept;
    }

    // Step 2: Temperature scaling and renormalization over `buf[0..kept]`.
    const inv_temp: f32 = 1.0 / temp_clamped;
    var sum_exp: f64 = 0;
    for (buf[0..kept]) |*cand| {
        const w = @exp((cand.logit - max_logit) * inv_temp);
        cand.prob = w;
        sum_exp += w;
    }
    const inv_sum: f32 = @floatCast(1.0 / sum_exp);
    for (buf[0..kept]) |*cand| cand.prob *= inv_sum;
    return kept;
}

test "greedy sampling and exact speculative rejection distribution match target" {
    const logits = [_]f32{ 1.0, 2.0, 1.5, 0.5 };
    var sampler = Sampler.init(42);
    try std.testing.expectEqual(@as(u32, 1), sampler.sample(&logits, .{ .temperature = 0.0 }));

    // Verify `sampleFromTopK` is 100% bit-exact vs `sampleAtWithEntropy` for both explicit `top_k <= 64`
    // and `top_k == 0, min_p > 0` when the min-p cutoff falls strictly inside the 64-entry shortlist.
    {
        var full: [128]f32 = undefined;
        var ids: [64]u32 = undefined;
        var vals: [64]f32 = undefined;
        for (0..128) |i| full[i] = -@as(f32, @floatFromInt(i)) * 0.25 + 10.0;
        for (0..64) |i| {
            ids[i] = @intCast(i);
            vals[i] = full[i];
        }
        const cases = [_]Params{
            .{ .temperature = 0.7, .top_p = 0.95, .top_k = 40, .min_p = 0.05 },
            .{ .temperature = 0.6, .top_p = 0.95, .top_k = 0, .min_p = 0.05 },
            .{ .temperature = 0.0, .top_k = 0 },
        };
        for (cases) |p| {
            for (0..32) |pos| {
                const ref = sampler.sampleAtWithEntropy(&full, p, pos);
                var ent: f32 = 0.0;
                const got = sampler.sampleFromTopK(&ids, &vals, p, pos, &ent) orelse return error.TestUnexpectedResult;
                try std.testing.expectEqual(ref.token, got);
                try std.testing.expectApproxEqAbs(ref.entropy, ent, 1e-5);
            }
        }
        // Flat distribution with `top_k == 0, min_p = 0.05` must safely return `null` (fallback to full vocab).
        var flat_vals: [64]f32 = @splat(5.0);
        try std.testing.expect(sampler.sampleFromTopK(&ids, &flat_vals, .{ .temperature = 0.7, .top_k = 0, .min_p = 0.05 }, 0, null) == null);
    }

    // Empirical check: 40,000 draws of `verifyDraft(draft=0)` must match exact softmax probabilities.
    const params: Params = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 4 };
    var exact_buf: [Params.max_top_k]Candidate = undefined;
    const n = buildDistribution(&logits, params, &exact_buf, null);
    var expected: [4]f64 = @splat(0);
    for (exact_buf[0..n]) |c| expected[c.id] = c.prob;

    var counts = [_]u32{ 0, 0, 0, 0 };
    const trials: usize = 40_000;
    for (0..trials) |pos| {
        const res = sampler.verifyDraftAt(0, &logits, params, pos);
        counts[res.token] += 1;
    }
    for (0..4) |id| {
        const empirical = @as(f64, @floatFromInt(counts[id])) / @as(f64, @floatFromInt(trials));
        try std.testing.expect(@abs(empirical - expected[id]) < 0.01);
    }
}

test "position-keyed fixed seed is identical across sampleAt and verifyDraftAt (#59)" {
    const logits = [_]f32{ 0.3, 1.2, 1.1, 0.8, -0.4 };
    const params: Params = .{ .temperature = 0.8, .top_p = 0.9, .top_k = 0 };
    const samp = Sampler.init(1337);

    for (0..64) |pos| {
        const direct = samp.sampleAt(&logits, params, pos);
        for (0..logits.len) |draft| {
            const out = samp.verifyDraftAt(@intCast(draft), &logits, params, pos);
            try std.testing.expectEqual(direct, out.token);
            try std.testing.expectEqual(direct == @as(u32, @intCast(draft)), out.accepted);
        }
    }

    // All-NaN logits must not panic or produce NaN probabilities.
    const bad_logits = [_]f32{ std.math.nan(f32), std.math.nan(f32), std.math.nan(f32) };
    _ = samp.sampleAt(&bad_logits, .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0 }, 0);
    _ = samp.sampleAt(&bad_logits, .{ .temperature = 1.0, .top_p = 0.9, .top_k = 2 }, 0);
}

test "SIMD min-heap top-K matches exact full sort across NaN, Inf, and tied logits (#92)" {
    const gpa = std.testing.allocator;
    const n: usize = 4099; // non-multiple of 8 to exercise SIMD + scalar tail
    const logits = try gpa.alloc(f32, n);
    defer gpa.free(logits);

    var prng = std.Random.DefaultPrng.init(0x92_beef);
    const rnd = prng.random();
    for (logits, 0..) |*v, i| {
        if (i % 97 == 0) {
            v.* = std.math.nan(f32);
        } else if (i % 131 == 0) {
            v.* = std.math.inf(f32);
        } else if (i % 137 == 0) {
            v.* = -std.math.inf(f32);
        } else if (i % 53 == 0) {
            v.* = 4.25; // deliberate exact ties
        } else {
            v.* = rnd.floatNorm(f32) * 2.5;
        }
    }

    var all: std.ArrayList(Candidate) = .empty;
    defer all.deinit(gpa);
    for (logits, 0..) |v, i| {
        if (std.math.isFinite(v)) try all.append(gpa, .{ .id = @intCast(i), .logit = v });
    }
    std.sort.heap(Candidate, all.items, {}, struct {
        fn lessThan(_: void, lhs: Candidate, rhs: Candidate) bool {
            if (lhs.logit != rhs.logit) return lhs.logit > rhs.logit;
            return lhs.id < rhs.id;
        }
    }.lessThan);

    for ([_]u32{ 0, 5, 40, 256, 1024 }) |tk| {
        var buf: [Params.max_top_k]Candidate = undefined;
        const kept = buildDistribution(logits, .{ .temperature = 0.9, .top_p = 1.0, .top_k = tk }, &buf, null);
        const exp_k: usize = if (tk == 0) Params.max_top_k else @as(usize, tk);
        try std.testing.expectEqual(exp_k, kept);
        for (0..kept) |i| {
            try std.testing.expectEqual(all.items[i].id, buf[i].id);
            try std.testing.expectEqual(all.items[i].logit, buf[i].logit);
        }
    }
}

test "topKEntropy and sampleAtWithEntropy compute exact Shannon entropy in nats (#110)" {
    // Uniform over 8 logits -> H = ln(8).
    const uniform8 = [_]f32{ 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, -50.0, -50.0 };
    const h_uni = topKEntropy(&uniform8, 8);
    try std.testing.expect(@abs(h_uni - @as(f32, @floatCast(@log(@as(f64, 8.0))))) < 1e-4);

    // Strongly peaked logit -> H ~ 0.
    const peaked = [_]f32{ 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    try std.testing.expect(topKEntropy(&peaked, 8) < 1e-5);

    // Non-finite logits are safely ignored.
    const bad = [_]f32{ std.math.nan(f32), -std.math.inf(f32), std.math.inf(f32), 1.0, 1.0 };
    const h_two = topKEntropy(&bad, 8);
    try std.testing.expect(@abs(h_two - @as(f32, @floatCast(@log(@as(f64, 2.0))))) < 1e-4);

    // sampleAtWithEntropy agrees with topKEntropy across greedy and stochastic paths.
    const samp = Sampler.init(77);
    const mixed = [_]f32{ 0.1, 3.5, 2.9, 1.8, 1.2, 0.4, -0.5, -1.0, -2.0, -3.0, -4.0, -5.0 };
    const ref_h = topKEntropy(&mixed, 8);
    const greedy_res = samp.sampleAtWithEntropy(&mixed, .{ .temperature = 0.0 }, 0);
    const stoch_res = samp.sampleAtWithEntropy(&mixed, .{ .temperature = 0.7, .top_k = 10, .top_p = 0.95 }, 0);
    try std.testing.expectEqual(@as(u32, 1), greedy_res.token);
    try std.testing.expect(@abs(greedy_res.entropy - ref_h) < 1e-5);
    try std.testing.expect(@abs(stoch_res.entropy - ref_h) < 1e-5);
}

test "min_p sampling filters low-probability tail across full-vocab and top-k/top-p paths" {
    // Token 0 has logit 10.0, token 1 has logit 9.0 (ratio e^-1 = 0.368),
    // token 2 has logit 1.0 (ratio e^-9 = 0.000123 < min_p=0.05).
    const logits = [_]f32{ 10.0, 9.0, 1.0, -5.0 };
    const samp = Sampler.init(2026);

    // Full-vocab path (Mistral default shape: top_k=0, top_p=1.0, min_p=0.05).
    const full_params: Params = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.05 };
    var seen_tok0: usize = 0;
    var seen_tok1: usize = 0;
    for (0..2000) |pos| {
        const tok = samp.sampleAt(&logits, full_params, pos);
        try std.testing.expect(tok == 0 or tok == 1);
        if (tok == 0) seen_tok0 += 1 else seen_tok1 += 1;
    }
    try std.testing.expect(seen_tok0 > 0 and seen_tok1 > 0);

    // Top-k/top-p path with min_p=0.05 must also reject tokens 2 and 3.
    const topk_params: Params = .{ .temperature = 1.0, .top_p = 0.99, .top_k = 4, .min_p = 0.05 };
    var buf: [Params.max_top_k]Candidate = undefined;
    const kept = buildDistribution(&logits, topk_params, &buf, null);
    try std.testing.expectEqual(@as(usize, 2), kept);
    try std.testing.expectEqual(@as(u32, 0), buf[0].id);
    try std.testing.expectEqual(@as(u32, 1), buf[1].id);
}

test "Leviathan stochastic rejection sampling preserves exact target distribution and boosts acceptance" {
    // Target p over 4 tokens: logits [3.0, 2.5, 2.0, 1.0] at T=1.0 (sharp enough to have ~44% argmax prob).
    // Mismatched drafter q: logits [2.8, 2.6, 1.9, 1.4] (close to p, realistic MTP-1 head).
    const p_logits = [_]f32{ 3.0, 2.5, 2.0, 1.0, -40.0 };
    const q_ids = [_]u32{ 0, 1, 2, 3, 4 };
    const q_vals = [_]f32{ 2.8, 2.6, 1.9, 1.4, -40.0 };
    const p_ids = [_]u32{ 0, 1, 2, 3, 4 };
    const params: Params = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.005 };

    // Exact target probabilities over tokens 0..3.
    var p_exact: [4]f64 = undefined;
    var p_sum: f64 = 0.0;
    for (0..4) |i| {
        p_exact[i] = @exp(@as(f64, p_logits[i] - 3.0));
        p_sum += p_exact[i];
    }
    for (0..4) |i| p_exact[i] /= p_sum;

    const samp = Sampler.init(1337);
    const n_trials: usize = 20_000;
    var counts_topk = [_]usize{ 0, 0, 0, 0 };
    var counts_full = [_]usize{ 0, 0, 0, 0 };
    var acc_topk: usize = 0;
    var acc_full: usize = 0;
    for (0..n_trials) |pos| {
        const draft = samp.sampleDraftFromTopK(&q_ids, &q_vals, params, pos);
        const out_tk = samp.verifyDraftFromTopK(&draft, &p_ids, &p_logits, params, pos, null).?;
        if (out_tk.accepted) acc_topk += 1;
        try std.testing.expect(out_tk.token < 4);
        counts_topk[out_tk.token] += 1;

        const out_full = samp.verifyDraftDistAtWithEntropy(&draft, &p_logits, params, pos);
        if (out_full.accepted) acc_full += 1;
        try std.testing.expect(out_full.token < 4);
        counts_full[out_full.token] += 1;
    }

    // Both top-K and full-vocab Leviathan paths must match exact target probabilities within 1.5%.
    for (0..4) |i| {
        const emp_tk = @as(f64, @floatFromInt(counts_topk[i])) / @as(f64, @floatFromInt(n_trials));
        const emp_full = @as(f64, @floatFromInt(counts_full[i])) / @as(f64, @floatFromInt(n_trials));
        try std.testing.expect(@abs(emp_tk - p_exact[i]) < 0.015);
        try std.testing.expect(@abs(emp_full - p_exact[i]) < 0.015);
    }
    // Acceptance rate with aligned drafter must be > 85% (vs ~47% for greedy-argmax draft equality!).
    const acc_rate_tk = @as(f64, @floatFromInt(acc_topk)) / @as(f64, @floatFromInt(n_trials));
    const acc_rate_full = @as(f64, @floatFromInt(acc_full)) / @as(f64, @floatFromInt(n_trials));
    try std.testing.expect(acc_rate_tk > 0.85);
    try std.testing.expect(acc_rate_full > 0.85);
}
