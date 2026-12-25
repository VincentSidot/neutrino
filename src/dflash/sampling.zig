//! Shared speculative draft proposal distribution (`DraftDist`), descending
//! top-K shortlist extraction, and deterministic SplitMix64 uniform generators
//! reused across `dflash`, `serve`, `nemochonk`, and `glimmer` (`#164`, `#162`).

const std = @import("std");
const engine = @import("engine.zig");

/// Compact stack-resident stochastic draft proposal distribution `q(x)` over a
/// top-64 shortlist for exact lossless Leviathan speculative rejection sampling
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

/// Fast descending top-`k` extraction over `logits` (`k <= 64`, 0 heap allocations).
/// Uses a running threshold so >99.9% of vocabulary entries exit on a single comparison.
pub fn extractTopK(logits: []const f32, k: usize, out_ids: []u32, out_vals: []f32) void {
    std.debug.assert(k > 0 and k <= out_ids.len and k <= out_vals.len and k <= logits.len);
    for (0..k) |i| {
        out_ids[i] = 0;
        out_vals[i] = -std.math.inf(f32);
    }
    var min_val: f32 = -std.math.inf(f32);
    var min_idx: usize = 0;

    for (logits, 0..) |val, tok_i| {
        if (!(val > min_val)) continue;
        out_vals[min_idx] = val;
        out_ids[min_idx] = @intCast(tok_i);

        var new_min_val = out_vals[0];
        var new_min_idx: usize = 0;
        for (1..k) |j| {
            if (out_vals[j] < new_min_val) {
                new_min_val = out_vals[j];
                new_min_idx = j;
            }
        }
        min_val = new_min_val;
        min_idx = new_min_idx;
    }

    for (1..k) |i| {
        const kv = out_vals[i];
        const ki = out_ids[i];
        var j: usize = i;
        while (j > 0 and (out_vals[j - 1] < kv or (out_vals[j - 1] == kv and out_ids[j - 1] > ki))) : (j -= 1) {
            out_vals[j] = out_vals[j - 1];
            out_ids[j] = out_ids[j - 1];
        }
        out_vals[j] = kv;
        out_ids[j] = ki;
    }
}

/// Converts one slot's realized DFlash-2 selector output (`cand_ids`, `q_probs`, `chosen_token`)
/// into a stack-resident normalized `DraftDist` ready for exact lossless Leviathan verification.
pub fn buildDraftDistFromSlices(
    chosen_token: u32,
    cand_ids: []const u32,
    q_probs: []const f32,
) DraftDist {
    const n: usize = @min(cand_ids.len, @min(q_probs.len, 64));
    if (n == 0) {
        var one: DraftDist = .{ .token = chosen_token, .token_prob = 1.0, .len = 1 };
        one.ids[0] = chosen_token;
        one.probs[0] = 1.0;
        return one;
    }
    var dist: DraftDist = .{
        .token = chosen_token,
        .token_prob = 0.0,
        .len = @intCast(n),
    };
    var sum_p: f32 = 0.0;
    for (0..n) |i| {
        const p = @max(q_probs[i], 0.0);
        dist.ids[i] = cand_ids[i];
        dist.probs[i] = p;
        sum_p += p;
        if (cand_ids[i] == chosen_token) dist.token_prob += p;
    }
    if (sum_p > 0.0 and @abs(sum_p - 1.0) > 1e-4) {
        const inv = 1.0 / sum_p;
        for (0..n) |i| dist.probs[i] *= inv;
        dist.token_prob *= inv;
    }
    return dist;
}

/// Converts slot `slot` of a `DraftOutput` into a stack-resident `DraftDist`
/// ready for exact lossless Leviathan rejection sampling.
pub fn buildDraftDist(
    draft_out: *const engine.DraftOutput,
    slot: usize,
    top_k: usize,
) DraftDist {
    const token = draft_out.linear_tokens[slot];
    const count: usize = @min(top_k, 64);
    const base = slot * top_k;
    if (base + count > draft_out.candidate_ids.len or base + count > draft_out.linear_q_probs.len) {
        return buildDraftDistFromSlices(token, &.{}, &.{});
    }
    return buildDraftDistFromSlices(
        token,
        draft_out.candidate_ids[base .. base + count],
        draft_out.linear_q_probs[base .. base + count],
    );
}

/// Computes a deterministic uniform sample `u in [0, 1)` from `(seed, pos)`.
pub fn deterministicUniform(seed: u64, pos: u64) f32 {
    var z: u64 = seed ^ (pos *% 0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    const mantissa: u32 = @truncate(z >> 40);
    return @as(f32, @floatFromInt(mantissa)) * (1.0 / 16777216.0);
}

/// Fills `out` with deterministic SplitMix64 uniform draws in `(0, 1)` keyed by `(seed, step_pos)`.
pub fn fillDeterministicUniforms(seed: u64, step_pos: u32, out: []f32) void {
    for (out, 0..) |*dst, idx| {
        var z: u64 = seed ^ (@as(u64, step_pos) *% 0x9E37_79B9_7F4A_7C15) ^ (@as(u64, idx) *% 0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        z = z ^ (z >> 31);
        const u: f64 = (@as(f64, @floatFromInt(z >> 11)) + 0.5) * (1.0 / 9007199254740992.0);
        dst.* = @floatCast(u);
    }
}
