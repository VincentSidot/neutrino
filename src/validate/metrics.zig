//! Distances between a reference result and ours. Accumulated in f64: the
//! inputs are f32 and some tensors have hundreds of thousands of elements.

const std = @import("std");

/// How far `actual` is from `reference`, element-wise.
pub const Diff = struct {
    count: usize,
    /// Largest absolute difference, and where.
    max_abs: f64,
    max_abs_index: usize,
    /// RMS of the difference over RMS of the reference; 0 when both are zero,
    /// infinite when only the reference is.
    rel_rms: f64,
    /// Cosine of the angle between the two; 1 when both are zero.
    cosine: f64,
    /// Elements that are NaN or infinite in `actual`.
    non_finite: usize,
};

/// Compares two tensors of the same length.
pub fn diff(reference: []const f32, actual: []const f32) Diff {
    std.debug.assert(reference.len == actual.len);
    var max_abs: f64 = 0;
    var max_abs_index: usize = 0;
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    var act_sq: f64 = 0;
    var dot: f64 = 0;
    var non_finite: usize = 0;
    for (reference, actual, 0..) |ref_value, act_value, index| {
        if (!std.math.isFinite(ref_value) or !std.math.isFinite(act_value)) {
            non_finite += 1;
            continue;
        }
        const want: f64 = ref_value;
        const have: f64 = act_value;
        const delta = @abs(have - want);
        if (delta > max_abs) {
            max_abs = delta;
            max_abs_index = index;
        }
        err_sq += delta * delta;
        ref_sq += want * want;
        act_sq += have * have;
        dot += want * have;
    }
    if (non_finite != 0) {
        return .{
            .count = reference.len,
            .max_abs = std.math.nan(f64),
            .max_abs_index = max_abs_index,
            .rel_rms = std.math.nan(f64),
            .cosine = std.math.nan(f64),
            .non_finite = non_finite,
        };
    }
    const norms = @sqrt(ref_sq) * @sqrt(act_sq);
    return .{
        .count = reference.len,
        .max_abs = max_abs,
        .max_abs_index = max_abs_index,
        .rel_rms = if (ref_sq == 0) (if (err_sq == 0) 0 else std.math.inf(f64)) else @sqrt(err_sq / ref_sq),
        .cosine = if (norms == 0) (if (ref_sq == act_sq) 1 else 0) else dot / norms,
        .non_finite = 0,
    };
}

/// How far two next-token distributions are.
pub const LogitsDiff = struct {
    /// KL(reference || actual), in nats.
    kl_div: f64,
    /// Most likely token of each.
    ref_top: u32,
    act_top: u32,
    /// Probability the reference gives its most likely token.
    ref_top_prob: f64,
    /// Largest absolute difference between the logits themselves.
    max_abs: f64,
    /// Non-finite elements in either logit vector.
    non_finite: usize = 0,

    /// Both pick the same token greedily, with all logits finite.
    pub fn sameTop(self: LogitsDiff) bool {
        return self.non_finite == 0 and self.ref_top == self.act_top;
    }
};

const Normalised = struct { top: u32, max: f64, log_sum: f64 };

/// Index of the maximum and log of the partition function, shifted by the
/// maximum so that no exponential overflows.
fn normalise(logits: []const f32) Normalised {
    var top: u32 = 0;
    for (logits, 0..) |value, index| {
        if (value > logits[top]) top = @intCast(index);
    }
    const max: f64 = logits[top];
    var sum: f64 = 0;
    for (logits) |value| sum += @exp(@as(f64, value) - max);
    return .{ .top = top, .max = max, .log_sum = @log(sum) };
}

/// Compares two logit vectors over the same vocabulary.
pub fn logitsDiff(reference: []const f32, actual: []const f32) LogitsDiff {
    std.debug.assert(reference.len == actual.len and reference.len != 0);
    var non_finite: usize = 0;
    for (reference, actual) |ref_value, act_value| {
        if (!std.math.isFinite(ref_value) or !std.math.isFinite(act_value)) non_finite += 1;
    }
    const ref_norm = normalise(reference);
    const act_norm = normalise(actual);
    if (non_finite != 0) {
        return .{
            .kl_div = std.math.nan(f64),
            .ref_top = ref_norm.top,
            .act_top = act_norm.top,
            .ref_top_prob = std.math.nan(f64),
            .max_abs = std.math.nan(f64),
            .non_finite = non_finite,
        };
    }
    var sum: f64 = 0;
    var max_abs: f64 = 0;
    for (reference, actual) |ref_value, act_value| {
        const ref_log = @as(f64, ref_value) - ref_norm.max - ref_norm.log_sum;
        const act_log = @as(f64, act_value) - act_norm.max - act_norm.log_sum;
        sum += @exp(ref_log) * (ref_log - act_log);
        max_abs = @max(max_abs, @abs(@as(f64, ref_value) - @as(f64, act_value)));
    }
    // Rounding can leave a tiny negative number where the true KL is 0;
    // keep NaN/Inf untouched (`@max(NaN, 0)` would return 0).
    const kl_div = if (std.math.isFinite(sum)) @max(sum, 0) else std.math.nan(f64);
    return .{
        .kl_div = kl_div,
        .ref_top = ref_norm.top,
        .act_top = act_norm.top,
        .ref_top_prob = @exp(-ref_norm.log_sum),
        .max_abs = max_abs,
        .non_finite = 0,
    };
}

test "diff: identical, scaled, orthogonal, zero" {
    const base = [_]f32{ 1, -2, 3, 4 };
    const same = diff(&base, &base);
    try std.testing.expectEqual(@as(f64, 0), same.max_abs);
    try std.testing.expectEqual(@as(f64, 0), same.rel_rms);
    try std.testing.expectApproxEqAbs(@as(f64, 1), same.cosine, 1e-12);

    const scaled = [_]f32{ 1.1, -2.2, 3.3, 4.4 };
    const off = diff(&base, &scaled);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), off.rel_rms, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1), off.cosine, 1e-9);
    try std.testing.expectEqual(@as(usize, 3), off.max_abs_index);

    const ortho = diff(&[_]f32{ 1, 0 }, &[_]f32{ 0, 1 });
    try std.testing.expectApproxEqAbs(@as(f64, 0), ortho.cosine, 1e-12);

    const zeros = [_]f32{ 0, 0 };
    try std.testing.expectEqual(@as(f64, 0), diff(&zeros, &zeros).rel_rms);
    try std.testing.expect(std.math.isInf(diff(&zeros, &[_]f32{ 0, 1 }).rel_rms));

    const bad = diff(&base, &[_]f32{ 1, std.math.nan(f32), 3, std.math.inf(f32) });
    try std.testing.expectEqual(@as(usize, 2), bad.non_finite);
    try std.testing.expect(std.math.isNan(bad.rel_rms));
    try std.testing.expect(std.math.isNan(bad.cosine));
    try std.testing.expect(std.math.isNan(bad.max_abs));
}

test "logitsDiff: KL against a hand computation, and invariance to a shift" {
    // p = softmax(0, ln 3) = (1/4, 3/4); q = softmax(0, 0) = (1/2, 1/2).
    const ref = [_]f32{ 0, @log(3.0) };
    const act = [_]f32{ 0, 0 };
    const out = logitsDiff(&ref, &act);
    const expected = 0.25 * @log(0.25 / 0.5) + 0.75 * @log(0.75 / 0.5);
    try std.testing.expectApproxEqAbs(@as(f64, expected), out.kl_div, 1e-6);
    try std.testing.expectEqual(@as(u32, 1), out.ref_top);
    try std.testing.expectEqual(@as(u32, 0), out.act_top);
    try std.testing.expect(!out.sameTop());
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), out.ref_top_prob, 1e-6);

    // Logits are defined up to a constant: adding one changes nothing.
    const shifted = [_]f32{ 100, 100 + @log(3.0) };
    try std.testing.expectApproxEqAbs(@as(f64, 0), logitsDiff(&ref, &shifted).kl_div, 1e-6);
    // Large logits must not overflow.
    try std.testing.expect(std.math.isFinite(logitsDiff(&[_]f32{ 3e4, -3e4 }, &[_]f32{ -3e4, 3e4 }).kl_div));

    // A NaN or infinity must never read as zero KL or a top-1 match.
    const nan_act = logitsDiff(&ref, &[_]f32{ 0, std.math.nan(f32) });
    try std.testing.expectEqual(@as(usize, 1), nan_act.non_finite);
    try std.testing.expect(std.math.isNan(nan_act.kl_div));
    try std.testing.expect(!nan_act.sameTop());
    const inf_ref = logitsDiff(&[_]f32{ std.math.inf(f32), 0 }, &act);
    try std.testing.expectEqual(@as(usize, 1), inf_ref.non_finite);
    try std.testing.expect(std.math.isNan(inf_ref.kl_div));
    try std.testing.expect(!inf_ref.sameTop());
}
