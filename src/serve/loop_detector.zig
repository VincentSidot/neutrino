//! Zero-allocation streaming repetition-loop detector & explicit termination
//! contract (`#156`, `tau #30`).
//!
//! Combines two complementary signals so degenerate loops abort in `< 2 s`
//! while structured code, SVG paths, Markdown tables, and JSON arrays incur
//! zero false positives:
//! 1. **Sequence n-gram entropy (`0 D2H`, `~1.5 us`)**: ratio of unique 8-grams
//!    over the trailing 256 tokens (`unique_8gram_ratio`).
//! 2. **Confirmation signal**:
//!    - **Exact period lock**: trailing tokens match an exact period `p in 1..128`
//!      repeated consecutively (`>= 24x` & `>= 48` tok for `p <= 7`, `>= 5x` for
//!      `8 <= p <= 102`, `>= 4x` for `103 <= p <= 128`), OR
//!    - **Logit-entropy lock** (when per-step entropy is available in stochastic
//!      or `include_entropy` mode): `unique_8gram_ratio < 0.22` AND
//!      `mean_logit_entropy(last 128 tok) < 0.08 nats`.

const std = @import("std");

/// Explicit machine-readable reason generation terminated (`choices[0].stop_reason`).
pub const StopReason = enum {
    eos,
    stop_sequence,
    tool_calls,
    max_tokens,
    repetition_loop,
    cancelled,

    /// Wire-format string emitted in `choices[0].stop_reason` and HTTP logs.
    pub fn asStr(self: StopReason) []const u8 {
        return switch (self) {
            .eos => "eos",
            .stop_sequence => "stop_sequence",
            .tool_calls => "tool_calls",
            .max_tokens => "max_tokens",
            .repetition_loop => "repetition_loop",
            .cancelled => "cancelled",
        };
    }

    /// Resolves the final `stop_reason` once tool-call parsing completes.
    pub fn resolve(self: StopReason, is_length: bool, has_tool_calls: bool) StopReason {
        return switch (self) {
            .repetition_loop, .cancelled, .stop_sequence, .max_tokens => self,
            .tool_calls => if (is_length) .max_tokens else .tool_calls,
            .eos => if (is_length) .max_tokens else if (has_tool_calls) .tool_calls else .eos,
        };
    }
};

/// Diagnostic metrics emitted in `usage.loop_metrics` when `stop_reason == "repetition_loop"`.
pub const LoopMetrics = struct {
    window_tokens: u32,
    unique_ngram_ratio: f32,
    period_tokens: u32,
    mean_entropy: ?f32 = null,
};

/// Fixed-memory (`~2.6 KiB`, zero heap allocation) streaming repetition-loop detector.
pub const LoopDetector = struct {
    const token_cap: usize = 512;
    const window_size: usize = 256;
    const ngram_len: usize = 8;
    const ent_cap: usize = 128;
    const check_stride: usize = 8;

    enabled: bool = true,
    ring: [token_cap]u32 = @splat(0),
    total: usize = 0,
    ent_ring: [ent_cap]f32 = @splat(0.0),
    ent_total: usize = 0,
    triggered: ?LoopMetrics = null,

    /// Creates a new detector (`enabled = false` makes `push` a zero-cost no-op).
    pub fn init(enabled: bool) LoopDetector {
        return .{ .enabled = enabled };
    }

    /// Resets accumulated token and entropy history for reuse across requests.
    pub fn reset(self: *LoopDetector) void {
        self.total = 0;
        self.ent_total = 0;
        self.triggered = null;
    }

    /// Appends one committed token ID (and optional step logit entropy in nats).
    /// Returns non-null `LoopMetrics` as soon as a degenerate repetition loop is confirmed.
    pub fn push(self: *LoopDetector, token_id: u32, step_entropy: ?f32) ?LoopMetrics {
        if (!self.enabled) return null;
        if (self.triggered) |m| return m;

        self.ring[self.total & (token_cap - 1)] = token_id;
        self.total += 1;

        if (step_entropy) |h| {
            if (std.math.isFinite(h) and h >= 0.0) {
                self.ent_ring[self.ent_total & (ent_cap - 1)] = h;
                self.ent_total += 1;
            }
        }

        if (self.total < 48 or (self.total & (check_stride - 1)) != 0) return null;
        return self.evaluate();
    }

    inline fn tokenFromEnd(self: *const LoopDetector, back: usize) u32 {
        // `back == 0` is the most recently pushed token.
        return self.ring[(self.total - 1 - back) & (token_cap - 1)];
    }

    fn meanEntropy(self: *const LoopDetector) ?f32 {
        if (self.ent_total < ent_cap) return null;
        var sum: f64 = 0.0;
        for (self.ent_ring) |v| sum += v;
        return @floatCast(sum / @as(f64, @floatFromInt(ent_cap)));
    }

    fn uniqueNgramRatio(self: *const LoopDetector, win: usize) f32 {
        if (win < ngram_len) return 1.0;
        const n_ngrams = win - ngram_len + 1;
        // Stack-resident open-addressing hash set (`1024` slots for `<= 505` n-grams, load < 0.5).
        var table: [1024]u64 = @splat(0);
        var unique: usize = 0;
        const start_abs = self.total - win;

        var i: usize = 0;
        while (i < n_ngrams) : (i += 1) {
            var h: u64 = 0xcbf29ce484222325;
            var k: usize = 0;
            while (k < ngram_len) : (k += 1) {
                const tok: u64 = self.ring[(start_abs + i + k) & (token_cap - 1)];
                h ^= tok +% 0x9e3779b97f4a7c15;
                h *%= 0x100000001b3;
            }
            if (h == 0) h = 1;
            var slot: usize = @intCast(h & 1023);
            while (true) {
                const cur = table[slot];
                if (cur == 0) {
                    table[slot] = h;
                    unique += 1;
                    break;
                }
                if (cur == h) break;
                slot = (slot + 1) & 1023;
            }
        }
        return @as(f32, @floatFromInt(unique)) / @as(f32, @floatFromInt(n_ngrams));
    }

    fn findExactPeriod(self: *const LoopDetector) ?struct { period: u32, span: usize } {
        const avail = @min(self.total, token_cap);
        var p: usize = 1;
        while (p <= 128) : (p += 1) {
            const min_reps: usize = if (p <= 7)
                @max(@as(usize, 24), (48 + p - 1) / p)
            else if (p <= 102)
                5
            else
                4;
            const span = p * min_reps;
            if (span > avail) continue;

            // Quick reject on the final token before scanning the full span.
            if (self.tokenFromEnd(0) != self.tokenFromEnd(p)) continue;

            var ok = true;
            var b: usize = 1;
            const check_len = span - p;
            while (b < check_len) : (b += 1) {
                if (self.tokenFromEnd(b) != self.tokenFromEnd(b + p)) {
                    ok = false;
                    break;
                }
            }
            if (ok) return .{ .period = @intCast(p), .span = span };
        }
        return null;
    }

    fn evaluate(self: *LoopDetector) ?LoopMetrics {
        const mean_ent = self.meanEntropy();

        // 1. Exact period lock (catches clean loops immediately across the exact repeating span).
        if (self.findExactPeriod()) |found| {
            const w = @min(found.span, token_cap);
            const ratio = self.uniqueNgramRatio(w);
            if (ratio < 0.27) {
                const m: LoopMetrics = .{
                    .window_tokens = @intCast(w),
                    .unique_ngram_ratio = ratio,
                    .period_tokens = found.period,
                    .mean_entropy = mean_ent,
                };
                self.triggered = m;
                return m;
            }
        }

        // 2. Hybrid n-gram entropy + logit-entropy lock (catches slightly jittered autopilot loops).
        if (self.total >= window_size) {
            const ratio = self.uniqueNgramRatio(window_size);
            if (ratio < 0.22) {
                if (mean_ent) |hm| {
                    if (hm < 0.08) {
                        const m: LoopMetrics = .{
                            .window_tokens = window_size,
                            .unique_ngram_ratio = ratio,
                            .period_tokens = 0,
                            .mean_entropy = hm,
                        };
                        self.triggered = m;
                        return m;
                    }
                }
            }
        }
        return null;
    }
};

test "LoopDetector catches short, medium, and long exact loops" {
    // 1. Short period P=1 (single token stuck).
    {
        var det = LoopDetector.init(true);
        var hit: ?LoopMetrics = null;
        for (0..80) |_| {
            if (det.push(42, null)) |m| {
                hit = m;
                break;
            }
        }
        try std.testing.expect(hit != null);
        try std.testing.expectEqual(@as(u32, 1), hit.?.period_tokens);
        try std.testing.expect(hit.?.unique_ngram_ratio < 0.10);
    }

    // 2. Medium period P=24 after 100 tokens of normal prefix.
    {
        var det = LoopDetector.init(true);
        for (0..100) |i| {
            try std.testing.expect(det.push(@intCast(1000 + i), null) == null);
        }
        var hit: ?LoopMetrics = null;
        for (0..160) |i| {
            const tok: u32 = @intCast(500 + (i % 24));
            if (det.push(tok, 0.01)) |m| {
                hit = m;
                break;
            }
        }
        try std.testing.expect(hit != null);
        try std.testing.expectEqual(@as(u32, 24), hit.?.period_tokens);
    }

    // 3. Long period P=96 repeated 5x.
    {
        var det = LoopDetector.init(true);
        var hit: ?LoopMetrics = null;
        for (0..520) |i| {
            const tok: u32 = @intCast(2000 + (i % 96));
            if (det.push(tok, null)) |m| {
                hit = m;
                break;
            }
        }
        try std.testing.expect(hit != null);
        try std.testing.expectEqual(@as(u32, 96), hit.?.period_tokens);
    }
}

test "LoopDetector catches jittered autopilot loop confirmed by low logit entropy" {
    var det = LoopDetector.init(true);
    var hit: ?LoopMetrics = null;
    // Period ~32 with 1 jittered token every 3rd copy (breaks exact period check,
    // but unique 8-gram ratio drops < 0.22 and logit entropy is locked at 0.015).
    for (0..320) |i| {
        const rep = i / 32;
        const pos = i % 32;
        const tok: u32 = if (pos == 15 and (rep % 3) == 1) 9999 else @intCast(300 + pos);
        if (det.push(tok, 0.015)) |m| {
            hit = m;
            break;
        }
    }
    try std.testing.expect(hit != null);
    try std.testing.expect(hit.?.unique_ngram_ratio < 0.22);
    try std.testing.expect(hit.?.mean_entropy.? < 0.08);
}

test "LoopDetector has zero false positives on structured SVG, JSON arrays, tables, and low-entropy unique text" {
    // 1. Structured SVG/JSON with repeating template (`12` fixed tokens + `4` varying coord/id tokens per entry).
    {
        var det = LoopDetector.init(true);
        for (0..40) |row| {
            const fixed = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 };
            for (fixed) |t| try std.testing.expect(det.push(t, 0.02) == null);
            try std.testing.expect(det.push(@intCast(1000 + row * 7), 0.02) == null);
            try std.testing.expect(det.push(@intCast(2000 + row * 13), 0.02) == null);
            try std.testing.expect(det.push(@intCast(3000 + row * 17), 0.02) == null);
            try std.testing.expect(det.push(@intCast(4000 + row * 19), 0.02) == null);
        }
    }

    // 2. Low-entropy (deterministic) non-repeating text (e.g. copying a long file verbatim).
    {
        var det = LoopDetector.init(true);
        for (0..400) |i| {
            try std.testing.expect(det.push(@intCast(5000 + i), 0.001) == null);
        }
    }

    // 3. Disabled detector never triggers even on P=1 stuck token.
    {
        var det = LoopDetector.init(false);
        for (0..200) |_| {
            try std.testing.expect(det.push(7, 0.0001) == null);
        }
    }
}

test "StopReason.resolve preserves explicit reasons and maps eos/length/tool_calls cleanly" {
    try std.testing.expectEqual(StopReason.repetition_loop, StopReason.repetition_loop.resolve(true, false));
    try std.testing.expectEqual(StopReason.cancelled, StopReason.cancelled.resolve(false, false));
    try std.testing.expectEqual(StopReason.stop_sequence, StopReason.stop_sequence.resolve(false, false));
    try std.testing.expectEqual(StopReason.max_tokens, StopReason.eos.resolve(true, false));
    try std.testing.expectEqual(StopReason.tool_calls, StopReason.eos.resolve(false, true));
    try std.testing.expectEqual(StopReason.eos, StopReason.eos.resolve(false, false));
}
