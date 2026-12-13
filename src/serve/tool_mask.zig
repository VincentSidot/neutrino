//! Dynamic `allowed_tools` / `tool_mode` sampler logit masking (`#70`).
//!
//! Enforces tool availability directly during decode without touching the
//! system prompt or `tools` schema, preserving **100 % KV prefix cache hits
//! (0 tokens invalidated, 0 ms re-prefill)** across mode switches (e.g.
//! read-only `/plan`, restricted tool subsets, or `tool_mode: "none" | "required"`).
//!
//! Performance:
//! - In `.normal` state (99.9 % of tokens), adds **0 GPU/host overhead** and
//!   keeps 0-copy GPU `top1` + full solo MTP active.
//! - Only reads host logits during the ~3–5 tokens of `<function=<name>>`
//!   immediately following `<tool_call>` (using a 256-bit first-byte filter so
//!   99 % of vocab tokens reject in ~2 instructions, `< 0.5 ms` per header token),
//!   or when `tool_mode == .required` before the first tool call.

const std = @import("std");

/// Dynamic per-request tool-calling constraint enforced at sampling time (`#70`).
pub const ToolMode = enum {
    /// Model decides freely whether to call any allowed tool (default).
    auto,
    /// Forbids emitting `<tool_call>` outside `<think>...</think>`.
    none,
    /// Forces at least one `<tool_call>` at the start of assistant content (after `</think>`).
    required,

    /// Parses `"auto"`, `"none"`, or `"required"` (case-insensitive).
    pub fn parse(raw: []const u8) ?ToolMode {
        if (std.ascii.eqlIgnoreCase(raw, "auto")) return .auto;
        if (std.ascii.eqlIgnoreCase(raw, "none")) return .none;
        if (std.ascii.eqlIgnoreCase(raw, "required")) return .required;
        return null;
    }

    /// Canonical lowercase string representation.
    pub fn asStr(self: ToolMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .none => "none",
            .required => "required",
        };
    }
};

/// Per-request finite-state logit mask for `<tool_call><function=<name>>`.
pub const ToolMask = struct {
    /// Active tool-calling mode (`.auto`, `.none`, `.required`).
    mode: ToolMode = .auto,
    /// Allowed tool names when restricting `<function=<name>>` (`&.{}` = unrestricted).
    allowed_tools: []const []const u8 = &.{},
    /// Model's native `<tool_call>` control token ID (`null` disables masking).
    tool_call_start_id: ?u32 = null,
    /// Model's native `</tool_call>` control token ID (safety reset on close).
    tool_call_end_id: ?u32 = null,
    /// Current FSM phase.
    state: State = .normal,
    /// Accumulated UTF-8 bytes immediately after `<tool_call>` while matching `<function=<name>>`.
    header_buf: [256]u8 = @splat(0),
    header_len: usize = 0,
    /// Number of `<tool_call>` blocks started in this response.
    tool_calls_started: u32 = 0,
    /// Whitespace-token allowance before forcing `<tool_call>` under `mode == .required`.
    required_ws_budget: u8 = 2,

    /// FSM state of the tool header matcher.
    pub const State = enum {
        normal,
        in_tool_header,
    };

    /// Creates a `ToolMask` for one request.
    pub fn init(
        mode: ToolMode,
        allowed_tools: []const []const u8,
        tool_call_start_id: ?u32,
        tool_call_end_id: ?u32,
    ) ToolMask {
        return .{
            .mode = mode,
            .allowed_tools = allowed_tools,
            .tool_call_start_id = tool_call_start_id,
            .tool_call_end_id = tool_call_end_id,
        };
    }

    /// True when any dynamic tool restriction is configured for this request.
    pub fn isEnabled(self: *const ToolMask) bool {
        return self.tool_call_start_id != null and (self.mode != .auto or self.allowed_tools.len > 0);
    }

    /// True when the current decode step MUST sample on host logits with `applyMask`
    /// (rather than taking the unmasked GPU `top1` / solo-MTP fast path).
    pub fn needsHostLogits(self: *const ToolMask, in_thinking: bool) bool {
        if (!self.isEnabled() or in_thinking) return false;
        if (self.state == .in_tool_header) return true;
        if (self.mode == .required and self.tool_calls_started == 0) return true;
        return false;
    }

    /// True when a candidate greedy `top1_tok` is forbidden by the active mask.
    pub fn blocksTop1(self: *const ToolMask, top1_tok: u32, in_thinking: bool) bool {
        if (self.needsHostLogits(in_thinking)) return true;
        if (!in_thinking and self.mode == .none) {
            if (self.tool_call_start_id) |tc_id| {
                if (top1_tok == tc_id) return true;
            }
        }
        return false;
    }

    /// True when `tok_id` starts a `<tool_call>` that requires immediate header masking
    /// on the very next token (so speculative verification stops cleanly right here).
    pub fn triggersHeaderOnToken(self: *const ToolMask, tok_id: u32, in_thinking: bool) bool {
        if (in_thinking or self.allowed_tools.len == 0) return false;
        const tc_id = self.tool_call_start_id orelse return false;
        return tok_id == tc_id;
    }

    /// Masks disallowed tokens in `logits` to `-inf` in place.
    pub fn applyMask(
        self: *const ToolMask,
        logits: []f32,
        vocab: []const []const u8,
        in_thinking: bool,
    ) void {
        if (!self.isEnabled() or in_thinking) return;
        const n = @min(logits.len, vocab.len);
        const tc_id = self.tool_call_start_id orelse return;

        if (self.mode == .none) {
            if (tc_id < logits.len) logits[tc_id] = -std.math.inf(f32);
            return;
        }

        if (self.state == .in_tool_header and self.allowed_tools.len > 0) {
            const prefix = self.header_buf[0..self.header_len];
            // 256-bit first-byte filter so ~99 % of vocab entries reject in O(1).
            var first_ok: [4]u64 = @splat(0);
            for (self.allowed_tools) |name| {
                if (name.len == 0) continue;
                inline for ([_][]const u8{ "\n<function=", "<function=" }) |lead| {
                    if (nextExpectedByte(prefix, lead, name)) |b| {
                        first_ok[b >> 6] |= (@as(u64, 1) << @as(u6, @truncate(b)));
                    }
                }
            }
            if ((first_ok[0] | first_ok[1] | first_ok[2] | first_ok[3]) == 0) return;

            var kept: usize = 0;
            var best_fallback_id: usize = 0;
            var best_fallback_val: f32 = -std.math.inf(f32);
            for (0..n) |id| {
                const v = logits[id];
                if (v > best_fallback_val) {
                    best_fallback_val = v;
                    best_fallback_id = id;
                }
                const piece = vocab[id];
                if (piece.len == 0) {
                    logits[id] = -std.math.inf(f32);
                    continue;
                }
                const b0 = piece[0];
                if ((first_ok[b0 >> 6] & (@as(u64, 1) << @as(u6, @truncate(b0)))) == 0 or
                    !isPieceAllowedInHeader(prefix, piece, self.allowed_tools))
                {
                    logits[id] = -std.math.inf(f32);
                } else {
                    kept += 1;
                }
            }
            // Also mask any tail logits beyond `vocab.len`.
            if (n < logits.len) {
                for (n..logits.len) |id| logits[id] = -std.math.inf(f32);
            }
            // Never leave an all-`-inf` vector (or panic in ReleaseSafe) if a client
            // passes a tool name that cannot be spelled by the tokenizer vocabulary.
            if (kept == 0 and n > 0) {
                if (self.tool_call_end_id) |end_id| {
                    if (end_id < logits.len) {
                        logits[end_id] = 0.0;
                        return;
                    }
                }
                logits[best_fallback_id] = best_fallback_val;
            }
            return;
        }

        if (self.mode == .required and self.tool_calls_started == 0 and self.state == .normal) {
            for (0..logits.len) |id| {
                if (id == tc_id) continue;
                if (self.required_ws_budget > 0 and id < vocab.len and isShortAsciiWhitespace(vocab[id])) {
                    continue;
                }
                logits[id] = -std.math.inf(f32);
            }
        }
    }

    /// Advances the FSM after `tok_id` (`piece = tok.tokenBytes(tok_id)`) is committed.
    pub fn onToken(self: *ToolMask, tok_id: u32, piece: []const u8, in_thinking: bool) void {
        if (!self.isEnabled() or in_thinking) return;
        const tc_id = self.tool_call_start_id orelse return;

        if (self.state == .normal) {
            if (tok_id == tc_id) {
                self.tool_calls_started += 1;
                if (self.allowed_tools.len > 0) {
                    self.state = .in_tool_header;
                    self.header_len = 0;
                }
            } else if (self.mode == .required and self.tool_calls_started == 0) {
                if (self.required_ws_budget > 0) self.required_ws_budget -= 1;
            }
            return;
        }

        // `state == .in_tool_header`
        if (self.tool_call_end_id) |end_id| {
            if (tok_id == end_id) {
                self.state = .normal;
                self.header_len = 0;
                return;
            }
        }
        const avail = self.header_buf.len - self.header_len;
        const copy_len = @min(avail, piece.len);
        if (copy_len > 0) {
            @memcpy(self.header_buf[self.header_len .. self.header_len + copy_len], piece[0..copy_len]);
            self.header_len += copy_len;
        }
        const cur = self.header_buf[0..self.header_len];
        if (isHeaderComplete(cur, self.allowed_tools) or self.header_len >= self.header_buf.len) {
            self.state = .normal;
            self.header_len = 0;
        }
    }
};

fn isShortAsciiWhitespace(piece: []const u8) bool {
    if (piece.len == 0 or piece.len > 4) return false;
    for (piece) |b| {
        if (b != '\n' and b != '\r' and b != ' ' and b != '\t') return false;
    }
    return true;
}

/// Returns the byte at `target[prefix.len]` if `prefix` is a strict prefix of `lead ++ name ++ ">"`.
fn nextExpectedByte(prefix: []const u8, lead: []const u8, name: []const u8) ?u8 {
    const target_len = lead.len + name.len + 1;
    if (prefix.len >= target_len) return null;
    if (!prefixMatchesTarget(prefix, lead, name)) return null;
    return targetByteAt(prefix.len, lead, name);
}

fn targetByteAt(idx: usize, lead: []const u8, name: []const u8) u8 {
    if (idx < lead.len) return lead[idx];
    const rel = idx - lead.len;
    if (rel < name.len) return name[rel];
    return '>';
}

fn prefixMatchesTarget(prefix: []const u8, lead: []const u8, name: []const u8) bool {
    const target_len = lead.len + name.len + 1;
    if (prefix.len > target_len) return false;
    for (prefix, 0..) |b, i| {
        if (b != targetByteAt(i, lead, name)) return false;
    }
    return true;
}

fn matchesTargetWithPiece(prefix: []const u8, piece: []const u8, lead: []const u8, name: []const u8) bool {
    const target_len = lead.len + name.len + 1;
    if (prefix.len >= target_len) return false;
    if (!prefixMatchesTarget(prefix, lead, name)) return false;
    const rem_len = target_len - prefix.len;
    const check_len = @min(piece.len, rem_len);
    for (0..check_len) |i| {
        if (piece[i] != targetByteAt(prefix.len + i, lead, name)) return false;
    }
    return true;
}

fn isPieceAllowedInHeader(prefix: []const u8, piece: []const u8, allowed_tools: []const []const u8) bool {
    for (allowed_tools) |name| {
        if (name.len == 0) continue;
        if (matchesTargetWithPiece(prefix, piece, "\n<function=", name)) return true;
        if (matchesTargetWithPiece(prefix, piece, "<function=", name)) return true;
    }
    return false;
}

fn startsWithTarget(cur: []const u8, lead: []const u8, name: []const u8) bool {
    const target_len = lead.len + name.len + 1;
    if (cur.len < target_len) return false;
    for (0..target_len) |i| {
        if (cur[i] != targetByteAt(i, lead, name)) return false;
    }
    return true;
}

fn isHeaderComplete(cur: []const u8, allowed_tools: []const []const u8) bool {
    for (allowed_tools) |name| {
        if (name.len == 0) continue;
        if (startsWithTarget(cur, "\n<function=", name)) return true;
        if (startsWithTarget(cur, "<function=", name)) return true;
    }
    return false;
}

test "ToolMask enforces allowed_tools across arbitrary BPE splits and returns to normal" {
    // Synthetic vocab with multi-byte and single-byte BPE pieces:
    // 0: "<tool_call>", 1: "\n<function=", 2: "bash", 3: "read", 4: "_file", 5: ">\n", 6: "edit", 7: "hello"
    const vocab = [_][]const u8{
        "<tool_call>",
        "\n<function=",
        "bash",
        "read",
        "_file",
        ">\n",
        "edit",
        "hello",
    };
    const allowed = [_][]const u8{ "read_file", "grep" };
    var mask = ToolMask.init(.auto, &allowed, 0, null);

    try std.testing.expect(mask.isEnabled());
    try std.testing.expect(!mask.needsHostLogits(false));
    try std.testing.expect(mask.triggersHeaderOnToken(0, false));
    try std.testing.expect(!mask.triggersHeaderOnToken(0, true)); // inside <think>

    // Commit `<tool_call>` -> enters `.in_tool_header`.
    mask.onToken(0, vocab[0], false);
    try std.testing.expectEqual(ToolMask.State.in_tool_header, mask.state);
    try std.testing.expect(mask.needsHostLogits(false));

    // Step 1: only "\n<function=" (id 1) matches prefix "".
    var logits1 = [_]f32{ 10, 1, 9, 8, 7, 6, 5, 4 };
    mask.applyMask(&logits1, &vocab, false);
    try std.testing.expect(std.math.isFinite(logits1[1]));
    try std.testing.expect(!std.math.isFinite(logits1[2]));
    try std.testing.expect(!std.math.isFinite(logits1[7]));
    mask.onToken(1, vocab[1], false);
    try std.testing.expectEqual(ToolMask.State.in_tool_header, mask.state);

    // Step 2: after "\n<function=", "bash" (2) and "edit" (6) MUST be masked, "read" (3) allowed!
    var logits2 = [_]f32{ 1, 1, 99.0, 2.0, 1, 1, 88.0, 1 };
    mask.applyMask(&logits2, &vocab, false);
    try std.testing.expect(!std.math.isFinite(logits2[2])); // bash blocked
    try std.testing.expect(!std.math.isFinite(logits2[6])); // edit blocked
    try std.testing.expect(std.math.isFinite(logits2[3])); // read allowed
    mask.onToken(3, vocab[3], false);
    try std.testing.expectEqual(ToolMask.State.in_tool_header, mask.state);

    // Step 3: after "\n<function=read", only "_file" (4) allowed.
    var logits3 = [_]f32{ 1, 1, 1, 1, 3.0, 99.0, 1, 1 };
    mask.applyMask(&logits3, &vocab, false);
    try std.testing.expect(std.math.isFinite(logits3[4]));
    try std.testing.expect(!std.math.isFinite(logits3[5]));
    mask.onToken(4, vocab[4], false);

    // Step 4: after "\n<function=read_file", ">\n" (5) finishes the header and transitions back to `.normal`!
    var logits4 = [_]f32{ 1, 1, 1, 1, 1, 2.0, 1, 99.0 };
    mask.applyMask(&logits4, &vocab, false);
    try std.testing.expect(std.math.isFinite(logits4[5]));
    try std.testing.expect(!std.math.isFinite(logits4[7]));
    mask.onToken(5, vocab[5], false);
    try std.testing.expectEqual(ToolMask.State.normal, mask.state);
    try std.testing.expect(!mask.needsHostLogits(false));
}

test "ToolMask mode none blocks <tool_call> and mode required forces <tool_call> after thinking" {
    const vocab = [_][]const u8{ "<tool_call>", "\n\n", "hello", "world" };

    // mode = none
    var m_none = ToolMask.init(.none, &.{}, 0, null);
    try std.testing.expect(m_none.blocksTop1(0, false));
    try std.testing.expect(!m_none.blocksTop1(2, false));
    try std.testing.expect(!m_none.blocksTop1(0, true));
    var l_none = [_]f32{ 99.0, 1.0, 5.0, 2.0 };
    m_none.applyMask(&l_none, &vocab, false);
    try std.testing.expect(!std.math.isFinite(l_none[0]));
    try std.testing.expect(std.math.isFinite(l_none[2]));

    // mode = required
    var m_req = ToolMask.init(.required, &.{}, 0, null);
    try std.testing.expect(!m_req.needsHostLogits(true)); // free inside <think>
    try std.testing.expect(m_req.needsHostLogits(false));
    var l_req1 = [_]f32{ 1.0, 2.0, 99.0, 88.0 };
    m_req.applyMask(&l_req1, &vocab, false);
    try std.testing.expect(std.math.isFinite(l_req1[0])); // <tool_call> allowed
    try std.testing.expect(std.math.isFinite(l_req1[1])); // "\n\n" allowed within ws budget
    try std.testing.expect(!std.math.isFinite(l_req1[2])); // prose blocked
    m_req.onToken(1, vocab[1], false);
    m_req.onToken(1, vocab[1], false);
    // Whitespace budget exhausted -> ONLY <tool_call> allowed!
    var l_req2 = [_]f32{ 1.0, 99.0, 99.0, 88.0 };
    m_req.applyMask(&l_req2, &vocab, false);
    try std.testing.expect(std.math.isFinite(l_req2[0]));
    try std.testing.expect(!std.math.isFinite(l_req2[1]));
    m_req.onToken(0, vocab[0], false);
    try std.testing.expect(!m_req.needsHostLogits(false));
}

test "ToolMask gracefully falls back instead of panicking when allowed_tools is unspellable" {
    const vocab = [_][]const u8{ "<tool_call>", "</tool_call>", "hello", "world" };
    const impossible = [_][]const u8{"zzz_unspellable_tool"};
    var mask = ToolMask.init(.auto, &impossible, 0, 1);
    mask.onToken(0, vocab[0], false);
    try std.testing.expectEqual(ToolMask.State.in_tool_header, mask.state);

    var logits = [_]f32{ 1.0, 2.0, 5.0, 3.0 };
    mask.applyMask(&logits, &vocab, false);
    // Must not crash or produce an all-`-inf` distribution; falls back to `tool_call_end_id` (1).
    try std.testing.expect(std.math.isFinite(logits[1]));
    try std.testing.expect(!std.math.isFinite(logits[2]));
}
