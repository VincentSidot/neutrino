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

/// Per-request finite-state logit mask for Tekken `[TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]{...}` (`#130`, `#211`).
/// Enforces `tool_mode` (`auto` / `none` / `required`), `allowed_tools` subsets,
/// v13+ `[ARGS]`-only termination (no `[CALL_ID]`), and `{` JSON start after `[ARGS]`
/// directly on decode logits without mutating `[AVAILABLE_TOOLS]` at position 0,
/// preserving 100% KV prefix cache hits across mode switches.
pub const TekkenToolMask = struct {
    mode: ToolMode = .auto,
    allowed_tools: []const []const u8 = &.{},
    tool_calls_id: u32 = 9,
    call_id_tok: u32 = 33,
    args_id: u32 = 32,
    think_open_id: u32 = 34,
    think_close_id: u32 = 35,
    eos_id: u32 = 2,
    /// Only Tekken v11 (`version < 13`) allows `[CALL_ID]` after a complete tool name (`#211`).
    allow_call_id: bool = false,
    allow_think_open: bool = true,
    state: State = .normal,
    name_buf: [256]u8 = @splat(0),
    name_len: usize = 0,
    tool_calls_started: u32 = 0,
    thinking_seen: bool = false,
    required_ws_budget: u8 = 2,
    args_ws_budget: u8 = 4,

    /// FSM state of the Tekken tool-call matcher.
    pub const State = enum {
        normal,
        in_tool_name,
        after_args,
    };

    /// Token ID configuration pulled dynamically from `TekkenTokenizer`.
    pub const TokenIds = struct {
        tool_calls_id: u32 = 9,
        call_id_tok: u32 = 33,
        args_id: u32 = 32,
        think_open_id: u32 = 34,
        think_close_id: u32 = 35,
        eos_id: u32 = 2,
        allow_call_id: bool = false,
    };

    /// Creates a `TekkenToolMask` for one request.
    pub fn init(
        mode: ToolMode,
        allowed_tools: []const []const u8,
        ids: TokenIds,
        allow_think_open: bool,
    ) TekkenToolMask {
        return .{
            .mode = mode,
            .allowed_tools = allowed_tools,
            .tool_calls_id = ids.tool_calls_id,
            .call_id_tok = ids.call_id_tok,
            .args_id = ids.args_id,
            .think_open_id = ids.think_open_id,
            .think_close_id = ids.think_close_id,
            .eos_id = ids.eos_id,
            .allow_call_id = ids.allow_call_id,
            .allow_think_open = allow_think_open,
        };
    }

    /// True when any dynamic tool constraint is configured.
    pub fn isEnabled(self: *const TekkenToolMask) bool {
        return self.mode != .auto or self.allowed_tools.len > 0;
    }

    /// True when the current decode step must read host logits and apply masking.
    pub fn needsHostLogits(self: *const TekkenToolMask, in_thinking: bool) bool {
        if (!self.isEnabled() or in_thinking) return false;
        if (self.state == .in_tool_name or self.state == .after_args) return true;
        if (self.mode == .required and self.tool_calls_started == 0) return true;
        return false;
    }

    /// True when a greedy GPU `top1_tok` is forbidden by the active mask.
    pub fn blocksTop1(self: *const TekkenToolMask, top1_tok: u32, in_thinking: bool) bool {
        if (self.needsHostLogits(in_thinking)) return true;
        return !in_thinking and self.mode == .none and top1_tok == self.tool_calls_id;
    }

    /// True when committing `tok_id` crosses into a masked phase so MTP must stop
    /// accepting subsequent unmasked draft tokens and drop to `k_draft = 0`.
    /// `[TOOL_CALLS]` ends thinking even when `[/THINK]` was omitted (`#211`).
    pub fn triggersBoundary(self: *const TekkenToolMask, tok_id: u32, in_thinking: bool) bool {
        if (!self.isEnabled()) return false;
        if (self.allowed_tools.len > 0 and tok_id == self.tool_calls_id) return true;
        if (!in_thinking and tok_id == self.args_id and (self.state == .in_tool_name or self.tool_calls_started > 0)) return true;
        if (in_thinking and self.mode == .required and self.tool_calls_started == 0 and tok_id == self.think_close_id) return true;
        return false;
    }

    /// Masks disallowed tokens in `logits` to `-inf` in place.
    pub fn applyMask(
        self: *const TekkenToolMask,
        logits: []f32,
        id_to_bytes: []const []const u8,
        is_special: []const bool,
        in_thinking: bool,
    ) void {
        if (!self.isEnabled() or in_thinking) return;
        const n = @min(logits.len, @min(id_to_bytes.len, is_special.len));

        if (self.mode == .none) {
            if (self.tool_calls_id < logits.len) logits[self.tool_calls_id] = -std.math.inf(f32);
            return;
        }

        if (self.state == .in_tool_name and self.allowed_tools.len > 0) {
            const prefix = self.name_buf[0..self.name_len];
            var exact_match = false;
            var first_ok: [4]u64 = @splat(0);
            for (self.allowed_tools) |name| {
                if (name.len == 0) continue;
                if (std.mem.eql(u8, prefix, name)) {
                    exact_match = true;
                } else if (prefix.len < name.len and std.mem.startsWith(u8, name, prefix)) {
                    const b = name[prefix.len];
                    first_ok[b >> 6] |= (@as(u64, 1) << @as(u6, @truncate(b)));
                }
            }
            const has_cont = (first_ok[0] | first_ok[1] | first_ok[2] | first_ok[3]) != 0;

            var kept: usize = 0;
            var best_fallback_id: usize = 0;
            var best_fallback_val: f32 = -std.math.inf(f32);
            for (0..n) |id| {
                const v = logits[id];
                if (v > best_fallback_val) {
                    best_fallback_val = v;
                    best_fallback_id = id;
                }
                if (exact_match and (id == self.args_id or (self.allow_call_id and id == self.call_id_tok))) {
                    kept += 1;
                    continue;
                }
                if (is_special[id] or !has_cont) {
                    logits[id] = -std.math.inf(f32);
                    continue;
                }
                const piece = id_to_bytes[id];
                if (piece.len == 0) {
                    logits[id] = -std.math.inf(f32);
                    continue;
                }
                const b0 = piece[0];
                if ((first_ok[b0 >> 6] & (@as(u64, 1) << @as(u6, @truncate(b0)))) == 0 or
                    !isTekkenNamePieceAllowed(prefix, piece, self.allowed_tools))
                {
                    logits[id] = -std.math.inf(f32);
                } else {
                    kept += 1;
                }
            }
            if (n < logits.len) {
                for (n..logits.len) |id| logits[id] = -std.math.inf(f32);
            }
            if (kept == 0 and n > 0) {
                if (self.args_id < logits.len) {
                    logits[self.args_id] = 0.0;
                } else {
                    logits[best_fallback_id] = best_fallback_val;
                }
            }
            return;
        }

        if (self.state == .after_args) {
            // First non-whitespace byte after `[ARGS]` MUST be `{` (`#211`).
            const allow_ws = self.args_ws_budget > 0;
            var kept: usize = 0;
            var best_fallback_id: usize = 0;
            var best_fallback_val: f32 = -std.math.inf(f32);
            for (0..n) |id| {
                const v = logits[id];
                if (v > best_fallback_val) {
                    best_fallback_val = v;
                    best_fallback_id = id;
                }
                if (is_special[id] or !isTekkenArgsStartPiece(id_to_bytes[id], allow_ws)) {
                    logits[id] = -std.math.inf(f32);
                } else {
                    kept += 1;
                }
            }
            if (n < logits.len) {
                for (n..logits.len) |id| logits[id] = -std.math.inf(f32);
            }
            if (kept == 0 and n > 0) {
                logits[best_fallback_id] = best_fallback_val;
            }
            return;
        }

        if (self.mode == .required and self.tool_calls_started == 0 and self.state == .normal) {
            const allow_think = !self.thinking_seen and self.allow_think_open;
            for (0..logits.len) |id| {
                if (id == self.tool_calls_id) continue;
                if (allow_think and id == self.think_open_id) continue;
                if (self.required_ws_budget > 0 and id < n and !is_special[id] and isShortAsciiWhitespace(id_to_bytes[id])) {
                    continue;
                }
                logits[id] = -std.math.inf(f32);
            }
        }
    }

    /// Advances the FSM after `tok_id` is committed to the output stream.
    /// `[TOOL_CALLS]` exits thinking even when `[/THINK]` was omitted (`#211`).
    pub fn onToken(self: *TekkenToolMask, tok_id: u32, piece: []const u8, in_thinking: bool) void {
        if (tok_id == self.think_open_id or tok_id == self.think_close_id) {
            self.thinking_seen = true;
        }
        if (!self.isEnabled()) return;

        if (tok_id == self.tool_calls_id) {
            if (in_thinking) self.thinking_seen = true;
            self.tool_calls_started += 1;
            if (self.allowed_tools.len > 0) {
                self.state = .in_tool_name;
                self.name_len = 0;
            } else {
                self.state = .normal;
            }
            return;
        }
        if (in_thinking) return;

        switch (self.state) {
            .normal => {
                if (tok_id == self.args_id and self.tool_calls_started > 0) {
                    self.state = .after_args;
                    self.args_ws_budget = 4;
                } else if (self.mode == .required and self.tool_calls_started == 0 and tok_id != self.think_open_id) {
                    if (self.required_ws_budget > 0) self.required_ws_budget -= 1;
                }
            },
            .in_tool_name => {
                if (tok_id == self.args_id) {
                    self.state = .after_args;
                    self.name_len = 0;
                    self.args_ws_budget = 4;
                    return;
                }
                if (tok_id == self.call_id_tok or tok_id == self.eos_id) {
                    self.state = .normal;
                    self.name_len = 0;
                    return;
                }
                const avail = self.name_buf.len - self.name_len;
                const copy_len = @min(avail, piece.len);
                if (copy_len > 0) {
                    @memcpy(self.name_buf[self.name_len .. self.name_len + copy_len], piece[0..copy_len]);
                    self.name_len += copy_len;
                }
                if (self.name_len >= self.name_buf.len) {
                    self.state = .normal;
                    self.name_len = 0;
                }
            },
            .after_args => {
                if (tok_id == self.eos_id) {
                    self.state = .normal;
                    return;
                }
                if (hasNonAsciiWhitespace(piece)) {
                    self.state = .normal;
                } else if (self.args_ws_budget > 0) {
                    self.args_ws_budget -= 1;
                }
            },
        }
    }
};

fn isTekkenArgsStartPiece(piece: []const u8, allow_ws_only: bool) bool {
    if (piece.len == 0) return false;
    for (piece) |b| {
        if (b == ' ' or b == '\t' or b == '\r' or b == '\n') continue;
        return b == '{';
    }
    return allow_ws_only and piece.len <= 4;
}

fn hasNonAsciiWhitespace(piece: []const u8) bool {
    for (piece) |b| {
        if (b != ' ' and b != '\t' and b != '\r' and b != '\n') return true;
    }
    return false;
}

fn isTekkenNamePieceAllowed(prefix: []const u8, piece: []const u8, allowed_tools: []const []const u8) bool {
    for (allowed_tools) |name| {
        if (name.len == 0 or prefix.len + piece.len > name.len) continue;
        if (std.mem.startsWith(u8, name, prefix) and
            std.mem.eql(u8, name[prefix.len .. prefix.len + piece.len], piece))
        {
            return true;
        }
    }
    return false;
}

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

test "TekkenToolMask enforces mode none, required after [/THINK], and allowed_tools subsets (#130)" {
    // Synthetic Tekken v15 vocab:
    // 0: "[TOOL_CALLS]", 1: "[CALL_ID]", 2: "[ARGS]", 3: "[THINK]", 4: "[/THINK]",
    // 5: "read", 6: "_file", 7: "bash", 8: "hello", 9: " "
    const vocab = [_][]const u8{
        "[TOOL_CALLS]",
        "[CALL_ID]",
        "[ARGS]",
        "[THINK]",
        "[/THINK]",
        "read",
        "_file",
        "bash",
        "hello",
        " ",
    };
    const is_sp = [_]bool{ true, true, true, true, true, false, false, false, false, false };
    const ids_v11: TekkenToolMask.TokenIds = .{
        .tool_calls_id = 0,
        .call_id_tok = 1,
        .args_id = 2,
        .think_open_id = 3,
        .think_close_id = 4,
        .eos_id = 99,
        .allow_call_id = true,
    };

    // 1. mode = none blocks [TOOL_CALLS] outside thinking, never inside thinking.
    {
        const m = TekkenToolMask.init(.none, &.{}, ids_v11, true);
        try std.testing.expect(m.blocksTop1(0, false));
        try std.testing.expect(!m.blocksTop1(8, false));
        try std.testing.expect(!m.blocksTop1(0, true));
        var logits = [_]f32{ 50, 1, 1, 1, 1, 1, 1, 1, 5, 1 };
        m.applyMask(&logits, &vocab, &is_sp, false);
        try std.testing.expect(!std.math.isFinite(logits[0]));
        try std.testing.expect(std.math.isFinite(logits[8]));
    }

    // 2. mode = required allows [THINK] first, then forces [TOOL_CALLS] once [/THINK] closes (v11 allows [CALL_ID]).
    {
        var m = TekkenToolMask.init(.required, &.{"read_file"}, ids_v11, true);
        try std.testing.expect(m.needsHostLogits(false));
        var l0 = [_]f32{ 2, 1, 1, 9, 1, 1, 1, 1, 99, 1 };
        m.applyMask(&l0, &vocab, &is_sp, false);
        try std.testing.expect(std.math.isFinite(l0[0])); // [TOOL_CALLS] allowed
        try std.testing.expect(std.math.isFinite(l0[3])); // [THINK] allowed initially
        try std.testing.expect(!std.math.isFinite(l0[8])); // prose blocked

        // Model opens [THINK] -> free inside thinking; [/THINK] triggers boundary!
        m.onToken(3, vocab[3], false);
        try std.testing.expect(!m.needsHostLogits(true));
        try std.testing.expect(m.triggersBoundary(4, true));
        m.onToken(4, vocab[4], true);
        try std.testing.expect(m.thinking_seen);

        // After [/THINK], [THINK] is no longer allowed; only [TOOL_CALLS] (+ ws) allowed.
        m.required_ws_budget = 0;
        var l1 = [_]f32{ 2, 1, 1, 99, 1, 1, 1, 1, 99, 99 };
        m.applyMask(&l1, &vocab, &is_sp, false);
        try std.testing.expect(std.math.isFinite(l1[0]));
        try std.testing.expect(!std.math.isFinite(l1[3]));
        try std.testing.expect(!std.math.isFinite(l1[8]));
        try std.testing.expect(!std.math.isFinite(l1[9]));

        // Commit [TOOL_CALLS] -> enters .in_tool_name for "read_file".
        try std.testing.expect(m.triggersBoundary(0, false));
        m.onToken(0, vocab[0], false);
        try std.testing.expectEqual(TekkenToolMask.State.in_tool_name, m.state);

        // Step A: only "read" (5) allowed; "bash" (7) and [ARGS] (2) blocked!
        var la = [_]f32{ 1, 99, 99, 1, 1, 3, 1, 88, 77, 1 };
        m.applyMask(&la, &vocab, &is_sp, false);
        try std.testing.expect(std.math.isFinite(la[5]));
        try std.testing.expect(!std.math.isFinite(la[7]));
        try std.testing.expect(!std.math.isFinite(la[2]));
        m.onToken(5, vocab[5], false);

        // Step B: only "_file" (6) allowed.
        var lb = [_]f32{ 1, 99, 99, 1, 1, 1, 4, 88, 77, 1 };
        m.applyMask(&lb, &vocab, &is_sp, false);
        try std.testing.expect(std.math.isFinite(lb[6]));
        try std.testing.expect(!std.math.isFinite(lb[1]));
        m.onToken(6, vocab[6], false);

        // Step C (v11): exact match "read_file" -> [CALL_ID] (1) or [ARGS] (2) allowed!
        var lc = [_]f32{ 1, 5, 6, 1, 1, 99, 99, 99, 99, 1 };
        m.applyMask(&lc, &vocab, &is_sp, false);
        try std.testing.expect(std.math.isFinite(lc[1]));
        try std.testing.expect(std.math.isFinite(lc[2]));
        try std.testing.expect(!std.math.isFinite(lc[5]));
        try std.testing.expect(!std.math.isFinite(lc[8]));

        // Commit [CALL_ID] -> returns cleanly to .normal with 0 overhead!
        m.onToken(1, vocab[1], false);
        try std.testing.expectEqual(TekkenToolMask.State.normal, m.state);
        try std.testing.expect(!m.needsHostLogits(false));
    }

    // 3. Overlapping tool names ("read" and "read_file") allow both continuation and termination.
    {
        var m = TekkenToolMask.init(.auto, &.{ "read", "read_file" }, ids_v11, false);
        m.onToken(0, vocab[0], false);
        m.onToken(5, vocab[5], false); // prefix = "read"
        var l = [_]f32{ 1, 2, 3, 1, 1, 99, 4, 99, 99, 1 };
        m.applyMask(&l, &vocab, &is_sp, false);
        try std.testing.expect(std.math.isFinite(l[1])); // [CALL_ID] for "read" (v11)
        try std.testing.expect(std.math.isFinite(l[2])); // [ARGS] for "read"
        try std.testing.expect(std.math.isFinite(l[6])); // "_file" for "read_file"
        try std.testing.expect(!std.math.isFinite(l[7])); // "bash" blocked
    }

    // 4. Unspellable tool name gracefully falls back to [ARGS] instead of all -inf.
    {
        var m = TekkenToolMask.init(.auto, &.{"zzz_missing"}, ids_v11, false);
        m.onToken(0, vocab[0], false);
        var l = [_]f32{ 1, 1, 1, 1, 1, 5, 5, 5, 5, 1 };
        m.applyMask(&l, &vocab, &is_sp, false);
        try std.testing.expect(std.math.isFinite(l[2]));
        try std.testing.expect(!std.math.isFinite(l[8]));
    }
}

test "TekkenToolMask v15 blocks [CALL_ID], ends thinking on [TOOL_CALLS] without [/THINK], and requires { after [ARGS] (#211)" {
    // 0: "[TOOL_CALLS]", 1: "[CALL_ID]", 2: "[ARGS]", 3: "[THINK]", 4: "[/THINK]",
    // 5: "read", 6: " executes", 7: "bash", 8: "yd6d", 9: " ", 10: "{", 11: " {\""
    const vocab = [_][]const u8{
        "[TOOL_CALLS]",
        "[CALL_ID]",
        "[ARGS]",
        "[THINK]",
        "[/THINK]",
        "read",
        " executes",
        "bash",
        "yd6d",
        " ",
        "{",
        " {\"",
    };
    const is_sp = [_]bool{ true, true, true, true, true, false, false, false, false, false, false, false };
    const ids_v15: TekkenToolMask.TokenIds = .{
        .tool_calls_id = 0,
        .call_id_tok = 1,
        .args_id = 2,
        .think_open_id = 3,
        .think_close_id = 4,
        .eos_id = 99,
        .allow_call_id = false,
    };

    var m = TekkenToolMask.init(.auto, &.{ "read", "bash" }, ids_v15, true);

    // 1. Model opens [THINK] and jumps straight to [TOOL_CALLS] WITHOUT [/THINK]:
    //    `triggersBoundary` MUST fire while `in_thinking == true` and `onToken` MUST enter `.in_tool_name`!
    m.onToken(3, vocab[3], false);
    try std.testing.expect(m.triggersBoundary(0, true));
    m.onToken(0, vocab[0], true);
    try std.testing.expectEqual(TekkenToolMask.State.in_tool_name, m.state);
    try std.testing.expect(m.needsHostLogits(false));

    // Only declared names ("read" = 5, "bash" = 7) can come out; " executes" (6) and "yd6d" (8) are blocked!
    var l_name = [_]f32{ 1, 1, 1, 1, 1, 2, 99, 3, 99, 99, 99, 99 };
    m.applyMask(&l_name, &vocab, &is_sp, false);
    try std.testing.expect(std.math.isFinite(l_name[5]));
    try std.testing.expect(std.math.isFinite(l_name[7]));
    try std.testing.expect(!std.math.isFinite(l_name[6]));
    try std.testing.expect(!std.math.isFinite(l_name[8]));
    m.onToken(5, vocab[5], false); // "read"

    // 2. Once complete name "read" is emitted on v15: ONLY [ARGS] (2) is allowed; [CALL_ID] (1) and " executes" (6) MUST be blocked!
    var l_end = [_]f32{ 99, 99, 2, 99, 99, 99, 99, 99, 99, 99, 99, 99 };
    m.applyMask(&l_end, &vocab, &is_sp, false);
    try std.testing.expect(!std.math.isFinite(l_end[1])); // [CALL_ID] forbidden on v13+/v15
    try std.testing.expect(!std.math.isFinite(l_end[6])); // " executes" forbidden
    try std.testing.expect(std.math.isFinite(l_end[2])); // ONLY [ARGS] allowed

    // 3. Committing [ARGS] triggers boundary and enters `.after_args`:
    //    first non-whitespace byte MUST be `{` (blocks junk like "yd6d" = 8, allows " " = 9, "{" = 10, " {\"" = 11).
    try std.testing.expect(m.triggersBoundary(2, false));
    m.onToken(2, vocab[2], false);
    try std.testing.expectEqual(TekkenToolMask.State.after_args, m.state);
    try std.testing.expect(m.needsHostLogits(false));

    var l_args = [_]f32{ 99, 99, 99, 99, 99, 99, 99, 99, 99, 4, 5, 6 };
    m.applyMask(&l_args, &vocab, &is_sp, false);
    try std.testing.expect(!std.math.isFinite(l_args[0]));
    try std.testing.expect(!std.math.isFinite(l_args[8])); // "yd6d" blocked
    try std.testing.expect(std.math.isFinite(l_args[9])); // leading space allowed
    try std.testing.expect(std.math.isFinite(l_args[10])); // "{" allowed
    try std.testing.expect(std.math.isFinite(l_args[11])); // " {\"" allowed

    // Whitespace keeps `.after_args`; committing " {\"" returns cleanly to `.normal` (0 overhead!).
    m.onToken(9, vocab[9], false);
    try std.testing.expectEqual(TekkenToolMask.State.after_args, m.state);
    m.onToken(11, vocab[11], false);
    try std.testing.expectEqual(TekkenToolMask.State.normal, m.state);
    try std.testing.expect(!m.needsHostLogits(false));
}
