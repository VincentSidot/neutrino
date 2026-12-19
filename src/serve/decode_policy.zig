//! Unified per-request decode policy shared across LLM backends (Qwen4
//! `ContinuousScheduler` + `solo_mtp`, NemoChonk `SamplerAdapter`, and future
//! models).
//!
//! Centralizes:
//! - Token sampling (`Sampler` + `Params` + optional top-k Shannon entropy `#110`),
//! - Dynamic tool-call logit masking (`ToolMask` for Qwen4 / `TekkenToolMask` for Tekken `#70`, `#130`),
//! - Sampler-level JSON schema PDA logit masking (`JsonSchemaMask` `#143`),
//! - Speculative MTP boundary detection (`triggersMtpBoundary`, ensuring both
//!   tool-header transitions and `</think>` / `[/THINK]` -> JSON schema handoffs
//!   never overshoot a draft window).

const std = @import("std");
const sampler = @import("sampler.zig");
const tool_mask = @import("tool_mask.zig");
const json_schema_mask = @import("json_schema_mask.zig");
const common = @import("common.zig");
const tokenizer = @import("tokenizer");

/// Model-agnostic vocabulary slice view for logit masking (`ToolMask` & `JsonSchemaMask`).
pub const VocabView = union(enum) {
    /// Plain slice of token byte pieces (Qwen4 GGUF BPE `tok.vocab`).
    slice: []const []const u8,
    /// Tekken v15 vocabulary with explicit special-token flags (`tok.id_to_bytes`, `tok.is_special`).
    tekken: struct {
        bytes: []const []const u8,
        is_special: []const bool,
    },

    /// Returns the raw byte piece for `id`, or `""` for out-of-range / special tokens.
    pub fn piece(self: VocabView, id: u32) []const u8 {
        return switch (self) {
            .slice => |v| if (id < v.len) v[id] else "",
            .tekken => |tk| if (id < tk.bytes.len and !tk.is_special[id]) tk.bytes[id] else "",
        };
    }

    /// Callback compatible with `json_schema_mask.JsonSchemaMask.applyMask`.
    pub fn jsonPieceFn(ctx: *const anyopaque, id: u32) []const u8 {
        const self: *const VocabView = @ptrCast(@alignCast(ctx));
        return self.piece(id);
    }
};

/// Active tool-calling logit mask state (model-family tagged, zero heap allocations).
pub const ToolMaskUnion = union(enum) {
    none,
    qwen4: tool_mask.ToolMask,
    tekken: tool_mask.TekkenToolMask,

    /// True if tool-calling constraints are active.
    pub fn isEnabled(self: ToolMaskUnion) bool {
        return switch (self) {
            .none => false,
            .qwen4 => |m| m.isEnabled(),
            .tekken => |m| m.isEnabled(),
        };
    }

    /// True if host logits must be read before selecting the next token.
    pub fn needsHostLogits(self: ToolMaskUnion, in_thinking: bool) bool {
        return switch (self) {
            .none => false,
            .qwen4 => |m| m.needsHostLogits(in_thinking),
            .tekken => |m| m.needsHostLogits(in_thinking),
        };
    }

    /// True if greedy GPU `top1_tok` is disallowed and requires a masked host resample.
    pub fn blocksTop1(self: ToolMaskUnion, top1_tok: u32, in_thinking: bool) bool {
        return switch (self) {
            .none => false,
            .qwen4 => |m| m.blocksTop1(top1_tok, in_thinking),
            .tekken => |m| m.blocksTop1(top1_tok, in_thinking),
        };
    }

    /// True if any token logit is masked at the current step (requiring full host logits
    /// instead of unmasked GPU top-K shortlist sampling). In `mode == .auto` with
    /// `allowed_tools`, `.normal` state masks 0 tokens so GPU top-K stays at full speed.
    pub fn masksAnyToken(self: ToolMaskUnion, in_thinking: bool) bool {
        if (in_thinking) return false;
        return switch (self) {
            .none => false,
            .qwen4 => |m| m.isEnabled() and (m.needsHostLogits(false) or m.mode == .none),
            .tekken => |m| m.isEnabled() and (m.needsHostLogits(false) or m.mode == .none),
        };
    }

    /// True if committing `tok_id` enters a constrained header/mode transition that
    /// should stop speculative MTP verification on the current step.
    pub fn triggersBoundary(self: ToolMaskUnion, tok_id: u32, prev_thinking: bool, next_thinking: bool) bool {
        return switch (self) {
            .none => false,
            .qwen4 => |m| m.isEnabled() and
                (m.triggersHeaderOnToken(tok_id, prev_thinking) or
                    (prev_thinking and !next_thinking and m.mode == .required and m.tool_calls_started == 0)),
            .tekken => |m| m.triggersBoundary(tok_id, prev_thinking),
        };
    }

    /// Applies tool logit mask in-place onto `logits`.
    pub fn applyMask(self: *const ToolMaskUnion, logits: []f32, vocab: VocabView, in_thinking: bool) void {
        switch (self.*) {
            .none => {},
            .qwen4 => |m| if (m.isEnabled()) {
                switch (vocab) {
                    .slice => |v| m.applyMask(logits, v, in_thinking),
                    .tekken => |tk| m.applyMask(logits, tk.bytes, in_thinking),
                }
            },
            .tekken => |m| if (m.isEnabled() and !in_thinking) {
                switch (vocab) {
                    .tekken => |tk| m.applyMask(logits, tk.bytes, tk.is_special, in_thinking),
                    .slice => {},
                }
            },
        }
    }

    /// Advances tool-mask state after `tok_id` is committed.
    pub fn onToken(self: *ToolMaskUnion, tok_id: u32, piece: []const u8, in_thinking: bool) void {
        switch (self.*) {
            .none => {},
            .qwen4 => |*m| if (m.isEnabled()) m.onToken(tok_id, piece, in_thinking),
            .tekken => |*m| if (m.isEnabled()) m.onToken(tok_id, piece, in_thinking),
        }
    }
};

/// Result of sampling one token under `DecodePolicy`.
pub const SampleResult = struct {
    token: u32,
    entropy: f32 = std.math.nan(f32),
};

/// Unified per-request sampler + tool-mask + JSON-schema mask policy (`0` allocs/tok).
pub const DecodePolicy = struct {
    samp: sampler.Sampler,
    params: sampler.Params,
    tool_mask: ToolMaskUnion = .none,
    json_mask: json_schema_mask.JsonSchemaMask = .{},
    compute_entropy: bool = false,
    think_close_id: ?u32 = null,

    /// Builds a `DecodePolicy` configured for Qwen4 (`ToolMask` + `JsonSchemaMask`) with explicit RNG `seed`.
    pub fn initQwen4(opts: common.GenerateOptions, seed: u64, tok: *const tokenizer.Tokenizer) DecodePolicy {
        return .{
            .samp = sampler.Sampler.init(seed),
            .params = opts.sampling,
            .tool_mask = .{ .qwen4 = tool_mask.ToolMask.init(
                opts.tool_mode,
                opts.allowed_tools,
                tok.tool_call_start_id,
                tok.tool_call_end_id,
            ) },
            .json_mask = json_schema_mask.JsonSchemaMask.init(opts.json_schema, tok.eos_id, tok.think_start_id),
            .compute_entropy = opts.include_entropy or !opts.sampling.isGreedy(),
            .think_close_id = tok.think_end_id,
        };
    }

    /// Builds a `DecodePolicy` configured for Tekken v15 / NemoChonk (`TekkenToolMask` + `JsonSchemaMask`).
    pub fn initTekken(opts: common.GenerateOptions, tok: *const tokenizer.tekken.TekkenTokenizer) DecodePolicy {
        return .{
            .samp = sampler.Sampler.init(opts.sampling.seed),
            .params = opts.sampling,
            .tool_mask = .{ .tekken = tool_mask.TekkenToolMask.init(
                opts.tool_mode,
                opts.allowed_tools,
                .{
                    .tool_calls_id = tok.tool_calls_id,
                    .call_id_tok = tok.call_id_tok,
                    .args_id = tok.args_id,
                    .think_open_id = tok.think_open_id,
                    .think_close_id = tok.think_close_id,
                    .eos_id = tok.eos_id,
                },
                opts.reasoning_effort != .off,
            ) },
            .json_mask = json_schema_mask.JsonSchemaMask.init(opts.json_schema, tok.eos_id, tok.think_open_id),
            .compute_entropy = opts.include_entropy or !opts.sampling.isGreedy(),
            .think_close_id = tok.think_close_id,
        };
    }

    /// True if either tool-calling or JSON-schema logit constraints are enabled.
    pub fn isConstrained(self: DecodePolicy) bool {
        return self.tool_mask.isEnabled() or self.json_mask.isEnabled();
    }

    /// True if full host logits are required at the current step (skipping fast GPU top-1/top-K).
    pub fn needsHostLogits(self: DecodePolicy, in_thinking: bool) bool {
        return self.tool_mask.needsHostLogits(in_thinking) or self.json_mask.needsHostLogits(in_thinking);
    }

    /// True if greedy GPU `top1_tok` violates an active constraint and needs masked host resampling.
    pub fn blocksTop1(self: DecodePolicy, top1_tok: u32, in_thinking: bool) bool {
        return self.tool_mask.blocksTop1(top1_tok, in_thinking) or self.json_mask.needsHostLogits(in_thinking);
    }

    /// True if committing `tok_id` crosses a tool-header or `</think>`/`[/THINK]` -> JSON-schema
    /// boundary that must stop speculative MTP verification on this step.
    pub fn triggersMtpBoundary(self: DecodePolicy, tok_id: u32, prev_thinking: bool, next_thinking: bool) bool {
        if (self.json_mask.isEnabled()) {
            if (prev_thinking and !next_thinking) return true;
            if (self.think_close_id) |tc| {
                if (tok_id == tc) return true;
            }
        }
        return self.tool_mask.triggersBoundary(tok_id, prev_thinking, next_thinking);
    }

    /// Applies all active logit masks (tool mask + JSON schema mask) onto `logits`.
    pub fn applyMasks(self: *const DecodePolicy, logits: []f32, vocab: VocabView, in_thinking: bool) void {
        self.tool_mask.applyMask(logits, vocab, in_thinking);
        if (self.json_mask.isEnabled() and !in_thinking) {
            self.json_mask.applyMask(logits, VocabView.jsonPieceFn, &vocab, in_thinking);
        }
    }

    /// Attempts fast GPU Top-K sampling (returns `null` only when the current step
    /// actively masks logits, keeping 0-overhead GPU top-K on 99.9% of tokens in `mode == .auto`).
    pub fn sampleTopK(self: *DecodePolicy, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?SampleResult {
        if (self.tool_mask.masksAnyToken(in_thinking) or self.json_mask.needsHostLogits(in_thinking)) return null;
        var ent: f32 = std.math.nan(f32);
        const tok = self.samp.sampleFromTopK(ids, vals, self.params, pos, if (self.compute_entropy) &ent else null) orelse return null;
        return .{ .token = tok, .entropy = ent };
    }

    /// Masks `logits` and samples the next token (with optional top-k Shannon entropy).
    pub fn sampleLogits(self: *DecodePolicy, logits: []f32, pos: usize, vocab: VocabView, in_thinking: bool) SampleResult {
        self.applyMasks(logits, vocab, in_thinking);
        if (self.compute_entropy) {
            const res = self.samp.sampleAtWithEntropy(logits, self.params, pos);
            return .{ .token = res.token, .entropy = res.entropy };
        }
        return .{ .token = self.samp.sampleAt(logits, self.params, pos) };
    }

    /// Samples a stochastic draft proposal `d ~ q` over a GPU top-K drafter shortlist
    /// for exact lossless Leviathan speculative rejection sampling.
    pub fn sampleDraftTopK(self: *const DecodePolicy, ids: []const u32, vals: []const f32, pos: usize) sampler.DraftDist {
        return self.samp.sampleDraftFromTopK(ids, vals, self.params, pos);
    }

    /// Exact lossless Leviathan verification over a GPU target top-K shortlist
    /// (returns `null` when masking is active or full-vocab target `p(x)` is needed).
    pub fn verifyDraftDistTopK(
        self: *const DecodePolicy,
        draft: *const sampler.DraftDist,
        ids: []const u32,
        vals: []const f32,
        pos: usize,
        in_thinking: bool,
    ) ?sampler.SpecOutcomeWithEntropy {
        if (self.tool_mask.masksAnyToken(in_thinking) or self.json_mask.needsHostLogits(in_thinking)) return null;
        var ent: f32 = std.math.nan(f32);
        const out = self.samp.verifyDraftFromTopK(draft, ids, vals, self.params, pos, if (self.compute_entropy) &ent else null) orelse return null;
        return .{ .accepted = out.accepted, .token = out.token, .entropy = ent };
    }

    /// Masks `logits` and performs exact lossless Leviathan verification against a draft distribution.
    pub fn verifyDraftDistLogits(
        self: *const DecodePolicy,
        draft: *const sampler.DraftDist,
        logits: []f32,
        pos: usize,
        vocab: VocabView,
        in_thinking: bool,
    ) sampler.SpecOutcomeWithEntropy {
        self.applyMasks(logits, vocab, in_thinking);
        return self.samp.verifyDraftDistAtWithEntropy(draft, logits, self.params, pos);
    }

    /// Masks `logits` and performs exact lossless speculative draft verification.
    pub fn verifyDraft(self: *DecodePolicy, draft_tok: u32, logits: []f32, pos: usize, vocab: VocabView, in_thinking: bool) sampler.SpecOutcomeWithEntropy {
        self.applyMasks(logits, vocab, in_thinking);
        return self.samp.verifyDraftAtWithEntropy(draft_tok, logits, self.params, pos);
    }

    /// Advances both tool-mask and JSON-schema mask automata after `tok_id` is committed.
    pub fn onCommitted(self: *DecodePolicy, tok_id: u32, piece: []const u8, in_thinking: bool) void {
        self.tool_mask.onToken(tok_id, piece, in_thinking);
        if (self.json_mask.isEnabled()) {
            self.json_mask.onCommitted(tok_id, piece, in_thinking);
        }
    }
};

test "DecodePolicy enforces json_schema boundary on </think> even without tool_mask" {
    const nodes = [_]json_schema_mask.SchemaNode{.{ .kind = .object }};
    const schema: json_schema_mask.CompiledSchema = .{ .nodes = &nodes };
    var pol: DecodePolicy = .{
        .samp = sampler.Sampler.init(1),
        .params = .{ .temperature = 0.0 },
        .tool_mask = .none,
        .json_mask = json_schema_mask.JsonSchemaMask.init(schema, 2, 10),
        .think_close_id = 11,
    };
    try std.testing.expect(pol.isConstrained());
    // During thinking, host logits are not required; outside thinking they are.
    try std.testing.expect(!pol.needsHostLogits(true));
    try std.testing.expect(pol.needsHostLogits(false));
    // Closing think tag MUST trigger MTP boundary so the very next token is masked to `{`.
    try std.testing.expect(pol.triggersMtpBoundary(11, true, false));

    const vocab_arr = [_][]const u8{ "hello", "{", "</s>", "123" };
    const vv: VocabView = .{ .slice = &vocab_arr };
    var logits = [_]f32{ 10.0, 1.0, 5.0, 8.0 };
    const out = pol.sampleLogits(&logits, 0, vv, false);
    try std.testing.expectEqual(@as(u32, 1), out.token); // forced `{`
}

test "DecodePolicy keeps fast GPU Top-K active in Tekken auto mode until [TOOL_CALLS]" {
    const allowed = [_][]const u8{"eval"};
    var pol: DecodePolicy = .{
        .samp = sampler.Sampler.init(42),
        .params = .{ .temperature = 0.7, .top_k = 4, .top_p = 1.0 },
        .tool_mask = .{ .tekken = tool_mask.TekkenToolMask.init(.auto, &allowed, .{}, true) },
    };
    const ids = [_]u32{ 100, 101, 102, 103 };
    const vals = [_]f32{ 8.0, 2.0, 1.0, 0.0 };

    // Normal state: zero tokens masked, so fast GPU Top-K succeeds without full host logits.
    try std.testing.expect(!pol.needsHostLogits(false));
    try std.testing.expect(pol.sampleTopK(&ids, &vals, 0, false) != null);

    // Committing [TOOL_CALLS] (9) triggers boundary and switches to host logit masking.
    try std.testing.expect(pol.triggersMtpBoundary(9, false, false));
    pol.onCommitted(9, "[TOOL_CALLS]", false);
    try std.testing.expect(pol.needsHostLogits(false));
    try std.testing.expect(pol.sampleTopK(&ids, &vals, 1, false) == null);

    // Committing "eval" + [ARGS] (32) returns to normal fast path.
    pol.onCommitted(100, "eval", false);
    pol.onCommitted(32, "[ARGS]", false);
    try std.testing.expect(!pol.needsHostLogits(false));
    try std.testing.expect(pol.sampleTopK(&ids, &vals, 3, false) != null);
}
