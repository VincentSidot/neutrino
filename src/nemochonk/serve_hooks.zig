//! Pluggable sampling, Leviathan speculative verification, progress, and VRAM
//! telemetry hook types for `NemoChonkEngine` (`ServeAdapter`).

const std = @import("std");
const loader_mod = @import("loader.zig");

const num_moe_blocks = loader_mod.num_moe_blocks;
const num_experts = loader_mod.num_experts;

/// Live VRAM and host-mmap breakdown for NemoChonk-Nano-95B-A7B.
pub const VramBreakdown = struct {
    dense_mib: u64 = 0,
    kv_dsa_mib: u64 = 0,
    hot_slabs_mib: u64 = 0,
    cold_mmap_mib: u64 = 0,
    hot_hit_pct: f64 = 0.0,
    hot_slabs: u32 = 0,
    total_experts: u32 = num_moe_blocks * num_experts,
};

/// Result of one host-side sampling call (`#130`).
pub const SampleOutcome = struct {
    token: u32,
    /// Top-k raw-logit Shannon entropy in nats (`NaN` when not computed).
    entropy: f32 = std.math.nan(f32),
};

/// Stack-resident stochastic draft proposal distribution `q(x)` over a GPU top-64
/// drafter shortlist for exact lossless Leviathan speculative verification.
pub const DraftDist = struct {
    token: u32 = 0,
    token_prob: f32 = 1.0,
    len: u8 = 0,
    ids: [64]u32 = @splat(0),
    probs: [64]f32 = @splat(0.0),
};

/// Result of verifying one speculative draft proposal against target logits.
pub const VerifyOutcome = struct {
    accepted: bool,
    token: u32,
    entropy: f32 = std.math.nan(f32),
};

/// Pluggable host-side token sampler & dynamic logit mask hook (`#130`).
pub const SampleHook = struct {
    ctx: *anyopaque,
    sampleFn: *const fn (ctx: *anyopaque, logits: []f32, pos: usize, in_thinking: bool) SampleOutcome,
    sampleTopKFn: ?*const fn (ctx: *anyopaque, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?SampleOutcome = null,
    sampleDraftTopKFn: ?*const fn (ctx: *anyopaque, ids: []const u32, vals: []const f32, pos: usize) DraftDist = null,
    verifyDraftTopKFn: ?*const fn (ctx: *anyopaque, draft: *const DraftDist, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?VerifyOutcome = null,
    verifyDraftFullFn: ?*const fn (ctx: *anyopaque, draft: *const DraftDist, logits: []f32, pos: usize, in_thinking: bool) VerifyOutcome = null,
    needsHostLogitsFn: ?*const fn (ctx: *anyopaque, in_thinking: bool) bool = null,
    blocksTop1Fn: ?*const fn (ctx: *anyopaque, top1_tok: u32, in_thinking: bool) bool = null,
    triggersBoundaryFn: ?*const fn (ctx: *anyopaque, tok_id: u32, in_thinking: bool) bool = null,
    onCommittedFn: ?*const fn (ctx: *anyopaque, tok_id: u32, in_thinking: bool) void = null,

    /// Fast GPU top-64 shortlist sampler (`88 us` / `2 KiB` DtoH, `#134`); returns `null` to fall back to full logits.
    pub fn sampleTopK(self: SampleHook, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?SampleOutcome {
        if (self.sampleTopKFn) |f| return f(self.ctx, ids, vals, pos, in_thinking);
        return null;
    }

    /// Samples a stochastic draft token + normalized proposal distribution `q(x)` from GPU top-64 drafter logits.
    pub fn sampleDraftTopK(self: SampleHook, ids: []const u32, vals: []const f32, pos: usize) ?DraftDist {
        if (self.sampleDraftTopKFn) |f| return f(self.ctx, ids, vals, pos);
        return null;
    }

    /// Exact lossless Leviathan verification against a GPU target top-64 shortlist (`null` -> full vocab fallback).
    pub fn verifyDraftTopK(self: SampleHook, draft: *const DraftDist, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?VerifyOutcome {
        if (self.verifyDraftTopKFn) |f| return f(self.ctx, draft, ids, vals, pos, in_thinking);
        return null;
    }

    /// Exact lossless Leviathan verification against full-vocabulary mutable `logits`.
    pub fn verifyDraftFull(self: SampleHook, draft: *const DraftDist, logits: []f32, pos: usize, in_thinking: bool) ?VerifyOutcome {
        if (self.verifyDraftFullFn) |f| return f(self.ctx, draft, logits, pos, in_thinking);
        return null;
    }

    /// Draws one token ID from mutable `logits` at sequence position `pos`.
    pub fn sample(self: SampleHook, logits: []f32, pos: usize, in_thinking: bool) SampleOutcome {
        return self.sampleFn(self.ctx, logits, pos, in_thinking);
    }

    /// True when the current decode step requires reading host logits (masking / sampling).
    pub fn needsHostLogits(self: SampleHook, in_thinking: bool) bool {
        if (self.needsHostLogitsFn) |f| return f(self.ctx, in_thinking);
        return false;
    }

    /// True when a greedy GPU `top1` token is forbidden by an active mask.
    pub fn blocksTop1(self: SampleHook, top1_tok: u32, in_thinking: bool) bool {
        if (self.blocksTop1Fn) |f| return f(self.ctx, top1_tok, in_thinking);
        return false;
    }

    /// True when committing `tok_id` enters a masked boundary requiring `k_draft = 0` on the next token.
    pub fn triggersBoundary(self: SampleHook, tok_id: u32, in_thinking: bool) bool {
        if (self.triggersBoundaryFn) |f| return f(self.ctx, tok_id, in_thinking);
        return false;
    }

    /// Notifies the hook that `tok_id` has been committed to the output stream.
    pub fn onCommitted(self: SampleHook, tok_id: u32, in_thinking: bool) void {
        if (self.onCommittedFn) |f| f(self.ctx, tok_id, in_thinking);
    }
};

/// Live request phase progress callbacks forwarded into `MetricsStore` (`#134`).
pub const ProgressHook = struct {
    ctx: *anyopaque,
    onPrefillStartFn: *const fn (ctx: *anyopaque, total_new: u32, cached: u32) void,
    onPrefillChunkFn: *const fn (ctx: *anyopaque, done: u32, total: u32) void,
    onDecodeStartFn: *const fn (ctx: *anyopaque) void,
    onDecodeTokenFn: *const fn (ctx: *anyopaque, generated: u32) void,
};
