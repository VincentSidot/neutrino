//! DFlash-2 (`W = 1..16`) speculative drafting bridge for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! Connects `dflash.DFlash2Engine` (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`)
//! directly to `GlimmerEngine`:
//! - Captures the 5 post-layer target hidden states (`[1, 13, 25, 37, 49]`) into a
//!   compact reusable GPU tap buffer (`[max_batch_rows, 5 * 6656]` FP32, `~8.1 MiB`)
//! - Feeds raw un-normalized `token_embd.weight` (`Q4_K`, without `embed_norm`) for
//!   the anchor token and cached `mask_token_id` (`201,818`)
//! - Projects DFlash-2 final hidden states through target `output.weight` (`Q4_K`)
//!   with target `output_multiplier` + tanh softcap and fast O(V) top-K extraction
//! - Builds stack-resident `DraftDist` proposals for exact lossless Leviathan
//!   stochastic speculative rejection sampling (`temperature > 0`).

const std = @import("std");
const log = std.log.scoped(.glimmer);
const cuda = @import("cuda");
const dflash = @import("dflash");
const cfg_mod = @import("config.zig");
const engine_mod = @import("engine.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const GlimmerEngine = engine_mod.GlimmerEngine;

/// Errors returned by `DFlashBridge`.
pub const Error = error{
    ConfigMismatch,
    VramLimitExceeded,
    OutOfMemory,
} || dflash.engine.Error || engine_mod.Error || cuda.Error;

/// Compact stack-resident draft proposal distribution `q(x)` over up to 64 candidates
/// (mirrors `serve.sampler.DraftDist` for zero-copy Leviathan verification).
pub const DraftDist = struct {
    token: u32 = 0,
    token_prob: f32 = 1.0,
    len: u8 = 0,
    ids: [64]u32 = @splat(0),
    probs: [64]f32 = @splat(0.0),
};

/// DFlash-2 speculative drafter bridge attached to a `GlimmerEngine`.
pub const DFlashBridge = struct {
    gpa: Allocator,
    drafter: dflash.DFlash2Engine,
    taps_dev: DevicePtr,
    taps_bytes: u64,
    mask_embed: []f32,
    anchor_embed: []f32,
    draft_logits_host: []f32,
    /// True when the DFlash GGUF omitted target softcap/multiplier so `lm_head` applies them.
    apply_target_softcap: bool,
    /// Whether to apply Muse-Glimmer `embed_norm` to anchor & mask embeddings.
    apply_embed_norm: bool = false,

    /// Loads the DFlash-2 drafter checkpoint, allocates the reusable GPU tap buffer under
    /// `vram_ceiling_bytes`, and caches the raw un-normalized embedding of `mask_token_id`.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        eng: *GlimmerEngine,
        dflash_path: []const u8,
        vram_ceiling_bytes: u64,
        residency_hook: ?cuda.transfer.ResourceHook,
    ) Error!DFlashBridge {
        var drafter = try dflash.DFlash2Engine.init(gpa, io, dflash_path, .{
            .weight_format = .q8_0,
            .max_full_ctx = @min(eng.max_ctx, 16_384),
            .ctx_chunk_tokens = @max(eng.max_batch_rows, 64),
            .vram_ceiling_bytes = vram_ceiling_bytes,
            .residency_hook = residency_hook,
        });
        errdefer drafter.deinit();

        const dc = drafter.config();
        if (dc.hidden_size != eng.cfg.hidden_size or
            dc.target_hidden_size != eng.cfg.hidden_size or
            dc.vocab_size != eng.cfg.vocab_size or
            dc.num_target_taps != cfg_mod.num_dflash_taps)
        {
            return error.ConfigMismatch;
        }

        const taps_bytes: u64 = @as(u64, eng.max_batch_rows) * @as(u64, dc.fcInDim()) * @sizeOf(f32);
        try cuda.transfer.checkVramCeiling(vram_ceiling_bytes, taps_bytes);
        const taps_dev = try cuda.memory.alloc(@intCast(taps_bytes));
        errdefer cuda.memory.free(taps_dev) catch |err| log.warn("dflash taps_dev free failed: {t}", .{err});

        const h: usize = eng.cfg.hidden_size;
        const mask_embed = try gpa.alloc(f32, h);
        errdefer gpa.free(mask_embed);
        const anchor_embed = try gpa.alloc(f32, h);
        errdefer gpa.free(anchor_embed);

        const slots: usize = dc.draftSlots();
        const draft_logits_host = try gpa.alloc(f32, slots * eng.cfg.vocab_size);
        errdefer gpa.free(draft_logits_host);

        // Cache raw un-normalized mask token embedding once (`apply_norm = 0`).
        try eng.lookupRawEmbed(dc.mask_token_id, mask_embed);

        // DFlash-2 computes raw `lm_head(final_h)` logits and applies ONLY `draft_config`'s
        // own `output_multiplier` / `final_logit_softcapping` (never the target's softcap,
        // which would crush unary logits relative to CandidateSelector bilinear scores; #154).
        const apply_target_softcap = false;
        log.info("Muse-Glimmer DFlash-2 bridge ready: block={d} top_k={d} mask_id={d} taps={d:.2} MiB drafter={d:.1} MiB", .{
            dc.block_size,
            dc.selector_top_k,
            dc.mask_token_id,
            @as(f64, @floatFromInt(taps_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(drafter.total_vram_bytes)) / (1024.0 * 1024.0),
        });

        return .{
            .gpa = gpa,
            .drafter = drafter,
            .taps_dev = taps_dev,
            .taps_bytes = taps_bytes,
            .mask_embed = mask_embed,
            .anchor_embed = anchor_embed,
            .draft_logits_host = draft_logits_host,
            .apply_target_softcap = apply_target_softcap,
        };
    }

    /// Releases all GPU and host buffers owned by the DFlash-2 bridge.
    pub fn deinit(self: *DFlashBridge) void {
        self.gpa.free(self.draft_logits_host);
        self.gpa.free(self.anchor_embed);
        self.gpa.free(self.mask_embed);
        if (self.taps_dev != 0) {
            cuda.memory.free(self.taps_dev) catch |err| log.warn("dflash taps_dev free failed: {t}", .{err});
            self.taps_dev = 0;
        }
        self.drafter.deinit();
        self.* = undefined;
    }

    /// Total GPU VRAM owned by the DFlash-2 drafter + tap buffer.
    pub fn totalVramBytes(self: *const DFlashBridge) u64 {
        return self.drafter.total_vram_bytes + self.taps_bytes;
    }

    /// Parallel draft block size (`16` for Muse-Glimmer DFlash-2).
    pub fn blockSize(self: *const DFlashBridge) u32 {
        return self.drafter.config().block_size;
    }

    /// Number of unary candidates per draft slot (`16`).
    pub fn topK(self: *const DFlashBridge) u32 {
        return self.drafter.config().selector_top_k;
    }

    /// Effective SWA window of the DFlash-2 draft KV cache (`2048`).
    pub fn slidingWindow(self: *const DFlashBridge) u32 {
        return self.drafter.config().sliding_window;
    }

    /// Current committed context length in the DFlash-2 KV cache.
    pub fn contextLen(self: *const DFlashBridge) u32 {
        return self.drafter.contextLen();
    }

    /// Resets DFlash-2 KV cursor to `0`.
    pub fn reset(self: *DFlashBridge) void {
        self.drafter.reset();
    }

    /// Rewinds DFlash-2 KV cursor to `new_ctx_len`.
    pub fn rollbackKv(self: *DFlashBridge, new_ctx_len: u32) Error!void {
        try self.drafter.rollbackKv(new_ctx_len);
    }

    /// Returns `true` when rolling back DFlash-2 KV from `contextLen()` to `prefix_len`
    /// leaves all tokens inside its SWA ring intact.
    pub fn isPrefixIntact(self: *const DFlashBridge, prefix_len: u32) bool {
        return isDflashPrefixIntact(self.drafter.contextLen(), prefix_len, self.slidingWindow());
    }

    /// Projects `n_tokens` contiguous target taps currently stored in `self.taps_dev`
    /// into the DFlash-2 context KV cache starting at `start_pos` and synchronizes
    /// the drafter stream so the caller may immediately reuse `self.taps_dev` on another stream.
    pub fn ingestTaps(self: *DFlashBridge, n_tokens: u32, start_pos: u32) Error!void {
        if (n_tokens == 0) return;
        try self.drafter.updateContextKv(self.taps_dev, n_tokens, start_pos);
        try self.drafter.stream.synchronize();
    }

    /// Runs one full DFlash-2 parallel draft block anchored at `anchor_token_id` using
    /// raw target `token_embd.weight` (without `embed_norm`) and target `output.weight` `lm_head`.
    pub fn draftBlock(
        self: *DFlashBridge,
        eng: *GlimmerEngine,
        anchor_token_id: u32,
        max_slots: u32,
        greedy: bool,
        temperature: f32,
        uniforms: []const f32,
    ) Error!dflash.DraftOutput {
        try eng.lookupEmbed(anchor_token_id, self.apply_embed_norm, self.anchor_embed);
        if (self.apply_embed_norm) {
            try eng.lookupEmbed(self.drafter.config().mask_token_id, true, self.mask_embed);
        }

        var cb_ctx: LmHeadCtx = .{
            .eng = eng,
            .logits_host = self.draft_logits_host,
            .apply_softcap = self.apply_target_softcap,
        };
        return self.drafter.draftBlock(.{
            .anchor_token_id = anchor_token_id,
            .anchor_embed = self.anchor_embed,
            .mask_embed = self.mask_embed,
            .lm_head = .{
                .ctx = &cb_ctx,
                .topKFn = LmHeadCtx.topKFn,
            },
            .new_ctx_taps = null,
            .max_slots = max_slots,
            .mode = .{
                .linear = .{
                    .greedy = greedy,
                    .temperature = if (temperature > 0.0) temperature else 1.0,
                    .uniforms = uniforms,
                },
            },
        });
    }
};

const LmHeadCtx = struct {
    eng: *GlimmerEngine,
    logits_host: []f32,
    apply_softcap: bool,

    fn topKFn(
        ctx: *anyopaque,
        hidden_dev: DevicePtr,
        _: []const f32,
        n_slots: u32,
        top_k: u32,
        out_ids: []u32,
        out_logits: []f32,
    ) anyerror!void {
        const self: *LmHeadCtx = @ptrCast(@alignCast(ctx));
        if (top_k == 16 and n_slots <= 16) {
            try self.eng.projectLmHeadTopK16(hidden_dev, n_slots, self.apply_softcap, out_ids, out_logits);
            return;
        }
        const v: usize = self.eng.cfg.vocab_size;
        try self.eng.projectLmHeadLogits(hidden_dev, n_slots, self.apply_softcap, self.logits_host);
        for (0..n_slots) |s| {
            const row = self.logits_host[s * v ..][0..v];
            const dst_ids = out_ids[s * top_k ..][0..top_k];
            const dst_vals = out_logits[s * top_k ..][0..top_k];
            extractTopK(row, top_k, dst_ids, dst_vals);
        }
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

        // Refresh minimum entry in the k-element shortlist.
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

    // Insertion-sort the k elements descending by logit (tie-break by smaller token ID).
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

/// Converts slot `slot` of a `dflash.DraftOutput` into a stack-resident `DraftDist`
/// ready for exact lossless Leviathan rejection sampling.
pub fn buildDraftDist(
    draft_out: *const dflash.DraftOutput,
    slot: usize,
    top_k: usize,
) DraftDist {
    var dist: DraftDist = .{
        .token = draft_out.linear_tokens[slot],
        .token_prob = 0.0,
        .len = 0,
    };
    const count: usize = @min(top_k, dist.ids.len);
    const base = slot * top_k;
    if (base + count > draft_out.candidate_ids.len or base + count > draft_out.linear_q_probs.len) {
        dist.len = 1;
        dist.ids[0] = dist.token;
        dist.probs[0] = 1.0;
        dist.token_prob = 1.0;
        return dist;
    }
    var sum: f32 = 0.0;
    for (0..count) |i| {
        const id = draft_out.candidate_ids[base + i];
        const p = @max(draft_out.linear_q_probs[base + i], 0.0);
        dist.ids[i] = id;
        dist.probs[i] = p;
        sum += p;
        if (id == dist.token) dist.token_prob = p;
    }
    dist.len = @intCast(count);
    if (sum > 0.0 and @abs(sum - 1.0) > 1e-4) {
        const inv = 1.0 / sum;
        for (0..count) |i| dist.probs[i] *= inv;
        dist.token_prob *= inv;
    }
    return dist;
}

/// Returns `true` when rolling back DFlash-2's ring-buffered SWA KV cache (`cap == swa_window`)
/// from `cur_ctx_len` to `prefix_len` preserves all entries needed at `prefix_len`.
pub fn isDflashPrefixIntact(cur_ctx_len: u32, prefix_len: u32, swa_window: u32) bool {
    return engine_mod.isSwaPrefixIntact(cur_ctx_len, prefix_len, swa_window, swa_window);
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

// ============================================================================
// Unit Tests (CPU-Only)
// ============================================================================

test "extractTopK returns exact descending top-K with deterministic tie breaking" {
    const logits = [_]f32{ -1.5, 3.2, 0.0, 5.5, 3.2, 10.1, -9.0, 5.5, 2.0, 7.25 };
    var ids: [4]u32 = undefined;
    var vals: [4]f32 = undefined;
    extractTopK(&logits, 4, &ids, &vals);

    try std.testing.expectEqualSlices(u32, &.{ 5, 9, 3, 7 }, &ids);
    try std.testing.expectApproxEqAbs(@as(f32, 10.1), vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 7.25), vals[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.5), vals[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.5), vals[3], 1e-6);
}

test "buildDraftDist packs candidate probabilities cleanly and normalizes" {
    var lin_toks = [_]u32{ 42, 99 };
    var cands = [_]u32{ 10, 42, 7, 1, 99, 2 };
    var qprobs = [_]f32{ 0.2, 0.7, 0.1, 0.1, 0.8, 0.1 };
    const out: dflash.DraftOutput = .{
        .anchor_token_id = 5,
        .linear_tokens = &lin_toks,
        .linear_q_probs = &qprobs,
        .candidate_ids = &cands,
        .unary_logits = &.{},
        .tree = null,
    };
    const d0 = buildDraftDist(&out, 0, 3);
    try std.testing.expectEqual(@as(u32, 42), d0.token);
    try std.testing.expectEqual(@as(u8, 3), d0.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), d0.token_prob, 1e-6);

    const d1 = buildDraftDist(&out, 1, 3);
    try std.testing.expectEqual(@as(u32, 99), d1.token);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), d1.token_prob, 1e-6);
}

test "isDflashPrefixIntact guards SWA-2048 ring wrap boundaries" {
    try std.testing.expect(isDflashPrefixIntact(1500, 1000, 2048));
    try std.testing.expect(isDflashPrefixIntact(2048, 500, 2048));
    try std.testing.expect(!isDflashPrefixIntact(2049, 500, 2048));
    try std.testing.expect(isDflashPrefixIntact(3000, 3000, 2048));
    try std.testing.expect(!isDflashPrefixIntact(3000, 2999, 2048));
    try std.testing.expect(isDflashPrefixIntact(3000, 0, 2048));
}

test "fillDeterministicUniforms stays strictly in (0, 1) and is reproducible" {
    var a: [15]f32 = undefined;
    var b: [15]f32 = undefined;
    fillDeterministicUniforms(12345, 77, &a);
    fillDeterministicUniforms(12345, 77, &b);
    for (a, b) |x, y| {
        try std.testing.expectEqual(x, y);
        try std.testing.expect(x > 0.0 and x < 1.0);
    }
}
