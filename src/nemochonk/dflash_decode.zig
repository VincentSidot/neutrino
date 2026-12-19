//! Live **DFlash-2** (`DFlash2Engine`) speculative decoding wiring for
//! **NemoChonk-Nano-95B-A7B** (`#150`, `#151`).
//!
//! Connects the generic pure-Zig NVPTX `src/dflash/engine.zig` drafter to
//! NemoChonk's 40-block target model (`disable_native_mtp = true`, saving
//! `~944 MiB` VRAM -> net `~420+ MiB` VRAM saved vs native MTP-3!):
//! - Reuses NemoChonk's GPU `lm_head` (`Q8_0`) + 2-stage GPU Radix Top-64 for
//!   `dflash.LmHeadCallback` (`selector_top_k = 32 <= 64`, 1 single pass for `W <= 8`)
//! - Captures the 5 post-block `block_readout` taps `[0, 10, 19, 29, 39]` during
//!   prefill (`prefillTapSink`) and multi-row verify (`verifyDraftBlock`)
//! - Runs adaptive verify width `W in {4, 6, 8}` (`AdaptiveVerifyState` on `ema_hit`)
//!   with exact GDP `H=3` rollback and zero-alloc inner decode loop
//! - Supports both 100% bit-exact greedy and lossless Leviathan stochastic sampling

const std = @import("std");
const log = std.log.scoped(.nemochonk_dflash);
const cuda = @import("cuda");
const dflash = @import("dflash");
const engine_mod = @import("engine.zig");
const mtp_mod = @import("mtp.zig");
const prefill_mod = @import("prefill.zig");
const dflash_hooks = @import("dflash_hooks.zig");
const serve_hooks = @import("serve_hooks.zig");
const later_mod = @import("later.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const DraftDist = serve_hooks.DraftDist;
const SampleHook = serve_hooks.SampleHook;
const ProgressHook = serve_hooks.ProgressHook;
const ThinkingBudgetState = later_mod.ThinkingBudgetState;
const EntropyAccumulator = later_mod.EntropyAccumulator;

const dim = engine_mod.dim;
const vocab_size = engine_mod.vocab_size;
const max_batch = engine_mod.max_batch;

/// Default token capacity of the reusable prefill tap staging buffer (`256 * 5 * 3072 * 4 = 15 MiB`).
pub const default_prefill_tap_tokens: u32 = 256;

/// Errors returned by `DFlashDrafter` initialization and decoding.
pub const Error = error{
    IncompatibleCheckpoint,
    InvalidTopK,
    CallbackFailed,
    VramLimitExceeded,
    OutOfMemory,
} || dflash.engine.Error || engine_mod.Error;

/// Initialization options for `DFlashDrafter`.
pub const InitOptions = struct {
    /// On-GPU weight quantization for the DFlash-2 backbone (`.q8_0` ~850 MiB `IMMA.16832` default, `.q4_0` ~510 MiB).
    weight_format: dflash.WeightFormat = .q8_0,
    /// Full-attention draft KV ring capacity (`sliding_attention` layers cap at `sliding_window = 4096`).
    max_full_ctx: u32 = dflash.engine.default_max_full_ctx,
    /// Reusable GPU prefill tap staging capacity in tokens (`15 MiB` at `256`).
    prefill_tap_tokens: u32 = default_prefill_tap_tokens,
    /// Hard card-wide VRAM safety ceiling (`22 GiB`, `AGENTS.md`).
    vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes,
    /// Policy thresholds for `ema_hit`-adaptive verify width (`W = 4` cold -> `W = 6..8` warm).
    adaptive_cfg: dflash_hooks.AdaptiveVerifyConfig = .{},
    /// Optional fixed verify width override (`0` = adaptive `W in {4, 6, 8}`, `1..8` = fixed `W`).
    fixed_verify_width: u32 = 0,
};

/// Detailed timing & acceptance telemetry for standalone DFlash-2 greedy benchmarks.
pub const DFlashGenStats = struct {
    /// Total tokens emitted (guaranteed 100% bit-exact with greedy `W = 1`).
    tokens_emitted: u32 = 0,
    /// Number of target `verifyDraftBlock` rounds executed.
    verify_rounds: u32 = 0,
    /// Total draft tokens proposed across all rounds.
    drafts_proposed: u32 = 0,
    /// Total draft tokens accepted across all rounds.
    drafts_accepted: u32 = 0,
    /// Wall-clock nanoseconds spent in DFlash-2 drafting (backbone + target `lm_head` + selector).
    draft_ns: i96 = 0,
    /// Wall-clock nanoseconds spent in target `verifyDraftBlock` + GDP rollback.
    verify_ns: i96 = 0,
    /// Cumulative hot/cold MoE expert slots during target verifies.
    hot_experts: u64 = 0,
    cold_experts: u64 = 0,
    /// Histogram of verify widths used (`width_counts[w]` for `w in 1..8`).
    width_counts: [max_batch + 1]u32 = @splat(0),
    /// Final MoE hot-expert cache hit EMA at end of generation.
    final_ema_hit: f32 = 0.0,
};

/// Inputs shared between `ServeAdapter.generate` and `DFlashDrafter.runServeDecodeLoop`.
pub const ServeDecodeParams = struct {
    max_tokens: u32,
    eos_id: u32,
    is_greedy: bool,
    draft_temperature: f32 = 1.0,
    draft_seed: u64 = 0,
    sampler: ?SampleHook = null,
    cancel_flag: ?*const std.atomic.Value(bool) = null,
    think_close_id: u32 = 35,
    progress: ?ProgressHook = null,
};

/// Result returned by `DFlashDrafter.runServeDecodeLoop` to `ServeAdapter.generate`.
pub const ServeDecodeOutcome = struct {
    completion_tokens: u32,
    drafted: u32 = 0,
    accepted: u32 = 0,
    hot_experts: u64 = 0,
    cold_experts: u64 = 0,
    hit_length: bool = false,
    cancelled: bool = false,
    final_pos: u32,
};

/// Token emission callback mirroring `ServeAdapter.TokenSink` without circular imports.
pub const EmitTokenCallback = struct {
    ctx: *anyopaque,
    /// Emits `tid`; returns `true` to continue or `false` to stop immediately.
    onTokenFn: *const fn (ctx: *anyopaque, tid: u32) anyerror!bool,
};

/// Validates that a parsed `DFlashConfig` matches NemoChonk-Nano-95B-A7B's target contract.
pub fn validateConfigForNemoChonk(cfg: *const dflash.DFlashConfig) Error!void {
    if (cfg.hidden_size != dim or cfg.target_hidden_size != dim) return error.IncompatibleCheckpoint;
    if (cfg.vocab_size != vocab_size) return error.IncompatibleCheckpoint;
    if (cfg.num_target_taps != dflash_hooks.num_taps) return error.IncompatibleCheckpoint;
    if (cfg.selector_top_k == 0 or cfg.selector_top_k > 64) return error.InvalidTopK;
    if (cfg.block_size < 2) return error.IncompatibleCheckpoint;
    for (dflash_hooks.target_layer_ids, 0..) |expected_lid, i| {
        if (cfg.target_layer_ids_buf[i] != expected_lid) return error.IncompatibleCheckpoint;
    }
}

/// Returns the 5 split GPU tap pointers into `eng.taps_dev` (`[5, max_batch, dim]` FP32).
pub fn engineTapPtrs(eng: *const NemoChonkEngine) [dflash_hooks.num_taps]DevicePtr {
    var ptrs: [dflash_hooks.num_taps]DevicePtr = undefined;
    inline for (0..dflash_hooks.num_taps) |i| {
        ptrs[i] = eng.taps_dev + i * dflash_hooks.tap_slot_bytes;
    }
    return ptrs;
}

/// Computes a deterministic uniform sample `u in [0, 1)` from `(seed, pos)` for reproducible
/// stochastic DFlash-2 linear walks.
pub fn deterministicUniform(seed: u64, pos: u64) f32 {
    var z: u64 = seed ^ (pos *% 0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    const mantissa: u32 = @truncate(z >> 40); // 24-bit uniform in [0, 2^24)
    return @as(f32, @floatFromInt(mantissa)) * (1.0 / 16777216.0);
}

/// Converts one slot's realized DFlash-2 selector output (`cand_ids[0..top_k]`,
/// `q_probs[0..top_k]`, chosen `token`) into a stack-resident `DraftDist` ready for
/// exact lossless Leviathan rejection sampling (`SampleHook.verifyDraftTopK/Full`).
pub fn buildDraftDistFromSelector(
    chosen_token: u32,
    cand_ids: []const u32,
    q_probs: []const f32,
) DraftDist {
    const n: usize = @min(cand_ids.len, @min(q_probs.len, 64));
    var dist: DraftDist = .{
        .token = chosen_token,
        .token_prob = 0.0,
        .len = @intCast(n),
    };
    var sum_p: f32 = 0.0;
    for (0..n) |i| {
        dist.ids[i] = cand_ids[i];
        dist.probs[i] = q_probs[i];
        sum_p += q_probs[i];
        if (cand_ids[i] == chosen_token) {
            dist.token_prob += q_probs[i];
        }
    }
    if (sum_p > 0.0 and @abs(sum_p - 1.0) > 1e-4) {
        const inv = 1.0 / sum_p;
        for (0..n) |i| dist.probs[i] *= inv;
        dist.token_prob *= inv;
    }
    if (dist.token_prob <= 0.0 and n == 0) {
        dist.len = 1;
        dist.ids[0] = chosen_token;
        dist.probs[0] = 1.0;
        dist.token_prob = 1.0;
    }
    return dist;
}

/// Selects the target verify width `W in 1..max_batch` from adaptive or fixed policy,
/// clamped by remaining generation budget, context headroom, and DFlash block size.
pub fn resolveDecodeWidth(
    adaptive: *const dflash_hooks.AdaptiveVerifyState,
    fixed_width: u32,
    rem_tokens: u32,
    ctx_rem: u32,
    block_size: u32,
) u32 {
    const cap = @min(@as(u32, max_batch), @min(rem_tokens, @min(ctx_rem, block_size)));
    if (cap == 0) return 0;
    if (fixed_width > 0) {
        return @max(@as(u32, 1), @min(fixed_width, cap));
    }
    return adaptive.selectWidth(@min(rem_tokens, ctx_rem), block_size);
}

fn ensureHostLogitsBuf(gpa: Allocator, slot: *?[]f32) Allocator.Error![]f32 {
    if (slot.*) |hl| return hl;
    const hl = try gpa.alloc(f32, max_batch * vocab_size);
    slot.* = hl;
    return hl;
}

const LmHeadCtx = struct {
    eng: *NemoChonkEngine,
};

fn targetLmHeadTopK(
    ctx_ptr: *anyopaque,
    hidden_dev: DevicePtr,
    _: []const f32,
    n_slots: u32,
    top_k: u32,
    out_ids: []u32,
    out_logits: []f32,
) anyerror!void {
    if (top_k == 0 or top_k > 64) return error.InvalidTopK;
    const lctx: *LmHeadCtx = @ptrCast(@alignCast(ctx_ptr));
    const eng = lctx.eng;
    var tk_ids: [max_batch][64]u32 = undefined;
    var tk_vals: [max_batch][64]f32 = undefined;

    var off: u32 = 0;
    while (off < n_slots) {
        const chunk: u32 = @min(n_slots - off, @as(u32, max_batch));
        const src_ptr = hidden_dev + @as(u64, off) * dim * 4;
        try eng.launchQuantQ8(src_ptr, eng.d_x_q8, eng.d_x_sc, chunk * @as(u32, dim));
        try eng.launchGemvQ8Batch(eng.ckpt.lm_head, eng.d_x_q8, eng.d_x_sc, eng.d_logits, vocab_size, dim, chunk, 0);
        try eng.extractTopKLogits(chunk, &tk_ids, &tk_vals);
        for (0..chunk) |r| {
            const dst = (@as(usize, off) + r) * @as(usize, top_k);
            @memcpy(out_ids[dst..][0..top_k], tk_ids[r][0..top_k]);
            @memcpy(out_logits[dst..][0..top_k], tk_vals[r][0..top_k]);
        }
        off += chunk;
    }
}

/// Stateful NemoChonk DFlash-2 drafter holding `DFlash2Engine`, reusable GPU prefill
/// tap buffer, cached mask embedding, adaptive verify width tracker, and zero-alloc
/// per-round host staging buffers.
pub const DFlashDrafter = struct {
    gpa: Allocator,
    io: std.Io,
    engine: dflash.DFlash2Engine,
    prefill_taps_dev: DevicePtr,
    prefill_tap_tokens: u32,
    prefill_taps_bytes: u64,
    adaptive: dflash_hooks.AdaptiveVerifyState,
    fixed_verify_width: u32,
    mask_embed: [dim]f32 = @splat(0.0),
    mask_embed_ready: bool = false,
    synced_branch: bool = true,

    // Pre-allocated zero-steady-state-alloc host buffers for `draftBlockLinearInto`.
    h_draft_tokens: []u32,
    h_draft_q_probs: []f32,
    h_draft_cand_ids: []u32,
    h_draft_unary_logits: []f32,

    /// Initializes `DFlash2Engine` and allocates the bounded prefill tap buffer.
    /// Call BEFORE `NemoChonkEngine.init` so `ExpertCache` sizes hot slabs cleanly
    /// under `opts.vram_ceiling_bytes` with DFlash-2's VRAM already reserved.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        dflash_path: []const u8,
        opts: InitOptions,
    ) Error!DFlashDrafter {
        var eng = try dflash.DFlash2Engine.init(gpa, io, dflash_path, .{
            .weight_format = opts.weight_format,
            .max_full_ctx = opts.max_full_ctx,
            .vram_ceiling_bytes = opts.vram_ceiling_bytes,
        });
        errdefer eng.deinit();

        try validateConfigForNemoChonk(eng.config());

        const tap_tokens: u32 = @max(@as(u32, 16), opts.prefill_tap_tokens);
        const tap_bytes: u64 = @as(u64, dflash_hooks.num_taps) * @as(u64, tap_tokens) * dim * 4;
        cuda.transfer.checkVramCeiling(opts.vram_ceiling_bytes, tap_bytes) catch |err| switch (err) {
            error.VramLimitExceeded => return error.VramLimitExceeded,
            else => return err,
        };

        const prefill_taps_dev = try cuda.memory.alloc(@intCast(tap_bytes));
        errdefer cuda.memory.free(prefill_taps_dev) catch |err| log.warn("dflash prefill taps free failed: {t}", .{err});

        const max_slots: usize = eng.config().draftSlots();
        const top_k: usize = eng.config().selector_top_k;
        const h_draft_tokens = try gpa.alloc(u32, max_slots);
        errdefer gpa.free(h_draft_tokens);
        const h_draft_q_probs = try gpa.alloc(f32, max_slots * top_k);
        errdefer gpa.free(h_draft_q_probs);
        const h_draft_cand_ids = try gpa.alloc(u32, max_slots * top_k);
        errdefer gpa.free(h_draft_cand_ids);
        const h_draft_unary_logits = try gpa.alloc(f32, max_slots * top_k);
        errdefer gpa.free(h_draft_unary_logits);

        log.info(
            "DFlash-2 drafter ready | fmt={s} layers={d} B={d} top_k={d} vram={d} MiB (prefill_taps={d} MiB)",
            .{
                @tagName(opts.weight_format),
                eng.config().num_hidden_layers,
                eng.config().block_size,
                top_k,
                (eng.total_vram_bytes + tap_bytes) >> 20,
                tap_bytes >> 20,
            },
        );

        return .{
            .gpa = gpa,
            .io = io,
            .engine = eng,
            .prefill_taps_dev = prefill_taps_dev,
            .prefill_tap_tokens = tap_tokens,
            .prefill_taps_bytes = tap_bytes,
            .adaptive = .{ .cfg = opts.adaptive_cfg },
            .fixed_verify_width = opts.fixed_verify_width,
            .h_draft_tokens = h_draft_tokens,
            .h_draft_q_probs = h_draft_q_probs,
            .h_draft_cand_ids = h_draft_cand_ids,
            .h_draft_unary_logits = h_draft_unary_logits,
        };
    }

    /// Releases all GPU and host resources owned by the DFlash-2 drafter.
    pub fn deinit(self: *DFlashDrafter) void {
        self.gpa.free(self.h_draft_unary_logits);
        self.gpa.free(self.h_draft_cand_ids);
        self.gpa.free(self.h_draft_q_probs);
        self.gpa.free(self.h_draft_tokens);
        if (self.prefill_taps_dev != 0) {
            cuda.memory.free(self.prefill_taps_dev) catch |err| log.warn("dflash prefill taps free failed: {t}", .{err});
        }
        self.engine.deinit();
        self.* = undefined;
    }

    /// Returns total GPU VRAM bytes occupied by DFlash-2 weights + scratch + prefill tap buffer.
    pub fn weightsAndScratchVramBytes(self: *const DFlashDrafter) u64 {
        return self.engine.weights.arena_bytes + self.engine.scratch.arena_bytes + self.prefill_taps_bytes;
    }

    /// Returns GPU VRAM bytes occupied by the DFlash-2 BF16 draft KV cache.
    pub fn kvVramBytes(self: *const DFlashDrafter) u64 {
        return self.engine.kv_arena_bytes;
    }

    /// Populates the cached FP32 mask token embedding from `eng.ckpt.tok_embeddings_bf16`.
    pub fn prepareMaskEmbed(self: *DFlashDrafter, eng: *const NemoChonkEngine) void {
        const mask_id = self.engine.config().mask_token_id;
        eng.ckpt.lookupEmbedF32(mask_id, &self.mask_embed);
        self.mask_embed_ready = true;
    }

    /// Resets DFlash-2 KV cache and adaptive hit EMA for a fresh sequence (`pos = 0`).
    pub fn onFreshPrefill(self: *DFlashDrafter) void {
        self.engine.reset();
        self.synced_branch = true;
        self.adaptive.reset();
    }

    /// Validates that DFlash-2 KV matches the live target prefix (`live_len`); resets if drifted.
    pub fn onLivePrefixHit(self: *DFlashDrafter, live_len: u32) void {
        if (self.synced_branch and self.engine.contextLen() == live_len) return;
        self.engine.reset();
        self.synced_branch = false;
    }

    /// Rewinds DFlash-2 KV back to `ckpt_len` in O(1) when the ring buffer has not wrapped.
    pub fn onPromptCkptRestore(self: *DFlashDrafter, ckpt_len: u32) void {
        if (self.synced_branch and ckpt_len <= self.engine.contextLen() and self.engine.contextLen() <= self.engine.minKvCap()) {
            self.engine.rollbackKv(ckpt_len) catch {
                self.engine.reset();
                self.synced_branch = false;
            };
            return;
        }
        self.engine.reset();
        self.synced_branch = false;
    }

    /// Resets DFlash-2 KV when switching to a different branch restored from L2/L3 cache.
    pub fn onBranchSwitch(self: *DFlashDrafter) void {
        self.engine.reset();
        self.synced_branch = false;
    }

    /// Returns a `prefill_mod.DFlashTapSink` that streams prefill block-readout taps
    /// directly into `self.engine.updateContextKvSplit5(...)`.
    pub fn prefillTapSink(self: *DFlashDrafter) prefill_mod.DFlashTapSink {
        return .{
            .ctx = self,
            .taps_dev = self.prefill_taps_dev,
            .max_tokens = self.prefill_tap_tokens,
            .onChunkFn = onPrefillTapChunk,
        };
    }

    fn onPrefillTapChunk(
        ctx_ptr: *anyopaque,
        tap_ptrs: [dflash_hooks.num_taps]DevicePtr,
        n_tok: u32,
        start_pos: u32,
    ) cuda.Error!void {
        const self: *DFlashDrafter = @ptrCast(@alignCast(ctx_ptr));
        const dst_pos: u32 = if (self.synced_branch) start_pos else self.engine.contextLen();
        self.engine.updateContextKvSplit5(tap_ptrs, n_tok, dst_pos) catch |err| {
            log.warn("DFlash-2 prefill KV update failed at pos={d} n={d}: {t}", .{ dst_pos, n_tok, err });
            return cuda.Error.Unknown;
        };
        try self.engine.stream.synchronize();
    }

    fn ingestEngineTapsSync(self: *DFlashDrafter, eng: *const NemoChonkEngine, n_tok: u32, start_pos: u32) Error!void {
        if (n_tok == 0) return;
        const tap_ptrs = engineTapPtrs(eng);
        try self.engine.updateContextKvSplit5(tap_ptrs, n_tok, start_pos);
        try self.engine.stream.synchronize();
    }

    /// Runs the full lossless DFlash-2 serving decode loop (`W in {4, 6, 8}` adaptive,
    /// greedy or Leviathan stochastic, with thinking budget, dynamic masking, entropy,
    /// and exact GDP `H=3` rollback).
    pub fn runServeDecodeLoop(
        self: *DFlashDrafter,
        eng: *NemoChonkEngine,
        first_tok: u32,
        start_pos: u32,
        initial_completion_tokens: u32,
        cached_tokens: *std.ArrayList(u32),
        thinking: *ThinkingBudgetState,
        ent_acc: *EntropyAccumulator,
        params: ServeDecodeParams,
        host_logits: *?[]f32,
        emit_cb: EmitTokenCallback,
        prior_hot: u64,
        prior_cold: u64,
    ) Error!ServeDecodeOutcome {
        if (!self.mask_embed_ready) self.prepareMaskEmbed(eng);
        const top_k: usize = self.engine.config().selector_top_k;
        const block_size: u32 = self.engine.config().block_size;
        const use_stochastic = !params.is_greedy and params.sampler != null;
        const draft_temp: f32 = if (params.draft_temperature > 0.0) params.draft_temperature else 1.0;

        if (!self.adaptive.initialized and (prior_hot + prior_cold) > 0) {
            const h_u32: u32 = @intCast(@min(prior_hot, std.math.maxInt(u32)));
            const c_u32: u32 = @intCast(@min(prior_cold, std.math.maxInt(u32)));
            self.adaptive.update(h_u32, c_u32);
        }

        var outcome: ServeDecodeOutcome = .{
            .completion_tokens = initial_completion_tokens,
            .final_pos = start_pos,
        };
        var cur_pos = start_pos;
        var base_tok = first_tok;
        var hit_eos_or_stop = false;
        var has_pending_taps = false;
        var pending_taps_n: u32 = 0;
        var pending_taps_pos0: u32 = 0;

        var lm_ctx: LmHeadCtx = .{ .eng = eng };
        const lm_cb: dflash.LmHeadCallback = .{ .ctx = &lm_ctx, .topKFn = targetLmHeadTopK };
        const tap_ptrs = engineTapPtrs(eng);

        var anchor_embed: [dim]f32 = undefined;
        var uniforms: [max_batch]f32 = undefined;

        while (outcome.completion_tokens < params.max_tokens and cur_pos + 1 < eng.cfg.max_ctx) {
            if (params.cancel_flag) |flag| {
                if (flag.load(.acquire)) {
                    outcome.cancelled = true;
                    hit_eos_or_stop = true;
                    break;
                }
            }
            eng.cfg.enable_promotion = (eng.num_slabs > 0);

            const rem = params.max_tokens - outcome.completion_tokens;
            const ctx_rem = eng.cfg.max_ctx - (cur_pos + 1);
            const w_raw = resolveDecodeWidth(&self.adaptive, self.fixed_verify_width, rem, ctx_rem, block_size);
            var k_draft: usize = @intCast(w_raw -| 1);

            if (thinking.shouldForceClose()) {
                k_draft = 0;
            } else {
                k_draft = thinking.maxDraftTokens(k_draft);
            }
            if (k_draft > 0) {
                if (params.sampler) |hook| {
                    if (hook.needsHostLogits(thinking.in_thinking)) k_draft = 0;
                }
            }

            var drafts: [max_batch]u32 = @splat(0);
            var draft_dists: [max_batch]DraftDist = undefined;

            if (k_draft > 0) {
                eng.ckpt.lookupEmbedF32(base_tok, &anchor_embed);
                const ctx_taps: ?dflash.ContextTaps = if (has_pending_taps) .{
                    .split5 = .{
                        .tap_ptrs = tap_ptrs,
                        .n_tokens = pending_taps_n,
                        .start_pos = pending_taps_pos0,
                    },
                } else null;

                const mode: dflash.DraftMode = if (!use_stochastic)
                    .{ .linear = .{ .greedy = true } }
                else blk: {
                    for (0..k_draft) |s| {
                        uniforms[s] = deterministicUniform(params.draft_seed, @as(u64, cur_pos) + 1 + s);
                    }
                    break :blk .{ .linear = .{
                        .greedy = false,
                        .temperature = draft_temp,
                        .uniforms = uniforms[0..k_draft],
                    } };
                };

                const n_slots = try self.engine.draftBlockLinearInto(
                    .{
                        .anchor_token_id = base_tok,
                        .anchor_embed = &anchor_embed,
                        .mask_embed = &self.mask_embed,
                        .lm_head = lm_cb,
                        .new_ctx_taps = ctx_taps,
                        .mode = mode,
                        .max_slots = @intCast(k_draft),
                    },
                    self.h_draft_tokens,
                    self.h_draft_q_probs,
                    self.h_draft_cand_ids,
                    self.h_draft_unary_logits,
                );
                has_pending_taps = false;
                k_draft = @min(k_draft, @as(usize, n_slots));

                for (0..k_draft) |s| {
                    drafts[s] = self.h_draft_tokens[s];
                    if (use_stochastic) {
                        draft_dists[s] = buildDraftDistFromSelector(
                            drafts[s],
                            self.h_draft_cand_ids[s * top_k ..][0..top_k],
                            self.h_draft_q_probs[s * top_k ..][0..top_k],
                        );
                    } else {
                        var gd: DraftDist = .{ .token = drafts[s], .token_prob = 1.0, .len = 1 };
                        gd.ids[0] = drafts[s];
                        gd.probs[0] = 1.0;
                        draft_dists[s] = gd;
                    }
                }
            } else if (has_pending_taps) {
                try self.ingestEngineTapsSync(eng, pending_taps_n, pending_taps_pos0);
                has_pending_taps = false;
            }

            var verify_toks: [max_batch]u32 = undefined;
            verify_toks[0] = base_tok;
            for (0..k_draft) |i| verify_toks[1 + i] = drafts[i];
            const w: usize = 1 + k_draft;

            const vres = try eng.verifyDraftBlock(verify_toks[0..w], cur_pos + 1, eng.taps_dev);
            outcome.hot_experts += vres.hot_experts;
            outcome.cold_experts += vres.cold_experts;
            self.adaptive.update(vres.hot_experts, vres.cold_experts);
            outcome.drafted += @intCast(k_draft);

            var preds: [max_batch]u32 = vres.preds;
            var slot_ent: [max_batch]f32 = @splat(std.math.nan(f32));
            var acc: usize = 0;
            var sim_think = thinking.*;
            var copied_host_logits = false;
            var copied_topk = false;
            var tk_ids: [max_batch][64]u32 = undefined;
            var tk_vals: [max_batch][64]f32 = undefined;
            var hl_slice: []f32 = &.{};

            for (0..w) |slot| {
                var accepted_slot = false;
                const slot_pos = @as(usize, cur_pos) + 1 + slot;
                if (sim_think.shouldForceClose()) {
                    preds[slot] = params.think_close_id;
                    accepted_slot = (slot < k_draft and preds[slot] == drafts[slot]);
                } else if (params.sampler) |hook| {
                    const need_mask = hook.needsHostLogits(sim_think.in_thinking);
                    const use_leviathan = use_stochastic and slot < k_draft and !need_mask and hook.verifyDraftTopKFn != null;
                    if (use_leviathan) {
                        var used_topk = false;
                        if (!copied_topk) {
                            try eng.extractTopKLogits(w, &tk_ids, &tk_vals);
                            copied_topk = true;
                        }
                        if (hook.verifyDraftTopK(&draft_dists[slot], &tk_ids[slot], &tk_vals[slot], slot_pos, sim_think.in_thinking)) |vo| {
                            preds[slot] = vo.token;
                            slot_ent[slot] = vo.entropy;
                            accepted_slot = vo.accepted;
                            used_topk = true;
                        }
                        if (!used_topk) {
                            if (!copied_host_logits) {
                                hl_slice = try ensureHostLogitsBuf(self.gpa, host_logits);
                                try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(hl_slice[0 .. w * vocab_size]), eng.d_logits, eng.stream);
                                try eng.stream.synchronize();
                                copied_host_logits = true;
                            }
                            if (hook.verifyDraftFull(&draft_dists[slot], hl_slice[slot * vocab_size .. (slot + 1) * vocab_size], slot_pos, sim_think.in_thinking)) |vo| {
                                preds[slot] = vo.token;
                                slot_ent[slot] = vo.entropy;
                                accepted_slot = vo.accepted;
                            }
                        }
                    } else {
                        const need_host = use_stochastic or need_mask or hook.blocksTop1(preds[slot], sim_think.in_thinking);
                        if (need_host) {
                            var used_topk = false;
                            if (hook.sampleTopKFn != null and !need_mask) {
                                if (!copied_topk) {
                                    try eng.extractTopKLogits(w, &tk_ids, &tk_vals);
                                    copied_topk = true;
                                }
                                if (hook.sampleTopK(&tk_ids[slot], &tk_vals[slot], slot_pos, sim_think.in_thinking)) |out| {
                                    preds[slot] = out.token;
                                    slot_ent[slot] = out.entropy;
                                    used_topk = true;
                                }
                            }
                            if (!used_topk) {
                                if (!copied_host_logits) {
                                    hl_slice = try ensureHostLogitsBuf(self.gpa, host_logits);
                                    try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(hl_slice[0 .. w * vocab_size]), eng.d_logits, eng.stream);
                                    try eng.stream.synchronize();
                                    copied_host_logits = true;
                                }
                                const out = hook.sample(hl_slice[slot * vocab_size .. (slot + 1) * vocab_size], slot_pos, sim_think.in_thinking);
                                preds[slot] = out.token;
                                slot_ent[slot] = out.entropy;
                            }
                        }
                        accepted_slot = (slot < k_draft and preds[slot] == drafts[slot]);
                    }
                } else {
                    accepted_slot = (slot < k_draft and preds[slot] == drafts[slot]);
                }

                if (accepted_slot) {
                    const prev_in_think = sim_think.in_thinking;
                    const triggers_mask = if (params.sampler) |hook| hook.triggersBoundary(drafts[slot], prev_in_think) else false;
                    sim_think.onToken(drafts[slot]);
                    const next_needs_boundary = triggers_mask or
                        sim_think.shouldForceClose() or
                        (if (params.sampler) |hook| hook.needsHostLogits(sim_think.in_thinking) else false);
                    if (next_needs_boundary) break;
                    acc = slot + 1;
                } else {
                    break;
                }
            }
            outcome.accepted += @intCast(acc);

            // Emit accepted drafts sequentially, tracking exact `keep_acc` for rollback.
            var keep_acc: usize = acc;
            var stopped_during_drafts = false;
            for (0..acc) |i| {
                ent_acc.record(slot_ent[i]);
                if (drafts[i] == params.eos_id) {
                    keep_acc = i;
                    stopped_during_drafts = true;
                    hit_eos_or_stop = true;
                    break;
                }
                outcome.completion_tokens += 1;
                {
                    const was_in_thinking = thinking.in_thinking;
                    thinking.onToken(drafts[i]);
                    if (params.sampler) |hook| hook.onCommitted(drafts[i], was_in_thinking);
                }
                const keep_going = emit_cb.onTokenFn(emit_cb.ctx, drafts[i]) catch return error.CallbackFailed;
                if (!keep_going or outcome.completion_tokens >= params.max_tokens) {
                    keep_acc = i;
                    stopped_during_drafts = true;
                    hit_eos_or_stop = !keep_going;
                    break;
                }
            }

            if (dflash_hooks.needsGdpRollback(keep_acc, w)) {
                try mtp_mod.rollbackGdp(eng, dflash_hooks.gdpRollbackKeepIdx(keep_acc, w));
            }
            try cached_tokens.appendSlice(self.gpa, verify_toks[0 .. keep_acc + 1]);

            pending_taps_n = @intCast(keep_acc + 1);
            pending_taps_pos0 = if (self.synced_branch) cur_pos + 1 else self.engine.contextLen();
            has_pending_taps = true;

            if (stopped_during_drafts) {
                try self.ingestEngineTapsSync(eng, pending_taps_n, pending_taps_pos0);
                has_pending_taps = false;
                cur_pos += @intCast(keep_acc + 1);
                break;
            }

            // Emit bonus target token `preds[acc]`.
            const bonus = preds[acc];
            ent_acc.record(slot_ent[acc]);
            var stop_after_bonus = false;
            if (bonus == params.eos_id) {
                stop_after_bonus = true;
                hit_eos_or_stop = true;
            } else {
                outcome.completion_tokens += 1;
                {
                    const was_in_thinking = thinking.in_thinking;
                    thinking.onToken(bonus);
                    if (params.sampler) |hook| hook.onCommitted(bonus, was_in_thinking);
                }
                const keep_going = emit_cb.onTokenFn(emit_cb.ctx, bonus) catch return error.CallbackFailed;
                if (!keep_going) {
                    stop_after_bonus = true;
                    hit_eos_or_stop = true;
                } else if (outcome.completion_tokens >= params.max_tokens or cur_pos + 1 + @as(u32, @intCast(acc)) + 1 >= eng.cfg.max_ctx) {
                    stop_after_bonus = true;
                }
            }

            if (stop_after_bonus) {
                try self.ingestEngineTapsSync(eng, pending_taps_n, pending_taps_pos0);
                has_pending_taps = false;
                cur_pos += @intCast(acc + 1);
                break;
            }

            if (params.progress) |p| p.onDecodeTokenFn(p.ctx, outcome.completion_tokens);
            cur_pos += @intCast(acc + 1);
            base_tok = bonus;
        }

        if (has_pending_taps) {
            try self.ingestEngineTapsSync(eng, pending_taps_n, pending_taps_pos0);
        }
        outcome.final_pos = cur_pos;
        outcome.hit_length = !hit_eos_or_stop and (outcome.completion_tokens >= params.max_tokens or cur_pos + 1 >= eng.cfg.max_ctx);
        return outcome;
    }

    /// Standalone lossless greedy DFlash-2 decode loop starting from `first_tok`
    /// (already emitted at `out_tokens[0]`, after prefilling `0 .. start_pos` into both
    /// `eng` and `self`). Captures detailed draft/verify timings for benchmarks & parity tests.
    pub fn generateGreedyLoop(
        self: *DFlashDrafter,
        eng: *NemoChonkEngine,
        first_tok: u32,
        start_pos: u32,
        max_tokens: u32,
        eos_id: u32,
        out_tokens: []u32,
    ) Error!DFlashGenStats {
        if (!self.mask_embed_ready) self.prepareMaskEmbed(eng);
        var stats: DFlashGenStats = .{};
        if (max_tokens == 0 or out_tokens.len == 0) return stats;

        out_tokens[0] = first_tok;
        stats.tokens_emitted = 1;
        if (first_tok == eos_id or max_tokens == 1) {
            stats.final_ema_hit = self.adaptive.ema_hit;
            return stats;
        }

        const block_size = self.engine.config().block_size;
        var cur_pos = start_pos;
        var base_tok = first_tok;
        var has_pending_taps = false;
        var pending_taps_n: u32 = 0;
        var pending_taps_pos0: u32 = 0;

        var lm_ctx: LmHeadCtx = .{ .eng = eng };
        const lm_cb: dflash.LmHeadCallback = .{ .ctx = &lm_ctx, .topKFn = targetLmHeadTopK };
        const tap_ptrs = engineTapPtrs(eng);
        var anchor_embed: [dim]f32 = undefined;

        while (stats.tokens_emitted < max_tokens and stats.tokens_emitted < out_tokens.len and cur_pos + 1 < eng.cfg.max_ctx) {
            const rem = @min(max_tokens - stats.tokens_emitted, @as(u32, @intCast(out_tokens.len - stats.tokens_emitted)));
            const ctx_rem = eng.cfg.max_ctx - (cur_pos + 1);
            const w_u32 = resolveDecodeWidth(&self.adaptive, self.fixed_verify_width, rem, ctx_rem, block_size);
            if (w_u32 == 0) break;
            var k_draft: usize = @intCast(w_u32 - 1);

            var verify_toks: [max_batch]u32 = undefined;
            verify_toks[0] = base_tok;

            const t_d0 = std.Io.Clock.awake.now(self.io).nanoseconds;
            if (k_draft > 0) {
                eng.ckpt.lookupEmbedF32(base_tok, &anchor_embed);
                const ctx_taps: ?dflash.ContextTaps = if (has_pending_taps) .{
                    .split5 = .{
                        .tap_ptrs = tap_ptrs,
                        .n_tokens = pending_taps_n,
                        .start_pos = pending_taps_pos0,
                    },
                } else null;
                const n_slots = try self.engine.draftBlockLinearInto(
                    .{
                        .anchor_token_id = base_tok,
                        .anchor_embed = &anchor_embed,
                        .mask_embed = &self.mask_embed,
                        .lm_head = lm_cb,
                        .new_ctx_taps = ctx_taps,
                        .mode = .{ .linear = .{ .greedy = true } },
                        .max_slots = @intCast(k_draft),
                    },
                    self.h_draft_tokens,
                    self.h_draft_q_probs,
                    self.h_draft_cand_ids,
                    self.h_draft_unary_logits,
                );
                has_pending_taps = false;
                k_draft = @min(k_draft, @as(usize, n_slots));
                for (0..k_draft) |s| verify_toks[1 + s] = self.h_draft_tokens[s];
            } else if (has_pending_taps) {
                try self.ingestEngineTapsSync(eng, pending_taps_n, pending_taps_pos0);
                has_pending_taps = false;
            }
            const t_d1 = std.Io.Clock.awake.now(self.io).nanoseconds;
            if (t_d1 > t_d0) stats.draft_ns += t_d1 - t_d0;

            const w: usize = 1 + k_draft;
            const t_v0 = std.Io.Clock.awake.now(self.io).nanoseconds;
            const vres = try eng.verifyDraftBlock(verify_toks[0..w], cur_pos + 1, eng.taps_dev);

            stats.verify_rounds += 1;
            stats.width_counts[w] += 1;
            stats.drafts_proposed += @intCast(k_draft);
            stats.hot_experts += vres.hot_experts;
            stats.cold_experts += vres.cold_experts;
            self.adaptive.update(vres.hot_experts, vres.cold_experts);

            var acc: usize = 0;
            while (acc < k_draft and vres.preds[acc] == verify_toks[1 + acc]) : (acc += 1) {}
            stats.drafts_accepted += @intCast(acc);

            var keep_acc: usize = acc;
            var hit_stop = false;
            for (0..acc) |i| {
                const tok = verify_toks[1 + i];
                if (stats.tokens_emitted >= max_tokens or stats.tokens_emitted >= out_tokens.len) {
                    keep_acc = i;
                    hit_stop = true;
                    break;
                }
                out_tokens[stats.tokens_emitted] = tok;
                stats.tokens_emitted += 1;
                if (tok == eos_id) {
                    keep_acc = i;
                    hit_stop = true;
                    break;
                }
            }

            if (dflash_hooks.needsGdpRollback(keep_acc, w)) {
                try mtp_mod.rollbackGdp(eng, dflash_hooks.gdpRollbackKeepIdx(keep_acc, w));
            }
            const t_v1 = std.Io.Clock.awake.now(self.io).nanoseconds;
            if (t_v1 > t_v0) stats.verify_ns += t_v1 - t_v0;

            pending_taps_n = @intCast(keep_acc + 1);
            pending_taps_pos0 = cur_pos + 1;
            has_pending_taps = true;
            if (hit_stop) break;

            const bonus = vres.preds[acc];
            if (stats.tokens_emitted >= max_tokens or stats.tokens_emitted >= out_tokens.len) break;
            out_tokens[stats.tokens_emitted] = bonus;
            stats.tokens_emitted += 1;
            if (bonus == eos_id) break;

            cur_pos += @intCast(acc + 1);
            base_tok = bonus;
        }

        if (has_pending_taps) {
            try self.ingestEngineTapsSync(eng, pending_taps_n, pending_taps_pos0);
        }
        stats.final_ema_hit = self.adaptive.ema_hit;
        return stats;
    }
};

// ============================================================================
// Unit Tests (CPU-only)
// ============================================================================

test "validateConfigForNemoChonk accepts exact NemoChonk DFlash-2 contract and rejects mismatches" {
    var cfg: dflash.DFlashConfig = .{
        .hidden_size = dim,
        .target_hidden_size = dim,
        .vocab_size = vocab_size,
        .block_size = 16,
        .selector_top_k = 32,
        .num_target_taps = 5,
    };
    for (dflash_hooks.target_layer_ids, 0..) |lid, i| {
        cfg.target_layer_ids_buf[i] = lid;
    }
    try validateConfigForNemoChonk(&cfg);

    // Wrong tap layer ID must fail
    var bad_tap = cfg;
    bad_tap.target_layer_ids_buf[2] = 20;
    try std.testing.expectError(error.IncompatibleCheckpoint, validateConfigForNemoChonk(&bad_tap));

    // Wrong hidden size must fail
    var bad_dim = cfg;
    bad_dim.hidden_size = 2048;
    try std.testing.expectError(error.IncompatibleCheckpoint, validateConfigForNemoChonk(&bad_dim));

    // top_k > 64 exceeds GPU Radix Top-64 shortlist
    var bad_k = cfg;
    bad_k.selector_top_k = 65;
    try std.testing.expectError(error.InvalidTopK, validateConfigForNemoChonk(&bad_k));
}

test "buildDraftDistFromSelector preserves exact top-32 q_probs and normalizes cleanly" {
    var ids: [32]u32 = undefined;
    var probs: [32]f32 = undefined;
    var sum: f32 = 0.0;
    for (0..32) |i| {
        ids[i] = @intCast(100 + i);
        probs[i] = 1.0 / @as(f32, @floatFromInt(i + 2));
        sum += probs[i];
    }
    for (&probs) |*p| p.* /= sum;

    const dist = buildDraftDistFromSelector(ids[3], &ids, &probs);
    try std.testing.expectEqual(@as(u8, 32), dist.len);
    try std.testing.expectEqual(ids[3], dist.token);
    try std.testing.expectApproxEqAbs(probs[3], dist.token_prob, 1e-6);

    var check_sum: f32 = 0.0;
    for (0..dist.len) |i| check_sum += dist.probs[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), check_sum, 1e-5);
}

test "deterministicUniform stays strictly in [0, 1) and varies across positions" {
    const r0 = deterministicUniform(42, 0);
    const r1 = deterministicUniform(42, 1);
    const r0_again = deterministicUniform(42, 0);
    try std.testing.expectEqual(r0, r0_again);
    try std.testing.expect(r0 != r1);
    for (0..64) |p| {
        const u = deterministicUniform(12345, p);
        try std.testing.expect(u >= 0.0 and u < 1.0);
    }
}

test "resolveDecodeWidth obeys adaptive EMA, fixed override, and remaining context/token caps" {
    var st = dflash_hooks.AdaptiveVerifyState{};
    // Cold -> W=4
    try std.testing.expectEqual(@as(u32, 4), resolveDecodeWidth(&st, 0, 100, 1000, 16));
    // Fixed override -> W=8
    try std.testing.expectEqual(@as(u32, 8), resolveDecodeWidth(&st, 8, 100, 1000, 16));
    // Clamped by remaining tokens (rem = 3 -> W=3)
    try std.testing.expectEqual(@as(u32, 3), resolveDecodeWidth(&st, 8, 3, 1000, 16));
    // Clamped by context remaining (ctx_rem = 2 -> W=2)
    try std.testing.expectEqual(@as(u32, 2), resolveDecodeWidth(&st, 8, 100, 2, 16));
    // Warm EMA -> W=8 automatically
    for (0..8) |_| st.update(95, 5);
    try std.testing.expectEqual(@as(u32, 8), resolveDecodeWidth(&st, 0, 100, 1000, 16));
}
