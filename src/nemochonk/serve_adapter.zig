//! Serving adapter wrapping `NemoChonkEngine` for `neutrino-serve` (`#121`, `#129`, `#130`, `#131`).
//!
//! Provides:
//! - Multi-branch host-RAM prefix cache & zero-cost CoW `/v1/sessions` fork/merge (`#129`, `0 MiB` extra GPU VRAM)
//! - Streaming lossless `MTP-1..3` speculative decode (0-copy GPU argmax when greedy,
//!   exact position-keyed rejection sampling when `temperature > 0`)
//! - `thinking_budget_tokens` soft `[/THINK]` enforcement, optional top-k logit entropy,
//!   and mask-aware boundary rollback for zero-invalidation `allowed_tools`/`tool_mode` (`#130`)
//! - Native 1-pass Pixtral `VQAScore` image-prefix checkpoint + 8-byte logit probe (`#131`)
//! - Live VRAM breakdown (`dense_mib`, `kv_dsa_mib`, `hot_slabs_mib`, `cold_mmap_mib`, `hot_hit_pct`)
//! - Dynamic hot-expert slab shrink/grow for `VramArbiter` compatibility (`<= 22 GiB` peak)

const std = @import("std");
const log = std.log.scoped(.nemochonk_serve);
const cuda = @import("cuda");
const l3_cache = @import("l3_cache");
const dflash = @import("dflash");
const engine_mod = @import("engine.zig");
const mtp_mod = @import("mtp.zig");
const prefill_mod = @import("prefill.zig");
const dsa_mod = @import("dsa_indexer.zig");
const expert_cache_mod = @import("expert_cache.zig");
const session_store_mod = @import("session_store.zig");
const disk_cache_mod = @import("disk_cache.zig");
const later_mod = @import("later.zig");
const serve_hooks = @import("serve_hooks.zig");
const dflash_decode = @import("dflash_decode.zig");
/// Prefix-cache, prompt checkpoint, namespace eviction (`#199`), and shared-prefix snapshot helpers (`#196`).
pub const serve_prefix = @import("serve_prefix.zig");

/// Minimum shared rules/tools prefix length in tokens before auto-snapshotting (`#196`).
pub const min_shared_prefix_tokens = serve_prefix.min_shared_prefix_tokens;
/// Tekken v15 control token IDs for locating the fixed rules/tools prefix boundary (`#196`).
pub const TekkenPrefixIds = serve_prefix.TekkenPrefixIds;
/// Scans a Tekken v15 prompt for its leading fixed rules/tools prefix length (`#196`).
pub const findTekkenSharedPrefixLen = serve_prefix.findTekkenSharedPrefixLen;

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const SessionStore = session_store_mod.SessionStore;
const SessionEntry = session_store_mod.SessionEntry;
const GdpBlob = session_store_mod.GdpBlob;
const KvBlob = session_store_mod.KvBlob;

const dim = engine_mod.dim;
const vocab_size = engine_mod.vocab_size;
const max_batch = engine_mod.max_batch;
const num_experts = engine_mod.num_experts;
const num_moe_blocks = engine_mod.num_moe_blocks;
const num_total_moe_slots = engine_mod.num_total_moe_slots;
const gdp_conv_bytes = session_store_mod.gdp_conv_bytes;
const gdp_ssm_bytes = session_store_mod.gdp_ssm_bytes;

/// Errors returned by `ServeAdapter`.
pub const Error = error{
    EmptyPrompt,
    ContextExceeded,
    ImageCountMismatch,
    CallbackFailed,
    SessionNotFound,
    EmptyMerge,
} || engine_mod.Error || dflash_decode.Error;

/// Live VRAM and host-mmap breakdown for NemoChonk-Nano-95B-A7B.
pub const VramBreakdown = serve_hooks.VramBreakdown;
/// Result of one host-side sampling call (`#130`).
pub const SampleOutcome = serve_hooks.SampleOutcome;
/// Stack-resident stochastic draft proposal distribution `q(x)` for lossless Leviathan verification.
pub const DraftDist = serve_hooks.DraftDist;
/// Result of verifying one speculative draft proposal against target logits.
pub const VerifyOutcome = serve_hooks.VerifyOutcome;
/// Pluggable host-side token sampler & dynamic logit mask hook (`#130`).
pub const SampleHook = serve_hooks.SampleHook;
/// Live request phase progress callbacks forwarded into `MetricsStore` (`#134`).
pub const ProgressHook = serve_hooks.ProgressHook;

const shared_hooks = dflash.serve_hooks;
/// Flow-control signal returned by `TokenSink.onTokenFn` (`dflash.serve_hooks`, `#162`).
pub const TokenAction = shared_hooks.TokenAction;
/// Callback invoked immediately for every accepted/generated token ID (`dflash.serve_hooks`, `#162`).
pub const TokenSink = shared_hooks.TokenSink;

/// Mid-generation thinking budget tracker for Tekken v15 `[THINK]` / `[/THINK]` (`#130`).
pub const ThinkingBudgetState = later_mod.ThinkingBudgetState;
/// Running top-k Shannon entropy accumulator over emitted tokens (`#130`).
pub const EntropyAccumulator = later_mod.EntropyAccumulator;

/// Parameters for one `ServeAdapter.generate` call.
pub const GenerateRequest = struct {
    max_tokens: u32 = 4096,
    eos_id: u32 = 2,
    is_greedy: bool = true,
    sampler: ?SampleHook = null,
    /// Optional projected Pixtral visual embeddings `[N_img][3072]` F32 (`#128`).
    vision_embeds: ?[]const [dim]f32 = null,
    /// Per-image `[IMG]` token counts matching `vision_embeds` for prefix-local vision hashing (`#193`).
    vision_image_counts: []const usize = &.{},
    /// Placeholder token ID replaced by `vision_embeds` (`10` = `[IMG]` in Tekken v15).
    image_token_id: u32 = 10,
    /// Optional Tekken `[IMG_BREAK]` (`12`) and `[IMG_END]` (`13`) control IDs (`#193`).
    image_break_token_id: ?u32 = 12,
    image_end_token_id: ?u32 = 13,
    /// Optional cooperative cancellation flag polled between prefill chunks & decode steps (`POST /v1/cancel`).
    cancel_flag: ?*const std.atomic.Value(bool) = null,
    /// Optional mid-generation thinking token cap (`#130`; forces `think_close_id` cleanly).
    thinking_budget_tokens: ?u32 = null,
    /// Tekken v15 `[THINK]` opening control token ID (`34`).
    think_open_id: u32 = 34,
    /// Tekken v15 `[/THINK]` closing control token ID (`35`).
    think_close_id: u32 = 35,
    /// Tekken v15 `[TOOL_CALLS]` control token ID (`9`, also ends thinking if emitted before `[/THINK]`, `#211`).
    tool_calls_id: ?u32 = 9,
    /// When `true`, forces step-0 host logit entropy read even for greedy requests (`#130`).
    include_entropy: bool = false,
    /// Optional prefix cache namespace hash for `/v1/cache/*` (`#129`).
    cache_namespace_hash: u64 = 0,
    /// When `true`, skips persisting this request's branch into `SessionStore`.
    cache_ephemeral: bool = false,
    /// When `true`, pins this request's archived branch against auto-LRU eviction.
    cache_pinned: bool = false,
    /// Hard opt-out of L3 NVMe reads/writes while preserving VRAM/L2 RAM prefix reuse (`#160`).
    no_disk_cache: bool = false,
    /// Optional L3 `KeyRing` key ID (`#160`).
    kv_key_id: ?[]const u8 = null,
    /// Leading fixed rules/tools prefix length in tokens for automatic shared-prefix snapshotting (`#196`).
    shared_prefix_len: u32 = 0,
    /// Optional lock-free live progress hook for `/v1/metrics` (`#134`).
    progress: ?ProgressHook = null,
    /// Opt-in training-free LaTER continuous latent reasoning config (`#133`).
    latent: later_mod.Config = .{},
    /// Optional 3-way logit probe captured at step 0 (`POST /v1/judge`, `#141`).
    probe_logit_ids3: ?[3]u32 = null,
    /// Draft sampling temperature forwarded to DFlash-2 in stochastic mode.
    draft_temperature: f32 = 1.0,
    /// Deterministic RNG seed forwarded to DFlash-2 in stochastic mode.
    draft_seed: u64 = 0,
};

/// Telemetry returned by `ServeAdapter.generate`.
pub const GenerateResult = struct {
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    ttft_ms: f64 = 0.0,
    prompt_per_second: f64 = 0.0,
    decode_ms: f64 = 0.0,
    tok_per_sec: f64 = 0.0,
    mtp_drafted: u32 = 0,
    mtp_accepted: u32 = 0,
    hit_length: bool = false,
    first_step_entropy: ?f32 = null,
    mean_entropy: ?f32 = null,
    max_entropy: ?f32 = null,
    latent_steps_used: u32 = 0,
    probe_logits3: ?[3]f32 = null,
};

/// Result of merging explicit sessions via `ServeAdapter.mergeSessions` (`#129`).
pub const MergeSessionResult = struct {
    id: u64,
    base_session_id: u64,
    token_count: usize,
    reused_tokens: usize,
    replayed_tokens: usize,
};

/// Stateful serving adapter over `NemoChonkEngine` with multi-branch prefix KV reuse,
/// CoW `/v1/sessions` fork/merge, streaming MTP-1..3, soft thinking budget + tool masking,
/// 1-pass `VQAScore`, and dynamic `VramArbiter` hot-slab shrink/grow.
pub const ServeAdapter = struct {
    gpa: Allocator,
    io: std.Io,
    eng: NemoChonkEngine,
    dflash: ?*dflash_decode.DFlashDrafter = null,
    mtp_depth: u32,
    prefill_chunk: u32,
    max_hot_slabs: u32,
    store: SessionStore,
    disk_cache: ?*disk_cache_mod.DiskCache = null,
    cached_tokens: std.ArrayList(u32) = .empty,
    last_target_h: [dim]f32 = @splat(0.0),
    has_last_target_h: bool = false,
    /// Host-RAM GDP checkpoint (`30.2 MiB`, `0 MiB` VRAM) saved right after prefilling
    /// each prompt so multi-turn follow-ups always hit the exact prompt prefix even when
    /// clients strip `reasoning_content` or re-tokenize assistant output.
    prompt_ckpt_tokens: std.ArrayList(u32) = .empty,
    prompt_ckpt_conv: ?[]u8 = null,
    prompt_ckpt_ssm: ?[]u8 = null,
    prompt_ckpt_target_h: [dim]f32 = @splat(0.0),
    prompt_ckpt_has_target_h: bool = false,
    has_prompt_ckpt: bool = false,
    /// Content hashes of visual embeddings baked into `cached_tokens` / `prompt_ckpt_tokens`
    /// so distinct images with identical `[IMG]` token counts never falsely collide in prefix cache.
    cached_vision_hash: u64 = 0,
    ckpt_vision_hash: u64 = 0,
    /// Namespace/pin metadata for `prompt_ckpt` so explicit namespace deletion reclaims it (`#199`).
    ckpt_namespace_hash: u64 = 0,
    ckpt_pinned: bool = false,
    /// Cache metadata for the currently live GPU branch (used when archiving to `SessionStore`).
    live_namespace_hash: u64 = 0,
    live_ephemeral: bool = false,
    live_pinned: bool = false,
    live_no_disk_cache: bool = false,
    live_kv_key_id_len: u8 = 0,
    live_kv_key_id_buf: [l3_cache.crypto.max_key_id_len]u8 = @splat(0),
    /// Lazily allocated `[max_batch * vocab_size]f32` staging buffer for sampling/masking.
    host_logits: ?[]f32 = null,
    /// Cumulative MTP-verify + single-step hot/cold counters (includes `stepBatch`!).
    cum_hot: u64 = 0,
    cum_cold: u64 = 0,

    /// Loads `NemoChonkEngine` (and optional external `DFlashDrafter` when `cfg.dflash_path != null`,
    /// saving net VRAM by disabling native MTP-3) and prepares serving state.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        model_dir: []const u8,
        cfg: engine_mod.Config,
        mtp_depth: u32,
        prefill_chunk: u32,
    ) Error!ServeAdapter {
        var eff_cfg = cfg;
        var df_ptr: ?*dflash_decode.DFlashDrafter = null;
        if (cfg.dflash_path) |df_path| {
            const df = try gpa.create(dflash_decode.DFlashDrafter);
            errdefer gpa.destroy(df);
            df.* = try dflash_decode.DFlashDrafter.init(gpa, io, df_path, .{
                .weight_format = cfg.dflash_weight_format,
                .vram_ceiling_bytes = cfg.vram_ceiling_bytes,
            });
            df_ptr = df;
            eff_cfg.disable_native_mtp = true;
            eff_cfg.tap_capture_enabled = true;
        }
        errdefer if (df_ptr) |df| {
            df.deinit();
            gpa.destroy(df);
        };

        var eng = try NemoChonkEngine.init(gpa, io, model_dir, eff_cfg);
        errdefer eng.deinit();
        if (df_ptr) |df| df.prepareMaskEmbed(&eng);

        const eff_chunk: u32 = if (prefill_chunk == 0)
            8192
        else
            @min(prefill_chunk, prefill_mod.max_supported_chunk);

        return .{
            .gpa = gpa,
            .io = io,
            .eng = eng,
            .dflash = df_ptr,
            .mtp_depth = if (eff_cfg.disable_native_mtp) 0 else @min(mtp_depth, 3),
            .prefill_chunk = eff_chunk,
            .max_hot_slabs = eng.num_slabs,
            .store = SessionStore.init(gpa, session_store_mod.default_max_auto_branches, session_store_mod.default_max_host_bytes),
        };
    }

    /// Returns the active live branch's optional `kv_key_id` slice (`#160`).
    pub fn liveKvKeyId(self: *const ServeAdapter) ?[]const u8 {
        if (self.live_kv_key_id_len == 0) return null;
        return self.live_kv_key_id_buf[0..self.live_kv_key_id_len];
    }

    fn setLiveKvKeyId(self: *ServeAdapter, kid: ?[]const u8) void {
        if (kid) |k| {
            if (k.len > 0 and k.len <= self.live_kv_key_id_buf.len) {
                @memcpy(self.live_kv_key_id_buf[0..k.len], k);
                self.live_kv_key_id_len = @intCast(k.len);
                return;
            }
        }
        self.live_kv_key_id_len = 0;
    }

    /// Opens and attaches the L3 NVMe KV/GDP checkpoint store (`--kv-disk-dir`, `#132`).
    pub fn attachDiskCache(self: *ServeAdapter, dir_path: []const u8, max_bytes: u64) disk_cache_mod.Error!void {
        return self.attachDiskCacheWithKeyRing(dir_path, max_bytes, null);
    }

    /// Opens and attaches the L3 NVMe KV/GDP checkpoint store bound to a daemon `KeyRing` (`#160`).
    pub fn attachDiskCacheWithKeyRing(
        self: *ServeAdapter,
        dir_path: []const u8,
        max_bytes: u64,
        key_ring: ?*l3_cache.KeyRing,
    ) disk_cache_mod.Error!void {
        if (self.disk_cache) |dc| dc.deinit();
        self.disk_cache = try disk_cache_mod.DiskCache.open(self.gpa, self.io, dir_path, .{
            .max_bytes = max_bytes,
            .kv_mode = self.eng.kv_mode,
            .max_ctx = self.eng.cfg.max_ctx,
            .has_mtp = self.mtp_depth > 0,
            .key_ring = key_ring,
        });
    }

    /// Releases all GPU buffers, host snapshots, staging buffers, and mmap'd shards.
    pub fn deinit(self: *ServeAdapter) void {
        if (self.disk_cache) |dc| dc.deinit();
        self.store.deinit();
        if (self.host_logits) |hl| {
            self.gpa.free(hl);
            self.host_logits = null;
        }
        if (self.prompt_ckpt_conv) |b| {
            self.gpa.free(b);
            self.prompt_ckpt_conv = null;
        }
        if (self.prompt_ckpt_ssm) |b| {
            self.gpa.free(b);
            self.prompt_ckpt_ssm = null;
        }
        self.prompt_ckpt_tokens.deinit(self.gpa);
        self.cached_tokens.deinit(self.gpa);
        self.eng.deinit();
        if (self.dflash) |df| {
            df.deinit();
            self.gpa.destroy(df);
        }
        self.* = undefined;
    }

    /// Returns the number of tokens currently resident in the live KV/GDP prefix cache.
    pub fn cachedTokenCount(self: *const ServeAdapter) usize {
        return self.cached_tokens.items.len;
    }

    /// Returns current hot-expert slab VRAM footprint in MiB.
    pub fn currentHotSlabsMib(self: *const ServeAdapter) u64 {
        return (@as(u64, self.eng.num_slabs) * self.eng.ckpt.expertSlabBytes()) >> 20;
    }

    /// Returns maximum hot-expert slab VRAM footprint configured at startup in MiB.
    pub fn maxHotSlabsMib(self: *const ServeAdapter) u64 {
        return (@as(u64, self.max_hot_slabs) * self.eng.ckpt.expertSlabBytes()) >> 20;
    }

    /// Returns cumulative hot-expert cache hit ratio in `[0.0, 1.0]`.
    pub fn hotHitRate(self: *const ServeAdapter) f64 {
        const hot = self.cum_hot + self.eng.total_hot;
        const cold = self.cum_cold + self.eng.total_cold;
        const tot = hot + cold;
        if (tot == 0) return if (self.eng.num_slabs > 0) 1.0 else 0.0;
        return @as(f64, @floatFromInt(hot)) / @as(f64, @floatFromInt(tot));
    }

    /// Returns the exact live VRAM + cold-mmap breakdown for telemetry endpoints.
    pub fn vramBreakdown(self: *const ServeAdapter) VramBreakdown {
        const df_w: u64 = if (self.dflash) |df| df.weightsAndScratchVramBytes() else 0;
        const df_kv: u64 = if (self.dflash) |df| df.kvVramBytes() else 0;
        const dense_bytes: u64 = @as(u64, @intCast(self.eng.ckpt.gpu_q8_bytes + self.eng.ckpt.gpu_f32_bytes)) + df_w;
        const kv_layers: usize = if (self.eng.cfg.disable_native_mtp) engine_mod.num_mqa_blocks else dsa_mod.num_indexers;
        const kv_bytes: u64 = @as(u64, @intCast(kv_layers * 2 * @as(usize, self.eng.kv_cap) * dsa_mod.kvRowBytes(self.eng.kv_mode))) + df_kv;
        const dsa_bytes: u64 = @intCast(dsa_mod.totalStateBytes(self.eng.kv_cap));
        const gdp_bytes: u64 = @intCast((gdp_conv_bytes + gdp_ssm_bytes) * (1 + max_batch));
        const slab_b: u64 = self.eng.ckpt.expertSlabBytes();
        const hot_bytes: u64 = @as(u64, self.eng.cache.policy.total_slabs) * slab_b;
        const total_expert_bytes: u64 = @as(u64, num_total_moe_slots) * @as(u64, num_experts) * slab_b;
        const embed_bytes: u64 = @intCast(self.eng.ckpt.tok_embeddings_bf16.len);
        const cold_bytes: u64 = (total_expert_bytes -| hot_bytes) + embed_bytes;

        return .{
            .dense_mib = dense_bytes >> 20,
            .kv_dsa_mib = (kv_bytes + dsa_bytes + gdp_bytes) >> 20,
            .hot_slabs_mib = hot_bytes >> 20,
            .cold_mmap_mib = cold_bytes >> 20,
            .hot_hit_pct = self.hotHitRate() * 100.0,
            .hot_slabs = self.eng.num_slabs,
            .total_experts = num_moe_blocks * num_experts,
        };
    }

    /// Total VRAM headroom (MiB) below `vram_ceiling_bytes` reserved by NemoChonk's slab allocator (`#210`).
    pub fn slabHeadroomMib(self: *const ServeAdapter) u64 {
        return self.eng.cfg.slab_extra_headroom_mib + 640;
    }

    /// Computes the effective post-cap slab count for `resizeHotSlabs`, returning `null`
    /// if the capped resize would be a no-op or too small to justify wiping resident slabs (`#210`).
    pub fn computeEffectiveResizeSlabs(
        old_slabs: u32,
        max_hot_slabs: u32,
        target_mib: u64,
        slab_bytes: u64,
        old_pool_bytes: u64,
        card_used_bytes: u64,
        slab_ceiling_bytes: u64,
        ring_slabs: u32,
    ) ?u32 {
        const want_slabs_raw: u64 = (target_mib << 20) / slab_bytes;
        const requested: u32 = @intCast(@min(want_slabs_raw, @as(u64, max_hot_slabs)));
        const headroom_bytes: u64 = 640 * 1024 * 1024;
        const used_without_pool = card_used_bytes -| old_pool_bytes;
        const max_avail = slab_ceiling_bytes -| (used_without_pool + headroom_bytes);
        const ring_bytes: u64 = @as(u64, ring_slabs) * slab_bytes;
        const avail_for_cache = if (max_avail >= ring_bytes) max_avail - ring_bytes else 0;
        const capped_slabs: u32 = @intCast(@min(@as(u64, max_hot_slabs), avail_for_cache / slab_bytes));
        const effective: u32 = @min(requested, capped_slabs);
        if (effective == old_slabs) return null;
        if (effective > old_slabs and (@as(u64, effective - old_slabs) * slab_bytes) < (256 << 20)) return null;
        if (effective < old_slabs and target_mib > 0 and (@as(u64, old_slabs - effective) * slab_bytes) < (128 << 20)) return null;
        return effective;
    }

    /// Dynamically shrinks or regrows the GPU hot-expert slab pool to `target_mib`
    /// for `VramArbiter` compatibility when auxiliary engines request VRAM headroom.
    /// Pre-checks the post-cap slab count before freeing VRAM and preserves learned W-TinyLFU
    /// scores/hits via `ExpertCache.resizeHotSlabs` (`#210`).
    pub fn resizeHotSlabs(self: *ServeAdapter, target_mib: u64) cuda.Error!void {
        const slab_b: u64 = self.eng.ckpt.expertSlabBytes();
        const old_pool_bytes: u64 = @as(u64, self.eng.cache.policy.total_slabs) * slab_b;
        const mi = try cuda.memInfo();
        const card_used_bytes: u64 = mi.total - mi.free;
        const target_slabs = computeEffectiveResizeSlabs(
            self.eng.num_slabs,
            self.max_hot_slabs,
            target_mib,
            slab_b,
            old_pool_bytes,
            card_used_bytes,
            self.eng.cfg.slabCeilingBytes(),
            expert_cache_mod.num_ring_slabs,
        ) orelse return;

        try self.eng.stream.synchronize();
        try self.eng.cache.copy_stream.synchronize();

        if (target_slabs < self.eng.num_slabs) {
            if (self.eng.prefill_ws) |ws| {
                ws.deinit(self.eng.gpa);
                self.eng.prefill_ws = null;
            }
        }

        const want_mib: u32 = @intCast((@as(u64, target_slabs) * slab_b + ((1 << 20) - 1)) >> 20);
        const eff_mtp_pin: u32 = if (self.eng.cfg.disable_native_mtp) 0 else self.eng.cfg.mtp_pin_slabs;
        _ = self.eng.cache.resizeHotSlabs(
            want_mib,
            self.eng.cfg.slabCeilingBytes(),
            eff_mtp_pin,
            self.eng.stream,
        ) catch |err| switch (err) {
            error.OutOfMemory => return cuda.Error.OutOfMemory,
            else => |e| return e,
        };
        self.eng.slab_pool = self.eng.cache.slab_pool;
        self.eng.num_slabs = self.eng.cache.policy.num_cache_slabs;
        log.info("VramArbiter resized NemoChonk hot slabs to {d} slabs ({d} MiB)", .{
            self.eng.num_slabs,
            (@as(u64, self.eng.num_slabs) * slab_b) >> 20,
        });
    }

    fn ensureHostLogits(self: *ServeAdapter) Error![]f32 {
        return serve_hooks.ensureHostLogitsBuf(self.gpa, &self.host_logits);
    }

    const NextDraft = struct { dist: DraftDist, margin: f32 };

    fn sampleNextDraft(
        self: *ServeAdapter,
        tokens: []const u32,
        d_h_in: DevicePtr,
        mtp_pos0: u32,
        verify_pos: usize,
        use_stochastic: bool,
        sampler_hook: ?SampleHook,
    ) engine_mod.Error!NextDraft {
        const dr = try mtp_mod.mtpStepBatchWithMargin(&self.eng, tokens, d_h_in, mtp_pos0, true, false);
        if (use_stochastic) {
            if (sampler_hook) |hook| {
                if (hook.sampleDraftTopKFn != null) {
                    var tk_ids: [max_batch][64]u32 = undefined;
                    var tk_vals: [max_batch][64]f32 = undefined;
                    try self.eng.extractTopKLogits(1, &tk_ids, &tk_vals);
                    if (hook.sampleDraftTopK(&tk_ids[0], &tk_vals[0], verify_pos)) |dist| {
                        return .{ .dist = dist, .margin = dr.margin };
                    }
                }
            }
        }
        return .{ .dist = dflash.sampling.buildDraftDistFromSlices(dr.token, &.{}, &.{}), .margin = dr.margin };
    }

    fn saveTargetH(self: *ServeAdapter, slot_idx: usize) cuda.Error!void {
        const src: DevicePtr = self.eng.d_target_h + slot_idx * dim * 4;
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(&self.last_target_h), src, self.eng.stream);
        try self.eng.stream.synchronize();
        self.has_last_target_h = true;
    }

    /// Evicts all RAM branches, the live GPU branch, and the host prompt checkpoint belonging
    /// to `ns_hash` (`ns_hash == 0` is a no-op so shared rules are never touched, `#199`).
    pub fn evictNamespace(self: *ServeAdapter, ns_hash: u64) session_store_mod.EvictStats {
        return serve_prefix.evictNamespace(self, ns_hash);
    }

    fn savePromptCheckpoint(self: *ServeAdapter, prompt_ids: []const u32, save_target_h: bool) Error!void {
        return serve_prefix.savePromptCheckpoint(self, prompt_ids, save_target_h);
    }

    fn restorePromptCheckpoint(self: *ServeAdapter) Error!void {
        return serve_prefix.restorePromptCheckpoint(self);
    }

    fn archiveLiveBranch(self: *ServeAdapter) Error!void {
        return serve_prefix.archiveLiveBranch(self);
    }

    fn restoreFromEntry(self: *ServeAdapter, entry: *const SessionEntry) Error!void {
        return serve_prefix.restoreFromEntry(self, entry);
    }

    fn buildVisQuery(
        self: *ServeAdapter,
        vis_opt: ?[]const [dim]f32,
        image_counts: []const usize,
        img_id: u32,
        brk_id: ?u32,
        end_id: ?u32,
    ) Allocator.Error!struct { q: l3_cache.VisionPrefixQuery, bounds: []const l3_cache.ImageBoundary } {
        const bounds = if (vis_opt) |ve|
            try l3_cache.vision_prefix.buildBoundariesFromBytes(self.gpa, std.mem.sliceAsBytes(ve), @sizeOf([dim]f32), image_counts)
        else
            &[_]l3_cache.ImageBoundary{};
        return .{
            .q = .{ .image_token_id = img_id, .image_break_token_id = brk_id, .image_end_token_id = end_id, .boundaries = bounds },
            .bounds = bounds,
        };
    }

    fn makeVisOverride(vis_opt: ?[]const [dim]f32, img_id: u32) ?prefill_mod.VisionOverride {
        const ve = vis_opt orelse return null;
        return if (ve.len > 0) .{ .embeds = ve, .image_token_id = img_id } else null;
    }

    fn hashVisionEmbeds(vis_opt: ?[]const [dim]f32) u64 {
        const vis = vis_opt orelse return 0;
        return l3_cache.vision_prefix.hashEmbedBytes(std.mem.sliceAsBytes(vis));
    }

    fn firstDiffPos(a: []const u32, b: []const u32) usize {
        return l3_cache.longestCommonPrefix(a, b);
    }

    /// Creates a new explicit persistent `/v1/sessions` snapshot by prefilling `prompt_ids`
    /// (reusing any cached prefix) and saving its host-RAM GDP + KV state (`#129`).
    pub fn createSession(
        self: *ServeAdapter,
        prompt_ids: []const u32,
        vision_embeds: ?[]const [dim]f32,
        image_token_id: u32,
    ) Error!u64 {
        return self.createSessionWithPrivacy(prompt_ids, vision_embeds, image_token_id, false, null);
    }

    /// Creates a new explicit `/v1/sessions` snapshot with explicit L3 privacy options (`#160`).
    pub fn createSessionWithPrivacy(
        self: *ServeAdapter,
        prompt_ids: []const u32,
        vision_embeds: ?[]const [dim]f32,
        image_token_id: u32,
        no_disk_cache: bool,
        kv_key_id: ?[]const u8,
    ) Error!u64 {
        if (prompt_ids.len == 0) return error.EmptyPrompt;
        if (prompt_ids.len >= self.eng.cfg.max_ctx) return error.ContextExceeded;

        const use_mtp = self.mtp_depth > 0;
        const vq = try self.buildVisQuery(vision_embeds, &.{}, image_token_id, 12, 13);
        defer if (vq.bounds.len > 0) self.gpa.free(vq.bounds);
        const req_vis_hash = vq.q.fullHash();
        const vis_override = makeVisOverride(vision_embeds, image_token_id);

        self.eng.cfg.enable_promotion = self.eng.num_slabs > 0;
        self.eng.cfg.max_promote_per_token = 280;

        // Check if already exact live match -> capture directly without re-prefill.
        const exact_live = self.cached_tokens.items.len == prompt_ids.len and
            req_vis_hash == self.cached_vision_hash and
            std.mem.eql(u32, self.cached_tokens.items, prompt_ids);
        if (!exact_live) {
            const prepared = try serve_prefix.preparePrefixAndPrefill(self, .{
                .prompt_ids = prompt_ids,
                .vis_query = vq.q,
                .vis_override = vis_override,
                .image_token_id = image_token_id,
                .use_mtp = use_mtp,
                .compute_last_logits = false,
                .no_disk_cache = no_disk_cache,
                .kv_key_id = kv_key_id,
            });
            if (prepared.cancelled) return error.CallbackFailed;
            if (use_mtp) try self.saveTargetH(0);
        }

        const kv_blob = try KvBlob.captureFromEngine(self.gpa, &self.eng, @intCast(prompt_ids.len));
        defer kv_blob.release(self.gpa);
        const gdp_blob = try GdpBlob.captureFromEngine(self.gpa, &self.eng, self.last_target_h, self.has_last_target_h);
        defer gdp_blob.release(self.gpa);

        if (!no_disk_cache) {
            if (self.disk_cache) |dc| if (prompt_ids.len >= disk_cache_mod.default_min_persist_tokens) {
                _ = dc.saveForKey(prompt_ids, req_vis_hash, 0, true, kv_key_id, gdp_blob, kv_blob) catch |err| log.warn("L3 createSession save failed: {t}", .{err});
            };
        }
        return try self.store.createExplicit(prompt_ids, req_vis_hash, gdp_blob, kv_blob);
    }

    /// Zero-cost CoW fork of explicit session `parent_id` (`< 50 us`, `0 MiB` extra VRAM, `#129`).
    pub fn forkSession(self: *ServeAdapter, parent_id: u64) session_store_mod.Error!u64 {
        return self.store.forkExplicit(parent_id);
    }

    /// Deletes explicit session `session_id` (`#129`).
    pub fn deleteSession(self: *ServeAdapter, session_id: u64) session_store_mod.Error!void {
        return self.store.deleteExplicit(session_id);
    }

    /// Exact Longest-Branch CoW + Delta Replay merge across explicit sessions (`#129`).
    pub fn mergeSessions(
        self: *ServeAdapter,
        branch_ids: []const u64,
        separator: []const u32,
    ) Error!MergeSessionResult {
        var plan = self.store.computeMergePlan(self.gpa, branch_ids, separator) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.SessionNotFound => return error.SessionNotFound,
            error.EmptyMerge => return error.EmptyMerge,
        };
        defer plan.deinit(self.gpa);

        if (plan.base_len + plan.delta.len >= self.eng.cfg.max_ctx) return error.ContextExceeded;

        const merged_id = self.store.forkExplicit(plan.base_id) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.SessionNotFound,
        };
        errdefer self.store.deleteExplicit(merged_id) catch |err| log.warn("mergeSessions cleanup deleteExplicit failed: {t}", .{err});

        if (plan.delta.len > 0) {
            try self.archiveLiveBranch();
            const base_entry = self.store.findExplicit(plan.base_id) orelse return error.SessionNotFound;
            const base_vis_hash = base_entry.vision_hash;
            try self.restoreFromEntry(base_entry);

            const use_mtp = self.mtp_depth > 0;
            self.eng.cfg.enable_promotion = self.eng.num_slabs > 0;
            self.eng.cfg.max_promote_per_token = 280;

            if (use_mtp and self.has_last_target_h and plan.base_len > 0) {
                @memcpy(self.eng.host_xfer[0 .. dim * 4], std.mem.sliceAsBytes(&self.last_target_h));
                try cuda.memory.copyHtoDAsync(self.eng.d_target_h, self.eng.host_xfer[0 .. dim * 4], self.eng.stream);
                _ = try mtp_mod.mtpStepBatch(&self.eng, &.{plan.delta[0]}, self.eng.d_target_h, @intCast(plan.base_len - 1), false);
            }
            const pstats = try prefill_mod.prefillBatched(&self.eng, plan.delta, @intCast(plan.base_len), .{
                .chunk_size = self.prefill_chunk,
                .populate_mtp = use_mtp,
                .compute_last_logits = false,
            });
            self.cum_hot += pstats.hot_experts;
            self.cum_cold += pstats.cold_experts;
            try self.cached_tokens.appendSlice(self.gpa, plan.delta);
            if (use_mtp) try self.saveTargetH(0);

            const kv_blob = try KvBlob.captureFromEngine(self.gpa, &self.eng, @intCast(self.cached_tokens.items.len));
            defer kv_blob.release(self.gpa);
            const gdp_blob = try GdpBlob.captureFromEngine(self.gpa, &self.eng, self.last_target_h, self.has_last_target_h);
            defer gdp_blob.release(self.gpa);

            self.store.updateExplicit(merged_id, self.cached_tokens.items, base_vis_hash, gdp_blob, kv_blob) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.SessionNotFound,
            };
        }

        return .{
            .id = merged_id,
            .base_session_id = plan.base_id,
            .token_count = plan.base_len + plan.delta.len,
            .reused_tokens = plan.base_len,
            .replayed_tokens = plan.delta.len,
        };
    }

    /// Updates explicit session `session_id` with the current live GPU state after generation.
    pub fn snapshotLiveIntoSession(self: *ServeAdapter, session_id: u64) Error!void {
        const len = self.cached_tokens.items.len;
        if (len == 0) return;
        const kv_blob = try KvBlob.captureFromEngine(self.gpa, &self.eng, @intCast(len));
        defer kv_blob.release(self.gpa);
        const gdp_blob = try GdpBlob.captureFromEngine(self.gpa, &self.eng, self.last_target_h, self.has_last_target_h);
        defer gdp_blob.release(self.gpa);
        self.store.updateExplicit(session_id, self.cached_tokens.items, self.cached_vision_hash, gdp_blob, kv_blob) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.SessionNotFound,
        };
    }

    /// Native 1-pass `VQAScore` evaluator (`#131`): prefills the shared `base_prefix`
    /// (with Pixtral `vision_embeds`) ONCE, checkpoints the `30.2 MiB` GDP state, then
    /// evaluates each clause suffix with a single forward pass + 8-byte `(Yes, No)` logit read.
    pub fn scoreVisionClauses(
        self: *ServeAdapter,
        base_prefix: []const u32,
        vision_embeds: []const [dim]f32,
        image_token_id: u32,
        clause_suffixes: []const []const u32,
        yes_id: u32,
        no_id: u32,
        out_logits: [][2]f32,
    ) Error!void {
        if (base_prefix.len == 0 or clause_suffixes.len == 0) return error.EmptyPrompt;
        if (out_logits.len < clause_suffixes.len) return error.CallbackFailed;
        for (clause_suffixes) |suf| {
            if (suf.len == 0) return error.EmptyPrompt;
            if (base_prefix.len + suf.len >= self.eng.cfg.max_ctx) return error.ContextExceeded;
        }

        const vis_hash = hashVisionEmbeds(vision_embeds);
        const vis_override: prefill_mod.VisionOverride = .{
            .embeds = vision_embeds,
            .image_token_id = image_token_id,
        };

        self.eng.cfg.enable_promotion = self.eng.num_slabs > 0;
        self.eng.cfg.max_promote_per_token = 280;

        // Reuse base_prefix if already live on GPU; otherwise archive current chat branch and prefill once.
        const base_already_live = self.cached_tokens.items.len == base_prefix.len and
            self.cached_vision_hash == vis_hash and
            std.mem.eql(u32, self.cached_tokens.items, base_prefix);
        if (!base_already_live) {
            try self.archiveLiveBranch();
            try self.eng.resetState();
            if (self.dflash) |df| df.onBranchSwitch();
            self.cached_tokens.clearRetainingCapacity();
            self.cached_vision_hash = vis_hash;
            self.ckpt_vision_hash = 0;
            self.ckpt_namespace_hash = 0;
            self.ckpt_pinned = false;
            self.has_last_target_h = false;
            self.has_prompt_ckpt = false;

            const pstats = try prefill_mod.prefillBatched(&self.eng, base_prefix, 0, .{
                .chunk_size = self.prefill_chunk,
                .populate_mtp = false,
                .compute_last_logits = false,
                .vision = vis_override,
            });
            self.cum_hot += pstats.hot_experts;
            self.cum_cold += pstats.cold_experts;
            try self.cached_tokens.appendSlice(self.gpa, base_prefix);
        }

        // Save 30.2 MiB GDP checkpoint at end of image prefix; MQA/DSA KV[0..base_prefix.len] stays intact on GPU.
        try self.savePromptCheckpoint(base_prefix, false);
        self.live_ephemeral = true;

        for (clause_suffixes, 0..) |suf, idx| {
            if (idx > 0) {
                try self.restorePromptCheckpoint();
            }
            const cstats = try prefill_mod.prefillBatched(&self.eng, suf, @intCast(base_prefix.len), .{
                .chunk_size = self.prefill_chunk,
                .populate_mtp = false,
                .compute_last_logits = true,
            });
            self.cum_hot += cstats.hot_experts;
            self.cum_cold += cstats.cold_experts;

            var ly: f32 = 0.0;
            var ln: f32 = 0.0;
            try cuda.memory.copyDtoHAsync(std.mem.asBytes(&ly), self.eng.d_logits + @as(usize, yes_id) * 4, self.eng.stream);
            try cuda.memory.copyDtoHAsync(std.mem.asBytes(&ln), self.eng.d_logits + @as(usize, no_id) * 4, self.eng.stream);
            try self.eng.stream.synchronize();
            out_logits[idx] = .{ ly, ln };
        }

        // Leave GPU restored cleanly at `base_prefix` so repeat scoring of the same image skips prefill.
        try self.restorePromptCheckpoint();
    }

    /// Runs exact multi-branch prefix-cached prefill + streaming decode (`MTP-1..3` or `W=1`),
    /// enforcing `thinking_budget_tokens`, optional top-k logit entropy, and dynamic tool masking.
    pub fn generate(
        self: *ServeAdapter,
        prompt_ids: []const u32,
        req: GenerateRequest,
        sink: TokenSink,
    ) Error!GenerateResult {
        if (prompt_ids.len == 0) return error.EmptyPrompt;
        if (prompt_ids.len >= self.eng.cfg.max_ctx) return error.ContextExceeded;

        var persist_on_exit = false;
        var pin_ram_on_exit = false;
        defer serve_prefix.persistOnExit(self, pin_ram_on_exit, persist_on_exit, req.progress);
        errdefer {
            persist_on_exit = false;
            pin_ram_on_exit = false;
            self.cached_tokens.clearRetainingCapacity();
            self.cached_vision_hash = 0;
            self.ckpt_vision_hash = 0;
            self.ckpt_namespace_hash = 0;
            self.ckpt_pinned = false;
            self.live_namespace_hash = 0;
            self.live_ephemeral = false;
            self.live_pinned = false;
            self.live_no_disk_cache = false;
            self.live_kv_key_id_len = 0;
            self.has_last_target_h = false;
            self.has_prompt_ckpt = false;
        }

        const t_start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const use_mtp = self.mtp_depth > 0;
        const use_stochastic = !req.is_greedy and req.sampler != null;
        const vq = try self.buildVisQuery(req.vision_embeds, req.vision_image_counts, req.image_token_id, req.image_break_token_id, req.image_end_token_id);
        defer if (vq.bounds.len > 0) self.gpa.free(vq.bounds);
        const vis_override = makeVisOverride(req.vision_embeds, req.image_token_id);

        self.eng.cfg.enable_promotion = self.eng.num_slabs > 0;
        self.eng.cfg.max_promote_per_token = 280;

        const prep = try serve_prefix.preparePrefixAndPrefill(self, .{
            .prompt_ids = prompt_ids,
            .vis_query = vq.q,
            .vis_override = vis_override,
            .image_token_id = req.image_token_id,
            .use_mtp = use_mtp,
            .compute_last_logits = true,
            .cancel_flag = req.cancel_flag,
            .progress = req.progress,
            .cache_ephemeral = req.cache_ephemeral,
            .no_disk_cache = req.no_disk_cache,
            .kv_key_id = req.kv_key_id,
            .shared_prefix_len = req.shared_prefix_len,
        });
        if (prep.cancelled) {
            return .{ .prompt_tokens = @intCast(prompt_ids.len), .cached_tokens = @intCast(prep.cached_len) };
        }
        self.live_namespace_hash = req.cache_namespace_hash;
        self.live_ephemeral = req.cache_ephemeral;
        self.live_pinned = req.cache_pinned;
        self.live_no_disk_cache = req.no_disk_cache;
        self.setLiveKvKeyId(req.kv_key_id);

        const cached_len = prep.cached_len;
        const pstats = prep.pstats;

        // Snapshot GDP + target_h at the end of this prompt (30.2 MiB host RAM, 0 MiB VRAM).
        // Skip on `cache_ephemeral` (e.g. `POST /v1/judge`) so the live chat session's prompt_ckpt stays intact (`#141`).
        if (!req.cache_ephemeral) {
            try self.savePromptCheckpoint(prompt_ids, use_mtp);
        }
        pin_ram_on_exit = !req.cache_ephemeral and req.cache_pinned;
        persist_on_exit = !req.cache_ephemeral and !req.no_disk_cache and self.disk_cache != null;

        var probe_logits3: ?[3]f32 = null;
        if (req.probe_logit_ids3) |pids| {
            var pl: [3]f32 = .{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
            for (pids, 0..) |pid, pi| {
                if (pid < vocab_size) {
                    try cuda.memory.copyDtoHAsync(std.mem.asBytes(&pl[pi]), self.eng.d_logits + @as(usize, pid) * 4, self.eng.stream);
                }
            }
            try self.eng.stream.synchronize();
            probe_logits3 = pl;
        }

        var thinking = ThinkingBudgetState.initWithAltClose(
            req.thinking_budget_tokens,
            prompt_ids,
            req.think_open_id,
            req.think_close_id,
            req.tool_calls_id,
        );
        var ent_acc: EntropyAccumulator = .{};

        // Determine first generated token (`pred[P - 1]`), running optional LaTER latent steps (`#133`).
        var cur_pos: u32 = @intCast(prompt_ids.len - 1);
        var first_tok: u32 = pstats.next_token;
        var first_entropy: f32 = std.math.nan(f32);
        var latent_used: u32 = 0;
        var emitted_pre_think = false;
        if (req.latent.steps > 0 and req.max_tokens > 0 and !thinking.shouldForceClose()) {
            const open_think = (first_tok == req.think_open_id);
            if (open_think) {
                thinking.onToken(first_tok);
                if (req.sampler) |hook| hook.onCommitted(first_tok, false);
                const act_th = try sink.onToken(first_tok);
                emitted_pre_think = true;
                if (act_th == .stop or req.max_tokens == 1) {
                    try self.saveTargetH(0);
                    return .{
                        .prompt_tokens = @intCast(prompt_ids.len),
                        .cached_tokens = @intCast(cached_len),
                        .completion_tokens = 1,
                        .hit_length = (act_th != .stop and req.max_tokens == 1),
                    };
                }
            }
            const lres = if (open_think)
                try later_mod.stepTokenThenRunLatent(&self.eng, first_tok, req.latent, cur_pos, req.think_close_id, req.eos_id, use_mtp, req.cancel_flag)
            else
                try later_mod.runLatentSteps(&self.eng, req.latent, cur_pos, first_tok, req.think_close_id, req.eos_id, use_mtp, req.cancel_flag);
            cur_pos = lres.final_pos;
            first_tok = lres.final_next_token;
            latent_used = lres.steps_used;
            self.cum_hot += lres.hot_experts;
            self.cum_cold += lres.cold_experts;
            if (latent_used > 0) {
                self.cached_tokens.clearRetainingCapacity();
                self.live_ephemeral = true;
                if (self.dflash) |df| df.onBranchSwitch();
            }
        }
        if (thinking.shouldForceClose()) {
            first_tok = req.think_close_id;
        } else if (req.sampler) |hook| {
            const need_host = use_stochastic or req.include_entropy or hook.blocksSpeculation(thinking.in_thinking) or hook.blocksTop1(first_tok, thinking.in_thinking);
            if (need_host) {
                var used_topk = false;
                if (hook.sampleTopKFn != null and !hook.blocksSpeculation(thinking.in_thinking)) {
                    var tk_ids: [max_batch][64]u32 = undefined;
                    var tk_vals: [max_batch][64]f32 = undefined;
                    try self.eng.extractTopKLogits(1, &tk_ids, &tk_vals);
                    if (hook.sampleTopK(&tk_ids[0], &tk_vals[0], cur_pos, thinking.in_thinking)) |out| {
                        first_tok = out.token;
                        first_entropy = out.entropy;
                        used_topk = true;
                    }
                }
                if (!used_topk) {
                    const hl = try self.ensureHostLogits();
                    try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(hl[0..vocab_size]), self.eng.d_logits, self.eng.stream);
                    try self.eng.stream.synchronize();
                    const out = hook.sample(hl[0..vocab_size], cur_pos, thinking.in_thinking);
                    first_tok = out.token;
                    first_entropy = out.entropy;
                }
            }
        }

        const t_first = std.Io.Clock.awake.now(self.io).nanoseconds;
        const prefill_ns = @max(@as(i96, 1), t_first - t_start);
        const new_prompt_tokens: u32 = @intCast(prompt_ids.len - cached_len);

        var res: GenerateResult = .{
            .prompt_tokens = @intCast(prompt_ids.len),
            .cached_tokens = @intCast(cached_len),
            .completion_tokens = if (emitted_pre_think) 1 else 0,
            .ttft_ms = @as(f64, @floatFromInt(prefill_ns)) / 1e6,
            .prompt_per_second = @as(f64, @floatFromInt(new_prompt_tokens)) * 1e9 / @as(f64, @floatFromInt(prefill_ns)),
            .latent_steps_used = latent_used,
            .probe_logits3 = probe_logits3,
        };

        if (req.max_tokens == 0) {
            try self.saveTargetH(0);
            return res;
        }
        if (req.cancel_flag) |flag| {
            if (flag.load(.acquire)) {
                persist_on_exit = false;
                pin_ram_on_exit = false;
                try self.saveTargetH(0);
                return res;
            }
        }

        ent_acc.record(first_entropy);
        if (first_tok == req.eos_id) {
            try self.saveTargetH(0);
            applyEntropyStats(&res, ent_acc);
            return res;
        }

        res.completion_tokens += 1;
        {
            const was_in_thinking = thinking.in_thinking;
            thinking.onToken(first_tok);
            if (req.sampler) |hook| hook.onCommitted(first_tok, was_in_thinking);
        }
        const act0 = try sink.onToken(first_tok);
        if (act0 == .stop or res.completion_tokens >= req.max_tokens) {
            try self.saveTargetH(0);
            res.hit_length = (act0 != .stop and res.completion_tokens >= req.max_tokens);
            applyEntropyStats(&res, ent_acc);
            return res;
        }

        // 2. Decode loop (`W = 1` when `mtp_depth == 0`, or streaming `MTP-1..3`).
        if (req.progress) |p| p.onDecodeStartFn(p.ctx);
        if (req.progress) |p| p.onDecodeTokenFn(p.ctx, res.completion_tokens);
        self.eng.cfg.max_promote_per_token = 16;
        self.eng.cfg.enable_promotion = (self.eng.num_slabs > 0);
        const t_dec0 = std.Io.Clock.awake.now(self.io).nanoseconds;

        if (self.dflash) |df| {
            var sink_box = sink;
            const dout = try df.runServeDecodeLoop(
                &self.eng,
                first_tok,
                cur_pos,
                res.completion_tokens,
                &self.cached_tokens,
                &thinking,
                &ent_acc,
                .{ .max_tokens = req.max_tokens, .eos_id = req.eos_id, .is_greedy = req.is_greedy, .draft_temperature = req.draft_temperature, .draft_seed = req.draft_seed, .sampler = req.sampler, .cancel_flag = req.cancel_flag, .think_close_id = req.think_close_id, .progress = req.progress },
                &self.host_logits,
                .{ .ctx = &sink_box, .onTokenFn = emitTokenForDFlash },
                self.cum_hot,
                self.cum_cold,
            );
            res.completion_tokens = dout.completion_tokens;
            res.mtp_drafted += dout.drafted;
            res.mtp_accepted += dout.accepted;
            self.cum_hot += dout.hot_experts;
            self.cum_cold += dout.cold_experts;
            res.hit_length = dout.hit_length;
            if (dout.cancelled) {
                persist_on_exit = false;
                pin_ram_on_exit = false;
            }
        } else if (!use_mtp) {
            var cur_tok = first_tok;
            while (res.completion_tokens < req.max_tokens and cur_pos + 1 < self.eng.cfg.max_ctx) {
                if (req.cancel_flag) |flag| {
                    if (flag.load(.acquire)) {
                        persist_on_exit = false;
                        pin_ram_on_exit = false;
                        break;
                    }
                }
                self.eng.cfg.enable_promotion = (self.eng.num_slabs > 0);
                cur_pos += 1;
                const vres = try mtp_mod.stepBatch(&self.eng, &.{cur_tok}, cur_pos);
                self.cum_hot += vres.hot_experts;
                self.cum_cold += vres.cold_experts;
                try self.cached_tokens.append(self.gpa, cur_tok);

                var next_tok: u32 = vres.preds[0];
                var step_ent: f32 = std.math.nan(f32);
                if (thinking.shouldForceClose()) {
                    next_tok = req.think_close_id;
                } else if (req.sampler) |hook| {
                    const need_host = use_stochastic or
                        hook.blocksSpeculation(thinking.in_thinking) or
                        hook.blocksTop1(next_tok, thinking.in_thinking);
                    if (need_host) {
                        var used_topk = false;
                        if (hook.sampleTopKFn != null and !hook.blocksSpeculation(thinking.in_thinking)) {
                            var tk_ids: [max_batch][64]u32 = undefined;
                            var tk_vals: [max_batch][64]f32 = undefined;
                            try self.eng.extractTopKLogits(1, &tk_ids, &tk_vals);
                            if (hook.sampleTopK(&tk_ids[0], &tk_vals[0], cur_pos, thinking.in_thinking)) |out| {
                                next_tok = out.token;
                                step_ent = out.entropy;
                                used_topk = true;
                            }
                        }
                        if (!used_topk) {
                            const hl = try self.ensureHostLogits();
                            try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(hl[0..vocab_size]), self.eng.d_logits, self.eng.stream);
                            try self.eng.stream.synchronize();
                            const out = hook.sample(hl[0..vocab_size], cur_pos, thinking.in_thinking);
                            next_tok = out.token;
                            step_ent = out.entropy;
                        }
                    }
                }

                ent_acc.record(step_ent);
                if (next_tok == req.eos_id) break;
                res.completion_tokens += 1;
                if (req.progress) |p| p.onDecodeTokenFn(p.ctx, res.completion_tokens);
                {
                    const was_in_thinking = thinking.in_thinking;
                    thinking.onToken(next_tok);
                    if (req.sampler) |hook| hook.onCommitted(next_tok, was_in_thinking);
                }
                const act = try sink.onToken(next_tok);
                if (act == .stop) break;
                cur_tok = next_tok;
            }
            try self.saveTargetH(0);
            res.hit_length = (res.completion_tokens >= req.max_tokens) or (cur_pos + 1 >= self.eng.cfg.max_ctx);
        } else {
            var base_tok = first_tok;
            var d1_next = try self.sampleNextDraft(&.{base_tok}, self.eng.d_target_h, cur_pos, @as(usize, cur_pos) + 1, use_stochastic, req.sampler);
            var mtp_h1_ptr: DevicePtr = self.eng.d_mtp_h_out;
            var hit_eos_or_stop = false;
            // Instantaneous MoE hot-hit EMA: below 80% hit rate, extra verify tokens multiply cold CPU
            // experts faster than conditional d2/d3 acceptance pays back, so cap adaptive depth at K=1!
            const init_tot = self.cum_hot + self.cum_cold;
            var ema_hit: f32 = if (init_tot > 0) @floatCast(@as(f64, @floatFromInt(self.cum_hot)) / @as(f64, @floatFromInt(init_tot))) else 0.5;

            while (res.completion_tokens < req.max_tokens and cur_pos + 1 < self.eng.cfg.max_ctx) {
                if (req.cancel_flag) |flag| {
                    if (flag.load(.acquire)) {
                        persist_on_exit = false;
                        pin_ram_on_exit = false;
                        hit_eos_or_stop = true;
                        break;
                    }
                }
                self.eng.cfg.enable_promotion = (self.eng.num_slabs > 0);
                const rem = req.max_tokens - res.completion_tokens;
                const ctx_rem = self.eng.cfg.max_ctx - (cur_pos + 1);
                var max_k: usize = @intCast(@min(self.mtp_depth, @min(rem -| 1, ctx_rem -| 1)));

                // Cap speculative drafting at thinking budget & active tool-header boundaries (`#130`, `#197`).
                if (thinking.shouldForceClose()) {
                    max_k = 0;
                } else {
                    max_k = thinking.maxDraftTokens(max_k);
                }
                if (max_k > 0) {
                    if (req.sampler) |hook| {
                        if (hook.blocksSpeculation(thinking.in_thinking)) max_k = 0;
                    }
                }

                // Hit-rate & confidence adaptive MTP (`K in {1..max_k}`), with forced deterministic
                // JSON schema draft extension up to `max_batch - 1` (`#197`):
                // - `< 80%` hot hit: stay at `K = 1` (`W = 2`, 0 extra drafter pass, minimal cold CPU experts!)
                // - `>= 80%` hot hit & `margin >= tau1`: extend to `K = 2` (`W = 3`)
                // - `>= 88%` hot hit & high margins: extend to `K = 3` (`W = 4`)
                var draft_dists: [max_batch - 1]DraftDist = @splat(.{});
                draft_dists[0] = d1_next.dist;
                var drafts: [max_batch - 1]u32 = @splat(0);
                drafts[0] = d1_next.dist.token;
                var k_draft: usize = if (max_k == 0) 0 else 1;
                const forced_cap: usize = @intCast(@min(@as(u32, max_batch - 1), @min(rem -| 1, ctx_rem -| 1)));
                const forced_k: ?usize = if (max_k > 0) blk: {
                    if (req.sampler) |hook| {
                        if (hook.needsHostLogits(thinking.in_thinking)) {
                            const f_lim = thinking.maxDraftTokens(forced_cap);
                            break :blk serve_hooks.extendForcedDrafts(hook, thinking, &drafts, &draft_dists, f_lim);
                        }
                    }
                    break :blk null;
                } else null;
                if (forced_k) |fk| {
                    k_draft = fk;
                } else if (max_k >= 2 and ema_hit >= 0.80) {
                    const adapt = self.eng.cfg.adaptive_mtp;
                    if (d1_next.margin >= adapt.tau1) {
                        const d2_next = try self.sampleNextDraft(&.{drafts[0]}, mtp_h1_ptr, cur_pos + 1, @as(usize, cur_pos) + 2, use_stochastic, req.sampler);
                        draft_dists[1] = d2_next.dist;
                        drafts[1] = d2_next.dist.token;
                        k_draft = 2;
                        if (max_k >= 3 and ema_hit >= 0.88 and d1_next.margin >= adapt.tau2_a and d2_next.margin >= adapt.tau2_b) {
                            const d3_next = try self.sampleNextDraft(&.{drafts[1]}, self.eng.d_mtp_h_out, cur_pos + 2, @as(usize, cur_pos) + 3, use_stochastic, req.sampler);
                            draft_dists[2] = d3_next.dist;
                            drafts[2] = d3_next.dist.token;
                            k_draft = 3;
                        }
                    }
                    if (req.sampler) |hook| {
                        if (hook.needsHostLogits(thinking.in_thinking)) {
                            k_draft = serve_hooks.trimDraftsForHook(hook, thinking, &drafts, &draft_dists, k_draft, max_k);
                        }
                    }
                }

                var verify_toks: [max_batch]u32 = undefined;
                verify_toks[0] = base_tok;
                for (0..k_draft) |i| verify_toks[1 + i] = drafts[i];
                const w = 1 + k_draft;

                const vres = try mtp_mod.stepBatch(&self.eng, verify_toks[0..w], cur_pos + 1);
                self.cum_hot += vres.hot_experts;
                self.cum_cold += vres.cold_experts;
                const step_tot = vres.hot_experts + vres.cold_experts;
                if (step_tot > 0) {
                    const step_hit: f32 = @as(f32, @floatFromInt(vres.hot_experts)) / @as(f32, @floatFromInt(step_tot));
                    ema_hit = 0.85 * ema_hit + 0.15 * step_hit;
                }
                res.mtp_drafted += @intCast(k_draft);

                // Verify slots sequentially via shared `serve_hooks.verifyBatchSlots` (`#162`).
                var preds: [max_batch]u32 = vres.preds;
                var slot_ent: [max_batch]f32 = @splat(std.math.nan(f32));
                const acc = try serve_hooks.verifyBatchSlots(
                    self.gpa,
                    &self.eng,
                    &self.host_logits,
                    cur_pos,
                    w,
                    k_draft,
                    drafts[0..k_draft],
                    draft_dists[0..k_draft],
                    use_stochastic,
                    req.sampler,
                    req.think_close_id,
                    thinking,
                    &preds,
                    &slot_ent,
                );
                res.mtp_accepted += @intCast(acc);

                // Emit accepted drafts one by one, checking EOS / stop / max_tokens after each.
                var keep_acc: usize = acc;
                var stopped_during_drafts = false;
                for (0..acc) |i| {
                    ent_acc.record(slot_ent[i]);
                    if (drafts[i] == req.eos_id) {
                        keep_acc = i;
                        stopped_during_drafts = true;
                        hit_eos_or_stop = true;
                        break;
                    }
                    res.completion_tokens += 1;
                    {
                        const was_in_thinking = thinking.in_thinking;
                        thinking.onToken(drafts[i]);
                        if (req.sampler) |hook| hook.onCommitted(drafts[i], was_in_thinking);
                    }
                    const act = try sink.onToken(drafts[i]);
                    if (act == .stop or res.completion_tokens >= req.max_tokens) {
                        keep_acc = i;
                        stopped_during_drafts = true;
                        hit_eos_or_stop = (act == .stop);
                        break;
                    }
                }

                if (keep_acc < k_draft) {
                    try mtp_mod.rollbackGdp(&self.eng, @intCast(keep_acc));
                }
                try self.cached_tokens.appendSlice(self.gpa, verify_toks[0 .. keep_acc + 1]);

                if (stopped_during_drafts) {
                    if (keep_acc > 0) {
                        _ = try mtp_mod.mtpStepBatch(&self.eng, verify_toks[1 .. keep_acc + 1], self.eng.d_target_h, cur_pos + 1, false);
                    }
                    try self.saveTargetH(keep_acc);
                    break;
                }

                // Emit the bonus target token `preds[acc]`.
                const bonus = preds[acc];
                ent_acc.record(slot_ent[acc]);
                var stop_after_bonus = false;
                if (bonus == req.eos_id) {
                    stop_after_bonus = true;
                    hit_eos_or_stop = true;
                } else {
                    res.completion_tokens += 1;
                    {
                        const was_in_thinking = thinking.in_thinking;
                        thinking.onToken(bonus);
                        if (req.sampler) |hook| hook.onCommitted(bonus, was_in_thinking);
                    }
                    const act = try sink.onToken(bonus);
                    if (act == .stop) {
                        stop_after_bonus = true;
                        hit_eos_or_stop = true;
                    } else if (res.completion_tokens >= req.max_tokens or cur_pos + 1 + @as(u32, @intCast(acc)) + 1 >= self.eng.cfg.max_ctx) {
                        stop_after_bonus = true;
                    }
                }

                if (stop_after_bonus) {
                    if (acc > 0) {
                        _ = try mtp_mod.mtpStepBatch(&self.eng, verify_toks[1 .. acc + 1], self.eng.d_target_h, cur_pos + 1, false);
                    }
                    try self.saveTargetH(acc);
                    break;
                }

                if (req.progress) |p| p.onDecodeTokenFn(p.ctx, res.completion_tokens);
                // Fused MTP KV catch-up + next Draft 1 in one batched 1-layer pass!
                var catchup_toks: [max_batch]u32 = undefined;
                for (0..acc) |i| catchup_toks[i] = drafts[i];
                catchup_toks[acc] = bonus;
                d1_next = try self.sampleNextDraft(catchup_toks[0 .. acc + 1], self.eng.d_target_h, cur_pos + 1, @as(usize, cur_pos) + acc + 2, use_stochastic, req.sampler);
                mtp_h1_ptr = self.eng.d_mtp_h_out + acc * dim * 4;
                cur_pos += @intCast(acc + 1);
                base_tok = bonus;
            }
            res.hit_length = !hit_eos_or_stop and (res.completion_tokens >= req.max_tokens or cur_pos + 1 >= self.eng.cfg.max_ctx);
        }

        const t_dec1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        const dec_ns = @max(@as(i96, 1), t_dec1 - t_dec0);
        res.decode_ms = @as(f64, @floatFromInt(dec_ns)) / 1e6;
        const dec_toks = res.completion_tokens -| 1;
        res.tok_per_sec = if (dec_toks > 0)
            @as(f64, @floatFromInt(dec_toks)) * 1e9 / @as(f64, @floatFromInt(dec_ns))
        else
            0.0;
        applyEntropyStats(&res, ent_acc);
        return res;
    }
};

fn emitTokenForDFlash(ctx: *anyopaque, tid: u32) anyerror!bool {
    const s: *TokenSink = @ptrCast(@alignCast(ctx));
    return (try s.onToken(tid)) == .cont;
}

fn applyEntropyStats(res: *GenerateResult, acc: EntropyAccumulator) void {
    res.first_step_entropy = acc.first;
    res.mean_entropy = acc.mean();
    res.max_entropy = acc.max;
}

test "VramBreakdown default values are well-formed" {
    const vb: VramBreakdown = .{};
    try std.testing.expectEqual(@as(u32, num_moe_blocks * num_experts), vb.total_experts);
    try std.testing.expectEqual(@as(u64, 0), vb.dense_mib);
}

test "firstDiffPos finds exact first diverging token index" {
    const a = [_]u32{ 1, 24, 500, 999, 25 };
    const b = [_]u32{ 1, 24, 500, 777, 25 };
    try std.testing.expectEqual(@as(usize, 3), ServeAdapter.firstDiffPos(&a, &b));
    try std.testing.expectEqual(@as(usize, 3), ServeAdapter.firstDiffPos(a[0..3], &a));
}

test "computeEffectiveResizeSlabs prevents 2s no-op wipes and respects hysteresis (#210)" {
    const slab_b: u64 = expert_cache_mod.g8i8_slab_bytes; // 1,622,016 B (~1.547 MiB)
    const ring_slabs: u32 = expert_cache_mod.num_ring_slabs; // 10
    const max_hot: u32 = 9_752;
    const old_slabs: u32 = 9_215;
    const old_pool: u64 = @as(u64, old_slabs + ring_slabs) * slab_b;
    // NemoChonk slabCeilingBytes = vram_ceiling (23,098 MiB) - extra_headroom (896 MiB) = 22,202 MiB.
    const slab_ceiling: u64 = (23_098 - 896) << 20;
    // External + dense + KV = 7,292 MiB -> card_used = 7,292 MiB + old_pool (~14,270 MiB) = 21,562 MiB.
    const base_other: u64 = 7_292 << 20;
    const card_used_at_cap: u64 = base_other + old_pool;

    // 1. Live #210 bug repro: arbiter asks for +520 MiB while card is already at NemoChonk's cap
    //    -> capped_slabs == old_slabs (9,215), MUST return null so resident experts are NOT wiped!
    const old_mib: u64 = (@as(u64, old_slabs) * slab_b) >> 20;
    try std.testing.expectEqual(
        @as(?u32, null),
        ServeAdapter.computeEffectiveResizeSlabs(
            old_slabs,
            max_hot,
            old_mib + 520,
            slab_b,
            old_pool,
            card_used_at_cap,
            slab_ceiling,
            ring_slabs,
        ),
    );

    // 2. Tiny growth (< 256 MiB net gain) also returns null to avoid pointless cache wipe.
    const card_used_tiny_room: u64 = (7_150 << 20) + old_pool; // only ~142 MiB extra room
    try std.testing.expectEqual(
        @as(?u32, null),
        ServeAdapter.computeEffectiveResizeSlabs(
            old_slabs,
            max_hot,
            old_mib + 520,
            slab_b,
            old_pool,
            card_used_tiny_room,
            slab_ceiling,
            ring_slabs,
        ),
    );

    // 3. Genuine growth (>= 256 MiB net gain under ceiling) succeeds and returns higher slab count.
    const card_used_big_room: u64 = (6_000 << 20) + old_pool;
    const grown = ServeAdapter.computeEffectiveResizeSlabs(
        old_slabs,
        max_hot,
        old_mib + 520,
        slab_b,
        old_pool,
        card_used_big_room,
        slab_ceiling,
        ring_slabs,
    ) orelse return error.TestUnexpectedResult;
    try std.testing.expect(grown > old_slabs);
    try std.testing.expect((@as(u64, grown - old_slabs) * slab_b) >= (256 << 20));

    // 4. Tiny shrink (< 128 MiB) returns null; real shrink (>= 128 MiB) and target_mib == 0 proceed.
    try std.testing.expectEqual(
        @as(?u32, null),
        ServeAdapter.computeEffectiveResizeSlabs(
            old_slabs,
            max_hot,
            old_mib - 64,
            slab_b,
            old_pool,
            card_used_at_cap,
            slab_ceiling,
            ring_slabs,
        ),
    );
    const shrunk = ServeAdapter.computeEffectiveResizeSlabs(
        old_slabs,
        max_hot,
        old_mib - 1_024,
        slab_b,
        old_pool,
        card_used_at_cap,
        slab_ceiling,
        ring_slabs,
    ) orelse return error.TestUnexpectedResult;
    try std.testing.expect(shrunk < old_slabs);
    try std.testing.expectEqual(
        @as(?u32, 0),
        ServeAdapter.computeEffectiveResizeSlabs(
            old_slabs,
            max_hot,
            0,
            slab_b,
            old_pool,
            card_used_at_cap,
            slab_ceiling,
            ring_slabs,
        ),
    );
}

test {
    _ = serve_prefix;
}
