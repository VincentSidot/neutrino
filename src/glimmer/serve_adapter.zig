//! Stateful serving adapter for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! Wraps `GlimmerEngine` + optional `DFlashBridge` (`W = 1..16` lossless
//! speculative decoding) with:
//! - Longest-matching-prefix KV reuse (with SWA-2048 ring-wrap safety guard)
//! - Greedy GPU-argmax fast path + pluggable `SampleHook` (reusing `DecodePolicy`
//!   for stochastic sampling, Leviathan exact rejection sampling, JSON schema mask,
//!   and top-k Shannon entropy)
//! - ATEM `to=self` `thinking_budget_tokens` enforcement (cleanly injecting
//!   `<|eom|><|start|>assistant to=user<|message|>` when the budget is reached)
//! - Cooperative `cancel_flag` polling and lock-free `ProgressHook` (`MetricsStore`).

const std = @import("std");
const cuda = @import("cuda");
const dflash = @import("dflash");
const l3_cache = @import("l3_cache");
const cfg_mod = @import("config.zig");
const engine_mod = @import("engine.zig");
const chat_mod = @import("chat.zig");
const dflash_mod = @import("dflash_decode.zig");
const disk_cache_mod = @import("disk_cache.zig");
/// Host-RAM shared rules and pinned prefix KV cache (`#196`, `#206`).
pub const prefix_cache = @import("prefix_cache.zig");

const Allocator = std.mem.Allocator;
const GlimmerEngine = engine_mod.GlimmerEngine;
const DFlashBridge = dflash_mod.DFlashBridge;

/// Stack-resident draft proposal distribution for exact Leviathan verification.
pub const DraftDist = dflash_mod.DraftDist;
/// Minimum shared ATEM rules/tools prefix length in tokens before auto-snapshotting (`#196`).
pub const min_shared_prefix_tokens: u32 = 1000;

/// Reclamation counters returned by `ServeAdapter.evictNamespace` (`#199`, `#206`).
pub const EvictStats = prefix_cache.EvictStats;
/// Generalized dynamic host-RAM prefix cache (`shared_rules` + `pinned`, `#196`, `#206`).
pub const SharedPrefixCache = prefix_cache.SharedPrefixCache;

/// Errors returned by `ServeAdapter`.
pub const Error = error{
    EmptyPrompt,
    ContextExceeded,
    CallbackFailed,
    OutOfMemory,
} || engine_mod.Error || dflash_mod.Error;

const shared_hooks = dflash.serve_hooks;
/// Result of one host-side sampling call (`dflash.serve_hooks`, `#162`).
pub const SampleOutcome = shared_hooks.SampleOutcome;
/// Result of verifying one speculative draft proposal against target logits (`#162`).
pub const VerifyOutcome = shared_hooks.VerifyOutcome;
/// Pluggable host-side token sampler, logit mask, and Leviathan verifier hook (`#162`).
pub const SampleHook = shared_hooks.SampleHook;
/// Live request progress callbacks forwarded into `MetricsStore` (`#162`).
pub const ProgressHook = shared_hooks.ProgressHook;
/// Flow-control signal returned by `TokenSink.onTokenFn` (`#162`).
pub const TokenAction = shared_hooks.TokenAction;
/// Callback invoked immediately for every accepted/generated token ID (`#162`).
pub const TokenSink = shared_hooks.TokenSink;

/// Combined GPU VRAM breakdown including optional DFlash-2 drafter & tap buffers.
pub const AdapterVramBreakdown = struct {
    engine: cfg_mod.VramBreakdown = .{},
    dflash_bytes: u64 = 0,
    total_bytes: u64 = 0,

    /// Total GPU VRAM owned by the adapter in MiB.
    pub fn totalMiB(self: AdapterVramBreakdown) f64 {
        return @as(f64, @floatFromInt(self.total_bytes)) / (1024.0 * 1024.0);
    }
};

/// Parameters for one `ServeAdapter.generate` call.
pub const GenerateRequest = struct {
    max_tokens: u32 = 4096,
    special: chat_mod.SpecialIds = .{},
    is_greedy: bool = true,
    temperature: f32 = 1.0,
    sampling_seed: u64 = 0,
    sampler: ?SampleHook = null,
    /// Optional cooperative cancellation flag polled across prefill chunks and decode rounds.
    cancel_flag: ?*const std.atomic.Value(bool) = null,
    /// Optional cap on private `to=self` reasoning tokens before forcing `to=user`.
    thinking_budget_tokens: ?u32 = null,
    /// Pre-encoded `<|eom|><|start|>assistant to=user<|message|>` tokens injected on budget exhaustion.
    force_user_channel_tokens: []const u32 = &.{},
    /// Set `true` when the prompt already ended with ` to=user<|message|>` (`reasoning_effort == .off`).
    starts_in_user_channel: bool = false,
    /// When `true`, computes top-k Shannon entropy on step 0 even in greedy mode.
    include_entropy: bool = false,
    /// Enables DFlash-2 speculative decoding when a drafter is loaded.
    use_dflash: bool = true,
    /// Optional upper bound on DFlash-2 verification block width (`1..16`).
    max_draft_width: u32 = 16,
    /// When `true` and `max_draft_width > 8`, starts at `W=8` (`34 ms` verify) and promotes to
    /// `max_draft_width` (`16`) automatically on high-acceptance streaks (`>= 6` accepted, `#157`).
    adaptive_draft_width: bool = true,
    /// Optional flattened `[n_img_tokens * hidden_size]` FP32 normalized visual embeddings (`#154`).
    image_embeds: ?[]const f32 = null,
    /// Per-image `<|patch|>` token counts matching `image_embeds` for prefix-local vision hashing (`#193`).
    image_token_counts: []const usize = &.{},
    /// Placeholder token ID replaced with `image_embeds` (`200_092` = `<|patch|>`).
    image_token_id: u32 = 200_092,
    /// Optional live progress hook forwarded into `MetricsStore`.
    progress: ?ProgressHook = null,
    /// Optional L3 disk cache namespace hash (`0` = default, `#161`).
    cache_namespace_hash: u64 = 0,
    /// When `true`, skips persisting this turn's KV snapshot to L3 NVMe (`#161`).
    cache_ephemeral: bool = false,
    /// Marks persisted L3 NVMe snapshots as pinned (`#161`).
    cache_pinned: bool = false,
    /// Hard opt-out of L3 NVMe reads/writes while preserving VRAM/L2 RAM prefix reuse (`#160`).
    no_disk_cache: bool = false,
    /// Optional L3 `KeyRing` key ID (`#160`).
    kv_key_id: ?[]const u8 = null,
    /// Leading fixed ATEM rules/tools prefix length in tokens for shared-prefix snapshotting (`#196`).
    shared_prefix_len: u32 = 0,
};

/// Timing, acceptance, and entropy statistics returned by `ServeAdapter.generate`.
pub const GenerateResult = struct {
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    thinking_tokens: u32 = 0,
    ttft_ms: f64 = 0.0,
    prompt_per_second: f64 = 0.0,
    decode_ms: f64 = 0.0,
    tok_per_sec: f64 = 0.0,
    dflash_drafted: u32 = 0,
    dflash_accepted: u32 = 0,
    dflash_rounds: u32 = 0,
    dflash_draft_ms: f64 = 0.0,
    dflash_verify_ms: f64 = 0.0,
    dflash_ingest_ms: f64 = 0.0,
    hit_length: bool = false,
    first_step_entropy: ?f32 = null,
    mean_entropy: ?f32 = null,
};

/// Stack-only ATEM channel tracker identifying `to=self` private reasoning spans
/// and enforcing `thinking_budget_tokens` (`0` heap allocations).
pub const GlimmerThinkingTracker = struct {
    special: chat_mod.SpecialIds,
    budget: ?u32,
    in_header: bool,
    in_thinking: bool = false,
    budget_triggered: bool = false,
    thinking_tokens: u32 = 0,
    hdr_buf: [64]u8 = undefined,
    hdr_len: usize = 0,

    /// Initializes the tracker (`starts_in_user_channel = true` skips initial header parsing).
    pub fn init(special: chat_mod.SpecialIds, budget: ?u32, starts_in_user_channel: bool) GlimmerThinkingTracker {
        return .{
            .special = special,
            .budget = budget,
            .in_header = !starts_in_user_channel,
        };
    }

    /// Updates channel state for committed token `tid` with raw decoded bytes `piece`.
    pub fn onToken(self: *GlimmerThinkingTracker, tid: u32, piece: []const u8) void {
        if (tid == self.special.eom or tid == self.special.start) {
            self.in_thinking = false;
            self.in_header = true;
            self.hdr_len = 0;
            return;
        }
        if (tid == self.special.eot or tid == self.special.eos) {
            self.in_thinking = false;
            self.in_header = false;
            self.hdr_len = 0;
            return;
        }
        if (tid == self.special.message) {
            if (self.in_header) {
                const hdr = self.hdr_buf[0..self.hdr_len];
                self.in_thinking = std.mem.find(u8, hdr, "to=self") != null;
                self.in_header = false;
                self.hdr_len = 0;
            }
            return;
        }
        if (self.in_header) {
            const avail = self.hdr_buf.len - self.hdr_len;
            const take = @min(avail, piece.len);
            if (take > 0) {
                @memcpy(self.hdr_buf[self.hdr_len..][0..take], piece[0..take]);
                self.hdr_len += take;
            }
        } else if (self.in_thinking) {
            self.thinking_tokens += 1;
        }
    }

    /// True when private `to=self` reasoning has reached `thinking_budget_tokens`.
    pub fn shouldForceClose(self: *const GlimmerThinkingTracker) bool {
        const cap = self.budget orelse return false;
        if (self.budget_triggered or !self.in_thinking) return false;
        return self.thinking_tokens >= cap;
    }

    /// Marks the forced `to=user` switch as complete.
    pub fn onForcedClose(self: *GlimmerThinkingTracker) void {
        self.in_thinking = false;
        self.in_header = false;
        self.hdr_len = 0;
        self.budget_triggered = true;
    }
};

const EntropyAccumulator = shared_hooks.EntropyAccumulator;

/// Computes longest common prefix length between two token ID slices (`l3_cache`, `#167`).
pub fn commonPrefixLen(a: []const u32, b: []const u32) u32 {
    return @intCast(l3_cache.longestCommonPrefix(a, b));
}

/// Stateful serving adapter combining `GlimmerEngine`, optional `DFlashBridge`, and prefix KV reuse.
pub const ServeAdapter = struct {
    gpa: Allocator,
    io: std.Io,
    eng: GlimmerEngine,
    dflash: ?DFlashBridge = null,
    disk_cache: ?*disk_cache_mod.DiskCache = null,
    shared_prefixes: SharedPrefixCache = .{},
    cached_tokens: std.ArrayList(u32) = .empty,
    /// Vision hash of all images held in `cached_tokens` (`0` = text-only, `#193`).
    cached_vision_hash: u64 = 0,
    /// Cumulative image boundaries held in `cached_tokens` for safe live rollback (`#193`).
    cached_boundaries: std.ArrayList(l3_cache.ImageBoundary) = .empty,
    cached_image_token_id: u32 = 200_092,
    /// Namespace/pin metadata for the currently live GPU KV branch (`#199`).
    live_namespace_hash: u64 = 0,
    live_pinned: bool = false,
    live_ephemeral: bool = false,
    /// Lazily allocated `[vocab_size]f32` staging buffer for host sampling / Leviathan verify / entropy.
    host_logits: ?[]f32 = null,

    /// Loads `GlimmerEngine` and optionally attaches `DFlashBridge` from `dflash_path`.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        gguf_path: []const u8,
        engine_cfg: cfg_mod.EngineConfig,
        dflash_path: ?[]const u8,
        dflash_residency_hook: ?cuda.transfer.ResourceHook,
    ) Error!ServeAdapter {
        var eng = try GlimmerEngine.init(gpa, io, gguf_path, engine_cfg);
        errdefer eng.deinit();

        var df: ?DFlashBridge = null;
        if (dflash_path) |dp| {
            df = try DFlashBridge.init(gpa, io, &eng, dp, engine_cfg.vram_ceiling_bytes, dflash_residency_hook);
        }

        return .{
            .gpa = gpa,
            .io = io,
            .eng = eng,
            .dflash = df,
        };
    }

    /// Releases GPU engines, host logit scratch, L3 disk cache, and cached prefix tokens.
    pub fn deinit(self: *ServeAdapter) void {
        if (self.disk_cache) |dc| {
            dc.deinit();
            self.disk_cache = null;
        }
        self.shared_prefixes.deinit(self.gpa);
        if (self.host_logits) |hl| {
            self.gpa.free(hl);
            self.host_logits = null;
        }
        self.cached_tokens.deinit(self.gpa);
        self.cached_boundaries.deinit(self.gpa);
        if (self.dflash) |*df| df.deinit();
        self.eng.deinit();
        self.* = undefined;
    }

    /// Attaches an L3 NVMe KV snapshot store under `<dir_path>/glimmer/` (`#161`).
    pub fn attachDiskCache(self: *ServeAdapter, dir_path: []const u8, max_bytes: u64) disk_cache_mod.Error!void {
        return self.attachDiskCacheWithKeyRing(dir_path, max_bytes, null);
    }

    /// Attaches an L3 NVMe KV snapshot store bound to an optional daemon `KeyRing` (`#160`).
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
            .max_ctx = self.eng.max_ctx,
            .swa_ring_cap = self.eng.swa_ring_cap,
            .key_ring = key_ring,
        });
    }

    /// Clears prefix cache state, resets KV cursors to `0`, and reclaims any
    /// dynamically grown Full-KV VRAM back down to `initial_kv_cap`.
    pub fn resetCache(self: *ServeAdapter) void {
        self.cached_tokens.clearRetainingCapacity();
        self.cached_vision_hash = 0;
        self.cached_boundaries.clearRetainingCapacity();
        self.live_namespace_hash = 0;
        self.live_pinned = false;
        self.live_ephemeral = false;
        self.eng.reset();
        self.eng.reclaimKvToInitial() catch |err| {
            std.log.scoped(.glimmer).warn("reclaimKvToInitial failed: {t}", .{err});
        };
        if (self.dflash) |*df| df.reset();
    }

    /// Evicts all host-RAM prefix snapshots AND the live GPU KV branch belonging to `ns_hash`
    /// (`ns_hash == 0` is a no-op so shared rules are never touched, `#199`, `#206`).
    pub fn evictNamespace(self: *ServeAdapter, ns_hash: u64) EvictStats {
        if (ns_hash == 0) return .{};
        var ev = self.shared_prefixes.evictNamespace(self.gpa, ns_hash);
        if (self.cached_tokens.items.len > 0 and self.live_namespace_hash == ns_hash) {
            const n_toks = self.cached_tokens.items.len;
            self.resetCache();
            ev.entries_freed += 1;
            ev.tokens_freed += n_toks;
            ev.bytes_freed += n_toks * @sizeOf(u32);
        }
        return ev;
    }

    /// Updates `pinned` on all host-RAM snapshots and the live GPU branch belonging to `ns_hash`,
    /// snapshotting the live GPU branch into RAM when pinning (`#206`, RAM-only, 0 disk bytes).
    pub fn pinNamespace(self: *ServeAdapter, ns_hash: u64, pinned: bool) u32 {
        if (ns_hash == 0) return 0;
        var upd = self.shared_prefixes.pinNamespace(ns_hash, pinned);
        if (self.cached_tokens.items.len > 0 and self.live_namespace_hash == ns_hash) {
            self.live_pinned = pinned;
            upd += 1;
            if (pinned and !self.live_ephemeral and !self.shared_prefixes.contains(self.cached_tokens.items, self.cached_vision_hash)) {
                self.archiveLivePinnedRam();
            }
        }
        return upd;
    }

    fn archiveLivePinnedRam(self: *ServeAdapter) void {
        if (self.live_ephemeral or self.cached_tokens.items.len == 0) return;
        if (self.shared_prefixes.contains(self.cached_tokens.items, self.cached_vision_hash)) return;
        const snap_val = self.saveKvSnapshot(self.gpa) catch |err| {
            std.log.scoped(.glimmer).warn("Glimmer archiveLivePinnedRam saveKvSnapshot failed: {t}", .{err});
            return;
        };
        var snap = snap_val;
        self.shared_prefixes.putPinned(
            self.gpa,
            self.cached_tokens.items,
            self.cached_vision_hash,
            self.cached_boundaries.items,
            snap,
            self.live_namespace_hash,
        ) catch |err| {
            snap.deinit(self.gpa);
            std.log.scoped(.glimmer).warn("Glimmer archiveLivePinnedRam putPinned failed: {t}", .{err});
        };
    }

    fn trimCachedVisionToPrefix(
        self: *ServeAdapter,
        prompt_tokens: []const u32,
        req_vis_query: l3_cache.VisionPrefixQuery,
        prefix_len: u32,
    ) void {
        const k_keep = req_vis_query.countPrefixImageTokens(prompt_tokens, prefix_len) orelse 0;
        var b_keep: usize = 0;
        for (self.cached_boundaries.items) |b| {
            if (b.image_tokens <= k_keep) b_keep += 1 else break;
        }
        self.cached_boundaries.items.len = b_keep;
        self.cached_vision_hash = if (b_keep > 0)
            self.cached_boundaries.items[b_keep - 1].hash
        else if (k_keep == 0)
            0
        else
            req_vis_query.expectedHashForPrefix(prompt_tokens, prefix_len) orelse 0;
    }

    fn recoverCancelledPrefill(self: *ServeAdapter, prefix_len: u32, max_written_pos: u32, use_df: bool) void {
        self.eng.stream.synchronize() catch |err| {
            std.log.scoped(.glimmer).warn("Glimmer cancel recovery stream sync failed: {t}", .{err});
        };
        if (prefix_len > 0 and
            prefix_len <= self.cached_tokens.items.len and
            engine_mod.isSwaPrefixIntact(max_written_pos, prefix_len, self.eng.cfg.sliding_window, self.eng.swa_ring_cap))
        {
            self.eng.rollback(prefix_len) catch |err| {
                std.log.scoped(.glimmer).warn("Glimmer cancel recovery rollback failed: {t}", .{err});
                self.resetCache();
                return;
            };
            if (self.dflash) |*df| {
                if (use_df and df.isPrefixIntact(prefix_len)) {
                    df.rollbackKv(prefix_len) catch |err| {
                        std.log.scoped(.glimmer).warn("Glimmer cancel recovery DFlash rollback failed: {t}", .{err});
                        df.reset();
                    };
                } else {
                    df.reset();
                }
            }
            self.cached_tokens.items.len = prefix_len;
            return;
        }
        self.resetCache();
    }

    /// Snapshots the live GPU KV cache into host RAM for fast multi-session / agent-fork restore.
    pub fn saveKvSnapshot(self: *ServeAdapter, gpa: Allocator) Error!engine_mod.KvSnapshot {
        return self.eng.saveKvSnapshot(gpa);
    }

    /// Restores a host-RAM KV snapshot and its matching cached token prefix into GPU VRAM.
    pub fn restoreKvSnapshot(self: *ServeAdapter, snap: *const engine_mod.KvSnapshot, tokens: []const u32) Error!void {
        return self.restoreKvSnapshotWithVision(snap, tokens, 0, &.{});
    }

    /// Restores a host-RAM KV snapshot along with its prefix vision hash & boundaries (`#193`).
    pub fn restoreKvSnapshotWithVision(
        self: *ServeAdapter,
        snap: *const engine_mod.KvSnapshot,
        tokens: []const u32,
        vision_hash: u64,
        boundaries: []const l3_cache.ImageBoundary,
    ) Error!void {
        try self.eng.restoreKvSnapshot(snap);
        self.cached_tokens.clearRetainingCapacity();
        try self.cached_tokens.appendSlice(self.gpa, tokens);
        self.cached_vision_hash = vision_hash;
        self.cached_boundaries.clearRetainingCapacity();
        try self.cached_boundaries.appendSlice(self.gpa, boundaries);
        if (self.dflash) |*df| df.reset();
    }

    /// Number of prompt/decode tokens currently resident in the live KV cache.
    pub fn cachedTokenCount(self: *const ServeAdapter) usize {
        return self.cached_tokens.items.len;
    }

    /// Active DFlash-2 draft block width (`block_size - 1`, e.g. `15`) or `0` if disabled.
    pub fn draftDepth(self: *const ServeAdapter) u32 {
        if (self.dflash) |*df| return df.blockSize() - 1;
        return 0;
    }

    /// Detailed VRAM footprint across target engine and optional DFlash-2 drafter.
    pub fn vramBreakdown(self: *const ServeAdapter) AdapterVramBreakdown {
        const e = self.eng.vramBreakdown();
        const df_b: u64 = if (self.dflash) |*df| df.totalVramBytes() else 0;
        return .{
            .engine = e,
            .dflash_bytes = df_b,
            .total_bytes = e.total_bytes + df_b,
        };
    }

    /// Runs prefix-cached delta prefill followed by `W = 1` or DFlash-2 `W = 1..16`
    /// streaming decode over `prompt_tokens`.
    pub fn generate(
        self: *ServeAdapter,
        prompt_tokens: []const u32,
        req: GenerateRequest,
        sink: ?TokenSink,
    ) Error!GenerateResult {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (prompt_tokens.len > self.eng.max_ctx) return error.ContextExceeded;

        const t_start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const use_df = (self.dflash != null) and req.use_dflash;

        const row_bytes: usize = @as(usize, self.eng.cfg.hidden_size) * @sizeOf(f32);
        const req_bounds = if (req.image_embeds) |em|
            try l3_cache.vision_prefix.buildBoundariesFromBytes(self.gpa, std.mem.sliceAsBytes(em), row_bytes, req.image_token_counts)
        else
            &[_]l3_cache.ImageBoundary{};
        defer if (req_bounds.len > 0) self.gpa.free(req_bounds);
        const req_vis_query: l3_cache.VisionPrefixQuery = .{
            .image_token_id = req.image_token_id,
            .boundaries = req_bounds,
        };
        const live_vis_query: l3_cache.VisionPrefixQuery = .{
            .image_token_id = self.cached_image_token_id,
            .boundaries = self.cached_boundaries.items,
            .legacy_exact_hash = if (self.cached_boundaries.items.len == 0) self.cached_vision_hash else 0,
        };

        // Pre-overwrite guard: preserve live pinned branch in host RAM (0 disk bytes) before any
        // rollback, L3/RAM restore, reset, or in-place extension (`#206`).
        if (self.live_pinned and !self.live_ephemeral and self.cached_tokens.items.len > 0 and
            !self.shared_prefixes.contains(self.cached_tokens.items, self.cached_vision_hash))
        {
            self.archiveLivePinnedRam();
        }

        // 1. Prefix KV reuse: pick longest match across live rollback, host-RAM SharedPrefixCache (#196, #206),
        //    and L3 NVMe DiskCache (#161, #160, #193).
        const PrefixSource = enum { none, live, shared_ram, l3_disk };
        var prefix_len: u32 = 0;
        var source: PrefixSource = .none;
        if (self.cached_tokens.items.len > 0 and prompt_tokens.len > 1) {
            const cand: u32 = @intCast(l3_cache.vision_prefix.longestValidRollbackPrefix(
                self.cached_tokens.items,
                live_vis_query,
                prompt_tokens,
                req_vis_query,
            ));
            const target_ok = self.eng.isPrefixIntact(cand);
            const df_ok = if (use_df) self.dflash.?.isPrefixIntact(cand) else true;
            if (cand > 0 and target_ok and df_ok) {
                prefix_len = cand;
                source = .live;
            }
        }

        const shared_match = if (prompt_tokens.len > 1)
            self.shared_prefixes.findBestMatchWithRollback(prompt_tokens, req_vis_query, self.eng.cfg.sliding_window, self.eng.swa_ring_cap)
        else
            null;
        if (shared_match) |sm| {
            if (sm.prefix_len > prefix_len) {
                prefix_len = sm.prefix_len;
                source = .shared_ram;
            }
        }

        // Check L3 NVMe checkpoint store if a strictly longer prefix is persisted on disk (`#161`, `#160`, `#193`).
        if (!req.no_disk_cache and prompt_tokens.len > 1) {
            if (self.disk_cache) |dc| {
                if (dc.store.findBestPrefixIndexWithQuery(prompt_tokens, req_vis_query, req.kv_key_id)) |l3_idx| {
                    if (dc.store.entries.items[l3_idx].tokens.len > prefix_len) {
                        const l3_toks: u32 = @intCast(dc.store.entries.items[l3_idx].tokens.len);
                        if (req.progress) |p| p.onRestore(0, l3_toks);
                        if (dc.findBestPrefixAndLoadWithQuery(self.gpa, prompt_tokens, req_vis_query, req.kv_key_id)) |maybe_snap| {
                            if (maybe_snap) |loaded_val| {
                                var loaded = loaded_val;
                                defer loaded.deinit(self.gpa);
                                const k_loaded = req_vis_query.countPrefixImageTokens(prompt_tokens, loaded.tokens.len) orelse 0;
                                var loaded_b_count: usize = 0;
                                for (req_bounds) |b| {
                                    if (b.image_tokens <= k_loaded) loaded_b_count += 1 else break;
                                }
                                if (self.restoreKvSnapshotWithVision(&loaded.kv, loaded.tokens, loaded.vision_hash, req_bounds[0..loaded_b_count])) {
                                    prefix_len = @intCast(loaded.tokens.len);
                                    source = .l3_disk;
                                    self.live_namespace_hash = loaded.namespace_hash;
                                    self.live_pinned = loaded.pinned;
                                    self.live_ephemeral = false;
                                    if (req.progress) |p| p.onRestore(prefix_len, prefix_len);
                                } else |err| {
                                    std.log.scoped(.glimmer).warn("L3 restoreKvSnapshot failed: {t}", .{err});
                                }
                            }
                        } else |err| {
                            std.log.scoped(.glimmer).warn("L3 findBestPrefixAndLoad failed: {t}", .{err});
                        }
                    }
                }
            }
        }

        switch (source) {
            .l3_disk => {},
            .shared_ram => {
                const sm = shared_match.?;
                if (req.progress) |p| p.onRestore(0, prefix_len);
                try self.restoreKvSnapshotWithVision(&sm.entry.kv, sm.entry.tokens, sm.entry.vision_hash, sm.entry.boundaries);
                if (prefix_len < sm.entry.tokens.len) {
                    try self.eng.rollback(prefix_len);
                    self.cached_tokens.items.len = prefix_len;
                    self.trimCachedVisionToPrefix(prompt_tokens, req_vis_query, prefix_len);
                }
                self.live_namespace_hash = sm.entry.namespace_hash;
                self.live_pinned = sm.entry.pinned;
                self.live_ephemeral = false;
                if (req.progress) |p| p.onRestore(prefix_len, prefix_len);
            },
            .live => {
                try self.eng.rollback(prefix_len);
                if (self.dflash) |*df| {
                    if (use_df) try df.rollbackKv(prefix_len) else df.reset();
                }
                if (prefix_len < self.cached_tokens.items.len) {
                    self.cached_tokens.items.len = prefix_len;
                    self.trimCachedVisionToPrefix(prompt_tokens, req_vis_query, prefix_len);
                }
            },
            .none => self.resetCache(),
        }

        var pin_ram = req.cache_pinned and !req.cache_ephemeral;
        var persist_l3 = !req.no_disk_cache and !req.cache_ephemeral and self.disk_cache != null;
        defer {
            const toks = self.cached_tokens.items;
            if ((pin_ram or persist_l3) and !self.live_ephemeral and toks.len > 0) {
                const want_ram = pin_ram and !self.shared_prefixes.contains(toks, self.cached_vision_hash);
                var want_l3 = false;
                if (persist_l3) {
                    if (self.disk_cache) |dc| {
                        var kres = dc.store.resolveKey(req.kv_key_id);
                        defer kres.wipe();
                        const key_ok = (kres != .skip_missing_key and kres != .skip_require_key);
                        want_l3 = key_ok and
                            toks.len >= disk_cache_mod.default_min_persist_tokens and
                            !dc.containsForKeyWithVision(toks, self.cached_vision_hash, req.kv_key_id);
                    }
                }
                if (want_ram or want_l3) {
                    const save_n: u32 = @intCast(toks.len);
                    if (want_l3) if (req.progress) |p| p.onSave(0, save_n);
                    if (self.saveKvSnapshot(self.gpa)) |snap_val| {
                        var snap = snap_val;
                        var snap_owned = true;
                        defer if (snap_owned) snap.deinit(self.gpa);
                        if (want_l3) {
                            if (self.disk_cache) |dc| {
                                _ = dc.saveForKeyWithVision(toks, self.cached_vision_hash, req.cache_namespace_hash, req.cache_pinned, req.kv_key_id, &snap) catch |err| {
                                    std.log.scoped(.glimmer).warn("Glimmer L3 save failed ({d} tok): {t}", .{ toks.len, err });
                                };
                            }
                            if (req.progress) |p| p.onSave(save_n, save_n);
                        }
                        if (want_ram) {
                            if (self.shared_prefixes.putPinned(self.gpa, toks, self.cached_vision_hash, self.cached_boundaries.items, snap, req.cache_namespace_hash)) {
                                snap_owned = false;
                            } else |err| {
                                std.log.scoped(.glimmer).warn("Glimmer SharedPrefixCache putPinned failed: {t}", .{err});
                            }
                        }
                    } else |err| {
                        std.log.scoped(.glimmer).warn("Glimmer exit saveKvSnapshot failed: {t}", .{err});
                    }
                }
            }
        }
        errdefer {
            pin_ram = false;
            persist_l3 = false;
        }

        const delta_tokens = prompt_tokens[prefix_len..];
        const total_new: u32 = @intCast(delta_tokens.len);
        if (req.progress) |p| p.onPrefillStart(total_new, prefix_len);

        // 2. Chunked delta prefill (+ full-context tap ingestion for DFlash-2 + optional visual embeddings).
        var prefill_last: engine_mod.DecodeResult = undefined;
        var cursor: u32 = 0;
        var img_cursor: usize = if (prefix_len > 0) (req_vis_query.countPrefixImageTokens(prompt_tokens, prefix_len) orelse 0) else 0;
        const ext_opt: ?engine_mod.ExtEmbeds = if (req.image_embeds) |em| .{
            .image_token_id = req.image_token_id,
            .embeds = em,
            .cursor = &img_cursor,
        } else null;
        const shared_snap_target: ?u32 = blk: {
            const s = req.shared_prefix_len;
            if (req.cache_ephemeral or s < min_shared_prefix_tokens or s >= prompt_tokens.len or prefix_len >= s) break :blk null;
            // Skip redundant #196 split on rules-only pinned request so only ONE pinned snapshot
            // (owned by `req.cache_namespace_hash`) is created (`#206`).
            if (req.cache_pinned and prompt_tokens.len - s <= 8) break :blk null;
            if (req_vis_query.expectedHashForPrefix(prompt_tokens, s) == null) break :blk null;
            break :blk s;
        };

        {
            self.eng.active_cancel_flag = req.cancel_flag;
            defer self.eng.active_cancel_flag = null;
            while (cursor < total_new) {
                if (isCancelled(req.cancel_flag)) {
                    persist_l3 = false;
                    pin_ram = false;
                    self.recoverCancelledPrefill(prefix_len, prefix_len + cursor, use_df);
                    return .{
                        .prompt_tokens = @intCast(prompt_tokens.len),
                        .cached_tokens = prefix_len,
                    };
                }
                const start_pos: u32 = prefix_len + cursor;
                var take: u32 = @min(self.eng.max_batch_rows, total_new - cursor);
                if (shared_snap_target) |s_target| {
                    if (start_pos < s_target and start_pos + take > s_target) {
                        take = s_target - start_pos;
                    }
                }
                const is_last = (cursor + take == total_new);
                const taps_ptr: ?cuda.DevicePtr = if (use_df) self.dflash.?.taps_dev else null;

                const chunk = delta_tokens[cursor .. cursor + take];
                const maybe_res = self.eng.prefillChunkWithEmbeds(chunk, start_pos, is_last, taps_ptr, ext_opt) catch |err| switch (err) {
                    error.Cancelled => {
                        persist_l3 = false;
                        pin_ram = false;
                        self.recoverCancelledPrefill(prefix_len, start_pos + take, use_df);
                        return .{
                            .prompt_tokens = @intCast(prompt_tokens.len),
                            .cached_tokens = prefix_len,
                        };
                    },
                    else => |e| return e,
                };
                if (use_df) {
                    try self.dflash.?.ingestTaps(take, start_pos);
                }
                try self.cached_tokens.appendSlice(self.gpa, chunk);
                cursor += take;

                if (req.progress) |p| p.onPrefillChunk(cursor, total_new);
                if (maybe_res) |r| prefill_last = r;

                // Auto-snapshot shared fixed ATEM rules/tools prefix at S (`namespace_hash = 0`, `#196`).
                if (shared_snap_target) |s_target| {
                    if (prefix_len + cursor == s_target) {
                        const s_toks = prompt_tokens[0..s_target];
                        const s_vis_hash = req_vis_query.expectedHashForPrefix(prompt_tokens, s_target) orelse 0;
                        const s_k = req_vis_query.countPrefixImageTokens(prompt_tokens, s_target) orelse 0;
                        var s_b_count: usize = 0;
                        for (req_bounds) |b| {
                            if (b.image_tokens <= s_k) s_b_count += 1 else break;
                        }
                        const want_ram = !self.shared_prefixes.contains(s_toks, s_vis_hash);
                        const want_l3 = !req.no_disk_cache and if (self.disk_cache) |dc|
                            !dc.containsForKeyWithVision(s_toks, s_vis_hash, req.kv_key_id)
                        else
                            false;
                        if (want_ram or want_l3) {
                            const t_snap0 = std.Io.Clock.awake.now(self.io).nanoseconds;
                            if (self.saveKvSnapshot(self.gpa)) |snap_val| {
                                var snap = snap_val;
                                var snap_owned = true;
                                defer if (snap_owned) snap.deinit(self.gpa);
                                if (want_l3) {
                                    if (self.disk_cache) |dc| {
                                        _ = dc.saveForKeyWithFlags(
                                            s_toks,
                                            s_vis_hash,
                                            0,
                                            false,
                                            l3_cache.checkpoint_store.flag_shared_prefix,
                                            req.kv_key_id,
                                            &snap,
                                        ) catch |err| {
                                            std.log.scoped(.glimmer).warn("Glimmer L3 shared-prefix save failed ({d} tok): {t}", .{ s_target, err });
                                        };
                                    }
                                }
                                if (want_ram) {
                                    if (self.shared_prefixes.putSharedRules(self.gpa, s_toks, s_vis_hash, req_bounds[0..s_b_count], snap)) {
                                        snap_owned = false;
                                    } else |err| {
                                        std.log.scoped(.glimmer).warn("Glimmer SharedPrefixCache putSharedRules failed: {t}", .{err});
                                    }
                                }
                                const snap_ms = @as(f64, @floatFromInt(@max(@as(i96, 0), std.Io.Clock.awake.now(self.io).nanoseconds - t_snap0))) / 1e6;
                                std.log.scoped(.glimmer).info("shared rules prefix snapshotted: {d} tokens in {d:.1} ms", .{ s_target, snap_ms });
                            } else |err| {
                                std.log.scoped(.glimmer).warn("Glimmer shared-prefix saveKvSnapshot failed: {t}", .{err});
                            }
                        }
                    }
                }
            }
        }
        self.cached_vision_hash = req_vis_query.fullHash();
        self.cached_image_token_id = req.image_token_id;
        self.cached_boundaries.clearRetainingCapacity();
        try self.cached_boundaries.appendSlice(self.gpa, req_bounds);
        self.live_namespace_hash = req.cache_namespace_hash;
        self.live_pinned = req.cache_pinned;
        self.live_ephemeral = req.cache_ephemeral;

        const t_prefill_done = std.Io.Clock.awake.now(self.io).nanoseconds;
        const ttft_ms = @as(f64, @floatFromInt(t_prefill_done - t_start)) / 1.0e6;
        const prompt_tps = if (ttft_ms > 0.0) @as(f64, @floatFromInt(total_new)) * 1000.0 / ttft_ms else 0.0;

        var res: GenerateResult = .{
            .prompt_tokens = @intCast(prompt_tokens.len),
            .cached_tokens = prefix_len,
            .ttft_ms = ttft_ms,
            .prompt_per_second = prompt_tps,
        };
        if (isCancelled(req.cancel_flag)) {
            persist_l3 = false;
            pin_ram = false;
            return res;
        }
        if (req.max_tokens == 0) return res;

        var tracker = GlimmerThinkingTracker.init(req.special, req.thinking_budget_tokens, req.starts_in_user_channel);
        var ent: EntropyAccumulator = .{};

        // 3. Step-0 token selection from prefill's final-token logits.
        const step0_tok = try self.selectTokenFromRow(0, prefill_last.next_token, self.eng.seq_len, req, &tracker, &ent, req.include_entropy);
        if (isStopTok(step0_tok, req.special)) return res;

        var anchor_tok = step0_tok;
        const prev_t0 = tracker.in_thinking;
        _ = (try self.commitEmittedToken(anchor_tok, req, &tracker, &res, sink, prev_t0)) orelse return res;

        if (req.progress) |p| p.onDecodeStart();
        const t_decode_start = std.Io.Clock.awake.now(self.io).nanoseconds;

        // 4. Autoregressive W=1 or DFlash-2 W=1..16 decode loop.
        var cur_draft_w: u32 = if (req.adaptive_draft_width and req.max_draft_width > 8) 8 else req.max_draft_width;
        var stopped = false;
        while (!stopped and res.completion_tokens < req.max_tokens) {
            if (isCancelled(req.cancel_flag)) {
                persist_l3 = false;
                pin_ram = false;
                break;
            }
            if (self.eng.seq_len >= self.eng.max_ctx) {
                res.hit_length = true;
                break;
            }

            // Enforce `thinking_budget_tokens` cleanly by injecting `to=user<|message|>`.
            if (tracker.shouldForceClose()) {
                const injected = try self.injectForceUserChannel(anchor_tok, use_df, req, &tracker, &ent, &res, sink);
                anchor_tok = injected orelse {
                    stopped = true;
                    break;
                };
                continue;
            }

            const pos = self.eng.seq_len;
            const rem_toks = req.max_tokens - res.completion_tokens;
            const rem_ctx = self.eng.max_ctx - pos;
            const can_spec = use_df and self.canSpeculateStep(req, tracker.in_thinking);

            if (can_spec) {
                const df = &self.dflash.?;
                const target_w = if (req.adaptive_draft_width) cur_draft_w else req.max_draft_width;
                const max_w = @min(df.blockSize(), @min(@max(target_w, 1), @min(rem_toks, rem_ctx)));
                if (max_w >= 2) {
                    const step_res = try self.stepDFlashRound(anchor_tok, pos, max_w, req, &tracker, &ent, &res, sink);
                    if (req.adaptive_draft_width and req.max_draft_width > 8) {
                        if (cur_draft_w <= 8 and step_res.accepted >= 5) {
                            cur_draft_w = req.max_draft_width;
                        } else if (cur_draft_w > 8 and step_res.accepted < 4) {
                            cur_draft_w = 8;
                        }
                    }
                    if (step_res.next_anchor) |na| {
                        anchor_tok = na;
                    } else {
                        stopped = true;
                    }
                    continue;
                }
            }

            // Plain W=1 decode step (also feeds 1 tap into DFlash-2 when attached).
            const taps_ptr: ?cuda.DevicePtr = if (use_df) self.dflash.?.taps_dev else null;
            const dres = try self.eng.forwardDecode(anchor_tok, pos, taps_ptr);
            if (use_df) {
                try self.dflash.?.ingestTaps(1, pos);
            }
            try self.cached_tokens.append(self.gpa, anchor_tok);

            const next_tok = try self.selectTokenFromRow(0, dres.next_token, pos + 1, req, &tracker, &ent, false);
            if (isStopTok(next_tok, req.special)) {
                stopped = true;
                break;
            }
            const prev_th = tracker.in_thinking;
            anchor_tok = try self.commitEmittedToken(next_tok, req, &tracker, &res, sink, prev_th) orelse {
                stopped = true;
                break;
            };
        }

        if (!stopped and res.completion_tokens >= req.max_tokens) {
            res.hit_length = true;
        }

        const t_decode_end = std.Io.Clock.awake.now(self.io).nanoseconds;
        res.decode_ms = @as(f64, @floatFromInt(t_decode_end - t_decode_start)) / 1.0e6;
        res.thinking_tokens = tracker.thinking_tokens;
        res.first_step_entropy = ent.first;
        res.mean_entropy = ent.mean();
        if (res.decode_ms > 0.0 and res.completion_tokens > 1) {
            res.tok_per_sec = @as(f64, @floatFromInt(res.completion_tokens - 1)) * 1000.0 / res.decode_ms;
        }
        return res;
    }

    const RoundOutcome = struct {
        next_anchor: ?u32,
        accepted: u32 = 0,
    };

    fn stepDFlashRound(
        self: *ServeAdapter,
        anchor_tok: u32,
        pos: u32,
        width: u32,
        req: GenerateRequest,
        tracker: *GlimmerThinkingTracker,
        ent: *EntropyAccumulator,
        res: *GenerateResult,
        sink: ?TokenSink,
    ) Error!RoundOutcome {
        const df = &self.dflash.?;
        const n_drafts: u32 = width - 1;
        var uniforms_buf: [32]f32 = @splat(0.5);
        const uniforms = uniforms_buf[0..@min(n_drafts, 32)];
        if (!req.is_greedy) {
            dflash_mod.fillDeterministicUniforms(req.sampling_seed, pos, uniforms);
        }

        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        var draft_out = try df.draftBlock(&self.eng, anchor_tok, n_drafts, req.is_greedy, req.temperature, uniforms);
        defer draft_out.deinit(self.gpa);
        const t1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        res.dflash_draft_ms += @as(f64, @floatFromInt(t1 - t0)) / 1.0e6;

        var block_ids: [32]u32 = undefined;
        block_ids[0] = anchor_tok;
        for (0..n_drafts) |i| {
            block_ids[1 + i] = draft_out.linear_tokens[i];
        }

        const t2 = std.Io.Clock.awake.now(self.io).nanoseconds;
        const bres = try self.eng.forwardBlock(block_ids[0..width], pos, df.taps_dev);
        const t3 = std.Io.Clock.awake.now(self.io).nanoseconds;
        res.dflash_verify_ms += @as(f64, @floatFromInt(t3 - t2)) / 1.0e6;
        res.dflash_rounds += 1;
        res.dflash_drafted += n_drafts;

        const top_k: usize = df.topK();
        var accepted: u32 = 0;
        var bonus_tok: u32 = 0;
        var rejected = false;
        var early_stop = false;

        for (0..n_drafts) |i| {
            const draft_tok = block_ids[1 + i];
            const row_idx: u32 = @intCast(i);
            const verify_pos: usize = @as(usize, pos) + i;

            const use_host_verify = !req.is_greedy or
                (req.sampler != null and (req.sampler.?.needsHostLogits(tracker.in_thinking) or req.sampler.?.blocksTop1(bres.next_tokens[i], tracker.in_thinking)));

            var accepted_this = false;
            var resolved_tok: u32 = bres.next_tokens[i];
            if (!use_host_verify) {
                accepted_this = (resolved_tok == draft_tok);
            } else if (req.sampler) |sh| {
                const hl = try self.ensureHostLogits();
                try self.eng.copyLogitsToHost(row_idx, hl);
                const dist = dflash_mod.buildDraftDist(&draft_out, i, top_k);
                const vo = sh.verifyDraftFull(&dist, hl, verify_pos, tracker.in_thinking);
                ent.record(vo.entropy);
                accepted_this = vo.accepted;
                resolved_tok = vo.token;
            } else {
                accepted_this = (resolved_tok == draft_tok);
            }

            if (accepted_this) {
                accepted += 1;
                res.dflash_accepted += 1;
                if (isStopTok(draft_tok, req.special)) {
                    early_stop = true;
                    break;
                }
                const prev_th = tracker.in_thinking;
                if (try self.commitEmittedToken(draft_tok, req, tracker, res, sink, prev_th) == null) {
                    early_stop = true;
                    break;
                }
                if (res.completion_tokens >= req.max_tokens or tracker.shouldForceClose()) {
                    // Stop extending this block; draft_tok becomes next anchor if budget/continue needed.
                    // Note: draft_tok is already processed in block_ids[1 + i], so commit up through i (0..1+i)
                    // and break with next_anchor = null only when max_tokens reached.
                    if (res.completion_tokens >= req.max_tokens) {
                        early_stop = true;
                        break;
                    }
                    // Budget hit on draft_tok: stop accepting further drafts, keep draft_tok as anchor to inject!
                    const n_keep: u32 = @intCast(i + 1); // block_ids[0..i+1] excludes draft_tok so injectForceUserChannel processes it cleanly
                    try self.eng.rollback(pos + n_keep);
                    try df.ingestTaps(n_keep, pos);
                    try self.cached_tokens.appendSlice(self.gpa, block_ids[0..n_keep]);
                    return .{ .next_anchor = draft_tok };
                }
                if (req.sampler) |sh| {
                    if (sh.triggersBoundary(draft_tok, prev_th, tracker.in_thinking)) {
                        // Commit up through `draft_tok`'s parent (so `draft_tok` runs next step under new mask state).
                        const n_keep: u32 = @intCast(i + 1);
                        try self.eng.rollback(pos + n_keep);
                        try df.ingestTaps(n_keep, pos);
                        try self.cached_tokens.appendSlice(self.gpa, block_ids[0..n_keep]);
                        return .{ .next_anchor = draft_tok };
                    }
                }
            } else {
                bonus_tok = resolved_tok;
                rejected = true;
                break;
            }
        }

        if (early_stop) {
            const n_commit: u32 = accepted; // block_ids[0..accepted] (exclude stop token itself)
            const keep = @max(n_commit, 1);
            try self.eng.rollback(pos + keep);
            try df.ingestTaps(keep, pos);
            try self.cached_tokens.appendSlice(self.gpa, block_ids[0..keep]);
            return .{ .next_anchor = null };
        }

        // All `n_drafts` accepted: select the free bonus token from final row `width - 1`.
        if (!rejected) {
            const last_row: u32 = width - 1;
            bonus_tok = try self.selectTokenFromRow(
                last_row,
                bres.next_tokens[last_row],
                @as(usize, pos) + last_row,
                req,
                tracker,
                ent,
                false,
            );
        }

        // Commit `block_ids[0 .. accepted + 1]` (anchor + accepted drafts) into target KV + DFlash-2 KV.
        const n_committed: u32 = accepted + 1;
        try self.eng.rollback(pos + n_committed);
        const ti0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        try df.ingestTaps(n_committed, pos);
        const ti1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        res.dflash_ingest_ms += @as(f64, @floatFromInt(ti1 - ti0)) / 1.0e6;
        try self.cached_tokens.appendSlice(self.gpa, block_ids[0..n_committed]);

        if (isStopTok(bonus_tok, req.special)) {
            return .{ .next_anchor = null };
        }
        const prev_th = tracker.in_thinking;
        const committed_bonus = try self.commitEmittedToken(bonus_tok, req, tracker, res, sink, prev_th);
        return .{ .next_anchor = committed_bonus, .accepted = accepted };
    }

    fn injectForceUserChannel(
        self: *ServeAdapter,
        pending_anchor: u32,
        use_df: bool,
        req: GenerateRequest,
        tracker: *GlimmerThinkingTracker,
        ent: *EntropyAccumulator,
        res: *GenerateResult,
        sink: ?TokenSink,
    ) Error!?u32 {
        var seq_buf: [32]u32 = undefined;
        var seq_len: usize = 0;
        seq_buf[seq_len] = pending_anchor;
        seq_len += 1;

        const force_toks: []const u32 = if (req.force_user_channel_tokens.len > 0)
            req.force_user_channel_tokens
        else
            &[_]u32{req.special.eom};

        for (force_toks) |ft| {
            if (seq_len >= seq_buf.len) break;
            if (self.eng.seq_len + @as(u32, @intCast(seq_len)) >= self.eng.max_ctx) {
                res.hit_length = true;
                return null;
            }
            seq_buf[seq_len] = ft;
            seq_len += 1;
            if (sink) |s| {
                if ((try s.onToken(ft)) == .stop) return null;
            }
        }
        tracker.onForcedClose();

        const start_pos = self.eng.seq_len;
        const taps_ptr: ?cuda.DevicePtr = if (use_df) self.dflash.?.taps_dev else null;
        const chunk = seq_buf[0..seq_len];
        const maybe_last = try self.eng.prefillChunk(chunk, start_pos, true, taps_ptr);
        if (use_df) {
            try self.dflash.?.ingestTaps(@intCast(seq_len), start_pos);
        }
        try self.cached_tokens.appendSlice(self.gpa, chunk);

        const last_res = maybe_last orelse return null;
        const next_tok = try self.selectTokenFromRow(0, last_res.next_token, self.eng.seq_len, req, tracker, ent, false);
        if (isStopTok(next_tok, req.special)) return null;
        const prev_th = tracker.in_thinking;
        return try self.commitEmittedToken(next_tok, req, tracker, res, sink, prev_th);
    }

    fn selectTokenFromRow(
        self: *ServeAdapter,
        row: u32,
        gpu_top1: u32,
        pos: usize,
        req: GenerateRequest,
        tracker: *const GlimmerThinkingTracker,
        ent: *EntropyAccumulator,
        force_entropy: bool,
    ) Error!u32 {
        const need_host = !req.is_greedy or
            force_entropy or
            (req.sampler != null and (req.sampler.?.needsHostLogits(tracker.in_thinking) or req.sampler.?.blocksTop1(gpu_top1, tracker.in_thinking)));
        if (!need_host) return gpu_top1;

        const hl = try self.ensureHostLogits();
        try self.eng.copyLogitsToHost(row, hl);
        if (req.sampler) |sh| {
            const out = sh.sample(hl, pos, tracker.in_thinking);
            ent.record(out.entropy);
            return out.token;
        }
        return gpu_top1;
    }

    fn commitEmittedToken(
        _: *ServeAdapter,
        tid: u32,
        req: GenerateRequest,
        tracker: *GlimmerThinkingTracker,
        res: *GenerateResult,
        sink: ?TokenSink,
        prev_thinking: bool,
    ) Error!?u32 {
        const piece = if (req.sampler) |sh| sh.piece(tid) else "";
        tracker.onToken(tid, piece);
        if (req.sampler) |sh| sh.onCommitted(tid, prev_thinking);
        res.completion_tokens += 1;
        if (req.progress) |p| p.onDecodeToken(res.completion_tokens);
        if (sink) |s| {
            if ((try s.onToken(tid)) == .stop) return null;
        }
        return tid;
    }

    fn canSpeculateStep(_: *const ServeAdapter, req: GenerateRequest, in_thinking: bool) bool {
        if (req.sampler) |sh| {
            if (sh.needsHostLogits(in_thinking) and req.is_greedy) return false;
        }
        return true;
    }

    fn ensureHostLogits(self: *ServeAdapter) Error![]f32 {
        if (self.host_logits) |hl| return hl;
        const hl = try self.gpa.alloc(f32, self.eng.cfg.vocab_size);
        self.host_logits = hl;
        return hl;
    }
};

fn isStopTok(tid: u32, special: chat_mod.SpecialIds) bool {
    return tid == special.eot or tid == special.eos;
}

fn isCancelled(flag: ?*const std.atomic.Value(bool)) bool {
    if (flag) |f| return f.load(.acquire);
    return false;
}

// ============================================================================
// Unit Tests (CPU-Only)
// ============================================================================

test "commonPrefixLen and SWA ring prefix intactness boundaries" {
    const a = [_]u32{ 200_000, 10, 20, 30, 40 };
    const b = [_]u32{ 200_000, 10, 20, 99, 40 };
    try std.testing.expectEqual(@as(u32, 3), commonPrefixLen(&a, &b));
    try std.testing.expectEqual(@as(u32, 5), commonPrefixLen(&a, &a));
    try std.testing.expectEqual(@as(u32, 0), commonPrefixLen(&a, &[_]u32{1}));

    // SWA-2048 with ring_cap = 2048 + 64 = 2112:
    // - Short context (< 2112): rolling back to any prefix is intact.
    try std.testing.expect(engine_mod.isSwaPrefixIntact(1800, 100, 2048, 2112));
    // - DFlash-2 rollback by W <= 16 at long context (5000 -> 4985): always intact.
    try std.testing.expect(engine_mod.isSwaPrefixIntact(5000, 4985, 2048, 2112));
    // - Deep rewind past ring wrap (3000 -> 1000): overwritten -> must reset!
    try std.testing.expect(!engine_mod.isSwaPrefixIntact(3000, 1000, 2048, 2112));
    // - Boundary: prev=2512, prefix=2448 -> oldest_needed=400, 400+2112=2512 -> intact; 2513 -> overwritten.
    try std.testing.expect(engine_mod.isSwaPrefixIntact(2512, 2448, 2048, 2112));
    try std.testing.expect(!engine_mod.isSwaPrefixIntact(2513, 2448, 2048, 2112));
}

test "GlimmerThinkingTracker tracks ATEM to=self spans and enforces thinking_budget_tokens" {
    const sp: chat_mod.SpecialIds = .{};
    var tr = GlimmerThinkingTracker.init(sp, 3, false);

    // Header: ` to=self<|message|>`
    tr.onToken(1, " to");
    tr.onToken(2, "=self");
    try std.testing.expect(!tr.in_thinking);
    tr.onToken(sp.message, "<|message|>");
    try std.testing.expect(tr.in_thinking);
    try std.testing.expect(!tr.shouldForceClose());

    // 3 reasoning tokens hit budget == 3
    tr.onToken(10, "step");
    tr.onToken(11, " one");
    try std.testing.expect(!tr.shouldForceClose());
    tr.onToken(12, " two");
    try std.testing.expectEqual(@as(u32, 3), tr.thinking_tokens);
    try std.testing.expect(tr.shouldForceClose());

    // Forced close transitions cleanly out of thinking
    tr.onForcedClose();
    try std.testing.expect(!tr.in_thinking);
    try std.testing.expect(!tr.shouldForceClose());

    // User channel tokens do not increment thinking_tokens
    tr.onToken(20, "Answer");
    try std.testing.expectEqual(@as(u32, 3), tr.thinking_tokens);
}

test {
    _ = prefix_cache;
}
