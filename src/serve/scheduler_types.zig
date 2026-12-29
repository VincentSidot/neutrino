//! Public and internal data structures for `ContinuousScheduler` (`#89`).

const std = @import("std");
const cuda = @import("cuda");
const l3_cache = @import("l3_cache");
const weights = @import("weights");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const decode_policy = @import("decode_policy.zig");
const page_cache = @import("page_cache.zig");
const disk_cache = @import("disk_cache.zig");
const elastic_moe = @import("elastic_moe.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const common = @import("common.zig");
const mm_vision = @import("mm_vision.zig");
const later = @import("later.zig");
const loop_detector = @import("loop_detector.zig");
const progress = @import("progress.zig");

const Allocator = std.mem.Allocator;

/// Errors returned by `ContinuousScheduler`.
pub const Error = error{
    PagedModeRequired,
    OutOfPages,
    RequestNotFound,
    SessionNotFound,
    SessionBusy,
    EmptyMerge,
    VisionNotConfigured,
    ImageCountMismatch,
} || disk_cache.Error || elastic_moe.Error || common.Error || vision.encoder.Error || later.Error;

/// Opaque unique identifier assigned to each persistent branchable session (`#28`).
pub const SessionId = u64;

/// Read-only inspection snapshot of a persistent branchable session (`#28`).
pub const SessionInfo = struct {
    id: SessionId,
    parent_id: ?SessionId,
    token_count: usize,
    kv_pos: usize,
    total_pages: usize,
    shared_pages: usize,
    private_pages: usize,
    resident_slot: ?u32,
    busy: bool,
};

/// Result of `ContinuousScheduler.forkSession` (`~75 us` VRAM CoW or host-RAM fallback).
pub const ForkResult = struct {
    id: SessionId,
    parent_id: SessionId,
    token_count: usize,
    shared_pages: usize,
    private_pages: usize,
    fork_us: f64,
    in_vram: bool,
};

/// Result of `ContinuousScheduler.mergeSessions` (Longest-Branch CoW + Fast Delta Replay).
pub const MergeResult = struct {
    id: SessionId,
    base_session_id: SessionId,
    token_count: usize,
    reused_tokens: usize,
    replayed_tokens: usize,
    merge_ms: f64,
};

/// Configuration for initializing a `ContinuousScheduler`.
pub const Config = struct {
    /// Path to Shard 1 of the Qwen4 GGUF (`...-00001-of-00002.gguf` or single-file GGUF).
    model_path: []const u8,
    /// Optional explicit path to the host PLE GGUF shard (`--ple-path`).
    ple_path: ?[]const u8 = null,
    /// Optional advertised model identifier (`--model-name`; defaults to GGUF `general.name`).
    model_name: ?[]const u8 = null,
    /// Host PLE Shard 2 backend (`mmap`, `prefetch`, or `direct_uring`).
    ple_mode: weights.ple.Mode = .mmap,
    /// Hard VRAM ceiling in bytes (default: 22 GiB for desktop safety).
    vram_limit: u64 = 22 << 30,
    /// Enable dynamic solo MTP (`blk.40`) when `B == 1` and `mtp_images != null`.
    enable_mtp: bool = true,
    /// Optional path to a Qwen4 DFlash-2 drafter checkpoint (`#151`/`#154`; skips `blk.40` MTP).
    dflash_path: ?[]const u8 = null,
    /// Host-RAM budget in bytes for `RadixPageCache` recurrent checkpoints (default 2 GiB; 0 disables).
    radix_checkpoint_bytes: usize = 2 << 30,
    /// Maximum tokens processed per interleaved prefill chunk (`0` = model's `prefill_rows`).
    prefill_chunk: u32 = 0,
    /// Initial MoE expert VRAM budget in MiB when built with `-Delastic-vram=true`
    /// (`0` = full 100 % resident `16,640 MiB`).
    initial_moe_vram_mib: u64 = 0,
    /// Elastic MoE cache policy when built with `-Delastic-vram=true`.
    elastic_policy: elastic_moe.Policy = .auto,
    /// Enable Hybrid GPU hot-cache + CPU AVX2 cold-expert MoE execution (`#117`).
    hybrid_cpu_moe: bool = false,
    /// Worker thread count for Hybrid CPU-MoE (`0` = default 7 physical cores, `#117`).
    hybrid_cpu_threads: usize = 0,
    /// Optional path to `mmproj-BF16.gguf` for ephemeral multimodal vision (`#67`).
    mmproj_path: ?[]const u8 = null,
    /// Compiled NVPTX/CUBIN vision kernel image (required when `mmproj_path != null`).
    vision_kernel_image: ?[:0]const u8 = null,
    /// Optional directory path for the L3 Merkle CoW disk cold store (`#68`, `null` disables).
    kv_disk_dir: ?[]const u8 = null,
    /// Maximum L3 disk cache size in bytes when `kv_disk_dir != null` (default `24 GiB`).
    kv_disk_max_bytes: u64 = 24 * (1 << 30),
    /// Optional daemon-scoped L3 `KeyRing` for encrypted `NKVE0001`/`NKSE0001` blocks (`#160`).
    kv_key_ring: ?*l3_cache.KeyRing = null,
    /// Optional daemon-owned CUDA context (`null` = create and own a private context, `#148`).
    external_context: ?cuda.Context = null,
    /// Optional daemon-owned `VramArbiter` shared with auxiliary engines (`null` = own private arbiter, `#148`).
    external_arbiter: ?*vram_arbiter.VramArbiter = null,
    /// Optional LoRA adapter path (PEFT dir or GGUF LoRA file, `#153`).
    lora_path: ?[]const u8 = null,
    /// User LoRA scale multiplier (`0.0` = identity/no-op, `1.0` = nominal, `#153`).
    lora_scale: f32 = 1.0,
    /// LoRA application mode (`auto`, `loadtime`, or `runtime`, `#153`).
    lora_mode: weights.lora.ApplyMode = .auto,
    /// Optional byte-level weight-loading progress hook (`#188`).
    load_progress: ?weights.arena.ByteProgressHook = null,
};

/// Opaque unique identifier assigned to each submitted request.
pub const RequestId = u64;

/// Lifecycle state of a request managed by `ContinuousScheduler`.
pub const RequestStatus = enum {
    queued,
    prefilling,
    decoding,
    swapped,
    finished,
    cancelled,
};

/// Read-only snapshot of a request's status, statistics, and generated token IDs.
pub const RequestInfo = struct {
    id: RequestId,
    status: RequestStatus,
    stats: common.GenerateStats,
    generated_tokens: []const u32,
};

/// Resource utilization snapshot of the scheduler's page pool, radix cache, and VRAM.
pub const PoolStats = struct {
    total_pages: u32,
    used_pages: u32,
    free_pages: u32,
    radix_cached_pages: u32,
    radix_checkpoint_bytes: usize,
    active_slots: u32,
    max_slots: u32,
    vram_used_mib: u64,
    vram_total_mib: u64,
};

/// Combined L2 (host-RAM `RadixPageCache`) + L3 (NVMe `DiskCache`) telemetry (`#68`, `#69`).
pub const CacheStats = struct {
    radix: page_cache.RadixStats,
    disk: disk_cache.Stats,
};

/// Pages and bytes reclaimed across L2 + L3 by `evictCacheNamespace` (`#69`).
pub const CacheEvictResult = struct {
    ram_pages_freed: u32 = 0,
    ram_checkpoints_freed: u32 = 0,
    ram_bytes_freed: usize = 0,
    disk_bytes_freed: u64 = 0,
};

/// Nodes and disk blocks updated across L2 + L3 by `pinCacheNamespace` (`#69`).
pub const CachePinResult = struct {
    ram_nodes_updated: u32 = 0,
    disk_blocks_updated: u32 = 0,
};

/// Work completed during a single `ContinuousScheduler.step()` iteration.
pub const StepSummary = struct {
    did_work: bool = false,
    prefilled_tokens: u32 = 0,
    decoded_clients: u32 = 0,
    decoded_tokens: u32 = 0,
    used_mtp: bool = false,
    active_slots: u32 = 0,
    queued: u32 = 0,
    swapped: u32 = 0,
    finished: u32 = 0,
};

/// Active request state tracked internally by `Scheduler`.
pub const Request = struct {
    id: RequestId,
    status: RequestStatus,
    opts: common.GenerateOptions,
    sink: ?common.DeltaSink,
    /// Optional per-request lifecycle progress tracker (`#188`).
    progress: ?*progress.RequestProgress = null,
    /// Full token history: `tokens[0 .. prompt_len]` is the prompt; generated
    /// tokens are appended as decoding progresses.
    tokens: std.ArrayList(u32) = .empty,
    prompt_len: usize,
    /// Number of tokens already processed into KV / GDN state (`0 .. tokens.len`).
    pos: usize = 0,
    /// Token waiting to be fed into the next decode step (starts as `prompt[prompt_len - 1]`).
    pending_token: u32 = 0,
    /// Assigned VRAM sequence slot (`0 .. max_slots - 1`), or `null` when queued/swapped/finished.
    slot: ?u32 = null,
    /// Logical-to-physical page table owned (retained in `PagePool`) by this request.
    pages: std.ArrayList(u32) = .empty,
    /// Number of leading pages already uploaded to `main_gpu`'s device page table for `slot`.
    uploaded_pages: usize = 0,
    /// Deepest page-aligned position already inserted into `RadixPageCache` by this request.
    last_checkpoint_pos: usize = 0,
    /// Number of complete `1,024`-token L3 Merkle segments already persisted for this request (`#68`).
    last_disk_seg: usize = 0,
    /// Deepest L3 segment index where a `.nsnp` snapshot was persisted for this request (`#68`).
    last_disk_snap_seg: usize = 0,
    /// Host-RAM recurrent snapshot held while `status == .swapped`.
    swapped_snap: ?page_cache.RecurrentSnapshot = null,
    /// Optional persistent session (`#28`) that owns this request's lineage.
    session_id: ?SessionId = null,
    /// Unified per-request sampler, tool-name mask (`#70`), & JSON-schema mask (`#143`).
    policy: decode_policy.DecodePolicy,
    stream_dec: tokenizer.StreamDecoder = .{},
    stop_matcher: common.StopMatcher,
    /// Mid-generation thinking state & optional soft `</think>` token budget (`#110`).
    thinking: common.ThinkingBudget = .{},
    /// Running top-k logit entropy accumulator (`#110`).
    entropy_sum: f64 = 0.0,
    entropy_steps: u32 = 0,
    /// Most recent host-side step logit entropy for hybrid loop detection (`#156`).
    last_step_entropy: ?f32 = null,
    /// Zero-alloc streaming repetition-loop detector (`#156`).
    loop_det: loop_detector.LoopDetector = .{},
    /// Training-free LaTER remaining latent steps + continuous soft embeddings (`#99`).
    latent_remaining: u32 = 0,
    latent_embd: []f32 = &.{},
    latent_ple: []f32 = &.{},
    /// Timing & stats.
    t_submit: std.Io.Timestamp,
    t_decode_start: ?std.Io.Timestamp = null,
    stats: common.GenerateStats = .{},
    /// Multimodal prompt images + precomputed 3D M-RoPE coords & decode delta (`#67`).
    images: []mm_vision.PromptImage = &.{},
    mrope_pos: [][3]u32 = &.{},
    rope_delta: u32 = 0,
    /// Radix cache key sequence for multimodal prompts (`0x8000_0000 | hash(img, rel)` at image
    /// positions so distinct images never alias `<|image_pad|>`, while identical images get
    /// 100 % exact prefix cache hits before, during, and after the image). Empty for text-only.
    cache_tokens: std.ArrayList(u32) = .empty,

    /// Releases all heap allocations and physical KV pages retained by this request.
    pub fn deinit(self: *Request, gpa: Allocator, pool: *page_cache.PagePool) void {
        if (self.latent_embd.len > 0) gpa.free(self.latent_embd);
        if (self.latent_ple.len > 0) gpa.free(self.latent_ple);
        self.cache_tokens.deinit(gpa);
        for (self.images) |*img| img.deinit(gpa);
        if (self.images.len > 0) gpa.free(self.images);
        if (self.mrope_pos.len > 0) gpa.free(self.mrope_pos);
        for (self.pages.items) |p| pool.release(p);
        self.pages.deinit(gpa);
        if (self.swapped_snap) |*snap| snap.deinit(gpa);
        self.tokens.deinit(gpa);
        self.stop_matcher.deinit(gpa);
    }

    /// Returns the collision-free radix cache key prefix of length `len`.
    pub fn cacheKeySlice(self: *const Request, len: usize) []const u32 {
        if (self.cache_tokens.items.len > 0) return self.cache_tokens.items[0..len];
        return self.tokens.items[0..len];
    }

    /// Returns the tokens generated so far beyond `prompt_len`.
    pub fn generatedSlice(self: *const Request) []const u32 {
        if (self.tokens.items.len <= self.prompt_len) return &.{};
        return self.tokens.items[self.prompt_len..];
    }

    /// Records one host-side top-k logit Shannon entropy observation (nats, `#110`).
    pub fn recordEntropy(self: *Request, h: f32) void {
        if (!std.math.isFinite(h)) return;
        self.last_step_entropy = h;
        if (self.stats.first_step_entropy == null and self.stats.completion_tokens == 0) {
            self.stats.first_step_entropy = h;
        }
        self.entropy_sum += @as(f64, h);
        self.entropy_steps += 1;
        self.stats.mean_entropy = @floatCast(self.entropy_sum / @as(f64, @floatFromInt(self.entropy_steps)));
    }
};

/// Persistent branchable session state (`#28`, `#70`).
pub const Session = struct {
    id: SessionId,
    parent_id: ?SessionId,
    /// Full exact token history of this branch.
    tokens: std.ArrayList(u32) = .empty,
    /// Number of leading tokens already committed into KV/GDN state (`<= tokens.items.len`).
    kv_pos: usize = 0,
    /// Retained physical pages covering `0 .. kv_pos - 1`.
    pages: std.ArrayList(u32) = .empty,
    /// Warm VRAM slot holding this session's recurrent state while idle, or `null` if parked.
    resident_slot: ?u32 = null,
    /// Parked host-RAM recurrent snapshot (present when `resident_slot == null` and `kv_pos > 0`).
    snapshot: ?page_cache.RecurrentSnapshot = null,
    /// True while a request submitted via `submitOnSession` is actively running on this session.
    busy: bool = false,
    /// Multimodal images, M-RoPE coordinates, decode delta, and collision-free cache keys (`#70`).
    images: std.ArrayList(mm_vision.PromptImage) = .empty,
    mrope_pos: std.ArrayList([3]u32) = .empty,
    rope_delta: u32 = 0,
    cache_tokens: std.ArrayList(u32) = .empty,

    /// Releases all heap allocations and physical KV pages retained by this session.
    pub fn deinit(self: *Session, gpa: Allocator, pool: *page_cache.PagePool) void {
        for (self.images.items) |*im| im.deinit(gpa);
        self.images.deinit(gpa);
        self.mrope_pos.deinit(gpa);
        self.cache_tokens.deinit(gpa);
        for (self.pages.items) |p| pool.release(p);
        self.pages.deinit(gpa);
        if (self.snapshot) |*snap| snap.deinit(gpa);
        self.tokens.deinit(gpa);
    }

    /// Returns the collision-free radix cache key prefix of length `len`.
    pub fn cacheKeySlice(self: *const Session, len: usize) []const u32 {
        if (self.cache_tokens.items.len >= len and self.cache_tokens.items.len > 0) {
            return self.cache_tokens.items[0..len];
        }
        return self.tokens.items[0..len];
    }
};

/// Internal summary counts of active slots and request statuses.
pub const StateCounts = struct {
    active_slots: u32 = 0,
    queued: u32 = 0,
    prefilling: u32 = 0,
    decoding: u32 = 0,
    swapped: u32 = 0,
    finished: u32 = 0,
};

test "scheduler generic per_slot_states and kv_full_buffers match Qwen4 layout" {
    const layout = @import("spec.zig").qwen4.main_model.layout;
    try std.testing.expect(layout.per_slot_states.len >= 71);
    try std.testing.expectEqual(@as(usize, 10), layout.kv_full_buffers.len);
    var ssm_ring_count: usize = 0;
    for (layout.per_slot_states) |s| {
        if (s.uses_solo_ring) {
            try std.testing.expectEqual(@as(usize, 32 * 128 * 128 * 4), s.slot_bytes);
            ssm_ring_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 30), ssm_ring_count);
}

test "scheduler Request tracks first_step_entropy, mean_entropy, and thinking budget (#110)" {
    const io = std.testing.io;
    var req: Request = .{
        .id = 1,
        .status = .decoding,
        .opts = .{ .reasoning_effort = .high, .thinking_budget_tokens = 2 },
        .sink = null,
        .prompt_len = 3,
        .policy = .{ .samp = @import("sampler.zig").Sampler.init(1), .params = .{} },
        .stop_matcher = common.StopMatcher.init(&.{}),
        .thinking = common.ThinkingBudget.init(.high, 2, &.{ 1, 2, 151667 }, 151667, 151668),
        .t_submit = std.Io.Timestamp.now(io, .awake),
    };

    req.recordEntropy(1.2);
    try std.testing.expect(@abs(req.stats.first_step_entropy.? - 1.2) < 1e-5);
    try std.testing.expect(@abs(req.stats.mean_entropy.? - 1.2) < 1e-5);
    req.stats.completion_tokens = 1;

    req.recordEntropy(0.4);
    try std.testing.expect(@abs(req.stats.first_step_entropy.? - 1.2) < 1e-5);
    try std.testing.expect(@abs(req.stats.mean_entropy.? - 0.8) < 1e-5);

    req.recordEntropy(std.math.nan(f32));
    try std.testing.expect(@abs(req.stats.mean_entropy.? - 0.8) < 1e-5);

    try std.testing.expect(!req.thinking.shouldForceClose(151668));
    _ = req.thinking.onToken(10, 151667, 151668);
    _ = req.thinking.onToken(11, 151667, 151668);
    try std.testing.expect(req.thinking.shouldForceClose(151668));
    _ = req.thinking.onToken(151668, 151667, 151668);
    try std.testing.expect(!req.thinking.in_thinking);
    try std.testing.expect(!req.thinking.shouldForceClose(151668));
}
