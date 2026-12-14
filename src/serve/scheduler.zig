//! Iteration-level continuous batching scheduler with interleaved chunked
//! prefill, Copy-on-Write radix KV pages, slot preemption, and dynamic solo
//! MTP switching for Qwen4-35B-A3B (`#26`).
//!
//! Architecture:
//! - Manages `S = main_model.limits.max_slots` (up to `8`) concurrent VRAM
//!   sequence slots (`ssm_state`, `ssm_conv`, `ple_conv`, `idx_raw`, `kv_sink`)
//!   and a unified physical `64`-token page pool (`PagePool`, up to `16,384`
//!   pages = `1M` pooled tokens).
//! - Shares immutable full `64`-token KV & `idx_k` pages across concurrent
//!   clients via `RadixPageCache` with **0 bytes of KV duplicated** and
//!   automatic Copy-on-Write (`copyPhysicalPageAsync`) on partial tail pages.
//! - Interleaves **1 prefill chunk** (`prefill_gpu`, `flag_slot_direct`) per
//!   iteration with **1 batched decode step** (`main_gpu`, `flag_multi_client`,
//!   `B = 1..max_rows`) so long prompts never stall active streaming clients.
//! - Dynamically engages native MTP (`blk.40`) when `B == 1` with no competing
//!   requests and cleanly drains/commits `ssm_state` back to the client's slot
//!   (`~75 us` D2D) the moment a 2nd request arrives.
//! - Supports `> max_slots` concurrent requests via queueing and host-RAM
//!   recurrent checkpointing (`swapOut` / resume, `~62.5 MiB`, `~2.6 ms`).

const std = @import("std");
const cuda = @import("cuda");
const quant = @import("quant");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const spec_mod = @import("spec.zig");
const sampler = @import("sampler.zig");
const tool_mask = @import("tool_mask.zig");
const page_cache = @import("page_cache.zig");
const disk_cache = @import("disk_cache.zig");
const elastic_moe = @import("elastic_moe.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const common = @import("common.zig");
const session = common;

const PleSource = common.PleSource;
const longestCommonPrefix = common.longestCommonPrefix;
const release = common.releaseCuda;

const Allocator = std.mem.Allocator;

/// True when the default serving model is built with `-Dmax-slots > 1`
/// (paged multi-client continuous batching enabled).
pub const is_multi_client: bool = spec_mod.default.main_model.limits.max_slots > 1;
const page_size: u32 = page_cache.page_size;
const page_shift: u5 = std.math.log2_int(u32, page_size);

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
} || disk_cache.Error || elastic_moe.Error || session.Error || vision.encoder.Error;

/// One encoded image spliced into a prompt token stream (`#67`).
pub const PromptImage = struct {
    /// Start index of the image's `nx * ny` placeholder tokens in `prompt_tokens`.
    token_offset: usize,
    /// Merged visual grid width (`width / 32`).
    nx: u32,
    /// Merged visual grid height (`height / 32`).
    ny: u32,
    /// Row-major F32 embeddings `[nx * ny, d_model]`, owned by the request.
    embd: []f32,
    /// Content hash of the source RGB image (used to key `RadixPageCache` without aliasing `<|image_pad|>`).
    content_hash: u64 = 0,

    /// Number of visual tokens (`nx * ny`).
    pub fn nTokens(self: PromptImage) u32 {
        return self.nx * self.ny;
    }

    /// M-RoPE delta contributed by this image (`nx * ny - max(nx, ny)`).
    pub fn ropeDelta(self: PromptImage) u32 {
        return self.nTokens() - @max(self.nx, self.ny);
    }

    /// Release owned embeddings.
    pub fn deinit(self: *PromptImage, gpa: Allocator) void {
        gpa.free(self.embd);
        self.* = undefined;
    }

    /// Deep-clones this `PromptImage` (for persistent multimodal session fork/merge, `#70`).
    pub fn clone(self: PromptImage, gpa: Allocator) Allocator.Error!PromptImage {
        return .{
            .token_offset = self.token_offset,
            .nx = self.nx,
            .ny = self.ny,
            .embd = try gpa.dupe(f32, self.embd),
            .content_hash = self.content_hash,
        };
    }
};

/// Result of encoding raw images and splicing `<|image_pad|>` spans into tokens.
pub const MultimodalPrompt = struct {
    tokens: []u32,
    images: []PromptImage,

    /// Release both token slice and all image embeddings.
    pub fn deinit(self: *MultimodalPrompt, gpa: Allocator) void {
        for (self.images) |*img| img.deinit(gpa);
        gpa.free(self.images);
        gpa.free(self.tokens);
        self.* = undefined;
    }
};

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
    /// Host-RAM budget in bytes for `RadixPageCache` recurrent checkpoints (default 2 GiB; 0 disables).
    radix_checkpoint_bytes: usize = 2 << 30,
    /// Maximum tokens processed per interleaved prefill chunk (`0` = model's `prefill_rows`).
    prefill_chunk: u32 = 0,
    /// Initial MoE expert VRAM budget in MiB when built with `-Delastic-vram=true`
    /// (`0` = full 100 % resident `16,640 MiB`).
    initial_moe_vram_mib: u64 = 0,
    /// Elastic MoE cache policy when built with `-Delastic-vram=true`.
    elastic_policy: elastic_moe.Policy = .auto,
    /// Optional path to `mmproj-BF16.gguf` for ephemeral multimodal vision (`#67`).
    mmproj_path: ?[]const u8 = null,
    /// Compiled NVPTX/CUBIN vision kernel image (required when `mmproj_path != null`).
    vision_kernel_image: ?[:0]const u8 = null,
    /// Optional directory path for the L3 Merkle CoW disk cold store (`#68`, `null` disables).
    kv_disk_dir: ?[]const u8 = null,
    /// Maximum L3 disk cache size in bytes when `kv_disk_dir != null` (default `24 GiB`).
    kv_disk_max_bytes: u64 = 24 * (1 << 30),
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
    stats: session.GenerateStats,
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

const Request = struct {
    id: RequestId,
    status: RequestStatus,
    opts: session.GenerateOptions,
    sink: ?session.DeltaSink,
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
    /// Per-request RNG, dynamic tool-name mask (`#70`), & streaming text state.
    samp: sampler.Sampler,
    tool_mask: tool_mask.ToolMask = .{},
    stream_dec: tokenizer.StreamDecoder = .{},
    stop_matcher: session.StopMatcher,
    in_thinking: bool = false,
    /// Timing & stats.
    t_submit: std.Io.Timestamp,
    t_decode_start: ?std.Io.Timestamp = null,
    stats: session.GenerateStats = .{},
    /// Multimodal prompt images + precomputed 3D M-RoPE coords & decode delta (`#67`).
    images: []PromptImage = &.{},
    mrope_pos: [][3]u32 = &.{},
    rope_delta: u32 = 0,
    /// Radix cache key sequence for multimodal prompts (`0x8000_0000 | hash(img, rel)` at image
    /// positions so distinct images never alias `<|image_pad|>`, while identical images get
    /// 100 % exact prefix cache hits before, during, and after the image). Empty for text-only.
    cache_tokens: std.ArrayList(u32) = .empty,

    fn deinit(self: *Request, gpa: Allocator, pool: *page_cache.PagePool) void {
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

    fn cacheKeySlice(self: *const Request, len: usize) []const u32 {
        if (self.cache_tokens.items.len > 0) return self.cache_tokens.items[0..len];
        return self.tokens.items[0..len];
    }

    fn generatedSlice(self: *const Request) []const u32 {
        if (self.tokens.items.len <= self.prompt_len) return &.{};
        return self.tokens.items[self.prompt_len..];
    }
};

const CachedVisionEmbd = struct {
    hash: u64,
    nx: u32,
    ny: u32,
    embd: []f32,
    last_use: u64,

    fn byteSize(self: CachedVisionEmbd) usize {
        return self.embd.len * @sizeOf(f32);
    }
};

fn hashRgbImage(img: vision.RgbImage) u64 {
    var h = std.hash.Wyhash.init(0x7669_7369_6f6e_3637);
    const dims = [2]u32{ img.width, img.height };
    h.update(std.mem.asBytes(&dims));
    h.update(img.pixels);
    const v = h.final();
    return if (v == 0) 1 else v;
}

fn hashPromptImageFallback(im: PromptImage) u64 {
    var h = std.hash.Wyhash.init(0x656d_6264_3637_3031);
    const dims = [2]u32{ im.nx, im.ny };
    h.update(std.mem.asBytes(&dims));
    h.update(std.mem.sliceAsBytes(im.embd));
    const v = h.final();
    return if (v == 0) 1 else v;
}

/// Maps `(content_hash, rel_idx)` into a virtual `u32` token key with bit 31 set
/// (`>= 0x8000_0000`), guaranteed disjoint from all real vocabulary IDs (`< 248,320`).
fn imageCacheKey(content_hash: u64, rel_idx: u32) u32 {
    var x = content_hash ^ (@as(u64, rel_idx) *% 0x9e37_79b9_7f4a_7c15);
    x ^= x >> 30;
    x *%= 0xbf58_476d_1ce4_e5b9;
    x ^= x >> 27;
    return 0x8000_0000 | @as(u32, @truncate(x));
}

const MultimodalMeta = struct {
    mrope_pos: std.ArrayList([3]u32) = .empty,
    cache_tokens: std.ArrayList(u32) = .empty,
    rope_delta: u32 = 0,

    fn deinit(self: *MultimodalMeta, gpa: Allocator) void {
        self.mrope_pos.deinit(gpa);
        self.cache_tokens.deinit(gpa);
    }
};

fn buildMultimodalMeta(
    gpa: Allocator,
    tokens: []const u32,
    images: []const PromptImage,
    extra_cap: usize,
) Allocator.Error!MultimodalMeta {
    var out: MultimodalMeta = .{};
    errdefer out.deinit(gpa);
    if (images.len == 0) return out;

    try out.mrope_pos.ensureTotalCapacity(gpa, tokens.len + extra_cap);
    try out.cache_tokens.ensureTotalCapacity(gpa, tokens.len + extra_cap);
    try out.mrope_pos.resize(gpa, tokens.len);
    out.cache_tokens.appendSliceAssumeCapacity(tokens);

    var img_i: usize = 0;
    var rope_cursor: u32 = 0;
    var k: usize = 0;
    while (k < tokens.len) {
        if (img_i < images.len and k == images[img_i].token_offset) {
            const im = images[img_i];
            const img_h = if (im.content_hash != 0) im.content_hash else hashPromptImageFallback(im);
            const n_tok: usize = im.nTokens();
            const p0 = rope_cursor;
            for (0..n_tok) |rel| {
                const rel32: u32 = @intCast(rel);
                out.mrope_pos.items[k + rel] = .{ p0, p0 + (rel32 / im.nx), p0 + (rel32 % im.nx) };
                out.cache_tokens.items[k + rel] = imageCacheKey(img_h, rel32);
            }
            rope_cursor += @max(im.nx, im.ny);
            out.rope_delta += im.ropeDelta();
            k += n_tok;
            img_i += 1;
        } else {
            out.mrope_pos.items[k] = .{ rope_cursor, rope_cursor, rope_cursor };
            rope_cursor += 1;
            k += 1;
        }
    }
    return out;
}

const Session = struct {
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
    images: std.ArrayList(PromptImage) = .empty,
    mrope_pos: std.ArrayList([3]u32) = .empty,
    rope_delta: u32 = 0,
    cache_tokens: std.ArrayList(u32) = .empty,

    fn deinit(self: *Session, gpa: Allocator, pool: *page_cache.PagePool) void {
        for (self.images.items) |*im| im.deinit(gpa);
        self.images.deinit(gpa);
        self.mrope_pos.deinit(gpa);
        self.cache_tokens.deinit(gpa);
        for (self.pages.items) |p| pool.release(p);
        self.pages.deinit(gpa);
        if (self.snapshot) |*snap| snap.deinit(gpa);
        self.tokens.deinit(gpa);
    }

    fn cacheKeySlice(self: *const Session, len: usize) []const u32 {
        if (self.cache_tokens.items.len >= len and self.cache_tokens.items.len > 0) {
            return self.cache_tokens.items[0..len];
        }
        return self.tokens.items[0..len];
    }
};

/// Iteration-level continuous batching scheduler parameterized over any
/// comptime `ServeSpec` (`#26`, `#28`, `#30`).
pub fn Scheduler(comptime Spec: type) type {
    const main_model = Spec.main_model;
    const prefill_model = Spec.prefill_model;
    const mtp_model = Spec.draft_model;
    const main_layout = main_model.layout;
    const prefill_layout = prefill_model.layout;
    const mtp_layout = mtp_model.layout;
    const ElasticPool = elastic_moe.Pool(Spec);

    const max_rows: u32 = main_model.limits.max_rows;
    const max_slots: u32 = main_model.limits.max_slots;
    const ssm_slots: u32 = @max(max_rows, max_slots);
    const paged: bool = max_slots > 1;
    const prefill_rows: u32 = prefill_model.limits.max_rows;
    const prefill_graph_sizes: []const u32 = common.computeGraphSizes(prefill_rows, max_rows);

    const prefill_ladder = struct {
        fn snap(chunk: usize) usize {
            inline for (prefill_graph_sizes) |sz| {
                if (chunk >= sz) return sz;
            }
            return chunk;
        }
        fn isGraph(chunk: usize) bool {
            inline for (prefill_graph_sizes) |sz| {
                if (chunk == sz) return true;
            }
            return false;
        }
    };
    const hc_row_bytes: usize = Spec.hc_row_bytes;
    const ple_dim: usize = Spec.ple_dim;
    const vocab_size: usize = Spec.vocab_size;

    // Optional QSA sparse indexer paged layout constants (zeroed when `!Spec.has_idx_k`).
    const pools_per_page: u32 = if (Spec.has_idx_k) page_size / Spec.compress_ratio else 0;
    const idx_raw_ring: u32 = if (Spec.has_idx_k) blk: {
        const need = Spec.compress_ratio + max_rows;
        var cap: u32 = 128;
        while (cap < need) cap *= 2;
        break :blk cap;
    } else 0;
    const idx_raw_slot_bytes: usize = if (Spec.has_idx_k) @as(usize, idx_raw_ring) * Spec.indexer_dim * @sizeOf(f32) else 0;
    const idx_i8: bool = Spec.has_idx_k and (main_model.limits.kv_format == .q8_0 or main_model.limits.kv_format == .q4_1);
    const idx_raw_total_bytes: u64 = @as(u64, max_slots) * idx_raw_slot_bytes;
    const max_pools: u64 = if (Spec.has_idx_k) main_model.limits.max_ctx / Spec.compress_ratio else 0;
    const idx_pool_q_offset_bytes: u64 = idx_raw_total_bytes;
    const idx_pool_s_offset_bytes: u64 = idx_raw_total_bytes + max_pools * Spec.indexer_dim;
    const idx_page_scale_bytes: usize = @as(usize, pools_per_page) * @sizeOf(f32);
    const idx_page_q_bytes: usize = @as(usize, pools_per_page) * Spec.indexer_dim;
    const idx_page_f32_bytes: usize = @as(usize, pools_per_page) * Spec.indexer_dim * @sizeOf(f32);

    return struct {
        const Self = @This();

        /// Public model identifier advertised by HTTP endpoints.
        pub const model_id: []const u8 = Spec.model_id;
        /// Maximum context window supported by this scheduler's main model.
        pub const max_ctx: u32 = main_model.limits.max_ctx;
        /// Maximum prefill batch rows supported by this scheduler's companion prefill model.
        pub const max_prefill_rows: u32 = prefill_rows;
        /// True when built with `-Dmax-slots > 1`.
        pub const multi_client: bool = paged;

        gpa: Allocator,
        io: std.Io,
        /// Advertised model identifier resolved from `--model-name`, GGUF `general.name`, or `Spec.model_id`.
        model_name: []u8,
        context: cuda.Context,
        /// GGUF BPE tokenizer (public for callers encoding chat templates / prompts).
        tok: tokenizer.Tokenizer,
        ple: if (Spec.has_ple) PleSource else void,
        main_gpu: engine.Engine(main_layout),
        prefill_gpu: ?engine.Engine(prefill_layout),
        mtp_gpu: ?engine.Engine(mtp_layout),
        prev_h_dev: cuda.DevicePtr,
        catchup_graphs: [max_rows]?cuda.GraphExec,
        pool: page_cache.PagePool,
        radix: page_cache.RadixPageCache,
        /// Optional L3 NVMe Merkle CoW cold store (`--kv-disk-dir`, `#68`).
        disk_cache_store: ?*disk_cache.DiskCache = null,
        disk_schema_fp: u64 = 0,
        disk_seg_hashes_scratch: []u64,
        prefill_chunk: u32,
        vram_used_mib: u64,
        vram_total_mib: u64,

        // Active scheduler state.
        next_req_id: RequestId = 1,
        requests: std.ArrayList(Request) = .empty,
        slot_owner: [max_slots]?RequestId = @splat(null),
        decode_cursor: usize = 0,

        // Persistent branchable sessions (#28).
        next_session_id: SessionId = 1,
        sessions: std.ArrayList(Session) = .empty,
        slot_session: [max_slots]?SessionId = @splat(null),

        // Solo MTP dynamic-switching state.
        solo_mtp_req: ?RequestId = null,
        solo_mtp_pos: u32 = 0,
        solo_mtp_have_h: bool = false,
        solo_mtp_pending: u32 = 0,
        solo_mtp_pending_from_main: bool = false,
        solo_mtp_pending_toks: [max_rows]u32 = @splat(0),
        ngram_index: session.NgramIndex,

        // Reusable host scratch buffers (zero per-step allocations).
        ple_batch: if (Spec.has_ple) []f32 else void,
        ple_batch_next: if (Spec.has_ple) []f32 else void,
        prefetched_ple_req_id: RequestId = 0,
        prefetched_ple_pos: usize = 0,
        prefetched_ple_len: usize = 0,
        tok_batch: []u32,
        logits_batch: []f32,
        match_pages_scratch: []u32,
        delta_buf: std.ArrayList(u8) = .empty,

        // Optional elastic MoE expert VRAM pool (`-Delastic-vram=true`, `#22`).
        elastic_pool: if (Spec.is_moe) ?ElasticPool else void = if (Spec.is_moe) null else @as(void, {}),
        moe_log_buf: []u32 = &.{},
        // Unified auxiliary GPU VRAM residency manager (`vision`, `stt`, `tts`, `#72`).
        arbiter: vram_arbiter.VramArbiter,
        // Optional ephemeral GPU vision encoder (`--mmproj`, `#67`, 0 MiB VRAM at rest)
        // + 64 MiB host-RAM LRU cache of encoded image embeddings (0 MiB VRAM, 0 ms repeat turns).
        vision_enc: ?vision.VisionEncoder = null,
        vision_cache: std.ArrayList(CachedVisionEmbd) = .empty,
        vision_cache_bytes: usize = 0,
        vision_cache_tick: u64 = 0,
        const vision_cache_max_bytes: usize = 64 << 20;

        /// Loads model weights, optional PLE Shard 2, tokenizer, paged decode/prefill engines,
        /// optional solo draft engine, `PagePool`, and `RadixPageCache`.
        pub fn init(
            gpa: Allocator,
            io: std.Io,
            config: Config,
            main_images: []const [:0]const u8,
            mtp_images: ?[]const [:0]const u8,
            prefill_images: ?[]const [:0]const u8,
        ) Error!Self {
            if (comptime !paged) return error.PagedModeRequired;

            var diag: weights.gguf.Diagnostic = .{};
            var header = try weights.gguf.parseFile(gpa, io, .cwd(), config.model_path, &diag);
            defer header.deinit();
            try weights.verifyCompatible(&header, main_model.profile.arch, main_layout.placements, &diag);
            try weights.verifyCompatible(&header, main_model.profile.arch, main_layout.elastic_placements, &diag);

            const resolved_name = common.resolveModelId(config.model_name, &header, model_id);
            const model_name = try gpa.dupe(u8, resolved_name);
            errdefer gpa.free(model_name);

            var tok = try tokenizer.Tokenizer.fromGguf(gpa, &header);
            errdefer tok.deinit();

            var ple = if (comptime Spec.has_ple)
                try PleSource.openWithPath(gpa, io, &header, config.model_path, config.ple_path, config.ple_mode)
            else
                @as(void, {});
            errdefer if (comptime Spec.has_ple) ple.deinit(gpa, io);

            try cuda.init();
            const device = try cuda.Device.get(0);
            var context = try cuda.Context.create(device, .{});
            errdefer release(context.destroy());
            const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));

            var main_gpu = blk: {
                const main_arena = try loadArena(gpa, io, config.model_path, &header, main_layout);
                defer gpa.free(main_arena);
                break :blk try engine.Engine(main_layout).init(main_images, main_arena, .{
                    .vram_limit = config.vram_limit,
                    .mega = null,
                    .sequence = .{ .workers = sms, .lanes = 32 },
                });
            };
            errdefer main_gpu.deinit();

            var prefill_gpu: ?engine.Engine(prefill_layout) = null;
            errdefer if (prefill_gpu) |*p| p.deinit();
            if (prefill_images) |imgs| {
                if (prefill_rows > 1) {
                    prefill_gpu = try engine.Engine(prefill_layout).initSharedAllPaged(
                        main_layout,
                        imgs,
                        main_gpu.weights,
                        main_gpu.state,
                        main_gpu.host_state_dev,
                        main_gpu.page_table,
                        .{
                            .vram_limit = config.vram_limit,
                            .mega = null,
                            .sequence = .{ .workers = sms, .lanes = 32 },
                        },
                    );
                }
            }

            var use_mtp = config.enable_mtp and mtp_images != null and max_rows > 1;
            if (use_mtp) {
                common.verifyDraftCompatible(&header, main_model, mtp_model, &diag) catch |err| {
                    std.log.warn("GGUF lacks compatible blk.40 MTP tensors ({t}); disabling MTP", .{err});
                    use_mtp = false;
                };
            }
            var mtp_gpu: ?engine.Engine(mtp_layout) = null;
            errdefer if (mtp_gpu) |*m| m.deinit();

            var prev_h_dev: cuda.DevicePtr = 0;
            errdefer if (prev_h_dev != 0) release(cuda.memory.free(prev_h_dev));

            var catchup_graphs: [max_rows]?cuda.GraphExec = @splat(null);
            errdefer for (&catchup_graphs) |*slot| {
                if (slot.*) |exec| release(exec.destroy());
                slot.* = null;
            };

            if (use_mtp) {
                mtp_gpu = blk: {
                    const mtp_arena = try loadArena(gpa, io, config.model_path, &header, mtp_layout);
                    defer gpa.free(mtp_arena);
                    break :blk try engine.Engine(mtp_layout).initShared(main_layout, mtp_images.?, mtp_arena, main_gpu.weights, .{
                        .vram_limit = config.vram_limit,
                        .mega = null,
                        .sequence = .{ .workers = sms, .lanes = 32 },
                    });
                };
                prev_h_dev = try cuda.memory.alloc(hc_row_bytes);
                for (1..max_rows + 1) |r| {
                    try mtp_gpu.?.setRows(@intCast(r));
                    catchup_graphs[r - 1] = try mtp_gpu.?.captureRange(.phases, 0, mtp_model.catchup_launches);
                }
                for (1..max_rows + 1) |r| {
                    try mtp_gpu.?.setRows(@intCast(r));
                    try mtp_gpu.?.reset();
                    try mtp_gpu.?.run(.phases_graph);
                }
            }

            var pool = try page_cache.PagePool.init(gpa, main_layout.max_pages);
            errdefer pool.deinit(gpa);

            var radix = try page_cache.RadixPageCache.init(gpa, config.radix_checkpoint_bytes);
            errdefer radix.deinit(&pool);

            const max_disk_segs = @max(@as(usize, 1), main_layout.max_pages / disk_cache.segment_pages);
            const disk_seg_hashes_scratch = try gpa.alloc(u64, max_disk_segs);
            errdefer gpa.free(disk_seg_hashes_scratch);

            const disk_schema_fp = disk_cache.computeSchemaFingerprint(
                header.sha256_hex,
                @backingInt(main_model.limits.kv_format),
                quant.act.bits,
                kv_page_total_bytes,
                idx_page_total_bytes,
                disk_snap_bytes,
            );
            var disk_store: ?*disk_cache.DiskCache = null;
            errdefer if (disk_store) |dc| dc.deinit();
            if (config.kv_disk_dir) |dir_path| {
                if (config.kv_disk_max_bytes > 0 and disk_seg_bytes > 0) {
                    disk_store = try disk_cache.DiskCache.open(
                        gpa,
                        io,
                        dir_path,
                        disk_schema_fp,
                        config.kv_disk_max_bytes,
                    );
                }
            }

            const batch_cap = @max(max_rows, prefill_rows);
            const ple_batch = if (comptime Spec.has_ple) try gpa.alloc(f32, batch_cap * ple_dim) else @as(void, {});
            errdefer if (comptime Spec.has_ple) gpa.free(ple_batch);
            const ple_batch_next = if (comptime Spec.has_ple) try gpa.alloc(f32, batch_cap * ple_dim) else @as(void, {});
            errdefer if (comptime Spec.has_ple) gpa.free(ple_batch_next);
            const tok_batch = try gpa.alloc(u32, batch_cap);
            errdefer gpa.free(tok_batch);
            const logits_batch = try gpa.alloc(f32, max_rows * vocab_size);
            errdefer gpa.free(logits_batch);
            const match_pages_scratch = try gpa.alloc(u32, main_layout.max_pages);
            errdefer gpa.free(match_pages_scratch);
            var ngram_index = try session.NgramIndex.init(gpa);
            errdefer ngram_index.deinit(gpa);

            var elastic_pool: if (Spec.is_moe) ?ElasticPool else void = if (comptime Spec.is_moe) null else @as(void, {});
            errdefer if (comptime Spec.is_moe) {
                if (elastic_pool) |*ep| ep.deinit();
            };
            var moe_log_buf: []u32 = &.{};
            errdefer if (moe_log_buf.len > 0) gpa.free(moe_log_buf);
            if (comptime Spec.is_moe and ElasticPool.enabled) {
                const max_moe_mib: u64 = ElasticPool.host_mirror_bytes >> 20;
                const init_mib: u64 = if (config.initial_moe_vram_mib > 0)
                    config.initial_moe_vram_mib
                else blk: {
                    // Never exceed `vram_limit` (default 22 GiB) at startup even when desktop
                    // apps / Blender already hold several GiB of VRAM.
                    const mi = cuda.memInfo() catch break :blk max_moe_mib;
                    const limit_mib: u64 = config.vram_limit >> 20;
                    const reserve_mib: u64 = 512;
                    const used_mib: u64 = mi.used() >> 20;
                    const avail_mib: u64 = if (limit_mib > used_mib + reserve_mib)
                        limit_mib - used_mib - reserve_mib
                    else
                        0;
                    break :blk @min(max_moe_mib, avail_mib);
                };
                elastic_pool = try ElasticPool.init(
                    gpa,
                    io,
                    config.model_path,
                    &header,
                    main_gpu.weights,
                    init_mib,
                    config.elastic_policy,
                );
                moe_log_buf = try gpa.alloc(u32, ElasticPool.n_layers * max_rows * ElasticPool.top_k);
                @memset(moe_log_buf, 0);
            }

            // Pre-capture multi-client decode graphs for `B = 1..max_rows` on zeroed state.
            // Zeroed page table maps logical page 0 -> physical page 0 cleanly.
            try main_gpu.reset();
            const zero_rows: [max_rows]u32 = @splat(0);
            try main_gpu.setStepFlagsAsync(runtime.abi.Step.flag_multi_client);
            try main_gpu.writeRowPositionsAsync(&zero_rows);
            try main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&zero_rows));
            try main_gpu.writeRowsAsync("row_prev_slot", std.mem.sliceAsBytes(&zero_rows));
            for (1..max_rows + 1) |r| {
                try main_gpu.setRows(@intCast(r));
                try main_gpu.run(.phases_graph);
            }
            try main_gpu.reset();

            if (prefill_gpu) |*p| {
                const slot0 = [_]u32{0};
                try p.setStepFlagsAsync(runtime.abi.Step.flag_slot_direct);
                try p.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot0));
                inline for (prefill_graph_sizes) |sz| {
                    try p.setRows(sz);
                    try p.setPosition(0);
                    try p.run(.ops_graph);
                }
                try main_gpu.reset();
            }

            const mem_info = try cuda.memInfo();
            const clamped_chunk: u32 = if (config.prefill_chunk == 0)
                prefill_rows
            else
                @max(1, @min(config.prefill_chunk, prefill_rows));

            var arbiter = vram_arbiter.VramArbiter.init(io, config.vram_limit >> 20);
            var vision_enc: ?vision.VisionEncoder = null;
            if (config.mmproj_path) |mp| {
                if (config.vision_kernel_image) |vk| {
                    var enc = try vision.VisionEncoder.open(gpa, io, mp, vk);
                    enc.vram_ceiling_bytes = config.vram_limit;
                    arbiter.register(.vision, .{
                        .initial_state = .pinned_host,
                        .pinned_bytes = enc.weights_bytes,
                        .idle_ttl_ms = 0,
                    });
                    vision_enc = enc;
                }
            }
            errdefer if (vision_enc) |*ve| ve.deinit(gpa);

            return .{
                .gpa = gpa,
                .io = io,
                .model_name = model_name,
                .context = context,
                .tok = tok,
                .ple = ple,
                .main_gpu = main_gpu,
                .prefill_gpu = prefill_gpu,
                .mtp_gpu = mtp_gpu,
                .prev_h_dev = prev_h_dev,
                .catchup_graphs = catchup_graphs,
                .pool = pool,
                .radix = radix,
                .disk_cache_store = disk_store,
                .disk_schema_fp = disk_schema_fp,
                .disk_seg_hashes_scratch = disk_seg_hashes_scratch,
                .prefill_chunk = clamped_chunk,
                .vram_used_mib = mem_info.used() / (1 << 20),
                .vram_total_mib = mem_info.total / (1 << 20),
                .ple_batch = ple_batch,
                .ple_batch_next = ple_batch_next,
                .tok_batch = tok_batch,
                .logits_batch = logits_batch,
                .match_pages_scratch = match_pages_scratch,
                .ngram_index = ngram_index,
                .elastic_pool = elastic_pool,
                .moe_log_buf = moe_log_buf,
                .arbiter = arbiter,
                .vision_enc = vision_enc,
            };
        }

        /// Releases all requests, sessions, radix checkpoints, page pool, CUDA engines, and context.
        pub fn deinit(self: *Self) void {
            for (self.requests.items) |*req| req.deinit(self.gpa, &self.pool);
            self.requests.deinit(self.gpa);
            for (self.sessions.items) |*sess| sess.deinit(self.gpa, &self.pool);
            self.sessions.deinit(self.gpa);
            self.radix.deinit(&self.pool);
            if (self.disk_cache_store) |dc| dc.deinit();
            self.gpa.free(self.disk_seg_hashes_scratch);
            self.pool.deinit(self.gpa);
            self.delta_buf.deinit(self.gpa);
            for (self.vision_cache.items) |*c| self.gpa.free(c.embd);
            self.vision_cache.deinit(self.gpa);
            if (self.vision_enc) |*ve| ve.deinit(self.gpa);
            if (self.moe_log_buf.len > 0) self.gpa.free(self.moe_log_buf);
            if (comptime Spec.is_moe) {
                if (self.elastic_pool) |*ep| ep.deinit();
            }
            self.ngram_index.deinit(self.gpa);
            self.gpa.free(self.match_pages_scratch);
            self.gpa.free(self.logits_batch);
            self.gpa.free(self.tok_batch);
            if (comptime Spec.has_ple) {
                self.gpa.free(self.ple_batch_next);
                self.gpa.free(self.ple_batch);
            }
            for (&self.catchup_graphs) |*slot| {
                if (slot.*) |exec| release(exec.destroy());
                slot.* = null;
            }
            if (self.prev_h_dev != 0) release(cuda.memory.free(self.prev_h_dev));
            if (self.mtp_gpu) |*m| m.deinit();
            if (self.prefill_gpu) |*p| p.deinit();
            self.main_gpu.deinit();
            if (comptime Spec.has_ple) self.ple.deinit(self.gpa, self.io);
            self.tok.deinit();
            self.gpa.free(self.model_name);
            release(self.context.destroy());
            self.* = undefined;
        }

        /// True when an ephemeral `mmproj` vision encoder is loaded (`#67`).
        pub fn hasVision(self: *const Self) bool {
            return self.vision_enc != null and self.tok.image_pad_id != null;
        }

        fn lookupVisionCache(self: *Self, hash: u64) ?*CachedVisionEmbd {
            for (self.vision_cache.items) |*entry| {
                if (entry.hash == hash) {
                    self.vision_cache_tick += 1;
                    entry.last_use = self.vision_cache_tick;
                    return entry;
                }
            }
            return null;
        }

        fn insertVisionCache(self: *Self, hash: u64, nx: u32, ny: u32, embd: []const f32) void {
            const bytes = embd.len * @sizeOf(f32);
            if (bytes > vision_cache_max_bytes) return;
            if (self.lookupVisionCache(hash) != null) return;
            while (self.vision_cache_bytes + bytes > vision_cache_max_bytes and self.vision_cache.items.len > 0) {
                var oldest_i: usize = 0;
                for (self.vision_cache.items, 0..) |entry, i| {
                    if (entry.last_use < self.vision_cache.items[oldest_i].last_use) oldest_i = i;
                }
                const victim = self.vision_cache.swapRemove(oldest_i);
                self.vision_cache_bytes -= victim.byteSize();
                self.gpa.free(victim.embd);
            }
            const copy = self.gpa.dupe(f32, embd) catch return;
            self.vision_cache_tick += 1;
            self.vision_cache.append(self.gpa, .{
                .hash = hash,
                .nx = nx,
                .ny = ny,
                .embd = copy,
                .last_use = self.vision_cache_tick,
            }) catch {
                self.gpa.free(copy);
                return;
            };
            self.vision_cache_bytes += bytes;
        }

        /// Ephemerally encodes `raw_images` on GPU (checking the 64 MiB host-RAM LRU cache
        /// first so multi-turn repeats cost 0 ms / 0 VRAM borrow, borrowing elastic MoE slabs
        /// only on misses, then immediately freeing 100 % of vision VRAM) and expands each
        /// single `<|image_pad|>` marker in `prompt_tokens` into `nx * ny` placeholder tokens.
        pub fn encodeAndSpliceImages(
            self: *Self,
            prompt_tokens: []const u32,
            raw_images: []const vision.RgbImage,
        ) Error!MultimodalPrompt {
            const ve = &(self.vision_enc orelse return error.VisionNotConfigured);
            const pad_id = self.tok.image_pad_id orelse return error.VisionNotConfigured;

            // Count single `<|image_pad|>` markers before spending GPU time.
            var markers: usize = 0;
            for (prompt_tokens) |t| {
                if (t == pad_id) markers += 1;
            }
            if (markers != raw_images.len) return error.ImageCountMismatch;

            // Hash each raw image and serve already-encoded images from host-RAM LRU cache.
            const img_hashes = try self.gpa.alloc(u64, raw_images.len);
            defer self.gpa.free(img_hashes);
            const encoded = try self.gpa.alloc(vision.EncodedImage, raw_images.len);
            var enc_ready = try self.gpa.alloc(bool, raw_images.len);
            defer self.gpa.free(enc_ready);
            @memset(enc_ready, false);
            var transferred: usize = 0;
            errdefer {
                for (encoded, enc_ready, 0..) |*e, ready, idx| {
                    if (idx >= transferred and ready) e.deinit(self.gpa);
                }
                self.gpa.free(encoded);
            }

            var miss_indices: std.ArrayList(usize) = .empty;
            defer miss_indices.deinit(self.gpa);
            var miss_imgs: std.ArrayList(vision.RgbImage) = .empty;
            defer miss_imgs.deinit(self.gpa);

            for (raw_images, 0..) |rgb, i| {
                const h = hashRgbImage(rgb);
                img_hashes[i] = h;
                if (self.lookupVisionCache(h)) |hit| {
                    encoded[i] = .{
                        .nx = hit.nx,
                        .ny = hit.ny,
                        .d_proj = ve.d_proj,
                        .embd = try self.gpa.dupe(f32, hit.embd),
                    };
                    enc_ready[i] = true;
                } else {
                    try miss_indices.append(self.gpa, i);
                    try miss_imgs.append(self.gpa, rgb);
                }
            }

            if (miss_imgs.items.len > 0) {
                // Sync backbone stream before borrowing elastic slabs / allocating ephemeral vision arena.
                try self.main_gpu.wait();
                self.bindArbiterElastic();
                const fresh = try ve.encodeBatch(self.gpa, self.io, miss_imgs.items, null, self.arbiter.asVisionBorrowHook());
                defer self.gpa.free(fresh);
                for (fresh, miss_indices.items) |enc, dst_i| {
                    encoded[dst_i] = enc;
                    enc_ready[dst_i] = true;
                    self.insertVisionCache(img_hashes[dst_i], enc.nx, enc.ny, enc.embd);
                }
            }

            var total_len: usize = prompt_tokens.len;
            for (encoded) |e| total_len += e.nTokens() - 1;

            const out_toks = try self.gpa.alloc(u32, total_len);
            errdefer self.gpa.free(out_toks);
            const out_imgs = try self.gpa.alloc(PromptImage, encoded.len);
            errdefer {
                for (out_imgs[0..transferred]) |*im| im.deinit(self.gpa);
                self.gpa.free(out_imgs);
            }

            var dst: usize = 0;
            var img_idx: usize = 0;
            for (prompt_tokens) |t| {
                if (t == pad_id) {
                    const enc = encoded[img_idx];
                    const n_tok: usize = enc.nTokens();
                    out_imgs[img_idx] = .{
                        .token_offset = dst,
                        .nx = enc.nx,
                        .ny = enc.ny,
                        .embd = enc.embd,
                        .content_hash = img_hashes[img_idx],
                    };
                    transferred = img_idx + 1;
                    @memset(out_toks[dst .. dst + n_tok], pad_id);
                    dst += n_tok;
                    img_idx += 1;
                } else {
                    out_toks[dst] = t;
                    dst += 1;
                }
            }
            self.gpa.free(encoded);
            return .{ .tokens = out_toks, .images = out_imgs };
        }

        /// Submits a pre-tokenized prompt to the scheduler queue.
        pub fn submit(
            self: *Self,
            prompt_tokens: []const u32,
            opts: session.GenerateOptions,
            sink: ?session.DeltaSink,
        ) Error!RequestId {
            return self.submitMultimodal(prompt_tokens, &.{}, opts, sink);
        }

        /// Submits a pre-tokenized prompt with optional owned `PromptImage` embeddings
        /// (`#67`). On success, the scheduler takes ownership of `images` (and each
        /// `img.embd`); on error, the caller still owns them.
        pub fn submitMultimodal(
            self: *Self,
            prompt_tokens: []const u32,
            images: []PromptImage,
            opts: session.GenerateOptions,
            sink: ?session.DeltaSink,
        ) Error!RequestId {
            if (prompt_tokens.len == 0) return error.EmptyPrompt;
            if (prompt_tokens.len >= main_model.limits.max_ctx) return error.ContextExceeded;

            // Precompute 3D M-RoPE coordinates `(t, h, w)`, cumulative `rope_delta`,
            // and collision-free `cache_tokens` for `RadixPageCache` when images are present.
            var mrope_pos: [][3]u32 = &.{};
            var rope_delta: u32 = 0;
            var cache_tokens: std.ArrayList(u32) = .empty;
            errdefer cache_tokens.deinit(self.gpa);
            if (images.len > 0) {
                mrope_pos = try self.gpa.alloc([3]u32, prompt_tokens.len);
                errdefer self.gpa.free(mrope_pos);
                try cache_tokens.ensureTotalCapacity(self.gpa, prompt_tokens.len + @min(opts.max_tokens, 256));
                cache_tokens.appendSliceAssumeCapacity(prompt_tokens);
                var img_i: usize = 0;
                var rope_cursor: u32 = 0;
                var k: usize = 0;
                while (k < prompt_tokens.len) {
                    if (img_i < images.len and k == images[img_i].token_offset) {
                        const im = images[img_i];
                        const img_h = if (im.content_hash != 0) im.content_hash else hashPromptImageFallback(im);
                        const n_tok: usize = im.nTokens();
                        const p0 = rope_cursor;
                        for (0..n_tok) |rel| {
                            const rel32: u32 = @intCast(rel);
                            mrope_pos[k + rel] = .{ p0, p0 + (rel32 / im.nx), p0 + (rel32 % im.nx) };
                            cache_tokens.items[k + rel] = imageCacheKey(img_h, rel32);
                        }
                        rope_cursor += @max(im.nx, im.ny);
                        rope_delta += im.ropeDelta();
                        k += n_tok;
                        img_i += 1;
                    } else {
                        mrope_pos[k] = .{ rope_cursor, rope_cursor, rope_cursor };
                        rope_cursor += 1;
                        k += 1;
                    }
                }
            }
            errdefer if (mrope_pos.len > 0) self.gpa.free(mrope_pos);

            const id = self.next_req_id;
            self.next_req_id += 1;

            var tokens: std.ArrayList(u32) = .empty;
            errdefer tokens.deinit(self.gpa);
            try tokens.ensureTotalCapacity(self.gpa, prompt_tokens.len + @min(opts.max_tokens, 256));
            tokens.appendSliceAssumeCapacity(prompt_tokens);

            const now = std.Io.Timestamp.now(self.io, .awake);
            const seed: u64 = if (opts.sampling.seed != 0)
                opts.sampling.seed
            else
                @as(u64, @truncate(@as(u96, @bitCast(now.toNanoseconds())))) ^ (id *% 0x9e3779b97f4a7c15);

            var stats: session.GenerateStats = .{
                .prompt_tokens = @intCast(prompt_tokens.len),
            };
            if (opts.max_tokens == 0) stats.finish_reason = .length;

            try self.requests.append(self.gpa, .{
                .id = id,
                .status = if (opts.max_tokens == 0) .finished else .queued,
                .opts = opts,
                .sink = sink,
                .tokens = tokens,
                .prompt_len = prompt_tokens.len,
                .samp = sampler.Sampler.init(seed),
                .stop_matcher = session.StopMatcher.init(opts.stop_sequences),
                .tool_mask = tool_mask.ToolMask.init(
                    opts.tool_mode,
                    opts.allowed_tools,
                    self.tok.tool_call_start_id,
                    self.tok.tool_call_end_id,
                ),
                .in_thinking = (opts.reasoning_effort != .off),
                .t_submit = now,
                .stats = stats,
                .images = images,
                .mrope_pos = mrope_pos,
                .rope_delta = rope_delta,
                .cache_tokens = cache_tokens,
            });
            return id;
        }

        /// Tokenizes `prompt_text` and submits it to the scheduler queue.
        pub fn submitText(
            self: *Self,
            prompt_text: []const u8,
            opts: session.GenerateOptions,
            sink: ?session.DeltaSink,
        ) Error!RequestId {
            const ids = try self.tok.encode(self.gpa, prompt_text, false);
            defer self.gpa.free(ids);
            return self.submit(ids, opts, sink);
        }

        /// Cancels a request and immediately releases its VRAM slot and page references.
        pub fn cancel(self: *Self, id: RequestId) void {
            const idx = self.findReqIndex(id) orelse return;
            const req = &self.requests.items[idx];
            if (req.status == .finished or req.status == .cancelled) return;
            if (self.solo_mtp_req == id) {
                self.exitSoloMtp() catch |err| std.log.warn("cancel exitSoloMtp failed: {t}", .{err});
            }
            req.status = .cancelled;
            if (req.session_id) |sid| {
                if (self.findSessionIndex(sid)) |sidx| {
                    const sess = &self.sessions.items[sidx];
                    sess.busy = false;
                    // If the session handed off its warm VRAM slot to this request and has no
                    // host snapshot backing `kv_pos`, reset `kv_pos` and release its pages so
                    // the next `submitOnSession` / `mergeSessions` cleanly re-prefills (using
                    // RadixPageCache where available) instead of mis-mapping pages (#47).
                    if (sess.resident_slot == null and sess.snapshot == null and (sess.kv_pos > 0 or sess.pages.items.len > 0)) {
                        for (sess.pages.items) |p| self.pool.release(p);
                        sess.pages.clearRetainingCapacity();
                        sess.kv_pos = 0;
                    }
                }
            }
            if (req.slot) |slot| {
                self.slot_owner[slot] = null;
                req.slot = null;
            }
            for (req.pages.items) |p| self.pool.release(p);
            req.pages.clearRetainingCapacity();
            req.uploaded_pages = 0;
            if (req.swapped_snap) |*snap| {
                snap.deinit(self.gpa);
                req.swapped_snap = null;
            }
        }

        /// Gracefully preempts an active request (`prefilling` or `decoding`) by
        /// checkpointing its recurrent slot state (`~62.5 MiB`) to host RAM and
        /// releasing its VRAM slot while preserving all its physical KV pages.
        pub fn swapOut(self: *Self, id: RequestId) Error!void {
            const idx = self.findReqIndex(id) orelse return error.RequestNotFound;
            if (self.solo_mtp_req == id) try self.exitSoloMtp();
            const req = &self.requests.items[idx];
            if (req.status != .prefilling and req.status != .decoding) return;
            const slot = req.slot orelse return;
            const snap = try self.saveSlotSnapshot(slot);
            if (req.swapped_snap) |*old| old.deinit(self.gpa);
            req.swapped_snap = snap;
            self.slot_owner[slot] = null;
            req.slot = null;
            req.uploaded_pages = 0;
            req.status = .swapped;
        }

        /// Returns `true` if any request is still queued, prefilling, decoding, or swapped.
        pub fn hasPending(self: *const Self) bool {
            for (self.requests.items) |*req| {
                switch (req.status) {
                    .queued, .prefilling, .decoding, .swapped => return true,
                    .finished, .cancelled => {},
                }
            }
            return false;
        }

        /// Returns a read-only view of request `id`, or `null` if unknown/reaped.
        pub fn requestInfo(self: *const Self, id: RequestId) ?RequestInfo {
            const idx = self.findReqIndex(id) orelse return null;
            const req = &self.requests.items[idx];
            return .{
                .id = req.id,
                .status = req.status,
                .stats = req.stats,
                .generated_tokens = req.generatedSlice(),
            };
        }

        /// Removes a finished or cancelled request's record from the scheduler table.
        pub fn reapFinished(self: *Self, id: RequestId) void {
            const idx = self.findReqIndex(id) orelse return;
            const st = self.requests.items[idx].status;
            if (st != .finished and st != .cancelled) return;
            self.requests.items[idx].deinit(self.gpa, &self.pool);
            _ = self.requests.orderedRemove(idx);
        }

        /// Releases all cached pages and checkpoints from `RadixPageCache` back to `PagePool`.
        pub fn clearRadixCache(self: *Self) void {
            const max_bytes = self.radix.max_checkpoint_bytes;
            self.radix.deinit(&self.pool);
            self.radix = page_cache.RadixPageCache.init(self.gpa, max_bytes) catch |err|
                std.debug.panic("RadixPageCache re-init failed: {t}", .{err});
        }

        /// Returns current page pool, radix cache, slot, and VRAM usage statistics.
        pub fn poolStats(self: *const Self) PoolStats {
            var active: u32 = 0;
            for (self.slot_owner) |owner| {
                if (owner != null) active += 1;
            }
            return .{
                .total_pages = self.pool.total_pages,
                .used_pages = self.pool.usedCount(),
                .free_pages = self.pool.freeCount(),
                .radix_cached_pages = self.radix.cached_pages,
                .radix_checkpoint_bytes = self.radix.checkpoint_bytes,
                .active_slots = active,
                .max_slots = max_slots,
                .vram_used_mib = self.vram_used_mib,
                .vram_total_mib = self.vram_total_mib,
            };
        }

        /// Dynamically resizes the elastic MoE expert VRAM budget (`-Delastic-vram=true`, `#22`),
        /// returning real VRAM to the OS (`< 50 ms` shrink) or growing slabs (`~7 ms` + async
        /// background hydration on `copy_stream`).
        pub fn setVramBudget(
            self: *Self,
            target_moe_mib: u64,
            policy: ?elastic_moe.Policy,
            sync_hydrate: bool,
        ) Error!elastic_moe.BudgetResult {
            if (comptime Spec.is_moe) {
                if (self.elastic_pool) |*ep| {
                    const res = try ep.setBudget(target_moe_mib, policy, self.main_gpu.stream, sync_hydrate);
                    if (cuda.memInfo()) |mi| {
                        self.vram_used_mib = mi.used() / (1 << 20);
                        self.vram_total_mib = mi.total / (1 << 20);
                    } else |_| {
                        // Non-fatal VRAM telemetry refresh failure; keep previous reading.
                    }
                    return res;
                }
            }
            return error.ElasticVramNotEnabled;
        }

        /// Returns live elastic MoE expert residency & cache hit-rate stats, or `null`
        /// when built without `-Delastic-vram=true`.
        pub fn elasticStats(self: *const Self) ?elastic_moe.Stats {
            if (comptime Spec.is_moe) {
                if (self.elastic_pool) |*ep| return ep.stats();
            }
            return null;
        }

        /// Returns live auxiliary GPU residency telemetry (`vision`, `stt`, `tts`, `#72`).
        pub fn auxTelemetry(self: *Self) vram_arbiter.Snapshot {
            return self.arbiter.snapshot();
        }

        /// Evicts any idle TTL-resident auxiliary GPU engines and restores MoE VRAM slabs (`#72`).
        pub fn tickAuxEvictions(self: *Self) u32 {
            self.bindArbiterElastic();
            const ts = std.Io.Clock.awake.now(self.io);
            const now_ms: i64 = @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_ms));
            return self.arbiter.tickEvictions(now_ms);
        }

        /// Binds `arbiter` to the active `ElasticExpertPool` so auxiliary engines can borrow MoE slabs immediately.
        pub fn bindArbiterElastic(self: *Self) void {
            if (comptime Spec.is_moe) {
                if (self.elastic_pool != null) {
                    const adapter = struct {
                        fn current(raw: *anyopaque) u64 {
                            const s: *Self = @ptrCast(@alignCast(raw));
                            return if (s.elastic_pool) |*ep| ep.stats().vram_moe_mib else 0;
                        }
                        fn set(raw: *anyopaque, target_mib: u64, sync: bool) void {
                            const s: *Self = @ptrCast(@alignCast(raw));
                            if (s.elastic_pool) |*ep| {
                                _ = ep.setBudget(target_mib, null, s.main_gpu.stream, sync) catch |err| {
                                    std.log.warn("arbiter elastic rebalance failed: {t}", .{err});
                                };
                            }
                        }
                    };
                    self.arbiter.setElasticHook(.{
                        .ctx = self,
                        .currentMoeMib = adapter.current,
                        .setMoeMib = adapter.set,
                        .slab_bytes = ElasticPool.slab_bytes,
                    });
                    return;
                }
            }
            self.arbiter.setElasticHook(null);
        }

        /// Returns combined L2 (`RadixPageCache`) and L3 (`DiskCache`) telemetry (`#68`, `#69`).
        pub fn cacheStats(self: *const Self) CacheStats {
            return .{
                .radix = self.radix.stats(),
                .disk = if (self.disk_cache_store) |dc| dc.stats() else .{},
            };
        }

        /// Immediately purges all unshared cached prefixes belonging to `ns_hash` across
        /// both L2 host RAM (`RadixPageCache`) and L3 NVMe (`DiskCache`) (`#69`).
        /// Shared ancestor blocks used by other namespaces remain intact (CoW safe).
        pub fn evictCacheNamespace(self: *Self, ns_hash: u64) CacheEvictResult {
            const ram = self.radix.evictNamespace(&self.pool, ns_hash);
            const disk_bytes: u64 = if (self.disk_cache_store) |dc| dc.evictNamespace(ns_hash) else 0;
            return .{
                .ram_pages_freed = ram.pages_freed,
                .ram_checkpoints_freed = ram.checkpoints_freed,
                .ram_bytes_freed = ram.checkpoint_bytes_freed,
                .disk_bytes_freed = disk_bytes,
            };
        }

        /// Marks or clears `pinned` on all cached prefixes belonging to `ns_hash` across
        /// both L2 host RAM and L3 NVMe (`#69`).
        pub fn pinCacheNamespace(self: *Self, ns_hash: u64, pinned: bool) CachePinResult {
            const ram_n = self.radix.pinNamespace(ns_hash, pinned);
            const disk_n: u32 = if (self.disk_cache_store) |dc| dc.pinNamespace(ns_hash, pinned) else 0;
            return .{
                .ram_nodes_updated = ram_n,
                .disk_blocks_updated = disk_n,
            };
        }

        /// Runs `step()` in a loop until all submitted requests finish or are cancelled.
        pub fn runUntilIdle(self: *Self) Error!void {
            while (self.hasPending()) {
                _ = try self.step();
            }
        }

        /// Executes one iteration of the continuous batching loop:
        /// 1. Admits `.swapped` and `.queued` requests into free VRAM slots (reusing
        ///    CoW physical pages from `RadixPageCache` on prefix hits).
        /// 2. Runs at most **1 chunk** of interleaved prefill (`prefill_gpu`).
        /// 3. Runs **1 decode step** across up to `max_rows` active `.decoding`
        ///    clients (engaging dynamic solo MTP when `B == 1` with no competition).
        pub fn step(self: *Self) Error!StepSummary {
            var summary: StepSummary = .{};

            // 1. Admit swapped & queued requests into any free VRAM slots.
            try self.admitPending();

            // 2. Interleaved chunked prefill (at most 1 chunk per step so decoding never stalls).
            if (self.pickPrefillIndex()) |pref_idx| {
                if (self.solo_mtp_req != null) try self.exitSoloMtp();
                summary.prefilled_tokens = try self.runOnePrefillChunk(pref_idx);
                if (summary.prefilled_tokens > 0) summary.did_work = true;
            }

            // 3. Collect active decoding requests (up to `max_rows`, round-robin if > max_rows).
            var batch_indices: [max_rows]usize = undefined;
            const batch_len = self.collectDecodeBatch(&batch_indices);

            if (batch_len > 0) {
                const counts = self.countStates();
                const solo_mtp_eligible = (batch_len == 1) and
                    (self.mtp_gpu != null) and
                    (counts.prefilling == 0) and
                    (counts.queued == 0) and
                    (counts.swapped == 0) and
                    (counts.decoding == 1) and
                    !self.hasResidentIdleSession() and
                    blk: {
                        const req = &self.requests.items[batch_indices[0]];
                        const rem_gen = req.opts.max_tokens - req.stats.completion_tokens;
                        break :blk rem_gen >= 2 and
                            (req.pos + 2 < main_model.limits.max_ctx) and
                            !req.tool_mask.needsHostLogits(req.in_thinking);
                    };

                if (solo_mtp_eligible) {
                    const emitted = try self.stepSoloMtp(batch_indices[0]);
                    summary.did_work = true;
                    summary.decoded_clients = 1;
                    summary.decoded_tokens = emitted;
                    summary.used_mtp = true;
                } else {
                    if (self.solo_mtp_req != null) try self.exitSoloMtp();
                    try self.stepBatchedDecode(batch_indices[0..batch_len]);
                    summary.did_work = true;
                    summary.decoded_clients = @intCast(batch_len);
                    summary.decoded_tokens = @intCast(batch_len);
                }
            }

            const final_counts = self.countStates();
            summary.active_slots = final_counts.active_slots;
            summary.queued = final_counts.queued;
            summary.swapped = final_counts.swapped;
            summary.finished = final_counts.finished;
            return summary;
        }

        // ---- Persistent Branchable Sessions: Free Fork & 100% Exact Merge (#28) --

        /// Creates a new persistent session by prefilling `prompt_tokens` into a
        /// VRAM slot (reusing any matching CoW prefix pages from `RadixPageCache`).
        pub fn createSession(self: *Self, prompt_tokens: []const u32) Error!SessionInfo {
            return self.createSessionMultimodal(prompt_tokens, &.{});
        }

        /// Creates a new persistent session with optional owned `PromptImage`
        /// embeddings (`#70`). On success, the scheduler takes ownership of
        /// `images` (and each `img.embd`); on error, the caller still owns them.
        pub fn createSessionMultimodal(
            self: *Self,
            prompt_tokens: []const u32,
            images: []PromptImage,
        ) Error!SessionInfo {
            if (prompt_tokens.len == 0) return error.EmptyPrompt;
            if (prompt_tokens.len >= main_model.limits.max_ctx) return error.ContextExceeded;
            if (self.solo_mtp_req != null) try self.exitSoloMtp();

            const id = self.next_session_id;
            self.next_session_id += 1;

            var sess: Session = .{
                .id = id,
                .parent_id = null,
            };
            // On error before returning, keep `images` owned by the caller by detaching
            // `sess.images` before `sess.deinit` frees anything else.
            var owns_images = false;
            errdefer {
                if (!owns_images) sess.images.clearRetainingCapacity();
                sess.deinit(self.gpa, &self.pool);
            }
            try sess.tokens.appendSlice(self.gpa, prompt_tokens);
            if (images.len > 0) {
                try sess.images.appendSlice(self.gpa, images);
                const mm = try buildMultimodalMeta(self.gpa, prompt_tokens, images, 0);
                sess.mrope_pos = mm.mrope_pos;
                sess.cache_tokens = mm.cache_tokens;
                sess.rope_delta = mm.rope_delta;
            }

            const slot = (try self.acquireSlotForIdle()) orelse return error.SessionBusy;

            // Reuse full-page prefix from RadixPageCache when available.
            const match = self.radix.matchPrefix(sess.cacheKeySlice(prompt_tokens.len), self.match_pages_scratch);
            if (match.matched_pages > 0 and match.snapshot != null) {
                try sess.pages.ensureTotalCapacity(self.gpa, match.matched_pages);
                for (self.match_pages_scratch[0..match.matched_pages]) |phys_p| {
                    self.pool.retain(phys_p);
                    sess.pages.appendAssumeCapacity(phys_p);
                }
                try self.uploadPageTable(slot, 0, sess.pages.items);
                try self.restoreSlotSnapshot(slot, match.snapshot.?);
                sess.kv_pos = match.matched_tokens;
            } else {
                try self.clearSlotStateAsync(slot);
                sess.kv_pos = 0;
            }

            // Prefill remaining tokens `[sess.kv_pos .. prompt_tokens.len)` into `slot`.
            try self.prefillSessionToEnd(&sess, slot);
            sess.resident_slot = slot;
            self.slot_session[slot] = id;

            try self.sessions.append(self.gpa, sess);
            // Ownership of each `PromptImage.embd` now lives in `self.sessions`;
            // free the caller's outer slice container (mirroring `submitMultimodal`).
            if (images.len > 0) self.gpa.free(images);
            owns_images = true;
            return self.buildSessionInfo(&self.sessions.items[self.sessions.items.len - 1]);
        }

        /// **Free Agent Fork (`~75 us` VRAM CoW, 0 bytes KV duplicated)**:
        /// Retains all physical KV & `idx_k` pages of `parent_id` (0-copy CoW) and
        /// clones the `~62.5 MiB` recurrent state via async D2D VRAM copy into a
        /// free slot (or clones/captures a host-RAM snapshot when all VRAM slots
        /// are occupied, enabling `> max_slots` forked children).
        pub fn forkSession(self: *Self, parent_id: SessionId) Error!ForkResult {
            const t0 = std.Io.Timestamp.now(self.io, .awake);
            const pidx = self.findSessionIndex(parent_id) orelse return error.SessionNotFound;
            if (self.sessions.items[pidx].busy) return error.SessionBusy;
            if (self.solo_mtp_req != null) try self.exitSoloMtp();

            const child_id = self.next_session_id;
            self.next_session_id += 1;

            var child: Session = .{
                .id = child_id,
                .parent_id = parent_id,
                .kv_pos = self.sessions.items[pidx].kv_pos,
                .rope_delta = self.sessions.items[pidx].rope_delta,
            };
            errdefer child.deinit(self.gpa, &self.pool);

            try child.tokens.appendSlice(self.gpa, self.sessions.items[pidx].tokens.items);
            try child.pages.ensureTotalCapacity(self.gpa, self.sessions.items[pidx].pages.items.len);
            for (self.sessions.items[pidx].pages.items) |phys_p| {
                self.pool.retain(phys_p);
                child.pages.appendAssumeCapacity(phys_p);
            }
            if (self.sessions.items[pidx].images.items.len > 0) {
                try child.images.ensureTotalCapacity(self.gpa, self.sessions.items[pidx].images.items.len);
                for (self.sessions.items[pidx].images.items) |*im| {
                    child.images.appendAssumeCapacity(try im.clone(self.gpa));
                }
                try child.mrope_pos.appendSlice(self.gpa, self.sessions.items[pidx].mrope_pos.items);
                try child.cache_tokens.appendSlice(self.gpa, self.sessions.items[pidx].cache_tokens.items);
            }

            var in_vram = false;
            const parent_slot = self.sessions.items[pidx].resident_slot;
            if (parent_slot) |pslot| {
                if (self.findStrictlyFreeSlot()) |cslot| {
                    // Fast path: 0-copy KV + ~75 us async VRAM-to-VRAM D2D recurrent clone!
                    try self.copySlotStateAsync(pslot, cslot);
                    if (child.pages.items.len > 0) {
                        try self.uploadPageTable(cslot, 0, child.pages.items);
                    }
                    try self.main_gpu.wait();
                    child.resident_slot = cslot;
                    self.slot_session[cslot] = child_id;
                    in_vram = true;
                } else {
                    // > max_slots concurrent forks: park child's recurrent state in host RAM.
                    child.snapshot = try self.saveSlotSnapshot(pslot);
                }
            } else if (self.sessions.items[pidx].snapshot) |*psnap| {
                child.snapshot = try psnap.clone(self.gpa);
            }

            try self.sessions.append(self.gpa, child);
            const info = self.buildSessionInfo(&self.sessions.items[self.sessions.items.len - 1]);
            const fork_us = @as(f64, @floatFromInt(t0.untilNow(self.io, .awake).toNanoseconds())) / 1e3;
            return .{
                .id = child_id,
                .parent_id = parent_id,
                .token_count = info.token_count,
                .shared_pages = info.shared_pages,
                .private_pages = info.private_pages,
                .fork_us = fork_us,
                .in_vram = in_vram,
            };
        }

        /// **100 % Exact Branch Merge (Longest-Branch CoW + Fast Delta Replay)**:
        /// Picks the longest branch in `branch_ids` as the base via free CoW fork
        /// (zero recompute of the shared prefix), then appends and replays ONLY the
        /// divergent delta tokens of every other branch (separated by `separator_tokens`)
        /// via batched chunked prefill. Result is 100 % bit-exact against a cold
        /// sequential prefill of the concatenated branches.
        pub fn mergeSessions(
            self: *Self,
            branch_ids: []const SessionId,
            separator_tokens: []const u32,
        ) Error!MergeResult {
            if (branch_ids.len == 0) return error.EmptyMerge;
            const t0 = std.Io.Timestamp.now(self.io, .awake);

            // Validate all branches and select the longest one as the CoW base.
            var base_pos: usize = 0;
            var base_kv: usize = 0;
            var base_len: usize = 0;
            for (branch_ids, 0..) |bid, i| {
                const sidx = self.findSessionIndex(bid) orelse return error.SessionNotFound;
                const s = &self.sessions.items[sidx];
                if (s.busy) return error.SessionBusy;
                if (i == 0 or s.kv_pos > base_kv or (s.kv_pos == base_kv and s.tokens.items.len > base_len)) {
                    base_pos = i;
                    base_kv = s.kv_pos;
                    base_len = s.tokens.items.len;
                }
            }

            const base_id = branch_ids[base_pos];
            const fork_res = try self.forkSession(base_id);
            const merged_id = fork_res.id;
            errdefer self.deleteSession(merged_id) catch |err| std.log.warn("mergeSessions errdefer deleteSession failed: {t}", .{err});

            // Collect divergent delta tokens (and any divergent images, `#70`) from all non-base branches.
            const base_idx = self.findSessionIndex(base_id).?;
            const base_toks = self.sessions.items[base_idx].tokens.items;
            const base_len_toks = base_toks.len;
            var delta: std.ArrayList(u32) = .empty;
            defer delta.deinit(self.gpa);
            var delta_imgs: std.ArrayList(PromptImage) = .empty;
            defer {
                for (delta_imgs.items) |*im| im.deinit(self.gpa);
                delta_imgs.deinit(self.gpa);
            }

            for (branch_ids, 0..) |bid, i| {
                if (i == base_pos) continue;
                const oidx = self.findSessionIndex(bid).?;
                const other = &self.sessions.items[oidx];
                const other_toks = other.tokens.items;
                const lcp = longestCommonPrefix(base_toks, other_toks);
                if (lcp < other_toks.len) {
                    if (separator_tokens.len > 0) try delta.appendSlice(self.gpa, separator_tokens);
                    const delta_start_offset = base_len_toks + delta.items.len;
                    for (other.images.items) |*im| {
                        if (im.token_offset >= lcp) {
                            var cloned = try im.clone(self.gpa);
                            cloned.token_offset = delta_start_offset + (im.token_offset - lcp);
                            try delta_imgs.append(self.gpa, cloned);
                        }
                    }
                    try delta.appendSlice(self.gpa, other_toks[lcp..]);
                }
            }

            const midx = self.findSessionIndex(merged_id).?;
            const merged = &self.sessions.items[midx];
            const reused_tokens = merged.kv_pos;
            if (delta.items.len > 0) {
                if (merged.tokens.items.len + delta.items.len >= main_model.limits.max_ctx) {
                    return error.ContextExceeded;
                }
                try merged.tokens.appendSlice(self.gpa, delta.items);
                if (delta_imgs.items.len > 0) {
                    try merged.images.appendSlice(self.gpa, delta_imgs.items);
                    delta_imgs.clearRetainingCapacity(); // Ownership moved to `merged.images`.
                }
                if (merged.images.items.len > 0) {
                    const mm = try buildMultimodalMeta(self.gpa, merged.tokens.items, merged.images.items, 0);
                    merged.mrope_pos.deinit(self.gpa);
                    merged.cache_tokens.deinit(self.gpa);
                    merged.mrope_pos = mm.mrope_pos;
                    merged.cache_tokens = mm.cache_tokens;
                    merged.rope_delta = mm.rope_delta;
                }
            }

            const replayed_tokens = merged.tokens.items.len - merged.kv_pos;
            if (replayed_tokens > 0) {
                // Ensure the merged session has a VRAM slot for delta replay.
                const slot = if (merged.resident_slot) |s| s else blk: {
                    const s = (try self.acquireSlotForIdle()) orelse return error.SessionBusy;
                    if (merged.snapshot) |*snap| {
                        try self.restoreSlotSnapshot(s, snap);
                        snap.deinit(self.gpa);
                        merged.snapshot = null;
                    } else {
                        if (merged.kv_pos > 0 or merged.pages.items.len > 0) {
                            for (merged.pages.items) |p| self.pool.release(p);
                            merged.pages.clearRetainingCapacity();
                            merged.kv_pos = 0;
                        }
                        try self.clearSlotStateAsync(s);
                    }
                    if (merged.pages.items.len > 0) {
                        try self.uploadPageTable(s, 0, merged.pages.items);
                    }
                    merged.resident_slot = s;
                    self.slot_session[s] = merged_id;
                    break :blk s;
                };
                try self.prefillSessionToEnd(merged, slot);
            }

            const merge_ms = @as(f64, @floatFromInt(t0.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
            return .{
                .id = merged_id,
                .base_session_id = base_id,
                .token_count = merged.tokens.items.len,
                .reused_tokens = reused_tokens,
                .replayed_tokens = replayed_tokens,
                .merge_ms = merge_ms,
            };
        }

        /// Submits a generation request continuing directly from persistent session
        /// `session_id` (plus optional `delta_tokens`), reusing all retained CoW KV
        /// pages and warm VRAM slot with 0 ms restore. When the request finishes,
        /// the session is updated with all newly generated tokens and pages.
        pub fn submitOnSession(
            self: *Self,
            session_id: SessionId,
            delta_tokens: []const u32,
            opts: session.GenerateOptions,
            sink: ?session.DeltaSink,
        ) Error!RequestId {
            return self.submitOnSessionMultimodal(session_id, delta_tokens, &.{}, opts, sink);
        }

        /// Multimodal variant of `submitOnSession` (`#70`): continues a persistent
        /// session (which may already contain images) with optional `delta_tokens`
        /// and new `delta_images` whose `token_offset` values are relative to
        /// `delta_tokens`. On success, the scheduler takes ownership of `delta_images`.
        pub fn submitOnSessionMultimodal(
            self: *Self,
            session_id: SessionId,
            delta_tokens: []const u32,
            delta_images: []PromptImage,
            opts: session.GenerateOptions,
            sink: ?session.DeltaSink,
        ) Error!RequestId {
            const sidx = self.findSessionIndex(session_id) orelse return error.SessionNotFound;
            const sess = &self.sessions.items[sidx];
            if (sess.busy) return error.SessionBusy;
            if (sess.tokens.items.len + delta_tokens.len == 0) return error.EmptyPrompt;
            if (sess.tokens.items.len + delta_tokens.len >= main_model.limits.max_ctx) return error.ContextExceeded;

            // If the session already prefilled every token and no delta was provided,
            // we cannot re-decode a token already committed into GDN state.
            const base_tok_len = sess.tokens.items.len;
            const total_prompt = base_tok_len + delta_tokens.len;
            if (sess.kv_pos >= total_prompt) return error.EmptyPrompt;

            const id = self.next_req_id;
            self.next_req_id += 1;

            var tokens: std.ArrayList(u32) = .empty;
            errdefer tokens.deinit(self.gpa);
            try tokens.ensureTotalCapacity(self.gpa, total_prompt + @min(opts.max_tokens, 256));
            tokens.appendSliceAssumeCapacity(sess.tokens.items);
            tokens.appendSliceAssumeCapacity(delta_tokens);

            // Combine existing session images (cloned) with incoming delta images (offset shifted).
            const total_imgs = sess.images.items.len + delta_images.len;
            var combined_imgs: []PromptImage = &.{};
            var cloned_count: usize = 0;
            errdefer {
                for (combined_imgs[0..cloned_count]) |*im| im.deinit(self.gpa);
                if (combined_imgs.len > 0) self.gpa.free(combined_imgs);
            }
            var mrope_pos: [][3]u32 = &.{};
            var rope_delta: u32 = 0;
            var cache_tokens: std.ArrayList(u32) = .empty;
            errdefer cache_tokens.deinit(self.gpa);
            errdefer if (mrope_pos.len > 0) self.gpa.free(mrope_pos);
            if (total_imgs > 0) {
                combined_imgs = try self.gpa.alloc(PromptImage, total_imgs);
                for (sess.images.items, 0..) |*im, i| {
                    combined_imgs[i] = try im.clone(self.gpa);
                    cloned_count = i + 1;
                }
                for (delta_images, 0..) |im, i| {
                    var shifted = im;
                    shifted.token_offset += base_tok_len;
                    combined_imgs[sess.images.items.len + i] = shifted;
                }
                var mm = try buildMultimodalMeta(self.gpa, tokens.items, combined_imgs, @min(opts.max_tokens, 256));
                errdefer mm.deinit(self.gpa);
                mrope_pos = try mm.mrope_pos.toOwnedSlice(self.gpa);
                cache_tokens = mm.cache_tokens;
                rope_delta = mm.rope_delta;
            }

            var pages: std.ArrayList(u32) = .empty;
            errdefer {
                for (pages.items) |p| self.pool.release(p);
                pages.deinit(self.gpa);
            }
            try pages.ensureTotalCapacity(self.gpa, sess.pages.items.len);
            for (sess.pages.items) |p| {
                self.pool.retain(p);
                pages.appendAssumeCapacity(p);
            }

            const now = std.Io.Timestamp.now(self.io, .awake);
            const seed: u64 = if (opts.sampling.seed != 0)
                opts.sampling.seed
            else
                @as(u64, @truncate(@as(u96, @bitCast(now.toNanoseconds())))) ^ (id *% 0x9e3779b97f4a7c15);

            var stats: session.GenerateStats = .{
                .prompt_tokens = @intCast(total_prompt),
                .cached_tokens = @intCast(sess.kv_pos),
            };
            if (opts.max_tokens == 0) stats.finish_reason = .length;

            var assigned_slot: ?u32 = null;
            var uploaded_pages: usize = 0;
            var swapped_snap: ?page_cache.RecurrentSnapshot = null;
            var initial_status: RequestStatus = .queued;

            if (opts.max_tokens == 0) {
                initial_status = .finished;
            } else if (sess.resident_slot) |slot| {
                // Take over the session's warm VRAM slot directly (0 ms restore!).
                self.slot_session[slot] = null;
                sess.resident_slot = null;
                self.slot_owner[slot] = id;
                assigned_slot = slot;
                uploaded_pages = pages.items.len;
                if (sess.kv_pos == total_prompt - 1) {
                    initial_status = .decoding;
                } else {
                    initial_status = .prefilling;
                }
            } else if (sess.snapshot) |*snap| {
                swapped_snap = try snap.clone(self.gpa);
                initial_status = .swapped;
            }

            const pending_tok: u32 = if (initial_status == .decoding) tokens.items[total_prompt - 1] else 0;
            if (opts.max_tokens > 0) sess.busy = true;

            try self.requests.append(self.gpa, .{
                .id = id,
                .status = initial_status,
                .opts = opts,
                .sink = sink,
                .tokens = tokens,
                .prompt_len = total_prompt,
                .pos = sess.kv_pos,
                .pending_token = pending_tok,
                .slot = assigned_slot,
                .pages = pages,
                .uploaded_pages = uploaded_pages,
                .last_checkpoint_pos = (sess.kv_pos / page_size) * page_size,
                .swapped_snap = swapped_snap,
                .session_id = session_id,
                .samp = sampler.Sampler.init(seed),
                .stop_matcher = session.StopMatcher.init(opts.stop_sequences),
                .tool_mask = tool_mask.ToolMask.init(
                    opts.tool_mode,
                    opts.allowed_tools,
                    self.tok.tool_call_start_id,
                    self.tok.tool_call_end_id,
                ),
                .in_thinking = (opts.reasoning_effort != .off),
                .t_submit = now,
                .stats = stats,
                .images = combined_imgs,
                .mrope_pos = mrope_pos,
                .rope_delta = rope_delta,
                .cache_tokens = cache_tokens,
            });
            if (delta_images.len > 0) self.gpa.free(delta_images);
            return id;
        }

        /// Deletes a persistent session, immediately releasing its VRAM slot,
        /// host-RAM snapshot, and all unshared physical KV pages.
        pub fn deleteSession(self: *Self, session_id: SessionId) Error!void {
            const sidx = self.findSessionIndex(session_id) orelse return error.SessionNotFound;
            if (self.sessions.items[sidx].busy) return error.SessionBusy;
            if (self.sessions.items[sidx].resident_slot) |slot| {
                if (self.slot_session[slot] == session_id) self.slot_session[slot] = null;
                self.sessions.items[sidx].resident_slot = null;
            }
            self.sessions.items[sidx].deinit(self.gpa, &self.pool);
            _ = self.sessions.orderedRemove(sidx);
        }

        /// Returns a read-only snapshot of all persistent sessions (caller frees slice).
        pub fn listSessions(self: *const Self, gpa: Allocator) Allocator.Error![]SessionInfo {
            const out = try gpa.alloc(SessionInfo, self.sessions.items.len);
            for (self.sessions.items, 0..) |*s, i| {
                out[i] = self.buildSessionInfo(s);
            }
            return out;
        }

        /// Returns metadata for a single persistent session, or `null` if unknown.
        pub fn sessionInfo(self: *const Self, session_id: SessionId) ?SessionInfo {
            const sidx = self.findSessionIndex(session_id) orelse return null;
            return self.buildSessionInfo(&self.sessions.items[sidx]);
        }

        /// Returns the exact token history of persistent session `session_id`, or `null`.
        pub fn sessionTokens(self: *const Self, session_id: SessionId) ?[]const u32 {
            const sidx = self.findSessionIndex(session_id) orelse return null;
            return self.sessions.items[sidx].tokens.items;
        }

        fn buildSessionInfo(self: *const Self, s: *const Session) SessionInfo {
            var shared: usize = 0;
            var private: usize = 0;
            for (s.pages.items) |p| {
                if (self.pool.refCount(p) > 1) shared += 1 else private += 1;
            }
            return .{
                .id = s.id,
                .parent_id = s.parent_id,
                .token_count = s.tokens.items.len,
                .kv_pos = s.kv_pos,
                .total_pages = s.pages.items.len,
                .shared_pages = shared,
                .private_pages = private,
                .resident_slot = s.resident_slot,
                .busy = s.busy,
            };
        }

        fn findSessionIndex(self: *const Self, id: SessionId) ?usize {
            for (self.sessions.items, 0..) |*s, i| {
                if (s.id == id) return i;
            }
            return null;
        }

        fn hasResidentIdleSession(self: *const Self) bool {
            for (self.slot_session) |sid| {
                if (sid != null) return true;
            }
            return false;
        }

        fn findStrictlyFreeSlot(self: *const Self) ?u32 {
            for (0..max_slots) |i| {
                if (self.slot_owner[i] == null and self.slot_session[i] == null) return @intCast(i);
            }
            return null;
        }

        /// Acquires a VRAM slot, parking an idle resident session to host RAM if needed.
        fn acquireSlotForIdle(self: *Self) Error!?u32 {
            if (self.findStrictlyFreeSlot()) |s| return s;
            for (0..max_slots) |i| {
                if (self.slot_owner[i] == null and self.slot_session[i] != null) {
                    const sid = self.slot_session[i].?;
                    try self.parkSessionSlot(sid);
                    return @intCast(i);
                }
            }
            return null;
        }

        fn parkSessionSlot(self: *Self, session_id: SessionId) Error!void {
            const sidx = self.findSessionIndex(session_id) orelse return;
            const sess = &self.sessions.items[sidx];
            const slot = sess.resident_slot orelse return;
            if (sess.kv_pos > 0) {
                const snap = try self.saveSlotSnapshot(slot);
                if (sess.snapshot) |*old| old.deinit(self.gpa);
                sess.snapshot = snap;
            }
            self.slot_session[slot] = null;
            sess.resident_slot = null;
        }

        fn ensureSessionWritablePages(
            self: *Self,
            sess: *Session,
            slot: u32,
            write_first: usize,
            last_logical_page: usize,
            uploaded_pages: *usize,
        ) Error!void {
            const need_len = last_logical_page + 1;
            if (need_len > main_layout.max_pages) return error.ContextExceeded;
            var dirty_from: usize = uploaded_pages.*;

            while (sess.pages.items.len < need_len) {
                const p = try self.allocPageOrEvict();
                errdefer self.pool.release(p);
                try sess.pages.append(self.gpa, p);
            }

            const cow_start = @min(write_first, sess.pages.items.len);
            for (cow_start..need_len) |lp| {
                const cur_phys = sess.pages.items[lp];
                if (self.pool.isShared(cur_phys)) {
                    const new_phys = try self.allocPageOrEvict();
                    try self.copyPhysicalPageAsync(cur_phys, new_phys);
                    self.pool.release(cur_phys);
                    sess.pages.items[lp] = new_phys;
                    if (lp < dirty_from) dirty_from = lp;
                }
            }

            if (dirty_from < sess.pages.items.len) {
                try self.uploadPageTable(slot, @intCast(dirty_from), sess.pages.items[dirty_from..]);
                uploaded_pages.* = sess.pages.items.len;
            }
            if (self.pool.takeHotFlushNeeded()) {
                try self.clearKvHotMetaAsync();
            }
        }

        fn prefillSessionToEnd(self: *Self, sess: *Session, slot: u32) Error!void {
            var uploaded_pages: usize = sess.pages.items.len;
            const target = sess.tokens.items.len;
            const is_multimodal = sess.images.items.len > 0;
            while (sess.kv_pos < target) {
                const remaining = target - sess.kv_pos;
                const eff_chunk: u32 = if (self.arbiter.isAudioActive()) @min(self.prefill_chunk, 128) else self.prefill_chunk;
                const max_c: usize = if (self.prefill_gpu != null) eff_chunk else 1;
                const raw_chunk = @min(max_c, remaining);
                const chunk = if (self.prefill_gpu != null) prefill_ladder.snap(raw_chunk) else raw_chunk;

                const first_lp = sess.kv_pos >> page_shift;
                const last_lp = (sess.kv_pos + chunk - 1) >> page_shift;
                try self.ensureSessionWritablePages(sess, slot, first_lp, last_lp, &uploaded_pages);

                for (0..chunk) |i| {
                    const gpos = sess.kv_pos + i;
                    var tok_id = sess.tokens.items[gpos];
                    if (is_multimodal) {
                        for (sess.images.items) |im| {
                            if (gpos >= im.token_offset and gpos < im.token_offset + im.nTokens()) {
                                tok_id = runtime.abi.Step.ext_embd_sentinel;
                                break;
                            }
                        }
                    }
                    self.tok_batch[i] = tok_id;
                    if (comptime Spec.has_ple) {
                        const pv = try self.ple.gather(self.io, sess.tokens.items, gpos);
                        @memcpy(self.ple_batch[i * ple_dim ..][0..ple_dim], pv);
                    }
                }

                if (self.prefill_gpu) |*p| {
                    try self.main_gpu.wait();
                    const slot_arr = [_]u32{slot};
                    const step_flags: u32 = runtime.abi.Step.flag_slot_direct |
                        (if (is_multimodal) runtime.abi.Step.flag_ext_embd | runtime.abi.Step.flag_mrope else 0);
                    try p.setStepFlagsAsync(step_flags);
                    try p.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
                    try p.setPositionAsync(@intCast(sess.kv_pos));
                    try p.setRowsAsync(@intCast(chunk));
                    try p.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..chunk]));
                    if (comptime Spec.has_ple) try p.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. chunk * ple_dim]));
                    if (is_multimodal) {
                        var prev_mrope: [12]u32 = @splat(0);
                        if (sess.kv_pos > 0) {
                            const start_prev = if (sess.kv_pos >= 4) sess.kv_pos - 4 else 0;
                            for (start_prev..sess.kv_pos) |pp| {
                                const s_off = (pp & 3) * 3;
                                prev_mrope[s_off + 0] = sess.mrope_pos.items[pp][0];
                                prev_mrope[s_off + 1] = sess.mrope_pos.items[pp][1];
                                prev_mrope[s_off + 2] = sess.mrope_pos.items[pp][2];
                            }
                        }
                        try p.writeRowsAsync("mrope_pos", std.mem.sliceAsBytes(sess.mrope_pos.items[sess.kv_pos .. sess.kv_pos + chunk]));
                        try p.writeRegister("mrope_prev_pos", std.mem.sliceAsBytes(&prev_mrope));
                        const d_model = main_model.dims.d_model;
                        for (sess.images.items) |im| {
                            const ov_lo = @max(sess.kv_pos, im.token_offset);
                            const ov_hi = @min(sess.kv_pos + chunk, im.token_offset + im.nTokens());
                            if (ov_lo < ov_hi) {
                                const first_row: u32 = @intCast(ov_lo - sess.kv_pos);
                                const img_off = (ov_lo - im.token_offset) * d_model;
                                const img_len = (ov_hi - ov_lo) * d_model;
                                try p.writeRowSliceAsync("embd", first_row, std.mem.sliceAsBytes(im.embd[img_off .. img_off + img_len]));
                            }
                        }
                    }
                    const use_graph = !is_multimodal and prefill_ladder.isGraph(chunk);
                    try p.enqueue(if (use_graph) .ops_graph else .ops);
                    try p.wait();
                } else {
                    const pos_arr = [_]u32{@intCast(sess.kv_pos)};
                    const delta_arr = [_]u32{0};
                    const slot_arr = [_]u32{slot};
                    try self.main_gpu.setStepFlagsAsync(runtime.abi.Step.flag_multi_client);
                    try self.main_gpu.setRowsAsync(1);
                    try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..1]));
                    if (comptime Spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0..ple_dim]));
                    try self.main_gpu.writeRowPositionsAsync(&pos_arr);
                    try self.main_gpu.writeRowsAsync("row_rope_delta", std.mem.sliceAsBytes(&delta_arr));
                    try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
                    try self.main_gpu.writeRowsAsync("row_prev_slot", std.mem.sliceAsBytes(&slot_arr));
                    try self.main_gpu.run(.phases_graph);
                }
                sess.kv_pos += chunk;
            }
        }

        // ---- Admission & Slot Management ----------------------------------------

        fn findFreeSlot(self: *Self) Error!?u32 {
            return self.acquireSlotForIdle();
        }

        fn admitPending(self: *Self) Error!void {
            // Priority 1: resume swapped requests into free slots.
            for (self.requests.items) |*req| {
                if (req.status != .swapped) continue;
                const slot = (try self.findFreeSlot()) orelse return;
                if (self.solo_mtp_req != null) try self.exitSoloMtp();

                self.slot_owner[slot] = req.id;
                req.slot = slot;
                if (req.swapped_snap) |*snap| {
                    try self.restoreSlotSnapshot(slot, snap);
                    snap.deinit(self.gpa);
                    req.swapped_snap = null;
                }
                if (req.pages.items.len > 0) {
                    try self.uploadPageTable(slot, 0, req.pages.items);
                    req.uploaded_pages = req.pages.items.len;
                }
                if (req.pos < req.prompt_len - 1) {
                    req.status = .prefilling;
                } else {
                    if (req.pos == req.prompt_len - 1) req.pending_token = req.tokens.items[req.prompt_len - 1];
                    req.status = .decoding;
                }
            }

            // Priority 2: admit queued requests, matching shared CoW prefix pages from RadixPageCache.
            for (self.requests.items) |*req| {
                if (req.status != .queued) continue;
                const slot = (try self.findFreeSlot()) orelse return;
                if (self.solo_mtp_req != null) try self.exitSoloMtp();

                self.slot_owner[slot] = req.id;
                req.slot = slot;

                // Never append radix-matched pages onto a non-empty `req.pages` (#47).
                if (req.pages.items.len > 0) {
                    for (req.pages.items) |p| self.pool.release(p);
                    req.pages.clearRetainingCapacity();
                    req.uploaded_pages = 0;
                }

                const ram_match = self.radix.matchPrefix(req.cacheKeySlice(req.prompt_len), self.match_pages_scratch);
                var restored_from_disk = false;
                if (self.disk_cache_store != null) {
                    const max_disk_tok = ((req.prompt_len - 1) / disk_cache.segment_tokens) * disk_cache.segment_tokens;
                    if (max_disk_tok > ram_match.matched_tokens) {
                        restored_from_disk = try self.tryRestoreFromDisk(req, slot, ram_match.matched_tokens);
                    }
                }
                if (!restored_from_disk) {
                    const match = self.radix.matchPrefix(req.cacheKeySlice(req.prompt_len), self.match_pages_scratch);
                    if (match.matched_pages > 0 and match.snapshot != null) {
                        try req.pages.ensureTotalCapacity(self.gpa, match.matched_pages);
                        for (self.match_pages_scratch[0..match.matched_pages]) |phys_p| {
                            self.pool.retain(phys_p);
                            req.pages.appendAssumeCapacity(phys_p);
                        }
                        try self.uploadPageTable(slot, 0, req.pages.items);
                        req.uploaded_pages = req.pages.items.len;
                        try self.restoreSlotSnapshot(slot, match.snapshot.?);
                        req.pos = match.matched_tokens;
                        req.last_checkpoint_pos = match.matched_tokens;
                        req.stats.cached_tokens = @intCast(match.matched_tokens);
                    } else {
                        try self.clearSlotStateAsync(slot);
                        req.pos = 0;
                        req.last_checkpoint_pos = 0;
                    }
                }

                if (req.pos < req.prompt_len - 1) {
                    req.status = .prefilling;
                } else {
                    if (req.pos == req.prompt_len - 1) req.pending_token = req.tokens.items[req.prompt_len - 1];
                    req.status = .decoding;
                }
            }
        }

        // ---- Page Allocation & Copy-on-Write ------------------------------------

        fn allocPageOrEvict(self: *Self) Error!u32 {
            if (self.pool.alloc()) |p| return p;
            while (self.radix.evictOneLeaf(&self.pool)) {
                if (self.pool.alloc()) |p| return p;
            }
            return error.OutOfPages;
        }

        /// Ensures logical pages `0 .. last_logical_page` exist in `req.pages`, and
        /// that pages `write_first .. last_logical_page` are exclusively owned
        /// (`ref_count == 1`, performing Copy-on-Write if a tail page is shared).
        fn ensureWritablePages(
            self: *Self,
            req: *Request,
            write_first: usize,
            last_logical_page: usize,
        ) Error!void {
            const need_len = last_logical_page + 1;
            if (need_len > main_layout.max_pages) return error.ContextExceeded;
            var dirty_from: usize = req.uploaded_pages;

            while (req.pages.items.len < need_len) {
                const p = try self.allocPageOrEvict();
                errdefer self.pool.release(p);
                try req.pages.append(self.gpa, p);
            }

            // Copy-on-Write if any page we are about to write is shared with another owner.
            const cow_start = @min(write_first, req.pages.items.len);
            for (cow_start..need_len) |lp| {
                const cur_phys = req.pages.items[lp];
                if (self.pool.isShared(cur_phys)) {
                    const new_phys = try self.allocPageOrEvict();
                    try self.copyPhysicalPageAsync(cur_phys, new_phys);
                    self.pool.release(cur_phys);
                    req.pages.items[lp] = new_phys;
                    if (lp < dirty_from) dirty_from = lp;
                }
            }

            if (dirty_from < req.pages.items.len) {
                try self.uploadPageTable(req.slot.?, @intCast(dirty_from), req.pages.items[dirty_from..]);
                req.uploaded_pages = req.pages.items.len;
            }

            if (self.pool.takeHotFlushNeeded()) {
                try self.clearKvHotMetaAsync();
            }
        }

        // ---- Interleaved Chunked Prefill ----------------------------------------

        fn pickPrefillIndex(self: *const Self) ?usize {
            for (self.requests.items, 0..) |*req, i| {
                if (req.status == .prefilling) return i;
            }
            return null;
        }

        fn runOnePrefillChunk(self: *Self, req_idx: usize) Error!u32 {
            const req = &self.requests.items[req_idx];
            const slot = req.slot.?;
            const prefill_end = req.prompt_len - 1;
            if (req.pos >= prefill_end) {
                req.pending_token = req.tokens.items[prefill_end];
                req.status = .decoding;
                return 0;
            }

            const remaining = prefill_end - req.pos;
            const eff_chunk: u32 = if (self.arbiter.isAudioActive()) @min(self.prefill_chunk, 128) else self.prefill_chunk;
            const max_c: usize = if (self.prefill_gpu != null) eff_chunk else 1;
            var chunk = @min(max_c, remaining);

            // Land cleanly on the prompt's deepest 1,024-token L3 segment boundary (when
            // L3 disk cache is active) and deepest 64-token L2 page boundary so we can
            // persist exact RecurrentSnapshots for sibling clients and server restarts.
            const deepest_page_tok = (prefill_end / page_size) * page_size;
            const deepest_seg_tok = (prefill_end / disk_cache.segment_tokens) * disk_cache.segment_tokens;
            const persist_disk = (self.disk_cache_store != null) and (req.opts.cache_policy != .ephemeral);
            if (persist_disk and deepest_seg_tok > req.pos and req.pos + chunk > deepest_seg_tok) {
                chunk = deepest_seg_tok - req.pos;
            } else if (deepest_page_tok > req.pos and req.pos + chunk > deepest_page_tok) {
                chunk = deepest_page_tok - req.pos;
            }
            if (self.prefill_gpu != null) chunk = prefill_ladder.snap(chunk);

            const first_lp = req.pos >> page_shift;
            const last_lp = (req.pos + chunk - 1) >> page_shift;
            try self.ensureWritablePages(req, first_lp, last_lp);

            const is_multimodal = req.images.len > 0;
            const ple_hit = comptime_ple: {
                if (comptime !Spec.has_ple) break :comptime_ple false;
                if (self.prefetched_ple_req_id == req.id and
                    self.prefetched_ple_pos == req.pos and
                    self.prefetched_ple_len == chunk)
                {
                    const tmp = self.ple_batch;
                    self.ple_batch = self.ple_batch_next;
                    self.ple_batch_next = tmp;
                    self.prefetched_ple_req_id = 0;
                    break :comptime_ple true;
                }
                break :comptime_ple false;
            };
            for (0..chunk) |i| {
                const gpos = req.pos + i;
                var tok_id = req.tokens.items[gpos];
                if (is_multimodal) {
                    for (req.images) |im| {
                        if (gpos >= im.token_offset and gpos < im.token_offset + im.nTokens()) {
                            tok_id = runtime.abi.Step.ext_embd_sentinel;
                            break;
                        }
                    }
                }
                self.tok_batch[i] = tok_id;
                if (comptime Spec.has_ple) {
                    if (!ple_hit) {
                        const pv = try self.ple.gather(self.io, req.tokens.items[0..req.prompt_len], gpos);
                        @memcpy(self.ple_batch[i * ple_dim ..][0..ple_dim], pv);
                    }
                }
            }

            if (self.prefill_gpu) |*p| {
                // Ensure page-table / slot-clear / hot-meta writes on `main_gpu.stream` are visible.
                try self.main_gpu.wait();
                const slot_arr = [_]u32{slot};
                const step_flags: u32 = runtime.abi.Step.flag_slot_direct |
                    (if (is_multimodal) runtime.abi.Step.flag_ext_embd | runtime.abi.Step.flag_mrope else 0);
                try p.setStepFlagsAsync(step_flags);
                try p.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
                try p.setPositionAsync(@intCast(req.pos));
                try p.setRowsAsync(@intCast(chunk));
                try p.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..chunk]));
                if (comptime Spec.has_ple) try p.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. chunk * ple_dim]));
                if (is_multimodal) {
                    var prev_mrope: [12]u32 = @splat(0);
                    if (req.pos > 0) {
                        const start_prev = if (req.pos >= 4) req.pos - 4 else 0;
                        for (start_prev..req.pos) |pp| {
                            const s_off = (pp & 3) * 3;
                            prev_mrope[s_off + 0] = req.mrope_pos[pp][0];
                            prev_mrope[s_off + 1] = req.mrope_pos[pp][1];
                            prev_mrope[s_off + 2] = req.mrope_pos[pp][2];
                        }
                    }
                    try p.writeRowsAsync("mrope_pos", std.mem.sliceAsBytes(req.mrope_pos[req.pos .. req.pos + chunk]));
                    try p.writeRegister("mrope_prev_pos", std.mem.sliceAsBytes(&prev_mrope));
                    const d_model = main_model.dims.d_model;
                    for (req.images) |im| {
                        const ov_lo = @max(req.pos, im.token_offset);
                        const ov_hi = @min(req.pos + chunk, im.token_offset + im.nTokens());
                        if (ov_lo < ov_hi) {
                            const first_row: u32 = @intCast(ov_lo - req.pos);
                            const img_off = (ov_lo - im.token_offset) * d_model;
                            const img_len = (ov_hi - ov_lo) * d_model;
                            try p.writeRowSliceAsync("embd", first_row, std.mem.sliceAsBytes(im.embd[img_off .. img_off + img_len]));
                        }
                    }
                }
                const use_graph = !is_multimodal and prefill_ladder.isGraph(chunk);
                try p.enqueue(if (use_graph) .ops_graph else .ops);
                // Overlap CPU PLE gather for the next prefill chunk with GPU execution of this chunk.
                if (comptime Spec.has_ple) {
                    const next_pos = req.pos + chunk;
                    if (next_pos < prefill_end) {
                        const next_rem = prefill_end - next_pos;
                        var next_chunk = @min(max_c, next_rem);
                        if (persist_disk and deepest_seg_tok > next_pos and next_pos + next_chunk > deepest_seg_tok) {
                            next_chunk = deepest_seg_tok - next_pos;
                        } else if (deepest_page_tok > next_pos and next_pos + next_chunk > deepest_page_tok) {
                            next_chunk = deepest_page_tok - next_pos;
                        }
                        next_chunk = prefill_ladder.snap(next_chunk);
                        for (0..next_chunk) |ni| {
                            const pv = try self.ple.gather(self.io, req.tokens.items[0..req.prompt_len], next_pos + ni);
                            @memcpy(self.ple_batch_next[ni * ple_dim ..][0..ple_dim], pv);
                        }
                        self.prefetched_ple_req_id = req.id;
                        self.prefetched_ple_pos = next_pos;
                        self.prefetched_ple_len = next_chunk;
                    }
                }
                try p.wait();
            } else {
                // 1-token fallback on `main_gpu` when no companion prefill engine was provided.
                const pos_arr = [_]u32{@intCast(req.pos)};
                const delta_arr = [_]u32{0};
                const slot_arr = [_]u32{slot};
                try self.main_gpu.setStepFlagsAsync(runtime.abi.Step.flag_multi_client);
                try self.main_gpu.setRowsAsync(1);
                try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..1]));
                if (comptime Spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0..ple_dim]));
                try self.main_gpu.writeRowPositionsAsync(&pos_arr);
                try self.main_gpu.writeRowsAsync("row_rope_delta", std.mem.sliceAsBytes(&delta_arr));
                try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
                try self.main_gpu.writeRowsAsync("row_prev_slot", std.mem.sliceAsBytes(&slot_arr));
                try self.main_gpu.run(.phases_graph);
            }

            req.pos += chunk;

            // Checkpoint full 64-token pages into L2 RadixPageCache and full 1,024-token
            // Merkle segments into L3 DiskCache (`#68`, `#69`). Ephemeral requests skip
            // all cache writes while still enjoying read hits.
            if (req.opts.cache_policy != .ephemeral) {
                const want_l2_ckpt = self.radix.max_checkpoint_bytes > 0 and
                    req.pos >= page_size and
                    (req.pos % page_size) == 0 and
                    req.pos > req.last_checkpoint_pos and
                    (req.pos == deepest_page_tok or req.pos - req.last_checkpoint_pos >= 4096);
                const cur_segs = req.pos / disk_cache.segment_tokens;
                const at_seg_boundary = req.pos >= disk_cache.segment_tokens and (req.pos % disk_cache.segment_tokens) == 0;
                const want_l3_snap = persist_disk and at_seg_boundary and
                    (req.pos == deepest_seg_tok or cur_segs >= req.last_disk_snap_seg + 16);

                if (want_l2_ckpt or want_l3_snap) {
                    var snap = try self.saveSlotSnapshot(slot);
                    if (persist_disk and cur_segs > 0) {
                        try self.persistPrefixToDisk(req, req.pos, if (want_l3_snap) &snap else null, req.pos == deepest_seg_tok);
                    }
                    if (want_l2_ckpt) {
                        const n_pages = req.pos / page_size;
                        try self.radix.insertChainWithMeta(
                            &self.pool,
                            req.cacheKeySlice(req.pos),
                            req.pages.items[0..n_pages],
                            snap,
                            req.opts.cache_namespace_hash,
                            req.opts.cache_policy == .pin,
                        );
                        req.last_checkpoint_pos = req.pos;
                    } else {
                        snap.deinit(self.gpa);
                    }
                } else if (persist_disk and cur_segs > req.last_disk_seg) {
                    try self.persistPrefixToDisk(req, req.pos, null, false);
                }
            }

            if (req.pos == prefill_end) {
                req.pending_token = req.tokens.items[prefill_end];
                req.status = .decoding;
            }
            return @intCast(chunk);
        }

        // ---- Batched Multi-Client Decode ----------------------------------------

        fn collectDecodeBatch(self: *Self, out: *[max_rows]usize) usize {
            const total = self.requests.items.len;
            if (total == 0) return 0;
            if (self.decode_cursor >= total) self.decode_cursor = 0;

            var count: usize = 0;
            for (0..total) |off| {
                const idx = (self.decode_cursor + off) % total;
                if (self.requests.items[idx].status == .decoding) {
                    out[count] = idx;
                    count += 1;
                    if (count == max_rows) {
                        self.decode_cursor = (idx + 1) % total;
                        return count;
                    }
                }
            }
            self.decode_cursor = 0;
            return count;
        }

        fn stepBatchedDecode(self: *Self, batch: []const usize) Error!void {
            const b_len: u32 = @intCast(batch.len);
            var row_pos: [max_rows]u32 = @splat(0);
            var row_rope_delta: [max_rows]u32 = @splat(0);
            var row_slot: [max_rows]u32 = @splat(0);
            var need_host_logits = false;

            for (batch, 0..) |req_idx, bi| {
                const req = &self.requests.items[req_idx];
                const lp = req.pos >> page_shift;
                try self.ensureWritablePages(req, lp, lp);

                self.tok_batch[bi] = req.pending_token;
                row_pos[bi] = @intCast(req.pos);
                row_rope_delta[bi] = req.rope_delta;
                row_slot[bi] = req.slot.?;
                if (!req.opts.sampling.isGreedy() or req.tool_mask.needsHostLogits(req.in_thinking)) {
                    need_host_logits = true;
                }

                if (comptime Spec.has_ple) {
                    const pv = try self.ple.gather(self.io, req.tokens.items, req.pos);
                    @memcpy(self.ple_batch[bi * ple_dim ..][0..ple_dim], pv);
                }
            }

            try self.main_gpu.setStepFlagsAsync(runtime.abi.Step.flag_multi_client);
            try self.main_gpu.setRowsAsync(b_len);
            try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..b_len]));
            if (comptime Spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. b_len * ple_dim]));
            try self.main_gpu.writeRowPositionsAsync(row_pos[0..b_len]);
            try self.main_gpu.writeRowsAsync("row_rope_delta", std.mem.sliceAsBytes(row_rope_delta[0..b_len]));
            try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(row_slot[0..b_len]));
            try self.main_gpu.writeRowsAsync("row_prev_slot", std.mem.sliceAsBytes(row_slot[0..b_len]));
            try self.main_gpu.enqueue(.phases_graph);

            var next_toks: [max_rows]u32 = @splat(0);
            if (!need_host_logits) {
                var top1_buf: [2 * max_rows]u32 = undefined;
                try self.main_gpu.readInts("top1", top1_buf[0 .. 2 * b_len]);
                for (batch, 0..) |req_idx, bi| {
                    const req = &self.requests.items[req_idx];
                    next_toks[bi] = top1_buf[2 * bi];
                    if (req.tool_mask.blocksTop1(next_toks[bi], req.in_thinking)) {
                        need_host_logits = true;
                    }
                }
            }
            if (need_host_logits) {
                try self.main_gpu.readRows("logits", self.logits_batch[0 .. b_len * vocab_size]);
                for (batch, 0..) |req_idx, bi| {
                    const req = &self.requests.items[req_idx];
                    const row_logits = self.logits_batch[bi * vocab_size ..][0..vocab_size];
                    if (req.tool_mask.isEnabled()) {
                        req.tool_mask.applyMask(row_logits, self.tok.vocab, req.in_thinking);
                    }
                    next_toks[bi] = req.samp.sampleAt(row_logits, req.opts.sampling, req.pos);
                }
            }

            for (batch, 0..) |req_idx, bi| {
                const req = &self.requests.items[req_idx];
                req.pos += 1;
                try self.commitEmittedToken(req, next_toks[bi]);
            }

            if (comptime Spec.is_moe) {
                if (self.elastic_pool) |*ep| {
                    if (!ep.isFullyResident()) {
                        try self.main_gpu.readMoeLog(self.moe_log_buf);
                        try ep.onDecodeStep(self.moe_log_buf, max_rows, b_len, self.main_gpu.stream);
                    }
                }
            }
        }

        // ---- Dynamic Solo MTP Fast Path -----------------------------------------

        fn enterSoloMtp(self: *Self, req: *Request) Error!void {
            if (self.solo_mtp_req == req.id) return;
            if (self.solo_mtp_req != null) try self.exitSoloMtp();

            const slot = req.slot.?;
            // Solo MTP uses the multi-slot `ssm_state` ring buffer; assert exclusivity (#61).
            std.debug.assert(!self.hasResidentIdleSession());
            for (self.slot_owner, 0..) |owner, s| {
                if (s != slot) std.debug.assert(owner == null);
            }
            const ring_slot: u32 = @intCast((req.pos + ssm_slots - 1) % ssm_slots);
            if (slot != ring_slot) {
                try self.copySsmStateOnlyAsync(slot, ring_slot);
            }
            try self.mtp_gpu.?.reset();
            self.solo_mtp_req = req.id;
            self.solo_mtp_pos = 0;
            self.solo_mtp_have_h = false;
            self.solo_mtp_pending = 0;
            self.solo_mtp_pending_from_main = false;
        }

        fn exitSoloMtp(self: *Self) Error!void {
            const id = self.solo_mtp_req orelse return;
            self.solo_mtp_req = null;
            self.solo_mtp_have_h = false;
            self.solo_mtp_pending = 0;
            self.solo_mtp_pending_from_main = false;

            const idx = self.findReqIndex(id) orelse return;
            const req = &self.requests.items[idx];
            const slot = req.slot orelse return;
            const ring_slot: u32 = @intCast((req.pos + ssm_slots - 1) % ssm_slots);
            if (slot != ring_slot) {
                try self.copySsmStateOnlyAsync(ring_slot, slot);
            }
            try self.main_gpu.wait();
        }

        fn stepSoloMtp(self: *Self, req_idx: usize) Error!u32 {
            const req = &self.requests.items[req_idx];
            try self.enterSoloMtp(req);

            const slot = req.slot.?;
            const slot_arr = [_]u32{slot};

            // First solo step after entering MTP: run 1 backbone row to seed `prev_h_dev`.
            if (!self.solo_mtp_have_h) {
                const lp = req.pos >> page_shift;
                try self.ensureWritablePages(req, lp, lp);

                self.tok_batch[0] = req.pending_token;
                if (comptime Spec.has_ple) {
                    const pv = try self.ple.gather(self.io, req.tokens.items, req.pos);
                    @memcpy(self.ple_batch[0..ple_dim], pv);
                }

                try self.main_gpu.setStepFlagsAsync(0);
                try self.main_gpu.setRopeDeltaAsync(req.rope_delta);
                try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
                try self.main_gpu.setStepAsync(@intCast(req.pos), 1);
                try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..1]));
                if (comptime Spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0..ple_dim]));
                try self.main_gpu.enqueue(.phases_graph);

                var next_tok: u32 = 0;
                if (req.opts.sampling.isGreedy() and !req.tool_mask.needsHostLogits(req.in_thinking)) {
                    var top1: [2]u32 = undefined;
                    try self.main_gpu.readInts("top1", &top1);
                    next_tok = top1[0];
                    if (req.tool_mask.blocksTop1(next_tok, req.in_thinking)) {
                        try self.main_gpu.readRows("logits", self.logits_batch[0..vocab_size]);
                        req.tool_mask.applyMask(self.logits_batch[0..vocab_size], self.tok.vocab, req.in_thinking);
                        next_tok = req.samp.sampleAt(self.logits_batch[0..vocab_size], req.opts.sampling, req.pos);
                    }
                } else {
                    try self.main_gpu.readRows("logits", self.logits_batch[0..vocab_size]);
                    if (req.tool_mask.isEnabled()) {
                        req.tool_mask.applyMask(self.logits_batch[0..vocab_size], self.tok.vocab, req.in_thinking);
                    }
                    next_tok = req.samp.sampleAt(self.logits_batch[0..vocab_size], req.opts.sampling, req.pos);
                }
                try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", 0), hc_row_bytes, self.main_gpu.stream);
                try self.main_gpu.wait();
                self.solo_mtp_have_h = true;

                req.pos += 1;
                try self.commitEmittedToken(req, next_tok);
                return 1;
            }

            // Speculative draft + verify step:
            // - Prompt-lookup n-gram drafts up to `max_rows - 1` (0 GPU cost; huge win on code edits).
            // - Native MTP (`blk.40`) drafts up to `min(max_rows - 1, 5)` gated by `margin_thresh`.
            const mtp = &self.mtp_gpu.?;
            const rem_gen = req.opts.max_tokens - req.stats.completion_tokens;
            const rem_ctx = main_model.limits.max_ctx - req.pos - 1;
            const lookup_max_k: u32 = @intCast(@min(@as(usize, max_rows - 1), @min(rem_gen - 1, rem_ctx)));
            const mtp_max_k: u32 = @min(lookup_max_k, 5);
            if (lookup_max_k == 0) {
                try self.exitSoloMtp();
                const batch = [_]usize{req_idx};
                try self.stepBatchedDecode(&batch);
                return 1;
            }

            var pass_tokens: [max_rows]u32 = undefined;
            pass_tokens[0] = req.pending_token;
            var actual_k: u32 = 0;

            // Draft using O(1) prompt-lookup n-gram first (zero linear scan at 400k-1M ctx),
            // then native MTP (`blk.40`).
            var lookup_k = if (req.opts.prompt_lookup_n == 4)
                self.ngram_index.lookupAndSync(req.id, req.tokens.items, req.pos, lookup_max_k, pass_tokens[1..])
            else if (req.opts.prompt_lookup_n > 0)
                session.lookupNgramDraft(req.tokens.items, req.pos, req.opts.prompt_lookup_n, lookup_max_k, pass_tokens[1..])
            else
                0;
            // Never draft tokens past a stop token (#46).
            if (lookup_k > 0) {
                for (0..lookup_k) |li| {
                    if (self.tok.isStopToken(pass_tokens[1 + li])) {
                        lookup_k = @intCast(li + 1);
                        break;
                    }
                }
            }

            if (lookup_k > 0) {
                actual_k = lookup_k;
                if (self.solo_mtp_pending_from_main) {
                    try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", self.solo_mtp_pending), hc_row_bytes, mtp.stream);
                    if (self.solo_mtp_pending >= 1) {
                        try mtp.setPosition(self.solo_mtp_pos - self.solo_mtp_pending);
                        try mtp.setRows(self.solo_mtp_pending);
                        try mtp.writeRows("tokens", std.mem.sliceAsBytes(self.solo_mtp_pending_toks[0..self.solo_mtp_pending]));
                        try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.main_gpu.registerPtr("res_hc", 0), self.solo_mtp_pending * hc_row_bytes, mtp.stream);
                        try mtp.runGraph(self.catchup_graphs[self.solo_mtp_pending - 1].?);
                    } else {
                        try mtp.wait();
                    }
                    self.solo_mtp_pending = 0;
                    self.solo_mtp_pending_from_main = false;
                }
            } else {
                var d_in: u32 = req.pending_token;
                var d0_rows: u32 = 1;
                var d0_toks: [max_rows]u32 = undefined;
                for (0..mtp_max_k) |d_idx| {
                    if (d_idx == 0) {
                        d0_rows = self.solo_mtp_pending + 1;
                        for (0..self.solo_mtp_pending) |pi| d0_toks[pi] = self.solo_mtp_pending_toks[pi];
                        d0_toks[self.solo_mtp_pending] = req.pending_token;
                        const h_src = if (self.solo_mtp_pending_from_main) self.main_gpu.registerPtr("res_hc", 0) else self.prev_h_dev;
                        try mtp.setStepAsync(self.solo_mtp_pos - self.solo_mtp_pending, d0_rows);
                        try mtp.writeRowsAsync("tokens", std.mem.sliceAsBytes(d0_toks[0..d0_rows]));
                        try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), h_src, d0_rows * hc_row_bytes, mtp.stream);
                        self.solo_mtp_pending = 0;
                        self.solo_mtp_pending_from_main = false;
                    } else {
                        // Draft 1 reads the last row (`d0_rows - 1`) of `draft_0`'s multi-row
                        // catch-up output, matching `session.zig` (#58).
                        const h_src = if (d_idx == 1) mtp.registerPtr("res_hc", d0_rows - 1) else mtp.registerPtr("res_hc", 0);
                        try mtp.setStepAsync(self.solo_mtp_pos + @as(u32, @intCast(d_idx)), 1);
                        try mtp.writeRowsAsync("tokens", std.mem.asBytes(&d_in));
                        try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), h_src, hc_row_bytes, mtp.stream);
                    }
                    try mtp.enqueue(.phases_graph);
                    var mtp_top1: [2]u32 = undefined;
                    try mtp.readInts("top1", &mtp_top1);
                    const draft_tok = mtp_top1[0];
                    const margin: f32 = @bitCast(mtp_top1[1]);
                    pass_tokens[1 + d_idx] = draft_tok;
                    d_in = draft_tok;
                    actual_k += 1;
                    // Stop drafting once a stop token is proposed (#46).
                    if (self.tok.isStopToken(draft_tok)) break;
                    if (req.opts.margin_thresh) |thresh| {
                        if (margin < thresh) break;
                    }
                }
            }

            const verify_rows = 1 + actual_k;
            const first_lp = req.pos >> page_shift;
            const last_lp = (req.pos + verify_rows - 1) >> page_shift;
            try self.ensureWritablePages(req, first_lp, last_lp);

            if (comptime Spec.has_ple) {
                // Gather PLE using a local sliding window so speculative tokens are hashed accurately.
                var local_win: [2 + max_rows]u32 = undefined;
                const prefix_len = @min(@as(usize, 2), req.pos);
                for (0..prefix_len) |i| local_win[i] = req.tokens.items[req.pos - prefix_len + i];
                for (0..verify_rows) |i| local_win[prefix_len + i] = pass_tokens[i];
                for (0..verify_rows) |i| {
                    const pv = try self.ple.gather(self.io, local_win[0 .. prefix_len + verify_rows], prefix_len + i);
                    @memcpy(self.ple_batch[i * ple_dim ..][0..ple_dim], pv);
                }
            }

            try self.main_gpu.setStepFlagsAsync(0);
            try self.main_gpu.setRopeDeltaAsync(req.rope_delta);
            try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
            try self.main_gpu.setStepAsync(@intCast(req.pos), verify_rows);
            try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(pass_tokens[0..verify_rows]));
            if (comptime Spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. verify_rows * ple_dim]));
            try self.main_gpu.enqueue(.phases_graph);

            var accepted: u32 = 0;
            var emitted: [max_rows]u32 = undefined;
            const mask_on = req.tool_mask.isEnabled();
            var sim_thinking = req.in_thinking;
            if (req.opts.sampling.isGreedy()) {
                var verify_top1: [2 * max_rows]u32 = undefined;
                try self.main_gpu.readInts("top1", verify_top1[0 .. 2 * verify_rows]);
                var have_host_logits = false;
                var i: u32 = 0;
                while (i < actual_k) : (i += 1) {
                    var top = verify_top1[2 * i];
                    if (mask_on and req.tool_mask.blocksTop1(top, sim_thinking)) {
                        if (!have_host_logits) {
                            try self.main_gpu.readRows("logits", self.logits_batch[0 .. verify_rows * vocab_size]);
                            have_host_logits = true;
                        }
                        const row_logits = self.logits_batch[i * vocab_size ..][0..vocab_size];
                        req.tool_mask.applyMask(row_logits, self.tok.vocab, sim_thinking);
                        top = req.samp.sampleAt(row_logits, req.opts.sampling, req.pos + i);
                    }
                    emitted[i] = top;
                    var next_thinking = sim_thinking;
                    if (self.tok.think_start_id) |ts| {
                        if (top == ts) next_thinking = true;
                    }
                    if (self.tok.think_end_id) |te| {
                        if (top == te) next_thinking = false;
                    }
                    const must_mask_next = mask_on and
                        (req.tool_mask.triggersHeaderOnToken(top, sim_thinking) or
                            (sim_thinking and !next_thinking and req.tool_mask.mode == .required and req.tool_mask.tool_calls_started == 0));
                    sim_thinking = next_thinking;
                    if (must_mask_next) break;
                    if (top == pass_tokens[i + 1]) {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                if (accepted == actual_k) {
                    var bonus = verify_top1[2 * actual_k];
                    if (mask_on and req.tool_mask.blocksTop1(bonus, sim_thinking)) {
                        if (!have_host_logits) {
                            try self.main_gpu.readRows("logits", self.logits_batch[0 .. verify_rows * vocab_size]);
                        }
                        const bonus_logits = self.logits_batch[actual_k * vocab_size ..][0..vocab_size];
                        req.tool_mask.applyMask(bonus_logits, self.tok.vocab, sim_thinking);
                        bonus = req.samp.sampleAt(bonus_logits, req.opts.sampling, req.pos + actual_k);
                    }
                    emitted[actual_k] = bonus;
                }
            } else {
                try self.main_gpu.readRows("logits", self.logits_batch[0 .. verify_rows * vocab_size]);
                var i: u32 = 0;
                while (i < actual_k) : (i += 1) {
                    const row_logits = self.logits_batch[i * vocab_size ..][0..vocab_size];
                    if (mask_on) req.tool_mask.applyMask(row_logits, self.tok.vocab, sim_thinking);
                    const outcome = req.samp.verifyDraftAt(pass_tokens[i + 1], row_logits, req.opts.sampling, req.pos + i);
                    emitted[i] = outcome.token;
                    var next_thinking = sim_thinking;
                    if (self.tok.think_start_id) |ts| {
                        if (outcome.token == ts) next_thinking = true;
                    }
                    if (self.tok.think_end_id) |te| {
                        if (outcome.token == te) next_thinking = false;
                    }
                    const must_mask_next = mask_on and
                        (req.tool_mask.triggersHeaderOnToken(outcome.token, sim_thinking) or
                            (sim_thinking and !next_thinking and req.tool_mask.mode == .required and req.tool_mask.tool_calls_started == 0));
                    sim_thinking = next_thinking;
                    if (must_mask_next) break;
                    if (outcome.accepted) {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                if (accepted == actual_k) {
                    const bonus_logits = self.logits_batch[actual_k * vocab_size ..][0..vocab_size];
                    if (mask_on) req.tool_mask.applyMask(bonus_logits, self.tok.vocab, sim_thinking);
                    emitted[actual_k] = req.samp.sampleAt(bonus_logits, req.opts.sampling, req.pos + actual_k);
                }
            }

            const n_emit = 1 + accepted;
            req.stats.mtp_drafted += actual_k;
            req.stats.mtp_accepted += accepted;

            // Advance `req.pos` one token at a time alongside `commitEmittedToken`
            // so an early stop token (EOS / stop sequence / max_tokens) on `emitted[i]`
            // calls `finishRequest` with exact `req.pos` (matching `req.tokens.items`
            // and the `ssm_state` ring slot for token `i`, never overshooting past EOS).
            var committed: u32 = 0;
            for (0..n_emit) |i| {
                req.pos += 1;
                committed += 1;
                try self.commitEmittedToken(req, emitted[i]);
                if (req.status != .decoding) break;
            }

            if (req.status == .decoding) {
                if (lookup_k > 0) {
                    // Prompt-lookup skipped running `pass_tokens[0]` through MTP: catch up
                    // all `n_emit = 1 + accepted` rows now and refresh `prev_h_dev` (#58).
                    const catch_rows = n_emit;
                    try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.prev_h_dev, hc_row_bytes, mtp.stream);
                    if (accepted >= 1) {
                        try cuda.memory.copyDtoDAsync(
                            mtp.registerPtr("mtp_h", 1),
                            self.main_gpu.registerPtr("res_hc", 0),
                            accepted * hc_row_bytes,
                            mtp.stream,
                        );
                    }
                    try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", accepted), hc_row_bytes, mtp.stream);
                    try mtp.setPosition(self.solo_mtp_pos);
                    try mtp.setRows(catch_rows);
                    try mtp.writeRows("tokens", std.mem.sliceAsBytes(pass_tokens[0..catch_rows]));
                    try mtp.runGraph(self.catchup_graphs[catch_rows - 1].?);
                    self.solo_mtp_pos += n_emit;
                    self.solo_mtp_pending = 0;
                    self.solo_mtp_pending_from_main = false;
                } else {
                    // Defer catch-up of accepted drafts `pass_tokens[1..1+accepted]` into
                    // next step's `draft_0` (`rows = accepted + 1`), matching `session.zig` (#58).
                    self.solo_mtp_pos += n_emit;
                    self.solo_mtp_pending = accepted;
                    self.solo_mtp_pending_from_main = true;
                    for (0..accepted) |i| self.solo_mtp_pending_toks[i] = pass_tokens[i + 1];
                }
            }
            if (comptime Spec.is_moe) {
                if (self.elastic_pool) |*ep| {
                    if (!ep.isFullyResident()) {
                        try self.main_gpu.readMoeLog(self.moe_log_buf);
                        try ep.onDecodeStep(self.moe_log_buf, max_rows, verify_rows, self.main_gpu.stream);
                    }
                }
            }
            return committed;
        }

        // ---- Token Emission & Completion ----------------------------------------

        fn commitEmittedToken(self: *Self, req: *Request, tok_id: u32) Error!void {
            const now = std.Io.Timestamp.now(self.io, .awake);
            if (req.t_decode_start == null) {
                req.t_decode_start = now;
                const ttft_ns: u64 = @intCast(req.t_submit.untilNow(self.io, .awake).toNanoseconds());
                req.stats.ttft_ms = @as(f64, @floatFromInt(ttft_ns)) / 1e6;
                const prefill_new = req.stats.prompt_tokens - req.stats.cached_tokens;
                if (ttft_ns > 0 and prefill_new > 0) {
                    req.stats.prompt_per_second = @as(f64, @floatFromInt(prefill_new)) / (@as(f64, @floatFromInt(ttft_ns)) / 1e9);
                }
            }

            try req.tokens.append(self.gpa, tok_id);
            if (req.cache_tokens.items.len > 0) try req.cache_tokens.append(self.gpa, tok_id);
            req.pending_token = tok_id;

            if (try self.handleEmittedToken(req, tok_id)) {
                req.stats.finish_reason = .stop;
                try self.finishRequest(req);
                return;
            }

            req.stats.completion_tokens += 1;
            if (req.stats.completion_tokens >= req.opts.max_tokens or req.pos + 1 >= main_model.limits.max_ctx) {
                req.stats.finish_reason = .length;
                try self.finishRequest(req);
                return;
            }
        }

        fn handleEmittedToken(self: *Self, req: *Request, id: u32) Error!bool {
            if (self.tok.isStopToken(id)) return true;
            if (self.tok.think_start_id) |ts| {
                if (id == ts) {
                    if (try self.flushDecoder(req)) return true;
                    req.in_thinking = true;
                    return false;
                }
            }
            if (self.tok.think_end_id) |te| {
                if (id == te) {
                    if (try self.flushDecoder(req)) return true;
                    req.in_thinking = false;
                    return false;
                }
            }
            const piece = self.tok.tokenBytes(id);
            if (req.tool_mask.isEnabled()) {
                req.tool_mask.onToken(id, piece, req.in_thinking);
            }
            self.delta_buf.clearRetainingCapacity();
            try req.stream_dec.push(piece, self.gpa, &self.delta_buf);
            const kind: session.DeltaKind = if (req.in_thinking) .reasoning else .content;
            return try req.stop_matcher.push(self.gpa, kind, self.delta_buf.items, req.sink);
        }

        fn flushDecoder(self: *Self, req: *Request) Error!bool {
            self.delta_buf.clearRetainingCapacity();
            try req.stream_dec.flush(self.gpa, &self.delta_buf);
            const kind: session.DeltaKind = if (req.in_thinking) .reasoning else .content;
            return try req.stop_matcher.push(self.gpa, kind, self.delta_buf.items, req.sink);
        }

        fn finishRequest(self: *Self, req: *Request) Error!void {
            if (self.solo_mtp_req == req.id) try self.exitSoloMtp();

            _ = try self.flushDecoder(req);
            try req.stop_matcher.flush(req.sink);

            if (req.t_decode_start) |t_dec| {
                const dec_ns: u64 = @intCast(t_dec.untilNow(self.io, .awake).toNanoseconds());
                req.stats.decode_ms = @as(f64, @floatFromInt(dec_ns)) / 1e6;
                if (dec_ns > 0 and req.stats.completion_tokens > 0) {
                    req.stats.tok_per_sec = @as(f64, @floatFromInt(req.stats.completion_tokens)) / (@as(f64, @floatFromInt(dec_ns)) / 1e9);
                }
            }

            if (req.session_id) |sid| {
                if (self.findSessionIndex(sid)) |sidx| {
                    const sess = &self.sessions.items[sidx];
                    // Transfer the updated token history, kv_pos, pages, multimodal state, and warm VRAM slot back to the session.
                    sess.tokens.clearRetainingCapacity();
                    try sess.tokens.appendSlice(self.gpa, req.tokens.items);
                    sess.kv_pos = req.pos;
                    for (sess.pages.items) |p| self.pool.release(p);
                    sess.pages.clearRetainingCapacity();
                    try sess.pages.appendSlice(self.gpa, req.pages.items);
                    req.pages.clearRetainingCapacity(); // Ownership of page refs moved to `sess`.
                    req.uploaded_pages = 0;

                    if (req.images.len > 0) {
                        for (sess.images.items) |*im| im.deinit(self.gpa);
                        sess.images.clearRetainingCapacity();
                        try sess.images.appendSlice(self.gpa, req.images);
                        self.gpa.free(req.images);
                        req.images = &.{}; // Ownership of each `embd` moved to `sess.images`.
                        sess.rope_delta = req.rope_delta;

                        sess.mrope_pos.clearRetainingCapacity();
                        try sess.mrope_pos.ensureTotalCapacity(self.gpa, sess.tokens.items.len);
                        sess.mrope_pos.appendSliceAssumeCapacity(req.mrope_pos);
                        var p: usize = req.mrope_pos.len;
                        while (p < sess.tokens.items.len) : (p += 1) {
                            const rp: u32 = @intCast(p - sess.rope_delta);
                            sess.mrope_pos.appendAssumeCapacity(.{ rp, rp, rp });
                        }
                        sess.cache_tokens.clearRetainingCapacity();
                        try sess.cache_tokens.appendSlice(self.gpa, req.cache_tokens.items);
                    }

                    if (sess.snapshot) |*old| {
                        old.deinit(self.gpa);
                        sess.snapshot = null;
                    }
                    if (req.slot) |slot| {
                        self.slot_owner[slot] = null;
                        self.slot_session[slot] = sid;
                        sess.resident_slot = slot;
                        req.slot = null;
                    }
                    sess.busy = false;
                }
            }

            if (req.slot) |slot| {
                const n_pages = req.pos / page_size;
                if (req.opts.cache_policy != .ephemeral and
                    req.tokens.items.len >= req.pos and
                    req.pages.items.len >= n_pages)
                {
                    const want_l2_ckpt = self.radix.max_checkpoint_bytes > 0 and
                        req.pos >= page_size and
                        (req.pos % page_size) == 0 and
                        req.pos > req.last_checkpoint_pos;
                    const persist_disk = self.disk_cache_store != null;
                    const cur_segs = req.pos / disk_cache.segment_tokens;
                    const at_seg_boundary = req.pos >= disk_cache.segment_tokens and (req.pos % disk_cache.segment_tokens) == 0;
                    const want_l3_snap = persist_disk and at_seg_boundary and cur_segs > req.last_disk_snap_seg;

                    if (want_l2_ckpt or want_l3_snap) {
                        var snap = try self.saveSlotSnapshot(slot);
                        if (persist_disk and cur_segs > 0) {
                            try self.persistPrefixToDisk(req, req.pos, if (want_l3_snap) &snap else null, true);
                        }
                        if (want_l2_ckpt) {
                            try self.radix.insertChainWithMeta(
                                &self.pool,
                                req.cacheKeySlice(req.pos),
                                req.pages.items[0..n_pages],
                                snap,
                                req.opts.cache_namespace_hash,
                                req.opts.cache_policy == .pin,
                            );
                            req.last_checkpoint_pos = req.pos;
                        } else {
                            snap.deinit(self.gpa);
                        }
                    } else if (persist_disk and cur_segs > req.last_disk_seg) {
                        try self.persistPrefixToDisk(req, req.pos, null, false);
                    }
                }
                self.slot_owner[slot] = null;
                req.slot = null;
            }

            for (req.pages.items) |p| self.pool.release(p);
            req.pages.clearRetainingCapacity();
            req.uploaded_pages = 0;
            if (req.swapped_snap) |*snap| {
                snap.deinit(self.gpa);
                req.swapped_snap = null;
            }
            req.status = .finished;
        }

        // ---- GPU Slot & Physical Page Helpers (100% Generic via `runtime.Layout`) -

        const idx_k_state_offsets: []const u64 = blk: {
            if (!Spec.has_idx_k) break :blk &.{};
            @setEvalBranchQuota(1_000_000);
            var n: usize = 0;
            for (main_layout.model_bound.visits) |entry| {
                if (entry.visit.layer != null) {
                    for (entry.visit.block.state) |slot| {
                        if (std.mem.eql(u8, slot.field, "idx_k")) n += 1;
                    }
                }
            }
            var out: [n]u64 = undefined;
            var k: usize = 0;
            for (main_layout.model_bound.visits) |entry| {
                if (entry.visit.layer) |l| {
                    for (entry.visit.block.state) |slot| {
                        if (std.mem.eql(u8, slot.field, "idx_k")) {
                            out[k] = main_layout.findStateLoc(l, "idx_k").offset;
                            k += 1;
                        }
                    }
                }
            }
            const frozen = out;
            break :blk &frozen;
        };

        const kv_page_total_bytes: usize = blk: {
            var sum: usize = 0;
            for (main_layout.kv_full_buffers) |kv| {
                sum += @as(usize, page_size) * @as(usize, @intCast(kv.pos_bytes));
            }
            break :blk sum;
        };
        const idx_page_total_bytes: usize = blk: {
            if (!Spec.has_idx_k) break :blk 0;
            const per_layer = if (idx_i8) idx_page_q_bytes + idx_page_scale_bytes else idx_page_f32_bytes;
            break :blk idx_k_state_offsets.len * per_layer;
        };
        const disk_seg_bytes: usize = @as(usize, disk_cache.segment_pages) * (kv_page_total_bytes + idx_page_total_bytes);
        const disk_snap_bytes: usize = blk: {
            var sum: usize = 0;
            for (main_layout.per_slot_state_sizes) |sz| sum += sz;
            break :blk sum;
        };

        fn serializeDiskBlock(self: *Self, phys_pages: []const u32) Error![]u8 {
            std.debug.assert(phys_pages.len == disk_cache.segment_pages);
            const buf = try self.gpa.alloc(u8, disk_seg_bytes);
            errdefer self.gpa.free(buf);

            var off: usize = 0;
            var need_sync = false;
            const stream = self.main_gpu.stream;
            for (phys_pages) |p| {
                for (main_layout.kv_full_buffers) |kv| {
                    const page_bytes: usize = @intCast(@as(u64, page_size) * kv.pos_bytes);
                    if (kv.is_host) {
                        const host = self.main_gpu.host_state.?;
                        const src_off: usize = @intCast(kv.offset + @as(u64, p) * page_bytes);
                        @memcpy(buf[off .. off + page_bytes], host[src_off .. src_off + page_bytes]);
                    } else {
                        try cuda.memory.copyDtoHAsync(
                            buf[off .. off + page_bytes],
                            self.main_gpu.state + kv.offset + @as(u64, p) * page_bytes,
                            stream,
                        );
                        need_sync = true;
                    }
                    off += page_bytes;
                }
                if (comptime Spec.has_idx_k) {
                    for (idx_k_state_offsets) |idx_off| {
                        const idx_base = self.main_gpu.state + idx_off;
                        if (comptime idx_i8) {
                            try cuda.memory.copyDtoHAsync(
                                buf[off .. off + idx_page_q_bytes],
                                idx_base + idx_pool_q_offset_bytes + @as(u64, p) * idx_page_q_bytes,
                                stream,
                            );
                            off += idx_page_q_bytes;
                            try cuda.memory.copyDtoHAsync(
                                buf[off .. off + idx_page_scale_bytes],
                                idx_base + idx_pool_s_offset_bytes + @as(u64, p) * idx_page_scale_bytes,
                                stream,
                            );
                            off += idx_page_scale_bytes;
                        } else {
                            try cuda.memory.copyDtoHAsync(
                                buf[off .. off + idx_page_f32_bytes],
                                idx_base + idx_raw_total_bytes + @as(u64, p) * idx_page_f32_bytes,
                                stream,
                            );
                            off += idx_page_f32_bytes;
                        }
                        need_sync = true;
                    }
                }
            }
            std.debug.assert(off == disk_seg_bytes);
            if (need_sync) try self.main_gpu.wait();
            return buf;
        }

        fn deserializeDiskBlock(self: *Self, phys_pages: []const u32, buf: []const u8) Error!void {
            std.debug.assert(phys_pages.len == disk_cache.segment_pages);
            std.debug.assert(buf.len == disk_seg_bytes);

            var off: usize = 0;
            var need_sync = false;
            const stream = self.main_gpu.stream;
            for (phys_pages) |p| {
                for (main_layout.kv_full_buffers) |kv| {
                    const page_bytes: usize = @intCast(@as(u64, page_size) * kv.pos_bytes);
                    if (kv.is_host) {
                        const host = self.main_gpu.host_state.?;
                        const dst_off: usize = @intCast(kv.offset + @as(u64, p) * page_bytes);
                        @memcpy(host[dst_off .. dst_off + page_bytes], buf[off .. off + page_bytes]);
                    } else {
                        try cuda.memory.copyHtoDAsync(
                            self.main_gpu.state + kv.offset + @as(u64, p) * page_bytes,
                            buf[off .. off + page_bytes],
                            stream,
                        );
                        need_sync = true;
                    }
                    off += page_bytes;
                }
                if (comptime Spec.has_idx_k) {
                    for (idx_k_state_offsets) |idx_off| {
                        const idx_base = self.main_gpu.state + idx_off;
                        if (comptime idx_i8) {
                            try cuda.memory.copyHtoDAsync(
                                idx_base + idx_pool_q_offset_bytes + @as(u64, p) * idx_page_q_bytes,
                                buf[off .. off + idx_page_q_bytes],
                                stream,
                            );
                            off += idx_page_q_bytes;
                            try cuda.memory.copyHtoDAsync(
                                idx_base + idx_pool_s_offset_bytes + @as(u64, p) * idx_page_scale_bytes,
                                buf[off .. off + idx_page_scale_bytes],
                                stream,
                            );
                            off += idx_page_scale_bytes;
                        } else {
                            try cuda.memory.copyHtoDAsync(
                                idx_base + idx_raw_total_bytes + @as(u64, p) * idx_page_f32_bytes,
                                buf[off .. off + idx_page_f32_bytes],
                                stream,
                            );
                            off += idx_page_f32_bytes;
                        }
                        need_sync = true;
                    }
                }
            }
            std.debug.assert(off == disk_seg_bytes);
            if (need_sync) try self.main_gpu.wait();
        }

        fn serializeSnapshot(self: *Self, snap: *const page_cache.RecurrentSnapshot) Error![]u8 {
            const buf = try self.gpa.alloc(u8, disk_snap_bytes);
            errdefer self.gpa.free(buf);
            var off: usize = 0;
            for (snap.buffers) |b| {
                @memcpy(buf[off .. off + b.len], b);
                off += b.len;
            }
            std.debug.assert(off == disk_snap_bytes);
            return buf;
        }

        fn deserializeSnapshot(self: *Self, buf: []const u8) Error!page_cache.RecurrentSnapshot {
            std.debug.assert(buf.len == disk_snap_bytes);
            var snap = try page_cache.RecurrentSnapshot.alloc(self.gpa, main_layout.per_slot_state_sizes);
            errdefer snap.deinit(self.gpa);
            var off: usize = 0;
            for (snap.buffers) |b| {
                @memcpy(b, buf[off .. off + b.len]);
                off += b.len;
            }
            std.debug.assert(off == disk_snap_bytes);
            return snap;
        }

        fn persistPrefixToDisk(
            self: *Self,
            req: *Request,
            upto_pos: usize,
            snap: ?*const page_cache.RecurrentSnapshot,
            force_snap: bool,
        ) Error!void {
            const dc = self.disk_cache_store orelse return;
            if (req.opts.cache_policy == .ephemeral or disk_seg_bytes == 0 or disk_snap_bytes == 0) return;
            const seg_tok = disk_cache.segment_tokens;
            const total_segs = upto_pos / seg_tok;
            if (total_segs == 0) return;

            const keys = req.cacheKeySlice(total_segs * seg_tok);
            const pinned = (req.opts.cache_policy == .pin);
            const ns_hash = req.opts.cache_namespace_hash;

            var parent_h: u64 = 0;
            var tail_h: u64 = 0;
            var tail_parent_h: u64 = 0;
            for (0..total_segs) |s| {
                const seg_keys = keys[s * seg_tok .. (s + 1) * seg_tok];
                const h = disk_cache.stepHash(parent_h, self.disk_schema_fp, seg_keys);
                if (s >= req.last_disk_seg and !dc.hasBlock(h)) {
                    const p0 = s * disk_cache.segment_pages;
                    const phys = req.pages.items[p0 .. p0 + disk_cache.segment_pages];
                    const payload = try self.serializeDiskBlock(phys);
                    dc.enqueueBlock(h, parent_h, @intCast(s + 1), pinned, ns_hash, payload);
                }
                tail_parent_h = parent_h;
                tail_h = h;
                parent_h = h;
            }
            req.last_disk_seg = @max(req.last_disk_seg, total_segs);

            if (snap) |sp| {
                if ((upto_pos % seg_tok) == 0 and
                    (force_snap or total_segs >= req.last_disk_snap_seg + 16) and
                    !dc.hasSnapshot(tail_h))
                {
                    const snap_buf = try self.serializeSnapshot(sp);
                    dc.enqueueSnapshot(tail_h, tail_parent_h, @intCast(total_segs), pinned, ns_hash, snap_buf);
                    req.last_disk_snap_seg = total_segs;
                }
            }
        }

        fn tryRestoreFromDisk(
            self: *Self,
            req: *Request,
            slot: u32,
            ram_match_tokens: usize,
        ) Error!bool {
            const dc = self.disk_cache_store orelse return false;
            if (disk_seg_bytes == 0 or disk_snap_bytes == 0 or req.prompt_len <= disk_cache.segment_tokens) return false;

            const max_segs = @min((req.prompt_len - 1) / disk_cache.segment_tokens, self.disk_seg_hashes_scratch.len);
            if (max_segs * disk_cache.segment_tokens <= ram_match_tokens) return false;

            const t0 = std.Io.Timestamp.now(self.io, .awake);
            const keys = req.cacheKeySlice(max_segs * disk_cache.segment_tokens);
            var parent_h: u64 = 0;
            for (0..max_segs) |s| {
                const seg_keys = keys[s * disk_cache.segment_tokens .. (s + 1) * disk_cache.segment_tokens];
                parent_h = disk_cache.stepHash(parent_h, self.disk_schema_fp, seg_keys);
                self.disk_seg_hashes_scratch[s] = parent_h;
            }

            const dm = dc.matchLongest(self.disk_seg_hashes_scratch[0..max_segs]);
            if (dm.matched_segments == 0 or dm.matched_tokens <= ram_match_tokens) return false;

            const snap_buf = try self.gpa.alloc(u8, disk_snap_bytes);
            defer self.gpa.free(snap_buf);
            dc.readSnapshot(dm.tail_hash, snap_buf) catch return false;

            const seg_buf = try self.gpa.alloc(u8, disk_seg_bytes);
            defer self.gpa.free(seg_buf);

            var loaded_pages: std.ArrayList(u32) = .empty;
            errdefer {
                for (loaded_pages.items) |p| self.pool.release(p);
                loaded_pages.deinit(self.gpa);
            }
            try loaded_pages.ensureTotalCapacity(self.gpa, dm.matched_pages);
            for (0..dm.matched_pages) |_| {
                const p = self.allocPageOrEvict() catch {
                    for (loaded_pages.items) |lp| self.pool.release(lp);
                    loaded_pages.deinit(self.gpa);
                    return false;
                };
                loaded_pages.appendAssumeCapacity(p);
            }

            for (0..dm.matched_segments) |s| {
                dc.readBlock(self.disk_seg_hashes_scratch[s], seg_buf) catch {
                    for (loaded_pages.items) |lp| self.pool.release(lp);
                    loaded_pages.deinit(self.gpa);
                    return false;
                };
                const seg_phys = loaded_pages.items[s * disk_cache.segment_pages .. (s + 1) * disk_cache.segment_pages];
                try self.deserializeDiskBlock(seg_phys, seg_buf);
            }

            var snap = try self.deserializeSnapshot(snap_buf);
            var snap_owned = true;
            errdefer if (snap_owned) snap.deinit(self.gpa);

            try self.restoreSlotSnapshot(slot, &snap);
            try self.uploadPageTable(slot, 0, loaded_pages.items);
            _ = self.pool.takeHotFlushNeeded();
            try self.clearKvHotMetaAsync();

            req.pages = loaded_pages;
            req.uploaded_pages = req.pages.items.len;
            req.pos = dm.matched_tokens;
            req.last_checkpoint_pos = dm.matched_tokens;
            req.last_disk_seg = dm.matched_segments;
            req.last_disk_snap_seg = dm.matched_segments;
            req.stats.cached_tokens = @intCast(dm.matched_tokens);

            if (self.radix.max_checkpoint_bytes > 0 and req.opts.cache_policy != .ephemeral) {
                snap_owned = false;
                try self.radix.insertChainWithMeta(
                    &self.pool,
                    req.cacheKeySlice(dm.matched_tokens),
                    req.pages.items,
                    snap,
                    req.opts.cache_namespace_hash,
                    req.opts.cache_policy == .pin,
                );
            } else {
                snap_owned = false;
                snap.deinit(self.gpa);
            }

            const ms = @as(f64, @floatFromInt(t0.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
            std.debug.print(
                "[disk-cache] restored {d} tokens ({d} segments) from L3 NVMe in {d:.1} ms\n",
                .{ dm.matched_tokens, dm.matched_segments, ms },
            );
            return true;
        }

        fn copySlotStateAsync(self: *Self, src_slot: u32, dst_slot: u32) Error!void {
            const stream = self.main_gpu.stream;
            for (main_layout.per_slot_states) |s| {
                const base = (if (s.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + s.offset;
                try cuda.memory.copyDtoDAsync(
                    base + @as(u64, dst_slot) * s.slot_bytes,
                    base + @as(u64, src_slot) * s.slot_bytes,
                    s.slot_bytes,
                    stream,
                );
            }
        }

        fn uploadPageTable(self: *Self, slot: u32, first_page: u32, pages: []const u32) Error!void {
            if (comptime paged) {
                try self.main_gpu.writePageTableAsync(slot, first_page, pages);
            }
        }

        fn clearSlotStateAsync(self: *Self, slot: u32) Error!void {
            const stream = self.main_gpu.stream;
            for (main_layout.per_slot_states) |s| {
                const base = (if (s.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + s.offset;
                try cuda.memory.memsetD8Async(base + @as(u64, slot) * s.slot_bytes, 0, s.slot_bytes, stream);
            }
        }

        fn copySsmStateOnlyAsync(self: *Self, src_slot: u32, dst_slot: u32) Error!void {
            const stream = self.main_gpu.stream;
            for (main_layout.per_slot_states) |s| {
                if (!s.uses_solo_ring) continue;
                const base = (if (s.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + s.offset;
                try cuda.memory.copyDtoDAsync(
                    base + @as(u64, dst_slot) * s.slot_bytes,
                    base + @as(u64, src_slot) * s.slot_bytes,
                    s.slot_bytes,
                    stream,
                );
            }
        }

        fn clearKvHotMetaAsync(self: *Self) Error!void {
            if (comptime main_layout.kv_hot_meta_buffers.len == 0) return;
            const stream = self.main_gpu.stream;
            for (main_layout.kv_hot_meta_buffers) |m| {
                try cuda.memory.memsetD8Async(self.main_gpu.state + m.offset, 0, m.bytes, stream);
            }
        }

        fn copyPhysicalPageAsync(self: *Self, src_page: u32, dst_page: u32) Error!void {
            const stream = self.main_gpu.stream;
            for (main_layout.kv_full_buffers) |kv| {
                const page_bytes: usize = @intCast(@as(u64, page_size) * kv.pos_bytes);
                const kv_base = (if (kv.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + kv.offset;
                try cuda.memory.copyDtoDAsync(
                    kv_base + @as(u64, dst_page) * page_bytes,
                    kv_base + @as(u64, src_page) * page_bytes,
                    page_bytes,
                    stream,
                );
            }
            if (comptime Spec.has_idx_k) {
                for (idx_k_state_offsets) |idx_off| {
                    const idx_base = self.main_gpu.state + idx_off;
                    if (comptime idx_i8) {
                        try cuda.memory.copyDtoDAsync(
                            idx_base + idx_pool_q_offset_bytes + @as(u64, dst_page) * idx_page_q_bytes,
                            idx_base + idx_pool_q_offset_bytes + @as(u64, src_page) * idx_page_q_bytes,
                            idx_page_q_bytes,
                            stream,
                        );
                        try cuda.memory.copyDtoDAsync(
                            idx_base + idx_pool_s_offset_bytes + @as(u64, dst_page) * idx_page_scale_bytes,
                            idx_base + idx_pool_s_offset_bytes + @as(u64, src_page) * idx_page_scale_bytes,
                            idx_page_scale_bytes,
                            stream,
                        );
                    } else {
                        try cuda.memory.copyDtoDAsync(
                            idx_base + idx_raw_total_bytes + @as(u64, dst_page) * idx_page_f32_bytes,
                            idx_base + idx_raw_total_bytes + @as(u64, src_page) * idx_page_f32_bytes,
                            idx_page_f32_bytes,
                            stream,
                        );
                    }
                }
            }
        }

        fn saveSlotSnapshot(self: *Self, slot: u32) Error!page_cache.RecurrentSnapshot {
            var snap = try page_cache.RecurrentSnapshot.alloc(self.gpa, main_layout.per_slot_state_sizes);
            errdefer snap.deinit(self.gpa);

            const stream = self.main_gpu.stream;
            for (main_layout.per_slot_states, 0..) |s, i| {
                const base = (if (s.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + s.offset;
                try cuda.memory.copyDtoHAsync(snap.buffers[i], base + @as(u64, slot) * s.slot_bytes, stream);
            }
            if (comptime main_layout.per_slot_states.len > 0) {
                try self.main_gpu.wait();
            }
            return snap;
        }

        fn restoreSlotSnapshot(self: *Self, slot: u32, snap: *const page_cache.RecurrentSnapshot) Error!void {
            const stream = self.main_gpu.stream;
            for (main_layout.per_slot_states, 0..) |s, i| {
                const base = (if (s.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + s.offset;
                try cuda.memory.copyHtoDAsync(base + @as(u64, slot) * s.slot_bytes, snap.buffers[i], stream);
            }
            // Synchronize so `snap` host memory can be freed or evicted immediately after restore.
            if (comptime main_layout.per_slot_states.len > 0) {
                try self.main_gpu.wait();
            }
        }

        // ---- Internal Helpers ---------------------------------------------------

        fn findReqIndex(self: *const Self, id: RequestId) ?usize {
            for (self.requests.items, 0..) |*req, i| {
                if (req.id == id) return i;
            }
            return null;
        }

        const StateCounts = struct {
            active_slots: u32 = 0,
            queued: u32 = 0,
            prefilling: u32 = 0,
            decoding: u32 = 0,
            swapped: u32 = 0,
            finished: u32 = 0,
        };

        fn countStates(self: *const Self) StateCounts {
            var c: StateCounts = .{};
            for (self.slot_owner) |owner| {
                if (owner != null) c.active_slots += 1;
            }
            for (self.requests.items) |*req| {
                switch (req.status) {
                    .queued => c.queued += 1,
                    .prefilling => c.prefilling += 1,
                    .decoding => c.decoding += 1,
                    .swapped => c.swapped += 1,
                    .finished, .cancelled => c.finished += 1,
                }
            }
            return c;
        }
        fn loadArena(
            gpa: Allocator,
            io: std.Io,
            model_path: []const u8,
            header: *const weights.gguf.Header,
            comptime Layout: type,
        ) Error![]align(runtime.layout.buffer_align) u8 {
            return common.loadWeightsArena(gpa, io, model_path, header, main_model, mtp_model, Layout);
        }
    };
}

/// Default `ContinuousScheduler` specialization (`spec.default`, Qwen4-35B-A3B).
pub const ContinuousScheduler: type = Scheduler(spec_mod.default);

test "scheduler generic per_slot_states and kv_full_buffers match Qwen4 layout" {
    const layout = spec_mod.qwen4.main_model.layout;
    // 1 ple_conv + 30 ssm_conv + 30 ssm_state + 10 idx_k (raw) + optional 10 kv_sink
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

test "multimodal radix cache keys separate distinct images and match identical multi-turn history" {
    const gpa = std.testing.allocator;
    var px_a = [_]u8{ 10, 20, 30, 40, 50, 60 };
    var px_b = [_]u8{ 10, 20, 31, 40, 50, 60 };
    const ha = hashRgbImage(.{ .width = 2, .height = 1, .pixels = &px_a });
    const hb = hashRgbImage(.{ .width = 2, .height = 1, .pixels = &px_b });
    try std.testing.expect(ha != hb);

    // Every virtual image key sets bit 31 (never collides with real vocab IDs < 248,320).
    for (0..64) |rel| {
        const ka = imageCacheKey(ha, @intCast(rel));
        const kb = imageCacheKey(hb, @intCast(rel));
        try std.testing.expect((ka & 0x8000_0000) != 0);
        try std.testing.expect((kb & 0x8000_0000) != 0);
        try std.testing.expect(ka != kb);
    }

    // Build two 192-token (3-page) sequences sharing page 0 (text), differing in page 1 (img A vs B),
    // and sharing page 2 (post-image text): verify RadixPageCache matches all 3 pages for same image
    // and ONLY page 0 (pre-image text!) for a different image.
    var pool = try page_cache.PagePool.init(gpa, 16);
    defer pool.deinit(gpa);
    var radix = try page_cache.RadixPageCache.init(gpa, 1 << 20);
    defer radix.deinit(&pool);

    var seq_a: [200]u32 = undefined;
    var seq_b: [200]u32 = undefined;
    for (0..64) |i| {
        seq_a[i] = @intCast(100 + i);
        seq_b[i] = @intCast(100 + i);
    }
    for (0..64) |i| {
        seq_a[64 + i] = imageCacheKey(ha, @intCast(i));
        seq_b[64 + i] = imageCacheKey(hb, @intCast(i));
    }
    for (0..72) |i| {
        seq_a[128 + i] = @intCast(500 + i);
        seq_b[128 + i] = @intCast(500 + i);
    }

    const p0 = pool.alloc().?;
    const p1 = pool.alloc().?;
    const p2 = pool.alloc().?;
    defer {
        pool.release(p0);
        pool.release(p1);
        pool.release(p2);
    }
    const snap0 = try page_cache.RecurrentSnapshot.alloc(gpa, &.{16});
    try radix.insertChain(&pool, seq_a[0..64], &.{p0}, snap0);
    const snap2 = try page_cache.RecurrentSnapshot.alloc(gpa, &.{16});
    try radix.insertChain(&pool, seq_a[0..192], &.{ p0, p1, p2 }, snap2);

    var matched: [4]u32 = undefined;
    const m_same = radix.matchPrefix(&seq_a, &matched);
    try std.testing.expectEqual(@as(usize, 192), m_same.matched_tokens);
    const m_diff = radix.matchPrefix(&seq_b, &matched);
    try std.testing.expectEqual(@as(usize, 64), m_diff.matched_tokens);
}
