//! Iteration-level continuous batching scheduler with interleaved chunked
//! prefill, Copy-on-Write radix KV pages, slot preemption, and dynamic solo
//! MTP switching for Qwen4-35B-A3B (`#26`).
//!
//! Cohesive helper submodules (`#89`):
//! - `scheduler_types.zig`: public & internal request/session/stats types.
//! - `scheduler_init.zig`: model loading, CUDA graph capture, and teardown.
//! - `mm_vision.zig`: vision embedding LRU cache, image splicing, and M-RoPE keys.
//! - `branch_sessions.zig`: persistent Free Fork / Exact Merge session lifecycle.
//! - `solo_mtp.zig`: dynamic solo-MTP (`blk.40`) + prompt-lookup fast path.
//! - `disk_io.zig`: L3 NVMe Merkle CoW block & snapshot serialization/restore.
//! - `slot_ops.zig`: generic GPU slot, page-table, and physical-page copy helpers.

const std = @import("std");
const log = std.log.scoped(.scheduler);
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const spec_mod = @import("spec.zig");
const asd = @import("asd.zig");
const decode_policy = @import("decode_policy.zig");
const page_cache = @import("page_cache.zig");
const disk_cache = @import("disk_cache.zig");
const elastic_moe = @import("elastic_moe.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const common = @import("common.zig");
const session = common;
const types = @import("scheduler_types.zig");
const mm_vision = @import("mm_vision.zig");
const slot_ops = @import("slot_ops.zig");
const disk_io = @import("disk_io.zig");
const solo_mtp = @import("solo_mtp.zig");
const solo_dflash = @import("solo_dflash.zig");
const dflash_hooks = @import("dflash_hooks.zig");
const later = @import("later.zig");
const branch_sessions = @import("branch_sessions.zig");
const scheduler_init = @import("scheduler_init.zig");

const PleSource = common.PleSource;
const Allocator = std.mem.Allocator;

/// True when the default serving model is built with `-Dmax-slots > 1`
/// (paged multi-client continuous batching enabled).
pub const is_multi_client: bool = spec_mod.default.main_model.limits.max_slots > 1;
const page_size: u32 = page_cache.page_size;
const page_shift: u5 = std.math.log2_int(u32, page_size);

/// Errors returned by `ContinuousScheduler`.
pub const Error = types.Error;
/// One encoded image spliced into a prompt token stream (`#67`).
pub const PromptImage = mm_vision.PromptImage;
/// Result of encoding raw images and splicing `<|image_pad|>` spans into tokens.
pub const MultimodalPrompt = mm_vision.MultimodalPrompt;
/// Opaque unique identifier assigned to each persistent branchable session (`#28`).
pub const SessionId = types.SessionId;
/// Read-only inspection snapshot of a persistent branchable session (`#28`).
pub const SessionInfo = types.SessionInfo;
/// Result of `ContinuousScheduler.forkSession` (`~75 us` VRAM CoW or host-RAM fallback).
pub const ForkResult = types.ForkResult;
/// Result of `ContinuousScheduler.mergeSessions` (Longest-Branch CoW + Fast Delta Replay).
pub const MergeResult = types.MergeResult;
/// Configuration for initializing a `ContinuousScheduler`.
pub const Config = types.Config;
/// Opaque unique identifier assigned to each submitted request.
pub const RequestId = types.RequestId;
/// Lifecycle state of a request managed by `ContinuousScheduler`.
pub const RequestStatus = types.RequestStatus;
/// Read-only snapshot of a request's status, statistics, and generated token IDs.
pub const RequestInfo = types.RequestInfo;
/// Resource utilization snapshot of the scheduler's page pool, radix cache, and VRAM.
pub const PoolStats = types.PoolStats;
/// Combined L2 (host-RAM `RadixPageCache`) + L3 (NVMe `DiskCache`) telemetry (`#68`, `#69`).
pub const CacheStats = types.CacheStats;
/// Pages and bytes reclaimed across L2 + L3 by `evictCacheNamespace` (`#69`).
pub const CacheEvictResult = types.CacheEvictResult;
/// Nodes and disk blocks updated across L2 + L3 by `pinCacheNamespace` (`#69`).
pub const CachePinResult = types.CachePinResult;
/// Work completed during a single `ContinuousScheduler.step()` iteration.
pub const StepSummary = types.StepSummary;
/// Opt-in Approximate Speculative Decoding configuration (`#93`).
pub const AsdConfig = asd.AsdConfig;
/// Cumulative Approximate Speculative Decoding telemetry (`#93`).
pub const AsdStats = asd.AsdStats;

const Request = types.Request;
const Session = types.Session;
const StateCounts = types.StateCounts;
const CachedVisionEmbd = mm_vision.CachedVisionEmbd;

/// Iteration-level continuous batching scheduler parameterized over any
/// comptime `ServeSpec` (`#26`, `#28`, `#30`).
pub fn Scheduler(comptime Spec: type) type {
    const main_model_c = Spec.main_model;
    const prefill_model_c = Spec.prefill_model;
    const mtp_model_c = Spec.draft_model;
    const main_layout_c = main_model_c.layout;
    const ElasticPoolC = elastic_moe.Pool(Spec);
    const max_rows_c: u32 = main_model_c.limits.max_rows;
    const max_slots_c: u32 = main_model_c.limits.max_slots;
    const prefill_rows_c: u32 = prefill_model_c.limits.max_rows;
    const prefill_graph_sizes_c: []const u32 = common.computeGraphSizes(prefill_rows_c, max_rows_c);
    const ple_dim_c: usize = Spec.ple_dim;
    const vocab_size_c: usize = Spec.vocab_size;

    const prefill_ladder_c = struct {
        /// Snaps `chunk` down to the largest pre-captured prefill graph size `<= chunk`.
        pub fn snap(chunk: usize) usize {
            inline for (prefill_graph_sizes_c) |sz| {
                if (chunk >= sz) return sz;
            }
            return chunk;
        }
        /// True when `chunk` exactly matches a pre-captured prefill graph size.
        pub fn isGraph(chunk: usize) bool {
            inline for (prefill_graph_sizes_c) |sz| {
                if (chunk == sz) return true;
            }
            return false;
        }
    };

    return struct {
        const Self = @This();

        /// Comptime `ServeSpec` backing this scheduler specialization.
        pub const spec = Spec;
        /// Main decode model descriptor.
        pub const main_model = main_model_c;
        /// Companion native MTP draft model descriptor.
        pub const mtp_model = mtp_model_c;
        /// Main decode model memory layout.
        pub const main_layout = main_layout_c;
        /// Companion prefill model memory layout.
        pub const prefill_layout = prefill_model_c.layout;
        /// Companion draft model memory layout.
        pub const mtp_layout = mtp_model_c.layout;
        /// Specialized elastic MoE expert pool type.
        pub const ElasticPool = ElasticPoolC;
        /// Maximum batched decode / verification rows.
        pub const max_rows = max_rows_c;
        /// Maximum concurrent VRAM sequence slots.
        pub const max_slots = max_slots_c;
        /// Number of slots in the solo-MTP recurrent ring buffer.
        pub const ssm_slots: u32 = @max(max_rows_c, max_slots_c);
        /// Pre-captured prefill graph row sizes.
        pub const prefill_graph_sizes = prefill_graph_sizes_c;
        /// Helper snapping prefill chunks to pre-captured graph sizes.
        pub const prefill_ladder = prefill_ladder_c;
        /// Size in bytes of one hidden-state row (`res_hc`).
        pub const hc_row_bytes: usize = Spec.hc_row_bytes;
        /// Per-layer embedding dimension (`PLE`).
        pub const ple_dim = ple_dim_c;
        /// Model vocabulary size.
        pub const vocab_size = vocab_size_c;
        /// Public model identifier advertised by HTTP endpoints.
        pub const model_id: []const u8 = Spec.model_id;
        /// Maximum context window supported by this scheduler's main model.
        pub const max_ctx: u32 = main_model_c.limits.max_ctx;
        /// Maximum prefill batch rows supported by this scheduler's companion prefill model.
        pub const max_prefill_rows: u32 = prefill_rows_c;
        /// True when built with `-Dmax-slots > 1`.
        pub const multi_client: bool = max_slots_c > 1;

        gpa: Allocator,
        io: std.Io,
        /// Advertised model identifier resolved from `--model-name`, GGUF `general.name`, or `Spec.model_id`.
        model_name: []u8,
        /// Owned path to main GGUF shard (used lazily by `later.TokenEmbdReader`, `#99`).
        model_path: []u8,
        /// Lazy GGUF `token_embd.weight` reader for training-free LaTER (`#99`; `null` until used).
        later_reader: ?later.TokenEmbdReader = null,
        context: cuda.Context,
        owns_context: bool = true,
        /// GGUF BPE tokenizer (public for callers encoding chat templates / prompts).
        tok: tokenizer.Tokenizer,
        ple: if (Spec.has_ple) PleSource else void,
        main_gpu: engine.Engine(main_layout),
        prefill_gpu: ?engine.Engine(prefill_layout),
        mtp_gpu: ?engine.Engine(mtp_layout),
        /// Optional zero-PTX-diff Qwen4 DFlash-2 bridge (`#151`/`#154`; `null` when disabled).
        dflash_bridge: if (Spec == spec_mod.qwen4) ?dflash_hooks.Qwen4DFlashBridge(main_layout) else void = if (Spec == spec_mod.qwen4) null else @as(void, {}),
        prev_h_dev: cuda.DevicePtr,
        catchup_graphs: [max_rows_c]?cuda.GraphExec,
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
        slot_owner: [max_slots_c]?RequestId = @splat(null),
        decode_cursor: usize = 0,

        // Persistent branchable sessions (#28).
        next_session_id: SessionId = 1,
        sessions: std.ArrayList(Session) = .empty,
        slot_session: [max_slots_c]?SessionId = @splat(null),

        // Solo MTP dynamic-switching state.
        solo_mtp_req: ?RequestId = null,
        solo_mtp_pos: u32 = 0,
        solo_mtp_have_h: bool = false,
        solo_mtp_pending: u32 = 0,
        solo_mtp_pending_from_main: bool = false,
        solo_mtp_pending_toks: [max_rows_c]u32 = @splat(0),
        ngram_index: session.NgramIndex,
        /// Opt-in Approximate Speculative Decoding configuration (`#93`; disabled by default).
        asd_cfg: asd.AsdConfig = .{},
        /// Cumulative Approximate Speculative Decoding telemetry (`#93`).
        asd_stats: asd.AsdStats = .{},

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
        elastic_pool: if (Spec.is_moe) ?ElasticPoolC else void = if (Spec.is_moe) null else @as(void, {}),
        moe_log_buf: []u32 = &.{},
        // Unified auxiliary GPU VRAM residency manager (`vision`, `stt`, `tts`, `#72`).
        arbiter: vram_arbiter.VramArbiter,
        ext_arbiter: ?*vram_arbiter.VramArbiter = null,
        // Optional ephemeral GPU vision encoder (`--mmproj`, `#67`, 0 MiB VRAM at rest)
        // + 64 MiB host-RAM LRU cache of encoded image embeddings (0 MiB VRAM, 0 ms repeat turns).
        vision_enc: ?vision.VisionEncoder = null,
        vision_cache: std.ArrayList(CachedVisionEmbd) = .empty,
        vision_cache_bytes: usize = 0,
        vision_cache_tick: u64 = 0,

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
            return scheduler_init.init(Self, gpa, io, config, main_images, mtp_images, prefill_images);
        }

        /// Releases all requests, sessions, radix checkpoints, page pool, CUDA engines, and context.
        pub fn deinit(self: *Self) void {
            scheduler_init.deinit(self);
        }

        /// True when an ephemeral `mmproj` vision encoder is loaded (`#67`).
        pub fn hasVision(self: *const Self) bool {
            return self.vision_enc != null and self.tok.image_pad_id != null;
        }

        /// Updates the opt-in Approximate Speculative Decoding configuration (`#93`).
        pub fn setAsdConfig(self: *Self, cfg: asd.AsdConfig) void {
            self.asd_cfg = cfg;
        }

        /// Returns cumulative Approximate Speculative Decoding telemetry (`#93`).
        pub fn asdStats(self: *const Self) asd.AsdStats {
            return self.asd_stats;
        }

        /// Resets cumulative Approximate Speculative Decoding telemetry (`#93`).
        pub fn resetAsdStats(self: *Self) void {
            self.asd_stats.reset();
        }

        /// Returns the cached MTP catch-up CUDA graph for `rows` (`1..max_rows`),
        /// capturing it lazily on first use (`#155`). Caller must have set
        /// `mtp_gpu` rows to `rows` first.
        pub fn ensureCatchupGraph(self: *Self, rows: u32) Error!cuda.GraphExec {
            const idx = rows - 1;
            if (self.catchup_graphs[idx]) |exec| return exec;
            const mtp = &self.mtp_gpu.?;
            const exec = try mtp.captureRange(.phases, 0, mtp_model.catchup_launches);
            self.catchup_graphs[idx] = exec;
            return exec;
        }

        /// Ephemerally encodes `raw_images` on GPU and expands `<|image_pad|>` markers.
        pub fn encodeAndSpliceImages(self: *Self, prompt_tokens: []const u32, raw_images: []const vision.RgbImage) Error!MultimodalPrompt {
            return mm_vision.encodeAndSpliceImages(self, prompt_tokens, raw_images);
        }

        /// Submits a pre-tokenized prompt to the scheduler queue.
        pub fn submit(self: *Self, prompt_tokens: []const u32, opts: session.GenerateOptions, sink: ?session.DeltaSink) Error!RequestId {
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
            if (prompt_tokens.len >= max_ctx) return error.ContextExceeded;

            var mrope_pos: [][3]u32 = &.{};
            var rope_delta: u32 = 0;
            var cache_tokens: std.ArrayList(u32) = .empty;
            errdefer cache_tokens.deinit(self.gpa);
            if (images.len > 0) {
                var mm = try mm_vision.buildMultimodalMeta(self.gpa, prompt_tokens, images, @min(opts.max_tokens, 256));
                errdefer mm.deinit(self.gpa);
                mrope_pos = try mm.mrope_pos.toOwnedSlice(self.gpa);
                cache_tokens = mm.cache_tokens;
                rope_delta = mm.rope_delta;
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
            if (opts.max_tokens == 0) {
                stats.finish_reason = .length;
                stats.stop_reason = .max_tokens;
            }

            try self.requests.append(self.gpa, .{
                .id = id,
                .status = if (opts.max_tokens == 0) .finished else .queued,
                .opts = opts,
                .sink = sink,
                .tokens = tokens,
                .prompt_len = prompt_tokens.len,
                .policy = decode_policy.DecodePolicy.initQwen4(opts, seed, &self.tok),
                .stop_matcher = session.StopMatcher.init(opts.stop_sequences),
                .thinking = common.ThinkingBudget.init(opts.reasoning_effort, opts.thinking_budget_tokens, prompt_tokens, self.tok.think_start_id, self.tok.think_end_id),
                .loop_det = @import("loop_detector.zig").LoopDetector.init(opts.loop_detection),
                .latent_remaining = opts.latent_steps,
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
                self.exitSoloMtp() catch |err| log.warn("cancel exitSoloMtp failed: {t}", .{err});
            }
            req.status = .cancelled;
            req.stats.stop_reason = .cancelled;
            if (req.session_id) |sid| {
                if (branch_sessions.findSessionIndex(self, sid)) |sidx| {
                    const sess = &self.sessions.items[sidx];
                    sess.busy = false;
                    // If the session handed off its warm VRAM slot to this request and has no
                    // host snapshot backing `kv_pos`, reset `kv_pos` and release its pages so
                    // the next `submitOnSession` / `mergeSessions` cleanly re-prefills (#47).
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
            const snap = try slot_ops.saveSlotSnapshot(self, slot);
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
                .max_slots = max_slots_c,
                .vram_used_mib = self.vram_used_mib,
                .vram_total_mib = self.vram_total_mib,
            };
        }

        /// Dynamically resizes the elastic MoE expert VRAM budget (`-Delastic-vram=true`, `#22`).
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

        /// Enables or disables Hybrid GPU+CPU AVX2 cold-expert MoE offloading (`#117`).
        pub fn setHybridCpuMoe(self: *Self, enable: bool, n_workers: usize) Error!void {
            if (comptime Spec.is_moe) {
                if (self.elastic_pool) |*ep| {
                    const moe_probs_dev = self.main_gpu.registerPtr("moe_probs", 0);
                    try ep.setHybridCpuMoe(enable, n_workers, moe_probs_dev, self.main_gpu.stream);
                    try self.main_gpu.wait();
                    return;
                }
            }
            return error.ElasticVramNotEnabled;
        }

        /// Returns cumulative hybrid GPU+CPU cold-expert MoE telemetry, or `null` if unavailable.
        pub fn hybridStats(self: *const Self) ?elastic_moe.HybridStats {
            if (comptime Spec.is_moe) {
                if (self.elastic_pool) |*ep| return ep.hybridStats();
            }
            return null;
        }

        /// Returns the active `VramArbiter` (daemon-shared when provided, else local).
        pub fn activeArbiter(self: *Self) *vram_arbiter.VramArbiter {
            return self.ext_arbiter orelse &self.arbiter;
        }

        /// Returns live auxiliary GPU residency telemetry (`vision`, `stt`, `tts`, `#72`).
        pub fn auxTelemetry(self: *Self) vram_arbiter.Snapshot {
            return self.activeArbiter().snapshot();
        }

        /// Evicts any idle TTL-resident auxiliary GPU engines and restores MoE VRAM slabs (`#72`).
        pub fn tickAuxEvictions(self: *Self) u32 {
            self.bindArbiterElastic();
            const ts = std.Io.Clock.awake.now(self.io);
            const now_ms: i64 = @intCast(@divTrunc(ts.nanoseconds, std.time.ns_per_ms));
            return self.activeArbiter().tickEvictions(now_ms);
        }

        /// Binds `arbiter` to live `cuda.memInfo()` and the active `ElasticExpertPool`
        /// so all VRAM decisions go through one sovereign controller (`#88`).
        pub fn bindArbiterElastic(self: *Self) void {
            const arb = self.activeArbiter();
            if (self.ext_arbiter == null) {
                arb.setMemInfoHook(vram_arbiter.VramArbiter.cudaContextMemInfoHook(&self.context));
            }
            if (comptime Spec.is_moe) {
                if (self.elastic_pool != null) {
                    const adapter = struct {
                        fn current(raw: *anyopaque) u64 {
                            const s: *Self = @ptrCast(@alignCast(raw));
                            return if (s.elastic_pool) |*ep| ep.stats().vram_moe_mib else 0;
                        }
                        fn hitRate(raw: *anyopaque) f64 {
                            const s: *Self = @ptrCast(@alignCast(raw));
                            return if (s.elastic_pool) |*ep| ep.stats().hit_rate else 1.0;
                        }
                        fn set(raw: *anyopaque, target_mib: u64, sync: bool) void {
                            const s: *Self = @ptrCast(@alignCast(raw));
                            if (s.elastic_pool) |*ep| {
                                _ = ep.setBudget(target_mib, null, s.main_gpu.stream, sync) catch |err| {
                                    log.warn("arbiter elastic rebalance failed: {t}", .{err});
                                };
                            }
                        }
                    };
                    arb.setElasticHook(.{
                        .ctx = self,
                        .currentMoeMib = adapter.current,
                        .setMoeMib = adapter.set,
                        .slab_bytes = ElasticPoolC.slab_bytes,
                        .max_moe_mib = ElasticPoolC.host_mirror_bytes >> 20,
                        .hitRateFn = adapter.hitRate,
                    });
                    return;
                }
            }
            arb.setElasticHook(null);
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

        /// Returns indexed encrypted L3 block count now unlocked for `key_id_hash` (`#160`).
        pub fn unlockCacheKey(self: *Self, key_id_hash: u64) u32 {
            return if (self.disk_cache_store) |dc| dc.unlockKey(key_id_hash) else 0;
        }

        /// Returns indexed encrypted L3 block count locked for `key_id_hash` (`#160`).
        pub fn lockCacheKey(self: *Self, key_id_hash: ?u64) u32 {
            return if (self.disk_cache_store) |dc| dc.lockKey(key_id_hash) else 0;
        }

        /// Runs `step()` in a loop until all submitted requests finish or are cancelled.
        pub fn runUntilIdle(self: *Self) Error!void {
            while (self.hasPending()) {
                _ = try self.step();
            }
        }

        /// Executes one iteration of the continuous batching loop:
        /// 1. Admits `.swapped` and `.queued` requests into free VRAM slots.
        /// 2. Runs at most **1 chunk** of interleaved prefill (`prefill_gpu`).
        /// 3. Runs **1 decode step** across up to `max_rows` active `.decoding` clients.
        pub fn step(self: *Self) Error!StepSummary {
            var summary: StepSummary = .{};
            for (self.requests.items) |*r| {
                if (r.status != .finished and r.status != .cancelled) if (r.opts.cancel_flag) |cf| if (cf.load(.acquire)) self.cancel(r.id);
            }
            try self.admitPending();

            if (self.pickPrefillIndex()) |pref_idx| {
                if (self.solo_mtp_req != null) try self.exitSoloMtp();
                summary.prefilled_tokens = try self.runOnePrefillChunk(pref_idx);
                if (summary.prefilled_tokens > 0) summary.did_work = true;
            }

            var batch_indices: [max_rows_c]usize = undefined;
            const batch_len = self.collectDecodeBatch(&batch_indices);

            if (batch_len > 0) {
                const counts = self.countStates();
                const has_dflash = comptime (Spec == spec_mod.qwen4);
                const dflash_active = if (has_dflash) self.dflash_bridge != null else false;
                const solo_mtp_eligible = (batch_len == 1) and
                    (self.mtp_gpu != null or dflash_active) and
                    (counts.prefilling == 0) and
                    (counts.queued == 0) and
                    (counts.swapped == 0) and
                    (counts.decoding == 1) and
                    !branch_sessions.hasResidentIdleSession(self) and
                    blk: {
                        const req = &self.requests.items[batch_indices[0]];
                        const rem_gen = req.opts.max_tokens - req.stats.completion_tokens;
                        break :blk rem_gen >= 2 and
                            (req.pos + 2 < max_ctx) and
                            !req.policy.blocksSpeculation(req.thinking.in_thinking) and
                            !req.thinking.shouldForceClose(self.tok.think_end_id) and
                            (req.opts.probe_logit_ids == null or req.stats.probe_logits != null) and
                            (req.opts.probe_logit_ids3 == null or req.stats.probe_logits3 != null) and
                            (!req.opts.include_entropy or req.stats.first_step_entropy != null or !req.opts.sampling.isGreedy()) and
                            (!req.opts.include_hidden_state or req.stats.hidden_state != null) and
                            req.latent_remaining == 0 and
                            req.pending_token != runtime.abi.Step.ext_embd_sentinel;
                    };

                if (solo_mtp_eligible) {
                    const emitted = if (dflash_active)
                        (if (comptime Spec == spec_mod.qwen4) try solo_dflash.stepSoloDFlash(self, batch_indices[0]) else unreachable)
                    else if (self.asd_cfg.isActive())
                        try asd.stepSoloMtpAsd(self, batch_indices[0])
                    else
                        try solo_mtp.stepSoloMtp(self, batch_indices[0]);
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

        // ---- Persistent Branchable Sessions (delegated to `branch_sessions.zig`) -

        /// Creates a new persistent session by prefilling `prompt_tokens` into a VRAM slot.
        pub fn createSession(self: *Self, prompt_tokens: []const u32) Error!SessionInfo {
            return branch_sessions.createSessionMultimodal(self, prompt_tokens, &.{});
        }

        /// Creates a new persistent session with optional owned `PromptImage` embeddings (`#70`).
        pub fn createSessionMultimodal(
            self: *Self,
            prompt_tokens: []const u32,
            images: []PromptImage,
        ) Error!SessionInfo {
            return branch_sessions.createSessionMultimodal(self, prompt_tokens, images);
        }

        /// Free Agent Fork (`~75 us` VRAM CoW, 0 bytes KV duplicated).
        pub fn forkSession(self: *Self, parent_id: SessionId) Error!ForkResult {
            return branch_sessions.forkSession(self, parent_id);
        }

        /// 100 % Exact Branch Merge (Longest-Branch CoW + Fast Delta Replay).
        pub fn mergeSessions(
            self: *Self,
            branch_ids: []const SessionId,
            separator_tokens: []const u32,
        ) Error!MergeResult {
            return branch_sessions.mergeSessions(self, branch_ids, separator_tokens);
        }

        /// Submits a generation request continuing directly from persistent session `session_id`.
        pub fn submitOnSession(
            self: *Self,
            session_id: SessionId,
            delta_tokens: []const u32,
            opts: session.GenerateOptions,
            sink: ?session.DeltaSink,
        ) Error!RequestId {
            return branch_sessions.submitOnSessionMultimodal(self, session_id, delta_tokens, &.{}, opts, sink);
        }

        /// Multimodal variant of `submitOnSession` (`#70`).
        pub fn submitOnSessionMultimodal(
            self: *Self,
            session_id: SessionId,
            delta_tokens: []const u32,
            delta_images: []PromptImage,
            opts: session.GenerateOptions,
            sink: ?session.DeltaSink,
        ) Error!RequestId {
            return branch_sessions.submitOnSessionMultimodal(self, session_id, delta_tokens, delta_images, opts, sink);
        }

        /// Deletes a persistent session and releases its VRAM slot, snapshot, and pages.
        pub fn deleteSession(self: *Self, session_id: SessionId) Error!void {
            return branch_sessions.deleteSession(self, session_id);
        }

        /// Returns a read-only snapshot of all persistent sessions (caller frees slice).
        pub fn listSessions(self: *const Self, gpa: Allocator) Allocator.Error![]SessionInfo {
            return branch_sessions.listSessions(self, gpa);
        }

        /// Returns metadata for a single persistent session, or `null` if unknown.
        pub fn sessionInfo(self: *const Self, session_id: SessionId) ?SessionInfo {
            return branch_sessions.sessionInfo(self, session_id);
        }

        /// Returns the exact token history of persistent session `session_id`, or `null`.
        pub fn sessionTokens(self: *const Self, session_id: SessionId) ?[]const u32 {
            return branch_sessions.sessionTokens(self, session_id);
        }

        // ---- Admission & Slot Management ----------------------------------------

        fn admitPending(self: *Self) Error!void {
            // Priority 1: resume swapped requests into free slots.
            for (self.requests.items) |*req| {
                if (req.status != .swapped) continue;
                const slot = (try branch_sessions.acquireSlotForIdle(self)) orelse return;
                if (self.solo_mtp_req != null) try self.exitSoloMtp();

                self.slot_owner[slot] = req.id;
                req.slot = slot;
                if (req.swapped_snap) |*snap| {
                    if (req.progress) |p| p.restoreTokens(0, @intCast(req.pos));
                    try slot_ops.restoreSlotSnapshot(self, slot, snap);
                    snap.deinit(self.gpa);
                    req.swapped_snap = null;
                    if (req.progress) |p| p.restoreTokens(@intCast(req.pos), @intCast(req.pos));
                }
                if (req.pages.items.len > 0) {
                    try slot_ops.uploadPageTable(self, slot, 0, req.pages.items);
                    req.uploaded_pages = req.pages.items.len;
                }
                if (req.pos < req.prompt_len - 1) {
                    req.status = .prefilling;
                    if (req.progress) |p| p.prefillTokens(0, @intCast(req.prompt_len - 1 - req.pos), req.stats.cached_tokens);
                } else {
                    if (req.pos == req.prompt_len - 1) req.pending_token = req.tokens.items[req.prompt_len - 1];
                    req.status = .decoding;
                    if (req.progress) |p| p.decodeTokens(0);
                }
            }

            // Priority 2: admit queued requests, matching shared CoW prefix pages from RadixPageCache.
            for (self.requests.items) |*req| {
                if (req.status != .queued) continue;
                const slot = (try branch_sessions.acquireSlotForIdle(self)) orelse return;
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
                if (self.disk_cache_store != null and !req.opts.no_disk_cache) {
                    const max_disk_tok = ((req.prompt_len - 1) / disk_cache.segment_tokens) * disk_cache.segment_tokens;
                    if (max_disk_tok > ram_match.matched_tokens) {
                        restored_from_disk = try disk_io.tryRestoreFromDisk(self, req, slot, ram_match.matched_tokens);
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
                        try slot_ops.uploadPageTable(self, slot, 0, req.pages.items);
                        req.uploaded_pages = req.pages.items.len;
                        try slot_ops.restoreSlotSnapshot(self, slot, match.snapshot.?);
                        req.pos = match.matched_tokens;
                        req.last_checkpoint_pos = match.matched_tokens;
                        req.stats.cached_tokens = @intCast(match.matched_tokens);
                    } else {
                        try slot_ops.clearSlotStateAsync(self, slot);
                        req.pos = 0;
                        req.last_checkpoint_pos = 0;
                    }
                }

                if (req.pos < req.prompt_len - 1) {
                    req.status = .prefilling;
                    if (req.progress) |p| p.prefillTokens(0, @intCast(req.prompt_len - 1 - req.pos), req.stats.cached_tokens);
                } else {
                    if (req.pos == req.prompt_len - 1) req.pending_token = req.tokens.items[req.prompt_len - 1];
                    req.status = .decoding;
                    if (req.progress) |p| p.decodeTokens(0);
                }
            }
        }

        // ---- Page Allocation & Copy-on-Write ------------------------------------

        /// Allocates a physical 64-token page, evicting unpinned radix leaves if full.
        pub fn allocPageOrEvict(self: *Self) Error!u32 {
            if (self.pool.alloc()) |p| return p;
            while (self.radix.evictOneLeaf(&self.pool)) {
                if (self.pool.alloc()) |p| return p;
            }
            return error.OutOfPages;
        }

        /// Ensures logical pages `0 .. last_logical_page` exist in `req.pages`, and
        /// that pages `write_first .. last_logical_page` are exclusively owned
        /// (`ref_count == 1`, performing Copy-on-Write if a tail page is shared).
        pub fn ensureWritablePages(
            self: *Self,
            req: *Request,
            write_first: usize,
            last_logical_page: usize,
        ) Error!void {
            const need_len = last_logical_page + 1;
            if (need_len > main_layout_c.max_pages) return error.ContextExceeded;
            var dirty_from: usize = req.uploaded_pages;

            while (req.pages.items.len < need_len) {
                const p = try self.allocPageOrEvict();
                errdefer self.pool.release(p);
                try req.pages.append(self.gpa, p);
            }

            const cow_start = @min(write_first, req.pages.items.len);
            for (cow_start..need_len) |lp| {
                const cur_phys = req.pages.items[lp];
                if (self.pool.isShared(cur_phys)) {
                    const new_phys = try self.allocPageOrEvict();
                    try slot_ops.copyPhysicalPageAsync(self, cur_phys, new_phys);
                    self.pool.release(cur_phys);
                    req.pages.items[lp] = new_phys;
                    if (lp < dirty_from) dirty_from = lp;
                }
            }

            if (dirty_from < req.pages.items.len) {
                try slot_ops.uploadPageTable(self, req.slot.?, @intCast(dirty_from), req.pages.items[dirty_from..]);
                req.uploaded_pages = req.pages.items.len;
            }

            if (self.pool.takeHotFlushNeeded()) {
                try slot_ops.clearKvHotMetaAsync(self);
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
            const eff_chunk: u32 = if (self.activeArbiter().isAudioActive()) @min(self.prefill_chunk, 128) else self.prefill_chunk;
            const max_c: usize = if (self.prefill_gpu != null) eff_chunk else 1;
            var chunk = @min(max_c, remaining);

            const deepest_page_tok = (prefill_end / page_size) * page_size;
            const deepest_seg_tok = (prefill_end / disk_cache.segment_tokens) * disk_cache.segment_tokens;
            const img_page_tok: usize = if (req.opts.probe_logit_ids != null and req.images.len > 0) blk: {
                const last_im = req.images[req.images.len - 1];
                break :blk ((last_im.token_offset + last_im.nTokens()) / page_size) * page_size;
            } else 0;
            const persist_disk = (self.disk_cache_store != null) and !req.opts.no_disk_cache and (req.opts.cache_policy != .ephemeral);
            if (img_page_tok > req.pos and req.pos + chunk > img_page_tok) {
                chunk = img_page_tok - req.pos;
            } else if (persist_disk and deepest_seg_tok > req.pos and req.pos + chunk > deepest_seg_tok) {
                chunk = deepest_seg_tok - req.pos;
            } else if (deepest_page_tok > req.pos and req.pos + chunk > deepest_page_tok) {
                chunk = deepest_page_tok - req.pos;
            }
            if (self.prefill_gpu != null) chunk = prefill_ladder_c.snap(chunk);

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
                        @memcpy(self.ple_batch[i * ple_dim_c ..][0..ple_dim_c], pv);
                    }
                }
            }

            if (self.prefill_gpu) |*p| {
                try self.main_gpu.wait();
                const slot_arr = [_]u32{slot};
                const step_flags: u32 = runtime.abi.Step.flag_slot_direct |
                    (if (is_multimodal) runtime.abi.Step.flag_ext_embd | runtime.abi.Step.flag_mrope else 0);
                try p.setStepFlagsAsync(step_flags);
                try p.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
                try p.setPositionAsync(@intCast(req.pos));
                try p.setRowsAsync(@intCast(chunk));
                try p.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..chunk]));
                if (comptime Spec.has_ple) try p.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. chunk * ple_dim_c]));
                if (is_multimodal) {
                    try mm_vision.uploadPrefillChunk(p, main_model_c.dims.d_model, req.images, req.mrope_pos, req.pos, chunk);
                }
                const use_graph = !is_multimodal and prefill_ladder_c.isGraph(chunk);
                try p.enqueue(if (use_graph) .ops_graph else .ops);
                // Overlap CPU PLE gather for the next prefill chunk with GPU execution of this chunk.
                if (comptime Spec.has_ple) {
                    const next_pos = req.pos + chunk;
                    if (next_pos < prefill_end) {
                        const next_rem = prefill_end - next_pos;
                        var next_chunk = @min(max_c, next_rem);
                        if (img_page_tok > next_pos and next_pos + next_chunk > img_page_tok) {
                            next_chunk = img_page_tok - next_pos;
                        } else if (persist_disk and deepest_seg_tok > next_pos and next_pos + next_chunk > deepest_seg_tok) {
                            next_chunk = deepest_seg_tok - next_pos;
                        } else if (deepest_page_tok > next_pos and next_pos + next_chunk > deepest_page_tok) {
                            next_chunk = deepest_page_tok - next_pos;
                        }
                        next_chunk = prefill_ladder_c.snap(next_chunk);
                        for (0..next_chunk) |ni| {
                            const pv = try self.ple.gather(self.io, req.tokens.items[0..req.prompt_len], next_pos + ni);
                            @memcpy(self.ple_batch_next[ni * ple_dim_c ..][0..ple_dim_c], pv);
                        }
                        self.prefetched_ple_req_id = req.id;
                        self.prefetched_ple_pos = next_pos;
                        self.prefetched_ple_len = next_chunk;
                    }
                }
                try p.wait();
            } else {
                const pos_arr = [_]u32{@intCast(req.pos)};
                const delta_arr = [_]u32{0};
                const slot_arr = [_]u32{slot};
                try self.main_gpu.setStepFlagsAsync(runtime.abi.Step.flag_multi_client);
                try self.main_gpu.setRowsAsync(1);
                try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..1]));
                if (comptime Spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0..ple_dim_c]));
                try self.main_gpu.writeRowPositionsAsync(&pos_arr);
                try self.main_gpu.writeRowsAsync("row_rope_delta", std.mem.sliceAsBytes(&delta_arr));
                try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
                try self.main_gpu.writeRowsAsync("row_prev_slot", std.mem.sliceAsBytes(&slot_arr));
                if (comptime Spec.is_moe) {
                    if (self.elastic_pool) |*ep| ep.armHybridIfActive();
                }
                try self.main_gpu.run(.phases_graph);
            }

            req.pos += chunk;
            if (req.progress) |p| p.prefillTokens(@intCast(req.pos -| req.stats.cached_tokens), @intCast(prefill_end -| req.stats.cached_tokens), req.stats.cached_tokens);

            if (req.opts.cache_policy != .ephemeral) {
                const want_l2_ckpt = self.radix.max_checkpoint_bytes > 0 and
                    req.pos >= page_size and
                    (req.pos % page_size) == 0 and
                    req.pos > req.last_checkpoint_pos and
                    (req.pos == deepest_page_tok or req.pos == img_page_tok or req.pos - req.last_checkpoint_pos >= 4096);
                const cur_segs = req.pos / disk_cache.segment_tokens;
                const at_seg_boundary = req.pos >= disk_cache.segment_tokens and (req.pos % disk_cache.segment_tokens) == 0;
                const want_l3_snap = persist_disk and at_seg_boundary and
                    (req.pos == deepest_seg_tok or cur_segs >= req.last_disk_snap_seg + 16);
                try disk_io.checkpointAndPersist(self, req, slot, want_l2_ckpt, want_l3_snap, req.pos == deepest_seg_tok);
            }

            if (req.pos == prefill_end) {
                req.pending_token = req.tokens.items[prefill_end];
                req.status = .decoding;
                if (req.progress) |p| p.decodeTokens(0);
            }
            return @intCast(chunk);
        }

        // ---- Batched Multi-Client Decode ----------------------------------------

        fn collectDecodeBatch(self: *Self, out: *[max_rows_c]usize) usize {
            const total = self.requests.items.len;
            if (total == 0) return 0;
            if (self.decode_cursor >= total) self.decode_cursor = 0;

            var count: usize = 0;
            for (0..total) |off| {
                const idx = (self.decode_cursor + off) % total;
                if (self.requests.items[idx].status == .decoding) {
                    out[count] = idx;
                    count += 1;
                    if (count == max_rows_c) {
                        self.decode_cursor = (idx + 1) % total;
                        return count;
                    }
                }
            }
            self.decode_cursor = 0;
            return count;
        }

        /// Executes one batched multi-client decode step over `batch` request indices.
        pub fn stepBatchedDecode(self: *Self, batch: []const usize) Error!void {
            const b_len: u32 = @intCast(batch.len);
            var row_pos: [max_rows_c]u32 = @splat(0);
            var row_rope_delta: [max_rows_c]u32 = @splat(0);
            var row_slot: [max_rows_c]u32 = @splat(0);
            var need_host_logits = false;
            var has_ext_embd = false;

            for (batch, 0..) |req_idx, bi| {
                const req = &self.requests.items[req_idx];
                const lp = req.pos >> page_shift;
                try self.ensureWritablePages(req, lp, lp);

                self.tok_batch[bi] = req.pending_token;
                if (req.pending_token == runtime.abi.Step.ext_embd_sentinel) {
                    has_ext_embd = true;
                }
                row_pos[bi] = @intCast(req.pos);
                row_rope_delta[bi] = req.rope_delta;
                row_slot[bi] = req.slot.?;
                const force_think_end = req.thinking.shouldForceClose(self.tok.think_end_id);
                if (req.latent_remaining > 0 or (!force_think_end and (!req.opts.sampling.isGreedy() or
                    req.policy.blocksSpeculation(req.thinking.in_thinking) or
                    (req.opts.probe_logit_ids != null and req.stats.probe_logits == null) or
                    (req.opts.probe_logit_ids3 != null and req.stats.probe_logits3 == null) or
                    (req.opts.include_entropy and req.stats.first_step_entropy == null))))
                {
                    need_host_logits = true;
                }

                if (comptime Spec.has_ple) {
                    if (req.pending_token == runtime.abi.Step.ext_embd_sentinel and req.latent_ple.len == ple_dim_c) {
                        @memcpy(self.ple_batch[bi * ple_dim_c ..][0..ple_dim_c], req.latent_ple);
                    } else {
                        const pv = try self.ple.gather(self.io, req.tokens.items, req.pos);
                        @memcpy(self.ple_batch[bi * ple_dim_c ..][0..ple_dim_c], pv);
                    }
                }
            }

            const decode_flags: u32 = runtime.abi.Step.flag_multi_client |
                (if (has_ext_embd) runtime.abi.Step.flag_ext_embd else 0);
            try self.main_gpu.setStepFlagsAsync(decode_flags);
            try self.main_gpu.setRowsAsync(b_len);
            try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..b_len]));
            if (has_ext_embd) {
                for (batch, 0..) |req_idx, bi| {
                    const req = &self.requests.items[req_idx];
                    if (req.pending_token == runtime.abi.Step.ext_embd_sentinel and req.latent_embd.len == main_model_c.dims.d_model) {
                        try self.main_gpu.writeRowSliceAsync("embd", @intCast(bi), std.mem.sliceAsBytes(req.latent_embd));
                    }
                }
            }
            if (comptime Spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. b_len * ple_dim_c]));
            try self.main_gpu.writeRowPositionsAsync(row_pos[0..b_len]);
            try self.main_gpu.writeRowsAsync("row_rope_delta", std.mem.sliceAsBytes(row_rope_delta[0..b_len]));
            try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(row_slot[0..b_len]));
            try self.main_gpu.writeRowsAsync("row_prev_slot", std.mem.sliceAsBytes(row_slot[0..b_len]));
            if (comptime Spec.is_moe) {
                if (self.elastic_pool) |*ep| ep.armHybridIfActive();
            }
            try self.main_gpu.enqueue(.phases_graph);

            // Opt-in step-0 `result_norm` capture for linear-probe research (`#115`).
            var want_hidden = false;
            for (batch) |req_idx| {
                const req = &self.requests.items[req_idx];
                if (req.opts.include_hidden_state and req.stats.hidden_state == null) {
                    want_hidden = true;
                    break;
                }
            }
            if (want_hidden) {
                const d_model_c: usize = main_model_c.dims.d_model;
                const h_buf = try self.gpa.alloc(f32, b_len * d_model_c);
                defer self.gpa.free(h_buf);
                try self.main_gpu.readRows("result_norm", h_buf);
                for (batch, 0..) |req_idx, bi| {
                    const req = &self.requests.items[req_idx];
                    if (req.opts.include_hidden_state and req.stats.hidden_state == null) {
                        req.stats.hidden_state = try self.gpa.dupe(f32, h_buf[bi * d_model_c ..][0..d_model_c]);
                    }
                }
            }

            var next_toks: [max_rows_c]u32 = @splat(0);
            var continued_latent: [max_rows_c]bool = @splat(false);
            if (!need_host_logits) {
                var top1_buf: [2 * max_rows_c]u32 = undefined;
                try self.main_gpu.readInts("top1", top1_buf[0 .. 2 * b_len]);
                for (batch, 0..) |req_idx, bi| {
                    const req = &self.requests.items[req_idx];
                    if (req.thinking.shouldForceClose(self.tok.think_end_id)) {
                        next_toks[bi] = self.tok.think_end_id.?;
                    } else {
                        next_toks[bi] = top1_buf[2 * bi];
                        if (req.policy.blocksTop1(next_toks[bi], .{ .slice = self.tok.vocab }, req.thinking.in_thinking)) {
                            need_host_logits = true;
                        }
                    }
                }
            }
            if (need_host_logits) {
                try self.main_gpu.readRows("logits", self.logits_batch[0 .. b_len * vocab_size_c]);
                for (batch, 0..) |req_idx, bi| {
                    const req = &self.requests.items[req_idx];
                    const row_logits = self.logits_batch[bi * vocab_size_c ..][0..vocab_size_c];
                    if (req.latent_remaining > 0 and req.pos + 2 < max_ctx) {
                        if (self.later_reader == null) {
                            self.later_reader = try later.TokenEmbdReader.open(self.gpa, self.io, self.model_path);
                        }
                        if (req.latent_embd.len == 0) {
                            req.latent_embd = try self.gpa.alloc(f32, main_model_c.dims.d_model);
                        }
                        if (comptime Spec.has_ple) {
                            if (req.latent_ple.len == 0) {
                                req.latent_ple = try self.gpa.alloc(f32, ple_dim_c);
                            }
                        }
                        try req.tokens.append(self.gpa, 0);
                        const next_pos = req.pos + 1;
                        const dec = try later.synthesizeSoftStep(
                            self.io,
                            &self.later_reader.?,
                            row_logits,
                            .{
                                .steps = req.opts.latent_steps,
                                .top_k = req.opts.latent_top_k,
                                .temp = req.opts.latent_temp,
                                .min_entropy = req.opts.latent_min_entropy,
                                .stop_prob = req.opts.latent_stop_prob,
                            },
                            self.tok.think_end_id,
                            self.tok.eos_id,
                            if (comptime Spec.has_ple) &self.ple else null,
                            req.tokens.items,
                            next_pos,
                            req.latent_embd,
                            if (comptime Spec.has_ple) req.latent_ple else null,
                        );
                        req.recordEntropy(dec.entropy);
                        if (dec.continue_latent) {
                            req.pos = next_pos;
                            req.pending_token = runtime.abi.Step.ext_embd_sentinel;
                            req.latent_remaining -= 1;
                            req.stats.latent_steps_used += 1;
                            continued_latent[bi] = true;
                            continue;
                        }
                        _ = req.tokens.pop();
                        req.latent_remaining = 0;
                    }
                    if (req.thinking.shouldForceClose(self.tok.think_end_id)) {
                        next_toks[bi] = self.tok.think_end_id.?;
                        continue;
                    }
                    if (req.opts.probe_logit_ids) |pids| if (req.stats.probe_logits == null) {
                        req.stats.probe_logits = .{
                            if (pids[0] < vocab_size_c) row_logits[pids[0]] else -std.math.inf(f32),
                            if (pids[1] < vocab_size_c) row_logits[pids[1]] else -std.math.inf(f32),
                        };
                    };
                    if (req.opts.probe_logit_ids3) |p3| if (req.stats.probe_logits3 == null) {
                        req.stats.probe_logits3 = .{
                            if (p3[0] < vocab_size_c) row_logits[p3[0]] else -std.math.inf(f32),
                            if (p3[1] < vocab_size_c) row_logits[p3[1]] else -std.math.inf(f32),
                            if (p3[2] < vocab_size_c) row_logits[p3[2]] else -std.math.inf(f32),
                        };
                    };
                    const vocab: decode_policy.VocabView = .{ .slice = self.tok.vocab };
                    const sampled = req.policy.sampleLogits(row_logits, req.pos, vocab, req.thinking.in_thinking);
                    next_toks[bi] = sampled.token;
                    req.recordEntropy(sampled.entropy);
                }
            }

            for (batch, 0..) |req_idx, bi| {
                if (continued_latent[bi]) continue;
                const req = &self.requests.items[req_idx];
                req.pos += 1;
                try self.commitEmittedToken(req, next_toks[bi]);
            }

            if (comptime Spec.is_moe) {
                if (self.elastic_pool) |*ep| {
                    if (!ep.isFullyResident()) {
                        try self.main_gpu.readMoeLog(self.moe_log_buf);
                        try ep.onDecodeStep(self.moe_log_buf, max_rows_c, b_len, self.main_gpu.stream);
                    }
                }
            }
        }

        /// Exits solo-MTP mode if active, syncing the recurrent ring back to its slot.
        pub fn exitSoloMtp(self: *Self) Error!void {
            return solo_mtp.exitSoloMtp(self);
        }

        // ---- Token Emission & Completion ----------------------------------------

        /// Appends `tok_id` to `req`, emits streaming UTF-8 deltas, and finalizes on stop/length.
        pub fn commitEmittedToken(self: *Self, req: *Request, tok_id: u32) Error!void {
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
                req.stats.stop_reason = if (self.tok.isStopToken(tok_id)) .eos else .stop_sequence;
                try self.finishRequest(req);
                return;
            }

            req.stats.completion_tokens += 1;
            if (req.progress) |p| p.decodeTokens(req.stats.completion_tokens);
            const step_ent = req.last_step_entropy;
            req.last_step_entropy = null;
            if (req.loop_det.push(tok_id, step_ent)) |lm| {
                req.stats.finish_reason = .length;
                req.stats.stop_reason = .repetition_loop;
                req.stats.loop_metrics = lm;
                try self.finishRequest(req);
                return;
            }
            if (req.stats.completion_tokens >= req.opts.max_tokens or req.pos + 1 >= max_ctx) {
                req.stats.finish_reason = .length;
                req.stats.stop_reason = .max_tokens;
                try self.finishRequest(req);
                return;
            }
        }

        fn handleEmittedToken(self: *Self, req: *Request, id: u32) Error!bool {
            if (self.tok.isStopToken(id)) return true;
            if (self.tok.think_start_id) |ts| {
                if (id == ts) {
                    if (try self.flushDecoder(req)) return true;
                    _ = req.thinking.onToken(id, self.tok.think_start_id, self.tok.think_end_id);
                    return false;
                }
            }
            if (self.tok.think_end_id) |te| {
                if (id == te) {
                    if (try self.flushDecoder(req)) return true;
                    _ = req.thinking.onToken(id, self.tok.think_start_id, self.tok.think_end_id);
                    return false;
                }
            }
            const ev = req.thinking.onToken(id, self.tok.think_start_id, self.tok.think_end_id);
            if (ev == .reasoning_token) req.stats.thinking_tokens = req.thinking.emitted;
            const piece = self.tok.tokenBytes(id);
            req.policy.onCommitted(id, piece, req.thinking.in_thinking);
            self.delta_buf.clearRetainingCapacity();
            try req.stream_dec.push(piece, self.gpa, &self.delta_buf);
            const kind: session.DeltaKind = if (req.thinking.in_thinking) .reasoning else .content;
            return try req.stop_matcher.push(self.gpa, kind, self.delta_buf.items, req.sink);
        }

        fn flushDecoder(self: *Self, req: *Request) Error!bool {
            self.delta_buf.clearRetainingCapacity();
            try req.stream_dec.flush(self.gpa, &self.delta_buf);
            const kind: session.DeltaKind = if (req.thinking.in_thinking) .reasoning else .content;
            return try req.stop_matcher.push(self.gpa, kind, self.delta_buf.items, req.sink);
        }

        fn finishRequest(self: *Self, req: *Request) Error!void {
            if (self.solo_mtp_req == req.id) try self.exitSoloMtp();
            if (req.opts.thinking_budget_tokens) |b| {
                if (b > 0 and req.thinking.emitted >= b) req.stats.thinking_budget_hit = true;
            }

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
                try branch_sessions.completeSessionRequest(self, req, sid);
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
                    const persist_disk = self.disk_cache_store != null and !req.opts.no_disk_cache;
                    const cur_segs = req.pos / disk_cache.segment_tokens;
                    const at_seg_boundary = req.pos >= disk_cache.segment_tokens and (req.pos % disk_cache.segment_tokens) == 0;
                    const want_l3_snap = persist_disk and at_seg_boundary and cur_segs > req.last_disk_snap_seg;
                    try disk_io.checkpointAndPersist(self, req, slot, want_l2_ckpt, want_l3_snap, true);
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

        // ---- Internal Helpers ---------------------------------------------------

        /// Finds the index of request `id` in `self.requests`, or `null` if absent.
        pub fn findReqIndex(self: *const Self, id: RequestId) ?usize {
            for (self.requests.items, 0..) |*req, i| {
                if (req.id == id) return i;
            }
            return null;
        }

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
    };
}

/// Default `ContinuousScheduler` specialization (`spec.default`, Qwen4-35B-A3B).
pub const ContinuousScheduler: type = Scheduler(spec_mod.default);

test {
    _ = mm_vision;
}
