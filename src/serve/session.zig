//! Stateful Qwen4-35B-A3B + native MTP (`blk.40`) streaming inference session.
//!
//! Owns the CUDA context, backbone engine, shared-weight MTP drafter engine,
//! host PLE Shard 2 table, GGUF BPE tokenizer, and reusable host scratch
//! buffers. Designed to serve sequential chat/completion requests with zero
//! per-request GPU allocations and pre-captured CUDA graphs.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const models = @import("models");
const tokenizer = @import("tokenizer");
const sampler = @import("sampler.zig");
const page_cache = @import("page_cache.zig");
const prefix_cache = @import("prefix_cache.zig");

const Allocator = std.mem.Allocator;

const main_model = models.qwen4_35b_a3b;
const mtp_model = models.qwen4_mtp;
const prefill_model = models.qwen4_prefill;
const mtp_prefill_model = models.qwen4_mtp_prefill;
const main_layout = main_model.layout;
const mtp_layout = mtp_model.layout;
const prefill_layout = prefill_model.layout;
const mtp_prefill_layout = mtp_prefill_model.layout;

const max_rows: u32 = main_model.limits.max_rows;
const prefill_rows: u32 = prefill_model.limits.max_rows;
const mtp_prefill_rows: u32 = mtp_prefill_model.limits.max_rows;

fn computeGraphSizes(comptime cap: u32) []const u32 {
    comptime {
        var sizes: [8]u32 = undefined;
        var count: usize = 0;
        var s: u32 = cap;
        while (s >= 32 and s > max_rows and count < sizes.len) : (s /= 2) {
            sizes[count] = s;
            count += 1;
            if ((s & 1) != 0) break;
        }
        const final = sizes[0..count].*;
        return &final;
    }
}

const prefill_graph_sizes: []const u32 = computeGraphSizes(prefill_rows);
const mtp_prefill_graph_sizes: []const u32 = computeGraphSizes(mtp_prefill_rows);
const hc_row_bytes: usize = main_model.dims.hcDim() * @sizeOf(f32);
const ple_dim: usize = main_model.dims.ple_dim;
const vocab_size: usize = main_model.dims.vocab;

/// Errors returned while initializing or running a `Qwen4Session`.
pub const Error = error{
    OutOfMemory,
    EmptyPrompt,
    ContextExceeded,
    InvalidPleShardPath,
    CallbackFailed,
} || cuda.Error || engine.Error || weights.gguf.ParseFileError || weights.gguf.VerifyError || weights.arena.ReadError || weights.ple.ConfigError || weights.ple.OpenError || weights.ple.ReadError || tokenizer.Error || std.Io.File.OpenError || std.Io.File.ReadPositionalError || std.Io.File.StatError;

/// Configuration for initializing a `Qwen4Session`.
pub const Config = struct {
    /// Path to Shard 1 of the Qwen4 GGUF (`...-00001-of-00002.gguf`).
    model_path: []const u8,
    /// Host PLE Shard 2 backend (`mmap`, `prefetch`, or `direct_uring`).
    ple_mode: weights.ple.Mode = .mmap,
    /// Hard VRAM ceiling in bytes (default: 22 GiB for desktop safety).
    vram_limit: u64 = 22 << 30,
    /// Enable native MTP (`blk.40`) speculative decoding when `max_rows > 1`.
    enable_mtp: bool = true,
    /// Host-RAM budget in bytes for exact hybrid prefix caching (`#11`, default 2 GiB; 0 disables).
    prefix_cache_bytes: usize = 2 << 30,
    /// Optional kernel images for batched MTP (`blk.40`) prefill catch-up (`qwen4_mtp_prefill`).
    mtp_prefill_images: ?[]const [:0]const u8 = null,
};

/// Stream channel for emitted text deltas.
pub const DeltaKind = enum {
    reasoning,
    content,
};

/// Reason generation terminated.
pub const FinishReason = enum {
    stop,
    length,

    /// OpenAI API string representation.
    pub fn asStr(self: FinishReason) []const u8 {
        return switch (self) {
            .stop => "stop",
            .length => "length",
        };
    }
};

/// Per-request generation parameters.
pub const GenerateOptions = struct {
    max_tokens: u32 = 1024,
    sampling: sampler.Params = .{},
    reasoning_effort: tokenizer.ReasoningEffort = .off,
    /// Stop MTP drafting early when `top1 - top2` logit margin drops below this
    /// threshold (`null` drafts a fixed `max_rows - 1` tokens).
    margin_thresh: ?f32 = 2.5,
    /// Prompt-lookup n-gram length (`0` disables CPU n-gram drafting).
    prompt_lookup_n: u32 = 4,
    /// Optional UTF-8 stop sequences applied to the `.content` channel.
    stop_sequences: []const []const u8 = &.{},
    /// L2/L3 prefix cache persistence & eviction policy (`#69`: `.normal`, `.ephemeral`, `.pin`).
    cache_policy: page_cache.CachePolicy = .normal,
    /// Optional owner namespace hash (`0` = default) for `/v1/cache/*` lifecycle control (`#69`).
    cache_namespace_hash: u64 = 0,
};

/// Timing and acceptance statistics returned after `generate`.
pub const GenerateStats = struct {
    prompt_tokens: u32 = 0,
    /// Number of leading prompt tokens reused from live state or prefix cache (`#11`).
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    ttft_ms: f64 = 0,
    prompt_per_second: f64 = 0,
    decode_ms: f64 = 0,
    tok_per_sec: f64 = 0,
    mtp_drafted: u32 = 0,
    mtp_accepted: u32 = 0,
    finish_reason: FinishReason = .stop,
};

/// Streaming multi-pattern stop-sequence matcher for the `.content` channel.
/// Holds only the shortest trailing suffix that matches a prefix of any stop
/// sequence (zero streaming lag when no stop prefix is active), suppresses the
/// matched sequence and any following bytes, and flushes cleanly at EOS.
pub const StopMatcher = struct {
    stops: []const []const u8,
    pending: std.ArrayListUnmanaged(u8) = .empty,
    matched: bool = false,

    /// Creates a matcher watching `stops` (empty strings are ignored).
    pub fn init(stops: []const []const u8) StopMatcher {
        return .{ .stops = stops };
    }

    /// Releases the internal lookahead buffer.
    pub fn deinit(self: *StopMatcher, gpa: Allocator) void {
        self.pending.deinit(gpa);
    }

    /// Feeds `chunk` on `kind`, emitting guaranteed-safe text to `sink`.
    /// Returns `true` once any stop sequence has matched.
    pub fn push(
        self: *StopMatcher,
        gpa: Allocator,
        kind: DeltaKind,
        chunk: []const u8,
        sink: ?DeltaSink,
    ) Error!bool {
        if (self.matched) return true;
        if (chunk.len == 0) return false;
        if (kind != .content or !self.hasActiveStop()) {
            if (sink) |s| try s.emit(kind, chunk);
            return false;
        }
        try self.pending.appendSlice(gpa, chunk);
        if (self.earliestMatch()) |idx| {
            self.matched = true;
            if (idx > 0) {
                if (sink) |s| try s.emit(.content, self.pending.items[0..idx]);
            }
            self.pending.clearRetainingCapacity();
            return true;
        }
        const hold = self.longestPendingPrefix();
        const safe_len = self.pending.items.len - hold;
        if (safe_len > 0) {
            if (sink) |s| try s.emit(.content, self.pending.items[0..safe_len]);
            if (hold > 0) {
                std.mem.copyForwards(u8, self.pending.items[0..hold], self.pending.items[safe_len..]);
            }
            self.pending.shrinkRetainingCapacity(hold);
        }
        return false;
    }

    /// Emits any buffered non-matching lookahead bytes at end of generation.
    pub fn flush(self: *StopMatcher, sink: ?DeltaSink) Error!void {
        if (self.matched or self.pending.items.len == 0) return;
        if (sink) |s| try s.emit(.content, self.pending.items);
        self.pending.clearRetainingCapacity();
    }

    fn hasActiveStop(self: *const StopMatcher) bool {
        for (self.stops) |s| {
            if (s.len > 0) return true;
        }
        return false;
    }

    fn earliestMatch(self: *const StopMatcher) ?usize {
        var best: ?usize = null;
        for (self.stops) |pat| {
            if (pat.len == 0) continue;
            if (std.mem.find(u8, self.pending.items, pat)) |pos| {
                if (best == null or pos < best.?) best = pos;
            }
        }
        return best;
    }

    fn longestPendingPrefix(self: *const StopMatcher) usize {
        const buf = self.pending.items;
        var longest: usize = 0;
        for (self.stops) |pat| {
            if (pat.len <= 1) continue;
            const max_k = @min(buf.len, pat.len - 1);
            var k = max_k;
            while (k > longest) : (k -= 1) {
                if (std.mem.eql(u8, buf[buf.len - k ..], pat[0..k])) {
                    longest = k;
                    break;
                }
            }
        }
        return longest;
    }
};

/// Callback interface receiving UTF-8 text deltas during streaming generation.
pub const DeltaSink = struct {
    ctx: *anyopaque,
    emitFn: *const fn (ctx: *anyopaque, kind: DeltaKind, text: []const u8) Error!void,

    /// Delivers a UTF-8 delta slice to the sink.
    pub fn emit(self: DeltaSink, kind: DeltaKind, text: []const u8) Error!void {
        if (text.len == 0) return;
        return self.emitFn(self.ctx, kind, text);
    }
};

const PleSource = struct {
    cfg: weights.ple.Config,
    table: weights.ple.Table,
    rows: [weights.ple.max_heads]u32 = @splat(0),
    values: []f32,

    fn open(
        gpa: Allocator,
        io: std.Io,
        header: *const weights.gguf.Header,
        model_path: []const u8,
        mode: weights.ple.Mode,
    ) Error!PleSource {
        const cfg = try weights.ple.Config.fromHeader(header);
        const suffix = "-00001-of-00002.gguf";
        if (!std.mem.endsWith(u8, model_path, suffix)) return error.InvalidPleShardPath;
        const prefix = model_path[0 .. model_path.len - suffix.len];
        const shard2 = try std.mem.concat(gpa, u8, &.{ prefix, "-00002-of-00002.gguf" });
        defer gpa.free(shard2);

        var table = try weights.ple.Table.openWithMode(gpa, io, .cwd(), shard2, "per_layer_token_embd.weight", mode);
        errdefer table.close(io);
        const values = try gpa.alloc(f32, cfg.totalWidth());
        return .{ .cfg = cfg, .table = table, .values = values };
    }

    fn deinit(self: *PleSource, gpa: Allocator, io: std.Io) void {
        self.table.close(io);
        gpa.free(self.values);
    }

    /// Gathers the host PLE embedding vector for `token_ids[pos]`.
    pub fn gather(self: *PleSource, io: std.Io, token_ids: []const u32, pos: usize) Error![]const f32 {
        const heads = self.cfg.headCount();
        self.cfg.hashRows(token_ids, pos, self.rows[0..heads]);
        try self.table.gather(io, self.rows[0..heads], self.values);
        return self.values;
    }
};

/// Long-lived Qwen4-35B-A3B inference session with native MTP (`blk.40`).
pub const Qwen4Session = struct {
    gpa: Allocator,
    io: std.Io,
    context: cuda.Context,
    tok: tokenizer.Tokenizer,
    ple: PleSource,
    main_gpu: engine.Engine(main_layout),
    prefill_gpu: ?engine.Engine(prefill_layout),
    mtp_gpu: ?engine.Engine(mtp_layout),
    mtp_prefill_gpu: ?engine.Engine(mtp_prefill_layout),
    prev_h_dev: cuda.DevicePtr,
    catchup_graphs: [max_rows]?cuda.GraphExec,
    ple_batch: []f32,
    history: []u32,
    logits_batch: []f32,
    /// Exact token sequence currently resident in `main_gpu` & `mtp_gpu` KV/GDN state.
    live_tokens: std.ArrayListUnmanaged(u32) = .empty,
    /// Host-RAM token-ID radix tree holding GDN/conv + delta QSA KV checkpoints (`#11`).
    prefix_cache: prefix_cache.PrefixCache,
    vram_used_mib: u64,
    vram_total_mib: u64,

    /// Loads tokenizer, PLE shard 2, backbone weights, optional shared-state
    /// batched prefill engine, and (when enabled and `max_rows > 1`) the
    /// shared-weight MTP drafter, then pre-captures all CUDA graphs.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        config: Config,
        main_images: []const [:0]const u8,
        mtp_images: []const [:0]const u8,
        prefill_images: ?[]const [:0]const u8,
    ) Error!Qwen4Session {
        var diag: weights.gguf.Diagnostic = .{};
        var header = try weights.gguf.parseFile(gpa, io, .cwd(), config.model_path, &diag);
        defer header.deinit();
        try weights.verify(&header, main_model.profile, &diag);

        var tok = try tokenizer.Tokenizer.fromGguf(gpa, &header);
        errdefer tok.deinit();

        var ple = try PleSource.open(gpa, io, &header, config.model_path, config.ple_mode);
        errdefer ple.deinit(gpa, io);

        try cuda.init();
        const device = try cuda.Device.get(0);
        var context = try cuda.Context.create(device, .{});
        errdefer release(context.destroy());
        const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));

        // Load backbone weights into a temporary host arena, upload to GPU, then free host RAM.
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

        const use_mtp = config.enable_mtp and max_rows > 1;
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
                break :blk try engine.Engine(mtp_layout).initShared(main_layout, mtp_images, mtp_arena, main_gpu.weights, .{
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
            // Pre-capture MTP draft graphs for `rows = 1..max_rows` (used for fused catch-up + draft_0).
            for (1..max_rows + 1) |r| {
                try mtp_gpu.?.setRows(@intCast(r));
                try mtp_gpu.?.reset();
                try mtp_gpu.?.run(.phases_graph);
            }
        }

        var prefill_gpu: ?engine.Engine(prefill_layout) = null;
        errdefer if (prefill_gpu) |*p| p.deinit();
        if (prefill_images) |imgs| {
            if (prefill_rows > max_rows) {
                prefill_gpu = try engine.Engine(prefill_layout).initSharedAllWithHost(
                    main_layout,
                    imgs,
                    main_gpu.weights,
                    main_gpu.state,
                    main_gpu.host_state_dev,
                    .{
                        .vram_limit = config.vram_limit,
                        .mega = null,
                        .sequence = .{ .workers = sms, .lanes = 32 },
                    },
                );
                // Pre-capture power-of-two prefill CUDA graphs (`prefill_rows` down to `32`)
                // so prompts of any length pay zero graph capture stalls.
                inline for (prefill_graph_sizes) |sz| {
                    try prefill_gpu.?.setRows(sz);
                    try prefill_gpu.?.reset();
                    try prefill_gpu.?.run(.phases_graph);
                }
            }
        }

        var mtp_prefill_gpu: ?engine.Engine(mtp_prefill_layout) = null;
        errdefer if (mtp_prefill_gpu) |*mp| mp.deinit();
        if (config.mtp_prefill_images) |mp_imgs| {
            if (mtp_gpu != null and mtp_prefill_rows > max_rows) {
                mtp_prefill_gpu = try engine.Engine(mtp_prefill_layout).initSharedDual(
                    mtp_layout,
                    main_layout,
                    mp_imgs,
                    mtp_gpu.?.weights,
                    main_gpu.weights,
                    mtp_gpu.?.state,
                    mtp_gpu.?.host_state_dev,
                    .{
                        .vram_limit = config.vram_limit,
                        .mega = null,
                        .sequence = .{ .workers = sms, .lanes = 32 },
                    },
                );
                inline for (mtp_prefill_graph_sizes) |sz| {
                    try mtp_prefill_gpu.?.setRows(sz);
                    try mtp_prefill_gpu.?.reset();
                    try mtp_prefill_gpu.?.run(.phases_graph);
                }
            }
        }

        // Pre-capture verify graphs for all row counts `1..max_rows` so the first request pays no capture stall.
        for (1..max_rows + 1) |r| {
            try main_gpu.setRows(@intCast(r));
            try main_gpu.reset();
            try main_gpu.run(.phases_graph);
        }

        const ple_batch = try gpa.alloc(f32, @max(max_rows, prefill_rows) * ple_dim);
        errdefer gpa.free(ple_batch);
        const history = try gpa.alloc(u32, main_model.limits.max_ctx + max_rows);
        errdefer gpa.free(history);
        const logits_batch = try gpa.alloc(f32, max_rows * vocab_size);
        errdefer gpa.free(logits_batch);

        var pcache = try prefix_cache.PrefixCache.init(gpa, config.prefix_cache_bytes);
        errdefer pcache.deinit();

        const mem_info = try cuda.memInfo();
        const used_mib = mem_info.used() / (1 << 20);
        const total_mib = mem_info.total / (1 << 20);

        return .{
            .gpa = gpa,
            .io = io,
            .context = context,
            .tok = tok,
            .ple = ple,
            .main_gpu = main_gpu,
            .prefill_gpu = prefill_gpu,
            .mtp_gpu = mtp_gpu,
            .mtp_prefill_gpu = mtp_prefill_gpu,
            .prev_h_dev = prev_h_dev,
            .catchup_graphs = catchup_graphs,
            .ple_batch = ple_batch,
            .history = history,
            .logits_batch = logits_batch,
            .live_tokens = .empty,
            .prefix_cache = pcache,
            .vram_used_mib = used_mib,
            .vram_total_mib = total_mib,
        };
    }

    /// Releases all GPU resources, graphs, PLE table, tokenizer, and scratch buffers.
    pub fn deinit(self: *Qwen4Session) void {
        self.prefix_cache.deinit();
        self.live_tokens.deinit(self.gpa);
        self.gpa.free(self.logits_batch);
        self.gpa.free(self.history);
        self.gpa.free(self.ple_batch);
        for (&self.catchup_graphs) |*slot| {
            if (slot.*) |exec| release(exec.destroy());
            slot.* = null;
        }
        if (self.prev_h_dev != 0) {
            release(cuda.memory.free(self.prev_h_dev));
            self.prev_h_dev = 0;
        }
        if (self.mtp_prefill_gpu) |*mp| mp.deinit();
        if (self.prefill_gpu) |*p| p.deinit();
        if (self.mtp_gpu) |*mtp| mtp.deinit();
        self.main_gpu.deinit();
        self.ple.deinit(self.gpa, self.io);
        self.tok.deinit();
        release(self.context.destroy());
    }

    /// Maximum context length supported by the compiled model.
    pub fn maxContext() u32 {
        return main_model.limits.max_ctx;
    }

    /// Maximum batched prefill chunk size compiled into `qwen4_prefill`.
    pub fn prefillRows() u32 {
        return prefill_rows;
    }

    /// Clears all cached host-RAM checkpoints and resets live token tracking
    /// (for benchmarking cold vs warm TTFT).
    pub fn clearPrefixCache(self: *Qwen4Session) Error!void {
        const cap = self.prefix_cache.max_bytes;
        self.prefix_cache.deinit();
        self.prefix_cache = try prefix_cache.PrefixCache.init(self.gpa, cap);
        self.live_tokens.clearRetainingCapacity();
    }

    /// Runs prefill + streaming speculative decode for `prompt_ids`, invoking
    /// `sink.emit(kind, text)` for every valid UTF-8 delta chunk.
    pub fn generate(
        self: *Qwen4Session,
        prompt_ids: []const u32,
        opts: GenerateOptions,
        sink: ?DeltaSink,
    ) Error!GenerateStats {
        if (prompt_ids.len == 0) return error.EmptyPrompt;
        const max_ctx: usize = main_model.limits.max_ctx;
        if (prompt_ids.len >= max_ctx) return error.ContextExceeded;

        const t_req_start = std.Io.Timestamp.now(self.io, .awake);

        const seed: u64 = if (opts.sampling.seed != 0)
            opts.sampling.seed
        else
            @truncate(@as(u96, @bitCast(t_req_start.toNanoseconds())));
        var samp = sampler.Sampler.init(seed);
        const greedy = opts.sampling.isGreedy();

        // Invalidate live GPU lineage on any error/cancel so a subsequent request
        // never assumes GPU KV/SSM still matches `live_tokens` (#45).
        errdefer self.live_tokens.clearRetainingCapacity();

        @memcpy(self.history[0..prompt_ids.len], prompt_ids);
        var cached_len: usize = 0;
        var cur_tok = try self.prefill(prompt_ids, &samp, opts.sampling, &cached_len);

        const ttft_ns: u64 = @intCast(t_req_start.untilNow(self.io, .awake).toNanoseconds());
        const t_dec_start = std.Io.Timestamp.now(self.io, .awake);
        const new_prompt_toks = prompt_ids.len - cached_len;
        const prompt_tps: f64 = if (ttft_ns > 0)
            @as(f64, @floatFromInt(new_prompt_toks)) / (@as(f64, @floatFromInt(ttft_ns)) / 1e9)
        else
            0;

        var stats: GenerateStats = .{
            .prompt_tokens = @intCast(prompt_ids.len),
            .cached_tokens = @intCast(cached_len),
            .ttft_ms = @as(f64, @floatFromInt(ttft_ns)) / 1e6,
            .prompt_per_second = prompt_tps,
        };

        var stream_dec: tokenizer.StreamDecoder = .{};
        var delta_buf: std.ArrayListUnmanaged(u8) = .empty;
        defer delta_buf.deinit(self.gpa);
        var stop_matcher = StopMatcher.init(opts.stop_sequences);
        defer stop_matcher.deinit(self.gpa);

        var in_thinking = opts.reasoning_effort != .off;
        const max_gen: usize = @min(@as(usize, opts.max_tokens), max_ctx - prompt_ids.len);
        if (max_gen == 0) {
            stats.finish_reason = .length;
            return stats;
        }

        // Emit the first token predicted by prefill.
        if (try self.handleEmittedToken(cur_tok, &in_thinking, &stream_dec, &delta_buf, &stop_matcher, sink)) {
            try flushAll(&stream_dec, in_thinking, self.gpa, &delta_buf, &stop_matcher, sink);
            stats.finish_reason = .stop;
            return stats;
        }
        stats.completion_tokens = 1;
        if (stats.completion_tokens >= max_gen) {
            try flushAll(&stream_dec, in_thinking, self.gpa, &delta_buf, &stop_matcher, sink);
            stats.finish_reason = .length;
            finalizeDecodeStats(&stats, self.io, t_dec_start);
            return stats;
        }

        const use_mtp = self.mtp_gpu != null and max_rows > 1;
        if (!use_mtp) {
            try self.decodeSingleRow(prompt_ids.len, &cur_tok, max_gen, &samp, opts.sampling, &in_thinking, &stream_dec, &delta_buf, &stop_matcher, sink, &stats);
            try flushAll(&stream_dec, in_thinking, self.gpa, &delta_buf, &stop_matcher, sink);
            finalizeDecodeStats(&stats, self.io, t_dec_start);
            return stats;
        }

        const mtp = &self.mtp_gpu.?;
        var pass_tokens: [max_rows]u32 = undefined;
        var verify_top1: [2 * max_rows]u32 = undefined;
        var local_win: [2 + max_rows]u32 = undefined;
        var pending_toks: [max_rows]u32 = undefined;
        var mtp_pending: u32 = 0;
        var pending_from_main: bool = false;

        var committed: usize = 0; // number of tokens already fed into `main_gpu` after prefill
        while (stats.completion_tokens < max_gen) {
            const pos_base = prompt_ids.len + committed;
            if (pos_base + 1 >= max_ctx) {
                stats.finish_reason = .length;
                break;
            }
            const remaining_gen = max_gen - stats.completion_tokens;
            const remaining_ctx = max_ctx - pos_base - 1;
            const max_k_allowed: u32 = @intCast(@min(@as(usize, max_rows - 1), @min(remaining_gen, remaining_ctx)));

            self.history[pos_base] = cur_tok;
            const prefix_len: usize = @min(2, pos_base);
            for (0..prefix_len) |i| local_win[i] = self.history[pos_base - prefix_len + i];
            pass_tokens[0] = cur_tok;
            local_win[prefix_len] = cur_tok;

            var actual_k: u32 = 0;
            var used_lookup = false;

            if (max_k_allowed > 0) {
                if (opts.prompt_lookup_n > 0) {
                    const found_raw = lookupNgramDraft(self.history, pos_base, opts.prompt_lookup_n, max_k_allowed, pass_tokens[1..]);
                    // Never draft tokens past a stop token (#46).
                    var found = found_raw;
                    for (0..found_raw) |li| {
                        if (self.tok.isStopToken(pass_tokens[1 + li])) {
                            found = @intCast(li + 1);
                            break;
                        }
                    }
                    if (found > 0) {
                        used_lookup = true;
                        actual_k = found;
                        for (0..found) |d_idx| {
                            local_win[prefix_len + d_idx + 1] = pass_tokens[d_idx + 1];
                        }
                        if (pending_from_main) {
                            try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", mtp_pending), hc_row_bytes, mtp.stream);
                            if (mtp_pending >= 1) {
                                try mtp.setPosition(@intCast(pos_base - mtp_pending));
                                try mtp.setRows(mtp_pending);
                                try mtp.writeRows("tokens", std.mem.sliceAsBytes(pending_toks[0..mtp_pending]));
                                try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.main_gpu.registerPtr("res_hc", 0), mtp_pending * hc_row_bytes, mtp.stream);
                                try mtp.runGraph(self.catchup_graphs[mtp_pending - 1].?);
                            } else {
                                try mtp.wait();
                            }
                            mtp_pending = 0;
                            pending_from_main = false;
                        }
                    }
                }
                if (!used_lookup) {
                    var d_in: u32 = cur_tok;
                    var d0_rows: u32 = 1;
                    var d0_toks: [max_rows]u32 = undefined;
                    for (0..max_k_allowed) |d_idx| {
                        if (d_idx == 0) {
                            d0_rows = mtp_pending + 1;
                            for (0..mtp_pending) |pi| d0_toks[pi] = pending_toks[pi];
                            d0_toks[mtp_pending] = cur_tok;
                            const h_src = if (pending_from_main) self.main_gpu.registerPtr("res_hc", 0) else self.prev_h_dev;
                            try mtp.setStepAsync(@intCast(pos_base - mtp_pending), d0_rows);
                            try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), h_src, d0_rows * hc_row_bytes, mtp.stream);
                            try mtp.writeRowsAsync("tokens", std.mem.sliceAsBytes(d0_toks[0..d0_rows]));
                            mtp_pending = 0;
                            pending_from_main = false;
                        } else {
                            const h_src = if (d_idx == 1) mtp.registerPtr("res_hc", d0_rows - 1) else mtp.registerPtr("res_hc", 0);
                            try mtp.setRowsAsync(1);
                            try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), h_src, hc_row_bytes, mtp.stream);
                            try mtp.writeRowsAsync("tokens", std.mem.asBytes(&d_in));
                        }
                        try mtp.enqueue(.phases_graph);
                        // Overlap CPU PLE gather for `pass_tokens[d_idx]` with GPU MTP draft `d_idx`.
                        const vals = try self.ple.gather(self.io, local_win[0 .. prefix_len + d_idx + 1], prefix_len + d_idx);
                        @memcpy(self.ple_batch[d_idx * ple_dim ..][0..ple_dim], vals);
                        var d_out: [2]u32 = undefined;
                        try mtp.readInts("top1", &d_out);
                        const margin: f32 = @bitCast(d_out[1]);
                        pass_tokens[d_idx + 1] = d_out[0];
                        local_win[prefix_len + d_idx + 1] = d_out[0];
                        d_in = d_out[0];
                        actual_k += 1;
                        if (self.tok.isStopToken(d_out[0])) break;
                        if (opts.margin_thresh) |thresh| {
                            if (margin < thresh) break;
                        }
                    }
                }
            } else if (pending_from_main) {
                try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", mtp_pending), hc_row_bytes, mtp.stream);
                if (mtp_pending >= 1) {
                    try mtp.setPosition(@intCast(pos_base - mtp_pending));
                    try mtp.setRows(mtp_pending);
                    try mtp.writeRows("tokens", std.mem.sliceAsBytes(pending_toks[0..mtp_pending]));
                    try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.main_gpu.registerPtr("res_hc", 0), mtp_pending * hc_row_bytes, mtp.stream);
                    try mtp.runGraph(self.catchup_graphs[mtp_pending - 1].?);
                } else {
                    try mtp.wait();
                }
                mtp_pending = 0;
                pending_from_main = false;
            }

            const verify_rows = actual_k + 1;
            if (used_lookup or actual_k == 0) {
                for (0..verify_rows) |r_idx| {
                    const vals = try self.ple.gather(self.io, local_win[0 .. prefix_len + r_idx + 1], prefix_len + r_idx);
                    @memcpy(self.ple_batch[r_idx * ple_dim ..][0..ple_dim], vals);
                }
            } else {
                const last_vals = try self.ple.gather(self.io, local_win[0 .. prefix_len + verify_rows], prefix_len + actual_k);
                @memcpy(self.ple_batch[actual_k * ple_dim ..][0..ple_dim], last_vals);
            }

            try self.main_gpu.setRowsAsync(verify_rows);
            try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(pass_tokens[0..verify_rows]));
            try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. verify_rows * ple_dim]));
            try self.main_gpu.enqueue(.phases_graph);

            var n_accepted: u32 = 0;
            var next_tok: u32 = 0;
            if (greedy) {
                try self.main_gpu.readInts("top1", verify_top1[0 .. 2 * verify_rows]);
                while (n_accepted < actual_k and verify_top1[2 * n_accepted] == pass_tokens[n_accepted + 1]) : (n_accepted += 1) {}
                next_tok = verify_top1[2 * n_accepted];
            } else {
                const rows_logits = self.logits_batch[0 .. verify_rows * vocab_size];
                try self.main_gpu.readRows("logits", rows_logits);
                var rejected = false;
                while (n_accepted < actual_k) : (n_accepted += 1) {
                    const row_slice = rows_logits[n_accepted * vocab_size ..][0..vocab_size];
                    const outcome = samp.verifyDraftAt(pass_tokens[n_accepted + 1], row_slice, opts.sampling, pos_base + n_accepted);
                    if (!outcome.accepted) {
                        next_tok = outcome.token;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    const last_slice = rows_logits[actual_k * vocab_size ..][0..vocab_size];
                    next_tok = samp.sampleAt(last_slice, opts.sampling, pos_base + actual_k);
                }
            }

            stats.mtp_drafted += actual_k;
            stats.mtp_accepted += n_accepted;

            // Emit accepted draft tokens, then `next_tok`. Track `eff_accepted` so a
            // stop inside an accepted draft run (`i < n_accepted`) rewinds backbone and
            // MTP positions right behind row `i` rather than keeping unemitted drafts (#46).
            var stopped = false;
            var eff_accepted: u32 = n_accepted;
            for (0..n_accepted) |i| {
                const accepted_tok = pass_tokens[i + 1];
                if (try self.handleEmittedToken(accepted_tok, &in_thinking, &stream_dec, &delta_buf, &stop_matcher, sink)) {
                    stats.finish_reason = .stop;
                    stopped = true;
                    eff_accepted = @intCast(i);
                    break;
                }
                self.history[pos_base + 1 + i] = accepted_tok;
                stats.completion_tokens += 1;
                if (stats.completion_tokens >= max_gen) {
                    stats.finish_reason = .length;
                    stopped = true;
                    eff_accepted = @intCast(i + 1);
                    break;
                }
            }
            if (!stopped) {
                if (try self.handleEmittedToken(next_tok, &in_thinking, &stream_dec, &delta_buf, &stop_matcher, sink)) {
                    stats.finish_reason = .stop;
                    stopped = true;
                } else {
                    stats.completion_tokens += 1;
                    if (stats.completion_tokens >= max_gen) {
                        stats.finish_reason = .length;
                        stopped = true;
                    }
                }
            }

            committed += eff_accepted + 1;
            cur_tok = next_tok;

            // Rewind backbone position if any draft was rejected (or cut by an early stop),
            // and catch up MTP KV cache even on the final stopping step so
            // `main_gpu.pos == mtp_gpu.pos == live_tokens.len`.
            const new_pos: u32 = @intCast(pos_base + eff_accepted + 1);
            if (eff_accepted < actual_k) {
                try self.main_gpu.setPositionAsync(new_pos);
            }
            if (used_lookup or actual_k == 0) {
                const catch_rows = eff_accepted + 1;
                try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.prev_h_dev, hc_row_bytes, mtp.stream);
                if (eff_accepted >= 1) {
                    try cuda.memory.copyDtoDAsync(
                        mtp.registerPtr("mtp_h", 1),
                        self.main_gpu.registerPtr("res_hc", 0),
                        eff_accepted * hc_row_bytes,
                        mtp.stream,
                    );
                }
                try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", eff_accepted), hc_row_bytes, mtp.stream);
                try mtp.setPosition(@intCast(pos_base));
                try mtp.setRows(catch_rows);
                try mtp.writeRows("tokens", std.mem.sliceAsBytes(pass_tokens[0..catch_rows]));
                try mtp.runGraph(self.catchup_graphs[catch_rows - 1].?);
                mtp_pending = 0;
                pending_from_main = false;
            } else if (stopped) {
                // End of turn: flush MTP KV cache now so `main_gpu.pos == mtp_gpu.pos`
                // for live-lineage continuity and prefix cache checkpoints.
                try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", eff_accepted), hc_row_bytes, mtp.stream);
                try mtp.setPosition(@intCast(pos_base + 1));
                if (eff_accepted >= 1) {
                    try mtp.setRows(eff_accepted);
                    try mtp.writeRows("tokens", std.mem.sliceAsBytes(pass_tokens[1 .. 1 + eff_accepted]));
                    try cuda.memory.copyDtoDAsync(
                        mtp.registerPtr("mtp_h", 0),
                        self.main_gpu.registerPtr("res_hc", 0),
                        eff_accepted * hc_row_bytes,
                        mtp.stream,
                    );
                    try mtp.runGraph(self.catchup_graphs[eff_accepted - 1].?);
                } else {
                    try mtp.wait();
                }
                mtp_pending = 0;
                pending_from_main = false;
            } else {
                // Defer catch-up into next step's `draft_0` (`rows = eff_accepted + 1`).
                mtp_pending = eff_accepted;
                for (0..eff_accepted) |i| pending_toks[i] = pass_tokens[i + 1];
                pending_from_main = true;
            }
            if (stopped) break;
        }

        // Update live token lineage and save an end-of-turn checkpoint so the
        // next turn in this chat is 0 ms restore and switching back later is instant.
        const live_len: usize = self.main_gpu.pos;
        self.live_tokens.clearRetainingCapacity();
        try self.live_tokens.appendSlice(self.gpa, self.history[0..live_len]);
        if (self.prefix_cache.max_bytes > 0 and live_len >= prompt_ids.len + 16) {
            self.saveCheckpoint(self.live_tokens.items) catch {};
        }

        try flushAll(&stream_dec, in_thinking, self.gpa, &delta_buf, &stop_matcher, sink);
        finalizeDecodeStats(&stats, self.io, t_dec_start);
        return stats;
    }

    fn runPrefillChunk(
        self: *Qwen4Session,
        pf: *engine.Engine(prefill_layout),
        prompt: []const u32,
        pos: usize,
        chunk: u32,
    ) Error!void {
        try pf.setRowsAsync(chunk);
        try pf.writeRowsAsync("tokens", std.mem.sliceAsBytes(prompt[pos..][0..chunk]));
        for (0..chunk) |r| {
            const vals = try self.ple.gather(self.io, prompt, pos + r);
            @memcpy(self.ple_batch[r * ple_dim ..][0..ple_dim], vals);
        }
        try pf.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. chunk * ple_dim]));
        try pf.run(.phases_graph);

        if (self.mtp_gpu) |*mtp| {
            var sub_pos: u32 = 0;
            if (self.mtp_prefill_gpu) |*mpf| {
                inline for (mtp_prefill_graph_sizes) |sz| {
                    while (chunk - sub_pos >= sz) {
                        try mpf.setPositionAsync(@intCast(pos + sub_pos));
                        try mpf.setRowsAsync(sz);
                        try mpf.writeRowsAsync("tokens", std.mem.sliceAsBytes(prompt[pos + sub_pos ..][0..sz]));
                        try cuda.memory.copyDtoDAsync(mpf.registerPtr("mtp_h", 0), self.prev_h_dev, hc_row_bytes, mpf.stream);
                        try cuda.memory.copyDtoDAsync(
                            mpf.registerPtr("mtp_h", 1),
                            pf.registerPtr("res_hc", sub_pos),
                            (sz - 1) * hc_row_bytes,
                            mpf.stream,
                        );
                        try mpf.enqueue(.phases_graph);
                        try cuda.memory.copyDtoDAsync(self.prev_h_dev, pf.registerPtr("res_hc", sub_pos + sz - 1), hc_row_bytes, mpf.stream);
                        sub_pos += sz;
                    }
                }
                if (sub_pos > 0) {
                    try mpf.wait();
                    try mtp.setPositionAsync(@intCast(pos + sub_pos));
                }
            }
            while (sub_pos < chunk) {
                const sub: u32 = @min(max_rows, chunk - sub_pos);
                try mtp.setRowsAsync(sub);
                try mtp.writeRowsAsync("tokens", std.mem.sliceAsBytes(prompt[pos + sub_pos ..][0..sub]));
                try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.prev_h_dev, hc_row_bytes, mtp.stream);
                if (sub > 1) {
                    try cuda.memory.copyDtoDAsync(
                        mtp.registerPtr("mtp_h", 1),
                        pf.registerPtr("res_hc", sub_pos),
                        (sub - 1) * hc_row_bytes,
                        mtp.stream,
                    );
                }
                try mtp.enqueueGraph(self.catchup_graphs[sub - 1].?);
                try cuda.memory.copyDtoDAsync(self.prev_h_dev, pf.registerPtr("res_hc", sub_pos + sub - 1), hc_row_bytes, mtp.stream);
                sub_pos += sub;
            }
            try mtp.wait();
        }
    }

    /// Prefills `prompt` using the batched prefill engine (plus MTP KV catchup)
    /// and returns the greedy first generated token.
    pub fn prefillGreedy(self: *Qwen4Session, prompt: []const u32) Error!u32 {
        var samp = sampler.Sampler.init(0);
        var cached: usize = 0;
        return self.prefill(prompt, &samp, .{ .temperature = 0.0 }, &cached);
    }

    /// Gathers the host-side PLE embedding for `token_ids[pos]`.
    pub fn gatherPle(self: *Qwen4Session, token_ids: []const u32, pos: usize) Error![]const f32 {
        return self.ple.gather(self.io, token_ids, pos);
    }

    fn longestCommonPrefix(a: []const u32, b: []const u32, cap: usize) usize {
        const limit = @min(@min(a.len, b.len), cap);
        var i: usize = 0;
        while (i < limit and a[i] == b[i]) : (i += 1) {}
        return i;
    }

    const gdn_conv_bytes: usize = (main_model.dims.ssm_conv_kernel - 1 + max_rows) * main_model.dims.ssmConvChannels() * @sizeOf(f32);
    const gdn_slot_bytes: usize = main_model.dims.ssm_dt_rank * main_model.dims.ssm_state_size * main_model.dims.ssm_state_size * @sizeOf(f32);
    const ple_conv_bytes: usize = ((main_model.dims.ple_conv_kernel - 1) * main_model.dims.ple_ngram_size + max_rows) * main_model.dims.hcDim() * @sizeOf(f32);
    const idx_raw_bytes: usize = 128 * main_model.dims.indexer_dim * @sizeOf(f32);
    const kv_q4: bool = (main_model.limits.kv_format == .q4_1);
    const idx_i8: bool = (main_model.limits.kv_format == .q8_0 or kv_q4);
    const kv_sink_bytes: usize = if (kv_q4) 16 * 2 * main_model.dims.n_kv_head * main_model.dims.head_dim * @sizeOf(f16) else 0;
    const kv_pos_bytes: usize = 2 * main_model.dims.n_kv_head * main_model.limits.kv_format.bytesFor(main_model.dims.head_dim);
    const max_pools: usize = main_model.limits.max_ctx / main_model.dims.compress_ratio;
    const idx_pool_q_bytes: usize = if (idx_i8) main_model.dims.indexer_dim else main_model.dims.indexer_dim * @sizeOf(f32);
    const idx_pool_s_offset: u64 = @as(u64, idx_raw_bytes) + @as(u64, max_pools) * main_model.dims.indexer_dim;
    const n_qsa_backbone: usize = main_model.n_layer / main_model.full_attention_interval;
    const n_gdn: usize = main_model.n_layer - n_qsa_backbone;

    fn recurrentBytes(has_mtp: bool) usize {
        return n_gdn * (gdn_conv_bytes + gdn_slot_bytes) +
            ple_conv_bytes +
            n_qsa_backbone * (idx_raw_bytes + kv_sink_bytes) +
            if (has_mtp) (hc_row_bytes + idx_raw_bytes + kv_sink_bytes) else 0;
    }

    const GdnLayerOffs = struct { conv: u64, ssm: u64 };
    const QsaLayerOffs = struct { idx: u64, sink: u64, kv_off: u64, kv_host: bool, hot_meta: u64 };

    const gdn_layer_offs: [n_gdn]GdnLayerOffs = blk: {
        @setEvalBranchQuota(1_000_000);
        var out: [n_gdn]GdnLayerOffs = undefined;
        var k: usize = 0;
        for (0..main_model.n_layer) |l| {
            if (l % main_model.full_attention_interval != main_model.full_attention_interval - 1) {
                out[k] = .{
                    .conv = main_layout.findStateLoc(@intCast(l), "ssm_conv").offset,
                    .ssm = main_layout.findStateLoc(@intCast(l), "ssm_state").offset,
                };
                k += 1;
            }
        }
        break :blk out;
    };

    const qsa_layer_offs: [n_qsa_backbone]QsaLayerOffs = blk: {
        @setEvalBranchQuota(1_000_000);
        var out: [n_qsa_backbone]QsaLayerOffs = undefined;
        var k: usize = 0;
        for (0..main_model.n_layer) |l| {
            if (l % main_model.full_attention_interval == main_model.full_attention_interval - 1) {
                const kv_loc = main_layout.findStateLoc(@intCast(l), "kv");
                out[k] = .{
                    .idx = main_layout.findStateLoc(@intCast(l), "idx_k").offset,
                    .sink = if (kv_q4) main_layout.findStateLoc(@intCast(l), "kv_sink").offset else 0,
                    .kv_off = kv_loc.offset,
                    .kv_host = kv_loc.is_host,
                    .hot_meta = if (main_model.limits.kv_hot_blocks > 0) main_layout.findStateLoc(@intCast(l), "kv_hot_meta").offset else 0,
                };
                k += 1;
            }
        }
        break :blk out;
    };

    fn clearKvHotMeta(self: *Qwen4Session) Error!void {
        if (comptime main_model.limits.kv_hot_blocks == 0) return;
        const meta_bytes: usize = @as(usize, main_model.limits.kv_hot_blocks / 4) * 14 * @sizeOf(u32);
        for (qsa_layer_offs) |q| {
            try cuda.memory.memsetD8(self.main_gpu.state + q.hot_meta, 0, meta_bytes);
        }
        if (self.mtp_gpu) |*mtp| {
            const loc = comptime mtp_layout.findStateLoc(mtp_model.mtp_layer, "kv_hot_meta");
            try cuda.memory.memsetD8(mtp.state + loc.offset, 0, meta_bytes);
        }
    }

    fn captureRecurrent(self: *Qwen4Session, total_len: usize) Error![]u8 {
        try self.main_gpu.wait();
        if (self.mtp_gpu) |*mtp| try mtp.wait();

        const has_mtp = self.mtp_gpu != null;
        const buf = try self.gpa.alloc(u8, recurrentBytes(has_mtp));
        errdefer self.gpa.free(buf);

        const active_slot: usize = (total_len - 1) % max_rows;
        var off: usize = 0;

        for (gdn_layer_offs) |g| {
            try cuda.memory.copyDtoH(buf[off..][0..gdn_conv_bytes], self.main_gpu.state + g.conv);
            off += gdn_conv_bytes;

            try cuda.memory.copyDtoH(
                buf[off..][0..gdn_slot_bytes],
                self.main_gpu.state + g.ssm + @as(u64, active_slot) * gdn_slot_bytes,
            );
            off += gdn_slot_bytes;
        }
        {
            const ple_loc = comptime main_layout.findStateLoc(main_model.ple_layer, "ple_conv");
            try cuda.memory.copyDtoH(buf[off..][0..ple_conv_bytes], self.main_gpu.state + ple_loc.offset);
            off += ple_conv_bytes;
        }
        for (qsa_layer_offs) |q| {
            try cuda.memory.copyDtoH(buf[off..][0..idx_raw_bytes], self.main_gpu.state + q.idx);
            off += idx_raw_bytes;
            if (comptime kv_q4) {
                try cuda.memory.copyDtoH(buf[off..][0..kv_sink_bytes], self.main_gpu.state + q.sink);
                off += kv_sink_bytes;
            }
        }
        if (self.mtp_gpu) |*mtp| {
            try cuda.memory.copyDtoH(buf[off..][0..hc_row_bytes], self.prev_h_dev);
            off += hc_row_bytes;
            const mtp_idx_loc = comptime mtp_layout.findStateLoc(mtp_model.mtp_layer, "idx_k");
            try cuda.memory.copyDtoH(buf[off..][0..idx_raw_bytes], mtp.state + mtp_idx_loc.offset);
            off += idx_raw_bytes;
            if (comptime kv_q4) {
                const sink_loc = comptime mtp_layout.findStateLoc(mtp_model.mtp_layer, "kv_sink");
                try cuda.memory.copyDtoH(buf[off..][0..kv_sink_bytes], mtp.state + sink_loc.offset);
                off += kv_sink_bytes;
            }
        }
        std.debug.assert(off == buf.len);
        return buf;
    }

    fn restoreRecurrent(self: *Qwen4Session, buf: []const u8, total_len: usize) Error!void {
        try self.main_gpu.wait();
        if (self.mtp_gpu) |*mtp| try mtp.wait();

        const active_slot: usize = (total_len - 1) % max_rows;
        var off: usize = 0;

        for (gdn_layer_offs) |g| {
            try cuda.memory.copyHtoD(self.main_gpu.state + g.conv, buf[off..][0..gdn_conv_bytes]);
            off += gdn_conv_bytes;

            try cuda.memory.copyHtoD(
                self.main_gpu.state + g.ssm + @as(u64, active_slot) * gdn_slot_bytes,
                buf[off..][0..gdn_slot_bytes],
            );
            off += gdn_slot_bytes;
        }
        {
            const ple_loc = comptime main_layout.findStateLoc(main_model.ple_layer, "ple_conv");
            try cuda.memory.copyHtoD(self.main_gpu.state + ple_loc.offset, buf[off..][0..ple_conv_bytes]);
            off += ple_conv_bytes;
        }
        for (qsa_layer_offs) |q| {
            try cuda.memory.copyHtoD(self.main_gpu.state + q.idx, buf[off..][0..idx_raw_bytes]);
            off += idx_raw_bytes;
            if (comptime kv_q4) {
                try cuda.memory.copyHtoD(self.main_gpu.state + q.sink, buf[off..][0..kv_sink_bytes]);
                off += kv_sink_bytes;
            }
        }
        if (self.mtp_gpu) |*mtp| {
            try cuda.memory.copyHtoD(self.prev_h_dev, buf[off..][0..hc_row_bytes]);
            off += hc_row_bytes;
            const mtp_idx_loc = comptime mtp_layout.findStateLoc(mtp_model.mtp_layer, "idx_k");
            try cuda.memory.copyHtoD(mtp.state + mtp_idx_loc.offset, buf[off..][0..idx_raw_bytes]);
            off += idx_raw_bytes;
            if (comptime kv_q4) {
                const sink_loc = comptime mtp_layout.findStateLoc(mtp_model.mtp_layer, "kv_sink");
                try cuda.memory.copyHtoD(mtp.state + sink_loc.offset, buf[off..][0..kv_sink_bytes]);
                off += kv_sink_bytes;
            }
        }
        std.debug.assert(off == buf.len);
    }

    fn captureLayerDeltaOne(
        gpa: Allocator,
        kv_base: cuda.DevicePtr,
        idx_base: cuda.DevicePtr,
        kv_start: usize,
        total_len: usize,
    ) Error!prefix_cache.LayerDelta {
        const kv_n = total_len - kv_start;
        const kv_bytes = kv_n * kv_pos_bytes;
        const kv_buf: []u8 = if (kv_bytes > 0) try gpa.alloc(u8, kv_bytes) else &.{};
        errdefer if (kv_buf.len > 0) gpa.free(kv_buf);
        if (kv_bytes > 0) {
            try cuda.memory.copyDtoH(kv_buf, kv_base + @as(u64, kv_start) * kv_pos_bytes);
        }

        const p_start: u32 = @intCast(kv_start / main_model.dims.compress_ratio);
        const p_end: u32 = @intCast(total_len / main_model.dims.compress_ratio);
        const p_cnt: usize = p_end - p_start;
        const q_bytes = p_cnt * idx_pool_q_bytes;
        const q_buf: []u8 = if (q_bytes > 0) try gpa.alloc(u8, q_bytes) else &.{};
        errdefer if (q_buf.len > 0) gpa.free(q_buf);
        if (q_bytes > 0) {
            try cuda.memory.copyDtoH(q_buf, idx_base + @as(u64, idx_raw_bytes) + @as(u64, p_start) * idx_pool_q_bytes);
        }

        const s_bytes = if (idx_i8) p_cnt * @sizeOf(f32) else 0;
        const s_buf: []u8 = if (s_bytes > 0) try gpa.alloc(u8, s_bytes) else &.{};
        errdefer if (s_buf.len > 0) gpa.free(s_buf);
        if (s_bytes > 0) {
            try cuda.memory.copyDtoH(s_buf, idx_base + idx_pool_s_offset + @as(u64, p_start) * @sizeOf(f32));
        }

        return .{
            .kv = kv_buf,
            .idx_q = q_buf,
            .idx_s = s_buf,
            .pool_start = p_start,
            .pool_end = p_end,
        };
    }

    fn restoreLayerDeltaOne(
        kv_base: cuda.DevicePtr,
        idx_base: cuda.DevicePtr,
        kv_start: usize,
        delta: *const prefix_cache.LayerDelta,
    ) Error!void {
        if (delta.kv.len > 0) {
            try cuda.memory.copyHtoD(kv_base + @as(u64, kv_start) * kv_pos_bytes, delta.kv);
        }
        if (delta.idx_q.len > 0) {
            try cuda.memory.copyHtoD(idx_base + @as(u64, idx_raw_bytes) + @as(u64, delta.pool_start) * idx_pool_q_bytes, delta.idx_q);
        }
        if (delta.idx_s.len > 0) {
            try cuda.memory.copyHtoD(idx_base + idx_pool_s_offset + @as(u64, delta.pool_start) * @sizeOf(f32), delta.idx_s);
        }
    }

    fn saveCheckpoint(self: *Qwen4Session, tokens: []const u32) Error!void {
        if (tokens.len == 0 or self.prefix_cache.max_bytes == 0) return;

        const anc = self.prefix_cache.nearestAncestor(tokens);
        const kv_start: usize = if (anc) |a| a.len else 0;
        const anc_id: ?usize = if (anc) |a| a.node_id else null;

        const rec = try self.captureRecurrent(tokens.len);
        errdefer self.gpa.free(rec);

        const n_layers = n_qsa_backbone + @as(usize, if (self.mtp_gpu != null) 1 else 0);
        const layers = try self.gpa.alloc(prefix_cache.LayerDelta, n_layers);
        @memset(layers, .{});
        errdefer {
            for (layers) |*l| {
                if (l.kv.len > 0) self.gpa.free(l.kv);
                if (l.idx_q.len > 0) self.gpa.free(l.idx_q);
                if (l.idx_s.len > 0) self.gpa.free(l.idx_s);
            }
            self.gpa.free(layers);
        }

        for (qsa_layer_offs, 0..) |q, qi| {
            const kv_base = (if (q.kv_host) self.main_gpu.host_state_dev else self.main_gpu.state) + q.kv_off;
            const idx_base = self.main_gpu.state + q.idx;
            layers[qi] = try captureLayerDeltaOne(self.gpa, kv_base, idx_base, kv_start, tokens.len);
        }
        if (self.mtp_gpu) |*mtp| {
            const kv_loc = comptime mtp_layout.findStateLoc(mtp_model.mtp_layer, "kv");
            const kv_base = (if (comptime kv_loc.is_host) mtp.host_state_dev else mtp.state) + kv_loc.offset;
            const idx_loc = comptime mtp_layout.findStateLoc(mtp_model.mtp_layer, "idx_k");
            const idx_base = mtp.state + idx_loc.offset;
            layers[n_qsa_backbone] = try captureLayerDeltaOne(self.gpa, kv_base, idx_base, kv_start, tokens.len);
        }

        _ = try self.prefix_cache.insertCheckpoint(tokens, .{
            .total_len = tokens.len,
            .kv_start = kv_start,
            .ancestor_ckpt = anc_id,
            .recurrent = rec,
            .layers = layers,
        });
    }

    fn restoreKvChain(self: *Qwen4Session, node_id: usize) Error!void {
        const chain = try self.prefix_cache.collectDeltaChain(self.gpa, node_id);
        defer self.gpa.free(chain);

        for (chain) |ckpt| {
            for (qsa_layer_offs, 0..) |q, qi| {
                const kv_base = (if (q.kv_host) self.main_gpu.host_state_dev else self.main_gpu.state) + q.kv_off;
                const idx_base = self.main_gpu.state + q.idx;
                try restoreLayerDeltaOne(kv_base, idx_base, ckpt.kv_start, &ckpt.layers[qi]);
            }
            if (self.mtp_gpu) |*mtp| {
                if (ckpt.layers.len > n_qsa_backbone) {
                    const kv_loc = comptime mtp_layout.findStateLoc(mtp_model.mtp_layer, "kv");
                    const kv_base = (if (comptime kv_loc.is_host) mtp.host_state_dev else mtp.state) + kv_loc.offset;
                    const idx_loc = comptime mtp_layout.findStateLoc(mtp_model.mtp_layer, "idx_k");
                    const idx_base = mtp.state + idx_loc.offset;
                    try restoreLayerDeltaOne(kv_base, idx_base, ckpt.kv_start, &ckpt.layers[n_qsa_backbone]);
                }
            }
        }
    }

    fn prefill(
        self: *Qwen4Session,
        prompt: []const u32,
        samp: *sampler.Sampler,
        sampling: sampler.Params,
        out_cached: *usize,
    ) Error!u32 {
        const max_reuse = prompt.len - 1;
        const live_lcp = longestCommonPrefix(self.live_tokens.items, prompt, max_reuse);
        var start_pos: usize = 0;

        // Tier 1: Ultra-fast 0 ms in-place continuation (prompt extends live GPU state).
        if (self.live_tokens.items.len > 0 and live_lcp == self.live_tokens.items.len) {
            start_pos = live_lcp;
            if (self.prefill_gpu) |*pf| try pf.setPosition(@intCast(start_pos));
        } else if (self.prefix_cache.longestCheckpoint(prompt, max_reuse)) |hit| {
            // Tier 2: Radix checkpoint hit (restore GDN/conv ~2.6 ms; skip KV copy if on live lineage!).
            const ckpt = self.prefix_cache.getCheckpoint(hit.node_id).?;
            try self.restoreRecurrent(ckpt.recurrent, hit.len);
            if (hit.len > live_lcp) {
                try self.restoreKvChain(hit.node_id);
            }
            try self.clearKvHotMeta();
            start_pos = hit.len;
            try self.main_gpu.setPosition(@intCast(start_pos));
            if (self.prefill_gpu) |*pf| try pf.setPosition(@intCast(start_pos));
            if (self.mtp_gpu) |*mtp| try mtp.setPosition(@intCast(start_pos));
        } else {
            // Tier 3: Cold prefill from token 0.
            try self.main_gpu.reset();
            if (self.prefill_gpu) |*pf| try pf.reset();
            if (self.mtp_gpu) |*mtp| {
                try mtp.reset();
                try cuda.memory.memsetD8(self.prev_h_dev, 0, hc_row_bytes);
            }
        }

        out_cached.* = start_pos;
        const greedy = sampling.isGreedy();
        var pos: usize = start_pos;

        // Run large batched chunks on the shared-state `prefill_gpu` engine
        // (leaving at least 1 final token for `main_gpu` to produce `logits`/`top1`).
        if (self.prefill_gpu) |*pf| {
            inline for (prefill_graph_sizes) |sz| {
                while (prompt.len - pos > sz) {
                    try self.runPrefillChunk(pf, prompt, pos, sz);
                    pos += sz;
                }
            }
            if (pos > start_pos) try self.main_gpu.setPosition(@intCast(pos));
        }

        var last_tok: u32 = 0;
        while (pos < prompt.len) {
            const chunk: u32 = @intCast(@min(@as(usize, max_rows), prompt.len - pos));
            const is_last = (pos + chunk == prompt.len);
            try self.main_gpu.setRows(chunk);
            try self.main_gpu.writeRows("tokens", std.mem.sliceAsBytes(prompt[pos..][0..chunk]));
            for (0..chunk) |r| {
                const vals = try self.ple.gather(self.io, prompt, pos + r);
                @memcpy(self.ple_batch[r * ple_dim ..][0..ple_dim], vals);
            }
            try self.main_gpu.writeRows("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. chunk * ple_dim]));
            try self.main_gpu.enqueue(.phases_graph);

            if (is_last and !greedy) {
                const rows_logits = self.logits_batch[0 .. chunk * vocab_size];
                try self.main_gpu.readRows("logits", rows_logits);
                const last_slice = rows_logits[(chunk - 1) * vocab_size ..][0..vocab_size];
                last_tok = samp.sampleAt(last_slice, sampling, prompt.len - 1);
            } else {
                var top1_buf: [2 * max_rows]u32 = undefined;
                try self.main_gpu.readInts("top1", top1_buf[0 .. 2 * chunk]);
                last_tok = top1_buf[2 * (chunk - 1)];
            }

            if (self.mtp_gpu) |*mtp| {
                try mtp.setRows(chunk);
                try mtp.writeRows("tokens", std.mem.sliceAsBytes(prompt[pos..][0..chunk]));
                try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), self.prev_h_dev, hc_row_bytes, mtp.stream);
                if (chunk > 1) {
                    try cuda.memory.copyDtoDAsync(
                        mtp.registerPtr("mtp_h", 1),
                        self.main_gpu.registerPtr("res_hc", 0),
                        (chunk - 1) * hc_row_bytes,
                        mtp.stream,
                    );
                }
                try mtp.runGraph(self.catchup_graphs[chunk - 1].?);
                try cuda.memory.copyDtoDAsync(self.prev_h_dev, self.main_gpu.registerPtr("res_hc", chunk - 1), hc_row_bytes, mtp.stream);
                try mtp.wait();
            }
            pos += chunk;
        }
        self.live_tokens.clearRetainingCapacity();
        try self.live_tokens.appendSlice(self.gpa, prompt);
        if (self.prefix_cache.max_bytes > 0 and prompt.len >= 32 and prompt.len - start_pos >= 8) {
            self.saveCheckpoint(prompt) catch {};
        }
        return last_tok;
    }

    fn decodeSingleRow(
        self: *Qwen4Session,
        prefill_len: usize,
        cur_tok: *u32,
        max_gen: usize,
        samp: *sampler.Sampler,
        sampling: sampler.Params,
        in_thinking: *bool,
        stream_dec: *tokenizer.StreamDecoder,
        delta_buf: *std.ArrayListUnmanaged(u8),
        stop_matcher: *StopMatcher,
        sink: ?DeltaSink,
        stats: *GenerateStats,
    ) Error!void {
        try self.main_gpu.setRows(1);
        const greedy = sampling.isGreedy();
        var step_idx: usize = 0;
        while (stats.completion_tokens < max_gen) : (step_idx += 1) {
            const pos = prefill_len + step_idx;
            if (pos + 1 >= main_model.limits.max_ctx) {
                stats.finish_reason = .length;
                break;
            }
            self.history[pos] = cur_tok.*;
            const ple_vals = try self.ple.gather(self.io, self.history[0 .. pos + 1], pos);
            try self.main_gpu.writeRegister("tokens", std.mem.asBytes(cur_tok));
            try self.main_gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(ple_vals));
            try self.main_gpu.enqueue(.phases_graph);

            const next_tok = if (greedy) blk: {
                var out_top1: [2]u32 = undefined;
                try self.main_gpu.readInts("top1", &out_top1);
                break :blk out_top1[0];
            } else blk: {
                const row_logits = self.logits_batch[0..vocab_size];
                try self.main_gpu.readRegister("logits", row_logits);
                break :blk samp.sampleAt(row_logits, sampling, pos);
            };
            cur_tok.* = next_tok;

            if (try self.handleEmittedToken(next_tok, in_thinking, stream_dec, delta_buf, stop_matcher, sink)) {
                stats.finish_reason = .stop;
                break;
            }
            stats.completion_tokens += 1;
            if (stats.completion_tokens >= max_gen) {
                stats.finish_reason = .length;
                break;
            }
        }
    }

    /// Processes one emitted token ID: handles stop tokens, `<think>`/`</think>`
    /// transitions, UTF-8 safe delta delivery, and stop-sequence matching.
    /// Returns `true` on stop token or matched stop sequence.
    fn handleEmittedToken(
        self: *const Qwen4Session,
        id: u32,
        in_thinking: *bool,
        stream_dec: *tokenizer.StreamDecoder,
        delta_buf: *std.ArrayListUnmanaged(u8),
        stop_matcher: *StopMatcher,
        sink: ?DeltaSink,
    ) Error!bool {
        if (self.tok.isStopToken(id)) return true;
        if (self.tok.think_start_id) |ts| {
            if (id == ts) {
                if (try flushDecoder(stream_dec, in_thinking.*, self.gpa, delta_buf, stop_matcher, sink)) return true;
                in_thinking.* = true;
                return false;
            }
        }
        if (self.tok.think_end_id) |te| {
            if (id == te) {
                if (try flushDecoder(stream_dec, in_thinking.*, self.gpa, delta_buf, stop_matcher, sink)) return true;
                in_thinking.* = false;
                return false;
            }
        }
        delta_buf.clearRetainingCapacity();
        try stream_dec.push(self.tok.tokenBytes(id), self.gpa, delta_buf);
        const kind: DeltaKind = if (in_thinking.*) .reasoning else .content;
        return try stop_matcher.push(self.gpa, kind, delta_buf.items, sink);
    }
};

fn flushDecoder(
    stream_dec: *tokenizer.StreamDecoder,
    in_thinking: bool,
    gpa: Allocator,
    delta_buf: *std.ArrayListUnmanaged(u8),
    stop_matcher: *StopMatcher,
    sink: ?DeltaSink,
) Error!bool {
    delta_buf.clearRetainingCapacity();
    try stream_dec.flush(gpa, delta_buf);
    const kind: DeltaKind = if (in_thinking) .reasoning else .content;
    return try stop_matcher.push(gpa, kind, delta_buf.items, sink);
}

fn flushAll(
    stream_dec: *tokenizer.StreamDecoder,
    in_thinking: bool,
    gpa: Allocator,
    delta_buf: *std.ArrayListUnmanaged(u8),
    stop_matcher: *StopMatcher,
    sink: ?DeltaSink,
) Error!void {
    _ = try flushDecoder(stream_dec, in_thinking, gpa, delta_buf, stop_matcher, sink);
    try stop_matcher.flush(sink);
}

fn finalizeDecodeStats(stats: *GenerateStats, io: std.Io, t_dec_start: std.Io.Timestamp) void {
    const dec_ns: u64 = @intCast(t_dec_start.untilNow(io, .awake).toNanoseconds());
    stats.decode_ms = @as(f64, @floatFromInt(dec_ns)) / 1e6;
    if (dec_ns > 0 and stats.completion_tokens > 0) {
        stats.tok_per_sec = @as(f64, @floatFromInt(stats.completion_tokens)) / (@as(f64, @floatFromInt(dec_ns)) / 1e9);
    }
}

/// Searches `history[0..pos_base]` backwards for a matching `n`-gram ending at
/// `history[pos_base]` and copies up to `max_k` following tokens into `out`.
pub fn lookupNgramDraft(history: []const u32, pos_base: usize, n: u32, max_k: u32, out: []u32) u32 {
    if (n == 0 or pos_base < n) return 0;
    const pat_start = pos_base + 1 - n;
    const pat = history[pat_start .. pos_base + 1];
    var end_idx: usize = pos_base;
    while (end_idx > n) {
        end_idx -= 1;
        if (std.mem.eql(u32, history[end_idx + 1 - n .. end_idx + 1], pat)) {
            const avail: usize = @min(@as(usize, max_k), pos_base - (end_idx + 1));
            if (avail > 0) {
                @memcpy(out[0..avail], history[end_idx + 1 .. end_idx + 1 + avail]);
                return @intCast(avail);
            }
        }
    }
    return 0;
}

/// O(1) 2-way direct-mapped 4-gram hash index for prompt-lookup speculative drafting
/// (`2 MiB` host RAM, 0 MiB VRAM). Replaces the O(N) linear scan in `lookupNgramDraft`
/// (`~1 ms/step` at 430k ctx) with a constant `~20 ns` lookup up to `1M` context,
/// preferring a 5-gram match when both ways match the trailing 4-gram.
pub const NgramIndex = struct {
    const num_buckets: usize = 1 << 18; // 262,144 buckets x 2 ways x 4 B = 2 MiB
    const bucket_mask: usize = num_buckets - 1;

    slots: [][2]u32,
    indexed_req_id: u64 = 0,
    indexed_upto: usize = 0,

    /// Allocates the 2 MiB host hash table.
    pub fn init(gpa: Allocator) Allocator.Error!NgramIndex {
        const slots = try gpa.alloc([2]u32, num_buckets);
        @memset(slots, .{ 0, 0 });
        return .{ .slots = slots };
    }

    /// Releases the hash table.
    pub fn deinit(self: *NgramIndex, gpa: Allocator) void {
        gpa.free(self.slots);
        self.* = undefined;
    }

    inline fn hash4(a: u32, b: u32, c: u32, d: u32) usize {
        var h: u64 = (@as(u64, a) << 32) | @as(u64, b);
        h ^= (@as(u64, c) << 32) | @as(u64, d);
        h *%= 0x9e37_79b9_7f4a_7c15;
        h ^= h >> 30;
        h *%= 0xbf58_476d_1ce4_e5b9;
        h ^= h >> 27;
        return @as(usize, @truncate(h)) & bucket_mask;
    }

    /// Incrementally indexes `history[0 .. pos_base]` for `req_id` (excluding
    /// `pos_base` itself so the current tail cannot self-match) and performs an
    /// O(1) lookup for the trailing 4-gram ending at `pos_base`.
    pub fn lookupAndSync(
        self: *NgramIndex,
        req_id: u64,
        history: []const u32,
        pos_base: usize,
        max_k: u32,
        out: []u32,
    ) u32 {
        if (pos_base < 4 or max_k == 0) return 0;
        if (self.indexed_req_id != req_id or pos_base < self.indexed_upto) {
            @memset(self.slots, .{ 0, 0 });
            self.indexed_req_id = req_id;
            self.indexed_upto = 3;
        }
        var idx = self.indexed_upto;
        while (idx < pos_base) : (idx += 1) {
            const b = hash4(history[idx - 3], history[idx - 2], history[idx - 1], history[idx]);
            const tag: u32 = @intCast(idx + 1);
            if (self.slots[b][0] != tag) {
                self.slots[b][1] = self.slots[b][0];
                self.slots[b][0] = tag;
            }
        }
        self.indexed_upto = pos_base;

        const p0 = history[pos_base - 3];
        const p1 = history[pos_base - 2];
        const p2 = history[pos_base - 1];
        const p3 = history[pos_base];
        const b = hash4(p0, p1, p2, p3);
        const ways = self.slots[b];

        var best_cand: ?usize = null;
        var best_is_5gram = false;
        inline for (0..2) |w| {
            const raw = ways[w];
            if (raw != 0) {
                const cand: usize = @as(usize, raw) - 1;
                if (cand >= 3 and cand < pos_base and
                    history[cand - 3] == p0 and
                    history[cand - 2] == p1 and
                    history[cand - 1] == p2 and
                    history[cand] == p3)
                {
                    const is_5 = (cand >= 4 and pos_base >= 4 and history[cand - 4] == history[pos_base - 4]);
                    if (best_cand == null or (is_5 and !best_is_5gram)) {
                        best_cand = cand;
                        best_is_5gram = is_5;
                    }
                }
            }
        }
        if (best_cand) |cand| {
            const avail: usize = @min(@as(usize, max_k), pos_base - (cand + 1));
            if (avail > 0) {
                @memcpy(out[0..avail], history[cand + 1 .. cand + 1 + avail]);
                return @intCast(avail);
            }
        }
        return 0;
    }
};

fn loadArena(
    gpa: Allocator,
    io: std.Io,
    model_path: []const u8,
    header: *const weights.gguf.Header,
    comptime Layout: type,
) Error![]align(runtime.layout.buffer_align) u8 {
    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), Layout.weights_bytes);
    errdefer gpa.free(arena);
    @memset(arena, 0);

    const file = try std.Io.Dir.cwd().openFile(io, model_path, .{});
    defer file.close(io);
    const scratch = try gpa.alloc(u8, 4 << 20);
    defer gpa.free(scratch);

    if (Layout == mtp_layout and mtp_model.head_q4k) {
        const src_output = comptime blk: {
            @setEvalBranchQuota(100_000);
            break :blk main_model.profile.find("output.weight").?;
        };
        for (Layout.placements) |placed| {
            if (std.mem.eql(u8, placed.tensor.name, "output.weight")) {
                const dest = arena[placed.arena_offset..][0..placed.device_bytes];
                try weights.arena.requantQ6ToSoaQ4(
                    io,
                    file,
                    header.data_offset + src_output.offset,
                    dest,
                    @intCast(src_output.shape[0]),
                    mtp_model.draft_vocab,
                    scratch,
                );
            } else {
                try weights.arena.read(io, file, header.data_offset, (&placed)[0..1], arena, scratch);
            }
        }
    } else {
        try weights.arena.read(io, file, header.data_offset, Layout.placements, arena, scratch);
    }
    return arena;
}

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

test "lookupNgramDraft finds most recent matching span" {
    const history = [_]u32{ 10, 20, 30, 40, 50, 60, 10, 20, 30, 70, 80, 10, 20, 30 };
    var out: [2]u32 = @splat(0);
    const found = lookupNgramDraft(&history, history.len - 1, 3, 2, &out);
    try std.testing.expectEqual(@as(u32, 2), found);
    try std.testing.expectEqualSlices(u32, &.{ 70, 80 }, out[0..2]);
}

test "NgramIndex O(1) lookup matches recent 4-gram and prefers 5-gram" {
    const gpa = std.testing.allocator;
    var idx = try NgramIndex.init(gpa);
    defer idx.deinit(gpa);

    const history = [_]u32{ 99, 10, 20, 30, 40, 777, 888, 55, 10, 20, 30, 40, 111, 222, 99, 10, 20, 30, 40 };
    var out: [4]u32 = undefined;
    const found = idx.lookupAndSync(1, &history, history.len - 1, 2, &out);
    try std.testing.expectEqual(@as(u32, 2), found);
    try std.testing.expectEqualSlices(u32, &.{ 777, 888 }, out[0..found]);
}

test "StopMatcher streams immediately, buffers partial prefix, and cuts cleanly on cross-chunk match" {
    const gpa = std.testing.allocator;
    const SinkCtx = struct {
        content: std.ArrayListUnmanaged(u8) = .empty,
        reasoning: std.ArrayListUnmanaged(u8) = .empty,
        fn emit(ctx: *anyopaque, kind: DeltaKind, text: []const u8) Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            switch (kind) {
                .content => try self.content.appendSlice(gpa, text),
                .reasoning => try self.reasoning.appendSlice(gpa, text),
            }
        }
    };

    var out: SinkCtx = .{};
    defer out.content.deinit(gpa);
    defer out.reasoning.deinit(gpa);
    const sink: DeltaSink = .{ .ctx = &out, .emitFn = SinkCtx.emit };

    const stops = [_][]const u8{ "\nUser:", "END" };
    var matcher = StopMatcher.init(&stops);
    defer matcher.deinit(gpa);

    // Reasoning channel is never intercepted by content stop sequences.
    try std.testing.expect(!try matcher.push(gpa, .reasoning, "thinking END here", sink));
    try std.testing.expectEqualStrings("thinking END here", out.reasoning.items);

    // Normal text emits immediately with zero lag.
    try std.testing.expect(!try matcher.push(gpa, .content, "Bonjour ", sink));
    try std.testing.expectEqualStrings("Bonjour ", out.content.items);

    // Partial prefix "\nUs" is held without leaking, then released when it diverges ("\nUsine").
    try std.testing.expect(!try matcher.push(gpa, .content, "monde\nUs", sink));
    try std.testing.expectEqualStrings("Bonjour monde", out.content.items);
    try std.testing.expect(!try matcher.push(gpa, .content, "ine ok\nU", sink));
    try std.testing.expectEqualStrings("Bonjour monde\nUsine ok", out.content.items);

    // Cross-chunk match "\nU" + "ser: ignored" suppresses the stop sequence and tail.
    try std.testing.expect(try matcher.push(gpa, .content, "ser: ignored", sink));
    try matcher.flush(sink);
    try std.testing.expectEqualStrings("Bonjour monde\nUsine ok", out.content.items);
}

test "StopMatcher flushes trailing partial prefix on EOS without match" {
    const gpa = std.testing.allocator;
    const SinkCtx = struct {
        buf: std.ArrayListUnmanaged(u8) = .empty,
        fn emit(ctx: *anyopaque, _: DeltaKind, text: []const u8) Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try self.buf.appendSlice(gpa, text);
        }
    };
    var out: SinkCtx = .{};
    defer out.buf.deinit(gpa);
    const sink: DeltaSink = .{ .ctx = &out, .emitFn = SinkCtx.emit };

    const stops = [_][]const u8{"STOP"};
    var matcher = StopMatcher.init(&stops);
    defer matcher.deinit(gpa);

    try std.testing.expect(!try matcher.push(gpa, .content, "almost ST", sink));
    try std.testing.expectEqualStrings("almost ", out.buf.items);
    try matcher.flush(sink);
    try std.testing.expectEqualStrings("almost ST", out.buf.items);
}
