//! Pure-Zig CUDA inference engine for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! 100% VRAM-resident dense 52-layer Transformer (`~14.60 GiB` Q4_K weights)
//! supporting:
//! - Single-token decode (`forwardDecode`, `W = 1`)
//! - Multi-token block verification (`forwardBlock`, `W = 1..16` with 5 DFlash-2
//!   hidden-state taps at layers `[1, 13, 25, 37, 49]`)
//! - Chunked batched prefill (`prefill`, skipping intermediate LM-head projections)
//! - Hybrid KV cache: 39 local SWA-2048 F16 ring layers (`~80 MiB` fixed) +
//!   13 global NoPE layers in either F16 (`<= 64k`) or `SealKV-Q4_1`
//!   (`RHT128 + Q4_1 + FP32 Sink16`, `~1.02 GiB` @ 256k, `~4.06 GiB` @ 1M).

const std = @import("std");
const log = std.log.scoped(.glimmer);
const cuda = @import("cuda");
const weights = @import("weights");
const cfg_mod = @import("config.zig");
const kv_pool_mod = @import("kv_pool.zig");
const graph_mod = @import("graph.zig");
const forward_ops = @import("forward_ops.zig");
const Kernels = @import("runtime_kernels.zig").Kernels;
const loader_mod = @import("loader.zig");
const scratch_mod = @import("scratch.zig");
const kernels_image: [:0]const u8 = @embedFile("glimmer_kernel_image");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const GlimmerConfig = cfg_mod.GlimmerConfig;
const EngineConfig = cfg_mod.EngineConfig;
const KvMode = cfg_mod.KvMode;
const VramBreakdown = cfg_mod.VramBreakdown;
const GlimmerWeights = loader_mod.GlimmerWeights;
const WeightTensor = loader_mod.WeightTensor;
const ScratchArena = scratch_mod.ScratchArena;

const max_attn_splits: u32 = scratch_mod.max_attn_splits;

/// Errors returned by `GlimmerEngine`.
pub const Error = error{
    EmptyInput,
    BatchTooLarge,
    ContextFull,
    InvalidRowIndex,
    InvalidRollback,
    BufferTooSmall,
    SnapshotMismatch,
    VramLimitExceeded,
    Cancelled,
    OutOfMemory,
} || loader_mod.Error || cuda.Error;

/// Host-RAM snapshot of a live Muse-Glimmer KV session (39 local SWA-2048 ring layers +
/// 13 global NoPE Full KV layers + optional SealKV Sink16), enabling fast (~80 ms @ 256k)
/// multi-session / agent-fork switching over PCIe with zero GPU memory cost at rest.
pub const KvSnapshot = kv_pool_mod.KvSnapshot;

/// Optional visual/external embedding override for `<|patch|>` tokens during prefill (`#154`).
pub const ExtEmbeds = struct {
    /// Placeholder token ID replaced with the next row from `embeds` (`200_092` = `<|patch|>`).
    image_token_id: u32,
    /// Flattened `[n_img_tokens * hidden_size]` FP32 normalized visual embeddings.
    embeds: []const f32,
    /// Running token cursor incremented for each matched `image_token_id` across prefill chunks.
    cursor: *usize,
};

/// Result of a single-token `forwardDecode` call (`W = 1`).
pub const DecodeResult = struct {
    next_token: u32,
    max_logit: f32,
    logits_dev_ptr: DevicePtr,
};

/// Result of a multi-token `forwardBlock` call (`1 <= W <= max_batch_rows`).
pub const BlockResult = struct {
    n_tokens: u32,
    /// Borrowed slices valid until the next forward call on this engine.
    next_tokens: []const u32,
    max_logits: []const f32,
    /// Contiguous `[n_tokens, vocab_size]` FP32 softcapped logits on device.
    logits_dev_ptr: DevicePtr,
};

/// Result of a batched `prefill` call.
pub const PrefillResult = struct {
    tokens_processed: u32,
    next_token: u32,
    max_logit: f32,
    /// Pointer to the final token's `[vocab_size]` FP32 softcapped logits on device.
    last_logits_dev_ptr: DevicePtr,
};

/// Core pure-Zig CUDA inference engine for Muse-Glimmer-1.5-30B.
pub const GlimmerEngine = struct {
    gpa: Allocator,
    cfg: GlimmerConfig,
    max_ctx: u32,
    /// Current allocated capacity of the 13 global NoPE Full KV caches (`initial_kv_cap <= kv_cap <= max_ctx`).
    kv_cap: u32,
    /// Baseline Full-KV capacity reclaimed on session reset (`reclaimKvToInitial`).
    initial_kv_cap: u32,
    vram_ceiling_bytes: u64,
    max_batch_rows: u32,
    swa_ring_cap: u32,
    kv_mode: KvMode,
    seq_len: u32,

    model_weights: GlimmerWeights,
    lora_arena: ?loader_mod.RuntimeLoraArena = null,
    lora_scale: f32 = 1.0,
    module: cuda.Module,
    kernels: Kernels,
    stream: cuda.Stream,

    swa_kv_ptr: DevicePtr,
    swa_kv_bytes: u64,
    swa_layer_stride: u64,

    full_kv_ptr: DevicePtr,
    full_kv_bytes: u64,
    full_layer_stride: u64,

    full_sink_ptr: DevicePtr,
    full_sink_bytes: u64,
    full_sink_stride: u64,

    scratch: ScratchArena,

    // Pre-allocated host scratch for zero-allocation steady-state decode/verify.
    host_pos: []u32,
    host_next_tokens: []u32,
    host_max_logits: []f32,
    /// Pre-allocated host embedding staging buffer (`[max_batch_rows * hidden_size]`) when `host_token_embd = true`.
    host_embed_buf: []f32,
    /// Optional experimental Layer-0 Engram injection delta (`[n_tok * hidden_size]`, `exp/engram-probes`).
    engram_delta: ?[]const f32 = null,
    /// Post-layer indices captured as DFlash-2 context taps (`[1, 13, 25, 37, 49]` default).
    dflash_tap_layers: [cfg_mod.num_dflash_taps]u32 = cfg_mod.dflash_tap_layers,
    /// Captured CUDA graph cache for `W=1` decode and `W=2..16` DFlash-2 verify (`#157`).
    graph_cache: graph_mod.GraphCache = .{},
    /// Optional cooperative cancellation flag polled every 8 decoder layers during prefill (`#204`).
    active_cancel_flag: ?*const std.atomic.Value(bool) = null,

    /// Loads Muse-Glimmer-1.5-30B weights, compiles/loads NVPTX kernels, and allocates
    /// SWA-2048 ring KV + initial dynamic Full NoPE KV + scratch buffers under `engine_cfg.vram_ceiling_bytes`.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        gguf_path: []const u8,
        engine_cfg: EngineConfig,
    ) Error!GlimmerEngine {
        var model_weights = try GlimmerWeights.loadWithOptions(
            gpa,
            io,
            gguf_path,
            engine_cfg.vram_ceiling_bytes,
            .{
                .host_token_embd = engine_cfg.host_token_embd,
                .load_progress = engine_cfg.load_progress,
            },
        );
        errdefer model_weights.deinit();

        var cfg = model_weights.cfg;
        if (engine_cfg.rope_neox_override) |v| cfg.rope_neox = v;
        if (engine_cfg.norm_weight_offset_override) |v| cfg.norm_weight_offset = v;

        var lora_arena: ?loader_mod.RuntimeLoraArena = null;
        errdefer if (lora_arena) |*la| la.deinit();
        if (engine_cfg.lora_path) |lp| {
            if (engine_cfg.lora_mode == .loadtime) {
                log.warn("LoRA (muse-glimmer): Q4_K QAT weights require --lora-mode auto or runtime (loadtime merge degrades QAT)", .{});
                return error.UnsupportedMergeFormat;
            }
            lora_arena = try loader_mod.RuntimeLoraArena.load(gpa, io, lp, &cfg, engine_cfg.vram_ceiling_bytes);
        }

        const max_ctx = @min(engine_cfg.max_ctx, cfg.max_position_embeddings);
        const max_batch_rows = @max(engine_cfg.max_batch_rows, cfg_mod.default_max_block_rows);
        const kv_mode = engine_cfg.kv_mode orelse KvMode.autoForContext(max_ctx);
        const initial_kv_cap: u32 = if (engine_cfg.initial_kv_cap == 0)
            max_ctx
        else
            @min(max_ctx, @max(engine_cfg.initial_kv_cap, max_batch_rows));
        const kv_cap = initial_kv_cap;
        const swa_ring_cap = cfg.swaRingCap(max_batch_rows);

        const swa_kv_bytes = cfg.swaKvBytes(max_batch_rows);
        const full_kv_bytes = cfg.fullKvBytes(kv_cap, kv_mode);
        const full_sink_bytes = cfg.fullSinkBytes(max_ctx, kv_mode);
        const max_lora_rank: u32 = if (lora_arena) |la| la.max_rank else 0;
        var scratch = ScratchArena.plan(&cfg, max_batch_rows, max_lora_rank);

        const extra_vram = swa_kv_bytes + full_kv_bytes + full_sink_bytes + scratch.total_bytes;
        try cuda.transfer.checkVramCeiling(engine_cfg.vram_ceiling_bytes, extra_vram);

        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(kernels_image, &jit);
        errdefer module.unload() catch |err| log.warn("glimmer module unload failed: {t}", .{err});
        const kernels = try Kernels.load(module);

        const stream = try cuda.Stream.create(.{ .non_blocking = true });
        errdefer stream.destroy() catch |err| log.warn("glimmer stream destroy failed: {t}", .{err});

        const swa_kv_ptr: DevicePtr = if (swa_kv_bytes > 0) try cuda.memory.alloc(@intCast(swa_kv_bytes)) else 0;
        errdefer if (swa_kv_ptr != 0) cuda.memory.free(swa_kv_ptr) catch |err| log.warn("swa kv free: {t}", .{err});

        const full_kv_ptr: DevicePtr = if (full_kv_bytes > 0) try cuda.memory.alloc(@intCast(full_kv_bytes)) else 0;
        errdefer if (full_kv_ptr != 0) cuda.memory.free(full_kv_ptr) catch |err| log.warn("full kv free: {t}", .{err});

        const full_sink_ptr: DevicePtr = if (full_sink_bytes > 0) try cuda.memory.alloc(@intCast(full_sink_bytes)) else 0;
        errdefer if (full_sink_ptr != 0) cuda.memory.free(full_sink_ptr) catch |err| log.warn("full sink free: {t}", .{err});

        const scratch_ptr = try cuda.memory.alloc(@intCast(scratch.total_bytes));
        errdefer cuda.memory.free(scratch_ptr) catch |err| log.warn("scratch free: {t}", .{err});
        scratch.rebase(scratch_ptr);

        // Upload RoPE inverse frequencies for local SWA layers (`theta = 500,000`).
        var inv_freq: [64]f32 = undefined;
        const log_theta: f64 = @log(@as(f64, cfg.rope_theta));
        for (0..64) |d| {
            const exp_arg: f64 = -@as(f64, @floatFromInt(2 * d)) / @as(f64, @floatFromInt(cfg.head_dim));
            inv_freq[d] = @floatCast(@exp(exp_arg * log_theta));
        }
        try cuda.memory.copyHtoD(scratch.rope_inv_freq, std.mem.sliceAsBytes(&inv_freq));

        const host_pos = try gpa.alloc(u32, max_batch_rows);
        errdefer gpa.free(host_pos);
        const host_next_tokens = try gpa.alloc(u32, max_batch_rows);
        errdefer gpa.free(host_next_tokens);
        const host_max_logits = try gpa.alloc(f32, max_batch_rows);
        errdefer gpa.free(host_max_logits);
        const host_embed_buf: []f32 = if (model_weights.isHostTokenEmbd())
            try gpa.alloc(f32, @as(usize, max_batch_rows) * cfg.hidden_size)
        else
            &.{};
        errdefer if (host_embed_buf.len > 0) gpa.free(host_embed_buf);

        const n_swa: u64 = @max(cfg.numSwaLayers(), 1);
        const n_full: u64 = @max(cfg.numFullLayers(), 1);

        const self: GlimmerEngine = .{
            .gpa = gpa,
            .cfg = cfg,
            .max_ctx = max_ctx,
            .kv_cap = kv_cap,
            .initial_kv_cap = initial_kv_cap,
            .vram_ceiling_bytes = engine_cfg.vram_ceiling_bytes,
            .max_batch_rows = max_batch_rows,
            .swa_ring_cap = swa_ring_cap,
            .kv_mode = kv_mode,
            .seq_len = 0,
            .model_weights = model_weights,
            .lora_arena = lora_arena,
            .lora_scale = engine_cfg.lora_scale,
            .module = module,
            .kernels = kernels,
            .stream = stream,
            .swa_kv_ptr = swa_kv_ptr,
            .swa_kv_bytes = swa_kv_bytes,
            .swa_layer_stride = swa_kv_bytes / n_swa,
            .full_kv_ptr = full_kv_ptr,
            .full_kv_bytes = full_kv_bytes,
            .full_layer_stride = full_kv_bytes / n_full,
            .full_sink_ptr = full_sink_ptr,
            .full_sink_bytes = full_sink_bytes,
            .full_sink_stride = full_sink_bytes / n_full,
            .scratch = scratch,
            .host_pos = host_pos,
            .host_next_tokens = host_next_tokens,
            .host_max_logits = host_max_logits,
            .host_embed_buf = host_embed_buf,
        };

        const bd = self.vramBreakdown();
        log.info("GlimmerEngine ready: max_ctx={d} (kv_cap={d}), kv_mode={t}, host_embd={any}, total={d:.2} GiB (weights={d:.2}, swa={d:.1} MiB, full={d:.2} GiB)", .{
            max_ctx,
            kv_cap,
            kv_mode,
            self.model_weights.isHostTokenEmbd(),
            bd.totalGiB(),
            @as(f64, @floatFromInt(bd.weights_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(bd.swa_kv_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(bd.full_kv_bytes + bd.full_sink_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });
        return self;
    }

    /// Releases all GPU buffers, CUDA module/stream, and host staging slices.
    pub fn deinit(self: *GlimmerEngine) void {
        self.graph_cache.clear();
        if (self.host_embed_buf.len > 0) self.gpa.free(self.host_embed_buf);
        self.gpa.free(self.host_max_logits);
        self.gpa.free(self.host_next_tokens);
        self.gpa.free(self.host_pos);
        if (self.scratch.base != 0) {
            cuda.memory.free(self.scratch.base) catch |err| log.warn("scratch free: {t}", .{err});
        }
        if (self.full_sink_ptr != 0) {
            cuda.memory.free(self.full_sink_ptr) catch |err| log.warn("full sink free: {t}", .{err});
        }
        if (self.full_kv_ptr != 0) {
            cuda.memory.free(self.full_kv_ptr) catch |err| log.warn("full kv free: {t}", .{err});
        }
        if (self.swa_kv_ptr != 0) {
            cuda.memory.free(self.swa_kv_ptr) catch |err| log.warn("swa kv free: {t}", .{err});
        }
        self.stream.destroy() catch |err| log.warn("stream destroy: {t}", .{err});
        self.module.unload() catch |err| log.warn("module unload: {t}", .{err});
        if (self.lora_arena) |*la| la.deinit();
        self.model_weights.deinit();
        self.* = undefined;
    }

    /// Updates the runtime LoRA user scale multiplier (`0.0` = bit-exact bypass, zero reload).
    pub fn setLoraScale(self: *GlimmerEngine, scale: f32) void {
        self.lora_scale = scale;
    }

    /// Resets logical sequence position to `0` without reallocating VRAM.
    pub fn reset(self: *GlimmerEngine) void {
        self.seq_len = 0;
    }

    /// Rewinds logical sequence position back to `new_seq_len` (O(1) rollback for speculative decode / prefix reuse).
    pub fn rollback(self: *GlimmerEngine, new_seq_len: u32) Error!void {
        if (new_seq_len > self.seq_len) return error.InvalidRollback;
        self.seq_len = new_seq_len;
    }

    /// Returns `true` when rolling back from `self.seq_len` to `prefix_len` preserves all
    /// tokens still inside the 39 local SWA-2048 ring KV caches (and all 13 global NoPE KV caches).
    pub fn isPrefixIntact(self: *const GlimmerEngine, prefix_len: u32) bool {
        return isSwaPrefixIntact(self.seq_len, prefix_len, self.cfg.sliding_window, self.swa_ring_cap);
    }

    /// Dynamically grows the 13 global NoPE Full KV caches to hold at least `needed_tokens` (`<= max_ctx`).
    pub fn ensureKvCap(self: *GlimmerEngine, needed_tokens: u32) Error!void {
        return kv_pool_mod.ensureKvCap(self, needed_tokens);
    }

    /// Shrinks the 13 global NoPE Full KV caches back down to `initial_kv_cap` when reset (`seq_len == 0`).
    pub fn reclaimKvToInitial(self: *GlimmerEngine) Error!void {
        return kv_pool_mod.reclaimKvToInitial(self);
    }

    /// Snapshots the live KV state (`39` SWA + `13` Full `[0..seq_len)` + Sink16) into host RAM.
    pub fn saveKvSnapshot(self: *GlimmerEngine, gpa: Allocator) Error!KvSnapshot {
        return kv_pool_mod.saveKvSnapshot(self, gpa);
    }

    /// Restores a host-RAM `KvSnapshot` back into GPU VRAM (growing Full-KV if needed).
    pub fn restoreKvSnapshot(self: *GlimmerEngine, snap: *const KvSnapshot) Error!void {
        return kv_pool_mod.restoreKvSnapshot(self, snap);
    }

    /// Looks up a token embedding into host slice `dst`, optionally applying `embed_norm`.
    /// When `host_token_embd = true`, runs directly on CPU in `< 5 us` with zero GPU launch!
    pub fn lookupEmbed(self: *GlimmerEngine, token_id: u32, apply_norm: bool, dst: []f32) Error!void {
        if (dst.len < self.cfg.hidden_size) return error.BufferTooSmall;
        if (self.model_weights.isHostTokenEmbd()) {
            self.model_weights.dequantHostTokenEmbed(token_id, apply_norm, self.cfg.rms_norm_eps, dst);
            return;
        }
        const ids = [_]u32{token_id};
        try cuda.memory.copyHtoDAsync(self.scratch.token_ids, std.mem.sliceAsBytes(&ids), self.stream);
        const emb_cfg: cuda.LaunchConfig = .{
            .grid = .{ .x = 1 },
            .block = .{ .x = 256 },
            .stream = self.stream,
        };
        const norm_u32: u32 = if (apply_norm) 1 else 0;
        if (self.model_weights.token_embd.format == .q4_k) {
            try cuda.launch(self.kernels.embed_q4k, emb_cfg, .{
                self.model_weights.token_embd.dev_ptr,
                self.scratch.token_ids,
                self.scratch.hidden,
                self.cfg.hidden_size,
                self.cfg.rms_norm_eps,
                norm_u32,
            });
        } else {
            try cuda.launch(self.kernels.embed_generic, emb_cfg, .{
                self.model_weights.token_embd.dev_ptr,
                self.scratch.token_ids,
                self.scratch.hidden,
                self.cfg.hidden_size,
                self.cfg.rms_norm_eps,
                norm_u32,
                weights.gguf.ggmlTypeOf(self.model_weights.token_embd.format),
            });
        }
        try self.stream.synchronize();
        try cuda.memory.copyDtoH(
            std.mem.sliceAsBytes(dst[0..self.cfg.hidden_size]),
            self.scratch.hidden,
        );
    }

    /// Looks up the raw un-normalized token embedding (`apply_norm = false`).
    pub fn lookupRawEmbed(self: *GlimmerEngine, token_id: u32, dst: []f32) Error!void {
        return self.lookupEmbed(token_id, false, dst);
    }

    /// Projects `n_rows` already-normalized FP32 hidden states (`[n_rows, hidden_size]` on GPU)
    /// through the target `output.weight` (`Q4_K` / generic) LM head into host buffer `dst_logits`
    /// (`[n_rows * vocab_size]`), optionally applying target `output_multiplier` + tanh softcap.
    pub fn projectLmHeadLogits(
        self: *GlimmerEngine,
        hidden_dev: DevicePtr,
        n_rows: u32,
        apply_softcap: bool,
        dst_logits: []f32,
    ) Error!void {
        if (n_rows == 0) return error.EmptyInput;
        if (n_rows > self.max_batch_rows) return error.BatchTooLarge;
        const v: u32 = self.cfg.vocab_size;
        const h: u32 = self.cfg.hidden_size;
        const total_elems: usize = @as(usize, n_rows) * @as(usize, v);
        if (dst_logits.len < total_elems) return error.BufferTooSmall;

        if (self.model_weights.output.format == .q4_k) {
            const n_blocks: u32 = (n_rows * h) >> 5;
            try cuda.launch(self.kernels.quant_q8, .{
                .grid = .{ .x = divCeil(n_blocks, 8) },
                .block = .{ .x = 256 },
                .stream = self.stream,
            }, .{
                hidden_dev,
                self.scratch.x_q8,
                self.scratch.x_sc,
                self.scratch.x_sum,
                n_blocks,
            });
        }
        try self.launchLinear(self.model_weights.output, hidden_dev, self.scratch.logits, v, h, n_rows);

        if (apply_softcap) {
            const total_u32: u32 = n_rows * v;
            try cuda.launch(self.kernels.logit_softcap, .{
                .grid = .{ .x = divCeil(total_u32, 256) },
                .block = .{ .x = 256 },
                .stream = self.stream,
            }, .{
                self.scratch.logits,
                total_u32,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
            });
        }
        try self.stream.synchronize();
        try cuda.memory.copyDtoH(
            std.mem.sliceAsBytes(dst_logits[0..total_elems]),
            self.scratch.logits,
        );
    }

    /// Projects `n_rows <= 16` normalized FP32 hidden states through `output.weight` and
    /// extracts exact descending top-16 `(out_ids, out_vals)` entirely on GPU (`#154`),
    /// copying only `n_rows * 128 B` DtoH instead of `n_rows * 808 KiB`.
    pub fn projectLmHeadTopK16(
        self: *GlimmerEngine,
        hidden_dev: DevicePtr,
        n_rows: u32,
        apply_softcap: bool,
        out_ids: []u32,
        out_vals: []f32,
    ) Error!void {
        if (n_rows == 0) return error.EmptyInput;
        if (n_rows > 16 or n_rows > self.max_batch_rows) return error.BatchTooLarge;
        const need: usize = @as(usize, n_rows) * 16;
        if (out_ids.len < need or out_vals.len < need) return error.BufferTooSmall;
        const v: u32 = self.cfg.vocab_size;
        const h: u32 = self.cfg.hidden_size;

        if (self.model_weights.output.format == .q4_k) {
            const n_blocks: u32 = (n_rows * h) >> 5;
            try cuda.launch(self.kernels.quant_q8, .{
                .grid = .{ .x = divCeil(n_blocks, 8) },
                .block = .{ .x = 256 },
                .stream = self.stream,
            }, .{
                hidden_dev,
                self.scratch.x_q8,
                self.scratch.x_sc,
                self.scratch.x_sum,
                n_blocks,
            });
        }
        try self.launchLinear(self.model_weights.output, hidden_dev, self.scratch.logits, v, h, n_rows);

        if (apply_softcap) {
            const total_u32: u32 = n_rows * v;
            try cuda.launch(self.kernels.logit_softcap, .{
                .grid = .{ .x = divCeil(total_u32, 256) },
                .block = .{ .x = 256 },
                .stream = self.stream,
            }, .{
                self.scratch.logits,
                total_u32,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
            });
        }
        try cuda.launch(self.kernels.topk16_s1, .{
            .grid = .{ .x = 64, .y = n_rows },
            .block = .{ .x = 256 },
            .stream = self.stream,
        }, .{
            self.scratch.logits,
            self.scratch.topk_pv,
            self.scratch.topk_pi,
            v,
        });
        try cuda.launch(self.kernels.topk16_s2, .{
            .grid = .{ .x = n_rows },
            .block = .{ .x = 256 },
            .stream = self.stream,
        }, .{
            self.scratch.topk_pv,
            self.scratch.topk_pi,
            self.scratch.topk_out_i,
            self.scratch.topk_out_v,
        });
        try self.stream.synchronize();
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out_ids[0..need]), self.scratch.topk_out_i);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out_vals[0..need]), self.scratch.topk_out_v);
    }

    /// Processes a single prefill chunk (`1 <= tokens.len <= max_batch_rows`) starting at `start_pos`.
    /// When `taps_out` is non-null, captures `[tokens.len, 5 * hidden_size]` FP32 DFlash-2 taps.
    /// When `compute_last_logits` is true, projects the final token of the chunk through the LM head
    /// and returns its `DecodeResult`; otherwise returns `null` after synchronizing `self.stream`.
    pub fn prefillChunk(
        self: *GlimmerEngine,
        tokens: []const u32,
        start_pos: u32,
        compute_last_logits: bool,
        taps_out: ?DevicePtr,
    ) Error!?DecodeResult {
        return self.prefillChunkWithEmbeds(tokens, start_pos, compute_last_logits, taps_out, null);
    }

    /// Variant of `prefillChunk` that splices normalized visual embeddings from `ext_embeds`
    /// wherever `tokens[i] == ext_embeds.image_token_id` (`#154`).
    pub fn prefillChunkWithEmbeds(
        self: *GlimmerEngine,
        tokens: []const u32,
        start_pos: u32,
        compute_last_logits: bool,
        taps_out: ?DevicePtr,
        ext_embeds: ?ExtEmbeds,
    ) Error!?DecodeResult {
        if (tokens.len == 0) return error.EmptyInput;
        if (tokens.len > self.max_batch_rows) return error.BatchTooLarge;
        const take: u32 = @intCast(tokens.len);
        if (start_pos + take > self.max_ctx) return error.ContextFull;
        try self.ensureKvCap(start_pos + take);

        try self.runTransformerLayers(tokens, start_pos, taps_out, ext_embeds);
        if (compute_last_logits) {
            try forward_ops.runLmHeadAndArgmax(self, take - 1, 1);
            try self.stream.synchronize();
            try cuda.memory.copyDtoH(
                std.mem.sliceAsBytes(self.host_next_tokens[0..1]),
                self.scratch.argmax_idx,
            );
            try cuda.memory.copyDtoH(
                std.mem.sliceAsBytes(self.host_max_logits[0..1]),
                self.scratch.argmax_val,
            );
            self.seq_len = start_pos + take;
            return .{
                .next_token = self.host_next_tokens[0],
                .max_logit = self.host_max_logits[0],
                .logits_dev_ptr = self.scratch.logits,
            };
        }

        try self.stream.synchronize();
        self.seq_len = start_pos + take;
        return null;
    }

    /// Returns exact GPU VRAM breakdown across weights, SWA KV, Full NoPE KV, Sink16, and scratch.
    pub fn vramBreakdown(self: *const GlimmerEngine) VramBreakdown {
        const lora_bytes: u64 = if (self.lora_arena) |la| la.vram_bytes else 0;
        return .{
            .weights_bytes = self.model_weights.vram_bytes,
            .lora_bytes = lora_bytes,
            .swa_kv_bytes = self.swa_kv_bytes,
            .full_kv_bytes = self.full_kv_bytes,
            .full_sink_bytes = self.full_sink_bytes,
            .scratch_bytes = self.scratch.total_bytes,
            .total_bytes = self.model_weights.vram_bytes + lora_bytes + self.swa_kv_bytes +
                self.full_kv_bytes + self.full_sink_bytes + self.scratch.total_bytes,
        };
    }

    /// Runs a single-token decode step (`W = 1`) at logical position `pos`.
    /// When `taps_out` is non-null, writes the 5 DFlash-2 target hidden states
    /// (`[1, 5 * hidden_size]` FP32) after layers `[1, 13, 25, 37, 49]`.
    pub fn forwardDecode(
        self: *GlimmerEngine,
        token_id: u32,
        pos: u32,
        taps_out: ?DevicePtr,
    ) Error!DecodeResult {
        const ids = [_]u32{token_id};
        const res = try self.forwardBlock(&ids, pos, taps_out);
        return .{
            .next_token = res.next_tokens[0],
            .max_logit = res.max_logits[0],
            .logits_dev_ptr = res.logits_dev_ptr,
        };
    }

    /// Runs a multi-token causal forward block (`1 <= token_ids.len <= max_batch_rows`,
    /// e.g. `W = 1..16` for DFlash-2 parallel draft verification) starting at `start_pos`.
    /// When `taps_out` is non-null, writes `[W, 5 * hidden_size]` FP32 hidden states
    /// captured after layers `[1, 13, 25, 37, 49]`.
    pub fn forwardBlock(
        self: *GlimmerEngine,
        token_ids: []const u32,
        start_pos: u32,
        taps_out: ?DevicePtr,
    ) Error!BlockResult {
        if (token_ids.len == 0) return error.EmptyInput;
        if (token_ids.len > self.max_batch_rows) return error.BatchTooLarge;
        const n_tok: u32 = @intCast(token_ids.len);
        if (start_pos + n_tok > self.max_ctx) return error.ContextFull;
        try self.ensureKvCap(start_pos + n_tok);

        if (n_tok <= 16) {
            try self.prepareInputsToDevice(token_ids, start_pos, null);
            const full_splits = chooseFullSplits(start_pos + n_tok);
            const lora_bits: u32 = @bitCast(if (self.lora_arena != null) self.lora_scale else @as(f32, 0.0));
            const key: graph_mod.GraphKey = .{
                .n_tok = n_tok,
                .full_splits = full_splits,
                .taps_out = taps_out orelse 0,
                .full_kv_ptr = self.full_kv_ptr,
                .lora_scale_bits = lora_bits,
            };
            if (self.graph_cache.find(key)) |exec| {
                try exec.launch(self.stream);
            } else {
                try self.stream.beginCapture(.thread_local);
                var capturing = true;
                errdefer if (capturing) {
                    if (self.stream.endCapture()) |g_err| {
                        g_err.destroy() catch |err| log.warn("aborted graph destroy: {t}", .{err});
                    } else |err| {
                        log.warn("aborted graph endCapture: {t}", .{err});
                    }
                };
                try self.launchGpuEmbedIfNeeded(n_tok);
                try self.runDecoderLayersGpu(n_tok, full_splits, taps_out, false);
                try forward_ops.runLmHeadAndArgmax(self, 0, n_tok);
                const g = try self.stream.endCapture();
                capturing = false;
                defer g.destroy() catch |err| log.warn("captured graph destroy: {t}", .{err});
                const exec = try g.instantiate(.{});
                self.graph_cache.put(key, exec);
                try exec.launch(self.stream);
            }
        } else {
            try self.runTransformerLayers(token_ids, start_pos, taps_out, null);
            try forward_ops.runLmHeadAndArgmax(self, 0, n_tok);
        }

        try self.stream.synchronize();
        try cuda.memory.copyDtoH(
            std.mem.sliceAsBytes(self.host_next_tokens[0..n_tok]),
            self.scratch.argmax_idx,
        );
        try cuda.memory.copyDtoH(
            std.mem.sliceAsBytes(self.host_max_logits[0..n_tok]),
            self.scratch.argmax_val,
        );

        self.seq_len = start_pos + n_tok;
        return .{
            .n_tokens = n_tok,
            .next_tokens = self.host_next_tokens[0..n_tok],
            .max_logits = self.host_max_logits[0..n_tok],
            .logits_dev_ptr = self.scratch.logits,
        };
    }

    /// Runs chunked batched prefill over `tokens` starting at `self.seq_len`.
    /// Intermediate chunks skip the LM head; the final token produces softcapped logits & argmax.
    /// If `taps_out_last` is non-null, captures `[last_chunk_len, 5 * hidden_size]` DFlash-2 taps
    /// during the final chunk.
    pub fn prefill(
        self: *GlimmerEngine,
        tokens: []const u32,
        taps_out_last: ?DevicePtr,
    ) Error!PrefillResult {
        if (tokens.len == 0) return error.EmptyInput;
        const total_len: u32 = @intCast(tokens.len);
        if (self.seq_len + total_len > self.max_ctx) return error.ContextFull;

        var cursor: u32 = 0;
        while (cursor < total_len) {
            const take: u32 = @min(self.max_batch_rows, total_len - cursor);
            const is_last = (cursor + take == total_len);
            const chunk_taps = if (is_last) taps_out_last else null;

            try self.runTransformerLayers(tokens[cursor .. cursor + take], self.seq_len + cursor, chunk_taps, null);
            if (is_last) {
                // Only project the final prompt token through the 202k LM head.
                try forward_ops.runLmHeadAndArgmax(self, take - 1, 1);
            }
            cursor += take;
        }

        try self.stream.synchronize();
        try cuda.memory.copyDtoH(
            std.mem.sliceAsBytes(self.host_next_tokens[0..1]),
            self.scratch.argmax_idx,
        );
        try cuda.memory.copyDtoH(
            std.mem.sliceAsBytes(self.host_max_logits[0..1]),
            self.scratch.argmax_val,
        );

        self.seq_len += total_len;
        return .{
            .tokens_processed = total_len,
            .next_token = self.host_next_tokens[0],
            .max_logit = self.host_max_logits[0],
            .last_logits_dev_ptr = self.scratch.logits,
        };
    }

    /// Copies the softcapped FP32 logits (`vocab_size` floats) for row `row` to host slice `dst`.
    pub fn copyLogitsToHost(self: *const GlimmerEngine, row: u32, dst: []f32) Error!void {
        if (row >= self.max_batch_rows) return error.InvalidRowIndex;
        if (dst.len < self.cfg.vocab_size) return error.BufferTooSmall;
        const row_off: u64 = @as(u64, row) * @as(u64, self.cfg.vocab_size) * @sizeOf(f32);
        try cuda.memory.copyDtoH(
            std.mem.sliceAsBytes(dst[0..self.cfg.vocab_size]),
            self.scratch.logits + row_off,
        );
    }

    fn prepareInputsToDevice(
        self: *GlimmerEngine,
        token_ids: []const u32,
        start_pos: u32,
        ext_embeds: ?ExtEmbeds,
    ) cuda.Error!void {
        const n_tok: u32 = @intCast(token_ids.len);
        for (0..n_tok) |i| self.host_pos[i] = start_pos + @as(u32, @intCast(i));

        try cuda.memory.copyHtoDAsync(self.scratch.pos_ids, std.mem.sliceAsBytes(self.host_pos[0..n_tok]), self.stream);

        const h_us: usize = self.cfg.hidden_size;
        if (self.model_weights.isHostTokenEmbd()) {
            for (token_ids, 0..) |tid, i| {
                const dst_row = self.host_embed_buf[i * h_us ..][0..h_us];
                if (ext_embeds) |ext| {
                    if (tid == ext.image_token_id and (ext.cursor.* + 1) * h_us <= ext.embeds.len) {
                        @memcpy(dst_row, ext.embeds[ext.cursor.* * h_us ..][0..h_us]);
                        ext.cursor.* += 1;
                        continue;
                    }
                }
                self.model_weights.dequantHostTokenEmbed(
                    tid,
                    self.cfg.normalize_tok_embeddings,
                    self.cfg.rms_norm_eps,
                    dst_row,
                );
                if (self.engram_delta) |delta| {
                    const off = i * h_us;
                    if (off + h_us <= delta.len) {
                        const drow = delta[off..][0..h_us];
                        for (dst_row, drow) |*dst_v, dv| dst_v.* += dv;
                    }
                }
            }
            try cuda.memory.copyHtoDAsync(
                self.scratch.hidden,
                std.mem.sliceAsBytes(self.host_embed_buf[0 .. @as(usize, n_tok) * h_us]),
                self.stream,
            );
        } else {
            try cuda.memory.copyHtoDAsync(self.scratch.token_ids, std.mem.sliceAsBytes(token_ids), self.stream);
        }
    }

    fn launchGpuEmbedIfNeeded(self: *GlimmerEngine, n_tok: u32) cuda.Error!void {
        if (self.model_weights.isHostTokenEmbd()) return;
        const apply_emb_norm: u32 = if (self.cfg.normalize_tok_embeddings) 1 else 0;
        const emb_cfg: cuda.LaunchConfig = .{
            .grid = .{ .x = n_tok },
            .block = .{ .x = 256 },
            .stream = self.stream,
        };
        if (self.model_weights.token_embd.format == .q4_k) {
            try cuda.launch(self.kernels.embed_q4k, emb_cfg, .{
                self.model_weights.token_embd.dev_ptr,
                self.scratch.token_ids,
                self.scratch.hidden,
                self.cfg.hidden_size,
                self.cfg.rms_norm_eps,
                apply_emb_norm,
            });
        } else {
            try cuda.launch(self.kernels.embed_generic, emb_cfg, .{
                self.model_weights.token_embd.dev_ptr,
                self.scratch.token_ids,
                self.scratch.hidden,
                self.cfg.hidden_size,
                self.cfg.rms_norm_eps,
                apply_emb_norm,
                weights.gguf.ggmlTypeOf(self.model_weights.token_embd.format),
            });
        }
    }

    fn runTransformerLayers(
        self: *GlimmerEngine,
        token_ids: []const u32,
        start_pos: u32,
        taps_out: ?DevicePtr,
        ext_embeds: ?ExtEmbeds,
    ) (cuda.Error || error{Cancelled})!void {
        const n_tok: u32 = @intCast(token_ids.len);
        try self.prepareInputsToDevice(token_ids, start_pos, ext_embeds);
        if (!self.model_weights.isHostTokenEmbd()) {
            try self.launchGpuEmbedIfNeeded(n_tok);
            const h_us: usize = self.cfg.hidden_size;
            if (ext_embeds) |ext| {
                for (token_ids, 0..) |tid, i| {
                    if (tid == ext.image_token_id and (ext.cursor.* + 1) * h_us <= ext.embeds.len) {
                        const dst_ptr = self.scratch.hidden + @as(u64, i) * h_us * @sizeOf(f32);
                        try cuda.memory.copyHtoDAsync(
                            dst_ptr,
                            std.mem.sliceAsBytes(ext.embeds[ext.cursor.* * h_us ..][0..h_us]),
                            self.stream,
                        );
                        ext.cursor.* += 1;
                    }
                }
            }
        }
        const full_splits = chooseFullSplits(start_pos + n_tok);
        try self.runDecoderLayersGpu(n_tok, full_splits, taps_out, true);
    }

    fn runDecoderLayersGpu(
        self: *GlimmerEngine,
        n_tok: u32,
        full_splits: u32,
        taps_out: ?DevicePtr,
        allow_cancel: bool,
    ) (cuda.Error || error{Cancelled})!void {
        const q_dim = self.cfg.qDim();
        const kv_dim = self.cfg.kvDim();
        const h = self.cfg.hidden_size;
        const inter = self.cfg.intermediate_size;

        // 2. 52 Decoder Layers
        const lora_active = self.lora_arena != null and self.lora_scale != 0.0;
        var attn_norm_prefused = false;
        var layer_idx: u32 = 0;
        while (layer_idx < self.cfg.num_layers) : (layer_idx += 1) {
            if (allow_cancel and (layer_idx & 7) == 0) {
                if (self.active_cancel_flag) |cf| {
                    if (cf.load(.acquire)) {
                        try self.stream.synchronize();
                        return error.Cancelled;
                    }
                }
            }
            const lw = &self.model_weights.layers[layer_idx];
            const ll: ?*const loader_mod.LayerLoraSlots = if (lora_active)
                &self.lora_arena.?.layers[layer_idx]
            else
                null;
            const is_swa = self.cfg.isSlidingAttention(layer_idx);

            // 2a. Pre-attention RMSNorm -> Q8_1 (skipped when already fused into previous layer's Post-FFN norm)
            const attn_all_q4k = lw.attn_q.format == .q4_k and lw.attn_k.format == .q4_k and
                lw.attn_v.format == .q4_k and lw.attn_gate.format == .q4_k;
            const need_attn_f32 = !attn_all_q4k or (ll != null and ll.?.hasAttnIn());
            if (!attn_norm_prefused) {
                try cuda.launch(self.kernels.rms_norm_q8, .{
                    .grid = .{ .x = n_tok },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{
                    self.scratch.hidden,
                    lw.attn_norm.dev_ptr,
                    if (need_attn_f32) self.scratch.norm_f32 else @as(DevicePtr, 0),
                    self.scratch.x_q8,
                    self.scratch.x_sc,
                    self.scratch.x_sum,
                    h,
                    self.cfg.rms_norm_eps,
                    self.cfg.norm_weight_offset,
                    weights.gguf.ggmlTypeOf(lw.attn_norm.format),
                });
            }
            attn_norm_prefused = false;

            // 2b. Q, K, V, and Attention Output Gate projections (fused Quad for Q4_K W=1..16 + optional LoRA)
            if (attn_all_q4k and n_tok == 1 and (q_dim & 3) == 0 and (kv_dim & 3) == 0) {
                try cuda.launch(self.kernels.gemm_q4k_w1_quad, .{
                    .grid = .{ .x = divCeil(q_dim + kv_dim + kv_dim + q_dim, 4) },
                    .block = .{ .x = 128 },
                    .stream = self.stream,
                }, .{
                    lw.attn_q.dev_ptr, lw.attn_k.dev_ptr, lw.attn_v.dev_ptr,      lw.attn_gate.dev_ptr,
                    self.scratch.x_q8, self.scratch.x_sc, self.scratch.x_sum,     self.scratch.q,
                    self.scratch.k,    self.scratch.v,    self.scratch.attn_gate, q_dim,
                    kv_dim,            kv_dim,            q_dim,                  h,
                });
            } else if (attn_all_q4k and n_tok <= 16 and (q_dim & 63) == 0 and (kv_dim & 63) == 0) {
                const use_m8 = n_tok <= 8;
                try cuda.launch(
                    if (use_m8) self.kernels.gemm_q4k_imma8_quad else self.kernels.gemm_q4k_imma16_quad,
                    .{
                        .grid = .{ .x = divCeil(q_dim + kv_dim + kv_dim + q_dim, 64), .y = 1 },
                        .block = .{ .x = 256 },
                        .stream = self.stream,
                    },
                    .{
                        lw.attn_q.dev_ptr, lw.attn_k.dev_ptr, lw.attn_v.dev_ptr,      lw.attn_gate.dev_ptr,
                        self.scratch.x_q8, self.scratch.x_sc, self.scratch.x_sum,     self.scratch.q,
                        self.scratch.k,    self.scratch.v,    self.scratch.attn_gate, q_dim,
                        kv_dim,            kv_dim,            q_dim,                  h,
                        n_tok,
                    },
                );
            } else if (attn_all_q4k and n_tok > 16 and (q_dim & 63) == 0 and (kv_dim & 63) == 0) {
                try cuda.launch(
                    self.kernels.gemm_q4k_imma64_quad,
                    .{
                        .grid = .{ .x = divCeil(q_dim + kv_dim + kv_dim + q_dim, 64) * divCeil(n_tok, 128) },
                        .block = .{ .x = 256 },
                        .stream = self.stream,
                    },
                    .{
                        lw.attn_q.dev_ptr, lw.attn_k.dev_ptr, lw.attn_v.dev_ptr,      lw.attn_gate.dev_ptr,
                        self.scratch.x_q8, self.scratch.x_sc, self.scratch.x_sum,     self.scratch.q,
                        self.scratch.k,    self.scratch.v,    self.scratch.attn_gate, q_dim,
                        kv_dim,            kv_dim,            q_dim,                  h,
                        n_tok,
                    },
                );
            } else {
                try self.launchLinear(lw.attn_q, self.scratch.norm_f32, self.scratch.q, q_dim, h, n_tok);
                try self.launchLinear(lw.attn_k, self.scratch.norm_f32, self.scratch.k, kv_dim, h, n_tok);
                try self.launchLinear(lw.attn_v, self.scratch.norm_f32, self.scratch.v, kv_dim, h, n_tok);
                try self.launchLinear(lw.attn_gate, self.scratch.norm_f32, self.scratch.attn_gate, q_dim, h, n_tok);
            }
            if (ll) |l| {
                try self.applyLoraSlot(l.attn_q, self.scratch.norm_f32, self.scratch.q, h, q_dim, n_tok);
                try self.applyLoraSlot(l.attn_k, self.scratch.norm_f32, self.scratch.k, h, kv_dim, n_tok);
                try self.applyLoraSlot(l.attn_v, self.scratch.norm_f32, self.scratch.v, h, kv_dim, n_tok);
            }

            // 2c. Per-head FP32 QK-Norm (+ qk_scale_factor) + RoPE (SWA) / NoPE (Full)
            try cuda.launch(self.kernels.qk_norm_rope, .{
                .grid = .{ .x = n_tok, .y = self.cfg.num_heads + self.cfg.num_kv_heads },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{
                self.scratch.q,
                self.scratch.k,
                lw.attn_q_norm.dev_ptr,
                lw.attn_k_norm.dev_ptr,
                self.scratch.pos_ids,
                self.scratch.rope_inv_freq,
                self.cfg.num_heads,
                self.cfg.num_kv_heads,
                self.cfg.rms_norm_eps,
                self.cfg.qk_scale_factor,
                @as(u32, if (is_swa) 1 else 0),
                @as(u32, if (self.cfg.rope_neox) 1 else 0),
            });

            // 2d. KV Write + Causal GQA Attention
            if (is_swa) {
                const swa_idx = self.cfg.swaLayerIndex(layer_idx).?;
                const ring_ptr = self.swa_kv_ptr + @as(u64, swa_idx) * self.swa_layer_stride;
                try cuda.launch(self.kernels.swa_kv_write_f16, .{
                    .grid = .{ .x = n_tok, .y = self.cfg.num_kv_heads },
                    .block = .{ .x = 128 },
                    .stream = self.stream,
                }, .{
                    self.scratch.k,
                    self.scratch.v,
                    ring_ptr,
                    self.scratch.pos_ids,
                    self.cfg.num_kv_heads,
                    self.swa_ring_cap,
                });

                const use_flash = n_tok >= 32 and self.cfg.num_heads == self.cfg.num_kv_heads * 16;
                if (use_flash) {
                    try cuda.launch(self.kernels.swa_flash_attn_f16, .{
                        .grid = .{ .x = divCeil(n_tok, 4), .y = self.cfg.num_kv_heads },
                        .block = .{ .x = 128 },
                        .stream = self.stream,
                    }, .{
                        self.scratch.q,
                        ring_ptr,
                        self.scratch.attn_out,
                        self.scratch.pos_ids,
                        n_tok,
                        self.cfg.num_heads,
                        self.cfg.num_kv_heads,
                        self.cfg.sliding_window,
                        self.swa_ring_cap,
                    });
                } else {
                    try cuda.launch(self.kernels.swa_attn_f16, .{
                        .grid = .{ .x = self.cfg.num_heads, .y = n_tok },
                        .block = .{ .x = 32 },
                        .stream = self.stream,
                    }, .{
                        self.scratch.q,
                        ring_ptr,
                        self.scratch.attn_out,
                        self.scratch.pos_ids,
                        self.cfg.num_heads,
                        self.cfg.num_kv_heads,
                        self.cfg.sliding_window,
                        self.swa_ring_cap,
                    });
                }
            } else {
                const full_idx = self.cfg.fullLayerIndex(layer_idx).?;
                const kv_ptr = self.full_kv_ptr + @as(u64, full_idx) * self.full_layer_stride;
                switch (self.kv_mode) {
                    .f16 => {
                        try cuda.launch(self.kernels.full_kv_write_f16, .{
                            .grid = .{ .x = n_tok, .y = self.cfg.num_kv_heads },
                            .block = .{ .x = 128 },
                            .stream = self.stream,
                        }, .{
                            self.scratch.k,
                            self.scratch.v,
                            kv_ptr,
                            self.scratch.pos_ids,
                            self.cfg.num_kv_heads,
                        });
                        const use_full_flash = n_tok >= 32 and self.cfg.num_heads == self.cfg.num_kv_heads * 16;
                        if (use_full_flash) {
                            try cuda.launch(self.kernels.full_flash_attn_f16, .{
                                .grid = .{ .x = divCeil(n_tok, 4), .y = self.cfg.num_kv_heads },
                                .block = .{ .x = 128 },
                                .stream = self.stream,
                            }, .{
                                self.scratch.q,
                                kv_ptr,
                                self.scratch.attn_out,
                                self.scratch.pos_ids,
                                n_tok,
                                self.cfg.num_heads,
                                self.cfg.num_kv_heads,
                            });
                        } else {
                            try cuda.launch(self.kernels.full_attn_f16_split, .{
                                .grid = .{ .x = full_splits, .y = self.cfg.num_heads, .z = n_tok },
                                .block = .{ .x = 32 },
                                .stream = self.stream,
                            }, .{
                                self.scratch.q,
                                kv_ptr,
                                self.scratch.part_o,
                                self.scratch.part_m,
                                self.scratch.part_l,
                                self.scratch.pos_ids,
                                self.cfg.num_heads,
                                self.cfg.num_kv_heads,
                                full_splits,
                            });
                            try cuda.launch(self.kernels.full_attn_reduce, .{
                                .grid = .{ .x = self.cfg.num_heads, .y = n_tok },
                                .block = .{ .x = 32 },
                                .stream = self.stream,
                            }, .{
                                self.scratch.part_o,
                                self.scratch.part_m,
                                self.scratch.part_l,
                                self.scratch.attn_out,
                                self.cfg.num_heads,
                                full_splits,
                                @as(u32, 0),
                            });
                        }
                    },
                    .sealkv_q4_1 => {
                        const sink_ptr = self.full_sink_ptr + @as(u64, full_idx) * self.full_sink_stride;
                        const sink_n: u32 = @min(self.max_ctx, cfg_mod.sealkv_sink_tokens);
                        try cuda.launch(self.kernels.full_kv_write_seal_q4, .{
                            .grid = .{ .x = n_tok, .y = self.cfg.num_kv_heads * 2 },
                            .block = .{ .x = 32 },
                            .stream = self.stream,
                        }, .{
                            self.scratch.k,
                            self.scratch.v,
                            kv_ptr,
                            sink_ptr,
                            self.scratch.pos_ids,
                            self.cfg.num_kv_heads,
                            sink_n,
                        });
                        const use_seal_flash = n_tok >= 32 and self.cfg.num_heads == self.cfg.num_kv_heads * 16;
                        if (use_seal_flash) {
                            try cuda.launch(self.kernels.full_flash_attn_seal_q4, .{
                                .grid = .{ .x = divCeil(n_tok, 4), .y = self.cfg.num_kv_heads },
                                .block = .{ .x = 128 },
                                .stream = self.stream,
                            }, .{
                                self.scratch.q,
                                kv_ptr,
                                sink_ptr,
                                self.scratch.attn_out,
                                self.scratch.pos_ids,
                                n_tok,
                                self.cfg.num_heads,
                                self.cfg.num_kv_heads,
                                sink_n,
                            });
                        } else {
                            try cuda.launch(self.kernels.full_attn_seal_q4_split, .{
                                .grid = .{ .x = full_splits, .y = self.cfg.num_heads, .z = n_tok },
                                .block = .{ .x = 32 },
                                .stream = self.stream,
                            }, .{
                                self.scratch.q,
                                kv_ptr,
                                sink_ptr,
                                self.scratch.part_o,
                                self.scratch.part_m,
                                self.scratch.part_l,
                                self.scratch.pos_ids,
                                self.cfg.num_heads,
                                self.cfg.num_kv_heads,
                                sink_n,
                                full_splits,
                            });
                            try cuda.launch(self.kernels.full_attn_reduce, .{
                                .grid = .{ .x = self.cfg.num_heads, .y = n_tok },
                                .block = .{ .x = 32 },
                                .stream = self.stream,
                            }, .{
                                self.scratch.part_o,
                                self.scratch.part_m,
                                self.scratch.part_l,
                                self.scratch.attn_out,
                                self.cfg.num_heads,
                                full_splits,
                                @as(u32, 1),
                            });
                        }
                    },
                }
            }

            // 2e. Per-head sigmoid attention output gate + fused Q8_1 quant for `o_proj`
            try cuda.launch(self.kernels.attn_output_gate_q8, .{
                .grid = .{ .x = divCeil(q_dim, 256), .y = n_tok },
                .block = .{ .x = 256 },
                .stream = self.stream,
            }, .{
                self.scratch.attn_out,
                self.scratch.attn_gate,
                self.scratch.x_q8,
                self.scratch.x_sc,
                self.scratch.x_sum,
                q_dim,
            });

            // 2f+2g. Output projection + fused Post-Attention Norm + Residual + Pre-FFN Norm -> Q8_1
            try self.launchLinear(lw.attn_output, self.scratch.attn_out, self.scratch.branch, h, q_dim, n_tok);
            if (ll) |l| try self.applyLoraSlot(l.attn_output, self.scratch.attn_out, self.scratch.branch, q_dim, h, n_tok);
            const ffn_in_q4k = lw.ffn_gate.format == .q4_k and lw.ffn_up.format == .q4_k;
            const need_ffn_f32 = !ffn_in_q4k or (ll != null and ll.?.hasFfnIn());
            if (!need_ffn_f32 and lw.post_attention_norm.format == .f32 and lw.ffn_norm.format == .f32) {
                try cuda.launch(self.kernels.post_norm_res_pre_norm_q8, .{
                    .grid = .{ .x = n_tok },
                    .block = .{ .x = 512 },
                    .stream = self.stream,
                }, .{
                    self.scratch.hidden,
                    self.scratch.branch,
                    lw.post_attention_norm.dev_ptr,
                    lw.ffn_norm.dev_ptr,
                    self.scratch.x_q8,
                    self.scratch.x_sc,
                    self.scratch.x_sum,
                    h,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_norm_eps,
                    self.cfg.norm_weight_offset,
                    self.cfg.norm_weight_offset,
                });
            } else {
                try cuda.launch(self.kernels.post_norm_res, .{
                    .grid = .{ .x = n_tok },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{
                    self.scratch.hidden,
                    self.scratch.branch,
                    lw.post_attention_norm.dev_ptr,
                    h,
                    self.cfg.post_norm_eps,
                    self.cfg.norm_weight_offset,
                    weights.gguf.ggmlTypeOf(lw.post_attention_norm.format),
                });
                try cuda.launch(self.kernels.rms_norm_q8, .{
                    .grid = .{ .x = n_tok },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{
                    self.scratch.hidden,
                    lw.ffn_norm.dev_ptr,
                    if (need_ffn_f32) self.scratch.norm_f32 else @as(DevicePtr, 0),
                    self.scratch.x_q8,
                    self.scratch.x_sc,
                    self.scratch.x_sum,
                    h,
                    self.cfg.rms_norm_eps,
                    self.cfg.norm_weight_offset,
                    weights.gguf.ggmlTypeOf(lw.ffn_norm.format),
                });
            }

            // 2h. SwiGLU MLP (fused Dual `gate+up` for Q4_K W=1..16, fused `silu(gate)*up -> Q8_1`, `down`)
            if (ffn_in_q4k and n_tok == 1 and (inter & 3) == 0) {
                try cuda.launch(self.kernels.gemm_q4k_w1_dual, .{
                    .grid = .{ .x = divCeil(inter + inter, 4) },
                    .block = .{ .x = 128 },
                    .stream = self.stream,
                }, .{
                    lw.ffn_gate.dev_ptr, lw.ffn_up.dev_ptr,
                    self.scratch.x_q8,   self.scratch.x_sc,
                    self.scratch.x_sum,  self.scratch.ffn_gate,
                    self.scratch.ffn_up, inter,
                    inter,               h,
                });
            } else if (ffn_in_q4k and n_tok <= 16 and (inter & 63) == 0) {
                const use_m8 = n_tok <= 8;
                try cuda.launch(
                    if (use_m8) self.kernels.gemm_q4k_imma8_dual else self.kernels.gemm_q4k_imma16_dual,
                    .{
                        .grid = .{ .x = divCeil(inter + inter, 64), .y = 1 },
                        .block = .{ .x = 256 },
                        .stream = self.stream,
                    },
                    .{
                        lw.ffn_gate.dev_ptr, lw.ffn_up.dev_ptr,
                        self.scratch.x_q8,   self.scratch.x_sc,
                        self.scratch.x_sum,  self.scratch.ffn_gate,
                        self.scratch.ffn_up, inter,
                        inter,               h,
                        n_tok,
                    },
                );
            } else if (ffn_in_q4k and n_tok > 16 and (inter & 63) == 0) {
                try cuda.launch(
                    self.kernels.gemm_q4k_imma64_dual,
                    .{
                        .grid = .{ .x = divCeil(inter + inter, 64) * divCeil(n_tok, 128) },
                        .block = .{ .x = 256 },
                        .stream = self.stream,
                    },
                    .{
                        lw.ffn_gate.dev_ptr, lw.ffn_up.dev_ptr,
                        self.scratch.x_q8,   self.scratch.x_sc,
                        self.scratch.x_sum,  self.scratch.ffn_gate,
                        self.scratch.ffn_up, inter,
                        inter,               h,
                        n_tok,
                    },
                );
            } else {
                try self.launchLinear(lw.ffn_gate, self.scratch.norm_f32, self.scratch.ffn_gate, inter, h, n_tok);
                try self.launchLinear(lw.ffn_up, self.scratch.norm_f32, self.scratch.ffn_up, inter, h, n_tok);
            }
            if (ll) |l| {
                try self.applyLoraSlot(l.ffn_gate, self.scratch.norm_f32, self.scratch.ffn_gate, h, inter, n_tok);
                try self.applyLoraSlot(l.ffn_up, self.scratch.norm_f32, self.scratch.ffn_up, h, inter, n_tok);
            }
            try cuda.launch(self.kernels.swiglu_q8, .{
                .grid = .{ .x = divCeil(inter, 256), .y = n_tok },
                .block = .{ .x = 256 },
                .stream = self.stream,
            }, .{
                self.scratch.ffn_gate,
                self.scratch.ffn_up,
                self.scratch.x_q8,
                self.scratch.x_sc,
                self.scratch.x_sum,
                inter,
            });
            try self.launchLinear(lw.ffn_down, self.scratch.ffn_gate, self.scratch.branch, h, inter, n_tok);
            if (ll) |l| try self.applyLoraSlot(l.ffn_down, self.scratch.ffn_gate, self.scratch.branch, inter, h, n_tok);

            // 2i. Fused Post-FFN Norm + Residual Add (+ next layer's Pre-Attn Norm -> Q8_1 when eligible)
            const can_fuse_next_attn: bool = blk_fn: {
                if (layer_idx + 1 >= self.cfg.num_layers) break :blk_fn false;
                if (lw.post_ffw_norm.format != .f32) break :blk_fn false;
                const nlw = &self.model_weights.layers[layer_idx + 1];
                if (nlw.attn_norm.format != .f32) break :blk_fn false;
                const nll: ?*const loader_mod.LayerLoraSlots = if (lora_active)
                    &self.lora_arena.?.layers[layer_idx + 1]
                else
                    null;
                const next_q4k = nlw.attn_q.format == .q4_k and nlw.attn_k.format == .q4_k and
                    nlw.attn_v.format == .q4_k and nlw.attn_gate.format == .q4_k;
                break :blk_fn next_q4k and (nll == null or !nll.?.hasAttnIn());
            };
            if (can_fuse_next_attn) {
                const nlw = &self.model_weights.layers[layer_idx + 1];
                try cuda.launch(self.kernels.post_norm_res_pre_norm_q8, .{
                    .grid = .{ .x = n_tok },
                    .block = .{ .x = 512 },
                    .stream = self.stream,
                }, .{
                    self.scratch.hidden,
                    self.scratch.branch,
                    lw.post_ffw_norm.dev_ptr,
                    nlw.attn_norm.dev_ptr,
                    self.scratch.x_q8,
                    self.scratch.x_sc,
                    self.scratch.x_sum,
                    h,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_norm_eps,
                    self.cfg.norm_weight_offset,
                    self.cfg.norm_weight_offset,
                });
                attn_norm_prefused = true;
            } else {
                try cuda.launch(self.kernels.post_norm_res, .{
                    .grid = .{ .x = n_tok },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{
                    self.scratch.hidden,
                    self.scratch.branch,
                    lw.post_ffw_norm.dev_ptr,
                    h,
                    self.cfg.post_norm_eps,
                    self.cfg.norm_weight_offset,
                    weights.gguf.ggmlTypeOf(lw.post_ffw_norm.format),
                });
            }

            // 2j. Optional DFlash-2 target hidden-state tap capture (`[1, 13, 25, 37, 49]`)
            if (taps_out) |taps_ptr| {
                var maybe_slot: ?u32 = null;
                for (self.dflash_tap_layers, 0..) |tl, idx| {
                    if (layer_idx == tl) {
                        maybe_slot = @intCast(idx);
                        break;
                    }
                }
                if (maybe_slot) |tap_slot| {
                    try cuda.launch(self.kernels.copy_tap, .{
                        .grid = .{ .x = divCeil(h, 256), .y = n_tok },
                        .block = .{ .x = 256 },
                        .stream = self.stream,
                    }, .{
                        self.scratch.hidden,
                        taps_ptr,
                        h,
                        tap_slot,
                        @as(u32, cfg_mod.num_dflash_taps),
                    });
                }
            }
        }
    }

    fn applyLoraSlot(
        self: *GlimmerEngine,
        slot: loader_mod.RuntimeLoraSlot,
        x_f32: DevicePtr,
        y_f32: DevicePtr,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
    ) cuda.Error!void {
        return forward_ops.applyLoraSlot(self, slot, x_f32, y_f32, in_dim, out_dim, n_tok);
    }

    fn launchLinear(
        self: *GlimmerEngine,
        w: WeightTensor,
        x_f32: DevicePtr,
        out: DevicePtr,
        n_rows: u32,
        k_cols: u32,
        n_tok: u32,
    ) cuda.Error!void {
        return forward_ops.launchLinear(self, w, x_f32, out, n_rows, k_cols, n_tok);
    }
};

/// Returns `true` when rolling back a ring-buffered SWA KV cache (`ring_cap >= sliding_window`)
/// from `cur_seq_len` back to `prefix_len` leaves every token in `[prefix_len -| sliding_window, prefix_len)`
/// intact (un-overwritten by later ring wraps).
pub fn isSwaPrefixIntact(cur_seq_len: u32, prefix_len: u32, sliding_window: u32, ring_cap: u32) bool {
    if (prefix_len == 0) return true;
    if (prefix_len > cur_seq_len) return false;
    if (sliding_window == 0 or ring_cap == 0) return true;
    const oldest_needed: u64 = prefix_len -| sliding_window;
    return @as(u64, cur_seq_len) <= oldest_needed + @as(u64, ring_cap);
}

fn chooseFullSplits(seq_len: u32) u32 {
    if (seq_len <= 128) return 1;
    if (seq_len <= 1024) return 4;
    if (seq_len <= 8192) return 16;
    return max_attn_splits;
}

fn divCeil(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}
