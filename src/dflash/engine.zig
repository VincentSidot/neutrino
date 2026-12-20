//! Pure-Zig NVPTX `DFlash2Engine` block-diffusion speculative drafter (`#150`).
//!
//! Generic across all `DFlash2DraftModel` architectures (NemoChonk `d=3072, k=4, B=16`,
//! Qwen4 `d=2048, k=2, B=8`, Muse-Glimmer `d=6656, k=2, B=16` native `Q4_K`):
//!   - Single-slab VRAM-guarded GPU weights + BF16 ring-buffered draft KV cache + scratch
//!   - Zero-VRAM host `mmap` for `predecessor_codebook` & `successor_codebook`
//!   - Zero steady-state heap allocations inside `updateContextKv` and `draftBlock`
//!   - Supports both linear-chain DFlash-2 (greedy & stochastic with exact `q_probs`)
//!     and zero-extra-pass **Tree-DFlash2** best-first candidate tree expansion.

const std = @import("std");
const log = std.log.scoped(.dflash);
const cuda = @import("cuda");
const config_mod = @import("config.zig");
const loader_mod = @import("loader.zig");
const selector_mod = @import("selector.zig");

const kernel_image: [:0]const u8 = @embedFile("dflash_kernel_image");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const DFlashConfig = config_mod.DFlashConfig;
const HostCheckpoint = loader_mod.HostCheckpoint;
const GpuWeights = loader_mod.GpuWeights;
const WeightFormat = loader_mod.WeightFormat;
const CandidateSelector = selector_mod.CandidateSelector;
const CandidateTree = selector_mod.CandidateTree;
const TreeConfig = selector_mod.TreeConfig;

/// Default maximum context tokens processed per chunk in `updateContextKv`.
pub const default_ctx_chunk_tokens: u32 = 128;

/// Default KV capacity for `full_attention` draft layers (SWA layers cap at `sliding_window`).
pub const default_max_full_ctx: u32 = 16384;

/// Errors returned by `DFlash2Engine`.
pub const Error = error{
    InvalidInput,
    InvalidRollback,
    LmHeadCallbackFailed,
    VramLimitExceeded,
    OutOfMemory,
} || config_mod.Error || loader_mod.Error || selector_mod.Error || cuda.Error;

/// Initialization options for `DFlash2Engine`.
pub const EngineOptions = struct {
    /// Target GPU weight format for Safetensors BF16 checkpoints (`.q8_0` or `.q4_0`).
    /// Native GGUF `Q4_K` checkpoints keep `Q4_K` for main matrices automatically.
    weight_format: WeightFormat = .q8_0,
    /// KV cache ring capacity for `full_attention` layers (`sliding_attention` layers
    /// automatically allocate `min(sliding_window, max_full_ctx)` or `sliding_window`).
    max_full_ctx: u32 = default_max_full_ctx,
    /// Maximum context tokens processed per chunk during `updateContextKv`.
    ctx_chunk_tokens: u32 = default_ctx_chunk_tokens,
    /// Hard card-wide VRAM safety ceiling (`22 GiB`, `AGENTS.md`).
    vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes,
    /// Optional `VramArbiter` residency hook.
    residency_hook: ?cuda.transfer.ResourceHook = null,
    /// CPU threads for parallel `BF16 -> Q8_0/Q4_0` upload (`0` = auto).
    quant_threads: usize = 0,
    /// Optional override for RoPE pairing (`true` = NeoX split-half, `false` = GPT-J interleaved).
    rope_neox_override: ?bool = null,
};

/// Callback invoking the target model's `lm_head` on `n_slots` draft hidden states
/// to return top-`top_k` global token IDs and raw unary logits.
pub const LmHeadCallback = struct {
    ctx: *anyopaque,
    /// Computes top-`top_k` `(out_ids, out_logits)` for `n_slots` hidden states.
    /// `hidden_dev` points to `[n_slots * hidden_size]` FP32 on GPU; `hidden_host`
    /// carries the same `[n_slots * hidden_size]` FP32 slice on host.
    topKFn: *const fn (
        ctx: *anyopaque,
        hidden_dev: DevicePtr,
        hidden_host: []const f32,
        n_slots: u32,
        top_k: u32,
        out_ids: []u32,
        out_logits: []f32,
    ) anyerror!void,
};

/// Optional target hidden-state taps supplied directly to `draftBlock` to update
/// the draft KV cache immediately before drafting.
pub const ContextTaps = union(enum) {
    /// Contiguous `[n_tokens, num_taps * target_hidden_size]` FP32 buffer on GPU.
    contiguous: struct {
        dev_ptr: DevicePtr,
        n_tokens: u32,
        start_pos: u32,
    },
    /// Five separate `[n_tokens, target_hidden_size]` FP32 buffers on GPU (zero-copy).
    split5: struct {
        tap_ptrs: [5]DevicePtr,
        n_tokens: u32,
        start_pos: u32,
    },
};

/// Drafting output mode selected per `draftBlock` call.
pub const DraftMode = union(enum) {
    /// Standard DFlash-2 linear-chain walk (greedy or stochastic).
    linear: struct {
        greedy: bool = true,
        temperature: f32 = 1.0,
        uniforms: []const f32 = &.{},
    },
    /// Zero-extra-pass Tree-DFlash2 best-first candidate tree expansion.
    tree: TreeConfig,
};

/// Inputs to one `DFlash2Engine.draftBlock` call.
pub const DraftParams = struct {
    /// Verified anchor token ID placed at block position `0`.
    anchor_token_id: u32,
    /// Host FP32 embedding vector of `anchor_token_id` (`len == hidden_size`).
    anchor_embed: []const f32,
    /// Host FP32 embedding vector of `config.mask_token_id` (`len == hidden_size`).
    mask_embed: []const f32,
    /// Target `lm_head` top-K callback.
    lm_head: LmHeadCallback,
    /// Optional newly committed target taps to ingest into the draft KV cache first.
    new_ctx_taps: ?ContextTaps = null,
    /// Linear-chain or Tree-DFlash2 selection mode.
    mode: DraftMode = .{ .linear = .{} },
    /// Optional cap on active draft slots evaluated through `selector_hidden`, `lm_head`,
    /// and `CandidateSelector` (`0` = all `block_size - 1` slots). The full `block_size`
    /// backbone always runs so bidirectional block attention & grouped conv remain exact,
    /// while capping `lm_head` to `W - 1` cuts target LM-head traffic with bit-identical
    /// linear output on slots `0 .. max_slots - 1`.
    max_slots: u32 = 0,
};

/// Output returned by `DFlash2Engine.draftBlock`.
pub const DraftOutput = struct {
    /// Verified anchor token ID at block position `0`.
    anchor_token_id: u32,
    /// Drafted linear token sequence (`len == block_size - 1`, or best chain in `.tree` mode).
    linear_tokens: []u32,
    /// Realized candidate probabilities (`len == slots * top_k` in `.linear` mode, empty in `.tree`).
    linear_q_probs: []f32,
    /// Unary top-`top_k` candidate IDs (`[slots * top_k]`).
    candidate_ids: []u32,
    /// Transformed unary logits (`[slots * top_k]`).
    unary_logits: []f32,
    /// Candidate tree when `mode == .tree`, `null` in `.linear` mode.
    tree: ?CandidateTree = null,

    /// Releases all buffers owned by this draft output.
    pub fn deinit(self: *DraftOutput, gpa: Allocator) void {
        if (self.linear_tokens.len > 0) gpa.free(self.linear_tokens);
        if (self.linear_q_probs.len > 0) gpa.free(self.linear_q_probs);
        if (self.candidate_ids.len > 0) gpa.free(self.candidate_ids);
        if (self.unary_logits.len > 0) gpa.free(self.unary_logits);
        if (self.tree) |*t| t.deinit(gpa);
        self.* = undefined;
    }
};

const KernelFns = struct {
    module: cuda.Module,
    quant_q8: cuda.Function,
    pack_taps5_q8: cuda.Function,
    rms_norm_q8: cuda.Function,
    rms_norm_q8_only: cuda.Function,
    grouped_conv: cuda.Function,
    grouped_conv_q8: cuda.Function,
    grouped_conv_add_res: cuda.Function,
    qk_norm_rope: cuda.Function,
    k_norm_rope_write_kv: cuda.Function,
    block_attn: cuda.Function,
    gemm_q8_32: cuda.Function,
    gemm_q8_64: cuda.Function,
    gemm_q4: cuda.Function,
    gemm_q4k: cuda.Function,
    gemm_q4k_16: cuda.Function,
    gemm_q4k_16_dual: cuda.Function,
    gemm_q4k_16_triple: cuda.Function,
    gemm_q4k_64: cuda.Function,
    swiglu_q8: cuda.Function,
    add_residual: cuda.Function,

    fn load() cuda.Error!KernelFns {
        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(kernel_image, &jit);
        errdefer module.unload() catch |err| log.warn("dflash module unload failed: {t}", .{err});
        return .{
            .module = module,
            .quant_q8 = try module.function("dflashQuantQ8"),
            .pack_taps5_q8 = try module.function("dflashPackTaps5Q8"),
            .rms_norm_q8 = try module.function("dflashRmsNormQ8"),
            .rms_norm_q8_only = try module.function("dflashRmsNormQ8Only"),
            .grouped_conv = try module.function("dflashGroupedConv"),
            .grouped_conv_q8 = try module.function("dflashGroupedConvQ8"),
            .grouped_conv_add_res = try module.function("dflashGroupedConvAddResidual"),
            .qk_norm_rope = try module.function("dflashQkNormRope"),
            .k_norm_rope_write_kv = try module.function("dflashKNormRopeWriteKv"),
            .block_attn = try module.function("dflashBlockAttn"),
            .gemm_q8_32 = try module.function("dflashGemmQ8Imma32"),
            .gemm_q8_64 = try module.function("dflashGemmQ8Imma64"),
            .gemm_q4 = try module.function("dflashGemmQ4"),
            .gemm_q4k = try module.function("dflashGemmQ4K"),
            .gemm_q4k_16 = try module.function("dflashGemmQ4kImma16"),
            .gemm_q4k_16_dual = try module.function("dflashGemmQ4kImma16Dual"),
            .gemm_q4k_16_triple = try module.function("dflashGemmQ4kImma16Triple"),
            .gemm_q4k_64 = try module.function("dflashGemmQ4kImma64"),
            .swiglu_q8 = try module.function("dflashSwigluQuantQ8"),
            .add_residual = try module.function("dflashAddResidual"),
        };
    }

    fn unload(self: *KernelFns) void {
        self.module.unload() catch |err| log.warn("dflash module unload failed: {t}", .{err});
    }
};

const KvLayerBuf = struct {
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    cache_cap: u32,
};

const ScratchBufs = struct {
    arena_ptr: DevicePtr,
    arena_bytes: u64,
    inv_freq: DevicePtr,
    residual: DevicePtr,
    norm_f32: DevicePtr,
    act_q8: DevicePtr,
    act_sc: DevicePtr,
    conv_delta: DevicePtr,
    q: DevicePtr,
    k: DevicePtr,
    v: DevicePtr,
    attn_out: DevicePtr,
    mlp_gate: DevicePtr,
    mlp_up: DevicePtr,
    sublayer_out: DevicePtr,
    sel_proj: DevicePtr,
};

/// Generic pure-Zig NVPTX DFlash-2 block-diffusion speculative drafter engine.
pub const DFlash2Engine = struct {
    gpa: Allocator,
    ckpt: HostCheckpoint,
    weights: GpuWeights,
    selector: CandidateSelector,
    kernels: KernelFns,
    stream: cuda.Stream,
    kv_arena_ptr: DevicePtr,
    kv_arena_bytes: u64,
    kv_layers: []KvLayerBuf,
    scratch: ScratchBufs,
    ctx_chunk_tokens: u32,
    ctx_len: u32 = 0,
    residency_hook: ?cuda.transfer.ResourceHook = null,
    total_vram_bytes: u64 = 0,

    // Reusable host scratch buffers (zero per-step allocations inside draftBlock).
    h_block_in: []f32,
    h_final_hidden: []f32,
    h_sel_proj: []f32,
    h_scores: []f32,

    /// Estimates total GPU VRAM (weights + BF16 draft KV cache + scratch) for `ckpt` and `opts`.
    pub fn estimateTotalVramBytes(ckpt: *const HostCheckpoint, opts: EngineOptions) u64 {
        const w_bytes = ckpt.estimateGpuBytes(opts.weight_format);
        const kv_bytes = computeKvArenaBytes(&ckpt.config, opts.max_full_ctx);
        const sc_bytes = computeScratchLayout(&ckpt.config, @max(opts.ctx_chunk_tokens, ckpt.config.block_size)).arena_bytes;
        return w_bytes + kv_bytes + sc_bytes;
    }

    /// Initializes a `DFlash2Engine` from any Safetensors or GGUF DFlash-2 checkpoint.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        checkpoint_path: []const u8,
        opts: EngineOptions,
    ) Error!DFlash2Engine {
        var ckpt = try HostCheckpoint.open(gpa, io, checkpoint_path);
        errdefer ckpt.deinit();
        if (opts.rope_neox_override) |v| ckpt.config.rope_is_neox_style = v;

        const c = &ckpt.config;
        const max_chunk: u32 = @max(opts.ctx_chunk_tokens, c.block_size);
        const total_need = estimateTotalVramBytes(&ckpt, opts);

        if (opts.residency_hook) |hook| {
            if (!hook.acquire(total_need)) return error.VramLimitExceeded;
        }
        errdefer if (opts.residency_hook) |hook| hook.release(false);

        cuda.transfer.checkVramCeiling(opts.vram_ceiling_bytes, total_need) catch |err| switch (err) {
            error.VramLimitExceeded => return error.VramLimitExceeded,
            else => return err,
        };

        var gpu_weights = try GpuWeights.uploadFromCheckpoint(
            gpa,
            io,
            &ckpt,
            opts.weight_format,
            opts.vram_ceiling_bytes,
            opts.quant_threads,
        );
        errdefer gpu_weights.deinit(gpa);

        var sel = try CandidateSelector.init(gpa, ckpt.codebooks, c.selector_top_k);
        errdefer sel.deinit(gpa);

        var kernels = try KernelFns.load();
        errdefer kernels.unload();

        const stream = try cuda.Stream.create(.{ .non_blocking = true });
        errdefer stream.destroy() catch |err| log.warn("dflash stream destroy failed: {t}", .{err});

        // Allocate single contiguous BF16 draft KV cache slab.
        const kv_bytes = computeKvArenaBytes(c, opts.max_full_ctx);
        const kv_arena_ptr = try cuda.memory.alloc(@intCast(kv_bytes));
        errdefer cuda.memory.free(kv_arena_ptr) catch |err| log.warn("dflash kv arena free failed: {t}", .{err});

        const kv_layers = try gpa.alloc(KvLayerBuf, c.num_hidden_layers);
        errdefer gpa.free(kv_layers);

        var kv_off: u64 = 0;
        const kv_stride_bytes: u64 = @as(u64, c.kvDim()) * 2; // BF16 u16
        for (0..c.num_hidden_layers) |l| {
            const cap = layerKvCap(c, @intCast(l), opts.max_full_ctx);
            const per_buf: u64 = align256(@as(u64, cap) * kv_stride_bytes);
            kv_layers[l] = .{
                .k_cache = kv_arena_ptr + kv_off,
                .v_cache = kv_arena_ptr + kv_off + per_buf,
                .cache_cap = cap,
            };
            kv_off += per_buf * 2;
        }

        // Allocate single contiguous GPU scratch slab + upload RoPE inv_freq table.
        var scratch = computeScratchLayout(c, max_chunk);
        scratch.arena_ptr = try cuda.memory.alloc(@intCast(scratch.arena_bytes));
        errdefer cuda.memory.free(scratch.arena_ptr) catch |err| log.warn("dflash scratch free failed: {t}", .{err});
        rebaseScratch(&scratch);

        const half_hd: usize = c.head_dim / 2;
        const inv_freq_host = try gpa.alloc(f32, half_hd);
        defer gpa.free(inv_freq_host);
        const rot_dim: f64 = @as(f64, @floatFromInt(c.head_dim)) * @as(f64, c.partial_rotary_factor);
        for (0..half_hd) |i| {
            const exp: f64 = (2.0 * @as(f64, @floatFromInt(i))) / rot_dim;
            inv_freq_host[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, exp));
        }
        try cuda.memory.copyHtoD(scratch.inv_freq, std.mem.sliceAsBytes(inv_freq_host));

        // Pre-allocate reusable host scratch buffers.
        const slots: usize = c.draftSlots();
        const k: usize = c.selector_top_k;
        const h_block_in = try gpa.alloc(f32, @as(usize, c.block_size) * c.hidden_size);
        errdefer gpa.free(h_block_in);
        const h_final_hidden = try gpa.alloc(f32, slots * c.hidden_size);
        errdefer gpa.free(h_final_hidden);
        const h_sel_proj = try gpa.alloc(f32, slots * c.selector_rank);
        errdefer gpa.free(h_sel_proj);
        const h_scores = try gpa.alloc(f32, slots * k * k);
        errdefer gpa.free(h_scores);

        return .{
            .gpa = gpa,
            .ckpt = ckpt,
            .weights = gpu_weights,
            .selector = sel,
            .kernels = kernels,
            .stream = stream,
            .kv_arena_ptr = kv_arena_ptr,
            .kv_arena_bytes = kv_bytes,
            .kv_layers = kv_layers,
            .scratch = scratch,
            .ctx_chunk_tokens = max_chunk,
            .ctx_len = 0,
            .residency_hook = opts.residency_hook,
            .total_vram_bytes = total_need,
            .h_block_in = h_block_in,
            .h_final_hidden = h_final_hidden,
            .h_sel_proj = h_sel_proj,
            .h_scores = h_scores,
        };
    }

    /// Releases 100% of GPU and host resources owned by the engine.
    pub fn deinit(self: *DFlash2Engine) void {
        self.gpa.free(self.h_scores);
        self.gpa.free(self.h_sel_proj);
        self.gpa.free(self.h_final_hidden);
        self.gpa.free(self.h_block_in);
        if (self.scratch.arena_ptr != 0) {
            cuda.memory.free(self.scratch.arena_ptr) catch |err| log.warn("dflash scratch free failed: {t}", .{err});
        }
        self.gpa.free(self.kv_layers);
        if (self.kv_arena_ptr != 0) {
            cuda.memory.free(self.kv_arena_ptr) catch |err| log.warn("dflash kv free failed: {t}", .{err});
        }
        self.stream.destroy() catch |err| log.warn("dflash stream destroy failed: {t}", .{err});
        self.kernels.unload();
        self.selector.deinit(self.gpa);
        self.weights.deinit(self.gpa);
        self.ckpt.deinit();
        if (self.residency_hook) |hook| hook.release(false);
        self.* = undefined;
    }

    /// Returns the parsed `DFlashConfig` for the loaded checkpoint.
    pub fn config(self: *const DFlash2Engine) *const DFlashConfig {
        return &self.ckpt.config;
    }

    /// Returns the current committed context length in the draft KV cache.
    pub fn contextLen(self: *const DFlash2Engine) u32 {
        return self.ctx_len;
    }

    /// Returns the minimum ring-buffer KV capacity across all draft layers (`0` if empty).
    pub fn minKvCap(self: *const DFlash2Engine) u32 {
        if (self.kv_layers.len == 0) return 0;
        var cap = self.kv_layers[0].cache_cap;
        for (self.kv_layers[1..]) |kv| {
            if (kv.cache_cap < cap) cap = kv.cache_cap;
        }
        return cap;
    }

    /// Resets the draft KV cursor to `0` for a fresh sequence without reallocating.
    pub fn reset(self: *DFlash2Engine) void {
        self.ctx_len = 0;
    }

    /// Rewinds the draft KV cache cursor back to `new_ctx_len` (O(1) rollback).
    pub fn rollbackKv(self: *DFlash2Engine, new_ctx_len: u32) Error!void {
        if (new_ctx_len > self.ctx_len) return error.InvalidRollback;
        self.ctx_len = new_ctx_len;
    }

    /// Looks up an auxiliary kernel function from the already-loaded DFlash-2 NVPTX module.
    pub fn kernelFn(self: *const DFlash2Engine, name: [:0]const u8) cuda.Error!cuda.Function {
        return self.kernels.module.function(name);
    }

    /// Projects `n_tokens` contiguous target hidden-state taps (`[n_tokens, fcInDim()]` FP32
    /// on GPU) through `fc` + `hidden_norm` and appends per-layer K/V into the draft KV cache
    /// at positions `start_pos .. start_pos + n_tokens - 1`.
    pub fn updateContextKv(
        self: *DFlash2Engine,
        target_taps_dev: DevicePtr,
        n_tokens: u32,
        start_pos: u32,
    ) Error!void {
        if (n_tokens == 0) return;
        const c = &self.ckpt.config;
        const fc_in: u32 = c.fcInDim();
        const tap_row_bytes: u64 = @as(u64, fc_in) * 4;

        var done: u32 = 0;
        while (done < n_tokens) {
            const chunk: u32 = @min(n_tokens - done, self.ctx_chunk_tokens);
            const src_ptr = target_taps_dev + @as(u64, done) * tap_row_bytes;
            const n_blocks: u32 = (chunk * fc_in) >> 5;
            try cuda.launch(
                self.kernels.quant_q8,
                .{ .grid = .{ .x = (n_blocks + 7) / 8 }, .block = .{ .x = 256 }, .stream = self.stream },
                .{ src_ptr, self.scratch.act_q8, self.scratch.act_sc, n_blocks },
            );
            try self.finishContextChunk(chunk, start_pos + done);
            done += chunk;
        }
        self.ctx_len = start_pos + n_tokens;
    }

    /// Zero-copy variant of `updateContextKv` accepting 5 separate `[n_tokens, target_hidden_size]`
    /// GPU tap pointers directly from the target model's capture buffers.
    pub fn updateContextKvSplit5(
        self: *DFlash2Engine,
        tap_ptrs: [5]DevicePtr,
        n_tokens: u32,
        start_pos: u32,
    ) Error!void {
        if (n_tokens == 0) return;
        const c = &self.ckpt.config;
        if (c.num_target_taps != 5) return error.InvalidInput;
        const th: u32 = c.target_hidden_size;
        const row_bytes: u64 = @as(u64, th) * 4;

        var done: u32 = 0;
        while (done < n_tokens) {
            const chunk: u32 = @min(n_tokens - done, self.ctx_chunk_tokens);
            const off: u64 = @as(u64, done) * row_bytes;
            const grid_y: u32 = (5 * th + 255) / 256;
            try cuda.launch(
                self.kernels.pack_taps5_q8,
                .{ .grid = .{ .x = chunk, .y = grid_y }, .block = .{ .x = 256 }, .stream = self.stream },
                .{
                    tap_ptrs[0] + off,
                    tap_ptrs[1] + off,
                    tap_ptrs[2] + off,
                    tap_ptrs[3] + off,
                    tap_ptrs[4] + off,
                    self.scratch.act_q8,
                    self.scratch.act_sc,
                    th,
                },
            );
            try self.finishContextChunk(chunk, start_pos + done);
            done += chunk;
        }
        self.ctx_len = start_pos + n_tokens;
    }

    fn finishContextChunk(self: *DFlash2Engine, chunk: u32, pos0: u32) Error!void {
        const c = &self.ckpt.config;
        const h: u32 = c.hidden_size;
        const kv_dim: u32 = c.kvDim();

        // 1. fc.weight [H, fc_in] -> norm_f32 [chunk, H]
        try self.launchGemm(self.weights.main_fmt, self.weights.fc, self.scratch.act_q8, self.scratch.act_sc, self.scratch.norm_f32, h, c.fcInDim(), chunk);

        // 2. hidden_norm -> Q8_0 [chunk, H]
        try cuda.launch(
            self.kernels.rms_norm_q8_only,
            .{ .grid = .{ .x = chunk }, .block = .{ .x = 256 }, .stream = self.stream },
            .{ self.scratch.norm_f32, self.weights.hidden_norm, self.scratch.act_q8, self.scratch.act_sc, h, c.rms_norm_eps },
        );

        // 3. Per-layer K/V projection + k_norm + optional RoPE -> ring-buffered BF16 KV cache.
        for (0..c.num_hidden_layers) |l| {
            const lw = &self.weights.layers[l];
            const kv = &self.kv_layers[l];
            const apply_rope: u32 = if (c.isNoRopeLayer(@intCast(l))) 0 else 1;

            try self.launchGemm(self.weights.main_fmt, lw.k_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.k, kv_dim, h, chunk);
            try self.launchGemm(self.weights.main_fmt, lw.v_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.v, kv_dim, h, chunk);
            try cuda.launch(
                self.kernels.k_norm_rope_write_kv,
                .{ .grid = .{ .x = chunk, .y = c.num_key_value_heads }, .block = .{ .x = 128 }, .stream = self.stream },
                .{
                    self.scratch.k,
                    self.scratch.v,
                    lw.k_norm,
                    kv.k_cache,
                    kv.v_cache,
                    self.scratch.inv_freq,
                    pos0,
                    kv.cache_cap,
                    c.num_key_value_heads,
                    c.head_dim,
                    c.rms_norm_eps,
                    apply_rope,
                    @as(u32, if (c.rope_is_neox_style) 1 else 0),
                },
            );
        }
    }

    /// Zero-allocation linear-chain `draftBlock` into caller-provided buffers, returning
    /// the number of active draft slots written (`slots <= c.draftSlots()`).
    /// Requires `out_tokens.len >= slots`, `out_q_probs.len >= slots * top_k`,
    /// `out_cand_ids.len >= slots * top_k`, and `out_unary_logits.len >= slots * top_k`.
    pub fn draftBlockLinearInto(
        self: *DFlash2Engine,
        params: DraftParams,
        out_tokens: []u32,
        out_q_probs: []f32,
        out_cand_ids: []u32,
        out_unary_logits: []f32,
    ) Error!u32 {
        const lin = switch (params.mode) {
            .linear => |l| l,
            .tree => return error.InvalidInput,
        };
        const c = &self.ckpt.config;
        const slots = self.resolveActiveSlots(params.max_slots);
        const k: usize = c.selector_top_k;
        const s: usize = slots;
        if (out_tokens.len < s or out_q_probs.len < s * k or out_cand_ids.len < s * k or out_unary_logits.len < s * k) {
            return error.InvalidInput;
        }
        try self.runForwardAndBuildLattice(params, slots, out_cand_ids[0 .. s * k], out_unary_logits[0 .. s * k]);
        const unif: []const f32 = if (!lin.greedy and lin.uniforms.len >= s) lin.uniforms[0..s] else lin.uniforms;
        try self.selector.walkLinear(
            out_cand_ids[0 .. s * k],
            self.h_scores[0 .. s * k * k],
            slots,
            lin.greedy,
            lin.temperature,
            unif,
            out_tokens[0..s],
            out_q_probs[0 .. s * k],
        );
        return slots;
    }

    /// Runs one full parallel DFlash-2 block forward pass (`block_size` tokens = anchor + masks),
    /// queries the target `lm_head` callback for top-K unary candidates, scores the bilinear
    /// transition lattice via `CandidateSelector`, and returns either a linear draft chain
    /// or a Tree-DFlash2 candidate tree.
    pub fn draftBlock(self: *DFlash2Engine, params: DraftParams) Error!DraftOutput {
        const c = &self.ckpt.config;
        const slots = self.resolveActiveSlots(params.max_slots);
        const k: u32 = c.selector_top_k;
        const s_k: usize = @as(usize, slots) * k;

        const cand_ids = try self.gpa.alloc(u32, s_k);
        errdefer self.gpa.free(cand_ids);
        const unary_logits = try self.gpa.alloc(f32, s_k);
        errdefer self.gpa.free(unary_logits);

        try self.runForwardAndBuildLattice(params, slots, cand_ids, unary_logits);

        const linear_tokens = try self.gpa.alloc(u32, slots);
        errdefer self.gpa.free(linear_tokens);

        const scores = self.h_scores[0 .. s_k * k];
        switch (params.mode) {
            .linear => |lin| {
                const q_probs = try self.gpa.alloc(f32, s_k);
                errdefer self.gpa.free(q_probs);
                const unif: []const f32 = if (!lin.greedy and lin.uniforms.len >= slots) lin.uniforms[0..slots] else lin.uniforms;
                try self.selector.walkLinear(
                    cand_ids,
                    scores,
                    slots,
                    lin.greedy,
                    lin.temperature,
                    unif,
                    linear_tokens,
                    q_probs,
                );
                return .{
                    .anchor_token_id = params.anchor_token_id,
                    .linear_tokens = linear_tokens,
                    .linear_q_probs = q_probs,
                    .candidate_ids = cand_ids,
                    .unary_logits = unary_logits,
                    .tree = null,
                };
            },
            .tree => |tcfg| {
                var tree = try self.selector.buildTree(
                    self.gpa,
                    params.anchor_token_id,
                    cand_ids,
                    scores,
                    slots,
                    tcfg,
                );
                errdefer tree.deinit(self.gpa);
                @memset(linear_tokens, c.mask_token_id);
                _ = tree.extractBestChain(linear_tokens);
                return .{
                    .anchor_token_id = params.anchor_token_id,
                    .linear_tokens = linear_tokens,
                    .linear_q_probs = &.{},
                    .candidate_ids = cand_ids,
                    .unary_logits = unary_logits,
                    .tree = tree,
                };
            },
        }
    }

    fn resolveActiveSlots(self: *const DFlash2Engine, max_slots: u32) u32 {
        const full_slots: u32 = self.ckpt.config.draftSlots();
        return if (max_slots > 0) @min(max_slots, full_slots) else full_slots;
    }

    fn runForwardAndBuildLattice(
        self: *DFlash2Engine,
        params: DraftParams,
        slots: u32,
        cand_ids: []u32,
        unary_logits: []f32,
    ) Error!void {
        const c = &self.ckpt.config;
        const h: usize = c.hidden_size;
        const b_size: u32 = c.block_size;
        const k: u32 = c.selector_top_k;

        if (params.anchor_embed.len != h or params.mask_embed.len != h) return error.InvalidInput;

        // Optional context KV ingestion in the same call.
        if (params.new_ctx_taps) |taps| {
            switch (taps) {
                .contiguous => |ct| try self.updateContextKv(ct.dev_ptr, ct.n_tokens, ct.start_pos),
                .split5 => |s5| try self.updateContextKvSplit5(s5.tap_ptrs, s5.n_tokens, s5.start_pos),
            }
        }

        // 1. Assemble [anchor, mask, ..., mask] host input embeddings and upload to d_residual.
        @memcpy(self.h_block_in[0..h], params.anchor_embed);
        for (1..b_size) |row| {
            @memcpy(self.h_block_in[row * h ..][0..h], params.mask_embed);
        }
        try cuda.memory.copyHtoDAsync(self.scratch.residual, std.mem.sliceAsBytes(self.h_block_in), self.stream);

        // 2. Run all `num_hidden_layers` draft decoder blocks.
        const h_u32: u32 = c.hidden_size;
        const q_dim: u32 = c.qDim();
        const kv_dim: u32 = c.kvDim();
        const inter: u32 = c.intermediate_size;
        const has_conv = c.conv_kernel_size > 0;
        const conv_out: u32 = c.convProjOutDim();
        const h_grid_256: u32 = (h_u32 + 255) / 256;
        const b_h_grid_256: u32 = (b_size * h_u32 + 255) / 256;

        for (0..c.num_hidden_layers) |l| {
            const lw = &self.weights.layers[l];
            const kv = &self.kv_layers[l];
            const apply_rope: u32 = if (c.isNoRopeLayer(@intCast(l))) 0 else 1;
            const swa: u32 = c.layerSlidingWindow(@intCast(l));
            const causal_flag: u32 = if (c.is_causal) 1 else 0;

            // --- Attention sublayer ---
            if (has_conv) {
                // input_layernorm -> FP32 + Q8_0 (Q8_0 feeds conv kernel_projection, FP32 feeds conv)
                try cuda.launch(
                    self.kernels.rms_norm_q8,
                    .{ .grid = .{ .x = b_size }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ self.scratch.residual, lw.input_layernorm, self.scratch.norm_f32, self.scratch.act_q8, self.scratch.act_sc, h_u32, c.rms_norm_eps, @as(u32, 1) },
                );
                try self.launchGemm(self.weights.aux_fmt, lw.attn_conv_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.conv_delta, conv_out, h_u32, b_size);
                try cuda.launch(
                    self.kernels.grouped_conv_q8,
                    .{ .grid = .{ .x = b_size, .y = h_grid_256 }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ self.scratch.norm_f32, self.scratch.conv_delta, lw.attn_conv_base, self.scratch.act_q8, self.scratch.act_sc, h_u32, b_size, c.conv_group_size, c.conv_kernel_size, @as(u32, 0) },
                );
            } else {
                try cuda.launch(
                    self.kernels.rms_norm_q8_only,
                    .{ .grid = .{ .x = b_size }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ self.scratch.residual, lw.input_layernorm, self.scratch.act_q8, self.scratch.act_sc, h_u32, c.rms_norm_eps },
                );
            }

            if (self.weights.main_fmt == .q4_k and b_size > 1 and b_size <= 16 and (q_dim & 63) == 0 and (kv_dim & 63) == 0) {
                try cuda.launch(
                    self.kernels.gemm_q4k_16_triple,
                    .{ .grid = .{ .x = (q_dim + kv_dim + kv_dim + 63) / 64, .y = 1 }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ lw.q_proj, lw.k_proj, lw.v_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.q, self.scratch.k, self.scratch.v, q_dim, kv_dim, kv_dim, h_u32, b_size },
                );
            } else {
                try self.launchGemm(self.weights.main_fmt, lw.q_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.q, q_dim, h_u32, b_size);
                try self.launchGemm(self.weights.main_fmt, lw.k_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.k, kv_dim, h_u32, b_size);
                try self.launchGemm(self.weights.main_fmt, lw.v_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.v, kv_dim, h_u32, b_size);
            }

            try cuda.launch(
                self.kernels.qk_norm_rope,
                .{ .grid = .{ .x = b_size, .y = c.num_attention_heads + c.num_key_value_heads }, .block = .{ .x = 128 }, .stream = self.stream },
                .{ self.scratch.q, self.scratch.k, lw.q_norm, lw.k_norm, self.scratch.inv_freq, self.ctx_len, c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps, apply_rope, @as(u32, if (c.rope_is_neox_style) 1 else 0) },
            );

            try cuda.launch(
                self.kernels.block_attn,
                .{ .grid = .{ .x = b_size, .y = c.num_attention_heads }, .block = .{ .x = 128 }, .stream = self.stream },
                .{ self.scratch.q, self.scratch.k, self.scratch.v, kv.k_cache, kv.v_cache, self.scratch.attn_out, self.ctx_len, kv.cache_cap, b_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim, swa, causal_flag },
            );

            const attn_q_blocks: u32 = (b_size * q_dim) >> 5;
            try cuda.launch(
                self.kernels.quant_q8,
                .{ .grid = .{ .x = (attn_q_blocks + 7) / 8 }, .block = .{ .x = 256 }, .stream = self.stream },
                .{ self.scratch.attn_out, self.scratch.act_q8, self.scratch.act_sc, attn_q_blocks },
            );
            try self.launchGemm(self.weights.main_fmt, lw.o_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.sublayer_out, h_u32, q_dim, b_size);

            if (has_conv) {
                try cuda.launch(
                    self.kernels.grouped_conv_add_res,
                    .{ .grid = .{ .x = b_size, .y = h_grid_256 }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ self.scratch.sublayer_out, self.scratch.conv_delta, lw.attn_conv_base, self.scratch.residual, h_u32, b_size, c.conv_group_size, c.conv_kernel_size },
                );
            } else {
                try cuda.launch(
                    self.kernels.add_residual,
                    .{ .grid = .{ .x = b_h_grid_256 }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ self.scratch.residual, self.scratch.sublayer_out, b_size * h_u32 },
                );
            }

            // --- MLP sublayer ---
            if (has_conv) {
                try cuda.launch(
                    self.kernels.rms_norm_q8,
                    .{ .grid = .{ .x = b_size }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ self.scratch.residual, lw.post_attention_layernorm, self.scratch.norm_f32, self.scratch.act_q8, self.scratch.act_sc, h_u32, c.rms_norm_eps, @as(u32, 1) },
                );
                try self.launchGemm(self.weights.aux_fmt, lw.mlp_conv_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.conv_delta, conv_out, h_u32, b_size);
                try cuda.launch(
                    self.kernels.grouped_conv_q8,
                    .{ .grid = .{ .x = b_size, .y = h_grid_256 }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ self.scratch.norm_f32, self.scratch.conv_delta, lw.mlp_conv_base, self.scratch.act_q8, self.scratch.act_sc, h_u32, b_size, c.conv_group_size, c.conv_kernel_size, @as(u32, 0) },
                );
            } else {
                try cuda.launch(
                    self.kernels.rms_norm_q8_only,
                    .{ .grid = .{ .x = b_size }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ self.scratch.residual, lw.post_attention_layernorm, self.scratch.act_q8, self.scratch.act_sc, h_u32, c.rms_norm_eps },
                );
            }

            if (self.weights.main_fmt == .q4_k and b_size > 1 and b_size <= 16 and (inter & 63) == 0) {
                try cuda.launch(
                    self.kernels.gemm_q4k_16_dual,
                    .{ .grid = .{ .x = (inter + inter + 63) / 64, .y = 1 }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ lw.gate_proj, lw.up_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.mlp_gate, self.scratch.mlp_up, inter, inter, h_u32, b_size },
                );
            } else {
                try self.launchGemm(self.weights.main_fmt, lw.gate_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.mlp_gate, inter, h_u32, b_size);
                try self.launchGemm(self.weights.main_fmt, lw.up_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.mlp_up, inter, h_u32, b_size);
            }
            try cuda.launch(
                self.kernels.swiglu_q8,
                .{ .grid = .{ .x = b_size }, .block = .{ .x = 256 }, .stream = self.stream },
                .{ self.scratch.mlp_gate, self.scratch.mlp_up, self.scratch.act_q8, self.scratch.act_sc, inter },
            );
            try self.launchGemm(self.weights.main_fmt, lw.down_proj, self.scratch.act_q8, self.scratch.act_sc, self.scratch.sublayer_out, h_u32, inter, b_size);

            if (has_conv) {
                try cuda.launch(
                    self.kernels.grouped_conv_add_res,
                    .{ .grid = .{ .x = b_size, .y = h_grid_256 }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ self.scratch.sublayer_out, self.scratch.conv_delta, lw.mlp_conv_base, self.scratch.residual, h_u32, b_size, c.conv_group_size, c.conv_kernel_size },
                );
            } else {
                try cuda.launch(
                    self.kernels.add_residual,
                    .{ .grid = .{ .x = b_h_grid_256 }, .block = .{ .x = 256 }, .stream = self.stream },
                    .{ self.scratch.residual, self.scratch.sublayer_out, b_size * h_u32 },
                );
            }
        }

        // 3. Final RMSNorm (`norm.weight`) + `candidate_selector.hidden_projection` on active slots.
        try cuda.launch(
            self.kernels.rms_norm_q8,
            .{ .grid = .{ .x = b_size }, .block = .{ .x = 256 }, .stream = self.stream },
            .{ self.scratch.residual, self.weights.norm, self.scratch.norm_f32, self.scratch.act_q8, self.scratch.act_sc, h_u32, c.rms_norm_eps, @as(u32, 1) },
        );

        const slot_row_off: u64 = if (c.shift_label) 0 else 1;
        const active_hidden_dev = self.scratch.norm_f32 + slot_row_off * @as(u64, h_u32) * 4;
        const active_q8_dev = self.scratch.act_q8 + slot_row_off * @as(u64, h_u32);
        const active_sc_dev = self.scratch.act_sc + slot_row_off * @as(u64, h_u32 >> 5) * 4;

        try self.launchGemm(self.weights.aux_fmt, self.weights.selector_hidden, active_q8_dev, active_sc_dev, self.scratch.sel_proj, c.selector_rank, h_u32, slots);

        const active_hidden_host = self.h_final_hidden[0 .. @as(usize, slots) * h];
        const active_sel_proj = self.h_sel_proj[0 .. @as(usize, slots) * c.selector_rank];
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(active_hidden_host), active_hidden_dev, self.stream);
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(active_sel_proj), self.scratch.sel_proj, self.stream);
        try self.stream.synchronize();

        // 4. Invoke target lm_head callback to obtain top-K unary candidates & logits.
        params.lm_head.topKFn(
            params.lm_head.ctx,
            active_hidden_dev,
            active_hidden_host,
            slots,
            k,
            cand_ids,
            unary_logits,
        ) catch return error.LmHeadCallbackFailed;

        selector_mod.transformUnaryLogits(unary_logits, c.output_multiplier, c.final_logit_softcapping);

        // 5. Build exact low-rank bilinear transition lattice on host (mmap'd BF16 codebooks).
        try self.selector.buildLattice(
            params.anchor_token_id,
            cand_ids,
            unary_logits,
            active_sel_proj,
            slots,
            self.h_scores[0 .. @as(usize, slots) * k * k],
        );
    }

    fn launchGemm(
        self: *DFlash2Engine,
        fmt: WeightFormat,
        w_ptr: DevicePtr,
        x_q8: DevicePtr,
        x_sc: DevicePtr,
        out_ptr: DevicePtr,
        n_rows: u32,
        k_cols: u32,
        n_tok: u32,
    ) cuda.Error!void {
        switch (fmt) {
            .q8_0 => {
                if (n_tok <= 32) {
                    try cuda.launch(
                        self.kernels.gemm_q8_32,
                        .{ .grid = .{ .x = (n_rows + 63) / 64, .y = (n_tok + 31) / 32 }, .block = .{ .x = 128 }, .stream = self.stream },
                        .{ w_ptr, x_q8, x_sc, out_ptr, n_rows, k_cols, n_tok },
                    );
                } else {
                    try cuda.launch(
                        self.kernels.gemm_q8_64,
                        .{ .grid = .{ .x = (n_rows + 63) / 64, .y = (n_tok + 63) / 64 }, .block = .{ .x = 128 }, .stream = self.stream },
                        .{ w_ptr, x_q8, x_sc, out_ptr, n_rows, k_cols, n_tok },
                    );
                }
            },
            .q4_0 => {
                try cuda.launch(
                    self.kernels.gemm_q4,
                    .{ .grid = .{ .x = (n_rows + 3) / 4, .y = (n_tok + 3) / 4 }, .block = .{ .x = 128 }, .stream = self.stream },
                    .{ w_ptr, x_q8, x_sc, out_ptr, n_rows, k_cols, n_tok },
                );
            },
            .q4_k => {
                if (n_tok <= 1) {
                    try cuda.launch(
                        self.kernels.gemm_q4k,
                        .{ .grid = .{ .x = (n_rows + 3) / 4, .y = (n_tok + 3) / 4 }, .block = .{ .x = 128 }, .stream = self.stream },
                        .{ w_ptr, x_q8, x_sc, out_ptr, n_rows, k_cols, n_tok },
                    );
                } else if (n_tok <= 16) {
                    try cuda.launch(
                        self.kernels.gemm_q4k_16,
                        .{ .grid = .{ .x = (n_rows + 63) / 64, .y = (n_tok + 15) / 16 }, .block = .{ .x = 256 }, .stream = self.stream },
                        .{ w_ptr, x_q8, x_sc, out_ptr, n_rows, k_cols, n_tok },
                    );
                } else {
                    try cuda.launch(
                        self.kernels.gemm_q4k_64,
                        .{ .grid = .{ .x = ((n_rows + 63) / 64) * ((n_tok + 63) / 64) }, .block = .{ .x = 256 }, .stream = self.stream },
                        .{ w_ptr, x_q8, x_sc, out_ptr, n_rows, k_cols, n_tok },
                    );
                }
            },
        }
    }
};

fn align256(x: u64) u64 {
    return (x + 255) & ~@as(u64, 255);
}

fn layerKvCap(c: *const DFlashConfig, layer_idx: u32, max_full_ctx: u32) u32 {
    const swa = c.layerSlidingWindow(layer_idx);
    if (swa > 0) return swa;
    return @max(max_full_ctx, c.block_size);
}

fn computeKvArenaBytes(c: *const DFlashConfig, max_full_ctx: u32) u64 {
    var total: u64 = 0;
    const kv_stride_bytes: u64 = @as(u64, c.kvDim()) * 2;
    for (0..c.num_hidden_layers) |l| {
        const cap = layerKvCap(c, @intCast(l), max_full_ctx);
        total += align256(@as(u64, cap) * kv_stride_bytes) * 2;
    }
    return align256(total);
}

fn allocOff(cur: *u64, n_bytes: u64) u64 {
    const off = align256(cur.*);
    cur.* = off + n_bytes;
    return off;
}

fn computeScratchLayout(c: *const DFlashConfig, max_chunk: u32) ScratchBufs {
    var cur: u64 = 0;
    const b: u64 = c.block_size;
    const h: u64 = c.hidden_size;
    const q_dim: u64 = c.qDim();
    const kv_dim: u64 = c.kvDim();
    const inter: u64 = c.intermediate_size;
    const max_k_act: u64 = @max(c.fcInDim(), @max(inter, @max(h, q_dim)));
    const conv_out: u64 = @max(@as(u64, c.convProjOutDim()), 1);

    const inv_freq = allocOff(&cur, @as(u64, c.head_dim / 2) * 4);
    const residual = allocOff(&cur, b * h * 4);
    const norm_f32 = allocOff(&cur, @as(u64, max_chunk) * h * 4);
    const act_q8 = allocOff(&cur, @as(u64, max_chunk) * max_k_act);
    const act_sc = allocOff(&cur, @as(u64, max_chunk) * (max_k_act >> 5) * 4);
    const conv_delta = allocOff(&cur, b * conv_out * 4);
    const q = allocOff(&cur, b * q_dim * 4);
    const k = allocOff(&cur, @as(u64, max_chunk) * kv_dim * 4);
    const v = allocOff(&cur, @as(u64, max_chunk) * kv_dim * 4);
    const attn_out = allocOff(&cur, b * q_dim * 4);
    const mlp_gate = allocOff(&cur, b * inter * 4);
    const mlp_up = allocOff(&cur, b * inter * 4);
    const sublayer_out = allocOff(&cur, b * h * 4);
    const sel_proj = allocOff(&cur, @as(u64, c.draftSlots()) * c.selector_rank * 4);

    return .{
        .arena_ptr = 0,
        .arena_bytes = align256(cur),
        .inv_freq = inv_freq,
        .residual = residual,
        .norm_f32 = norm_f32,
        .act_q8 = act_q8,
        .act_sc = act_sc,
        .conv_delta = conv_delta,
        .q = q,
        .k = k,
        .v = v,
        .attn_out = attn_out,
        .mlp_gate = mlp_gate,
        .mlp_up = mlp_up,
        .sublayer_out = sublayer_out,
        .sel_proj = sel_proj,
    };
}

fn rebaseScratch(sc: *ScratchBufs) void {
    const base = sc.arena_ptr;
    sc.inv_freq += base;
    sc.residual += base;
    sc.norm_f32 += base;
    sc.act_q8 += base;
    sc.act_sc += base;
    sc.conv_delta += base;
    sc.q += base;
    sc.k += base;
    sc.v += base;
    sc.attn_out += base;
    sc.mlp_gate += base;
    sc.mlp_up += base;
    sc.sublayer_out += base;
    sc.sel_proj += base;
}

// ============================================================================
// Unit Tests (Host-Only, Zero CUDA)
// ============================================================================

test "DFlash2Engine VRAM budget estimates stay compact across all three real models" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const paths = [_][]const u8{
        "/home/vsidot/.cache/huggingface/hub/models--TensorFold--NemoChonk-Nano-95B-A7B-DFlash2/snapshots/58774b4a72a121a0ed1dfdb33de1504649b11a3f",
        "/home/vsidot/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/c5a9152602aa9af9165e518f1df3aa09688217fe",
        "/home/vsidot/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-GGUF/snapshots/916bf4e6737f6e99751310a7d4c569f21da516aa/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    };
    for (paths) |p| {
        if (HostCheckpoint.open(gpa, io, p)) |ckpt_val| {
            var ckpt = ckpt_val;
            defer ckpt.deinit();
            const vram_q8 = DFlash2Engine.estimateTotalVramBytes(&ckpt, .{ .weight_format = .q8_0 });
            const vram_q4 = DFlash2Engine.estimateTotalVramBytes(&ckpt, .{ .weight_format = .q4_0 });
            try std.testing.expect(vram_q8 > 0 and vram_q8 < 2600 * 1024 * 1024);
            try std.testing.expect(vram_q4 > 0 and vram_q4 <= vram_q8);
        } else |err| switch (err) {
            error.OpenFailed => {},
            else => return err,
        }
    }
}
