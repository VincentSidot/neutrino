//! Pure-Zig NVPTX local RAG engine for `Qwen3-Embedding-0.6B` and
//! `Qwen3-Reranker-0.6B` (`#145`).
//!
//! Architecture & VRAM policy:
//! - **0 MiB VRAM and 0 MiB pinned RAM at rest**: `open()` mmaps
//!   `model.safetensors`, loads the HuggingFace BPE tokenizer + `config.json`,
//!   and pre-decodes only the 2 reranker vocab rows (`yes`/`no`, 8 KiB).
//! - **On-demand `Q8_0` residency under `VramArbiter`**: quantizes the 28 dense
//!   `Qwen3-0.6B` Transformer layers (`BF16 -> Q8_0`, `~468 MiB`) in parallel
//!   via `weights.safetensors_loader.QuantPool` (`#127`) and runs packed-batch
//!   `IMMA.16832` INT8 Tensor Core GEMMs + exact FP32 causal GQA attention.
//! - **Zero-VRAM `embed_tokens`**: the `310 MiB` embedding table stays cold in
//!   read-only `mmap`; only the active batch tokens are gathered on CPU and
//!   uploaded per request.
//! - **Zero-leak eviction**: `evict()` / `evictCallback()` frees 100% of GPU
//!   buffers back to `0.00 MiB` on TTL expiry or VRAM pressure.

const std = @import("std");
const log = std.log.scoped(.rag);
const cuda = @import("cuda");
const weights = @import("weights");
const tokenizer = @import("tokenizer");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsLoader = weights.safetensors_loader.SafetensorsLoader;
const QuantPool = weights.safetensors_loader.QuantPool;

/// Hard default card-wide VRAM ceiling (`22 GiB`, `AGENTS.md`).
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;

/// Unified host-level VRAM residency callback (`cuda.transfer.ResourceHook`).
pub const ResidencyHook = cuda.transfer.ResourceHook;

/// Default maximum packed tokens processed in one GPU forward chunk.
pub const default_max_batch_tokens: u32 = 4096;

/// Default maximum tokens per individual input document/query (left-safe truncation).
pub const default_max_seq_len: u32 = 2048;

/// Official Qwen3-Reranker-0.6B default instruction string.
pub const default_rerank_instruction =
    "Given a web search query, retrieve relevant passages that answer the query";

const rerank_prefix =
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
const rerank_suffix =
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// Errors returned by `Qwen3RagEngine`.
pub const Error = error{
    InvalidConfig,
    InvalidInput,
    UnsupportedArchitecture,
    TokenOutOfRange,
    VramLimitExceeded,
    OutOfMemory,
} || cuda.Error || weights.safetensors_loader.Error || tokenizer.Error;

/// Parsed `Qwen3` dense model hyperparameters from `config.json`.
pub const ModelConfig = struct {
    hidden_size: u32 = 1024,
    intermediate_size: u32 = 3072,
    num_hidden_layers: u32 = 28,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 8,
    head_dim: u32 = 128,
    vocab_size: u32 = 151669,
    max_position_embeddings: u32 = 32768,
    rms_norm_eps: f32 = 1.0e-6,
    rope_theta: f64 = 1_000_000.0,
    eos_token_id: u32 = 151645,
    yes_token_id: u32 = 9693,
    no_token_id: u32 = 2152,

    /// Query projection output width (`num_attention_heads * head_dim`).
    pub fn qDim(self: ModelConfig) u32 {
        return self.num_attention_heads * self.head_dim;
    }

    /// Key/Value projection output width (`num_key_value_heads * head_dim`).
    pub fn kvDim(self: ModelConfig) u32 {
        return self.num_key_value_heads * self.head_dim;
    }
};

/// Result of one batched `embedTexts` call.
pub const EmbedResult = struct {
    /// Row-major L2-normalized embeddings `[n_texts, dim]`.
    vectors: []f32,
    /// Number of input texts.
    n_texts: usize,
    /// Output vector dimension (`<= hidden_size`, optionally MRL-truncated).
    dim: u32,
    /// Total tokens encoded across all inputs.
    total_tokens: u64,
    /// End-to-end wall latency in milliseconds.
    elapsed_ms: f64,

    /// Frees owned embedding buffer.
    pub fn deinit(self: *EmbedResult, gpa: Allocator) void {
        if (self.vectors.len > 0) gpa.free(self.vectors);
        self.* = undefined;
    }
};

/// Single scored document returned by `rerank`.
pub const RerankItem = struct {
    /// Original 0-based index into the caller's `documents` slice.
    index: usize,
    /// Calibrated relevance probability `sigmoid(logit_yes - logit_no)` in `[0, 1]`.
    relevance_score: f32,
    /// Raw `"yes"` logit from the final token hidden state.
    logit_yes: f32,
    /// Raw `"no"` logit from the final token hidden state.
    logit_no: f32,
};

/// Result of one batched `rerank` call.
pub const RerankResult = struct {
    /// Ranked items sorted descending by `relevance_score`.
    items: []RerankItem,
    /// Total tokens processed across all `(query, document)` pairs.
    total_tokens: u64,
    /// End-to-end wall latency in milliseconds.
    elapsed_ms: f64,

    /// Frees owned result slice.
    pub fn deinit(self: *RerankResult, gpa: Allocator) void {
        if (self.items.len > 0) gpa.free(self.items);
        self.* = undefined;
    }
};

const KernelFns = struct {
    module: cuda.Module,
    rms_norm_q8: cuda.Function,
    quant_q8: cuda.Function,
    gemm_q8_32: cuda.Function,
    gemm_q8_64: cuda.Function,
    qk_norm_rope: cuda.Function,
    causal_gqa: cuda.Function,
    swiglu_q8: cuda.Function,
    add_residual: cuda.Function,
    final_norm_pool: cuda.Function,

    fn load(kernel_image: [:0]const u8) cuda.Error!KernelFns {
        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(kernel_image, &jit);
        errdefer module.unload() catch |err| log.warn("rag module unload failed: {t}", .{err});
        return .{
            .module = module,
            .rms_norm_q8 = try module.function("ragRmsNormQ8"),
            .quant_q8 = try module.function("ragQuantQ8"),
            .gemm_q8_32 = try module.function("ragGemmQ8Imma32"),
            .gemm_q8_64 = try module.function("ragGemmQ8Imma64"),
            .qk_norm_rope = try module.function("ragQkNormRopePacked"),
            .causal_gqa = try module.function("ragCausalGqaPacked"),
            .swiglu_q8 = try module.function("ragSwigluQuantQ8"),
            .add_residual = try module.function("ragAddResidual"),
            .final_norm_pool = try module.function("ragFinalNormPool"),
        };
    }

    fn unload(self: *KernelFns) void {
        self.module.unload() catch |err| log.warn("rag module unload failed: {t}", .{err});
    }
};

const LayerOffsets = struct {
    in_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    q_proj: u64,
    k_proj: u64,
    v_proj: u64,
    o_proj: u64,
    gate_proj: u64,
    up_proj: u64,
    down_proj: u64,
};

const WeightsLayout = struct {
    layers: []LayerOffsets,
    final_norm: u64,
    inv_freq: u64,
    total_bytes: u64,

    fn init(gpa: Allocator, cfg: ModelConfig) Allocator.Error!WeightsLayout {
        const layers = try gpa.alloc(LayerOffsets, cfg.num_hidden_layers);
        errdefer gpa.free(layers);

        const h: u64 = cfg.hidden_size;
        const inter: u64 = cfg.intermediate_size;
        const qd: u64 = cfg.qDim();
        const kvd: u64 = cfg.kvDim();
        const hd: u64 = cfg.head_dim;

        const q_proj_bytes: u64 = qd * weights.safetensors_loader.q8RowBytes(h);
        const k_proj_bytes: u64 = kvd * weights.safetensors_loader.q8RowBytes(h);
        const v_proj_bytes: u64 = kvd * weights.safetensors_loader.q8RowBytes(h);
        const o_proj_bytes: u64 = h * weights.safetensors_loader.q8RowBytes(qd);
        const gate_bytes: u64 = inter * weights.safetensors_loader.q8RowBytes(h);
        const up_bytes: u64 = inter * weights.safetensors_loader.q8RowBytes(h);
        const down_bytes: u64 = h * weights.safetensors_loader.q8RowBytes(inter);
        const norm_h_bytes: u64 = h * @sizeOf(f32);
        const norm_hd_bytes: u64 = hd * @sizeOf(f32);

        var off: u64 = 0;
        for (layers) |*ly| {
            ly.in_norm = alignUp(off, 256);
            off = ly.in_norm + norm_h_bytes;
            ly.post_norm = alignUp(off, 256);
            off = ly.post_norm + norm_h_bytes;
            ly.q_norm = alignUp(off, 256);
            off = ly.q_norm + norm_hd_bytes;
            ly.k_norm = alignUp(off, 256);
            off = ly.k_norm + norm_hd_bytes;
            ly.q_proj = alignUp(off, 256);
            off = ly.q_proj + q_proj_bytes;
            ly.k_proj = alignUp(off, 256);
            off = ly.k_proj + k_proj_bytes;
            ly.v_proj = alignUp(off, 256);
            off = ly.v_proj + v_proj_bytes;
            ly.o_proj = alignUp(off, 256);
            off = ly.o_proj + o_proj_bytes;
            ly.gate_proj = alignUp(off, 256);
            off = ly.gate_proj + gate_bytes;
            ly.up_proj = alignUp(off, 256);
            off = ly.up_proj + up_bytes;
            ly.down_proj = alignUp(off, 256);
            off = ly.down_proj + down_bytes;
        }
        const final_norm = alignUp(off, 256);
        off = final_norm + norm_h_bytes;
        const inv_freq = alignUp(off, 256);
        off = inv_freq + (hd / 2) * @sizeOf(f32);

        return .{
            .layers = layers,
            .final_norm = final_norm,
            .inv_freq = inv_freq,
            .total_bytes = alignUp(off, 256),
        };
    }

    fn deinit(self: *WeightsLayout, gpa: Allocator) void {
        gpa.free(self.layers);
        self.* = undefined;
    }
};

const ScratchLayout = struct {
    off_x: u64,
    off_q: u64,
    off_k: u64,
    off_v: u64,
    off_ao: u64,
    off_gate: u64,
    off_up: u64,
    off_proj: u64,
    off_xq: u64,
    off_xs: u64,
    off_pos_ids: u64,
    off_seq_offsets: u64,
    off_tok_to_seq: u64,
    off_last_tok: u64,
    off_pooled: u64,
    total_bytes: u64,

    fn init(cfg: ModelConfig, cap_tok: u32, cap_batch: u32) ScratchLayout {
        const t: u64 = cap_tok;
        const b: u64 = cap_batch;
        const h: u64 = cfg.hidden_size;
        const inter: u64 = cfg.intermediate_size;
        const qd: u64 = cfg.qDim();
        const kvd: u64 = cfg.kvDim();
        const max_act_dim: u64 = @max(h, @max(qd, inter));

        var off: u64 = 0;
        const off_x = alignUp(off, 256);
        off = off_x + t * h * @sizeOf(f32);
        const off_q = alignUp(off, 256);
        off = off_q + t * qd * @sizeOf(f32);
        const off_k = alignUp(off, 256);
        off = off_k + t * kvd * @sizeOf(f32);
        const off_v = alignUp(off, 256);
        off = off_v + t * kvd * @sizeOf(f32);
        const off_ao = alignUp(off, 256);
        off = off_ao + t * qd * @sizeOf(f32);
        const off_gate = alignUp(off, 256);
        off = off_gate + t * inter * @sizeOf(f32);
        const off_up = alignUp(off, 256);
        off = off_up + t * inter * @sizeOf(f32);
        const off_proj = alignUp(off, 256);
        off = off_proj + t * h * @sizeOf(f32);
        const off_xq = alignUp(off, 256);
        off = off_xq + t * max_act_dim;
        const off_xs = alignUp(off, 256);
        off = off_xs + t * (max_act_dim / 32) * @sizeOf(f32);
        const off_pos_ids = alignUp(off, 256);
        off = off_pos_ids + t * @sizeOf(u32);
        const off_seq_offsets = alignUp(off, 256);
        off = off_seq_offsets + (b + 1) * @sizeOf(u32);
        const off_tok_to_seq = alignUp(off, 256);
        off = off_tok_to_seq + t * @sizeOf(u32);
        const off_last_tok = alignUp(off, 256);
        off = off_last_tok + b * @sizeOf(u32);
        const off_pooled = alignUp(off, 256);
        off = off_pooled + b * h * @sizeOf(f32);

        return .{
            .off_x = off_x,
            .off_q = off_q,
            .off_k = off_k,
            .off_v = off_v,
            .off_ao = off_ao,
            .off_gate = off_gate,
            .off_up = off_up,
            .off_proj = off_proj,
            .off_xq = off_xq,
            .off_xs = off_xs,
            .off_pos_ids = off_pos_ids,
            .off_seq_offsets = off_seq_offsets,
            .off_tok_to_seq = off_tok_to_seq,
            .off_last_tok = off_last_tok,
            .off_pooled = off_pooled,
            .total_bytes = alignUp(off, 256),
        };
    }
};

fn alignUp(v: u64, a: u64) u64 {
    return std.mem.alignForward(u64, v, a);
}

/// Pure-Zig NVPTX `Qwen3-0.6B` RAG engine supporting both Embedding & Reranking
/// (`0 MiB` VRAM at rest under `VramArbiter`).
pub const Qwen3RagEngine = struct {
    gpa: Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    model_id: []u8,
    cfg: ModelConfig,
    tensor_prefix: []const u8,
    loader: SafetensorsLoader,
    tok: tokenizer.Tokenizer,
    embed_raw: []const u8,
    embed_dtype: weights.safetensors.DType,
    w_yes: []f32,
    w_no: []f32,
    layout: WeightsLayout,
    kernel_image: [:0]const u8,
    cuda_ctx: ?cuda.Context = null,
    fns: ?KernelFns = null,
    weights_dev: ?DevicePtr = null,
    scratch_dev: ?DevicePtr = null,
    scratch_cap_tok: u32 = 0,
    scratch_cap_batch: u32 = 0,
    scratch_bytes: u64 = 0,

    /// Total GPU VRAM bytes required for quantized weights (`~468 MiB` for Qwen3-0.6B).
    weights_bytes: u64,
    /// Keep quantized weights warm in VRAM across calls (`true` when `VramArbiter` TTL > 0).
    keep_warm_in_vram: bool = false,
    /// Hard card-wide VRAM safety ceiling (`22 GiB`).
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,
    /// Optional `VramArbiter` residency lease callback.
    residency_hook: ?ResidencyHook = null,

    /// Opens a `Qwen3-Embedding-0.6B` or `Qwen3-Reranker-0.6B` directory (`0 MiB` VRAM at rest).
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        model_dir: []const u8,
        kernel_image: [:0]const u8,
    ) Error!Qwen3RagEngine {
        const cfg = try loadModelConfig(gpa, io, model_dir);
        if (cfg.head_dim != 128 or (cfg.hidden_size % 64) != 0 or (cfg.intermediate_size % 64) != 0) {
            return error.UnsupportedArchitecture;
        }
        if (cfg.num_key_value_heads == 0 or (cfg.num_attention_heads % cfg.num_key_value_heads) != 0) {
            return error.UnsupportedArchitecture;
        }

        var loader = try SafetensorsLoader.open(gpa, io, model_dir);
        errdefer loader.deinit();

        const tensor_prefix: []const u8 = if (loader.contains("model.norm.weight"))
            "model."
        else if (loader.contains("norm.weight"))
            ""
        else
            return error.InvalidConfig;

        var embed_name_buf: [64]u8 = undefined;
        const embed_name = std.mem.print(&embed_name_buf, "{s}embed_tokens.weight", .{tensor_prefix}) catch return error.InvalidConfig;
        const embed_slice = try loader.getTensor(embed_name);
        if (embed_slice.info.dtype != .bf16 and embed_slice.info.dtype != .f16 and embed_slice.info.dtype != .f32) {
            return error.UnsupportedDType;
        }

        var tok = try tokenizer.Tokenizer.fromHfDir(gpa, io, model_dir);
        errdefer tok.deinit();

        const w_yes = try gpa.alloc(f32, cfg.hidden_size);
        errdefer gpa.free(w_yes);
        const w_no = try gpa.alloc(f32, cfg.hidden_size);
        errdefer gpa.free(w_no);
        decodeEmbedRow(embed_slice.bytes, embed_slice.info.dtype, cfg.hidden_size, cfg.yes_token_id, w_yes);
        decodeEmbedRow(embed_slice.bytes, embed_slice.info.dtype, cfg.hidden_size, cfg.no_token_id, w_no);

        var layout = try WeightsLayout.init(gpa, cfg);
        errdefer layout.deinit(gpa);

        const base = std.Io.Dir.path.basename(std.mem.trimEnd(u8, model_dir, "/"));
        const model_id = try gpa.dupe(u8, if (base.len > 0) base else "qwen3-rag");
        errdefer gpa.free(model_id);

        const cuda_ctx = cuda.Context.current() catch null;

        return .{
            .gpa = gpa,
            .io = io,
            .model_id = model_id,
            .cfg = cfg,
            .tensor_prefix = tensor_prefix,
            .loader = loader,
            .tok = tok,
            .embed_raw = embed_slice.bytes,
            .embed_dtype = embed_slice.info.dtype,
            .w_yes = w_yes,
            .w_no = w_no,
            .layout = layout,
            .kernel_image = kernel_image,
            .cuda_ctx = cuda_ctx,
            .weights_bytes = layout.total_bytes,
        };
    }

    /// Frees all GPU and host resources.
    pub fn deinit(self: *Qwen3RagEngine) void {
        self.evictGpu();
        self.layout.deinit(self.gpa);
        self.gpa.free(self.w_yes);
        self.gpa.free(self.w_no);
        self.tok.deinit();
        self.loader.deinit();
        self.gpa.free(self.model_id);
        self.* = undefined;
    }

    /// Returns current GPU VRAM bytes held by this engine (`0` when evicted).
    pub fn residentVramBytes(self: *const Qwen3RagEngine) u64 {
        const wb: u64 = if (self.weights_dev != null) self.weights_bytes else 0;
        const sb: u64 = if (self.scratch_dev != null) self.scratch_bytes else 0;
        return wb + sb;
    }

    /// Evicts all GPU buffers (`0.00 MiB` VRAM at rest). Safe to call repeatedly.
    pub fn evictGpu(self: *Qwen3RagEngine) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.evictGpuLocked();
    }

    /// `VramArbiter` eviction callback (`EvictFn`).
    pub fn evictCallback(ctx: *anyopaque) void {
        const self: *Qwen3RagEngine = @ptrCast(@alignCast(ctx));
        self.evictGpu();
    }

    fn evictGpuLocked(self: *Qwen3RagEngine) void {
        if (self.weights_dev == null and self.scratch_dev == null and self.fns == null) return;
        if (self.cuda_ctx) |c| {
            c.setCurrent() catch |err| log.warn("rag evict setCurrent failed: {t}", .{err});
        }
        if (self.scratch_dev) |p| {
            cuda.memory.free(p) catch |err| log.warn("rag scratch free failed: {t}", .{err});
            self.scratch_dev = null;
            self.scratch_cap_tok = 0;
            self.scratch_cap_batch = 0;
            self.scratch_bytes = 0;
        }
        if (self.weights_dev) |p| {
            cuda.memory.free(p) catch |err| log.warn("rag weights free failed: {t}", .{err});
            self.weights_dev = null;
        }
        if (self.fns) |*f| {
            f.unload();
            self.fns = null;
        }
    }

    /// Embeds a batch of strings into L2-normalized vectors (`[texts.len, out_dim]`).
    /// If `dimensions` is provided (`1..hidden_size`), applies Matryoshka truncation + re-normalization.
    pub fn embedTexts(
        self: *Qwen3RagEngine,
        gpa: Allocator,
        texts: []const []const u8,
        dimensions: ?u32,
    ) Error!EmbedResult {
        if (texts.len == 0) return error.InvalidInput;
        const out_dim: u32 = if (dimensions) |d| blk: {
            if (d == 0 or d > self.cfg.hidden_size) return error.InvalidInput;
            break :blk d;
        } else self.cfg.hidden_size;

        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;

        // 1. Tokenize all inputs on CPU (appending Qwen3-Embedding EOS token for last-token pooling).
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const ra = arena.allocator();

        const seqs = try ra.alloc([]const u32, texts.len);
        var total_tokens: u64 = 0;
        for (texts, 0..) |txt, i| {
            const raw_ids = try self.tok.encode(ra, txt, false);
            const keep = @min(raw_ids.len, default_max_seq_len - 1);
            const with_eos = try ra.alloc(u32, keep + 1);
            if (keep > 0) @memcpy(with_eos[0..keep], raw_ids[0..keep]);
            with_eos[keep] = self.cfg.eos_token_id;
            seqs[i] = with_eos;
            total_tokens += with_eos.len;
        }

        // 2. Run packed batched forward pass on GPU under VramArbiter lease.
        const raw_vecs = try self.forwardTokenBatches(gpa, seqs, true);
        defer if (out_dim != self.cfg.hidden_size) gpa.free(raw_vecs);

        var final_vecs = raw_vecs;
        if (out_dim != self.cfg.hidden_size) {
            final_vecs = try gpa.alloc(f32, texts.len * out_dim);
            errdefer gpa.free(final_vecs);
            for (0..texts.len) |i| {
                const src = raw_vecs[i * self.cfg.hidden_size ..][0..out_dim];
                const dst = final_vecs[i * out_dim ..][0..out_dim];
                var l2: f64 = 0.0;
                for (src) |v| l2 += @as(f64, v) * @as(f64, v);
                const inv: f32 = if (l2 > 1.0e-24) @floatCast(1.0 / @sqrt(l2)) else 0.0;
                for (0..out_dim) |c| dst[c] = src[c] * inv;
            }
        }

        const t1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        return .{
            .vectors = final_vecs,
            .n_texts = texts.len,
            .dim = out_dim,
            .total_tokens = total_tokens,
            .elapsed_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0,
        };
    }

    /// Directly embeds pre-tokenized sequences (exact parity testing against PyTorch token IDs).
    pub fn embedTokenSeqs(
        self: *Qwen3RagEngine,
        gpa: Allocator,
        seqs: []const []const u32,
    ) Error![]f32 {
        return self.forwardTokenBatches(gpa, seqs, true);
    }

    /// Reranks `documents` against `query` using the Qwen3-Reranker `"yes"`/`"no"` logit score.
    pub fn rerank(
        self: *Qwen3RagEngine,
        gpa: Allocator,
        query: []const u8,
        documents: []const []const u8,
        instruction: ?[]const u8,
        top_n: ?usize,
    ) Error!RerankResult {
        if (query.len == 0 or documents.len == 0) return error.InvalidInput;
        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        const instr = if (instruction) |ins| (if (ins.len > 0) ins else default_rerank_instruction) else default_rerank_instruction;

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const ra = arena.allocator();

        const prefix_ids = try self.tok.encode(ra, rerank_prefix, true);
        const suffix_ids = try self.tok.encode(ra, rerank_suffix, true);

        const overhead = prefix_ids.len + suffix_ids.len;
        const max_body_toks: usize = if (overhead < default_max_seq_len) default_max_seq_len - overhead else 64;

        const seqs = try ra.alloc([]const u32, documents.len);
        var total_tokens: u64 = 0;
        for (documents, 0..) |doc, i| {
            // Format full user body before BPE encoding so whitespace/punctuation boundaries
            // match HuggingFace AutoTokenizer bit-for-bit.
            const body_str = try ra.print("<Instruct>: {s}\n<Query>: {s}\n<Document>: {s}", .{ instr, query, doc });
            const body_ids = try self.tok.encode(ra, body_str, false);
            const keep_body = @min(body_ids.len, max_body_toks);
            const full = try ra.alloc(u32, overhead + keep_body);
            var pos: usize = 0;
            @memcpy(full[pos .. pos + prefix_ids.len], prefix_ids);
            pos += prefix_ids.len;
            if (keep_body > 0) {
                @memcpy(full[pos .. pos + keep_body], body_ids[0..keep_body]);
                pos += keep_body;
            }
            @memcpy(full[pos .. pos + suffix_ids.len], suffix_ids);
            seqs[i] = full;
            total_tokens += full.len;
        }

        const hidden = try self.forwardTokenBatches(gpa, seqs, false);
        defer gpa.free(hidden);

        const items = try gpa.alloc(RerankItem, documents.len);
        errdefer gpa.free(items);
        for (0..documents.len) |i| {
            const h_row = hidden[i * self.cfg.hidden_size ..][0..self.cfg.hidden_size];
            const l_yes = dotF64(h_row, self.w_yes);
            const l_no = dotF64(h_row, self.w_no);
            const diff = l_yes - l_no;
            const score: f32 = @floatCast(1.0 / (1.0 + @exp(-diff)));
            items[i] = .{
                .index = i,
                .relevance_score = score,
                .logit_yes = @floatCast(l_yes),
                .logit_no = @floatCast(l_no),
            };
        }

        // Sort descending by relevance_score (tie-break by original index ascending).
        std.mem.sort(RerankItem, items, {}, struct {
            fn lessThan(_: void, a: RerankItem, b: RerankItem) bool {
                if (a.relevance_score != b.relevance_score) return a.relevance_score > b.relevance_score;
                return a.index < b.index;
            }
        }.lessThan);

        var final_items = items;
        if (top_n) |k| {
            if (k < items.len) {
                final_items = try gpa.alloc(RerankItem, k);
                @memcpy(final_items, items[0..k]);
                gpa.free(items);
            }
        }

        const t1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        return .{
            .items = final_items,
            .total_tokens = total_tokens,
            .elapsed_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0,
        };
    }

    /// Directly scores pre-tokenized rerank sequences (exact parity testing against PyTorch).
    pub fn rerankTokenSeqs(
        self: *Qwen3RagEngine,
        gpa: Allocator,
        seqs: []const []const u32,
    ) Error![]RerankItem {
        const hidden = try self.forwardTokenBatches(gpa, seqs, false);
        defer gpa.free(hidden);

        const items = try gpa.alloc(RerankItem, seqs.len);
        errdefer gpa.free(items);
        for (0..seqs.len) |i| {
            const h_row = hidden[i * self.cfg.hidden_size ..][0..self.cfg.hidden_size];
            const l_yes = dotF64(h_row, self.w_yes);
            const l_no = dotF64(h_row, self.w_no);
            const score: f32 = @floatCast(1.0 / (1.0 + @exp(-(l_yes - l_no))));
            items[i] = .{
                .index = i,
                .relevance_score = score,
                .logit_yes = @floatCast(l_yes),
                .logit_no = @floatCast(l_no),
            };
        }
        return items;
    }

    fn forwardTokenBatches(
        self: *Qwen3RagEngine,
        gpa: Allocator,
        seqs: []const []const u32,
        normalize_l2: bool,
    ) Error![]f32 {
        if (seqs.len == 0) return error.InvalidInput;
        const h = self.cfg.hidden_size;
        const out = try gpa.alloc(f32, seqs.len * h);
        errdefer gpa.free(out);

        // Compute max chunk scratch size needed for lease planning (pure CPU, no lock).
        var max_chunk_tok: u32 = 0;
        var max_chunk_batch: u32 = 0;
        {
            var idx: usize = 0;
            while (idx < seqs.len) {
                var tok_sum: u32 = 0;
                var b_cnt: u32 = 0;
                while (idx < seqs.len) {
                    const slen: u32 = @intCast(seqs[idx].len);
                    if (slen == 0) return error.InvalidInput;
                    if (b_cnt > 0 and tok_sum + slen > default_max_batch_tokens) break;
                    tok_sum += slen;
                    b_cnt += 1;
                    idx += 1;
                }
                max_chunk_tok = @max(max_chunk_tok, tok_sum);
                max_chunk_batch = @max(max_chunk_batch, b_cnt);
            }
        }

        const sc_need = ScratchLayout.init(self.cfg, max_chunk_tok, max_chunk_batch);
        const total_need = self.weights_bytes + sc_need.total_bytes;

        // Strict lock hierarchy (`arbiter.mu` -> `self.mu`): acquire the VramArbiter lease
        // BEFORE locking `self.mu` and release AFTER unlocking `self.mu` so concurrent
        // `VramArbiter.tick()` evictions (which hold `arbiter.mu` and call `evictGpu()`)
        // can never AB-BA deadlock.
        if (self.residency_hook) |hk| {
            _ = hk.acquire(total_need);
        }
        defer if (self.residency_hook) |hk| {
            hk.release(self.keep_warm_in_vram);
        };

        self.mu.lockUncancelable(self.io);
        defer {
            if (!self.keep_warm_in_vram) {
                self.evictGpuLocked();
            }
            self.mu.unlock(self.io);
        }

        if (self.cuda_ctx) |c| {
            try c.setCurrent();
        } else if (cuda.Context.current() catch null) |c| {
            self.cuda_ctx = c;
        }

        try self.ensureLoadedLocked(max_chunk_tok, max_chunk_batch);

        // Execute packed chunks sequentially, writing directly into `out`.
        var seq_idx: usize = 0;
        while (seq_idx < seqs.len) {
            const chunk_start = seq_idx;
            var chunk_toks: u32 = 0;
            var chunk_b: u32 = 0;
            while (seq_idx < seqs.len) {
                const slen: u32 = @intCast(seqs[seq_idx].len);
                if (chunk_b > 0 and chunk_toks + slen > default_max_batch_tokens) break;
                chunk_toks += slen;
                chunk_b += 1;
                seq_idx += 1;
            }
            try self.runPackedChunkLocked(
                seqs[chunk_start .. chunk_start + chunk_b],
                chunk_toks,
                normalize_l2,
                out[chunk_start * h .. (chunk_start + chunk_b) * h],
            );
        }

        return out;
    }

    fn ensureLoadedLocked(self: *Qwen3RagEngine, need_tok: u32, need_batch: u32) Error!void {
        if (self.fns == null) {
            self.fns = try KernelFns.load(self.kernel_image);
        }

        // Check VRAM ceiling for any new allocations needed.
        const need_weights: u64 = if (self.weights_dev == null) self.weights_bytes else 0;
        const grow_scratch = self.scratch_dev == null or need_tok > self.scratch_cap_tok or need_batch > self.scratch_cap_batch;
        const next_tok = @max(need_tok, self.scratch_cap_tok);
        const next_batch = @max(need_batch, self.scratch_cap_batch);
        const next_sc = ScratchLayout.init(self.cfg, next_tok, next_batch);
        const extra_scratch: u64 = if (grow_scratch)
            (if (next_sc.total_bytes > self.scratch_bytes) next_sc.total_bytes - self.scratch_bytes else 0)
        else
            0;

        if (need_weights + extra_scratch > 0) {
            try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, need_weights + extra_scratch);
        }

        if (self.weights_dev == null) {
            try self.uploadQuantizedWeightsLocked();
        }

        if (grow_scratch) {
            if (self.scratch_dev) |old| {
                cuda.memory.free(old) catch |err| log.warn("rag scratch realloc free failed: {t}", .{err});
                self.scratch_dev = null;
                self.scratch_bytes = 0;
            }
            const dev = try cuda.memory.alloc(next_sc.total_bytes);
            self.scratch_dev = dev;
            self.scratch_cap_tok = next_tok;
            self.scratch_cap_batch = next_batch;
            self.scratch_bytes = next_sc.total_bytes;
        }
    }

    fn uploadQuantizedWeightsLocked(self: *Qwen3RagEngine) Error!void {
        const w_dev = try cuda.memory.alloc(self.weights_bytes);
        errdefer cuda.memory.free(w_dev) catch |err| log.warn("rag weights alloc cleanup failed: {t}", .{err});

        const h: usize = self.cfg.hidden_size;
        const inter: usize = self.cfg.intermediate_size;
        const qd: usize = self.cfg.qDim();
        const kvd: usize = self.cfg.kvDim();
        const hd: usize = self.cfg.head_dim;

        // Reusable staging buffer sized for the largest linear projection (`gate`/`up`: inter x h).
        const max_q8_bytes = @max(
            inter * weights.safetensors_loader.q8RowBytes(h),
            h * weights.safetensors_loader.q8RowBytes(inter),
        );
        const stage_q8 = try self.gpa.alloc(u8, max_q8_bytes);
        defer self.gpa.free(stage_q8);
        const stage_norm = try self.gpa.alloc(f32, h);
        defer self.gpa.free(stage_norm);

        var pool = try QuantPool.init(self.gpa, self.io, weights.safetensors_loader.defaultWorkerCount());
        defer pool.deinit();

        var name_buf: [128]u8 = undefined;
        const pfx = self.tensor_prefix;

        for (self.layout.layers, 0..) |ly, l| {
            try self.uploadNorm(w_dev + ly.in_norm, stage_norm[0..h], &name_buf, "{s}layers.{d}.input_layernorm.weight", .{ pfx, l });
            try self.uploadNorm(w_dev + ly.post_norm, stage_norm[0..h], &name_buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, l });
            try self.uploadNorm(w_dev + ly.q_norm, stage_norm[0..hd], &name_buf, "{s}layers.{d}.self_attn.q_norm.weight", .{ pfx, l });
            try self.uploadNorm(w_dev + ly.k_norm, stage_norm[0..hd], &name_buf, "{s}layers.{d}.self_attn.k_norm.weight", .{ pfx, l });

            try self.uploadQ8Matrix(pool, stage_q8, w_dev + ly.q_proj, qd, h, &name_buf, "{s}layers.{d}.self_attn.q_proj.weight", .{ pfx, l });
            try self.uploadQ8Matrix(pool, stage_q8, w_dev + ly.k_proj, kvd, h, &name_buf, "{s}layers.{d}.self_attn.k_proj.weight", .{ pfx, l });
            try self.uploadQ8Matrix(pool, stage_q8, w_dev + ly.v_proj, kvd, h, &name_buf, "{s}layers.{d}.self_attn.v_proj.weight", .{ pfx, l });
            try self.uploadQ8Matrix(pool, stage_q8, w_dev + ly.o_proj, h, qd, &name_buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ pfx, l });
            try self.uploadQ8Matrix(pool, stage_q8, w_dev + ly.gate_proj, inter, h, &name_buf, "{s}layers.{d}.mlp.gate_proj.weight", .{ pfx, l });
            try self.uploadQ8Matrix(pool, stage_q8, w_dev + ly.up_proj, inter, h, &name_buf, "{s}layers.{d}.mlp.up_proj.weight", .{ pfx, l });
            try self.uploadQ8Matrix(pool, stage_q8, w_dev + ly.down_proj, h, inter, &name_buf, "{s}layers.{d}.mlp.down_proj.weight", .{ pfx, l });
        }

        try self.uploadNorm(w_dev + self.layout.final_norm, stage_norm[0..h], &name_buf, "{s}norm.weight", .{pfx});

        // Upload precomputed 1D RoPE inverse frequencies `1 / theta^(2*i / head_dim)`.
        var inv_freq_buf: [64]f32 = undefined;
        const half_hd = hd / 2;
        for (0..half_hd) |i| {
            const exp_val = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(hd));
            inv_freq_buf[i] = @floatCast(1.0 / std.math.pow(f64, self.cfg.rope_theta, exp_val));
        }
        try cuda.memory.copyHtoD(w_dev + self.layout.inv_freq, std.mem.sliceAsBytes(inv_freq_buf[0..half_hd]));

        self.weights_dev = w_dev;
    }

    fn uploadNorm(
        self: *const Qwen3RagEngine,
        dst_dev: DevicePtr,
        buf: []f32,
        name_buf: []u8,
        comptime fmt: []const u8,
        args: anytype,
    ) Error!void {
        const tname = std.mem.print(name_buf, fmt, args) catch return error.InvalidConfig;
        try self.loader.copyTensorToF32(tname, buf);
        try cuda.memory.copyHtoD(dst_dev, std.mem.sliceAsBytes(buf));
    }

    fn uploadQ8Matrix(
        self: *const Qwen3RagEngine,
        pool: *QuantPool,
        stage_q8: []u8,
        dst_dev: DevicePtr,
        rows: usize,
        cols: usize,
        name_buf: []u8,
        comptime fmt: []const u8,
        args: anytype,
    ) Error!void {
        const tname = std.mem.print(name_buf, fmt, args) catch return error.InvalidConfig;
        const ts = try self.loader.getTensor(tname);
        const q8_bytes = rows * weights.safetensors_loader.q8RowBytes(cols);
        switch (ts.info.dtype) {
            .bf16 => pool.quantizeBf16ToQ80(ts.bytes, stage_q8[0..q8_bytes], rows, cols),
            .f16 => pool.quantizeF16ToQ80(ts.bytes, stage_q8[0..q8_bytes], rows, cols),
            .f32 => quantizeF32ToQ80Cpu(ts.bytes, stage_q8[0..q8_bytes], rows, cols),
            else => return error.UnsupportedDType,
        }
        try cuda.memory.copyHtoD(dst_dev, stage_q8[0..q8_bytes]);
    }

    fn runPackedChunkLocked(
        self: *const Qwen3RagEngine,
        seqs: []const []const u32,
        n_tok: u32,
        normalize_l2: bool,
        out_host: []f32,
    ) Error!void {
        const fns = &self.fns.?;
        const w_dev = self.weights_dev.?;
        const sc_dev = self.scratch_dev.?;
        const sc = ScratchLayout.init(self.cfg, self.scratch_cap_tok, self.scratch_cap_batch);
        const h: u32 = self.cfg.hidden_size;
        const inter: u32 = self.cfg.intermediate_size;
        const qd: u32 = self.cfg.qDim();
        const kvd: u32 = self.cfg.kvDim();
        const b_cnt: u32 = @intCast(seqs.len);

        // 1. Gather embeddings on CPU from mmap + build packed sequence metadata.
        var arena = std.heap.ArenaAllocator.init(self.gpa);
        defer arena.deinit();
        const ra = arena.allocator();

        const x_host = try ra.alloc(f32, @as(usize, n_tok) * h);
        const pos_ids = try ra.alloc(u32, n_tok);
        const seq_offsets = try ra.alloc(u32, b_cnt + 1);
        const tok_to_seq = try ra.alloc(u32, n_tok);
        const last_tok_idx = try ra.alloc(u32, b_cnt);

        var cur_tok: u32 = 0;
        for (seqs, 0..) |seq, bi| {
            seq_offsets[bi] = cur_tok;
            for (seq, 0..) |tid, pi| {
                if (tid >= self.cfg.vocab_size) return error.TokenOutOfRange;
                decodeEmbedRow(self.embed_raw, self.embed_dtype, h, tid, x_host[@as(usize, cur_tok) * h ..][0..h]);
                pos_ids[cur_tok] = @intCast(pi);
                tok_to_seq[cur_tok] = @intCast(bi);
                cur_tok += 1;
            }
            last_tok_idx[bi] = cur_tok - 1;
        }
        seq_offsets[b_cnt] = cur_tok;

        const x_dev = sc_dev + sc.off_x;
        const q_dev = sc_dev + sc.off_q;
        const k_dev = sc_dev + sc.off_k;
        const v_dev = sc_dev + sc.off_v;
        const ao_dev = sc_dev + sc.off_ao;
        const gate_dev = sc_dev + sc.off_gate;
        const up_dev = sc_dev + sc.off_up;
        const proj_dev = sc_dev + sc.off_proj;
        const xq_dev = sc_dev + sc.off_xq;
        const xs_dev = sc_dev + sc.off_xs;
        const pos_dev = sc_dev + sc.off_pos_ids;
        const seq_off_dev = sc_dev + sc.off_seq_offsets;
        const tok_seq_dev = sc_dev + sc.off_tok_to_seq;
        const last_tok_dev = sc_dev + sc.off_last_tok;
        const pooled_dev = sc_dev + sc.off_pooled;

        try cuda.memory.copyHtoD(x_dev, std.mem.sliceAsBytes(x_host));
        try cuda.memory.copyHtoD(pos_dev, std.mem.sliceAsBytes(pos_ids));
        try cuda.memory.copyHtoD(seq_off_dev, std.mem.sliceAsBytes(seq_offsets));
        try cuda.memory.copyHtoD(tok_seq_dev, std.mem.sliceAsBytes(tok_to_seq));
        try cuda.memory.copyHtoD(last_tok_dev, std.mem.sliceAsBytes(last_tok_idx));

        const use_bm64 = n_tok > 32;
        const gemm_fn = if (use_bm64) fns.gemm_q8_64 else fns.gemm_q8_32;
        const bm: u32 = if (use_bm64) 64 else 32;
        const grid_m: u32 = (n_tok + bm - 1) / bm;
        const total_h_elems: u32 = n_tok * h;
        const resid_blocks: u32 = (total_h_elems + 255) / 256;
        const ao_q8_blocks: u32 = n_tok * (qd >> 5);

        // 2. Run 28 dense Qwen3 Transformer layers.
        for (self.layout.layers) |ly| {
            // Input RMSNorm + Q8_0 act quant
            try cuda.launch(fns.rms_norm_q8, .{
                .grid = .{ .x = n_tok },
                .block = .{ .x = 256 },
            }, .{ x_dev, w_dev + ly.in_norm, xq_dev, xs_dev, h, self.cfg.rms_norm_eps });

            // Q, K, V projections via IMMA.16832
            try cuda.launch(gemm_fn, .{
                .grid = .{ .x = (qd + 63) / 64, .y = grid_m },
                .block = .{ .x = 128 },
            }, .{ w_dev + ly.q_proj, xq_dev, xs_dev, q_dev, qd, h, n_tok });
            try cuda.launch(gemm_fn, .{
                .grid = .{ .x = (kvd + 63) / 64, .y = grid_m },
                .block = .{ .x = 128 },
            }, .{ w_dev + ly.k_proj, xq_dev, xs_dev, k_dev, kvd, h, n_tok });
            try cuda.launch(gemm_fn, .{
                .grid = .{ .x = (kvd + 63) / 64, .y = grid_m },
                .block = .{ .x = 128 },
            }, .{ w_dev + ly.v_proj, xq_dev, xs_dev, v_dev, kvd, h, n_tok });

            // Per-head QK-RMSNorm + packed split-half RoPE
            try cuda.launch(fns.qk_norm_rope, .{
                .grid = .{ .x = n_tok, .y = self.cfg.num_attention_heads + self.cfg.num_key_value_heads },
                .block = .{ .x = 128 },
            }, .{
                q_dev,
                k_dev,
                w_dev + ly.q_norm,
                w_dev + ly.k_norm,
                pos_dev,
                w_dev + self.layout.inv_freq,
                self.cfg.num_attention_heads,
                self.cfg.num_key_value_heads,
                self.cfg.rms_norm_eps,
            });

            // Exact FP32 packed-batch causal GQA attention
            try cuda.launch(fns.causal_gqa, .{
                .grid = .{ .x = n_tok, .y = self.cfg.num_attention_heads },
                .block = .{ .x = 128 },
            }, .{
                q_dev,
                k_dev,
                v_dev,
                ao_dev,
                seq_off_dev,
                tok_seq_dev,
                self.cfg.num_attention_heads,
                self.cfg.num_key_value_heads,
            });

            // Quantize attention output + O projection + residual add
            try cuda.launch(fns.quant_q8, .{
                .grid = .{ .x = (ao_q8_blocks + 7) / 8 },
                .block = .{ .x = 256 },
            }, .{ ao_dev, xq_dev, xs_dev, ao_q8_blocks });
            try cuda.launch(gemm_fn, .{
                .grid = .{ .x = (h + 63) / 64, .y = grid_m },
                .block = .{ .x = 128 },
            }, .{ w_dev + ly.o_proj, xq_dev, xs_dev, proj_dev, h, qd, n_tok });
            try cuda.launch(fns.add_residual, .{
                .grid = .{ .x = resid_blocks },
                .block = .{ .x = 256 },
            }, .{ x_dev, proj_dev, total_h_elems });

            // Post-attention RMSNorm + Q8_0 act quant
            try cuda.launch(fns.rms_norm_q8, .{
                .grid = .{ .x = n_tok },
                .block = .{ .x = 256 },
            }, .{ x_dev, w_dev + ly.post_norm, xq_dev, xs_dev, h, self.cfg.rms_norm_eps });

            // Gate + Up projections
            try cuda.launch(gemm_fn, .{
                .grid = .{ .x = (inter + 63) / 64, .y = grid_m },
                .block = .{ .x = 128 },
            }, .{ w_dev + ly.gate_proj, xq_dev, xs_dev, gate_dev, inter, h, n_tok });
            try cuda.launch(gemm_fn, .{
                .grid = .{ .x = (inter + 63) / 64, .y = grid_m },
                .block = .{ .x = 128 },
            }, .{ w_dev + ly.up_proj, xq_dev, xs_dev, up_dev, inter, h, n_tok });

            // Fused SwiGLU + Q8_0 quant + Down projection + residual add
            try cuda.launch(fns.swiglu_q8, .{
                .grid = .{ .x = n_tok },
                .block = .{ .x = 256 },
            }, .{ gate_dev, up_dev, xq_dev, xs_dev, inter });
            try cuda.launch(gemm_fn, .{
                .grid = .{ .x = (h + 63) / 64, .y = grid_m },
                .block = .{ .x = 128 },
            }, .{ w_dev + ly.down_proj, xq_dev, xs_dev, proj_dev, h, inter, n_tok });
            try cuda.launch(fns.add_residual, .{
                .grid = .{ .x = resid_blocks },
                .block = .{ .x = 256 },
            }, .{ x_dev, proj_dev, total_h_elems });
        }

        // 3. Final RMSNorm + last-token pooling (+ optional L2 norm) and copy D2H.
        const norm_flag: u32 = if (normalize_l2) 1 else 0;
        try cuda.launch(fns.final_norm_pool, .{
            .grid = .{ .x = b_cnt },
            .block = .{ .x = 256 },
        }, .{ x_dev, w_dev + self.layout.final_norm, last_tok_dev, pooled_dev, h, self.cfg.rms_norm_eps, norm_flag });

        try cuda.Context.synchronize();
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out_host), pooled_dev);
    }
};

fn dotF64(a: []const f32, b: []const f32) f64 {
    var acc: f64 = 0.0;
    for (a, b) |x, y| acc += @as(f64, x) * @as(f64, y);
    return acc;
}

fn decodeEmbedRow(
    raw: []const u8,
    dtype: weights.safetensors.DType,
    hidden_size: usize,
    token_id: u32,
    dst: []f32,
) void {
    switch (dtype) {
        .bf16 => {
            const off = @as(usize, token_id) * hidden_size * 2;
            weights.safetensors_loader.bf16BytesToF32(raw[off .. off + hidden_size * 2], dst);
        },
        .f16 => {
            const off = @as(usize, token_id) * hidden_size * 2;
            const src = raw[off .. off + hidden_size * 2];
            for (0..hidden_size) |i| {
                const bits = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
                dst[i] = @as(f32, @as(f16, @bitCast(bits)));
            }
        },
        .f32 => {
            const off = @as(usize, token_id) * hidden_size * 4;
            const src = raw[off .. off + hidden_size * 4];
            for (0..hidden_size) |i| {
                const bits = std.mem.readInt(u32, src[i * 4 ..][0..4], .little);
                dst[i] = @bitCast(bits);
            }
        },
        .i8, .u8, .i16, .i32, .i64 => @memset(dst, 0.0),
    }
}

fn quantizeF32ToQ80Cpu(raw: []const u8, dst_q8: []u8, rows: usize, cols: usize) void {
    const row_bytes = weights.safetensors_loader.q8RowBytes(cols);
    const n_blocks = cols / 32;
    for (0..rows) |r| {
        const src_row = raw[r * cols * 4 ..][0 .. cols * 4];
        const dst_row = dst_q8[r * row_bytes ..][0..row_bytes];
        const dst_scales = dst_row[cols..];
        for (0..n_blocks) |b| {
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..32) |i| {
                const idx = b * 32 + i;
                const v: f32 = @bitCast(std.mem.readInt(u32, src_row[idx * 4 ..][0..4], .little));
                vals[i] = v;
                amax = @max(amax, @abs(v));
            }
            const scale: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            const f16_bits: u16 = @bitCast(@as(f16, @floatCast(scale)));
            std.mem.writeInt(u16, dst_scales[b * 2 ..][0..2], f16_bits, .little);
            for (0..32) |i| {
                const q: i8 = @intFromFloat(std.math.clamp(@round(vals[i] * inv), -127.0, 127.0));
                dst_row[b * 32 + i] = @bitCast(q);
            }
        }
    }
}

fn readJsonFileAlloc(gpa: Allocator, io: std.Io, path: []const u8) ![]u8 {
    const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.OpenFailed;
    defer file.close(io);
    const st = file.stat(io) catch return error.ReadFailed;
    const size: usize = @intCast(st.size);
    if (size > 8 * 1024 * 1024) return error.InvalidConfig;
    const buf = try gpa.alloc(u8, size);
    errdefer gpa.free(buf);
    const n = file.readPositionalAll(io, buf, 0) catch return error.ReadFailed;
    if (n != size) return error.ReadFailed;
    return buf;
}

fn jsonU32(obj: std.json.ObjectMap, key: []const u8, fallback: u32) u32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i > 0) @intCast(i) else fallback,
        else => fallback,
    };
}

fn jsonF64(obj: std.json.ObjectMap, key: []const u8, fallback: f64) f64 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

fn loadModelConfig(gpa: Allocator, io: std.Io, model_dir: []const u8) Error!ModelConfig {
    const cfg_path = try gpa.print("{s}/config.json", .{model_dir});
    defer gpa.free(cfg_path);
    const bytes = readJsonFileAlloc(gpa, io, cfg_path) catch return error.InvalidConfig;
    defer gpa.free(bytes);

    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.InvalidConfig;
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidConfig,
    };

    var cfg: ModelConfig = .{
        .hidden_size = jsonU32(obj, "hidden_size", 1024),
        .intermediate_size = jsonU32(obj, "intermediate_size", 3072),
        .num_hidden_layers = jsonU32(obj, "num_hidden_layers", 28),
        .num_attention_heads = jsonU32(obj, "num_attention_heads", 16),
        .num_key_value_heads = jsonU32(obj, "num_key_value_heads", 8),
        .head_dim = jsonU32(obj, "head_dim", 128),
        .vocab_size = jsonU32(obj, "vocab_size", 151669),
        .max_position_embeddings = jsonU32(obj, "max_position_embeddings", 32768),
        .rms_norm_eps = @floatCast(jsonF64(obj, "rms_norm_eps", 1.0e-6)),
        .rope_theta = jsonF64(obj, "rope_theta", 1_000_000.0),
    };

    // Optional `1_LogitScore/config.json` for Qwen3-Reranker true/false token IDs.
    const score_path = try gpa.print("{s}/1_LogitScore/config.json", .{model_dir});
    defer gpa.free(score_path);
    if (readJsonFileAlloc(gpa, io, score_path)) |sbytes| {
        defer gpa.free(sbytes);
        if (std.json.parseFromSlice(std.json.Value, gpa, sbytes, .{})) |sp| {
            defer sp.deinit();
            if (sp.value == .object) {
                cfg.yes_token_id = jsonU32(sp.value.object, "true_token_id", cfg.yes_token_id);
                cfg.no_token_id = jsonU32(sp.value.object, "false_token_id", cfg.no_token_id);
            }
        } else |err| log.debug("rag 1_LogitScore parse skipped: {t}", .{err});
    } else |err| log.debug("rag 1_LogitScore not present: {t}", .{err});

    return cfg;
}

test "WeightsLayout and ScratchLayout match Qwen3-0.6B footprint budget" {
    const gpa = std.testing.allocator;
    const cfg: ModelConfig = .{};
    var wl = try WeightsLayout.init(gpa, cfg);
    defer wl.deinit(gpa);
    // 28 layers of Q8_0 weights for Qwen3-0.6B should be ~446 MiB (< 500 MiB).
    const w_mib = wl.total_bytes >> 20;
    try std.testing.expect(w_mib >= 420 and w_mib <= 500);

    const sc = ScratchLayout.init(cfg, 4096, 64);
    const sc_mib = sc.total_bytes >> 20;
    try std.testing.expect(sc_mib >= 100 and sc_mib <= 260);
}
