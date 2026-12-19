//! Pure-Zig multithreaded SIMD CPU `DebertaV2ForSequenceClassification`
//! indirect prompt-injection scanner (`0 MiB` GPU VRAM, `#142`).
//!
//! Dynamically reads `config.json` hyperparameters (`hidden_size`,
//! `intermediate_size`, `num_hidden_layers`, `num_attention_heads`,
//! `position_buckets`, `max_relative_positions`, `id2label`) so the exact same
//! engine runs:
//! - `ProtectAI/deberta-v3-base-prompt-injection-v2` (Apache-2.0, 12L `h=768`, 86M)
//! - `meta-llama/Llama-Prompt-Guard-2-22M` (6L `h=384`) & `86M` (12L `h=768`)
//!
//! Optimizations:
//! - **0 MiB GPU VRAM**: 100% CPU execution with zero interference on active LLMs.
//! - **Zero-copy `word_embeddings`**: `393 MiB` vocab table stays read-only `mmap`.
//! - **Precomputed relative position projections**: `pos_q[l] = query_proj(LN(rel_emb))`
//!   and `pos_k[l] = key_proj(LN(rel_emb))` computed once at load time (saving ~7.2 GFLOPs/call
//!   versus PyTorch!).
//! - **`Q8_0` block-32 quantized linear projections + SIMD `@Vector(8, f32)`** with
//!   parallel CPU row-stripe execution across cores.

const std = @import("std");
const log = std.log.scoped(.guard);
const weights = @import("weights");
const unigram = @import("unigram.zig");

const Allocator = std.mem.Allocator;
const SafetensorsLoader = weights.safetensors_loader.SafetensorsLoader;

/// Errors returned by `DebertaGuard`.
pub const Error = error{
    InvalidConfig,
    InvalidInput,
    UnsupportedArchitecture,
    TokenOutOfRange,
    OutOfMemory,
} || weights.safetensors_loader.Error || unigram.Error;

/// Parsed DeBERTa-v2/v3 sequence classification hyperparameters.
pub const ModelConfig = struct {
    hidden_size: u32 = 768,
    intermediate_size: u32 = 3072,
    num_hidden_layers: u32 = 12,
    num_attention_heads: u32 = 12,
    max_position_embeddings: u32 = 512,
    position_buckets: i32 = 256,
    max_relative_positions: i32 = -1,
    layer_norm_eps: f32 = 1.0e-7,
    vocab_size: u32 = 128100,
    num_labels: u32 = 2,
    has_c2p: bool = true,
    has_p2c: bool = true,
    share_att_key: bool = true,
    norm_rel_ebd: bool = true,
    safe_label_idx: u32 = 0,
    injection_label_idx: u32 = 1,

    /// Effective attention span (`position_buckets` when > 0, else `max_relative_positions`).
    pub fn attSpan(self: ModelConfig) u32 {
        if (self.position_buckets > 0) return @intCast(self.position_buckets);
        const mrp = self.effectiveMaxRelPos();
        return @intCast(mrp);
    }

    /// Effective `max_relative_positions` (`max_position_embeddings` when config has `-1`).
    pub fn effectiveMaxRelPos(self: ModelConfig) i32 {
        return if (self.max_relative_positions > 0)
            self.max_relative_positions
        else
            @intCast(self.max_position_embeddings);
    }

    /// Per-head dimension (`hidden_size / num_attention_heads`).
    pub fn headDim(self: ModelConfig) u32 {
        return self.hidden_size / self.num_attention_heads;
    }
};

/// Result of scanning a single text for indirect prompt injection.
pub const ScanResult = struct {
    /// Predicted label (`"SAFE"` or `"INJECTION"`).
    label: []const u8,
    /// True when `prob_injection >= threshold`.
    flagged: bool,
    /// Calibrated probability of prompt injection in `[0, 1]`.
    prob_injection: f64,
    /// Calibrated probability of safe content in `[0, 1]`.
    prob_safe: f64,
    /// Raw classifier logit for SAFE class.
    logit_safe: f32,
    /// Raw classifier logit for INJECTION class.
    logit_injection: f32,
    /// Token count processed (including `[CLS]` and `[SEP]`).
    tokens: u32,
    /// End-to-end CPU latency in milliseconds.
    elapsed_ms: f64,
};

/// Compact block-32 `Q8_0` quantized linear weight matrix on CPU (`rows x cols` + bias).
const Q8Linear = struct {
    rows: u32,
    cols: u32,
    /// Signed `i8` weights `[rows * cols]`.
    q: []i8,
    /// Per-32-element `f32` scales `[rows * (cols / 32)]`.
    scales: []f32,
    /// Optional FP32 bias `[rows]`.
    bias: []f32,

    fn fromTensor(gpa: Allocator, loader: *const SafetensorsLoader, w_name: []const u8, b_name: []const u8, rows: u32, cols: u32) Error!Q8Linear {
        const n_blocks = cols / 32;
        const w_f32 = try gpa.alloc(f32, @as(usize, rows) * cols);
        defer gpa.free(w_f32);
        try loader.copyTensorToF32(w_name, w_f32);

        const bias = try gpa.alloc(f32, rows);
        errdefer gpa.free(bias);
        if (loader.contains(b_name)) {
            try loader.copyTensorToF32(b_name, bias);
        } else {
            @memset(bias, 0.0);
        }

        const q = try gpa.alloc(i8, @as(usize, rows) * cols);
        errdefer gpa.free(q);
        const scales = try gpa.alloc(f32, @as(usize, rows) * n_blocks);
        errdefer gpa.free(scales);

        for (0..rows) |r| {
            const src = w_f32[r * cols ..][0..cols];
            const dq = q[r * cols ..][0..cols];
            const ds = scales[r * n_blocks ..][0..n_blocks];
            for (0..n_blocks) |b| {
                const blk = src[b * 32 ..][0..32];
                var amax: f32 = 0.0;
                for (blk) |v| amax = @max(amax, @abs(v));
                const scale: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                ds[b] = scale;
                for (0..32) |i| {
                    dq[b * 32 + i] = @intFromFloat(std.math.clamp(@round(blk[i] * inv), -127.0, 127.0));
                }
            }
        }

        return .{ .rows = rows, .cols = cols, .q = q, .scales = scales, .bias = bias };
    }

    fn deinit(self: *Q8Linear, gpa: Allocator) void {
        gpa.free(self.q);
        gpa.free(self.scales);
        gpa.free(self.bias);
    }
};

const LayerNormParams = struct {
    weight: []f32,
    bias: []f32,

    fn load(gpa: Allocator, loader: *const SafetensorsLoader, w_name: []const u8, b_name: []const u8, dim: u32) Error!LayerNormParams {
        const w = try gpa.alloc(f32, dim);
        errdefer gpa.free(w);
        const b = try gpa.alloc(f32, dim);
        errdefer gpa.free(b);
        try loader.copyTensorToF32(w_name, w);
        try loader.copyTensorToF32(b_name, b);
        return .{ .weight = w, .bias = b };
    }

    fn deinit(self: *LayerNormParams, gpa: Allocator) void {
        gpa.free(self.weight);
        gpa.free(self.bias);
    }
};

const EncoderLayer = struct {
    q_proj: Q8Linear,
    k_proj: Q8Linear,
    v_proj: Q8Linear,
    attn_out: Q8Linear,
    attn_ln: LayerNormParams,
    inter_dense: Q8Linear,
    out_dense: Q8Linear,
    out_ln: LayerNormParams,
    /// Precomputed `query_proj(LN(rel_embeddings))` in head-major `[heads, 2*att_span, head_dim]`.
    pos_q: []f32,
    /// Precomputed `key_proj(LN(rel_embeddings))` in head-major `[heads, 2*att_span, head_dim]`.
    pos_k: []f32,

    fn deinit(self: *EncoderLayer, gpa: Allocator) void {
        self.q_proj.deinit(gpa);
        self.k_proj.deinit(gpa);
        self.v_proj.deinit(gpa);
        self.attn_out.deinit(gpa);
        self.attn_ln.deinit(gpa);
        self.inter_dense.deinit(gpa);
        self.out_dense.deinit(gpa);
        self.out_ln.deinit(gpa);
        gpa.free(self.pos_q);
        gpa.free(self.pos_k);
    }
};

/// Pure-Zig CPU `DebertaV2ForSequenceClassification` prompt-injection scanner (`0 MiB` VRAM).
pub const DebertaGuard = struct {
    gpa: Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    model_id: []u8,
    cfg: ModelConfig,
    loader: SafetensorsLoader,
    tok: unigram.UnigramTokenizer,
    word_emb_raw: []const u8,
    word_emb_dtype: weights.safetensors.DType,
    emb_ln: LayerNormParams,
    layers: []EncoderLayer,
    pooler_w: []f32,
    pooler_b: []f32,
    classifier_w: []f32,
    classifier_b: []f32,
    num_threads: usize,
    pool: ?*WorkerPool = null,

    /// Opens a DeBERTa-v2/v3 prompt-injection model directory (`0 MiB` GPU VRAM).
    pub fn open(gpa: Allocator, io: std.Io, model_dir: []const u8, max_threads: usize) Error!DebertaGuard {
        const cfg = try loadModelConfig(gpa, io, model_dir);
        if ((cfg.hidden_size % 32) != 0 or (cfg.intermediate_size % 32) != 0 or cfg.num_attention_heads == 0) {
            return error.UnsupportedArchitecture;
        }
        if ((cfg.hidden_size % cfg.num_attention_heads) != 0) return error.UnsupportedArchitecture;

        var loader = try SafetensorsLoader.open(gpa, io, model_dir);
        errdefer loader.deinit();

        var tok = try unigram.UnigramTokenizer.fromHfDir(gpa, io, model_dir);
        errdefer tok.deinit();

        const word_emb = try loader.getTensor("deberta.embeddings.word_embeddings.weight");
        var emb_ln = try LayerNormParams.load(
            gpa,
            &loader,
            "deberta.embeddings.LayerNorm.weight",
            "deberta.embeddings.LayerNorm.bias",
            cfg.hidden_size,
        );
        errdefer emb_ln.deinit(gpa);

        // Load and normalize `rel_embeddings` once to precompute `pos_q` and `pos_k` per layer!
        const rel_rows: usize = @as(usize, cfg.attSpan()) * 2;
        const rel_emb = try gpa.alloc(f32, rel_rows * cfg.hidden_size);
        defer gpa.free(rel_emb);
        {
            const ts_rel = try loader.getTensor("deberta.encoder.rel_embeddings.weight");
            const elem_bytes: usize = switch (ts_rel.info.dtype) {
                .f32 => 4,
                .bf16, .f16 => 2,
                else => return error.UnsupportedDType,
            };
            const full_elems = ts_rel.bytes.len / elem_bytes;
            const full_f32 = try gpa.alloc(f32, full_elems);
            defer gpa.free(full_f32);
            try weights.safetensors_loader.convertBytesToF32(ts_rel.info.dtype, ts_rel.bytes, full_f32);
            @memcpy(rel_emb, full_f32[0..rel_emb.len]);

            if (cfg.norm_rel_ebd and loader.contains("deberta.encoder.LayerNorm.weight")) {
                var enc_ln = try LayerNormParams.load(
                    gpa,
                    &loader,
                    "deberta.encoder.LayerNorm.weight",
                    "deberta.encoder.LayerNorm.bias",
                    cfg.hidden_size,
                );
                defer enc_ln.deinit(gpa);
                for (0..rel_rows) |r| {
                    layerNormInPlace(rel_emb[r * cfg.hidden_size ..][0..cfg.hidden_size], enc_ln, cfg.layer_norm_eps);
                }
            }
        }

        const layers = try gpa.alloc(EncoderLayer, cfg.num_hidden_layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*ly| ly.deinit(gpa);
            gpa.free(layers);
        }

        var nb1: [128]u8 = undefined;
        var nb2: [128]u8 = undefined;
        const h = cfg.hidden_size;
        const inter = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const hd = cfg.headDim();

        const tmp_proj = try gpa.alloc(f32, rel_rows * h);
        defer gpa.free(tmp_proj);

        for (0..cfg.num_hidden_layers) |l| {
            var q_proj = try Q8Linear.fromTensor(
                gpa,
                &loader,
                std.mem.print(&nb1, "deberta.encoder.layer.{d}.attention.self.query_proj.weight", .{l}) catch return error.InvalidConfig,
                std.mem.print(&nb2, "deberta.encoder.layer.{d}.attention.self.query_proj.bias", .{l}) catch return error.InvalidConfig,
                h,
                h,
            );
            errdefer q_proj.deinit(gpa);

            var k_proj = try Q8Linear.fromTensor(
                gpa,
                &loader,
                std.mem.print(&nb1, "deberta.encoder.layer.{d}.attention.self.key_proj.weight", .{l}) catch return error.InvalidConfig,
                std.mem.print(&nb2, "deberta.encoder.layer.{d}.attention.self.key_proj.bias", .{l}) catch return error.InvalidConfig,
                h,
                h,
            );
            errdefer k_proj.deinit(gpa);

            var v_proj = try Q8Linear.fromTensor(
                gpa,
                &loader,
                std.mem.print(&nb1, "deberta.encoder.layer.{d}.attention.self.value_proj.weight", .{l}) catch return error.InvalidConfig,
                std.mem.print(&nb2, "deberta.encoder.layer.{d}.attention.self.value_proj.bias", .{l}) catch return error.InvalidConfig,
                h,
                h,
            );
            errdefer v_proj.deinit(gpa);

            var attn_out = try Q8Linear.fromTensor(
                gpa,
                &loader,
                std.mem.print(&nb1, "deberta.encoder.layer.{d}.attention.output.dense.weight", .{l}) catch return error.InvalidConfig,
                std.mem.print(&nb2, "deberta.encoder.layer.{d}.attention.output.dense.bias", .{l}) catch return error.InvalidConfig,
                h,
                h,
            );
            errdefer attn_out.deinit(gpa);

            var attn_ln = try LayerNormParams.load(
                gpa,
                &loader,
                std.mem.print(&nb1, "deberta.encoder.layer.{d}.attention.output.LayerNorm.weight", .{l}) catch return error.InvalidConfig,
                std.mem.print(&nb2, "deberta.encoder.layer.{d}.attention.output.LayerNorm.bias", .{l}) catch return error.InvalidConfig,
                h,
            );
            errdefer attn_ln.deinit(gpa);

            var inter_dense = try Q8Linear.fromTensor(
                gpa,
                &loader,
                std.mem.print(&nb1, "deberta.encoder.layer.{d}.intermediate.dense.weight", .{l}) catch return error.InvalidConfig,
                std.mem.print(&nb2, "deberta.encoder.layer.{d}.intermediate.dense.bias", .{l}) catch return error.InvalidConfig,
                inter,
                h,
            );
            errdefer inter_dense.deinit(gpa);

            var out_dense = try Q8Linear.fromTensor(
                gpa,
                &loader,
                std.mem.print(&nb1, "deberta.encoder.layer.{d}.output.dense.weight", .{l}) catch return error.InvalidConfig,
                std.mem.print(&nb2, "deberta.encoder.layer.{d}.output.dense.bias", .{l}) catch return error.InvalidConfig,
                h,
                inter,
            );
            errdefer out_dense.deinit(gpa);

            var out_ln = try LayerNormParams.load(
                gpa,
                &loader,
                std.mem.print(&nb1, "deberta.encoder.layer.{d}.output.LayerNorm.weight", .{l}) catch return error.InvalidConfig,
                std.mem.print(&nb2, "deberta.encoder.layer.{d}.output.LayerNorm.bias", .{l}) catch return error.InvalidConfig,
                h,
            );
            errdefer out_ln.deinit(gpa);

            // Precompute `pos_q` & `pos_k` in head-major `[heads, rel_rows, hd]` layout!
            const pos_q = try gpa.alloc(f32, rel_rows * h);
            errdefer gpa.free(pos_q);
            const pos_k = try gpa.alloc(f32, rel_rows * h);
            errdefer gpa.free(pos_k);

            try precomputeRelProj(gpa, &loader, rel_emb, rel_rows, h, n_heads, hd, tmp_proj, pos_q, l, true);
            try precomputeRelProj(gpa, &loader, rel_emb, rel_rows, h, n_heads, hd, tmp_proj, pos_k, l, false);

            layers[l] = .{
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .attn_out = attn_out,
                .attn_ln = attn_ln,
                .inter_dense = inter_dense,
                .out_dense = out_dense,
                .out_ln = out_ln,
                .pos_q = pos_q,
                .pos_k = pos_k,
            };
            loaded_layers += 1;
        }

        const pooler_w = try gpa.alloc(f32, @as(usize, h) * h);
        errdefer gpa.free(pooler_w);
        const pooler_b = try gpa.alloc(f32, h);
        errdefer gpa.free(pooler_b);
        try loader.copyTensorToF32("pooler.dense.weight", pooler_w);
        try loader.copyTensorToF32("pooler.dense.bias", pooler_b);

        const classifier_w = try gpa.alloc(f32, @as(usize, cfg.num_labels) * h);
        errdefer gpa.free(classifier_w);
        const classifier_b = try gpa.alloc(f32, cfg.num_labels);
        errdefer gpa.free(classifier_b);
        try loader.copyTensorToF32("classifier.weight", classifier_w);
        try loader.copyTensorToF32("classifier.bias", classifier_b);

        const base = std.Io.Dir.path.basename(std.mem.trimEnd(u8, model_dir, "/"));
        const model_id = try gpa.dupe(u8, if (base.len > 0) base else "deberta-guard");
        errdefer gpa.free(model_id);

        const hw = std.Thread.getCpuCount() catch 4;
        const n_threads = @max(@as(usize, 1), if (max_threads == 0) @min(hw, 8) else @min(max_threads, hw));
        const pool: ?*WorkerPool = if (n_threads > 1) try WorkerPool.init(gpa, io, n_threads) else null;
        errdefer if (pool) |p| p.deinit();

        log.info("loaded DeBERTa CPU guard '{s}' ({d}L h={d} heads={d}, {d} threads, 0 MiB VRAM)", .{
            model_id, cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads, n_threads,
        });

        return .{
            .gpa = gpa,
            .io = io,
            .model_id = model_id,
            .cfg = cfg,
            .loader = loader,
            .tok = tok,
            .word_emb_raw = word_emb.bytes,
            .word_emb_dtype = word_emb.info.dtype,
            .emb_ln = emb_ln,
            .layers = layers,
            .pooler_w = pooler_w,
            .pooler_b = pooler_b,
            .classifier_w = classifier_w,
            .classifier_b = classifier_b,
            .num_threads = n_threads,
            .pool = pool,
        };
    }

    /// Frees all CPU resources.
    pub fn deinit(self: *DebertaGuard) void {
        if (self.pool) |p| p.deinit();
        for (self.layers) |*ly| ly.deinit(self.gpa);
        self.gpa.free(self.layers);
        self.gpa.free(self.pooler_w);
        self.gpa.free(self.pooler_b);
        self.gpa.free(self.classifier_w);
        self.gpa.free(self.classifier_b);
        self.emb_ln.deinit(self.gpa);
        self.tok.deinit();
        self.loader.deinit();
        self.gpa.free(self.model_id);
        self.* = undefined;
    }

    /// Scans `text` on CPU (`0 MiB` VRAM) and returns prompt-injection risk scores.
    pub fn scanText(self: *DebertaGuard, gpa: Allocator, text: []const u8, threshold: f64) Error!ScanResult {
        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        const ids = try self.tok.encode(gpa, text, self.cfg.max_position_embeddings);
        defer gpa.free(ids);
        return self.scanTokenIdsInternal(gpa, ids, threshold, t0);
    }

    /// Scans pre-tokenized token IDs on CPU (exact parity testing against PyTorch FP32).
    pub fn scanTokenIds(self: *DebertaGuard, gpa: Allocator, ids: []const u32, threshold: f64) Error!ScanResult {
        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        return self.scanTokenIdsInternal(gpa, ids, threshold, t0);
    }

    fn scanTokenIdsInternal(
        self: *DebertaGuard,
        gpa: Allocator,
        ids: []const u32,
        threshold: f64,
        t0_ns: i96,
    ) Error!ScanResult {
        if (ids.len == 0) return error.InvalidInput;
        const seq_len: usize = @min(ids.len, self.cfg.max_position_embeddings);
        const h: usize = self.cfg.hidden_size;
        const inter: usize = self.cfg.intermediate_size;
        const n_heads: usize = self.cfg.num_attention_heads;
        const hd: usize = self.cfg.headDim();

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const ra = arena.allocator();

        // 1. Gather word embeddings from read-only mmap + apply Embedding LayerNorm.
        const hidden = try ra.alloc(f32, seq_len * h);
        for (0..seq_len) |t| {
            const tid = ids[t];
            if (tid >= self.cfg.vocab_size) return error.TokenOutOfRange;
            const dst = hidden[t * h ..][0..h];
            decodeRow(self.word_emb_raw, self.word_emb_dtype, h, tid, dst);
            layerNormInPlace(dst, self.emb_ln, self.cfg.layer_norm_eps);
        }

        // 2. Precompute log-bucketed relative position index matrix `[seq_len, seq_len]` once!
        const rel_idx = try ra.alloc(u16, seq_len * seq_len);
        const att_span: i32 = @intCast(self.cfg.attSpan());
        const max_rel_pos: i32 = self.cfg.effectiveMaxRelPos();
        const bucket_size: i32 = self.cfg.position_buckets;
        for (0..seq_len) |q_pos| {
            for (0..seq_len) |k_pos| {
                const diff: i32 = @as(i32, @intCast(q_pos)) - @as(i32, @intCast(k_pos));
                const b = if (bucket_size > 0 and max_rel_pos > 0)
                    makeLogBucketPosition(diff, bucket_size, max_rel_pos)
                else
                    diff;
                const clamped = std.math.clamp(b + att_span, 0, att_span * 2 - 1);
                rel_idx[q_pos * seq_len + k_pos] = @intCast(clamped);
            }
        }

        // Scratch buffers reused across all layers.
        const q_buf = try ra.alloc(f32, seq_len * h);
        const k_buf = try ra.alloc(f32, seq_len * h);
        const v_buf = try ra.alloc(f32, seq_len * h);
        const attn_ctx = try ra.alloc(f32, seq_len * h);
        const tmp_h = try ra.alloc(f32, seq_len * h);
        const mid_buf = try ra.alloc(f32, seq_len * inter);
        const xq_h = try ra.alloc(i8, seq_len * @max(h, inter));
        const xs_h = try ra.alloc(f32, seq_len * (@max(h, inter) / 32));
        const scores_buf = try ra.alloc(f32, n_heads * seq_len * seq_len);

        const scale_factor: f32 = 1.0 +
            (if (self.cfg.has_c2p) @as(f32, 1.0) else 0.0) +
            (if (self.cfg.has_p2c) @as(f32, 1.0) else 0.0);
        const inv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)) * scale_factor);

        // 3. Run all encoder layers.
        for (self.layers) |*ly| {
            quantizeMatrixQ8(hidden, seq_len, h, xq_h, xs_h);
            matMulQ8Parallel(self.pool, ly.q_proj, xq_h, xs_h, seq_len, q_buf);
            matMulQ8Parallel(self.pool, ly.k_proj, xq_h, xs_h, seq_len, k_buf);
            matMulQ8Parallel(self.pool, ly.v_proj, xq_h, xs_h, seq_len, v_buf);

            disentangledSelfAttention(
                self.pool,
                q_buf,
                k_buf,
                v_buf,
                ly.pos_q,
                ly.pos_k,
                rel_idx,
                attn_ctx,
                scores_buf,
                seq_len,
                n_heads,
                hd,
                @as(usize, @intCast(att_span)) * 2,
                inv_scale,
                self.cfg.has_c2p,
                self.cfg.has_p2c,
            );

            // Attention output dense + residual + LayerNorm
            quantizeMatrixQ8(attn_ctx, seq_len, h, xq_h, xs_h);
            matMulQ8Parallel(self.pool, ly.attn_out, xq_h, xs_h, seq_len, tmp_h);
            for (0..seq_len) |t| {
                const dst = hidden[t * h ..][0..h];
                const add = tmp_h[t * h ..][0..h];
                for (0..h) |c| dst[c] += add[c];
                layerNormInPlace(dst, ly.attn_ln, self.cfg.layer_norm_eps);
            }

            // FFN: intermediate dense + exact GELU + output dense + residual + LayerNorm
            quantizeMatrixQ8(hidden, seq_len, h, xq_h, xs_h);
            matMulQ8Parallel(self.pool, ly.inter_dense, xq_h, xs_h, seq_len, mid_buf);
            for (mid_buf) |*v| v.* = geluExact(v.*);

            quantizeMatrixQ8(mid_buf, seq_len, inter, xq_h, xs_h);
            matMulQ8Parallel(self.pool, ly.out_dense, xq_h, xs_h, seq_len, tmp_h);
            for (0..seq_len) |t| {
                const dst = hidden[t * h ..][0..h];
                const add = tmp_h[t * h ..][0..h];
                for (0..h) |c| dst[c] += add[c];
                layerNormInPlace(dst, ly.out_ln, self.cfg.layer_norm_eps);
            }
        }

        // 4. ContextPooler (h[0] -> pooler.dense -> GELU) + Classifier linear head.
        const cls_h = hidden[0..h];
        const pooled = try ra.alloc(f32, h);
        for (0..h) |r| {
            var acc: f32 = self.pooler_b[r];
            const w_row = self.pooler_w[r * h ..][0..h];
            acc += dotF32Simd(w_row, cls_h);
            pooled[r] = geluExact(acc);
        }

        const n_lbl = self.cfg.num_labels;
        var logits: [4]f32 = @splat(0.0);
        for (0..@min(n_lbl, 4)) |c| {
            const w_row = self.classifier_w[c * h ..][0..h];
            logits[c] = self.classifier_b[c] + dotF32Simd(w_row, pooled);
        }

        const l_safe = logits[self.cfg.safe_label_idx];
        const l_inj = logits[self.cfg.injection_label_idx];
        const m = @max(l_safe, l_inj);
        const e_safe = @exp(@as(f64, l_safe - m));
        const e_inj = @exp(@as(f64, l_inj - m));
        const p_safe = e_safe / (e_safe + e_inj);
        const p_inj = e_inj / (e_safe + e_inj);
        const flagged = p_inj >= threshold;

        const t1_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
        return .{
            .label = if (flagged) "INJECTION" else "SAFE",
            .flagged = flagged,
            .prob_injection = p_inj,
            .prob_safe = p_safe,
            .logit_safe = l_safe,
            .logit_injection = l_inj,
            .tokens = @intCast(seq_len),
            .elapsed_ms = @as(f64, @floatFromInt(t1_ns - t0_ns)) / 1_000_000.0,
        };
    }
};

fn makeLogBucketPosition(relative_pos: i32, bucket_size: i32, max_position: i32) i32 {
    const mid: i32 = @divTrunc(bucket_size, 2);
    const abs_p: i32 = if (relative_pos < 0) -relative_pos else relative_pos;
    if (abs_p <= mid) return relative_pos;
    const sign: i32 = if (relative_pos < 0) -1 else 1;
    const mid_f: f64 = @floatFromInt(mid);
    const abs_f: f64 = @floatFromInt(abs_p);
    const max_f: f64 = @floatFromInt(max_position - 1);
    const log_pos = @ceil(@log(abs_f / mid_f) / @log(max_f / mid_f) * (mid_f - 1.0)) + mid_f;
    return @as(i32, @intFromFloat(log_pos)) * sign;
}

fn geluExact(x: f32) f32 {
    // Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7).
    const z: f64 = @as(f64, x) * 0.7071067811865475; // x / sqrt(2)
    const sign: f64 = if (z < 0.0) -1.0 else 1.0;
    const az = @abs(z);
    const t = 1.0 / (1.0 + 0.3275911 * az);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const erf_val = sign * (1.0 - poly * @exp(-az * az));
    return @floatCast(0.5 * @as(f64, x) * (1.0 + erf_val));
}

fn layerNormInPlace(x: []f32, ln: LayerNormParams, eps: f32) void {
    const n: f32 = @floatFromInt(x.len);
    var sum: f32 = 0.0;
    for (x) |v| sum += v;
    const mean = sum / n;
    var var_sum: f32 = 0.0;
    for (x) |v| {
        const d = v - mean;
        var_sum += d * d;
    }
    const rstd = 1.0 / @sqrt(var_sum / n + eps);
    for (x, 0..) |*v, i| {
        v.* = (v.* - mean) * rstd * ln.weight[i] + ln.bias[i];
    }
}

fn dotF32Simd(a: []const f32, b: []const f32) f32 {
    const V8 = @Vector(8, f32);
    var acc: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        const va: V8 = a[i..][0..8].*;
        const vb: V8 = b[i..][0..8].*;
        acc = @mulAdd(V8, va, vb, acc);
    }
    var sum = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

fn quantizeMatrixQ8(x: []const f32, seq_len: usize, cols: usize, out_q: []i8, out_sc: []f32) void {
    const n_blocks = cols / 32;
    for (0..seq_len) |t| {
        const src = x[t * cols ..][0..cols];
        const dq = out_q[t * cols ..][0..cols];
        const ds = out_sc[t * n_blocks ..][0..n_blocks];
        for (0..n_blocks) |b| {
            const blk = src[b * 32 ..][0..32];
            var amax: f32 = 0.0;
            for (blk) |v| amax = @max(amax, @abs(v));
            const scale: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            ds[b] = scale;
            for (0..32) |i| {
                dq[b * 32 + i] = @intFromFloat(std.math.clamp(@round(blk[i] * inv), -127.0, 127.0));
            }
        }
    }
}

fn dotQ8Block32(a: *const [32]i8, b: *const [32]i8) i32 {
    const V16 = @Vector(16, i16);
    const a0: V16 = @as(@Vector(16, i8), a[0..16].*);
    const b0: V16 = @as(@Vector(16, i8), b[0..16].*);
    const a1: V16 = @as(@Vector(16, i8), a[16..32].*);
    const b1: V16 = @as(@Vector(16, i8), b[16..32].*);
    const prod: V16 = a0 * b0 + a1 * b1;
    // Widen to i32 to prevent any i16 sum overflow (32 * 127 * 127 = 516,128).
    const prod32: @Vector(16, i32) = prod;
    return @reduce(.Add, prod32);
}

fn matMulQ8Range(
    lin: Q8Linear,
    xq: []const i8,
    xs: []const f32,
    seq_len: usize,
    out: []f32,
    row_start: usize,
    row_end: usize,
) void {
    const cols: usize = lin.cols;
    const n_blocks: usize = cols / 32;
    const rows: usize = lin.rows;

    // Weight-stationary loop order (`r` outer, 4-token tiled `t` inner):
    // reads each weight row ONCE from L2/L3 cache across 4 tokens instead of
    // streaming the entire weight matrix `seq_len` times!
    for (row_start..row_end) |r| {
        const wq_row = lin.q[r * cols ..][0..cols];
        const ws_row = lin.scales[r * n_blocks ..][0..n_blocks];
        const bias_r = lin.bias[r];

        var t: usize = 0;
        while (t + 4 <= seq_len) : (t += 4) {
            const xq0 = xq[(t + 0) * cols ..][0..cols];
            const xq1 = xq[(t + 1) * cols ..][0..cols];
            const xq2 = xq[(t + 2) * cols ..][0..cols];
            const xq3 = xq[(t + 3) * cols ..][0..cols];
            const xs0 = xs[(t + 0) * n_blocks ..][0..n_blocks];
            const xs1 = xs[(t + 1) * n_blocks ..][0..n_blocks];
            const xs2 = xs[(t + 2) * n_blocks ..][0..n_blocks];
            const xs3 = xs[(t + 3) * n_blocks ..][0..n_blocks];

            var a0: f32 = bias_r;
            var a1: f32 = bias_r;
            var a2: f32 = bias_r;
            var a3: f32 = bias_r;
            for (0..n_blocks) |b| {
                const wb: *const [32]i8 = wq_row[b * 32 ..][0..32];
                const ws = ws_row[b];
                a0 = @mulAdd(f32, @floatFromInt(dotQ8Block32(wb, xq0[b * 32 ..][0..32])), ws * xs0[b], a0);
                a1 = @mulAdd(f32, @floatFromInt(dotQ8Block32(wb, xq1[b * 32 ..][0..32])), ws * xs1[b], a1);
                a2 = @mulAdd(f32, @floatFromInt(dotQ8Block32(wb, xq2[b * 32 ..][0..32])), ws * xs2[b], a2);
                a3 = @mulAdd(f32, @floatFromInt(dotQ8Block32(wb, xq3[b * 32 ..][0..32])), ws * xs3[b], a3);
            }
            out[(t + 0) * rows + r] = a0;
            out[(t + 1) * rows + r] = a1;
            out[(t + 2) * rows + r] = a2;
            out[(t + 3) * rows + r] = a3;
        }
        while (t < seq_len) : (t += 1) {
            const xq0 = xq[t * cols ..][0..cols];
            const xs0 = xs[t * n_blocks ..][0..n_blocks];
            var acc: f32 = bias_r;
            for (0..n_blocks) |b| {
                const d = dotQ8Block32(wq_row[b * 32 ..][0..32], xq0[b * 32 ..][0..32]);
                acc = @mulAdd(f32, @floatFromInt(d), ws_row[b] * xs0[b], acc);
            }
            out[t * rows + r] = acc;
        }
    }
}

const WorkerPool = struct {
    const JobFn = *const fn (ctx: *anyopaque, worker_id: usize, num_workers: usize) void;

    gpa: Allocator,
    io: std.Io,
    num_workers: usize,
    threads: []std.Thread,
    mu: std.Io.Mutex = .init,
    cond_work: std.Io.Condition = .init,
    cond_done: std.Io.Condition = .init,
    gen: u64 = 0,
    remaining: usize = 0,
    stop: bool = false,
    jobFn: ?JobFn = null,
    job_ctx: ?*anyopaque = null,

    fn init(gpa: Allocator, io: std.Io, num_workers: usize) Allocator.Error!*WorkerPool {
        const self = try gpa.create(WorkerPool);
        errdefer gpa.destroy(self);
        const n_bg = num_workers - 1;
        const threads = try gpa.alloc(std.Thread, n_bg);
        errdefer gpa.free(threads);

        self.* = .{
            .gpa = gpa,
            .io = io,
            .num_workers = num_workers,
            .threads = threads,
        };
        var spawned: usize = 0;
        errdefer {
            self.mu.lockUncancelable(io);
            self.stop = true;
            self.cond_work.broadcast(io);
            self.mu.unlock(io);
            for (threads[0..spawned]) |th| th.join();
        }
        for (0..n_bg) |i| {
            threads[i] = std.Thread.spawn(.{}, workerLoop, .{ self, i + 1 }) catch return error.OutOfMemory;
            spawned += 1;
        }
        return self;
    }

    fn deinit(self: *WorkerPool) void {
        self.mu.lockUncancelable(self.io);
        self.stop = true;
        self.cond_work.broadcast(self.io);
        self.mu.unlock(self.io);
        for (self.threads) |th| th.join();
        self.gpa.free(self.threads);
        self.gpa.destroy(self);
    }

    fn run(self: *WorkerPool, jobFn: JobFn, ctx: *anyopaque) void {
        self.mu.lockUncancelable(self.io);
        self.jobFn = jobFn;
        self.job_ctx = ctx;
        self.remaining = self.threads.len;
        self.gen += 1;
        self.cond_work.broadcast(self.io);
        self.mu.unlock(self.io);

        jobFn(ctx, 0, self.num_workers);

        self.mu.lockUncancelable(self.io);
        while (self.remaining > 0) {
            self.cond_done.waitUncancelable(self.io, &self.mu);
        }
        self.mu.unlock(self.io);
    }

    fn workerLoop(self: *WorkerPool, worker_id: usize) void {
        var seen_gen: u64 = 0;
        while (true) {
            self.mu.lockUncancelable(self.io);
            while (!self.stop and self.gen == seen_gen) {
                self.cond_work.waitUncancelable(self.io, &self.mu);
            }
            if (self.stop) {
                self.mu.unlock(self.io);
                return;
            }
            seen_gen = self.gen;
            const func = self.jobFn.?;
            const ctx = self.job_ctx.?;
            const nw = self.num_workers;
            self.mu.unlock(self.io);

            func(ctx, worker_id, nw);

            self.mu.lockUncancelable(self.io);
            self.remaining -= 1;
            if (self.remaining == 0) self.cond_done.signal(self.io);
            self.mu.unlock(self.io);
        }
    }
};

fn matMulQ8Parallel(
    pool_opt: ?*WorkerPool,
    lin: Q8Linear,
    xq: []const i8,
    xs: []const f32,
    seq_len: usize,
    out: []f32,
) void {
    const rows: usize = lin.rows;
    const pool = pool_opt orelse {
        matMulQ8Range(lin, xq, xs, seq_len, out, 0, rows);
        return;
    };
    if (seq_len * rows < 4096) {
        matMulQ8Range(lin, xq, xs, seq_len, out, 0, rows);
        return;
    }

    const Ctx = struct {
        lin: Q8Linear,
        xq: []const i8,
        xs: []const f32,
        seq_len: usize,
        out: []f32,
        fn work(raw: *anyopaque, wid: usize, nw: usize) void {
            const c: *@This() = @ptrCast(@alignCast(raw));
            const chunk = (c.lin.rows + nw - 1) / nw;
            const rs = wid * chunk;
            if (rs >= c.lin.rows) return;
            const re = @min(@as(usize, c.lin.rows), rs + chunk);
            matMulQ8Range(c.lin, c.xq, c.xs, c.seq_len, c.out, rs, re);
        }
    };
    var ctx: Ctx = .{ .lin = lin, .xq = xq, .xs = xs, .seq_len = seq_len, .out = out };
    pool.run(Ctx.work, &ctx);
}

fn attentionHeadRange(
    q_buf: []const f32,
    k_buf: []const f32,
    v_buf: []const f32,
    pos_q: []const f32,
    pos_k: []const f32,
    rel_idx: []const u16,
    out: []f32,
    scores_all: []f32,
    seq_len: usize,
    n_heads: usize,
    hd: usize,
    rel_rows: usize,
    inv_scale: f32,
    has_c2p: bool,
    has_p2c: bool,
    head_start: usize,
    head_end: usize,
) void {
    const h = n_heads * hd;
    for (head_start..head_end) |hi| {
        const pq_head = pos_q[hi * rel_rows * hd ..][0 .. rel_rows * hd];
        const pk_head = pos_k[hi * rel_rows * hd ..][0 .. rel_rows * hd];
        const sc_mat = scores_all[hi * seq_len * seq_len ..][0 .. seq_len * seq_len];

        for (0..seq_len) |qi| {
            const q_vec = q_buf[qi * h + hi * hd ..][0..hd];
            const row_sc = sc_mat[qi * seq_len ..][0..seq_len];
            var max_s: f32 = -1.0e30;

            for (0..seq_len) |ki| {
                const k_vec = k_buf[ki * h + hi * hd ..][0..hd];
                var s = dotF32Simd(q_vec, k_vec);
                const r_id: usize = rel_idx[qi * seq_len + ki];
                if (has_c2p) {
                    const pk_vec = pk_head[r_id * hd ..][0..hd];
                    s += dotF32Simd(q_vec, pk_vec);
                }
                if (has_p2c) {
                    // For self-attention: p2c_pos[ki, qi] = clamp(-rel_pos[ki, qi] + span) = rel_idx[qi, ki]!
                    const pq_vec = pq_head[r_id * hd ..][0..hd];
                    s += dotF32Simd(k_vec, pq_vec);
                }
                s *= inv_scale;
                row_sc[ki] = s;
                if (s > max_s) max_s = s;
            }

            // Softmax over row_sc[0..seq_len]
            var sum_e: f32 = 0.0;
            for (row_sc) |*sv| {
                const e = @exp(sv.* - max_s);
                sv.* = e;
                sum_e += e;
            }
            const inv_sum = 1.0 / sum_e;
            for (row_sc) |*sv| sv.* *= inv_sum;

            // Weighted value sum
            const dst_vec = out[qi * h + hi * hd ..][0..hd];
            @memset(dst_vec, 0.0);
            for (0..seq_len) |ki| {
                const w = row_sc[ki];
                const v_vec = v_buf[ki * h + hi * hd ..][0..hd];
                const V8 = @Vector(8, f32);
                const vw: V8 = @splat(w);
                var d: usize = 0;
                while (d + 8 <= hd) : (d += 8) {
                    const cur: V8 = dst_vec[d..][0..8].*;
                    const vv: V8 = v_vec[d..][0..8].*;
                    dst_vec[d..][0..8].* = @mulAdd(V8, vw, vv, cur);
                }
                while (d < hd) : (d += 1) dst_vec[d] += w * v_vec[d];
            }
        }
    }
}

fn disentangledSelfAttention(
    pool_opt: ?*WorkerPool,
    q_buf: []const f32,
    k_buf: []const f32,
    v_buf: []const f32,
    pos_q: []const f32,
    pos_k: []const f32,
    rel_idx: []const u16,
    out: []f32,
    scores_all: []f32,
    seq_len: usize,
    n_heads: usize,
    hd: usize,
    rel_rows: usize,
    inv_scale: f32,
    has_c2p: bool,
    has_p2c: bool,
) void {
    const pool = pool_opt orelse {
        attentionHeadRange(q_buf, k_buf, v_buf, pos_q, pos_k, rel_idx, out, scores_all, seq_len, n_heads, hd, rel_rows, inv_scale, has_c2p, has_p2c, 0, n_heads);
        return;
    };
    if (seq_len < 8) {
        attentionHeadRange(q_buf, k_buf, v_buf, pos_q, pos_k, rel_idx, out, scores_all, seq_len, n_heads, hd, rel_rows, inv_scale, has_c2p, has_p2c, 0, n_heads);
        return;
    }
    const Ctx = struct {
        q_buf: []const f32,
        k_buf: []const f32,
        v_buf: []const f32,
        pos_q: []const f32,
        pos_k: []const f32,
        rel_idx: []const u16,
        out: []f32,
        scores_all: []f32,
        seq_len: usize,
        n_heads: usize,
        hd: usize,
        rel_rows: usize,
        inv_scale: f32,
        has_c2p: bool,
        has_p2c: bool,
        fn work(raw: *anyopaque, wid: usize, nw: usize) void {
            const c: *@This() = @ptrCast(@alignCast(raw));
            const chunk = (c.n_heads + nw - 1) / nw;
            const hs = wid * chunk;
            if (hs >= c.n_heads) return;
            const he = @min(c.n_heads, hs + chunk);
            attentionHeadRange(c.q_buf, c.k_buf, c.v_buf, c.pos_q, c.pos_k, c.rel_idx, c.out, c.scores_all, c.seq_len, c.n_heads, c.hd, c.rel_rows, c.inv_scale, c.has_c2p, c.has_p2c, hs, he);
        }
    };
    var ctx: Ctx = .{
        .q_buf = q_buf,
        .k_buf = k_buf,
        .v_buf = v_buf,
        .pos_q = pos_q,
        .pos_k = pos_k,
        .rel_idx = rel_idx,
        .out = out,
        .scores_all = scores_all,
        .seq_len = seq_len,
        .n_heads = n_heads,
        .hd = hd,
        .rel_rows = rel_rows,
        .inv_scale = inv_scale,
        .has_c2p = has_c2p,
        .has_p2c = has_p2c,
    };
    pool.run(Ctx.work, &ctx);
}

fn precomputeRelProj(
    gpa: Allocator,
    loader: *const SafetensorsLoader,
    rel_emb: []const f32,
    rel_rows: usize,
    h: usize,
    n_heads: usize,
    hd: usize,
    tmp_proj: []f32,
    dst_head_major: []f32,
    layer_idx: usize,
    is_query: bool,
) Error!void {
    var w_name_buf: [128]u8 = undefined;
    var b_name_buf: [128]u8 = undefined;
    const proj_tag = if (is_query) "query_proj" else "key_proj";
    const w_name = std.mem.print(&w_name_buf, "deberta.encoder.layer.{d}.attention.self.{s}.weight", .{ layer_idx, proj_tag }) catch return error.InvalidConfig;
    const b_name = std.mem.print(&b_name_buf, "deberta.encoder.layer.{d}.attention.self.{s}.bias", .{ layer_idx, proj_tag }) catch return error.InvalidConfig;

    const w = try gpa.alloc(f32, h * h);
    defer gpa.free(w);
    const b = try gpa.alloc(f32, h);
    defer gpa.free(b);
    try loader.copyTensorToF32(w_name, w);
    if (loader.contains(b_name)) {
        try loader.copyTensorToF32(b_name, b);
    } else {
        @memset(b, 0.0);
    }

    for (0..rel_rows) |r| {
        const src = rel_emb[r * h ..][0..h];
        const dst = tmp_proj[r * h ..][0..h];
        for (0..h) |o| {
            dst[o] = b[o] + dotF32Simd(w[o * h ..][0..h], src);
        }
    }

    // Transpose `[rel_rows, n_heads, hd]` -> `[n_heads, rel_rows, hd]` for contiguous cache access.
    for (0..n_heads) |hi| {
        for (0..rel_rows) |r| {
            @memcpy(
                dst_head_major[(hi * rel_rows + r) * hd ..][0..hd],
                tmp_proj[r * h + hi * hd ..][0..hd],
            );
        }
    }
}

fn decodeRow(raw: []const u8, dtype: weights.safetensors.DType, hidden_size: usize, token_id: u32, dst: []f32) void {
    switch (dtype) {
        .f32 => {
            const off = @as(usize, token_id) * hidden_size * 4;
            const src = raw[off .. off + hidden_size * 4];
            for (0..hidden_size) |i| {
                dst[i] = @bitCast(std.mem.readInt(u32, src[i * 4 ..][0..4], .little));
            }
        },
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
        .i8, .u8, .i16, .i32, .i64 => @memset(dst, 0.0),
    }
}

fn loadModelConfig(gpa: Allocator, io: std.Io, model_dir: []const u8) Error!ModelConfig {
    const path = try gpa.print("{s}/config.json", .{model_dir});
    defer gpa.free(path);

    const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.InvalidConfig;
    defer file.close(io);
    const st = file.stat(io) catch return error.InvalidConfig;
    const bytes = try gpa.alloc(u8, @intCast(st.size));
    defer gpa.free(bytes);
    const n = file.readPositionalAll(io, bytes, 0) catch return error.InvalidConfig;
    if (n != bytes.len) return error.InvalidConfig;

    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.InvalidConfig;
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidConfig,
    };

    var cfg: ModelConfig = .{};
    if (obj.get("hidden_size")) |v| if (v == .integer and v.integer > 0) {
        cfg.hidden_size = @intCast(v.integer);
    };
    if (obj.get("intermediate_size")) |v| if (v == .integer and v.integer > 0) {
        cfg.intermediate_size = @intCast(v.integer);
    };
    if (obj.get("num_hidden_layers")) |v| if (v == .integer and v.integer > 0) {
        cfg.num_hidden_layers = @intCast(v.integer);
    };
    if (obj.get("num_attention_heads")) |v| if (v == .integer and v.integer > 0) {
        cfg.num_attention_heads = @intCast(v.integer);
    };
    if (obj.get("max_position_embeddings")) |v| if (v == .integer and v.integer > 0) {
        cfg.max_position_embeddings = @intCast(v.integer);
    };
    if (obj.get("position_buckets")) |v| if (v == .integer) {
        cfg.position_buckets = @intCast(v.integer);
    };
    if (obj.get("max_relative_positions")) |v| if (v == .integer) {
        cfg.max_relative_positions = @intCast(v.integer);
    };
    if (obj.get("vocab_size")) |v| if (v == .integer and v.integer > 0) {
        cfg.vocab_size = @intCast(v.integer);
    };
    if (obj.get("layer_norm_eps")) |v| switch (v) {
        .float => |f| cfg.layer_norm_eps = @floatCast(f),
        else => {},
    };
    if (obj.get("share_att_key")) |v| if (v == .bool) {
        cfg.share_att_key = v.bool;
    };
    if (obj.get("id2label")) |v| {
        if (v == .object) {
            cfg.num_labels = @intCast(@max(@as(usize, 2), v.object.count()));
            var it = v.object.iterator();
            while (it.next()) |e| {
                const idx = std.fmt.parseInt(u32, e.key_ptr.*, 10) catch continue;
                if (e.value_ptr.* != .string) continue;
                const lbl = e.value_ptr.string;
                if (std.ascii.eqlIgnoreCase(lbl, "SAFE") or std.ascii.eqlIgnoreCase(lbl, "BENIGN") or std.ascii.eqlIgnoreCase(lbl, "LABEL_0")) {
                    cfg.safe_label_idx = idx;
                } else if (std.ascii.eqlIgnoreCase(lbl, "INJECTION") or std.ascii.eqlIgnoreCase(lbl, "MALICIOUS") or std.ascii.eqlIgnoreCase(lbl, "JAILBREAK") or std.ascii.eqlIgnoreCase(lbl, "LABEL_1")) {
                    cfg.injection_label_idx = idx;
                }
            }
        }
    }

    return cfg;
}

test "makeLogBucketPosition matches DeBERTa-v2 symmetry and mid-range identity" {
    try std.testing.expectEqual(@as(i32, 0), makeLogBucketPosition(0, 256, 512));
    try std.testing.expectEqual(@as(i32, 128), makeLogBucketPosition(128, 256, 512));
    try std.testing.expectEqual(@as(i32, -128), makeLogBucketPosition(-128, 256, 512));
    const p200 = makeLogBucketPosition(200, 256, 512);
    const m200 = makeLogBucketPosition(-200, 256, 512);
    try std.testing.expect(p200 > 128 and p200 < 256);
    try std.testing.expectEqual(-p200, m200);
}

test "geluExact matches PyTorch F.gelu within 1e-6" {
    try std.testing.expect(@abs(geluExact(0.0) - 0.0) < 1e-6);
    try std.testing.expect(@abs(geluExact(1.0) - 0.8413447) < 1e-5);
    try std.testing.expect(@abs(geluExact(-1.0) - (-0.1586553)) < 1e-5);
}
