//! Static & GGUF-parsed configuration, attention-layer topology, DFlash-2 tap
//! indices, and VRAM/KV-cache sizing helpers for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! Architecture summary (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, QAT INT4 `Q4_K`):
//! - 29.6B dense Transformer, 52 layers, `hidden_size = 6656`, `intermediate_size = 19968` (SwiGLU).
//! - GQA 16:1: `32` query heads, `2` KV heads, `head_dim = 128`.
//! - Attention pattern: `[SWA-2048 + RoPE(theta=500k)] x 3 + [Full NoPE]` x 13
//!   (`39` local sliding-window layers + `13` global NoPE layers).
//! - Weightless FP32 `embed_norm` (`eps = 1e-5`), weightless FP32 QK-Norm with
//!   `qk_scale_factor = 3.87` (baked into GGUF `attn_q_norm.weight = [3.87; 128]`),
//!   full `4096`-dim sigmoid attention output gate before `o_proj`, Gemma-style
//!   sandwich RMSNorm (`rms_norm_eps = 1e-5` pre, `post_norm_eps = 1e-8` post;
//!   GGUF stores `+1` already folded in, HF checkpoints store zero-centered offsets).
//! - Final logits: `softcap * tanh((logits * output_multiplier) / softcap)` with
//!   `output_multiplier = 0.19611613513818404` (`1 / sqrt(26)`) and `softcap = 20.0`.

const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights");
const quant = @import("quant");

/// Default decoder layer count for Muse-Glimmer-1.5-30B.
pub const default_num_layers: u32 = 52;
/// Default local sliding-window attention layer count (`39`).
pub const default_num_swa_layers: u32 = 39;
/// Default global full NoPE attention layer count (`13`).
pub const default_num_full_layers: u32 = 13;
/// Default model hidden width (`6656 = 26 * 256`).
pub const default_hidden_size: u32 = 6656;
/// Default SwiGLU intermediate width (`19968 = 78 * 256`).
pub const default_intermediate_size: u32 = 19968;
/// Default vocabulary size (`200,000` BPE + `2,048` special tokens).
pub const default_vocab_size: u32 = 202_048;
/// Default query head count.
pub const default_num_heads: u32 = 32;
/// Default KV head count (`GQA 16:1`).
pub const default_num_kv_heads: u32 = 2;
/// Default per-head dimension.
pub const default_head_dim: u32 = 128;
/// Default local sliding-window size (`2048` attended tokens: `pos - 2047 ..= pos`).
pub const default_sliding_window: u32 = 2048;
/// Default maximum context length (`1M` tokens).
pub const default_max_pos_embeddings: u32 = 1_048_576;
/// Default RoPE base frequency on local SWA layers.
pub const default_rope_theta: f32 = 500_000.0;
/// Default pre-attention, pre-FFN, embed, QK, and final RMSNorm epsilon.
pub const default_rms_norm_eps: f32 = 1.0e-5;
/// Default post-attention and post-FFN sandwich RMSNorm epsilon.
pub const default_post_norm_eps: f32 = 1.0e-8;
/// Default query QK-Norm scale multiplier (`3.87`, applied with attention `1 / sqrt(128)`).
pub const default_qk_scale_factor: f32 = 3.87;
/// Default pre-softcap logit multiplier (`1 / sqrt(6656 / 256) = 1 / sqrt(26)`).
pub const default_output_multiplier: f32 = 0.19611613513818404;
/// Default Gemma-style final logit `tanh` softcap temperature.
pub const default_logit_softcap: f32 = 20.0;

/// Special token IDs from `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` / `config.json`.
pub const default_bos_token_id: u32 = 200_000;
/// Primary EOS token ID.
pub const default_eos_token_id: u32 = 200_001;
/// Secondary turn-end EOT token ID.
pub const default_eot_token_id: u32 = 200_008;
/// Padding token ID.
pub const default_pad_token_id: u32 = 200_018;

/// Number of DFlash-2 target hidden-state taps (`5 * 6656 = 33,280`, matching DFlash `fc.weight`).
pub const num_dflash_taps: usize = 5;
/// 0-indexed post-layer hidden-state tap indices for DFlash-2 (`[1, 13, 25, 37, 49]`).
/// Equivalent to pre-layer inputs `[2, 14, 26, 38, 50]` (`dflash.target_layers` in GGUF).
pub const dflash_tap_layers: [num_dflash_taps]u32 = .{ 1, 13, 25, 37, 49 };

/// `SealKV-Q4_1` bytes per 128-dim head (`64 B` packed nibbles + `4 x (f16 scale, f16 min)` = `80 B`).
pub const sealkv_q4_head_bytes: usize = 80;
/// Number of initial tokens stored in exact rotated FP32 (`Sink16`) for `SealKV-Q4_1`.
pub const sealkv_sink_tokens: u32 = 16;
/// Deterministic `RHT128` LCG seed for Muse-Glimmer `SealKV-Q4_1` (`"GLMK"`).
pub const sealkv_rht128_seed: u32 = 0x474C_4D4B;
/// Maximum supported decoder layers in fixed-size arrays.
pub const max_layers: usize = 64;
/// Default maximum speculative verification block width (`W = 1..16` for DFlash-2).
pub const default_max_block_rows: u32 = 16;
/// Default prefill chunk size in tokens (tuned for `IMMA.16832` `BM=64` Tensor Cores, `#154`).
pub const default_prefill_chunk: u32 = 256;

/// Storage precision for the 13 global NoPE full-attention KV caches.
pub const KvMode = enum {
    /// Exact FP16 K/V (`13 KiB/tok` across 13 global layers -> `416 MiB` @ 32k, `832 MiB` @ 64k).
    f16,
    /// `SealKV-Q4_1` (`RHT128 + asymmetric Q4_1 blk32 + FP32 Sink16`, `4,160 B/tok` across 13 layers
    /// -> `1.02 GiB` @ 256k, `4.06 GiB` @ 1M).
    sealkv_q4_1,

    /// Selects `.f16` for contexts `<= 65,536` and `.sealkv_q4_1` above `65,536`.
    pub fn autoForContext(max_ctx: u32) KvMode {
        return if (max_ctx <= 65_536) .f16 else .sealkv_q4_1;
    }
};

/// Errors returned while parsing or validating `GlimmerConfig`.
pub const ConfigError = error{
    UnsupportedArchitecture,
    UnsupportedLayerCount,
    UnsupportedHeadDim,
    InvalidGqaRatio,
    InvalidSlidingWindowPattern,
    InvalidDimensionAlignment,
};

/// Model architecture hyperparameters for Muse-Glimmer-1.5-30B.
pub const GlimmerConfig = struct {
    num_layers: u32 = default_num_layers,
    hidden_size: u32 = default_hidden_size,
    intermediate_size: u32 = default_intermediate_size,
    vocab_size: u32 = default_vocab_size,
    num_heads: u32 = default_num_heads,
    num_kv_heads: u32 = default_num_kv_heads,
    head_dim: u32 = default_head_dim,
    sliding_window: u32 = default_sliding_window,
    max_position_embeddings: u32 = default_max_pos_embeddings,
    rope_theta: f32 = default_rope_theta,
    rms_norm_eps: f32 = default_rms_norm_eps,
    post_norm_eps: f32 = default_post_norm_eps,
    qk_scale_factor: f32 = default_qk_scale_factor,
    output_multiplier: f32 = default_output_multiplier,
    final_logit_softcapping: f32 = default_logit_softcap,
    bos_token_id: u32 = default_bos_token_id,
    eos_token_id: u32 = default_eos_token_id,
    eot_token_id: u32 = default_eot_token_id,
    pad_token_id: u32 = default_pad_token_id,
    /// Apply weightless FP32 RMSNorm immediately after `token_embd` lookup (`true` for Muse-Glimmer).
    normalize_tok_embeddings: bool = true,
    /// Additive offset applied to the 4 per-layer sandwich norm weights:
    /// - `0.0` for GGUF checkpoints (llama.cpp GGUF converter pre-folds `+1.0`).
    /// - `1.0` for raw HuggingFace checkpoints (`MuseGlimmerTextCenteredRMSNorm`).
    /// `output_norm.weight` is always absolute (`offset = 0.0`) in both formats.
    norm_weight_offset: f32 = 0.0,
    /// RoPE element pairing on local SWA layers:
    /// - `false` (default): GPT-J interleaved adjacent pairs `[2*d, 2*d + 1]` (vendor / SGLang / GGUF NORM).
    /// - `true`: NeoX split-half `[d, d + head_dim / 2]`.
    rope_neox: bool = false,
    /// Per-layer boolean mask: `true` = local SWA + RoPE, `false` = global Full NoPE.
    sliding_window_pattern: [max_layers]bool = defaultSlidingPattern(),

    /// Returns the default `[local, local, local, full] x 13` pattern for 52 layers.
    pub fn defaultSlidingPattern() [max_layers]bool {
        var pat: [max_layers]bool = @splat(true);
        for (0..max_layers) |i| {
            pat[i] = ((i + 1) % 4) != 0;
        }
        return pat;
    }

    /// Returns the canonical Muse-Glimmer-1.5-30B GGUF configuration.
    pub fn default30B() GlimmerConfig {
        return .{};
    }

    /// Parses and validates a `GlimmerConfig` from a GGUF header (`general.architecture = "muse-glimmer"`).
    pub fn fromGgufHeader(header: *const weights.gguf.Header) ConfigError!GlimmerConfig {
        const arch = header.getString("general.architecture") catch return error.UnsupportedArchitecture;
        if (!std.mem.eql(u8, arch, "muse-glimmer") and !std.mem.eql(u8, arch, "muse_glimmer")) {
            return error.UnsupportedArchitecture;
        }

        var cfg: GlimmerConfig = .{};
        cfg.num_layers = header.getInt(u32, "muse-glimmer.block_count") catch cfg.num_layers;
        cfg.hidden_size = header.getInt(u32, "muse-glimmer.embedding_length") catch cfg.hidden_size;
        cfg.intermediate_size = header.getInt(u32, "muse-glimmer.feed_forward_length") catch cfg.intermediate_size;
        cfg.vocab_size = header.getInt(u32, "muse-glimmer.vocab_size") catch cfg.vocab_size;
        cfg.num_heads = header.getInt(u32, "muse-glimmer.attention.head_count") catch cfg.num_heads;
        cfg.num_kv_heads = header.getInt(u32, "muse-glimmer.attention.head_count_kv") catch cfg.num_kv_heads;
        cfg.head_dim = header.getInt(u32, "muse-glimmer.attention.key_length") catch cfg.head_dim;
        cfg.sliding_window = header.getInt(u32, "muse-glimmer.attention.sliding_window") catch cfg.sliding_window;
        cfg.max_position_embeddings = header.getInt(u32, "muse-glimmer.context_length") catch cfg.max_position_embeddings;

        cfg.rope_theta = optFloat(header, "muse-glimmer.rope.freq_base", cfg.rope_theta);
        cfg.rms_norm_eps = optFloat(header, "muse-glimmer.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
        cfg.output_multiplier = optFloat(header, "muse-glimmer.logit_scale", cfg.output_multiplier);
        cfg.final_logit_softcapping = optFloat(header, "muse-glimmer.final_logit_softcapping", cfg.final_logit_softcapping);

        cfg.bos_token_id = header.getInt(u32, "tokenizer.ggml.bos_token_id") catch cfg.bos_token_id;
        cfg.eos_token_id = header.getInt(u32, "tokenizer.ggml.eos_token_id") catch cfg.eos_token_id;
        cfg.eot_token_id = header.getInt(u32, "tokenizer.ggml.eot_token_id") catch cfg.eot_token_id;
        cfg.pad_token_id = header.getInt(u32, "tokenizer.ggml.padding_token_id") catch cfg.pad_token_id;

        // GGUF checkpoints store `+1.0` already folded into the four per-layer norms.
        cfg.norm_weight_offset = 0.0;

        if (header.get("muse-glimmer.attention.sliding_window_pattern")) |raw_val| {
            switch (raw_val) {
                .array => |arr| switch (arr) {
                    .boolean => |flags| {
                        if (flags.len != cfg.num_layers or flags.len > max_layers) {
                            return error.InvalidSlidingWindowPattern;
                        }
                        for (flags, 0..) |is_swa, i| cfg.sliding_window_pattern[i] = is_swa;
                    },
                    else => return error.InvalidSlidingWindowPattern,
                },
                else => return error.InvalidSlidingWindowPattern,
            }
        }

        try cfg.validate();
        return cfg;
    }

    /// Validates structural invariants required by the `sm_86` kernels.
    pub fn validate(self: *const GlimmerConfig) ConfigError!void {
        if (self.num_layers == 0 or self.num_layers > max_layers) return error.UnsupportedLayerCount;
        if (self.head_dim != 128) return error.UnsupportedHeadDim;
        if (self.num_kv_heads == 0 or self.num_heads == 0 or (self.num_heads % self.num_kv_heads) != 0) {
            return error.InvalidGqaRatio;
        }
        if ((self.hidden_size % 256) != 0 or (self.intermediate_size % 256) != 0) {
            return error.InvalidDimensionAlignment;
        }
    }

    /// Returns `true` if `layer` is a local sliding-window attention layer (with RoPE).
    pub fn isSlidingAttention(self: *const GlimmerConfig, layer: u32) bool {
        std.debug.assert(layer < self.num_layers);
        return self.sliding_window_pattern[layer];
    }

    /// Returns `true` if `layer` is a global full-context NoPE attention layer.
    pub fn isFullAttention(self: *const GlimmerConfig, layer: u32) bool {
        return !self.isSlidingAttention(layer);
    }

    /// Returns the total number of local sliding-window attention layers (`39` for 30B).
    pub fn numSwaLayers(self: *const GlimmerConfig) u32 {
        var count: u32 = 0;
        for (0..self.num_layers) |i| {
            if (self.sliding_window_pattern[i]) count += 1;
        }
        return count;
    }

    /// Returns the total number of global full NoPE attention layers (`13` for 30B).
    pub fn numFullLayers(self: *const GlimmerConfig) u32 {
        return self.num_layers - self.numSwaLayers();
    }

    /// Maps a global layer index `layer` to its dense index `0 .. numSwaLayers() - 1`
    /// in the SWA ring KV pool, or `null` if `layer` is a full-attention layer.
    pub fn swaLayerIndex(self: *const GlimmerConfig, layer: u32) ?u32 {
        if (!self.isSlidingAttention(layer)) return null;
        var idx: u32 = 0;
        for (0..layer) |i| {
            if (self.sliding_window_pattern[i]) idx += 1;
        }
        return idx;
    }

    /// Maps a global layer index `layer` to its dense index `0 .. numFullLayers() - 1`
    /// in the Full NoPE KV pool, or `null` if `layer` is a sliding-window layer.
    pub fn fullLayerIndex(self: *const GlimmerConfig, layer: u32) ?u32 {
        if (!self.isFullAttention(layer)) return null;
        var idx: u32 = 0;
        for (0..layer) |i| {
            if (!self.sliding_window_pattern[i]) idx += 1;
        }
        return idx;
    }

    /// Returns the DFlash-2 tap slot `0..4` if `layer` is one of `[1, 13, 25, 37, 49]`, else `null`.
    pub fn dflashTapSlot(layer: u32) ?u32 {
        inline for (dflash_tap_layers, 0..) |tap_layer, idx| {
            if (layer == tap_layer) return @intCast(idx);
        }
        return null;
    }

    /// Total query projection width (`num_heads * head_dim = 4096`).
    pub fn qDim(self: *const GlimmerConfig) u32 {
        return self.num_heads * self.head_dim;
    }

    /// Total key/value projection width (`num_kv_heads * head_dim = 256`).
    pub fn kvDim(self: *const GlimmerConfig) u32 {
        return self.num_kv_heads * self.head_dim;
    }

    /// Ring-buffer slot capacity per local SWA layer.
    /// Adding `max_batch_rows` ensures a batched write of up to `max_batch_rows` tokens
    /// never overwrites entries still inside the first token's `[pos - (W-1) ..= pos]` window.
    pub fn swaRingCap(self: *const GlimmerConfig, max_batch_rows: u32) u32 {
        return self.sliding_window + @max(max_batch_rows, 1);
    }

    /// Fixed VRAM bytes for all local SWA-2048 F16 ring K/V caches (`~80.4 MiB` at `batch=64`).
    pub fn swaKvBytes(self: *const GlimmerConfig, max_batch_rows: u32) u64 {
        const ring_cap: u64 = self.swaRingCap(max_batch_rows);
        const per_pos_bytes: u64 = 2 * @as(u64, self.kvDim()) * @sizeOf(u16); // K + V in F16
        return @as(u64, self.numSwaLayers()) * ring_cap * per_pos_bytes;
    }

    /// VRAM bytes for all global NoPE full-attention K/V caches at `max_ctx` under `kv_mode`.
    pub fn fullKvBytes(self: *const GlimmerConfig, max_ctx: u32, kv_mode: KvMode) u64 {
        const n_full: u64 = self.numFullLayers();
        const per_pos_bytes: u64 = switch (kv_mode) {
            .f16 => 2 * @as(u64, self.kvDim()) * @sizeOf(u16),
            .sealkv_q4_1 => 2 * @as(u64, self.num_kv_heads) * sealkv_q4_head_bytes,
        };
        return n_full * @as(u64, max_ctx) * per_pos_bytes;
    }

    /// VRAM bytes for rotated FP32 `Sink16` tokens on global NoPE layers (`0` for `.f16` mode).
    pub fn fullSinkBytes(self: *const GlimmerConfig, max_ctx: u32, kv_mode: KvMode) u64 {
        if (kv_mode != .sealkv_q4_1) return 0;
        const sink_n: u64 = @min(max_ctx, sealkv_sink_tokens);
        const per_pos_bytes: u64 = 2 * @as(u64, self.kvDim()) * @sizeOf(f32);
        return @as(u64, self.numFullLayers()) * sink_n * per_pos_bytes;
    }

    /// Exact theoretical weight footprint for the QAT INT4 `Q4_K` + `F32` norm GGUF (`~14.60 GiB`).
    pub fn estimateQ4KWeightsBytes(self: *const GlimmerConfig) u64 {
        const h: u64 = self.hidden_size;
        const inter: u64 = self.intermediate_size;
        const v: u64 = self.vocab_size;
        const qd: u64 = self.qDim();
        const kvd: u64 = self.kvDim();
        const hd: u64 = self.head_dim;

        const q4k = quant.Format.q4_k;
        const emb_bytes = q4k.bytesFor(h) * v;
        const lm_head_bytes = q4k.bytesFor(h) * v;
        const out_norm_bytes = h * @sizeOf(f32);

        const layer_q4k_bytes =
            q4k.bytesFor(h) * qd + // attn_q
            q4k.bytesFor(h) * kvd + // attn_k
            q4k.bytesFor(h) * kvd + // attn_v
            q4k.bytesFor(h) * qd + // attn_gate
            q4k.bytesFor(qd) * h + // attn_output
            q4k.bytesFor(h) * inter + // ffn_gate
            q4k.bytesFor(h) * inter + // ffn_up
            q4k.bytesFor(inter) * h; // ffn_down
        const layer_norm_bytes = 4 * h * @sizeOf(f32) + 2 * hd * @sizeOf(f32);

        return emb_bytes + lm_head_bytes + out_norm_bytes +
            @as(u64, self.num_layers) * (layer_q4k_bytes + layer_norm_bytes);
    }

    /// Estimates full GPU VRAM breakdown for `max_ctx`, `kv_mode`, and `max_batch_rows`.
    pub fn estimateVramBreakdown(
        self: *const GlimmerConfig,
        max_ctx: u32,
        kv_mode: KvMode,
        max_batch_rows: u32,
    ) VramBreakdown {
        const w = self.estimateQ4KWeightsBytes();
        const swa = self.swaKvBytes(max_batch_rows);
        const full = self.fullKvBytes(max_ctx, kv_mode);
        const sink = self.fullSinkBytes(max_ctx, kv_mode);
        const scratch = estimateScratchBytes(self, max_batch_rows);
        return .{
            .weights_bytes = w,
            .swa_kv_bytes = swa,
            .full_kv_bytes = full,
            .full_sink_bytes = sink,
            .scratch_bytes = scratch,
            .total_bytes = w + swa + full + sink + scratch,
        };
    }
};

fn optFloat(header: *const weights.gguf.Header, key: []const u8, fallback: f32) f32 {
    const raw = header.get(key) orelse return fallback;
    return switch (raw) {
        .float32 => |v| v,
        .float64 => |v| @floatCast(v),
        else => fallback,
    };
}

/// Computes scratch activation + Q8_1 + Split-K + logit buffer bytes for `max_rows`.
pub fn estimateScratchBytes(cfg: *const GlimmerConfig, max_rows: u32) u64 {
    const r: u64 = @max(max_rows, 1);
    const h: u64 = cfg.hidden_size;
    const inter: u64 = cfg.intermediate_size;
    const qd: u64 = cfg.qDim();
    const kvd: u64 = cfg.kvDim();
    const v: u64 = cfg.vocab_size;

    const max_q8_cols: u64 = @max(h, @max(qd, inter));
    const max_q8_blocks: u64 = max_q8_cols / 32;
    const max_splits: u64 = 32;

    var bytes: u64 = 0;
    bytes += r * h * @sizeOf(f32) * 3; // hidden, norm/branch, residual scratch
    bytes += r * qd * @sizeOf(f32) * 3; // q, attn_out, attn_gate
    bytes += r * kvd * @sizeOf(f32) * 2; // k, v
    bytes += r * inter * @sizeOf(f32) * 2; // ffn_gate, ffn_up
    bytes += r * max_q8_cols; // x_q8 bytes
    bytes += r * max_q8_blocks * @sizeOf(f32) * 2; // x_sc, x_sum
    bytes += r * @as(u64, cfg.num_heads) * max_splits * @as(u64, cfg.head_dim) * @sizeOf(f32); // part_o
    bytes += r * @as(u64, cfg.num_heads) * max_splits * @sizeOf(f32) * 2; // part_m, part_l
    bytes += r * v * @sizeOf(f32); // logits
    bytes += r * @sizeOf(u32) * 2; // token_ids, pos_ids
    bytes += r * 256 * (@sizeOf(f32) + @sizeOf(u32)) + r * (@sizeOf(f32) + @sizeOf(u32)); // argmax partials + out
    bytes += (cfg.head_dim / 2) * @sizeOf(f32); // rope inv_freq table
    return bytes;
}

/// Runtime options passed to `GlimmerEngine.init`.
pub const EngineConfig = struct {
    /// Maximum context length supported by the 13 global NoPE KV caches (`4096`..`1_048_576`).
    max_ctx: u32 = 32_768,
    /// Initial dynamic Full-KV pool capacity (`<= max_ctx`); grows on demand up to `max_ctx`
    /// (`64k -> 128k -> 256k -> 512k -> 1M`) and reclaims on session reset (`0` = allocate `max_ctx` eagerly).
    initial_kv_cap: u32 = 65_536,
    /// Explicit KV storage mode for global NoPE layers (`null` = automatic `.f16` <= 64k, `.sealkv_q4_1` > 64k).
    kv_mode: ?KvMode = null,
    /// Keep untied `token_embd.weight` (`721 MiB`) host-mmap'd instead of resident in VRAM (`0.00 ms` lookup cost).
    host_token_embd: bool = true,
    /// Maximum batch chunk size for `forwardBlock` / `prefill` (`>= 16` for DFlash-2 `W=16` verify).
    max_batch_rows: u32 = default_prefill_chunk,
    /// Hard VRAM safety ceiling (`22 GiB` default for desktop safety).
    vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes,
    /// Optional override for RoPE pairing (`null` = use `GlimmerConfig.rope_neox`).
    rope_neox_override: ?bool = null,
    /// Optional override for sandwich norm weight offset (`null` = use GGUF `0.0`).
    norm_weight_offset_override: ?f32 = null,
    /// Optional runtime FP16 LoRA adapter path (PEFT dir or GGUF LoRA, `#153`).
    lora_path: ?[]const u8 = null,
    /// User LoRA scale multiplier (`0.0` = bit-exact bypass, `1.0` = nominal, `#153`).
    lora_scale: f32 = 1.0,
    /// LoRA application mode (`auto`/`runtime` supported on Q4_K QAT; `loadtime` rejected, `#153`).
    lora_mode: weights.lora.ApplyMode = .auto,
    /// Optional byte-level weight-loading progress hook (`#188`).
    load_progress: ?cuda.transfer.ByteProgressHook = null,
};

/// Detailed GPU memory breakdown reported by `GlimmerEngine.vramBreakdown`.
pub const VramBreakdown = struct {
    weights_bytes: u64 = 0,
    lora_bytes: u64 = 0,
    swa_kv_bytes: u64 = 0,
    full_kv_bytes: u64 = 0,
    full_sink_bytes: u64 = 0,
    scratch_bytes: u64 = 0,
    total_bytes: u64 = 0,

    /// Returns `total_bytes` in MiB.
    pub fn totalMiB(self: VramBreakdown) f64 {
        return @as(f64, @floatFromInt(self.total_bytes)) / (1024.0 * 1024.0);
    }

    /// Returns `total_bytes` in GiB.
    pub fn totalGiB(self: VramBreakdown) f64 {
        return @as(f64, @floatFromInt(self.total_bytes)) / (1024.0 * 1024.0 * 1024.0);
    }
};
