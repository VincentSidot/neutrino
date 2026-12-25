//! Blocks of the Qwen4 MoE family (`qwen4exp`): Hyper-Connections (4 residual
//! streams), hybrid Gated DeltaNet + Qwen Sparse Attention (3:1), Per-Layer
//! N-Gram Embedding (PLE / Engram) on layer 1, and 256+1 Sparse MoE.
//!
//! Semantics read from llama.cpp `4e79b8616` (`src/models/qwen4exp.cpp`,
//! `src/models/delta-net-base.cpp`, `ggml/src/ggml-cpu/ops.cpp`) and checked
//! against the downloaded Unsloth `UD-IQ4_XS` GGUF header.

const std = @import("std");
const quant = @import("quant");
const model = @import("model");
const desc = model.desc;

/// Operations of Qwen4 blocks (level 0 specification).
pub const layer = @import("layer.zig");
/// Batched prefill operations of Qwen4 blocks (`rows = 32..64`, shared state).
pub const prefill = @import("prefill.zig");
/// SealKV 4-bit QSA KV compression (`RHT256 + asymmetric q4_1 blk32 + F16 sink`).
pub const sealkv = @import("sealkv.zig");
/// Twig parallel tree speculative decoding helpers and NVPTX GDN kernels (`#97`, arXiv:2608.01651).
pub const twig = @import("twig.zig");
/// EVICT MoE-aware adaptive draft tree truncation for speculative decoding (`#102`, arXiv:2605.00342).
pub const evict = @import("evict.zig");

/// Dimensions of a Qwen4 (`qwen4exp`) model.
pub const Dims = struct {
    /// Width of one residual stream (`embedding_length`, 2048).
    d_model: u32,
    /// Number of Hyper-Connection streams (`hyper_connection.count`, 4).
    hc_mult: u32,
    /// Low-rank bottleneck of Hyper-Connection mixers (`hyper_connection.low_rank`, 256).
    hc_low_rank: u32,
    /// QSA query heads (`attention.head_count`, 16).
    n_head: u32,
    /// QSA KV heads (`attention.head_count_kv`, 2).
    n_kv_head: u32,
    /// QSA head dimension (`attention.key_length`, 256).
    head_dim: u32,
    /// Rotary dimensions per QSA head (`rope.dimension_count`, 64).
    rope_dims: u32,
    /// RoPE base frequency (`rope.freq_base`, 1e7).
    rope_freq_base: f32,
    /// QSA indexer heads (`attention.indexer.head_count`, 4).
    indexer_heads: u32,
    /// QSA indexer key dimension (`attention.indexer.key_length`, 128).
    indexer_dim: u32,
    /// QSA indexer token budget (`attention.indexer.top_k`, 2048).
    indexer_top_k: u32,
    /// QSA indexer block pooling factor (`attention.compress_ratios`, 4).
    compress_ratio: u32,
    /// DeltaNet short conv kernel (`ssm.conv_kernel`, 4).
    ssm_conv_kernel: u32,
    /// DeltaNet state dimension per head (`ssm.state_size`, 128).
    ssm_state_size: u32,
    /// DeltaNet Q/K heads (`ssm.group_count`, 16).
    ssm_n_group: u32,
    /// DeltaNet V heads (`ssm.time_step_rank`, 32).
    ssm_dt_rank: u32,
    /// DeltaNet inner value width (`ssm.inner_size`, 4096).
    ssm_d_inner: u32,
    /// Routed experts per layer (`expert_count`, 256).
    n_expert: u32,
    /// Routed experts active per token (`expert_used_count`, 8).
    top_k: u32,
    /// Hidden width of one routed expert (`expert_feed_forward_length`, 512).
    d_ff: u32,
    /// Hidden width of the shared expert (`expert_shared_feed_forward_length`, 512).
    d_ff_shared: u32,
    /// Flattened PLE input width (`16 * 128 = 2048`).
    ple_dim: u32,
    /// PLE dilated causal conv kernel (`ple.conv_kernel`, 4).
    ple_conv_kernel: u32,
    /// PLE n-gram size / conv dilation (`ple.ngram_size`, 3).
    ple_ngram_size: u32,
    /// Vocabulary rows (`248320`).
    vocab: u32,
    /// RMS norm epsilon (`attention.layer_norm_rms_epsilon`, 1e-6).
    norm_eps: f32,

    /// Combined width of all Hyper-Connection streams (`hc_mult * d_model`).
    pub fn hcDim(self: Dims) u32 {
        return self.hc_mult * self.d_model;
    }

    /// Channel width of the DeltaNet Q+K+V short convolution (`2*16*128 + 32*128 = 8192`).
    pub fn ssmConvChannels(self: Dims) u32 {
        return 2 * self.ssm_n_group * self.ssm_state_size + self.ssm_d_inner;
    }

    /// Twig tree speculative decoding helpers (`#97`), re-exported for harnesses importing `models`.
    pub const twig_api = twig;
    /// EVICT MoE-aware adaptive draft tree pruning helpers (`#102`), re-exported for harnesses importing `models`.
    pub const evict_api = evict;
};

/// Attention mechanism of a Qwen4 layer.
pub const LayerKind = enum {
    /// Linear recurrent attention (Gated DeltaNet, 3 out of 4 layers).
    delta_net,
    /// Qwen Sparse Attention with k-pool block indexer (1 out of 4 layers).
    qsa,
};

/// Compile-time configuration of one Qwen4 layer visit.
pub const LayerConfig = struct {
    dims: Dims,
    kind: LayerKind,
    /// Whether this layer injects the host-gathered PLE / Engram embedding (`blk.1`).
    has_ple: bool = false,
    /// Context limit, used to size QSA indexer caches.
    max_ctx: u32 = 4096,
    /// Token rows per step.
    max_rows: u32 = 1,
    /// Number of state ring slots owned by the backing state arena (`0` = `max_rows`).
    /// Companion batched-prefill engines set this to the decode engine's `max_rows`
    /// so shared `ssm_state` / `ssm_conv` / `ple_conv` rings match bit-for-bit.
    state_rows: u32 = 0,
    /// Compile the batched-prefill kernel plan instead of the decode plan.
    is_prefill: bool = false,
    /// Storage format of QSA KV cache (`.f16` default, `.q8_0` for 8-bit KV, `.q4_1` for SealKV 4-bit KV + int8 pooled indexer keys).
    kv_format: quant.Format = .f16,
    /// Per-QSA-layer VRAM hot LRU cache size in 4-token blocks (0 = disabled;
    /// requires `.q8_0` or `.q4_1` and power-of-2 >= 64).
    kv_hot_blocks: u32 = 0,
    /// Concurrent active sequence slots (`1` = contiguous single-sequence,
    /// `> 1` = paged KV/indexer tables and multi-slot GDN/conv/PLE/sink state).
    max_slots: u32 = 1,
    /// Tokens per KV / indexer page when `max_slots > 1` (power of 2, multiple of 4).
    page_size: u32 = 64,
    /// Enable per-expert `u64[n_expert]` indirection + `moe_log` for elastic VRAM (`#22`).
    elastic_vram: bool = false,
    /// Full-context QSA KV lives in zero-copy pinned host RAM; enables deduplicated
    /// per-layer VRAM staging for sparse prefill (`#65`).
    kv_host: bool = false,

    /// Effective state ring depth for `ssm_conv` and `ple_conv`, and solo rollback ring for `ssm_state`.
    pub fn stateRows(self: LayerConfig) u32 {
        return if (self.state_rows > 0) self.state_rows else self.max_rows;
    }

    /// Unified `ssm_state` slot pool capacity: serves both the solo MTP rollback
    /// ring (`stateRows()`) and parallel multi-client sequences (`max_slots`).
    pub fn ssmStateSlots(self: LayerConfig) u32 {
        return @max(self.stateRows(), self.max_slots);
    }
};

/// Power-of-two ring capacity for raw (unpooled) indexer keys, large enough so
/// both speculative multi-row decode and batched prefill (up to 64 rows) share
/// an identical `idx_k` layout with zero rollback clobbering.
pub fn idxRawRing(comptime compress_ratio: u32, comptime max_rows: u32) u32 {
    const need = compress_ratio + max_rows;
    var cap: u32 = 128;
    while (cap < need) cap *= 2;
    return cap;
}

const dense: []const quant.Format = &.{ .q8_0, .q6_k, .q5_k, .q4_k, .iq4_xs };
const experts: []const quant.Format = &.{ .iq4_xs, .q4_k, .q5_k, .q6_k, .q8_0, .g8i8 };
const float32: []const quant.Format = &.{.f32};
const brain16: []const quant.Format = &.{.bf16};
const float16: []const quant.Format = &.{.f16};

fn vec(comptime field: []const u8, comptime name: []const u8, comptime shape: []const u64) desc.TensorSlot {
    return .{ .field = field, .name = name, .shape = shape, .accept = float32 };
}

fn mat(comptime field: []const u8, comptime name: []const u8, comptime shape: []const u64) desc.TensorSlot {
    return .{ .field = field, .name = name, .shape = shape, .accept = dense };
}

fn expMat(comptime field: []const u8, comptime name: []const u8, comptime shape: []const u64, comptime top_k: u32) desc.TensorSlot {
    return .{ .field = field, .name = name, .shape = shape, .accept = experts, .traffic = .{ .outer = top_k } };
}

/// Token embedding lookup replicated into the `hc_mult` residual streams (`res_hc`).
pub fn Embed(comptime dims: Dims) type {
    return struct {
        /// Block kind, for diagnostics.
        pub const kind = "qwen4.Embed";
        /// Weights.
        pub const tensors: []const desc.TensorSlot = &.{
            .{ .field = "table", .name = "token_embd.weight", .shape = &.{ dims.d_model, dims.vocab }, .accept = dense, .traffic = .{ .outer = 1 } },
        };
        /// Registers read before being written.
        pub const reads: []const []const u8 = &.{"tokens"};
        /// Registers written.
        pub const writes: []const []const u8 = &.{ "embd", "res_hc" };
        /// Level 0.
        pub const ops: []const desc.Phase = layer.EmbedOps(dims).list;
        /// Level 1: small operations packed in sequences.
        pub const phases: []const desc.Phase = desc.pack(ops);
    };
}

/// One Qwen4 decoder layer: optional PLE injection (`blk.1`), Hyper-Connection
/// pre-mix, Gated DeltaNet or QSA, Hyper-Connection post-combine, MoE + shared
/// expert, and Hyper-Connection post-combine.
pub fn Layer(comptime cfg: LayerConfig) type {
    const dims = cfg.dims;
    const width = dims.d_model;
    const hc_dim = dims.hcDim();
    const conv_ch = dims.ssmConvChannels();
    const qkvz_rows = conv_ch + dims.ssm_d_inner;
    const q_full_rows = dims.n_head * dims.head_dim * 2;
    const kv_rows = dims.n_kv_head * dims.head_dim;

    return struct {
        /// Block kind, for diagnostics.
        pub const kind = switch (cfg.kind) {
            .delta_net => if (cfg.has_ple) "qwen4.DeltaNetPleLayer" else "qwen4.DeltaNetLayer",
            .qsa => "qwen4.QsaLayer",
        };

        /// Weights of the physical layer.
        pub const tensors: []const desc.TensorSlot = hc_tensors ++
            (if (cfg.has_ple) ple_tensors else no_tensors) ++
            (switch (cfg.kind) {
                .delta_net => deltanet_tensors,
                .qsa => qsa_tensors,
            }) ++
            moe_tensors;

        /// Persistent per-visit state.
        pub const state: []const desc.StateSlot = (if (cfg.has_ple) ple_state else no_state) ++
            switch (cfg.kind) {
                .delta_net => deltanet_state,
                .qsa => qsa_state,
            };

        /// Registers read before being written.
        pub const reads: []const []const u8 = if (cfg.has_ple) &.{ "res_hc", "ple_embd" } else &.{"res_hc"};
        /// Registers written.
        pub const writes: []const []const u8 = &.{"res_hc"};

        /// Level 0.
        pub const ops: []const desc.Phase = if (cfg.is_prefill) prefill.Ops(cfg).phases else layer.Ops(cfg).list;
        /// Level 1: fused projections/SwiGLU and small operations packed in sequences.
        /// For `is_prefill`, `ops` is already the single fused prefill plan, so `phases`
        /// is omitted to avoid emitting duplicate kernels.
        pub const phases: ?[]const desc.Phase = if (cfg.is_prefill) null else layer.Ops(cfg).fused;

        const no_tensors: []const desc.TensorSlot = &.{};
        const no_state: []const desc.StateSlot = &.{};

        const hc_tensors: []const desc.TensorSlot = &.{
            vec("hc_attn_norm", "blk.{l}.hc_attn_norm.weight", &.{hc_dim}),
            mat("hc_attn_down_inject", "blk.{l}.hc_attn_down_inject.weight", &.{ hc_dim, dims.hc_low_rank + dims.hc_mult }),
            mat("hc_attn_up", "blk.{l}.hc_attn_up.weight", &.{ dims.hc_low_rank, hc_dim }),
            vec("hc_ffn_norm", "blk.{l}.hc_ffn_norm.weight", &.{hc_dim}),
            mat("hc_ffn_down_inject", "blk.{l}.hc_ffn_down_inject.weight", &.{ hc_dim, dims.hc_low_rank + dims.hc_mult }),
            mat("hc_ffn_up", "blk.{l}.hc_ffn_up.weight", &.{ dims.hc_low_rank, hc_dim }),
        };

        const ple_tensors: []const desc.TensorSlot = &.{
            .{ .field = "ple_key", .name = "blk.{l}.ple_key.weight", .shape = &.{ dims.ple_dim, hc_dim }, .accept = brain16 },
            .{ .field = "ple_value", .name = "blk.{l}.ple_value.weight", .shape = &.{ dims.ple_dim, width }, .accept = brain16 },
            .{ .field = "ple_conv1d", .name = "blk.{l}.ple_conv1d.weight", .shape = &.{ dims.ple_conv_kernel, hc_dim }, .accept = float16 },
            vec("ple_norm_key", "blk.{l}.ple_norm_key.weight", &.{hc_dim}),
            vec("ple_norm_query", "blk.{l}.ple_norm_query.weight", &.{hc_dim}),
            vec("ple_norm_conv", "blk.{l}.ple_norm_conv.weight", &.{hc_dim}),
        };

        const deltanet_tensors: []const desc.TensorSlot = &.{
            mat("attn_qkv_gate", "blk.{l}.attn_qkv_gate.weight", &.{ width, qkvz_rows }),
            mat("ssm_beta_alpha", "blk.{l}.ssm_beta_alpha.weight", &.{ width, 2 * dims.ssm_dt_rank }),
            vec("ssm_conv1d", "blk.{l}.ssm_conv1d.weight", &.{ dims.ssm_conv_kernel, conv_ch }),
            vec("ssm_a", "blk.{l}.ssm_a", &.{dims.ssm_dt_rank}),
            vec("ssm_dt_bias", "blk.{l}.ssm_dt.bias", &.{dims.ssm_dt_rank}),
            vec("ssm_norm", "blk.{l}.ssm_norm.weight", &.{dims.ssm_state_size}),
            mat("ssm_out", "blk.{l}.ssm_out.weight", &.{ dims.ssm_d_inner, width }),
        };

        const qsa_tensors: []const desc.TensorSlot = &.{
            mat("attn_q", "blk.{l}.attn_q.weight", &.{ width, q_full_rows }),
            mat("attn_k", "blk.{l}.attn_k.weight", &.{ width, kv_rows }),
            mat("attn_v", "blk.{l}.attn_v.weight", &.{ width, kv_rows }),
            mat("attn_output", "blk.{l}.attn_output.weight", &.{ dims.n_head * dims.head_dim, width }),
            vec("attn_q_norm", "blk.{l}.attn_q_norm.weight", &.{dims.head_dim}),
            vec("attn_k_norm", "blk.{l}.attn_k_norm.weight", &.{dims.head_dim}),
            .{ .field = "indexer_q_proj", .name = "blk.{l}.indexer.q_proj.weight", .shape = &.{ width, dims.indexer_heads * dims.indexer_dim }, .accept = brain16 },
            .{ .field = "indexer_k_proj", .name = "blk.{l}.indexer.k_proj.weight", .shape = &.{ width, dims.indexer_dim }, .accept = brain16 },
            vec("indexer_q_norm", "blk.{l}.indexer.q_norm.weight", &.{dims.indexer_dim}),
            vec("indexer_k_norm", "blk.{l}.indexer.k_norm.weight", &.{dims.indexer_dim}),
        };

        const moe_tensors: []const desc.TensorSlot = &.{
            vec("ffn_gate_inp", "blk.{l}.ffn_gate_inp.weight", &.{ width, dims.n_expert }),
            expMat("ffn_gate_exps", "blk.{l}.ffn_gate_exps.weight", &.{ width, dims.d_ff, dims.n_expert }, dims.top_k),
            expMat("ffn_up_exps", "blk.{l}.ffn_up_exps.weight", &.{ width, dims.d_ff, dims.n_expert }, dims.top_k),
            expMat("ffn_down_exps", "blk.{l}.ffn_down_exps.weight", &.{ dims.d_ff, width, dims.n_expert }, dims.top_k),
            vec("ffn_gate_inp_shexp", "blk.{l}.ffn_gate_inp_shexp.weight", &.{width}),
            mat("ffn_gate_shexp", "blk.{l}.ffn_gate_shexp.weight", &.{ width, dims.d_ff_shared }),
            mat("ffn_up_shexp", "blk.{l}.ffn_up_shexp.weight", &.{ width, dims.d_ff_shared }),
            mat("ffn_down_shexp", "blk.{l}.ffn_down_shexp.weight", &.{ dims.d_ff_shared, width }),
        };

        const ple_state: []const desc.StateSlot = &.{
            .{ .field = "ple_conv", .kind = .{ .shift = .{ .lags = (dims.ple_conv_kernel - 1) * dims.ple_ngram_size, .channels = hc_dim } } },
        };

        const deltanet_state: []const desc.StateSlot = &.{
            .{ .field = "ssm_conv", .kind = .{ .shift = .{ .lags = dims.ssm_conv_kernel - 1, .channels = conv_ch } } },
            // Unified pool of `ssmStateSlots()` snapshots (`max(stateRows(), max_slots)`):
            // solo multi-row decode uses slots `0..stateRows()-1` as a rollback ring;
            // multi-client mode assigns one slot per active sequence.
            .{ .field = "ssm_state", .kind = .{ .recurrent = .{
                .elems = @as(u64, cfg.ssmStateSlots()) * dims.ssm_dt_rank * dims.ssm_state_size * dims.ssm_state_size,
                .per_slot_elems = @as(u64, dims.ssm_dt_rank) * dims.ssm_state_size * dims.ssm_state_size,
                .uses_solo_ring = true,
            } } },
        };

        const idx_i8: bool = (cfg.kv_format == .q8_0 or cfg.kv_format == .q4_1);
        const qsa_core_state: []const desc.StateSlot = &.{
            .{ .field = "kv", .kind = .{ .kv_full = .{ .heads = dims.n_kv_head, .head_dim = dims.head_dim } } },
            // Raw indexer keys live in a tiny rollback-safe ring (`idxRawRing` slots,
            // 8 KiB fixed); pooled keys store `max_ctx / compress_ratio` blocks in
            // FP32 (default) or `int8 + f32 scale` (`kv_format == .q8_0 / .q4_1`).
            .{ .field = "idx_k", .kind = .{ .recurrent = .{
                .elems = blk: {
                    const raw_ring = idxRawRing(dims.compress_ratio, cfg.stateRows());
                    const max_pools = cfg.max_ctx / dims.compress_ratio;
                    const pool_elems: u64 = if (idx_i8)
                        @as(u64, max_pools) * (dims.indexer_dim / 4 + 1)
                    else
                        @as(u64, max_pools) * dims.indexer_dim;
                    break :blk @as(u64, cfg.max_slots) * raw_ring * dims.indexer_dim + pool_elems;
                },
                .per_slot_elems = @as(u64, idxRawRing(dims.compress_ratio, cfg.stateRows())) * dims.indexer_dim,
            } } },
        };
        const qsa_base_state: []const desc.StateSlot = if (cfg.kv_format != .q4_1) qsa_core_state else qsa_core_state ++ &[_]desc.StateSlot{
            // First 16 attention-sink positions per active slot kept in exact rotated F16 in VRAM
            // (`max_slots * 32 KiB/layer` = `320 KiB` solo or `2.5 MiB` at `max_slots = 8`).
            .{ .field = "kv_sink", .kind = .{ .recurrent = .{
                .elems = @as(u64, cfg.max_slots) * sealkv.sink_tokens * 2 * dims.n_kv_head * dims.head_dim / 2,
                .per_slot_elems = @as(u64, sealkv.sink_tokens) * 2 * dims.n_kv_head * dims.head_dim / 2,
            } } },
        };

        const qsa_hot_enabled = (!cfg.is_prefill) and (cfg.kv_hot_blocks > 0);
        const qsa_state: []const desc.StateSlot = if (!qsa_hot_enabled) qsa_base_state else qsa_base_state ++ &[_]desc.StateSlot{
            // 2-tier VRAM hot LRU cache for completed 4-token `q8_0` / `q4_1` QSA blocks.
            .{ .field = "kv_hot", .kind = .{ .recurrent = .{
                .elems = blk: {
                    std.debug.assert(cfg.kv_format == .q8_0 or cfg.kv_format == .q4_1);
                    std.debug.assert(cfg.kv_hot_blocks >= 64 and std.math.isPowerOfTwo(cfg.kv_hot_blocks));
                    const pos_bytes = 2 * @as(u64, dims.n_kv_head) * cfg.kv_format.bytesFor(dims.head_dim);
                    break :blk @as(u64, cfg.kv_hot_blocks) * dims.compress_ratio * (pos_bytes / @sizeOf(f32));
                },
            } } },
            // Per-set 4-way LRU metadata (14 u32 words/set: tags[4], stamp[4],
            // last_pos[4], clock, lock). Zeroed on `Engine.reset()`.
            .{ .field = "kv_hot_meta", .kind = .{ .recurrent = .{
                .elems = @as(u64, cfg.kv_hot_blocks / 4) * 14,
            } } },
        };
    };
}

/// Final Hyper-Connection mixer (`output_hc_*`) followed by the output projection.
pub fn Head(comptime dims: Dims, comptime max_rows: u32) type {
    const hc_dim = dims.hcDim();
    return struct {
        /// Block kind, for diagnostics.
        pub const kind = "qwen4.Head";
        /// Weights.
        pub const tensors: []const desc.TensorSlot = &.{
            vec("output_hc_norm", "output_hc_norm.weight", &.{hc_dim}),
            mat("output_hc_down", "output_hc_down.weight", &.{ hc_dim, dims.hc_low_rank }),
            mat("output_hc_up", "output_hc_up.weight", &.{ dims.hc_low_rank, hc_dim }),
            mat("output", "output.weight", &.{ dims.d_model, dims.vocab }),
        };
        /// Registers read before being written.
        pub const reads: []const []const u8 = &.{"res_hc"};
        /// Registers written.
        pub const writes: []const []const u8 = &.{ "result_norm", "logits", "top1" };
        /// Level 0.
        pub const ops: []const desc.Phase = layer.HeadOps(dims, max_rows).list;
        /// Level 1: fused HC mixer and small operations packed in sequences.
        pub const phases: []const desc.Phase = layer.HeadOps(dims, max_rows).fused;
    };
}

/// MTP (`blk.40`) input preparation: `token_embd` -> `enorm`, global 8192-wide
/// `hnorm` on `mtp_h`, and 4-stream `eh_proj` into `res_hc`.
pub fn MtpPrep(comptime dims: Dims) type {
    const hc_dim = dims.hcDim();
    return struct {
        /// Block kind, for diagnostics.
        pub const kind = "qwen4.MtpPrep";
        /// Weights (`token_embd.weight` is shared with the backbone).
        pub const tensors: []const desc.TensorSlot = &.{
            .{ .field = "table", .name = "token_embd.weight", .shape = &.{ dims.d_model, dims.vocab }, .accept = dense, .traffic = .{ .outer = 1 } },
            vec("enorm", "blk.{l}.nextn.enorm.weight", &.{dims.d_model}),
            vec("hnorm", "blk.{l}.nextn.hnorm.weight", &.{hc_dim}),
            mat("eh_proj", "blk.{l}.nextn.eh_proj.weight", &.{ 2 * dims.d_model, dims.d_model }),
        };
        /// Registers read before being written.
        pub const reads: []const []const u8 = &.{ "tokens", "mtp_h" };
        /// Registers written.
        pub const writes: []const []const u8 = &.{"res_hc"};
        /// Level 0.
        pub const ops: []const desc.Phase = desc.inAliasGroup(prefill.grp_ple, layer.MtpPrepOps(dims).list);
        /// Level 1.
        pub const phases: []const desc.Phase = desc.pack(ops);
    };
}

/// MTP (`blk.40`) output head: `nextn.hc_head_*` mixer followed by shared or
/// requantized `output.weight` projection over `draft_vocab` rows and on-device
/// argmax (`top1`). When `sliced_weights` is true (e.g. Q4_K requantized prefix),
/// the tensor slot itself is narrowed to `draft_vocab` rows so unused vocab rows
/// occupy zero VRAM.
pub fn MtpHead(comptime dims: Dims, comptime max_rows: u32, comptime draft_vocab: u32, comptime sliced_weights: bool) type {
    const hc_dim = dims.hcDim();
    const weight_vocab: u32 = if (sliced_weights) draft_vocab else dims.vocab;
    return struct {
        /// Block kind, for diagnostics.
        pub const kind = "qwen4.MtpHead";
        /// Weights (`output.weight` is shared with the backbone or requantized).
        pub const tensors: []const desc.TensorSlot = &.{
            vec("output_hc_norm", "blk.{l}.nextn.hc_head_norm.weight", &.{hc_dim}),
            mat("output_hc_down", "blk.{l}.nextn.hc_head_down.weight", &.{ hc_dim, dims.hc_low_rank }),
            mat("output_hc_up", "blk.{l}.nextn.hc_head_up.weight", &.{ dims.hc_low_rank, hc_dim }),
            mat("output", "output.weight", &.{ dims.d_model, weight_vocab }),
        };
        /// Registers read before being written.
        pub const reads: []const []const u8 = &.{"res_hc"};
        /// Registers written.
        pub const writes: []const []const u8 = &.{ "result_norm", "logits", "top1" };
        /// Level 0.
        pub const ops: []const desc.Phase = layer.HeadOpsVocab(dims, max_rows, draft_vocab, true).list;
        /// Level 1: fused HC mixer and small operations packed in sequences.
        pub const phases: []const desc.Phase = layer.HeadOpsVocab(dims, max_rows, draft_vocab, true).fused;
    };
}

test "qwen4 gdn and qsa twig opt-in hooks" {
    const gdn = @import("gdn.zig");
    const qsa = @import("qsa.zig");
    const test_dims: Dims = .{
        .d_model = 2048,
        .hc_mult = 4,
        .hc_low_rank = 256,
        .n_head = 16,
        .n_kv_head = 2,
        .head_dim = 256,
        .rope_dims = 64,
        .rope_freq_base = 10_000_000.0,
        .indexer_heads = 4,
        .indexer_dim = 128,
        .indexer_top_k = 2048,
        .compress_ratio = 4,
        .ssm_conv_kernel = 4,
        .ssm_state_size = 128,
        .ssm_n_group = 16,
        .ssm_dt_rank = 32,
        .ssm_d_inner = 4096,
        .n_expert = 256,
        .top_k = 8,
        .d_ff = 512,
        .d_ff_shared = 512,
        .ple_dim = 2048,
        .ple_conv_kernel = 4,
        .ple_ngram_size = 3,
        .vocab = 248320,
        .norm_eps = 1e-6,
    };
    const gdn_ops = gdn.Ops(.{ .dims = test_dims, .kind = .delta_net });
    const qsa_ops = qsa.Ops(.{ .dims = test_dims, .kind = .qsa });
    try std.testing.expectEqual(@as(u32, 32), gdn_ops.twig_gdn_dims.n_v_heads);
    try std.testing.expectEqual(@as(u32, 16), gdn_ops.twig_gdn_dims.n_k_heads);
    try std.testing.expectEqual(@as(u32, 128), gdn_ops.twig_gdn_dims.head_dim);

    const topo = twig.TreeTopology.asymmetricTop2Top3();
    const pa = topo.packAncestors();
    try std.testing.expect(qsa_ops.twigCanAttend(pa, topo.n_nodes, 64, 5, 64 + 1));
    try std.testing.expect(!qsa_ops.twigCanAttend(pa, topo.n_nodes, 64, 5, 64 + 2));
    try std.testing.expect(std.math.isNegativeInf(qsa_ops.twigMaskScore(pa, topo.n_nodes, 64, 5, 64 + 2, 0.75)));
    try std.testing.expectEqual(@as(u32, 66), qsa_ops.twigRopePos(topo, 64, 0, 5));
}

test {
    _ = sealkv;
    _ = twig;
    _ = evict;
}
