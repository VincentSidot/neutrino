//! Comptime serving specifications (`ServeSpec`) decoupling the generic serving
//! layer (`scheduler`, `elastic_moe`, `http`) from any concrete model family (`#30`).
//!
//! Adding a new model to `neutrino serve` means declaring a spec struct here
//! (with `MainModel`, optional `PrefillModel` / `DraftModel`, and feature flags)
//! without duplicating scheduling, CoW radix paging, or HTTP/SSE code.

const models = @import("models");
const sampling_presets = @import("sampling_presets.zig");

/// Serving specification for Qwen4-35B-A3B (Hybrid GDN + QSA, MoE 256E/8A,
/// Host PLE/Engram Shard 2, optional native MTP `blk.40`, optional Elastic MoE).
pub const qwen4 = struct {
    /// Public model identifier advertised by HTTP endpoints.
    pub const model_id: []const u8 = "qwen4-35b-a3b";

    /// Main decode/multi-client model definition.
    pub const main_model = models.qwen4_35b_a3b;
    /// Companion batched prefill model definition.
    pub const prefill_model = models.qwen4_prefill;
    /// Native speculative draft model definition (`blk.40` MTP).
    pub const draft_model = models.qwen4_mtp;
    /// Companion batched draft prefill model for solo MTP catch-up (`qwen4_mtp_prefill`).
    pub const draft_prefill_model = models.qwen4_mtp_prefill;

    /// True when the model uses a host-backed Per-Layer Embedding (PLE/Engram) table.
    pub const has_ple: bool = true;
    /// Width of one PLE embedding vector in `f32` elements.
    pub const ple_dim: usize = main_model.dims.ple_dim;

    /// True when full-attention layers maintain a sparse pooled `idx_k` indexer.
    pub const has_idx_k: bool = true;
    /// Token-to-pool compression ratio for the sparse indexer.
    pub const compress_ratio: u32 = main_model.dims.compress_ratio;
    /// Dimensionality of one pooled indexer key vector.
    pub const indexer_dim: u32 = main_model.dims.indexer_dim;

    /// True when native speculative drafting is supported.
    pub const has_draft: bool = true;
    /// Byte size of one Hyper-Connections residual row (`hcDim() * 4`).
    pub const hc_row_bytes: usize = main_model.dims.hcDim() * @sizeOf(f32);
    /// Vocabulary size (number of output logits).
    pub const vocab_size: usize = main_model.dims.vocab;

    /// True when the model uses sparse Mixture-of-Experts layers.
    pub const is_moe: bool = true;
    /// Number of backbone decoder layers.
    pub const n_layers: usize = main_model.n_layer;
    /// Number of routed experts per MoE layer.
    pub const n_experts: usize = main_model.dims.n_expert;
    /// Active routed experts selected per token.
    pub const top_k: usize = main_model.dims.top_k;
    /// Hidden dimension (`d_model`).
    pub const d_model: u64 = main_model.dims.d_model;
    /// Per-expert feed-forward intermediate dimension (`d_ff`).
    pub const d_ff: u64 = main_model.dims.d_ff;
    /// Granularity of one elastic VRAM slab in experts (`64` experts = `104 MiB`).
    pub const slab_experts: usize = 64;
    /// Built-in Level-3 thinking / non-thinking chat sampling defaults (`#169`).
    pub const sampling_defaults: sampling_presets.FamilyDefaults = sampling_presets.FamilyDefaults.qwen;
};

/// Default serving specification used by `neutrino serve` and compatibility aliases.
pub const default = qwen4;
