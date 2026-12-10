//! Comptime serving specifications (`ServeSpec`) decoupling the generic serving
//! layer (`scheduler`, `elastic_moe`, `http`) from any concrete model family (`#30`).
//!
//! Adding a new model to `neutrino serve` means declaring a spec struct here
//! (with `MainModel`, optional `PrefillModel` / `DraftModel`, and feature flags)
//! without duplicating scheduling, CoW radix paging, or HTTP/SSE code.

const models = @import("models");

/// Serving specification for Qwen4-35B-A3B (Hybrid GDN + QSA, MoE 256E/8A,
/// Host PLE/Engram Shard 2, optional native MTP `blk.40`, optional Elastic MoE).
pub const qwen4 = struct {
    pub const model_id: []const u8 = "qwen4-35b-a3b";

    pub const main_model = models.qwen4_35b_a3b;
    pub const prefill_model = models.qwen4_prefill;
    pub const draft_model = models.qwen4_mtp;

    pub const has_ple: bool = true;
    pub const ple_dim: usize = main_model.dims.ple_dim;

    pub const has_idx_k: bool = true;
    pub const compress_ratio: u32 = main_model.dims.compress_ratio;
    pub const indexer_dim: u32 = main_model.dims.indexer_dim;

    pub const has_draft: bool = true;
    pub const hc_row_bytes: usize = main_model.dims.hcDim() * @sizeOf(f32);
    pub const vocab_size: usize = main_model.dims.vocab;

    pub const is_moe: bool = true;
    pub const n_layers: usize = main_model.n_layer;
    pub const n_experts: usize = main_model.dims.n_expert;
    pub const top_k: usize = main_model.dims.top_k;
    pub const d_model: u64 = main_model.dims.d_model;
    pub const d_ff: u64 = main_model.dims.d_ff;
    pub const slab_experts: usize = 64;
};

/// Default serving specification used by `neutrino serve` and compatibility aliases.
pub const default = qwen4;
