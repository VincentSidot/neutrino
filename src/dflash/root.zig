//! Generic pure-Zig NVPTX **DFlash-2** (`DFlash2DraftModel`) block-diffusion
//! speculative drafter engine (`#150`).
//!
//! Model-agnostic across NemoChonk (`d=3072, k=4, B=16`), Qwen4 (`d=2048, k=2, B=8`),
//! and Muse-Glimmer (`d=6656, k=2, B=16`, native GGUF `Q4_K`), with zero-VRAM host
//! `mmap` for `CandidateSelector` codebooks and zero-extra-pass Tree-DFlash2 expansion.

/// Configuration parser for HF `config.json` and GGUF `dflash.*` metadata.
pub const config = @import("config.zig");
/// Safetensors (`BF16 -> Q8_0/Q4_0`) & GGUF (`Q4_K`) checkpoint loader + GPU uploader.
pub const loader = @import("loader.zig");
/// Exact low-rank bilinear `CandidateSelector` (linear walk & Tree-DFlash2) + CPU twins.
pub const selector = @import("selector.zig");
/// `DFlash2Engine` public runtime API (`updateContextKv`, `rollbackKv`, `draftBlock`).
pub const engine = @import("engine.zig");
/// Shared `DraftDist`, descending top-K extraction, and SplitMix64 uniform helpers (`#164`).
pub const sampling = @import("sampling.zig");
/// Shared serving hook interfaces, entropy/thinking trackers, and LaTER top-K analysis (`#162`).
pub const serve_hooks = @import("serve_hooks.zig");

/// Compact stack-resident stochastic draft proposal distribution `q(x)`.
pub const DraftDist = sampling.DraftDist;
/// Generic token callback sink parameterized on adapter error type (`#162`).
pub const TokenSink = serve_hooks.TokenSink;

/// Parsed `DFlash2DraftModel` configuration.
pub const DFlashConfig = config.DFlashConfig;
/// Per-layer attention pattern (`sliding_attention` or `full_attention`).
pub const LayerAttentionType = config.LayerAttentionType;
/// Target hidden-state tap mode (`hidden_states` or `block_readout`).
pub const TapMode = config.TapMode;

/// Zero-VRAM host memory-mapped checkpoint descriptor.
pub const HostCheckpoint = loader.HostCheckpoint;
/// Contiguous GPU weights slab for a DFlash-2 backbone.
pub const GpuWeights = loader.GpuWeights;
/// On-GPU linear weight quantization format (`q8_0`, `q4_0`, `q4_k`).
pub const WeightFormat = loader.WeightFormat;

/// Low-rank bilinear transition scorer, linear walker, and Tree-DFlash2 builder.
pub const CandidateSelector = selector.CandidateSelector;
/// Zero-copy host `mmap` view over BF16 predecessor/successor codebooks.
pub const CodebookView = selector.CodebookView;
/// Topological best-first candidate verification tree.
pub const CandidateTree = selector.CandidateTree;
/// One node in a `CandidateTree`.
pub const TreeNode = selector.TreeNode;
/// Configuration for Tree-DFlash2 best-first expansion.
pub const TreeConfig = selector.TreeConfig;

/// Generic DFlash-2 speculative drafter runtime handle.
pub const DFlash2Engine = engine.DFlash2Engine;
/// Initialization options for `DFlash2Engine`.
pub const EngineOptions = engine.EngineOptions;
/// Target `lm_head` top-K callback interface.
pub const LmHeadCallback = engine.LmHeadCallback;
/// Optional target context taps passed into `draftBlock`.
pub const ContextTaps = engine.ContextTaps;
/// Linear-chain or Tree-DFlash2 drafting mode.
pub const DraftMode = engine.DraftMode;
/// Inputs to one `DFlash2Engine.draftBlock` call.
pub const DraftParams = engine.DraftParams;
/// Output returned by `DFlash2Engine.draftBlock`.
pub const DraftOutput = engine.DraftOutput;

test {
    _ = config;
    _ = loader;
    _ = selector;
    _ = engine;
    _ = sampling;
    _ = serve_hooks;
}
