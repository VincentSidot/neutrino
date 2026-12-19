//! Pure-Zig + NVPTX (`sm_86`) inference engine for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! 4th LLM architecture supported by neutrino: 29.6B dense Transformer
//! (`52` layers, `hidden = 6656`, `SwiGLU 19968`, GQA 16:1, `39` SWA-2048 RoPE
//! layers + `13` Full NoPE `SealKV-Q4_1`/`F16` layers, QAT INT4 `Q4_K`,
//! 100% VRAM resident on one RTX 3090 with DFlash-2 tap capture).

/// Static & GGUF-parsed configuration, attention topology, and VRAM/KV sizing helpers.
pub const config = @import("config.zig");
/// GGUF weight loader streaming `Q4_K`/generic tensors directly into VRAM under a 22 GiB guard.
pub const loader = @import("loader.zig");
/// Core CUDA inference engine (`forwardDecode`, `forwardBlock`, `prefill`, `vramBreakdown`).
pub const engine = @import("engine.zig");

/// Model architecture hyperparameters.
pub const GlimmerConfig = config.GlimmerConfig;
/// Runtime options for `GlimmerEngine.init`.
pub const EngineConfig = config.EngineConfig;
/// Global NoPE KV cache format (`.f16` or `.sealkv_q4_1`).
pub const KvMode = config.KvMode;
/// Detailed GPU VRAM breakdown across weights, KV caches, and scratch.
pub const VramBreakdown = config.VramBreakdown;
/// GPU-resident Muse-Glimmer weights.
pub const GlimmerWeights = loader.GlimmerWeights;
/// Main Muse-Glimmer-1.5-30B inference engine.
pub const GlimmerEngine = engine.GlimmerEngine;
/// Single-token decode output (`W = 1`).
pub const DecodeResult = engine.DecodeResult;
/// Multi-token block forward output (`W = 1..16`).
pub const BlockResult = engine.BlockResult;
/// Batched prefill output.
pub const PrefillResult = engine.PrefillResult;

test {
    const std = @import("std");
    std.testing.refAllDecls(config);
    std.testing.refAllDecls(loader);
    std.testing.refAllDecls(engine);
    _ = @import("unit_test.zig");
}
