//! Pure-Zig + NVPTX + Hybrid GPU/CPU AVX2 inference engine for
//! `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral Large 5 / ML5, `#116`).

/// Sharded safetensors `mmap` + online `BF16 -> Q8_0` dense GPU loader.
pub const loader = @import("loader.zig");
/// Persistent multi-threaded AVX2 CPU worker pool for cold MXFP4 experts.
pub const cpu_mxfp4_pool = @import("cpu_mxfp4_pool.zig");
/// Multi-threaded CPU cold-expert evaluator for `g8i8` (`2.0625 bpw`) experts.
pub const cpu_g8i8 = @import("cpu_g8i8.zig");
/// W-TinyLFU expert slab cache, zero-stall async PCIe swap, and PCIe DMA cold-expert streaming (`#122`).
pub const expert_cache = @import("expert_cache.zig");
/// Lazy chunked `cuMemAllocHost` L2 expert cache for zero-CPU direct PCIe DMA (`#138`).
pub const pinned_l2 = @import("pinned_l2.zig");
/// Hybrid GPU/CPU inference engine with dynamic VRAM hot-expert slab cache.
pub const engine = @import("engine.zig");
/// Multi-token verify (`W <= 8`) + native sequential MTP-3 speculative decoder.
pub const mtp = @import("mtp.zig");
/// Generic DFlash-2 speculative drafter module (`src/dflash/`).
pub const dflash = @import("dflash");
/// DFlash-2 target-model hooks (`[0, 10, 19, 29, 39]` taps, `W=8` GDP rollback, `ema_hit` adaptive width, `#151`).
pub const dflash_hooks = @import("dflash_hooks.zig");
/// Live DFlash-2 speculative decoding wiring (`DFlashDrafter`, `#150`, `#151`).
pub const dflash_decode = @import("dflash_decode.zig");
/// DeepSeek Sparse Attention (DSA) Lightning Indexer (`topk = 2048`) + Compact `Q8_0` KV cache.
pub const dsa = @import("dsa_indexer.zig");
/// High-throughput batched prefill (`r = 32..2048`) with `IMMA.16832` Q8_0/MXFP4 GEMMs.
pub const prefill = @import("prefill.zig");
/// Multi-branch host-RAM prefix cache & CoW `/v1/sessions` store (`#129`).
pub const session_store = @import("session_store.zig");
/// L3 NVMe KV & GDP checkpoint cold store (`--kv-disk-dir`, `#132`).
pub const disk_cache = @import("disk_cache.zig");
/// Server adapter for `neutrino-serve` (prefix KV reuse, streaming MTP, `VramArbiter` hooks).
pub const serve_adapter = @import("serve_adapter.zig");
/// Training-free LaTER continuous latent-then-explicit reasoning (`#133`).
pub const later = @import("later.zig");

/// Main NemoChonk-Nano-95B-A7B inference engine.
pub const NemoChonkEngine = engine.NemoChonkEngine;
/// Configuration for `NemoChonkEngine.init`.
pub const Config = engine.Config;
/// MQA KV cache format (`.f16`, `.q8_0`, `.sealkv_q4_1`).
pub const KvMode = engine.KvMode;
/// Configurable CPU/GPU cold-expert execution policy (`.silent`, `.balanced`, `.max`).
pub const ColdPolicy = expert_cache.ColdPolicy;
/// Adaptive MTP-3 depth thresholds (`K in {1, 2, 3}`).
pub const AdaptiveMtpConfig = engine.AdaptiveMtpConfig;
/// Per-step inference telemetry returned by `stepToken`.
pub const StepStats = engine.StepStats;
/// Optional intermediate tensor & router capture hooks for parity verification.
pub const Capture = engine.Capture;
/// Compiled NVPTX kernel image embedded for NemoChonk GPU execution and sanitizer tests (`#168`).
pub const kernel_image: [:0]const u8 = @embedFile("nemochonk_kernel_image");

test {
    _ = loader;
    _ = cpu_mxfp4_pool;
    _ = cpu_g8i8;
    _ = expert_cache;
    _ = pinned_l2;
    _ = dsa;
    _ = dflash_hooks;
    _ = dflash_decode;
    _ = session_store;
    _ = disk_cache;
    _ = serve_adapter;
    _ = later;
}
