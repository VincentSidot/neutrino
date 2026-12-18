//! Pure-Zig + NVPTX + Hybrid GPU/CPU AVX2 inference engine for
//! `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral Large 5 / ML5, `#116`).

/// Sharded safetensors `mmap` + online `BF16 -> Q8_0` dense GPU loader.
pub const loader = @import("loader.zig");
/// Persistent multi-threaded AVX2 CPU worker pool for cold MXFP4 experts.
pub const cpu_mxfp4_pool = @import("cpu_mxfp4_pool.zig");
/// Hybrid GPU/CPU inference engine with dynamic VRAM hot-expert slab cache.
pub const engine = @import("engine.zig");
/// Multi-token verify (`W <= 4`) + native sequential MTP-3 speculative decoder.
pub const mtp = @import("mtp.zig");

/// Main NemoChonk-Nano-95B-A7B inference engine.
pub const NemoChonkEngine = engine.NemoChonkEngine;
/// Configuration for `NemoChonkEngine.init`.
pub const Config = engine.Config;
/// Per-step inference telemetry returned by `stepToken`.
pub const StepStats = engine.StepStats;
/// Optional intermediate tensor & router capture hooks for parity verification.
pub const Capture = engine.Capture;

test {
    _ = loader;
    _ = cpu_mxfp4_pool;
}
