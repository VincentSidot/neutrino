//! Block kinds. A block declares its weights, state and registers here; its
//! ops and fused phases will live next to those declarations. Shared by host
//! and device code.

/// Model-independent phase builders, staging helpers and dense GEMV primitives.
pub const prim = @import("prim.zig");
/// Reusable GPU & CPU building blocks (RoPE, paged KV/attention, MoE, GDN, `#31`).
pub const ops = @import("ops/root.zig");

/// Blocks of the Inkling 2 family (looped MoE, arch `inkling2_loop`).
pub const inkling = @import("inkling/root.zig");
/// Blocks of the Qwen4 MoE family (hybrid DeltaNet + QSA + mHC, arch `qwen4exp`).
pub const qwen4 = @import("qwen4/root.zig");

/// Blocks that belong to no model family.
pub const common = @import("common.zig");
/// A toy family with real kernels, used to prove and measure the engine.
pub const toy = @import("toy.zig");

test {
    _ = prim;
    _ = ops;
    _ = inkling;
    _ = qwen4;
    _ = common;
    _ = toy;
}
