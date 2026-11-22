//! Block kinds. A block declares its weights, state and registers here; its
//! ops and fused phases will live next to those declarations. Shared by host
//! and device code.

/// Blocks of the Inkling 2 family (looped MoE, arch `inkling2_loop`).
pub const inkling = @import("inkling/root.zig");

test {
    _ = inkling;
}
