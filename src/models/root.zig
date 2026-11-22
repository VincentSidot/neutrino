//! Model descriptions. Nothing outside this directory and model-family blocks
//! names a model.

/// Inkling 2 Mini, the first target.
pub const inkling2_mini = @import("inkling2_mini.zig");

/// The toy model that proves and measures the engine.
pub const toy = @import("toy.zig");

/// The expert products of one Inkling layer, for the first hot kernel.
pub const expert_probe = @import("expert_probe.zig");

test {
    _ = expert_probe;
    _ = inkling2_mini;
    _ = toy;
}
