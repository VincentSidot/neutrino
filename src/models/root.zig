//! Model descriptions. Nothing outside this directory and model-family blocks
//! names a model.

/// Inkling 2 Mini, the first target.
pub const inkling2_mini = @import("inkling2_mini.zig");

test {
    _ = inkling2_mini;
}
