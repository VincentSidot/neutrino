//! Validation harness: reads reference dumps and measures how far a result is
//! from them. Host only.

/// Reader of reference dumps.
pub const dump = @import("dump.zig");
/// Distances between tensors and between logit vectors.
pub const metrics = @import("metrics.zig");
/// Comparison of two dumps.
pub const compare = @import("compare.zig");

/// A loaded dump.
pub const Dump = dump.Dump;

test {
    _ = dump;
    _ = metrics;
    _ = compare;
}
