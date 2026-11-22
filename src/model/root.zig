//! Model description format. Pure comptime data and functions, shared by host
//! and device code: no allocator, no OS, no GPU.

/// Description types: blocks, tensor and state slots, registers, program nodes.
pub const desc = @import("desc.zig");
/// Program flattening into visits.
pub const schedule = @import("schedule.zig");
/// Binding of a description to a quantisation profile.
pub const resolve = @import("resolve.zig");
/// VRAM and bytes-per-token budgets.
pub const budget = @import("budget.zig");
/// Quantisation profile schema.
pub const profile = @import("profile.zig");

/// A model description.
pub const Desc = desc.Desc;
/// Contents of one weights file.
pub const Profile = profile.Profile;

test {
    _ = desc;
    _ = schedule;
    _ = resolve;
    _ = budget;
    _ = profile;
}
