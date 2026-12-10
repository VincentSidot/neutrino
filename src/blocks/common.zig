//! Blocks that belong to no model family.

const desc = @import("model").desc;

/// Ends a token step: moves the position past the rows just processed. Last
/// block of a program, so that a replayed graph or a persistent kernel chains
/// steps without the host.
pub const advance = struct {
    /// Block kind, for messages.
    pub const kind = "common.Advance";
    /// Level 0.
    pub const ops: []const desc.Phase = &.{
        .{ .name = "advance", .lanes = 32, .items = once, .run = bump },
    };

    fn once(_: u32) u32 {
        return 1;
    }

    fn bump(_: anytype, b: anytype, _: u32) void {
        const step = b.step();
        if ((step.flags & 1) == 0) step.pos += step.rows;
        step.epoch +%= 1;
    }
};
