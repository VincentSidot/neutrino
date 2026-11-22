//! What a phase body may ask of the code that runs it.
//!
//! A phase is `fn run(x: anytype, b: anytype) void`, executed by every thread.
//! `x` is a `Thread`: which thread this is, among how many. A phase never
//! reads the grid position itself, so the same body runs in a kernel of its
//! own, inside the megakernel and on the host.

/// The work items of one thread: `first, first + stride, ...` below `end`.
pub const Items = struct {
    cur: u32,
    end: u32,
    stride: u32,

    /// Next item of this thread, or null when done.
    pub inline fn next(self: *Items) ?u32 {
        if (self.cur >= self.end) return null;
        const item = self.cur;
        self.cur +|= self.stride;
        return item;
    }
};

/// One thread among those running a phase. On the device it is built from the
/// grid position (`kernels/exec.zig`); on the host the CPU twin calls a phase
/// once per emulated thread, which is valid because phases have no
/// intra-phase synchronisation.
pub const Thread = struct {
    /// Index of this thread among all threads running the phase.
    index: u32,
    /// Number of threads running the phase.
    count: u32,

    /// Index of this thread.
    pub inline fn thread(self: Thread) u32 {
        return self.index;
    }

    /// Number of threads.
    pub inline fn threads(self: Thread) u32 {
        return self.count;
    }

    /// Items of this thread among `total`.
    pub inline fn each(self: Thread, total: u32) Items {
        return .{ .cur = self.index, .end = total, .stride = self.count };
    }
};

test "items: every item exactly once, whatever the thread count" {
    const std = @import("std");
    for ([_]u32{ 1, 3, 8, 64, 1000 }) |thread_count| {
        var seen: [100]u8 = @splat(0);
        var thread_index: u32 = 0;
        while (thread_index < thread_count) : (thread_index += 1) {
            const one: Thread = .{ .index = thread_index, .count = thread_count };
            var items = one.each(seen.len);
            while (items.next()) |item| seen[item] += 1;
        }
        for (seen) |count| try std.testing.expectEqual(@as(u8, 1), count);
    }
}
