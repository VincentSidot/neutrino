//! CPU twin: runs the phases of a model on the host, on host memory laid out
//! exactly like the device's. Same phase code, same visit table, same plans.
//!
//! It checks arithmetic, indexing and the plans without a GPU. It cannot see
//! races or barrier bugs, and it is the same code as the kernels, so it is not
//! an independent reference.

const std = @import("std");
const abi = @import("abi.zig");
const exec = @import("exec.zig");
const layout = @import("layout.zig");

/// A model instance on the host. `Model` is a `layout.Layout`.
pub fn Engine(comptime Model: type) type {
    return struct {
        gpa: std.mem.Allocator,
        /// Borrowed: the caller keeps the weights arena alive.
        weights: []align(layout.buffer_align) const u8,
        state: []align(layout.buffer_align) u8,
        registers: []align(layout.buffer_align) u8,
        page_table: []align(layout.buffer_align) u8,
        /// Stands for the scratch memory of whichever CTA is being emulated.
        scratch: []align(exec.scratch_align) u8,
        visits: [Model.visit_count]Model.Visit,
        step: abi.Step,
        ctx: abi.Ctx,

        const Self = @This();
        const alignment: std.mem.Alignment = .fromByteUnits(layout.buffer_align);

        /// Allocates state and registers around `weights`, a weights arena of
        /// the model (`Model.weights_bytes` bytes) that the caller keeps alive:
        /// it can be 17 GiB, so it is not copied. Heap-allocated: the tables
        /// hold its addresses.
        pub fn create(gpa: std.mem.Allocator, weights: []align(layout.buffer_align) const u8) std.mem.Allocator.Error!*Self {
            std.debug.assert(weights.len == Model.weights_bytes);
            const self = try gpa.create(Self);
            errdefer gpa.destroy(self);
            self.gpa = gpa;
            self.weights = weights;
            self.state = try gpa.alignedAlloc(u8, alignment, Model.state_bytes);
            errdefer gpa.free(self.state);
            self.registers = try gpa.alignedAlloc(u8, alignment, Model.registers_bytes);
            errdefer gpa.free(self.registers);
            self.page_table = if (comptime Model.page_table_bytes > 0)
                try gpa.alignedAlloc(u8, alignment, Model.page_table_bytes)
            else
                &.{};
            errdefer if (comptime Model.page_table_bytes > 0) gpa.free(self.page_table);
            self.scratch = try gpa.alignedAlloc(u8, .fromByteUnits(exec.scratch_align), @max(exec.scratch_align, Model.scratch_bytes));

            Model.fill(&self.visits, @intFromPtr(self.weights.ptr), @intFromPtr(self.state.ptr));
            self.ctx = .{
                .visits = @intFromPtr(&self.visits),
                .step = @intFromPtr(&self.step),
                .registers = @intFromPtr(self.registers.ptr),
                .page_table = if (comptime Model.page_table_bytes > 0) @intFromPtr(self.page_table.ptr) else 0,
            };
            self.reset();
            return self;
        }

        /// Frees everything.
        pub fn destroy(self: *Self) void {
            const gpa = self.gpa;
            gpa.free(self.state);
            gpa.free(self.registers);
            if (comptime Model.page_table_bytes > 0) gpa.free(self.page_table);
            gpa.free(self.scratch);
            gpa.destroy(self);
        }

        /// Back to position 0 with empty state.
        pub fn reset(self: *Self) void {
            @memset(self.state, 0);
            @memset(self.registers, 0);
            if (comptime Model.page_table_bytes > 0) {
                const pt: []u32 = std.mem.bytesAsSlice(u32, self.page_table);
                for (0..Model.sized_for.max_slots) |s| {
                    for (0..Model.max_pages) |p| {
                        pt[s * Model.max_pages + p] = @intCast(p);
                    }
                }
            }
            self.step = .{};
        }

        /// Runs one token step at `level`, each phase by `thread_count`
        /// emulated threads.
        pub fn run(self: *Self, comptime level: layout.Level, thread_count: u32) void {
            @setEvalBranchQuota(100_000);
            inline for (comptime Model.launches(level)) |launch| {
                const kernel = Model.kernels[launch.kernel];
                const binding: layout.Binding(Model, kernel.variant) = .{ .ctx = &self.ctx, .visit = &self.visits[launch.visit] };
                exec.runOnHost(kernel.phase, binding, thread_count, self.scratch.ptr);
            }
        }

        /// Runs the phases of one visit of the step, for callers that look at
        /// the registers between visits: a later visit overwrites them.
        pub fn runVisit(self: *Self, comptime level: layout.Level, thread_count: u32, visit: usize) void {
            @setEvalBranchQuota(100_000);
            inline for (comptime Model.launches(level)) |launch| {
                if (launch.visit == visit) {
                    const kernel = Model.kernels[launch.kernel];
                    const binding: layout.Binding(Model, kernel.variant) = .{ .ctx = &self.ctx, .visit = &self.visits[launch.visit] };
                    exec.runOnHost(kernel.phase, binding, thread_count, self.scratch.ptr);
                }
            }
        }

        /// Row 0 of a register.
        pub fn register(self: *Self, comptime name: []const u8) []f32 {
            const info = comptime Model.register(name);
            const bytes: []align(4) u8 = @alignCast(self.registers[info.offset..][0..info.row_bytes]);
            return std.mem.bytesAsSlice(f32, bytes);
        }
    };
}
