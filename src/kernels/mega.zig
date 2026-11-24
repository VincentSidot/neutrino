//! Megakernel generator: one kernel that runs a whole token step.
//!
//! The generated kernel walks the device-side visit table. For each visit it
//! switches on the code variant and runs that variant's phases, the same phase
//! bodies the fused-block plan launches one by one, with a grid barrier where
//! that plan has a kernel boundary.

const runtime = @import("runtime");
const abi = runtime.abi;
const exec = @import("exec.zig");

/// The megakernel of `Model` (an `runtime.Layout`).
pub fn Mega(comptime Model: type) type {
    return struct {
        /// `barrier_base` is `Step.barrier` at launch time, tracked by the host.
        pub fn entry(ctx: *const abi.Ctx, barrier_base: u32) callconv(.kernel) void {
            const step: *addrspace(.global) abi.Step = @ptrFromInt(ctx.step);
            const visits: [*]addrspace(.global) const Model.Visit = @ptrFromInt(ctx.visits);
            var gate = exec.Gate(.{}).init(step, barrier_base);

            var index: u32 = 0;
            while (index < Model.visit_count) : (index += 1) {
                const visit = &visits[index];
                switch (visit.variant) {
                    inline 0...Model.variant_count - 1 => |variant| {
                        const binding: runtime.Binding(Model, variant) = .{ .ctx = ctx, .visit = visit };
                        inline for (comptime Model.phasesOf(variant, .phases)) |phase| {
                            // A sequence is its stages: here every boundary
                            // is a grid barrier anyway.
                            const stages: []const @TypeOf(phase) = if (phase.stages.len != 0) phase.stages else &.{phase};
                            inline for (stages) |stage| {
                                runtime.exec.runOnDevice(stage, exec.current(stage.scratch_bytes), binding, exec.opsOnSharedGrid(stage.width));
                                if (!gate.pass()) return;
                            }
                        }
                    },
                    // A corrupt table must not run arbitrary code paths.
                    else => return,
                }
            }
        }
    };
}
