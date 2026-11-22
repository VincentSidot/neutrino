//! Device compilation root: every kernel entry point of the binary is exported
//! from here. Compiled for nvptx64-cuda (sm_86) to PTX by `build.zig`.

const builtin = @import("builtin");
const runtime = @import("runtime");
const models = @import("models");
const exec = @import("exec.zig");
const mega = @import("mega.zig");
const probes = @import("probes.zig");

comptime {
    if (builtin.cpu.arch != .nvptx64) @compileError("src/kernels is device-only code");
}

/// Models with kernels: every block has ops. Inkling joins at roadmap step 4.
const executable = .{ models.toy.layout, models.expert_probe.layout, models.inkling_first_layer.layout };

/// One kernel per (code variant, phase): runs that phase on the visit whose
/// index it is given.
fn PhaseKernel(comptime Model: type, comptime index: usize) type {
    const kernel = Model.kernels[index];
    return struct {
        fn entry(ctx: *const runtime.abi.Ctx, visit: u32) callconv(.kernel) void {
            const visits: [*]addrspace(.global) const Model.Visit = @ptrFromInt(ctx.visits);
            const binding: runtime.Binding(Model, kernel.variant) = .{ .ctx = ctx, .visit = &visits[visit] };
            runtime.exec.runOnDevice(kernel.phase, exec.current(kernel.phase.scratch_bytes), binding, exec.ops(kernel.phase.width));
        }
    };
}

comptime {
    for (executable) |Model| {
        for (Model.kernels, 0..) |kernel, index| @export(&PhaseKernel(Model, index).entry, .{ .name = kernel.name });
        @export(&mega.Mega(Model).entry, .{ .name = Model.mega_name });
    }
    @export(&probes.smokeSaxpy, .{ .name = "neutrino_smoke_saxpy" });
    @export(&probes.empty, .{ .name = "neutrino_empty" });
    @export(&probes.BarrierProbe(.{ .fence = true }).entry, .{ .name = "neutrino_barrier_fenced" });
    @export(&probes.BarrierProbe(.{ .fence = false }).entry, .{ .name = "neutrino_barrier_bare" });
}
