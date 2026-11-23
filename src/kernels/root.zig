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

/// A model whose kernels are built, and whether its megakernel is too.
const Executable = struct { Model: type, mega: bool };

/// The model this PTX module holds the kernels of. `build.zig` compiles this
/// file once per model. The megakernel of the full model waits for fused
/// phases (roadmap step 6): with 33 unfused variants inlined it would be one
/// enormous function.
const selected: Executable = blk: {
    const name = @import("kernel_options").model;
    const std = @import("std");
    if (std.mem.eql(u8, name, "toy")) break :blk .{ .Model = models.toy.layout, .mega = true };
    if (std.mem.eql(u8, name, "expert_probe")) break :blk .{ .Model = models.expert_probe.layout, .mega = true };
    if (std.mem.eql(u8, name, "inkling_first_layer")) break :blk .{ .Model = models.inkling_first_layer.layout, .mega = false };
    if (std.mem.eql(u8, name, "inkling2_mini")) break :blk .{ .Model = models.inkling2_mini.layout, .mega = false };
    @compileError("no kernels for model '" ++ name ++ "'");
};

/// A model's kernels can be cut in several modules, compiled side by side:
/// this one holds the kernels whose index is `part` modulo `parts`. One
/// module of the 2475 kernels of the whole model took 49 s to generate and
/// 35 s to assemble, on one core each (2026-11-23).
const part: usize = @import("kernel_options").part;
const parts: usize = @import("kernel_options").parts;

/// The kernels that only exist to be measured or to test the driver bindings
/// ship with the toy model.
const with_probes = @import("std").mem.eql(u8, @import("kernel_options").model, "toy");

/// One kernel per (code variant, phase): runs that phase on the visit whose
/// index it is given.
fn PhaseKernel(comptime Model: type, comptime index: usize) type {
    const kernel = Model.kernels[index];
    return struct {
        fn entry(ctx: *const runtime.abi.Ctx, visit: u32) callconv(.kernel) void {
            const visits: [*]addrspace(.global) const Model.Visit = @ptrFromInt(ctx.visits);
            const binding: runtime.Binding(Model, kernel.variant) = .{ .ctx = ctx, .visit = &visits[visit] };
            if (kernel.phase.stages.len == 0) {
                runtime.exec.runOnDevice(kernel.phase, exec.current(kernel.phase.scratch_bytes), binding, exec.ops(kernel.phase.width));
                return;
            }
            // A sequence: the stages on this launch's grid, a grid barrier
            // between two of them. After a kernel that gave up the count is
            // wrong: do not spin on it, the host reports the abort.
            const step: *addrspace(.global) runtime.abi.Step = @ptrFromInt(ctx.step);
            if (step.abort != 0) return;
            var gate = exec.Gate(.{ .sequence = true }).init(step, step.seq_base);
            inline for (kernel.phase.stages, 0..) |stage, stage_index| {
                if (stage_index != 0 and !gate.pass()) return;
                runtime.exec.runOnDevice(stage, exec.current(0), binding, exec.ops(stage.width));
            }
            gate.finish();
        }
    };
}

comptime {
    @setEvalBranchQuota(10_000_000);
    for (selected.Model.kernels, 0..) |kernel, index| {
        if (index % parts == part) @export(&PhaseKernel(selected.Model, index).entry, .{ .name = kernel.name });
    }
    if (selected.mega and part == 0) @export(&mega.Mega(selected.Model).entry, .{ .name = selected.Model.mega_name });
    if (with_probes and part == 0) {
        @export(&probes.smokeSaxpy, .{ .name = "neutrino_smoke_saxpy" });
        @export(&probes.empty, .{ .name = "neutrino_empty" });
        @export(&probes.BarrierProbe(.{ .fence = true }).entry, .{ .name = "neutrino_barrier_fenced" });
        @export(&probes.BarrierProbe(.{ .fence = false }).entry, .{ .name = "neutrino_barrier_bare" });
    }
}
