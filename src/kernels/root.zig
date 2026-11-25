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
            // With the clock table, every kernel times itself and adds the
            // result to its row once its work is done (`runtime.abi.clock`).
            const timed = runtime.abi.clock.enabled;
            const entered: u64 = if (timed) exec.clock() else 0;
            const first = timed and @workItemId(0) == 0;
            const lead = first and @workGroupId(0) == 0;
            const row: [*]addrspace(.global) u64 = if (timed) @ptrFromInt(ctx.step + runtime.abi.clock.offset + index * runtime.abi.clock.slots * @sizeOf(u64)) else undefined;
            const visits: [*]addrspace(.global) const Model.Visit = @ptrFromInt(ctx.visits);
            const binding: runtime.Binding(Model, kernel.variant) = .{ .ctx = ctx, .visit = &visits[visit] };
            if (kernel.phase.stages.len == 0) {
                runtime.exec.runOnDevice(kernel.phase, exec.current(kernel.phase.scratch_bytes), binding, exec.opsOnOwnGrid(kernel.phase.width));
                if (timed) {
                    const own = exec.clock() - entered;
                    if (first) {
                        _ = @atomicRmw(u64, &row[2], .Add, own, .monotonic);
                        _ = @atomicRmw(u64, &row[3], .Max, own, .monotonic);
                        _ = @atomicRmw(u64, &row[4], .Add, 1, .monotonic);
                    }
                    if (lead) {
                        row[0] += 1;
                        row[1] += own;
                    }
                }
                return;
            }
            comptime {
                if (timed and kernel.phase.stages.len > runtime.abi.clock.max_stages) @compileError("sequence '" ++ kernel.phase.name ++ "' has more stages than a row of the clock table holds");
            }
            // A sequence: the stages on this launch's grid, a grid barrier
            // between two of them. After a kernel that gave up the count is
            // wrong: do not spin on it, the host reports the abort.
            const step: *addrspace(.global) runtime.abi.Step = @ptrFromInt(ctx.step);
            if (step.abort != 0) return;
            var gate = exec.Gate(.{ .sequence = true }).init(step, step.seq_base);
            inline for (kernel.phase.stages, 0..) |stage, stage_index| {
                if (stage_index != 0 and !gate.pass()) return;
                if (lead) exec.stamps.buffer[2 * stage_index] = exec.clock();
                runtime.exec.runOnDevice(stage, exec.current(0), binding, exec.ops(stage.width));
                if (lead) exec.stamps.buffer[2 * stage_index + 1] = exec.clock();
            }
            gate.finish();
            if (lead) {
                const stamps = &exec.stamps.buffer;
                row[0] += 1;
                row[runtime.abi.clock.slots - 1] += stamps[0] - entered;
                inline for (0..kernel.phase.stages.len) |stage_index| {
                    row[1 + 2 * stage_index] += stamps[2 * stage_index + 1] - stamps[2 * stage_index];
                    if (stage_index + 1 < kernel.phase.stages.len) row[2 + 2 * stage_index] += stamps[2 * stage_index + 2] - stamps[2 * stage_index + 1];
                }
            }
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
        @export(&probes.BarrierExchange(.{}).entry, .{ .name = "neutrino_exchange_grid" });
        @export(&probes.BarrierExchange(.{ .sequence = true }).entry, .{ .name = "neutrino_exchange_sequence" });
        @export(&probes.BarrierExchange(.{ .fence = false }).entry, .{ .name = "neutrino_exchange_bare" });
        @export(&probes.launchExchange, .{ .name = "neutrino_exchange_launches" });
    }
}
