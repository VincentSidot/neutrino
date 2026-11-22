//! Device compilation root: every kernel entry point of the binary is exported
//! from here. Compiled for nvptx64-cuda (sm_86) to PTX by `build.zig`.

const builtin = @import("builtin");

comptime {
    if (builtin.cpu.arch != .nvptx64) @compileError("src/kernels is device-only code");
}

/// `y[i] = a * x[i] + y[i]`. Used by the driver smoke test only.
fn smokeSaxpy(x: [*]const f32, y: [*]f32, n: u32, a: f32) callconv(.kernel) void {
    const i = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (i >= n) return;
    y[i] = @mulAdd(f32, a, x[i], y[i]);
}

comptime {
    @export(&smokeSaxpy, .{ .name = "neutrino_smoke_saxpy" });
}
