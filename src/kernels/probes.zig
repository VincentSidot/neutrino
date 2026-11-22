//! Kernels that only exist to be measured or to test the driver bindings.

const runtime = @import("runtime");
const abi = runtime.abi;
const exec = @import("exec.zig");

/// `y[i] = a * x[i] + y[i]`. Driver smoke test.
pub fn smokeSaxpy(x: [*]const f32, y: [*]f32, n: u32, a: f32) callconv(.kernel) void {
    const i = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (i >= n) return;
    y[i] = @mulAdd(f32, a, x[i], y[i]);
}

/// Does nothing: the cost of a launch (measurement E2).
pub fn empty() callconv(.kernel) void {}

/// `count` grid barriers and nothing else (measurement E1).
pub fn BarrierProbe(comptime options: exec.GateOptions) type {
    return struct {
        /// Kernel entry point.
        pub fn entry(step: *addrspace(.global) abi.Step, base: u32, count: u32) callconv(.kernel) void {
            var gate = exec.Gate(options).init(step, base);
            var done: u32 = 0;
            while (done < count) : (done += 1) {
                if (!gate.pass()) return;
            }
        }
    };
}
