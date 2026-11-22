//! Runtime contract between the host and the kernels of a bound model: ABI
//! structures, layout, plans, and the CPU twin. Shared by both compilations.

/// Structures in device memory.
pub const abi = @import("abi.zig");
/// Execution-context interface of phase bodies, and its CPU implementation.
pub const exec = @import("exec.zig");
/// Layout and plans of a bound model.
pub const layout = @import("layout.zig");
/// CPU twin.
pub const cpu = @import("cpu.zig");

/// Layout and plans of a bound model.
pub const Layout = layout.Layout;
/// Fusion level of a plan.
pub const Level = layout.Level;
/// Access to a visit's data from a phase body.
pub const Binding = layout.Binding;

test {
    _ = abi;
    _ = exec;
    _ = layout;
    _ = cpu;
}
