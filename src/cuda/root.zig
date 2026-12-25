//! CUDA Driver API bindings (libcuda). Thin: no policy.
//!
//! `driver` holds the raw `extern` declarations and the `CUresult` mapping;
//! the rest are one-call wrappers returning `Error!T`. Lifetimes, VRAM limits
//! and retries are the business of the layer above (`gpu/`). Destroy/free
//! functions return their error too: after a device fault the context is
//! poisoned and cleanup fails, which the caller may want to know.
//!
//! Nothing in this module's CPU tests initialises CUDA; the GPU tests live
//! in `smoke.zig` (`zig build test-gpu`).

/// Raw extern declarations, handle types, enums and flags.
pub const driver = @import("driver.zig");
const device = @import("device.zig");
/// Device memory, page-locked host memory, copies, memsets.
pub const memory = @import("memory.zig");
/// Shared GPU resource-lease hook, VRAM ceiling guards, and file-to-GPU streaming.
pub const transfer = @import("transfer.zig");
const module = @import("module.zig");
const stream = @import("stream.zig");
const launch_mod = @import("launch.zig");

/// Every error the wrappers return.
pub const Error = driver.Error;
/// `CUresult`.
pub const Result = driver.Result;
/// Maps a `CUresult` to `Error!void`.
pub const check = driver.check;
/// Returns the underlying `cuda.Error` if `err` is a sticky CUDA context poison fault (`#168`).
pub const toPoisonError = driver.toPoisonError;
/// Returns `true` when `err` permanently poisons the active CUDA context (`#168`).
pub const isContextPoisonError = driver.isContextPoisonError;

/// `cuInit(0)`.
pub const init = device.init;
/// Driver API version.
pub const driverVersion = device.driverVersion;
/// A CUDA device.
pub const Device = device.Device;
/// Compute capability of a device.
pub const ComputeCapability = device.ComputeCapability;
/// A CUDA context.
pub const Context = device.Context;
/// Free and total device memory.
pub const MemInfo = device.MemInfo;
/// `cuMemGetInfo`.
pub const memInfo = device.memInfo;

/// A device virtual address.
pub const DevicePtr = driver.DevicePtr;

/// A loaded module.
pub const Module = module.Module;
/// A kernel of a module.
pub const Function = module.Function;
/// JIT log buffers and results of `Module.loadPtx`.
pub const Jit = module.Jit;

/// A CUDA stream.
pub const Stream = stream.Stream;
/// A CUDA event.
pub const Event = stream.Event;
/// A CUDA graph.
pub const Graph = stream.Graph;
/// An instantiated CUDA graph.
pub const GraphExec = stream.GraphExec;

/// Grid or block dimensions.
pub const Dim3 = launch_mod.Dim3;
/// Launch geometry, shared memory and stream.
pub const LaunchConfig = launch_mod.LaunchConfig;
/// Typed `cuLaunchKernel` from a tuple or struct of arguments.
pub const launch = launch_mod.launch;
/// `cuLaunchKernel` with a prepared parameter array.
pub const launchRaw = launch_mod.launchRaw;
/// Storage and pointer array for kernel arguments.
pub const ArgPack = launch_mod.ArgPack;

test {
    // Semantic analysis of every wrapper (none is called: no CUDA here).
    const std = @import("std");
    std.testing.refAllDecls(driver);
    std.testing.refAllDecls(device);
    std.testing.refAllDecls(device.Device);
    std.testing.refAllDecls(device.Context);
    std.testing.refAllDecls(memory);
    std.testing.refAllDecls(transfer);
    std.testing.refAllDecls(module);
    std.testing.refAllDecls(module.Module);
    std.testing.refAllDecls(stream);
    std.testing.refAllDecls(stream.Stream);
    std.testing.refAllDecls(stream.Event);
    std.testing.refAllDecls(stream.Graph);
    std.testing.refAllDecls(stream.GraphExec);
    std.testing.refAllDecls(launch_mod);
}
