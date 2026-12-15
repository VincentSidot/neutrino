//! Modules (PTX JIT-compiled by the driver) and their kernels.

const std = @import("std");
const driver = @import("driver.zig");

const Error = driver.Error;
const check = driver.check;

/// JIT log buffers supplied by the caller, and what the JIT reported.
/// Inputs are the two buffers; `loadPtx` fills the outputs, on failure too
/// (that is when the error log matters).
pub const Jit = struct {
    /// Receives informational messages (register counts with `verbose`).
    info_log: []u8 = &.{},
    /// Receives compile errors.
    error_log: []u8 = &.{},
    /// `CU_JIT_LOG_VERBOSE`: per-kernel resource usage in the info log.
    verbose: bool = false,

    /// Out: bytes of `info_log` written by the JIT.
    info_len: usize = 0,
    /// Out: bytes of `error_log` written by the JIT.
    error_len: usize = 0,
    /// Out: JIT wall-clock time in ms, as reported by the driver.
    wall_time_ms: f32 = 0,

    /// Text of the info log (without the trailing NUL).
    pub fn infoText(self: *const Jit) []const u8 {
        return logText(self.info_log, self.info_len);
    }

    /// Text of the error log (without the trailing NUL).
    pub fn errorText(self: *const Jit) []const u8 {
        return logText(self.error_log, self.error_len);
    }

    fn logText(buf: []const u8, len: usize) []const u8 {
        return std.mem.sliceTo(buf[0..@min(len, buf.len)], 0);
    }
};

/// Option value of an unsigned int JIT option: the value travels in the
/// pointer-sized slot itself (cuda.h, `CUjit_option` docs).
fn uintOption(value: usize) ?*anyopaque {
    return @ptrFromInt(@min(value, std.math.maxInt(c_uint)));
}

/// An unsigned int written back by the driver over an option value.
fn uintResult(slot: ?*anyopaque) usize {
    return @as(u32, @truncate(@intFromPtr(slot)));
}

/// A loaded module.
pub const Module = struct {
    handle: driver.Module,

    /// `cuModuleLoadDataEx` on NUL-terminated PTX text: JIT-compiles it for
    /// the current context's device. Also takes a cubin assembled by
    /// `ptxas`, which the driver loads as it is (the JIT time is then zero). `jit` supplies the log buffers and
    /// receives the logs' lengths and the JIT time, also when this fails.
    pub fn loadPtx(ptx: [:0]const u8, jit: *Jit) Error!Module {
        var options: [6]driver.JitOption = undefined;
        var values: [6]?*anyopaque = undefined;
        var count: usize = 0;
        var info_slot: ?usize = null;
        var error_slot: ?usize = null;

        options[count] = .wall_time;
        values[count] = null;
        const wall_slot = count;
        count += 1;
        if (jit.info_log.len > 0) {
            options[count] = .info_log_buffer;
            values[count] = jit.info_log.ptr;
            count += 1;
            options[count] = .info_log_buffer_size_bytes;
            values[count] = uintOption(jit.info_log.len);
            info_slot = count;
            count += 1;
        }
        if (jit.error_log.len > 0) {
            options[count] = .error_log_buffer;
            values[count] = jit.error_log.ptr;
            count += 1;
            options[count] = .error_log_buffer_size_bytes;
            values[count] = uintOption(jit.error_log.len);
            error_slot = count;
            count += 1;
        }
        if (jit.verbose) {
            options[count] = .log_verbose;
            values[count] = uintOption(1);
            count += 1;
        }

        var handle: ?driver.Module = null;
        const result = driver.cuModuleLoadDataEx(&handle, ptx.ptr, @intCast(count), &options, &values);

        // The wall time is an f32 written over the low half of its slot
        // (little-endian host).
        jit.wall_time_ms = @bitCast(@as(u32, @truncate(@intFromPtr(values[wall_slot]))));
        jit.info_len = if (info_slot) |i| uintResult(values[i]) else 0;
        jit.error_len = if (error_slot) |i| uintResult(values[i]) else 0;

        try check(result);
        return .{ .handle = handle orelse return error.Unknown };
    }

    /// `cuModuleUnload`.
    pub fn unload(self: Module) Error!void {
        try check(driver.cuModuleUnload(self.handle));
    }

    /// `cuModuleGetFunction`: the kernel exported under `name`.
    pub fn function(self: Module, name: [:0]const u8) Error!Function {
        var handle: ?driver.Function = null;
        try check(driver.cuModuleGetFunction(&handle, self.handle, name.ptr));
        return .{ .handle = handle orelse return error.Unknown };
    }
};

/// A kernel of a loaded module. Valid until the module is unloaded.
pub const Function = struct {
    handle: driver.Function,

    /// Opt in to dynamic shared memory above the 48 KiB default (`sm_86` up to `99 KiB`).
    pub fn setMaxDynamicSharedMemory(self: Function, bytes: u32) Error!void {
        const attr_max_dyn_smem_bytes: c_int = 8;
        try check(driver.cuFuncSetAttribute(self.handle, attr_max_dyn_smem_bytes, @intCast(bytes)));
    }
};

comptime {
    // The wall-time decoding above assumes the f32 lands in the low bytes.
    std.debug.assert(@import("builtin").cpu.arch.endian() == .little);
}
