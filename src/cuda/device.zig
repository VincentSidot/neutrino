//! Driver initialisation, devices, contexts and device-wide memory info.

const std = @import("std");
const driver = @import("driver.zig");

const Error = driver.Error;
const check = driver.check;

/// `cuInit(0)`. Must precede every other call except error-name lookups.
pub fn init() Error!void {
    try check(driver.cuInit(0));
}

/// Driver API version, e.g. 13050 for CUDA 13.5.
pub fn driverVersion() Error!u32 {
    var version: c_int = 0;
    try check(driver.cuDriverGetVersion(&version));
    return @intCast(version);
}

/// Compute capability (`major.minor`), e.g. 8.6 for sm_86.
pub const ComputeCapability = struct {
    major: u32,
    minor: u32,
};

/// A CUDA device, by ordinal.
pub const Device = struct {
    handle: driver.Device,

    /// Number of CUDA devices visible to the process.
    pub fn count() Error!u32 {
        var value: c_int = 0;
        try check(driver.cuDeviceGetCount(&value));
        return @intCast(value);
    }

    /// The device of the given ordinal.
    pub fn get(ordinal: u32) Error!Device {
        var handle: driver.Device = undefined;
        try check(driver.cuDeviceGet(&handle, @intCast(ordinal)));
        return .{ .handle = handle };
    }

    /// Device name, written into `buf` (truncated to fit); returns the part of
    /// `buf` that holds it. 256 bytes is always enough.
    pub fn name(self: Device, buf: []u8) Error![]const u8 {
        if (buf.len == 0) return buf[0..0];
        const len: c_int = @intCast(@min(buf.len, std.math.maxInt(c_int)));
        try check(driver.cuDeviceGetName(buf.ptr, len, self.handle));
        return std.mem.sliceTo(buf, 0);
    }

    /// Total device memory in bytes.
    pub fn totalMemory(self: Device) Error!usize {
        var bytes: usize = 0;
        try check(driver.cuDeviceTotalMem_v2(&bytes, self.handle));
        return bytes;
    }

    /// Raw value of a device attribute.
    pub fn attribute(self: Device, attr: driver.DeviceAttribute) Error!i32 {
        var value: c_int = 0;
        try check(driver.cuDeviceGetAttribute(&value, attr, self.handle));
        return value;
    }

    /// Compute capability of the device.
    pub fn computeCapability(self: Device) Error!ComputeCapability {
        return .{
            .major = @intCast(try self.attribute(.compute_capability_major)),
            .minor = @intCast(try self.attribute(.compute_capability_minor)),
        };
    }
};

/// A regular (non-primary) CUDA context.
pub const Context = struct {
    handle: driver.Context,

    /// Creates a context on `device` and makes it current on the calling
    /// thread (`cuCtxCreate_v4` with null create-params).
    pub fn create(device: Device, flags: driver.ContextFlags) Error!Context {
        var handle: ?driver.Context = null;
        try check(driver.cuCtxCreate_v4(&handle, null, flags, device.handle));
        return .{ .handle = handle orelse return error.Unknown };
    }

    /// Destroys the context, and every resource allocated in it.
    pub fn destroy(self: Context) Error!void {
        try check(driver.cuCtxDestroy_v2(self.handle));
    }

    /// Binds the context to the calling thread.
    pub fn setCurrent(self: Context) Error!void {
        try check(driver.cuCtxSetCurrent(self.handle));
    }

    /// Returns the context currently bound to the calling thread, or `null` if none.
    pub fn current() Error!?Context {
        var handle: ?driver.Context = null;
        try check(driver.cuCtxGetCurrent(&handle));
        return if (handle) |h| Context{ .handle = h } else null;
    }

    /// Unbinds any context from the calling thread.
    pub fn clearCurrent() Error!void {
        try check(driver.cuCtxSetCurrent(null));
    }

    /// Blocks until all work of the *current* context is done; returns the
    /// first asynchronous error of that work, if any.
    pub fn synchronize() Error!void {
        try check(driver.cuCtxSynchronize());
    }
};

/// Free and total device memory, in bytes, as seen by the current context.
pub const MemInfo = struct {
    free: usize,
    total: usize,

    /// Bytes in use on the device, by every process.
    pub fn used(self: MemInfo) usize {
        return self.total - self.free;
    }
};

/// `cuMemGetInfo` for the device of the current context.
pub fn memInfo() Error!MemInfo {
    var info: MemInfo = .{ .free = 0, .total = 0 };
    try check(driver.cuMemGetInfo_v2(&info.free, &info.total));
    return info;
}
