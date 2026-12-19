//! Device memory, page-locked host memory and copies between them.
//! Sizes are in bytes; typed views are the caller's business
//! (`std.mem.sliceAsBytes`, `std.mem.bytesAsSlice`).

const std = @import("std");
const driver = @import("driver.zig");

const Error = driver.Error;
const check = driver.check;
const Stream = @import("stream.zig").Stream;

/// A device virtual address.
pub const DevicePtr = driver.DevicePtr;

/// Alignment of page-locked host allocations. The driver maps them page by
/// page, so they start on a page boundary; `allocHost` checks it in safe
/// builds.
pub const host_alignment = std.heap.page_size_min;

/// Page-locked host memory from `allocHost` or `hostAlloc`.
pub const HostBuffer = []align(host_alignment) u8;

/// `cuMemAlloc`: `bytes` of device memory, 256-byte aligned.
pub fn alloc(bytes: usize) Error!DevicePtr {
    var ptr: DevicePtr = 0;
    try check(driver.cuMemAlloc_v2(&ptr, bytes));
    return ptr;
}

/// `cuMemFree`.
pub fn free(ptr: DevicePtr) Error!void {
    try check(driver.cuMemFree_v2(ptr));
}

/// `cuMemsetD8`: sets `count` bytes. Synchronous for pageable memory only;
/// see the CUDA "API synchronisation behaviour" notes.
pub fn memsetD8(ptr: DevicePtr, value: u8, count: usize) Error!void {
    try check(driver.cuMemsetD8_v2(ptr, value, count));
}

/// `cuMemsetD32`: sets `count` 32-bit words; `ptr` must be 4-byte aligned.
pub fn memsetD32(ptr: DevicePtr, value: u32, count: usize) Error!void {
    try check(driver.cuMemsetD32_v2(ptr, value, count));
}

/// `cuMemsetD8Async` on `stream` (`null`: legacy default stream).
pub fn memsetD8Async(ptr: DevicePtr, value: u8, count: usize, stream: ?Stream) Error!void {
    try check(driver.cuMemsetD8Async(ptr, value, count, Stream.raw(stream)));
}

/// `cuMemsetD32Async` on `stream` (`null`: legacy default stream).
pub fn memsetD32Async(ptr: DevicePtr, value: u32, count: usize, stream: ?Stream) Error!void {
    try check(driver.cuMemsetD32Async(ptr, value, count, Stream.raw(stream)));
}

fn hostSlice(ptr: ?*anyopaque, bytes: usize) Error!HostBuffer {
    const base: [*]u8 = @ptrCast(ptr orelse return error.Unknown);
    const aligned: [*]align(host_alignment) u8 = @alignCast(base);
    return aligned[0..bytes];
}

/// `cuMemAllocHost`: page-locked host memory usable by async copies, for
/// the current context. Free with `freeHost`.
pub fn allocHost(bytes: usize) Error!HostBuffer {
    var ptr: ?*anyopaque = null;
    try check(driver.cuMemAllocHost_v2(&ptr, bytes));
    return hostSlice(ptr, bytes);
}

/// `cuMemHostAlloc` with explicit flags (`devicemap` to read it from kernels
/// through `hostDevicePointer`). Free with `freeHost`.
pub fn hostAlloc(bytes: usize, flags: driver.HostAllocFlags) Error!HostBuffer {
    var ptr: ?*anyopaque = null;
    try check(driver.cuMemHostAlloc(&ptr, bytes, flags));
    return hostSlice(ptr, bytes);
}

/// `cuMemFreeHost`, for buffers from `allocHost` and `hostAlloc`.
pub fn freeHost(buf: HostBuffer) Error!void {
    try check(driver.cuMemFreeHost(buf.ptr));
}

/// `cuMemHostGetDevicePointer`: device address of a page-locked buffer
/// allocated with `devicemap`.
pub fn hostDevicePointer(buf: HostBuffer) Error!DevicePtr {
    var ptr: DevicePtr = 0;
    try check(driver.cuMemHostGetDevicePointer_v2(&ptr, buf.ptr, 0));
    return ptr;
}

/// `cuMemHostRegister_v2`: page-locks an existing host allocation (or read-only
/// `mmap` range when `flags.read_only = true`) for zero-copy async PCIe DMA (`#138`).
pub fn hostRegister(ptr: *anyopaque, bytes: usize, flags: driver.HostRegisterFlags) Error!void {
    if (bytes == 0) return;
    try check(driver.cuMemHostRegister_v2(ptr, bytes, flags));
}

/// `cuMemHostUnregister`: releases page-locking registered via `hostRegister` (`#138`).
pub fn hostUnregister(ptr: *anyopaque) Error!void {
    try check(driver.cuMemHostUnregister(ptr));
}

/// `cuMemcpyHtoD`: synchronous with respect to the host for pageable `src`.
pub fn copyHtoD(dst: DevicePtr, src: []const u8) Error!void {
    if (src.len == 0) return;
    try check(driver.cuMemcpyHtoD_v2(dst, src.ptr, src.len));
}

/// `cuMemcpyDtoH`: returns once `dst` holds the data.
pub fn copyDtoH(dst: []u8, src: DevicePtr) Error!void {
    if (dst.len == 0) return;
    try check(driver.cuMemcpyDtoH_v2(dst.ptr, src, dst.len));
}

/// `cuMemcpyHtoDAsync` on `stream`. Truly asynchronous only when `src` is
/// page-locked; `src` must stay alive and unchanged until the copy is done.
pub fn copyHtoDAsync(dst: DevicePtr, src: []const u8, stream: ?Stream) Error!void {
    if (src.len == 0) return;
    try check(driver.cuMemcpyHtoDAsync_v2(dst, src.ptr, src.len, Stream.raw(stream)));
}

/// `cuMemcpyDtoHAsync` on `stream`. Truly asynchronous only when `dst` is
/// page-locked; read `dst` only after synchronising the stream.
pub fn copyDtoHAsync(dst: []u8, src: DevicePtr, stream: ?Stream) Error!void {
    if (dst.len == 0) return;
    try check(driver.cuMemcpyDtoHAsync_v2(dst.ptr, src, dst.len, Stream.raw(stream)));
}

/// `cuMemcpyDtoD`: copies `bytes` between two device addresses.
pub fn copyDtoD(dst: DevicePtr, src: DevicePtr, bytes: usize) Error!void {
    if (bytes == 0) return;
    try check(driver.cuMemcpyDtoD_v2(dst, src, bytes));
}

/// `cuMemcpyDtoDAsync` on `stream`: copies `bytes` between two device addresses.
pub fn copyDtoDAsync(dst: DevicePtr, src: DevicePtr, bytes: usize, stream: ?Stream) Error!void {
    if (bytes == 0) return;
    try check(driver.cuMemcpyDtoDAsync_v2(dst, src, bytes, Stream.raw(stream)));
}
