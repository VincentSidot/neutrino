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

/// Fast page-locked, device-mapped host buffer backed by anonymous `mmap` +
/// `cuMemHostRegister(DEVICEMAP)` (`#155`).
///
/// Faulting multi-gigabyte anonymous mappings across CPU worker threads (e.g.
/// while unpacking weights or zero-touching) and registering afterwards cuts
/// `16.25 GiB` pinned allocation on RTX 3090 from `~5.17 s` (`cuMemHostAlloc`)
/// down to `~0.31 s`, and `unmap` teardown from `~1.34 s` down to `~0.32 s`.
pub const MappedHostBuffer = struct {
    buf: HostBuffer,
    backing: enum { mmap_registered, mmap_unregistered, cuda_alloc },

    /// Allocates `bytes` of pageable anonymous memory (`0 ms`, zero upfront page
    /// faults) ready to be populated in parallel across CPU threads before calling
    /// `registerDeviceMap()`. Falls back to `hostAlloc` if `mmap` fails.
    pub fn allocPageable(bytes: usize) Error!MappedHostBuffer {
        if (bytes == 0) return error.InvalidValue;
        const mapped = std.posix.mmap(
            null,
            bytes,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        ) catch {
            const fb = try hostAlloc(bytes, .{ .devicemap = true });
            return .{ .buf = fb, .backing = .cuda_alloc };
        };
        return .{ .buf = mapped, .backing = .mmap_unregistered };
    }

    /// Faults every 4 KiB page of an unregistered anonymous mapping in parallel
    /// across `max_threads` CPU threads (Linux `MAP_ANONYMOUS` guarantees zero
    /// fill; writing 0 to each page commits backing frames before `hostRegister`).
    pub fn touchZeroParallel(self: *MappedHostBuffer, max_threads: usize) void {
        if (self.backing != .mmap_unregistered or self.buf.len == 0) return;
        const page = std.heap.page_size_min;
        const n_pages = (self.buf.len + page - 1) / page;
        const hw = std.Thread.getCpuCount() catch 4;
        const n_threads = @max(@as(usize, 1), @min(max_threads, @min(hw, n_pages)));
        if (n_threads <= 1 or self.buf.len < (16 << 20)) {
            touchRange(self.buf, 0, self.buf.len);
            return;
        }
        const touch_worker = struct {
            fn run(slice: []u8, start: usize, end: usize) void {
                touchRange(slice, start, end);
            }
        };
        var handles: [16]?std.Thread = @splat(null);
        const eff_threads = @min(n_threads, handles.len);
        const chunk = std.mem.alignForward(usize, (self.buf.len + eff_threads - 1) / eff_threads, page);
        var spawned: usize = 0;
        for (1..eff_threads) |t| {
            const start = t * chunk;
            if (start >= self.buf.len) break;
            const end = @min(self.buf.len, start + chunk);
            handles[spawned] = std.Thread.spawn(.{}, touch_worker.run, .{ self.buf, start, end }) catch null;
            if (handles[spawned] != null) {
                spawned += 1;
            } else {
                touchRange(self.buf, start, end);
            }
        }
        touchRange(self.buf, 0, @min(self.buf.len, chunk));
        for (handles[0..spawned]) |maybe_h| {
            if (maybe_h) |h| h.join();
        }
    }

    fn touchRange(slice: []u8, start: usize, end: usize) void {
        const page = std.heap.page_size_min;
        var off = start;
        while (off < end) : (off += page) {
            const p: *volatile u8 = &slice[off];
            p.* = 0;
        }
    }

    /// Pins and maps the host buffer into the GPU virtual address space
    /// (`CU_MEMHOSTREGISTER_DEVICEMAP`) and returns its `DevicePtr`.
    pub fn registerDeviceMap(self: *MappedHostBuffer) Error!DevicePtr {
        if (self.backing == .mmap_unregistered) {
            try hostRegister(self.buf.ptr, self.buf.len, .{ .devicemap = true });
            self.backing = .mmap_registered;
        }
        return try hostDevicePointer(self.buf);
    }

    /// Unregisters and releases the underlying host buffer.
    pub fn deinit(self: *MappedHostBuffer) Error!void {
        switch (self.backing) {
            .mmap_registered => {
                const unreg_res = hostUnregister(self.buf.ptr);
                std.posix.munmap(self.buf);
                self.* = undefined;
                try unreg_res;
            },
            .mmap_unregistered => {
                std.posix.munmap(self.buf);
                self.* = undefined;
            },
            .cuda_alloc => {
                const b = self.buf;
                self.* = undefined;
                try freeHost(b);
            },
        }
    }
};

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
