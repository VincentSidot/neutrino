//! Shared GPU resource-lease hook, VRAM ceiling guards, and chunked file-to-GPU
//! weight upload helpers (`#89`, foundation for `#88` and `#86`).
//!
//! Centralises host-side GPU plumbing previously duplicated across `vision`,
//! `audio/{stt,tts,jev}`, `image_gen`, and `serve/main.zig`.

const std = @import("std");
const driver = @import("driver.zig");
const device = @import("device.zig");
const memory = @import("memory.zig");

/// Hard card-wide VRAM safety ceiling (`22 GiB`) matching `AGENTS.md` machine safety.
pub const default_vram_ceiling_bytes: u64 = 22 * 1024 * 1024 * 1024;

/// Default pinned staging chunk size (`64 MiB`) for file-to-GPU weight streaming.
pub const default_stage_bytes: usize = 64 * 1024 * 1024;

/// Generic host-level GPU VRAM lease hook (wired to `VramArbiter` by `neutrino-serve`).
///
/// Shared across all auxiliary GPU engines (`vision`, `stt`, `tts`, `jev`,
/// `image_gen`) so each engine acquires VRAM headroom before allocating on
/// the card and releases its lease (`stay_resident = false` for ephemeral
/// drop, `true` when warm TTL residency is active).
pub const ResourceHook = struct {
    ctx: *anyopaque,
    /// Acquire `need_bytes` of GPU VRAM headroom (e.g. shrinking elastic MoE slabs).
    /// Returns `false` if the request cannot fit under the card VRAM ceiling.
    acquireFn: *const fn (ctx: *anyopaque, need_bytes: u64) bool,
    /// Release an acquired VRAM lease (`stay_resident = true` keeps GPU buffers
    /// warm until idle TTL expires; `false` releases immediately).
    releaseFn: *const fn (ctx: *anyopaque, stay_resident: bool) void,

    /// Acquire `need_bytes` through this hook.
    pub fn acquire(self: ResourceHook, need_bytes: u64) bool {
        return self.acquireFn(self.ctx, need_bytes);
    }

    /// Release an acquired lease through this hook.
    pub fn release(self: ResourceHook, stay_resident: bool) void {
        self.releaseFn(self.ctx, stay_resident);
    }
};

/// Errors returned by VRAM ceiling guards.
pub const CeilingError = error{VramLimitExceeded} || driver.Error;

/// Errors returned by file-to-GPU weight upload helpers.
pub const UploadError = error{ OpenFailed, ReadFailed } || driver.Error;

/// Returns currently used card VRAM in bytes (`total - free` from `cuMemGetInfo`).
pub fn usedVramBytes() driver.Error!u64 {
    const mi = try device.memInfo();
    return mi.total - mi.free;
}

/// Verifies `used_vram + need_bytes <= ceiling_bytes`, returning `error.VramLimitExceeded` otherwise.
pub fn checkVramCeiling(ceiling_bytes: u64, need_bytes: u64) CeilingError!void {
    const used = try usedVramBytes();
    if (used + need_bytes > ceiling_bytes) return error.VramLimitExceeded;
}

/// One contiguous byte span to copy from a weight file into a device allocation.
pub const FileSpan = struct {
    file_off: u64,
    dev_off: u64,
    n_bytes: u64,
};

/// Streams `spans` from `path` into `dev_base` through a single reusable pinned
/// host staging buffer capped at `stage_cap_bytes` (typically `default_stage_bytes`).
/// Ready to upgrade to double-buffered `pread + cuMemcpyHtoDAsync` in `#86`.
pub fn uploadFileSpans(
    io: std.Io,
    path: []const u8,
    spans: []const FileSpan,
    dev_base: driver.DevicePtr,
    stage_cap_bytes: usize,
) UploadError!void {
    if (spans.len == 0) return;

    var max_span: u64 = 0;
    for (spans) |sp| {
        if (sp.n_bytes > max_span) max_span = sp.n_bytes;
    }
    if (max_span == 0) return;

    const stage_len: usize = @intCast(@min(max_span, @as(u64, @max(stage_cap_bytes, 1))));
    const stage = try memory.hostAlloc(stage_len, .{});
    defer memory.freeHost(stage) catch |err| std.log.warn("cuda.transfer stage freeHost failed: {t}", .{err});

    const file = (if (std.Io.Dir.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{ .mode = .read_only })
    else
        std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only })) catch return error.OpenFailed;
    defer file.close(io);

    for (spans) |sp| {
        var rem: u64 = sp.n_bytes;
        var off: u64 = 0;
        while (rem > 0) {
            const chunk: usize = @intCast(@min(rem, @as(u64, stage_len)));
            const n = file.readPositionalAll(io, stage[0..chunk], sp.file_off + off) catch return error.ReadFailed;
            if (n != chunk) return error.ReadFailed;
            try memory.copyHtoD(dev_base + sp.dev_off + off, stage[0..chunk]);
            off += chunk;
            rem -= chunk;
        }
    }
}

test "ResourceHook forwards acquire and release calls" {
    const Mock = struct {
        acquired: u64 = 0,
        released: u32 = 0,
        last_stay: bool = false,
        allow: bool = true,

        fn onAcquire(raw: *anyopaque, need: u64) bool {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.acquired += need;
            return m.allow;
        }

        fn onRelease(raw: *anyopaque, stay: bool) void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.released += 1;
            m.last_stay = stay;
        }
    };

    var mock: Mock = .{};
    const hook: ResourceHook = .{
        .ctx = &mock,
        .acquireFn = Mock.onAcquire,
        .releaseFn = Mock.onRelease,
    };

    try std.testing.expect(hook.acquire(512 << 20));
    try std.testing.expectEqual(@as(u64, 512 << 20), mock.acquired);
    hook.release(true);
    try std.testing.expectEqual(@as(u32, 1), mock.released);
    try std.testing.expect(mock.last_stay);

    mock.allow = false;
    try std.testing.expect(!hook.acquire(1024));
    hook.release(false);
    try std.testing.expectEqual(@as(u32, 2), mock.released);
    try std.testing.expect(!mock.last_stay);
}
