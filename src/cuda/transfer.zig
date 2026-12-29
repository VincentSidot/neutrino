//! Shared GPU resource-lease hook, VRAM ceiling guards, and chunked file-to-GPU
//! weight upload helpers (`#89`, foundation for `#88` and `#86`).
//!
//! Centralises host-side GPU plumbing previously duplicated across `vision`,
//! `audio/{stt,tts,jev}`, `image_gen`, and `serve/main.zig`.

const std = @import("std");
const driver = @import("driver.zig");
const device = @import("device.zig");
const memory = @import("memory.zig");
const stream_mod = @import("stream.zig");

/// Hard card-wide VRAM safety ceiling (`22 GiB`) matching `AGENTS.md` machine safety.
pub const default_vram_ceiling_bytes: u64 = 22 * 1024 * 1024 * 1024;

/// Default total pinned staging budget (`32 MiB`, split into `2 x 16 MiB`
/// double-buffered async slots) for file-to-GPU weight streaming (`#86`).
pub const default_stage_bytes: usize = 32 * 1024 * 1024;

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
    /// Optional probe returning the maximum VRAM bytes currently acquirable
    /// under the card ceiling (free headroom + reclaimable elastic/idle memory, `#178`).
    maxAvailableBytesFn: ?*const fn (ctx: *anyopaque) u64 = null,
    /// Optional hold inhibiting MoE slab regrowth across multi-stage jobs (e.g. image gen, `#183`).
    setGrowHoldFn: ?*const fn (ctx: *anyopaque, hold: bool) void = null,

    /// Acquire `need_bytes` through this hook.
    pub fn acquire(self: ResourceHook, need_bytes: u64) bool {
        return self.acquireFn(self.ctx, need_bytes);
    }

    /// Release an acquired lease through this hook.
    pub fn release(self: ResourceHook, stay_resident: bool) void {
        self.releaseFn(self.ctx, stay_resident);
    }

    /// Query the maximum VRAM bytes currently acquirable under the arbiter ceiling (`#178`).
    pub fn maxAvailableBytes(self: ResourceHook) ?u64 {
        const f = self.maxAvailableBytesFn orelse return null;
        return f(self.ctx);
    }

    /// Inhibit (`true`) or re-enable (`false`) elastic MoE regrowth during a multi-stage job (`#183`).
    pub fn setGrowHold(self: ResourceHook, hold: bool) void {
        if (self.setGrowHoldFn) |f| f(self.ctx, hold);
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

/// Optional byte-level progress callback for file-to-GPU weight uploads (`#188`).
pub const ByteProgressHook = struct {
    ctx: *anyopaque,
    onBytesFn: *const fn (ctx: *anyopaque, done_bytes: u64, total_bytes: u64) void,

    /// Reports cumulative `done_bytes` uploaded out of `total_bytes`.
    pub fn report(self: ByteProgressHook, done_bytes: u64, total_bytes: u64) void {
        self.onBytesFn(self.ctx, done_bytes, total_bytes);
    }
};

/// Streams `spans` from `path` into `dev_base` using async double-buffered
/// `pread` + `cuMemcpyHtoDAsync` overlap on a dedicated non-blocking stream
/// (`#86`). Total pinned staging memory is capped at `stage_cap_bytes`
/// (split into two write-combined slots so host reads overlap PCIe H2D DMA).
pub fn uploadFileSpans(
    io: std.Io,
    path: []const u8,
    spans: []const FileSpan,
    dev_base: driver.DevicePtr,
    stage_cap_bytes: usize,
) UploadError!void {
    return uploadFileSpansWithProgress(io, path, spans, dev_base, stage_cap_bytes, null);
}

/// Like `uploadFileSpans`, invoking `on_bytes` as chunks upload (`#188`).
pub fn uploadFileSpansWithProgress(
    io: std.Io,
    path: []const u8,
    spans: []const FileSpan,
    dev_base: driver.DevicePtr,
    stage_cap_bytes: usize,
    on_bytes: ?ByteProgressHook,
) UploadError!void {
    if (spans.len == 0) return;

    var total_bytes: u64 = 0;
    for (spans) |sp| total_bytes += sp.n_bytes;
    if (total_bytes == 0) return;
    if (on_bytes) |cb| cb.report(0, total_bytes);
    var done_bytes: u64 = 0;

    const file = (if (std.Io.Dir.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{ .mode = .read_only })
    else
        std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only })) catch return error.OpenFailed;
    defer file.close(io);

    const budget: usize = @max(stage_cap_bytes, 4096);
    const half_budget: usize = @max(budget / 2, 4096);

    // Tiny uploads (<= 4 MiB or fitting inside one slot with a single span): skip stream/event setup.
    if (total_bytes <= 4 * 1024 * 1024) {
        const stage_len: usize = @intCast(@min(total_bytes, @as(u64, budget)));
        const stage = try memory.hostAlloc(stage_len, .{ .writecombined = true });
        defer memory.freeHost(stage) catch |err| std.log.warn("cuda.transfer stage freeHost failed: {t}", .{err});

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
                done_bytes += chunk;
                if (on_bytes) |cb| cb.report(done_bytes, total_bytes);
            }
        }
        return;
    }

    const slot_len: usize = @intCast(@min(total_bytes, @as(u64, half_budget)));
    var bufs: [2]memory.HostBuffer = undefined;
    bufs[0] = try memory.hostAlloc(slot_len, .{ .writecombined = true });
    defer memory.freeHost(bufs[0]) catch |err| std.log.warn("cuda.transfer slot0 freeHost failed: {t}", .{err});
    bufs[1] = try memory.hostAlloc(slot_len, .{ .writecombined = true });
    defer memory.freeHost(bufs[1]) catch |err| std.log.warn("cuda.transfer slot1 freeHost failed: {t}", .{err});

    const copy_stream = try stream_mod.Stream.create(.{ .non_blocking = true });
    defer copy_stream.destroy() catch |err| std.log.warn("cuda.transfer stream destroy failed: {t}", .{err});

    var evs: [2]stream_mod.Event = undefined;
    evs[0] = try stream_mod.Event.create(.{ .disable_timing = true });
    defer evs[0].destroy() catch |err| std.log.warn("cuda.transfer ev0 destroy failed: {t}", .{err});
    evs[1] = try stream_mod.Event.create(.{ .disable_timing = true });
    defer evs[1].destroy() catch |err| std.log.warn("cuda.transfer ev1 destroy failed: {t}", .{err});

    const PendingCopy = struct {
        buf_off: usize,
        dev_off: u64,
        len: usize,
    };
    var pending: [256]PendingCopy = undefined;
    var in_flight: [2]bool = .{ false, false };
    var slot: usize = 0;
    var sp_idx: usize = 0;
    var sp_off: u64 = 0;

    while (sp_idx < spans.len) {
        if (in_flight[slot]) {
            try evs[slot].synchronize();
            in_flight[slot] = false;
        }

        var used: usize = 0;
        var n_pending: usize = 0;
        while (sp_idx < spans.len and used < slot_len and n_pending < pending.len) {
            const sp = spans[sp_idx];
            if (sp.n_bytes == 0) {
                sp_idx += 1;
                sp_off = 0;
                continue;
            }
            // Coalesce consecutive file-and-device-contiguous spans into one pread + one H2D.
            const start_file_off = sp.file_off + sp_off;
            const start_dev_off = sp.dev_off + sp_off;
            const run_rem: u64 = sp.n_bytes - sp_off;
            const avail: u64 = slot_len - used;
            var take: usize = @intCast(@min(run_rem, avail));
            sp_off += take;
            if (sp_off == sp.n_bytes) {
                sp_idx += 1;
                sp_off = 0;
                while (sp_idx < spans.len and used + take < slot_len) {
                    const nxt = spans[sp_idx];
                    if (nxt.file_off != start_file_off + take or nxt.dev_off != start_dev_off + take) break;
                    const extra: usize = @intCast(@min(nxt.n_bytes, @as(u64, slot_len - used - take)));
                    take += extra;
                    if (extra == nxt.n_bytes) {
                        sp_idx += 1;
                    } else {
                        sp_off = extra;
                        break;
                    }
                }
            }

            const n = file.readPositionalAll(io, bufs[slot][used .. used + take], start_file_off) catch return error.ReadFailed;
            if (n != take) return error.ReadFailed;

            if (n_pending > 0 and
                pending[n_pending - 1].dev_off + pending[n_pending - 1].len == start_dev_off and
                pending[n_pending - 1].buf_off + pending[n_pending - 1].len == used)
            {
                pending[n_pending - 1].len += take;
            } else {
                pending[n_pending] = .{
                    .buf_off = used,
                    .dev_off = start_dev_off,
                    .len = take,
                };
                n_pending += 1;
            }
            used += take;
        }

        if (n_pending > 0) {
            for (pending[0..n_pending]) |p| {
                try memory.copyHtoDAsync(dev_base + p.dev_off, bufs[slot][p.buf_off .. p.buf_off + p.len], copy_stream);
                done_bytes += p.len;
            }
            if (on_bytes) |cb| cb.report(done_bytes, total_bytes);
            try evs[slot].record(copy_stream);
            in_flight[slot] = true;
            slot ^= 1;
        }
    }

    try copy_stream.synchronize();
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
