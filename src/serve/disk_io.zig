//! L3 NVMe Merkle CoW block/snapshot serialization and restore helpers
//! extracted from `scheduler.zig` (`#68`, `#89`).

const std = @import("std");
const log = std.log.scoped(.disk);
const cuda = @import("cuda");
const page_cache = @import("page_cache.zig");
const disk_cache = @import("disk_cache.zig");
const slot_ops = @import("slot_ops.zig");
const types = @import("scheduler_types.zig");

const Error = types.Error;
const Request = types.Request;

/// Serializes one 1,024-token (`segment_pages`) physical KV + `idx_k` segment to a host buffer.
pub fn serializeDiskBlock(self: anytype, phys_pages: []const u32) Error![]u8 {
    const Self = @TypeOf(self.*);
    const lay = slot_ops.Layout(Self.spec);
    std.debug.assert(phys_pages.len == disk_cache.segment_pages);
    const buf = try self.gpa.alloc(u8, lay.disk_seg_bytes);
    errdefer self.gpa.free(buf);

    var off: usize = 0;
    var need_sync = false;
    const stream = self.main_gpu.stream;
    for (phys_pages) |p| {
        for (Self.main_layout.kv_full_buffers) |kv| {
            const page_bytes: usize = @intCast(@as(u64, page_cache.page_size) * kv.pos_bytes);
            if (kv.is_host) {
                const host = self.main_gpu.host_state.?.buf;
                const src_off: usize = @intCast(kv.offset + @as(u64, p) * page_bytes);
                @memcpy(buf[off .. off + page_bytes], host[src_off .. src_off + page_bytes]);
            } else {
                try cuda.memory.copyDtoHAsync(
                    buf[off .. off + page_bytes],
                    self.main_gpu.state + kv.offset + @as(u64, p) * page_bytes,
                    stream,
                );
                need_sync = true;
            }
            off += page_bytes;
        }
        if (comptime Self.spec.has_idx_k) {
            for (lay.idx_k_state_offsets) |idx_off| {
                const idx_base = self.main_gpu.state + idx_off;
                if (comptime lay.idx_i8) {
                    try cuda.memory.copyDtoHAsync(
                        buf[off .. off + lay.idx_page_q_bytes],
                        idx_base + lay.idx_pool_q_offset_bytes + @as(u64, p) * lay.idx_page_q_bytes,
                        stream,
                    );
                    off += lay.idx_page_q_bytes;
                    try cuda.memory.copyDtoHAsync(
                        buf[off .. off + lay.idx_page_scale_bytes],
                        idx_base + lay.idx_pool_s_offset_bytes + @as(u64, p) * lay.idx_page_scale_bytes,
                        stream,
                    );
                    off += lay.idx_page_scale_bytes;
                } else {
                    try cuda.memory.copyDtoHAsync(
                        buf[off .. off + lay.idx_page_f32_bytes],
                        idx_base + lay.idx_raw_total_bytes + @as(u64, p) * lay.idx_page_f32_bytes,
                        stream,
                    );
                    off += lay.idx_page_f32_bytes;
                }
                need_sync = true;
            }
        }
    }
    std.debug.assert(off == lay.disk_seg_bytes);
    if (need_sync) try self.main_gpu.wait();
    return buf;
}

/// Restores one 1,024-token (`segment_pages`) serialized segment into physical KV + `idx_k` pages.
pub fn deserializeDiskBlock(self: anytype, phys_pages: []const u32, buf: []const u8) Error!void {
    const Self = @TypeOf(self.*);
    const lay = slot_ops.Layout(Self.spec);
    std.debug.assert(phys_pages.len == disk_cache.segment_pages);
    std.debug.assert(buf.len == lay.disk_seg_bytes);

    var off: usize = 0;
    var need_sync = false;
    const stream = self.main_gpu.stream;
    for (phys_pages) |p| {
        for (Self.main_layout.kv_full_buffers) |kv| {
            const page_bytes: usize = @intCast(@as(u64, page_cache.page_size) * kv.pos_bytes);
            if (kv.is_host) {
                const host = self.main_gpu.host_state.?.buf;
                const dst_off: usize = @intCast(kv.offset + @as(u64, p) * page_bytes);
                @memcpy(host[dst_off .. dst_off + page_bytes], buf[off .. off + page_bytes]);
            } else {
                try cuda.memory.copyHtoDAsync(
                    self.main_gpu.state + kv.offset + @as(u64, p) * page_bytes,
                    buf[off .. off + page_bytes],
                    stream,
                );
                need_sync = true;
            }
            off += page_bytes;
        }
        if (comptime Self.spec.has_idx_k) {
            for (lay.idx_k_state_offsets) |idx_off| {
                const idx_base = self.main_gpu.state + idx_off;
                if (comptime lay.idx_i8) {
                    try cuda.memory.copyHtoDAsync(
                        idx_base + lay.idx_pool_q_offset_bytes + @as(u64, p) * lay.idx_page_q_bytes,
                        buf[off .. off + lay.idx_page_q_bytes],
                        stream,
                    );
                    off += lay.idx_page_q_bytes;
                    try cuda.memory.copyHtoDAsync(
                        idx_base + lay.idx_pool_s_offset_bytes + @as(u64, p) * lay.idx_page_scale_bytes,
                        buf[off .. off + lay.idx_page_scale_bytes],
                        stream,
                    );
                    off += lay.idx_page_scale_bytes;
                } else {
                    try cuda.memory.copyHtoDAsync(
                        idx_base + lay.idx_raw_total_bytes + @as(u64, p) * lay.idx_page_f32_bytes,
                        buf[off .. off + lay.idx_page_f32_bytes],
                        stream,
                    );
                    off += lay.idx_page_f32_bytes;
                }
                need_sync = true;
            }
        }
    }
    std.debug.assert(off == lay.disk_seg_bytes);
    if (need_sync) try self.main_gpu.wait();
}

/// Flattens a `RecurrentSnapshot` into a contiguous byte buffer for L3 NVMe storage.
pub fn serializeSnapshot(self: anytype, snap: *const page_cache.RecurrentSnapshot) Error![]u8 {
    const Self = @TypeOf(self.*);
    const lay = slot_ops.Layout(Self.spec);
    const buf = try self.gpa.alloc(u8, lay.disk_snap_bytes);
    errdefer self.gpa.free(buf);
    var off: usize = 0;
    for (snap.buffers) |b| {
        @memcpy(buf[off .. off + b.len], b);
        off += b.len;
    }
    std.debug.assert(off == lay.disk_snap_bytes);
    return buf;
}

/// Reconstructs a `RecurrentSnapshot` from a contiguous L3 NVMe payload buffer.
pub fn deserializeSnapshot(self: anytype, buf: []const u8) Error!page_cache.RecurrentSnapshot {
    const Self = @TypeOf(self.*);
    const lay = slot_ops.Layout(Self.spec);
    std.debug.assert(buf.len == lay.disk_snap_bytes);
    var snap = try page_cache.RecurrentSnapshot.alloc(self.gpa, Self.main_layout.per_slot_state_sizes);
    errdefer snap.deinit(self.gpa);
    var off: usize = 0;
    for (snap.buffers) |b| {
        @memcpy(b, buf[off .. off + b.len]);
        off += b.len;
    }
    std.debug.assert(off == lay.disk_snap_bytes);
    return snap;
}

/// Enqueues completed 1,024-token Merkle segments (and periodic `.nsnp` snapshots) to L3 NVMe.
pub fn persistPrefixToDisk(
    self: anytype,
    req: *Request,
    upto_pos: usize,
    snap: ?*const page_cache.RecurrentSnapshot,
    force_snap: bool,
) Error!void {
    const Self = @TypeOf(self.*);
    const lay = slot_ops.Layout(Self.spec);
    const dc = self.disk_cache_store orelse return;
    if (req.opts.no_disk_cache or req.opts.cache_policy == .ephemeral or lay.disk_seg_bytes == 0 or lay.disk_snap_bytes == 0) return;
    var key_res = dc.resolveKey(req.opts.kv_key_id);
    defer key_res.wipe();
    if (key_res == .skip_missing_key or key_res == .skip_require_key) return;
    const key_id_hash: u64 = switch (key_res) {
        .encrypted => |rk| rk.key_id_hash,
        else => 0,
    };
    const seg_tok = disk_cache.segment_tokens;
    const total_segs = upto_pos / seg_tok;
    if (total_segs == 0) return;

    const keys = req.cacheKeySlice(total_segs * seg_tok);
    const pinned = (req.opts.cache_policy == .pin);
    const ns_hash = req.opts.cache_namespace_hash;

    var parent_h: u64 = 0;
    var tail_h: u64 = 0;
    var tail_parent_h: u64 = 0;
    for (0..total_segs) |s| {
        const seg_keys = keys[s * seg_tok .. (s + 1) * seg_tok];
        const h = switch (key_res) {
            .encrypted => |rk| disk_cache.stepHashKeyed(parent_h, self.disk_schema_fp, &rk.key, seg_keys),
            else => disk_cache.stepHash(parent_h, self.disk_schema_fp, seg_keys),
        };
        if (s >= req.last_disk_seg and !dc.hasBlock(h)) {
            const p0 = s * disk_cache.segment_pages;
            const phys = req.pages.items[p0 .. p0 + disk_cache.segment_pages];
            const payload = try serializeDiskBlock(self, phys);
            dc.enqueueBlockForKey(h, parent_h, @intCast(s + 1), pinned, ns_hash, key_id_hash, payload);
        }
        tail_parent_h = parent_h;
        tail_h = h;
        parent_h = h;
    }
    req.last_disk_seg = @max(req.last_disk_seg, total_segs);

    if (snap) |sp| {
        if ((upto_pos % seg_tok) == 0 and
            (force_snap or total_segs >= req.last_disk_snap_seg + 16) and
            !dc.hasSnapshot(tail_h))
        {
            const snap_buf = try serializeSnapshot(self, sp);
            dc.enqueueSnapshotForKey(tail_h, tail_parent_h, @intCast(total_segs), pinned, ns_hash, key_id_hash, snap_buf);
            req.last_disk_snap_seg = total_segs;
        }
    }
}

/// Attempts to restore a longer cached prefix from the L3 NVMe Merkle store than RAM had.
pub fn tryRestoreFromDisk(
    self: anytype,
    req: *Request,
    slot: u32,
    ram_match_tokens: usize,
) Error!bool {
    const Self = @TypeOf(self.*);
    const lay = slot_ops.Layout(Self.spec);
    const dc = self.disk_cache_store orelse return false;
    if (req.opts.no_disk_cache or lay.disk_seg_bytes == 0 or lay.disk_snap_bytes == 0 or req.prompt_len <= disk_cache.segment_tokens) return false;

    var key_res = dc.resolveKey(req.opts.kv_key_id);
    defer key_res.wipe();
    if (key_res == .skip_missing_key or key_res == .skip_require_key) return false;
    const key_id_hash: u64 = switch (key_res) {
        .encrypted => |rk| rk.key_id_hash,
        else => 0,
    };

    const max_segs = @min((req.prompt_len - 1) / disk_cache.segment_tokens, self.disk_seg_hashes_scratch.len);
    if (max_segs * disk_cache.segment_tokens <= ram_match_tokens) return false;

    const t0 = std.Io.Timestamp.now(self.io, .awake);
    const keys = req.cacheKeySlice(max_segs * disk_cache.segment_tokens);
    var parent_h: u64 = 0;
    for (0..max_segs) |s| {
        const seg_keys = keys[s * disk_cache.segment_tokens .. (s + 1) * disk_cache.segment_tokens];
        parent_h = switch (key_res) {
            .encrypted => |rk| disk_cache.stepHashKeyed(parent_h, self.disk_schema_fp, &rk.key, seg_keys),
            else => disk_cache.stepHash(parent_h, self.disk_schema_fp, seg_keys),
        };
        self.disk_seg_hashes_scratch[s] = parent_h;
    }

    const dm = dc.matchLongestForKey(self.disk_seg_hashes_scratch[0..max_segs], key_id_hash);
    if (dm.matched_segments == 0 or dm.matched_tokens <= ram_match_tokens) return false;
    if (req.progress) |p| p.restoreTokens(0, @intCast(dm.matched_tokens));

    const snap_buf = try self.gpa.alloc(u8, lay.disk_snap_bytes);
    defer self.gpa.free(snap_buf);
    dc.readSnapshot(dm.tail_hash, snap_buf) catch return false;

    const seg_buf = try self.gpa.alloc(u8, lay.disk_seg_bytes);
    defer self.gpa.free(seg_buf);

    var loaded_pages: std.ArrayList(u32) = .empty;
    errdefer {
        for (loaded_pages.items) |p| self.pool.release(p);
        loaded_pages.deinit(self.gpa);
    }
    try loaded_pages.ensureTotalCapacity(self.gpa, dm.matched_pages);
    for (0..dm.matched_pages) |_| {
        const p = self.allocPageOrEvict() catch {
            for (loaded_pages.items) |lp| self.pool.release(lp);
            loaded_pages.deinit(self.gpa);
            return false;
        };
        loaded_pages.appendAssumeCapacity(p);
    }

    for (0..dm.matched_segments) |s| {
        dc.readBlock(self.disk_seg_hashes_scratch[s], seg_buf) catch {
            for (loaded_pages.items) |lp| self.pool.release(lp);
            loaded_pages.deinit(self.gpa);
            return false;
        };
        const seg_phys = loaded_pages.items[s * disk_cache.segment_pages .. (s + 1) * disk_cache.segment_pages];
        try deserializeDiskBlock(self, seg_phys, seg_buf);
        if (req.progress) |p| p.restoreTokens(@intCast((s + 1) * disk_cache.segment_tokens), @intCast(dm.matched_tokens));
    }

    var snap = try deserializeSnapshot(self, snap_buf);
    var snap_owned = true;
    errdefer if (snap_owned) snap.deinit(self.gpa);

    try slot_ops.restoreSlotSnapshot(self, slot, &snap);
    try slot_ops.uploadPageTable(self, slot, 0, loaded_pages.items);
    _ = self.pool.takeHotFlushNeeded();
    try slot_ops.clearKvHotMetaAsync(self);

    req.pages = loaded_pages;
    req.uploaded_pages = req.pages.items.len;
    req.pos = dm.matched_tokens;
    req.last_checkpoint_pos = dm.matched_tokens;
    req.last_disk_seg = dm.matched_segments;
    req.last_disk_snap_seg = dm.matched_segments;
    req.stats.cached_tokens = @intCast(dm.matched_tokens);

    if (self.radix.max_checkpoint_bytes > 0 and req.opts.cache_policy != .ephemeral) {
        snap_owned = false;
        try self.radix.insertChainWithMeta(
            &self.pool,
            req.cacheKeySlice(dm.matched_tokens),
            req.pages.items,
            snap,
            req.opts.cache_namespace_hash,
            req.opts.cache_policy == .pin,
        );
    } else {
        snap_owned = false;
        snap.deinit(self.gpa);
    }

    const ms = @as(f64, @floatFromInt(t0.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
    log.info(
        "restored {d} tokens ({d} segments) from L3 NVMe in {d:.1} ms",
        .{ dm.matched_tokens, dm.matched_segments, ms },
    );
    return true;
}

/// Persists eligible L2 (`RadixPageCache`) checkpoints and L3 (`DiskCache`) segments/snapshots
/// for `req` currently resident in `slot`.
pub fn checkpointAndPersist(
    self: anytype,
    req: *Request,
    slot: u32,
    want_l2_ckpt: bool,
    want_l3_snap: bool,
    force_l3_snap: bool,
) Error!void {
    const persist_disk = (self.disk_cache_store != null) and (req.opts.cache_policy != .ephemeral);
    const cur_segs = req.pos / disk_cache.segment_tokens;

    if (want_l2_ckpt or want_l3_snap) {
        const is_end_save = force_l3_snap and req.status == .decoding;
        if (is_end_save) if (req.progress) |p| p.saveTokens(0, @intCast(req.pos));
        var snap = try slot_ops.saveSlotSnapshot(self, slot);
        if (persist_disk and cur_segs > 0) {
            try persistPrefixToDisk(self, req, req.pos, if (want_l3_snap) &snap else null, force_l3_snap);
        }
        if (want_l2_ckpt) {
            const n_pages = req.pos / page_cache.page_size;
            try self.radix.insertChainWithMeta(
                &self.pool,
                req.cacheKeySlice(req.pos),
                req.pages.items[0..n_pages],
                snap,
                req.opts.cache_namespace_hash,
                req.opts.cache_policy == .pin,
            );
            req.last_checkpoint_pos = req.pos;
        } else {
            snap.deinit(self.gpa);
        }
        if (is_end_save) if (req.progress) |p| p.saveTokens(@intCast(req.pos), @intCast(req.pos));
    } else if (persist_disk and cur_segs > req.last_disk_seg) {
        try persistPrefixToDisk(self, req, req.pos, null, false);
    }
}
