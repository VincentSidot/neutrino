//! Generic GPU slot, page-table, physical KV page, and recurrent snapshot
//! copy helpers plus comptime paged-layout constants extracted from `scheduler.zig` (`#89`).

const std = @import("std");
const cuda = @import("cuda");
const page_cache = @import("page_cache.zig");
const disk_cache = @import("disk_cache.zig");
const types = @import("scheduler_types.zig");

const Error = types.Error;
const page_size: u32 = page_cache.page_size;

/// Comptime paged KV / QSA sparse indexer / L3 disk segment geometry for `Spec`.
pub fn Layout(comptime Spec: type) type {
    const main_model = Spec.main_model;
    const main_layout = main_model.layout;
    const max_rows = main_model.limits.max_rows;
    const max_slots = main_model.limits.max_slots;

    const pools_per_page: u32 = if (Spec.has_idx_k) page_size / Spec.compress_ratio else 0;
    const idx_raw_ring: u32 = if (Spec.has_idx_k) blk: {
        const need = Spec.compress_ratio + max_rows;
        var cap: u32 = 128;
        while (cap < need) cap *= 2;
        break :blk cap;
    } else 0;
    const idx_raw_slot_bytes: usize = if (Spec.has_idx_k) @as(usize, idx_raw_ring) * Spec.indexer_dim * @sizeOf(f32) else 0;
    const idx_i8_v: bool = Spec.has_idx_k and (main_model.limits.kv_format == .q8_0 or main_model.limits.kv_format == .q4_1);
    const idx_raw_total_v: u64 = @as(u64, max_slots) * idx_raw_slot_bytes;
    const max_pools: u64 = if (Spec.has_idx_k) main_model.limits.max_ctx / Spec.compress_ratio else 0;
    const idx_pool_q_off_v: u64 = idx_raw_total_v;
    const idx_pool_s_off_v: u64 = idx_raw_total_v + max_pools * Spec.indexer_dim;
    const idx_page_scale_v: usize = @as(usize, pools_per_page) * @sizeOf(f32);
    const idx_page_q_v: usize = @as(usize, pools_per_page) * Spec.indexer_dim;
    const idx_page_f32_v: usize = @as(usize, pools_per_page) * Spec.indexer_dim * @sizeOf(f32);

    const idx_offsets_v: []const u64 = blk: {
        if (!Spec.has_idx_k) break :blk &.{};
        @setEvalBranchQuota(1_000_000);
        var n: usize = 0;
        for (main_layout.model_bound.visits) |entry| {
            if (entry.visit.layer != null) {
                for (entry.visit.block.state) |slot| {
                    if (std.mem.eql(u8, slot.field, "idx_k")) n += 1;
                }
            }
        }
        var out: [n]u64 = undefined;
        var k: usize = 0;
        for (main_layout.model_bound.visits) |entry| {
            if (entry.visit.layer) |l| {
                for (entry.visit.block.state) |slot| {
                    if (std.mem.eql(u8, slot.field, "idx_k")) {
                        out[k] = main_layout.findStateLoc(l, "idx_k").offset;
                        k += 1;
                    }
                }
            }
        }
        const frozen = out;
        break :blk &frozen;
    };

    const kv_page_total_v: usize = blk: {
        var sum: usize = 0;
        for (main_layout.kv_full_buffers) |kv| {
            sum += @as(usize, page_size) * @as(usize, @intCast(kv.pos_bytes));
        }
        break :blk sum;
    };
    const idx_page_total_v: usize = blk: {
        if (!Spec.has_idx_k) break :blk 0;
        const per_layer = if (idx_i8_v) idx_page_q_v + idx_page_scale_v else idx_page_f32_v;
        break :blk idx_offsets_v.len * per_layer;
    };
    const disk_seg_v: usize = @as(usize, disk_cache.segment_pages) * (kv_page_total_v + idx_page_total_v);
    const disk_snap_v: usize = blk: {
        var sum: usize = 0;
        for (main_layout.per_slot_state_sizes) |sz| sum += sz;
        break :blk sum;
    };

    return struct {
        /// True when QSA sparse indexer pages use INT8 quantized storage.
        pub const idx_i8 = idx_i8_v;
        /// Byte offset of raw indexer ring across all slots.
        pub const idx_raw_total_bytes = idx_raw_total_v;
        /// Byte offset of quantized indexer key pool.
        pub const idx_pool_q_offset_bytes = idx_pool_q_off_v;
        /// Byte offset of quantized indexer scale pool.
        pub const idx_pool_s_offset_bytes = idx_pool_s_off_v;
        /// Bytes of indexer scales per 64-token page.
        pub const idx_page_scale_bytes = idx_page_scale_v;
        /// Bytes of quantized indexer keys per 64-token page.
        pub const idx_page_q_bytes = idx_page_q_v;
        /// Bytes of F32 indexer keys per 64-token page.
        pub const idx_page_f32_bytes = idx_page_f32_v;
        /// Per-layer state offsets of `idx_k` buffers.
        pub const idx_k_state_offsets = idx_offsets_v;
        /// Total KV bytes per physical 64-token page across all QSA layers.
        pub const kv_page_total_bytes = kv_page_total_v;
        /// Total `idx_k` bytes per physical 64-token page across all QSA layers.
        pub const idx_page_total_bytes = idx_page_total_v;
        /// Total serialized byte size of one 1,024-token L3 disk segment.
        pub const disk_seg_bytes = disk_seg_v;
        /// Total serialized byte size of one L3 recurrent snapshot.
        pub const disk_snap_bytes = disk_snap_v;
    };
}

/// Async D2D copy of all per-slot recurrent state buffers from `src_slot` to `dst_slot`.
pub fn copySlotStateAsync(self: anytype, src_slot: u32, dst_slot: u32) Error!void {
    const Self = @TypeOf(self.*);
    const stream = self.main_gpu.stream;
    for (Self.main_layout.per_slot_states) |s| {
        const base = (if (s.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + s.offset;
        try cuda.memory.copyDtoDAsync(
            base + @as(u64, dst_slot) * s.slot_bytes,
            base + @as(u64, src_slot) * s.slot_bytes,
            s.slot_bytes,
            stream,
        );
    }
}

/// Uploads logical-to-physical page-table entries for `slot` starting at `first_page`.
pub fn uploadPageTable(self: anytype, slot: u32, first_page: u32, pages: []const u32) Error!void {
    const Self = @TypeOf(self.*);
    if (comptime Self.multi_client) {
        try self.main_gpu.writePageTableAsync(slot, first_page, pages);
    }
}

/// Zeroes all per-slot recurrent state buffers for `slot` asynchronously on `main_gpu.stream`.
pub fn clearSlotStateAsync(self: anytype, slot: u32) Error!void {
    const Self = @TypeOf(self.*);
    const stream = self.main_gpu.stream;
    for (Self.main_layout.per_slot_states) |s| {
        const base = (if (s.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + s.offset;
        try cuda.memory.memsetD8Async(base + @as(u64, slot) * s.slot_bytes, 0, s.slot_bytes, stream);
    }
}

/// Async D2D copy of only the `uses_solo_ring` recurrent buffers (used when entering/exiting solo MTP).
pub fn copySsmStateOnlyAsync(self: anytype, src_slot: u32, dst_slot: u32) Error!void {
    const Self = @TypeOf(self.*);
    const stream = self.main_gpu.stream;
    for (Self.main_layout.per_slot_states) |s| {
        if (!s.uses_solo_ring) continue;
        const base = (if (s.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + s.offset;
        try cuda.memory.copyDtoDAsync(
            base + @as(u64, dst_slot) * s.slot_bytes,
            base + @as(u64, src_slot) * s.slot_bytes,
            s.slot_bytes,
            stream,
        );
    }
}

/// Clears 2-tier KV hot-pool metadata buffers after a page eviction or restore.
pub fn clearKvHotMetaAsync(self: anytype) Error!void {
    const Self = @TypeOf(self.*);
    if (comptime Self.main_layout.kv_hot_meta_buffers.len == 0) return;
    const stream = self.main_gpu.stream;
    for (Self.main_layout.kv_hot_meta_buffers) |m| {
        try cuda.memory.memsetD8Async(self.main_gpu.state + m.offset, 0, m.bytes, stream);
    }
}

/// Async D2D Copy-on-Write duplication of one physical KV + `idx_k` page.
pub fn copyPhysicalPageAsync(self: anytype, src_page: u32, dst_page: u32) Error!void {
    const Self = @TypeOf(self.*);
    const lay = Layout(Self.spec);
    const stream = self.main_gpu.stream;
    for (Self.main_layout.kv_full_buffers) |kv| {
        const page_bytes: usize = @intCast(@as(u64, page_size) * kv.pos_bytes);
        const kv_base = (if (kv.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + kv.offset;
        try cuda.memory.copyDtoDAsync(
            kv_base + @as(u64, dst_page) * page_bytes,
            kv_base + @as(u64, src_page) * page_bytes,
            page_bytes,
            stream,
        );
    }
    if (comptime Self.spec.has_idx_k) {
        for (lay.idx_k_state_offsets) |idx_off| {
            const idx_base = self.main_gpu.state + idx_off;
            if (comptime lay.idx_i8) {
                try cuda.memory.copyDtoDAsync(
                    idx_base + lay.idx_pool_q_offset_bytes + @as(u64, dst_page) * lay.idx_page_q_bytes,
                    idx_base + lay.idx_pool_q_offset_bytes + @as(u64, src_page) * lay.idx_page_q_bytes,
                    lay.idx_page_q_bytes,
                    stream,
                );
                try cuda.memory.copyDtoDAsync(
                    idx_base + lay.idx_pool_s_offset_bytes + @as(u64, dst_page) * lay.idx_page_scale_bytes,
                    idx_base + lay.idx_pool_s_offset_bytes + @as(u64, src_page) * lay.idx_page_scale_bytes,
                    lay.idx_page_scale_bytes,
                    stream,
                );
            } else {
                try cuda.memory.copyDtoDAsync(
                    idx_base + lay.idx_raw_total_bytes + @as(u64, dst_page) * lay.idx_page_f32_bytes,
                    idx_base + lay.idx_raw_total_bytes + @as(u64, src_page) * lay.idx_page_f32_bytes,
                    lay.idx_page_f32_bytes,
                    stream,
                );
            }
        }
    }
}

/// Captures a host-RAM `RecurrentSnapshot` of all per-slot state buffers for `slot`.
pub fn saveSlotSnapshot(self: anytype, slot: u32) Error!page_cache.RecurrentSnapshot {
    const Self = @TypeOf(self.*);
    var snap = try page_cache.RecurrentSnapshot.alloc(self.gpa, Self.main_layout.per_slot_state_sizes);
    errdefer snap.deinit(self.gpa);

    const stream = self.main_gpu.stream;
    for (Self.main_layout.per_slot_states, 0..) |s, i| {
        const base = (if (s.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + s.offset;
        try cuda.memory.copyDtoHAsync(snap.buffers[i], base + @as(u64, slot) * s.slot_bytes, stream);
    }
    if (comptime Self.main_layout.per_slot_states.len > 0) {
        try self.main_gpu.wait();
    }
    return snap;
}

/// Restores a host-RAM `RecurrentSnapshot` into VRAM `slot` and synchronizes.
pub fn restoreSlotSnapshot(self: anytype, slot: u32, snap: *const page_cache.RecurrentSnapshot) Error!void {
    const Self = @TypeOf(self.*);
    const stream = self.main_gpu.stream;
    for (Self.main_layout.per_slot_states, 0..) |s, i| {
        const base = (if (s.is_host) self.main_gpu.host_state_dev else self.main_gpu.state) + s.offset;
        try cuda.memory.copyHtoDAsync(base + @as(u64, slot) * s.slot_bytes, snap.buffers[i], stream);
    }
    // Synchronize so `snap` host memory can be freed or evicted immediately after restore.
    if (comptime Self.main_layout.per_slot_states.len > 0) {
        try self.main_gpu.wait();
    }
}
