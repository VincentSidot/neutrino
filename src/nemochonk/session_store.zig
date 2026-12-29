//! Multi-branch host-RAM prefix cache & Copy-on-Write `/v1/sessions` store
//! for NemoChonk-Nano-95B-A7B (`#129`).
//!
//! Stores refcounted host-RAM snapshots of:
//! - 32-layer GDP recurrent state (`conv` + `ssm` = `30.2 MiB`) + `target_h` (`12 KiB`)
//! - Compact populated prefixes (`0..tokens.len`) of the 8+1 MQA K/V caches,
//!   9-layer `int8` DSA Lightning Indexer K caches, and SealKV `Sink16` tables.
//!
//! Costs **`0 MiB` extra GPU VRAM**:
//! - `forkExplicit`: bumps refcounts on shared `GdpBlob` + `KvBlob` (`< 50 us`, `0` extra blob RAM).
//! - Incremental restore (`computeRestoreRange`): skips MQA/DSA prefix `[0..lcp)` already
//!   resident on GPU, restoring only the `30.2 MiB` GDP state + divergent KV tail (`< 3 ms`).
//! - Auto-prefix LRU pool (`max_auto_branches = 8`, `max_host_bytes = 4 GiB`): keeps
//!   divergent agent branches (e.g. `main` vs `fork_distill`, `off` vs `low`) warm
//!   without re-prefilling shared prefixes.

const std = @import("std");
const cuda = @import("cuda");
const l3_cache = @import("l3_cache");
const engine_mod = @import("engine.zig");
const dsa_mod = @import("dsa_indexer.zig");

const Allocator = std.mem.Allocator;
const NemoChonkEngine = engine_mod.NemoChonkEngine;

/// Model hidden dimension (`3072`).
pub const dim = engine_mod.dim;
/// Byte size of the 32-layer GDP depthwise-conv state (`~6.19 MiB`).
pub const gdp_conv_bytes: usize = engine_mod.num_gdp_blocks * 16896 * 3 * 4;
/// Byte size of the 32-layer GDP linear-attention SSM state (`24.0 MiB`).
pub const gdp_ssm_bytes: usize = engine_mod.num_gdp_blocks * 24 * 64 * 128 * 4;
/// Default maximum number of automatic prefix-cache branches retained in host RAM.
pub const default_max_auto_branches: usize = 8;
/// Default maximum number of automatic shared-rules prefix snapshots retained in host RAM (`#196`).
pub const default_max_shared_rules: usize = 2;
/// Default host-RAM ceiling for cached session snapshots (`4 GiB`).
pub const default_max_host_bytes: usize = 4 * 1024 * 1024 * 1024;

/// Errors returned by `SessionStore` operations.
pub const Error = error{
    OutOfMemory,
    SessionNotFound,
    EmptyMerge,
};

/// Refcounted host-RAM copy of NemoChonk's 32-layer GDP recurrent state + `target_h`.
pub const GdpBlob = struct {
    ref_count: u32 = 1,
    conv: []u8,
    ssm: []u8,
    target_h: [dim]f32 = @splat(0.0),
    has_target_h: bool = false,

    /// Allocates a `GdpBlob` initialized by duplicating `conv` and `ssm`.
    pub fn createFromSlices(
        gpa: Allocator,
        conv: []const u8,
        ssm: []const u8,
        target_h: [dim]f32,
        has_target_h: bool,
    ) Allocator.Error!*GdpBlob {
        const self = try gpa.create(GdpBlob);
        errdefer gpa.destroy(self);
        const conv_copy = try gpa.dupe(u8, conv);
        errdefer gpa.free(conv_copy);
        const ssm_copy = try gpa.dupe(u8, ssm);
        errdefer gpa.free(ssm_copy);
        self.* = .{
            .ref_count = 1,
            .conv = conv_copy,
            .ssm = ssm_copy,
            .target_h = target_h,
            .has_target_h = has_target_h,
        };
        return self;
    }

    /// Captures live GPU GDP state (`30.2 MiB`) from `eng` on `eng.stream`.
    pub fn captureFromEngine(
        gpa: Allocator,
        eng: *const NemoChonkEngine,
        target_h: [dim]f32,
        has_target_h: bool,
    ) (Allocator.Error || cuda.Error)!*GdpBlob {
        const self = try gpa.create(GdpBlob);
        errdefer gpa.destroy(self);
        const conv = try gpa.alloc(u8, gdp_conv_bytes);
        errdefer gpa.free(conv);
        const ssm = try gpa.alloc(u8, gdp_ssm_bytes);
        errdefer gpa.free(ssm);

        try cuda.memory.copyDtoHAsync(conv, eng.gdp_conv_state, eng.stream);
        try cuda.memory.copyDtoHAsync(ssm, eng.gdp_ssm_state, eng.stream);
        try eng.stream.synchronize();

        self.* = .{
            .ref_count = 1,
            .conv = conv,
            .ssm = ssm,
            .target_h = target_h,
            .has_target_h = has_target_h,
        };
        return self;
    }

    /// Restores this GDP snapshot onto `eng` via `eng.stream`.
    pub fn restoreToEngine(self: *const GdpBlob, eng: *NemoChonkEngine) cuda.Error!void {
        try cuda.memory.copyHtoDAsync(eng.gdp_conv_state, self.conv, eng.stream);
        try cuda.memory.copyHtoDAsync(eng.gdp_ssm_state, self.ssm, eng.stream);
        try eng.stream.synchronize();
    }

    /// Increments the reference count for zero-copy CoW sharing.
    pub fn retain(self: *GdpBlob) void {
        self.ref_count += 1;
    }

    /// Decrements the reference count and frees host memory when it reaches 0.
    pub fn release(self: *GdpBlob, gpa: Allocator) void {
        if (self.ref_count <= 1) {
            gpa.free(self.conv);
            gpa.free(self.ssm);
            gpa.destroy(self);
        } else {
            self.ref_count -= 1;
        }
    }

    /// Returns total host-RAM bytes owned by this blob.
    pub fn byteSize(self: *const GdpBlob) usize {
        return @sizeOf(GdpBlob) + self.conv.len + self.ssm.len;
    }
};

/// Refcounted host-RAM copy of the populated `[0..token_len)` prefix of
/// NemoChonk's 8+1 MQA K/V caches, 9-layer DSA indexer K caches, and SealKV sinks.
pub const KvBlob = struct {
    ref_count: u32 = 1,
    kv_mode: dsa_mod.KvMode,
    token_len: u32,
    mqa_k: []u8,
    mqa_v: []u8,
    mtp_k: []u8,
    mtp_v: []u8,
    dsa_k_q8: []u8,
    dsa_k_sc: []u8,
    sink_k: []u8,
    sink_v: []u8,

    /// Computes exact payload byte footprint for `token_len` tokens under `kv_mode`.
    pub fn payloadBytes(token_len: u32, kv_mode: dsa_mod.KvMode) usize {
        const n: usize = token_len;
        const row_b = dsa_mod.kvRowBytes(kv_mode);
        const mqa_bytes = engine_mod.num_mqa_blocks * n * row_b;
        const mtp_bytes = n * row_b;
        const dsa_q8 = dsa_mod.num_indexers * n * dsa_mod.head_dim;
        const dsa_sc = dsa_mod.num_indexers * n * 4;
        const sink_bytes: usize = if (kv_mode == .sealkv_q4_1)
            dsa_mod.num_indexers * dsa_mod.sealkv_sink_layer_bytes
        else
            0;
        return 2 * mqa_bytes + 2 * mtp_bytes + dsa_q8 + dsa_sc + 2 * sink_bytes;
    }

    /// Allocates a zero-initialized `KvBlob` sized for `token_len` tokens (used by
    /// both `captureFromEngine` and CPU unit tests).
    pub fn allocEmpty(gpa: Allocator, token_len: u32, kv_mode: dsa_mod.KvMode) Allocator.Error!*KvBlob {
        const self = try gpa.create(KvBlob);
        errdefer gpa.destroy(self);

        const n: usize = token_len;
        const row_b = dsa_mod.kvRowBytes(kv_mode);
        const mqa_bytes = engine_mod.num_mqa_blocks * n * row_b;
        const mtp_bytes = n * row_b;
        const dsa_q8_bytes = dsa_mod.num_indexers * n * dsa_mod.head_dim;
        const dsa_sc_bytes = dsa_mod.num_indexers * n * 4;
        const sink_bytes: usize = if (kv_mode == .sealkv_q4_1)
            dsa_mod.num_indexers * dsa_mod.sealkv_sink_layer_bytes
        else
            0;

        const mqa_k = try gpa.alloc(u8, mqa_bytes);
        errdefer gpa.free(mqa_k);
        const mqa_v = try gpa.alloc(u8, mqa_bytes);
        errdefer gpa.free(mqa_v);
        const mtp_k = try gpa.alloc(u8, mtp_bytes);
        errdefer gpa.free(mtp_k);
        const mtp_v = try gpa.alloc(u8, mtp_bytes);
        errdefer gpa.free(mtp_v);
        const dsa_k_q8 = try gpa.alloc(u8, dsa_q8_bytes);
        errdefer gpa.free(dsa_k_q8);
        const dsa_k_sc = try gpa.alloc(u8, dsa_sc_bytes);
        errdefer gpa.free(dsa_k_sc);
        const sink_k: []u8 = if (sink_bytes > 0) try gpa.alloc(u8, sink_bytes) else &.{};
        errdefer if (sink_k.len > 0) gpa.free(sink_k);
        const sink_v: []u8 = if (sink_bytes > 0) try gpa.alloc(u8, sink_bytes) else &.{};
        errdefer if (sink_v.len > 0) gpa.free(sink_v);

        self.* = .{
            .ref_count = 1,
            .kv_mode = kv_mode,
            .token_len = token_len,
            .mqa_k = mqa_k,
            .mqa_v = mqa_v,
            .mtp_k = mtp_k,
            .mtp_v = mtp_v,
            .dsa_k_q8 = dsa_k_q8,
            .dsa_k_sc = dsa_k_sc,
            .sink_k = sink_k,
            .sink_v = sink_v,
        };
        return self;
    }

    /// Captures the populated `[0..token_len)` prefix of all MQA, MTP, DSA, and
    /// SealKV Sink16 device caches from `eng` on `eng.stream`.
    pub fn captureFromEngine(
        gpa: Allocator,
        eng: *const NemoChonkEngine,
        token_len: u32,
    ) (Allocator.Error || cuda.Error)!*KvBlob {
        const self = try allocEmpty(gpa, token_len, eng.kv_mode);
        errdefer self.release(gpa);

        const n: usize = token_len;
        if (n == 0) return self;

        const row_b = dsa_mod.kvRowBytes(eng.kv_mode);
        const layer_kv = n * row_b;
        const layer_q8 = n * dsa_mod.head_dim;
        const layer_sc = n * 4;

        for (0..engine_mod.num_mqa_blocks) |l| {
            const dev_off = l * eng.mqa_kv_layer_stride;
            try cuda.memory.copyDtoHAsync(
                self.mqa_k[l * layer_kv .. (l + 1) * layer_kv],
                eng.mqa_k_cache + dev_off,
                eng.stream,
            );
            try cuda.memory.copyDtoHAsync(
                self.mqa_v[l * layer_kv .. (l + 1) * layer_kv],
                eng.mqa_v_cache + dev_off,
                eng.stream,
            );
        }
        if (eng.mtp_k_cache != 0) {
            try cuda.memory.copyDtoHAsync(self.mtp_k[0..layer_kv], eng.mtp_k_cache, eng.stream);
            try cuda.memory.copyDtoHAsync(self.mtp_v[0..layer_kv], eng.mtp_v_cache, eng.stream);
        }

        for (0..dsa_mod.num_indexers) |l| {
            try cuda.memory.copyDtoHAsync(
                self.dsa_k_q8[l * layer_q8 .. (l + 1) * layer_q8],
                eng.dsa_state.layerKCacheQ8(l),
                eng.stream,
            );
            try cuda.memory.copyDtoHAsync(
                self.dsa_k_sc[l * layer_sc .. (l + 1) * layer_sc],
                eng.dsa_state.layerKCacheSc(l),
                eng.stream,
            );
        }

        if (eng.kv_mode == .sealkv_q4_1 and self.sink_k.len > 0) {
            try cuda.memory.copyDtoHAsync(self.sink_k, eng.dsa_state.d_sink_k, eng.stream);
            try cuda.memory.copyDtoHAsync(self.sink_v, eng.dsa_state.d_sink_v, eng.stream);
        }

        try eng.stream.synchronize();
        return self;
    }

    /// Incrementally restores `[mqa_start_pos..restore_len)` for the 8 backbone MQA
    /// + DSA layers and `[mtp_start_pos..restore_len)` for the MTP layer onto `eng`.
    /// Positions before `start_pos` are already bit-exact on GPU and skipped!
    pub fn restoreToEngine(
        self: *const KvBlob,
        eng: *NemoChonkEngine,
        restore_len: u32,
        mqa_start_pos: u32,
        mtp_start_pos: u32,
    ) cuda.Error!void {
        const eff_len: usize = @min(restore_len, self.token_len);
        eng.kv_used_len = @max(eng.kv_used_len, @as(u32, @intCast(eff_len)));
        const mqa_from: usize = @min(mqa_start_pos, eff_len);
        const mtp_from: usize = @min(mtp_start_pos, eff_len);

        const row_b = dsa_mod.kvRowBytes(self.kv_mode);
        const total_layer_kv = @as(usize, self.token_len) * row_b;
        const total_layer_q8 = @as(usize, self.token_len) * dsa_mod.head_dim;
        const total_layer_sc = @as(usize, self.token_len) * 4;

        if (mqa_from < eff_len) {
            const kv_off = mqa_from * row_b;
            const kv_cnt = (eff_len - mqa_from) * row_b;
            const q8_off = mqa_from * dsa_mod.head_dim;
            const q8_cnt = (eff_len - mqa_from) * dsa_mod.head_dim;
            const sc_off = mqa_from * 4;
            const sc_cnt = (eff_len - mqa_from) * 4;

            for (0..engine_mod.num_mqa_blocks) |l| {
                const dev_kv = l * eng.mqa_kv_layer_stride + kv_off;
                const host_kv = l * total_layer_kv + kv_off;
                try cuda.memory.copyHtoDAsync(eng.mqa_k_cache + dev_kv, self.mqa_k[host_kv .. host_kv + kv_cnt], eng.stream);
                try cuda.memory.copyHtoDAsync(eng.mqa_v_cache + dev_kv, self.mqa_v[host_kv .. host_kv + kv_cnt], eng.stream);

                const host_q8 = l * total_layer_q8 + q8_off;
                const host_sc = l * total_layer_sc + sc_off;
                try cuda.memory.copyHtoDAsync(eng.dsa_state.layerKCacheQ8(l) + q8_off, self.dsa_k_q8[host_q8 .. host_q8 + q8_cnt], eng.stream);
                try cuda.memory.copyHtoDAsync(eng.dsa_state.layerKCacheSc(l) + sc_off, self.dsa_k_sc[host_sc .. host_sc + sc_cnt], eng.stream);
            }
        }

        if (mtp_from < eff_len and eng.mtp_k_cache != 0) {
            const kv_off = mtp_from * row_b;
            const kv_cnt = (eff_len - mtp_from) * row_b;
            const q8_off = mtp_from * dsa_mod.head_dim;
            const q8_cnt = (eff_len - mtp_from) * dsa_mod.head_dim;
            const sc_off = mtp_from * 4;
            const sc_cnt = (eff_len - mtp_from) * 4;

            try cuda.memory.copyHtoDAsync(eng.mtp_k_cache + kv_off, self.mtp_k[kv_off .. kv_off + kv_cnt], eng.stream);
            try cuda.memory.copyHtoDAsync(eng.mtp_v_cache + kv_off, self.mtp_v[kv_off .. kv_off + kv_cnt], eng.stream);

            const l = dsa_mod.mtp_slot;
            const host_q8 = l * total_layer_q8 + q8_off;
            const host_sc = l * total_layer_sc + sc_off;
            try cuda.memory.copyHtoDAsync(eng.dsa_state.layerKCacheQ8(l) + q8_off, self.dsa_k_q8[host_q8 .. host_q8 + q8_cnt], eng.stream);
            try cuda.memory.copyHtoDAsync(eng.dsa_state.layerKCacheSc(l) + sc_off, self.dsa_k_sc[host_sc .. host_sc + sc_cnt], eng.stream);
        }

        if (self.kv_mode == .sealkv_q4_1 and self.sink_k.len > 0) {
            const mqa_sink_bytes = engine_mod.num_mqa_blocks * dsa_mod.sealkv_sink_layer_bytes;
            if (mqa_from < dsa_mod.sealkv_sink_tokens) {
                try cuda.memory.copyHtoDAsync(eng.dsa_state.d_sink_k, self.sink_k[0..mqa_sink_bytes], eng.stream);
                try cuda.memory.copyHtoDAsync(eng.dsa_state.d_sink_v, self.sink_v[0..mqa_sink_bytes], eng.stream);
            }
            if (mtp_from < dsa_mod.sealkv_sink_tokens) {
                try cuda.memory.copyHtoDAsync(
                    eng.dsa_state.layerSinkK(dsa_mod.mtp_slot),
                    self.sink_k[mqa_sink_bytes..],
                    eng.stream,
                );
                try cuda.memory.copyHtoDAsync(
                    eng.dsa_state.layerSinkV(dsa_mod.mtp_slot),
                    self.sink_v[mqa_sink_bytes..],
                    eng.stream,
                );
            }
        }

        try eng.stream.synchronize();
        try eng.dsa_state.reset();
    }

    /// Increments the reference count for zero-copy CoW sharing.
    pub fn retain(self: *KvBlob) void {
        self.ref_count += 1;
    }

    /// Decrements the reference count and frees host memory when it reaches 0.
    pub fn release(self: *KvBlob, gpa: Allocator) void {
        if (self.ref_count <= 1) {
            gpa.free(self.mqa_k);
            gpa.free(self.mqa_v);
            gpa.free(self.mtp_k);
            gpa.free(self.mtp_v);
            gpa.free(self.dsa_k_q8);
            gpa.free(self.dsa_k_sc);
            if (self.sink_k.len > 0) gpa.free(self.sink_k);
            if (self.sink_v.len > 0) gpa.free(self.sink_v);
            gpa.destroy(self);
        } else {
            self.ref_count -= 1;
        }
    }

    /// Returns total host-RAM bytes owned by this blob.
    pub fn byteSize(self: *const KvBlob) usize {
        return @sizeOf(KvBlob) +
            self.mqa_k.len + self.mqa_v.len +
            self.mtp_k.len + self.mtp_v.len +
            self.dsa_k_q8.len + self.dsa_k_sc.len +
            self.sink_k.len + self.sink_v.len;
    }
};

/// One stored prefix branch or explicit `/v1/sessions` snapshot in host RAM.
pub const SessionEntry = struct {
    id: u64,
    parent_id: ?u64 = null,
    /// True for explicit `/v1/sessions` entries (never silently LRU-evicted by auto branches).
    explicit: bool = false,
    /// True for auto-snapshotted shared rules/tools prefixes (`namespace_hash == 0`, `#196`).
    shared_rules: bool = false,
    pinned: bool = false,
    namespace_hash: u64 = 0,
    tokens: []u32,
    vision_hash: u64 = 0,
    gdp: ?*GdpBlob = null,
    kv: ?*KvBlob = null,
    last_used_tick: u64 = 0,

    /// True when this entry shares its `KvBlob` with at least one other branch/session.
    pub fn isShared(self: *const SessionEntry) bool {
        if (self.kv) |k| return k.ref_count > 1;
        return false;
    }

    fn deinit(self: *SessionEntry, gpa: Allocator) void {
        gpa.free(self.tokens);
        if (self.gdp) |g| g.release(gpa);
        if (self.kv) |k| k.release(gpa);
        self.* = undefined;
    }
};

/// Incremental KV restore boundaries when switching from live GPU state to a target snapshot.
pub const RestoreRange = struct {
    /// First backbone MQA + DSA position that differs and must be HtoD-restored.
    mqa_start: u32,
    /// First MTP KV + DSA position that differs and must be HtoD-restored.
    mtp_start: u32,
};

/// Computes the exact incremental KV restore start positions when switching from
/// `(live_tokens, live_vision_hash)` currently on GPU to `(target_tokens, target_vision_hash)`.
pub fn computeRestoreRange(
    live_tokens: []const u32,
    live_vision_hash: u64,
    target_tokens: []const u32,
    target_vision_hash: u64,
) RestoreRange {
    if (live_tokens.len == 0 or live_vision_hash != target_vision_hash) {
        return .{ .mqa_start = 0, .mtp_start = 0 };
    }
    const lcp = longestCommonPrefix(live_tokens, target_tokens);
    return .{
        .mqa_start = @intCast(lcp),
        .mtp_start = @intCast(lcp -| 1),
    };
}

/// Length of the longest identical prefix shared by `a` and `b` (`l3_cache`, `#167`).
pub fn longestCommonPrefix(a: []const u32, b: []const u32) usize {
    return l3_cache.longestCommonPrefix(a, b);
}

/// Result of planning a Longest-Branch CoW + Exact Delta Replay merge across branches.
pub const MergePlan = struct {
    base_id: u64,
    base_len: usize,
    delta: []u32,

    /// Releases the owned `delta` token slice.
    pub fn deinit(self: *MergePlan, gpa: Allocator) void {
        gpa.free(self.delta);
        self.* = undefined;
    }
};

/// Aggregate statistics for `SessionStore` (exposed via `/v1/cache/stats`).
pub const StoreStats = struct {
    total_entries: u32 = 0,
    explicit_sessions: u32 = 0,
    auto_branches: u32 = 0,
    pinned_entries: u32 = 0,
    total_tokens: usize = 0,
    pinned_tokens: usize = 0,
    unique_bytes: usize = 0,
    max_host_bytes: usize = 0,
};

/// Reclamation counters returned by `SessionStore.evictNamespace`.
pub const EvictStats = struct {
    entries_freed: u32 = 0,
    tokens_freed: usize = 0,
    bytes_freed: usize = 0,
};

/// Host-RAM LRU pool of multi-branch prefix snapshots and explicit `/v1/sessions`
/// (`0 MiB` extra GPU VRAM, `#129`).
pub const SessionStore = struct {
    gpa: Allocator,
    max_auto_branches: usize = default_max_auto_branches,
    max_shared_rules: usize = default_max_shared_rules,
    max_host_bytes: usize = default_max_host_bytes,
    next_id: u64 = 1,
    tick: u64 = 0,
    entries: std.ArrayList(SessionEntry) = .empty,

    /// Initializes an empty `SessionStore` with the given LRU and host-RAM caps.
    pub fn init(gpa: Allocator, max_auto_branches: usize, max_host_bytes: usize) SessionStore {
        return .{
            .gpa = gpa,
            .max_auto_branches = max_auto_branches,
            .max_host_bytes = max_host_bytes,
        };
    }

    /// Releases all entries and decrements refcounts on all retained blobs.
    pub fn deinit(self: *SessionStore) void {
        for (self.entries.items) |*e| e.deinit(self.gpa);
        self.entries.deinit(self.gpa);
        self.* = undefined;
    }

    /// Computes total unique host-RAM bytes across all entries without double-counting
    /// CoW-shared `GdpBlob` / `KvBlob` allocations (0 heap allocations).
    pub fn totalUniqueBytes(self: *const SessionStore) usize {
        var total: usize = 0;
        for (self.entries.items, 0..) |*e, i| {
            total += e.tokens.len * @sizeOf(u32);
            if (e.gdp) |g| {
                var seen = false;
                for (self.entries.items[0..i]) |*prev| {
                    if (prev.gdp == g) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) total += g.byteSize();
            }
            if (e.kv) |k| {
                var seen = false;
                for (self.entries.items[0..i]) |*prev| {
                    if (prev.kv == k) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) total += k.byteSize();
            }
        }
        return total;
    }

    /// Returns aggregate store statistics for `/v1/cache/stats`.
    pub fn stats(self: *const SessionStore) StoreStats {
        var st: StoreStats = .{
            .total_entries = @intCast(self.entries.items.len),
            .unique_bytes = self.totalUniqueBytes(),
            .max_host_bytes = self.max_host_bytes,
        };
        for (self.entries.items) |*e| {
            st.total_tokens += e.tokens.len;
            if (e.explicit) st.explicit_sessions += 1 else st.auto_branches += 1;
            if (e.pinned) {
                st.pinned_entries += 1;
                st.pinned_tokens += e.tokens.len;
            }
        }
        return st;
    }

    /// Returns `true` if any entry in the store has identical `(tokens, vision_hash)` (`#206`).
    pub fn contains(self: *const SessionStore, tokens: []const u32, vision_hash: u64) bool {
        for (self.entries.items) |*e| {
            if (e.vision_hash == vision_hash and std.mem.eql(u32, e.tokens, tokens)) return true;
        }
        return false;
    }

    fn nextTick(self: *SessionStore) u64 {
        self.tick += 1;
        return self.tick;
    }

    /// Inserts or refreshes an automatic prefix-cache branch (retaining `gdp` and `kv`).
    /// Deduplicates identical `(tokens, vision_hash)` auto-branches and runs LRU eviction.
    pub fn putAutoBranch(
        self: *SessionStore,
        tokens: []const u32,
        vision_hash: u64,
        gdp: ?*GdpBlob,
        kv: ?*KvBlob,
        namespace_hash: u64,
        pinned: bool,
    ) Allocator.Error!u64 {
        if (tokens.len == 0 or self.max_auto_branches == 0) return 0;

        for (self.entries.items) |*e| {
            if (e.vision_hash == vision_hash and std.mem.eql(u32, e.tokens, tokens)) {
                e.last_used_tick = self.nextTick();
                if (!e.explicit) {
                    // Never overwrite a shared-rules (`#196`) or already-pinned entry's namespace with an unpinned insert (`#206`).
                    if (namespace_hash != 0 and !e.shared_rules and !(e.pinned and !pinned)) e.namespace_hash = namespace_hash;
                    if (pinned) e.pinned = true;
                    if (gdp != e.gdp) {
                        if (gdp) |g| g.retain();
                        if (e.gdp) |old| old.release(self.gpa);
                        e.gdp = gdp;
                    }
                    if (kv != e.kv) {
                        if (kv) |k| k.retain();
                        if (e.kv) |old| old.release(self.gpa);
                        e.kv = kv;
                    }
                }
                return e.id;
            }
        }

        const tok_copy = try self.gpa.dupe(u32, tokens);
        errdefer self.gpa.free(tok_copy);

        try self.entries.ensureUnusedCapacity(self.gpa, 1);
        if (gdp) |g| g.retain();
        if (kv) |k| k.retain();

        const id = self.next_id;
        self.next_id += 1;
        self.entries.appendAssumeCapacity(.{
            .id = id,
            .parent_id = null,
            .explicit = false,
            .pinned = pinned,
            .namespace_hash = namespace_hash,
            .tokens = tok_copy,
            .vision_hash = vision_hash,
            .gdp = gdp,
            .kv = kv,
            .last_used_tick = self.nextTick(),
        });

        self.evictIfNeeded(id);
        return id;
    }

    /// Inserts or refreshes a shared fixed rules/tools prefix snapshot (`namespace_hash = 0`,
    /// `shared_rules = true`, `#196`), protected from user namespace deletion and Tier-0 LRU churn.
    pub fn putSharedRules(
        self: *SessionStore,
        tokens: []const u32,
        vision_hash: u64,
        gdp: ?*GdpBlob,
        kv: ?*KvBlob,
    ) Allocator.Error!u64 {
        if (tokens.len == 0 or self.max_shared_rules == 0) return 0;

        for (self.entries.items) |*e| {
            if (e.vision_hash == vision_hash and std.mem.eql(u32, e.tokens, tokens)) {
                e.last_used_tick = self.nextTick();
                if (!e.explicit) {
                    e.shared_rules = true;
                    e.namespace_hash = 0;
                    if (gdp != e.gdp) {
                        if (gdp) |g| g.retain();
                        if (e.gdp) |old| old.release(self.gpa);
                        e.gdp = gdp;
                    }
                    if (kv != e.kv) {
                        if (kv) |k| k.retain();
                        if (e.kv) |old| old.release(self.gpa);
                        e.kv = kv;
                    }
                }
                return e.id;
            }
        }

        const tok_copy = try self.gpa.dupe(u32, tokens);
        errdefer self.gpa.free(tok_copy);

        try self.entries.ensureUnusedCapacity(self.gpa, 1);
        if (gdp) |g| g.retain();
        if (kv) |k| k.retain();

        const id = self.next_id;
        self.next_id += 1;
        self.entries.appendAssumeCapacity(.{
            .id = id,
            .parent_id = null,
            .explicit = false,
            .shared_rules = true,
            .pinned = false,
            .namespace_hash = 0,
            .tokens = tok_copy,
            .vision_hash = vision_hash,
            .gdp = gdp,
            .kv = kv,
            .last_used_tick = self.nextTick(),
        });

        self.evictIfNeeded(id);
        return id;
    }

    /// Creates a new explicit persistent `/v1/sessions` entry (retaining `gdp` and `kv`).
    pub fn createExplicit(
        self: *SessionStore,
        tokens: []const u32,
        vision_hash: u64,
        gdp: ?*GdpBlob,
        kv: ?*KvBlob,
    ) Allocator.Error!u64 {
        const tok_copy = try self.gpa.dupe(u32, tokens);
        errdefer self.gpa.free(tok_copy);

        try self.entries.ensureUnusedCapacity(self.gpa, 1);
        if (gdp) |g| g.retain();
        if (kv) |k| k.retain();

        const id = self.next_id;
        self.next_id += 1;
        self.entries.appendAssumeCapacity(.{
            .id = id,
            .parent_id = null,
            .explicit = true,
            .pinned = true,
            .tokens = tok_copy,
            .vision_hash = vision_hash,
            .gdp = gdp,
            .kv = kv,
            .last_used_tick = self.nextTick(),
        });

        self.evictIfNeeded(id);
        return id;
    }

    /// Zero-cost CoW fork of explicit session `parent_id`: increments blob refcounts
    /// (`0` blob copies, `0 MiB` extra GPU VRAM) and returns the child session ID.
    pub fn forkExplicit(self: *SessionStore, parent_id: u64) Error!u64 {
        const pidx = self.findExplicitIndex(parent_id) orelse return error.SessionNotFound;
        const parent = &self.entries.items[pidx];

        const tok_copy = try self.gpa.dupe(u32, parent.tokens);
        errdefer self.gpa.free(tok_copy);
        try self.entries.ensureUnusedCapacity(self.gpa, 1);

        // Re-fetch after potential ArrayList growth.
        const p = &self.entries.items[pidx];
        if (p.gdp) |g| g.retain();
        if (p.kv) |k| k.retain();

        const child_id = self.next_id;
        self.next_id += 1;
        const tick = self.nextTick();
        p.last_used_tick = tick;
        self.entries.appendAssumeCapacity(.{
            .id = child_id,
            .parent_id = parent_id,
            .explicit = true,
            .pinned = true,
            .tokens = tok_copy,
            .vision_hash = p.vision_hash,
            .gdp = p.gdp,
            .kv = p.kv,
            .last_used_tick = tick,
        });
        return child_id;
    }

    /// Updates an explicit session's tokens and snapshots in place (CoW-safe: releases
    /// old refs and retains new blobs).
    pub fn updateExplicit(
        self: *SessionStore,
        id: u64,
        tokens: []const u32,
        vision_hash: u64,
        gdp: ?*GdpBlob,
        kv: ?*KvBlob,
    ) Error!void {
        const idx = self.findExplicitIndex(id) orelse return error.SessionNotFound;
        const tok_copy = try self.gpa.dupe(u32, tokens);
        const e = &self.entries.items[idx];
        self.gpa.free(e.tokens);
        e.tokens = tok_copy;
        e.vision_hash = vision_hash;
        if (gdp != e.gdp) {
            if (gdp) |g| g.retain();
            if (e.gdp) |old| old.release(self.gpa);
            e.gdp = gdp;
        }
        if (kv != e.kv) {
            if (kv) |k| k.retain();
            if (e.kv) |old| old.release(self.gpa);
            e.kv = kv;
        }
        e.last_used_tick = self.nextTick();
        self.evictIfNeeded(id);
    }

    /// Deletes explicit session `id`, releasing its token buffer and blob references.
    pub fn deleteExplicit(self: *SessionStore, id: u64) Error!void {
        const idx = self.findExplicitIndex(id) orelse return error.SessionNotFound;
        var removed = self.entries.orderedRemove(idx);
        removed.deinit(self.gpa);
    }

    /// Returns a pointer to explicit session `id`, or `null` if not found.
    pub fn findExplicit(self: *SessionStore, id: u64) ?*SessionEntry {
        const idx = self.findExplicitIndex(id) orelse return null;
        return &self.entries.items[idx];
    }

    /// Searches ALL stored branches (explicit sessions and auto-branches) for the
    /// **longest exact strict prefix** of `prompt_ids` matching `vision_hash`.
    /// Strict prefix (`entry.tokens.len < prompt_ids.len`) guarantees at least 1
    /// suffix token remains for `lm_head` logit evaluation.
    pub fn findBestPrefix(
        self: *SessionStore,
        prompt_ids: []const u32,
        vision_hash: u64,
        image_token_id: u32,
    ) ?*SessionEntry {
        return self.findBestPrefixWithQuery(prompt_ids, l3_cache.VisionPrefixQuery.legacy(vision_hash, image_token_id));
    }

    /// Searches ALL stored branches for the longest exact strict prefix of `prompt_ids`
    /// matching prefix-local vision boundaries in `query` (`#193`).
    pub fn findBestPrefixWithQuery(
        self: *SessionStore,
        prompt_ids: []const u32,
        query: l3_cache.VisionPrefixQuery,
    ) ?*SessionEntry {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        var best_tick: u64 = 0;

        for (self.entries.items, 0..) |*e, i| {
            const n = e.tokens.len;
            if (n == 0 or n >= prompt_ids.len) continue;
            if (n < best_len) continue;
            if (n == best_len and e.last_used_tick <= best_tick) continue;
            if (!query.matchesEntry(prompt_ids, e.tokens, e.vision_hash)) continue;
            best_idx = i;
            best_len = n;
            best_tick = e.last_used_tick;
        }

        if (best_idx) |idx| {
            self.entries.items[idx].last_used_tick = self.nextTick();
            return &self.entries.items[idx];
        }
        return null;
    }

    /// Plans a Longest-Branch CoW + Exact Delta Replay merge across explicit `branch_ids`.
    pub fn computeMergePlan(
        self: *const SessionStore,
        gpa: Allocator,
        branch_ids: []const u64,
        separator: []const u32,
    ) Error!MergePlan {
        if (branch_ids.len == 0) return error.EmptyMerge;

        var base_pos: usize = 0;
        var base_len: usize = 0;
        for (branch_ids, 0..) |bid, i| {
            const idx = self.findExplicitIndex(bid) orelse return error.SessionNotFound;
            const len = self.entries.items[idx].tokens.len;
            if (i == 0 or len > base_len) {
                base_pos = i;
                base_len = len;
            }
        }

        const base_id = branch_ids[base_pos];
        const base_idx = self.findExplicitIndex(base_id).?;
        const base_toks = self.entries.items[base_idx].tokens;

        var delta: std.ArrayList(u32) = .empty;
        errdefer delta.deinit(gpa);
        for (branch_ids, 0..) |bid, i| {
            if (i == base_pos) continue;
            const oidx = self.findExplicitIndex(bid).?;
            const other_toks = self.entries.items[oidx].tokens;
            const lcp = longestCommonPrefix(base_toks, other_toks);
            if (lcp < other_toks.len) {
                if (separator.len > 0) try delta.appendSlice(gpa, separator);
                try delta.appendSlice(gpa, other_toks[lcp..]);
            }
        }

        return .{
            .base_id = base_id,
            .base_len = base_len,
            .delta = try delta.toOwnedSlice(gpa),
        };
    }

    /// Evicts auto-branches belonging to `namespace_hash`:
    /// - non-zero `namespace_hash`: evicts ALL matching auto-branches (including pinned ones, `#199`),
    ///   never touching `shared_rules` (`namespace_hash == 0`).
    /// - `namespace_hash == 0`: evicts all unpinned auto-branches (respecting `pinned`).
    pub fn evictNamespace(self: *SessionStore, namespace_hash: u64) EvictStats {
        const before_bytes = self.totalUniqueBytes();
        var freed_entries: u32 = 0;
        var freed_tokens: usize = 0;
        var i: usize = 0;
        while (i < self.entries.items.len) {
            const e = &self.entries.items[i];
            const matches = !e.explicit and (if (namespace_hash == 0) !e.pinned else e.namespace_hash == namespace_hash);
            if (matches) {
                freed_entries += 1;
                freed_tokens += e.tokens.len;
                var removed = self.entries.orderedRemove(i);
                removed.deinit(self.gpa);
            } else {
                i += 1;
            }
        }
        const after_bytes = self.totalUniqueBytes();
        return .{
            .entries_freed = freed_entries,
            .tokens_freed = freed_tokens,
            .bytes_freed = before_bytes -| after_bytes,
        };
    }

    /// Updates the `pinned` flag on all auto-branches belonging to `namespace_hash`.
    pub fn pinNamespace(self: *SessionStore, namespace_hash: u64, pinned: bool) u32 {
        var updated: u32 = 0;
        for (self.entries.items) |*e| {
            if (!e.explicit and e.namespace_hash == namespace_hash) {
                e.pinned = pinned;
                updated += 1;
            }
        }
        return updated;
    }

    fn findExplicitIndex(self: *const SessionStore, id: u64) ?usize {
        for (self.entries.items, 0..) |*e, i| {
            if (e.explicit and e.id == id) return i;
        }
        return null;
    }

    fn autoBranchCount(self: *const SessionStore) usize {
        var n: usize = 0;
        for (self.entries.items) |*e| {
            if (!e.explicit) n += 1;
        }
        return n;
    }

    fn sharedRulesCount(self: *const SessionStore) usize {
        var n: usize = 0;
        for (self.entries.items) |*e| {
            if (!e.explicit and e.shared_rules) n += 1;
        }
        return n;
    }

    fn evictIfNeeded(self: *SessionStore, protect_id: u64) void {
        // (a) Cap shared-rules snapshots at `max_shared_rules` so stale rules evict automatically (#196).
        while (self.sharedRulesCount() > self.max_shared_rules) {
            var victim_idx: ?usize = null;
            var oldest_tick: u64 = std.math.maxInt(u64);
            for (self.entries.items, 0..) |*e, i| {
                if (e.explicit or !e.shared_rules or e.pinned or e.id == protect_id) continue;
                if (e.last_used_tick < oldest_tick) {
                    oldest_tick = e.last_used_tick;
                    victim_idx = i;
                }
            }
            const idx = victim_idx orelse break;
            var removed = self.entries.orderedRemove(idx);
            removed.deinit(self.gpa);
        }

        // (b) Enforce branch & host-RAM caps: evict Tier-0 conversations (`!shared_rules`)
        //     before Tier-1 shared rules (`shared_rules`) (#196).
        while (self.autoBranchCount() > self.max_auto_branches or self.totalUniqueBytes() > self.max_host_bytes) {
            var victim_idx: ?usize = null;
            var victim_tier: u8 = 2; // 0 = !shared_rules, 1 = shared_rules
            var oldest_tick: u64 = std.math.maxInt(u64);
            for (self.entries.items, 0..) |*e, i| {
                if (e.explicit or e.pinned or e.id == protect_id) continue;
                const tier: u8 = if (e.shared_rules) 1 else 0;
                if (tier < victim_tier or (tier == victim_tier and e.last_used_tick < oldest_tick)) {
                    victim_tier = tier;
                    oldest_tick = e.last_used_tick;
                    victim_idx = i;
                }
            }
            const idx = victim_idx orelse break;
            var removed = self.entries.orderedRemove(idx);
            removed.deinit(self.gpa);
        }
    }
};

// =============================================================================
// CPU Unit Tests (0 GPU dependencies, OOM-checked via std.testing.allocator)
// =============================================================================

test "SessionStore create, CoW fork, longest-prefix match across branches, merge, and delete (#129)" {
    const gpa = std.testing.allocator;
    var store = SessionStore.init(gpa, 8, 64 << 20);
    defer store.deinit();

    const g1 = try GdpBlob.createFromSlices(gpa, "convA", "ssmA", @splat(1.0), true);
    defer g1.release(gpa);
    const k1 = try KvBlob.allocEmpty(gpa, 6, .sealkv_q4_1);
    defer k1.release(gpa);

    const base_toks = [_]u32{ 1, 36, 100, 37, 17, 200 };
    const s1 = try store.createExplicit(&base_toks, 0, g1, k1);
    try std.testing.expectEqual(@as(u32, 2), g1.ref_count);
    try std.testing.expectEqual(@as(u32, 2), k1.ref_count);

    // Zero-cost CoW fork: shares both GdpBlob and KvBlob without increasing unique bytes.
    const bytes_before_fork = store.totalUniqueBytes();
    const s2 = try store.forkExplicit(s1);
    try std.testing.expectEqual(@as(u32, 3), g1.ref_count);
    try std.testing.expectEqual(@as(u32, 3), k1.ref_count);
    try std.testing.expect(store.findExplicit(s2).?.isShared());
    try std.testing.expectEqual(bytes_before_fork + base_toks.len * @sizeOf(u32), store.totalUniqueBytes());

    // Diverge s1 (`main`) and s2 (`fork_distill`) with distinct tails and blobs.
    const g_main = try GdpBlob.createFromSlices(gpa, "convM", "ssmM", @splat(2.0), true);
    defer g_main.release(gpa);
    const k_main = try KvBlob.allocEmpty(gpa, 9, .sealkv_q4_1);
    defer k_main.release(gpa);
    const main_toks = [_]u32{ 1, 36, 100, 37, 17, 200, 301, 302, 303 };
    try store.updateExplicit(s1, &main_toks, 0, g_main, k_main);

    const g_fork = try GdpBlob.createFromSlices(gpa, "convF", "ssmF", @splat(3.0), true);
    defer g_fork.release(gpa);
    const k_fork = try KvBlob.allocEmpty(gpa, 8, .sealkv_q4_1);
    defer k_fork.release(gpa);
    const fork_toks = [_]u32{ 1, 36, 100, 37, 17, 200, 401, 402 };
    try store.updateExplicit(s2, &fork_toks, 0, g_fork, k_fork);

    // Longest-prefix match picks exact branch when alternating between main and fork_distill!
    const next_main = [_]u32{ 1, 36, 100, 37, 17, 200, 301, 302, 303, 999 };
    const hit_main = store.findBestPrefix(&next_main, 0, 10).?;
    try std.testing.expectEqual(s1, hit_main.id);
    try std.testing.expectEqual(@as(usize, 9), hit_main.tokens.len);

    const next_fork = [_]u32{ 1, 36, 100, 37, 17, 200, 401, 402, 888 };
    const hit_fork = store.findBestPrefix(&next_fork, 0, 10).?;
    try std.testing.expectEqual(s2, hit_fork.id);
    try std.testing.expectEqual(@as(usize, 8), hit_fork.tokens.len);

    // Exact length match (no suffix token left) must NOT match so lm_head always runs on >=1 token.
    try std.testing.expect(store.findBestPrefix(&fork_toks, 0, 10) == null);

    // Merge plan chooses longest branch (s1, len 9) as base and replays only s2's divergent delta (401, 402).
    var plan = try store.computeMergePlan(gpa, &.{ s2, s1 }, &.{777});
    defer plan.deinit(gpa);
    try std.testing.expectEqual(s1, plan.base_id);
    try std.testing.expectEqual(@as(usize, 9), plan.base_len);
    try std.testing.expectEqualSlices(u32, &.{ 777, 401, 402 }, plan.delta);

    // Delete explicit sessions and verify error on missing ID.
    try store.deleteExplicit(s2);
    try std.testing.expect(store.findExplicit(s2) == null);
    try std.testing.expectError(error.SessionNotFound, store.forkExplicit(s2));
    try std.testing.expectError(error.SessionNotFound, store.deleteExplicit(s2));
    try std.testing.expectError(error.EmptyMerge, store.computeMergePlan(gpa, &.{}, &.{}));
}

test "SessionStore auto-branch LRU eviction, vision hash isolation, and byte cap (#129)" {
    const gpa = std.testing.allocator;
    // Cap at max 2 auto-branches to deterministically verify LRU order.
    var store = SessionStore.init(gpa, 2, 64 << 20);
    defer store.deinit();

    const b1 = [_]u32{ 1, 10, 100 };
    const b2 = [_]u32{ 1, 20, 200 };
    const b3 = [_]u32{ 1, 30, 300 };

    const id1 = try store.putAutoBranch(&b1, 0, null, null, 0xAA, false);
    const id2 = try store.putAutoBranch(&b2, 0, null, null, 0xBB, false);
    // Touch b1 via findBestPrefix so b2 becomes the oldest LRU victim.
    const probe1 = [_]u32{ 1, 10, 100, 101 };
    try std.testing.expectEqual(id1, store.findBestPrefix(&probe1, 0, 10).?.id);

    // Inserting b3 must evict b2 (oldest), keeping b1 and b3!
    const id3 = try store.putAutoBranch(&b3, 0, null, null, 0xCC, false);
    try std.testing.expectEqual(@as(u32, 2), store.stats().auto_branches);
    try std.testing.expectEqual(id1, store.findBestPrefix(&probe1, 0, 10).?.id);
    const probe2 = [_]u32{ 1, 20, 200, 201 };
    try std.testing.expect(store.findBestPrefix(&probe2, 0, 10) == null);
    const probe3 = [_]u32{ 1, 30, 300, 301 };
    try std.testing.expectEqual(id3, store.findBestPrefix(&probe3, 0, 10).?.id);
    _ = id2;

    // Pin 0xAA so subsequent auto-branch inserts evict unpinned 0xCC instead!
    try std.testing.expectEqual(@as(u32, 1), store.pinNamespace(0xAA, true));

    // Vision hash isolation: same token IDs with distinct image hash must never collide.
    const img_toks = [_]u32{ 1, 10, 13, 50 };
    _ = try store.putAutoBranch(&img_toks, 0x1111, null, null, 0xDD, false);
    // 0xAA stayed pinned while unpinned 0xCC was evicted by LRU.
    try std.testing.expectEqual(id1, store.findBestPrefix(&probe1, 0, 10).?.id);
    try std.testing.expect(store.findBestPrefix(&probe3, 0, 10) == null);

    const img_probe = [_]u32{ 1, 10, 13, 50, 51 };
    try std.testing.expect(store.findBestPrefix(&img_probe, 0x1111, 10) != null);
    try std.testing.expect(store.findBestPrefix(&img_probe, 0x2222, 10) == null);
    // Additional `[IMG]` (10) in suffix must prevent aliasing.
    const img_probe_extra = [_]u32{ 1, 10, 13, 50, 10, 51 };
    try std.testing.expect(store.findBestPrefix(&img_probe_extra, 0x1111, 10) == null);

    // Namespace evict removes 0xDD cleanly.
    const ev = store.evictNamespace(0xDD);
    try std.testing.expectEqual(@as(u32, 1), ev.entries_freed);
    try std.testing.expect(store.findBestPrefix(&img_probe, 0x1111, 10) == null);
}

test "computeRestoreRange skips shared prefix KV and handles vision hash mismatch (#129)" {
    const live = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
    const target = [_]u32{ 1, 2, 3, 4, 5, 9, 10 };
    const r = computeRestoreRange(&live, 0, &target, 0);
    // LCP = 5 -> backbone MQA/DSA skips [0..5), MTP skips [0..4) (position 4 depends on token 5).
    try std.testing.expectEqual(@as(u32, 5), r.mqa_start);
    try std.testing.expectEqual(@as(u32, 4), r.mtp_start);

    // Different vision hash forces full restore from position 0.
    const r_vis = computeRestoreRange(&live, 0x1234, &target, 0x5678);
    try std.testing.expectEqual(@as(u32, 0), r_vis.mqa_start);
    try std.testing.expectEqual(@as(u32, 0), r_vis.mtp_start);
}

test "SessionStore byte-cap eviction and OOM safety (#129)" {
    const gpa = std.testing.allocator;
    // Allow at most 1 KvBlob of 4 F16 tokens (~50 KiB) so adding a 2nd evicts the 1st.
    const one_kv = KvBlob.payloadBytes(4, .f16) + @sizeOf(KvBlob) + 128;
    var store = SessionStore.init(gpa, 8, one_kv);
    defer store.deinit();

    const k1 = try KvBlob.allocEmpty(gpa, 4, .f16);
    defer k1.release(gpa);
    const k2 = try KvBlob.allocEmpty(gpa, 4, .f16);
    defer k2.release(gpa);

    _ = try store.putAutoBranch(&.{ 1, 2, 3, 4 }, 0, null, k1, 0, false);
    _ = try store.putAutoBranch(&.{ 5, 6, 7, 8 }, 0, null, k2, 0, false);
    try std.testing.expectEqual(@as(u32, 1), store.stats().auto_branches);
    try std.testing.expect(store.totalUniqueBytes() <= one_kv);

    // Verify clean OOM recovery under std.testing.checkAllAllocationFailures.
    const oom_test = struct {
        fn run(alloc: Allocator) !void {
            var s = SessionStore.init(alloc, 4, 16 << 20);
            defer s.deinit();
            const g = try GdpBlob.createFromSlices(alloc, "c", "s", @splat(0.0), false);
            defer g.release(alloc);
            const k = try KvBlob.allocEmpty(alloc, 2, .q8_0);
            defer k.release(alloc);
            const id = try s.createExplicit(&.{ 1, 2 }, 0, g, k);
            const child = try s.forkExplicit(id);
            try s.updateExplicit(child, &.{ 1, 2, 3 }, 0, g, k);
            var plan = try s.computeMergePlan(alloc, &.{ id, child }, &.{9});
            defer plan.deinit(alloc);
            try s.deleteExplicit(child);
        }
    }.run;
    try std.testing.checkAllAllocationFailures(gpa, oom_test, .{});
}

test "SessionStore findBestPrefixWithQuery matches prefix-local vision boundaries (#193)" {
    const gpa = std.testing.allocator;
    const vp = l3_cache.vision_prefix;
    const img: u32 = 10;
    const brk: u32 = 12;
    const end: u32 = 13;
    const row_bytes = 8;

    const pic1: [2 * row_bytes]u8 = @splat(1);
    const pic2: [2 * row_bytes]u8 = @splat(2);
    const pic2_alt: [2 * row_bytes]u8 = @splat(9);
    const h1 = vp.hashEmbedBytes(&pic1);
    const h12 = vp.hashEmbedBytes(&(pic1 ++ pic2));

    const p0 = [_]u32{ 1, 50, 51 };
    const p1 = [_]u32{ 1, 50, 51, img, brk, img, end, 60 };
    const p2 = [_]u32{ 1, 50, 51, img, brk, img, end, 60, img, brk, img, end, 70 };
    const p_mid = [_]u32{ 1, 50, 51, img, brk }; // invalid mid-picture snapshot

    var store = SessionStore.init(gpa, 8, 64 << 20);
    defer store.deinit();
    _ = try store.putAutoBranch(&p0, 0, null, null, 0, false);
    _ = try store.putAutoBranch(&p1, h1, null, null, 0, false);
    _ = try store.putAutoBranch(&p2, h12, null, null, 0, false);
    _ = try store.putAutoBranch(&p_mid, h1, null, null, 0, false);

    // 1. Adding Pic2 at the end reuses p1 (holding Pic1).
    const b12 = try vp.buildBoundariesFromBytes(gpa, &(pic1 ++ pic2), row_bytes, &.{ 2, 2 });
    defer gpa.free(b12);
    const q12: l3_cache.VisionPrefixQuery = .{ .image_token_id = img, .image_break_token_id = brk, .image_end_token_id = end, .boundaries = b12 };
    const prompt_add2 = p1 ++ [_]u32{ img, brk, img, end, 71 };
    const hit1 = store.findBestPrefixWithQuery(&prompt_add2, q12) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, p1.len), hit1.tokens.len);

    // 2. Replacing Pic2 in the middle skips p2 and reuses p1.
    const b_alt2 = try vp.buildBoundariesFromBytes(gpa, &(pic1 ++ pic2_alt), row_bytes, &.{ 2, 2 });
    defer gpa.free(b_alt2);
    const q_alt2: l3_cache.VisionPrefixQuery = .{ .image_token_id = img, .image_break_token_id = brk, .image_end_token_id = end, .boundaries = b_alt2 };
    const prompt_alt2 = p2 ++ [_]u32{71};
    const hit2 = store.findBestPrefixWithQuery(&prompt_alt2, q_alt2) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, p1.len), hit2.tokens.len);

    // 3. Replacing Pic1 with same token count refuses p1 and p_mid, falling back to text-only p0.
    const b_alt1 = try vp.buildBoundariesFromBytes(gpa, &pic2_alt, row_bytes, &.{2});
    defer gpa.free(b_alt1);
    const q_alt1: l3_cache.VisionPrefixQuery = .{ .image_token_id = img, .image_break_token_id = brk, .image_end_token_id = end, .boundaries = b_alt1 };
    const prompt_alt1 = p1 ++ [_]u32{61};
    const hit3 = store.findBestPrefixWithQuery(&prompt_alt1, q_alt1) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, p0.len), hit3.tokens.len);
}

test "SessionStore 2-tier shared rules LRU, stale rules eviction, dedup guard, and pinned namespace evict (#196, #199)" {
    const gpa = std.testing.allocator;
    var store = SessionStore.init(gpa, 3, 64 << 20);
    defer store.deinit();

    const r1 = [_]u32{ 1, 17, 100, 18 };
    const r2 = [_]u32{ 1, 17, 200, 18 };
    const r3 = [_]u32{ 1, 17, 300, 18 };
    const c1 = [_]u32{ 1, 17, 100, 18, 3, 501, 4 };
    const c2 = [_]u32{ 1, 17, 100, 18, 3, 502, 4 };
    const c3 = [_]u32{ 1, 17, 100, 18, 3, 503, 4 };

    // 1. Insert oldest shared rules r1 + two conversations c1, c2 (fills max_auto_branches = 3).
    const id_r1 = try store.putSharedRules(&r1, 0, null, null);
    _ = try store.putAutoBranch(&c1, 0, null, null, 0xAA, false);
    _ = try store.putAutoBranch(&c2, 0, null, null, 0xBB, false);

    // Inserting c3 MUST evict Tier-0 conversation c1 (newer than r1), keeping Tier-1 r1!
    _ = try store.putAutoBranch(&c3, 0, null, null, 0xCC, true);
    try std.testing.expectEqual(id_r1, store.findBestPrefix(&.{ 1, 17, 100, 18, 999 }, 0, 10).?.id);
    try std.testing.expectEqual(@as(usize, 4), store.findBestPrefix(&.{ 1, 17, 100, 18, 3, 501, 4, 9 }, 0, 10).?.tokens.len); // c1 evicted -> falls back to r1!

    // 2. Dedup guard: putAutoBranch with matching tokens + ns_hash != 0 MUST NOT overwrite shared_rules namespace_hash = 0!
    const dup_id = try store.putAutoBranch(&r1, 0, null, null, 0xDD, false);
    try std.testing.expectEqual(id_r1, dup_id);
    try std.testing.expectEqual(@as(u32, 0), store.evictNamespace(0xDD).entries_freed);
    try std.testing.expectEqual(id_r1, store.findBestPrefix(&.{ 1, 17, 100, 18, 999 }, 0, 10).?.id);

    // 3. #199: evictNamespace(0) respects pinned c3; explicit evictNamespace(0xCC) evicts pinned c3!
    const bulk_ev = store.evictNamespace(0);
    try std.testing.expect(bulk_ev.entries_freed > 0);
    try std.testing.expect(store.findBestPrefix(&.{ 1, 17, 100, 18, 3, 503, 4, 9 }, 0, 10) != null); // pinned c3 survived bulk ns=0
    const pin_ev = store.evictNamespace(0xCC);
    try std.testing.expectEqual(@as(u32, 1), pin_ev.entries_freed);
    try std.testing.expect(store.findBestPrefix(&.{ 1, 17, 100, 18, 3, 503, 4, 9 }, 0, 10) == null);

    // 4. Stale shared rules auto-eviction: max_shared_rules = 2 -> inserting r1, r2, r3 evicts oldest r1!
    _ = try store.putSharedRules(&r1, 0, null, null);
    _ = try store.putSharedRules(&r2, 0, null, null);
    _ = try store.putSharedRules(&r3, 0, null, null);
    try std.testing.expectEqual(@as(usize, 2), store.sharedRulesCount());
    try std.testing.expect(store.findBestPrefix(&.{ 1, 17, 100, 18, 999 }, 0, 10) == null);
    try std.testing.expect(store.findBestPrefix(&.{ 1, 17, 200, 18, 999 }, 0, 10) != null);
    try std.testing.expect(store.findBestPrefix(&.{ 1, 17, 300, 18, 999 }, 0, 10) != null);
}

test "SessionStore contains and unpinned putAutoBranch never hijacks or unpins a pinned entry (#206)" {
    const gpa = std.testing.allocator;
    var store = SessionStore.init(gpa, 4, 64 << 20);
    defer store.deinit();

    const toks = [_]u32{ 1, 17, 100, 101, 18 };
    const other = [_]u32{ 1, 17, 200, 201, 18 };

    try std.testing.expect(!store.contains(&toks, 0));
    const pinned_id = try store.putAutoBranch(&toks, 0, null, null, 0xAA, true);
    try std.testing.expect(store.contains(&toks, 0));
    try std.testing.expect(!store.contains(&toks, 0x1234));
    try std.testing.expect(!store.contains(&other, 0));
    try std.testing.expectEqual(@as(u32, 1), store.stats().pinned_entries);

    // Unpinned putAutoBranch with identical tokens & different namespace must NOT hijack namespace or unpin!
    const dup_id = try store.putAutoBranch(&toks, 0, null, null, 0xBB, false);
    try std.testing.expectEqual(pinned_id, dup_id);
    try std.testing.expectEqual(@as(u32, 1), store.stats().pinned_entries);

    // Deleting 0xBB must leave the pinned 0xAA entry intact in RAM.
    try std.testing.expectEqual(@as(u32, 0), store.evictNamespace(0xBB).entries_freed);
    try std.testing.expect(store.contains(&toks, 0));
    try std.testing.expectEqual(@as(u32, 1), store.stats().pinned_entries);

    // Deleting its own namespace 0xAA evicts it cleanly.
    try std.testing.expectEqual(@as(u32, 1), store.evictNamespace(0xAA).entries_freed);
    try std.testing.expect(!store.contains(&toks, 0));
    try std.testing.expectEqual(@as(u32, 0), store.stats().pinned_entries);
}
