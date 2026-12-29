//! Host-RAM shared rules and pinned prefix KV cache for **Muse-Glimmer-1.5-30B** (`#196`, `#206`).
//!
//! Generalized from a fixed 2-slot shared-rules cache to a bounded dynamic pool
//! storing both:
//! - Automatic fixed ATEM rules/tools snapshots (`shared_rules = true, namespace_hash = 0`, capped at `max_shared_rules`)
//! - Explicitly pinned prefix snapshots (`pinned = true, namespace_hash = ns`, immune to automatic LRU eviction,
//!   reclaimed only on explicit `evictNamespace(ns)` per `#199`)
//!
//! Supports rollback-aware matching (`findBestMatchWithRollback`) so a pinned prompt ending in
//! `<|start|>assistant` matches subsequent threads diverging right before `<|start|>user`
//! via O(1) `eng.rollback(prefix_len)`.

const std = @import("std");
const l3_cache = @import("l3_cache");
const engine_mod = @import("engine.zig");

const Allocator = std.mem.Allocator;

/// Reclamation counters returned by `SharedPrefixCache.evictNamespace` and `ServeAdapter.evictNamespace` (`#199`, `#206`).
pub const EvictStats = struct {
    entries_freed: u32 = 0,
    tokens_freed: usize = 0,
    bytes_freed: usize = 0,
};

/// Dynamic bounded host-RAM cache of shared rules/tools and pinned prefix KV snapshots (`0 MiB` VRAM, `#196`, `#206`).
pub const SharedPrefixCache = struct {
    /// Default maximum number of unpinned shared-rules snapshots retained simultaneously in host RAM.
    pub const default_max_shared_rules: usize = 2;
    /// Default host-RAM byte ceiling across all cached snapshots (`4 GiB`).
    pub const default_max_host_bytes: usize = 4 * 1024 * 1024 * 1024;

    /// One host-RAM prefix snapshot entry.
    pub const Entry = struct {
        namespace_hash: u64 = 0,
        pinned: bool = false,
        shared_rules: bool = false,
        tokens: []u32,
        vision_hash: u64 = 0,
        boundaries: []l3_cache.ImageBoundary = &.{},
        kv: engine_mod.KvSnapshot,
        last_tick: u64 = 0,

        /// Returns total host-RAM bytes owned by this entry.
        pub fn byteSize(self: *const Entry) usize {
            return self.tokens.len * @sizeOf(u32) +
                self.boundaries.len * @sizeOf(l3_cache.ImageBoundary) +
                self.kv.totalBytes();
        }

        fn deinit(self: *Entry, gpa: Allocator) void {
            gpa.free(self.tokens);
            if (self.boundaries.len > 0) gpa.free(self.boundaries);
            self.kv.deinit(gpa);
            self.* = undefined;
        }
    };

    /// Match result returned by `findBestMatchWithRollback` (`prefix_len <= entry.tokens.len`).
    pub const RollbackMatch = struct {
        entry: *const Entry,
        prefix_len: u32,
    };

    entries: std.ArrayList(Entry) = .empty,
    max_shared_rules: usize = default_max_shared_rules,
    max_host_bytes: usize = default_max_host_bytes,
    tick: u64 = 0,

    /// Releases all cached host-RAM snapshots and backing list storage.
    pub fn deinit(self: *SharedPrefixCache, gpa: Allocator) void {
        for (self.entries.items) |*e| e.deinit(gpa);
        self.entries.deinit(gpa);
        self.* = undefined;
    }

    /// Returns total host-RAM bytes held across all entries.
    pub fn totalBytes(self: *const SharedPrefixCache) usize {
        var total: usize = 0;
        for (self.entries.items) |*e| total += e.byteSize();
        return total;
    }

    /// Returns the number of cached entries.
    pub fn count(self: *const SharedPrefixCache) u32 {
        return @intCast(self.entries.items.len);
    }

    /// Returns total cached tokens across all entries.
    pub fn totalTokens(self: *const SharedPrefixCache) usize {
        var n: usize = 0;
        for (self.entries.items) |*e| n += e.tokens.len;
        return n;
    }

    /// Returns total cached tokens across entries with `pinned == true` (`#206`).
    pub fn pinnedTokens(self: *const SharedPrefixCache) usize {
        var n: usize = 0;
        for (self.entries.items) |*e| {
            if (e.pinned) n += e.tokens.len;
        }
        return n;
    }

    /// Returns `true` if an exact `(tokens, vision_hash)` snapshot is already cached.
    pub fn contains(self: *const SharedPrefixCache, tokens: []const u32, vision_hash: u64) bool {
        for (self.entries.items) |*e| {
            if (e.vision_hash == vision_hash and std.mem.eql(u32, e.tokens, tokens)) return true;
        }
        return false;
    }

    fn nextTick(self: *SharedPrefixCache) u64 {
        self.tick += 1;
        return self.tick;
    }

    /// Inserts or refreshes an automatic shared fixed rules/tools snapshot
    /// (`shared_rules = true, namespace_hash = 0, pinned = false`, `#196`), taking
    /// ownership of `kv` on success. On allocation failure, caller retains ownership of `kv`.
    /// Never overwrites an already-pinned entry's namespace or clears its `pinned` flag (`#206`).
    pub fn putSharedRules(
        self: *SharedPrefixCache,
        gpa: Allocator,
        tokens: []const u32,
        vision_hash: u64,
        boundaries: []const l3_cache.ImageBoundary,
        kv: engine_mod.KvSnapshot,
    ) Allocator.Error!void {
        if (tokens.len == 0 or self.max_shared_rules == 0) {
            var drop = kv;
            drop.deinit(gpa);
            return;
        }

        for (self.entries.items, 0..) |*e, i| {
            if (e.vision_hash == vision_hash and std.mem.eql(u32, e.tokens, tokens)) {
                const bounds_copy: []l3_cache.ImageBoundary = if (boundaries.len > 0)
                    try gpa.dupe(l3_cache.ImageBoundary, boundaries)
                else
                    &.{};
                e.last_tick = self.nextTick();
                if (!e.pinned) {
                    e.shared_rules = true;
                    e.namespace_hash = 0;
                }
                if (e.boundaries.len > 0) gpa.free(e.boundaries);
                e.boundaries = bounds_copy;
                e.kv.deinit(gpa);
                e.kv = kv;
                self.evictIfNeeded(gpa, i);
                return;
            }
        }

        const tok_copy = try gpa.dupe(u32, tokens);
        errdefer gpa.free(tok_copy);
        const bounds_copy: []l3_cache.ImageBoundary = if (boundaries.len > 0)
            try gpa.dupe(l3_cache.ImageBoundary, boundaries)
        else
            &.{};
        errdefer if (bounds_copy.len > 0) gpa.free(bounds_copy);
        try self.entries.ensureUnusedCapacity(gpa, 1);

        self.entries.appendAssumeCapacity(.{
            .namespace_hash = 0,
            .pinned = false,
            .shared_rules = true,
            .tokens = tok_copy,
            .vision_hash = vision_hash,
            .boundaries = bounds_copy,
            .kv = kv,
            .last_tick = self.nextTick(),
        });
        self.evictIfNeeded(gpa, self.entries.items.len - 1);
    }

    /// Inserts or refreshes a pinned prefix snapshot (`pinned = true, shared_rules = false`, `#206`),
    /// protected from automatic LRU eviction. Takes ownership of `kv` on success; on allocation
    /// failure, caller retains ownership of `kv`.
    /// Never overwrites a `shared_rules` (`namespace_hash == 0`) entry's namespace.
    pub fn putPinned(
        self: *SharedPrefixCache,
        gpa: Allocator,
        tokens: []const u32,
        vision_hash: u64,
        boundaries: []const l3_cache.ImageBoundary,
        kv: engine_mod.KvSnapshot,
        namespace_hash: u64,
    ) Allocator.Error!void {
        if (tokens.len == 0) {
            var drop = kv;
            drop.deinit(gpa);
            return;
        }

        for (self.entries.items, 0..) |*e, i| {
            if (e.vision_hash == vision_hash and std.mem.eql(u32, e.tokens, tokens)) {
                const bounds_copy: []l3_cache.ImageBoundary = if (boundaries.len > 0)
                    try gpa.dupe(l3_cache.ImageBoundary, boundaries)
                else
                    &.{};
                e.last_tick = self.nextTick();
                if (namespace_hash != 0 and !e.shared_rules) {
                    e.namespace_hash = namespace_hash;
                }
                e.pinned = true;
                if (e.boundaries.len > 0) gpa.free(e.boundaries);
                e.boundaries = bounds_copy;
                e.kv.deinit(gpa);
                e.kv = kv;
                self.evictIfNeeded(gpa, i);
                return;
            }
        }

        const tok_copy = try gpa.dupe(u32, tokens);
        errdefer gpa.free(tok_copy);
        const bounds_copy: []l3_cache.ImageBoundary = if (boundaries.len > 0)
            try gpa.dupe(l3_cache.ImageBoundary, boundaries)
        else
            &.{};
        errdefer if (bounds_copy.len > 0) gpa.free(bounds_copy);
        try self.entries.ensureUnusedCapacity(gpa, 1);

        self.entries.appendAssumeCapacity(.{
            .namespace_hash = namespace_hash,
            .pinned = true,
            .shared_rules = false,
            .tokens = tok_copy,
            .vision_hash = vision_hash,
            .boundaries = bounds_copy,
            .kv = kv,
            .last_tick = self.nextTick(),
        });
        self.evictIfNeeded(gpa, self.entries.items.len - 1);
    }

    /// Evicts ALL entries matching `ns_hash` (including `pinned == true` per `#199`),
    /// leaving `ns_hash == 0` (`shared_rules`) and all other namespaces untouched (`#206`).
    pub fn evictNamespace(self: *SharedPrefixCache, gpa: Allocator, ns_hash: u64) EvictStats {
        if (ns_hash == 0) return .{};
        var stats: EvictStats = .{};
        var i: usize = 0;
        while (i < self.entries.items.len) {
            if (self.entries.items[i].namespace_hash == ns_hash) {
                var removed = self.entries.orderedRemove(i);
                stats.entries_freed += 1;
                stats.tokens_freed += removed.tokens.len;
                stats.bytes_freed += removed.byteSize();
                removed.deinit(gpa);
            } else {
                i += 1;
            }
        }
        return stats;
    }

    /// Updates `e.pinned` for all entries belonging to `ns_hash` (`ns_hash == 0` is a no-op).
    pub fn pinNamespace(self: *SharedPrefixCache, ns_hash: u64, pinned: bool) u32 {
        if (ns_hash == 0) return 0;
        var updated: u32 = 0;
        for (self.entries.items) |*e| {
            if (e.namespace_hash == ns_hash) {
                e.pinned = pinned;
                updated += 1;
            }
        }
        return updated;
    }

    /// Finds the longest strict prefix (allowing clean SWA-safe rollback of a longer cached entry,
    /// e.g. a pinned prompt ending in `<|start|>assistant` matched by a new thread diverging at
    /// `<|start|>user`) matching `query` (`#206`).
    pub fn findBestMatchWithRollback(
        self: *SharedPrefixCache,
        prompt_ids: []const u32,
        query: l3_cache.VisionPrefixQuery,
        sliding_window: u32,
        swa_ring_cap: u32,
    ) ?RollbackMatch {
        if (prompt_ids.len <= 1) return null;

        var best_idx: ?usize = null;
        var best_len: u32 = 0;
        var best_exact = false;
        var best_tick: u64 = 0;

        for (self.entries.items, 0..) |*e, i| {
            if (e.tokens.len == 0) continue;
            const entry_query: l3_cache.VisionPrefixQuery = .{
                .image_token_id = query.image_token_id,
                .image_break_token_id = query.image_break_token_id,
                .image_end_token_id = query.image_end_token_id,
                .boundaries = e.boundaries,
                .legacy_exact_hash = if (e.boundaries.len == 0) e.vision_hash else 0,
            };
            const cand_usize = l3_cache.vision_prefix.longestValidRollbackPrefix(
                e.tokens,
                entry_query,
                prompt_ids,
                query,
            );
            if (cand_usize == 0) continue;
            const cand: u32 = @intCast(cand_usize);
            const eff_ring_cap: u32 = if (swa_ring_cap > 0) swa_ring_cap else e.kv.swa_ring_cap;
            if (!engine_mod.isSwaPrefixIntact(e.kv.seq_len, cand, sliding_window, eff_ring_cap)) continue;

            const cur_exact = (cand == e.tokens.len);
            if (cand < best_len) continue;
            if (cand == best_len) {
                if (best_exact and !cur_exact) continue;
                if (cur_exact == best_exact and e.last_tick <= best_tick) continue;
            }
            best_idx = i;
            best_len = cand;
            best_exact = cur_exact;
            best_tick = e.last_tick;
        }

        if (best_idx) |idx| {
            self.entries.items[idx].last_tick = self.nextTick();
            return .{
                .entry = &self.entries.items[idx],
                .prefix_len = best_len,
            };
        }
        return null;
    }

    fn unpinnedSharedRulesCount(self: *const SharedPrefixCache) usize {
        var n: usize = 0;
        for (self.entries.items) |*e| {
            if (e.shared_rules and !e.pinned) n += 1;
        }
        return n;
    }

    fn evictIfNeeded(self: *SharedPrefixCache, gpa: Allocator, protect_idx_in: usize) void {
        var protect_idx = protect_idx_in;

        // (a) Cap unpinned shared-rules snapshots at `max_shared_rules` (never evicts `pinned`).
        while (self.unpinnedSharedRulesCount() > self.max_shared_rules) {
            var victim_idx: ?usize = null;
            var oldest_tick: u64 = std.math.maxInt(u64);
            for (self.entries.items, 0..) |*e, i| {
                if (!e.shared_rules or e.pinned or i == protect_idx) continue;
                if (e.last_tick < oldest_tick) {
                    oldest_tick = e.last_tick;
                    victim_idx = i;
                }
            }
            const idx = victim_idx orelse break;
            var removed = self.entries.orderedRemove(idx);
            removed.deinit(gpa);
            if (idx < protect_idx) protect_idx -= 1;
        }

        // (b) Enforce `max_host_bytes` cap across unpinned entries (never evicts `pinned`).
        while (self.totalBytes() > self.max_host_bytes) {
            var victim_idx: ?usize = null;
            var victim_tier: u8 = 2; // 0 = non-shared unpinned, 1 = shared_rules unpinned
            var oldest_tick: u64 = std.math.maxInt(u64);
            for (self.entries.items, 0..) |*e, i| {
                if (e.pinned or i == protect_idx) continue;
                const tier: u8 = if (e.shared_rules) 1 else 0;
                if (tier < victim_tier or (tier == victim_tier and e.last_tick < oldest_tick)) {
                    victim_tier = tier;
                    oldest_tick = e.last_tick;
                    victim_idx = i;
                }
            }
            const idx = victim_idx orelse break;
            var removed = self.entries.orderedRemove(idx);
            removed.deinit(gpa);
            if (idx < protect_idx) protect_idx -= 1;
        }
    }
};

// ============================================================================
// Unit Tests (CPU-Only)
// ============================================================================

fn makeDummyKvSnapshot(gpa: Allocator, seq_len: u32, fill: u8) Allocator.Error!engine_mod.KvSnapshot {
    const swa = try gpa.alloc(u8, 16);
    errdefer gpa.free(swa);
    const full = try gpa.alloc(u8, 32);
    errdefer gpa.free(full);
    @memset(swa, fill);
    @memset(full, fill +% 1);
    return .{
        .seq_len = seq_len,
        .kv_mode = .f16,
        .swa_ring_cap = 2112,
        .full_per_layer_bytes = 32,
        .swa_bytes = swa,
        .full_bytes = full,
        .sink_bytes = &.{},
    };
}

test "SharedPrefixCache shared-rules LRU, pinned protection, dedup guard, and namespace eviction (#196, #199, #206)" {
    const gpa = std.testing.allocator;
    var cache: SharedPrefixCache = .{};
    defer cache.deinit(gpa);

    const r1 = [_]u32{ 200_000, 1, 2, 3 };
    const r2 = [_]u32{ 200_000, 1, 2, 3, 4, 5 };
    const r3 = [_]u32{ 200_000, 9, 8, 7 };
    const p1 = [_]u32{ 200_000, 10, 20, 30, 40 };

    // 1. Insert pinned entry in ns=0xAA alongside two shared-rules entries.
    try cache.putPinned(gpa, &p1, 0, &.{}, try makeDummyKvSnapshot(gpa, p1.len, 0xAA), 0xAA);
    try cache.putSharedRules(gpa, &r1, 0, &.{}, try makeDummyKvSnapshot(gpa, r1.len, 0x11));
    try cache.putSharedRules(gpa, &r2, 0, &.{}, try makeDummyKvSnapshot(gpa, r2.len, 0x22));
    try std.testing.expectEqual(@as(u32, 3), cache.count());
    try std.testing.expectEqual(@as(usize, p1.len), cache.pinnedTokens());
    try std.testing.expect(cache.totalBytes() > 0);

    // Touch r2 via rollback match so r1 becomes oldest unpinned shared_rules.
    const probe_r2 = [_]u32{ 200_000, 1, 2, 3, 4, 5, 99 };
    const m_r2 = cache.findBestMatchWithRollback(&probe_r2, .{}, 2048, 2112).?;
    try std.testing.expectEqual(@as(u32, r2.len), m_r2.prefix_len);
    try std.testing.expectEqual(@as(u8, 0x22), m_r2.entry.kv.swa_bytes[0]);

    // Inserting r3 evicts oldest unpinned shared_rules r1, keeping r2, r3, AND pinned p1!
    try cache.putSharedRules(gpa, &r3, 0, &.{}, try makeDummyKvSnapshot(gpa, r3.len, 0x33));
    try std.testing.expectEqual(@as(u32, 3), cache.count());
    try std.testing.expect(!cache.contains(&r1, 0));
    try std.testing.expect(cache.contains(&r2, 0));
    try std.testing.expect(cache.contains(&r3, 0));
    try std.testing.expect(cache.contains(&p1, 0));

    // 2. Dedup guard: unpinned putSharedRules on p1 MUST NOT hijack namespace or unpin p1!
    try cache.putSharedRules(gpa, &p1, 0, &.{}, try makeDummyKvSnapshot(gpa, p1.len, 0xAB));
    try std.testing.expectEqual(@as(usize, p1.len), cache.pinnedTokens());

    // Dedup guard: putPinned on shared_rules r3 MUST NOT tag shared_rules with user namespace!
    try cache.putPinned(gpa, &r3, 0, &.{}, try makeDummyKvSnapshot(gpa, r3.len, 0x44), 0xBB);
    try std.testing.expectEqual(@as(u32, 0), cache.evictNamespace(gpa, 0xBB).entries_freed);
    try std.testing.expect(cache.contains(&r3, 0));

    // 3. Namespace eviction: deleting unrelated Thread 1 (0xCC) or ns=0 leaves pinned p1 intact;
    //    deleting p1's OWN namespace (0xAA) removes p1 cleanly (#199, #206)!
    try std.testing.expectEqual(@as(u32, 0), cache.evictNamespace(gpa, 0).entries_freed);
    try std.testing.expectEqual(@as(u32, 0), cache.evictNamespace(gpa, 0xCC).entries_freed);
    try std.testing.expect(cache.contains(&p1, 0));

    const ev = cache.evictNamespace(gpa, 0xAA);
    try std.testing.expectEqual(@as(u32, 1), ev.entries_freed);
    try std.testing.expectEqual(@as(usize, p1.len), ev.tokens_freed);
    try std.testing.expect(ev.bytes_freed > 0);
    try std.testing.expect(!cache.contains(&p1, 0));
    try std.testing.expect(cache.contains(&r2, 0));
    try std.testing.expect(cache.contains(&r3, 0));
}

test "SharedPrefixCache findBestMatchWithRollback supports ATEM <|start|>assistant rollback and SWA bounds (#206)" {
    const gpa = std.testing.allocator;
    var cache: SharedPrefixCache = .{};
    defer cache.deinit(gpa);

    // Pinned prompt ending in `<|start|>assistant` (tokens 200_006, 500):
    // [BOS, <|start|>, system, r1, r2, <|eom|>, <|start|>, assistant]
    const pinned_prompt = [_]u32{ 200_000, 200_006, 100, 101, 102, 200_007, 200_006, 500 };
    try cache.putPinned(gpa, &pinned_prompt, 0, &.{}, try makeDummyKvSnapshot(gpa, pinned_prompt.len, 0x77), 0x1234);

    // Subsequent thread diverges right at `<|start|>user` (token 600 instead of 500):
    const thread2 = [_]u32{ 200_000, 200_006, 100, 101, 102, 200_007, 200_006, 600, 700, 200_007, 200_006, 500 };
    const hit = cache.findBestMatchWithRollback(&thread2, .{}, 2048, 2112) orelse return error.TestUnexpectedResult;
    // Matches all 7 shared tokens [0..7) so ServeAdapter restores KV@8 and calls eng.rollback(7)!
    try std.testing.expectEqual(@as(u32, 7), hit.prefix_len);
    try std.testing.expectEqual(@as(usize, 8), hit.entry.tokens.len);

    // Exact length prompt (no suffix token left) matches up to len - 1 (7) via rollback,
    // guaranteeing at least 1 suffix token always remains for LM-head logits.
    const exact_hit = cache.findBestMatchWithRollback(&pinned_prompt, .{}, 2048, 2112) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 7), exact_hit.prefix_len);

    // SWA ring-wrap safety: if snapshot seq_len = 3000 (ring_cap = 2112), rolling back to 7 is NOT intact -> null!
    var wrapped_cache: SharedPrefixCache = .{};
    defer wrapped_cache.deinit(gpa);
    try wrapped_cache.putPinned(gpa, &pinned_prompt, 0, &.{}, try makeDummyKvSnapshot(gpa, 3000, 0x88), 0x5678);
    try std.testing.expect(wrapped_cache.findBestMatchWithRollback(&thread2, .{}, 2048, 2112) == null);

    // pinNamespace toggles pinned status and updates pinnedTokens.
    try std.testing.expectEqual(@as(u32, 1), cache.pinNamespace(0x1234, false));
    try std.testing.expectEqual(@as(usize, 0), cache.pinnedTokens());
    try std.testing.expectEqual(@as(u32, 1), cache.pinNamespace(0x1234, true));
    try std.testing.expectEqual(@as(usize, pinned_prompt.len), cache.pinnedTokens());
}

test "SharedPrefixCache OOM safety leaves caller owning KvSnapshot with zero leaks (#206)" {
    const gpa = std.testing.allocator;
    const oom_fn = struct {
        fn run(alloc: Allocator) !void {
            var c: SharedPrefixCache = .{};
            defer c.deinit(alloc);
            {
                var k1 = try makeDummyKvSnapshot(alloc, 3, 0x55);
                errdefer k1.deinit(alloc);
                try c.putSharedRules(alloc, &.{ 1, 2, 3 }, 0, &.{}, k1);
            }
            {
                var k2 = try makeDummyKvSnapshot(alloc, 4, 0x66);
                errdefer k2.deinit(alloc);
                try c.putPinned(alloc, &.{ 1, 2, 3, 4 }, 0, &.{}, k2, 0x99);
            }
            // Dedup refresh with boundary allocation under OOM injection.
            {
                const b = [_]l3_cache.ImageBoundary{.{ .image_tokens = 2, .hash = 0xBEEF }};
                var k3 = try makeDummyKvSnapshot(alloc, 4, 0x77);
                errdefer k3.deinit(alloc);
                try c.putPinned(alloc, &.{ 1, 2, 3, 4 }, 0, &b, k3, 0x99);
            }
        }
    }.run;
    try std.testing.checkAllAllocationFailures(gpa, oom_fn, .{});
}
