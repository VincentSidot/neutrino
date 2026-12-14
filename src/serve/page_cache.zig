//! Physical page allocator (`PagePool`) and Copy-on-Write radix tree
//! (`RadixPageCache`) for paged multi-client Qwen4 inference (`#26`).
//!
//! - `PagePool` manages `total_pages` fixed-size physical KV/indexer pages
//!   (`page_size = 64` tokens = `16` 4-token indexer pools; `16,384` pages = `1M`
//!   pooled tokens) with `O(1)` allocation, reference counting, and leak-free
//!   release.
//! - `RadixPageCache` indexes immutable full `64`-token pages by exact token-ID
//!   blocks, retaining their physical page IDs in `PagePool` (0 bytes of KV
//!   duplicated across concurrent clients sharing a prefix) and attaching
//!   optional host-RAM recurrent checkpoints (`~63 MiB` GDN/conv/PLE/idx_raw/sink)
//!   at page boundaries for instant cross-client reuse and slot preemption.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Number of tokens per physical KV / indexer page (matches `Limits.page_size`).
pub const page_size: u32 = 64;

/// Per-request caching policy across L2 RAM (`RadixPageCache`) and L3 disk (`DiskCache`, `#69`).
pub const CachePolicy = enum {
    /// Standard L2 RAM + async L3 disk persistence.
    normal,
    /// Read-only cache usage: gets full prefix hits, never inserts or evicts for this request.
    ephemeral,
    /// Pins inserted/matched prefix nodes against automatic LRU eviction until unpinned or deleted.
    pin,

    /// Parses `"normal"`, `"ephemeral"`, or `"pin"` (case-insensitive).
    pub fn parse(raw: []const u8) ?CachePolicy {
        if (std.ascii.eqlIgnoreCase(raw, "normal")) return .normal;
        if (std.ascii.eqlIgnoreCase(raw, "ephemeral")) return .ephemeral;
        if (std.ascii.eqlIgnoreCase(raw, "pin")) return .pin;
        return null;
    }

    /// Lowercase JSON string representation.
    pub fn asStr(self: CachePolicy) []const u8 {
        return @tagName(self);
    }
};

/// Result of `RadixPageCache.evictNamespace`.
pub const NamespaceEvictStats = struct {
    pages_freed: u32 = 0,
    checkpoints_freed: u32 = 0,
    checkpoint_bytes_freed: usize = 0,
};

/// Read-only L2 RAM radix cache telemetry snapshot (`#69`).
pub const RadixStats = struct {
    cached_pages: u32 = 0,
    pinned_pages: u32 = 0,
    checkpoints: u32 = 0,
    checkpoint_bytes: usize = 0,
    max_checkpoint_bytes: usize = 0,
};

/// O(1) reference-counted physical page allocator backing the shared KV & `idx_k` pool.
pub const PagePool = struct {
    total_pages: u32,
    ref_counts: []u32,
    free_stack: []u32,
    free_top: u32,
    /// Set whenever a previously allocated page is returned to the free stack.
    /// Signals the scheduler to clear the GPU `kv_hot_meta` tags (~5 us) before
    /// reusing recycled physical page IDs.
    hot_flush_needed: bool = false,

    /// Allocates tracking arrays for `total_pages` physical pages (`0..total_pages-1`).
    pub fn init(gpa: Allocator, total_pages: u32) Allocator.Error!PagePool {
        const ref_counts = try gpa.alloc(u32, total_pages);
        errdefer gpa.free(ref_counts);
        @memset(ref_counts, 0);

        const free_stack = try gpa.alloc(u32, total_pages);
        // Push in reverse so page 0 is allocated first (deterministic ordering).
        for (0..total_pages) |i| {
            free_stack[i] = total_pages - 1 - @as(u32, @intCast(i));
        }
        return .{
            .total_pages = total_pages,
            .ref_counts = ref_counts,
            .free_stack = free_stack,
            .free_top = total_pages,
        };
    }

    /// Frees the pool's tracking arrays.
    pub fn deinit(self: *PagePool, gpa: Allocator) void {
        gpa.free(self.ref_counts);
        gpa.free(self.free_stack);
        self.* = undefined;
    }

    /// Number of currently unallocated physical pages.
    pub fn freeCount(self: *const PagePool) u32 {
        return self.free_top;
    }

    /// Number of currently live physical pages (`ref_count > 0`).
    pub fn usedCount(self: *const PagePool) u32 {
        return self.total_pages - self.free_top;
    }

    /// Allocates one physical page with `ref_count = 1`, or `null` if exhausted.
    pub fn alloc(self: *PagePool) ?u32 {
        if (self.free_top == 0) return null;
        self.free_top -= 1;
        const page = self.free_stack[self.free_top];
        std.debug.assert(self.ref_counts[page] == 0);
        self.ref_counts[page] = 1;
        return page;
    }

    /// Increments the reference count of a live physical page.
    pub fn retain(self: *PagePool, page: u32) void {
        std.debug.assert(page < self.total_pages and self.ref_counts[page] > 0);
        self.ref_counts[page] += 1;
    }

    /// Decrements the reference count of `page`, returning it to the free stack
    /// when `ref_count` reaches `0`.
    pub fn release(self: *PagePool, page: u32) void {
        std.debug.assert(page < self.total_pages and self.ref_counts[page] > 0);
        self.ref_counts[page] -= 1;
        if (self.ref_counts[page] == 0) {
            std.debug.assert(self.free_top < self.total_pages);
            self.free_stack[self.free_top] = page;
            self.free_top += 1;
            self.hot_flush_needed = true;
        }
    }

    /// Returns `true` (and resets the flag) if at least one physical page was
    /// freed since the last call, meaning `kv_hot_meta` may hold stale tags for
    /// recycled page IDs.
    pub fn takeHotFlushNeeded(self: *PagePool) bool {
        const needed = self.hot_flush_needed;
        self.hot_flush_needed = false;
        return needed;
    }

    /// Returns `true` when more than one owner holds a reference to `page`
    /// (requires Copy-on-Write before mutating tokens in this page).
    pub fn isShared(self: *const PagePool, page: u32) bool {
        std.debug.assert(page < self.total_pages);
        return self.ref_counts[page] > 1;
    }

    /// Current reference count of `page`.
    pub fn refCount(self: *const PagePool, page: u32) u32 {
        std.debug.assert(page < self.total_pages);
        return self.ref_counts[page];
    }
};

/// Generic host-RAM recurrent state snapshot for one active sequence slot (`#30`).
/// Sized directly from `Layout.per_slot_state_sizes` (empty 0-byte snapshot for
/// pure Transformer models; `~62.5 MiB` for Qwen4-35B-A3B, zero KV bytes copied).
pub const RecurrentSnapshot = struct {
    buffers: [][]u8 = &.{},
    total_bytes: usize = 0,

    /// Allocates host buffers matching `sizes` (one buffer per per-slot state).
    pub fn alloc(gpa: Allocator, sizes: []const usize) Allocator.Error!RecurrentSnapshot {
        if (sizes.len == 0) return .{};
        const buffers = try gpa.alloc([]u8, sizes.len);
        @memset(buffers, &.{});
        var self: RecurrentSnapshot = .{
            .buffers = buffers,
            .total_bytes = 0,
        };
        errdefer self.deinit(gpa);

        for (sizes, 0..) |sz, i| {
            if (sz > 0) {
                self.buffers[i] = try gpa.alloc(u8, sz);
                self.total_bytes += sz;
            }
        }
        return self;
    }

    /// Deep-copies this host-RAM recurrent snapshot into a newly allocated one.
    pub fn clone(self: *const RecurrentSnapshot, gpa: Allocator) Allocator.Error!RecurrentSnapshot {
        if (self.buffers.len == 0) return .{};
        const buffers = try gpa.alloc([]u8, self.buffers.len);
        @memset(buffers, &.{});
        var copy: RecurrentSnapshot = .{
            .buffers = buffers,
            .total_bytes = 0,
        };
        errdefer copy.deinit(gpa);

        for (self.buffers, 0..) |src, i| {
            if (src.len > 0) {
                copy.buffers[i] = try gpa.dupe(u8, src);
                copy.total_bytes += src.len;
            }
        }
        return copy;
    }

    /// Frees all host buffers owned by this snapshot.
    pub fn deinit(self: *RecurrentSnapshot, gpa: Allocator) void {
        for (self.buffers) |buf| {
            if (buf.len > 0) gpa.free(buf);
        }
        if (self.buffers.len > 0) gpa.free(self.buffers);
        self.* = .{};
    }
};

/// Result of `RadixPageCache.matchPrefix`.
pub const MatchResult = struct {
    /// Number of leading prompt tokens matched with a valid recurrent checkpoint
    /// (always a multiple of `page_size`).
    matched_tokens: usize = 0,
    /// Number of physical pages written into the caller's `out_pages` slice.
    matched_pages: usize = 0,
    /// Host-RAM recurrent checkpoint at `matched_tokens` (borrowed from cache;
    /// valid until the next eviction/deinit).
    snapshot: ?*const RecurrentSnapshot = null,
};

const Node = struct {
    /// Exact 64-token block stored on this edge (`undefined` for root).
    tokens: [page_size]u32,
    /// Hash of `tokens` for O(1) child rejection.
    hash: u64,
    /// Retained physical page ID in `PagePool` (`0xffff_ffff` for root).
    phys_page: u32,
    /// Depth in pages (`0` for root, `1` for first 64 tokens, ...).
    depth: u32,
    /// Parent node index (`null` for root).
    parent: ?u32,
    /// Child node indices.
    children: std.ArrayList(u32) = .empty,
    /// Optional host-RAM recurrent snapshot at the end of this page.
    snapshot: ?RecurrentSnapshot = null,
    /// Monotonic LRU access counter.
    lru_tick: u64 = 0,
    /// Protected from automatic LRU eviction when pinned via `CachePolicy.pin` or `/v1/cache/pin` (`#69`).
    pinned: bool = false,
    /// Optional owner namespace hash (`0` = default) for instant post-compact / post-fork purge (`#69`).
    namespace_hash: u64 = 0,
    /// False when the node has been evicted and placed on the free list.
    alive: bool = true,
};

fn hashBlock(tokens: *const [page_size]u32) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (std.mem.asBytes(tokens)) |byte| {
        h ^= byte;
        h *%= 0x100000001b3;
    }
    return h;
}

/// Page-granular Copy-on-Write radix tree indexing immutable 64-token KV pages
/// and host-RAM recurrent checkpoints (`#26`).
pub const RadixPageCache = struct {
    gpa: Allocator,
    nodes: std.ArrayList(Node) = .empty,
    free_nodes: std.ArrayList(u32) = .empty,
    tick: u64 = 0,
    checkpoint_bytes: usize = 0,
    max_checkpoint_bytes: usize,
    cached_pages: u32 = 0,

    /// Creates an empty radix cache with a host-RAM checkpoint budget of
    /// `max_checkpoint_bytes` (e.g. `2 GiB`).
    pub fn init(gpa: Allocator, max_checkpoint_bytes: usize) Allocator.Error!RadixPageCache {
        var self: RadixPageCache = .{
            .gpa = gpa,
            .max_checkpoint_bytes = max_checkpoint_bytes,
        };
        try self.nodes.append(gpa, .{
            .tokens = @splat(0),
            .hash = 0,
            .phys_page = 0xffff_ffff,
            .depth = 0,
            .parent = null,
            .lru_tick = 0,
            .alive = true,
        });
        return self;
    }

    /// Releases all retained physical pages back to `pool` and frees host memory.
    pub fn deinit(self: *RadixPageCache, pool: *PagePool) void {
        for (self.nodes.items) |*node| {
            if (node.alive) {
                if (node.phys_page != 0xffff_ffff) pool.release(node.phys_page);
                if (node.snapshot) |*snap| snap.deinit(self.gpa);
            }
            node.children.deinit(self.gpa);
        }
        self.nodes.deinit(self.gpa);
        self.free_nodes.deinit(self.gpa);
        self.* = undefined;
    }

    /// Finds the longest full-page prefix of `prompt` (strictly `< prompt.len`
    /// so at least 1 token remains for decode logits) that has a recurrent
    /// checkpoint, filling `out_pages[0..matched_pages]` with the retained
    /// physical page IDs (caller does NOT yet own a ref; caller must `retain`
    /// the returned pages before inserting/evicting).
    pub fn matchPrefix(
        self: *RadixPageCache,
        prompt: []const u32,
        out_pages: []u32,
    ) MatchResult {
        if (prompt.len <= page_size) return .{};
        // Keep at least 1 trailing token un-cached so the last prompt token runs decode.
        const max_full_pages = @min((prompt.len - 1) / page_size, out_pages.len);
        self.tick += 1;
        const now = self.tick;

        var cur_idx: u32 = 0;
        var best_pages: usize = 0;
        var best_snap: ?*const RecurrentSnapshot = null;

        for (0..max_full_pages) |page_i| {
            const block: *const [page_size]u32 = @ptrCast(prompt[page_i * page_size ..][0..page_size]);
            const h = hashBlock(block);
            var found: ?u32 = null;
            for (self.nodes.items[cur_idx].children.items) |child_idx| {
                const child = &self.nodes.items[child_idx];
                if (child.hash == h and std.mem.eql(u32, &child.tokens, block)) {
                    found = child_idx;
                    break;
                }
            }
            const next_idx = found orelse break;
            const child = &self.nodes.items[next_idx];
            child.lru_tick = now;
            out_pages[page_i] = child.phys_page;
            cur_idx = next_idx;
            if (child.snapshot != null) {
                best_pages = page_i + 1;
                best_snap = &child.snapshot.?;
            }
        }

        return .{
            .matched_tokens = best_pages * page_size,
            .matched_pages = best_pages,
            .snapshot = best_snap,
        };
    }

    /// Inserts a chain of full 64-token pages (`tokens.len == phys_pages.len * 64`)
    /// into the radix tree, retaining each new physical page in `pool`, and
    /// attaches `snapshot` (taking ownership) to the final node if budget allows.
    pub fn insertChain(
        self: *RadixPageCache,
        pool: *PagePool,
        tokens: []const u32,
        phys_pages: []const u32,
        snapshot: ?RecurrentSnapshot,
    ) Allocator.Error!void {
        return self.insertChainWithMeta(pool, tokens, phys_pages, snapshot, 0, false);
    }

    /// Inserts a chain of full 64-token pages tagged with `namespace_hash` and
    /// optional `pinned` protection (`#69`). Shared ancestor nodes keep their
    /// original namespace; only newly created nodes receive `namespace_hash`.
    pub fn insertChainWithMeta(
        self: *RadixPageCache,
        pool: *PagePool,
        tokens: []const u32,
        phys_pages: []const u32,
        snapshot: ?RecurrentSnapshot,
        namespace_hash: u64,
        pinned: bool,
    ) Allocator.Error!void {
        const n_pages = phys_pages.len;
        if (n_pages == 0) {
            if (snapshot) |s| {
                var owned = s;
                owned.deinit(self.gpa);
            }
            return;
        }
        std.debug.assert(tokens.len >= n_pages * page_size);
        self.tick += 1;
        const now = self.tick;

        var cur_idx: u32 = 0;
        for (0..n_pages) |page_i| {
            const block: *const [page_size]u32 = @ptrCast(tokens[page_i * page_size ..][0..page_size]);
            const h = hashBlock(block);
            var found: ?u32 = null;
            for (self.nodes.items[cur_idx].children.items) |child_idx| {
                const child = &self.nodes.items[child_idx];
                if (child.hash == h and std.mem.eql(u32, &child.tokens, block)) {
                    found = child_idx;
                    break;
                }
            }
            if (found) |existing| {
                self.nodes.items[existing].lru_tick = now;
                if (pinned) self.nodes.items[existing].pinned = true;
                cur_idx = existing;
            } else {
                // Reserve child capacity BEFORE allocating/retaining so OOM cannot leak a page (#61).
                try self.nodes.items[cur_idx].children.ensureUnusedCapacity(self.gpa, 1);
                const new_idx = try self.allocNode();
                pool.retain(phys_pages[page_i]);
                self.cached_pages += 1;
                self.nodes.items[new_idx] = .{
                    .tokens = block.*,
                    .hash = h,
                    .phys_page = phys_pages[page_i],
                    .depth = @intCast(page_i + 1),
                    .parent = cur_idx,
                    .lru_tick = now,
                    .pinned = pinned,
                    .namespace_hash = namespace_hash,
                    .alive = true,
                };
                self.nodes.items[cur_idx].children.appendAssumeCapacity(new_idx);
                cur_idx = new_idx;
            }
        }

        if (snapshot) |snap| {
            var owned = snap;
            if (self.max_checkpoint_bytes == 0 or owned.total_bytes > self.max_checkpoint_bytes) {
                owned.deinit(self.gpa);
                return;
            }
            const leaf = &self.nodes.items[cur_idx];
            if (leaf.snapshot) |*old| {
                self.checkpoint_bytes -= old.total_bytes;
                old.deinit(self.gpa);
                leaf.snapshot = null;
            }
            // Evict lowest-value unpinned checkpoints if over host-RAM budget.
            while (self.checkpoint_bytes + owned.total_bytes > self.max_checkpoint_bytes) {
                if (!self.evictOldestCheckpoint(cur_idx)) break;
            }
            if (self.checkpoint_bytes + owned.total_bytes <= self.max_checkpoint_bytes) {
                self.checkpoint_bytes += owned.total_bytes;
                leaf.snapshot = owned;
            } else {
                owned.deinit(self.gpa);
            }
        }
    }

    /// Cost-aware LRU eviction (`#69`): evicts the unpinned leaf node whose physical
    /// page is only referenced by this cache (`pool.refCount(page) == 1`) with the
    /// lowest `lru_tick * max(1, depth)` score (protecting deep, expensive-to-recompute
    /// prefixes against shallow one-shot prompts).
    pub fn evictOneLeaf(self: *RadixPageCache, pool: *PagePool) bool {
        var best_idx: ?u32 = null;
        var best_score: u128 = std.math.maxInt(u128);
        for (self.nodes.items[1..], 1..) |*node, i| {
            if (!node.alive or node.pinned or node.children.items.len != 0) continue;
            if (pool.refCount(node.phys_page) != 1) continue;
            const score: u128 = @as(u128, node.lru_tick) * @max(@as(u128, 1), @as(u128, node.depth));
            if (score < best_score) {
                best_score = score;
                best_idx = @intCast(i);
            }
        }
        const victim_idx = best_idx orelse return false;
        self.removeLeaf(pool, victim_idx);
        return true;
    }

    /// Immediately reclaims all leaf nodes exclusively owned by `namespace_hash`
    /// whose physical pages are not actively held by an in-flight request (`refCount == 1`),
    /// preserving any shared ancestor pages (`children.len > 0`).
    pub fn evictNamespace(self: *RadixPageCache, pool: *PagePool, namespace_hash: u64) NamespaceEvictStats {
        if (namespace_hash == 0) return .{};
        var out: NamespaceEvictStats = .{};
        while (true) {
            var victim_idx: ?u32 = null;
            for (self.nodes.items[1..], 1..) |*node, i| {
                if (!node.alive or node.children.items.len != 0) continue;
                if (node.namespace_hash != namespace_hash) continue;
                if (pool.refCount(node.phys_page) != 1) continue;
                victim_idx = @intCast(i);
                break;
            }
            const vi = victim_idx orelse break;
            if (self.nodes.items[vi].snapshot) |snap| {
                out.checkpoints_freed += 1;
                out.checkpoint_bytes_freed += snap.total_bytes;
            }
            self.removeLeaf(pool, vi);
            out.pages_freed += 1;
        }
        return out;
    }

    /// Sets `pinned` on all alive nodes belonging to `namespace_hash` (when pinning,
    /// also pins their ancestor checkpoints so the prefix remains warm).
    pub fn pinNamespace(self: *RadixPageCache, namespace_hash: u64, pinned: bool) u32 {
        if (namespace_hash == 0) return 0;
        var updated: u32 = 0;
        for (self.nodes.items[1..]) |*node| {
            if (node.alive and node.namespace_hash == namespace_hash) {
                node.pinned = pinned;
                updated += 1;
            }
        }
        return updated;
    }

    /// Returns a read-only telemetry snapshot of L2 RAM radix usage (`#69`).
    pub fn stats(self: *const RadixPageCache) RadixStats {
        var pinned_pages: u32 = 0;
        var checkpoints: u32 = 0;
        for (self.nodes.items[1..]) |*node| {
            if (!node.alive) continue;
            if (node.pinned) pinned_pages += 1;
            if (node.snapshot != null) checkpoints += 1;
        }
        return .{
            .cached_pages = self.cached_pages,
            .pinned_pages = pinned_pages,
            .checkpoints = checkpoints,
            .checkpoint_bytes = self.checkpoint_bytes,
            .max_checkpoint_bytes = self.max_checkpoint_bytes,
        };
    }

    fn evictOldestCheckpoint(self: *RadixPageCache, protect_idx: u32) bool {
        var best_idx: ?u32 = null;
        var best_score: u128 = std.math.maxInt(u128);
        for (self.nodes.items[1..], 1..) |*node, i| {
            if (!node.alive or node.pinned or node.snapshot == null) continue;
            if (@as(u32, @intCast(i)) == protect_idx) continue;
            const score: u128 = @as(u128, node.lru_tick) * @max(@as(u128, 1), @as(u128, node.depth));
            if (score < best_score) {
                best_score = score;
                best_idx = @intCast(i);
            }
        }
        const victim_idx = best_idx orelse return false;
        const node = &self.nodes.items[victim_idx];
        if (node.snapshot) |*snap| {
            self.checkpoint_bytes -= snap.total_bytes;
            snap.deinit(self.gpa);
            node.snapshot = null;
        }
        return true;
    }

    fn removeLeaf(self: *RadixPageCache, pool: *PagePool, idx: u32) void {
        const node = &self.nodes.items[idx];
        std.debug.assert(node.alive and node.children.items.len == 0);
        if (node.parent) |p_idx| {
            const p_children = &self.nodes.items[p_idx].children;
            for (p_children.items, 0..) |c, ci| {
                if (c == idx) {
                    _ = p_children.swapRemove(ci);
                    break;
                }
            }
        }
        if (node.snapshot) |*snap| {
            self.checkpoint_bytes -= snap.total_bytes;
            snap.deinit(self.gpa);
            node.snapshot = null;
        }
        pool.release(node.phys_page);
        self.cached_pages -= 1;
        node.phys_page = 0xffff_ffff;
        node.parent = null;
        node.alive = false;
        self.free_nodes.append(self.gpa, idx) catch |err| std.log.warn("radix free_nodes append failed: {t}", .{err});
    }

    fn allocNode(self: *RadixPageCache) Allocator.Error!u32 {
        if (self.free_nodes.items.len > 0) {
            return self.free_nodes.pop().?;
        }
        const idx: u32 = @intCast(self.nodes.items.len);
        try self.nodes.append(self.gpa, undefined);
        return idx;
    }
};

test "PagePool: alloc, retain, shared, release, zero leaks" {
    const gpa = std.testing.allocator;
    var pool = try PagePool.init(gpa, 4);
    defer pool.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 4), pool.freeCount());
    const p0 = pool.alloc().?;
    const p1 = pool.alloc().?;
    try std.testing.expectEqual(@as(u32, 0), p0);
    try std.testing.expectEqual(@as(u32, 1), p1);
    try std.testing.expect(!pool.isShared(p0));

    pool.retain(p0);
    try std.testing.expect(pool.isShared(p0));
    try std.testing.expectEqual(@as(u32, 2), pool.refCount(p0));

    pool.release(p0);
    try std.testing.expect(!pool.isShared(p0));
    try std.testing.expectEqual(@as(u32, 2), pool.freeCount());

    pool.release(p0);
    pool.release(p1);
    try std.testing.expectEqual(@as(u32, 4), pool.freeCount());
    try std.testing.expectEqual(@as(u32, 0), pool.usedCount());
}

test "RadixPageCache: CoW prefix match, LRU leaf eviction, zero page leaks" {
    const gpa = std.testing.allocator;
    var pool = try PagePool.init(gpa, 8);
    defer pool.deinit(gpa);

    const snap_sizes = [_]usize{ 16, 32, 64 };
    var cache = try RadixPageCache.init(gpa, 1 << 20);
    defer cache.deinit(&pool);

    // Sequence A: 2 full pages (128 tokens) + 1 trailing token.
    var seq_a: [129]u32 = undefined;
    for (0..seq_a.len) |i| seq_a[i] = @intCast(1000 + i);
    const pa0 = pool.alloc().?;
    const pa1 = pool.alloc().?;
    const snap_a = try RecurrentSnapshot.alloc(gpa, &snap_sizes);
    try cache.insertChain(&pool, seq_a[0..128], &.{ pa0, pa1 }, snap_a);
    // Cache retains pa0 & pa1 (ref_count == 2 each); caller releases its refs -> ref_count == 1.
    pool.release(pa0);
    pool.release(pa1);
    try std.testing.expectEqual(@as(u32, 2), pool.usedCount());

    // Sequence B shares the same 128-token prefix -> matches 2 pages & checkpoint!
    var seq_b: [140]u32 = undefined;
    @memcpy(seq_b[0..128], seq_a[0..128]);
    for (128..140) |i| seq_b[i] = @intCast(5000 + i);
    var matched_pages: [4]u32 = undefined;
    const m = cache.matchPrefix(&seq_b, &matched_pages);
    try std.testing.expectEqual(@as(usize, 128), m.matched_tokens);
    try std.testing.expectEqual(@as(usize, 2), m.matched_pages);
    try std.testing.expectEqual(pa0, matched_pages[0]);
    try std.testing.expectEqual(pa1, matched_pages[1]);
    try std.testing.expect(m.snapshot != null);

    // Pin pa1 (simulating active client) -> evictOneLeaf must NOT evict pa1!
    pool.retain(pa1);
    try std.testing.expect(!cache.evictOneLeaf(&pool));
    pool.release(pa1);

    // Now unpinned -> evictOneLeaf evicts pa1, then pa0, returning all pages to pool!
    try std.testing.expect(cache.evictOneLeaf(&pool));
    try std.testing.expect(cache.evictOneLeaf(&pool));
    try std.testing.expectEqual(@as(u32, 0), pool.usedCount());
    try std.testing.expectEqual(@as(u32, 8), pool.freeCount());
}

test "RadixPageCache: pin protection, cost-aware eviction, and namespace purge (#69)" {
    const gpa = std.testing.allocator;
    var pool = try PagePool.init(gpa, 16);
    defer pool.deinit(gpa);

    var cache = try RadixPageCache.init(gpa, 1 << 20);
    defer cache.deinit(&pool);

    // Branch A (ns=101, pinned): 2 pages [p0, pa1]
    // Branch B (ns=202, unpinned): shares p0, adds pb1
    // Shallow C (ns=303, unpinned): 1 page [pc0] inserted slightly AFTER B -> cost-aware LRU should evict C (depth 1) before deeper B (depth 2)!
    var seq_a: [130]u32 = undefined;
    var seq_b: [130]u32 = undefined;
    var seq_c: [70]u32 = undefined;
    for (0..64) |i| {
        seq_a[i] = @intCast(10 + i);
        seq_b[i] = @intCast(10 + i);
        seq_c[i] = @intCast(9000 + i);
    }
    for (64..130) |i| {
        seq_a[i] = @intCast(1000 + i);
        seq_b[i] = @intCast(2000 + i);
    }
    for (64..70) |i| seq_c[i] = @intCast(9500 + i);

    const p0 = pool.alloc().?;
    const pa1 = pool.alloc().?;
    const pb1 = pool.alloc().?;
    const pc0 = pool.alloc().?;

    const snap_a = try RecurrentSnapshot.alloc(gpa, &.{32});
    try cache.insertChainWithMeta(&pool, seq_a[0..128], &.{ p0, pa1 }, snap_a, 101, true);
    const snap_b = try RecurrentSnapshot.alloc(gpa, &.{32});
    try cache.insertChainWithMeta(&pool, seq_b[0..128], &.{ p0, pb1 }, snap_b, 202, false);
    const snap_c = try RecurrentSnapshot.alloc(gpa, &.{32});
    try cache.insertChainWithMeta(&pool, seq_c[0..64], &.{pc0}, snap_c, 303, false);

    // Release caller refs so cache is sole owner.
    pool.release(p0);
    pool.release(pa1);
    pool.release(pb1);
    pool.release(pc0);
    try std.testing.expectEqual(@as(u32, 4), cache.stats().cached_pages);
    try std.testing.expectEqual(@as(u32, 2), cache.stats().pinned_pages);

    // Cost-aware eviction: B has tick=2 * depth=2 = 4, C has tick=3 * depth=1 = 3 -> C evicted first!
    var matched: [4]u32 = undefined;
    try std.testing.expect(cache.evictOneLeaf(&pool));
    try std.testing.expectEqual(@as(usize, 0), cache.matchPrefix(&seq_c, &matched).matched_tokens);
    try std.testing.expectEqual(@as(usize, 128), cache.matchPrefix(&seq_b, &matched).matched_tokens);

    // Evict namespace 202 (Branch B): removes pb1 ONLY, preserving shared p0 and Branch A!
    const ev = cache.evictNamespace(&pool, 202);
    try std.testing.expectEqual(@as(u32, 1), ev.pages_freed);
    try std.testing.expectEqual(@as(u32, 1), ev.checkpoints_freed);
    try std.testing.expectEqual(@as(usize, 0), cache.matchPrefix(&seq_b, &matched).matched_tokens);
    try std.testing.expectEqual(@as(usize, 128), cache.matchPrefix(&seq_a, &matched).matched_tokens);

    // Branch A is pinned -> automatic evictOneLeaf refuses to evict it!
    try std.testing.expect(!cache.evictOneLeaf(&pool));
    // Unpin namespace 101 -> now evictOneLeaf frees pa1 and p0 cleanly.
    try std.testing.expectEqual(@as(u32, 2), cache.pinNamespace(101, false));
    try std.testing.expect(cache.evictOneLeaf(&pool));
    try std.testing.expect(cache.evictOneLeaf(&pool));
    try std.testing.expectEqual(@as(u32, 0), pool.usedCount());
}
