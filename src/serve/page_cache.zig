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

/// Host-RAM recurrent state snapshot for one active Qwen4 sequence slot
/// (`ple_conv` + `30` × `ssm_conv` + `30` × `ssm_state` + `10` × `idx_raw` +
/// optional `10` × `kv_sink` = `~62.5 MiB`, zero KV bytes copied).
pub const RecurrentSnapshot = struct {
    ple_conv: []u8,
    ssm_conv: [30][]u8,
    ssm_state: [30][]u8,
    idx_raw: [10][]u8,
    kv_sink: [10][]u8,
    total_bytes: usize,

    /// Allocates host buffers sized to `sizes`.
    pub fn alloc(gpa: Allocator, sizes: Sizes) Allocator.Error!RecurrentSnapshot {
        var self: RecurrentSnapshot = .{
            .ple_conv = &.{},
            .ssm_conv = @splat(&.{}),
            .ssm_state = @splat(&.{}),
            .idx_raw = @splat(&.{}),
            .kv_sink = @splat(&.{}),
            .total_bytes = 0,
        };
        errdefer self.deinit(gpa);

        self.ple_conv = try gpa.alloc(u8, sizes.ple_conv_bytes);
        self.total_bytes += sizes.ple_conv_bytes;
        for (0..30) |i| {
            self.ssm_conv[i] = try gpa.alloc(u8, sizes.ssm_conv_bytes);
            self.ssm_state[i] = try gpa.alloc(u8, sizes.ssm_state_bytes);
            self.total_bytes += sizes.ssm_conv_bytes + sizes.ssm_state_bytes;
        }
        for (0..10) |i| {
            self.idx_raw[i] = try gpa.alloc(u8, sizes.idx_raw_bytes);
            self.total_bytes += sizes.idx_raw_bytes;
            if (sizes.kv_sink_bytes > 0) {
                self.kv_sink[i] = try gpa.alloc(u8, sizes.kv_sink_bytes);
                self.total_bytes += sizes.kv_sink_bytes;
            }
        }
        return self;
    }

    /// Deep-copies this host-RAM recurrent snapshot into a newly allocated one.
    pub fn clone(self: *const RecurrentSnapshot, gpa: Allocator) Allocator.Error!RecurrentSnapshot {
        const copy = try RecurrentSnapshot.alloc(gpa, .{
            .ple_conv_bytes = self.ple_conv.len,
            .ssm_conv_bytes = self.ssm_conv[0].len,
            .ssm_state_bytes = self.ssm_state[0].len,
            .idx_raw_bytes = self.idx_raw[0].len,
            .kv_sink_bytes = self.kv_sink[0].len,
        });
        @memcpy(copy.ple_conv, self.ple_conv);
        for (0..30) |i| {
            @memcpy(copy.ssm_conv[i], self.ssm_conv[i]);
            @memcpy(copy.ssm_state[i], self.ssm_state[i]);
        }
        for (0..10) |i| {
            @memcpy(copy.idx_raw[i], self.idx_raw[i]);
            if (self.kv_sink[i].len > 0) @memcpy(copy.kv_sink[i], self.kv_sink[i]);
        }
        return copy;
    }

    /// Frees all host buffers owned by this snapshot.
    pub fn deinit(self: *RecurrentSnapshot, gpa: Allocator) void {
        if (self.ple_conv.len > 0) gpa.free(self.ple_conv);
        for (0..30) |i| {
            if (self.ssm_conv[i].len > 0) gpa.free(self.ssm_conv[i]);
            if (self.ssm_state[i].len > 0) gpa.free(self.ssm_state[i]);
        }
        for (0..10) |i| {
            if (self.idx_raw[i].len > 0) gpa.free(self.idx_raw[i]);
            if (self.kv_sink[i].len > 0) gpa.free(self.kv_sink[i]);
        }
        self.* = .{
            .ple_conv = &.{},
            .ssm_conv = @splat(&.{}),
            .ssm_state = @splat(&.{}),
            .idx_raw = @splat(&.{}),
            .kv_sink = @splat(&.{}),
            .total_bytes = 0,
        };
    }

    /// Per-layer byte sizes of one slot's recurrent buffers.
    pub const Sizes = struct {
        ple_conv_bytes: usize,
        ssm_conv_bytes: usize,
        ssm_state_bytes: usize,
        idx_raw_bytes: usize,
        kv_sink_bytes: usize,
    };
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
    children: std.ArrayListUnmanaged(u32) = .empty,
    /// Optional host-RAM recurrent snapshot at the end of this page.
    snapshot: ?RecurrentSnapshot = null,
    /// Monotonic LRU access counter.
    lru_tick: u64 = 0,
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
    nodes: std.ArrayListUnmanaged(Node) = .empty,
    free_nodes: std.ArrayListUnmanaged(u32) = .empty,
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
                cur_idx = existing;
            } else {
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
                    .alive = true,
                };
                try self.nodes.items[cur_idx].children.append(self.gpa, new_idx);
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
            // Evict oldest unreferenced checkpoints if over host-RAM budget.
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

    /// Evicts the least-recently-used leaf node whose physical page is only
    /// referenced by this cache (`pool.refCount(page) == 1`), returning `true`
    /// if a physical page was freed back to `pool`.
    pub fn evictOneLeaf(self: *RadixPageCache, pool: *PagePool) bool {
        var best_idx: ?u32 = null;
        var best_tick: u64 = std.math.maxInt(u64);
        for (self.nodes.items[1..], 1..) |*node, i| {
            if (!node.alive or node.children.items.len != 0) continue;
            if (pool.refCount(node.phys_page) != 1) continue;
            if (node.lru_tick < best_tick) {
                best_tick = node.lru_tick;
                best_idx = @intCast(i);
            }
        }
        const victim_idx = best_idx orelse return false;
        self.removeLeaf(pool, victim_idx);
        return true;
    }

    fn evictOldestCheckpoint(self: *RadixPageCache, protect_idx: u32) bool {
        var best_idx: ?u32 = null;
        var best_tick: u64 = std.math.maxInt(u64);
        for (self.nodes.items[1..], 1..) |*node, i| {
            if (!node.alive or node.snapshot == null) continue;
            if (@as(u32, @intCast(i)) == protect_idx) continue;
            if (node.lru_tick < best_tick) {
                best_tick = node.lru_tick;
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
        self.free_nodes.append(self.gpa, idx) catch {};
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

    const snap_sizes: RecurrentSnapshot.Sizes = .{
        .ple_conv_bytes = 16,
        .ssm_conv_bytes = 16,
        .ssm_state_bytes = 16,
        .idx_raw_bytes = 16,
        .kv_sink_bytes = 16,
    };
    var cache = try RadixPageCache.init(gpa, 1 << 20);
    defer cache.deinit(&pool);

    // Sequence A: 2 full pages (128 tokens) + 1 trailing token.
    var seq_a: [129]u32 = undefined;
    for (0..seq_a.len) |i| seq_a[i] = @intCast(1000 + i);
    const pa0 = pool.alloc().?;
    const pa1 = pool.alloc().?;
    const snap_a = try RecurrentSnapshot.alloc(gpa, snap_sizes);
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
