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
const log = std.log.scoped(.scheduler);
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
/// Backed by a single 64-byte-aligned contiguous slab (`#77`) so `alloc`, `clone`,
/// and `deinit` perform O(1) allocator calls and a single `@memcpy`.
pub const RecurrentSnapshot = struct {
    /// Single 64-byte-aligned contiguous backing slab shared by all `buffers` views.
    backing: []align(64) u8 = &.{},
    buffers: [][]u8 = &.{},
    total_bytes: usize = 0,

    /// Allocates a single 64B-aligned contiguous host slab and slices `buffers` matching `sizes`.
    pub fn alloc(gpa: Allocator, sizes: []const usize) Allocator.Error!RecurrentSnapshot {
        if (sizes.len == 0) return .{};
        var total_bytes: usize = 0;
        var slab_bytes: usize = 0;
        for (sizes) |sz| {
            if (sz > 0) {
                total_bytes += sz;
                slab_bytes += std.mem.alignForward(usize, sz, 64);
            }
        }
        const buffers = try gpa.alloc([]u8, sizes.len);
        errdefer gpa.free(buffers);
        @memset(buffers, &.{});

        const backing: []align(64) u8 = if (slab_bytes > 0)
            try gpa.alignedAlloc(u8, .@"64", slab_bytes)
        else
            &.{};
        errdefer if (backing.len > 0) gpa.free(backing);

        var off: usize = 0;
        for (sizes, 0..) |sz, i| {
            if (sz > 0) {
                buffers[i] = backing[off .. off + sz];
                off += std.mem.alignForward(usize, sz, 64);
            }
        }
        return .{
            .backing = backing,
            .buffers = buffers,
            .total_bytes = total_bytes,
        };
    }

    /// Deep-copies this host-RAM recurrent snapshot with one slab allocation and one `@memcpy`.
    pub fn clone(self: *const RecurrentSnapshot, gpa: Allocator) Allocator.Error!RecurrentSnapshot {
        if (self.buffers.len == 0) return .{};
        const buffers = try gpa.alloc([]u8, self.buffers.len);
        errdefer gpa.free(buffers);
        @memset(buffers, &.{});

        const backing: []align(64) u8 = if (self.backing.len > 0)
            try gpa.alignedAlloc(u8, .@"64", self.backing.len)
        else
            &.{};
        errdefer if (backing.len > 0) gpa.free(backing);
        if (backing.len > 0) @memcpy(backing, self.backing);

        var off: usize = 0;
        for (self.buffers, 0..) |src, i| {
            if (src.len > 0) {
                buffers[i] = backing[off .. off + src.len];
                off += std.mem.alignForward(usize, src.len, 64);
            }
        }
        return .{
            .backing = backing,
            .buffers = buffers,
            .total_bytes = self.total_bytes,
        };
    }

    /// Frees the single backing slab and view table owned by this snapshot.
    pub fn deinit(self: *RecurrentSnapshot, gpa: Allocator) void {
        if (self.backing.len > 0) gpa.free(self.backing);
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

const no_node: u32 = std.math.maxInt(u32);

const flag_alive: u8 = 1 << 0;
const flag_pinned: u8 = 1 << 1;
const flag_has_snapshot: u8 = 1 << 2;

/// Hot radix node metadata (`56 B`, < 1 cache line — ~6x denser than AoS with inline tokens, `#92`).
/// Cold 256-byte token blocks and optional `RecurrentSnapshot`s live in parallel SoA arrays.
const NodeMeta = struct {
    /// Hash of the 64-token block for O(1) child rejection.
    hash: u64 = 0,
    /// Monotonic LRU access counter.
    lru_tick: u64 = 0,
    /// Optional owner namespace hash (`0` = default) for instant purge (`#69`).
    namespace_hash: u64 = 0,
    /// Retained physical page ID in `PagePool` (`no_node` for root / dead).
    phys_page: u32 = no_node,
    /// Depth in pages (`0` for root, `1` for first 64 tokens, ...).
    depth: u32 = 0,
    /// Parent node index (`no_node` for root / dead).
    parent: u32 = no_node,
    /// Intrusive singly-linked child list head (`no_node` when leaf — 0 heap allocs per node).
    first_child: u32 = no_node,
    /// Next sibling in parent's intrusive child list (`no_node` at tail).
    next_sibling: u32 = no_node,
    /// Position in `RadixPageCache.leaves` (`no_node` when internal, root, or dead).
    leaf_pos: u32 = no_node,
    /// Bitmask: `flag_alive`, `flag_pinned`, `flag_has_snapshot`.
    flags: u8 = 0,

    inline fn isAlive(self: NodeMeta) bool {
        return (self.flags & flag_alive) != 0;
    }

    inline fn isPinned(self: NodeMeta) bool {
        return (self.flags & flag_pinned) != 0;
    }

    inline fn hasSnapshot(self: NodeMeta) bool {
        return (self.flags & flag_has_snapshot) != 0;
    }

    inline fn setPinned(self: *NodeMeta, p: bool) void {
        if (p) self.flags |= flag_pinned else self.flags &= ~flag_pinned;
    }
};

inline fn edgeKey(parent_idx: u32, block_hash: u64) u64 {
    return block_hash ^ (@as(u64, parent_idx) *% 0x9e3779b97f4a7c15);
}

fn hashBlock(tokens: *const [page_size]u32) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (std.mem.asBytes(tokens)) |byte| {
        h ^= byte;
        h *%= 0x100000001b3;
    }
    return h;
}

/// Page-granular Copy-on-Write radix tree indexing immutable 64-token KV pages
/// and host-RAM recurrent checkpoints (`#26`, SoA + intrusive children + leaf index `#92`).
pub const RadixPageCache = struct {
    gpa: Allocator,
    /// Hot per-node metadata (SoA).
    meta: std.ArrayList(NodeMeta) = .empty,
    /// Cold 64-token blocks parallel to `meta` (touched only on hash hit).
    tokens: std.ArrayList([page_size]u32) = .empty,
    /// Cold optional recurrent checkpoints parallel to `meta`.
    snapshots: std.ArrayList(?RecurrentSnapshot) = .empty,
    /// Compact dense list of all currently alive leaf node indices (`idx != 0, first_child == no_node`).
    leaves: std.ArrayList(u32) = .empty,
    /// O(1) `(parent_idx, block_hash) -> child_idx` index for high fan-out prefix matching.
    child_index: std.AutoHashMapUnmanaged(u64, u32) = .{},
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
        errdefer {
            self.meta.deinit(gpa);
            self.tokens.deinit(gpa);
            self.snapshots.deinit(gpa);
        }
        try self.meta.append(gpa, .{ .flags = flag_alive });
        try self.tokens.append(gpa, @splat(0));
        try self.snapshots.append(gpa, null);
        return self;
    }

    /// Releases all retained physical pages back to `pool` and frees host memory.
    pub fn deinit(self: *RadixPageCache, pool: *PagePool) void {
        for (self.meta.items, self.snapshots.items) |m, *snap_slot| {
            if (m.isAlive()) {
                if (m.phys_page != no_node) pool.release(m.phys_page);
                if (snap_slot.*) |*snap| snap.deinit(self.gpa);
            }
        }
        self.meta.deinit(self.gpa);
        self.tokens.deinit(self.gpa);
        self.snapshots.deinit(self.gpa);
        self.leaves.deinit(self.gpa);
        self.child_index.deinit(self.gpa);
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
            const next_idx = self.findChild(cur_idx, h, block) orelse break;
            const child = &self.meta.items[next_idx];
            child.lru_tick = now;
            out_pages[page_i] = child.phys_page;
            cur_idx = next_idx;
            if (child.hasSnapshot()) {
                best_pages = page_i + 1;
                best_snap = &self.snapshots.items[next_idx].?;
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
            if (self.findChild(cur_idx, h, block)) |existing| {
                self.meta.items[existing].lru_tick = now;
                if (pinned) self.meta.items[existing].setPinned(true);
                cur_idx = existing;
            } else {
                // Reserve all capacities BEFORE retaining the physical page so OOM cannot leak (#61).
                try self.leaves.ensureUnusedCapacity(self.gpa, 1);
                try self.child_index.ensureUnusedCapacity(self.gpa, 1);
                const new_idx = try self.allocNode();
                pool.retain(phys_pages[page_i]);
                self.cached_pages += 1;

                // If `cur_idx` (non-root) was a leaf, it now gains a child and leaves `leaves`.
                if (cur_idx != 0 and self.meta.items[cur_idx].first_child == no_node) {
                    self.removeLeafIndex(cur_idx);
                }

                const prev_first = self.meta.items[cur_idx].first_child;
                self.meta.items[new_idx] = .{
                    .hash = h,
                    .lru_tick = now,
                    .namespace_hash = namespace_hash,
                    .phys_page = phys_pages[page_i],
                    .depth = @intCast(page_i + 1),
                    .parent = cur_idx,
                    .first_child = no_node,
                    .next_sibling = prev_first,
                    .leaf_pos = no_node,
                    .flags = flag_alive | (if (pinned) flag_pinned else 0),
                };
                self.tokens.items[new_idx] = block.*;
                self.snapshots.items[new_idx] = null;
                self.meta.items[cur_idx].first_child = new_idx;
                self.addLeafIndexAssumeCapacity(new_idx);

                const ek = edgeKey(cur_idx, h);
                if (!self.child_index.contains(ek)) {
                    self.child_index.putAssumeCapacityNoClobber(ek, new_idx);
                }
                cur_idx = new_idx;
            }
        }

        if (snapshot) |snap| {
            var owned = snap;
            if (self.max_checkpoint_bytes == 0 or owned.total_bytes > self.max_checkpoint_bytes) {
                owned.deinit(self.gpa);
                return;
            }
            const leaf_meta = &self.meta.items[cur_idx];
            if (self.snapshots.items[cur_idx]) |*old| {
                self.checkpoint_bytes -= old.total_bytes;
                old.deinit(self.gpa);
                self.snapshots.items[cur_idx] = null;
                leaf_meta.flags &= ~flag_has_snapshot;
            }
            // Evict lowest-value unpinned checkpoints if over host-RAM budget.
            while (self.checkpoint_bytes + owned.total_bytes > self.max_checkpoint_bytes) {
                if (!self.evictOldestCheckpoint(cur_idx)) break;
            }
            if (self.checkpoint_bytes + owned.total_bytes <= self.max_checkpoint_bytes) {
                self.checkpoint_bytes += owned.total_bytes;
                self.snapshots.items[cur_idx] = owned;
                leaf_meta.flags |= flag_has_snapshot;
            } else {
                owned.deinit(self.gpa);
            }
        }
    }

    /// Cost-aware LRU eviction (`#69`): scans only the compact `leaves` index (`O(L)`, `#92`)
    /// to evict the unpinned leaf whose physical page is solely referenced by this cache
    /// (`pool.refCount(page) == 1`) with the lowest `lru_tick * max(1, depth)` score.
    pub fn evictOneLeaf(self: *RadixPageCache, pool: *PagePool) bool {
        var best_idx: ?u32 = null;
        var best_score: u128 = std.math.maxInt(u128);
        for (self.leaves.items) |idx| {
            const m = &self.meta.items[idx];
            if (m.isPinned()) continue;
            if (pool.refCount(m.phys_page) != 1) continue;
            const score: u128 = @as(u128, m.lru_tick) * @max(@as(u128, 1), @as(u128, m.depth));
            if (score < best_score) {
                best_score = score;
                best_idx = idx;
            }
        }
        const victim_idx = best_idx orelse return false;
        self.removeLeaf(pool, victim_idx);
        return true;
    }

    /// Immediately reclaims all leaf nodes exclusively owned by `namespace_hash`
    /// whose physical pages are not actively held by an in-flight request (`refCount == 1`),
    /// propagating bottom-up to parents in `O(L + K)` (`#92`, replacing the old `O(N^2)` scan).
    pub fn evictNamespace(self: *RadixPageCache, pool: *PagePool, namespace_hash: u64) NamespaceEvictStats {
        if (namespace_hash == 0) return .{};
        var out: NamespaceEvictStats = .{};
        var i: usize = 0;
        while (i < self.leaves.items.len) {
            const idx = self.leaves.items[i];
            const m = &self.meta.items[idx];
            if (m.namespace_hash != namespace_hash or pool.refCount(m.phys_page) != 1) {
                i += 1;
                continue;
            }
            if (self.snapshots.items[idx]) |snap| {
                out.checkpoints_freed += 1;
                out.checkpoint_bytes_freed += snap.total_bytes;
            }
            // `removeLeaf` swap-removes `leaves[i]` and appends `parent` if `parent` became a leaf,
            // so keeping `i` unchanged visits the swapped element and cascades bottom-up in O(L + K).
            self.removeLeaf(pool, idx);
            out.pages_freed += 1;
        }
        return out;
    }

    /// Sets `pinned` on all alive nodes belonging to `namespace_hash`.
    pub fn pinNamespace(self: *RadixPageCache, namespace_hash: u64, pinned: bool) u32 {
        if (namespace_hash == 0) return 0;
        var updated: u32 = 0;
        for (self.meta.items[1..]) |*m| {
            if (m.isAlive() and m.namespace_hash == namespace_hash) {
                m.setPinned(pinned);
                updated += 1;
            }
        }
        return updated;
    }

    /// Returns a read-only telemetry snapshot of L2 RAM radix usage (`#69`).
    pub fn stats(self: *const RadixPageCache) RadixStats {
        var pinned_pages: u32 = 0;
        var checkpoints: u32 = 0;
        for (self.meta.items[1..]) |m| {
            if (!m.isAlive()) continue;
            if (m.isPinned()) pinned_pages += 1;
            if (m.hasSnapshot()) checkpoints += 1;
        }
        return .{
            .cached_pages = self.cached_pages,
            .pinned_pages = pinned_pages,
            .checkpoints = checkpoints,
            .checkpoint_bytes = self.checkpoint_bytes,
            .max_checkpoint_bytes = self.max_checkpoint_bytes,
        };
    }

    fn findChild(self: *const RadixPageCache, parent_idx: u32, block_hash: u64, block: *const [page_size]u32) ?u32 {
        // Fast O(1) hash lookup first (eliminates O(fan-out) scans on root / forked branches).
        if (self.child_index.get(edgeKey(parent_idx, block_hash))) |c_idx| {
            const cm = &self.meta.items[c_idx];
            if (cm.hash == block_hash and std.mem.eql(u32, &self.tokens.items[c_idx], block)) {
                return c_idx;
            }
        }
        // Fallback sibling scan only on rare 64-bit hash collision.
        var cur = self.meta.items[parent_idx].first_child;
        while (cur != no_node) : (cur = self.meta.items[cur].next_sibling) {
            const cm = &self.meta.items[cur];
            if (cm.hash == block_hash and std.mem.eql(u32, &self.tokens.items[cur], block)) {
                return cur;
            }
        }
        return null;
    }

    inline fn addLeafIndexAssumeCapacity(self: *RadixPageCache, idx: u32) void {
        std.debug.assert(idx != 0 and self.meta.items[idx].leaf_pos == no_node);
        self.meta.items[idx].leaf_pos = @intCast(self.leaves.items.len);
        self.leaves.appendAssumeCapacity(idx);
    }

    inline fn removeLeafIndex(self: *RadixPageCache, idx: u32) void {
        const pos = self.meta.items[idx].leaf_pos;
        std.debug.assert(pos != no_node and self.leaves.items[pos] == idx);
        const last_idx = self.leaves.pop().?;
        if (pos < self.leaves.items.len) {
            self.leaves.items[pos] = last_idx;
            self.meta.items[last_idx].leaf_pos = pos;
        }
        self.meta.items[idx].leaf_pos = no_node;
    }

    fn evictOldestCheckpoint(self: *RadixPageCache, protect_idx: u32) bool {
        var best_idx: ?u32 = null;
        var best_score: u128 = std.math.maxInt(u128);
        for (self.meta.items[1..], 1..) |m, i| {
            if (!m.isAlive() or m.isPinned() or !m.hasSnapshot()) continue;
            if (@as(u32, @intCast(i)) == protect_idx) continue;
            const score: u128 = @as(u128, m.lru_tick) * @max(@as(u128, 1), @as(u128, m.depth));
            if (score < best_score) {
                best_score = score;
                best_idx = @intCast(i);
            }
        }
        const victim_idx = best_idx orelse return false;
        if (self.snapshots.items[victim_idx]) |*snap| {
            self.checkpoint_bytes -= snap.total_bytes;
            snap.deinit(self.gpa);
            self.snapshots.items[victim_idx] = null;
        }
        self.meta.items[victim_idx].flags &= ~flag_has_snapshot;
        return true;
    }

    fn removeLeaf(self: *RadixPageCache, pool: *PagePool, idx: u32) void {
        const m = &self.meta.items[idx];
        std.debug.assert(idx != 0 and m.isAlive() and m.first_child == no_node);
        const p_idx = m.parent;
        const h = m.hash;
        const phys = m.phys_page;

        // 1. Remove from `leaves` (frees 1 slot, so adding `parent` below never reallocates).
        self.removeLeafIndex(idx);

        // 2. Unlink from parent's intrusive singly-linked child list and update `child_index`.
        if (p_idx != no_node) {
            var prev: u32 = no_node;
            var cur = self.meta.items[p_idx].first_child;
            while (cur != no_node) {
                const nxt = self.meta.items[cur].next_sibling;
                if (cur == idx) {
                    if (prev == no_node) {
                        self.meta.items[p_idx].first_child = nxt;
                    } else {
                        self.meta.items[prev].next_sibling = nxt;
                    }
                    break;
                }
                prev = cur;
                cur = nxt;
            }
            const ek = edgeKey(p_idx, h);
            if (self.child_index.get(ek)) |indexed| {
                if (indexed == idx) {
                    _ = self.child_index.remove(ek);
                    // Re-index any rare colliding sibling sharing `(p_idx, h)`.
                    var sib = self.meta.items[p_idx].first_child;
                    while (sib != no_node) : (sib = self.meta.items[sib].next_sibling) {
                        if (self.meta.items[sib].hash == h) {
                            self.child_index.putAssumeCapacity(ek, sib);
                            break;
                        }
                    }
                }
            }
            // If parent (non-root) now has zero children, it becomes a leaf immediately.
            if (p_idx != 0 and self.meta.items[p_idx].first_child == no_node) {
                self.addLeafIndexAssumeCapacity(p_idx);
            }
        }

        // 3. Release snapshot & physical KV page, recycle node index.
        if (self.snapshots.items[idx]) |*snap| {
            self.checkpoint_bytes -= snap.total_bytes;
            snap.deinit(self.gpa);
            self.snapshots.items[idx] = null;
        }
        pool.release(phys);
        self.cached_pages -= 1;
        self.meta.items[idx] = .{};
        self.free_nodes.append(self.gpa, idx) catch |err| log.warn("radix free_nodes append failed: {t}", .{err});
    }

    fn allocNode(self: *RadixPageCache) Allocator.Error!u32 {
        if (self.free_nodes.items.len > 0) {
            return self.free_nodes.pop().?;
        }
        try self.meta.ensureUnusedCapacity(self.gpa, 1);
        try self.tokens.ensureUnusedCapacity(self.gpa, 1);
        try self.snapshots.ensureUnusedCapacity(self.gpa, 1);
        const idx: u32 = @intCast(self.meta.items.len);
        self.meta.appendAssumeCapacity(.{});
        self.tokens.appendAssumeCapacity(undefined);
        self.snapshots.appendAssumeCapacity(null);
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

test "RecurrentSnapshot single 64B-aligned slab alloc and clone (#77)" {
    const gpa = std.testing.allocator;
    const sizes = [_]usize{ 17, 0, 128, 33 };
    var snap = try RecurrentSnapshot.alloc(gpa, &sizes);
    defer snap.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 17 + 128 + 33), snap.total_bytes);
    try std.testing.expectEqual(@as(usize, 4), snap.buffers.len);
    try std.testing.expectEqual(@as(usize, 0), snap.buffers[1].len);
    for (snap.buffers) |buf| {
        if (buf.len > 0) {
            try std.testing.expectEqual(@as(usize, 0), @intFromPtr(buf.ptr) % 64);
        }
    }
    @memset(snap.buffers[0], 0xAA);
    @memset(snap.buffers[2], 0xBB);
    @memset(snap.buffers[3], 0xCC);

    var copy = try snap.clone(gpa);
    defer copy.deinit(gpa);
    try std.testing.expectEqual(snap.total_bytes, copy.total_bytes);
    try std.testing.expectEqualSlices(u8, snap.buffers[0], copy.buffers[0]);
    try std.testing.expectEqualSlices(u8, snap.buffers[2], copy.buffers[2]);
    try std.testing.expectEqualSlices(u8, snap.buffers[3], copy.buffers[3]);
    // Mutating clone must not alias original slab.
    copy.buffers[0][0] = 0x11;
    try std.testing.expectEqual(@as(u8, 0xAA), snap.buffers[0][0]);
}
