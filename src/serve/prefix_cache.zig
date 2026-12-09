//! Exact token-ID radix tree and host-RAM checkpoint pool for hybrid
//! Gated DeltaNet + QSA prefix caching (`#11`).
//!
//! Each cached checkpoint at token boundary `L` stores:
//! 1. The fixed-size recurrent state at `pos = L` (~66.7 MiB: 30 active GDN
//!    `ssm_state` ring slots + 30 `ssm_conv` + `ple_conv` + 11 QSA `idx_k`
//!    raw rings + MTP `prev_h`).
//! 2. Copy-on-write delta slices of append-only QSA `kv` and pooled `idx_k`
//!    covering `[kv_start .. L)`, where `kv_start` is the token length of the
//!    nearest ancestor checkpoint (so branched conversations share 100% of
//!    parent KV bytes with zero duplication).
//!
//! Eviction uses LRU over leaf checkpoints bounded by `max_bytes` (default
//! 2 GiB host RAM), prioritizing deeper/older unused leaves while never
//! breaking an active ancestor chain.

const std = @import("std");

const Allocator = std.mem.Allocator;

/// Errors returned by `PrefixCache` operations.
pub const Error = error{
    OutOfMemory,
};

/// Result of looking up the longest cached prefix for a prompt.
pub const Match = struct {
    /// Internal node ID of the deepest checkpoint matching `prompt[0..len]`.
    node_id: usize,
    /// Matched prefix length in tokens (`1 <= len <= max_len`).
    len: usize,
};

/// One QSA layer's append-only KV + pooled indexer delta for `[kv_start .. len)`.
pub const LayerDelta = struct {
    /// Raw QSA KV bytes for token positions `[kv_start .. len)`.
    kv: []u8 = &.{},
    /// Pooled `idx_k` quantized/float bytes for pools `[pool_start .. pool_end)`.
    idx_q: []u8 = &.{},
    /// Pooled `idx_k` f32 scale bytes for pools `[pool_start .. pool_end)` (empty for F32 mode).
    idx_s: []u8 = &.{},
    /// First completed 4-token pool index covered by `idx_q`/`idx_s`.
    pool_start: u32 = 0,
    /// Exclusive end completed 4-token pool index covered by `idx_q`/`idx_s`.
    pool_end: u32 = 0,

    fn deinit(self: *LayerDelta, gpa: Allocator) void {
        if (self.kv.len > 0) gpa.free(self.kv);
        if (self.idx_q.len > 0) gpa.free(self.idx_q);
        if (self.idx_s.len > 0) gpa.free(self.idx_s);
        self.* = .{};
    }

    fn byteCount(self: *const LayerDelta) usize {
        return self.kv.len + self.idx_q.len + self.idx_s.len;
    }
};

/// Saved recurrent + delta KV checkpoint attached to a radix node.
pub const Checkpoint = struct {
    /// Token length `L` at which this checkpoint was captured.
    total_len: usize,
    /// Token length of the nearest ancestor checkpoint (`0` if root-backed).
    kv_start: usize,
    /// Node ID of the nearest ancestor checkpoint (`null` if `kv_start == 0`).
    ancestor_ckpt: ?usize,
    /// Packed fixed-size recurrent state (GDN `ssm_state` active slot, `ssm_conv`,
    /// `ple_conv`, QSA `idx_k` raw rings, MTP `prev_h`).
    recurrent: []u8,
    /// Per-QSA-layer delta KV/indexer slices for `[kv_start .. total_len)`.
    /// Empty if the checkpoint is recurrent-only (e.g. live-lineage fast path).
    layers: []LayerDelta,

    fn deinit(self: *Checkpoint, gpa: Allocator) void {
        if (self.recurrent.len > 0) gpa.free(self.recurrent);
        for (self.layers) |*l| l.deinit(gpa);
        if (self.layers.len > 0) gpa.free(self.layers);
        self.* = undefined;
    }

    /// Total host-RAM bytes owned by this checkpoint.
    pub fn byteCount(self: *const Checkpoint) usize {
        var total: usize = self.recurrent.len;
        for (self.layers) |*l| total += l.byteCount();
        return total;
    }
};

const Node = struct {
    alive: bool = true,
    parent: ?usize = null,
    /// Token-ID slice along the edge from `parent` to this node.
    edge: []u32 = &.{},
    /// Cumulative token count from root to this node.
    total_len: usize = 0,
    children: std.ArrayListUnmanaged(usize) = .empty,
    checkpoint: ?Checkpoint = null,
    last_used: u64 = 0,

    fn deinit(self: *Node, gpa: Allocator) void {
        if (self.edge.len > 0) gpa.free(self.edge);
        self.children.deinit(gpa);
        if (self.checkpoint) |*c| c.deinit(gpa);
        self.alive = false;
        self.edge = &.{};
        self.checkpoint = null;
    }
};

/// Exact token-ID radix tree holding host-RAM hybrid checkpoints.
pub const PrefixCache = struct {
    gpa: Allocator,
    nodes: std.ArrayListUnmanaged(Node) = .empty,
    /// Maximum host-RAM bytes retained across all checkpoints.
    max_bytes: usize,
    /// Current host-RAM bytes held by all live checkpoints.
    used_bytes: usize = 0,
    /// Monotonic LRU clock.
    clock: u64 = 0,

    /// Creates an empty prefix cache with host-RAM budget `max_bytes`.
    pub fn init(gpa: Allocator, max_bytes: usize) Error!PrefixCache {
        var self: PrefixCache = .{
            .gpa = gpa,
            .max_bytes = max_bytes,
        };
        // Node 0 is always the empty root.
        try self.nodes.append(gpa, .{ .alive = true, .total_len = 0 });
        return self;
    }

    /// Frees all nodes and host-RAM checkpoints.
    pub fn deinit(self: *PrefixCache) void {
        for (self.nodes.items) |*n| {
            if (n.alive) n.deinit(self.gpa);
        }
        self.nodes.deinit(self.gpa);
        self.used_bytes = 0;
    }

    /// Finds the deepest cached checkpoint matching a prefix of `prompt`
    /// with `len <= max_len` (returns `null` if no checkpoint matches).
    pub fn longestCheckpoint(self: *PrefixCache, prompt: []const u32, max_len: usize) ?Match {
        const cap = @min(prompt.len, max_len);
        if (cap == 0 or self.nodes.items.len == 0) return null;

        self.clock += 1;
        var cur: usize = 0;
        var pos: usize = 0;
        var best: ?Match = null;

        while (pos < cap) {
            const next_id = self.findChildByFirstToken(cur, prompt[pos]) orelse break;
            const child = &self.nodes.items[next_id];
            const rem = cap - pos;
            if (child.edge.len > rem) break;
            if (!std.mem.eql(u32, child.edge, prompt[pos..][0..child.edge.len])) break;

            pos += child.edge.len;
            cur = next_id;
            child.last_used = self.clock;
            if (child.checkpoint != null) {
                best = .{ .node_id = cur, .len = pos };
            }
        }
        return best;
    }

    /// Returns the checkpoint stored at `node_id`, or `null` if absent.
    pub fn getCheckpoint(self: *const PrefixCache, node_id: usize) ?*const Checkpoint {
        if (node_id >= self.nodes.items.len) return null;
        const n = &self.nodes.items[node_id];
        if (!n.alive) return null;
        return if (n.checkpoint) |*c| c else null;
    }

    /// Collects the ordered chain of checkpoints `[oldest_ancestor .. node_id]`
    /// whose delta `layers` cover `[0 .. node.total_len)` contiguously.
    pub fn collectDeltaChain(self: *const PrefixCache, gpa: Allocator, node_id: usize) Error![]const *const Checkpoint {
        var chain: std.ArrayListUnmanaged(*const Checkpoint) = .empty;
        errdefer chain.deinit(gpa);

        var cur_opt: ?usize = node_id;
        while (cur_opt) |nid| {
            const ckpt = self.getCheckpoint(nid) orelse break;
            try chain.append(gpa, ckpt);
            cur_opt = ckpt.ancestor_ckpt;
        }
        std.mem.reverse(*const Checkpoint, chain.items);
        return chain.toOwnedSlice(gpa);
    }

    /// Finds the nearest ancestor checkpoint for `prompt` (with `len < prompt.len`)
    /// so the caller knows which `[kv_start .. prompt.len)` delta to capture.
    pub fn nearestAncestor(self: *PrefixCache, prompt: []const u32) ?Match {
        if (prompt.len <= 1) return null;
        return self.longestCheckpoint(prompt, prompt.len - 1);
    }

    /// Inserts or replaces a checkpoint at `prompt[0..prompt.len]`.
    /// Takes ownership of `checkpoint` (frees it immediately if larger than `max_bytes`).
    pub fn insertCheckpoint(self: *PrefixCache, prompt: []const u32, checkpoint: Checkpoint) Error!?usize {
        var ckpt = checkpoint;
        const need = ckpt.byteCount();
        if (prompt.len == 0 or need > self.max_bytes) {
            ckpt.deinit(self.gpa);
            return null;
        }

        // Evict LRU leaf checkpoints until we have headroom for `need`.
        while (self.used_bytes + need > self.max_bytes) {
            if (!self.evictOneLeaf(ckpt.ancestor_ckpt)) {
                ckpt.deinit(self.gpa);
                return null;
            }
        }

        const node_id = try self.ensureNode(prompt);
        const node = &self.nodes.items[node_id];
        if (node.checkpoint) |*old| {
            self.used_bytes -= old.byteCount();
            old.deinit(self.gpa);
            node.checkpoint = null;
        }
        self.clock += 1;
        node.last_used = self.clock;
        node.checkpoint = ckpt;
        self.used_bytes += need;
        return node_id;
    }

    /// Number of live checkpoints currently stored in the cache.
    pub fn checkpointCount(self: *const PrefixCache) usize {
        var count: usize = 0;
        for (self.nodes.items) |*n| {
            if (n.alive and n.checkpoint != null) count += 1;
        }
        return count;
    }

    fn findChildByFirstToken(self: *const PrefixCache, parent_id: usize, tok: u32) ?usize {
        for (self.nodes.items[parent_id].children.items) |cid| {
            const c = &self.nodes.items[cid];
            if (c.alive and c.edge.len > 0 and c.edge[0] == tok) return cid;
        }
        return null;
    }

    fn ensureNode(self: *PrefixCache, prompt: []const u32) Error!usize {
        var cur: usize = 0;
        var pos: usize = 0;

        while (pos < prompt.len) {
            const child_opt = self.findChildByFirstToken(cur, prompt[pos]);
            if (child_opt == null) {
                const edge_copy = try self.gpa.dupe(u32, prompt[pos..]);
                errdefer self.gpa.free(edge_copy);
                const new_id = self.nodes.items.len;
                try self.nodes.append(self.gpa, .{
                    .alive = true,
                    .parent = cur,
                    .edge = edge_copy,
                    .total_len = prompt.len,
                    .last_used = self.clock,
                });
                try self.nodes.items[cur].children.append(self.gpa, new_id);
                return new_id;
            }

            const cid = child_opt.?;
            const edge = self.nodes.items[cid].edge;
            const max_common = @min(edge.len, prompt.len - pos);
            var common: usize = 0;
            while (common < max_common and edge[common] == prompt[pos + common]) : (common += 1) {}

            if (common == edge.len) {
                pos += common;
                cur = cid;
                continue;
            }

            // Split `cid`'s edge at `common`: cur -> split_id -> cid (and optionally -> new_leaf).
            const prefix_copy = try self.gpa.dupe(u32, edge[0..common]);
            errdefer self.gpa.free(prefix_copy);
            const suffix_copy = try self.gpa.dupe(u32, edge[common..]);
            errdefer self.gpa.free(suffix_copy);

            const split_id = self.nodes.items.len;
            try self.nodes.append(self.gpa, .{
                .alive = true,
                .parent = cur,
                .edge = prefix_copy,
                .total_len = pos + common,
                .last_used = self.clock,
            });
            try self.nodes.items[split_id].children.append(self.gpa, cid);

            // Replace `cid` in `cur.children` with `split_id`.
            for (self.nodes.items[cur].children.items) |*slot| {
                if (slot.* == cid) {
                    slot.* = split_id;
                    break;
                }
            }

            // Update `cid` to hang under `split_id` with the suffix edge.
            self.gpa.free(self.nodes.items[cid].edge);
            self.nodes.items[cid].edge = suffix_copy;
            self.nodes.items[cid].parent = split_id;

            pos += common;
            cur = split_id;
        }
        return cur;
    }

    fn hasDescendantCheckpoint(self: *const PrefixCache, node_id: usize) bool {
        for (self.nodes.items[node_id].children.items) |cid| {
            const c = &self.nodes.items[cid];
            if (!c.alive) continue;
            if (c.checkpoint != null or self.hasDescendantCheckpoint(cid)) return true;
        }
        return false;
    }

    fn evictOneLeaf(self: *PrefixCache, protected_id: ?usize) bool {
        var victim: ?usize = null;
        var oldest: u64 = std.math.maxInt(u64);
        for (self.nodes.items, 0..) |*n, idx| {
            if (idx == 0 or !n.alive or n.checkpoint == null) continue;
            if (protected_id != null and idx == protected_id.?) continue;
            if (self.hasDescendantCheckpoint(idx)) continue;
            if (n.last_used < oldest) {
                oldest = n.last_used;
                victim = idx;
            }
        }
        const vid = victim orelse return false;
        const vnode = &self.nodes.items[vid];
        if (vnode.checkpoint) |*c| {
            self.used_bytes -= c.byteCount();
            c.deinit(self.gpa);
            vnode.checkpoint = null;
        }
        // Prune empty leaf nodes upward to keep the tree compact.
        self.pruneUpward(vid);
        return true;
    }

    fn pruneUpward(self: *PrefixCache, start_id: usize) void {
        var cur = start_id;
        while (cur != 0) {
            const n = &self.nodes.items[cur];
            if (!n.alive or n.checkpoint != null or n.children.items.len > 0) break;
            const pid = n.parent orelse break;
            const pchildren = &self.nodes.items[pid].children;
            for (pchildren.items, 0..) |cid, idx| {
                if (cid == cur) {
                    _ = pchildren.swapRemove(idx);
                    break;
                }
            }
            n.deinit(self.gpa);
            cur = pid;
        }
    }
};

// ---- Unit tests ------------------------------------------------------------

fn makeDummyCheckpoint(gpa: Allocator, total_len: usize, kv_start: usize, ancestor: ?usize, bytes: usize) !Checkpoint {
    const rec = try gpa.alloc(u8, bytes);
    @memset(rec, @truncate(total_len));
    return .{
        .total_len = total_len,
        .kv_start = kv_start,
        .ancestor_ckpt = ancestor,
        .recurrent = rec,
        .layers = &.{},
    };
}

test "PrefixCache exact radix lookup, branching, and delta chain" {
    const gpa = std.testing.allocator;
    var cache = try PrefixCache.init(gpa, 4096);
    defer cache.deinit();

    const p1 = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const id1 = (try cache.insertCheckpoint(&p1, try makeDummyCheckpoint(gpa, p1.len, 0, null, 100))).?;

    // Exact prefix match leaving at least 1 token for logits (`max_len = prompt.len - 1`).
    const p2 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const m1 = cache.longestCheckpoint(&p2, p2.len - 1).?;
    try std.testing.expectEqual(id1, m1.node_id);
    try std.testing.expectEqual(@as(usize, 6), m1.len);

    // Insert child continuation `p2` anchored at `id1`.
    const id2 = (try cache.insertCheckpoint(&p2, try makeDummyCheckpoint(gpa, p2.len, 6, id1, 100))).?;

    // Branch from `p1` with different suffix -> splits edge cleanly, still finds `id1`!
    const p3 = [_]u32{ 1, 2, 3, 4, 5, 6, 99, 100 };
    const m2 = cache.longestCheckpoint(&p3, p3.len - 1).?;
    try std.testing.expectEqual(id1, m2.node_id);
    try std.testing.expectEqual(@as(usize, 6), m2.len);

    // Branch even earlier (`[1,2,3,88,89]`): splits root->id1 edge at len 3; no checkpoint at 3 -> null!
    const p4 = [_]u32{ 1, 2, 3, 88, 89 };
    try std.testing.expect(cache.longestCheckpoint(&p4, p4.len - 1) == null);
    const id4 = (try cache.insertCheckpoint(&p4, try makeDummyCheckpoint(gpa, p4.len, 0, null, 100))).?;
    try std.testing.expectEqual(@as(usize, 3), cache.checkpointCount());

    // Verify delta chain for `id2` is [id1 (0..6), id2 (6..9)].
    const chain = try cache.collectDeltaChain(gpa, id2);
    defer gpa.free(chain);
    try std.testing.expectEqual(@as(usize, 2), chain.len);
    try std.testing.expectEqual(@as(usize, 0), chain[0].kv_start);
    try std.testing.expectEqual(@as(usize, 6), chain[0].total_len);
    try std.testing.expectEqual(@as(usize, 6), chain[1].kv_start);
    try std.testing.expectEqual(@as(usize, 9), chain[1].total_len);

    // Verify `p4` lookup still hits `id4` after split.
    const p4_ext = [_]u32{ 1, 2, 3, 88, 89, 90 };
    const m4 = cache.longestCheckpoint(&p4_ext, p4_ext.len - 1).?;
    try std.testing.expectEqual(id4, m4.node_id);
}

test "PrefixCache LRU leaf eviction respects budget and ancestor chains" {
    const gpa = std.testing.allocator;
    var cache = try PrefixCache.init(gpa, 250);
    defer cache.deinit();

    const a = [_]u32{ 10, 20, 30 };
    const ida = (try cache.insertCheckpoint(&a, try makeDummyCheckpoint(gpa, 3, 0, null, 100))).?;
    const b = [_]u32{ 10, 20, 30, 40 };
    _ = (try cache.insertCheckpoint(&b, try makeDummyCheckpoint(gpa, 4, 3, ida, 100))).?;
    try std.testing.expectEqual(@as(usize, 200), cache.used_bytes);

    // Inserting `c` (100 bytes) must evict leaf `b` (not ancestor `a`!) to fit within 250 bytes.
    const c = [_]u32{ 10, 20, 30, 50 };
    _ = (try cache.insertCheckpoint(&c, try makeDummyCheckpoint(gpa, 4, 3, ida, 100))).?;
    try std.testing.expect(cache.used_bytes <= 250);
    try std.testing.expect(cache.getCheckpoint(ida) != null);
    try std.testing.expectEqual(@as(usize, 2), cache.checkpointCount());
}
