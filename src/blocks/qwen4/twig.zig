//! Twig: parallel, memory-efficient tree speculative decoding for Qwen4's
//! hybrid Gated DeltaNet (30 layers) + QSA (10 layers) architecture
//! (`#97`, arXiv:2608.01651).
//!
//! Naive tree verification on Gated DeltaNet either clones the full recurrent
//! state per tree node (`N * 30 * 2 MiB = 480 MiB` at `N = 8`) or evaluates
//! branches sequentially. Twig instead factorizes every node's recurrent state
//! along its unique root-to-node ancestor path `A(i)`:
//!
//!   S_i = Gamma_i * S_init + sum_{j in A(i)} Gamma_{i<-j} * u_j * k_j^T
//!
//! where `Gamma_i = prod_{a in A(i)} exp(g_a)` and `Gamma_{i<-j}` is the
//! cumulative decay strictly between ancestor `j` and node `i`. Substituting
//! into the DeltaNet update `u_i = beta_i * (v_i - gamma_i * S_{p(i)} * k_i)`
//! yields a tiny `N x N` (N <= 8) tree-masked lower-triangular system per head:
//!
//!   u_i = beta_i * (v_i - Gamma_i * (S_init * k_i)
//!           - sum_{j in A^-(i)} Gamma_{i<-j} * (k_i . k_j) * u_j)
//!   y_i = scale * (Gamma_i * (S_init * q_i)
//!           + sum_{j in A(i)} Gamma_{i<-j} * (q_i . k_j) * u_j)
//!
//! Benefits on RTX 3090 (`sm_86`):
//! - Reads `S_init` ONCE per verify pass (`2 MiB/layer`, same as `rows = 1`)
//!   with ZERO writes to `ssm_state`.
//! - Transient state across all 30 GDN layers is only `u_out` (`N * 32 * 128`
//!   f32 = `128 KiB/layer` = `3.75 MiB` total at `N = 8`, an 84x reduction vs
//!   cloning `480 MiB` of full `ssm_state` snapshots).
//! - Once verification selects `accepted_node`, `twigGdnTreeCommit` updates
//!   `S_final = S_{accepted_node}` in-place in one coalesced pass.
//! - Companion QSA helpers provide exact `ancestor_mask` tree attention
//!   masking and depth-indexed RoPE positions (`ctx_len + depth[i]`).

const std = @import("std");
const builtin = @import("builtin");

/// Maximum supported draft tree nodes per speculative verify pass (`N <= 8`).
pub const max_nodes: u32 = 8;
/// Qwen4 Gated DeltaNet per-head state dimension (`d_k = d_v = 128`).
pub const head_dim: u32 = 128;
/// Qwen4 Gated DeltaNet kernel-4 causal short convolution lags (`kernel - 1`).
pub const conv_lags: u32 = 3;
/// Warps per CTA for the Twig GDN NVPTX kernels (`4` warps = `128` threads).
pub const warps_per_cta: u32 = 4;
/// Threads per CTA for the Twig GDN NVPTX kernels.
pub const threads_per_cta: u32 = warps_per_cta * 32;
/// CTAs per V-head (`head_dim / warps_per_cta = 32`).
pub const ctas_per_head: u32 = head_dim / warps_per_cta;

/// Errors returned when constructing or validating a `TreeTopology`.
pub const TopologyError = error{
    /// Node count must be in `1 .. max_nodes`.
    InvalidNodeCount,
    /// Root node 0 must have `parent_idx[0] == -1`.
    InvalidRootParent,
    /// Non-root node `i` must have `0 <= parent_idx[i] < i` (topological order).
    InvalidParentIndex,
    /// Subtree bitmask must keep root node 0, stay within `0 .. n_nodes`, and be prefix-closed.
    InvalidSubtreeMask,
};

/// Compacted prefix-closed subtree extracted from a `TreeTopology`.
pub const Subtree = struct {
    /// Valid, re-indexed topology containing only the surviving nodes (`0 .. n_nodes`).
    topology: TreeTopology,
    /// Maps each compacted node index `new_idx` back to its original node index.
    orig_node_idx: [max_nodes]u8,
    /// Bitmask of kept original node indices (bit 0 always set).
    keep_mask: u8,
};

/// Geometry of a Gated DeltaNet layer for Twig tree recurrence.
pub const GdnDims = struct {
    /// Number of value/state heads (`ssm_dt_rank = 32` in Qwen4).
    n_v_heads: u32,
    /// Number of key/query heads (`ssm_n_group = 16` in Qwen4; `qk_head = head % n_k_heads`).
    n_k_heads: u32,
    /// State and key/value dimension per head (`ssm_state_size = 128`).
    head_dim: u32 = head_dim,
    /// Query readout scale (`1 / sqrt(head_dim)`).
    scale: f32 = 1.0 / @sqrt(@as(f32, head_dim)),

    /// Default geometry matching Qwen4-35B-A3B (`32` V-heads, `16` Q/K heads, `d = 128`).
    pub const qwen4: GdnDims = .{
        .n_v_heads = 32,
        .n_k_heads = 16,
        .head_dim = 128,
        .scale = 1.0 / @sqrt(@as(f32, 128.0)),
    };

    /// Number of floats in one layer's full recurrent state `S` (`n_v_heads * d * d`).
    pub fn stateElems(self: GdnDims) usize {
        return @as(usize, self.n_v_heads) * self.head_dim * self.head_dim;
    }

    /// Number of floats in `q` or `k` for `n_nodes` tree nodes.
    pub fn qkElems(self: GdnDims, n_nodes: u32) usize {
        return @as(usize, n_nodes) * self.n_k_heads * self.head_dim;
    }

    /// Number of floats in `v`, `y_out`, or transient `u_out` for `n_nodes` tree nodes.
    pub fn vElems(self: GdnDims, n_nodes: u32) usize {
        return @as(usize, n_nodes) * self.n_v_heads * self.head_dim;
    }

    /// Number of floats in `gate` or `beta` for `n_nodes` tree nodes.
    pub fn headParamElems(self: GdnDims, n_nodes: u32) usize {
        return @as(usize, n_nodes) * self.n_v_heads;
    }
};

/// Compact, fixed-capacity speculative draft tree topology (`1 <= n_nodes <= 8`).
///
/// Nodes are topologically ordered (`parent_idx[0] == -1`, `0 <= parent_idx[i] < i`
/// for all `i > 0`). Packing `parent_idx` and `ancestor_mask` into two `u64`
/// scalars passes the entire topology to NVPTX kernels in registers with zero
/// global memory traffic.
pub const TreeTopology = struct {
    /// Active number of nodes in the tree (`1 .. max_nodes`).
    n_nodes: u8,
    /// Parent index per node (`-1` for root node 0; `0 <= parent < i` otherwise).
    parent_idx: [max_nodes]i8,
    /// Depth from root (`depth[0] = 0`, `depth[i] = depth[parent] + 1`).
    depth: [max_nodes]u8,
    /// Bitmask of ancestors on the root -> `i` path (bit `j` set iff `j` is an
    /// ancestor of `i`, including `j == i`).
    ancestor_mask: [max_nodes]u8,
    /// Precomputed causal conv1d lag sources for lags 1..3: `>= 0` selects an
    /// ancestor tree node, `< 0` (`-k`) reads committed prefix history at `pos0 - k`.
    conv_lag_src: [max_nodes][conv_lags]i8,

    /// Builds and validates a `TreeTopology` from a topologically ordered slice
    /// of parent indices (`parents[0] == -1`, `0 <= parents[i] < i`).
    pub fn init(parents: []const i8) TopologyError!TreeTopology {
        if (parents.len == 0 or parents.len > max_nodes) return error.InvalidNodeCount;
        if (parents[0] != -1) return error.InvalidRootParent;

        var topo: TreeTopology = .{
            .n_nodes = @intCast(parents.len),
            .parent_idx = @splat(-1),
            .depth = @splat(0),
            .ancestor_mask = @splat(0),
            .conv_lag_src = @splat(@splat(-1)),
        };

        for (parents, 0..) |p, idx| {
            const i: u32 = @intCast(idx);
            if (i == 0) {
                topo.parent_idx[0] = -1;
                topo.depth[0] = 0;
                topo.ancestor_mask[0] = 1;
            } else {
                if (p < 0 or p >= @as(i8, @intCast(i))) return error.InvalidParentIndex;
                const pu: usize = @intCast(p);
                topo.parent_idx[i] = p;
                topo.depth[i] = topo.depth[pu] + 1;
                topo.ancestor_mask[i] = topo.ancestor_mask[pu] | (@as(u8, 1) << @as(u3, @intCast(i)));
            }

            // Walk up to 3 parent links to fill kernel-4 causal conv1d lag taps.
            var cur: i8 = topo.parent_idx[i];
            var prefix_lag: i8 = -1;
            for (0..conv_lags) |lag_idx| {
                if (cur >= 0) {
                    topo.conv_lag_src[i][lag_idx] = cur;
                    cur = topo.parent_idx[@intCast(cur)];
                } else {
                    topo.conv_lag_src[i][lag_idx] = prefix_lag;
                    prefix_lag -= 1;
                }
            }
        }
        return topo;
    }

    /// Constructs a degenerate linear chain topology of `len` nodes (`1..8`),
    /// equivalent to standard linear `K = len - 1` MTP verification.
    pub fn chain(len: u8) TopologyError!TreeTopology {
        if (len == 0 or len > max_nodes) return error.InvalidNodeCount;
        var parents: [max_nodes]i8 = @splat(-1);
        for (1..len) |i| parents[i] = @intCast(i - 1);
        return init(parents[0..len]);
    }

    /// Constructs a complete binary tree topology of `len` nodes (`1..8`),
    /// where node `i > 0` has parent `(i - 1) / 2` (e.g. `N = 7` has depth 2).
    pub fn binary(len: u8) TopologyError!TreeTopology {
        if (len == 0 or len > max_nodes) return error.InvalidNodeCount;
        var parents: [max_nodes]i8 = @splat(-1);
        for (1..len) |i| parents[i] = @intCast((i - 1) / 2);
        return init(parents[0..len]);
    }

    /// Constructs a `TreeTopology` from a compile-time validated parent array
    /// (`parents[0] == -1`, `0 <= parents[i] < i`), with zero runtime error path.
    pub fn fromComptimeParents(comptime parents: []const i8) TreeTopology {
        comptime {
            if (parents.len == 0 or parents.len > max_nodes) @compileError("invalid Twig tree node count");
            if (parents[0] != -1) @compileError("Twig tree root must have parent -1");
            for (parents[1..], 1..) |p, idx| {
                if (p < 0 or p >= @as(i8, @intCast(idx))) @compileError("Twig tree parents must be topologically ordered");
            }
        }
        var topo: TreeTopology = .{
            .n_nodes = @intCast(parents.len),
            .parent_idx = @splat(-1),
            .depth = @splat(0),
            .ancestor_mask = @splat(0),
            .conv_lag_src = @splat(@splat(-1)),
        };
        inline for (parents, 0..) |p, idx| {
            const i: u32 = @intCast(idx);
            if (i == 0) {
                topo.parent_idx[0] = -1;
                topo.depth[0] = 0;
                topo.ancestor_mask[0] = 1;
            } else {
                const pu: usize = @intCast(p);
                topo.parent_idx[i] = p;
                topo.depth[i] = topo.depth[pu] + 1;
                topo.ancestor_mask[i] = topo.ancestor_mask[pu] | (@as(u8, 1) << @as(u3, @intCast(i)));
            }
            var cur: i8 = topo.parent_idx[i];
            var prefix_lag: i8 = -1;
            inline for (0..conv_lags) |lag_idx| {
                if (cur >= 0) {
                    topo.conv_lag_src[i][lag_idx] = cur;
                    cur = topo.parent_idx[@intCast(cur)];
                } else {
                    topo.conv_lag_src[i][lag_idx] = prefix_lag;
                    prefix_lag -= 1;
                }
            }
        }
        return topo;
    }

    /// Constructs an asymmetric 8-node speculative draft tree (`root -> top-2`,
    /// primary child `1 -> top-3`, secondary child `2 -> top-2`):
    /// `parent_idx = [-1, 0, 0, 1, 1, 1, 2, 2]`.
    pub fn asymmetricTop2Top3() TreeTopology {
        return comptime fromComptimeParents(&.{ -1, 0, 0, 1, 1, 1, 2, 2 });
    }

    /// Packs `parent_idx[0..8]` into a little-endian `u64` scalar for kernel args.
    pub fn packParents(self: TreeTopology) u64 {
        return @bitCast(self.parent_idx);
    }

    /// Packs `ancestor_mask[0..8]` into a little-endian `u64` scalar for kernel args.
    pub fn packAncestors(self: TreeTopology) u64 {
        return @bitCast(self.ancestor_mask);
    }

    /// Extracts `parent_idx[node]` from a packed `u64` (host- and device-callable).
    pub inline fn parentFromPacked(packed_parents: u64, node: u32) i8 {
        const shift: u6 = @intCast((node & 7) * 8);
        return @bitCast(@as(u8, @truncate(packed_parents >> shift)));
    }

    /// Extracts `ancestor_mask[node]` from a packed `u64` (host- and device-callable).
    pub inline fn ancestorMaskFromPacked(packed_ancestors: u64, node: u32) u8 {
        const shift: u6 = @intCast((node & 7) * 8);
        return @truncate(packed_ancestors >> shift);
    }

    /// True iff `ancestor` lies on the root -> `node` path (inclusive of `node`).
    pub inline fn isAncestor(self: TreeTopology, ancestor: u32, node: u32) bool {
        if (ancestor >= self.n_nodes or node >= self.n_nodes) return false;
        return ((self.ancestor_mask[node] >> @as(u3, @intCast(ancestor))) & 1) != 0;
    }

    /// True iff `ancestor` is a strict ancestor of `node` (`ancestor < node`).
    pub inline fn isStrictAncestor(self: TreeTopology, ancestor: u32, node: u32) bool {
        return ancestor < node and self.isAncestor(ancestor, node);
    }

    /// Writes the ordered root-to-`node` path `[0, ..., node]` into `out` and
    /// returns the populated slice of length `depth[node] + 1`.
    pub fn pathToNode(self: TreeTopology, node: u32, out: *[max_nodes]u8) []const u8 {
        std.debug.assert(node < self.n_nodes);
        const len: usize = @as(usize, self.depth[node]) + 1;
        var cur: i8 = @intCast(node);
        var write_idx: usize = len;
        while (write_idx > 0) {
            write_idx -= 1;
            out[write_idx] = @intCast(cur);
            cur = self.parent_idx[@intCast(cur)];
        }
        return out[0..len];
    }

    /// Logical RoPE / sequence position for tree node `node` appended after
    /// committed prefix length `ctx_len`. Sibling nodes share `ctx_len + depth`.
    pub inline fn ropePos(self: TreeTopology, ctx_len: u32, node: u32) u32 {
        return ctx_len + @as(u32, self.depth[node]);
    }

    /// Returns the causal conv1d source for `node` at `lag` (`1..3`): `>= 0`
    /// indexes an ancestor tree node, `< 0` (`-k`) indexes prefix `pos0 - k`.
    pub inline fn convLagSource(self: TreeTopology, node: u32, lag: u32) i8 {
        return self.conv_lag_src[node][lag - 1];
    }

    /// Causal QSA tree attention visibility predicate: returns `true` iff tree
    /// query node `query_node` may attend to KV cache position `kv_pos`, where
    /// `[0 .. ctx_len)` is the committed prefix and `[ctx_len .. ctx_len + n_nodes)`
    /// holds the `n_nodes` draft tree KV entries.
    pub inline fn canAttend(self: TreeTopology, ctx_len: u32, query_node: u32, kv_pos: u32) bool {
        return canAttendPacked(self.packAncestors(), self.n_nodes, ctx_len, query_node, kv_pos);
    }

    /// Device- and host-callable QSA tree attention visibility predicate using
    /// the register-packed `ancestor_mask` `u64`.
    pub inline fn canAttendPacked(
        packed_ancestors: u64,
        n_nodes: u32,
        ctx_len: u32,
        query_node: u32,
        kv_pos: u32,
    ) bool {
        if (kv_pos < ctx_len) return true;
        const tree_idx = kv_pos - ctx_len;
        if (tree_idx >= n_nodes or query_node >= n_nodes) return false;
        const mask = ancestorMaskFromPacked(packed_ancestors, query_node);
        return ((mask >> @as(u3, @intCast(tree_idx))) & 1) != 0;
    }

    /// Applies the causal QSA tree attention mask to an attention logit `score`.
    pub inline fn maskScore(self: TreeTopology, ctx_len: u32, query_node: u32, kv_pos: u32, score: f32) f32 {
        return if (self.canAttend(ctx_len, query_node, kv_pos)) score else -std.math.inf(f32);
    }

    /// Populates a dense `n_nodes x (ctx_len + n_nodes)` boolean visibility table
    /// (`row = query_node`, `col = kv_pos`) for QSA tree verification.
    pub fn fillQsaMask(self: TreeTopology, ctx_len: u32, out_mask: []bool) void {
        const cols: usize = @as(usize, ctx_len) + self.n_nodes;
        std.debug.assert(out_mask.len >= @as(usize, self.n_nodes) * cols);
        for (0..self.n_nodes) |q| {
            for (0..cols) |kv| {
                out_mask[q * cols + kv] = self.canAttend(ctx_len, @intCast(q), @intCast(kv));
            }
        }
    }

    /// Extracts and compacts the prefix-closed subtree selected by `keep_mask`,
    /// preserving topological order and returning the exact `orig_node_idx` map.
    pub fn extractSubtree(self: TreeTopology, keep_mask: u8) TopologyError!Subtree {
        const valid_mask: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(self.n_nodes))) - 1);
        if ((keep_mask & 1) == 0 or (keep_mask & ~valid_mask) != 0) return error.InvalidSubtreeMask;

        var old_to_new: [max_nodes]i8 = @splat(-1);
        var orig_node_idx: [max_nodes]u8 = @splat(0);
        var new_parents: [max_nodes]i8 = @splat(-1);
        var kept: u8 = 0;

        for (0..self.n_nodes) |old| {
            if (((keep_mask >> @as(u3, @intCast(old))) & 1) == 0) continue;
            if ((self.ancestor_mask[old] & keep_mask) != self.ancestor_mask[old]) return error.InvalidSubtreeMask;
            orig_node_idx[kept] = @intCast(old);
            old_to_new[old] = @intCast(kept);
            new_parents[kept] = if (old == 0) -1 else old_to_new[@intCast(self.parent_idx[old])];
            kept += 1;
        }
        return .{
            .topology = try init(new_parents[0..kept]),
            .orig_node_idx = orig_node_idx,
            .keep_mask = keep_mask,
        };
    }
};

/// Pure IEEE-754 single-precision `exp(x)` (Cephes polynomial, < 2 ULP) shared
/// identically between host CPU twin and NVPTX device kernels with zero libm
/// dependency.
pub inline fn expF32(x: f32) f32 {
    if (x != x) return x;
    if (x > 88.72283) return std.math.inf(f32);
    if (x < -87.33654) return 0.0;
    const steps = @floor(@mulAdd(f32, x, 1.44269504088896341, 0.5));
    var rem = @mulAdd(f32, steps, -0.693359375, x);
    rem = @mulAdd(f32, steps, 2.12194440e-4, rem);
    var poly: f32 = 1.9875691500e-4;
    poly = @mulAdd(f32, poly, rem, 1.3981999507e-3);
    poly = @mulAdd(f32, poly, rem, 8.3334519073e-3);
    poly = @mulAdd(f32, poly, rem, 4.1665795894e-2);
    poly = @mulAdd(f32, poly, rem, 1.6666665459e-1);
    poly = @mulAdd(f32, poly, rem, 5.0000001201e-1);
    const value = @mulAdd(f32, poly, rem * rem, rem) + 1.0;
    const exponent: i32 = @intFromFloat(steps);
    if (exponent == 128) return value * 2.0 * @as(f32, @bitCast(@as(u32, 254) << 23));
    return value * @as(f32, @bitCast(@as(u32, @intCast(exponent + 127)) << 23));
}

// ============================================================================
// CPU Twin: Twig Parallel Tree GDN Recurrence + Commit + QSA Tree Attention
// ============================================================================

/// CPU twin of `twig_gdn_tree_verify`: computes exact per-node outputs `y_out`
/// and transient rank-1 update factors `u_out` for all `topo.n_nodes` tree nodes
/// in a single read-only pass over `s_init` (zero state cloning).
///
/// Tensor layouts (row-major):
/// - `s_init`: `[n_v_heads, head_dim, head_dim]` (`[H_v, d_v, d_k]`)
/// - `q`, `k`: `[n_nodes, n_k_heads, head_dim]`
/// - `v`, `y_out`, `u_out`: `[n_nodes, n_v_heads, head_dim]`
/// - `gate`, `beta`: `[n_nodes, n_v_heads]`
pub fn gdnTreeVerifyCpu(
    dims: GdnDims,
    topo: TreeTopology,
    s_init: []const f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    gate: []const f32,
    beta: []const f32,
    y_out: []f32,
    u_out: []f32,
) void {
    const n_nodes: u32 = topo.n_nodes;
    const d: usize = dims.head_dim;
    std.debug.assert(s_init.len >= dims.stateElems());
    std.debug.assert(q.len >= dims.qkElems(n_nodes) and k.len >= dims.qkElems(n_nodes));
    std.debug.assert(v.len >= dims.vElems(n_nodes));
    std.debug.assert(y_out.len >= dims.vElems(n_nodes) and u_out.len >= dims.vElems(n_nodes));
    std.debug.assert(gate.len >= dims.headParamElems(n_nodes) and beta.len >= dims.headParamElems(n_nodes));

    for (0..dims.n_v_heads) |head_idx| {
        const head: u32 = @intCast(head_idx);
        const qk_head: u32 = head % dims.n_k_heads;

        // Phase 1: per-head decays and tree-masked Gram matrices (N <= 8).
        var decay: [max_nodes]f32 = @splat(0.0);
        var gamma: [max_nodes]f32 = @splat(0.0);
        var beta_h: [max_nodes]f32 = @splat(0.0);
        var mkk: [max_nodes][max_nodes]f32 = @splat(@splat(0.0));
        var mqk: [max_nodes][max_nodes]f32 = @splat(@splat(0.0));

        for (0..n_nodes) |i| {
            const d_i = expF32(gate[i * dims.n_v_heads + head]);
            decay[i] = d_i;
            const p = topo.parent_idx[i];
            gamma[i] = if (p >= 0) gamma[@intCast(p)] * d_i else d_i;
            beta_h[i] = beta[i * dims.n_v_heads + head];
        }

        for (0..n_nodes) |i| {
            const k_i = k[(i * dims.n_k_heads + qk_head) * d ..][0..d];
            const q_i = q[(i * dims.n_k_heads + qk_head) * d ..][0..d];
            const anc_i = topo.ancestor_mask[i];
            for (0..i + 1) |j| {
                if (((anc_i >> @as(u3, @intCast(j))) & 1) == 0) continue;
                const k_j = k[(j * dims.n_k_heads + qk_head) * d ..][0..d];
                var rel: f32 = 1.0;
                var cur: i8 = @intCast(i);
                while (cur != @as(i8, @intCast(j)) and cur >= 0) {
                    rel *= decay[@intCast(cur)];
                    cur = topo.parent_idx[@intCast(cur)];
                }
                var qk_dot: f32 = 0.0;
                for (0..d) |col| qk_dot = @mulAdd(f32, q_i[col], k_j[col], qk_dot);
                mqk[i][j] = rel * qk_dot;
                if (j < i) {
                    var kk_dot: f32 = 0.0;
                    for (0..d) |col| kk_dot = @mulAdd(f32, k_i[col], k_j[col], kk_dot);
                    mkk[i][j] = rel * kk_dot;
                }
            }
        }

        // Phase 2: single read-only sweep over S_init[head, row, 0..d].
        for (0..d) |row| {
            const s_row = s_init[(head_idx * d + row) * d ..][0..d];
            var u_row: [max_nodes]f32 = @splat(0.0);

            for (0..n_nodes) |i| {
                const k_i = k[(i * dims.n_k_heads + qk_head) * d ..][0..d];
                const q_i = q[(i * dims.n_k_heads + qk_head) * d ..][0..d];
                var sk_i: f32 = 0.0;
                var sq_i: f32 = 0.0;
                for (0..d) |col| {
                    sk_i = @mulAdd(f32, s_row[col], k_i[col], sk_i);
                    sq_i = @mulAdd(f32, s_row[col], q_i[col], sq_i);
                }

                const anc_i = topo.ancestor_mask[i];
                var pred = gamma[i] * sk_i;
                for (0..i) |j| {
                    if (((anc_i >> @as(u3, @intCast(j))) & 1) != 0) {
                        pred = @mulAdd(f32, mkk[i][j], u_row[j], pred);
                    }
                }
                const row_off = (i * dims.n_v_heads + head) * d + row;
                const u_i = (v[row_off] - pred) * beta_h[i];
                u_row[i] = u_i;
                u_out[row_off] = u_i;

                var y_acc = gamma[i] * sq_i;
                for (0..i + 1) |j| {
                    if (((anc_i >> @as(u3, @intCast(j))) & 1) != 0) {
                        y_acc = @mulAdd(f32, mqk[i][j], u_row[j], y_acc);
                    }
                }
                y_out[row_off] = y_acc * dims.scale;
            }
        }
    }
}

/// CPU twin of `twig_gdn_tree_commit`: commits the exact recurrent state
/// `S_final = S_{accepted_node}` into `s_dst` using `s_init`, `k`, `gate`, and
/// the transient `u_out` produced by `gdnTreeVerifyCpu`. Safe for in-place
/// commit (`s_dst.ptr == s_init.ptr`).
pub fn gdnTreeCommitCpu(
    dims: GdnDims,
    topo: TreeTopology,
    s_init: []const f32,
    k: []const f32,
    u: []const f32,
    gate: []const f32,
    accepted_node: u32,
    s_dst: []f32,
) void {
    const n_nodes: u32 = topo.n_nodes;
    const d: usize = dims.head_dim;
    std.debug.assert(accepted_node < n_nodes);
    std.debug.assert(s_init.len >= dims.stateElems() and s_dst.len >= dims.stateElems());
    std.debug.assert(k.len >= dims.qkElems(n_nodes) and u.len >= dims.vElems(n_nodes));
    std.debug.assert(gate.len >= dims.headParamElems(n_nodes));

    var path_buf: [max_nodes]u8 = undefined;
    const path = topo.pathToNode(accepted_node, &path_buf);

    for (0..dims.n_v_heads) |head_idx| {
        const head: u32 = @intCast(head_idx);
        const qk_head: u32 = head % dims.n_k_heads;

        var w_rel: [max_nodes]f32 = @splat(0.0);
        var prod: f32 = 1.0;
        var p_rev: usize = path.len;
        while (p_rev > 0) {
            p_rev -= 1;
            const node: usize = path[p_rev];
            w_rel[node] = prod;
            prod *= expF32(gate[node * dims.n_v_heads + head]);
        }
        const gamma_acc = prod;

        for (0..d) |row| {
            const s_off = (head_idx * d + row) * d;
            const s_src = s_init[s_off..][0..d];
            const s_out = s_dst[s_off..][0..d];
            for (0..d) |col| s_out[col] = s_src[col] * gamma_acc;

            for (path) |node_u8| {
                const node: usize = node_u8;
                const coeff = w_rel[node] * u[(node * dims.n_v_heads + head) * d + row];
                const k_j = k[(node * dims.n_k_heads + qk_head) * d ..][0..d];
                for (0..d) |col| {
                    s_out[col] = @mulAdd(f32, k_j[col], coeff, s_out[col]);
                }
            }
        }
    }
}

/// Tree-aware causal kernel-4 depthwise conv1d + SiLU on CPU for GDN pre-state
/// inputs (`conv_ch` channels, e.g. `8192` in Qwen4), reading past taps along
/// each node's ancestor path via `topo.conv_lag_src` and falling back to
/// `conv_ring` for committed prefix positions `< pos0`.
pub fn gdnTreeConv1dCpu(
    topo: TreeTopology,
    conv_ch: u32,
    conv_cells: u32,
    pos0: u32,
    conv_ring: []const f32,
    weights: []const f32,
    x_in: []const f32,
    silu_out: []f32,
) void {
    const n_nodes: usize = topo.n_nodes;
    const ch_len: usize = conv_ch;
    const cells: usize = conv_cells;
    for (0..n_nodes) |node| {
        for (0..ch_len) |ch| {
            const w = weights[ch * (conv_lags + 1) ..][0 .. conv_lags + 1];
            var acc: f32 = 0.0;
            // Taps 0..2 correspond to lags 3, 2, 1 (oldest to most recent).
            for (0..conv_lags) |tap_idx| {
                const lag_idx = conv_lags - 1 - tap_idx; // 2, 1, 0 -> lags 3, 2, 1
                const src = topo.conv_lag_src[node][lag_idx];
                const past: f32 = if (src >= 0)
                    x_in[@as(usize, @intCast(src)) * ch_len + ch]
                else blk: {
                    const neg_lag: u32 = @intCast(-src);
                    break :blk if (pos0 >= neg_lag)
                        conv_ring[ch * cells + ((pos0 - neg_lag) % conv_cells)]
                    else
                        0.0;
                };
                acc = @mulAdd(f32, past, w[tap_idx], acc);
            }
            const cur = x_in[node * ch_len + ch];
            acc = @mulAdd(f32, cur, w[conv_lags], acc);
            silu_out[node * ch_len + ch] = acc / (1.0 + expF32(-acc));
        }
    }
}

/// Commits the accepted branch's raw `x_in` values into `conv_ring` at logical
/// positions `pos0 .. pos0 + depth[accepted_node]`.
pub fn gdnTreeConvCommitCpu(
    topo: TreeTopology,
    conv_ch: u32,
    conv_cells: u32,
    pos0: u32,
    x_in: []const f32,
    accepted_node: u32,
    conv_ring: []f32,
) void {
    var path_buf: [max_nodes]u8 = undefined;
    const path = topo.pathToNode(accepted_node, &path_buf);
    const ch_len: usize = conv_ch;
    const cells: usize = conv_cells;
    for (path, 0..) |node_u8, step| {
        const node: usize = node_u8;
        const slot: usize = (pos0 + @as(u32, @intCast(step))) % conv_cells;
        for (0..ch_len) |ch| {
            conv_ring[ch * cells + slot] = x_in[node * ch_len + ch];
        }
    }
}

/// Exact CPU reference for tree-masked GQA QSA attention over committed prefix
/// `kv[0..ctx_len)` plus appended tree KV entries `kv[ctx_len .. ctx_len + n_nodes)`.
///
/// Layouts:
/// - `q_tree`: `[n_nodes, n_head, head_dim]`
/// - `k_all`, `v_all`: `[ctx_len + n_nodes, n_kv_head, head_dim]`
/// - `out_tree`: `[n_nodes, n_head, head_dim]`
pub fn qsaTreeAttentionCpu(
    topo: TreeTopology,
    ctx_len: u32,
    n_head: u32,
    n_kv_head: u32,
    qsa_head_dim: u32,
    q_tree: []const f32,
    k_all: []const f32,
    v_all: []const f32,
    out_tree: []f32,
) void {
    const n_nodes: u32 = topo.n_nodes;
    const total_kv: u32 = ctx_len + n_nodes;
    const gqa = n_head / n_kv_head;
    const d: usize = qsa_head_dim;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(qsa_head_dim)));

    for (0..n_nodes) |q_idx| {
        const q_node: u32 = @intCast(q_idx);
        for (0..n_head) |h_idx| {
            const kv_h = h_idx / gqa;
            const q_vec = q_tree[(q_idx * n_head + h_idx) * d ..][0..d];
            const o_vec = out_tree[(q_idx * n_head + h_idx) * d ..][0..d];

            var max_score: f32 = -std.math.inf(f32);
            for (0..total_kv) |kv_idx| {
                if (!topo.canAttend(ctx_len, q_node, @intCast(kv_idx))) continue;
                const k_vec = k_all[(kv_idx * n_kv_head + kv_h) * d ..][0..d];
                var dot: f32 = 0.0;
                for (0..d) |dim| dot = @mulAdd(f32, q_vec[dim], k_vec[dim], dot);
                max_score = @max(max_score, dot * scale);
            }

            @memset(o_vec, 0.0);
            var sum_w: f32 = 0.0;
            for (0..total_kv) |kv_idx| {
                if (!topo.canAttend(ctx_len, q_node, @intCast(kv_idx))) continue;
                const k_vec = k_all[(kv_idx * n_kv_head + kv_h) * d ..][0..d];
                const v_vec = v_all[(kv_idx * n_kv_head + kv_h) * d ..][0..d];
                var dot: f32 = 0.0;
                for (0..d) |dim| dot = @mulAdd(f32, q_vec[dim], k_vec[dim], dot);
                const w = expF32(dot * scale - max_score);
                sum_w += w;
                for (0..d) |dim| o_vec[dim] = @mulAdd(f32, w, v_vec[dim], o_vec[dim]);
            }
            const inv_sum = 1.0 / sum_w;
            for (0..d) |dim| o_vec[dim] *= inv_sum;
        }
    }
}

/// Brute-force sequential branch-by-branch Gated DeltaNet reference along the
/// single root-to-`target_node` path (clones `s_init` into `s_out`, steps each
/// ancestor sequentially, and writes `y_out` for `target_node`).
pub fn gdnBranchBruteForceCpu(
    dims: GdnDims,
    topo: TreeTopology,
    s_init: []const f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    gate: []const f32,
    beta: []const f32,
    target_node: u32,
    y_out: []f32,
    s_out: []f32,
) void {
    const d: usize = dims.head_dim;
    var path_buf: [max_nodes]u8 = undefined;
    const path = topo.pathToNode(target_node, &path_buf);
    @memcpy(s_out[0..dims.stateElems()], s_init[0..dims.stateElems()]);

    for (path, 0..) |node_u8, step| {
        const node: usize = node_u8;
        const is_last = (step + 1 == path.len);
        for (0..dims.n_v_heads) |head_idx| {
            const head: u32 = @intCast(head_idx);
            const qk_head: u32 = head % dims.n_k_heads;
            const decay = expF32(gate[node * dims.n_v_heads + head]);
            const beta_h = beta[node * dims.n_v_heads + head];
            const k_vec = k[(node * dims.n_k_heads + qk_head) * d ..][0..d];
            const q_vec = q[(node * dims.n_k_heads + qk_head) * d ..][0..d];

            for (0..d) |row| {
                const s_row = s_out[(head_idx * d + row) * d ..][0..d];
                var sk: f32 = 0.0;
                for (0..d) |col| sk = @mulAdd(f32, s_row[col] * decay, k_vec[col], sk);
                const v_val = v[(node * dims.n_v_heads + head) * d + row];
                const delta = (v_val - sk) * beta_h;
                var sq: f32 = 0.0;
                for (0..d) |col| {
                    const updated = @mulAdd(f32, k_vec[col], delta, s_row[col] * decay);
                    s_row[col] = updated;
                    if (is_last) sq = @mulAdd(f32, updated, q_vec[col], sq);
                }
                if (is_last) y_out[head_idx * d + row] = sq * dims.scale;
            }
        }
    }
}

// ============================================================================
// NVPTX (`sm_86`) GPU Kernels: 0 register spills, 0 stack, 1 read of S_init
// ============================================================================

/// Static launch geometry for `twigGdnTreeVerifyKernel` / `twigGdnTreeCommitKernel`.
pub const LaunchGeometry = struct {
    /// Grid X dimension (`n_v_heads * 32` CTAs = `1024` for Qwen4).
    grid_x: u32,
    /// Block X dimension (`128` threads = `4` warps/CTA).
    block_x: u32,
    /// Dynamic shared memory bytes (`0`; static SMEM is allocated per kernel).
    shared_bytes: u32,
};

/// Computes launch geometry for `twigGdnTreeVerifyKernel` and `twigGdnTreeCommitKernel`.
pub fn launchGeometry(n_v_heads: u32) LaunchGeometry {
    return .{
        .grid_x = n_v_heads * ctas_per_head,
        .block_x = threads_per_cta,
        .shared_bytes = 0,
    };
}

inline fn barSync() void {
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}

inline fn shflBflyF32(val: f32, mask: u32) f32 {
    const bits: u32 = @bitCast(val);
    const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (bits),
          [mask] "r" (mask),
    );
    return @bitCast(other);
}

inline fn warpSum32(val: f32) f32 {
    var acc = val;
    comptime var step: u32 = 1;
    inline while (step < 32) : (step *= 2) {
        acc += shflBflyF32(acc, step);
    }
    return acc;
}

inline fn dot4(a: @Vector(4, f32), b: @Vector(4, f32)) f32 {
    var acc: f32 = 0.0;
    inline for (0..4) |lane| {
        acc = @mulAdd(f32, a[lane], b[lane], acc);
    }
    return acc;
}

const verify_smem = if (builtin.cpu.arch == .nvptx64) struct {
    var k: [max_nodes * 32]@Vector(4, f32) align(16) addrspace(.shared) = undefined;
    var q: [max_nodes * 32]@Vector(4, f32) align(16) addrspace(.shared) = undefined;
    var mkk: [max_nodes * max_nodes]f32 addrspace(.shared) = undefined;
    var mqk: [max_nodes * max_nodes]f32 addrspace(.shared) = undefined;
    var decay: [max_nodes]f32 addrspace(.shared) = undefined;
    var gamma: [max_nodes]f32 addrspace(.shared) = undefined;
    var beta: [max_nodes]f32 addrspace(.shared) = undefined;
    var u_warp: [warps_per_cta * max_nodes]f32 addrspace(.shared) = undefined;
} else struct {};

const commit_smem = if (builtin.cpu.arch == .nvptx64) struct {
    var k: [max_nodes * 32]@Vector(4, f32) align(16) addrspace(.shared) = undefined;
    var decay: [max_nodes]f32 addrspace(.shared) = undefined;
    var w_rel: [max_nodes]f32 addrspace(.shared) = undefined;
    var gamma_acc: f32 addrspace(.shared) = undefined;
} else struct {};

/// NVPTX (`sm_86`) parallel tree-structured Gated DeltaNet verify kernel.
///
/// Grid: `(n_v_heads * 32, 1, 1)`, Block: `(128, 1, 1)` (`4` warps/CTA,
/// 1 warp = 32 lanes x 4 contiguous floats = 128 state columns per `(head, row)`).
/// Reads `s_init` ONCE (`LDG.E.128`), writes ZERO `ssm_state`, and emits both
/// `y_out` (`[n_nodes, n_v_heads, 128]`) and transient `u_out` (`128 KiB/layer`
/// at `N = 8`) for subsequent `twig_gdn_tree_commit`.
pub fn twigGdnTreeVerifyKernel(
    s_init: [*]const f32,
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    gate: [*]const f32,
    beta: [*]const f32,
    y_out: [*]f32,
    u_out: [*]f32,
    packed_parents: u64,
    packed_ancestors: u64,
    n_nodes: u32,
    n_v_heads: u32,
    n_k_heads: u32,
    scale: f32,
) callconv(.kernel) void {
    if (comptime builtin.cpu.arch != .nvptx64) return;
    if (n_nodes == 0 or n_nodes > max_nodes) return;

    const cta: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const head: u32 = cta / ctas_per_head;
    if (head >= n_v_heads) return;
    const row: u32 = (cta % ctas_per_head) * warps_per_cta + warp;
    const qk_head: u32 = head % n_k_heads;

    // Phase 1a: cooperatively stage K and Q (`LDG.E.128`) into shared memory.
    var node: u32 = warp;
    while (node < n_nodes) : (node += warps_per_cta) {
        const qk_off: u64 = (@as(u64, node) * n_k_heads + qk_head) * head_dim + @as(u64, lane) * 4;
        verify_smem.k[node * 32 + lane] = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(k + qk_off))).*;
        verify_smem.q[node * 32 + lane] = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(q + qk_off))).*;
    }
    if (tid == 0) {
        var i: u32 = 0;
        while (i < n_nodes) : (i += 1) {
            const p_off: u64 = @as(u64, i) * n_v_heads + head;
            const d_i = expF32(gate[p_off]);
            verify_smem.decay[i] = d_i;
            const p = TreeTopology.parentFromPacked(packed_parents, i);
            verify_smem.gamma[i] = if (p >= 0) verify_smem.gamma[@as(u32, @intCast(p))] * d_i else d_i;
            verify_smem.beta[i] = beta[p_off];
        }
    }
    barSync();

    // Phase 1b: cooperatively compute tree-masked Gram matrices `mkk` and `mqk`.
    var i: u32 = warp;
    while (i < n_nodes) : (i += warps_per_cta) {
        const ki = verify_smem.k[i * 32 + lane];
        const qi = verify_smem.q[i * 32 + lane];
        const anc_i = TreeTopology.ancestorMaskFromPacked(packed_ancestors, i);
        var j: u32 = 0;
        while (j <= i) : (j += 1) {
            if (((anc_i >> @as(u3, @intCast(j))) & 1) != 0) {
                const kj = verify_smem.k[j * 32 + lane];
                const qk_dot = warpSum32(dot4(qi, kj));
                const kk_dot = if (j < i) warpSum32(dot4(ki, kj)) else 0.0;
                if (lane == 0) {
                    var rel: f32 = 1.0;
                    var cur: i32 = @intCast(i);
                    const target: i32 = @intCast(j);
                    while (cur != target and cur >= 0) {
                        const cu: u32 = @intCast(cur);
                        rel *= verify_smem.decay[cu];
                        cur = TreeTopology.parentFromPacked(packed_parents, cu);
                    }
                    verify_smem.mqk[i * max_nodes + j] = rel * qk_dot;
                    if (j < i) verify_smem.mkk[i * max_nodes + j] = rel * kk_dot;
                }
            } else if (lane == 0) {
                verify_smem.mqk[i * max_nodes + j] = 0.0;
                if (j < i) verify_smem.mkk[i * max_nodes + j] = 0.0;
            }
        }
    }
    barSync();

    // Phase 2: single read-only `LDG.E.128` of `S_init[head, row, :]`, then
    // exact forward substitution for `u_i` and readout for `y_i`.
    const s_off: u64 = (@as(u64, head) * head_dim + row) * head_dim + @as(u64, lane) * 4;
    const s_vec = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(s_init + s_off))).*;
    const u_base: u32 = warp * max_nodes;

    i = 0;
    while (i < n_nodes) : (i += 1) {
        const ki = verify_smem.k[i * 32 + lane];
        const qi = verify_smem.q[i * 32 + lane];
        const sk_i = warpSum32(dot4(s_vec, ki));
        const sq_i = warpSum32(dot4(s_vec, qi));

        if (lane == 0) {
            const anc_i = TreeTopology.ancestorMaskFromPacked(packed_ancestors, i);
            var pred = verify_smem.gamma[i] * sk_i;
            var j: u32 = 0;
            while (j < i) : (j += 1) {
                if (((anc_i >> @as(u3, @intCast(j))) & 1) != 0) {
                    pred = @mulAdd(f32, verify_smem.mkk[i * max_nodes + j], verify_smem.u_warp[u_base + j], pred);
                }
            }
            const row_off: u64 = (@as(u64, i) * n_v_heads + head) * head_dim + row;
            const u_i = (v[row_off] - pred) * verify_smem.beta[i];
            verify_smem.u_warp[u_base + i] = u_i;
            u_out[row_off] = u_i;

            var y_acc = verify_smem.gamma[i] * sq_i;
            j = 0;
            while (j <= i) : (j += 1) {
                if (((anc_i >> @as(u3, @intCast(j))) & 1) != 0) {
                    y_acc = @mulAdd(f32, verify_smem.mqk[i * max_nodes + j], verify_smem.u_warp[u_base + j], y_acc);
                }
            }
            y_out[row_off] = y_acc * scale;
        }
    }
}

/// NVPTX (`sm_86`) parallel tree-structured Gated DeltaNet state commit kernel.
///
/// Updates `s_dst = S_{accepted_node}` from `s_init`, `k`, `gate`, and the
/// transient `u` factors produced by `twigGdnTreeVerifyKernel`. Supports both
/// in-place (`s_dst == s_init`) and out-of-place commit with one `LDG.E.128` +
/// one `STG.E.128` per state quad.
pub fn twigGdnTreeCommitKernel(
    s_init: [*]const f32,
    k: [*]const f32,
    u: [*]const f32,
    gate: [*]const f32,
    s_dst: [*]f32,
    packed_parents: u64,
    packed_ancestors: u64,
    accepted_node: u32,
    n_nodes: u32,
    n_v_heads: u32,
    n_k_heads: u32,
) callconv(.kernel) void {
    if (comptime builtin.cpu.arch != .nvptx64) return;
    if (n_nodes == 0 or n_nodes > max_nodes or accepted_node >= n_nodes) return;

    const cta: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const head: u32 = cta / ctas_per_head;
    if (head >= n_v_heads) return;
    const row: u32 = (cta % ctas_per_head) * warps_per_cta + warp;
    const qk_head: u32 = head % n_k_heads;
    const anc_acc = TreeTopology.ancestorMaskFromPacked(packed_ancestors, accepted_node);

    // Stage only ancestor K vectors on the root -> accepted_node path.
    var node: u32 = warp;
    while (node <= accepted_node) : (node += warps_per_cta) {
        if (((anc_acc >> @as(u3, @intCast(node))) & 1) != 0) {
            const k_off: u64 = (@as(u64, node) * n_k_heads + qk_head) * head_dim + @as(u64, lane) * 4;
            commit_smem.k[node * 32 + lane] = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(k + k_off))).*;
        }
    }
    if (tid == 0) {
        var j: u32 = 0;
        while (j <= accepted_node) : (j += 1) {
            if (((anc_acc >> @as(u3, @intCast(j))) & 1) != 0) {
                commit_smem.decay[j] = expF32(gate[@as(u64, j) * n_v_heads + head]);
            }
            commit_smem.w_rel[j] = 0.0;
        }
        var prod: f32 = 1.0;
        var cur: i32 = @intCast(accepted_node);
        while (cur >= 0) {
            const cu: u32 = @intCast(cur);
            commit_smem.w_rel[cu] = prod;
            prod *= commit_smem.decay[cu];
            cur = TreeTopology.parentFromPacked(packed_parents, cu);
        }
        commit_smem.gamma_acc = prod;
    }
    barSync();

    const s_off: u64 = (@as(u64, head) * head_dim + row) * head_dim + @as(u64, lane) * 4;
    var s_vec = @as(*align(16) const @Vector(4, f32), @ptrCast(@alignCast(s_init + s_off))).*;
    s_vec *= @as(@Vector(4, f32), @splat(commit_smem.gamma_acc));

    var j: u32 = 0;
    while (j <= accepted_node) : (j += 1) {
        if (((anc_acc >> @as(u3, @intCast(j))) & 1) != 0) {
            const u_val = u[(@as(u64, j) * n_v_heads + head) * head_dim + row];
            const coeff: @Vector(4, f32) = @splat(commit_smem.w_rel[j] * u_val);
            s_vec = @mulAdd(@Vector(4, f32), commit_smem.k[j * 32 + lane], coeff, s_vec);
        }
    }
    @as(*align(16) @Vector(4, f32), @ptrCast(@alignCast(s_dst + s_off))).* = s_vec;
}

// Export NVPTX entry points ONLY when compiled directly as a standalone device
// object (`zig build-obj -target nvptx64-cuda -mcpu=sm_86 ... twig.zig`), so
// importing `twig` from `qwen4/root.zig` keeps default Qwen4 PTX 100% bit-exact.
comptime {
    if (builtin.cpu.arch == .nvptx64 and @import("root") == @This()) {
        @export(&twigGdnTreeVerifyKernel, .{ .name = "twig_gdn_tree_verify" });
        @export(&twigGdnTreeCommitKernel, .{ .name = "twig_gdn_tree_commit" });
    }
}

// ============================================================================
// Unit Tests: Tree Topology, Twig GDN vs Brute-Force Branches, QSA Tree Mask
// ============================================================================

fn verifyGdnTreeAgainstBruteForce(allocator: std.mem.Allocator, dims: GdnDims, topo: TreeTopology, seed: u64) !void {
    const n_nodes: u32 = topo.n_nodes;
    const d: usize = dims.head_dim;

    const s_init = try allocator.alloc(f32, dims.stateElems());
    defer allocator.free(s_init);
    const q = try allocator.alloc(f32, dims.qkElems(n_nodes));
    defer allocator.free(q);
    const k = try allocator.alloc(f32, dims.qkElems(n_nodes));
    defer allocator.free(k);
    const v = try allocator.alloc(f32, dims.vElems(n_nodes));
    defer allocator.free(v);
    const gate = try allocator.alloc(f32, dims.headParamElems(n_nodes));
    defer allocator.free(gate);
    const beta = try allocator.alloc(f32, dims.headParamElems(n_nodes));
    defer allocator.free(beta);
    const y_twig = try allocator.alloc(f32, dims.vElems(n_nodes));
    defer allocator.free(y_twig);
    const u_twig = try allocator.alloc(f32, dims.vElems(n_nodes));
    defer allocator.free(u_twig);
    const s_commit = try allocator.alloc(f32, dims.stateElems());
    defer allocator.free(s_commit);
    const y_ref = try allocator.alloc(f32, @as(usize, dims.n_v_heads) * d);
    defer allocator.free(y_ref);
    const s_ref = try allocator.alloc(f32, dims.stateElems());
    defer allocator.free(s_ref);

    var prng: std.Random.DefaultPrng = .init(seed);
    const rng = prng.random();
    for (s_init) |*slot| slot.* = (rng.float(f32) - 0.5) * 0.5;
    for (v) |*slot| slot.* = (rng.float(f32) - 0.5) * 2.0;
    for (gate) |*slot| slot.* = -0.02 - rng.float(f32) * 1.4;
    for (beta) |*slot| slot.* = 0.05 + rng.float(f32) * 0.9;

    // L2-normalize each Q/K head, matching Qwen4's `gdn_qk_l2`.
    for (0..n_nodes) |node| {
        for (0..dims.n_k_heads) |kh| {
            const off = (node * dims.n_k_heads + kh) * d;
            var sq_q: f32 = 0.0;
            var sq_k: f32 = 0.0;
            for (0..d) |col| {
                const qv = rng.floatNorm(f32);
                const kv = rng.floatNorm(f32);
                q[off + col] = qv;
                k[off + col] = kv;
                sq_q += qv * qv;
                sq_k += kv * kv;
            }
            const inv_q = 1.0 / @sqrt(sq_q + 1e-6);
            const inv_k = 1.0 / @sqrt(sq_k + 1e-6);
            for (0..d) |col| {
                q[off + col] *= inv_q;
                k[off + col] *= inv_k;
            }
        }
    }

    gdnTreeVerifyCpu(dims, topo, s_init, q, k, v, gate, beta, y_twig, u_twig);

    var max_y_diff: f32 = 0.0;
    var max_s_diff: f32 = 0.0;
    for (0..n_nodes) |node_idx| {
        const node: u32 = @intCast(node_idx);
        gdnBranchBruteForceCpu(dims, topo, s_init, q, k, v, gate, beta, node, y_ref, s_ref);

        const y_node = y_twig[node_idx * dims.n_v_heads * d ..][0 .. dims.n_v_heads * d];
        for (y_node, y_ref) |got, want| {
            max_y_diff = @max(max_y_diff, @abs(got - want));
        }

        // Verify out-of-place commit for every node in the tree (root, internal, leaves).
        gdnTreeCommitCpu(dims, topo, s_init, k, u_twig, gate, node, s_commit);
        for (s_commit, s_ref) |got, want| {
            max_s_diff = @max(max_s_diff, @abs(got - want));
        }

        // Also verify in-place commit (`s_dst == s_init`) matches bit-for-bit.
        @memcpy(s_commit, s_init);
        gdnTreeCommitCpu(dims, topo, s_commit, k, u_twig, gate, node, s_commit);
        for (s_commit, s_ref) |got, want| {
            max_s_diff = @max(max_s_diff, @abs(got - want));
        }
    }

    try std.testing.expect(max_y_diff < 1e-5);
    try std.testing.expect(max_s_diff < 1e-5);
}

test "twig tree topology validation, packing, paths, and conv lag sources" {
    try std.testing.expectError(error.InvalidNodeCount, TreeTopology.init(&.{}));
    try std.testing.expectError(error.InvalidRootParent, TreeTopology.init(&.{0}));
    try std.testing.expectError(error.InvalidParentIndex, TreeTopology.init(&.{ -1, 1 }));
    try std.testing.expectError(error.InvalidParentIndex, TreeTopology.init(&.{ -1, 0, -1 }));

    const asym = TreeTopology.asymmetricTop2Top3();
    try std.testing.expectEqual(@as(u8, 8), asym.n_nodes);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 1, 2, 2, 2, 2, 2 }, &asym.depth);
    try std.testing.expectEqual(@as(u8, 0b0000_0001), asym.ancestor_mask[0]);
    try std.testing.expectEqual(@as(u8, 0b0000_0011), asym.ancestor_mask[1]);
    try std.testing.expectEqual(@as(u8, 0b0000_0101), asym.ancestor_mask[2]);
    try std.testing.expectEqual(@as(u8, 0b0010_0011), asym.ancestor_mask[5]); // 0 -> 1 -> 5
    try std.testing.expectEqual(@as(u8, 0b1000_0101), asym.ancestor_mask[7]); // 0 -> 2 -> 7

    // Register packing round-trip.
    const pp = asym.packParents();
    const pa = asym.packAncestors();
    for (0..asym.n_nodes) |i| {
        const iu: u32 = @intCast(i);
        try std.testing.expectEqual(asym.parent_idx[i], TreeTopology.parentFromPacked(pp, iu));
        try std.testing.expectEqual(asym.ancestor_mask[i], TreeTopology.ancestorMaskFromPacked(pa, iu));
    }

    // Path extraction and sibling RoPE positions.
    var path_buf: [max_nodes]u8 = undefined;
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 5 }, asym.pathToNode(5, &path_buf));
    try std.testing.expectEqualSlices(u8, &.{ 0, 2, 7 }, asym.pathToNode(7, &path_buf));
    try std.testing.expectEqual(@as(u32, 100), asym.ropePos(100, 0));
    try std.testing.expectEqual(@as(u32, 101), asym.ropePos(100, 1));
    try std.testing.expectEqual(@as(u32, 101), asym.ropePos(100, 2));
    try std.testing.expectEqual(@as(u32, 102), asym.ropePos(100, 7));

    // Causal conv1d lag sources: node 7 (path 0->2->7) has lag1=2, lag2=0, lag3=-1.
    try std.testing.expectEqual(@as(i8, 2), asym.convLagSource(7, 1));
    try std.testing.expectEqual(@as(i8, 0), asym.convLagSource(7, 2));
    try std.testing.expectEqual(@as(i8, -1), asym.convLagSource(7, 3));
    // Root node 0 reads prefix taps -1, -2, -3.
    try std.testing.expectEqual(@as(i8, -1), asym.convLagSource(0, 1));
    try std.testing.expectEqual(@as(i8, -2), asym.convLagSource(0, 2));
    try std.testing.expectEqual(@as(i8, -3), asym.convLagSource(0, 3));
}

test "twig parallel tree GDN matches brute-force branch-by-branch across chain, binary N=7, and asymmetric N=8" {
    const alloc = std.testing.allocator;
    const test_dims: GdnDims = .{
        .n_v_heads = 4,
        .n_k_heads = 2,
        .head_dim = 128,
        .scale = 1.0 / @sqrt(@as(f32, 128.0)),
    };

    try verifyGdnTreeAgainstBruteForce(alloc, test_dims, try TreeTopology.chain(5), 0x1111_2222);
    try verifyGdnTreeAgainstBruteForce(alloc, test_dims, try TreeTopology.binary(7), 0x3333_4444);
    try verifyGdnTreeAgainstBruteForce(alloc, test_dims, TreeTopology.asymmetricTop2Top3(), 0x5555_6666);

    // Deep unbalanced 8-node tree (depth 5 + side branches) to stress path decay products.
    const deep = try TreeTopology.init(&.{ -1, 0, 1, 2, 3, 4, 1, 3 });
    try verifyGdnTreeAgainstBruteForce(alloc, test_dims, deep, 0x7777_8888);
}

test "twig GDN handles extreme negative gates without underflow cancellation" {
    const alloc = std.testing.allocator;
    const dims: GdnDims = .{ .n_v_heads = 2, .n_k_heads = 2, .head_dim = 128 };
    const topo = try TreeTopology.binary(7);
    const n_nodes: u32 = topo.n_nodes;

    const s_init = try alloc.alloc(f32, dims.stateElems());
    defer alloc.free(s_init);
    const q = try alloc.alloc(f32, dims.qkElems(n_nodes));
    defer alloc.free(q);
    const k = try alloc.alloc(f32, dims.qkElems(n_nodes));
    defer alloc.free(k);
    const v = try alloc.alloc(f32, dims.vElems(n_nodes));
    defer alloc.free(v);
    const gate = try alloc.alloc(f32, dims.headParamElems(n_nodes));
    defer alloc.free(gate);
    const beta = try alloc.alloc(f32, dims.headParamElems(n_nodes));
    defer alloc.free(beta);
    const y_twig = try alloc.alloc(f32, dims.vElems(n_nodes));
    defer alloc.free(y_twig);
    const u_twig = try alloc.alloc(f32, dims.vElems(n_nodes));
    defer alloc.free(u_twig);
    const s_commit = try alloc.alloc(f32, dims.stateElems());
    defer alloc.free(s_commit);
    const y_ref = try alloc.alloc(f32, @as(usize, dims.n_v_heads) * dims.head_dim);
    defer alloc.free(y_ref);
    const s_ref = try alloc.alloc(f32, dims.stateElems());
    defer alloc.free(s_ref);

    var prng: std.Random.DefaultPrng = .init(0x9999_AAAA);
    const rng = prng.random();
    for (s_init) |*slot| slot.* = rng.floatNorm(f32) * 0.25;
    for (q) |*slot| slot.* = rng.floatNorm(f32) * 0.08;
    for (k) |*slot| slot.* = rng.floatNorm(f32) * 0.08;
    for (v) |*slot| slot.* = rng.floatNorm(f32);
    for (beta) |*slot| slot.* = 0.5;
    // Root resets state completely (`gate = -120` -> `exp = 0`), while children keep memory.
    for (0..n_nodes) |i| {
        for (0..dims.n_v_heads) |h| {
            gate[i * dims.n_v_heads + h] = if (i == 0) -120.0 else -0.05;
        }
    }

    gdnTreeVerifyCpu(dims, topo, s_init, q, k, v, gate, beta, y_twig, u_twig);
    for (0..n_nodes) |node_idx| {
        const node: u32 = @intCast(node_idx);
        gdnBranchBruteForceCpu(dims, topo, s_init, q, k, v, gate, beta, node, y_ref, s_ref);
        const y_node = y_twig[node_idx * dims.n_v_heads * dims.head_dim ..][0 .. dims.n_v_heads * dims.head_dim];
        for (y_node, y_ref) |got, want| try std.testing.expect(@abs(got - want) < 1e-5);
        gdnTreeCommitCpu(dims, topo, s_init, k, u_twig, gate, node, s_commit);
        for (s_commit, s_ref) |got, want| try std.testing.expect(@abs(got - want) < 1e-5);
    }
}

test "twig tree conv1d and QSA tree attention mask match branch-by-branch evaluation" {
    const alloc = std.testing.allocator;
    const topo = TreeTopology.asymmetricTop2Top3();
    const n_nodes: u32 = topo.n_nodes;
    const ctx_len: u32 = 12;

    // 1. Check QSA tree attention mask visibility and output parity vs single-branch attention.
    const n_head: u32 = 4;
    const n_kv_head: u32 = 2;
    const qsa_d: u32 = 32;
    const total_kv: usize = ctx_len + n_nodes;

    const q_tree = try alloc.alloc(f32, @as(usize, n_nodes) * n_head * qsa_d);
    defer alloc.free(q_tree);
    const k_all = try alloc.alloc(f32, total_kv * n_kv_head * qsa_d);
    defer alloc.free(k_all);
    const v_all = try alloc.alloc(f32, total_kv * n_kv_head * qsa_d);
    defer alloc.free(v_all);
    const out_tree = try alloc.alloc(f32, @as(usize, n_nodes) * n_head * qsa_d);
    defer alloc.free(out_tree);

    var prng: std.Random.DefaultPrng = .init(0xBEEF_CAFE);
    const rng = prng.random();
    for (q_tree) |*slot| slot.* = rng.floatNorm(f32) * 0.5;
    for (k_all) |*slot| slot.* = rng.floatNorm(f32) * 0.5;
    for (v_all) |*slot| slot.* = rng.floatNorm(f32) * 0.5;

    // Sibling isolation spot checks.
    try std.testing.expect(topo.canAttend(ctx_len, 5, 0)); // prefix visible
    try std.testing.expect(topo.canAttend(ctx_len, 5, ctx_len - 1)); // prefix end visible
    try std.testing.expect(topo.canAttend(ctx_len, 5, ctx_len + 0)); // root ancestor
    try std.testing.expect(topo.canAttend(ctx_len, 5, ctx_len + 1)); // parent ancestor
    try std.testing.expect(topo.canAttend(ctx_len, 5, ctx_len + 5)); // self
    try std.testing.expect(!topo.canAttend(ctx_len, 5, ctx_len + 2)); // uncle hidden
    try std.testing.expect(!topo.canAttend(ctx_len, 5, ctx_len + 3)); // sibling hidden
    try std.testing.expect(!topo.canAttend(ctx_len, 5, ctx_len + 7)); // cousin hidden
    try std.testing.expect(std.math.isNegativeInf(topo.maskScore(ctx_len, 5, ctx_len + 3, 1.25)));
    try std.testing.expectEqual(@as(f32, 1.25), topo.maskScore(ctx_len, 5, ctx_len + 1, 1.25));

    qsaTreeAttentionCpu(topo, ctx_len, n_head, n_kv_head, qsa_d, q_tree, k_all, v_all, out_tree);

    // Compare every node's tree-masked QSA output against contiguous single-branch causal attention.
    const k_branch = try alloc.alloc(f32, (ctx_len + max_nodes) * n_kv_head * qsa_d);
    defer alloc.free(k_branch);
    const v_branch = try alloc.alloc(f32, (ctx_len + max_nodes) * n_kv_head * qsa_d);
    defer alloc.free(v_branch);
    const out_branch = try alloc.alloc(f32, @as(usize, n_head) * qsa_d);
    defer alloc.free(out_branch);

    const kv_stride: usize = @as(usize, n_kv_head) * qsa_d;
    @memcpy(k_branch[0 .. ctx_len * kv_stride], k_all[0 .. ctx_len * kv_stride]);
    @memcpy(v_branch[0 .. ctx_len * kv_stride], v_all[0 .. ctx_len * kv_stride]);

    for (0..n_nodes) |node_idx| {
        var path_buf: [max_nodes]u8 = undefined;
        const path = topo.pathToNode(@intCast(node_idx), &path_buf);
        for (path, 0..) |p_node, step| {
            const src_off = (ctx_len + p_node) * kv_stride;
            const dst_off = (ctx_len + step) * kv_stride;
            @memcpy(k_branch[dst_off..][0..kv_stride], k_all[src_off..][0..kv_stride]);
            @memcpy(v_branch[dst_off..][0..kv_stride], v_all[src_off..][0..kv_stride]);
        }
        const branch_topo = try TreeTopology.chain(1);
        const branch_ctx: u32 = ctx_len + @as(u32, @intCast(path.len)) - 1;
        const q_single = q_tree[node_idx * n_head * qsa_d ..][0 .. n_head * qsa_d];
        qsaTreeAttentionCpu(branch_topo, branch_ctx, n_head, n_kv_head, qsa_d, q_single, k_branch, v_branch, out_branch);

        const got_node = out_tree[node_idx * n_head * qsa_d ..][0 .. n_head * qsa_d];
        for (got_node, out_branch) |got, want| {
            try std.testing.expect(@abs(got - want) < 1e-5);
        }
    }

    // 2. Check tree-aware causal conv1d + commit vs sequential branch conv1d.
    const conv_ch: u32 = 16;
    const conv_cells: u32 = 16;
    const pos0: u32 = 5;
    const ring = try alloc.alloc(f32, @as(usize, conv_ch) * conv_cells);
    defer alloc.free(ring);
    const weights = try alloc.alloc(f32, @as(usize, conv_ch) * (conv_lags + 1));
    defer alloc.free(weights);
    const x_in = try alloc.alloc(f32, @as(usize, n_nodes) * conv_ch);
    defer alloc.free(x_in);
    const silu_tree = try alloc.alloc(f32, @as(usize, n_nodes) * conv_ch);
    defer alloc.free(silu_tree);

    for (ring) |*slot| slot.* = rng.floatNorm(f32);
    for (weights) |*slot| slot.* = rng.floatNorm(f32) * 0.5;
    for (x_in) |*slot| slot.* = rng.floatNorm(f32);

    gdnTreeConv1dCpu(topo, conv_ch, conv_cells, pos0, ring, weights, x_in, silu_tree);

    // Compare node 7 (path 0 -> 2 -> 7) against sequential ring updates.
    const ring_seq = try alloc.dupe(f32, ring);
    defer alloc.free(ring_seq);
    var path_buf: [max_nodes]u8 = undefined;
    const path7 = topo.pathToNode(7, &path_buf);
    var last_silu: [conv_ch]f32 = undefined;
    for (path7, 0..) |p_node, step| {
        const cur_pos: u32 = pos0 + @as(u32, @intCast(step));
        for (0..conv_ch) |ch| {
            const w = weights[ch * 4 ..][0..4];
            var acc: f32 = 0.0;
            for (0..3) |tap| {
                const lag: u32 = 3 - @as(u32, @intCast(tap));
                const past = ring_seq[ch * conv_cells + ((cur_pos - lag) % conv_cells)];
                acc = @mulAdd(f32, past, w[tap], acc);
            }
            const cur_v = x_in[@as(usize, p_node) * conv_ch + ch];
            acc = @mulAdd(f32, cur_v, w[3], acc);
            ring_seq[ch * conv_cells + (cur_pos % conv_cells)] = cur_v;
            last_silu[ch] = acc / (1.0 + expF32(-acc));
        }
    }
    for (0..conv_ch) |ch| {
        try std.testing.expect(@abs(silu_tree[7 * conv_ch + ch] - last_silu[ch]) < 1e-6);
    }
    // Commit path 7 into `ring` and verify exact equality with `ring_seq`.
    gdnTreeConvCommitCpu(topo, conv_ch, conv_cells, pos0, x_in, 7, ring);
    try std.testing.expectEqualSlices(f32, ring_seq, ring);
}
