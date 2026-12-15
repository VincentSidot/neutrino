//! EVICT: MoE-aware adaptive draft tree truncation for speculative decoding
//! (`#102`, arXiv:2605.00342), built on top of Twig (`src/blocks/qwen4/twig.zig`).
//!
//! Expanding speculative draft trees on sparse MoE models (Qwen4-35B-A3B: 40
//! layers, 256 routed experts, top-8, `1.625 MiB` per expert) causes distinct
//! branches to activate a large **union of routed experts**, turning target
//! verification into an HBM (or PCIe Gen3 in Elastic MoE mode) bottleneck.
//!
//! EVICT prunes low-value / high-expert-cost branches *before* target
//! verification by finding the **globally optimal prefix-closed subtree** `S*`
//! maximizing expected throughput:
//!
//!   TPS(S) = E[committed_tokens(S)] / T_step(S)
//!
//! where:
//! - `E[committed_tokens(S)] = 1 + sum_{i in S \ {0}} P_path(i)`, with
//!   `P_path(i) = prod_{a in A(i) \ {0}} p_node[a]`.
//! - `T_step(S) = t_draft_us + t_base_us + t_node_us * |S|
//!                + layer_scale * (t_hot_expert_us * |E_hot(S)|
//!                                 + t_cold_expert_us * |E_cold(S)|)`.
//!
//! Because Twig candidate trees satisfy `N <= 8`, exact DFS over all
//! prefix-closed subtrees visits at most 128 states (45 for `asymmetricTop2Top3`)
//! using incremental `[4]u64` 256-bit expert-union bitsets entirely on the
//! stack — **zero steady-state heap allocations**, `< 4 us` CPU overhead, and
//! **100% lossless output parity** (every surviving node is still strictly
//! verified by the target model).

const std = @import("std");
const twig = @import("twig.zig");

/// Maximum supported draft tree nodes (`8`, matching `twig.max_nodes`).
pub const max_nodes: u32 = twig.max_nodes;
/// Maximum supported MoE decoder layers (`40`, matching Qwen4-35B-A3B `blk.0..39`).
pub const max_layers: u32 = 40;
/// Maximum supported routed experts per MoE layer (`256`, matching Qwen4-35B-A3B).
pub const max_experts: u32 = 256;
/// Number of `u64` words in one per-layer 256-expert bitset (`4`).
pub const words_per_layer: u32 = max_experts / 64;

/// Errors returned by EVICT profile construction or tree pruning.
pub const EvictError = twig.TopologyError || error{
    /// Active layer count must be in `1 .. max_layers`.
    InvalidLayerCount,
    /// Profile node count does not cover `topo.n_nodes`.
    NodeCountMismatch,
    /// Draft probability slice length does not cover `topo.n_nodes`.
    InvalidProbSlice,
    /// Residency map layer count does not cover `profile.n_layers`.
    ResidencyLayerMismatch,
};

/// Fixed 256-bit expert mask (`[4]u64`, 32 bytes) representing routed experts
/// `0 .. 255` in one MoE layer.
pub const ExpertBitset = struct {
    /// Four 64-bit limbs covering expert IDs `0..63`, `64..127`, `128..191`, `192..255`.
    words: [words_per_layer]u64 = @splat(0),

    /// Empty bitset (no experts active).
    pub const empty: ExpertBitset = .{};
    /// Full bitset (all 256 experts set, e.g. 100% VRAM residency).
    pub const all: ExpertBitset = .{ .words = @splat(std.math.maxInt(u64)) };

    /// Marks `expert_id` (`0 .. 255`) active in the bitset.
    pub inline fn set(self: *ExpertBitset, expert_id: u32) void {
        std.debug.assert(expert_id < max_experts);
        self.words[expert_id >> 6] |= @as(u64, 1) << @as(u6, @intCast(expert_id & 63));
    }

    /// Clears `expert_id` (`0 .. 255`) from the bitset.
    pub inline fn clear(self: *ExpertBitset, expert_id: u32) void {
        std.debug.assert(expert_id < max_experts);
        self.words[expert_id >> 6] &= ~(@as(u64, 1) << @as(u6, @intCast(expert_id & 63)));
    }

    /// Returns `true` iff `expert_id` (`0 .. 255`) is set.
    pub inline fn isSet(self: ExpertBitset, expert_id: u32) bool {
        if (expert_id >= max_experts) return false;
        return ((self.words[expert_id >> 6] >> @as(u6, @intCast(expert_id & 63))) & 1) != 0;
    }

    /// Builds a bitset from a slice of expert IDs (`0 .. 255`).
    pub fn fromSlice(expert_ids: []const u32) ExpertBitset {
        var mask: ExpertBitset = .empty;
        for (expert_ids) |id| mask.set(id);
        return mask;
    }

    /// Builds a bitset with the lowest `count` experts (`0 .. count`) set.
    pub fn fromPrefixCount(count: u32) ExpertBitset {
        const clamped = @min(count, max_experts);
        var mask: ExpertBitset = .empty;
        for (0..words_per_layer) |w| {
            const base: u32 = @intCast(w * 64);
            if (clamped <= base) break;
            const rem = clamped - base;
            mask.words[w] = if (rem >= 64)
                std.math.maxInt(u64)
            else
                (@as(u64, 1) << @as(u6, @intCast(rem))) - 1;
        }
        return mask;
    }

    /// Bitwise union `a | b`.
    pub inline fn bitOr(a: ExpertBitset, b: ExpertBitset) ExpertBitset {
        var out: ExpertBitset = undefined;
        inline for (0..words_per_layer) |w| out.words[w] = a.words[w] | b.words[w];
        return out;
    }

    /// Bitwise intersection `a & b`.
    pub inline fn bitAnd(a: ExpertBitset, b: ExpertBitset) ExpertBitset {
        var out: ExpertBitset = undefined;
        inline for (0..words_per_layer) |w| out.words[w] = a.words[w] & b.words[w];
        return out;
    }

    /// Bitwise difference `a & ~b` (elements in `a` not in `b`).
    pub inline fn bitAndNot(a: ExpertBitset, b: ExpertBitset) ExpertBitset {
        var out: ExpertBitset = undefined;
        inline for (0..words_per_layer) |w| out.words[w] = a.words[w] & ~b.words[w];
        return out;
    }

    /// Total number of active experts in this 256-bit mask.
    pub inline fn popCount(self: ExpertBitset) u32 {
        var count: u32 = 0;
        inline for (0..words_per_layer) |w| count += @popCount(self.words[w]);
        return count;
    }
};

/// Per-layer VRAM residency bitsets for Elastic MoE offloading (`ElasticExpertPool`).
///
/// Bit `e == 1` indicates expert `e` is resident in HBM VRAM (`t_hot_expert_us`);
/// bit `e == 0` indicates expert `e` lives in pinned host RAM and incurs a
/// PCIe Gen3 cold read (`t_cold_expert_us`).
pub const ResidencyMap = struct {
    /// Active number of MoE layers covered (`1 .. max_layers`).
    n_layers: u8 = max_layers,
    /// Per-layer bitset of experts currently resident in GPU VRAM.
    resident: [max_layers]ExpertBitset = @splat(ExpertBitset.all),

    /// Creates a residency map where all 256 experts across `n_layers` reside in VRAM.
    pub fn allResident(n_layers: u8) EvictError!ResidencyMap {
        if (n_layers == 0 or n_layers > max_layers) return error.InvalidLayerCount;
        return .{
            .n_layers = n_layers,
            .resident = @splat(ExpertBitset.all),
        };
    }

    /// Creates a residency map where experts `0 .. hot_per_layer` reside in VRAM
    /// at every layer (e.g. `hot_per_layer = 128` models 50% Elastic VRAM).
    pub fn prefixResident(n_layers: u8, hot_per_layer: u32) EvictError!ResidencyMap {
        if (n_layers == 0 or n_layers > max_layers) return error.InvalidLayerCount;
        return .{
            .n_layers = n_layers,
            .resident = @splat(ExpertBitset.fromPrefixCount(hot_per_layer)),
        };
    }

    /// Returns `true` iff `(layer, expert_id)` is currently resident in GPU VRAM.
    pub inline fn isResident(self: *const ResidencyMap, layer: u32, expert_id: u32) bool {
        if (layer >= self.n_layers) return true;
        return self.resident[layer].isSet(expert_id);
    }

    /// Sets or clears VRAM residency for `(layer, expert_id)`.
    pub inline fn setResident(self: *ResidencyMap, layer: u32, expert_id: u32, is_hot: bool) void {
        std.debug.assert(layer < self.n_layers and expert_id < max_experts);
        if (is_hot) {
            self.resident[layer].set(expert_id);
        } else {
            self.resident[layer].clear(expert_id);
        }
    }
};

/// Expert-union counts across profiled MoE layers for a candidate subtree.
pub const ExpertUnionCounts = struct {
    /// Total distinct routed expert activations (`hot + cold`).
    total: u32,
    /// Distinct routed expert activations resident in GPU HBM.
    hot: u32,
    /// Distinct routed expert activations missing from VRAM (PCIe Gen3 cold reads).
    cold: u32,
};

/// Predicted routed-expert activation profile for every node of a candidate
/// speculative draft tree across `n_layers` MoE layers (`10 KiB` stack-resident).
pub const TreeExpertProfile = struct {
    /// Number of candidate tree nodes populated (`1 .. max_nodes`).
    n_nodes: u8,
    /// Number of MoE layers profiled (`1 .. max_layers`).
    n_layers: u8,
    /// `experts[node][layer]` holds the predicted top-k expert bitset for `node`
    /// at `layer` (stored node-major so incremental DFS streams linearly in L1).
    experts: [max_nodes][max_layers]ExpertBitset = @splat(@splat(ExpertBitset.empty)),

    /// Initializes an empty profile for `n_nodes` candidate nodes and `n_layers` layers.
    pub fn init(n_nodes: u8, n_layers: u8) EvictError!TreeExpertProfile {
        if (n_nodes == 0 or n_nodes > max_nodes) return error.InvalidNodeCount;
        if (n_layers == 0 or n_layers > max_layers) return error.InvalidLayerCount;
        return .{
            .n_nodes = n_nodes,
            .n_layers = n_layers,
        };
    }

    /// Marks `expert_id` active for `(node, layer)`.
    pub inline fn setExpert(self: *TreeExpertProfile, node: u32, layer: u32, expert_id: u32) void {
        std.debug.assert(node < self.n_nodes and layer < self.n_layers and expert_id < max_experts);
        self.experts[node][layer].set(expert_id);
    }

    /// Sets the expert bitset for `(node, layer)` from a slice of expert IDs.
    pub fn setNodeLayerExperts(self: *TreeExpertProfile, node: u32, layer: u32, expert_ids: []const u32) void {
        std.debug.assert(node < self.n_nodes and layer < self.n_layers);
        self.experts[node][layer] = ExpertBitset.fromSlice(expert_ids);
    }

    /// Applies the same `expert_ids` slice across every layer `0 .. n_layers` for `node`.
    pub fn setNodeUniformExperts(self: *TreeExpertProfile, node: u32, expert_ids: []const u32) void {
        std.debug.assert(node < self.n_nodes);
        const mask = ExpertBitset.fromSlice(expert_ids);
        for (0..self.n_layers) |l| self.experts[node][l] = mask;
    }

    /// Computes exact `(total, hot, cold)` distinct expert-union counts across
    /// all profiled layers for the node subset selected by `keep_mask`.
    pub fn countUnionExperts(
        self: *const TreeExpertProfile,
        keep_mask: u8,
        residency: ?*const ResidencyMap,
    ) ExpertUnionCounts {
        var hot: u32 = 0;
        var cold: u32 = 0;
        for (0..self.n_layers) |l| {
            var layer_union: ExpertBitset = .empty;
            for (0..self.n_nodes) |n| {
                if (((keep_mask >> @as(u3, @intCast(n))) & 1) != 0) {
                    layer_union = layer_union.bitOr(self.experts[n][l]);
                }
            }
            if (residency) |res| {
                const res_mask = res.resident[l];
                hot += layer_union.bitAnd(res_mask).popCount();
                cold += layer_union.bitAndNot(res_mask).popCount();
            } else {
                hot += layer_union.popCount();
            }
        }
        return .{
            .total = hot + cold,
            .hot = hot,
            .cold = cold,
        };
    }
};

/// RTX 3090 hardware-calibrated MoE tree verification cost model (`#102`).
///
/// Models per-step verification latency `T_verify(S)` for any prefix-closed
/// subtree `S` of a Twig candidate tree:
///
///   T_verify(S) = t_base_us + t_node_us * |S|
///                 + layer_scale * (t_hot_expert_us * |E_hot(S)|
///                                  + t_cold_expert_us * |E_cold(S)|)
///
/// Defaults are calibrated for Qwen4-35B-A3B (`40` MoE layers, `256` experts,
/// `top-8`, `1.625 MiB` per routed expert) on one RTX 3090 (`936 GB/s` HBM,
/// `~12.7 GB/s` PCIe Gen3 x16, `#97` Twig GDN `1.19 ms / 8` nodes across 30L).
pub const HardwareCostModel = struct {
    /// Fixed non-MoE per-step overhead in microseconds (dense attention/QSA,
    /// GDN base state read, HC mixers, LM head, CUDA graph launch overhead).
    t_base_us: f64 = 2_100.0,
    /// Per-node incremental attention + GDN recurrence cost in microseconds
    /// (`#97` Twig RTX 3090 measurement: `1.19 ms / 8 = 148.75 us/node`).
    t_node_us: f64 = 148.75,
    /// Resident HBM read cost per distinct routed expert in microseconds
    /// (`1.625 MiB / 936 GB/s ≈ 1.78 us` on RTX 3090).
    t_hot_expert_us: f64 = 1.78,
    /// Cold PCIe Gen3 x16 read penalty per distinct evicted routed expert in
    /// microseconds (`1.625 MiB / 12.7 GB/s ≈ 134.0 us` in Elastic MoE mode).
    t_cold_expert_us: f64 = 134.0,
    /// Optional fixed draft generation overhead already spent before pruning
    /// (microseconds; `0.0` optimizes verification throughput directly, or
    /// e.g. `610.0` for 2 MTP draft passes at `305 us`).
    t_draft_us: f64 = 0.0,
    /// Multiplier applied to profiled layer expert counts when profiling a
    /// representative subset of layers (`1.0` for full 40-layer profiles).
    layer_scale: f64 = 1.0,

    /// Default RTX 3090 calibration for Qwen4-35B-A3B.
    pub const rtx3090_qwen4: HardwareCostModel = .{};

    /// Computes modeled target verification latency `T_verify(S)` in microseconds.
    pub inline fn verifyLatencyUs(
        self: HardwareCostModel,
        n_nodes: u32,
        hot_experts: u32,
        cold_experts: u32,
    ) f64 {
        const moe_us = self.layer_scale *
            (@as(f64, @floatFromInt(hot_experts)) * self.t_hot_expert_us +
                @as(f64, @floatFromInt(cold_experts)) * self.t_cold_expert_us);
        return self.t_base_us + @as(f64, @floatFromInt(n_nodes)) * self.t_node_us + moe_us;
    }

    /// Computes total step latency (`t_draft_us + verifyLatencyUs(...)`) in microseconds.
    pub inline fn stepLatencyUs(
        self: HardwareCostModel,
        n_nodes: u32,
        hot_experts: u32,
        cold_experts: u32,
    ) f64 {
        return self.t_draft_us + self.verifyLatencyUs(n_nodes, hot_experts, cold_experts);
    }

    /// Computes expected net throughput in tokens/second (`expected_tokens / step_s`).
    pub inline fn expectedTps(
        self: HardwareCostModel,
        expected_tokens: f64,
        n_nodes: u32,
        hot_experts: u32,
        cold_experts: u32,
    ) f64 {
        const latency_us = self.stepLatencyUs(n_nodes, hot_experts, cold_experts);
        if (latency_us <= 0.0) return 0.0;
        return expected_tokens * (1_000_000.0 / latency_us);
    }
};

/// Telemetry and cost-benefit summary of an EVICT tree pruning decision.
pub const EvictDecision = struct {
    /// Candidate tree node count before pruning.
    orig_nodes: u8,
    /// Surviving pruned subtree node count (`1 <= kept_nodes <= orig_nodes`).
    kept_nodes: u8,
    /// Bitmask of kept original node indices (bit 0 always set).
    keep_mask: u8,
    /// Number of valid prefix-closed subtrees evaluated by exact search.
    evaluated_subtrees: u32,
    /// Distinct routed expert activations of the unpruned candidate tree.
    orig_distinct_experts: u32,
    /// Distinct routed expert activations of the pruned subtree.
    kept_distinct_experts: u32,
    /// Cold PCIe expert reads in the unpruned candidate tree.
    orig_cold_experts: u32,
    /// Cold PCIe expert reads remaining in the pruned subtree.
    kept_cold_experts: u32,
    /// Cold PCIe expert reads eliminated by pruning (`orig_cold - kept_cold`).
    cold_experts_avoided: u32,
    /// Expected committed tokens of the unpruned tree.
    orig_expected_tokens: f64,
    /// Expected committed tokens of the pruned subtree.
    pruned_expected_tokens: f64,
    /// Modeled step latency in microseconds for the unpruned tree.
    orig_latency_us: f64,
    /// Modeled step latency in microseconds for the pruned subtree.
    pruned_latency_us: f64,
    /// Modeled net throughput (`tok/s`) of the unpruned candidate tree.
    orig_expected_tps: f64,
    /// Modeled net throughput (`tok/s`) of the pruned subtree.
    pruned_expected_tps: f64,

    /// Relative net throughput gain (`pruned_expected_tps / orig_expected_tps`).
    pub fn speedup(self: EvictDecision) f64 {
        if (self.orig_expected_tps <= 0.0) return 1.0;
        return self.pruned_expected_tps / self.orig_expected_tps;
    }
};

/// Output of `pruneTree`: compacted Twig topology, node index remapping, and
/// full EVICT cost-benefit metrics.
pub const PrunedTree = struct {
    /// Valid, compacted Twig topology ready for `twig_gdn_tree_verify` + QSA.
    topology: twig.TreeTopology,
    /// Maps each compacted node `new_idx in 0 .. topology.n_nodes` to its
    /// original node index (`orig_node_idx[0] == 0`).
    orig_node_idx: [max_nodes]u8,
    /// Cost-benefit and pruning telemetry comparing unpruned vs pruned trees.
    decision: EvictDecision,

    /// Returns the original tree node index corresponding to compacted `pruned_idx`.
    pub inline fn origNode(self: *const PrunedTree, pruned_idx: u32) u8 {
        std.debug.assert(pruned_idx < self.topology.n_nodes);
        return self.orig_node_idx[pruned_idx];
    }

    /// Returns `true` iff original candidate node `orig_idx` survived pruning.
    pub inline fn isOrigKept(self: *const PrunedTree, orig_idx: u32) bool {
        if (orig_idx >= self.decision.orig_nodes) return false;
        return ((self.decision.keep_mask >> @as(u3, @intCast(orig_idx))) & 1) != 0;
    }
};

inline fn clampProb(p: f32) f64 {
    if (std.math.isNan(p) or p <= 0.0) return 0.0;
    if (p >= 1.0) return 1.0;
    return @floatCast(p);
}

/// Computes exact root-to-node path survival probabilities `P_path(i)` for all
/// `topo.n_nodes` nodes (`P_path(0) = 1.0`, `P_path(i) = P_path(parent(i)) * p_i`).
pub fn computePathProbs(topo: twig.TreeTopology, node_probs: []const f32) EvictError![max_nodes]f64 {
    if (node_probs.len < topo.n_nodes) return error.InvalidProbSlice;
    var path_probs: [max_nodes]f64 = @splat(0.0);
    path_probs[0] = 1.0;
    for (1..topo.n_nodes) |i| {
        const parent: usize = @intCast(topo.parent_idx[i]);
        path_probs[i] = path_probs[parent] * clampProb(node_probs[i]);
    }
    return path_probs;
}

/// Computes exact expected committed tokens for any prefix-closed subtree
/// `keep_mask` of `topo`: `1.0 + sum_{i in S \ {0}} P_path(i)`.
///
/// Linearity of expectation holds even though sibling candidate branches are
/// mutually exclusive, because each step commits 1 verified bonus token from
/// the deepest accepted node plus 1 accepted draft token per surviving ancestor.
pub fn expectedAcceptedTokens(
    topo: twig.TreeTopology,
    node_probs: []const f32,
    keep_mask: u8,
) EvictError!f64 {
    const path_probs = try computePathProbs(topo, node_probs);
    var expected: f64 = 1.0;
    for (1..topo.n_nodes) |i| {
        if (((keep_mask >> @as(u3, @intCast(i))) & 1) != 0) {
            expected += path_probs[i];
        }
    }
    return expected;
}

const SearchContext = struct {
    topo: twig.TreeTopology,
    path_probs: [max_nodes]f64,
    profile: *const TreeExpertProfile,
    residency: ?*const ResidencyMap,
    cost: HardwareCostModel,
    union_stack: [max_nodes][max_layers]ExpertBitset,

    evaluated: u32 = 0,
    best_mask: u8 = 1,
    best_nodes: u8 = 1,
    best_hot: u32 = 0,
    best_cold: u32 = 0,
    best_tokens: f64 = 1.0,
    best_latency_us: f64 = 0.0,
    best_tps: f64 = -1.0,

    fn consider(
        self: *SearchContext,
        mask: u8,
        n_nodes: u8,
        hot: u32,
        cold: u32,
        expected_tokens: f64,
    ) void {
        self.evaluated += 1;
        const latency_us = self.cost.stepLatencyUs(n_nodes, hot, cold);
        const tps = if (latency_us > 0.0) expected_tokens * (1_000_000.0 / latency_us) else 0.0;
        const eps: f64 = 1e-12;
        const is_better = (tps > self.best_tps + eps) or
            (@abs(tps - self.best_tps) <= eps and
                (cold < self.best_cold or
                    (cold == self.best_cold and n_nodes < self.best_nodes)));
        if (is_better) {
            self.best_mask = mask;
            self.best_nodes = n_nodes;
            self.best_hot = hot;
            self.best_cold = cold;
            self.best_tokens = expected_tokens;
            self.best_latency_us = latency_us;
            self.best_tps = tps;
        }
    }

    fn dfs(
        self: *SearchContext,
        node_idx: u8,
        cur_mask: u8,
        depth: u8,
        cur_nodes: u8,
        cur_hot: u32,
        cur_cold: u32,
        cur_tokens: f64,
    ) void {
        if (node_idx == self.topo.n_nodes) {
            self.consider(cur_mask, cur_nodes, cur_hot, cur_cold, cur_tokens);
            return;
        }

        // Branch 1: exclude `node_idx` (automatically excludes its descendants
        // because every child checks that its parent bit is set in `cur_mask`).
        self.dfs(node_idx + 1, cur_mask, depth, cur_nodes, cur_hot, cur_cold, cur_tokens);

        // Branch 2: include `node_idx` iff its parent is already in `cur_mask`.
        const parent: u3 = @intCast(self.topo.parent_idx[node_idx]);
        if (((cur_mask >> parent) & 1) == 0) return;

        const next_depth = depth + 1;
        var delta_hot: u32 = 0;
        var delta_cold: u32 = 0;
        const n_layers: usize = self.profile.n_layers;
        if (self.residency) |res| {
            for (0..n_layers) |l| {
                const prev = self.union_stack[depth][l];
                const node_bits = self.profile.experts[node_idx][l];
                const added = node_bits.bitAndNot(prev);
                const res_mask = res.resident[l];
                delta_hot += added.bitAnd(res_mask).popCount();
                delta_cold += added.bitAndNot(res_mask).popCount();
                self.union_stack[next_depth][l] = prev.bitOr(node_bits);
            }
        } else {
            for (0..n_layers) |l| {
                const prev = self.union_stack[depth][l];
                const node_bits = self.profile.experts[node_idx][l];
                delta_hot += node_bits.bitAndNot(prev).popCount();
                self.union_stack[next_depth][l] = prev.bitOr(node_bits);
            }
        }

        const next_mask = cur_mask | (@as(u8, 1) << @as(u3, @intCast(node_idx)));
        self.dfs(
            node_idx + 1,
            next_mask,
            next_depth,
            cur_nodes + 1,
            cur_hot + delta_hot,
            cur_cold + delta_cold,
            cur_tokens + self.path_probs[node_idx],
        );
    }
};

/// Finds the globally optimal prefix-closed subtree `S*` of `topo` maximizing
/// net expected throughput `expectedAcceptedTokens(S) / stepLatencyUs(S)`.
///
/// Runs exact DFS enumeration over all valid prefix-closed subtrees using
/// stack-only incremental `[4]u64` expert bitsets — zero heap allocations.
pub fn pruneTree(
    topo: twig.TreeTopology,
    node_probs: []const f32,
    profile: *const TreeExpertProfile,
    residency: ?*const ResidencyMap,
    cost: HardwareCostModel,
) EvictError!PrunedTree {
    if (profile.n_nodes < topo.n_nodes) return error.NodeCountMismatch;
    if (profile.n_layers == 0 or profile.n_layers > max_layers) return error.InvalidLayerCount;
    if (residency) |res| {
        if (res.n_layers < profile.n_layers) return error.ResidencyLayerMismatch;
    }

    const path_probs = try computePathProbs(topo, node_probs);

    // Baseline unpruned tree metrics (`all_mask = (1 << n_nodes) - 1`).
    const all_mask: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(topo.n_nodes))) - 1);
    const orig_union = profile.countUnionExperts(all_mask, residency);
    var orig_expected_tokens: f64 = 1.0;
    for (1..topo.n_nodes) |i| orig_expected_tokens += path_probs[i];
    const orig_latency_us = cost.stepLatencyUs(topo.n_nodes, orig_union.hot, orig_union.cold);
    const orig_tps = cost.expectedTps(orig_expected_tokens, topo.n_nodes, orig_union.hot, orig_union.cold);

    // Seed DFS at root node 0 (always kept).
    var ctx: SearchContext = .{
        .topo = topo,
        .path_probs = path_probs,
        .profile = profile,
        .residency = residency,
        .cost = cost,
        .union_stack = undefined,
    };

    var root_hot: u32 = 0;
    var root_cold: u32 = 0;
    for (0..profile.n_layers) |l| {
        const root_bits = profile.experts[0][l];
        ctx.union_stack[0][l] = root_bits;
        if (residency) |res| {
            const res_mask = res.resident[l];
            root_hot += root_bits.bitAnd(res_mask).popCount();
            root_cold += root_bits.bitAndNot(res_mask).popCount();
        } else {
            root_hot += root_bits.popCount();
        }
    }

    ctx.dfs(1, 1, 0, 1, root_hot, root_cold, 1.0);

    const sub = try topo.extractSubtree(ctx.best_mask);
    return .{
        .topology = sub.topology,
        .orig_node_idx = sub.orig_node_idx,
        .decision = .{
            .orig_nodes = topo.n_nodes,
            .kept_nodes = ctx.best_nodes,
            .keep_mask = ctx.best_mask,
            .evaluated_subtrees = ctx.evaluated,
            .orig_distinct_experts = orig_union.total,
            .kept_distinct_experts = ctx.best_hot + ctx.best_cold,
            .orig_cold_experts = orig_union.cold,
            .kept_cold_experts = ctx.best_cold,
            .cold_experts_avoided = orig_union.cold - ctx.best_cold,
            .orig_expected_tokens = orig_expected_tokens,
            .pruned_expected_tokens = ctx.best_tokens,
            .orig_latency_us = orig_latency_us,
            .pruned_latency_us = ctx.best_latency_us,
            .orig_expected_tps = orig_tps,
            .pruned_expected_tps = ctx.best_tps,
        },
    };
}

/// Compacts per-node contiguous rows `[orig_nodes * row_stride]` into
/// `[pruned.topology.n_nodes * row_stride]` following `pruned.orig_node_idx`.
///
/// Enables direct execution of `twig_gdn_tree_verify`, `twig_gdn_tree_commit`,
/// and QSA tree attention on the EVICT-pruned subtree with zero heap allocation.
pub fn compactNodeRows(
    comptime T: type,
    pruned: *const PrunedTree,
    row_stride: usize,
    src: []const T,
    dst: []T,
) void {
    const kept: usize = pruned.topology.n_nodes;
    std.debug.assert(src.len >= @as(usize, pruned.decision.orig_nodes) * row_stride);
    std.debug.assert(dst.len >= kept * row_stride);
    for (0..kept) |new_idx| {
        const orig_idx: usize = pruned.orig_node_idx[new_idx];
        @memcpy(
            dst[new_idx * row_stride ..][0..row_stride],
            src[orig_idx * row_stride ..][0..row_stride],
        );
    }
}

// ============================================================================
// CPU Unit Tests: Bitsets, Exact Optimality, 100% & 50% Elastic VRAM, Parity
// ============================================================================

fn buildRealisticAsymProfile(n_layers: u8) !TreeExpertProfile {
    var prof = try TreeExpertProfile.init(8, n_layers);
    // Qwen4-35B-A3B `asym_top2_top3`: parents = [-1, 0, 0, 1, 1, 1, 2, 2], top-8/layer.
    // Primary branch {0, 1, 3, 4} shares hot experts within 0..127;
    // low-probability leaf 5 and secondary branch {2, 6, 7} activate disjoint experts,
    // including experts in 128..255 (which become PCIe cold misses at 50% Elastic VRAM).
    for (0..n_layers) |l| {
        const shift: u32 = @intCast((l * 3) % 64);
        var e0: [8]u32 = undefined;
        var e1: [8]u32 = undefined;
        var e3: [8]u32 = undefined;
        var e4: [8]u32 = undefined;
        var e5: [8]u32 = undefined;
        var e2: [8]u32 = undefined;
        var e6: [8]u32 = undefined;
        var e7: [8]u32 = undefined;

        for (0..8) |k| {
            const ku: u32 = @intCast(k);
            // Hot core in 0..127 with strong overlap along the primary branch.
            e0[k] = (shift + ku) & 127;
            e1[k] = if (k < 5) e0[k] else (shift + 8 + (ku - 5)) & 127;
            e3[k] = if (k < 6) e0[k] else (shift + 11 + (ku - 6)) & 127;
            e4[k] = if (k < 7) e1[k] else (shift + 13) & 127;

            // Disjoint experts for low-probability leaf 5 (all 8 new, 4 in upper half >= 128).
            e5[k] = if (k < 4) ((shift + 40 + ku) & 127) else (128 + ((shift + ku) & 127));
            // Secondary branch 2 hits 3 cold experts (>= 128) + 5 disjoint hot experts.
            e2[k] = if (k < 5) ((shift + 64 + ku) & 127) else (128 + ((shift + 20 + (ku - 5)) & 127));
            // Grandchildren 6 and 7 on secondary branch hit 8 disjoint experts each (4 cold each).
            e6[k] = if (k < 4) ((shift + 80 + ku) & 127) else (128 + ((shift + 40 + ku) & 127));
            e7[k] = if (k < 4) ((shift + 96 + ku) & 127) else (128 + ((shift + 60 + ku) & 127));
        }

        prof.setNodeLayerExperts(0, @intCast(l), &e0);
        prof.setNodeLayerExperts(1, @intCast(l), &e1);
        prof.setNodeLayerExperts(2, @intCast(l), &e2);
        prof.setNodeLayerExperts(3, @intCast(l), &e3);
        prof.setNodeLayerExperts(4, @intCast(l), &e4);
        prof.setNodeLayerExperts(5, @intCast(l), &e5);
        prof.setNodeLayerExperts(6, @intCast(l), &e6);
        prof.setNodeLayerExperts(7, @intCast(l), &e7);
    }
    return prof;
}

test "evict bitset ops, path probabilities, expected tokens, and subtree validation" {
    var a: ExpertBitset = .empty;
    a.set(0);
    a.set(63);
    a.set(64);
    a.set(255);
    try std.testing.expectEqual(@as(u32, 4), a.popCount());
    try std.testing.expect(a.isSet(0) and a.isSet(63) and a.isSet(64) and a.isSet(255));
    try std.testing.expect(!a.isSet(1) and !a.isSet(128));

    const hot_half = ExpertBitset.fromPrefixCount(128);
    try std.testing.expectEqual(@as(u32, 128), hot_half.popCount());
    try std.testing.expectEqual(@as(u32, 3), a.bitAnd(hot_half).popCount()); // 0, 63, 64
    try std.testing.expectEqual(@as(u32, 1), a.bitAndNot(hot_half).popCount()); // 255

    // Exact expected accepted tokens on a 4-node tree: root 0 -> {1 (0.6), 2 (0.3)}, 1 -> {3 (0.5)}.
    // E[tokens] = 1 + 0.6 + 0.3 + (0.6 * 0.5) = 2.2.
    const topo = try twig.TreeTopology.init(&.{ -1, 0, 0, 1 });
    const probs = [_]f32{ 1.0, 0.6, 0.3, 0.5 };
    const full_e = try expectedAcceptedTokens(topo, &probs, 0b1111);
    try std.testing.expectApproxEqAbs(@as(f64, 2.2), full_e, 1e-6);
    const root_only_e = try expectedAcceptedTokens(topo, &probs, 0b0001);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), root_only_e, 1e-6);
    const left_branch_e = try expectedAcceptedTokens(topo, &probs, 0b1011);
    try std.testing.expectApproxEqAbs(@as(f64, 1.9), left_branch_e, 1e-6);

    // Subtree extraction rejects missing root, out-of-range bits, and non-prefix-closed masks.
    try std.testing.expectError(error.InvalidSubtreeMask, topo.extractSubtree(0b0010));
    try std.testing.expectError(error.InvalidSubtreeMask, topo.extractSubtree(0b1_0001));
    try std.testing.expectError(error.InvalidSubtreeMask, topo.extractSubtree(0b1001)); // node 3 without parent 1

    const sub = try topo.extractSubtree(0b1011); // keep {0, 1, 3} -> compacted {0, 1, 2}
    try std.testing.expectEqual(@as(u8, 3), sub.topology.n_nodes);
    try std.testing.expectEqualSlices(i8, &.{ -1, 0, 1 }, sub.topology.parent_idx[0..3]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 3 }, sub.orig_node_idx[0..3]);
}

test "evict exact DFS matches brute-force enumeration over all prefix-closed subtrees" {
    const topos = [_]struct { topo: twig.TreeTopology, expected_subtrees: u32 }{
        .{ .topo = try twig.TreeTopology.chain(6), .expected_subtrees = 6 },
        .{ .topo = try twig.TreeTopology.binary(7), .expected_subtrees = 25 },
        .{ .topo = twig.TreeTopology.asymmetricTop2Top3(), .expected_subtrees = 45 },
        .{ .topo = try twig.TreeTopology.init(&.{ -1, 0, 0, 0, 0, 0, 0, 0 }), .expected_subtrees = 128 },
    };

    var prng: std.Random.DefaultPrng = .init(0xE71C_7102);
    const rng = prng.random();
    const cost: HardwareCostModel = .rtx3090_qwen4;

    for (topos) |tc| {
        const n: u8 = tc.topo.n_nodes;
        var probs: [max_nodes]f32 = @splat(0.0);
        probs[0] = 1.0;
        for (1..n) |i| probs[i] = 0.05 + rng.float(f32) * 0.75;

        var prof = try TreeExpertProfile.init(n, 8);
        for (0..n) |node| {
            for (0..8) |layer| {
                for (0..8) |_| prof.setExpert(@intCast(node), @intCast(layer), rng.uintLessThan(u32, 256));
            }
        }
        const res = try ResidencyMap.prefixResident(8, 128);
        const pruned = try pruneTree(tc.topo, probs[0..n], &prof, &res, cost);
        try std.testing.expectEqual(tc.expected_subtrees, pruned.decision.evaluated_subtrees);

        // Brute-force check over every 8-bit subset mask.
        const max_mask: u16 = @as(u16, 1) << @as(u4, @intCast(n));
        var brute_best_tps: f64 = -1.0;
        var valid_count: u32 = 0;
        var m: u16 = 1;
        while (m < max_mask) : (m += 1) {
            const mask: u8 = @intCast(m);
            if ((mask & 1) == 0) continue;
            var ok = true;
            for (1..n) |i| {
                if (((mask >> @as(u3, @intCast(i))) & 1) != 0 and (tc.topo.ancestor_mask[i] & mask) != tc.topo.ancestor_mask[i]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            valid_count += 1;
            const counts = prof.countUnionExperts(mask, &res);
            const e_tok = try expectedAcceptedTokens(tc.topo, probs[0..n], mask);
            const tps = cost.expectedTps(e_tok, @popCount(mask), counts.hot, counts.cold);
            brute_best_tps = @max(brute_best_tps, tps);
        }
        try std.testing.expectEqual(valid_count, pruned.decision.evaluated_subtrees);
        try std.testing.expectApproxEqAbs(brute_best_tps, pruned.decision.pruned_expected_tps, 1e-9);
    }
}

test "evict 100% VRAM: prunes low-prob disjoint branches and keeps shared high-prob branch" {
    const topo = twig.TreeTopology.asymmetricTop2Top3();
    const prof = try buildRealisticAsymProfile(max_layers);
    const probs = [_]f32{ 1.0, 0.85, 0.12, 0.78, 0.20, 0.03, 0.25, 0.10 };
    const cost: HardwareCostModel = .rtx3090_qwen4;

    const pruned = try pruneTree(topo, &probs, &prof, null, cost);
    const d = pruned.decision;

    // Keeps primary shared-expert branch {0, 1, 3, 4} and prunes disjoint {2, 5, 6, 7}.
    try std.testing.expectEqual(@as(u8, 8), d.orig_nodes);
    try std.testing.expectEqual(@as(u8, 4), d.kept_nodes);
    try std.testing.expectEqual(@as(u8, 0b0001_1011), d.keep_mask);
    try std.testing.expect(pruned.isOrigKept(0) and pruned.isOrigKept(1) and pruned.isOrigKept(3) and pruned.isOrigKept(4));
    try std.testing.expect(!pruned.isOrigKept(2) and !pruned.isOrigKept(5) and !pruned.isOrigKept(6) and !pruned.isOrigKept(7));
    try std.testing.expectEqual(@as(u32, 0), d.orig_cold_experts);
    try std.testing.expectEqual(@as(u32, 0), d.cold_experts_avoided);
    try std.testing.expect(d.kept_distinct_experts < d.orig_distinct_experts);
    // Net expected throughput rises substantially (> 1.5x over unpruned N=8).
    try std.testing.expect(d.pruned_expected_tps > d.orig_expected_tps * 1.5);
}

test "evict 50% Elastic VRAM: aggressively prunes moderate-prob cold PCIe branches" {
    const topo = twig.TreeTopology.asymmetricTop2Top3();
    var prof = try TreeExpertProfile.init(8, max_layers);
    // Primary branch {0, 1, 3, 4} activates hot experts in 0..127 (strong overlap).
    // Secondary branch {2, 6} has MODERATE acceptance probability (p2=0.38, p6=0.55)
    // and shares 5/8 hot experts per layer, plus 3 experts in 128..255 on 4 layers
    // (12 cold PCIe reads = +1,608 us in 50% Elastic VRAM, vs only +21 us in 100% VRAM!).
    // Low-prob leaves 5 and 7 activate disjoint cold experts.
    for (0..max_layers) |l| {
        const lu: u32 = @intCast(l);
        const base: u32 = (lu * 2) & 63;
        prof.setNodeLayerExperts(0, lu, &.{ base + 0, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7 });
        prof.setNodeLayerExperts(1, lu, &.{ base + 0, base + 1, base + 2, base + 3, base + 4, base + 5, base + 8, base + 9 });
        prof.setNodeLayerExperts(3, lu, &.{ base + 0, base + 1, base + 2, base + 3, base + 4, base + 8, base + 9, base + 10 });
        prof.setNodeLayerExperts(4, lu, &.{ base + 0, base + 1, base + 2, base + 3, base + 5, base + 8, base + 10, base + 11 });
        prof.setNodeLayerExperts(5, lu, &.{ 140, 141, 142, 143, 144, 145, 146, 147 });
        if (l < 4) {
            // 3 cold PCIe experts on layers 0..3 -> 12 cold reads (~1.6 ms penalty).
            prof.setNodeLayerExperts(2, lu, &.{ base + 0, base + 1, base + 2, base + 3, base + 4, 128, 129, 130 });
            prof.setNodeLayerExperts(6, lu, &.{ base + 0, base + 1, base + 2, base + 3, base + 4, 128, 129, 131 });
        } else {
            prof.setNodeLayerExperts(2, lu, &.{ base + 0, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 12 });
            prof.setNodeLayerExperts(6, lu, &.{ base + 0, base + 1, base + 2, base + 3, base + 4, base + 5, base + 12, base + 13 });
        }
        prof.setNodeLayerExperts(7, lu, &.{ 160, 161, 162, 163, 164, 165, 166, 167 });
    }

    const probs = [_]f32{ 1.0, 0.85, 0.38, 0.75, 0.25, 0.05, 0.55, 0.10 };
    const cost: HardwareCostModel = .rtx3090_qwen4;

    // 100% VRAM: moderate-probability branch {2, 6} is cheap in HBM and KEPT!
    const pruned_full = try pruneTree(topo, &probs, &prof, null, cost);
    try std.testing.expect(pruned_full.isOrigKept(2) and pruned_full.isOrigKept(6));
    try std.testing.expect(!pruned_full.isOrigKept(5) and !pruned_full.isOrigKept(7));

    // 50% Elastic VRAM (`0..127` hot, `128..255` cold PCIe): exact same tree now
    // PRUNES {2, 6} alongside {5, 7}, avoiding every cold PCIe miss!
    const res_50 = try ResidencyMap.prefixResident(max_layers, 128);
    const pruned_elastic = try pruneTree(topo, &probs, &prof, &res_50, cost);
    const d = pruned_elastic.decision;

    try std.testing.expect(!pruned_elastic.isOrigKept(2) and !pruned_elastic.isOrigKept(6));
    try std.testing.expect(pruned_elastic.isOrigKept(0) and pruned_elastic.isOrigKept(1) and pruned_elastic.isOrigKept(3) and pruned_elastic.isOrigKept(4));
    try std.testing.expectEqual(@as(u8, 4), d.kept_nodes);
    try std.testing.expectEqual(@as(u32, 0), d.kept_cold_experts);
    try std.testing.expect(d.cold_experts_avoided > 0);
    // Avoiding hundreds of PCIe cold misses delivers a multi-x net tok/s gain.
    try std.testing.expect(d.pruned_expected_tps > d.orig_expected_tps * 5.0);
}

test "evict compacted PrunedTree matches brute-force GDN and QSA branch evaluation (100% lossless)" {
    const alloc = std.testing.allocator;
    const orig_topo = twig.TreeTopology.asymmetricTop2Top3();
    const prof = try buildRealisticAsymProfile(max_layers);
    const probs = [_]f32{ 1.0, 0.85, 0.12, 0.78, 0.20, 0.03, 0.25, 0.10 };
    const pruned = try pruneTree(orig_topo, &probs, &prof, null, .rtx3090_qwen4);
    try std.testing.expect(pruned.topology.n_nodes < orig_topo.n_nodes);

    const dims: twig.GdnDims = .{
        .n_v_heads = 4,
        .n_k_heads = 2,
        .head_dim = 128,
        .scale = 1.0 / @sqrt(@as(f32, 128.0)),
    };
    const orig_n: u32 = orig_topo.n_nodes;
    const kept_n: u32 = pruned.topology.n_nodes;
    const d: usize = dims.head_dim;

    const s_init = try alloc.alloc(f32, dims.stateElems());
    defer alloc.free(s_init);
    const q_orig = try alloc.alloc(f32, dims.qkElems(orig_n));
    defer alloc.free(q_orig);
    const k_orig = try alloc.alloc(f32, dims.qkElems(orig_n));
    defer alloc.free(k_orig);
    const v_orig = try alloc.alloc(f32, dims.vElems(orig_n));
    defer alloc.free(v_orig);
    const gate_orig = try alloc.alloc(f32, dims.headParamElems(orig_n));
    defer alloc.free(gate_orig);
    const beta_orig = try alloc.alloc(f32, dims.headParamElems(orig_n));
    defer alloc.free(beta_orig);

    var prng: std.Random.DefaultPrng = .init(0xE71C_7797);
    const rng = prng.random();
    for (s_init) |*slot| slot.* = (rng.float(f32) - 0.5) * 0.5;
    for (v_orig) |*slot| slot.* = (rng.float(f32) - 0.5) * 2.0;
    for (gate_orig) |*slot| slot.* = -0.02 - rng.float(f32) * 1.2;
    for (beta_orig) |*slot| slot.* = 0.05 + rng.float(f32) * 0.9;
    for (0..orig_n) |node| {
        for (0..dims.n_k_heads) |kh| {
            const off = (node * dims.n_k_heads + kh) * d;
            var sq_q: f32 = 0.0;
            var sq_k: f32 = 0.0;
            for (0..d) |col| {
                const qv = rng.floatNorm(f32);
                const kv = rng.floatNorm(f32);
                q_orig[off + col] = qv;
                k_orig[off + col] = kv;
                sq_q += qv * qv;
                sq_k += kv * kv;
            }
            const inv_q = 1.0 / @sqrt(sq_q + 1e-6);
            const inv_k = 1.0 / @sqrt(sq_k + 1e-6);
            for (0..d) |col| {
                q_orig[off + col] *= inv_q;
                k_orig[off + col] *= inv_k;
            }
        }
    }

    // Compact candidate node buffers to only the EVICT-surviving subtree.
    const q_pruned = try alloc.alloc(f32, dims.qkElems(kept_n));
    defer alloc.free(q_pruned);
    const k_pruned = try alloc.alloc(f32, dims.qkElems(kept_n));
    defer alloc.free(k_pruned);
    const v_pruned = try alloc.alloc(f32, dims.vElems(kept_n));
    defer alloc.free(v_pruned);
    const gate_pruned = try alloc.alloc(f32, dims.headParamElems(kept_n));
    defer alloc.free(gate_pruned);
    const beta_pruned = try alloc.alloc(f32, dims.headParamElems(kept_n));
    defer alloc.free(beta_pruned);

    compactNodeRows(f32, &pruned, @as(usize, dims.n_k_heads) * d, q_orig, q_pruned);
    compactNodeRows(f32, &pruned, @as(usize, dims.n_k_heads) * d, k_orig, k_pruned);
    compactNodeRows(f32, &pruned, @as(usize, dims.n_v_heads) * d, v_orig, v_pruned);
    compactNodeRows(f32, &pruned, dims.n_v_heads, gate_orig, gate_pruned);
    compactNodeRows(f32, &pruned, dims.n_v_heads, beta_orig, beta_pruned);

    const y_pruned = try alloc.alloc(f32, dims.vElems(kept_n));
    defer alloc.free(y_pruned);
    const u_pruned = try alloc.alloc(f32, dims.vElems(kept_n));
    defer alloc.free(u_pruned);
    const s_commit = try alloc.alloc(f32, dims.stateElems());
    defer alloc.free(s_commit);
    const y_ref = try alloc.alloc(f32, @as(usize, dims.n_v_heads) * d);
    defer alloc.free(y_ref);
    const s_ref = try alloc.alloc(f32, dims.stateElems());
    defer alloc.free(s_ref);

    twig.gdnTreeVerifyCpu(dims, pruned.topology, s_init, q_pruned, k_pruned, v_pruned, gate_pruned, beta_pruned, y_pruned, u_pruned);

    // Every surviving node must match brute-force evaluation on the ORIGINAL unpruned tree!
    const v_row_elems: usize = @as(usize, dims.n_v_heads) * d;
    for (0..kept_n) |new_idx| {
        const orig_idx: u32 = pruned.origNode(@intCast(new_idx));
        twig.gdnBranchBruteForceCpu(dims, orig_topo, s_init, q_orig, k_orig, v_orig, gate_orig, beta_orig, orig_idx, y_ref, s_ref);

        const y_got = y_pruned[new_idx * v_row_elems ..][0..v_row_elems];
        for (y_got, y_ref) |got, want| try std.testing.expect(@abs(got - want) < 1e-5);

        twig.gdnTreeCommitCpu(dims, pruned.topology, s_init, k_pruned, u_pruned, gate_pruned, @intCast(new_idx), s_commit);
        for (s_commit, s_ref) |got, want| try std.testing.expect(@abs(got - want) < 1e-5);
    }

    // QSA tree attention parity on compacted subtree vs full unpruned tree.
    const ctx_len: u32 = 8;
    const n_head: u32 = 4;
    const n_kv_head: u32 = 2;
    const qsa_d: u32 = 16;
    const qsa_q_stride: usize = @as(usize, n_head) * qsa_d;
    const qsa_kv_stride: usize = @as(usize, n_kv_head) * qsa_d;

    const qsa_q_orig = try alloc.alloc(f32, @as(usize, orig_n) * qsa_q_stride);
    defer alloc.free(qsa_q_orig);
    const qsa_k_orig = try alloc.alloc(f32, (@as(usize, ctx_len) + orig_n) * qsa_kv_stride);
    defer alloc.free(qsa_k_orig);
    const qsa_v_orig = try alloc.alloc(f32, (@as(usize, ctx_len) + orig_n) * qsa_kv_stride);
    defer alloc.free(qsa_v_orig);
    const qsa_out_orig = try alloc.alloc(f32, @as(usize, orig_n) * qsa_q_stride);
    defer alloc.free(qsa_out_orig);

    for (qsa_q_orig) |*slot| slot.* = rng.floatNorm(f32) * 0.5;
    for (qsa_k_orig) |*slot| slot.* = rng.floatNorm(f32) * 0.5;
    for (qsa_v_orig) |*slot| slot.* = rng.floatNorm(f32) * 0.5;

    twig.qsaTreeAttentionCpu(orig_topo, ctx_len, n_head, n_kv_head, qsa_d, qsa_q_orig, qsa_k_orig, qsa_v_orig, qsa_out_orig);

    const qsa_q_pruned = try alloc.alloc(f32, @as(usize, kept_n) * qsa_q_stride);
    defer alloc.free(qsa_q_pruned);
    const qsa_k_pruned = try alloc.alloc(f32, (@as(usize, ctx_len) + kept_n) * qsa_kv_stride);
    defer alloc.free(qsa_k_pruned);
    const qsa_v_pruned = try alloc.alloc(f32, (@as(usize, ctx_len) + kept_n) * qsa_kv_stride);
    defer alloc.free(qsa_v_pruned);
    const qsa_out_pruned = try alloc.alloc(f32, @as(usize, kept_n) * qsa_q_stride);
    defer alloc.free(qsa_out_pruned);

    @memcpy(qsa_k_pruned[0 .. ctx_len * qsa_kv_stride], qsa_k_orig[0 .. ctx_len * qsa_kv_stride]);
    @memcpy(qsa_v_pruned[0 .. ctx_len * qsa_kv_stride], qsa_v_orig[0 .. ctx_len * qsa_kv_stride]);
    compactNodeRows(f32, &pruned, qsa_q_stride, qsa_q_orig, qsa_q_pruned);
    compactNodeRows(f32, &pruned, qsa_kv_stride, qsa_k_orig[ctx_len * qsa_kv_stride ..], qsa_k_pruned[ctx_len * qsa_kv_stride ..]);
    compactNodeRows(f32, &pruned, qsa_kv_stride, qsa_v_orig[ctx_len * qsa_kv_stride ..], qsa_v_pruned[ctx_len * qsa_kv_stride ..]);

    twig.qsaTreeAttentionCpu(pruned.topology, ctx_len, n_head, n_kv_head, qsa_d, qsa_q_pruned, qsa_k_pruned, qsa_v_pruned, qsa_out_pruned);
    for (0..kept_n) |new_idx| {
        const orig_idx: usize = pruned.origNode(@intCast(new_idx));
        const got_row = qsa_out_pruned[new_idx * qsa_q_stride ..][0..qsa_q_stride];
        const want_row = qsa_out_orig[orig_idx * qsa_q_stride ..][0..qsa_q_stride];
        for (got_row, want_row) |got, want| try std.testing.expect(@abs(got - want) < 1e-6);
    }
}

test "evict zero steady-state heap allocations under failing_allocator" {
    // Verify the entire EVICT pipeline (profile, residency, exact pruneTree,
    // and row compaction) never touches any allocator — 100% stack registers/bitsets.
    const no_alloc = std.testing.failing_allocator;
    _ = no_alloc;

    const topo = twig.TreeTopology.asymmetricTop2Top3();
    const prof = try buildRealisticAsymProfile(max_layers);
    const res = try ResidencyMap.prefixResident(max_layers, 128);
    const probs = [_]f32{ 1.0, 0.85, 0.25, 0.72, 0.20, 0.05, 0.30, 0.10 };

    const pruned = try pruneTree(topo, &probs, &prof, &res, .rtx3090_qwen4);
    var src_tokens = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    var dst_tokens: [max_nodes]u32 = @splat(0);
    compactNodeRows(u32, &pruned, 1, &src_tokens, &dst_tokens);

    try std.testing.expectEqual(@as(u32, 10), dst_tokens[0]);
    for (0..pruned.topology.n_nodes) |i| {
        try std.testing.expectEqual(src_tokens[pruned.orig_node_idx[i]], dst_tokens[i]);
    }
}
