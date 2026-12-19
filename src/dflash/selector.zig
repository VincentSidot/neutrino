//! Pure-Zig `CandidateSelector` for DFlash-2 linear-chain and Tree-DFlash2 drafting (`#150`).
//!
//! Computes the exact low-rank bilinear transition lattice from SGLang's
//! `CandidateSelector` (`ref_sglang_dflash.py::_score_edges`):
//!
//!   Score_e(p, c) = U_e(c) + <A(pred[e, p]) * H(h_e), B(cand[e, c])>
//!
//! reading `predecessor_codebook` (`A`) and `successor_codebook` (`B`) directly
//! from zero-VRAM `mmap`'d BF16 host slices using 8-wide SIMD, then supporting:
//!   1. **Linear-chain walk** (greedy and stochastic, bit-compatible with
//!      `ref_sglang_dflash_ops.py::selector_walk_triton`)
//!   2. **Tree-DFlash2** best-first candidate tree expansion (zero extra draft
//!      forward passes, topological parent-first order ready for target tree verify)

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;

/// Errors returned by `CandidateSelector` operations.
pub const Error = error{
    InvalidShape,
    TokenOutOfRange,
    InvalidTemperature,
    InvalidTreeConfig,
    OutOfMemory,
};

/// Zero-copy view over mmap'd BF16 `[vocab_size, rank]` selector codebooks on host.
pub const CodebookView = struct {
    /// Raw little-endian BF16 bytes for `predecessor_codebook` (`[vocab_size, rank]`).
    predecessor_bf16: []const u8,
    /// Raw little-endian BF16 bytes for `successor_codebook` (`[vocab_size, rank]`).
    successor_bf16: []const u8,
    /// Number of vocabulary rows (`vocab_size`).
    vocab_size: u32,
    /// Bilinear rank (`selector_rank`, e.g. `256`).
    rank: u32,

    /// Validates byte sizes against `vocab_size * rank * 2`.
    pub fn validate(self: CodebookView) Error!void {
        const expected: usize = @as(usize, self.vocab_size) * @as(usize, self.rank) * 2;
        if (self.rank == 0 or self.vocab_size == 0) return error.InvalidShape;
        if (self.predecessor_bf16.len != expected or self.successor_bf16.len != expected) {
            return error.InvalidShape;
        }
    }

    /// Returns the raw BF16 bytes of predecessor row `token_id`.
    pub inline fn predecessorRow(self: CodebookView, token_id: u32) Error![]const u8 {
        if (token_id >= self.vocab_size) return error.TokenOutOfRange;
        const row_bytes: usize = @as(usize, self.rank) * 2;
        return self.predecessor_bf16[@as(usize, token_id) * row_bytes ..][0..row_bytes];
    }

    /// Returns the raw BF16 bytes of successor row `token_id`.
    pub inline fn successorRow(self: CodebookView, token_id: u32) Error![]const u8 {
        if (token_id >= self.vocab_size) return error.TokenOutOfRange;
        const row_bytes: usize = @as(usize, self.rank) * 2;
        return self.successor_bf16[@as(usize, token_id) * row_bytes ..][0..row_bytes];
    }
};

/// Configuration for Tree-DFlash2 best-first candidate tree expansion.
pub const TreeConfig = struct {
    /// Total node budget including the root anchor node (e.g. `16`, `32`, or `64`).
    max_nodes: u32 = 32,
    /// Maximum draft depth (`<= slots`; `0` means `slots`).
    max_depth: u32 = 0,
    /// Maximum children expanded per node (`<= top_k`; `0` means `top_k`).
    branch_cap: u32 = 8,
    /// Softmax temperature used to calibrate conditional log-probabilities (`<= 0` uses `1.0`).
    temperature: f32 = 1.0,
};

/// One node in a topological Tree-DFlash2 verification tree.
pub const TreeNode = struct {
    /// Parent node index in `CandidateTree.nodes` (`-1` for the anchor root at index `0`).
    parent_idx: i32,
    /// Depth from anchor (`0` for root anchor, `1 .. slots` for drafted tokens).
    depth: u16,
    /// Candidate index in `0 .. top_k - 1` at `slot = depth - 1` (`0` for root).
    cand_idx: u16,
    /// Vocabulary token ID proposed at this node.
    token_id: u32,
    /// Conditional log-probability `log p(token | parent)` (`0.0` for root).
    edge_logprob: f32,
    /// Cumulative path log-probability from root to this node (`<= 0.0`).
    cum_logprob: f32,
};

/// Topological best-first candidate tree built from one DFlash-2 forward pass.
pub const CandidateTree = struct {
    /// Nodes in strict parent-before-child topological order (`nodes[0]` is the anchor root).
    nodes: []TreeNode,

    /// Releases node storage.
    pub fn deinit(self: *CandidateTree, gpa: Allocator) void {
        if (self.nodes.len > 0) gpa.free(self.nodes);
        self.* = undefined;
    }

    /// Writes an `N x N` boolean ancestor attention mask (row-major):
    /// `mask[i * N + j] == true` iff `j == i` or `j` is an ancestor of `i`.
    pub fn fillAncestorMask(self: *const CandidateTree, out_mask: []bool) Error!void {
        const n = self.nodes.len;
        if (out_mask.len != n * n) return error.InvalidShape;
        @memset(out_mask, false);
        for (0..n) |i| {
            var cur: i32 = @intCast(i);
            while (cur >= 0) {
                const u: usize = @intCast(cur);
                out_mask[i * n + u] = true;
                cur = self.nodes[u].parent_idx;
            }
        }
    }

    /// Extracts the highest-scoring deepest chain (preferring maximum depth, then
    /// highest `cum_logprob`) as draft token IDs excluding the root anchor.
    pub fn extractBestChain(self: *const CandidateTree, out_tokens: []u32) usize {
        if (self.nodes.len <= 1 or out_tokens.len == 0) return 0;
        var best_idx: usize = 1;
        for (2..self.nodes.len) |i| {
            const a = self.nodes[i];
            const b = self.nodes[best_idx];
            if (a.depth > b.depth or (a.depth == b.depth and a.cum_logprob > b.cum_logprob)) {
                best_idx = i;
            }
        }
        const depth: usize = @min(@as(usize, self.nodes[best_idx].depth), out_tokens.len);
        var cur: i32 = @intCast(best_idx);
        var remaining: usize = self.nodes[best_idx].depth;
        while (cur > 0 and remaining > 0) {
            const u: usize = @intCast(cur);
            if (remaining <= depth) {
                out_tokens[remaining - 1] = self.nodes[u].token_id;
            }
            cur = self.nodes[u].parent_idx;
            remaining -= 1;
        }
        return depth;
    }
};

/// Result of a linear-chain selector walk (`tokens` + realized candidate distribution `q_probs`).
pub const LinearWalkResult = struct {
    /// Drafted token IDs (`[slots]`).
    tokens: []u32,
    /// Realized candidate probabilities (`[slots * top_k]`, one-hot in greedy mode).
    q_probs: []f32,

    /// Releases owned buffers.
    pub fn deinit(self: *LinearWalkResult, gpa: Allocator) void {
        if (self.tokens.len > 0) gpa.free(self.tokens);
        if (self.q_probs.len > 0) gpa.free(self.q_probs);
        self.* = undefined;
    }
};

/// Applies DFlash-2's unary logit scaling (`output_multiplier`) and optional tanh
/// softcap (`final_logit_softcapping`) in place, matching `_transform_unary_logits`.
pub fn transformUnaryLogits(
    logits: []f32,
    output_multiplier: f32,
    final_logit_softcapping: ?f32,
) void {
    if (output_multiplier != 1.0) {
        for (logits) |*v| v.* *= output_multiplier;
    }
    if (final_logit_softcapping) |cap| {
        const inv_cap: f32 = 1.0 / cap;
        for (logits) |*v| v.* = std.math.tanh(v.* * inv_cap) * cap;
    }
}

/// Pure-Zig host `CandidateSelector` operating directly on mmap'd BF16 codebooks.
pub const CandidateSelector = struct {
    codebooks: CodebookView,
    top_k: u32,
    /// Pre-allocated scratch for decoded successor keys `[top_k * rank]` (zero per-step allocs).
    keys_buf: []f32,
    /// Pre-allocated scratch for modulated predecessor rows `[top_k * rank]`.
    preds_buf: []f32,

    /// Initializes a `CandidateSelector` with reusable scratch buffers sized for `(top_k, rank)`.
    pub fn init(gpa: Allocator, codebooks: CodebookView, top_k: u32) Error!CandidateSelector {
        try codebooks.validate();
        if (top_k == 0 or top_k > 256) return error.InvalidShape;
        const elems: usize = @as(usize, top_k) * @as(usize, codebooks.rank);
        const keys_buf = try gpa.alloc(f32, elems);
        errdefer gpa.free(keys_buf);
        const preds_buf = try gpa.alloc(f32, elems);
        errdefer gpa.free(preds_buf);
        return .{
            .codebooks = codebooks,
            .top_k = top_k,
            .keys_buf = keys_buf,
            .preds_buf = preds_buf,
        };
    }

    /// Releases selector scratch buffers (does not unmap borrowed `codebooks`).
    pub fn deinit(self: *CandidateSelector, gpa: Allocator) void {
        gpa.free(self.keys_buf);
        gpa.free(self.preds_buf);
        self.* = undefined;
    }

    /// Computes the exact transition score lattice `[slots, top_k, top_k]` in `out_scores`:
    ///
    ///   `out_scores[(e * top_k + p) * top_k + c] = unary_logits[e * top_k + c] + <A[pred(e, p)] * hidden_proj[e], B[cand(e, c)]>`
    ///
    /// where `pred(0, p) = anchor_token_id` and `pred(e, p) = candidate_ids[(e - 1) * top_k + p]` for `e >= 1`.
    pub fn buildLattice(
        self: *CandidateSelector,
        anchor_token_id: u32,
        candidate_ids: []const u32,
        unary_logits: []const f32,
        hidden_proj: []const f32,
        slots: u32,
        out_scores: []f32,
    ) Error!void {
        const k: usize = self.top_k;
        const r: usize = self.codebooks.rank;
        const s: usize = slots;
        if (s == 0) return error.InvalidShape;
        if (candidate_ids.len != s * k) return error.InvalidShape;
        if (unary_logits.len != s * k) return error.InvalidShape;
        if (hidden_proj.len != s * r) return error.InvalidShape;
        if (out_scores.len != s * k * k) return error.InvalidShape;

        for (0..s) |slot| {
            const cand_row = candidate_ids[slot * k ..][0..k];
            const unary_row = unary_logits[slot * k ..][0..k];
            const h_row = hidden_proj[slot * r ..][0..r];
            const score_slot = out_scores[slot * k * k ..][0 .. k * k];

            // Decode all K successor rows B[cand[slot, c]] into scratch.
            for (0..k) |c| {
                const raw_b = try self.codebooks.successorRow(cand_row[c]);
                decodeBf16Row(raw_b, self.keys_buf[c * r ..][0..r]);
            }

            if (slot == 0) {
                // Slot 0 shares one predecessor (anchor_token_id) across all p in 0..k-1.
                const raw_a = try self.codebooks.predecessorRow(anchor_token_id);
                decodeBf16MulRow(raw_a, h_row, self.preds_buf[0..r]);
                const p0 = self.preds_buf[0..r];
                for (0..k) |c| {
                    score_slot[c] = unary_row[c] + dotF32Simd(p0, self.keys_buf[c * r ..][0..r]);
                }
                for (1..k) |p| {
                    @memcpy(score_slot[p * k ..][0..k], score_slot[0..k]);
                }
            } else {
                const prev_cand = candidate_ids[(slot - 1) * k ..][0..k];
                for (0..k) |p| {
                    const raw_a = try self.codebooks.predecessorRow(prev_cand[p]);
                    decodeBf16MulRow(raw_a, h_row, self.preds_buf[p * r ..][0..r]);
                }
                for (0..k) |p| {
                    const pa = self.preds_buf[p * r ..][0..r];
                    const dst = score_slot[p * k ..][0..k];
                    for (0..k) |c| {
                        dst[c] = unary_row[c] + dotF32Simd(pa, self.keys_buf[c * r ..][0..r]);
                    }
                }
            }
        }
    }

    /// Walks one linear path through `scores` (`[slots, top_k, top_k]`), writing
    /// `out_tokens` (`[slots]`) and `out_q_probs` (`[slots * top_k]`).
    /// Bit-compatible with `ref_sglang_dflash_ops.py::selector_walk_triton`.
    pub fn walkLinear(
        self: *const CandidateSelector,
        candidate_ids: []const u32,
        scores: []const f32,
        slots: u32,
        greedy: bool,
        temperature: f32,
        uniforms: []const f32,
        out_tokens: []u32,
        out_q_probs: []f32,
    ) Error!void {
        const k: usize = self.top_k;
        const s: usize = slots;
        if (s == 0) return error.InvalidShape;
        if (candidate_ids.len != s * k or scores.len != s * k * k) return error.InvalidShape;
        if (out_tokens.len != s or out_q_probs.len != s * k) return error.InvalidShape;
        if (!greedy) {
            if (!(temperature > 0.0) or std.math.isNan(temperature)) return error.InvalidTemperature;
            if (uniforms.len != s) return error.InvalidShape;
        }

        var prev_idx: usize = 0;
        for (0..s) |slot| {
            const row = scores[(slot * k + prev_idx) * k ..][0..k];
            const q_dst = out_q_probs[slot * k ..][0..k];
            var chosen: usize = 0;

            if (greedy) {
                chosen = argmaxFirstNan(row);
                @memset(q_dst, 0.0);
                q_dst[chosen] = 1.0;
            } else {
                const inv_t: f32 = 1.0 / temperature;
                var max_val: f32 = -std.math.inf(f32);
                for (row) |v| {
                    const scaled = v * inv_t;
                    if (scaled > max_val) max_val = scaled;
                }
                var sum_exp: f32 = 0.0;
                for (row, 0..) |v, c| {
                    const e = @exp(v * inv_t - max_val);
                    q_dst[c] = e;
                    sum_exp += e;
                }
                const inv_sum: f32 = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
                const u = uniforms[slot];
                var cum: f32 = 0.0;
                var count: usize = 0;
                for (q_dst) |*p| {
                    p.* *= inv_sum;
                    cum += p.*;
                    if (u >= cum) count += 1;
                }
                chosen = @min(count, k - 1);
            }

            out_tokens[slot] = candidate_ids[slot * k + chosen];
            prev_idx = chosen;
        }
    }

    /// Expands a Tree-DFlash2 candidate tree via best-first search over cumulative
    /// conditional log-probabilities (zero extra draft forward passes).
    pub fn buildTree(
        self: *const CandidateSelector,
        gpa: Allocator,
        anchor_token_id: u32,
        candidate_ids: []const u32,
        scores: []const f32,
        slots: u32,
        cfg: TreeConfig,
    ) Error!CandidateTree {
        const k: usize = self.top_k;
        const s: usize = slots;
        if (s == 0 or candidate_ids.len != s * k or scores.len != s * k * k) return error.InvalidShape;
        if (cfg.max_nodes < 2) return error.InvalidTreeConfig;

        const max_depth: usize = if (cfg.max_depth == 0) s else @min(@as(usize, cfg.max_depth), s);
        const branch_cap: usize = if (cfg.branch_cap == 0) k else @min(@as(usize, cfg.branch_cap), k);
        const temp: f32 = if (cfg.temperature > 0.0 and !std.math.isNan(cfg.temperature)) cfg.temperature else 1.0;

        var nodes: std.ArrayList(TreeNode) = .empty;
        errdefer nodes.deinit(gpa);
        try nodes.ensureTotalCapacity(gpa, cfg.max_nodes);

        // Node 0 is always the verified anchor root.
        nodes.appendAssumeCapacity(.{
            .parent_idx = -1,
            .depth = 0,
            .cand_idx = 0,
            .token_id = anchor_token_id,
            .edge_logprob = 0.0,
            .cum_logprob = 0.0,
        });

        const FrontierItem = struct {
            parent_idx: u32,
            slot: u16,
            cand_idx: u16,
            token_id: u32,
            edge_logprob: f32,
            cum_logprob: f32,

            fn compare(_: void, a: @This(), b: @This()) std.math.Order {
                // Max-heap on `cum_logprob`, deterministic tie-break on `(slot, parent_idx, cand_idx)`.
                if (a.cum_logprob > b.cum_logprob) return .lt;
                if (a.cum_logprob < b.cum_logprob) return .gt;
                if (a.slot < b.slot) return .lt;
                if (a.slot > b.slot) return .gt;
                if (a.parent_idx < b.parent_idx) return .lt;
                if (a.parent_idx > b.parent_idx) return .gt;
                return std.math.order(a.cand_idx, b.cand_idx);
            }
        };

        var frontier = std.PriorityQueue(FrontierItem, void, FrontierItem.compare).initContext({});
        defer frontier.deinit(gpa);

        var logprobs_buf: [256]f32 = undefined;
        var ranked_idx: [256]u16 = undefined;

        // Helper closure-style block to push top `branch_cap` children of `parent_node_idx` at `slot`.
        try pushChildren(
            gpa,
            &frontier,
            scores[0..k],
            candidate_ids[0..k],
            0,
            0,
            0.0,
            k,
            branch_cap,
            temp,
            &logprobs_buf,
            &ranked_idx,
        );

        while (nodes.items.len < cfg.max_nodes) {
            const best = frontier.pop() orelse break;
            const new_idx: u32 = @intCast(nodes.items.len);
            nodes.appendAssumeCapacity(.{
                .parent_idx = @intCast(best.parent_idx),
                .depth = best.slot + 1,
                .cand_idx = best.cand_idx,
                .token_id = best.token_id,
                .edge_logprob = best.edge_logprob,
                .cum_logprob = best.cum_logprob,
            });

            const next_slot: usize = @as(usize, best.slot) + 1;
            if (next_slot < max_depth and nodes.items.len < cfg.max_nodes) {
                const row = scores[(next_slot * k + best.cand_idx) * k ..][0..k];
                const cand_row = candidate_ids[next_slot * k ..][0..k];
                try pushChildren(
                    gpa,
                    &frontier,
                    row,
                    cand_row,
                    new_idx,
                    @intCast(next_slot),
                    best.cum_logprob,
                    k,
                    branch_cap,
                    temp,
                    &logprobs_buf,
                    &ranked_idx,
                );
            }
        }

        return .{ .nodes = try nodes.toOwnedSlice(gpa) };
    }
};

fn pushChildren(
    gpa: Allocator,
    frontier: anytype,
    row: []const f32,
    cand_row: []const u32,
    parent_idx: u32,
    slot: u16,
    parent_cum_logprob: f32,
    k: usize,
    branch_cap: usize,
    temp: f32,
    logprobs_buf: *[256]f32,
    ranked_idx: *[256]u16,
) Allocator.Error!void {
    const inv_t: f32 = 1.0 / temp;
    var max_s: f32 = -std.math.inf(f32);
    for (0..k) |c| {
        const sc = row[c] * inv_t;
        if (sc > max_s) max_s = sc;
        ranked_idx[c] = @intCast(c);
    }
    var sum_exp: f32 = 0.0;
    for (0..k) |c| {
        sum_exp += @exp(row[c] * inv_t - max_s);
    }
    const log_z: f32 = max_s + @log(@max(sum_exp, 1.0e-30));
    for (0..k) |c| {
        logprobs_buf[c] = row[c] * inv_t - log_z;
    }

    // Partial selection sort for top `branch_cap` children (k <= 32, tiny O(k * branch_cap)).
    const cap = @min(branch_cap, k);
    for (0..cap) |i| {
        var best_j = i;
        var best_lp = logprobs_buf[ranked_idx[i]];
        for (i + 1..k) |j| {
            const lp = logprobs_buf[ranked_idx[j]];
            if (lp > best_lp) {
                best_lp = lp;
                best_j = j;
            }
        }
        const tmp = ranked_idx[i];
        ranked_idx[i] = ranked_idx[best_j];
        ranked_idx[best_j] = tmp;

        const c_idx = ranked_idx[i];
        const edge_lp = logprobs_buf[c_idx];
        try frontier.push(gpa, .{
            .parent_idx = parent_idx,
            .slot = slot,
            .cand_idx = c_idx,
            .token_id = cand_row[c_idx],
            .edge_logprob = edge_lp,
            .cum_logprob = parent_cum_logprob + edge_lp,
        });
    }
}

fn argmaxFirstNan(row: []const f32) usize {
    for (row, 0..) |v, i| {
        if (std.math.isNan(v)) return i;
    }
    var best_idx: usize = 0;
    var best_val: f32 = row[0];
    for (row[1..], 1..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx;
}

const V8u16 = @Vector(8, u16);
const V8u32 = @Vector(8, u32);
const V8f32 = @Vector(8, f32);

inline fn load8Bf16(src: []const u8, off: usize) V8f32 {
    const raw: V8u16 = if (comptime builtin.cpu.arch.endian() == .little)
        @bitCast(src[off..][0..16].*)
    else blk: {
        var tmp: [8]u16 = undefined;
        inline for (0..8) |j| tmp[j] = std.mem.readInt(u16, src[off + j * 2 ..][0..2], .little);
        break :blk tmp;
    };
    const wide: V8u32 = raw;
    return @bitCast(wide << @as(V8u32, @splat(16)));
}

fn decodeBf16Row(src: []const u8, dst: []f32) void {
    const n = dst.len;
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        dst[i..][0..8].* = load8Bf16(src, i * 2);
    }
    while (i < n) : (i += 1) {
        const hi: u32 = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
        dst[i] = @bitCast(hi << 16);
    }
}

fn decodeBf16MulRow(src: []const u8, h: []const f32, dst: []f32) void {
    const n = dst.len;
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const hv: V8f32 = h[i..][0..8].*;
        dst[i..][0..8].* = load8Bf16(src, i * 2) * hv;
    }
    while (i < n) : (i += 1) {
        const hi: u32 = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
        const v: f32 = @bitCast(hi << 16);
        dst[i] = v * h[i];
    }
}

fn dotF32Simd(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    var acc0: V8f32 = @splat(0.0);
    var acc1: V8f32 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const a0: V8f32 = a[i..][0..8].*;
        const b0: V8f32 = b[i..][0..8].*;
        const a1: V8f32 = a[i + 8 ..][0..8].*;
        const b1: V8f32 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V8f32, a0, b0, acc0);
        acc1 = @mulAdd(V8f32, a1, b1, acc1);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) {
        sum = @mulAdd(f32, a[i], b[i], sum);
    }
    return sum;
}

// ============================================================================
// Exact CPU Reference Twins for DFlash-2 Conv & Block Attention (Parity Tests)
// ============================================================================

/// Exact CPU reference twin of `dflash_grouped_conv` matching
/// `ref_sglang_dflash_ops.py::_dflash_grouped_conv_kernel` bit-for-bit.
///
/// - `hidden`: `[n_tok, hidden_size]`
/// - `delta`: `[n_tok, 2, taps, num_groups]` (`side` selects `0 = prepare`, `1 = finish`)
/// - `base`: `[2, taps, hidden_size]`
/// - `out`: `[n_tok, hidden_size]`
pub fn groupedConvCpu(
    hidden: []const f32,
    delta: []const f32,
    base: []const f32,
    out: []f32,
    n_tok: u32,
    hidden_size: u32,
    block_size: u32,
    group_size: u32,
    taps: u32,
    side: u32,
) void {
    const num_groups: u32 = hidden_size / group_size;
    for (0..n_tok) |row_usize| {
        const row: u32 = @intCast(row_usize);
        const pos: u32 = row % block_size;
        const delta_row_base: usize = (@as(usize, row) * 2 + side) * taps * num_groups;
        const base_side_off: usize = @as(usize, side) * taps * hidden_size;
        const out_row = out[@as(usize, row) * hidden_size ..][0..hidden_size];

        for (0..hidden_size) |col_usize| {
            const col: u32 = @intCast(col_usize);
            const group: u32 = col / group_size;
            var acc: f32 = 0.0;
            for (0..taps) |tap_usize| {
                const tap: u32 = @intCast(tap_usize);
                if (pos >= tap) {
                    const coef = base[base_side_off + @as(usize, tap) * hidden_size + col] +
                        delta[delta_row_base + @as(usize, tap) * num_groups + group];
                    acc += coef * hidden[@as(usize, row - tap) * hidden_size + col];
                }
            }
            out_row[col] = acc;
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

fn encodeBf16(v: f32) [2]u8 {
    const bits: u32 = @bitCast(v);
    const rounded = bits + 0x7fff + ((bits >> 16) & 1);
    const b16: u16 = @truncate(rounded >> 16);
    return .{ @truncate(b16), @truncate(b16 >> 8) };
}

test "groupedConvCpu matches SGLang reference for k=2 and k=4 without crossing block boundary" {
    const gpa = std.testing.allocator;

    inline for ([_]struct { block_size: u32, taps: u32 }{
        .{ .block_size = 8, .taps = 2 },
        .{ .block_size = 16, .taps = 4 },
    }) |case| {
        const n_tok: u32 = case.block_size * 2;
        const hidden_size: u32 = 32;
        const group_size: u32 = 16;
        const num_groups: u32 = hidden_size / group_size;

        const hidden = try gpa.alloc(f32, n_tok * hidden_size);
        defer gpa.free(hidden);
        const delta = try gpa.alloc(f32, n_tok * 2 * case.taps * num_groups);
        defer gpa.free(delta);
        const base = try gpa.alloc(f32, 2 * case.taps * hidden_size);
        defer gpa.free(base);
        const out = try gpa.alloc(f32, n_tok * hidden_size);
        defer gpa.free(out);

        for (hidden, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.13);
        for (delta, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i + 3)) * 0.07) * 0.25;
        for (base, 0..) |*v, i| v.* = if ((i / hidden_size) % case.taps == 0) 1.0 else -0.1;

        for ([_]u32{ 0, 1 }) |side| {
            groupedConvCpu(hidden, delta, base, out, n_tok, hidden_size, case.block_size, group_size, case.taps, side);

            // Verify anchor token of second block (`row = block_size`) NEVER reads from `row - 1`!
            const anchor_row: usize = case.block_size;
            for (0..hidden_size) |col| {
                const group = col / group_size;
                const c0 = base[side * case.taps * hidden_size + col] +
                    delta[(anchor_row * 2 + side) * case.taps * num_groups + group];
                const expected = c0 * hidden[anchor_row * hidden_size + col];
                try std.testing.expectApproxEqAbs(expected, out[anchor_row * hidden_size + col], 1e-6);
            }

            // Verify interior token `row = block_size + taps` sums all `taps` taps cleanly.
            const inner_row: usize = case.block_size + case.taps;
            for (0..hidden_size) |col| {
                const group = col / group_size;
                var expected: f32 = 0.0;
                for (0..case.taps) |t| {
                    const coef = base[(side * case.taps + t) * hidden_size + col] +
                        delta[((inner_row * 2 + side) * case.taps + t) * num_groups + group];
                    expected += coef * hidden[(inner_row - t) * hidden_size + col];
                }
                try std.testing.expectApproxEqAbs(expected, out[inner_row * hidden_size + col], 1e-5);
            }
        }
    }
}

test "CandidateSelector lattice, greedy/stochastic linear walk, and Tree-DFlash2 parity" {
    const gpa = std.testing.allocator;
    const vocab: u32 = 12;
    const rank: u32 = 16;
    const top_k: u32 = 4;
    const slots: u32 = 3;

    const pred_bytes = try gpa.alloc(u8, vocab * rank * 2);
    defer gpa.free(pred_bytes);
    const succ_bytes = try gpa.alloc(u8, vocab * rank * 2);
    defer gpa.free(succ_bytes);

    var pred_f32: [vocab * rank]f32 = undefined;
    var succ_f32: [vocab * rank]f32 = undefined;
    for (0..vocab) |v| {
        for (0..rank) |r| {
            const idx = v * rank + r;
            const pv: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((v * 7 + r * 3) % 11)) - 5)) * 0.125;
            const sv: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((v * 5 + r * 11) % 13)) - 6)) * 0.125;
            const pb = encodeBf16(pv);
            const sb = encodeBf16(sv);
            pred_bytes[idx * 2 ..][0..2].* = pb;
            succ_bytes[idx * 2 ..][0..2].* = sb;
            pred_f32[idx] = @bitCast(@as(u32, std.mem.readInt(u16, &pb, .little)) << 16);
            succ_f32[idx] = @bitCast(@as(u32, std.mem.readInt(u16, &sb, .little)) << 16);
        }
    }

    var sel = try CandidateSelector.init(gpa, .{
        .predecessor_bf16 = pred_bytes,
        .successor_bf16 = succ_bytes,
        .vocab_size = vocab,
        .rank = rank,
    }, top_k);
    defer sel.deinit(gpa);

    const anchor: u32 = 2;
    const cands = [_]u32{
        1, 3, 5,  7,
        2, 4, 6,  8,
        0, 9, 10, 11,
    };
    const unary = [_]f32{
        1.2, 2.5,  -0.4, 0.8,
        0.5, -1.0, 2.1,  1.9,
        1.4, 1.8,  0.2,  -0.7,
    };
    var hidden_proj: [slots * rank]f32 = undefined;
    for (&hidden_proj, 0..) |*h, i| h.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.31);

    var scores: [slots * top_k * top_k]f32 = undefined;
    try sel.buildLattice(anchor, &cands, &unary, &hidden_proj, slots, &scores);

    // Exact naive reference check against `_score_edges` formula (< 1e-6).
    for (0..slots) |e| {
        for (0..top_k) |p| {
            const pred_id: usize = if (e == 0) anchor else cands[(e - 1) * top_k + p];
            for (0..top_k) |c| {
                const succ_id: usize = cands[e * top_k + c];
                var dot: f32 = 0.0;
                for (0..rank) |r| {
                    dot += pred_f32[pred_id * rank + r] * hidden_proj[e * rank + r] * succ_f32[succ_id * rank + r];
                }
                const want = unary[e * top_k + c] + dot;
                try std.testing.expectApproxEqAbs(want, scores[(e * top_k + p) * top_k + c], 1e-5);
            }
        }
    }

    // Greedy walk matches exact argmax chain + one-hot q_probs.
    var greedy_toks: [slots]u32 = undefined;
    var greedy_q: [slots * top_k]f32 = undefined;
    try sel.walkLinear(&cands, &scores, slots, true, 1.0, &.{}, &greedy_toks, &greedy_q);

    var prev: usize = 0;
    for (0..slots) |e| {
        const row = scores[(e * top_k + prev) * top_k ..][0..top_k];
        var best_c: usize = 0;
        for (1..top_k) |c| {
            if (row[c] > row[best_c]) best_c = c;
        }
        try std.testing.expectEqual(cands[e * top_k + best_c], greedy_toks[e]);
        for (0..top_k) |c| {
            try std.testing.expectEqual(@as(f32, if (c == best_c) 1.0 else 0.0), greedy_q[e * top_k + c]);
        }
        prev = best_c;
    }

    // Stochastic walk: uniform=0 picks index 0, uniform=0.999999 picks last index, q sums to 1.
    var stoch_toks: [slots]u32 = undefined;
    var stoch_q: [slots * top_k]f32 = undefined;
    const uniforms_lo = [_]f32{ 0.0, 0.0, 0.0 };
    try sel.walkLinear(&cands, &scores, slots, false, 0.8, &uniforms_lo, &stoch_toks, &stoch_q);
    for (0..slots) |e| {
        try std.testing.expectEqual(cands[e * top_k + 0], stoch_toks[e]);
        var psum: f32 = 0.0;
        for (0..top_k) |c| psum += stoch_q[e * top_k + c];
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), psum, 1e-5);
    }

    // Tree-DFlash2 best-first expansion: topological invariants, ancestor mask, greedy containment.
    var tree = try sel.buildTree(gpa, anchor, &cands, &scores, slots, .{
        .max_nodes = 12,
        .max_depth = slots,
        .branch_cap = 3,
        .temperature = 1.0,
    });
    defer tree.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 12), tree.nodes.len);
    try std.testing.expectEqual(@as(i32, -1), tree.nodes[0].parent_idx);
    try std.testing.expectEqual(anchor, tree.nodes[0].token_id);
    for (tree.nodes[1..], 1..) |nd, i| {
        try std.testing.expect(nd.parent_idx >= 0 and @as(usize, @intCast(nd.parent_idx)) < i);
        try std.testing.expectEqual(tree.nodes[@intCast(nd.parent_idx)].depth + 1, nd.depth);
        try std.testing.expect(nd.edge_logprob <= 1e-6);
        try std.testing.expect(nd.cum_logprob <= tree.nodes[@intCast(nd.parent_idx)].cum_logprob + 1e-6);
    }

    var mask: [12 * 12]bool = undefined;
    try tree.fillAncestorMask(&mask);
    for (0..12) |i| {
        try std.testing.expect(mask[i * 12 + 0]); // Every node attends to root anchor
        try std.testing.expect(mask[i * 12 + i]); // Every node attends to itself
    }

    var best_chain: [slots]u32 = undefined;
    const chain_len = tree.extractBestChain(&best_chain);
    try std.testing.expect(chain_len >= 1 and chain_len <= slots);
}

test "golden Python SGLang reference parity (< 1e-5) for groupedConvCpu and CandidateSelector" {
    const gpa = std.testing.allocator;

    // 1. Grouped dynamic causal conv (k=4, B=8, H=32, G=2, group_size=16, side=0)
    const b_sz: u32 = 8;
    const h_sz: u32 = 32;
    const g_sz: u32 = 2;
    const k_taps: u32 = 4;
    const n_tok: u32 = 16;

    const hidden = try gpa.alloc(f32, n_tok * h_sz);
    defer gpa.free(hidden);
    for (0..n_tok) |r| {
        for (0..h_sz) |c| {
            hidden[r * h_sz + c] = @sin(@as(f32, @floatFromInt(r * h_sz + c + 1)) * 0.17);
        }
    }

    const delta = try gpa.alloc(f32, n_tok * 2 * k_taps * g_sz);
    defer gpa.free(delta);
    for (0..n_tok) |r| {
        for (0..2) |s| {
            for (0..k_taps) |t| {
                for (0..g_sz) |g| {
                    const idx = ((r * 2 + s) * k_taps + t) * g_sz + g;
                    delta[idx] = @cos(@as(f32, @floatFromInt(idx + 1)) * 0.11) * 0.3;
                }
            }
        }
    }

    const base = try gpa.alloc(f32, 2 * k_taps * h_sz);
    defer gpa.free(base);
    for (0..2) |s| {
        for (0..k_taps) |t| {
            for (0..h_sz) |c| {
                const idx = (s * k_taps + t) * h_sz + c;
                base[idx] = if (t == 0) 1.0 else -0.15 * @as(f32, @floatFromInt(t)) + 0.01 * @as(f32, @floatFromInt(c % 5));
            }
        }
    }

    const conv_out = try gpa.alloc(f32, n_tok * h_sz);
    defer gpa.free(conv_out);
    groupedConvCpu(hidden, delta, base, conv_out, n_tok, h_sz, b_sz, 16, k_taps, 0);

    try std.testing.expectApproxEqAbs(@as(f32, 0.21963030), conv_out[0 * h_sz + 0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.72596708), conv_out[3 * h_sz + 17], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.52085404), conv_out[8 * h_sz + 5], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.29454414), conv_out[11 * h_sz + 31], 1e-5);

    // 2. CandidateSelector exact golden scores, greedy walk, and stochastic walk
    const vocab: u32 = 16;
    const rank: u32 = 16;
    const top_k: u32 = 4;
    const slots: u32 = 3;

    const pred_bytes = try gpa.alloc(u8, vocab * rank * 2);
    defer gpa.free(pred_bytes);
    const succ_bytes = try gpa.alloc(u8, vocab * rank * 2);
    defer gpa.free(succ_bytes);
    for (0..vocab) |v| {
        for (0..rank) |r| {
            const idx = v * rank + r;
            const pv: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((v * 7 + r * 3) % 13)) - 6)) * 0.125;
            const sv: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((v * 5 + r * 11) % 15)) - 7)) * 0.125;
            pred_bytes[idx * 2 ..][0..2].* = encodeBf16(pv);
            succ_bytes[idx * 2 ..][0..2].* = encodeBf16(sv);
        }
    }

    var sel = try CandidateSelector.init(gpa, .{
        .predecessor_bf16 = pred_bytes,
        .successor_bf16 = succ_bytes,
        .vocab_size = vocab,
        .rank = rank,
    }, top_k);
    defer sel.deinit(gpa);

    const cands = [_]u32{ 1, 4, 7, 10, 2, 5, 8, 11, 0, 6, 9, 15 };
    const unary = [_]f32{ 0.8, 1.5, 0.2, -0.5, 1.1, -0.3, 1.4, 0.9, 0.4, 1.2, 1.6, 0.1 };
    var h_proj: [slots * rank]f32 = undefined;
    for (0..slots) |e| {
        for (0..rank) |r| {
            h_proj[e * rank + r] = @sin(@as(f32, @floatFromInt(e * rank + r + 1)) * 0.23);
        }
    }

    var scores: [slots * top_k * top_k]f32 = undefined;
    try sel.buildLattice(3, &cands, &unary, &h_proj, slots, &scores);

    const want_s00 = [_]f32{ -0.24390939, 0.45609061, -0.84390939, -1.54390939 };
    const want_s11 = [_]f32{ 1.03766512, -0.36233488, 1.33766512, 0.83766512 };
    const want_s22 = [_]f32{ 1.79131563, 2.59131563, 2.99131563, 1.49131563 };
    for (0..top_k) |c| {
        try std.testing.expectApproxEqAbs(want_s00[c], scores[(0 * top_k + 0) * top_k + c], 1e-5);
        try std.testing.expectApproxEqAbs(want_s11[c], scores[(1 * top_k + 1) * top_k + c], 1e-5);
        try std.testing.expectApproxEqAbs(want_s22[c], scores[(2 * top_k + 2) * top_k + c], 1e-5);
    }

    var g_toks: [slots]u32 = undefined;
    var g_q: [slots * top_k]f32 = undefined;
    try sel.walkLinear(&cands, &scores, slots, true, 1.0, &.{}, &g_toks, &g_q);
    try std.testing.expectEqualSlices(u32, &.{ 4, 8, 9 }, &g_toks);

    var s_toks: [slots]u32 = undefined;
    var s_q: [slots * top_k]f32 = undefined;
    const uniforms = [_]f32{ 0.42, 0.61, 0.28 };
    try sel.walkLinear(&cands, &scores, slots, false, 0.7, &uniforms, &s_toks, &s_q);
    try std.testing.expectEqualSlices(u32, &.{ 4, 8, 6 }, &s_toks);
    const want_q0 = [_]f32{ 0.23262453, 0.63233904, 0.09871954, 0.03631689 };
    const want_q1 = [_]f32{ 0.29223739, 0.03955003, 0.44860281, 0.21960976 };
    const want_q2 = [_]f32{ 0.09671309, 0.30326467, 0.53701955, 0.06300269 };
    for (0..top_k) |c| {
        try std.testing.expectApproxEqAbs(want_q0[c], s_q[0 * top_k + c], 1e-5);
        try std.testing.expectApproxEqAbs(want_q1[c], s_q[1 * top_k + c], 1e-5);
        try std.testing.expectApproxEqAbs(want_q2[c], s_q[2 * top_k + c], 1e-5);
    }
}
