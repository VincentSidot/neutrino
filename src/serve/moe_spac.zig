//! MoE-SpAc: Speculative MTP Activation-Utility Prefetch & Eviction (`#100`, arXiv:2603.09983).
//!
//! Uses speculative drafting (Qwen4's native `blk.40` MTP draft tokens `d_1..d_K`)
//! as an **active lookahead sensor** for `ElasticExpertPool` memory management:
//! 1. `TokenExpertTable`: fixed-capacity, 4-way set-associative hot table recording
//!    per-`(token_id, layer)` exponentially decayed empirical expert activation
//!    probabilities `P(expert e active at layer l | token_id)` with zero steady-state
//!    heap allocations.
//! 2. `SpecUtilityEstimator`: unifies asynchronous PCIe prefetch prioritization and
//!    eviction shielding under one training-free activation-utility model:
//!    - `prefetchUtility(l, e) = spec_prob(l, e) * miss_cost_us + hist_utility_weight * hist_freq(l, e)`
//!    - `evictionScore(l, e)   = hist_score(l, e) + spec_shield_weight * spec_prob(l, e)`
//!    - Bandwidth-aware admission gate so speculative traffic never crowds out real
//!      demand misses on `copy_stream`.
//! 3. `SpacStats`: tracks speculative prefetches queued, `W`-step window hits vs wasted
//!    prefetches (`precision = hits / (hits + wasted)`), gated candidates, and eviction shields.
//!
//! 100 % lossless & bit-exact: MoE-SpAc only changes *which* experts are resident in VRAM
//! versus the Zero-Copy pinned host mirror — never drops or modifies expert outputs.

const std = @import("std");

/// Sentinel marking an empty expert entry in `TokenExpertTable`.
pub const empty_expert: u16 = std.math.maxInt(u16);

/// Runtime configuration for MoE-SpAc (`#100`).
pub const SpacConfig = struct {
    /// Master enable switch (default `false` unless `.moe_spac` policy or `enableSpac` is set).
    enabled: bool = false,
    /// Estimated cold PCIe Gen3 x16 Zero-Copy miss latency in microseconds
    /// (`~134 us` per `1.625 MiB` Qwen4 expert on RTX 3090).
    miss_cost_us: f32 = 134.0,
    /// Eviction shield weight applied to `spec_prob(l, e)` inside `evictionScore`.
    /// Higher values shield resident experts predicted by upcoming drafts more strongly.
    spec_shield_weight: f32 = 16.0,
    /// Weight of normalized historical access frequency inside `prefetchUtility`.
    hist_utility_weight: f32 = 1.0,
    /// Minimum `prefetchUtility(l, e)` required to admit a speculative H2D prefetch.
    admission_thresh: f32 = 20.0,
    /// Minimum speculative activation probability `spec_prob(l, e)` required for prefetch.
    min_spec_prob: f32 = 0.05,
    /// Maximum speculative prefetches queued per lookahead step.
    max_spec_prefetch_per_step: u8 = 6,
    /// Inflight copy ceiling for speculative prefetches (out of `max_inflight = 16`),
    /// leaving headroom for urgent real demand misses.
    max_inflight_for_spec: u8 = 12,
    /// Verification window `W` (in decode steps): a speculatively prefetched expert routed
    /// within the next `W` steps counts as a hit; otherwise it expires as wasted.
    hit_window_steps: u8 = 4,
    /// Exponential decay factor applied to `(token_id, layer)` counts on re-observation.
    decay: f32 = 0.90,
    /// Minimum observations of a token before its profile emits draft predictions.
    min_token_obs: u16 = 1,

    /// Standard enabled configuration tuned for RTX 3090 PCIe Gen3 x16 Elastic VRAM.
    pub const default_enabled: SpacConfig = .{
        .enabled = true,
    };

    /// Aggressive low-VRAM preset (`<= 25 %` resident) with higher prefetch throughput
    /// and stronger eviction shielding.
    pub const low_vram: SpacConfig = .{
        .enabled = true,
        .spec_shield_weight = 24.0,
        .admission_thresh = 16.0,
        .max_spec_prefetch_per_step = 8,
        .max_inflight_for_spec = 13,
        .hit_window_steps = 5,
    };
};

/// Cumulative MoE-SpAc telemetry (`#100`).
pub const SpacStats = struct {
    /// Total cold experts queued for asynchronous speculative prefetch.
    spec_prefetches_queued: u64 = 0,
    /// Speculatively prefetched experts actually routed within the next `W` decode steps.
    spec_prefetch_hits: u64 = 0,
    /// Speculatively prefetched experts whose `W`-step window expired without being routed.
    spec_prefetch_wasted: u64 = 0,
    /// Eviction decisions where speculative shielding protected a resident expert that
    /// pure historical frequency would have evicted.
    eviction_shields: u64 = 0,
    /// Speculative prefetch candidates skipped by the bandwidth/threshold admission gate.
    spec_prefetches_gated: u64 = 0,
    /// Number of MTP draft lookahead updates processed.
    lookahead_calls: u64 = 0,

    /// Speculative prefetch precision `hits / (hits + wasted)` in `[0.0, 1.0]`.
    pub fn precision(self: SpacStats) f64 {
        const denom = self.spec_prefetch_hits + self.spec_prefetch_wasted;
        if (denom == 0) return 0.0;
        return @as(f64, @floatFromInt(self.spec_prefetch_hits)) / @as(f64, @floatFromInt(denom));
    }

    /// Resets all telemetry counters to zero.
    pub fn reset(self: *SpacStats) void {
        self.* = .{};
    }
};

/// Ranked speculative expert prefetch candidate produced by `predictDraftExperts`.
pub const PrefetchCandidate = struct {
    /// MoE layer index (`0 .. n_layers - 1`).
    layer: u16,
    /// Expert index within `layer` (`0 .. n_experts - 1`).
    expert: u16,
    /// Combined speculative activation probability across `d_1 .. d_K` in `[0.0, 1.0]`.
    spec_prob: f32,
    /// Ranked utility score `prefetchUtility(layer, expert)`.
    expected_utility: f32,

    /// Flattened `(layer, expert)` key matching `ElasticExpertPool` indexing.
    pub inline fn key(self: PrefetchCandidate, comptime n_experts: usize) u32 {
        return @as(u32, self.layer) * @as(u32, @intCast(n_experts)) + @as(u32, self.expert);
    }
};

/// Compact fixed-capacity, 4-way set-associative hot table recording per-`(token_id, layer)`
/// exponentially decayed empirical expert activation profiles with zero steady-state heap
/// allocations (`#100`).
pub fn TokenExpertTableFor(
    comptime n_layers_val: usize,
    comptime n_experts_val: usize,
    comptime num_sets_val: usize,
    comptime ways_val: usize,
    comptime per_layer_cap_val: usize,
) type {
    comptime {
        std.debug.assert(n_layers_val >= 1);
        std.debug.assert(n_experts_val >= 1 and n_experts_val < empty_expert);
        std.debug.assert(num_sets_val >= 1 and (num_sets_val & (num_sets_val - 1)) == 0);
        std.debug.assert(ways_val >= 1);
        std.debug.assert(per_layer_cap_val >= 1);
    }

    const total_slots: usize = num_sets_val * ways_val;
    const set_mask: usize = num_sets_val - 1;

    return struct {
        const Self = @This();

        /// Number of MoE layers tracked.
        pub const n_layers: usize = n_layers_val;
        /// Number of experts per layer.
        pub const n_experts: usize = n_experts_val;
        /// Total distinct hot `token_id` entries held simultaneously.
        pub const capacity: usize = total_slots;
        /// Maximum tracked heavy-hitter experts per `(token_id, layer)`.
        pub const per_layer_cap: usize = per_layer_cap_val;

        /// Single `(expert, decayed_count)` heavy-hitter entry (`4 B`, L2-cache friendly).
        pub const ExpertEntry = struct {
            expert: u16 = empty_expert,
            weight: f16 = 0.0,
        };

        /// Per-token multi-layer activation profile.
        pub const TokenSlot = struct {
            valid: bool = false,
            token_id: u32 = 0,
            last_step: u64 = 0,
            obs_count: u16 = 0,
            /// Exponentially decayed observation denominator per layer so
            /// `P(e | token, l) = clamp(weight / layer_mass[l], 0, 1)`.
            layer_mass: [n_layers_val]f16 = @splat(0.0),
            entries: [n_layers_val][per_layer_cap_val]ExpertEntry = @splat(@splat(.{})),

            /// Empirical conditional activation probability `P(e | token, layer)` in `[0, 1]`.
            pub inline fn probOf(self: *const TokenSlot, layer: usize, entry_idx: usize) f32 {
                const mass: f32 = @floatCast(self.layer_mass[layer]);
                if (mass <= 1e-6) return 0.0;
                const w: f32 = @floatCast(self.entries[layer][entry_idx].weight);
                return std.math.clamp(w / mass, 0.0, 1.0);
            }
        };

        slots: [total_slots]TokenSlot = @splat(.{}),
        clock: u64 = 0,
        evictions: u64 = 0,

        /// Clears all learned token-to-expert profiles.
        pub fn reset(self: *Self) void {
            self.* = .{};
        }

        inline fn setIndex(token_id: u32) usize {
            // Fibonacci multiplicative hash spreads sequential token IDs cleanly across sets.
            const h: u32 = (token_id *% 0x9e37_79b1) >> 16;
            return @as(usize, h ^ token_id) & set_mask;
        }

        /// O(`ways`) read-only lookup for `token_id`.
        pub fn lookup(self: *const Self, token_id: u32) ?*const TokenSlot {
            const base = setIndex(token_id) * ways_val;
            for (0..ways_val) |w| {
                const s = &self.slots[base + w];
                if (s.valid and s.token_id == token_id) return s;
            }
            return null;
        }

        fn lookupOrAlloc(self: *Self, token_id: u32) *TokenSlot {
            const base = setIndex(token_id) * ways_val;
            var free_idx: ?usize = null;
            var oldest_idx: usize = base;
            var oldest_tick: u64 = std.math.maxInt(u64);

            for (0..ways_val) |w| {
                const idx = base + w;
                const s = &self.slots[idx];
                if (s.valid) {
                    if (s.token_id == token_id) return s;
                    if (s.last_step < oldest_tick) {
                        oldest_tick = s.last_step;
                        oldest_idx = idx;
                    }
                } else if (free_idx == null) {
                    free_idx = idx;
                }
            }

            const dst_idx = free_idx orelse blk: {
                self.evictions += 1;
                break :blk oldest_idx;
            };
            self.slots[dst_idx] = .{
                .valid = true,
                .token_id = token_id,
                .last_step = self.clock,
                .obs_count = 0,
            };
            return &self.slots[dst_idx];
        }

        /// Records the routed experts observed at `(token_id, layer)` with exponential
        /// decay `decay` (in `(0, 1]`). Zero heap allocations.
        pub fn observeStep(
            self: *Self,
            token_id: u32,
            layer: usize,
            routed_experts: []const u32,
            decay: f32,
        ) void {
            if (layer >= n_layers_val or routed_experts.len == 0) return;
            self.clock += 1;
            const slot = self.lookupOrAlloc(token_id);
            slot.last_step = self.clock;
            if (layer == 0 or slot.obs_count == 0) {
                slot.obs_count = slot.obs_count +| 1;
            }

            const d = std.math.clamp(decay, 0.05, 1.0);
            const old_mass: f32 = @floatCast(slot.layer_mass[layer]);
            const new_mass = old_mass * d + 1.0;
            slot.layer_mass[layer] = @floatCast(@min(new_mass, 32768.0));

            // Exponentially decay existing heavy-hitter entries in this layer bucket.
            const bucket = &slot.entries[layer];
            for (bucket) |*ent| {
                if (ent.expert != empty_expert) {
                    const nw = @as(f32, @floatCast(ent.weight)) * d;
                    if (nw < 1e-4) {
                        ent.* = .{};
                    } else {
                        ent.weight = @floatCast(nw);
                    }
                }
            }

            // Increment or insert each routed expert (Space-Saving replacement when full).
            for (routed_experts) |raw_exp| {
                if (raw_exp >= n_experts_val) continue;
                const exp_u16: u16 = @intCast(raw_exp);
                var matched = false;
                var empty_idx: ?usize = null;
                var min_idx: usize = 0;
                var min_w: f32 = std.math.inf(f32);

                for (bucket, 0..) |*ent, idx| {
                    if (ent.expert == exp_u16) {
                        const nw = @as(f32, @floatCast(ent.weight)) + 1.0;
                        ent.weight = @floatCast(@min(nw, new_mass));
                        matched = true;
                        break;
                    }
                    if (ent.expert == empty_expert) {
                        if (empty_idx == null) empty_idx = idx;
                    } else {
                        const w: f32 = @floatCast(ent.weight);
                        if (w < min_w) {
                            min_w = w;
                            min_idx = idx;
                        }
                    }
                }

                if (!matched) {
                    if (empty_idx) |ei| {
                        bucket[ei] = .{ .expert = exp_u16, .weight = @floatCast(@as(f32, 1.0)) };
                    } else if (1.0 >= min_w) {
                        bucket[min_idx] = .{ .expert = exp_u16, .weight = @floatCast(@as(f32, 1.0)) };
                    }
                }
            }
        }

        /// Predicts top-ranked `(layer, expert, expected_utility)` candidates from
        /// upcoming speculative `draft_tokens` (`d_1..d_K`) and `draft_probs` (`p_1..p_K`)
        /// using noisy-OR union probability across drafts. Writes descending-utility results
        /// into `out_candidates` and returns the count written. Zero heap allocations.
        pub fn predictDraftExperts(
            self: *const Self,
            draft_tokens: []const u32,
            draft_probs: []const f32,
            miss_cost_us: f32,
            min_token_obs: u16,
            out_candidates: []PrefetchCandidate,
        ) usize {
            if (draft_tokens.len == 0 or out_candidates.len == 0) return 0;

            // Fixed stack open-addressed merge map (`1024` entries = 8 KiB) for multi-draft noisy-OR.
            const merge_cap: usize = 1024;
            const merge_mask: usize = merge_cap - 1;
            const MergeEntry = struct {
                key: u32 = std.math.maxInt(u32),
                prob: f32 = 0.0,
            };
            var merged: [merge_cap]MergeEntry = @splat(.{});
            var used_indices: [merge_cap]u16 = undefined;
            var used_len: usize = 0;

            for (draft_tokens, 0..) |tok_id, di| {
                const p_draft: f32 = if (di < draft_probs.len) std.math.clamp(draft_probs[di], 0.0, 1.0) else 1.0;
                if (p_draft <= 0.0) continue;
                const slot = self.lookup(tok_id) orelse continue;
                if (slot.obs_count < min_token_obs) continue;

                for (0..n_layers_val) |l| {
                    const mass: f32 = @floatCast(slot.layer_mass[l]);
                    if (mass <= 1e-6) continue;
                    const inv_mass = 1.0 / mass;
                    for (slot.entries[l]) |ent| {
                        if (ent.expert == empty_expert) continue;
                        const cond_p = std.math.clamp(@as(f32, @floatCast(ent.weight)) * inv_mass, 0.0, 1.0);
                        const contrib = p_draft * cond_p;
                        if (contrib <= 1e-5) continue;

                        const flat_key: u32 = @intCast(l * n_experts_val + ent.expert);
                        var pos: usize = @as(usize, (flat_key *% 0x9e37_79b1) >> 22) & merge_mask;
                        var probes: usize = 0;
                        while (probes < merge_cap) : (probes += 1) {
                            const m = &merged[pos];
                            if (m.key == std.math.maxInt(u32)) {
                                m.key = flat_key;
                                m.prob = contrib;
                                if (used_len < merge_cap) {
                                    used_indices[used_len] = @intCast(pos);
                                    used_len += 1;
                                }
                                break;
                            }
                            if (m.key == flat_key) {
                                // Noisy-OR union across multiple draft positions.
                                m.prob = m.prob + contrib - m.prob * contrib;
                                break;
                            }
                            pos = (pos + 1) & merge_mask;
                        }
                    }
                }
            }

            var out_len: usize = 0;
            for (used_indices[0..used_len]) |idx| {
                const m = merged[idx];
                const cand: PrefetchCandidate = .{
                    .layer = @intCast(m.key / n_experts_val),
                    .expert = @intCast(m.key % n_experts_val),
                    .spec_prob = m.prob,
                    .expected_utility = m.prob * miss_cost_us,
                };
                out_len = insertRankedCandidate(out_candidates, out_len, cand);
            }
            return out_len;
        }
    };
}

/// Inserts `cand` into `out[0..len]` maintaining descending `expected_utility` order,
/// returning the updated length (`<= out.len`).
pub fn insertRankedCandidate(
    out: []PrefetchCandidate,
    len: usize,
    cand: PrefetchCandidate,
) usize {
    if (out.len == 0) return 0;
    if (len == out.len and cand.expected_utility <= out[len - 1].expected_utility) {
        return len;
    }
    var insert_at: usize = len;
    if (insert_at == out.len) insert_at = out.len - 1;
    while (insert_at > 0 and cand.expected_utility > out[insert_at - 1].expected_utility) {
        out[insert_at] = out[insert_at - 1];
        insert_at -= 1;
    }
    out[insert_at] = cand;
    return @min(len + 1, out.len);
}

/// Training-free Speculative Activation-Utility Estimator unifying asynchronous prefetch
/// prioritization, eviction shielding, bandwidth-aware admission gating, and `W`-step
/// precision telemetry (`#100`).
pub fn SpecUtilityEstimatorFor(
    comptime n_layers_val: usize,
    comptime n_experts_val: usize,
    comptime num_sets_val: usize,
    comptime ways_val: usize,
    comptime per_layer_cap_val: usize,
) type {
    const total_exp: usize = n_layers_val * n_experts_val;
    const mask_words: usize = (n_experts_val + 63) / 64;
    const max_active_spec: usize = @min(total_exp, n_layers_val * per_layer_cap_val * 4);
    const max_pending: usize = 64;

    return struct {
        const Self = @This();

        /// Specialized `TokenExpertTable` backing this estimator.
        pub const Table = TokenExpertTableFor(
            n_layers_val,
            n_experts_val,
            num_sets_val,
            ways_val,
            per_layer_cap_val,
        );

        const PendingPrefetch = struct {
            active: bool = false,
            expert_key: u32 = 0,
            expire_step: u64 = 0,
        };

        cfg: SpacConfig = .{},
        stats: SpacStats = .{},
        table: Table = .{},

        // Generation-stamped O(1) speculative probability map for upcoming draft window.
        spec_prob: [total_exp]f32 = @splat(0.0),
        spec_gen: [total_exp]u32 = @splat(0),
        current_gen: u32 = 0,
        active_keys: [max_active_spec]u32 = @splat(0),
        active_len: usize = 0,
        layer_has_spec: [n_layers_val]bool = @splat(false),

        // Fixed-capacity `W`-step hit/waste tracker with O(1) bitset lookup on real accesses.
        step_idx: u64 = 0,
        pending: [max_pending]PendingPrefetch = @splat(.{}),
        pending_mask: [n_layers_val][mask_words]u64 = @splat(@splat(0)),
        active_pending: u32 = 0,

        /// Resets learned token profiles, active lookahead state, pending window, and stats.
        pub fn reset(self: *Self) void {
            const saved_cfg = self.cfg;
            self.* = .{ .cfg = saved_cfg };
        }

        /// Updates configuration; clears stale lookahead if disabled.
        pub fn setConfig(self: *Self, cfg: SpacConfig) void {
            self.cfg = cfg;
            if (!cfg.enabled) {
                self.clearLookahead();
            }
        }

        /// Clears active speculative probabilities without discarding learned token profiles.
        pub fn clearLookahead(self: *Self) void {
            self.bumpGeneration();
            self.active_len = 0;
            @memset(&self.layer_has_spec, false);
        }

        /// Feeds observed routed experts for `(token_id, layer)` into `TokenExpertTable`.
        pub fn observeStep(self: *Self, token_id: u32, layer: usize, routed_experts: []const u32) void {
            self.table.observeStep(token_id, layer, routed_experts, self.cfg.decay);
        }

        /// O(1) lookup of current speculative activation probability `spec_prob(layer, expert)`.
        pub inline fn specProb(self: *const Self, layer: usize, expert: usize) f32 {
            if (self.current_gen == 0 or layer >= n_layers_val or expert >= n_experts_val) return 0.0;
            const key = layer * n_experts_val + expert;
            return if (self.spec_gen[key] == self.current_gen) self.spec_prob[key] else 0.0;
        }

        /// O(1) fast-path check whether `layer` has any active speculative predictions.
        pub inline fn layerHasSpec(self: *const Self, layer: usize) bool {
            return layer < n_layers_val and self.layer_has_spec[layer];
        }

        /// Speculative prefetch utility score:
        /// `prefetchUtility(l, e) = spec_prob(l, e) * miss_cost_us + hist_utility_weight * hist_freq(l, e)`.
        pub inline fn prefetchUtility(self: *const Self, layer: usize, expert: usize, hist_freq: f32) f32 {
            return self.specProb(layer, expert) * self.cfg.miss_cost_us +
                self.cfg.hist_utility_weight * hist_freq;
        }

        /// Unified eviction protection score:
        /// `evictionScore(l, e) = hist_score(l, e) + spec_shield_weight * spec_prob(l, e)`.
        pub inline fn evictionScore(self: *const Self, layer: usize, expert: usize, hist_score: f32) f32 {
            return hist_score + self.cfg.spec_shield_weight * self.specProb(layer, expert);
        }

        /// Bandwidth-aware admission gate: returns true iff a speculative prefetch may be
        /// queued without crowding out real demand misses on `copy_stream`.
        pub inline fn canIssueSpecPrefetch(
            self: *const Self,
            spec_prob_val: f32,
            utility: f32,
            inflight_active: usize,
            spec_queued_this_step: usize,
        ) bool {
            if (!self.cfg.enabled) return false;
            if (inflight_active >= self.cfg.max_inflight_for_spec) return false;
            if (spec_queued_this_step >= self.cfg.max_spec_prefetch_per_step) return false;
            if (spec_prob_val < self.cfg.min_spec_prob) return false;
            return utility >= self.cfg.admission_thresh;
        }

        /// Updates the O(1) `spec_prob` map from upcoming MTP `draft_tokens` (`d_1..d_K`)
        /// and `draft_probs` (`p_1..p_K`), and writes top-ranked cold candidates sorted by
        /// descending `prefetchUtility` into `out_candidates`. Zero heap allocations.
        pub fn predictDraftExperts(
            self: *Self,
            draft_tokens: []const u32,
            draft_probs: []const f32,
            scores: ?[]const f32,
            layer_weights: ?[]const f32,
            resident_map: ?[]const u32,
            invalid_slot: u32,
            out_candidates: []PrefetchCandidate,
        ) usize {
            self.stats.lookahead_calls += 1;
            self.bumpGeneration();
            self.active_len = 0;
            @memset(&self.layer_has_spec, false);

            if (draft_tokens.len == 0) return 0;

            for (draft_tokens, 0..) |tok_id, di| {
                const p_draft: f32 = if (di < draft_probs.len) std.math.clamp(draft_probs[di], 0.0, 1.0) else 1.0;
                if (p_draft <= 0.0) continue;
                const slot = self.table.lookup(tok_id) orelse continue;
                if (slot.obs_count < self.cfg.min_token_obs) continue;

                for (0..n_layers_val) |l| {
                    const mass: f32 = @floatCast(slot.layer_mass[l]);
                    if (mass <= 1e-6) continue;
                    const inv_mass = 1.0 / mass;
                    for (slot.entries[l]) |ent| {
                        if (ent.expert == empty_expert) continue;
                        const cond_p = std.math.clamp(@as(f32, @floatCast(ent.weight)) * inv_mass, 0.0, 1.0);
                        const contrib = p_draft * cond_p;
                        if (contrib <= 1e-5) continue;

                        const key: u32 = @intCast(l * n_experts_val + ent.expert);
                        if (self.spec_gen[key] != self.current_gen) {
                            self.spec_gen[key] = self.current_gen;
                            self.spec_prob[key] = contrib;
                            self.layer_has_spec[l] = true;
                            if (self.active_len < max_active_spec) {
                                self.active_keys[self.active_len] = key;
                                self.active_len += 1;
                            }
                        } else {
                            const prev = self.spec_prob[key];
                            self.spec_prob[key] = prev + contrib - prev * contrib;
                        }
                    }
                }
            }

            if (out_candidates.len == 0) return 0;

            var out_len: usize = 0;
            for (self.active_keys[0..self.active_len]) |key| {
                if (resident_map) |rmap| {
                    if (rmap[key] != invalid_slot) continue;
                }
                const l = key / n_experts_val;
                const e = key % n_experts_val;
                const sp = self.spec_prob[key];
                const hist_freq: f32 = if (scores) |sc| blk: {
                    const lw: f32 = if (layer_weights) |lws| @max(lws[l], 1e-12) else 1.0;
                    break :blk sc[key] / lw;
                } else 0.0;
                const util = sp * self.cfg.miss_cost_us + self.cfg.hist_utility_weight * hist_freq;
                const cand: PrefetchCandidate = .{
                    .layer = @intCast(l),
                    .expert = @intCast(e),
                    .spec_prob = sp,
                    .expected_utility = util,
                };
                out_len = insertRankedCandidate(out_candidates, out_len, cand);
            }
            return out_len;
        }

        /// Selects an eviction victim from `res_words` in `layer` by minimizing
        /// `evictionScore(l, e, hist_score)`. Credits `eviction_shields` whenever a resident
        /// expert that pure historical frequency would have evicted is protected by its
        /// speculative activation probability.
        pub fn selectShieldedVictim(
            self: *Self,
            layer: usize,
            res_words: []const u64,
            scores: []const f32,
            layer_weight: f32,
        ) ?u32 {
            const base = layer * n_experts_val;
            const inv_lw: f32 = 1.0 / @max(layer_weight, 1e-12);

            var unshielded_v: ?u32 = null;
            var min_hist: f32 = std.math.inf(f32);
            var shielded_v: ?u32 = null;
            var min_eff: f32 = std.math.inf(f32);

            for (res_words, 0..) |word_in, wi| {
                var w = word_in;
                const word_base = wi << 6;
                while (w != 0) : (w &= w - 1) {
                    const e = word_base + @ctz(w);
                    if (e >= n_experts_val) break;
                    const k: u32 = @intCast(base + e);
                    const hist = scores[k] * inv_lw;
                    if (hist < min_hist) {
                        min_hist = hist;
                        unshielded_v = k;
                    }
                    const eff = self.evictionScore(layer, e, hist);
                    if (eff < min_eff) {
                        min_eff = eff;
                        shielded_v = k;
                    }
                }
            }

            if (unshielded_v != null and shielded_v != null and unshielded_v.? != shielded_v.?) {
                self.stats.eviction_shields += 1;
            }
            return shielded_v;
        }

        /// Selects a victim for a speculative prefetch candidate `(layer, cand_spec_prob,
        /// cand_hist_freq)`. Refuses eviction (returns `null`) when every resident expert
        /// in `layer` has an `evictionScore` at least as high as the incoming candidate.
        pub fn selectPrefetchVictim(
            self: *Self,
            layer: usize,
            cand_spec_prob: f32,
            cand_hist_freq: f32,
            res_words: []const u64,
            scores: []const f32,
            layer_weight: f32,
        ) ?u32 {
            const cand_eff = cand_hist_freq + self.cfg.spec_shield_weight * cand_spec_prob;
            const base = layer * n_experts_val;
            const inv_lw: f32 = 1.0 / @max(layer_weight, 1e-12);

            var unshielded_v: ?u32 = null;
            var min_hist: f32 = std.math.inf(f32);
            var shielded_v: ?u32 = null;
            var min_eff: f32 = std.math.inf(f32);

            for (res_words, 0..) |word_in, wi| {
                var w = word_in;
                const word_base = wi << 6;
                while (w != 0) : (w &= w - 1) {
                    const e = word_base + @ctz(w);
                    if (e >= n_experts_val) break;
                    const k: u32 = @intCast(base + e);
                    const hist = scores[k] * inv_lw;
                    if (hist < min_hist) {
                        min_hist = hist;
                        unshielded_v = k;
                    }
                    const eff = self.evictionScore(layer, e, hist);
                    if (eff < min_eff) {
                        min_eff = eff;
                        shielded_v = k;
                    }
                }
            }

            const victim = shielded_v orelse return null;
            if (cand_eff <= min_eff) return null;
            if (unshielded_v != null and unshielded_v.? != victim) {
                self.stats.eviction_shields += 1;
            }
            return victim;
        }

        /// Records that `expert_key` was queued for speculative prefetch and arms its
        /// `W`-step hit/waste window.
        pub fn recordPrefetchQueued(self: *Self, expert_key: u32) void {
            self.stats.spec_prefetches_queued += 1;
            const l = expert_key / n_experts_val;
            const e = expert_key % n_experts_val;
            if (l >= n_layers_val or e >= n_experts_val) return;
            const expire = self.step_idx + @max(@as(u64, 1), @as(u64, self.cfg.hit_window_steps));

            // Refresh existing pending entry if already armed.
            if (self.isPendingBit(l, e)) {
                for (&self.pending) |*p| {
                    if (p.active and p.expert_key == expert_key) {
                        p.expire_step = expire;
                        return;
                    }
                }
            }

            // Insert into a free pending slot, or expire the oldest slot if full.
            var free_idx: ?usize = null;
            var oldest_idx: usize = 0;
            var oldest_exp: u64 = std.math.maxInt(u64);
            for (&self.pending, 0..) |*p, idx| {
                if (!p.active) {
                    free_idx = idx;
                    break;
                }
                if (p.expire_step < oldest_exp) {
                    oldest_exp = p.expire_step;
                    oldest_idx = idx;
                }
            }

            const slot_idx = free_idx orelse blk: {
                const old = &self.pending[oldest_idx];
                self.setPendingBit(old.expert_key / n_experts_val, old.expert_key % n_experts_val, false);
                self.stats.spec_prefetch_wasted += 1;
                self.active_pending -|= 1;
                break :blk oldest_idx;
            };
            self.pending[slot_idx] = .{
                .active = true,
                .expert_key = expert_key,
                .expire_step = expire,
            };
            self.setPendingBit(l, e, true);
            self.active_pending += 1;
        }

        /// Tallies a candidate skipped by the bandwidth/threshold admission gate.
        pub inline fn recordPrefetchGated(self: *Self) void {
            self.stats.spec_prefetches_gated += 1;
        }

        /// O(1) bitset check called on every real routed expert access; credits
        /// `spec_prefetch_hits` when a recently prefetched expert is actually used.
        pub inline fn onRealAccess(self: *Self, layer: usize, expert: usize) void {
            if (self.active_pending == 0 or layer >= n_layers_val or expert >= n_experts_val) return;
            if (!self.isPendingBit(layer, expert)) return;
            self.consumePendingHit(layer, expert);
        }

        /// Advances the decode step counter and expires pending speculative prefetches
        /// that were not routed within `hit_window_steps` (`W`).
        pub fn advanceStep(self: *Self) void {
            self.step_idx += 1;
            if (self.active_pending == 0) return;
            for (&self.pending) |*p| {
                if (!p.active) continue;
                if (self.step_idx > p.expire_step) {
                    self.setPendingBit(p.expert_key / n_experts_val, p.expert_key % n_experts_val, false);
                    p.active = false;
                    self.active_pending -|= 1;
                    self.stats.spec_prefetch_wasted += 1;
                }
            }
        }

        fn consumePendingHit(self: *Self, layer: usize, expert: usize) void {
            const key: u32 = @intCast(layer * n_experts_val + expert);
            self.setPendingBit(layer, expert, false);
            for (&self.pending) |*p| {
                if (p.active and p.expert_key == key) {
                    p.active = false;
                    self.active_pending -|= 1;
                    self.stats.spec_prefetch_hits += 1;
                    return;
                }
            }
        }

        inline fn isPendingBit(self: *const Self, layer: usize, expert: usize) bool {
            const word = expert >> 6;
            const bit: u64 = @as(u64, 1) << @as(u6, @intCast(expert & 63));
            return (self.pending_mask[layer][word] & bit) != 0;
        }

        inline fn setPendingBit(self: *Self, layer: usize, expert: usize, val: bool) void {
            const word = expert >> 6;
            const bit: u64 = @as(u64, 1) << @as(u6, @intCast(expert & 63));
            if (val) {
                self.pending_mask[layer][word] |= bit;
            } else {
                self.pending_mask[layer][word] &= ~bit;
            }
        }

        fn bumpGeneration(self: *Self) void {
            self.current_gen +%= 1;
            if (self.current_gen == 0) {
                @memset(&self.spec_gen, 0);
                self.current_gen = 1;
            }
        }
    };
}

// ---- Unit Tests -------------------------------------------------------------

test "TokenExpertTable learns decayed profiles and ranks multi-draft noisy-OR candidates" {
    const Table = TokenExpertTableFor(4, 32, 16, 4, 8);
    var tbl: Table = .{};

    // Token 100 consistently routes experts {2, 7} on layer 0 and {5} on layer 1.
    for (0..6) |_| {
        tbl.observeStep(100, 0, &.{ 2, 7 }, 0.90);
        tbl.observeStep(100, 1, &.{5}, 0.90);
    }
    // Token 200 consistently routes {7, 11} on layer 0 (overlaps expert 7 with token 100!).
    for (0..6) |_| {
        tbl.observeStep(200, 0, &.{ 7, 11 }, 0.90);
    }

    var cands: [8]PrefetchCandidate = undefined;
    const n = tbl.predictDraftExperts(&.{ 100, 200 }, &.{ 0.80, 0.60 }, 134.0, 1, &cands);
    try std.testing.expectEqual(@as(usize, 4), n);

    // Layer 0 expert 7 is predicted by BOTH drafts: noisy-OR = 0.80 + 0.60 - 0.48 = 0.92!
    try std.testing.expectEqual(@as(u16, 0), cands[0].layer);
    try std.testing.expectEqual(@as(u16, 7), cands[0].expert);
    try std.testing.expectApproxEqAbs(@as(f32, 0.92), cands[0].spec_prob, 0.02);
    try std.testing.expectApproxEqAbs(@as(f32, 0.92 * 134.0), cands[0].expected_utility, 3.0);

    // Remaining candidates must be strictly non-increasing in expected_utility.
    for (1..n) |i| {
        try std.testing.expect(cands[i - 1].expected_utility >= cands[i].expected_utility);
    }

    // Verify bounded capacity eviction under many distinct tokens (zero allocations).
    for (0..256) |tid| {
        tbl.observeStep(@intCast(1000 + tid), 0, &.{@intCast(tid % 32)}, 0.90);
    }
    try std.testing.expect(tbl.evictions > 0);
}

test "SpecUtilityEstimator eviction shielding protects resident experts predicted by drafts" {
    const Est = SpecUtilityEstimatorFor(2, 16, 8, 4, 4);
    var est: Est = .{ .cfg = SpacConfig.default_enabled };

    // Train token 42 -> layer 0 expert 1.
    for (0..4) |_| est.observeStep(
        42,
        0,
        &.{1},
    );

    // Resident experts in layer 0: {0, 1, 2, 3}.
    // Historical scores: expert 1 is the coldest (1.0), expert 2 is slightly warmer (2.5),
    // experts 0 and 3 are hot (10.0, 12.0).
    var scores: [32]f32 = @splat(0.0);
    scores[0] = 10.0;
    scores[1] = 1.0;
    scores[2] = 2.5;
    scores[3] = 12.0;
    const res_words = [1]u64{0b1111};

    // Upcoming MTP draft predicts token 42 with p = 0.85 -> expert 1 gets shield boost
    // `16.0 * 0.85 = 13.6`, raising evictionScore(0, 1) to `14.6 > 2.5`!
    var cands: [4]PrefetchCandidate = undefined;
    _ = est.predictDraftExperts(&.{42}, &.{0.85}, &scores, null, null, 0xFFFF_FFFF, &cands);
    try std.testing.expect(est.layerHasSpec(0));
    try std.testing.expect(est.evictionScore(0, 1, 1.0) > est.evictionScore(0, 2, 2.5));

    const victim = est.selectShieldedVictim(0, &res_words, &scores, 1.0).?;
    // Pure historical LFU would have evicted expert 1 (score 1.0); SpAc MUST shield expert 1
    // and evict expert 2 (score 2.5) instead!
    try std.testing.expectEqual(@as(u32, 2), victim);
    try std.testing.expectEqual(@as(u64, 1), est.stats.eviction_shields);
}

test "SpecUtilityEstimator bandwidth gate, inflight cap, and W-step hit/waste precision" {
    const Est = SpecUtilityEstimatorFor(2, 16, 8, 4, 4);
    var est: Est = .{
        .cfg = .{
            .enabled = true,
            .miss_cost_us = 134.0,
            .admission_thresh = 25.0,
            .min_spec_prob = 0.10,
            .max_spec_prefetch_per_step = 3,
            .max_inflight_for_spec = 10,
            .hit_window_steps = 3,
        },
    };

    // Low-utility candidate blocked by admission threshold.
    try std.testing.expect(!est.canIssueSpecPrefetch(0.15, 20.1, 0, 0));
    // Low-probability candidate blocked by min_spec_prob.
    try std.testing.expect(!est.canIssueSpecPrefetch(0.05, 50.0, 0, 0));
    // Valid high-utility candidate admitted when inflight & per-step budgets have room.
    try std.testing.expect(est.canIssueSpecPrefetch(0.50, 67.0, 4, 1));
    // Blocked when inflight queue is saturated (>= max_inflight_for_spec = 10).
    try std.testing.expect(!est.canIssueSpecPrefetch(0.95, 130.0, 10, 0));
    // Blocked when per-step speculative prefetch budget is exhausted (>= 3).
    try std.testing.expect(!est.canIssueSpecPrefetch(0.95, 130.0, 2, 3));

    // W-step hit/waste accounting:
    // Queue expert 5 (layer 0) and expert 9 (layer 0) at step 0 (expire at step 3).
    est.recordPrefetchQueued(5);
    est.recordPrefetchQueued(9);
    try std.testing.expectEqual(@as(u64, 2), est.stats.spec_prefetches_queued);

    // Step 1: expert 5 is actually routed -> HIT!
    est.advanceStep();
    est.onRealAccess(0, 5);
    try std.testing.expectEqual(@as(u64, 1), est.stats.spec_prefetch_hits);
    try std.testing.expectEqual(@as(u64, 0), est.stats.spec_prefetch_wasted);

    // Steps 2, 3, 4: expert 9 is never routed -> expires as WASTED after step 3!
    est.advanceStep();
    est.advanceStep();
    try std.testing.expectEqual(@as(u64, 0), est.stats.spec_prefetch_wasted);
    est.advanceStep();
    try std.testing.expectEqual(@as(u64, 1), est.stats.spec_prefetch_wasted);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), est.stats.precision(), 1e-9);
}

test "MoE-SpAc outperforms LRU and W-TinyLFU on Zipfian + draft-lookahead trace at 50% and 25% capacity" {
    const n_layers: usize = 4;
    const n_experts: usize = 32;
    const top_k: usize = 4;
    const total_exp: usize = n_layers * n_experts;
    const invalid: u32 = 0xFFFF_FFFF;

    const Est = SpecUtilityEstimatorFor(n_layers, n_experts, 32, 4, top_k);

    const SimPolicy = enum { lru, wtinylfu, moe_spac };
    const SimResult = struct {
        hit_rate: f64,
        cold_misses: u64,
        spac_stats: SpacStats,
    };

    // Deterministic synthetic Zipfian + context-switched token workload:
    // 48 distinct tokens; each token activates 2 global Zipfian hot experts + 2 token-specific
    // specialist experts per layer. With draft lookahead `K = 2` (85% accurate MTP drafts),
    // MoE-SpAc stages cold specialist experts BEFORE the token executes, eliminating cold misses!
    const num_steps: usize = 600;
    const num_tokens: u32 = 48;

    const token_experts = struct {
        fn fill(tok: u32, layer: usize, out: *[top_k]u32) void {
            // 2 Zipfian globally popular experts (0..5) + 2 token-specific specialists across 6..31.
            out[0] = @intCast((tok + layer) % 4);
            out[1] = @intCast(2 + ((tok * 3 + layer) % 4));
            const spec_a = 6 + ((tok * 7 + layer * 5) % (n_experts - 6));
            var spec_b = 6 + ((tok * 11 + layer * 9 + 3) % (n_experts - 6));
            if (spec_b == spec_a) spec_b = 6 + ((spec_b - 6 + 1) % (n_experts - 6));
            out[2] = @intCast(spec_a);
            out[3] = @intCast(spec_b);
        }
    };

    // Generate deterministic repeating-regime token sequence (models structured code/text).
    var seq: [num_steps + 4]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x50AC_2026);
    const rand = rng.random();
    var phase_tok: u32 = 0;
    for (0..seq.len) |s| {
        if (s % 40 == 0) phase_tok = @intCast((s / 40 * 7) % num_tokens);
        // Local working set of 12 tokens within each phase, drawn non-uniformly.
        const r = rand.intRangeLessThan(u32, 0, 100);
        const offset: u32 = if (r < 45) (r % 4) else if (r < 80) (4 + (r % 4)) else (8 + (r % 4));
        seq[s] = (phase_tok + offset) % num_tokens;
    }

    const run_sim = struct {
        fn run(pol: SimPolicy, cap_per_layer: usize, token_seq: []const u32) SimResult {
            var prng = std.Random.DefaultPrng.init(0xBEEF_100);
            const rgen = prng.random();

            var resident: [total_exp]u32 = @splat(invalid);
            var res_mask: [n_layers][1]u64 = @splat(.{0});
            var win_mask: [n_layers][1]u64 = @splat(.{0});
            var scores: [total_exp]f32 = @splat(0.0);
            var last_used: [total_exp]u64 = @splat(0);
            var layer_weight: [n_layers]f32 = @splat(1.0);
            var tick: u64 = 0;

            // Initialize resident experts `0 .. cap_per_layer - 1` per layer.
            for (0..n_layers) |l| {
                for (0..cap_per_layer) |e| {
                    resident[l * n_experts + e] = @intCast(e);
                    res_mask[l][0] |= @as(u64, 1) << @as(u6, @intCast(e));
                }
            }

            // 1-step quarantine inflight queue (mirrors ElasticExpertPool's real async copy_stream).
            const Inflight = struct { active: bool = false, ready_step: usize = 0, key: u32 = 0 };
            var inflight: [16]Inflight = @splat(.{});

            var est: Est = .{
                .cfg = .{
                    .enabled = (pol == .moe_spac),
                    .miss_cost_us = 134.0,
                    .spec_shield_weight = 20.0,
                    .admission_thresh = 16.0,
                    .max_spec_prefetch_per_step = 8,
                    .max_inflight_for_spec = 12,
                    .hit_window_steps = 4,
                    .decay = 0.90,
                },
            };

            var hits: u64 = 0;
            var misses: u64 = 0;
            const warmup_steps: usize = 120;

            for (0..num_steps) |step| {
                // 1. Finalize ready async promotions before evaluating this step's token.
                for (&inflight) |*inf| {
                    if (inf.active and step >= inf.ready_step) {
                        const l = inf.key / n_experts;
                        const e = inf.key % n_experts;
                        resident[inf.key] = 1;
                        res_mask[l][0] |= @as(u64, 1) << @as(u6, @intCast(e));
                        inf.active = false;
                    }
                }

                if (pol == .moe_spac) est.advanceStep();

                const tok = token_seq[step];
                var queued_demand: usize = 0;

                for (0..n_layers) |l| {
                    layer_weight[l] *= (1.0 / 0.992);
                    var routed: [top_k]u32 = undefined;
                    token_experts.fill(tok, l, &routed);

                    for (routed) |exp| {
                        const key: u32 = @intCast(l * n_experts + exp);
                        tick += 1;
                        scores[key] += layer_weight[l];
                        last_used[key] = tick;
                        if (pol == .moe_spac) est.onRealAccess(l, exp);

                        if (resident[key] != invalid) {
                            if (step >= warmup_steps) hits += 1;
                            continue;
                        }
                        if (step >= warmup_steps) misses += 1;

                        // Demand miss promotion (if inflight slot free and not already inflight).
                        var dup = false;
                        var free_slot: ?*Inflight = null;
                        for (&inflight) |*inf| {
                            if (inf.active and inf.key == key) dup = true;
                            if (!inf.active and free_slot == null) free_slot = inf;
                        }
                        if (dup or free_slot == null or queued_demand >= 6) continue;

                        const victim = blk: {
                            const base = l * n_experts;
                            switch (pol) {
                                .lru => {
                                    var bv: ?u32 = null;
                                    var oldest: u64 = std.math.maxInt(u64);
                                    var w = res_mask[l][0];
                                    while (w != 0) : (w &= w - 1) {
                                        const e = @ctz(w);
                                        const k: u32 = @intCast(base + e);
                                        if (last_used[k] < oldest) {
                                            oldest = last_used[k];
                                            bv = k;
                                        }
                                    }
                                    break :blk bv;
                                },
                                .wtinylfu => {
                                    var w_win = res_mask[l][0] & win_mask[l][0];
                                    var w_main = res_mask[l][0] & ~win_mask[l][0];
                                    var old_w: ?u32 = null;
                                    var old_t: u64 = std.math.maxInt(u64);
                                    while (w_win != 0) : (w_win &= w_win - 1) {
                                        const e = @ctz(w_win);
                                        const k: u32 = @intCast(base + e);
                                        if (last_used[k] < old_t) {
                                            old_t = last_used[k];
                                            old_w = k;
                                        }
                                    }
                                    var cold_m: ?u32 = null;
                                    var cold_s: f32 = std.math.inf(f32);
                                    while (w_main != 0) : (w_main &= w_main - 1) {
                                        const e = @ctz(w_main);
                                        const k: u32 = @intCast(base + e);
                                        if (scores[k] < cold_s) {
                                            cold_s = scores[k];
                                            cold_m = k;
                                        }
                                    }
                                    const win_cnt = @popCount(res_mask[l][0] & win_mask[l][0]);
                                    const target_w = @max(@as(usize, 1), cap_per_layer / 5);
                                    if (win_cnt >= target_w and old_w != null) {
                                        if (cold_m) |mv| {
                                            if (scores[old_w.?] > cold_s) {
                                                win_mask[l][0] &= ~(@as(u64, 1) << @as(u6, @intCast(old_w.? - base)));
                                                break :blk mv;
                                            }
                                        }
                                        break :blk old_w;
                                    }
                                    break :blk cold_m orelse old_w;
                                },
                                .moe_spac => {
                                    break :blk est.selectShieldedVictim(l, &res_mask[l], &scores, layer_weight[l]);
                                },
                            }
                        };

                        if (victim) |v| {
                            const ve = v % n_experts;
                            resident[v] = invalid;
                            res_mask[l][0] &= ~(@as(u64, 1) << @as(u6, @intCast(ve)));
                            win_mask[l][0] &= ~(@as(u64, 1) << @as(u6, @intCast(ve)));
                            win_mask[l][0] |= @as(u64, 1) << @as(u6, @intCast(exp));
                            free_slot.?.* = .{ .active = true, .ready_step = step + 2, .key = key };
                            queued_demand += 1;
                        }
                    }

                    if (pol == .moe_spac) {
                        est.observeStep(tok, l, &routed);
                    }
                }

                // 2. MoE-SpAc MTP speculative lookahead for `step + 2` and `step + 3`
                //    (realistic 2-step lead time so 1-step quarantine + async DMA lands before execution!).
                if (pol == .moe_spac and step + 3 < token_seq.len) {
                    const d1 = if (rgen.intRangeLessThan(u32, 0, 100) < 85) token_seq[step + 2] else rgen.intRangeLessThan(u32, 0, num_tokens);
                    const d2 = if (rgen.intRangeLessThan(u32, 0, 100) < 75) token_seq[step + 3] else rgen.intRangeLessThan(u32, 0, num_tokens);
                    var cands: [16]PrefetchCandidate = undefined;
                    const n_cands = est.predictDraftExperts(
                        &.{ d1, d2 },
                        &.{ 0.85, 0.70 },
                        &scores,
                        &layer_weight,
                        &resident,
                        invalid,
                        &cands,
                    );

                    var inflight_active: usize = 0;
                    for (inflight) |inf| {
                        if (inf.active) inflight_active += 1;
                    }
                    var spec_queued: usize = 0;
                    for (cands[0..n_cands]) |c| {
                        if (!est.canIssueSpecPrefetch(c.spec_prob, c.expected_utility, inflight_active, spec_queued)) {
                            est.recordPrefetchGated();
                            continue;
                        }
                        const key = c.key(n_experts);
                        var dup = false;
                        var free_slot: ?*Inflight = null;
                        for (&inflight) |*inf| {
                            if (inf.active and inf.key == key) dup = true;
                            if (!inf.active and free_slot == null) free_slot = inf;
                        }
                        if (dup or free_slot == null) continue;

                        const hist_f = scores[key] / @max(layer_weight[c.layer], 1e-12);
                        const victim = est.selectPrefetchVictim(
                            c.layer,
                            c.spec_prob,
                            hist_f,
                            &res_mask[c.layer],
                            &scores,
                            layer_weight[c.layer],
                        ) orelse {
                            est.recordPrefetchGated();
                            continue;
                        };
                        const ve = victim % n_experts;
                        resident[victim] = invalid;
                        res_mask[c.layer][0] &= ~(@as(u64, 1) << @as(u6, @intCast(ve)));
                        free_slot.?.* = .{ .active = true, .ready_step = step + 2, .key = key };
                        est.recordPrefetchQueued(key);
                        inflight_active += 1;
                        spec_queued += 1;
                    }
                }
            }

            const tot = hits + misses;
            return .{
                .hit_rate = if (tot > 0) @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(tot)) else 1.0,
                .cold_misses = misses,
                .spac_stats = est.stats,
            };
        }
    };

    // 50% capacity (16 / 32 experts per layer): MoE-SpAc must beat both LRU and W-TinyLFU!
    const lru50 = run_sim.run(.lru, 16, &seq);
    const wt50 = run_sim.run(.wtinylfu, 16, &seq);
    const spac50 = run_sim.run(.moe_spac, 16, &seq);
    try std.testing.expect(spac50.hit_rate > lru50.hit_rate);
    try std.testing.expect(spac50.hit_rate > wt50.hit_rate);
    try std.testing.expect(spac50.cold_misses < wt50.cold_misses);
    try std.testing.expect(spac50.spac_stats.spec_prefetches_queued > 0);
    try std.testing.expect(spac50.spac_stats.spec_prefetch_hits > 0);
    try std.testing.expect(spac50.spac_stats.precision() > 0.30);

    // 25% capacity (8 / 32 experts per layer): MoE-SpAc must beat both LRU and W-TinyLFU!
    const lru25 = run_sim.run(.lru, 8, &seq);
    const wt25 = run_sim.run(.wtinylfu, 8, &seq);
    const spac25 = run_sim.run(.moe_spac, 8, &seq);
    try std.testing.expect(spac25.hit_rate > lru25.hit_rate);
    try std.testing.expect(spac25.hit_rate > wt25.hit_rate);
    try std.testing.expect(spac25.cold_misses < wt25.cold_misses);
    try std.testing.expect(spac25.spac_stats.spec_prefetches_queued > 0);
    try std.testing.expect(spac25.spac_stats.eviction_shields > 0);
    try std.testing.expect(spac25.spac_stats.precision() > 0.30);
}

test "MoE-SpAc zero steady-state heap allocations over 10k decode steps" {
    // None of `observeStep`, `predictDraftExperts`, `selectShieldedVictim`,
    // `onRealAccess`, or `advanceStep` take an allocator — proving zero steady-state
    // heap allocations by construction. Exercise 10,000 steps to verify stability.
    const Est = SpecUtilityEstimatorFor(2, 16, 8, 4, 4);
    var est: Est = .{ .cfg = SpacConfig.default_enabled };
    var scores: [32]f32 = @splat(1.0);
    var res_words = [1]u64{0x00FF};
    var cands: [8]PrefetchCandidate = undefined;

    for (0..10_000) |step| {
        est.advanceStep();
        const tok: u32 = @intCast(step % 32);
        const e0: u32 = @intCast((step * 3) % 16);
        const e1: u32 = @intCast((step * 5 + 1) % 16);
        est.onRealAccess(0, e0);
        est.onRealAccess(0, e1);
        est.observeStep(tok, 0, &.{ e0, e1 });
        const n = est.predictDraftExperts(&.{(tok + 1) % 32}, &.{0.8}, &scores, null, null, 0xFFFF_FFFF, &cands);
        if (n > 0 and est.canIssueSpecPrefetch(cands[0].spec_prob, cands[0].expected_utility, 0, 0)) {
            _ = est.selectShieldedVictim(0, &res_words, &scores, 1.0);
            est.recordPrefetchQueued(cands[0].key(16));
        }
    }
    try std.testing.expect(est.stats.lookahead_calls == 10_000);
    try std.testing.expect(est.stats.spec_prefetches_queued > 0);
}
