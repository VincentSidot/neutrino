//! Pure-CPU cache replacement & dynamic ROI-driven `auto` policy controller for
//! `ElasticExpertPool` (`#22`, `#92`, `#100`, `#101`).
//!
//! Separated from CUDA slab/DMA plumbing so the replacement policies and dynamic
//! 3-regime controller (`wtinylfu` <-> `decay_lfu` <-> `pinned`) can be tested
//! deterministically without a GPU.
//!
//! Dynamic `.auto` controller physics (PCIe Gen3 x16 Zero-Copy + async DMA):
//! - A cold miss reads `1.625 MiB` over PCIe via Zero-Copy `LDG.E.128`.
//! - Promoting that miss triggers a second `1.625 MiB` HtoD DMA on the same PCIe bus
//!   and evicts a resident expert. Promotion therefore only pays off when newly
//!   promoted experts earn repeated hits (`reuse_roi = prom_hits / proms >= 1.0`).
//! - Uses 2-generation compact bitsets (`promoted_cur`, `promoted_prev`, `2.5 KiB`
//!   for 40x256) to measure real in-VRAM reuse ROI alongside sliding 32-token
//!   hit rate:
//!   - **Warmup / domain shift** (`wtinylfu`): fast working-set capture when hit rate
//!     drops or promotions yield high reuse.
//!   - **Admission-gated cruise** (`decay_lfu`): tightens when promotions stop paying
//!     off (`roi < 1.5` and plateaued hit rate), filtering one-shot misses.
//!   - **Zero-contention freeze** (`pinned`): suspends PCIe promotions when cache is
//!     hot (`hr >= 93%`, low ROI) or persistently thrashing, thawing immediately on
//!     a `>= 3 pp` hit-rate drop (domain shift), `>= 5 pp` easier-workload jump
//!     below `93%`, or periodic gentle probe when `hr < 85%`.

const std = @import("std");

/// Sentinel slot ID indicating an expert resides only in host pinned memory.
pub const invalid_slot: u32 = 0xFFFF_FFFF;

/// Number of decode tokens per `.auto` adaptation window (`32 * 40 * 8 = 10,240`
/// expert accesses on Qwen4: fast `< 0.5 s` reaction with low hit-rate variance).
pub const auto_window_toks: u32 = 32;

/// Cache replacement policy for elastic MoE expert residency.
pub const Policy = enum {
    /// Dynamic ROI + hit-rate controller switching between `wtinylfu` (warmup/domain shift),
    /// `decay_lfu` (admission-gated cruise), and `pinned` (zero-contention hot freeze).
    auto,
    /// Windowed TinyLFU (20 % recency window + 80 % Decay-LFU protected segment).
    wtinylfu,
    /// Exponential-decay LFU with admission gating (`score >= 1.05 * victim`).
    decay_lfu,
    /// Pure Least-Recently-Used per layer.
    lru,
    /// Frozen residency (zero dynamic promotions/evictions).
    pinned,
    /// MoE-SpAc: speculative MTP activation-utility prefetch + eviction shielding (`#100`).
    moe_spac,

    /// Parses a policy name from JSON/CLI (`auto`, `wtinylfu`, `decay_lfu`, `lru`, `pinned`, `moe_spac`).
    pub fn parse(s: []const u8) ?Policy {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "wtinylfu")) return .wtinylfu;
        if (std.mem.eql(u8, s, "decay_lfu")) return .decay_lfu;
        if (std.mem.eql(u8, s, "lru")) return .lru;
        if (std.mem.eql(u8, s, "pinned")) return .pinned;
        if (std.mem.eql(u8, s, "moe_spac")) return .moe_spac;
        return null;
    }

    /// Canonical string representation.
    pub fn asStr(self: Policy) []const u8 {
        return @tagName(self);
    }
};

/// Pure-CPU cache policy engine parameterized over MoE dimensions
/// (`n_layers_val`, `n_experts_val`). Uses O(1) lazy exponential scaling and
/// per-layer `[mask_words]u64` bitsets (`#92`).
pub fn CacheTrackerFor(comptime n_layers_val: usize, comptime n_experts_val: usize) type {
    const total_exp: usize = n_layers_val * n_experts_val;
    const mask_words: usize = (n_experts_val + 63) / 64;
    return struct {
        const Self = @This();

        policy: Policy = .auto,
        active_policy: Policy = .wtinylfu,
        tick: u64 = 0,

        // Per-expert metadata.
        scores: [total_exp]f32 = @splat(0),
        last_used: [total_exp]u64 = @splat(0),
        /// Per-layer lazy exponential scale (`add_weight *= 1/decay`, renormalized every ~5k tokens, `#92`).
        layer_weight: [n_layers_val]f32 = @splat(1.0),
        /// Compact bitset: bit `e` is 1 iff expert `e` is in the W-TinyLFU recency window (`32 B/layer`).
        window_mask: [n_layers_val][mask_words]u64 = @splat(@splat(0)),
        /// Compact bitset: bit `e` is 1 iff expert `e` is currently resident in VRAM (`32 B/layer`).
        resident_mask: [n_layers_val][mask_words]u64 = @splat(@splat(0)),
        /// True once the caller maintains `resident_mask` via `setResident` (skips scanning `resident_map`).
        resident_mask_synced: bool = false,

        // 2-generation bitsets tracking recently promoted experts to measure real in-VRAM reuse ROI.
        promoted_cur: [n_layers_val][mask_words]u64 = @splat(@splat(0)),
        promoted_prev: [n_layers_val][mask_words]u64 = @splat(@splat(0)),

        // Dynamic `.auto` window telemetry (`auto_window_toks` per evaluation).
        bandit_toks: u32 = 0,
        bandit_hits: u32 = 0,
        bandit_misses: u32 = 0,
        bandit_proms: u32 = 0,
        prev_bandit_proms: u32 = 0,
        bandit_cur_prom_hits: u32 = 0,
        bandit_prev_prom_hits: u32 = 0,
        prev_window_hr: f64 = 0.0,
        has_prev_window: bool = false,
        pinned_anchor_hr: f64 = 0.0,
        low_roi_streak: u8 = 0,
        pinned_windows: u16 = 0,
        auto_switches: u32 = 0,

        // Cumulative telemetry.
        total_hits: u64 = 0,
        total_misses: u64 = 0,
        total_promotions: u64 = 0,

        /// Updates the W-TinyLFU recency window bit for `(layer, exp)`.
        pub inline fn setWindow(self: *Self, layer: usize, exp: usize, in_win: bool) void {
            const word = exp >> 6;
            const bit: u64 = @as(u64, 1) << @as(u6, @intCast(exp & 63));
            if (in_win) {
                self.window_mask[layer][word] |= bit;
            } else {
                self.window_mask[layer][word] &= ~bit;
            }
        }

        /// Returns whether `(layer, exp)` is currently in the W-TinyLFU recency window.
        pub inline fn isWindow(self: *const Self, layer: usize, exp: usize) bool {
            const word = exp >> 6;
            const bit: u64 = @as(u64, 1) << @as(u6, @intCast(exp & 63));
            return (self.window_mask[layer][word] & bit) != 0;
        }

        /// Updates the resident bitset for `(layer, exp)` (enables O(popcount) bitset victim scan).
        pub inline fn setResident(self: *Self, layer: usize, exp: usize, is_res: bool) void {
            self.resident_mask_synced = true;
            const word = exp >> 6;
            const bit: u64 = @as(u64, 1) << @as(u6, @intCast(exp & 63));
            if (is_res) {
                self.resident_mask[layer][word] |= bit;
            } else {
                self.resident_mask[layer][word] &= ~bit;
            }
        }

        inline fn clearPromoted(self: *Self, layer: usize, exp: usize) void {
            const word = exp >> 6;
            const bit: u64 = @as(u64, 1) << @as(u6, @intCast(exp & 63));
            self.promoted_cur[layer][word] &= ~bit;
            self.promoted_prev[layer][word] &= ~bit;
        }

        inline fn markPromoted(self: *Self, layer: usize, exp: usize) void {
            const word = exp >> 6;
            const bit: u64 = @as(u64, 1) << @as(u6, @intCast(exp & 63));
            self.promoted_cur[layer][word] |= bit;
        }

        /// Records an accepted promotion into VRAM, updating recency-window,
        /// ROI promotion-tracking bitsets, and cumulative promotion telemetry.
        pub fn recordPromotion(self: *Self, layer: usize, expert: u32, victim: ?u32) void {
            const base = layer * n_experts_val;
            if (victim) |v| {
                const ve = v - base;
                self.setWindow(layer, ve, false);
                self.clearPromoted(layer, ve);
            }
            const eff_pol = if (self.policy == .auto) self.active_policy else self.policy;
            if (eff_pol == .wtinylfu or eff_pol == .moe_spac) {
                self.setWindow(layer, expert, true);
            }
            self.markPromoted(layer, expert);
            self.total_promotions += 1;
            self.bandit_proms += 1;
        }

        /// Resets dynamic `.auto` window state after a VRAM budget resize so the
        /// controller warms cleanly under the new slab ceiling.
        pub fn onBudgetChange(self: *Self, resident_frac: f64) void {
            self.bandit_toks = 0;
            self.bandit_hits = 0;
            self.bandit_misses = 0;
            self.bandit_proms = 0;
            self.prev_bandit_proms = 0;
            self.bandit_cur_prom_hits = 0;
            self.bandit_prev_prom_hits = 0;
            self.has_prev_window = false;
            self.pinned_anchor_hr = 0.0;
            self.low_roi_streak = 0;
            self.pinned_windows = 0;
            self.promoted_cur = @splat(@splat(0));
            self.promoted_prev = @splat(@splat(0));
            if (self.policy == .auto) {
                self.active_policy = if (resident_frac >= 0.98) .decay_lfu else .wtinylfu;
            }
        }

        /// O(1) lazy exponential decay for layer `layer` (1 float multiply instead of `n_experts` multiplies, `#92`).
        /// Renormalizes the layer only when `layer_weight` exceeds `1e18` (~every 5,150–8,250 tokens).
        pub fn decayLayer(self: *Self, layer: usize) void {
            const inv_decay: f32 = if (self.active_policy == .wtinylfu or self.active_policy == .moe_spac)
                (1.0 / 0.992)
            else
                (1.0 / 0.995);
            self.layer_weight[layer] *= inv_decay;
            if (self.layer_weight[layer] > 1.0e18) {
                self.renormalizeLayer(layer);
            }
        }

        fn renormalizeLayer(self: *Self, layer: usize) void {
            const inv: f32 = 1.0 / self.layer_weight[layer];
            const base = layer * n_experts_val;
            for (self.scores[base..][0..n_experts_val]) |*s| s.* *= inv;
            self.layer_weight[layer] = 1.0;
        }

        inline fn buildResidentWords(self: *const Self, layer: usize, resident_map: []const u32) [mask_words]u64 {
            if (self.resident_mask_synced) return self.resident_mask[layer];
            var words: [mask_words]u64 = @splat(0);
            const base = layer * n_experts_val;
            for (0..n_experts_val) |e| {
                if (resident_map[base + e] != invalid_slot) {
                    words[e >> 6] |= @as(u64, 1) << @as(u6, @intCast(e & 63));
                }
            }
            return words;
        }

        /// Outcome of a cache access (`promote` with optional eviction `victim` key).
        pub const AccessDecision = struct { promote: bool, victim: ?u32 };

        /// Records an expert access and immediately commits any promotion decision
        /// into tracker state (convenience API for CPU tests without async DMA queueing).
        pub fn recordAccess(
            self: *Self,
            layer: usize,
            expert: u32,
            resident_map: []const u32,
            has_free_slot: bool,
        ) ?AccessDecision {
            const dec = self.planAccess(layer, expert, resident_map, has_free_slot, true, null);
            if (dec) |d| {
                if (d.promote) self.recordPromotion(layer, expert, d.victim);
            }
            return dec;
        }

        /// Like `recordAccess`, with optional MoE-SpAc speculative hit tracking and
        /// eviction shielding (`#100`). Commits promotion accounting immediately.
        pub fn recordAccessWithSpac(
            self: *Self,
            layer: usize,
            expert: u32,
            resident_map: []const u32,
            has_free_slot: bool,
            spac: anytype,
        ) ?AccessDecision {
            const dec = self.planAccess(layer, expert, resident_map, has_free_slot, true, spac);
            if (dec) |d| {
                if (d.promote) self.recordPromotion(layer, expert, d.victim);
            }
            return dec;
        }

        /// Evaluates an expert access without committing promotion telemetry until the
        /// caller confirms the DMA copy was actually queued (`recordPromotion`).
        /// Skips the victim bitset scan completely when `allow_promote == false`.
        pub fn planAccess(
            self: *Self,
            layer: usize,
            expert: u32,
            resident_map: []const u32,
            has_free_slot: bool,
            allow_promote: bool,
            spac: anytype,
        ) ?AccessDecision {
            const key: u32 = @intCast(layer * n_experts_val + expert);
            self.tick += 1;
            self.scores[key] += self.layer_weight[layer];
            self.last_used[key] = self.tick;
            if (comptime @TypeOf(spac) != @TypeOf(null)) {
                if (spac.cfg.enabled) spac.onRealAccess(layer, expert);
            }

            if (resident_map[key] != invalid_slot) {
                self.total_hits += 1;
                self.bandit_hits += 1;
                const word = @as(usize, expert) >> 6;
                const bit: u64 = @as(u64, 1) << @as(u6, @intCast(expert & 63));
                if ((self.promoted_prev[layer][word] & bit) != 0) {
                    self.bandit_prev_prom_hits += 1;
                } else if ((self.promoted_cur[layer][word] & bit) != 0) {
                    self.bandit_cur_prom_hits += 1;
                }
                return null;
            }

            self.total_misses += 1;
            self.bandit_misses += 1;

            if (!allow_promote or self.policy == .pinned) return null;
            const eff_pol = if (self.policy == .auto) self.active_policy else self.policy;
            if (eff_pol == .pinned or eff_pol == .auto) {
                // Still hydrate genuinely empty VRAM slots (e.g. right after a grow).
                if (has_free_slot) return .{ .promote = true, .victim = null };
                return null;
            }
            if (has_free_slot) {
                return .{ .promote = true, .victim = null };
            }

            // Find eviction victim within the same layer using compact `[mask_words]u64` bitsets (`@ctz`).
            const base = layer * n_experts_val;
            const res_words = self.buildResidentWords(layer, resident_map);
            switch (eff_pol) {
                .pinned, .auto => return null,
                .lru => {
                    var best_v: ?u32 = null;
                    var oldest: u64 = std.math.maxInt(u64);
                    for (res_words, 0..) |word_in, wi| {
                        var w = word_in;
                        const word_base = wi << 6;
                        while (w != 0) : (w &= w - 1) {
                            const e = word_base + @ctz(w);
                            const k: u32 = @intCast(base + e);
                            if (self.last_used[k] < oldest) {
                                oldest = self.last_used[k];
                                best_v = k;
                            }
                        }
                    }
                    if (best_v) |v| return .{ .promote = true, .victim = v };
                    return null;
                },
                .decay_lfu => {
                    var best_v: ?u32 = null;
                    var min_sc: f32 = std.math.inf(f32);
                    for (res_words, 0..) |word_in, wi| {
                        var w = word_in;
                        const word_base = wi << 6;
                        while (w != 0) : (w &= w - 1) {
                            const e = word_base + @ctz(w);
                            const k: u32 = @intCast(base + e);
                            if (self.scores[k] < min_sc) {
                                min_sc = self.scores[k];
                                best_v = k;
                            }
                        }
                    }
                    if (best_v) |v| {
                        if (self.scores[key] >= 1.05 * min_sc) {
                            return .{ .promote = true, .victim = v };
                        }
                    }
                    return null;
                },
                .wtinylfu, .moe_spac => {
                    // When MoE-SpAc is enabled and this layer has active speculative draft
                    // predictions, shield predicted resident experts via `evictionScore` (#100).
                    if (comptime @TypeOf(spac) != @TypeOf(null)) {
                        if (spac.cfg.enabled and spac.layerHasSpec(layer)) {
                            if (spac.selectShieldedVictim(layer, &res_words, &self.scores, self.layer_weight[layer])) |v| {
                                return .{ .promote = true, .victim = v };
                            }
                            return null;
                        }
                    }
                    // Split resident bitset into recency window (`res & win`) and protected main (`res & ~win`).
                    var res_count: usize = 0;
                    var win_count: usize = 0;
                    var oldest_win: ?u32 = null;
                    var oldest_win_tick: u64 = std.math.maxInt(u64);
                    var coldest_main: ?u32 = null;
                    var coldest_main_sc: f32 = std.math.inf(f32);

                    for (res_words, self.window_mask[layer], 0..) |rw, ww, wi| {
                        if (rw == 0) continue;
                        const word_base = wi << 6;
                        res_count += @popCount(rw);
                        var w_win = rw & ww;
                        win_count += @popCount(w_win);
                        while (w_win != 0) : (w_win &= w_win - 1) {
                            const e = word_base + @ctz(w_win);
                            const k: u32 = @intCast(base + e);
                            if (self.last_used[k] < oldest_win_tick) {
                                oldest_win_tick = self.last_used[k];
                                oldest_win = k;
                            }
                        }
                        var w_main = rw & ~ww;
                        while (w_main != 0) : (w_main &= w_main - 1) {
                            const e = word_base + @ctz(w_main);
                            const k: u32 = @intCast(base + e);
                            if (self.scores[k] < coldest_main_sc) {
                                coldest_main_sc = self.scores[k];
                                coldest_main = k;
                            }
                        }
                    }
                    if (res_count == 0) return null;
                    const target_win = @max(@as(usize, 1), res_count / 5);
                    var victim: ?u32 = null;
                    if (win_count >= target_win and oldest_win != null) {
                        const w_cand = oldest_win.?;
                        if (coldest_main) |m_vic| {
                            if (self.scores[w_cand] > coldest_main_sc) {
                                // Graduate `w_cand` to protected main; evict `m_vic`.
                                self.setWindow(layer, w_cand - base, false);
                                victim = m_vic;
                            } else {
                                victim = w_cand;
                            }
                        } else {
                            victim = w_cand;
                        }
                    } else {
                        victim = coldest_main orelse oldest_win;
                    }
                    if (victim) |v| return .{ .promote = true, .victim = v };
                    return null;
                },
            }
        }

        /// Evaluates the dynamic `.auto` controller every `auto_window_toks` (32) tokens
        /// using real hit-rate trends and promoted-expert reuse ROI (plus `resident_frac`
        /// as a soft tie-breaker), transitioning smoothly across `wtinylfu` <-> `decay_lfu`
        /// <-> `pinned`.
        pub fn maybeUpdateAuto(self: *Self, resident_frac: f64) void {
            if (self.policy != .auto) {
                self.active_policy = self.policy;
                return;
            }
            self.bandit_toks += 1;
            if (self.bandit_toks < auto_window_toks) return;

            const accesses: u64 = @as(u64, self.bandit_hits) + @as(u64, self.bandit_misses);
            const hr: f64 = if (accesses > 0)
                @as(f64, @floatFromInt(self.bandit_hits)) / @as(f64, @floatFromInt(accesses))
            else
                1.0;
            const delta_hr: f64 = if (self.has_prev_window) hr - self.prev_window_hr else 1.0;

            // Measure in-VRAM reuse ROI (hits per promoted expert over a 32-token horizon).
            // Prefer the full-horizon `prev_bandit_proms` cohort when populated; fall back to
            // the current window on the very first evaluation after startup/resize.
            const eval_proms: u32 = if (self.prev_bandit_proms >= 4) self.prev_bandit_proms else self.bandit_proms;
            const eval_prom_hits: u32 = if (self.prev_bandit_proms >= 4) self.bandit_prev_prom_hits else self.bandit_cur_prom_hits;
            const roi: f64 = if (eval_proms > 0)
                @as(f64, @floatFromInt(eval_prom_hits)) / @as(f64, @floatFromInt(eval_proms))
            else
                0.0;

            var desired: Policy = self.active_policy;
            if (resident_frac >= 0.999) {
                desired = .decay_lfu;
                self.low_roi_streak = 0;
                self.pinned_windows = 0;
            } else switch (self.active_policy) {
                .wtinylfu => {
                    self.pinned_windows = 0;
                    if (hr >= 0.94 and (eval_proms == 0 or roi < 1.2)) {
                        // Cache is hot and remaining misses are one-shots: freeze promotions.
                        desired = .pinned;
                        self.pinned_anchor_hr = hr;
                        self.low_roi_streak = 0;
                    } else if (eval_proms >= 4 and roi < 1.5 and delta_hr < 0.015) {
                        // Unconditional window promotions are no longer paying off: tighten to gated LFU.
                        desired = .decay_lfu;
                        self.low_roi_streak = 0;
                    } else if (resident_frac >= 0.75 and hr >= 0.88 and delta_hr < 0.01) {
                        desired = .decay_lfu;
                        self.low_roi_streak = 0;
                    }
                },
                .decay_lfu => {
                    self.pinned_windows = 0;
                    if (self.has_prev_window and hr < self.prev_window_hr - 0.05) {
                        // Sharp hit-rate drop indicates a domain shift: re-warm aggressively.
                        desired = .wtinylfu;
                        self.low_roi_streak = 0;
                    } else if (hr >= 0.93 and (eval_proms == 0 or roi < 1.0)) {
                        // Hot steady-state cruise: eliminate remaining PCIe promotion contention.
                        desired = .pinned;
                        self.pinned_anchor_hr = hr;
                        self.low_roi_streak = 0;
                    } else if ((eval_proms == 0 or roi < 0.8) and delta_hr < 0.01) {
                        // Persistent low-ROI plateau (e.g. working set > VRAM): freeze after 2 windows.
                        self.low_roi_streak +|= 1;
                        if (self.low_roi_streak >= 2) {
                            desired = .pinned;
                            self.pinned_anchor_hr = hr;
                            self.low_roi_streak = 0;
                        }
                    } else {
                        self.low_roi_streak = 0;
                    }
                },
                .pinned => {
                    self.pinned_windows +|= 1;
                    if (hr < self.pinned_anchor_hr - 0.03) {
                        // Domain shift detected (`>= 3 pp` hit-rate drop): thaw immediately.
                        desired = .wtinylfu;
                        self.pinned_windows = 0;
                        self.low_roi_streak = 0;
                    } else if (hr > self.pinned_anchor_hr + 0.05 and hr < 0.93) {
                        // Workload became narrower (e.g. B=4 -> B=1): thaw to climb higher.
                        desired = .decay_lfu;
                        self.pinned_windows = 0;
                        self.low_roi_streak = 0;
                    } else if (hr < 0.85 and self.pinned_windows >= 8) {
                        // Gentle periodic probe every 256 tokens when hit rate is below 85 %.
                        desired = .decay_lfu;
                        self.pinned_windows = 0;
                        self.low_roi_streak = 0;
                    }
                },
                else => {
                    desired = .wtinylfu;
                    self.pinned_windows = 0;
                    self.low_roi_streak = 0;
                },
            }

            if (desired != self.active_policy) {
                self.active_policy = desired;
                self.auto_switches += 1;
            }

            // Advance 2-generation promotion cohort and reset window counters.
            self.prev_window_hr = hr;
            self.has_prev_window = true;
            self.promoted_prev = self.promoted_cur;
            self.promoted_cur = @splat(@splat(0));
            self.prev_bandit_proms = self.bandit_proms;
            self.bandit_toks = 0;
            self.bandit_hits = 0;
            self.bandit_misses = 0;
            self.bandit_proms = 0;
            self.bandit_cur_prom_hits = 0;
            self.bandit_prev_prom_hits = 0;
        }
    };
}

test "dynamic auto transitions: hot freeze, domain-shift thaw, and low-ROI thrashing backoff" {
    const T = CacheTrackerFor(1, 32);
    var tr: T = .{ .policy = .auto, .active_policy = .wtinylfu };
    var res_map: [32]u32 = @splat(invalid_slot);
    // 50 % resident: experts 0..15 in VRAM.
    for (0..16) |e| {
        res_map[e] = @intCast(e);
        tr.setResident(0, e, true);
    }

    // 1. Hot steady state (96 % hits on 0..15, rare one-shot cold misses on 16..31) -> freezes to `.pinned`.
    var cold_cursor: u32 = 16;
    for (0..auto_window_toks) |tok| {
        tr.decayLayer(0);
        for (0..24) |j| {
            _ = tr.recordAccess(0, @intCast(j % 16), &res_map, false);
        }
        if ((tok % 2) == 0) {
            _ = tr.recordAccess(0, cold_cursor, &res_map, false);
            cold_cursor = 16 + ((cold_cursor - 16 + 1) % 16);
        }
        tr.maybeUpdateAuto(0.50);
    }
    try std.testing.expectEqual(Policy.pinned, tr.active_policy);
    try std.testing.expect(tr.auto_switches >= 1);

    // 2. While pinned, misses must NOT trigger promotions.
    const dec_frozen = tr.recordAccess(0, 20, &res_map, false);
    try std.testing.expect(dec_frozen == null);

    // 3. Domain shift: hit rate drops from ~96 % to ~60 % -> immediate thaw back to `.wtinylfu`!
    for (0..auto_window_toks) |_| {
        tr.decayLayer(0);
        for (0..6) |j| _ = tr.recordAccess(0, @intCast(j), &res_map, false);
        for (0..4) |j| _ = tr.recordAccess(0, @intCast(16 + j), &res_map, false);
        tr.maybeUpdateAuto(0.50);
    }
    try std.testing.expectEqual(Policy.wtinylfu, tr.active_policy);

    // 4. Low-ROI thrashing (working set overflows VRAM, promoted experts get 0 reuse, hr plateaued ~60 %):
    //    `wtinylfu` -> `decay_lfu` -> `pinned` after sustained low ROI!
    tr.onBudgetChange(0.50);
    try std.testing.expectEqual(Policy.wtinylfu, tr.active_policy);
    // Establish initial window at ~60 % hit rate with 0 reuse of promoted cold experts.
    for (0..2) |_| {
        for (0..auto_window_toks) |tok| {
            tr.decayLayer(0);
            for (0..6) |j| _ = tr.recordAccess(0, @intCast(j), &res_map, false);
            // Cold misses that are never hit in VRAM (simulating thrashing eviction before reuse).
            for (0..4) |j| {
                const ce: u32 = @intCast(16 + ((tok * 4 + j) % 16));
                _ = tr.recordAccess(0, ce, &res_map, false);
            }
            tr.maybeUpdateAuto(0.50);
        }
    }
    try std.testing.expectEqual(Policy.decay_lfu, tr.active_policy);

    // Two more low-ROI windows under `decay_lfu` -> backs off to `.pinned` to save PCIe.
    for (0..2) |_| {
        for (0..auto_window_toks) |tok| {
            tr.decayLayer(0);
            for (0..6) |j| _ = tr.recordAccess(0, @intCast(j), &res_map, false);
            for (0..4) |j| {
                const ce: u32 = @intCast(16 + ((tok * 4 + j) % 16));
                _ = tr.recordAccess(0, ce, &res_map, false);
            }
            tr.maybeUpdateAuto(0.50);
        }
    }
    try std.testing.expectEqual(Policy.pinned, tr.active_policy);
}
